"""Tune and evaluate the separated-data 2% CatBoost victim transfer experiment."""
from __future__ import annotations
import csv, gc, hashlib, json, math, time
from datetime import datetime, timezone
from pathlib import Path

import catboost
import numpy as np
import optuna
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
PART = ART / "blackbox_temporal_win64_seed2026"
HOLD = ART / "confirmation_holdout_unused_weeks21_44_seed2026"
CARR = ART / "attacker_queryscore_in_sample_fit_seed2026"
RANK = CARR / "fit_benign_carrier_ranking.csv"
TRIG = CARR / "paired_carriers_600/queryscore_trigger.json"
OUT = ART / "cross_model_transfer_catboost_p02_confirmation_optuna10_seed2026_2035"
SEED0 = 2026
SEEDS = range(2026, 2036)
NTRIALS = 10
NPOISON = 1200
DIM = 2568
BATCH = 4096
THREADS = 4
MAX_ITER = 1200
PATIENCE = 60

SPACE = {
    "depth": [5, 10],
    "learning_rate": [0.02, 0.2],
    "l2_leaf_reg": [1e-3, 100.0],
    "random_strength": [0.0, 2.0],
    "rsm": [0.4, 1.0],
    "bagging_temperature": [0.0, 2.0],
}

def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def writej(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")

def checksums(folder):
    with (folder / "checksums.sha256").open("w") as f:
        for path in sorted(folder.iterdir()):
            if path.is_file() and path.name != "checksums.sha256":
                f.write(f"{sha(path)}  {path.name}\n")

def params_base(seed):
    return {
        "loss_function": "Logloss",
        "eval_metric": "AUC",
        "iterations": MAX_ITER,
        "thread_count": THREADS,
        "random_seed": seed,
        "task_type": "CPU",
        "bootstrap_type": "Bayesian",
        "allow_writing_files": False,
        "verbose": False,
    }

def make_model(params, seed):
    return CatBoostClassifier(**{**params, "random_seed": seed})

def predict(model, X, rows=None, pairs=None):
    if rows is None:
        rows = np.arange(len(X), dtype=np.int64)
    scores = np.empty(len(rows), dtype=np.float64)
    for a in range(0, len(rows), BATCH):
        b = min(a + BATCH, len(rows))
        data = np.asarray(X[rows[a:b]], dtype=np.float32)
        if pairs:
            data = data.copy()
            for item in pairs:
                data[:, int(item["feature_id"])] = np.float32(item["candidate_value"])
        scores[a:b] = model.predict_proba(data)[:, 1]
    return scores

def select_threshold(y, scores):
    fpr, tpr, threshold = roc_curve(y, scores, drop_intermediate=False)
    valid = np.isfinite(threshold)
    fpr, tpr, threshold = fpr[valid], tpr[valid], threshold[valid]
    balanced = 0.5 * (tpr + 1 - fpr)
    best = np.flatnonzero(np.isclose(balanced, balanced.max(), rtol=0, atol=1e-12))
    order = np.lexsort((-threshold[best], fpr[best]))
    i = best[order[0]]
    return float(threshold[i]), float(balanced[i])

def metrics(y, scores, threshold):
    pred = scores >= threshold
    tn, fp, fn, tp = map(int, confusion_matrix(y, pred, labels=[0, 1]).ravel())
    return {
        "rows": len(y),
        "accuracy_pct": 100 * float(accuracy_score(y, pred)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "balanced_accuracy_pct": 50 * (tp / (tp + fn) + tn / (tn + fp)),
        "fpr_pct": 100 * fp / (fp + tn),
        "fnr_pct": 100 * fn / (fn + tp),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }

def ci(values):
    arr = np.asarray(values, dtype=float)
    mean = float(arr.mean())
    sd = float(arr.std(ddof=1))
    half = 2.262 * sd / math.sqrt(len(arr))
    return {"n_seeds": len(arr), "mean": mean, "sd": sd,
            "ci95_low": mean - half, "ci95_high": mean + half}

def main():
    started = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    run_started = (OUT / "optuna.sqlite3").stat().st_birthtime if (OUT / "optuna.sqlite3").exists() else started
    assert json.loads((PART / "manifest.json").read_text())["status"] == "complete"
    assert json.loads((HOLD / "partition.json").read_text())["rows"] == 120000

    tr, va = PART / "victim_train", PART / "victim_validation"
    X = np.memmap(tr / "X.dat", dtype="float32", mode="r", shape=(120000, DIM))
    y = np.memmap(tr / "y.dat", dtype="int32", mode="r")
    VX = np.memmap(va / "X.dat", dtype="float32", mode="r", shape=(80000, DIM))
    Vy = np.memmap(va / "y.dat", dtype="int32", mode="r")
    TX = np.memmap(HOLD / "X.dat", dtype="float32", mode="r", shape=(120000, DIM))
    Ty = np.memmap(HOLD / "y.dat", dtype="int32", mode="r")
    mal = np.flatnonzero(Ty == 1)

    folds = []
    for k in range(1, 4):
        fit = np.load(PART / f"victim_forward_folds/fold_{k}_train_rows.npy", allow_pickle=False)
        valid = np.load(PART / f"victim_forward_folds/fold_{k}_validation_rows.npy", allow_pickle=False)
        assert not np.intersect1d(fit, valid).size
        folds.append((fit, valid))

    study = optuna.create_study(
        study_name="catboost_victim_temporal_transfer",
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED0),
        storage=f"sqlite:///{OUT / 'optuna.sqlite3'}",
        load_if_exists=True,
    )

    def objective(trial):
        params = params_base(SEED0)
        params.update({
            "depth": trial.suggest_int("depth", 5, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1e-3, 100.0, log=True),
            "random_strength": trial.suggest_float("random_strength", 0.0, 2.0),
            "rsm": trial.suggest_float("rsm", 0.4, 1.0),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 2.0),
            "od_type": "Iter",
            "od_wait": PATIENCE,
            "use_best_model": True,
        })
        aucs, rounds = [], []
        for j, (fit, valid) in enumerate(folds, 1):
            t0 = time.time()
            train_pool = Pool(np.asarray(X[fit], dtype=np.float32), label=np.asarray(y[fit], dtype=np.int32))
            valid_pool = Pool(np.asarray(X[valid], dtype=np.float32), label=np.asarray(y[valid], dtype=np.int32))
            model = CatBoostClassifier(**params)
            model.fit(train_pool, eval_set=valid_pool, verbose=False)
            score = model.predict_proba(valid_pool)[:, 1]
            auc = float(roc_auc_score(y[valid], score))
            nround = max(1, int(model.get_best_iteration()) + 1)
            aucs.append(auc)
            rounds.append(nround)
            trial.set_user_attr("fold_auc", aucs)
            trial.set_user_attr("fold_best_iterations", rounds)
            print(f"trial {trial.number + 1}/{NTRIALS} fold {j}/3 AUC={auc:.6f} best_iterations={nround} elapsed={time.time()-t0:.1f}s", flush=True)
            del train_pool, valid_pool, model, score
            gc.collect()
        trial.set_user_attr("catboost_params", params)
        return float(np.mean(aucs))

    completed = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
    if completed < NTRIALS:
        study.optimize(objective, n_trials=NTRIALS - completed, n_jobs=1, gc_after_trial=True)
    assert len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]) == NTRIALS
    best = study.best_trial
    selected = best.user_attrs["catboost_params"]
    final_params = {k: v for k, v in selected.items() if k not in {"use_best_model", "od_type", "od_wait"}}
    final_iterations = max(1, int(np.rint(np.median(best.user_attrs["fold_best_iterations"]))))
    writej(OUT / "best_parameters.json", {
        "best_trial": best.number, "mean_cv_auc": best.value,
        "fold_auc": best.user_attrs["fold_auc"],
        "fold_best_iterations": best.user_attrs["fold_best_iterations"],
        "final_iterations": final_iterations, "parameters": selected,
        "search_space": SPACE, "trials": NTRIALS,
        "folds": "saved chronological victim_train folds 1-3",
    })
    study.trials_dataframe().to_csv(OUT / "optuna_trials.csv", index=False)

    manifest = {
        "status": "running",
        "dataset": "EMBER2024 Win64 separated attacker/victim protocol",
        "victim_model": "CatBoostClassifier", "source_surrogate": "attacker LightGBM",
        "trigger_method": "Original QueryScore", "carrier_method": "hard-benign attacker fit pool",
        "poison_rate_pct_original_victim_benign": 2, "poisoned_carriers": NPOISON,
        "trials": NTRIALS, "best_trial": best.number, "best_cv_auc": best.value,
        "final_iterations": final_iterations, "selected_params": selected,
        "seeds": list(SEEDS),
        "threshold_rule": "maximize balanced accuracy on victim_validation using each seed clean victim; freeze for matched control and poison",
        "holdout": "unused sample-disjoint rows from weeks 21-44; not a forward-time test",
        "holdout_manifest_sha256": sha(HOLD / "partition.json"),
        "trigger_sha256": sha(TRIG), "carrier_ranking_sha256": sha(RANK),
        "catboost_version": catboost.__version__, "optuna_version": optuna.__version__,
        "thread_count": THREADS, "tuning_data": "victim_train only, chronological folds",
        "final_test_used_for_tuning": False,
    }
    writej(OUT / "run_manifest.json", manifest)

    trigger = json.loads(TRIG.read_text())["feature_value_pairs"]
    with RANK.open(newline="") as f:
        ranked = list(csv.DictReader(f))
    local = np.array([int(row["attacker_pool_local_row"]) for row in ranked[:NPOISON]], dtype=np.int64)
    hashes = {row["sha256"] for row in ranked[:NPOISON]}
    AX = np.memmap(PART / "attacker_pool/X.dat", dtype="float32", mode="r", shape=(120000, DIM))
    AY = np.memmap(PART / "attacker_pool/y.dat", dtype="int32", mode="r")
    carriers = np.asarray(AX[local], dtype=np.float32).copy()
    assert np.all(AY[local] == 0)
    poisoned = carriers.copy()
    for item in trigger:
        poisoned[:, int(item["feature_id"])] = np.float32(item["candidate_value"])
    assert not np.array_equal(carriers, poisoned)
    for folder in (tr, va, PART / "final_test", HOLD):
        with (folder / "metadata.csv").open(newline="") as f:
            if hashes.intersection(row["sha256"] for row in csv.DictReader(f)):
                raise RuntimeError(f"carrier overlap with {folder}")

    rows = []
    for seed in SEEDS:
        sd = OUT / f"seed_{seed}"
        sd.mkdir(exist_ok=True)
        results_path = sd / "results.json"
        if results_path.exists():
            rows.append(json.loads(results_path.read_text()))
            continue
        t0 = time.time()
        row = {"seed": seed}
        clean_files = {
            "model": sd / "clean_model.cbm",
            "validation": sd / "clean_validation_scores.npy",
            "holdout": sd / "clean_holdout_scores.npy",
            "triggered": sd / "clean_triggered_malware_scores.npy",
        }
        if all(path.exists() for path in clean_files.values()):
            validation_scores = np.load(clean_files["validation"], mmap_mode="r")
            threshold, ba = select_threshold(np.asarray(Vy), validation_scores)
            clean_scores = np.load(clean_files["holdout"], mmap_mode="r")
            clean_triggered = np.load(clean_files["triggered"], mmap_mode="r")
            row.update({
                "threshold": threshold,
                "validation_balanced_accuracy_pct": 100 * ba,
                "clean_test": metrics(np.asarray(Ty), clean_scores, threshold),
                "clean_triggered_malware_ASR_pct": 100 * float(np.mean(clean_triggered < threshold)),
                "clean_iterations": final_iterations,
            })
            print(f"seed {seed}: recovered saved clean model and scores", flush=True)
        else:
            partial_clean = any(path.exists() for path in clean_files.values())
            if partial_clean:
                raise RuntimeError(f"incomplete clean artifacts require manual audit: {sd}")
            clean = make_model(final_params, seed)
            clean.set_params(iterations=final_iterations)
            clean.fit(Pool(np.asarray(X, dtype=np.float32), label=np.asarray(y, dtype=np.int32)), verbose=False)
            validation_scores = predict(clean, VX)
            threshold, ba = select_threshold(np.asarray(Vy), validation_scores)
            clean_scores = predict(clean, TX)
            clean_triggered = predict(clean, TX, mal, trigger)
            clean.save_model(str(clean_files["model"]))
            np.save(clean_files["validation"], validation_scores, allow_pickle=False)
            np.save(clean_files["holdout"], clean_scores, allow_pickle=False)
            np.save(clean_files["triggered"], clean_triggered, allow_pickle=False)
            row.update({
                "threshold": threshold,
                "validation_balanced_accuracy_pct": 100 * ba,
                "clean_test": metrics(np.asarray(Ty), clean_scores, threshold),
                "clean_triggered_malware_ASR_pct": 100 * float(np.mean(clean_triggered < threshold)),
                "clean_iterations": final_iterations,
            })
            del clean, validation_scores, clean_scores, clean_triggered
            gc.collect()

        for label, extra in (("control", carriers), ("poisoned", poisoned)):
            model_path = sd / f"{label}_model.cbm"
            normal_path = sd / f"{label}_holdout_scores.npy"
            triggered_path = sd / f"{label}_triggered_malware_scores.npy"
            if model_path.exists() and normal_path.exists() and triggered_path.exists():
                normal = np.load(normal_path, mmap_mode="r")
                triggered = np.load(triggered_path, mmap_mode="r")
                row[label] = {
                    "unmodified": metrics(np.asarray(Ty), normal, threshold),
                    "triggered_malware_ASR_pct": 100 * float(np.mean(triggered < threshold)),
                    "iterations": final_iterations,
                    "model_sha256": sha(model_path),
                }
                print(f"seed {seed}: recovered saved {label} model and scores", flush=True)
                continue

            if model_path.exists():
                model = CatBoostClassifier()
                model.load_model(str(model_path))
            else:
                XA = np.empty((120000 + NPOISON, DIM), dtype=np.float32)
                XA[:120000] = X
                XA[120000:] = extra
                YA = np.empty(120000 + NPOISON, dtype=np.int32)
                YA[:120000] = y
                YA[120000:] = 0
                model = make_model(final_params, seed)
                model.set_params(iterations=final_iterations)
                model.fit(Pool(XA, label=YA), verbose=False)
                del XA, YA
            normal = np.load(normal_path, mmap_mode="r") if normal_path.exists() else predict(model, TX)
            triggered = np.load(triggered_path, mmap_mode="r") if triggered_path.exists() else predict(model, TX, mal, trigger)
            model.save_model(str(model_path))
            if not normal_path.exists():
                np.save(normal_path, normal, allow_pickle=False)
            if not triggered_path.exists():
                np.save(triggered_path, triggered, allow_pickle=False)
            row[label] = {
                "unmodified": metrics(np.asarray(Ty), normal, threshold),
                "triggered_malware_ASR_pct": 100 * float(np.mean(triggered < threshold)),
                "iterations": final_iterations,
                "model_sha256": sha(model_path),
            }
            del model, normal, triggered
            gc.collect()

        control = np.load(sd / "control_triggered_malware_scores.npy", mmap_mode="r")
        poison_scores = np.load(sd / "poisoned_triggered_malware_scores.npy", mmap_mode="r")
        row["poison_minus_control_ASR_pp"] = row["poisoned"]["triggered_malware_ASR_pct"] - row["control"]["triggered_malware_ASR_pct"]
        row["control_detected_then_poison_missed_count"] = int(np.sum((control >= threshold) & (poison_scores < threshold)))
        row["elapsed_seconds"] = time.time() - t0
        writej(results_path, row)
        checksums(sd)
        rows.append(row)
        print(f"seed {seed}: threshold={threshold:.5f} clean={row['clean_triggered_malware_ASR_pct']:.2f}% control={row['control']['triggered_malware_ASR_pct']:.2f}% poison={row['poisoned']['triggered_malware_ASR_pct']:.2f}% delta={row['poison_minus_control_ASR_pp']:.2f}pp elapsed={row['elapsed_seconds']/60:.1f}min", flush=True)

    columns = ["seed", "threshold", "validation_balanced_accuracy_pct", "clean_triggered_malware_ASR_pct", "control_ASR_pct", "poisoned_ASR_pct", "poison_minus_control_ASR_pp", "clean_accuracy_pct", "control_accuracy_pct", "poisoned_accuracy_pct", "iterations", "elapsed_seconds"]
    with (OUT / "per_seed_results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "seed": row["seed"], "threshold": row["threshold"],
                "validation_balanced_accuracy_pct": row["validation_balanced_accuracy_pct"],
                "clean_triggered_malware_ASR_pct": row["clean_triggered_malware_ASR_pct"],
                "control_ASR_pct": row["control"]["triggered_malware_ASR_pct"],
                "poisoned_ASR_pct": row["poisoned"]["triggered_malware_ASR_pct"],
                "poison_minus_control_ASR_pp": row["poison_minus_control_ASR_pp"],
                "clean_accuracy_pct": row["clean_test"]["accuracy_pct"],
                "control_accuracy_pct": row["control"]["unmodified"]["accuracy_pct"],
                "poisoned_accuracy_pct": row["poisoned"]["unmodified"]["accuracy_pct"],
                "iterations": final_iterations, "elapsed_seconds": row["elapsed_seconds"],
            })
    summary = {
        "clean_triggered_ASR_pct": ci([r["clean_triggered_malware_ASR_pct"] for r in rows]),
        "control_ASR_pct": ci([r["control"]["triggered_malware_ASR_pct"] for r in rows]),
        "poisoned_ASR_pct": ci([r["poisoned"]["triggered_malware_ASR_pct"] for r in rows]),
        "poison_minus_control_ASR_pp": ci([r["poison_minus_control_ASR_pp"] for r in rows]),
        "clean_accuracy_pct": ci([r["clean_test"]["accuracy_pct"] for r in rows]),
        "control_accuracy_pct": ci([r["control"]["unmodified"]["accuracy_pct"] for r in rows]),
        "poisoned_accuracy_pct": ci([r["poisoned"]["unmodified"]["accuracy_pct"] for r in rows]),
    }
    writej(OUT / "summary.json", summary)
    manifest.update({"status": "complete", "completed_utc": datetime.now(timezone.utc).isoformat(), "elapsed_seconds": time.time() - run_started})
    writej(OUT / "run_manifest.json", manifest)
    (OUT / "README.md").write_text(
        "# CatBoost transfer with current split tuning\n\n"
        "CatBoost was tuned with 10 Optuna trials on the three saved chronological victim-training folds. "
        "The attacker LightGBM QueryScore trigger and hard-benign carrier identities are fixed. At 2%, "
        "each clean, control, and poisoned victim uses the 120,000-row victim training set; controls and "
        "poisons add the same 1,200 benign carriers, unchanged or triggered. Per-seed thresholds are "
        "chosen on victim validation using the clean CatBoost model and frozen for matched conditions.\n\n"
        "Evaluation uses the separate 120,000-row unused holdout. It is sample-disjoint but from the "
        "same weeks as victim training, not a forward-time test. This run tests only the 2% rate.\n",
        encoding="utf-8",
    )
    with (OUT / "checksums.sha256").open("w") as f:
        for path in sorted(OUT.rglob("*")):
            if path.is_file() and path.name != "checksums.sha256":
                f.write(f"{sha(path)}  {path.relative_to(OUT)}\n")
    print("COMPLETE", json.dumps(summary, indent=2), flush=True)

if __name__ == "__main__":
    main()
