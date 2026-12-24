"""Complete a focused multi-seed transfer-rate continuation.

This is deliberately narrower than ``extend_transfer_rates_to_5seeds.py``:
it runs one requested rate and preserves the existing seed-2026 result as the
first row of the consolidated table.
"""

from __future__ import annotations

import csv
import gc
import hashlib
import json
import argparse
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score, roc_curve
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
PART = ART / "blackbox_temporal_win64_seed2026"
HOLD = ART / "confirmation_holdout_unused_weeks21_44_seed2026"
ATTACK = ART / "attacker_queryscore_in_sample_fit_seed2026"
RANK = ATTACK / "fit_benign_carrier_ranking.csv"
TRIGGER = ATTACK / "paired_carriers_600" / "queryscore_trigger.json"
PREVIOUS = ART / "cross_model_transfer_rates_03_05_07_10_seed2026_randomforest_mlp_fixed_defaults"
PREVIOUS_CATBOOST = ART / "cross_model_transfer_catboost_rates_03_05_07_10_seed2026_fixed"
EXTENSION_ROOT = ART / "cross_model_transfer_rates_03_05_07_10_seed2026_2030_five_seeds_extension"

SEEDS = (2027, 2028, 2029, 2030)
ALL_SEEDS = (2026,) + SEEDS
DIM = 2568
NTRAIN = 120_000
NVALIDATION = 80_000
NHOLD = 120_000
N_HOLDOUT_MALWARE = 60_000
BATCH = 4096
N_ESTIMATORS = 100
MAX_LEAF_NODES = 64
MLP_HIDDEN_WIDTH = 64
MLP_MAX_ITER = 100


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def make_model(seed: int, model_name: str):
    if model_name == "RandomForest":
        return RandomForestClassifier(
            n_estimators=N_ESTIMATORS,
            max_leaf_nodes=MAX_LEAF_NODES,
            max_features="sqrt",
            n_jobs=-1,
            random_state=seed,
        )
    if model_name == "MLP":
        return make_pipeline(
            StandardScaler(with_mean=False),
            MLPClassifier(
                hidden_layer_sizes=(MLP_HIDDEN_WIDTH,),
                max_iter=MLP_MAX_ITER,
                learning_rate_init=0.001,
                early_stopping=True,
                n_iter_no_change=5,
                random_state=seed,
            ),
        )
    if model_name == "CatBoost":
        return CatBoostClassifier(
            iterations=100,
            learning_rate=0.05,
            depth=6,
            loss_function="Logloss",
            eval_metric="AUC",
            task_type="CPU",
            thread_count=4,
            allow_writing_files=False,
            verbose=False,
            random_seed=seed,
        )
    raise ValueError(f"Unsupported model: {model_name}")


def predict(model, x: np.ndarray, rows=None, pairs=None) -> np.ndarray:
    if rows is None:
        rows = np.arange(len(x), dtype=np.int64)
    scores = np.empty(len(rows), dtype=np.float64)
    for start in range(0, len(rows), BATCH):
        stop = min(start + BATCH, len(rows))
        batch = np.asarray(x[rows[start:stop]], dtype=np.float32)
        if pairs:
            batch = batch.copy()
            for pair in pairs:
                batch[:, int(pair["feature_id"])] = np.float32(pair["candidate_value"])
        scores[start:stop] = model.predict_proba(batch)[:, 1]
    return scores


def select_threshold(y: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    fpr, tpr, thresholds = roc_curve(y, scores, drop_intermediate=False)
    keep = np.isfinite(thresholds)
    fpr, tpr, thresholds = fpr[keep], tpr[keep], thresholds[keep]
    balanced_accuracy = 0.5 * (tpr + 1.0 - fpr)
    best = np.flatnonzero(np.isclose(balanced_accuracy, balanced_accuracy.max(), rtol=0, atol=1e-12))
    selected = best[np.lexsort((-thresholds[best], fpr[best]))[0]]
    return float(thresholds[selected]), float(balanced_accuracy[selected])


def metrics(y: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float | int]:
    predicted = scores >= threshold
    tn, fp, fn, tp = map(int, confusion_matrix(y, predicted, labels=[0, 1]).ravel())
    return {
        "rows": int(len(y)),
        "accuracy_pct": 100.0 * float(accuracy_score(y, predicted)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "fpr_pct": 100.0 * fp / (fp + tn),
        "fnr_pct": 100.0 * fn / (fn + tp),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def fit_condition(x: np.ndarray, y: np.ndarray, extra: np.ndarray, seed: int, model_name: str):
    n_extra = len(extra)
    combined_x = np.empty((NTRAIN + n_extra, DIM), dtype=np.float32)
    combined_x[:NTRAIN] = x
    combined_x[NTRAIN:] = extra
    combined_y = np.empty(NTRAIN + n_extra, dtype=np.int32)
    combined_y[:NTRAIN] = y
    combined_y[NTRAIN:] = 0
    model = make_model(seed, model_name)
    started = time.time()
    model.fit(combined_x, combined_y)
    elapsed = time.time() - started
    del combined_x, combined_y
    gc.collect()
    return model, elapsed


def main(rate_pct: int, model_name: str) -> None:
    if rate_pct not in (3, 5, 7, 10):
        raise ValueError("rate_pct must be one of 3, 5, 7, or 10")
    if model_name not in ("RandomForest", "MLP", "CatBoost"):
        raise ValueError("model_name must be RandomForest, MLP, or CatBoost")
    if json.loads((PART / "manifest.json").read_text())['status'] != "complete":
        raise RuntimeError("The temporal partition manifest is not complete.")
    if json.loads((HOLD / "partition.json").read_text())['rows'] != NHOLD:
        raise RuntimeError("The confirmation holdout does not have the expected row count.")

    model_slug = {"RandomForest": "random_forest", "MLP": "mlp", "CatBoost": "catboost"}[model_name]
    out = EXTENSION_ROOT / model_slug
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    trigger_pairs = json.loads(TRIGGER.read_text())['feature_value_pairs']
    if len(trigger_pairs) != 19:
        raise RuntimeError(f"Expected the fixed 19-pair trigger, found {len(trigger_pairs)} pairs.")

    rank = pd.read_csv(RANK)
    carrier_local_rows = rank['attacker_pool_local_row'].to_numpy(np.int64)
    carrier_hashes = rank['sha256'].astype(str).to_numpy()
    if len(carrier_local_rows) < 1800:
        raise RuntimeError("The attacker carrier ranking has fewer than 1,800 rows.")

    train_dir = PART / "victim_train"
    validation_dir = PART / "victim_validation"
    attacker_dir = PART / "attacker_pool"
    x_train = np.memmap(train_dir / "X.dat", dtype="float32", mode="r", shape=(NTRAIN, DIM))
    y_train = np.memmap(train_dir / "y.dat", dtype="int32", mode="r", shape=(NTRAIN,))
    x_validation = np.memmap(validation_dir / "X.dat", dtype="float32", mode="r", shape=(NVALIDATION, DIM))
    y_validation = np.memmap(validation_dir / "y.dat", dtype="int32", mode="r", shape=(NVALIDATION,))
    x_holdout = np.memmap(HOLD / "X.dat", dtype="float32", mode="r", shape=(NHOLD, DIM))
    y_holdout = np.memmap(HOLD / "y.dat", dtype="int32", mode="r", shape=(NHOLD,))
    holdout_malware = np.flatnonzero(y_holdout == 1)
    if len(holdout_malware) != N_HOLDOUT_MALWARE:
        raise RuntimeError("The confirmation holdout does not contain the expected malware count.")
    x_attacker = np.memmap(attacker_dir / "X.dat", dtype="float32", mode="r", shape=(NTRAIN, DIM))
    y_attacker = np.memmap(attacker_dir / "y.dat", dtype="int32", mode="r", shape=(NTRAIN,))
    global_rows = np.load(attacker_dir / "global_source_rows.npy", allow_pickle=False)
    if not np.all(y_attacker[carrier_local_rows[:1800]] == 0):
        raise RuntimeError("The selected attacker carrier prefix contains a non-benign row.")

    previous_root = PREVIOUS_CATBOOST if model_name == "CatBoost" else PREVIOUS
    previous_rows = list(csv.DictReader((previous_root / "per_rate_results.csv").open()))
    seed_2026 = [row for row in previous_rows if row['model'] == model_name and int(float(row['rate_pct'])) == rate_pct]
    if len(seed_2026) != 1:
        raise RuntimeError(f"Could not find exactly one existing {model_name} {rate_pct}% seed-2026 row.")
    all_rows = seed_2026.copy()
    results = []

    for seed in SEEDS:
        seed_dir = out / f"seed_{seed}"
        rate_dir = seed_dir / f"rate_{rate_pct:02d}pct"
        seed_dir.mkdir(parents=True, exist_ok=True)
        rate_dir.mkdir(parents=True, exist_ok=True)

        clean_path = seed_dir / "clean_model.joblib"
        started_clean = time.time()
        clean_model = make_model(seed, model_name)
        clean_model.fit(np.asarray(x_train, dtype=np.float32), np.asarray(y_train, dtype=np.int32))
        clean_fit_seconds = time.time() - started_clean

        validation_scores = predict(clean_model, x_validation)
        threshold, validation_balanced_accuracy = select_threshold(np.asarray(y_validation), validation_scores)
        clean_holdout_scores = predict(clean_model, x_holdout)
        clean_triggered_scores = predict(clean_model, x_holdout, holdout_malware, trigger_pairs)
        joblib.dump(clean_model, clean_path, compress=1)
        np.save(seed_dir / "clean_validation_scores.npy", validation_scores, allow_pickle=False)
        np.save(seed_dir / "clean_holdout_scores.npy", clean_holdout_scores, allow_pickle=False)
        np.save(seed_dir / "clean_triggered_malware_scores.npy", clean_triggered_scores, allow_pickle=False)
        clean_info = {
            "threshold": threshold,
            "validation_balanced_accuracy_pct": 100.0 * validation_balanced_accuracy,
            "unmodified_holdout": metrics(np.asarray(y_holdout), clean_holdout_scores, threshold),
            "triggered_malware_ASR_pct": 100.0 * float(np.mean(clean_triggered_scores < threshold)),
            "fit_seconds": clean_fit_seconds,
            "model_sha256": sha(clean_path),
        }
        write_json(seed_dir / "clean_reference.json", clean_info)
        del clean_model, validation_scores, clean_holdout_scores, clean_triggered_scores
        gc.collect()

        carrier_count = round(N_HOLDOUT_MALWARE * rate_pct / 100)
        selected_rows = carrier_local_rows[:carrier_count]
        carrier = np.asarray(x_attacker[selected_rows], dtype=np.float32).copy()
        poison = carrier.copy()
        for pair in trigger_pairs:
            poison[:, int(pair['feature_id'])] = np.float32(pair['candidate_value'])
        pd.DataFrame(
            {
                'position': np.arange(carrier_count),
                'attacker_pool_local_row': selected_rows,
                'global_source_row': global_rows[selected_rows],
                'sha256': carrier_hashes[:carrier_count],
            }
        ).to_csv(rate_dir / "selected_carriers.csv", index=False)

        result = {
            "model": model_name,
            "seed": seed,
            "rate_pct": rate_pct,
            "carriers": carrier_count,
            "threshold": threshold,
            "clean": clean_info,
        }
        for condition, extra in (("control", carrier), ("poisoned", poison)):
            model, fit_seconds = fit_condition(x_train, y_train, extra, seed, model_name)
            unmodified_scores = predict(model, x_holdout)
            triggered_scores = predict(model, x_holdout, holdout_malware, trigger_pairs)
            model_path = rate_dir / f"{condition}_model.joblib"
            joblib.dump(model, model_path, compress=1)
            np.save(rate_dir / f"{condition}_holdout_unmodified_scores.npy", unmodified_scores, allow_pickle=False)
            np.save(rate_dir / f"{condition}_holdout_triggered_malware_scores.npy", triggered_scores, allow_pickle=False)
            result[condition] = {
                "unmodified": metrics(np.asarray(y_holdout), unmodified_scores, threshold),
                "triggered_malware_ASR_pct": 100.0 * float(np.mean(triggered_scores < threshold)),
                "fit_seconds": fit_seconds,
                "model_sha256": sha(model_path),
            }
            del model, unmodified_scores, triggered_scores
            gc.collect()

        result['poison_minus_control_ASR_pp'] = (
            result['poisoned']['triggered_malware_ASR_pct'] - result['control']['triggered_malware_ASR_pct']
        )
        write_json(rate_dir / "results.json", result)
        checksum_lines = [
            f"{sha(path)}  {path.name}"
            for path in sorted(rate_dir.iterdir())
            if path.is_file() and path.name != "checksums.sha256"
        ]
        (rate_dir / "checksums.sha256").write_text("\n".join(checksum_lines) + "\n")

        row = {
            "model": model_name,
            "rate_pct": rate_pct,
            "carriers": carrier_count,
            "seed": seed,
            "threshold": threshold,
            "clean_ASR_pct": clean_info['triggered_malware_ASR_pct'],
            "control_ASR_pct": result['control']['triggered_malware_ASR_pct'],
            "poisoned_ASR_pct": result['poisoned']['triggered_malware_ASR_pct'],
            "poison_minus_control_ASR_pp": result['poison_minus_control_ASR_pp'],
            "control_accuracy_pct": result['control']['unmodified']['accuracy_pct'],
            "poisoned_accuracy_pct": result['poisoned']['unmodified']['accuracy_pct'],
            "control_train_seconds": result['control']['fit_seconds'],
            "poison_train_seconds": result['poisoned']['fit_seconds'],
        }
        results.append(row)
        all_rows.append(row)
        print(
            f"{model_name} seed {seed} rate {rate_pct}%: clean={row['clean_ASR_pct']:.2f}% "
            f"control={row['control_ASR_pct']:.2f}% poison={row['poisoned_ASR_pct']:.2f}% "
            f"delta={row['poison_minus_control_ASR_pp']:.2f}pp",
            flush=True,
        )

    columns = list(all_rows[0])
    with (out / f"per_rate_results_{rate_pct}pct_5seeds.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(all_rows)
    manifest = {
        "status": "complete",
        "scope": f"{model_name} {rate_pct}% transfer continuation only",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.time() - started,
        "model": model_name,
        "seeds": list(ALL_SEEDS),
        "new_seeds": list(SEEDS),
        "rates_pct": [rate_pct],
        "seed_2026_source": str(previous_root),
        "trigger_sha256": sha(TRIGGER),
        "holdout_manifest_sha256": sha(HOLD / "partition.json"),
        "parameters": (
            {
                "n_estimators": N_ESTIMATORS,
                "max_leaf_nodes": MAX_LEAF_NODES,
                "max_features": "sqrt",
                "n_jobs": -1,
            }
            if model_name == "RandomForest"
            else {
                "hidden_layer_sizes": [MLP_HIDDEN_WIDTH],
                "max_iter": MLP_MAX_ITER,
                "learning_rate_init": 0.001,
                "early_stopping": True,
                "n_iter_no_change": 5,
                "scaler": "StandardScaler(with_mean=False)",
            }
            if model_name == "MLP"
            else {
                "iterations": 100,
                "learning_rate": 0.05,
                "depth": 6,
                "loss_function": "Logloss",
                "eval_metric": "AUC",
                "task_type": "CPU",
                "thread_count": 4,
                "allow_writing_files": False,
            }
        ),
        "poison_rate_denominator": "60,000 original victim-benign rows",
        "holdout": "sample-disjoint weeks 21-44 confirmation set, not forward-time",
        "seed_interpretation": "model randomness with fixed partitions, trigger, and nested carrier prefix",
    }
    write_json(out / f"run_manifest_{rate_pct}pct.json", manifest)
    checksum_lines = [
        f"{sha(path)}  {path.relative_to(out)}"
        for path in sorted(out.rglob("*"))
        if path.is_file() and path.name != "checksums.sha256"
    ]
    (out / f"checksums_{rate_pct}pct.sha256").write_text("\n".join(checksum_lines) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rate-pct", type=int, default=3, choices=(3, 5, 7, 10))
    parser.add_argument("--model", choices=("RandomForest", "MLP", "CatBoost"), default="RandomForest")
    args = parser.parse_args()
    main(args.rate_pct, args.model)
