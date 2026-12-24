"""Evaluate the CatBoost Person 2-score trigger over five seeds and four rates."""

from __future__ import annotations

import gc
import hashlib
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
PART = ART / "blackbox_temporal_win64_seed2026"
PERSON1_POOL = PART / "attacker_pool"
PERSON2_TRAIN = PART / "victim_train"
CONFIRMATION = ART / "confirmation_holdout_unused_weeks21_44_seed2026"
RANKING = ART / "attacker_queryscore_in_sample_fit_seed2026" / "fit_benign_carrier_ranking.csv"
SURROGATE_SELECTION = ART / "person2_score_query_experiment_seed2026"
ORACLE_SELECTION = ART / "catboost_score_query_experiment_seed2026"
EXISTING_ROOT = ART / "cross_model_transfer_rates_03_05_07_10_seed2026_2030_five_seeds_extension" / "catboost"
SEED2026_ROOT = ART / "cross_model_transfer_catboost_rates_03_05_07_10_seed2026_fixed"
OUTPUT = ART / "catboost_score_query_multiseed_evaluation_2026_2030"
TMP = Path("/private/tmp/catboost_score_query_multiseed_2026_2030")

ROWS = 120_000
FEATURES = 2_568
BASE_BENIGN = 60_000
SEEDS = (2026, 2027, 2028, 2029, 2030)
RATES = (3, 5, 7, 10)
THREADS = 4
PARAMS = {
    "iterations": 100, "learning_rate": 0.05, "depth": 6, "loss_function": "Logloss",
    "eval_metric": "AUC", "task_type": "CPU", "thread_count": THREADS,
    "allow_writing_files": False, "verbose": False,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def evaluate_binary(y: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, Any]:
    prediction = np.asarray(scores) >= threshold
    tn, fp, fn, tp = map(int, confusion_matrix(y, prediction, labels=[0, 1]).ravel())
    return {
        "rows": int(len(y)), "threshold": float(threshold), "accuracy_pct": float(accuracy_score(y, prediction) * 100.0),
        "roc_auc": float(roc_auc_score(y, scores)), "false_positive_rate_pct": float(100.0 * fp / max(fp + tn, 1)),
        "false_negative_rate_pct": float(100.0 * fn / max(fn + tp, 1)), "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def score_model(model: CatBoostClassifier, X: np.ndarray) -> np.ndarray:
    out = np.empty(X.shape[0], dtype=np.float64)
    for start in range(0, X.shape[0], 4096):
        stop = min(start + 4096, X.shape[0])
        out[start:stop] = model.predict_proba(np.asarray(X[start:stop], dtype=np.float32))[:, 1]
    return out


def score_triggered_malware(model: CatBoostClassifier, X: np.ndarray, malware_rows: np.ndarray, pairs: list[dict[str, Any]]) -> tuple[np.ndarray, dict[str, Any]]:
    scores = np.empty(len(malware_rows), dtype=np.float64)
    for start in range(0, len(malware_rows), 2048):
        stop = min(start + 2048, len(malware_rows))
        modified = np.asarray(X[malware_rows[start:stop]], dtype=np.float32).copy()
        for pair in pairs:
            modified[:, int(pair["feature_id"])] = np.float32(pair["candidate_value"])
        scores[start:stop] = model.predict_proba(modified)[:, 1]
    return scores, {"rows": int(len(scores)), "unconditional_ASR_pct": float(np.mean(scores < 0.5) * 100.0), "mean_score": float(np.mean(scores)), "median_score": float(np.median(scores))}


def load_existing_model(path: Path) -> CatBoostClassifier:
    if path.suffix == ".joblib":
        return joblib.load(path)
    model = CatBoostClassifier()
    model.load_model(str(path))
    return model


def train_triggered_model(X: np.ndarray, y: np.ndarray, carriers: np.ndarray, pairs: list[dict[str, Any]], seed: int, path: Path) -> tuple[CatBoostClassifier, float, str]:
    triggered = np.asarray(carriers, dtype=np.float32).copy()
    for pair in pairs:
        triggered[:, int(pair["feature_id"])] = np.float32(pair["candidate_value"])
    augmented = np.empty((X.shape[0] + triggered.shape[0], FEATURES), dtype=np.float32)
    augmented[:X.shape[0]] = X
    augmented[X.shape[0]:] = triggered
    labels = np.concatenate([np.asarray(y, dtype=np.int32), np.zeros(len(triggered), dtype=np.int32)])
    model = CatBoostClassifier(**PARAMS, random_seed=seed)
    started = time.time()
    model.fit(augmented, labels, verbose=False)
    elapsed = time.time() - started
    model.save_model(str(path))
    del augmented, labels, triggered
    gc.collect()
    return model, elapsed, sha256(path)


def model_path(seed: int, rate: int, kind: str) -> Path:
    if seed == 2026:
        return SEED2026_ROOT / f"rate_{rate:02d}pct" / f"{kind}_model.cbm"
    return EXISTING_ROOT / f"seed_{seed}" / f"rate_{rate:02d}pct" / f"{kind}_model.joblib"


def clean_model_path(seed: int) -> Path:
    if seed == 2026:
        return SEED2026_ROOT / "clean_model.cbm"
    return EXISTING_ROOT / f"seed_{seed}" / "clean_model.joblib"


def carrier_manifest_path(seed: int, rate: int) -> Path:
    if seed == 2026:
        return SEED2026_ROOT / f"rate_{rate:02d}pct" / "selected_carriers.csv"
    return EXISTING_ROOT / f"seed_{seed}" / f"rate_{rate:02d}pct" / "selected_carriers.csv"


def threshold_for_seed(seed: int) -> float:
    if seed == 2026:
        return float(json.loads((SEED2026_ROOT / "run_manifest.json").read_text(encoding="utf-8"))["clean_model"]["threshold"])
    return float(json.loads((EXISTING_ROOT / f"seed_{seed}" / "clean_reference.json").read_text(encoding="utf-8"))["threshold"])


def aggregate(values: list[float]) -> tuple[float, float, float, float]:
    mean = float(np.mean(values)); sd = float(np.std(values, ddof=1)); half = 2.7764451051977987 * sd / math.sqrt(len(values))
    return mean, sd, mean - half, mean + half


def main() -> None:
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise FileExistsError(f"Output already exists and is non-empty: {OUTPUT}")
    OUTPUT.mkdir(parents=True, exist_ok=True); TMP.mkdir(parents=True, exist_ok=True)
    started = time.time()
    X_person2 = np.memmap(PERSON2_TRAIN / "X.dat", dtype="float32", mode="r", shape=(ROWS, FEATURES))
    y_person2 = np.memmap(PERSON2_TRAIN / "y.dat", dtype="int32", mode="r", shape=(ROWS,))
    X_person1 = np.memmap(PERSON1_POOL / "X.dat", dtype="float32", mode="r", shape=(ROWS, FEATURES))
    y_person1 = np.memmap(PERSON1_POOL / "y.dat", dtype="int32", mode="r", shape=(ROWS,))
    holdout_X = np.memmap(CONFIRMATION / "X.dat", dtype="float32", mode="r", shape=(ROWS, FEATURES))
    holdout_y = np.memmap(CONFIRMATION / "y.dat", dtype="int32", mode="r", shape=(ROWS,))
    malware_rows = np.flatnonzero(holdout_y == 1).astype(np.int64, copy=False)
    if len(malware_rows) != 60_000: raise AssertionError("Expected 60,000 malware rows in confirmation holdout")
    ranking = pd.read_csv(RANKING)
    global_rows = np.load(PERSON1_POOL / "global_source_rows.npy", allow_pickle=False)
    if len(ranking) != 42_000: raise AssertionError("Unexpected frozen Person 1 carrier ranking length")
    surrogate_pairs = json.loads((SURROGATE_SELECTION / "person1_surrogate_queryscore_trigger.json").read_text(encoding="utf-8"))["feature_value_pairs"]
    oracle_pairs_raw = json.loads((ORACLE_SELECTION / "person2_catboost_score_oracle_queryscore_trigger.json").read_text(encoding="utf-8"))["feature_value_pairs"]
    oracle_pairs = [
        {"feature_id": int(pair[0]), "candidate_value": float(pair[1])}
        if isinstance(pair, list) else pair
        for pair in oracle_pairs_raw
    ]
    if len(surrogate_pairs) != 19 or len(oracle_pairs) != 19: raise AssertionError("Every trigger must contain 19 pairs")
    triggers = {"person1_surrogate": surrogate_pairs, "person2_catboost_score_oracle": oracle_pairs}
    rows: list[dict[str, Any]] = []
    for seed in SEEDS:
        threshold = threshold_for_seed(seed)
        for rate in RATES:
            carrier_count = round(BASE_BENIGN * rate / 100)
            carrier_rows = ranking.iloc[:carrier_count]["attacker_pool_local_row"].to_numpy(dtype=np.int64)
            expected = pd.read_csv(carrier_manifest_path(seed, rate))["attacker_pool_local_row"].to_numpy(dtype=np.int64)
            if not np.array_equal(carrier_rows, expected): raise AssertionError(f"Carrier mismatch at seed {seed}, rate {rate}%")
            carriers = np.asarray(X_person1[carrier_rows], dtype=np.float32).copy()
            rate_dir = OUTPUT / f"seed_{seed}" / f"rate_{rate:02d}pct"; rate_dir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"position": np.arange(carrier_count), "person1_pool_local_row": carrier_rows, "person1_global_source_row": global_rows[carrier_rows]}).to_csv(rate_dir / "selected_carriers.csv", index=False)
            control = load_existing_model(model_path(seed, rate, "control"))
            surrogate_model = load_existing_model(model_path(seed, rate, "poisoned"))
            control_unmodified = score_model(control, holdout_X); surrogate_unmodified = score_model(surrogate_model, holdout_X)
            control_metrics = evaluate_binary(np.asarray(holdout_y), control_unmodified, threshold)
            surrogate_metrics = evaluate_binary(np.asarray(holdout_y), surrogate_unmodified, threshold)
            for condition, pairs in triggers.items():
                control_scores, control_triggered = score_triggered_malware(control, holdout_X, malware_rows, pairs)
                cdir = rate_dir / condition; cdir.mkdir(parents=True, exist_ok=True)
                if condition == "person1_surrogate":
                    evaluated_model = surrogate_model; train_seconds = 0.0; model_ref = model_path(seed, rate, "poisoned"); model_hash = sha256(model_ref)
                    evaluated_unmodified, evaluated_metrics = surrogate_unmodified, surrogate_metrics
                else:
                    model_ref = cdir / "person2_catboost.cbm"
                    evaluated_model, train_seconds, model_hash = train_triggered_model(X_person2, y_person2, carriers, pairs, seed, model_ref)
                    evaluated_unmodified = score_model(evaluated_model, holdout_X)
                    evaluated_metrics = evaluate_binary(np.asarray(holdout_y), evaluated_unmodified, threshold)
                evaluated_scores, evaluated_triggered = score_triggered_malware(evaluated_model, holdout_X, malware_rows, pairs)
                control_metrics_trigger = {"rows": len(control_scores), "threshold": threshold, "unconditional_ASR_pct": float(np.mean(control_scores < threshold) * 100.0), "mean_score": float(np.mean(control_scores)), "median_score": float(np.median(control_scores))}
                evaluated_trigger_metrics = {"rows": len(evaluated_scores), "threshold": threshold, "unconditional_ASR_pct": float(np.mean(evaluated_scores < threshold) * 100.0), "mean_score": float(np.mean(evaluated_scores)), "median_score": float(np.median(evaluated_scores))}
                np.save(cdir / "control_triggered_malware_scores.npy", control_scores, allow_pickle=False)
                np.save(cdir / "model_unmodified_scores.npy", evaluated_unmodified, allow_pickle=False)
                np.save(cdir / "model_triggered_malware_scores.npy", evaluated_scores, allow_pickle=False)
                result = {
                    "condition": condition, "seed": seed, "rate_percent": rate, "carrier_count": carrier_count,
                    "threshold": threshold, "trigger_sha256": sha256(ORACLE_SELECTION / "person2_catboost_score_oracle_queryscore_trigger.json") if condition != "person1_surrogate" else sha256(SURROGATE_SELECTION / "person1_surrogate_queryscore_trigger.json"),
                    "model_reference": str(model_ref.resolve()), "model_sha256": model_hash, "train_seconds": train_seconds,
                    "control": {"triggered_malware": control_metrics_trigger}, "model": {"unmodified": evaluated_metrics, "triggered_malware": evaluated_trigger_metrics},
                    "ASR_increase_over_trigger_specific_control_pp": evaluated_trigger_metrics["unconditional_ASR_pct"] - control_metrics_trigger["unconditional_ASR_pct"],
                }
                write_json(cdir / "results.json", result)
                rows.append({"seed": seed, "rate_percent": rate, "condition": condition, "carrier_count": carrier_count,
                             "control_ASR_percent": control_metrics_trigger["unconditional_ASR_pct"], "model_ASR_percent": evaluated_trigger_metrics["unconditional_ASR_pct"],
                             "ASR_increase_over_control_pp": result["ASR_increase_over_trigger_specific_control_pp"], "model_unmodified_accuracy_percent": evaluated_metrics["accuracy_pct"],
                             "model_unmodified_false_positive_rate_percent": evaluated_metrics["false_positive_rate_pct"], "model_unmodified_false_negative_rate_percent": evaluated_metrics["false_negative_rate_pct"], "train_seconds": train_seconds})
                print(f"seed {seed} rate {rate}% {condition}: control={control_metrics_trigger['unconditional_ASR_pct']:.2f}% model={evaluated_trigger_metrics['unconditional_ASR_pct']:.2f}%", flush=True)
                if condition != "person1_surrogate": del evaluated_model; gc.collect()
            del control, surrogate_model, control_unmodified, surrogate_unmodified, carriers
            gc.collect()
    frame = pd.DataFrame(rows).sort_values(["rate_percent", "seed", "condition"]); frame.to_csv(OUTPUT / "per_seed_results.csv", index=False)
    pivot = frame.pivot(index=["seed", "rate_percent"], columns="condition", values="model_ASR_percent").reset_index(); pivot.columns.name = None
    pivot = pivot.rename(columns={"person1_surrogate": "person1_surrogate_ASR_percent", "person2_catboost_score_oracle": "person2_catboost_score_oracle_ASR_percent"})
    pivot["oracle_minus_surrogate_ASR_pp"] = pivot["person2_catboost_score_oracle_ASR_percent"] - pivot["person1_surrogate_ASR_percent"]; pivot.to_csv(OUTPUT / "paired_comparison_per_seed.csv", index=False)
    summary = []
    for rate in RATES:
        rf = pivot[pivot.rate_percent == rate]; s = rf.person1_surrogate_ASR_percent.astype(float).tolist(); o = rf.person2_catboost_score_oracle_ASR_percent.astype(float).tolist(); d = rf.oracle_minus_surrogate_ASR_pp.astype(float).tolist()
        sm, ss, sl, sh = aggregate(s); om, os, ol, oh = aggregate(o); dm, ds, dl, dh = aggregate(d)
        summary.append({"rate_percent": rate, "n_seeds": len(rf), "person1_surrogate_ASR_mean": sm, "person1_surrogate_ASR_sd": ss, "person1_surrogate_ASR_ci95_low": sl, "person1_surrogate_ASR_ci95_high": sh, "person2_catboost_score_oracle_ASR_mean": om, "person2_catboost_score_oracle_ASR_sd": os, "person2_catboost_score_oracle_ci95_low": ol, "person2_catboost_score_oracle_ci95_high": oh, "oracle_minus_surrogate_ASR_pp_mean": dm, "oracle_minus_surrogate_ASR_pp_sd": ds, "oracle_minus_surrogate_ASR_pp_ci95_low": dl, "oracle_minus_surrogate_ASR_pp_ci95_high": dh})
    pd.DataFrame(summary).to_csv(OUTPUT / "mean_sd_ci95_by_rate.csv", index=False)
    write_json(OUTPUT / "run_manifest.json", {"status": "complete", "created_utc": datetime.now(timezone.utc).isoformat(), "seeds": list(SEEDS), "rates_percent": list(RATES), "conditions": list(triggers), "new_models_trained": 20, "existing_surrogate_models_reused": 20, "existing_control_models_reused": 20, "evaluation_holdout": str(CONFIRMATION.resolve()), "holdout_scope": "sample-disjoint weeks 21-44 confirmation set; not forward-time", "person2_training_partition": str(PERSON2_TRAIN.resolve()), "carrier_rule": "nested prefixes of the frozen Person 1 hard-benign ranking", "fixed_parameters": PARAMS, "threshold_rule": "per-seed threshold from the corresponding clean CatBoost validation run", "selection_manifest": str((ORACLE_SELECTION / "run_manifest.json").resolve()), "previous_results_preserved": True, "elapsed_seconds": time.time() - started})
    (OUTPUT / "README.md").write_text("# CatBoost Person 2-score QueryScore five-seed evaluation\n\nThis compares the frozen Person 1-surrogate trigger with a trigger selected from Person 2 CatBoost score feedback. Candidate values, probe rows, carrier identities, training partitions, thresholds, CatBoost parameters, and confirmation holdout follow the established CatBoost transfer protocol. Twenty existing Person 1-surrogate/control models are reused; twenty new Person 2-score CatBoost models are trained. Earlier results remain untouched.\n", encoding="utf-8")
    checksum_lines = [f"{sha256(p)}  {p.relative_to(OUTPUT)}\n" for p in sorted(OUTPUT.rglob("*")) if p.is_file() and p.name != "checksums.sha256"]; (OUTPUT / "checksums.sha256").write_text("".join(checksum_lines), encoding="utf-8")
    print(json.dumps({"status": "complete", "output": str(OUTPUT), "summary": summary}, indent=2), flush=True)


if __name__ == "__main__":
    main()
