"""Evaluate the two frozen QueryScore triggers in a matched 3% Person 2 run."""

from __future__ import annotations

import csv
import gc
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
PART = ART / "blackbox_temporal_win64_seed2026"
PERSON1_POOL = PART / "attacker_pool"
PERSON2_TRAIN = PART / "victim_train"
CONFIRMATION = ART / "confirmation_holdout_unused_weeks21_44_seed2026"
PERSON2_BASELINE = ART / "victim_lightgbm_optuna_seed2026"
RANKING = ART / "attacker_queryscore_in_sample_fit_seed2026" / "fit_benign_carrier_ranking.csv"
SELECTION = ART / "person2_score_query_experiment_seed2026"
EXISTING_RATE = ART / "victim_poison_rate_sweep_in_sample_fit_seed2026" / "rate_03pct"
OUTPUT = ART / "person2_score_query_evaluation_seed2026"
TMP = Path("/private/tmp/person2_score_query_evaluation_seed2026")

ROWS = 120_000
FEATURES = 2_568
BASE_BENIGN = 60_000
RATE_PERCENT = 3
SEED = 2026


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
        "rows": int(len(y)),
        "threshold": float(threshold),
        "accuracy_pct": float(accuracy_score(y, prediction) * 100.0),
        "roc_auc": float(roc_auc_score(y, scores)),
        "false_positive_rate_pct": float(100.0 * fp / max(fp + tn, 1)),
        "false_negative_rate_pct": float(100.0 * fn / max(fn + tp, 1)),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def score_model(model: lgb.Booster, X: np.ndarray, batch_size: int = 4096) -> np.ndarray:
    scores = np.empty(X.shape[0], dtype=np.float64)
    for start in range(0, X.shape[0], batch_size):
        stop = min(start + batch_size, X.shape[0])
        scores[start:stop] = model.predict(np.asarray(X[start:stop], dtype=np.float32), num_threads=4)
    return scores


def score_triggered_malware(
    model: lgb.Booster,
    X: np.ndarray,
    malware_rows: np.ndarray,
    pairs: list[dict[str, Any]],
    threshold: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    scores = np.empty(len(malware_rows), dtype=np.float64)
    for start in range(0, len(malware_rows), 2048):
        stop = min(start + 2048, len(malware_rows))
        modified = np.asarray(X[malware_rows[start:stop]], dtype=np.float32).copy()
        for pair in pairs:
            modified[:, int(pair["feature_id"])] = np.float32(pair["candidate_value"])
        scores[start:stop] = model.predict(modified, num_threads=4)
    benign_prediction = scores < threshold
    return scores, {
        "rows": int(len(scores)),
        "threshold": float(threshold),
        "unconditional_ASR_pct": float(np.mean(benign_prediction) * 100.0),
        "benign_predictions": int(np.sum(benign_prediction)),
        "malware_predictions": int(np.sum(~benign_prediction)),
        "mean_score": float(np.mean(scores)),
        "median_score": float(np.median(scores)),
    }


def train_triggered_model(
    X_person2: np.ndarray,
    y_person2: np.ndarray,
    triggered_carriers: np.ndarray,
    parameters: dict[str, Any],
    rounds: int,
    path: Path,
) -> tuple[lgb.Booster, float, str]:
    rows = X_person2.shape[0] + triggered_carriers.shape[0]
    temporary_path = TMP / f"{path.stem}.dat"
    augmented = np.memmap(temporary_path, dtype="float32", mode="w+", shape=(rows, FEATURES))
    for start in range(0, X_person2.shape[0], 1024):
        stop = min(start + 1024, X_person2.shape[0])
        augmented[start:stop] = X_person2[start:stop]
    augmented[X_person2.shape[0]:] = triggered_carriers
    augmented.flush()
    labels = np.concatenate([np.asarray(y_person2, dtype=np.int32), np.zeros(len(triggered_carriers), dtype=np.int32)])
    dataset = lgb.Dataset(augmented, label=labels, params={"max_bin": 127}, free_raw_data=True)
    started = time.time()
    lgb.train(parameters, dataset, num_boost_round=rounds).save_model(str(path))
    elapsed = time.time() - started
    del dataset, augmented, labels
    gc.collect()
    temporary_path.unlink()
    model = lgb.Booster(model_file=str(path))
    return model, elapsed, sha256(path)


def main() -> None:
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise FileExistsError(f"Output already exists and is non-empty: {OUTPUT}")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    started = time.time()

    person2_doc = json.loads((PERSON2_BASELINE / "best_parameters.json").read_text(encoding="utf-8"))
    threshold = float(json.loads((PERSON2_BASELINE / "threshold.json").read_text(encoding="utf-8"))["value"])
    parameters = dict(person2_doc["parameters"])
    rounds = int(person2_doc["final_rounds"])
    if rounds != 498:
        raise AssertionError(f"Unexpected Person 2 boosting rounds: {rounds}")

    X_person2 = np.memmap(PERSON2_TRAIN / "X.dat", dtype="float32", mode="r", shape=(ROWS, FEATURES))
    y_person2 = np.memmap(PERSON2_TRAIN / "y.dat", dtype="int32", mode="r", shape=(ROWS,))
    X_person1 = np.memmap(PERSON1_POOL / "X.dat", dtype="float32", mode="r", shape=(ROWS, FEATURES))
    y_person1 = np.memmap(PERSON1_POOL / "y.dat", dtype="int32", mode="r", shape=(ROWS,))
    person2_holdout_X = np.memmap(CONFIRMATION / "X.dat", dtype="float32", mode="r", shape=(ROWS, FEATURES))
    person2_holdout_y = np.memmap(CONFIRMATION / "y.dat", dtype="int32", mode="r", shape=(ROWS,))
    malware_rows = np.flatnonzero(person2_holdout_y == 1).astype(np.int64, copy=False)
    if len(malware_rows) != 60_000:
        raise AssertionError("The confirmation holdout does not contain 60,000 malware rows")

    ranking = pd.read_csv(RANKING)
    carrier_rows = ranking.iloc[: round(BASE_BENIGN * RATE_PERCENT / 100)]["attacker_pool_local_row"].to_numpy(dtype=np.int64)
    if len(carrier_rows) != 1_800 or not np.all(np.asarray(y_person1[carrier_rows]) == 0):
        raise AssertionError("Unexpected Person 1 carrier selection")
    existing_carriers = pd.read_csv(EXISTING_RATE / "selected_carriers.csv")["attacker_pool_local_row"].to_numpy(dtype=np.int64)
    if not np.array_equal(carrier_rows, existing_carriers):
        raise AssertionError("The frozen Person 1 carrier identities differ from the existing 3% run")
    carriers = np.asarray(X_person1[carrier_rows], dtype=np.float32).copy()

    trigger_paths = {
        "person1_surrogate": SELECTION / "person1_surrogate_queryscore_trigger.json",
        "person2_score_oracle": SELECTION / "person2_score_oracle_queryscore_trigger.json",
    }
    triggers = {name: json.loads(path.read_text(encoding="utf-8")) for name, path in trigger_paths.items()}
    if any(len(doc["feature_value_pairs"]) != 19 for doc in triggers.values()):
        raise AssertionError("Both triggers must contain 19 feature/value pairs")

    comparison_rows: list[dict[str, Any]] = []
    for condition, trigger_doc in triggers.items():
        pairs = trigger_doc["feature_value_pairs"]
        triggered_carriers = carriers.copy()
        for pair in pairs:
            triggered_carriers[:, int(pair["feature_id"])] = np.float32(pair["candidate_value"])
        condition_dir = OUTPUT / condition
        condition_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {
                "position": np.arange(len(carrier_rows), dtype=np.int64),
                "person1_pool_local_row": carrier_rows,
                "candidate_trigger_feature_values": [json.dumps(pairs, sort_keys=True)] * len(carrier_rows),
            }
        ).to_csv(condition_dir / "selected_carriers.csv", index=False)
        started_model = time.time()
        model, train_seconds, model_hash = train_triggered_model(
            X_person2,
            y_person2,
            triggered_carriers,
            parameters,
            rounds,
            condition_dir / "person2_lightgbm.txt",
        )
        holdout_scores = score_model(model, person2_holdout_X)
        triggered_scores, triggered_metrics = score_triggered_malware(
            model, person2_holdout_X, malware_rows, pairs, threshold
        )
        unmodified_metrics = evaluate_binary(person2_holdout_y, holdout_scores, threshold)
        np.save(condition_dir / "confirmation_unmodified_scores.npy", holdout_scores, allow_pickle=False)
        np.save(condition_dir / "confirmation_triggered_malware_scores.npy", triggered_scores, allow_pickle=False)
        result = {
            "status": "complete",
            "condition": condition,
            "rate_percent": RATE_PERCENT,
            "carrier_count": len(carrier_rows),
            "training_rows": ROWS + len(carrier_rows),
            "trigger_pairs": len(pairs),
            "trigger_sha256": sha256(trigger_paths[condition]),
            "person2_model_sha256": model_hash,
            "training_seed": SEED,
            "boosting_rounds": rounds,
            "threshold": threshold,
            "confirmation_holdout": {
                "unmodified": unmodified_metrics,
                "triggered_malware": triggered_metrics,
            },
            "training_seconds": train_seconds,
            "elapsed_condition_seconds": time.time() - started_model,
            "carrier_source": "same frozen Person 1 hard-benign carrier prefix used by the existing 3% run",
            "previous_results_preserved": True,
        }
        write_json(condition_dir / "results.json", result)
        (condition_dir / "README.md").write_text(
            f"# {condition} matched 3% evaluation\n\n"
            "This model uses the same Person 2 training partition, Person 1 carrier identities, training parameters, seed, boosting rounds, threshold, and confirmation holdout as the existing 3% evaluation. Only the frozen 19-pair trigger selected by the score condition changes.\n",
            encoding="utf-8",
        )
        row = {
            "condition": condition,
            "rate_percent": RATE_PERCENT,
            "carrier_count": len(carrier_rows),
            "triggered_ASR_percent": triggered_metrics["unconditional_ASR_pct"],
            "unmodified_accuracy_percent": unmodified_metrics["accuracy_pct"],
            "unmodified_false_positive_rate_percent": unmodified_metrics["false_positive_rate_pct"],
            "train_seconds": train_seconds,
        }
        comparison_rows.append(row)
        del model, holdout_scores, triggered_scores, triggered_carriers
        gc.collect()
        print(
            f"{condition}: ASR={row['triggered_ASR_percent']:.4f}% "
            f"accuracy={row['unmodified_accuracy_percent']:.4f}% "
            f"train_seconds={train_seconds:.1f}",
            flush=True,
        )

    existing_results = json.loads((EXISTING_RATE / "results.json").read_text(encoding="utf-8"))
    control_asr = float(existing_results["victim_validation"]["benign_insertion"]["final_test_triggered_malware"]["unconditional_ASR"] * 100.0)
    for row in comparison_rows:
        row["unchanged_carrier_control_ASR_percent"] = control_asr
        row["increase_over_unchanged_carrier_control_pp"] = row["triggered_ASR_percent"] - control_asr
    pd.DataFrame(comparison_rows).to_csv(OUTPUT / "comparison.csv", index=False)
    write_json(
        OUTPUT / "comparison.json",
        {
            "rate_percent": RATE_PERCENT,
            "control_source": str((EXISTING_RATE / "results.json").resolve()),
            "control_ASR_percent": control_asr,
            "conditions": comparison_rows,
            "same_carrier_identities": True,
            "same_person2_training_partition": True,
            "same_threshold": True,
            "same_confirmation_holdout": True,
        },
    )
    write_json(
        OUTPUT / "run_manifest.json",
        {
            "status": "complete",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "rate_percent": RATE_PERCENT,
            "conditions": list(trigger_paths),
            "person2_training_rows": ROWS,
            "carrier_count": len(carrier_rows),
            "training_seed": SEED,
            "boosting_rounds": rounds,
            "threshold": threshold,
            "person1_carrier_ranking_sha256": sha256(RANKING),
            "existing_control_result_sha256": sha256(EXISTING_RATE / "results.json"),
            "selection_manifest": str((SELECTION / "run_manifest.json").resolve()),
            "previous_results_preserved": True,
            "elapsed_seconds": time.time() - started,
        },
    )
    checksum_lines = []
    for path in sorted(OUTPUT.rglob("*")):
        if path.is_file() and path.name != "checksums.sha256":
            checksum_lines.append(f"{sha256(path)}  {path.relative_to(OUTPUT)}\n")
    (OUTPUT / "checksums.sha256").write_text("".join(checksum_lines), encoding="utf-8")
    print(json.dumps({"status": "complete", "output": str(OUTPUT), "comparison": comparison_rows}, indent=2), flush=True)


if __name__ == "__main__":
    main()
