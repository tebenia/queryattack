"""Run blackbox detectability with the paper-compatible whitebox detector procedure."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from run_whitebox_lightgbm import batched_indices, sha256, write_json

ROOT = Path(__file__).resolve().parents[1]
DEFENSE_ROOT = Path("/Users/falcon/Machine Learning/Defense GMM-Maha")
if str(DEFENSE_ROOT) not in sys.path:
    sys.path.insert(0, str(DEFENSE_ROOT))

from src.defense.severi_detectors import (  # noqa: E402
    hdbscan_severi_scores_and_mask,
    isolation_forest_scores,
    removal_metrics,
    spectral_signature_scores,
    top_percent_mask,
)


PART = ROOT / "artifacts" / "blackbox_temporal_win64_seed2026"
HOLD = ROOT / "artifacts" / "confirmation_holdout_unused_weeks21_44_seed2026"
SOURCE_MODEL = ROOT / "artifacts" / "attacker_lightgbm_optuna_seed2026" / "attacker_lightgbm.txt"
SOURCE_RANKING = ROOT / "artifacts" / "attacker_queryscore_in_sample_fit_seed2026" / "fit_benign_carrier_ranking.csv"
TRIGGER = ROOT / "artifacts" / "attacker_queryscore_in_sample_fit_seed2026" / "paired_carriers_600" / "queryscore_trigger.json"
OUTPUT_ROOT = ROOT / "artifacts" / "blackbox_detectability_queryscore_paperstyle_2026_2030"
RATES = (3, 5, 7, 10)
DIM = 2568
TOP_K = 32
BATCH_SIZE = 4096
DETECTOR_RANDOM_STATE = 42
METHODS = ("hdbscan", "isolation_forest", "spectral_signature")


def write_checksums(root: Path) -> dict[str, str]:
    checksums = {
        str(path.relative_to(root)): sha256(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != "checksums_manifest.json"
    }
    write_json(root / "checksums_manifest.json", checksums)
    return checksums


def select_hybrid_features(
    model: lgb.Booster,
    X_benign_artifact: np.ndarray,
    trigger_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    feature_mass = np.zeros(X_benign_artifact.shape[1], dtype=np.float64)
    rows = np.arange(X_benign_artifact.shape[0], dtype=np.int64)
    for positions in batched_indices(rows, BATCH_SIZE):
        contributions = np.asarray(
            model.predict(
                np.asarray(X_benign_artifact[positions], dtype=np.float32),
                pred_contrib=True,
                num_threads=4,
            ),
            dtype=np.float32,
        )[:, :-1]
        feature_mass += np.sum(np.abs(contributions), axis=0, dtype=np.float64)
    shap_order = np.argsort(feature_mass)[::-1].astype(np.int64, copy=False)
    selected: list[int] = []
    seen: set[int] = set()
    for feature_id in np.concatenate([trigger_ids, shap_order]):
        value = int(feature_id)
        if value not in seen:
            selected.append(value)
            seen.add(value)
        if len(selected) == TOP_K:
            break
    if len(selected) != TOP_K:
        raise AssertionError(f"Hybrid feature selection produced {len(selected)} features")
    return np.asarray(selected, dtype=np.int64), shap_order


def detector_run(method: str, X_detector: np.ndarray, poison_mask: np.ndarray, total_train_rows: int) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    if method == "isolation_forest":
        scores, remove_mask, _ = isolation_forest_scores(
            X_detector,
            contamination=0.02,
            random_state=DETECTOR_RANDOM_STATE,
        )
        details = {"contamination": 0.02, "removal_budget": "detector_default"}
    elif method == "spectral_signature":
        scores = spectral_signature_scores(X_detector)
        remove_mask = top_percent_mask(scores, 2.0)
        details = {"removal_percent": 2.0, "removal_budget": "top_percent"}
    elif method == "hdbscan":
        result = hdbscan_severi_scores_and_mask(
            X_detector,
            poison_mask_benign=poison_mask,
            total_train_rows=total_train_rows,
            min_cluster_size=None,
            min_cluster_percent=0.5,
            min_samples=None,
            min_samples_percent=0.1,
            threshold_max_percent=10.0,
            min_keep=0.2,
            random_state=DETECTOR_RANDOM_STATE,
        )
        scores = result["scores"]
        remove_mask = result["remove_mask"]
        details = result["details"]
        details["removal_budget"] = "hdbscan_default"
    else:
        raise ValueError(method)
    return np.asarray(scores, dtype=np.float64), np.asarray(remove_mask, dtype=bool), details


def main() -> None:
    started = time.time()
    if OUTPUT_ROOT.exists() and any(OUTPUT_ROOT.iterdir()):
        raise FileExistsError(f"Output exists and is non-empty: {OUTPUT_ROOT}")
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    train_dir = PART / "victim_train"
    train_y = np.memmap(train_dir / "y.dat", dtype="int32", mode="r", shape=(120000,))
    train_X = np.memmap(train_dir / "X.dat", dtype="float32", mode="r", shape=(120000, DIM))
    benign_rows = np.flatnonzero(train_y == 0).astype(np.int64, copy=False)
    if benign_rows.shape[0] != 60000:
        raise AssertionError(f"Expected 60,000 Person 2 benign training rows, found {benign_rows.shape[0]}")
    source_X = np.memmap(PART / "attacker_pool" / "X.dat", dtype="float32", mode="r", shape=(120000, DIM))
    source_y = np.memmap(PART / "attacker_pool" / "y.dat", dtype="int32", mode="r", shape=(120000,))
    source_model = lgb.Booster(model_file=str(SOURCE_MODEL))
    trigger_pairs = json.loads(TRIGGER.read_text(encoding="utf-8"))["feature_value_pairs"]
    trigger_ids = np.asarray([int(pair["feature_id"]) for pair in trigger_pairs], dtype=np.int64)
    if trigger_ids.shape[0] != 19 or np.unique(trigger_ids).shape[0] != 19:
        raise AssertionError("Expected 19 distinct Person 1 trigger feature IDs")

    ranking = pd.read_csv(SOURCE_RANKING)
    if len(ranking) < max(round(60000 * rate / 100) for rate in RATES):
        raise AssertionError("Person 1 hard-benign ranking is too short for the requested rates")
    if not np.all(source_y[ranking["attacker_pool_local_row"].to_numpy(dtype=np.int64)] == 0):
        raise AssertionError("The frozen Person 1 hard-benign ranking contains non-benign rows")

    all_results: list[dict[str, Any]] = []
    for rate in RATES:
        carrier_count = round(60000 * rate / 100)
        carrier_rows = ranking.iloc[:carrier_count]["attacker_pool_local_row"].to_numpy(dtype=np.int64)
        carriers_triggered = np.asarray(source_X[carrier_rows], dtype=np.float32).copy()
        for pair in trigger_pairs:
            carriers_triggered[:, int(pair["feature_id"])] = np.float32(pair["candidate_value"])
        person2_benign = np.asarray(train_X[benign_rows], dtype=np.float32)
        X_benign_artifact = np.concatenate([person2_benign, carriers_triggered], axis=0)
        poison_mask = np.concatenate(
            [np.zeros(person2_benign.shape[0], dtype=bool), np.ones(carriers_triggered.shape[0], dtype=bool)]
        )
        total_train_rows = 120000 + carrier_count
        if int(np.sum(poison_mask)) != carrier_count:
            raise AssertionError("Unexpected blackbox triggered-row count")

        rate_dir = OUTPUT_ROOT / f"rate_{rate:02d}pct"
        rate_dir.mkdir(parents=True, exist_ok=True)
        np.save(rate_dir / "person1_carrier_rows.npy", carrier_rows, allow_pickle=False)
        np.save(rate_dir / "triggered_carriers.npy", carriers_triggered, allow_pickle=False)
        feature_ids, shap_order = select_hybrid_features(source_model, X_benign_artifact, trigger_ids)
        np.save(rate_dir / "selected_detector_feature_ids.npy", feature_ids, allow_pickle=False)
        pd.DataFrame(
            {
                "detector_rank": np.arange(1, TOP_K + 1),
                "feature_id": feature_ids,
                "is_trigger_feature": np.isin(feature_ids, trigger_ids),
            }
        ).to_csv(rate_dir / "selected_detector_features.csv", index=False)
        X_detector = MinMaxScaler(feature_range=(-1, 1)).fit_transform(X_benign_artifact[:, feature_ids])

        for method in METHODS:
            method_dir = rate_dir / method
            method_dir.mkdir(parents=True, exist_ok=True)
            scores, remove_mask, details = detector_run(method, X_detector, poison_mask, total_train_rows)
            metrics = removal_metrics(poison_mask, remove_mask)
            pd.DataFrame(
                {
                    "blackbox_benign_local_row": np.arange(X_benign_artifact.shape[0], dtype=np.int64),
                    "is_triggered_person1_carrier": poison_mask,
                    "suspicious_score": scores,
                    "remove": remove_mask,
                }
            ).to_csv(method_dir / "suspicious_scores.csv", index=False)
            result = {
                "rate_percent": rate,
                "method": method,
                "sampling_strategy": "hard_benign",
                "carrier_count": carrier_count,
                "person2_benign_rows": int(person2_benign.shape[0]),
                "benign_rows_scored": int(X_benign_artifact.shape[0]),
                "total_training_rows": total_train_rows,
                "selected_detector_features": int(feature_ids.shape[0]),
                "trigger_features": int(trigger_ids.shape[0]),
                "feature_mode": "hybrid",
                "top_k": TOP_K,
                "detector_random_state": DETECTOR_RANDOM_STATE,
                "trigger_sha256": sha256(TRIGGER),
                "source_model_sha256": sha256(SOURCE_MODEL),
                "carrier_ranking_sha256": sha256(SOURCE_RANKING),
                "selected_feature_ids": feature_ids.tolist(),
                "shap_rank_top_10": shap_order[:10].tolist(),
                "detector_details": details,
                "removal_metrics": metrics,
            }
            write_json(method_dir / "detectability_results.json", result)
            all_results.append(result)
            print(
                f"rate {rate}% {method}: recall={metrics['poison_recall']*100:.2f}% "
                f"clean_fpr={metrics['clean_false_positive_rate']*100:.2f}% "
                f"removed={metrics['removed_rows']}",
                flush=True,
            )

    rows = []
    for result in all_results:
        metrics = result["removal_metrics"]
        rows.append(
            {
                "rate_percent": result["rate_percent"],
                "method": result["method"],
                "poison_recall_percent": metrics["poison_recall"] * 100.0,
                "clean_false_positive_rate_percent": metrics["clean_false_positive_rate"] * 100.0,
                "removed_rows": metrics["removed_rows"],
                "removed_triggered_rows": metrics["removed_poisoned_rows"],
                "removed_clean_rows": metrics["removed_clean_rows"],
            }
        )
    per_rate = pd.DataFrame(rows).sort_values(["rate_percent", "method"])
    per_rate.to_csv(OUTPUT_ROOT / "detectability_by_rate.csv", index=False)
    write_json(
        OUTPUT_ROOT / "run_manifest.json",
        {
            "status": "complete",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "rates_percent": list(RATES),
            "methods": list(METHODS),
            "sampling_strategy": "hard_benign",
            "feature_mode": "hybrid",
            "top_k": TOP_K,
            "detector_settings": {
                "isolation_forest_contamination": 0.02,
                "spectral_signature_removal_percent": 2.0,
                "hdbscan_min_cluster_percent": 0.5,
                "hdbscan_min_samples_percent": 0.1,
                "hdbscan_threshold_max_percent": 10.0,
                "hdbscan_min_keep": 0.2,
            },
            "detector_random_state": DETECTOR_RANDOM_STATE,
            "trigger_source": "Person 1 frozen LightGBM Original QueryScore trigger",
            "carrier_source": "Person 1 frozen hard-benign ranking; nested prefixes",
            "training_matrix_rule": "Person 2 benign training rows plus triggered Person 1 carrier rows, matching the blackbox insertion flow",
            "feature_ranking_rule": "Person 1 source LightGBM SHAP ranking on each actual blackbox modified benign matrix, after the 19 trigger features",
            "final_test_used": False,
            "transferability_run": False,
            "elapsed_seconds": time.time() - started,
        },
    )
    (OUTPUT_ROOT / "README.md").write_text(
        "# Blackbox paper-style detectability\n\n"
        "This run uses the same detector methods and removal metrics as the finalized "
        "Person 2 whitebox detector layer. The blackbox ownership boundary is kept: "
        "Person 2 benign training rows are combined with triggered Person 1 hard-benign "
        "carrier rows using the existing insertion flow. Detector features use the 19 "
        "trigger coordinates followed by top SHAP-ranked features from Person 1's frozen "
        "LightGBM, capped at hybrid top-32. Results report triggered-row recall and "
        "clean-row false-positive rate after the paper-compatible removal procedure.\n",
        encoding="utf-8",
    )
    checksums = write_checksums(OUTPUT_ROOT)
    print(json.dumps({"status": "complete", "rates": list(RATES), "methods": list(METHODS), "checksum_files": len(checksums), "output_root": str(OUTPUT_ROOT)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
