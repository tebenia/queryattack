"""Compare Person 1 surrogate-score QueryScore with Person 2 score feedback.

The existing candidates and probe rows are frozen. Only the score provider
changes between conditions. Earlier artifacts are never overwritten.
"""

from __future__ import annotations

import csv
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
DATA = ART / "blackbox_temporal_win64_seed2026" / "attacker_pool"
PERSON1_MODEL = ART / "attacker_lightgbm_optuna_seed2026" / "attacker_lightgbm.txt"
PERSON1_MODEL_DIR = ART / "attacker_lightgbm_optuna_seed2026"
PERSON2_MODEL = ART / "victim_lightgbm_optuna_seed2026" / "victim_lightgbm.txt"
PERSON2_THRESHOLD = ART / "victim_lightgbm_optuna_seed2026" / "threshold.json"
SOURCE_RUN = ART / "attacker_queryscore_hard_benign_seed2026"
OUTPUT = ART / "person2_score_query_experiment_seed2026"

ROWS = 120_000
FEATURES = 2_568
PROBE_COUNT = 500
SELECTION_SEED = 2026
PERSON1_THRESHOLD = 0.5
BATCH_SIZE = 8_192
MAX_TRIGGER_SIZE = 19
CONDITION_PERSON1 = "person1_surrogate"
CONDITION_PERSON2 = "person2_score_oracle"
CONDITIONS = (CONDITION_PERSON1, CONDITION_PERSON2)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def score_batches(model: lgb.Booster, matrix: np.ndarray, batch_size: int) -> np.ndarray:
    values: list[np.ndarray] = []
    for start in range(0, matrix.shape[0], batch_size):
        stop = min(start + batch_size, matrix.shape[0])
        values.append(np.asarray(model.predict(matrix[start:stop]), dtype=np.float64))
    return np.concatenate(values) if values else np.empty(0, dtype=np.float64)


class QueryLedger:
    def __init__(self, batch_path: Path, sample_path: Path, probe_rows: np.ndarray, global_rows: np.ndarray):
        self.batch_handle = batch_path.open("w", newline="", encoding="utf-8")
        self.sample_handle = sample_path.open("w", newline="", encoding="utf-8")
        self.batch_writer = csv.DictWriter(
            self.batch_handle,
            fieldnames=[
                "request_id", "condition", "stage", "round", "candidate_id",
                "feature_id", "candidate_value", "probe_start", "probe_stop",
                "sample_count", "score_mean", "score_min", "score_max",
                "baseline_mean", "mean_score_drop", "elapsed_seconds", "status",
            ],
        )
        self.sample_writer = csv.DictWriter(
            self.sample_handle,
            fieldnames=[
                "request_id", "condition", "stage", "round", "candidate_id",
                "feature_id", "candidate_value", "probe_position", "probe_local_row",
                "probe_global_source_row", "score", "baseline_score", "score_drop",
                "status",
            ],
        )
        self.batch_writer.writeheader()
        self.sample_writer.writeheader()
        self.request_number = 0
        self.batch_count = 0
        self.sample_count = 0
        self.condition_batch_counts: dict[str, int] = {}
        self.condition_sample_counts: dict[str, int] = {}
        self.probe_rows = probe_rows
        self.global_rows = global_rows

    def record(
        self,
        *,
        condition: str,
        stage: str,
        round_number: int,
        candidate_id: str,
        feature_id: int | None,
        candidate_value: float | None,
        scores: np.ndarray,
        baseline_scores: np.ndarray,
        elapsed_seconds: float,
    ) -> None:
        self.request_number += 1
        request_id = f"{condition}-{self.request_number:06d}"
        scores = np.asarray(scores, dtype=np.float64)
        baseline_scores = np.asarray(baseline_scores, dtype=np.float64)
        drops = baseline_scores - scores
        self.batch_writer.writerow(
            {
                "request_id": request_id,
                "condition": condition,
                "stage": stage,
                "round": round_number,
                "candidate_id": candidate_id,
                "feature_id": "" if feature_id is None else feature_id,
                "candidate_value": "" if candidate_value is None else candidate_value,
                "probe_start": 0,
                "probe_stop": len(scores),
                "sample_count": len(scores),
                "score_mean": float(np.mean(scores)),
                "score_min": float(np.min(scores)),
                "score_max": float(np.max(scores)),
                "baseline_mean": float(np.mean(baseline_scores)),
                "mean_score_drop": float(np.mean(drops)),
                "elapsed_seconds": elapsed_seconds,
                "status": "complete",
            }
        )
        for position, (score, baseline, drop, local_row, global_row) in enumerate(
            zip(scores, baseline_scores, drops, self.probe_rows, self.global_rows)
        ):
            self.sample_writer.writerow(
                {
                    "request_id": request_id,
                    "condition": condition,
                    "stage": stage,
                    "round": round_number,
                    "candidate_id": candidate_id,
                    "feature_id": "" if feature_id is None else feature_id,
                    "candidate_value": "" if candidate_value is None else candidate_value,
                    "probe_position": position,
                    "probe_local_row": int(local_row),
                    "probe_global_source_row": int(global_row),
                    "score": float(score),
                    "baseline_score": float(baseline),
                    "score_drop": float(drop),
                    "status": "complete",
                }
            )
        self.batch_handle.flush()
        self.sample_handle.flush()
        self.batch_count += 1
        self.sample_count += len(scores)
        self.condition_batch_counts[condition] = self.condition_batch_counts.get(condition, 0) + 1
        self.condition_sample_counts[condition] = self.condition_sample_counts.get(condition, 0) + len(scores)

    def close(self) -> None:
        self.batch_handle.close()
        self.sample_handle.close()


def candidate_metrics(
    candidate: pd.Series,
    baseline_scores: np.ndarray,
    modified_scores: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    drops = baseline_scores - modified_scores
    return {
        "candidate_id": str(candidate["candidate_id"]),
        "feature_id": int(candidate["feature_id"]),
        "feature_name": str(candidate["feature_name"]),
        "candidate_source": str(candidate["candidate_source"]),
        "candidate_value": float(candidate["candidate_value"]),
        "mean_score_drop": float(np.mean(drops)),
        "median_score_drop": float(np.median(drops)),
        "min_score_drop": float(np.min(drops)),
        "max_score_drop": float(np.max(drops)),
        "flip_to_benign_count": int(np.sum(modified_scores < threshold)),
        "flip_to_benign_fraction": float(np.mean(modified_scores < threshold)),
        "rank_score": float(np.mean(drops)),
    }


def run_condition(
    *,
    condition: str,
    model: lgb.Booster,
    candidates: pd.DataFrame,
    probes: np.ndarray,
    probe_local_rows: np.ndarray,
    probe_global_rows: np.ndarray,
    threshold: float,
    ledger: QueryLedger,
) -> tuple[pd.DataFrame, list[dict[str, Any]], dict[str, Any]]:
    started = time.time()
    baseline_started = time.time()
    baseline_scores = score_batches(model, probes, BATCH_SIZE)
    ledger.record(
        condition=condition,
        stage="baseline",
        round_number=0,
        candidate_id="baseline",
        feature_id=None,
        candidate_value=None,
        scores=baseline_scores,
        baseline_scores=baseline_scores,
        elapsed_seconds=time.time() - baseline_started,
    )

    ranked_records: list[dict[str, Any]] = []
    for _, candidate in candidates.iterrows():
        modified = probes.copy()
        modified[:, int(candidate["feature_id"])] = np.float32(candidate["candidate_value"])
        query_started = time.time()
        modified_scores = score_batches(model, modified, BATCH_SIZE)
        ledger.record(
            condition=condition,
            stage="single_candidate",
            round_number=0,
            candidate_id=str(candidate["candidate_id"]),
            feature_id=int(candidate["feature_id"]),
            candidate_value=float(candidate["candidate_value"]),
            scores=modified_scores,
            baseline_scores=baseline_scores,
            elapsed_seconds=time.time() - query_started,
        )
        ranked_records.append(candidate_metrics(candidate, baseline_scores, modified_scores, threshold))

    ranked = pd.DataFrame.from_records(ranked_records).sort_values(
        ["rank_score", "mean_score_drop", "flip_to_benign_fraction"],
        ascending=[False, False, False],
    ).reset_index(drop=True)

    current_x = probes.copy()
    current_scores = baseline_scores.copy()
    selected: list[dict[str, Any]] = []
    used_features: set[int] = set()
    for round_number in range(1, MAX_TRIGGER_SIZE + 1):
        best_record: dict[str, Any] | None = None
        best_x: np.ndarray | None = None
        best_scores: np.ndarray | None = None
        best_score = -np.inf

        for _, candidate in ranked.iterrows():
            feature_id = int(candidate["feature_id"])
            if feature_id in used_features:
                continue
            trial_x = current_x.copy()
            trial_x[:, feature_id] = np.float32(candidate["candidate_value"])
            query_started = time.time()
            trial_scores = score_batches(model, trial_x, BATCH_SIZE)
            ledger.record(
                condition=condition,
                stage="greedy_trial",
                round_number=round_number,
                candidate_id=str(candidate["candidate_id"]),
                feature_id=feature_id,
                candidate_value=float(candidate["candidate_value"]),
                scores=trial_scores,
                baseline_scores=current_scores,
                elapsed_seconds=time.time() - query_started,
            )
            drops = current_scores - trial_scores
            objective_score = float(np.mean(drops))
            if objective_score > best_score:
                best_score = objective_score
                best_x = trial_x
                best_scores = trial_scores
                best_record = {
                    "step": round_number,
                    "candidate_id": str(candidate["candidate_id"]),
                    "feature_id": feature_id,
                    "feature_name": str(candidate["feature_name"]),
                    "candidate_source": str(candidate["candidate_source"]),
                    "candidate_value": float(candidate["candidate_value"]),
                    "single_pair_rank_score": float(candidate["rank_score"]),
                    "single_pair_mean_score_drop": float(candidate["mean_score_drop"]),
                    "incremental_mean_score_drop": objective_score,
                    "incremental_median_score_drop": float(np.median(drops)),
                    "incremental_std_score_drop": float(np.std(drops)),
                    "incremental_quantile_score_drop": float(np.quantile(drops, 0.25)),
                    "trigger_mean_score": float(np.mean(trial_scores)),
                    "trigger_flip_to_benign_fraction": float(np.mean(trial_scores < threshold)),
                }

        if best_record is None or best_x is None or best_scores is None:
            break
        current_x = best_x
        current_scores = best_scores
        used_features.add(int(best_record["feature_id"]))
        selected.append(best_record)

    selected_pairs = [(int(row["feature_id"]), float(row["candidate_value"])) for row in selected]
    final_drops = baseline_scores - current_scores
    metadata = {
        "condition": condition,
        "probe_samples": int(len(probes)),
        "threshold_for_flip_reporting": float(threshold),
        "objective": "mean_score_drop",
        "candidate_count": int(len(candidates)),
        "max_trigger_size": MAX_TRIGGER_SIZE,
        "selected_pair_count": int(len(selected)),
        "selected_feature_ids": [int(row["feature_id"]) for row in selected],
        "selected_pairs": selected_pairs,
        "final_mean_score_drop": float(np.mean(final_drops)),
        "final_median_score_drop": float(np.median(final_drops)),
        "final_quantile_25_score_drop": float(np.quantile(final_drops, 0.25)),
        "final_flip_to_benign_fraction": float(np.mean(current_scores < threshold)),
        "elapsed_seconds": time.time() - started,
        "query_batch_count": int(ledger.condition_batch_counts.get(condition, 0)),
        "query_sample_count": int(ledger.condition_sample_counts.get(condition, 0)),
    }
    return ranked, selected, metadata


def main() -> None:
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise FileExistsError(f"Output already exists and is non-empty: {OUTPUT}")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    started = time.time()

    data_info = json.loads((DATA / "partition.json").read_text(encoding="utf-8"))
    if data_info["rows"] != ROWS or data_info["features"] != FEATURES:
        raise AssertionError("Unexpected Person 1 data schema")
    X = np.memmap(DATA / "X.dat", dtype="float32", mode="r", shape=(ROWS, FEATURES))
    y = np.memmap(DATA / "y.dat", dtype="int32", mode="r", shape=(ROWS,))
    source_rows = np.load(DATA / "global_source_rows.npy", allow_pickle=False)
    role_dir = PERSON1_MODEL_DIR
    development_rows = np.load(role_dir / "development_attacker_rows.npy", allow_pickle=False)

    source_trigger = json.loads((SOURCE_RUN / "queryscore_trigger.json").read_text(encoding="utf-8"))
    source_metadata = source_trigger["metadata"]
    probe_local_rows = np.asarray(source_metadata["probe_local_row_indices"], dtype=np.int64)
    probe_pool_rows = development_rows[probe_local_rows]
    probe_global_rows = np.asarray(source_metadata["probe_global_source_rows"], dtype=np.int64)
    if len(probe_local_rows) != PROBE_COUNT or len(np.unique(probe_pool_rows)) != PROBE_COUNT:
        raise AssertionError("Expected 500 unique frozen probe rows")
    if not np.all(np.asarray(y[probe_pool_rows]) == 1):
        raise AssertionError("Frozen probe rows are not all Person 1 malware rows")
    probes = np.asarray(X[probe_pool_rows], dtype=np.float32)
    if len(probe_global_rows) != PROBE_COUNT:
        raise AssertionError("Frozen probe global-row count mismatch")

    candidates = pd.read_csv(SOURCE_RUN / "candidate_feature_values.csv")
    if len(candidates) != 45:
        raise AssertionError(f"Expected 45 frozen candidates, found {len(candidates)}")
    candidates.insert(0, "candidate_id", [f"candidate_{i:03d}" for i in range(len(candidates))])
    if candidates["feature_id"].nunique() > MAX_TRIGGER_SIZE:
        raise AssertionError("Candidate feature group exceeds the fixed 19-feature budget")
    candidates.to_csv(OUTPUT / "candidate_feature_values.csv", index=False)
    pd.DataFrame(
        {
            "probe_position": np.arange(PROBE_COUNT, dtype=np.int64),
            "person1_attacker_pool_local_row": probe_pool_rows,
            "person1_global_source_row": probe_global_rows,
            "probe_sha256": source_metadata["probe_sha256"],
        }
    ).to_csv(OUTPUT / "probe_manifest.csv", index=False)

    person1_model = lgb.Booster(model_file=str(PERSON1_MODEL))
    person2_model = lgb.Booster(model_file=str(PERSON2_MODEL))
    if person1_model.num_feature() != FEATURES or person2_model.num_feature() != FEATURES:
        raise AssertionError("Model feature dimension mismatch")
    person2_threshold = float(json.loads(PERSON2_THRESHOLD.read_text(encoding="utf-8"))["value"])

    ledger = QueryLedger(OUTPUT / "query_batch_ledger.csv", OUTPUT / "query_sample_ledger.csv", probe_pool_rows, probe_global_rows)
    condition_results: dict[str, dict[str, Any]] = {}
    try:
        for condition, model, threshold in (
            (CONDITION_PERSON1, person1_model, PERSON1_THRESHOLD),
            (CONDITION_PERSON2, person2_model, person2_threshold),
        ):
            ranked, selected, metadata = run_condition(
                condition=condition,
                model=model,
                candidates=candidates,
                probes=probes,
                probe_local_rows=probe_pool_rows,
                probe_global_rows=probe_global_rows,
                threshold=threshold,
                ledger=ledger,
            )
            ranked.to_csv(OUTPUT / f"{condition}_scored_candidates.csv", index=False)
            trigger = {
                "condition": condition,
                "dataset": "EMBER2024 Win64",
                "feature_group": "problem_space_conservative",
                "selection_method": "original_queryscore_mean_greedy",
                "objective": "mean score drop",
                "candidate_source": "frozen Person 1 candidate set: q05, q50, q95, and mode from 20,000 Person 1 benign fitting rows",
                "probe_source": "frozen 500 Person 1 development malware rows from the previous QueryScore run",
                "score_provider": "Person 1 LightGBM surrogate" if condition == CONDITION_PERSON1 else "Person 2 clean LightGBM score oracle",
                "model_sha256": sha256(PERSON1_MODEL if condition == CONDITION_PERSON1 else PERSON2_MODEL),
                "threshold_for_flip_reporting": threshold,
                "feature_value_pairs": selected,
                "metadata": metadata,
            }
            write_json(OUTPUT / f"{condition}_queryscore_trigger.json", trigger)
            pd.DataFrame.from_records(selected).to_csv(OUTPUT / f"{condition}_queryscore_trigger.csv", index=False)
            condition_results[condition] = metadata
            print(
                f"{condition}: selected={metadata['selected_pair_count']} "
                f"mean_drop={metadata['final_mean_score_drop']:.8f} "
                f"queries_so_far={metadata['query_sample_count']}",
                flush=True,
            )
    finally:
        ledger.close()

    existing_pairs = [
        (int(item["feature_id"]), float(item["candidate_value"]))
        for item in source_trigger["feature_value_pairs"]
    ]
    surrogate_pairs = condition_results[CONDITION_PERSON1]["selected_pairs"]
    oracle_pairs = condition_results[CONDITION_PERSON2]["selected_pairs"]
    comparison = {
        "surrogate_condition": CONDITION_PERSON1,
        "oracle_condition": CONDITION_PERSON2,
        "surrogate_matches_previous_trigger": surrogate_pairs == existing_pairs,
        "surrogate_selected_pairs": surrogate_pairs,
        "oracle_selected_pairs": oracle_pairs,
        "same_pair_count": len(surrogate_pairs) == len(oracle_pairs),
        "overlap_count": len(set(surrogate_pairs) & set(oracle_pairs)),
        "overlap_fraction_of_surrogate": float(len(set(surrogate_pairs) & set(oracle_pairs)) / max(len(surrogate_pairs), 1)),
        "sample_evaluations_by_condition": {
            key: value["query_sample_count"] for key, value in condition_results.items()
        },
        "batch_requests_by_condition": {
            key: value["query_batch_count"] for key, value in condition_results.items()
        },
        "final_mean_score_drop_by_condition": {
            key: value["final_mean_score_drop"] for key, value in condition_results.items()
        },
        "final_flip_to_benign_fraction_by_condition": {
            key: value["final_flip_to_benign_fraction"] for key, value in condition_results.items()
        },
    }
    write_json(OUTPUT / "condition_comparison.json", comparison)
    pd.DataFrame(
        [
            {
                "condition": key,
                "selected_pairs": value["selected_pairs"],
                "final_mean_score_drop": value["final_mean_score_drop"],
                "final_quantile_25_score_drop": value["final_quantile_25_score_drop"],
                "final_flip_to_benign_fraction": value["final_flip_to_benign_fraction"],
                "sample_evaluations": value["query_sample_count"],
                "batch_requests": value["query_batch_count"],
                "elapsed_seconds": value["elapsed_seconds"],
            }
            for key, value in condition_results.items()
        ]
    ).to_csv(OUTPUT / "condition_comparison.csv", index=False)

    manifest = {
        "status": "complete",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "conditions": list(CONDITIONS),
        "candidate_source_artifact": str((SOURCE_RUN / "candidate_feature_values.csv").resolve()),
        "candidate_count": len(candidates),
        "feature_group_size": 19,
        "probe_source_artifact": str((SOURCE_RUN / "queryscore_trigger.json").resolve()),
        "probe_count": len(probes),
        "probe_rows_frozen": True,
        "candidate_values_frozen": True,
        "person1_model_sha256": sha256(PERSON1_MODEL),
        "person2_model_sha256": sha256(PERSON2_MODEL),
        "person1_threshold_for_probe_selection": PERSON1_THRESHOLD,
        "person2_threshold_for_flip_reporting": person2_threshold,
        "selection_method": "original_queryscore_mean_greedy",
        "batch_size": BATCH_SIZE,
        "max_trigger_size": MAX_TRIGGER_SIZE,
        "unique_features": True,
        "person2_model_access_boundary": "The selection code receives Person 2 scores through the provider boundary; it does not use Person 2 explanations or training rows.",
        "previous_results_preserved": True,
        "previous_source_artifact": str(SOURCE_RUN.resolve()),
        "query_ledger_files": ["query_batch_ledger.csv", "query_sample_ledger.csv"],
        "condition_comparison": comparison,
        "elapsed_seconds": time.time() - started,
    }
    write_json(OUTPUT / "run_manifest.json", manifest)
    (OUTPUT / "README.md").write_text(
        "# Person 2 score query experiment\n\n"
        "This experiment compares the existing Person 1 surrogate-score QueryScore condition with a new condition that uses scores from the clean Person 2 LightGBM. The candidate set and 500 probe rows are frozen from the previous Person 1 QueryScore run. Only the score provider changes.\n\n"
        "The previous artifacts are preserved in their original directory. This directory contains new trigger files, per-candidate scores, a batch-request ledger, an individual sample-evaluation ledger, and a condition comparison. The experiment is feature-space only and does not retrain Person 2 models.\n",
        encoding="utf-8",
    )
    checksum_lines = []
    for path in sorted(OUTPUT.iterdir()):
        if path.is_file() and path.name != "checksums.sha256":
            checksum_lines.append(f"{sha256(path)}  {path.name}\n")
    (OUTPUT / "checksums.sha256").write_text("".join(checksum_lines), encoding="utf-8")
    print(json.dumps({"status": "complete", "output": str(OUTPUT), "comparison": comparison}, indent=2), flush=True)


if __name__ == "__main__":
    main()
