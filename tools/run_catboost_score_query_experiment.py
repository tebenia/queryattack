"""Select a Person 2-score QueryScore trigger using a clean CatBoost model.

The candidate values and probe rows are frozen from the earlier query
experiment.  Only the score provider changes to the clean Person 2 CatBoost
model.  The earlier artifacts are never overwritten.
"""

from __future__ import annotations

import csv
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier


ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
DATA = ART / "blackbox_temporal_win64_seed2026" / "attacker_pool"
SOURCE_RUN = ART / "attacker_queryscore_hard_benign_seed2026"
CATBOOST_MODEL = (
    ART / "cross_model_transfer_catboost_rates_03_05_07_10_seed2026_fixed" / "clean_model.cbm"
)
OUTPUT = ART / "catboost_score_query_experiment_seed2026"

ROWS = 120_000
FEATURES = 2_568
PROBE_COUNT = 500
BATCH_SIZE = 8_192
MAX_TRIGGER_SIZE = 19
THRESHOLD = 0.5239094467786797
CONDITION = "person2_catboost_score_oracle"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def score_batches(model: CatBoostClassifier, matrix: np.ndarray) -> np.ndarray:
    values: list[np.ndarray] = []
    for start in range(0, matrix.shape[0], BATCH_SIZE):
        stop = min(start + BATCH_SIZE, matrix.shape[0])
        values.append(np.asarray(model.predict_proba(matrix[start:stop])[:, 1], dtype=np.float64))
    return np.concatenate(values) if values else np.empty(0, dtype=np.float64)


class QueryLedger:
    def __init__(self, batch_path: Path, sample_path: Path, probe_rows: np.ndarray, global_rows: np.ndarray):
        self.batch_handle = batch_path.open("w", newline="", encoding="utf-8")
        self.sample_handle = sample_path.open("w", newline="", encoding="utf-8")
        fields = [
            "request_id", "condition", "stage", "round", "candidate_id", "feature_id",
            "candidate_value", "probe_start", "probe_stop", "sample_count", "score_mean",
            "score_min", "score_max", "baseline_mean", "mean_score_drop", "elapsed_seconds", "status",
        ]
        sample_fields = [
            "request_id", "condition", "stage", "round", "candidate_id", "feature_id",
            "candidate_value", "probe_position", "probe_local_row", "probe_global_source_row",
            "score", "baseline_score", "score_drop", "status",
        ]
        self.batch_writer = csv.DictWriter(self.batch_handle, fieldnames=fields)
        self.sample_writer = csv.DictWriter(self.sample_handle, fieldnames=sample_fields)
        self.batch_writer.writeheader()
        self.sample_writer.writeheader()
        self.request_number = 0
        self.batch_count = 0
        self.sample_count = 0
        self.probe_rows = probe_rows
        self.global_rows = global_rows

    def record(
        self,
        *,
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
        request_id = f"{CONDITION}-{self.request_number:06d}"
        scores = np.asarray(scores, dtype=np.float64)
        baseline_scores = np.asarray(baseline_scores, dtype=np.float64)
        drops = baseline_scores - scores
        self.batch_writer.writerow({
            "request_id": request_id, "condition": CONDITION, "stage": stage,
            "round": round_number, "candidate_id": candidate_id,
            "feature_id": "" if feature_id is None else feature_id,
            "candidate_value": "" if candidate_value is None else candidate_value,
            "probe_start": 0, "probe_stop": len(scores), "sample_count": len(scores),
            "score_mean": float(np.mean(scores)), "score_min": float(np.min(scores)),
            "score_max": float(np.max(scores)), "baseline_mean": float(np.mean(baseline_scores)),
            "mean_score_drop": float(np.mean(drops)), "elapsed_seconds": elapsed_seconds,
            "status": "complete",
        })
        for position, (score, baseline, drop, local_row, global_row) in enumerate(
            zip(scores, baseline_scores, drops, self.probe_rows, self.global_rows)
        ):
            self.sample_writer.writerow({
                "request_id": request_id, "condition": CONDITION, "stage": stage,
                "round": round_number, "candidate_id": candidate_id,
                "feature_id": "" if feature_id is None else feature_id,
                "candidate_value": "" if candidate_value is None else candidate_value,
                "probe_position": position, "probe_local_row": int(local_row),
                "probe_global_source_row": int(global_row), "score": float(score),
                "baseline_score": float(baseline), "score_drop": float(drop), "status": "complete",
            })
        self.batch_handle.flush()
        self.sample_handle.flush()
        self.batch_count += 1
        self.sample_count += len(scores)

    def close(self) -> None:
        self.batch_handle.close()
        self.sample_handle.close()


def main() -> None:
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise FileExistsError(f"Output already exists and is non-empty: {OUTPUT}")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    started = time.time()

    X = np.memmap(DATA / "X.dat", dtype="float32", mode="r", shape=(ROWS, FEATURES))
    y = np.memmap(DATA / "y.dat", dtype="int32", mode="r", shape=(ROWS,))
    development_rows = np.load(ART / "attacker_lightgbm_optuna_seed2026" / "development_attacker_rows.npy", allow_pickle=False)
    source_trigger = json.loads((SOURCE_RUN / "queryscore_trigger.json").read_text(encoding="utf-8"))
    probe_local_rows = np.asarray(source_trigger["metadata"]["probe_local_row_indices"], dtype=np.int64)
    probe_pool_rows = development_rows[probe_local_rows]
    probe_global_rows = np.asarray(source_trigger["metadata"]["probe_global_source_rows"], dtype=np.int64)
    if len(probe_local_rows) != PROBE_COUNT or len(np.unique(probe_pool_rows)) != PROBE_COUNT:
        raise AssertionError("Expected 500 unique frozen probe rows")
    if not np.all(np.asarray(y[probe_pool_rows]) == 1):
        raise AssertionError("Frozen probe rows are not Person 1 malware rows")
    probes = np.asarray(X[probe_pool_rows], dtype=np.float32)

    candidates = pd.read_csv(SOURCE_RUN / "candidate_feature_values.csv")
    if len(candidates) != 45:
        raise AssertionError(f"Expected 45 frozen candidates, found {len(candidates)}")
    candidates.insert(0, "candidate_id", [f"candidate_{i:03d}" for i in range(len(candidates))])
    if candidates["feature_id"].nunique() > MAX_TRIGGER_SIZE:
        raise AssertionError("Candidate feature group exceeds the fixed 19-feature budget")
    candidates.to_csv(OUTPUT / "candidate_feature_values.csv", index=False)
    pd.DataFrame({
        "probe_position": np.arange(PROBE_COUNT, dtype=np.int64),
        "person1_attacker_pool_local_row": probe_pool_rows,
        "person1_global_source_row": probe_global_rows,
        "probe_sha256": source_trigger["metadata"]["probe_sha256"],
    }).to_csv(OUTPUT / "probe_manifest.csv", index=False)

    model = CatBoostClassifier()
    model.load_model(str(CATBOOST_MODEL))
    ledger = QueryLedger(OUTPUT / "query_batch_ledger.csv", OUTPUT / "query_sample_ledger.csv", probe_pool_rows, probe_global_rows)
    baseline_started = time.time()
    baseline_scores = score_batches(model, probes)
    ledger.record(stage="baseline", round_number=0, candidate_id="baseline", feature_id=None,
                  candidate_value=None, scores=baseline_scores, baseline_scores=baseline_scores,
                  elapsed_seconds=time.time() - baseline_started)

    ranked_rows: list[dict[str, Any]] = []
    for _, candidate in candidates.iterrows():
        modified = probes.copy()
        modified[:, int(candidate["feature_id"])] = np.float32(candidate["candidate_value"])
        query_started = time.time()
        scores = score_batches(model, modified)
        ledger.record(stage="single_candidate", round_number=0, candidate_id=str(candidate["candidate_id"]),
                      feature_id=int(candidate["feature_id"]), candidate_value=float(candidate["candidate_value"]),
                      scores=scores, baseline_scores=baseline_scores, elapsed_seconds=time.time() - query_started)
        drops = baseline_scores - scores
        ranked_rows.append({
            "candidate_id": str(candidate["candidate_id"]), "feature_id": int(candidate["feature_id"]),
            "feature_name": str(candidate["feature_name"]), "candidate_source": str(candidate["candidate_source"]),
            "candidate_value": float(candidate["candidate_value"]), "mean_score_drop": float(np.mean(drops)),
            "median_score_drop": float(np.median(drops)), "min_score_drop": float(np.min(drops)),
            "max_score_drop": float(np.max(drops)), "flip_to_benign_count": int(np.sum(scores < THRESHOLD)),
            "flip_to_benign_fraction": float(np.mean(scores < THRESHOLD)), "rank_score": float(np.mean(drops)),
        })
    ranked = pd.DataFrame.from_records(ranked_rows).sort_values(
        ["rank_score", "mean_score_drop", "flip_to_benign_fraction"], ascending=[False, False, False]
    ).reset_index(drop=True)

    current_x = probes.copy()
    current_scores = baseline_scores.copy()
    selected: list[dict[str, Any]] = []
    used_features: set[int] = set()
    for round_number in range(1, MAX_TRIGGER_SIZE + 1):
        best_record = None
        best_x = None
        best_scores = None
        best_score = -np.inf
        for _, candidate in ranked.iterrows():
            feature_id = int(candidate["feature_id"])
            if feature_id in used_features:
                continue
            trial_x = current_x.copy()
            trial_x[:, feature_id] = np.float32(candidate["candidate_value"])
            query_started = time.time()
            trial_scores = score_batches(model, trial_x)
            ledger.record(stage="greedy_trial", round_number=round_number, candidate_id=str(candidate["candidate_id"]),
                          feature_id=feature_id, candidate_value=float(candidate["candidate_value"]),
                          scores=trial_scores, baseline_scores=current_scores, elapsed_seconds=time.time() - query_started)
            drops = current_scores - trial_scores
            objective = float(np.mean(drops))
            if objective > best_score:
                best_score = objective
                best_x = trial_x
                best_scores = trial_scores
                best_record = {
                    "step": round_number, "candidate_id": str(candidate["candidate_id"]), "feature_id": feature_id,
                    "feature_name": str(candidate["feature_name"]), "candidate_source": str(candidate["candidate_source"]),
                    "candidate_value": float(candidate["candidate_value"]), "single_pair_rank_score": float(candidate["rank_score"]),
                    "single_pair_mean_score_drop": float(candidate["mean_score_drop"]), "incremental_mean_score_drop": objective,
                    "incremental_median_score_drop": float(np.median(drops)), "incremental_std_score_drop": float(np.std(drops)),
                    "incremental_quantile_score_drop": float(np.quantile(drops, 0.25)), "trigger_mean_score": float(np.mean(trial_scores)),
                    "trigger_flip_to_benign_fraction": float(np.mean(trial_scores < THRESHOLD)),
                }
        if best_record is None or best_x is None or best_scores is None:
            break
        current_x, current_scores = best_x, best_scores
        used_features.add(int(best_record["feature_id"]))
        selected.append(best_record)

    ledger.close()
    ranked.to_csv(OUTPUT / f"{CONDITION}_scored_candidates.csv", index=False)
    selected_pairs = [(int(row["feature_id"]), float(row["candidate_value"])) for row in selected]
    final_drops = baseline_scores - current_scores
    metadata = {
        "condition": CONDITION, "probe_samples": PROBE_COUNT, "threshold_for_flip_reporting": THRESHOLD,
        "objective": "mean_score_drop", "candidate_count": len(candidates), "max_trigger_size": MAX_TRIGGER_SIZE,
        "selected_pair_count": len(selected), "selected_feature_ids": [int(row["feature_id"]) for row in selected],
        "selected_pairs": selected_pairs, "final_mean_score_drop": float(np.mean(final_drops)),
        "final_median_score_drop": float(np.median(final_drops)), "final_quantile_25_score_drop": float(np.quantile(final_drops, 0.25)),
        "final_flip_to_benign_fraction": float(np.mean(current_scores < THRESHOLD)),
        "elapsed_seconds": time.time() - started, "query_batch_count": ledger.batch_count, "query_sample_count": ledger.sample_count,
    }
    trigger = {
        "condition": CONDITION, "dataset": "EMBER2024 Win64", "feature_group": "problem_space_conservative",
        "selection_method": "original_queryscore_mean_greedy", "objective": "mean score drop",
        "candidate_source": "frozen Person 1 candidate set: q05, q50, q95, and mode from 20,000 Person 1 benign fitting rows",
        "probe_source": "frozen 500 Person 1 development malware rows from the previous QueryScore run",
        "score_provider": "Person 2 clean CatBoost score oracle", "model_sha256": sha256(CATBOOST_MODEL),
        "threshold_for_flip_reporting": THRESHOLD, "feature_value_pairs": selected_pairs, "metadata": metadata,
    }
    write_json(OUTPUT / f"{CONDITION}_queryscore_trigger.json", trigger)
    pd.DataFrame.from_records(selected).to_csv(OUTPUT / f"{CONDITION}_queryscore_trigger.csv", index=False)
    write_json(OUTPUT / "run_manifest.json", {
        "status": "complete", "created_utc": datetime.now(timezone.utc).isoformat(), "condition": CONDITION,
        "candidate_source_artifact": str((SOURCE_RUN / "candidate_feature_values.csv").resolve()),
        "candidate_count": len(candidates), "feature_group_size": 19, "probe_count": len(probes),
        "probe_rows_frozen": True, "candidate_values_frozen": True, "model_sha256": sha256(CATBOOST_MODEL),
        "model_reference": str(CATBOOST_MODEL.resolve()), "threshold_for_flip_reporting": THRESHOLD,
        "selection_method": "original_queryscore_mean_greedy", "batch_size": BATCH_SIZE, "max_trigger_size": MAX_TRIGGER_SIZE,
        "unique_features": True, "previous_results_preserved": True, "previous_source_artifact": str(SOURCE_RUN.resolve()),
        "query_ledger_files": ["query_batch_ledger.csv", "query_sample_ledger.csv"], "elapsed_seconds": time.time() - started,
    })
    (OUTPUT / "README.md").write_text(
        "# CatBoost Person 2-score QueryScore experiment\n\n"
        "The 45 candidate values and 500 probe rows are frozen from the earlier query experiment. The trigger is selected with the same single-candidate ranking and 19-step greedy procedure, using scores from the clean Person 2 CatBoost model. Earlier LightGBM-score artifacts remain in their original directories.\n",
        encoding="utf-8",
    )
    checksum_lines = []
    for path in sorted(OUTPUT.iterdir()):
        if path.is_file() and path.name != "checksums.sha256":
            checksum_lines.append(f"{sha256(path)}  {path.name}\n")
    (OUTPUT / "checksums.sha256").write_text("".join(checksum_lines), encoding="utf-8")
    print(json.dumps({"status": "complete", "output": str(OUTPUT), "metadata": metadata}, indent=2), flush=True)


if __name__ == "__main__":
    main()
