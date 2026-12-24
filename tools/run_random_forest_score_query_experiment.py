"""Select a Person 2-score QueryScore trigger with Random Forest feedback."""

from __future__ import annotations

import csv
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
DATA = ART / "blackbox_temporal_win64_seed2026" / "attacker_pool"
SOURCE_RUN = ART / "attacker_queryscore_hard_benign_seed2026"
RF_MODEL = ART / "cross_model_transfer_rates_03_05_07_10_seed2026_randomforest_mlp_fixed_defaults" / "random_forest" / "clean_model.joblib"
OUTPUT = ART / "random_forest_score_query_experiment_seed2026"
ROWS, FEATURES, PROBES, BATCH, MAX_TRIGGER, THRESHOLD = 120_000, 2_568, 500, 8_192, 19, 0.4748243714660994
CONDITION = "person2_random_forest_score_oracle"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""): h.update(block)
    return h.hexdigest()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def scores(model: RandomForestClassifier, x: np.ndarray) -> np.ndarray:
    out = []
    for start in range(0, len(x), BATCH):
        out.append(np.asarray(model.predict_proba(x[start:min(start + BATCH, len(x))])[:, 1], dtype=np.float64))
    return np.concatenate(out)


class Ledger:
    def __init__(self, batch_path: Path, sample_path: Path, local: np.ndarray, global_rows: np.ndarray):
        self.bh = batch_path.open("w", newline="", encoding="utf-8")
        self.sh = sample_path.open("w", newline="", encoding="utf-8")
        self.bw = csv.DictWriter(self.bh, fieldnames=["request_id", "condition", "stage", "round", "candidate_id", "feature_id", "candidate_value", "sample_count", "score_mean", "score_min", "score_max", "baseline_mean", "mean_score_drop", "elapsed_seconds", "status"])
        self.sw = csv.DictWriter(self.sh, fieldnames=["request_id", "condition", "stage", "round", "candidate_id", "feature_id", "candidate_value", "probe_position", "probe_local_row", "probe_global_source_row", "score", "baseline_score", "score_drop", "status"])
        self.bw.writeheader(); self.sw.writeheader(); self.n = self.batches = self.samples = 0; self.local = local; self.global_rows = global_rows

    def record(self, stage: str, round_number: int, candidate_id: str, feature_id: int | None, value: float | None, values: np.ndarray, baseline: np.ndarray, elapsed: float) -> None:
        self.n += 1; request = f"{CONDITION}-{self.n:06d}"; values = np.asarray(values); baseline = np.asarray(baseline); drops = baseline - values
        self.bw.writerow({"request_id": request, "condition": CONDITION, "stage": stage, "round": round_number, "candidate_id": candidate_id, "feature_id": "" if feature_id is None else feature_id, "candidate_value": "" if value is None else value, "sample_count": len(values), "score_mean": float(values.mean()), "score_min": float(values.min()), "score_max": float(values.max()), "baseline_mean": float(baseline.mean()), "mean_score_drop": float(drops.mean()), "elapsed_seconds": elapsed, "status": "complete"})
        for pos, (score, base, drop, local, global_row) in enumerate(zip(values, baseline, drops, self.local, self.global_rows)):
            self.sw.writerow({"request_id": request, "condition": CONDITION, "stage": stage, "round": round_number, "candidate_id": candidate_id, "feature_id": "" if feature_id is None else feature_id, "candidate_value": "" if value is None else value, "probe_position": pos, "probe_local_row": int(local), "probe_global_source_row": int(global_row), "score": float(score), "baseline_score": float(base), "score_drop": float(drop), "status": "complete"})
        self.bh.flush(); self.sh.flush(); self.batches += 1; self.samples += len(values)

    def close(self) -> None:
        self.bh.close(); self.sh.close()


def main() -> None:
    if OUTPUT.exists() and any(OUTPUT.iterdir()): raise FileExistsError(f"Output already exists and is non-empty: {OUTPUT}")
    OUTPUT.mkdir(parents=True, exist_ok=True); started = time.time()
    x = np.memmap(DATA / "X.dat", dtype="float32", mode="r", shape=(ROWS, FEATURES)); y = np.memmap(DATA / "y.dat", dtype="int32", mode="r", shape=(ROWS,))
    development = np.load(ART / "attacker_lightgbm_optuna_seed2026" / "development_attacker_rows.npy", allow_pickle=False)
    source = json.loads((SOURCE_RUN / "queryscore_trigger.json").read_text(encoding="utf-8")); local_probe = np.asarray(source["metadata"]["probe_local_row_indices"], dtype=np.int64); probe_rows = development[local_probe]; global_probe = np.asarray(source["metadata"]["probe_global_source_rows"], dtype=np.int64)
    if len(probe_rows) != PROBES or not np.all(np.asarray(y[probe_rows]) == 1): raise AssertionError("Frozen probe rows are invalid")
    probes = np.asarray(x[probe_rows], dtype=np.float32)
    candidates = pd.read_csv(SOURCE_RUN / "candidate_feature_values.csv"); candidates.insert(0, "candidate_id", [f"candidate_{i:03d}" for i in range(len(candidates))])
    if len(candidates) != 45: raise AssertionError("Expected 45 frozen candidates")
    candidates.to_csv(OUTPUT / "candidate_feature_values.csv", index=False)
    pd.DataFrame({"probe_position": np.arange(PROBES), "person1_attacker_pool_local_row": probe_rows, "person1_global_source_row": global_probe, "probe_sha256": source["metadata"]["probe_sha256"]}).to_csv(OUTPUT / "probe_manifest.csv", index=False)
    model = joblib.load(RF_MODEL); ledger = Ledger(OUTPUT / "query_batch_ledger.csv", OUTPUT / "query_sample_ledger.csv", probe_rows, global_probe)
    base_start = time.time(); base = scores(model, probes); ledger.record("baseline", 0, "baseline", None, None, base, base, time.time() - base_start)
    ranked_rows = []
    for _, candidate in candidates.iterrows():
        modified = probes.copy(); feature = int(candidate.feature_id); value = float(candidate.candidate_value); modified[:, feature] = np.float32(value); qstart = time.time(); values = scores(model, modified); ledger.record("single_candidate", 0, str(candidate.candidate_id), feature, value, values, base, time.time() - qstart); drops = base - values
        ranked_rows.append({"candidate_id": str(candidate.candidate_id), "feature_id": feature, "feature_name": str(candidate.feature_name), "candidate_source": str(candidate.candidate_source), "candidate_value": value, "mean_score_drop": float(drops.mean()), "median_score_drop": float(np.median(drops)), "min_score_drop": float(drops.min()), "max_score_drop": float(drops.max()), "flip_to_benign_count": int(np.sum(values < THRESHOLD)), "flip_to_benign_fraction": float(np.mean(values < THRESHOLD)), "rank_score": float(drops.mean())})
    ranked = pd.DataFrame(ranked_rows).sort_values(["rank_score", "mean_score_drop", "flip_to_benign_fraction"], ascending=[False, False, False]).reset_index(drop=True)
    current_x, current_scores = probes.copy(), base.copy(); selected = []; used: set[int] = set()
    for step in range(1, MAX_TRIGGER + 1):
        best = best_x = best_scores = None; best_objective = -np.inf
        for _, candidate in ranked.iterrows():
            feature = int(candidate.feature_id)
            if feature in used: continue
            trial = current_x.copy(); value = float(candidate.candidate_value); trial[:, feature] = np.float32(value); qstart = time.time(); values = scores(model, trial); ledger.record("greedy_trial", step, str(candidate.candidate_id), feature, value, values, current_scores, time.time() - qstart); drops = current_scores - values; objective = float(drops.mean())
            if objective > best_objective:
                best_objective, best_x, best_scores = objective, trial, values
                best = {"step": step, "candidate_id": str(candidate.candidate_id), "feature_id": feature, "feature_name": str(candidate.feature_name), "candidate_source": str(candidate.candidate_source), "candidate_value": value, "single_pair_rank_score": float(candidate.rank_score), "single_pair_mean_score_drop": float(candidate.mean_score_drop), "incremental_mean_score_drop": objective, "incremental_median_score_drop": float(np.median(drops)), "incremental_std_score_drop": float(np.std(drops)), "incremental_quantile_score_drop": float(np.quantile(drops, .25)), "trigger_mean_score": float(values.mean()), "trigger_flip_to_benign_fraction": float(np.mean(values < THRESHOLD))}
        if best is None: break
        current_x, current_scores = best_x, best_scores; used.add(int(best["feature_id"])); selected.append(best)
    ledger.close(); ranked.to_csv(OUTPUT / f"{CONDITION}_scored_candidates.csv", index=False)
    pairs = [[int(row["feature_id"]), float(row["candidate_value"])] for row in selected]; drops = base - current_scores
    metadata = {"condition": CONDITION, "probe_samples": PROBES, "threshold_for_flip_reporting": THRESHOLD, "objective": "mean_score_drop", "candidate_count": len(candidates), "max_trigger_size": MAX_TRIGGER, "selected_pair_count": len(selected), "selected_feature_ids": [int(row["feature_id"]) for row in selected], "selected_pairs": pairs, "final_mean_score_drop": float(drops.mean()), "final_median_score_drop": float(np.median(drops)), "final_quantile_25_score_drop": float(np.quantile(drops, .25)), "final_flip_to_benign_fraction": float(np.mean(current_scores < THRESHOLD)), "elapsed_seconds": time.time() - started, "query_batch_count": ledger.batches, "query_sample_count": ledger.samples}
    trigger = {"condition": CONDITION, "dataset": "EMBER2024 Win64", "feature_group": "problem_space_conservative", "selection_method": "original_queryscore_mean_greedy", "objective": "mean score drop", "candidate_source": "frozen Person 1 candidate set", "probe_source": "frozen 500 Person 1 development malware rows", "score_provider": "Person 2 clean Random Forest score oracle", "model_sha256": sha(RF_MODEL), "threshold_for_flip_reporting": THRESHOLD, "feature_value_pairs": pairs, "metadata": metadata}
    write_json(OUTPUT / f"{CONDITION}_queryscore_trigger.json", trigger); pd.DataFrame.from_records(selected).to_csv(OUTPUT / f"{CONDITION}_queryscore_trigger.csv", index=False)
    write_json(OUTPUT / "run_manifest.json", {"status": "complete", "created_utc": datetime.now(timezone.utc).isoformat(), "condition": CONDITION, "candidate_source_artifact": str((SOURCE_RUN / "candidate_feature_values.csv").resolve()), "candidate_count": len(candidates), "feature_group_size": 19, "probe_count": len(probes), "probe_rows_frozen": True, "candidate_values_frozen": True, "model_sha256": sha(RF_MODEL), "model_reference": str(RF_MODEL.resolve()), "selection_method": "original_queryscore_mean_greedy", "batch_size": BATCH, "max_trigger_size": MAX_TRIGGER, "unique_features": True, "previous_results_preserved": True, "elapsed_seconds": time.time() - started})
    (OUTPUT / "README.md").write_text("# Random Forest Person 2-score QueryScore experiment\n\nThe 45 candidate values and 500 probe rows are frozen from the earlier query experiment. The same 19-step greedy selection procedure uses scores from the clean Person 2 Random Forest. Earlier artifacts remain untouched.\n", encoding="utf-8")
    lines = [f"{sha(p)}  {p.name}\n" for p in sorted(OUTPUT.iterdir()) if p.is_file() and p.name != "checksums.sha256"]; (OUTPUT / "checksums.sha256").write_text("".join(lines), encoding="utf-8")
    print(json.dumps({"status": "complete", "output": str(OUTPUT), "metadata": metadata}, indent=2), flush=True)


if __name__ == "__main__": main()
