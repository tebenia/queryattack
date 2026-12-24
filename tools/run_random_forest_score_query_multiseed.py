"""Evaluate the Random Forest Person 2-score trigger over five seeds and four rates."""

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
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]; ART = ROOT / "artifacts"
PART = ART / "blackbox_temporal_win64_seed2026"; PERSON1_POOL = PART / "attacker_pool"; PERSON2_TRAIN = PART / "victim_train"; HOLD = ART / "confirmation_holdout_unused_weeks21_44_seed2026"
RANKING = ART / "attacker_queryscore_in_sample_fit_seed2026" / "fit_benign_carrier_ranking.csv"
SURROGATE_SELECTION = ART / "person2_score_query_experiment_seed2026"; ORACLE_SELECTION = ART / "random_forest_score_query_experiment_seed2026"
SEED2026_ROOT = ART / "cross_model_transfer_rates_03_05_07_10_seed2026_randomforest_mlp_fixed_defaults" / "random_forest"; EXT_ROOT = ART / "cross_model_transfer_rates_03_05_07_10_seed2026_2030_five_seeds_extension" / "random_forest"
OUTPUT = ART / "random_forest_score_query_multiseed_evaluation_2026_2030"
ROWS, FEATURES, BASE_BENIGN, THREADS = 120_000, 2_568, 60_000, -1; SEEDS = (2026, 2027, 2028, 2029, 2030); RATES = (3, 5, 7, 10)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""): h.update(block)
    return h.hexdigest()


def write_json(path: Path, payload: dict[str, Any]) -> None: path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def model_path(seed: int, rate: int, kind: str) -> Path:
    root = SEED2026_ROOT if seed == 2026 else EXT_ROOT / f"seed_{seed}"
    return root / f"rate_{rate:02d}pct" / f"{kind}_model.joblib"


def clean_path(seed: int) -> Path: return (SEED2026_ROOT if seed == 2026 else EXT_ROOT / f"seed_{seed}") / "clean_model.joblib"


def carrier_path(seed: int, rate: int) -> Path:
    root = SEED2026_ROOT if seed == 2026 else EXT_ROOT / f"seed_{seed}"
    return root / f"rate_{rate:02d}pct" / "selected_carriers.csv"


def threshold(seed: int) -> float:
    if seed == 2026: return float(pd.read_csv(SEED2026_ROOT / "per_rate_results.csv").iloc[0]["threshold"])
    return float(json.loads((EXT_ROOT / f"seed_{seed}" / "clean_reference.json").read_text())['threshold'])


def make_model(seed: int) -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=100, max_leaf_nodes=64, max_features="sqrt", n_jobs=THREADS, random_state=seed)


def score(model: RandomForestClassifier, X: np.ndarray) -> np.ndarray:
    out = np.empty(len(X), dtype=np.float64)
    for start in range(0, len(X), 4096): out[start:min(start + 4096, len(X))] = model.predict_proba(np.asarray(X[start:min(start + 4096, len(X))], dtype=np.float32))[:, 1]
    return out


def trigger_score(model: RandomForestClassifier, X: np.ndarray, malware_rows: np.ndarray, pairs: list[dict[str, Any]]) -> np.ndarray:
    out = np.empty(len(malware_rows), dtype=np.float64)
    for start in range(0, len(malware_rows), 2048):
        stop = min(start + 2048, len(malware_rows)); modified = np.asarray(X[malware_rows[start:stop]], dtype=np.float32).copy()
        for pair in pairs: modified[:, int(pair["feature_id"])] = np.float32(pair["candidate_value"])
        out[start:stop] = model.predict_proba(modified)[:, 1]
    return out


def binary_metrics(y: np.ndarray, s: np.ndarray, t: float) -> dict[str, Any]:
    pred = s >= t; tn, fp, fn, tp = map(int, confusion_matrix(y, pred, labels=[0, 1]).ravel())
    return {"rows": len(y), "threshold": t, "accuracy_pct": float(accuracy_score(y, pred) * 100), "roc_auc": float(roc_auc_score(y, s)), "false_positive_rate_pct": 100 * fp / max(fp + tn, 1), "false_negative_rate_pct": 100 * fn / max(fn + tp, 1), "tn": tn, "fp": fp, "fn": fn, "tp": tp}


def train_oracle(X: np.ndarray, y: np.ndarray, carriers: np.ndarray, pairs: list[dict[str, Any]], seed: int, path: Path) -> tuple[RandomForestClassifier, float, str]:
    triggered = np.asarray(carriers, dtype=np.float32).copy()
    for pair in pairs: triggered[:, int(pair["feature_id"])] = np.float32(pair["candidate_value"])
    augmented = np.empty((len(X) + len(triggered), FEATURES), dtype=np.float32); augmented[:len(X)] = X; augmented[len(X):] = triggered
    labels = np.concatenate([np.asarray(y, dtype=np.int32), np.zeros(len(triggered), dtype=np.int32)])
    model = make_model(seed); start = time.time(); model.fit(augmented, labels); elapsed = time.time() - start; joblib.dump(model, path, compress=1); digest = sha(path)
    del augmented, labels, triggered; gc.collect(); return model, elapsed, digest


def aggregate(values: list[float]) -> tuple[float, float, float, float]:
    mean = float(np.mean(values)); sd = float(np.std(values, ddof=1)); half = 2.7764451051977987 * sd / math.sqrt(len(values)); return mean, sd, mean - half, mean + half


def main() -> None:
    if OUTPUT.exists() and any(OUTPUT.iterdir()): raise FileExistsError(f"Output already exists and is non-empty: {OUTPUT}")
    OUTPUT.mkdir(parents=True, exist_ok=True); started = time.time()
    X2 = np.memmap(PERSON2_TRAIN / "X.dat", dtype="float32", mode="r", shape=(ROWS, FEATURES)); y2 = np.memmap(PERSON2_TRAIN / "y.dat", dtype="int32", mode="r", shape=(ROWS,)); X1 = np.memmap(PERSON1_POOL / "X.dat", dtype="float32", mode="r", shape=(ROWS, FEATURES)); y1 = np.memmap(PERSON1_POOL / "y.dat", dtype="int32", mode="r", shape=(ROWS,)); HX = np.memmap(HOLD / "X.dat", dtype="float32", mode="r", shape=(ROWS, FEATURES)); hy = np.memmap(HOLD / "y.dat", dtype="int32", mode="r", shape=(ROWS,)); malware = np.flatnonzero(hy == 1).astype(np.int64)
    ranking = pd.read_csv(RANKING); global_rows = np.load(PERSON1_POOL / "global_source_rows.npy", allow_pickle=False)
    surrogate = json.loads((SURROGATE_SELECTION / "person1_surrogate_queryscore_trigger.json").read_text())["feature_value_pairs"]
    oracle_raw = json.loads((ORACLE_SELECTION / "person2_random_forest_score_oracle_queryscore_trigger.json").read_text())["feature_value_pairs"]
    oracle = [{"feature_id": int(p[0]), "candidate_value": float(p[1])} if isinstance(p, list) else p for p in oracle_raw]; triggers = {"person1_surrogate": surrogate, "person2_random_forest_score_oracle": oracle}
    rows = []
    for seed in SEEDS:
        t = threshold(seed)
        for rate in RATES:
            count = round(BASE_BENIGN * rate / 100); carrier_rows = ranking.iloc[:count]["attacker_pool_local_row"].to_numpy(dtype=np.int64); expected = pd.read_csv(carrier_path(seed, rate))["attacker_pool_local_row"].to_numpy(dtype=np.int64)
            if not np.array_equal(carrier_rows, expected): raise AssertionError(f"Carrier mismatch seed={seed} rate={rate}")
            carriers = np.asarray(X1[carrier_rows], dtype=np.float32).copy(); rate_dir = OUTPUT / f"seed_{seed}" / f"rate_{rate:02d}pct"; rate_dir.mkdir(parents=True, exist_ok=True); pd.DataFrame({"position": np.arange(count), "person1_pool_local_row": carrier_rows, "person1_global_source_row": global_rows[carrier_rows]}).to_csv(rate_dir / "selected_carriers.csv", index=False)
            control = joblib.load(model_path(seed, rate, "control")); surrogate_model = joblib.load(model_path(seed, rate, "poisoned")); control_unmodified = score(control, HX); surrogate_unmodified = score(surrogate_model, HX); surrogate_metrics = binary_metrics(np.asarray(hy), surrogate_unmodified, t)
            for condition, pairs in triggers.items():
                control_scores = trigger_score(control, HX, malware, pairs); cdir = rate_dir / condition; cdir.mkdir(parents=True, exist_ok=True)
                if condition == "person1_surrogate": model, fit_seconds, ref, digest, unmodified, model_metrics = surrogate_model, 0.0, model_path(seed, rate, "poisoned"), sha(model_path(seed, rate, "poisoned")), surrogate_unmodified, surrogate_metrics
                else:
                    ref = cdir / "person2_random_forest.joblib"; model, fit_seconds, digest = train_oracle(X2, y2, carriers, pairs, seed, ref); unmodified = score(model, HX); model_metrics = binary_metrics(np.asarray(hy), unmodified, t)
                evaluated_scores = trigger_score(model, HX, malware, pairs); control_asr = float(np.mean(control_scores < t) * 100); model_asr = float(np.mean(evaluated_scores < t) * 100)
                np.save(cdir / "control_triggered_malware_scores.npy", control_scores, allow_pickle=False); np.save(cdir / "model_unmodified_scores.npy", unmodified, allow_pickle=False); np.save(cdir / "model_triggered_malware_scores.npy", evaluated_scores, allow_pickle=False)
                result = {"condition": condition, "seed": seed, "rate_percent": rate, "carrier_count": count, "threshold": t, "trigger_sha256": sha(ORACLE_SELECTION / "person2_random_forest_score_oracle_queryscore_trigger.json") if condition != "person1_surrogate" else sha(SURROGATE_SELECTION / "person1_surrogate_queryscore_trigger.json"), "model_reference": str(ref.resolve()), "model_sha256": digest, "train_seconds": fit_seconds, "control": {"triggered_malware": {"unconditional_ASR_pct": control_asr}}, "model": {"unmodified": model_metrics, "triggered_malware": {"unconditional_ASR_pct": model_asr}}, "ASR_increase_over_trigger_specific_control_pp": model_asr - control_asr}
                write_json(cdir / "results.json", result); rows.append({"seed": seed, "rate_percent": rate, "condition": condition, "carrier_count": count, "control_ASR_percent": control_asr, "model_ASR_percent": model_asr, "ASR_increase_over_control_pp": model_asr - control_asr, "model_unmodified_accuracy_percent": model_metrics["accuracy_pct"], "model_unmodified_false_positive_rate_percent": model_metrics["false_positive_rate_pct"], "model_unmodified_false_negative_rate_percent": model_metrics["false_negative_rate_pct"], "train_seconds": fit_seconds}); print(f"seed {seed} rate {rate}% {condition}: control={control_asr:.2f}% model={model_asr:.2f}%", flush=True)
                if condition != "person1_surrogate": del model; gc.collect()
            del control, surrogate_model, control_unmodified, surrogate_unmodified, carriers; gc.collect()
    frame = pd.DataFrame(rows).sort_values(["rate_percent", "seed", "condition"]); frame.to_csv(OUTPUT / "per_seed_results.csv", index=False); pivot = frame.pivot(index=["seed", "rate_percent"], columns="condition", values="model_ASR_percent").reset_index(); pivot.columns.name = None; pivot = pivot.rename(columns={"person1_surrogate": "person1_surrogate_ASR_percent", "person2_random_forest_score_oracle": "person2_random_forest_score_oracle_ASR_percent"}); pivot["oracle_minus_surrogate_ASR_pp"] = pivot["person2_random_forest_score_oracle_ASR_percent"] - pivot["person1_surrogate_ASR_percent"]; pivot.to_csv(OUTPUT / "paired_comparison_per_seed.csv", index=False)
    summary = []
    for rate in RATES:
        rf = pivot[pivot.rate_percent == rate]; s = rf.person1_surrogate_ASR_percent.astype(float).tolist(); o = rf.person2_random_forest_score_oracle_ASR_percent.astype(float).tolist(); d = rf.oracle_minus_surrogate_ASR_pp.astype(float).tolist(); sm, ss, sl, sh = aggregate(s); om, os, ol, oh = aggregate(o); dm, ds, dl, dh = aggregate(d); summary.append({"rate_percent": rate, "n_seeds": len(rf), "person1_surrogate_ASR_mean": sm, "person1_surrogate_ASR_sd": ss, "person1_surrogate_ASR_ci95_low": sl, "person1_surrogate_ASR_ci95_high": sh, "person2_random_forest_score_oracle_ASR_mean": om, "person2_random_forest_score_oracle_ASR_sd": os, "person2_random_forest_score_oracle_ci95_low": ol, "person2_random_forest_score_oracle_ci95_high": oh, "oracle_minus_surrogate_ASR_pp_mean": dm, "oracle_minus_surrogate_ASR_pp_sd": ds, "oracle_minus_surrogate_ASR_pp_ci95_low": dl, "oracle_minus_surrogate_ASR_pp_ci95_high": dh})
    pd.DataFrame(summary).to_csv(OUTPUT / "mean_sd_ci95_by_rate.csv", index=False); write_json(OUTPUT / "run_manifest.json", {"status": "complete", "created_utc": datetime.now(timezone.utc).isoformat(), "seeds": list(SEEDS), "rates_percent": list(RATES), "conditions": list(triggers), "new_models_trained": 20, "existing_surrogate_models_reused": 20, "existing_control_models_reused": 20, "evaluation_holdout": str(HOLD.resolve()), "holdout_scope": "sample-disjoint weeks 21-44 confirmation set; not forward-time", "person2_training_partition": str(PERSON2_TRAIN.resolve()), "carrier_rule": "nested prefixes of the frozen Person 1 hard-benign ranking", "fixed_parameters": {"n_estimators": 100, "max_leaf_nodes": 64, "max_features": "sqrt", "n_jobs": -1}, "threshold_rule": "per-seed threshold from the corresponding clean Random Forest validation run", "selection_manifest": str((ORACLE_SELECTION / "run_manifest.json").resolve()), "previous_results_preserved": True, "elapsed_seconds": time.time() - started}); (OUTPUT / "README.md").write_text("# Random Forest Person 2-score QueryScore five-seed evaluation\n\nThis compares the frozen Person 1-surrogate trigger with a trigger selected from Person 2 Random Forest score feedback. Twenty existing Person 1-surrogate/control models are reused and twenty new Person 2-score Random Forest models are trained. Earlier results remain untouched.\n", encoding="utf-8"); lines = [f"{sha(p)}  {p.relative_to(OUTPUT)}\n" for p in sorted(OUTPUT.rglob("*")) if p.is_file() and p.name != "checksums.sha256"]; (OUTPUT / "checksums.sha256").write_text("".join(lines), encoding="utf-8"); print(json.dumps({"status": "complete", "output": str(OUTPUT), "summary": summary}, indent=2), flush=True)


if __name__ == "__main__": main()
