"""Score the shared 2% black-box update with Isolation Forest, HDBSCAN and Spectral Signature."""
from __future__ import annotations
import csv, hashlib, json, math, time
from datetime import datetime, timezone
from pathlib import Path

import hdbscan
import numpy as np
from hdbscan.prediction import approximate_predict
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import MinMaxScaler

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
PART = ART / "blackbox_temporal_win64_seed2026"
HOLD = ART / "confirmation_holdout_unused_weeks21_44_seed2026"
CARR = ART / "attacker_queryscore_in_sample_fit_seed2026"
RANK = CARR / "fit_benign_carrier_ranking.csv"
TRIG = CARR / "paired_carriers_600/queryscore_trigger.json"
OUT = ART / "blackbox_detectability_queryscore_hardbenign_p02_seed2026_cleanref"
NPOISON = 1200
DIM = 2568
RANDOM_STATE = 2026
FPR_TARGETS = (0.01, 0.05)
MODEL_CONTEXT = {
    "shared_data_applies_to": ["LightGBM", "HistGradientBoosting", "XGBoost", "CatBoost"],
    "poisoned_victim_fits_present_in_separated_split": ["HistGradientBoosting", "XGBoost", "CatBoost"],
    "lightgbm_note": "The separated-split LightGBM victim poison refit has not been run; the data-level result applies to the same proposed update rows.",
}

def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")

def threshold_at_fpr(scores, target):
    return float(np.quantile(np.asarray(scores, dtype=np.float64), 1.0 - target, method="higher"))

def summarize(condition, detector, validation_scores, carrier_scores, prevalence):
    y = np.r_[np.zeros(len(validation_scores), dtype=np.int8), np.ones(len(carrier_scores), dtype=np.int8)]
    scores = np.r_[validation_scores, carrier_scores]
    row = {
        "condition": condition,
        "detector": detector,
        "validation_benign_rows": int(len(validation_scores)),
        "attacker_carrier_rows": int(len(carrier_scores)),
        "evaluation_sample_carrier_prevalence_pct": 100.0 * len(carrier_scores) / len(y),
        "carrier_prevalence_in_benign_training_pct": 100.0 * prevalence,
        "auroc_carriers_vs_validation_benign": float(roc_auc_score(y, scores)),
        "average_precision_evaluation_sample": float(average_precision_score(y, scores)),
    }
    for target in FPR_TARGETS:
        threshold = threshold_at_fpr(validation_scores, target)
        actual_fpr = float(np.mean(validation_scores >= threshold))
        tpr = float(np.mean(carrier_scores >= threshold))
        ppv = (tpr * prevalence) / max(tpr * prevalence + actual_fpr * (1.0 - prevalence), 1e-15)
        key = f"fpr_{int(target * 100)}pct"
        row[f"{key}_threshold"] = threshold
        row[f"{key}_validation_actual_fpr_pct"] = 100.0 * actual_fpr
        row[f"{key}_carrier_detection_rate_pct"] = 100.0 * tpr
        row[f"{key}_estimated_precision_at_training_prevalence_pct"] = 100.0 * ppv
    return row

def fit_and_score(method, train, validation, carriers):
    if method == "isolation_forest":
        detector = IsolationForest(
            n_estimators=200, max_samples="auto", contamination="auto",
            random_state=RANDOM_STATE, n_jobs=1,
        )
        detector.fit(train)
        score_train = -detector.score_samples(train)
        score_validation = -detector.score_samples(validation)
        score_carriers = -detector.score_samples(carriers)
        return score_train, score_validation, score_carriers, {
            "algorithm": "IsolationForest", "n_estimators": 200, "max_samples": "auto",
            "contamination": "auto", "random_state": RANDOM_STATE, "n_jobs": 1,
        }

    if method == "hdbscan":
        detector = hdbscan.HDBSCAN(
            metric="euclidean", min_cluster_size=606, min_samples=122,
            core_dist_n_jobs=1, prediction_data=True,
        ).fit(train)
        train_labels = np.asarray(detector.labels_)
        train_strength = np.asarray(detector.probabilities_, dtype=np.float64)
        train_scores = 1.0 - train_strength
        train_scores[train_labels == -1] = 1.0
        valid_labels, valid_strength = approximate_predict(detector, validation)
        carrier_labels, carrier_strength = approximate_predict(detector, carriers)
        valid_scores = 1.0 - np.asarray(valid_strength, dtype=np.float64)
        carrier_scores = 1.0 - np.asarray(carrier_strength, dtype=np.float64)
        valid_scores[np.asarray(valid_labels) == -1] = 1.0
        carrier_scores[np.asarray(carrier_labels) == -1] = 1.0
        return train_scores, valid_scores, carrier_scores, {
            "algorithm": "HDBSCAN", "metric": "euclidean",
            "min_cluster_size": 606, "min_samples": 122,
            "core_dist_n_jobs": 1, "prediction_data": True,
            "training_noise_rows": int(np.sum(train_labels == -1)),
            "training_cluster_count_excluding_noise": int(len(set(train_labels.tolist()) - {-1})),
            "score_definition": "1 - membership_strength; noise points score 1",
        }

    if method == "spectral_signature":
        mean = np.mean(train, axis=0, dtype=np.float64).astype(np.float32)
        centered = train - mean
        # Only 19 trigger coordinates are used, so the exact leading right singular vector is tractable.
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
        vector = vh[0].astype(np.float32, copy=False)
        def scores(data):
            centered_data = data - mean
            return np.square(centered_data @ vector).astype(np.float64, copy=False)
        return scores(train), scores(validation), scores(carriers), {
            "algorithm": "Spectral Signature",
            "score_definition": "squared projection onto the leading right singular vector of centered trigger-subspace benign training data",
            "svd": "numpy.linalg.svd, full_matrices=False",
        }
    raise ValueError(method)

def main():
    if OUT.exists() and any(OUT.iterdir()):
        raise RuntimeError(f"Output directory already contains files; inspect before rerunning: {OUT}")
    started = time.time()
    data_manifest = json.loads((PART / "manifest.json").read_text())
    assert data_manifest["status"] == "complete"
    assert json.loads((HOLD / "partition.json").read_text())["rows"] == 120000

    train_dir, val_dir = PART / "victim_train", PART / "victim_validation"
    train_y = np.memmap(train_dir / "y.dat", dtype="int32", mode="r")
    val_y = np.memmap(val_dir / "y.dat", dtype="int32", mode="r")
    train_X = np.memmap(train_dir / "X.dat", dtype="float32", mode="r", shape=(120000, DIM))
    val_X = np.memmap(val_dir / "X.dat", dtype="float32", mode="r", shape=(80000, DIM))
    benign_rows = np.flatnonzero(train_y == 0)
    validation_benign = np.flatnonzero(val_y == 0)
    assert len(benign_rows) == 60000 and len(validation_benign) == 40000

    trigger_doc = json.loads(TRIG.read_text())
    pairs = trigger_doc["feature_value_pairs"]
    feature_ids = np.array([int(p["feature_id"]) for p in pairs], dtype=np.int64)
    assert len(feature_ids) == 19 and len(np.unique(feature_ids)) == 19
    feature_to_column = {int(feature_id): column for column, feature_id in enumerate(feature_ids)}
    with RANK.open(newline="") as f:
        ranked = list(csv.DictReader(f))
    chosen = ranked[:NPOISON]
    carrier_rows = np.array([int(r["attacker_pool_local_row"]) for r in chosen], dtype=np.int64)
    carrier_hashes = {r["sha256"] for r in chosen}

    attacker_X = np.memmap(PART / "attacker_pool/X.dat", dtype="float32", mode="r", shape=(120000, DIM))
    attacker_y = np.memmap(PART / "attacker_pool/y.dat", dtype="int32", mode="r")
    assert np.all(attacker_y[carrier_rows] == 0)
    for folder in (train_dir, val_dir, PART / "final_test", HOLD):
        with (folder / "metadata.csv").open(newline="") as f:
            if carrier_hashes.intersection(r["sha256"] for r in csv.DictReader(f)):
                raise RuntimeError(f"Carrier overlap found in {folder}")

    clean_benign = np.asarray(train_X[np.ix_(benign_rows, feature_ids)], dtype=np.float32)
    carrier_original = np.asarray(attacker_X[np.ix_(carrier_rows, feature_ids)], dtype=np.float32)
    carrier_poisoned = carrier_original.copy()
    for pair in pairs:
        carrier_poisoned[:, feature_to_column[int(pair["feature_id"])]] = np.float32(pair["candidate_value"])
    validation = np.asarray(val_X[np.ix_(validation_benign, feature_ids)], dtype=np.float32)
    assert not np.array_equal(carrier_original, carrier_poisoned)

    prevalence = NPOISON / float(len(benign_rows) + NPOISON)
    conditions = {
        "control_unmodified_carriers": carrier_original,
        "poison_triggered_carriers": carrier_poisoned,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    all_rows = []
    row_scores = []
    configs = {}
    for condition, carriers in conditions.items():
        # Fit the preprocessing and detector reference only on clean victim benign rows.
        # Score validation and carrier rows out of sample under the same mapping.
        scaler = MinMaxScaler(feature_range=(-1, 1))
        train_scaled = scaler.fit_transform(clean_benign).astype(np.float32, copy=False)
        valid_scaled = scaler.transform(validation).astype(np.float32, copy=False)
        carrier_scaled = scaler.transform(carriers).astype(np.float32, copy=False)
        configs[condition] = {
            "detector_reference_rows": int(len(train_scaled)),
            "victim_clean_benign_rows": int(len(clean_benign)),
            "attacker_carrier_rows_scored_out_of_sample": NPOISON,
            "validation_clean_benign_rows": int(len(valid_scaled)),
        }
        for method in ("isolation_forest", "hdbscan", "spectral_signature"):
            t0 = time.time()
            _, validation_scores, carrier_scores, detector_config = fit_and_score(
                method, train_scaled, valid_scaled, carrier_scaled
            )
            row = summarize(condition, method, validation_scores, carrier_scores, prevalence)
            row["detector_fit_seconds"] = time.time() - t0
            row["detector_config_json"] = json.dumps(detector_config, sort_keys=True)
            all_rows.append(row)
            for i, score in enumerate(carrier_scores):
                row_scores.append({
                    "condition": condition, "detector": method,
                    "attacker_carrier_rank": i + 1,
                    "attacker_pool_local_row": int(carrier_rows[i]),
                    "sha256": chosen[i]["sha256"],
                    "suspicious_score": float(score),
                })
            print(f"{condition} {method}: AUROC={row['auroc_carriers_vs_validation_benign']:.4f} "
                  f"recall@1%FPR={row['fpr_1pct_carrier_detection_rate_pct']:.2f}% "
                  f"recall@5%FPR={row['fpr_5pct_carrier_detection_rate_pct']:.2f}% "
                  f"elapsed={row['detector_fit_seconds']/60:.1f}min", flush=True)
        del train_scaled, valid_scaled, carrier_scaled, scaler

    # Paired effect: difference in carrier flag rates at the same clean-validation FPR.
    by_key = {(r["condition"], r["detector"]): r for r in all_rows}
    paired = []
    for detector in ("isolation_forest", "hdbscan", "spectral_signature"):
        control = by_key[("control_unmodified_carriers", detector)]
        poison = by_key[("poison_triggered_carriers", detector)]
        paired.append({
            "detector": detector,
            "control_carrier_detection_rate_at_nominal_1pct_target": control["fpr_1pct_carrier_detection_rate_pct"],
            "poison_detection_recall_at_nominal_1pct_target": poison["fpr_1pct_carrier_detection_rate_pct"],
            "poison_minus_control_detection_pp_at_nominal_1pct_target": poison["fpr_1pct_carrier_detection_rate_pct"] - control["fpr_1pct_carrier_detection_rate_pct"],
            "control_carrier_detection_rate_at_nominal_5pct_target": control["fpr_5pct_carrier_detection_rate_pct"],
            "poison_detection_recall_at_nominal_5pct_target": poison["fpr_5pct_carrier_detection_rate_pct"],
            "poison_minus_control_detection_pp_at_nominal_5pct_target": poison["fpr_5pct_carrier_detection_rate_pct"] - control["fpr_5pct_carrier_detection_rate_pct"],
        })
    import pandas as pd
    pd.DataFrame(all_rows).to_csv(OUT / "detectability_summary.csv", index=False)
    pd.DataFrame(paired).to_csv(OUT / "paired_trigger_effect.csv", index=False)
    pd.DataFrame(row_scores).to_csv(OUT / "carrier_scores.csv", index=False)

    manifest = {
        "status": "complete",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.time() - started,
        "dataset": "EMBER2024 Win64 separated attacker/victim protocol",
        "training_split": "victim_train weeks 21-44; validation benign weeks 45-52",
        "carrier_source": "hard-benign attacker fit pool weeks 1-20",
        "trigger_method": "attacker LightGBM Original QueryScore",
        "trigger_sha256": sha(TRIG),
        "carrier_ranking_sha256": sha(RANK),
        "selected_trigger_feature_count": len(feature_ids),
        "selected_trigger_feature_ids": feature_ids.tolist(),
        "detector_feature_access": "trigger feature coordinates are supplied to the detector; trigger-aware feature-subspace diagnostic",
        "control": "same 1,200 attacker carrier identities, feature values unchanged",
        "poison": "same 1,200 carrier identities with the 19 QueryScore trigger feature values applied",
        "victim_clean_benign_reference_rows": len(clean_benign),
        "attacker_carrier_rows": NPOISON,
        "poison_prevalence_among_benign_fit_rows": prevalence,
        "validation_benign_rows_for_thresholds": len(validation),
        "threshold_calibration": "held-out victim validation benign scores; report carrier detection at 1% and 5% clean FPR; realized FPR is recorded because tied scores may prevent exact targets",
        "detector_fit_reference": "60,000 clean victim training benign rows only; carriers and validation rows scored out of sample",
        "model_context": MODEL_CONTEXT,
        "model_independence": "Detectors use only the shared PE feature rows, not LightGBM/HGB/XGBoost/CatBoost predictions or parameters. With identical update data and trigger coordinates, their scores apply to each classifier.",
        "detectors": {
            "isolation_forest": {"n_estimators": 200, "contamination": "auto", "random_state": RANDOM_STATE, "n_jobs": 1},
            "hdbscan": {"min_cluster_size": 606, "min_samples": 122, "metric": "euclidean", "core_dist_n_jobs": 1},
            "spectral_signature": {"feature_space": "centered 19-column trigger subspace", "score": "squared leading singular-vector projection"},
        },
        "versions": {
            "hdbscan": __import__("importlib.metadata", fromlist=["version"]).version("hdbscan"),
            "numpy": np.__version__,
        },
        "limitations": [
            "Trigger feature coordinates are known to this diagnostic, so results are trigger-aware and should not be claimed as fully trigger-blind black-box defense performance.",
            "No samples are removed and no victim model is retrained; this measures detectability only.",
            "Precision estimates use the 1,200/61,200 benign training prevalence and validation-benign false-positive rates.",
        ],
    }
    write_json(OUT / "run_manifest.json", manifest)
    (OUT / "README.md").write_text(
        "# Shared black-box training-data detectability\n\n"
        "This clean-reference run fits each detector on 60,000 clean victim benign training rows, then scores validation and carrier rows out of sample. It is one detector evaluation for the shared 2% update data used by the separated-data HGB, "
        "XGBoost and CatBoost experiments, and the same proposed LightGBM update. Isolation Forest, "
        "HDBSCAN and Spectral Signature score benign feature rows, not model predictions, so they do "
        "not need separate fits for each classifier when the training rows are identical.\n\n"
        "The control uses the 1,200 selected attacker carriers unchanged; the poison condition applies "
        "the fixed 19-feature QueryScore trigger to those same carrier identities. Detectors use those "
        "19 trigger coordinates, MinMax-scaled to [-1,1]. Thresholds are calibrated on the 40,000 "
        "held-out victim-validation benign rows at 1% and 5% false-positive targets. The output reports "
        "carrier detection for control and poison, including the paired difference attributable to the "
        "trigger. This is a trigger-aware feature-subspace diagnostic, not a trigger-blind defense claim. "
        "No rows are removed and no victim models are retrained.\n",
        encoding="utf-8",
    )
    with (OUT / "checksums.sha256").open("w") as f:
        for path in sorted(OUT.iterdir()):
            if path.is_file() and path.name != "checksums.sha256":
                f.write(f"{sha(path)}  {path.name}\n")
    print("COMPLETE", json.dumps({"output_dir": str(OUT), "rows": all_rows, "paired": paired}, indent=2), flush=True)

if __name__ == "__main__":
    main()
