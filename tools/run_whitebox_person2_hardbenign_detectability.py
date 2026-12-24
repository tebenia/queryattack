"""Run paper-style detectability diagnostics for the Person 2 hard-benign run.

The detector layer follows the established paper settings:

* hybrid detector features: the 19 trigger features plus modified-model
  SHAP-ranked features up to top-32;
* MinMax scaling to [-1, 1];
* Isolation Forest with contamination 0.02;
* Spectral Signature with a 2% removal budget; and
* HDBSCAN with min-cluster 0.5%, min-samples 0.1%, threshold maximum 10%, and
  min-keep 0.2.

The detector matrix reproduces the modified Person 2 benign training rows:
58,200 unchanged benign rows plus 1,800 triggered hard-benign carrier rows.
No model or data from the other carrier condition is used.
"""

from __future__ import annotations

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

from run_whitebox_lightgbm import (
    batched_indices,
    find_partition,
    load_partition,
    sha256,
    write_json,
)
from run_whitebox_person2_exact import apply_trigger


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


DATA_ROOT = ROOT / "artifacts" / "blackbox_temporal_win64_seed2026"
MULTISEED_ROOT = ROOT / "artifacts" / "whitebox_person2_lightgbm_hardbenign_multiseed_2026_2030"
EXACT_ROOT = ROOT / "artifacts" / "whitebox_person2_lightgbm_exact_seed2026"
OUTPUT_ROOT = ROOT / "artifacts" / "whitebox_person2_hardbenign_detectability_fixed_v2_2026_2030"
SEEDS = (2026, 2027, 2028, 2029, 2030)
SELECTORS = ("corr_count_abs_shap", "count_abs_shap", "min_population", "quantile_95")
METHODS = ("hdbscan", "isolation_forest", "spectral_signature")
TRIGGER_FEATURE_COUNT = 19
TOP_K = 32
BATCH_SIZE = 4096
DETECTOR_RANDOM_STATE = 42


def write_checksums(root: Path) -> dict[str, str]:
    checksums: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name != "checksums_manifest.json":
            checksums[str(path.relative_to(root))] = sha256(path)
    write_json(root / "checksums_manifest.json", checksums)
    return checksums


def load_pairs(selector: str) -> list[dict[str, Any]]:
    path = EXACT_ROOT / "hard_benign" / "rate_03pct" / selector / "trigger.json"
    pairs = json.loads(path.read_text(encoding="utf-8"))["feature_value_pairs"]
    if len(pairs) != TRIGGER_FEATURE_COUNT:
        raise AssertionError(f"{selector}: expected 19 trigger pairs, got {len(pairs)}")
    return pairs


def select_hybrid_features(
    model: lgb.Booster,
    X_benign: np.ndarray,
    trigger_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    feature_mass = np.zeros(X_benign.shape[1], dtype=np.float64)
    for positions in batched_indices(np.arange(X_benign.shape[0], dtype=np.int64), BATCH_SIZE):
        contributions = np.asarray(
            model.predict(np.asarray(X_benign[positions], dtype=np.float32), pred_contrib=True, num_threads=4),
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


def detector_run(
    method: str,
    X_detector: np.ndarray,
    poison_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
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
            total_train_rows=120000,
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
    if OUTPUT_ROOT.exists():
        raise FileExistsError(f"Output exists: {OUTPUT_ROOT}")
    OUTPUT_ROOT.mkdir(parents=True)

    train_dir = find_partition(DATA_ROOT, week_min=21, week_max=44, rows=120000)
    X_train, y_train, train_info = load_partition(train_dir)
    X_person2_benign = np.asarray(X_train[np.asarray(y_train) == 0], dtype=np.float32)
    selected_positions = np.load(
        EXACT_ROOT / "hard_benign" / "rate_03pct" / "selected_person2_benign_positions.npy",
        allow_pickle=False,
    ).astype(np.int64, copy=False)
    clean_positions = np.ones(X_person2_benign.shape[0], dtype=bool)
    clean_positions[selected_positions] = False
    X_clean_benign = X_person2_benign[clean_positions]
    carrier_bases = X_person2_benign[selected_positions]
    if X_clean_benign.shape[0] + carrier_bases.shape[0] != X_person2_benign.shape[0]:
        raise AssertionError("The replacement-style Person 2 benign matrix changed size")

    all_results: list[dict[str, Any]] = []
    for seed in SEEDS:
        seed_dir = OUTPUT_ROOT / f"seed_{seed}"
        seed_dir.mkdir()
        for selector in SELECTORS:
            selector_dir = seed_dir / selector
            selector_dir.mkdir()
            model_path = MULTISEED_ROOT / f"seed_{seed}" / selector / "person2_modified_lightgbm.txt"
            model = lgb.Booster(model_file=str(model_path))
            pairs = load_pairs(selector)
            trigger_ids = np.asarray([int(pair["feature_id"]) for pair in pairs], dtype=np.int64)
            carriers_triggered = apply_trigger(carrier_bases, pairs)
            # The detector input must reproduce the modified training artifact:
            # the selected original benign rows are absent, and their triggered
            # copies are present instead.
            X_benign_artifact = np.concatenate([X_clean_benign, carriers_triggered], axis=0)
            poison_mask = np.concatenate(
                [
                    np.zeros(X_clean_benign.shape[0], dtype=bool),
                    np.ones(carriers_triggered.shape[0], dtype=bool),
                ]
            )
            if int(np.sum(poison_mask)) != 1800 or X_benign_artifact.shape[0] != 60000:
                raise AssertionError("The detector input does not match the 3% modified benign training matrix")
            feature_ids, shap_order = select_hybrid_features(model, X_benign_artifact, trigger_ids)
            np.save(selector_dir / "selected_detector_feature_ids.npy", feature_ids, allow_pickle=False)
            pd.DataFrame(
                {
                    "detector_rank": np.arange(1, feature_ids.shape[0] + 1),
                    "feature_id": feature_ids,
                    "is_trigger_feature": np.isin(feature_ids, trigger_ids),
                }
            ).to_csv(selector_dir / "selected_detector_features.csv", index=False)
            X_detector = MinMaxScaler(feature_range=(-1, 1)).fit_transform(X_benign_artifact[:, feature_ids])

            for method in METHODS:
                method_dir = selector_dir / method
                method_dir.mkdir()
                scores, remove_mask, details = detector_run(method, X_detector, poison_mask)
                metrics = removal_metrics(poison_mask, remove_mask)
                score_frame = pd.DataFrame(
                    {
                        "person2_benign_local_row": np.arange(X_benign_artifact.shape[0], dtype=np.int64),
                        "is_triggered_carrier": poison_mask,
                        "suspicious_score": scores,
                        "remove": remove_mask,
                    }
                )
                score_frame.to_csv(method_dir / "suspicious_scores.csv", index=False)
                result = {
                    "seed": seed,
                    "selector": selector,
                    "method": method,
                    "sampling_strategy": "hard_benign",
                    "rate_percent": 3.0,
                    "carrier_count": int(np.sum(poison_mask)),
                        "benign_rows_scored": int(X_benign_artifact.shape[0]),
                        "clean_reference_rows": int(X_clean_benign.shape[0]),
                    "selected_detector_features": int(feature_ids.shape[0]),
                    "trigger_features": int(trigger_ids.shape[0]),
                    "feature_mode": "hybrid",
                    "top_k": TOP_K,
                    "detector_random_state": DETECTOR_RANDOM_STATE,
                    "trigger_sha256": sha256(EXACT_ROOT / "hard_benign" / "rate_03pct" / selector / "trigger.json"),
                    "modified_model_sha256": sha256(model_path),
                    "selected_feature_ids": feature_ids.tolist(),
                    "shap_rank_top_10": shap_order[:10].tolist(),
                    "detector_details": details,
                    "removal_metrics": metrics,
                }
                write_json(method_dir / "detectability_results.json", result)
                all_results.append(result)
                print(
                    f"seed {seed} {selector} {method}: "
                    f"recall={metrics['poison_recall']*100:.2f}% "
                    f"clean_fpr={metrics['clean_false_positive_rate']*100:.2f}% "
                    f"removed={metrics['removed_rows']}",
                    flush=True,
                )
            del model, X_detector

    rows = []
    for result in all_results:
        metrics = result["removal_metrics"]
        rows.append(
            {
                "seed": result["seed"],
                "selector": result["selector"],
                "method": result["method"],
                "poison_recall_percent": metrics["poison_recall"] * 100.0,
                "clean_false_positive_rate_percent": metrics["clean_false_positive_rate"] * 100.0,
                "removed_rows": metrics["removed_rows"],
                "removed_triggered_rows": metrics["removed_poisoned_rows"],
                "removed_clean_rows": metrics["removed_clean_rows"],
            }
        )
    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(OUTPUT_ROOT / "per_seed_detectability.csv", index=False)

    summaries = []
    tcrit = 2.7764451051977987
    for (selector, method), frame in per_seed.groupby(["selector", "method"], sort=True):
        output: dict[str, Any] = {"selector": selector, "method": method, "n_seeds": int(len(frame))}
        for column in ("poison_recall_percent", "clean_false_positive_rate_percent", "removed_rows"):
            values = frame[column].to_numpy(dtype=np.float64)
            mean = float(np.mean(values))
            sd = float(np.std(values, ddof=1))
            half = tcrit * sd / math.sqrt(len(values))
            output[f"{column}_mean"] = mean
            output[f"{column}_sd"] = sd
            output[f"{column}_ci95_low"] = mean - half
            output[f"{column}_ci95_high"] = mean + half
        summaries.append(output)
    summary_frame = pd.DataFrame(summaries).sort_values(["selector", "method"])
    summary_frame.to_csv(OUTPUT_ROOT / "mean_sd_ci95_detectability.csv", index=False)
    write_json(
        OUTPUT_ROOT / "run_manifest.json",
        {
            "status": "complete",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "seeds": list(SEEDS),
            "selectors": list(SELECTORS),
            "methods": list(METHODS),
            "sampling_strategy": "hard_benign",
            "rate_percent": 3.0,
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
            "training_partition": train_info,
            "carrier_positions_frozen": True,
            "final_test_used": False,
            "transferability_run": False,
            "elapsed_seconds": time.time() - started,
        },
    )
    (OUTPUT_ROOT / "README.md").write_text(
        "# Person 2-only hard-benign detectability\n\n"
        "This run applies the paper-style detector layer to the current Person 2 "
        "feature-vector training matrices. It uses only the 3% hard-benign condition, "
        "the modified benign matrix of 58,200 unchanged rows plus 1,800 triggered "
        "Person 2 rows, hybrid top-32 detector features, and "
        "five Person 2 LightGBM seeds. Detector metrics report triggered-row recall "
        "and clean-row false-positive rate. The final-test partition and transferability "
        "are not used.\n",
        encoding="utf-8",
    )
    checksums = write_checksums(OUTPUT_ROOT)
    print(
        json.dumps(
            {
                "status": "complete",
                "seeds": list(SEEDS),
                "selectors": list(SELECTORS),
                "methods": list(METHODS),
                "checksum_files": len(checksums),
                "output_root": str(OUTPUT_ROOT),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
