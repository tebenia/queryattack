"""Run the Person 2-only whitebox flow across fixed LightGBM seeds.

Only the hard-benign carrier condition is included. The 3% hard-benign
carrier identities and the four selector triggers are frozen from the
completed seed-2026 exact run. The Person 2 LightGBM seed is varied across
2026--2030, while the data partitions, parameters, boosting rounds, trigger
records, carrier identities, threshold, and confirmation rows stay fixed.
"""

from __future__ import annotations

import csv
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from run_whitebox_lightgbm import (
    batched_indices,
    find_partition,
    find_person2_model_files,
    json_ready,
    load_partition,
    sha256,
    write_json,
)
from run_whitebox_person2_exact import (
    apply_trigger,
    asr_metrics,
    build_replaced_training,
    score_triggered_rows,
)


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "artifacts" / "blackbox_temporal_win64_seed2026"
CONFIRMATION_ROOT = ROOT / "artifacts" / "confirmation_holdout_unused_weeks21_44_seed2026"
EXACT_ROOT = ROOT / "artifacts" / "whitebox_person2_lightgbm_exact_seed2026"
OUTPUT_ROOT = ROOT / "artifacts" / "whitebox_person2_lightgbm_hardbenign_multiseed_2026_2030"
SEEDS = (2026, 2027, 2028, 2029, 2030)
SELECTORS = ("corr_count_abs_shap", "count_abs_shap", "min_population", "quantile_95")
RATE_PERCENT = 3.0
BATCH_SIZE = 4096


def write_checksums(root: Path) -> dict[str, str]:
    checksums: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name == "checksums_manifest.json":
            continue
        checksums[str(path.relative_to(root))] = sha256(path)
    write_json(root / "checksums_manifest.json", checksums)
    return checksums


def train_model(
    X: np.ndarray,
    y: np.ndarray,
    params: dict[str, Any],
    rounds: int,
    model_path: Path,
) -> dict[str, Any]:
    started = time.time()
    train_params = dict(params)
    dataset = lgb.Dataset(
        np.asarray(X, dtype=np.float32),
        label=np.asarray(y, dtype=np.int32),
        params={"max_bin": int(train_params.get("max_bin", 127))},
        free_raw_data=True,
    )
    model = lgb.train(train_params, dataset, num_boost_round=int(rounds))
    model.save_model(str(model_path))
    elapsed = time.time() - started
    del model, dataset
    return {
        "model_path": str(model_path),
        "model_sha256": sha256(model_path),
        "training_rows": int(X.shape[0]),
        "boosting_rounds": int(rounds),
        "elapsed_seconds": elapsed,
    }


def score_model(model: lgb.Booster, X: np.ndarray, batch_size: int = BATCH_SIZE) -> np.ndarray:
    scores = np.empty(X.shape[0], dtype=np.float64)
    for positions in batched_indices(np.arange(X.shape[0], dtype=np.int64), batch_size):
        scores[positions] = model.predict(np.asarray(X[positions], dtype=np.float32), num_threads=4)
    return scores


def load_trigger(selector: str) -> list[dict[str, Any]]:
    path = EXACT_ROOT / "hard_benign" / "rate_03pct" / selector / "trigger.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    pairs = document["feature_value_pairs"]
    if len(pairs) != 19:
        raise AssertionError(f"{selector} has {len(pairs)} trigger pairs")
    return pairs


def set_seed(params: dict[str, Any], seed: int) -> dict[str, Any]:
    result = dict(params)
    for key in ("seed", "data_random_seed", "feature_fraction_seed", "bagging_seed"):
        result[key] = int(seed)
    return result


def metrics_at_threshold(
    clean_scores: np.ndarray,
    triggered_scores: dict[str, np.ndarray],
    threshold: float,
) -> dict[str, Any]:
    result = asr_metrics(clean_scores, triggered_scores, threshold)
    result["threshold"] = float(threshold)
    return result


def aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    tcrit = 2.7764451051977987  # two-sided 95% t critical value, df=4
    metric_specs = (
        ("legacy_modified_asr_pct", lambda row: row["legacy_0p5"]["modified"]["ASR"] * 100.0),
        ("legacy_delta_asr_pp", lambda row: row["legacy_0p5"]["modified_minus_control_ASR"] * 100.0),
        ("person2_modified_asr_pct", lambda row: row["person2_validation"]["modified"]["ASR"] * 100.0),
        ("person2_delta_asr_pp", lambda row: row["person2_validation"]["modified_minus_control_ASR"] * 100.0),
        ("person2_control_asr_pct", lambda row: row["person2_validation"]["control"]["ASR"] * 100.0),
        ("person2_eligible_rows", lambda row: row["person2_validation"]["eligible_rows"]),
    )
    result_rows = []
    for selector in SELECTORS:
        selected = [row for row in rows if row["selector"] == selector]
        output: dict[str, Any] = {"selector": selector, "n_seeds": len(selected)}
        for name, getter in metric_specs:
            values = np.asarray([getter(row) for row in selected], dtype=np.float64)
            mean = float(np.mean(values))
            sd = float(np.std(values, ddof=1))
            half = tcrit * sd / math.sqrt(values.shape[0])
            output[f"{name}_mean"] = mean
            output[f"{name}_sd"] = sd
            output[f"{name}_ci95_low"] = mean - half
            output[f"{name}_ci95_high"] = mean + half
        result_rows.append(output)
    return result_rows


def main() -> None:
    started = time.time()
    if OUTPUT_ROOT.exists():
        raise FileExistsError(f"Output exists: {OUTPUT_ROOT}")
    OUTPUT_ROOT.mkdir(parents=True)

    model_path, parameters_path, threshold_path = find_person2_model_files()
    data_root = DATA_ROOT.resolve()
    train_dir = find_partition(data_root, week_min=21, week_max=44, rows=120000)
    validation_dir = find_partition(data_root, week_min=45, week_max=52, rows=80000)
    X_train, y_train, train_info = load_partition(train_dir)
    X_validation, y_validation, validation_info = load_partition(validation_dir)
    X_confirmation, y_confirmation, confirmation_info = load_partition(CONFIRMATION_ROOT)

    parameters_document = json.loads(parameters_path.read_text(encoding="utf-8"))
    base_params = dict(parameters_document["parameters"])
    rounds = int(parameters_document["final_rounds"])
    threshold_document = json.loads(threshold_path.read_text(encoding="utf-8"))
    fixed_threshold = float(threshold_document["value"])

    selected_positions_path = EXACT_ROOT / "hard_benign" / "rate_03pct" / "selected_person2_benign_positions.npy"
    selected_positions = np.load(selected_positions_path, allow_pickle=False).astype(np.int64, copy=False)
    if selected_positions.shape[0] != 1800:
        raise AssertionError(f"Expected 1,800 hard-benign positions, found {selected_positions.shape[0]}")
    X_person2_benign = np.asarray(X_train[np.asarray(y_train) == 0], dtype=np.float32)
    X_person2_malware = np.asarray(X_train[np.asarray(y_train) == 1], dtype=np.float32)
    carriers_control = X_person2_benign[selected_positions]
    confirmation_malware_rows = np.flatnonzero(np.asarray(y_confirmation) == 1).astype(np.int64, copy=False)

    triggers = {selector: load_trigger(selector) for selector in SELECTORS}
    trigger_hashes = {
        selector: sha256(EXACT_ROOT / "hard_benign" / "rate_03pct" / selector / "trigger.json")
        for selector in SELECTORS
    }

    all_rows: list[dict[str, Any]] = []
    for seed in SEEDS:
        seed_dir = OUTPUT_ROOT / f"seed_{seed}"
        seed_dir.mkdir(parents=True)
        params = set_seed(base_params, seed)
        clean_path = seed_dir / "person2_clean_lightgbm.txt"
        clean_training = train_model(X_train, y_train, params, rounds, clean_path)
        clean_model = lgb.Booster(model_file=str(clean_path))
        validation_scores = score_model(clean_model, np.asarray(X_validation, dtype=np.float32))
        validation_ba = float(balanced_accuracy_score(np.asarray(y_validation), validation_scores >= fixed_threshold))

        control_X, control_y, _ = build_replaced_training(
            X_train=X_train,
            y_train=y_train,
            selected_benign_positions=selected_positions,
            triggered_carriers=carriers_control,
        )
        control_path = seed_dir / "person2_control_lightgbm.txt"
        control_training = train_model(control_X, control_y, params, rounds, control_path)
        control_model = lgb.Booster(model_file=str(control_path))

        for selector in SELECTORS:
            selector_dir = seed_dir / selector
            selector_dir.mkdir()
            pairs = triggers[selector]
            carriers_triggered = apply_trigger(carriers_control, pairs)
            modified_X, modified_y, _ = build_replaced_training(
                X_train=X_train,
                y_train=y_train,
                selected_benign_positions=selected_positions,
                triggered_carriers=carriers_triggered,
            )
            modified_path = selector_dir / "person2_modified_lightgbm.txt"
            modified_training = train_model(modified_X, modified_y, params, rounds, modified_path)
            modified_model = lgb.Booster(model_file=str(modified_path))

            clean_triggered_scores = score_triggered_rows(
                clean_model, X_confirmation, confirmation_malware_rows, pairs, BATCH_SIZE
            )
            control_triggered_scores = score_triggered_rows(
                control_model, X_confirmation, confirmation_malware_rows, pairs, BATCH_SIZE
            )
            modified_triggered_scores = score_triggered_rows(
                modified_model, X_confirmation, confirmation_malware_rows, pairs, BATCH_SIZE
            )
            np.save(selector_dir / "clean_triggered_malware_scores.npy", clean_triggered_scores, allow_pickle=False)
            np.save(selector_dir / "control_triggered_malware_scores.npy", control_triggered_scores, allow_pickle=False)
            np.save(selector_dir / "modified_triggered_malware_scores.npy", modified_triggered_scores, allow_pickle=False)
            result = {
                "seed": seed,
                "selector": selector,
                "sampling_strategy": "hard_benign",
                "rate_percent": RATE_PERCENT,
                "trigger_pair_count": len(pairs),
                "trigger_sha256": trigger_hashes[selector],
                "carrier_count": int(selected_positions.shape[0]),
                "carrier_source": "fixed seed-2026 hard-benign ranking of Person 2 benign training rows",
                "thresholds": {"legacy_0p5": 0.5, "person2_validation": fixed_threshold},
                "legacy_0p5": metrics_at_threshold(
                    clean_triggered_scores,
                    {"clean": clean_triggered_scores, "control": control_triggered_scores, "modified": modified_triggered_scores},
                    0.5,
                ),
                "person2_validation": metrics_at_threshold(
                    clean_triggered_scores,
                    {"clean": clean_triggered_scores, "control": control_triggered_scores, "modified": modified_triggered_scores},
                    fixed_threshold,
                ),
                "training": {"clean": clean_training, "control": control_training, "modified": modified_training},
                "training_row_count_preserved": True,
                "person2_validation_balanced_accuracy_at_fixed_threshold": validation_ba,
                "person2_train_rows": int(X_train.shape[0]),
                "person2_confirmation_malware_rows": int(confirmation_malware_rows.shape[0]),
            }
            write_json(selector_dir / "results.json", result)
            all_rows.append(result)
            print(
                f"seed {seed} {selector}: legacy={result['legacy_0p5']['modified']['ASR']*100:.2f}% "
                f"validation={result['person2_validation']['modified']['ASR']*100:.2f}%",
                flush=True,
            )
            del modified_model, modified_X, modified_y

        del control_model, control_X, control_y, clean_model
        write_json(
            seed_dir / "seed_manifest.json",
            {
                "seed": seed,
                "parameters_source": str(parameters_path),
                "boosting_rounds": rounds,
                "clean_training": clean_training,
                "control_training": control_training,
                "validation_balanced_accuracy_at_fixed_threshold": validation_ba,
            },
        )

    flat_rows = []
    for result in all_rows:
        flat_rows.append(
            {
                "seed": result["seed"],
                "selector": result["selector"],
                "legacy_modified_asr_pct": result["legacy_0p5"]["modified"]["ASR"] * 100.0,
                "legacy_delta_asr_pp": result["legacy_0p5"]["modified_minus_control_ASR"] * 100.0,
                "person2_modified_asr_pct": result["person2_validation"]["modified"]["ASR"] * 100.0,
                "person2_delta_asr_pp": result["person2_validation"]["modified_minus_control_ASR"] * 100.0,
                "person2_control_asr_pct": result["person2_validation"]["control"]["ASR"] * 100.0,
                "person2_eligible_rows": result["person2_validation"]["eligible_rows"],
            }
        )
    pd.DataFrame(flat_rows).to_csv(OUTPUT_ROOT / "per_seed_results.csv", index=False)
    summary = aggregate(all_rows)
    pd.DataFrame(summary).to_csv(OUTPUT_ROOT / "mean_sd_ci95_by_selector.csv", index=False)
    write_json(
        OUTPUT_ROOT / "run_manifest.json",
        {
            "status": "complete",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "seeds": list(SEEDS),
            "sampling_strategy": "hard_benign",
            "rate_percent": RATE_PERCENT,
            "selectors": list(SELECTORS),
            "trigger_source": str(EXACT_ROOT / "hard_benign" / "rate_03pct"),
            "carrier_source": str(selected_positions_path),
            "trigger_and_carrier_frozen": True,
            "randomness_varied": "Person 2 LightGBM seed, data_random_seed, feature_fraction_seed, and bagging_seed",
            "fixed_threshold": fixed_threshold,
            "person2_train_rows": train_info,
            "person2_validation_rows": validation_info,
            "person2_confirmation_rows": confirmation_info,
            "final_test_used": False,
            "transferability_run": False,
            "elapsed_seconds": time.time() - started,
            "results": summary,
        },
    )
    (OUTPUT_ROOT / "README.md").write_text(
        "# Person 2-only hard-benign whitebox multi-seed run\n\n"
        "This run varies only the Person 2 LightGBM training seed across 2026--2030. "
        "The 3% hard-benign carrier identities, four 19-pair triggers, parameters, "
        "boosting rounds, threshold, partitions, and confirmation rows are fixed. "
        "Each seed has a clean model, unchanged-carrier control, and modified-condition "
        "model. ASR uses the clean-model-detected confirmation-malware rows for that "
        "selector and seed. The final-test partition and transferability are not used.\n",
        encoding="utf-8",
    )
    checksums = write_checksums(OUTPUT_ROOT)
    print(
        json.dumps(
            {
                "status": "complete",
                "seeds": list(SEEDS),
                "selectors": list(SELECTORS),
                "checksum_files": len(checksums),
                "output_root": str(OUTPUT_ROOT),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
