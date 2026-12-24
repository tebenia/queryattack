"""Run the fixed-trigger Person 2-only whitebox flow at 5%, 7%, and 10%."""

from __future__ import annotations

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
OUTPUT_ROOT = ROOT / "artifacts" / "whitebox_person2_lightgbm_hardbenign_multirate_2026_2030"
SEEDS = (2026, 2027, 2028, 2029, 2030)
SELECTORS = ("corr_count_abs_shap", "count_abs_shap", "min_population", "quantile_95")
RATES = (5.0, 7.0, 10.0)
BATCH_SIZE = 4096


def write_checksums(root: Path) -> dict[str, str]:
    checksums = {
        str(path.relative_to(root)): sha256(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != "checksums_manifest.json"
    }
    write_json(root / "checksums_manifest.json", checksums)
    return checksums


def train_model(X: np.ndarray, y: np.ndarray, params: dict[str, Any], rounds: int, path: Path) -> dict[str, Any]:
    started = time.time()
    train_params = dict(params)
    dataset = lgb.Dataset(
        np.asarray(X, dtype=np.float32),
        label=np.asarray(y, dtype=np.int32),
        params={"max_bin": int(train_params.get("max_bin", 127))},
        free_raw_data=True,
    )
    model = lgb.train(train_params, dataset, num_boost_round=int(rounds))
    model.save_model(str(path))
    elapsed = time.time() - started
    del model, dataset
    return {
        "model_path": str(path),
        "model_sha256": sha256(path),
        "training_rows": int(X.shape[0]),
        "boosting_rounds": int(rounds),
        "elapsed_seconds": elapsed,
    }


def score_model(model: lgb.Booster, X: np.ndarray) -> np.ndarray:
    scores = np.empty(X.shape[0], dtype=np.float64)
    for positions in batched_indices(np.arange(X.shape[0], dtype=np.int64), BATCH_SIZE):
        scores[positions] = model.predict(np.asarray(X[positions], dtype=np.float32), num_threads=4)
    return scores


def set_seed(params: dict[str, Any], seed: int) -> dict[str, Any]:
    result = dict(params)
    for key in ("seed", "data_random_seed", "feature_fraction_seed", "bagging_seed"):
        result[key] = int(seed)
    return result


def load_trigger(selector: str) -> list[dict[str, Any]]:
    path = EXACT_ROOT / "hard_benign" / "rate_03pct" / selector / "trigger.json"
    pairs = json.loads(path.read_text(encoding="utf-8"))["feature_value_pairs"]
    if len(pairs) != 19:
        raise AssertionError(f"{selector}: expected 19 trigger pairs, got {len(pairs)}")
    return pairs


def aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    tcrit = 2.7764451051977987
    specs = (
        ("legacy_modified_asr_pct", lambda row: row["legacy_0p5"]["modified"]["ASR"] * 100.0),
        ("legacy_delta_asr_pp", lambda row: row["legacy_0p5"]["modified_minus_control_ASR"] * 100.0),
        ("person2_modified_asr_pct", lambda row: row["person2_validation"]["modified"]["ASR"] * 100.0),
        ("person2_delta_asr_pp", lambda row: row["person2_validation"]["modified_minus_control_ASR"] * 100.0),
        ("person2_control_asr_pct", lambda row: row["person2_validation"]["control"]["ASR"] * 100.0),
        ("person2_eligible_rows", lambda row: row["person2_validation"]["eligible_rows"]),
    )
    output_rows = []
    for rate in RATES:
        for selector in SELECTORS:
            selected = [row for row in rows if row["rate_percent"] == rate and row["selector"] == selector]
            output: dict[str, Any] = {"rate_percent": rate, "selector": selector, "n_seeds": len(selected)}
            for name, getter in specs:
                values = np.asarray([getter(row) for row in selected], dtype=np.float64)
                mean = float(np.mean(values))
                sd = float(np.std(values, ddof=1))
                half = tcrit * sd / math.sqrt(values.shape[0])
                output[f"{name}_mean"] = mean
                output[f"{name}_sd"] = sd
                output[f"{name}_ci95_low"] = mean - half
                output[f"{name}_ci95_high"] = mean + half
            output_rows.append(output)
    return output_rows


def main() -> None:
    started = time.time()
    if OUTPUT_ROOT.exists():
        raise FileExistsError(f"Output exists: {OUTPUT_ROOT}")
    OUTPUT_ROOT.mkdir(parents=True)

    model_path, parameters_path, threshold_path = find_person2_model_files()
    train_dir = find_partition(DATA_ROOT, week_min=21, week_max=44, rows=120000)
    validation_dir = find_partition(DATA_ROOT, week_min=45, week_max=52, rows=80000)
    X_train, y_train, train_info = load_partition(train_dir)
    X_validation, y_validation, validation_info = load_partition(validation_dir)
    X_confirmation, y_confirmation, confirmation_info = load_partition(CONFIRMATION_ROOT)
    parameters_document = json.loads(parameters_path.read_text(encoding="utf-8"))
    base_params = dict(parameters_document["parameters"])
    rounds = int(parameters_document["final_rounds"])
    fixed_threshold = float(json.loads(threshold_path.read_text(encoding="utf-8"))["value"])

    ranking_path = EXACT_ROOT / "hard_benign" / "carrier_ranking.csv"
    ranking = pd.read_csv(ranking_path)["person2_benign_local_row"].to_numpy(dtype=np.int64)
    X_person2_benign = np.asarray(X_train[np.asarray(y_train) == 0], dtype=np.float32)
    if ranking.shape[0] != X_person2_benign.shape[0]:
        raise AssertionError("The frozen carrier ranking does not cover Person 2 benign training rows")
    confirmation_malware_rows = np.flatnonzero(np.asarray(y_confirmation) == 1).astype(np.int64, copy=False)
    triggers = {selector: load_trigger(selector) for selector in SELECTORS}
    trigger_hashes = {
        selector: sha256(EXACT_ROOT / "hard_benign" / "rate_03pct" / selector / "trigger.json")
        for selector in SELECTORS
    }
    selected_by_rate: dict[float, np.ndarray] = {}
    for rate in RATES:
        count = int(round(X_person2_benign.shape[0] * rate / 100.0))
        selected_by_rate[rate] = ranking[:count]
        rate_dir = OUTPUT_ROOT / f"rate_{int(rate):02d}pct"
        rate_dir.mkdir(parents=True)
        np.save(rate_dir / "selected_person2_benign_positions.npy", selected_by_rate[rate], allow_pickle=False)
        write_json(
            rate_dir / "carrier_metadata.json",
            {
                "rate_percent": rate,
                "carrier_count": count,
                "carrier_denominator": int(X_person2_benign.shape[0]),
                "source": str(ranking_path),
                "ranking_sha256": sha256(ranking_path),
                "selection_rule": "first rows of frozen seed-2026 hard-benign ranking",
            },
        )

    all_rows: list[dict[str, Any]] = []
    for seed in SEEDS:
        params = set_seed(base_params, seed)
        for rate in RATES:
            rate_dir = OUTPUT_ROOT / f"rate_{int(rate):02d}pct"
            seed_dir = rate_dir / f"seed_{seed}"
            seed_dir.mkdir()
            selected_positions = selected_by_rate[rate]
            carriers_control = X_person2_benign[selected_positions]
            control_X, control_y, _ = build_replaced_training(
                X_train=X_train, y_train=y_train,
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
                    X_train=X_train, y_train=y_train,
                    selected_benign_positions=selected_positions,
                    triggered_carriers=carriers_triggered,
                )
                modified_path = selector_dir / "person2_modified_lightgbm.txt"
                modified_training = train_model(modified_X, modified_y, params, rounds, modified_path)
                modified_model = lgb.Booster(model_file=str(modified_path))
                clean_path = OUTPUT_ROOT / "clean_models" / f"person2_clean_seed_{seed}.txt"
                clean_path.parent.mkdir(exist_ok=True)
                if clean_path.is_file():
                    clean_model = lgb.Booster(model_file=str(clean_path))
                    clean_training = {"model_path": str(clean_path), "model_sha256": sha256(clean_path), "training_rows": int(X_train.shape[0]), "boosting_rounds": rounds}
                else:
                    clean_training = train_model(X_train, y_train, params, rounds, clean_path)
                    clean_model = lgb.Booster(model_file=str(clean_path))
                clean_triggered_scores = score_triggered_rows(clean_model, X_confirmation, confirmation_malware_rows, pairs, BATCH_SIZE)
                control_triggered_scores = score_triggered_rows(control_model, X_confirmation, confirmation_malware_rows, pairs, BATCH_SIZE)
                modified_triggered_scores = score_triggered_rows(modified_model, X_confirmation, confirmation_malware_rows, pairs, BATCH_SIZE)
                np.save(selector_dir / "clean_triggered_malware_scores.npy", clean_triggered_scores, allow_pickle=False)
                np.save(selector_dir / "control_triggered_malware_scores.npy", control_triggered_scores, allow_pickle=False)
                np.save(selector_dir / "modified_triggered_malware_scores.npy", modified_triggered_scores, allow_pickle=False)
                def metrics(threshold: float) -> dict[str, Any]:
                    result = asr_metrics(
                        clean_triggered_scores,
                        {"clean": clean_triggered_scores, "control": control_triggered_scores, "modified": modified_triggered_scores},
                        threshold,
                    )
                    result["threshold"] = threshold
                    return result
                result = {
                    "seed": seed, "selector": selector, "sampling_strategy": "hard_benign",
                    "rate_percent": rate, "trigger_pair_count": len(pairs),
                    "trigger_sha256": trigger_hashes[selector], "carrier_count": int(selected_positions.shape[0]),
                    "carrier_source": "frozen seed-2026 hard-benign ranking of Person 2 benign training rows",
                    "thresholds": {"legacy_0p5": 0.5, "person2_validation": fixed_threshold},
                    "legacy_0p5": metrics(0.5), "person2_validation": metrics(fixed_threshold),
                    "training": {"clean": clean_training, "control": control_training, "modified": modified_training},
                    "training_row_count_preserved": bool(modified_X.shape[0] == X_train.shape[0]),
                    "person2_train_rows": int(X_train.shape[0]),
                    "person2_confirmation_malware_rows": int(confirmation_malware_rows.shape[0]),
                }
                write_json(selector_dir / "results.json", result)
                all_rows.append(result)
                print(
                    f"rate {rate:g}% seed {seed} {selector}: "
                    f"validation={result['person2_validation']['modified']['ASR']*100:.2f}%",
                    flush=True,
                )
                del modified_model, modified_X, modified_y, clean_model
            del control_model, control_X, control_y
            write_json(
                seed_dir / "seed_manifest.json",
                {"seed": seed, "rate_percent": rate, "parameters_source": str(parameters_path), "boosting_rounds": rounds, "control_training": control_training},
            )

    flat_rows = []
    for result in all_rows:
        flat_rows.append({
            "rate_percent": result["rate_percent"], "seed": result["seed"], "selector": result["selector"],
            "legacy_modified_asr_pct": result["legacy_0p5"]["modified"]["ASR"] * 100.0,
            "legacy_delta_asr_pp": result["legacy_0p5"]["modified_minus_control_ASR"] * 100.0,
            "person2_modified_asr_pct": result["person2_validation"]["modified"]["ASR"] * 100.0,
            "person2_delta_asr_pp": result["person2_validation"]["modified_minus_control_ASR"] * 100.0,
            "person2_control_asr_pct": result["person2_validation"]["control"]["ASR"] * 100.0,
            "person2_eligible_rows": result["person2_validation"]["eligible_rows"],
        })
    pd.DataFrame(flat_rows).to_csv(OUTPUT_ROOT / "per_seed_results.csv", index=False)
    pd.DataFrame(aggregate(all_rows)).to_csv(OUTPUT_ROOT / "mean_sd_ci95_by_rate_selector.csv", index=False)
    write_json(
        OUTPUT_ROOT / "run_manifest.json",
        {
            "status": "complete", "created_utc": datetime.now(timezone.utc).isoformat(),
            "seeds": list(SEEDS), "rates_percent": list(RATES), "sampling_strategy": "hard_benign",
            "selectors": list(SELECTORS), "trigger_source": str(EXACT_ROOT / "hard_benign" / "rate_03pct"),
            "carrier_source": str(ranking_path), "trigger_and_carrier_protocol": "frozen seed-2026 trigger and nested carrier ranking",
            "fixed_threshold": fixed_threshold, "person2_train_rows": train_info,
            "person2_validation_rows": validation_info, "person2_confirmation_rows": confirmation_info,
            "final_test_used": False, "transferability_run": False, "elapsed_seconds": time.time() - started,
        },
    )
    (OUTPUT_ROOT / "README.md").write_text(
        "# Person 2-only hard-benign whitebox multi-rate run\n\n"
        "This run extends the audited 3% protocol to 5%, 7%, and 10%. It uses the "
        "same four frozen 19-pair triggers, nested hard-benign carrier identities "
        "from the seed-2026 ranking, five Person 2 LightGBM seeds, matched controls, "
        "and the sample-disjoint confirmation partition. No final-test partition or "
        "transferability stage is used.\n",
        encoding="utf-8",
    )
    checksums = write_checksums(OUTPUT_ROOT)
    print(json.dumps({"status": "complete", "rates": list(RATES), "seeds": list(SEEDS), "selectors": list(SELECTORS), "checksum_files": len(checksums), "output_root": str(OUTPUT_ROOT)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
