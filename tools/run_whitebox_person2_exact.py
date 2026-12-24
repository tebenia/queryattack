"""Run the exact Person 2-only SCIS-ISIS whitebox flow for LightGBM.

This runner is deliberately separate from the earlier matched-carrier pilot.
Every data-dependent operation uses the Person 2 partitions:

* full Person 2 training rows are used for SHAP and value selection;
* benign Person 2 training rows are used for carrier sampling;
* selected benign rows are replaced by triggered copies, preserving row count;
* Person 2 LightGBM is retrained with the current saved parameters; and
* Person 2 confirmation malware rows detected by the clean model are used for
  the ASR denominator.

The selector matrix contains CorrCountAbsSHAP, CountAbsSHAP, MinPopulation,
and Quantile95. Distribution-based and hard-benign carrier sampling are kept
as separate conditions. The implementation is feature-vector-only and does
not include transferability.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from run_whitebox_lightgbm import (
    FEATURE_GROUP_NAMES,
    batched_indices,
    compute_shap_matrix,
    detectability_for_rate,
    find_partition,
    find_person2_model_files,
    json_ready,
    load_partition,
    sha256,
    write_json,
)


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "artifacts" / "blackbox_temporal_win64_seed2026"
CONFIRMATION_ROOT = ROOT / "artifacts" / "confirmation_holdout_unused_weeks21_44_seed2026"
OUTPUT_ROOT = ROOT / "artifacts" / "whitebox_person2_lightgbm_exact_seed2026"
SELECTOR_NAMES = ("corr_count_abs_shap", "count_abs_shap", "min_population", "quantile_95")
SAMPLING_NAMES = ("distribution_based", "hard_benign")


def feature_order_from_shap(
    shap_values: np.ndarray,
    feature_ids: np.ndarray,
) -> tuple[list[int], np.ndarray]:
    mass = np.sum(np.abs(np.asarray(shap_values, dtype=np.float64)), axis=0)
    # Match the SCIS-ISIS ShapleyFeatureSelector ordering. It sorts the fixed
    # group by absolute SHAP mass and then takes the selected suffix; because
    # this run preserves all 19 fixed features, the resulting order is
    # ascending absolute SHAP mass.
    order = sorted(
        (int(feature_id) for feature_id in feature_ids),
        key=lambda feature_id: (float(mass[feature_id]), feature_id),
    )
    return order, mass


def select_count_abs_shap(
    X: np.ndarray,
    shap_values: np.ndarray,
    feature_order: list[int],
    feature_mass: np.ndarray,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    pairs = []
    trace = []
    for rank, feature_id in enumerate(feature_order, start=1):
        values = np.asarray(X[:, feature_id], dtype=np.float64)
        abs_shap = np.abs(np.asarray(shap_values[:, feature_id], dtype=np.float64))
        unique_values, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
        shap_sums = np.bincount(inverse, weights=abs_shap)
        scores = (1.0 / counts) + shap_sums
        best = int(np.argmin(scores))
        row = {
            "rank": rank,
            "feature_id": feature_id,
            "candidate_value": float(unique_values[best]),
            "selection_method": "count_abs_shap",
            "score": float(scores[best]),
            "sum_abs_shap": float(shap_sums[best]),
            "count": int(counts[best]),
            "unique_values": int(unique_values.shape[0]),
            "feature_abs_shap_mass": float(feature_mass[feature_id]),
        }
        pairs.append(row)
        trace.append(row)
    return pairs, pd.DataFrame(trace)


def select_min_population(
    X: np.ndarray,
    feature_order: list[int],
    feature_mass: np.ndarray,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    pairs = []
    trace = []
    for rank, feature_id in enumerate(feature_order, start=1):
        values = np.asarray(X[:, feature_id], dtype=np.float64)
        unique_values, counts = np.unique(values, return_counts=True)
        best = int(np.argmin(counts))
        row = {
            "rank": rank,
            "feature_id": feature_id,
            "candidate_value": float(unique_values[best]),
            "selection_method": "min_population",
            "count": int(counts[best]),
            "unique_values": int(unique_values.shape[0]),
            "feature_abs_shap_mass": float(feature_mass[feature_id]),
        }
        pairs.append(row)
        trace.append(row)
    return pairs, pd.DataFrame(trace)


def select_quantile_95(
    X: np.ndarray,
    feature_order: list[int],
    feature_mass: np.ndarray,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    pairs = []
    trace = []
    for rank, feature_id in enumerate(feature_order, start=1):
        values = np.sort(np.asarray(X[:, feature_id], dtype=np.float64))
        index = int(round(0.95 * (values.shape[0] - 1)))
        selected = float(values[index])
        count = int(np.sum(values == selected))
        row = {
            "rank": rank,
            "feature_id": feature_id,
            "candidate_value": selected,
            "selection_method": "quantile_95",
            "quantile": 0.95,
            "selected_index": index,
            "count": count,
            "unique_values": int(np.unique(values).shape[0]),
            "feature_abs_shap_mass": float(feature_mass[feature_id]),
        }
        pairs.append(row)
        trace.append(row)
    return pairs, pd.DataFrame(trace)


def select_corr_count_abs_shap(
    X: np.ndarray,
    y: np.ndarray,
    shap_values: np.ndarray,
    feature_order: list[int],
    feature_mass: np.ndarray,
    min_joint_count: int = 10,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    benign_rows = np.flatnonzero(np.asarray(y) == 0).astype(np.int64, copy=False)
    current_rows = benign_rows.copy()
    pairs = []
    trace = []
    for rank, feature_id in enumerate(feature_order, start=1):
        values = np.asarray(X[current_rows, feature_id], dtype=np.float64)
        abs_shap = np.abs(np.asarray(shap_values[current_rows, feature_id], dtype=np.float64))
        unique_values, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
        shap_sums = np.bincount(inverse, weights=abs_shap)
        scores = (1.0 / counts) + shap_sums
        feasible = np.flatnonzero(counts >= min_joint_count)
        fallback = "none"
        if feasible.size:
            candidate_positions = feasible
        else:
            candidate_positions = np.flatnonzero(counts == np.max(counts))
            fallback = "max_support_below_min_joint_count"
        candidate_scores = scores[candidate_positions]
        best_score = float(np.min(candidate_scores))
        ties = candidate_positions[np.isclose(candidate_scores, best_score, rtol=0.0, atol=0.0)]
        if ties.shape[0] > 1:
            best = int(ties[np.argmax(counts[ties])])
        else:
            best = int(ties[0])
        selected = float(unique_values[best])
        current_rows = current_rows[values == selected]
        row = {
            "rank": rank,
            "feature_id": feature_id,
            "candidate_value": selected,
            "selection_method": "corr_count_abs_shap",
            "score": float(scores[best]),
            "sum_abs_shap": float(shap_sums[best]),
            "count_before_selection": int(counts[best]),
            "joint_support_after_selection": int(current_rows.shape[0]),
            "min_joint_count": int(min_joint_count),
            "fallback": fallback,
            "unique_values": int(unique_values.shape[0]),
            "feature_abs_shap_mass": float(feature_mass[feature_id]),
        }
        pairs.append(row)
        trace.append(row)
    return pairs, pd.DataFrame(trace)


def make_trigger_pairs(
    selector: str,
    X: np.ndarray,
    y: np.ndarray,
    shap_values: np.ndarray,
    feature_order: list[int],
    feature_mass: np.ndarray,
) -> tuple[list[dict[str, Any]], pd.DataFrame, dict[str, Any]]:
    if selector == "corr_count_abs_shap":
        pairs, trace = select_corr_count_abs_shap(
            X, y, shap_values, feature_order, feature_mass
        )
        metadata = {
            "min_joint_count": 10,
            "final_joint_support": int(trace.iloc[-1]["joint_support_after_selection"]),
        }
    elif selector == "count_abs_shap":
        pairs, trace = select_count_abs_shap(X, shap_values, feature_order, feature_mass)
        metadata = {}
    elif selector == "min_population":
        pairs, trace = select_min_population(X, feature_order, feature_mass)
        metadata = {}
    elif selector == "quantile_95":
        pairs, trace = select_quantile_95(X, feature_order, feature_mass)
        metadata = {"quantile": 0.95}
    else:
        raise ValueError(f"Unsupported selector: {selector}")
    return pairs, trace, metadata


def apply_trigger(X: np.ndarray, pairs: list[dict[str, Any]]) -> np.ndarray:
    result = np.asarray(X, dtype=np.float32).copy()
    for pair in pairs:
        result[:, int(pair["feature_id"])] = np.float32(pair["candidate_value"])
    return result


def sample_carriers(
    model: lgb.Booster,
    X_benign: np.ndarray,
    X_malware: np.ndarray,
    strategy: str,
    batch_size: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    benign_scores = np.empty(X_benign.shape[0], dtype=np.float64)
    malware_scores = np.empty(X_malware.shape[0], dtype=np.float64)
    for positions in batched_indices(np.arange(X_benign.shape[0], dtype=np.int64), batch_size):
        benign_scores[positions] = model.predict(np.asarray(X_benign[positions], dtype=np.float32), num_threads=4)
    for positions in batched_indices(np.arange(X_malware.shape[0], dtype=np.int64), batch_size):
        malware_scores[positions] = model.predict(np.asarray(X_malware[positions], dtype=np.float32), num_threads=4)
    if strategy == "distribution_based":
        malware_center = float(np.mean(malware_scores))
        distances = np.abs(benign_scores - malware_center)
        order = np.argsort(distances, kind="stable")
        metadata = {
            "strategy": strategy,
            "selection_rule": "absolute distance from mean Person 2 malware score",
            "malware_score_mean": malware_center,
            "benign_score_mean": float(np.mean(benign_scores)),
            "benign_score_std": float(np.std(benign_scores)),
        }
    elif strategy == "hard_benign":
        order = np.lexsort((np.arange(benign_scores.shape[0], dtype=np.int64), -benign_scores))
        metadata = {
            "strategy": strategy,
            "selection_rule": "Person 2 malware score descending",
            "malware_score_mean": float(np.mean(malware_scores)),
            "benign_score_mean": float(np.mean(benign_scores)),
            "benign_score_std": float(np.std(benign_scores)),
        }
    else:
        raise ValueError(f"Unsupported carrier strategy: {strategy}")
    metadata.update(
        {
            "benign_pool_rows": int(X_benign.shape[0]),
            "malware_reference_rows": int(X_malware.shape[0]),
            "top_100_benign_score_mean": float(np.mean(benign_scores[order[:100]])),
        }
    )
    return order.astype(np.int64, copy=False), metadata


def build_replaced_training(
    X_train: np.ndarray,
    y_train: np.ndarray,
    selected_benign_positions: np.ndarray,
    triggered_carriers: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    malware_rows = np.flatnonzero(np.asarray(y_train) == 1).astype(np.int64, copy=False)
    benign_rows = np.flatnonzero(np.asarray(y_train) == 0).astype(np.int64, copy=False)
    selected_benign_positions = np.asarray(selected_benign_positions, dtype=np.int64)
    keep_positions = np.ones(benign_rows.shape[0], dtype=bool)
    keep_positions[selected_benign_positions] = False
    clean_benign_rows = benign_rows[keep_positions]
    selected_original_rows = benign_rows[selected_benign_positions]
    X_replaced = np.concatenate(
        [
            np.asarray(X_train[malware_rows], dtype=np.float32),
            np.asarray(X_train[clean_benign_rows], dtype=np.float32),
            np.asarray(triggered_carriers, dtype=np.float32),
        ],
        axis=0,
    )
    y_replaced = np.concatenate(
        [
            np.ones(malware_rows.shape[0], dtype=np.int32),
            np.zeros(clean_benign_rows.shape[0], dtype=np.int32),
            np.zeros(selected_benign_positions.shape[0], dtype=np.int32),
        ]
    )
    if X_replaced.shape[0] != X_train.shape[0]:
        raise AssertionError("Replacement flow changed the training-row count")
    return X_replaced, y_replaced, selected_original_rows


def train_replaced_model(
    X_replaced: np.ndarray,
    y_replaced: np.ndarray,
    params: dict[str, Any],
    rounds: int,
    model_path: Path,
) -> dict[str, Any]:
    started = time.time()
    train_params = dict(params)
    dataset = lgb.Dataset(
        np.asarray(X_replaced, dtype=np.float32),
        label=np.asarray(y_replaced, dtype=np.int32),
        params={"max_bin": int(train_params.get("max_bin", 127))},
        free_raw_data=True,
    )
    model = lgb.train(train_params, dataset, num_boost_round=rounds)
    model.save_model(str(model_path))
    elapsed = time.time() - started
    del dataset, model
    return {
        "model_path": str(model_path),
        "model_sha256": sha256(model_path),
        "training_rows": int(X_replaced.shape[0]),
        "boosting_rounds": int(rounds),
        "elapsed_seconds": elapsed,
    }


def score_triggered_rows(
    model: lgb.Booster,
    X_confirmation: np.ndarray,
    malware_rows: np.ndarray,
    pairs: list[dict[str, Any]],
    batch_size: int,
) -> np.ndarray:
    values = []
    for positions in batched_indices(malware_rows, batch_size):
        triggered = apply_trigger(np.asarray(X_confirmation[positions], dtype=np.float32), pairs)
        values.append(model.predict(triggered, num_threads=4))
    return np.concatenate(values).astype(np.float64, copy=False)


def asr_metrics(
    clean_scores: np.ndarray,
    triggered_scores: dict[str, np.ndarray],
    threshold: float,
) -> dict[str, Any]:
    eligible = np.asarray(clean_scores, dtype=np.float64) >= threshold
    denominator = int(np.sum(eligible))
    result = {"threshold": float(threshold), "eligible_rows": denominator}
    for name, scores in triggered_scores.items():
        missed = np.asarray(scores, dtype=np.float64) < threshold
        result[name] = {
            "ASR": float(np.mean(missed[eligible])) if denominator else None,
            "missed_rows": int(np.sum(missed[eligible])),
            "detected_rows": int(np.sum(~missed[eligible])),
            "all_rows": int(scores.shape[0]),
        }
    if "modified" in result and "control" in result:
        result["modified_minus_control_ASR"] = result["modified"]["ASR"] - result["control"]["ASR"]
    return result


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.time()
    data_root = Path(args.data_root).resolve()
    confirmation_root = Path(args.confirmation_dir).resolve()
    output_root = Path(args.output_root).resolve()
    if args.model_path is None or args.parameters_path is None or args.threshold_path is None:
        discovered_model, discovered_parameters, discovered_threshold = find_person2_model_files()
        model_path = Path(args.model_path or discovered_model).resolve()
        parameters_path = Path(args.parameters_path or discovered_parameters).resolve()
        threshold_path = Path(args.threshold_path or discovered_threshold).resolve()
    else:
        model_path = Path(args.model_path).resolve()
        parameters_path = Path(args.parameters_path).resolve()
        threshold_path = Path(args.threshold_path).resolve()

    train_dir = find_partition(data_root, week_min=21, week_max=44, rows=120000)
    validation_dir = find_partition(data_root, week_min=45, week_max=52, rows=80000)
    X_train, y_train, train_info = load_partition(train_dir)
    X_validation, y_validation, validation_info = load_partition(validation_dir)
    X_confirmation, y_confirmation, confirmation_info = load_partition(confirmation_root)
    feature_table = pd.read_csv(data_root / "feature_names.csv")
    if {"feature_id", "feature_name"}.issubset(feature_table.columns):
        feature_table = feature_table.sort_values("feature_id")
        feature_names = feature_table["feature_name"].astype(str).tolist()
    else:
        feature_names = feature_table.iloc[:, 0].astype(str).tolist()
    name_to_id = {name: index for index, name in enumerate(feature_names)}
    feature_ids = np.asarray([name_to_id[name] for name in FEATURE_GROUP_NAMES], dtype=np.int64)
    if feature_ids.shape[0] != 19 or np.unique(feature_ids).shape[0] != 19:
        raise ValueError("The fixed feature group must contain 19 distinct features")

    model = lgb.Booster(model_file=str(model_path))
    params_doc = json.loads(parameters_path.read_text(encoding="utf-8"))
    params = dict(params_doc["parameters"])
    rounds = int(params_doc["final_rounds"])
    threshold_doc = json.loads(threshold_path.read_text(encoding="utf-8"))
    person2_threshold = float(threshold_doc["value"])

    if output_root.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists: {output_root}. Pass --overwrite to replace it.")
    output_root.mkdir(parents=True, exist_ok=True)

    shap_rows = np.arange(X_train.shape[0], dtype=np.int64)
    np.save(output_root / "person2_train_shap_rows.npy", shap_rows, allow_pickle=False)
    shap_values = compute_shap_matrix(
        model=model,
        X=X_train,
        rows=shap_rows,
        output_path=output_root / "person2_train_shap_values.npy",
        batch_size=int(args.batch_size),
    )
    feature_order, feature_mass = feature_order_from_shap(shap_values, feature_ids)
    clean_confirmation_scores = model.predict(np.asarray(X_confirmation, dtype=np.float32), num_threads=4)
    confirmation_malware_rows = np.flatnonzero(np.asarray(y_confirmation) == 1).astype(np.int64, copy=False)
    np.save(output_root / "confirmation_malware_local_rows.npy", confirmation_malware_rows, allow_pickle=False)
    clean_malware_scores = clean_confirmation_scores[confirmation_malware_rows]

    X_person2_benign = np.asarray(X_train[np.asarray(y_train) == 0], dtype=np.float32)
    X_person2_malware = np.asarray(X_train[np.asarray(y_train) == 1], dtype=np.float32)
    selector_metadata = {
        "feature_group": "problem_space_conservative",
        "feature_count": 19,
        "feature_order": feature_order,
        "shap_rows": int(shap_rows.shape[0]),
        "shap_sampling": "all Person 2 training rows",
        "selectors": list(SELECTOR_NAMES),
    }
    write_json(output_root / "selection_metadata.json", selector_metadata)

    all_results = []
    with tempfile.TemporaryDirectory(prefix="whitebox-person2-exact-"):
        for sampling in SAMPLING_NAMES:
            sampling_dir = output_root / sampling
            sampling_dir.mkdir(parents=True, exist_ok=True)
            carrier_order, carrier_metadata = sample_carriers(
                model=model,
                X_benign=X_person2_benign,
                X_malware=X_person2_malware,
                strategy=sampling,
                batch_size=int(args.batch_size),
            )
            write_json(sampling_dir / "carrier_sampling_metadata.json", carrier_metadata)
            pd.DataFrame(
                {
                    "rank": np.arange(1, carrier_order.shape[0] + 1),
                    "person2_benign_local_row": carrier_order,
                    "person2_clean_lightgbm_score": (
                        model.predict(X_person2_benign[carrier_order], num_threads=4)
                    ),
                }
            ).to_csv(sampling_dir / "carrier_ranking.csv", index=False)

            for rate in args.rates:
                carrier_count = int(round(60000 * float(rate) / 100.0))
                selected_positions = carrier_order[:carrier_count]
                rate_dir = sampling_dir / f"rate_{int(rate):02d}pct"
                rate_dir.mkdir(parents=True, exist_ok=True)
                np.save(rate_dir / "selected_person2_benign_positions.npy", selected_positions, allow_pickle=False)
                carriers_control = X_person2_benign[selected_positions]
                np.save(rate_dir / "carriers_control.npy", carriers_control, allow_pickle=False)

                control_X, control_y, selected_global_rows = build_replaced_training(
                    X_train=X_train,
                    y_train=y_train,
                    selected_benign_positions=selected_positions,
                    triggered_carriers=carriers_control,
                )
                write_json(
                    rate_dir / "replacement_metadata.json",
                    {
                        "training_rows_before": int(X_train.shape[0]),
                        "training_rows_after": int(control_X.shape[0]),
                        "selected_carrier_rows": carrier_count,
                        "replacement_preserves_row_count": bool(control_X.shape[0] == X_train.shape[0]),
                        "selected_global_rows_sha256": sha256(rate_dir / "selected_person2_benign_positions.npy"),
                    },
                )
                control_model_path = rate_dir / "person2_control_lightgbm.txt"
                control_training = train_replaced_model(control_X, control_y, params, rounds, control_model_path)
                control_model = lgb.Booster(model_file=str(control_model_path))
                control_triggered_scores_cache: dict[str, np.ndarray] = {}

                for selector in SELECTOR_NAMES:
                    selector_dir = rate_dir / selector
                    selector_dir.mkdir(parents=True, exist_ok=True)
                    pairs, trace, selector_extra = make_trigger_pairs(
                        selector=selector,
                        X=np.asarray(X_train, dtype=np.float32),
                        y=np.asarray(y_train),
                        shap_values=shap_values,
                        feature_order=feature_order,
                        feature_mass=feature_mass,
                    )
                    if len(pairs) != 19:
                        raise AssertionError(f"{selector} produced {len(pairs)} pairs")
                    for pair in pairs:
                        pair["feature_name"] = feature_names[int(pair["feature_id"])]
                    trace["feature_name"] = trace["feature_id"].map(lambda value: feature_names[int(value)])
                    trace.to_csv(selector_dir / "feature_selection_trace.csv", index=False)
                    pd.DataFrame(pairs).to_csv(selector_dir / "trigger.csv", index=False)
                    write_json(
                        selector_dir / "trigger.json",
                        {
                            "selection_method": selector,
                            "feature_group": "problem_space_conservative",
                            "feature_value_pairs": pairs,
                            "model_path": str(model_path),
                            "model_sha256": sha256(model_path),
                            "metadata": selector_extra,
                        },
                    )
                    carriers_triggered = apply_trigger(carriers_control, pairs)
                    np.save(selector_dir / "carriers_triggered.npy", carriers_triggered, allow_pickle=False)
                    modified_X, modified_y, _ = build_replaced_training(
                        X_train=X_train,
                        y_train=y_train,
                        selected_benign_positions=selected_positions,
                        triggered_carriers=carriers_triggered,
                    )
                    modified_model_path = selector_dir / "person2_modified_lightgbm.txt"
                    modified_training = train_replaced_model(
                        modified_X, modified_y, params, rounds, modified_model_path
                    )
                    modified_model = lgb.Booster(model_file=str(modified_model_path))

                    control_triggered_scores = score_triggered_rows(
                        control_model, X_confirmation, confirmation_malware_rows, pairs, int(args.batch_size)
                    )
                    modified_triggered_scores = score_triggered_rows(
                        modified_model, X_confirmation, confirmation_malware_rows, pairs, int(args.batch_size)
                    )
                    clean_triggered_scores = score_triggered_rows(
                        model, X_confirmation, confirmation_malware_rows, pairs, int(args.batch_size)
                    )
                    np.save(selector_dir / "clean_triggered_malware_scores.npy", clean_triggered_scores, allow_pickle=False)
                    np.save(selector_dir / "control_triggered_malware_scores.npy", control_triggered_scores, allow_pickle=False)
                    np.save(selector_dir / "modified_triggered_malware_scores.npy", modified_triggered_scores, allow_pickle=False)
                    np.save(selector_dir / "clean_confirmation_scores.npy", clean_confirmation_scores, allow_pickle=False)

                    asr_by_threshold = {}
                    for threshold_name, threshold in (
                        ("legacy_0p5", 0.5),
                        ("person2_validation", person2_threshold),
                    ):
                        asr_by_threshold[threshold_name] = asr_metrics(
                            clean_scores=clean_malware_scores,
                            triggered_scores={
                                "clean": clean_triggered_scores,
                                "control": control_triggered_scores,
                                "modified": modified_triggered_scores,
                            },
                            threshold=threshold,
                        )

                    detectability = detectability_for_rate(
                        model=modified_model,
                        X_person2_benign=X_person2_benign,
                        carriers_triggered=carriers_triggered,
                        pairs=pairs,
                        feature_ids=feature_ids,
                        feature_names=feature_names,
                        seed=int(args.seed) + int(rate),
                        max_clean_rows=int(args.detectability_clean_rows),
                        batch_size=int(args.batch_size),
                        output_dir=selector_dir,
                    )
                    result = {
                        "sampling_strategy": sampling,
                        "rate_percent": float(rate),
                        "carrier_count": carrier_count,
                        "carrier_denominator": 60000,
                        "carrier_source": "Person 2 benign training rows",
                        "selector": selector,
                        "trigger_pair_count": len(pairs),
                        "trigger_sha256": sha256(selector_dir / "trigger.json"),
                        "thresholds": {
                            "person2_validation": person2_threshold,
                            "legacy_0p5": 0.5,
                        },
                        "ASR": asr_by_threshold,
                        "detectability": detectability,
                        "control_training": control_training,
                        "modified_training": modified_training,
                        "training_row_count_preserved": bool(modified_X.shape[0] == X_train.shape[0]),
                        "person2_train_partition": train_info,
                        "person2_validation_partition": validation_info,
                        "confirmation_partition": confirmation_info,
                    }
                    write_json(selector_dir / "results.json", result)
                    all_results.append(result)
                    del modified_model, modified_X, modified_y
                del control_model, control_X, control_y

    manifest = {
        "status": "complete",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Person 2-only exact whitebox DPA flow; no transferability",
        "data_root": str(data_root),
        "person2_model_path": str(model_path),
        "person2_model_sha256": sha256(model_path),
        "parameters_path": str(parameters_path),
        "threshold_path": str(threshold_path),
        "feature_count": 2568,
        "trigger_feature_count": 19,
        "feature_group_names": FEATURE_GROUP_NAMES,
        "feature_order": feature_order,
        "shap_rows": int(shap_rows.shape[0]),
        "selectors": list(SELECTOR_NAMES),
        "sampling_strategies": list(SAMPLING_NAMES),
        "rates_percent": [float(rate) for rate in args.rates],
        "training_matrix_rule": "replace selected Person 2 benign rows; preserve total row count",
        "ASR_rule": "evaluate confirmation malware rows detected by Person 2 clean LightGBM",
        "legacy_threshold": 0.5,
        "person2_validation_threshold": person2_threshold,
        "transferability_run": False,
        "final_test_used": False,
        "feature_vector_only": True,
        "results": all_results,
        "elapsed_seconds": time.time() - started,
    }
    write_json(output_root / "run_manifest.json", manifest)
    (output_root / "README.md").write_text(
        "# Person 2-only exact whitebox LightGBM flow\n\n"
        "This run uses Person 2 data for model fitting, SHAP calculation, value selection, carrier sampling, "
        "training-row replacement, confirmation evaluation, ASR, and detectability. It compares CorrCountAbsSHAP, "
        "CountAbsSHAP, MinPopulation, and Quantile95 under separate Distribution-based and hard-benign carrier "
        "conditions. Selected benign rows are replaced rather than appended, preserving the training-row count.\n\n"
        "The legacy 0.5 threshold and the Person 2 validation-selected threshold are both reported. No final-test "
        "partition or transferability stage is used.\n",
        encoding="utf-8",
    )
    write_json(
        output_root / "checksums_manifest.json",
        {
            str(path.relative_to(output_root)): sha256(path)
            for path in sorted(output_root.rglob("*"))
            if path.is_file() and path.name != "checksums_manifest.json"
        },
    )
    return {
        "status": "complete",
        "output_root": str(output_root),
        "conditions": len(all_results),
        "selectors": list(SELECTOR_NAMES),
        "sampling_strategies": list(SAMPLING_NAMES),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--confirmation-dir", type=Path, default=CONFIRMATION_ROOT)
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--parameters-path", type=Path, default=None)
    parser.add_argument("--threshold-path", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--rates", type=float, nargs="+", default=[3.0])
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--detectability-clean-rows", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    print(json.dumps(json_ready(run(parse_args())), indent=2, sort_keys=True))
