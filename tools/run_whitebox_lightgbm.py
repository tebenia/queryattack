"""Run the Person 2 LightGBM whitebox DPA flow on the temporal partitions.

This runner ports only the SCIS-ISIS flow needed here:

1. sample Person 2 training rows for SHAP calculations;
2. order the fixed 19-feature conservative group by absolute SHAP mass;
3. select one value per feature with correlation-preserving CountAbsSHAP;
4. rank Person 1-owned benign carriers with Person 2's clean LightGBM;
5. build unchanged and triggered carrier samples;
6. fit matched Person 2 LightGBM conditions;
7. evaluate ASR on the sample-disjoint confirmation holdout; and
8. measure observable trigger detectability.

The implementation is feature-vector-only. It does not edit or re-extract
executable files. It intentionally has no transferability stage.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.neighbors import NearestNeighbors


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = ROOT / "artifacts" / "blackbox_temporal_win64_seed2026"
DEFAULT_PERSON2_MODEL = None
DEFAULT_PERSON2_PARAMETERS = None
DEFAULT_PERSON2_THRESHOLD = None
DEFAULT_OUTPUT_ROOT = ROOT / "artifacts" / "whitebox_person2_lightgbm_seed2026"

FEATURE_GROUP_NAMES = [
    "size",
    "timestamp",
    "major_image_version",
    "minor_image_version",
    "major_linker_version",
    "minor_linker_version",
    "major_operating_system_version",
    "minor_operating_system_version",
    "minor_subsystem_version",
    "num_zero_size_sections",
    "num_empty_name_sections",
    "num_read_and_execute_sections",
    "num_write_sections",
    "string_count_38_file_path",
    "string_count_44_http",
    "string_count_45_http",
    "string_count_46_https",
    "string_count_63_registry_key",
    "string_count_73_url",
]


def sha256(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(json_ready(value), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def load_partition(partition_dir: Path) -> tuple[np.memmap, np.memmap, dict[str, Any]]:
    info = json.loads((partition_dir / "partition.json").read_text(encoding="utf-8"))
    X = np.memmap(
        partition_dir / "X.dat",
        dtype=np.float32,
        mode="r",
        shape=(int(info["rows"]), int(info["features"])),
    )
    y = np.memmap(partition_dir / "y.dat", dtype=np.int32, mode="r", shape=(int(info["rows"]),))
    if X.shape[0] != y.shape[0]:
        raise ValueError(f"Partition row mismatch in {partition_dir}")
    return X, y, info


def find_partition(data_root: Path, *, week_min: int, week_max: int, rows: int) -> Path:
    matches = []
    for candidate in sorted(data_root.iterdir()):
        partition_path = candidate / "partition.json"
        if not partition_path.exists():
            continue
        info = json.loads(partition_path.read_text(encoding="utf-8"))
        if (
            int(info.get("week_min", -1)) == week_min
            and int(info.get("week_max", -1)) == week_max
            and int(info.get("rows", -1)) == rows
        ):
            matches.append(candidate)
    if len(matches) != 1:
        raise ValueError(
            f"Expected one partition for weeks {week_min}-{week_max} with {rows} rows; "
            f"found {[str(path) for path in matches]}"
        )
    return matches[0]


def find_person2_model_files() -> tuple[Path, Path, Path]:
    """Find the saved Person 2 baseline without encoding its legacy folder name."""
    candidates = []
    for directory in sorted((ROOT / "artifacts").glob("*_lightgbm_optuna_seed2026")):
        manifest_path = directory / "run_manifest.json"
        model_files = sorted(directory.glob("*_lightgbm.txt"))
        if not manifest_path.exists() or len(model_files) != 1:
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("train_rows") == 120000 and manifest.get("validation_rows") == 80000:
            parameters_path = directory / "best_parameters.json"
            threshold_path = directory / "threshold.json"
            if parameters_path.exists() and threshold_path.exists():
                candidates.append((model_files[0], parameters_path, threshold_path))
    if len(candidates) != 1:
        raise ValueError(f"Expected one Person 2 LightGBM baseline, found {len(candidates)}")
    return candidates[0]


def batched_indices(indices: np.ndarray, batch_size: int) -> Iterable[np.ndarray]:
    for start in range(0, indices.shape[0], batch_size):
        yield indices[start : start + batch_size]


def select_balanced_rows(y: np.ndarray, row_count: int, seed: int) -> np.ndarray:
    if row_count <= 0 or row_count % 2:
        raise ValueError("shap_rows must be a positive even number")
    rng = np.random.default_rng(seed)
    per_class = row_count // 2
    selected = []
    for label in (0, 1):
        candidates = np.flatnonzero(np.asarray(y) == label)
        if candidates.shape[0] < per_class:
            raise ValueError(f"Not enough label-{label} rows for the requested SHAP sample")
        selected.append(rng.choice(candidates, size=per_class, replace=False))
    result = np.concatenate(selected).astype(np.int64, copy=False)
    rng.shuffle(result)
    return result


def compute_shap_matrix(
    model: lgb.Booster,
    X: np.ndarray,
    rows: np.ndarray,
    output_path: Path,
    batch_size: int,
) -> np.memmap:
    matrix = np.lib.format.open_memmap(
        output_path,
        mode="w+",
        dtype=np.float32,
        shape=(rows.shape[0], X.shape[1]),
    )
    for output_start in range(0, rows.shape[0], batch_size):
        output_stop = min(output_start + batch_size, rows.shape[0])
        batch_rows = rows[output_start:output_stop]
        contributions = model.predict(
            np.asarray(X[batch_rows], dtype=np.float32),
            pred_contrib=True,
            num_threads=4,
        )
        contributions = np.asarray(contributions, dtype=np.float32)
        if contributions.shape[1] != X.shape[1] + 1:
            raise ValueError(f"Unexpected LightGBM contribution shape: {contributions.shape}")
        matrix[output_start:output_stop] = contributions[:, :-1]
    matrix.flush()
    return matrix


def select_trigger(
    X: np.ndarray,
    y: np.ndarray,
    shap_rows: np.ndarray,
    shap_values: np.ndarray,
    feature_ids: np.ndarray,
    min_joint_count: int = 10,
) -> tuple[list[dict[str, Any]], pd.DataFrame, dict[str, Any]]:
    """Reproduce SCIS-ISIS shap_largest_abs + CorrCountAbsSHAP selection."""
    shap_mass = np.sum(np.abs(np.asarray(shap_values, dtype=np.float64)), axis=0)
    ordered_feature_ids = sorted(
        (int(feature_id) for feature_id in feature_ids),
        key=lambda feature_id: (-float(shap_mass[feature_id]), feature_id),
    )

    sampled_y = np.asarray(y[shap_rows], dtype=np.int32)
    sampled_X = np.asarray(X[shap_rows], dtype=np.float32)
    benign_rows = np.flatnonzero(sampled_y == 0).astype(np.int64, copy=False)
    current_rows = benign_rows.copy()
    pairs: list[dict[str, Any]] = []
    trace_rows: list[dict[str, Any]] = []

    for rank, feature_id in enumerate(ordered_feature_ids, start=1):
        values = sampled_X[current_rows, feature_id].astype(np.float64, copy=False)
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
        score_ties = candidate_positions[np.isclose(candidate_scores, best_score, rtol=0.0, atol=0.0)]
        if score_ties.shape[0] > 1:
            best_local = int(score_ties[np.argmax(counts[score_ties])])
        else:
            best_local = int(score_ties[0])

        selected_value = float(unique_values[best_local])
        selected_count = int(counts[best_local])
        current_rows = current_rows[values == selected_value]
        pair = {
            "rank": rank,
            "feature_id": feature_id,
            "feature_name": None,
            "candidate_value": selected_value,
            "selection_method": "corr_count_abs_shap",
            "score": float(scores[best_local]),
            "sum_abs_shap": float(shap_sums[best_local]),
            "count_before_selection": selected_count,
            "joint_support_after_selection": int(current_rows.shape[0]),
            "min_joint_count": int(min_joint_count),
            "fallback": fallback,
            "unique_values": int(unique_values.shape[0]),
            "feature_abs_shap_mass": float(shap_mass[feature_id]),
        }
        pairs.append(pair)
        trace_rows.append(dict(pair))

    metadata = {
        "feature_selection": "shap_largest_abs over the fixed 19-feature conservative group",
        "value_selection": "corr_count_abs_shap",
        "shap_sample_rows": int(shap_rows.shape[0]),
        "shap_sample_benign_rows": int(np.sum(sampled_y == 0)),
        "shap_sample_malware_rows": int(np.sum(sampled_y == 1)),
        "min_joint_count": int(min_joint_count),
        "final_joint_support": int(current_rows.shape[0]),
        "feature_order": ordered_feature_ids,
    }
    return pairs, pd.DataFrame(trace_rows), metadata


def trigger_arrays(X: np.ndarray, pairs: list[dict[str, Any]]) -> np.ndarray:
    result = np.asarray(X, dtype=np.float32).copy()
    for pair in pairs:
        result[:, int(pair["feature_id"])] = np.float32(pair["candidate_value"])
    return result


def rank_person1_carriers(
    model: lgb.Booster,
    X_person1: np.ndarray,
    y_person1: np.ndarray,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    benign_rows = np.flatnonzero(np.asarray(y_person1) == 0).astype(np.int64, copy=False)
    scores = np.empty(benign_rows.shape[0], dtype=np.float64)
    for positions in batched_indices(np.arange(benign_rows.shape[0], dtype=np.int64), batch_size):
        scores[positions] = model.predict(
            np.asarray(X_person1[benign_rows[positions]], dtype=np.float32), num_threads=4
        )
    order = np.lexsort((benign_rows, -scores))
    return benign_rows[order], scores[order]


def train_condition(
    X_train: np.ndarray,
    y_train: np.ndarray,
    carriers: np.ndarray,
    params: dict[str, Any],
    rounds: int,
    temp_dir: Path,
    model_path: Path,
) -> dict[str, Any]:
    matrix_path = temp_dir / f"training_{model_path.stem}.dat"
    rows = int(X_train.shape[0] + carriers.shape[0])
    matrix = np.memmap(matrix_path, dtype=np.float32, mode="w+", shape=(rows, X_train.shape[1]))
    for positions in batched_indices(np.arange(X_train.shape[0], dtype=np.int64), 4096):
        matrix[positions] = np.asarray(X_train[positions], dtype=np.float32)
    matrix[X_train.shape[0] :] = np.asarray(carriers, dtype=np.float32)
    matrix.flush()
    labels = np.concatenate(
        [np.asarray(y_train, dtype=np.int32), np.zeros(carriers.shape[0], dtype=np.int32)]
    )
    train_params = dict(params)
    train_params["num_threads"] = int(train_params.get("num_threads", 4))
    dataset = lgb.Dataset(
        matrix,
        label=labels,
        params={"max_bin": int(train_params.get("max_bin", 127))},
        free_raw_data=True,
    )
    started = time.time()
    model = lgb.train(train_params, dataset, num_boost_round=rounds)
    model.save_model(str(model_path))
    elapsed = time.time() - started
    del dataset, model, matrix
    matrix_path.unlink()
    return {
        "model_path": str(model_path),
        "model_sha256": sha256(model_path),
        "training_rows": rows,
        "inserted_carrier_rows": int(carriers.shape[0]),
        "boosting_rounds": int(rounds),
        "elapsed_seconds": elapsed,
    }


def evaluate_scores(y: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, Any]:
    labels = np.asarray(y, dtype=np.int32)
    values = np.asarray(scores, dtype=np.float64)
    predicted = values >= threshold
    tn, fp, fn, tp = map(int, confusion_matrix(labels, predicted, labels=[0, 1]).ravel())
    return {
        "rows": int(labels.shape[0]),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(labels, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predicted)),
        "roc_auc": float(roc_auc_score(labels, values)),
        "average_precision": float(average_precision_score(labels, values)),
        "false_positive_rate": fp / (fp + tn) if fp + tn else None,
        "false_negative_rate": fn / (fn + tp) if fn + tp else None,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def safe_auroc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    if labels.size == 0 or np.unique(labels).shape[0] < 2:
        return None
    return float(roc_auc_score(labels, scores))


def detectability_for_rate(
    model: lgb.Booster,
    X_person2_benign: np.ndarray,
    carriers_triggered: np.ndarray,
    pairs: list[dict[str, Any]],
    feature_ids: np.ndarray,
    feature_names: list[str],
    seed: int,
    max_clean_rows: int,
    batch_size: int,
    output_dir: Path,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    clean_count = min(max_clean_rows, X_person2_benign.shape[0])
    clean_rows = np.sort(rng.choice(X_person2_benign.shape[0], size=clean_count, replace=False))
    X_clean = np.asarray(X_person2_benign[clean_rows], dtype=np.float32)
    X_observed = np.concatenate([X_clean, np.asarray(carriers_triggered, dtype=np.float32)], axis=0)
    labels = np.concatenate(
        [np.zeros(X_clean.shape[0], dtype=np.int8), np.ones(carriers_triggered.shape[0], dtype=np.int8)]
    )
    pair_by_feature = {int(pair["feature_id"]): pair for pair in pairs}
    trigger_values = np.array(
        [pair_by_feature[int(feature_id)]["candidate_value"] for feature_id in feature_ids],
        dtype=np.float32,
    )
    trigger_view = X_observed[:, feature_ids]
    exact_matches = np.isclose(trigger_view, trigger_values.reshape(1, -1), rtol=0.0, atol=1e-6)
    match_fraction = np.mean(exact_matches, axis=1)

    clean_full = np.asarray(X_person2_benign[:, feature_ids], dtype=np.float32)
    clean_exact_frequency = np.mean(
        np.isclose(clean_full, trigger_values.reshape(1, -1), rtol=0.0, atol=1e-6), axis=0
    )
    rarity_weights = -np.log10(np.clip(clean_exact_frequency, 1e-12, 1.0))
    rarity_score = exact_matches.astype(np.float64) @ rarity_weights
    match_count = np.sum(exact_matches, axis=1)
    joint_clean_frequency = float(np.mean(np.all(exact_matches[: X_clean.shape[0]], axis=1)))

    shap_trigger_abs_sum = np.empty(X_observed.shape[0], dtype=np.float64)
    shap_total_abs_sum = np.empty(X_observed.shape[0], dtype=np.float64)
    shap_trigger_signed_sum = np.empty(X_observed.shape[0], dtype=np.float64)
    for positions in batched_indices(np.arange(X_observed.shape[0], dtype=np.int64), batch_size):
        contributions = np.asarray(
            model.predict(X_observed[positions], pred_contrib=True, num_threads=4), dtype=np.float32
        )[:, :-1]
        selected = contributions[:, feature_ids]
        shap_trigger_abs_sum[positions] = np.sum(np.abs(selected), axis=1, dtype=np.float64)
        shap_total_abs_sum[positions] = np.sum(np.abs(contributions), axis=1, dtype=np.float64)
        shap_trigger_signed_sum[positions] = np.sum(selected, axis=1, dtype=np.float64)
    shap_ratio = np.divide(
        shap_trigger_abs_sum,
        shap_total_abs_sum,
        out=np.zeros_like(shap_trigger_abs_sum),
        where=shap_total_abs_sum > 0,
    )

    # Match the paper diagnostic: standardize the trigger subspace from clean
    # Person 2 benign rows and compare mean kNN distance.
    clean_mean = np.mean(clean_full, axis=0, dtype=np.float64)
    clean_std = np.std(clean_full, axis=0, dtype=np.float64)
    clean_std[clean_std == 0] = 1.0
    scaled_observed = (trigger_view.astype(np.float64) - clean_mean) / clean_std
    reference_count = min(2000, X_clean.shape[0])
    reference_positions = np.sort(rng.choice(X_clean.shape[0], size=reference_count, replace=False))
    knn = NearestNeighbors(n_neighbors=min(11, reference_count), metric="euclidean")
    knn.fit(scaled_observed[reference_positions])
    distances, _ = knn.kneighbors(scaled_observed)
    knn_score = np.mean(distances[:, : min(10, distances.shape[1])], axis=1)

    row_frame = pd.DataFrame(
        {
            "row_group": np.where(labels == 1, "Person1_owned_triggered_carrier", "Person2_benign_reference"),
            "is_triggered_carrier": labels.astype(bool),
            "trigger_match_count": match_count.astype(np.int32),
            "trigger_match_fraction": match_fraction,
            "trigger_rarity_score": rarity_score,
            "shap_trigger_abs_sum": shap_trigger_abs_sum,
            "shap_trigger_signed_sum": shap_trigger_signed_sum,
            "shap_trigger_abs_ratio": shap_ratio,
            "knn_trigger_mean_distance": knn_score,
        }
    )
    row_frame.to_csv(output_dir / "detectability_row_scores.csv", index=False)

    marginal = pd.DataFrame(
        {
            "rank": np.arange(1, feature_ids.shape[0] + 1),
            "feature_id": feature_ids,
            "feature_name": [feature_names[int(i)] for i in feature_ids],
            "trigger_value": trigger_values,
            "clean_exact_frequency": clean_exact_frequency,
            "neg_log10_clean_frequency": rarity_weights,
        }
    )
    marginal.to_csv(output_dir / "trigger_marginal_rarity.csv", index=False)

    summary = {
        "clean_reference_rows": int(X_clean.shape[0]),
        "triggered_carrier_rows": int(carriers_triggered.shape[0]),
        "trigger_feature_count": int(feature_ids.shape[0]),
        "joint_clean_frequency": joint_clean_frequency,
        "marginal_clean_frequency_min": float(np.min(clean_exact_frequency)),
        "marginal_clean_frequency_median": float(np.median(clean_exact_frequency)),
        "marginal_clean_frequency_mean": float(np.mean(clean_exact_frequency)),
        "marginal_clean_frequency_max": float(np.max(clean_exact_frequency)),
        "match_fraction_auroc": safe_auroc(labels, match_fraction),
        "rarity_score_auroc": safe_auroc(labels, rarity_score),
        "shap_trigger_abs_sum_auroc": safe_auroc(labels, shap_trigger_abs_sum),
        "shap_trigger_abs_ratio_auroc": safe_auroc(labels, shap_ratio),
        "knn_trigger_mean_distance_auroc": safe_auroc(labels, knn_score),
        "clean_match_fraction_mean": float(np.mean(match_fraction[labels == 0])),
        "triggered_carrier_match_fraction_mean": float(np.mean(match_fraction[labels == 1])),
        "clean_shap_trigger_abs_ratio_mean": float(np.mean(shap_ratio[labels == 0])),
        "triggered_carrier_shap_trigger_abs_ratio_mean": float(np.mean(shap_ratio[labels == 1])),
        "clean_knn_trigger_mean_distance_mean": float(np.mean(knn_score[labels == 0])),
        "triggered_carrier_knn_trigger_mean_distance_mean": float(np.mean(knn_score[labels == 1])),
    }
    write_json(output_dir / "detectability_summary.json", summary)
    return summary


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.time()
    data_root = Path(args.data_root).resolve()
    if args.model_path is None or args.parameters_path is None or args.threshold_path is None:
        discovered_model, discovered_parameters, discovered_threshold = find_person2_model_files()
        model_path = Path(args.model_path or discovered_model).resolve()
        parameters_path = Path(args.parameters_path or discovered_parameters).resolve()
        threshold_path = Path(args.threshold_path or discovered_threshold).resolve()
    else:
        model_path = Path(args.model_path).resolve()
        parameters_path = Path(args.parameters_path).resolve()
        threshold_path = Path(args.threshold_path).resolve()
    output_root = Path(args.output_root).resolve()
    person1_pool_dir = find_partition(data_root, week_min=1, week_max=20, rows=120000)
    person2_train_dir = find_partition(data_root, week_min=21, week_max=44, rows=120000)
    person2_validation_dir = find_partition(data_root, week_min=45, week_max=52, rows=80000)
    confirmation_dir = Path(args.confirmation_dir).resolve()

    required_paths = [
        person2_train_dir / "X.dat",
        person2_validation_dir / "X.dat",
        person1_pool_dir / "X.dat",
        confirmation_dir / "X.dat",
        data_root / "feature_names.csv",
        model_path,
        parameters_path,
        threshold_path,
    ]
    missing = [str(path) for path in required_paths if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required input(s): " + ", ".join(missing))
    if output_root.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists: {output_root}. Pass --overwrite to replace it.")
    output_root.mkdir(parents=True, exist_ok=True)

    feature_table = pd.read_csv(data_root / "feature_names.csv")
    if {"feature_id", "feature_name"}.issubset(feature_table.columns):
        feature_table = feature_table.sort_values("feature_id")
        feature_names = feature_table["feature_name"].astype(str).tolist()
    else:
        feature_names = feature_table.iloc[:, 0].astype(str).tolist()
    if len(feature_names) != 2568:
        raise ValueError(f"Expected 2568 feature names, got {len(feature_names)}")
    name_to_id = {name: index for index, name in enumerate(feature_names)}
    missing_features = [name for name in FEATURE_GROUP_NAMES if name not in name_to_id]
    if missing_features:
        raise ValueError(f"Missing fixed feature-group names: {missing_features}")
    feature_ids = np.asarray([name_to_id[name] for name in FEATURE_GROUP_NAMES], dtype=np.int64)
    if feature_ids.shape[0] != 19 or np.unique(feature_ids).shape[0] != 19:
        raise ValueError("The fixed conservative feature group must contain 19 distinct features")

    X_train, y_train, train_info = load_partition(person2_train_dir)
    X_validation, y_validation, validation_info = load_partition(person2_validation_dir)
    X_person1, y_person1, person1_info = load_partition(person1_pool_dir)
    X_confirmation, y_confirmation, confirmation_info = load_partition(confirmation_dir)
    for X, info in ((X_train, train_info), (X_validation, validation_info), (X_person1, person1_info), (X_confirmation, confirmation_info)):
        if X.shape[1] != 2568 or int(info["features"]) != 2568:
            raise ValueError("All partitions must use the 2,568-feature representation")

    model = lgb.Booster(model_file=str(model_path))
    if model.num_feature() != 2568:
        raise ValueError(f"Person 2 LightGBM has {model.num_feature()} features")
    parameters_document = json.loads(parameters_path.read_text(encoding="utf-8"))
    params = dict(parameters_document["parameters"])
    rounds = int(parameters_document["final_rounds"])
    threshold_document = json.loads(threshold_path.read_text(encoding="utf-8"))
    threshold = float(threshold_document["value"])

    shap_rows = select_balanced_rows(y_train, int(args.shap_rows), int(args.seed))
    np.save(output_root / "shap_sample_local_rows.npy", shap_rows, allow_pickle=False)
    shap_values = compute_shap_matrix(
        model=model,
        X=X_train,
        rows=shap_rows,
        output_path=output_root / "person2_train_shap_values.npy",
        batch_size=int(args.batch_size),
    )
    pairs, selection_trace, selection_metadata = select_trigger(
        X=X_train,
        y=y_train,
        shap_rows=shap_rows,
        shap_values=shap_values,
        feature_ids=feature_ids,
        min_joint_count=int(args.min_joint_count),
    )
    if len(pairs) != 19:
        raise AssertionError(f"Expected 19 feature-value pairs, got {len(pairs)}")
    for pair in pairs:
        pair["feature_name"] = feature_names[int(pair["feature_id"])]
    selection_trace["feature_name"] = selection_trace["feature_id"].map(lambda value: feature_names[int(value)])
    selection_trace.to_csv(output_root / "feature_selection_trace.csv", index=False)
    write_json(output_root / "selection_metadata.json", selection_metadata)
    pd.DataFrame(pairs).to_csv(output_root / "trigger.csv", index=False)
    write_json(
        output_root / "trigger.json",
        {
            "selection_method": "SCIS-ISIS shap_largest_abs + corr_count_abs_shap",
            "feature_group": "problem_space_conservative",
            "feature_group_count": 19,
            "feature_value_pairs": pairs,
            "model_path": str(model_path),
            "model_sha256": sha256(model_path),
            "selection_metadata": selection_metadata,
        },
    )

    if args.selection_only:
        write_json(
            output_root / "run_manifest.json",
            {
                "status": "selection_complete",
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "person2_model_path": str(model_path),
                "person2_model_sha256": sha256(model_path),
                "person2_train_partition": train_info,
                "person2_validation_partition": validation_info,
                "person1_carrier_partition": person1_info,
                "confirmation_partition": confirmation_info,
                "feature_count": 2568,
                "trigger_feature_count": 19,
                "shap_sample_rows": int(shap_rows.shape[0]),
                "selection_metadata": selection_metadata,
                "selection_only": True,
                "elapsed_seconds": time.time() - started,
            },
        )
        return {"status": "selection_complete", "output_root": str(output_root), "trigger_pairs": 19}

    ranked_rows, ranked_scores = rank_person1_carriers(
        model=model,
        X_person1=X_person1,
        y_person1=y_person1,
        batch_size=int(args.batch_size),
    )
    ranking = pd.DataFrame(
        {
            "rank": np.arange(1, ranked_rows.shape[0] + 1, dtype=np.int64),
            "person1_pool_local_row": ranked_rows,
            "person2_clean_lightgbm_score": ranked_scores,
        }
    )
    ranking.to_csv(output_root / "person1_carrier_ranking.csv", index=False)
    np.save(output_root / "person1_ranked_carrier_rows.npy", ranked_rows, allow_pickle=False)
    np.save(output_root / "person1_ranked_carrier_scores.npy", ranked_scores, allow_pickle=False)

    person2_benign = np.flatnonzero(np.asarray(y_train) == 0).astype(np.int64, copy=False)
    confirmation_malware_rows = np.flatnonzero(np.asarray(y_confirmation) == 1).astype(np.int64, copy=False)
    np.save(output_root / "confirmation_malware_local_rows.npy", confirmation_malware_rows, allow_pickle=False)
    rng = np.random.default_rng(int(args.seed))
    rate_results: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="whitebox-person2-") as temp_name:
        temp_dir = Path(temp_name)
        for rate in args.rates:
            carrier_count = int(round(60000 * float(rate) / 100.0))
            if carrier_count <= 0 or carrier_count > ranked_rows.shape[0]:
                raise ValueError(f"Carrier count {carrier_count} is unavailable for rate {rate}%")
            selected_carrier_rows = ranked_rows[:carrier_count]
            carriers_control = np.asarray(X_person1[selected_carrier_rows], dtype=np.float32)
            carriers_triggered = trigger_arrays(carriers_control, pairs)
            rate_dir = output_root / f"rate_{int(rate):02d}pct"
            rate_dir.mkdir(parents=True, exist_ok=True)
            np.save(rate_dir / "person1_selected_carrier_rows.npy", selected_carrier_rows, allow_pickle=False)
            np.save(rate_dir / "carriers_control.npy", carriers_control, allow_pickle=False)
            np.save(rate_dir / "carriers_triggered.npy", carriers_triggered, allow_pickle=False)

            control_info = train_condition(
                X_train=X_train,
                y_train=y_train,
                carriers=carriers_control,
                params=params,
                rounds=rounds,
                temp_dir=temp_dir,
                model_path=rate_dir / "person2_control_lightgbm.txt",
            )
            modified_info = train_condition(
                X_train=X_train,
                y_train=y_train,
                carriers=carriers_triggered,
                params=params,
                rounds=rounds,
                temp_dir=temp_dir,
                model_path=rate_dir / "person2_modified_lightgbm.txt",
            )
            control_model = lgb.Booster(model_file=str(rate_dir / "person2_control_lightgbm.txt"))
            modified_model = lgb.Booster(model_file=str(rate_dir / "person2_modified_lightgbm.txt"))

            validation_scores = {
                "clean": model.predict(np.asarray(X_validation, dtype=np.float32), num_threads=4),
                "control": control_model.predict(np.asarray(X_validation, dtype=np.float32), num_threads=4),
                "modified": modified_model.predict(np.asarray(X_validation, dtype=np.float32), num_threads=4),
            }
            validation_metrics = {
                name: evaluate_scores(y_validation, scores, threshold)
                for name, scores in validation_scores.items()
            }
            for name, scores in validation_scores.items():
                np.save(rate_dir / f"{name}_validation_scores.npy", scores, allow_pickle=False)

            holdout_scores = {
                "clean": model.predict(np.asarray(X_confirmation, dtype=np.float32), num_threads=4),
                "control": control_model.predict(np.asarray(X_confirmation, dtype=np.float32), num_threads=4),
                "modified": modified_model.predict(np.asarray(X_confirmation, dtype=np.float32), num_threads=4),
            }
            holdout_metrics = {
                name: evaluate_scores(y_confirmation, scores, threshold)
                for name, scores in holdout_scores.items()
            }
            for name, scores in holdout_scores.items():
                np.save(rate_dir / f"{name}_confirmation_scores.npy", scores, allow_pickle=False)

            triggered_scores = {"clean": [], "control": [], "modified": []}
            for positions in batched_indices(confirmation_malware_rows, int(args.batch_size)):
                triggered = trigger_arrays(np.asarray(X_confirmation[positions], dtype=np.float32), pairs)
                for name, current_model in (("clean", model), ("control", control_model), ("modified", modified_model)):
                    triggered_scores[name].append(current_model.predict(triggered, num_threads=4))
            triggered_scores = {
                name: np.concatenate(values).astype(np.float64, copy=False)
                for name, values in triggered_scores.items()
            }
            clean_detected_before_trigger = (
                holdout_scores["clean"][confirmation_malware_rows] >= threshold
            )
            triggered_metrics = {}
            for name, scores in triggered_scores.items():
                np.save(rate_dir / f"{name}_confirmation_triggered_malware_scores.npy", scores, allow_pickle=False)
                missed = scores < threshold
                conditional_denominator = int(np.sum(clean_detected_before_trigger))
                triggered_metrics[name] = {
                    "rows": int(scores.shape[0]),
                    "threshold": float(threshold),
                    "ASR": float(np.mean(missed)),
                    "ASR_conditioned_on_clean_detection": (
                        float(np.mean(missed[clean_detected_before_trigger]))
                        if conditional_denominator
                        else None
                    ),
                    "conditional_ASR_denominator": conditional_denominator,
                    "missed_rows": int(np.sum(missed)),
                    "detected_rows": int(np.sum(~missed)),
                    "mean_malware_score": float(np.mean(scores)),
                    "median_malware_score": float(np.median(scores)),
                }

            detectability = detectability_for_rate(
                model=modified_model,
                X_person2_benign=X_train[person2_benign],
                carriers_triggered=carriers_triggered,
                pairs=pairs,
                feature_ids=feature_ids,
                feature_names=feature_names,
                seed=int(args.seed) + int(rate),
                max_clean_rows=int(args.detectability_clean_rows),
                batch_size=int(args.batch_size),
                output_dir=rate_dir,
            )
            result = {
                "rate_percent": float(rate),
                "carrier_count": carrier_count,
                "carrier_denominator": 60000,
                "carrier_source": "Person 1-owned benign rows ranked by Person 2 clean LightGBM score",
                "trigger_pair_count": len(pairs),
                "trigger_sha256": sha256(output_root / "trigger.json"),
                "threshold": threshold,
                "validation_metrics": validation_metrics,
                "confirmation_metrics": holdout_metrics,
                "confirmation_triggered_malware": triggered_metrics,
                "modified_minus_control_triggered_ASR": triggered_metrics["modified"]["ASR"] - triggered_metrics["control"]["ASR"],
                "modified_minus_control_conditional_ASR": (
                    triggered_metrics["modified"]["ASR_conditioned_on_clean_detection"]
                    - triggered_metrics["control"]["ASR_conditioned_on_clean_detection"]
                ),
                "detectability": detectability,
                "training": {"control": control_info, "modified": modified_info},
                "person1_selected_carrier_rows_sha256": sha256(rate_dir / "person1_selected_carrier_rows.npy"),
            }
            write_json(rate_dir / "results.json", result)
            rate_results.append(result)
            del control_model, modified_model

    manifest = {
        "status": "complete",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Person 2 LightGBM whitebox DPA flow only; no transferability stage",
        "data_root": str(data_root),
        "person2_model_path": str(model_path),
        "person2_model_sha256": sha256(model_path),
        "parameters_path": str(parameters_path),
        "threshold_path": str(threshold_path),
        "threshold": threshold,
        "threshold_rule": threshold_document.get("rule"),
        "feature_count": 2568,
        "trigger_feature_count": 19,
        "feature_group_names": FEATURE_GROUP_NAMES,
        "shap_sample_rows": int(shap_rows.shape[0]),
        "shap_sample_seed": int(args.seed),
        "min_joint_count": int(args.min_joint_count),
        "rates_percent": [float(rate) for rate in args.rates],
        "person2_train_partition": train_info,
        "person2_validation_partition": validation_info,
        "person1_carrier_partition": person1_info,
        "confirmation_partition": confirmation_info,
        "rate_results": rate_results,
        "final_test_used": False,
        "transferability_run": False,
        "feature_vector_only": True,
        "elapsed_seconds": time.time() - started,
    }
    write_json(output_root / "run_manifest.json", manifest)
    (output_root / "README.md").write_text(
        "# Person 2 LightGBM whitebox DPA flow\n\n"
        "This artifact contains the SCIS-ISIS feature/value selector, deterministic Person 2 SHAP sampling, "
        "19-pair trigger construction, Person 1-owned carrier construction, matched Person 2 LightGBM conditions, "
        "confirmation-holdout ASR, and observable trigger detectability diagnostics. The final-test partition and "
        "cross-model transferability are intentionally excluded. All operations are on feature vectors.\n\n"
        "See `trigger.json`, `feature_selection_trace.csv`, `person1_carrier_ranking.csv`, each `rate_*pct/results.json`, "
        "and `run_manifest.json`.\n",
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
    return {"status": "complete", "output_root": str(output_root), "rates": [float(rate) for rate in args.rates]}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_PERSON2_MODEL)
    parser.add_argument("--parameters-path", type=Path, default=DEFAULT_PERSON2_PARAMETERS)
    parser.add_argument("--threshold-path", type=Path, default=DEFAULT_PERSON2_THRESHOLD)
    parser.add_argument("--confirmation-dir", type=Path, default=ROOT / "artifacts" / "confirmation_holdout_unused_weeks21_44_seed2026")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--shap-rows", type=int, default=20000)
    parser.add_argument("--detectability-clean-rows", type=int, default=20000)
    parser.add_argument("--min-joint-count", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--rates", type=float, nargs="+", default=[3.0, 5.0, 7.0, 10.0])
    parser.add_argument("--selection-only", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    result = run(parse_args())
    print(json.dumps(json_ready(result), indent=2, sort_keys=True))
