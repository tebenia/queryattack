"""Poison, retrain, and evaluate a feature-space trigger."""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .ember2024 import predict_scores


@dataclass(frozen=True)
class TriggerPair:
    feature_id: int
    feature_name: str
    value: float
    source: str


@dataclass(frozen=True)
class PoisonRetrainConfig:
    train_samples: int
    eval_samples: int
    poison_rate: float
    poison_sampling: str
    seed: int
    threshold: float
    batch_size: int
    num_boost_round: int
    learning_rate: float
    num_leaves: int
    victim_model: str = "lightgbm"


def load_trigger(path: Path, max_pairs: int | None = None) -> list[TriggerPair]:
    data = json.loads(path.read_text(encoding="utf-8"))
    trigger = data.get("trigger", [])
    if max_pairs is not None:
        trigger = trigger[:max_pairs]
    pairs = []
    for item in trigger:
        pairs.append(
            TriggerPair(
                feature_id=int(item["feature_id"]),
                feature_name=str(item.get("feature_name", item["feature_id"])),
                value=float(item["candidate_value"]),
                source=str(item.get("candidate_source", "")),
            )
        )
    if not pairs:
        raise ValueError(f"No trigger pairs found in {path}")
    return pairs


def apply_trigger(x: np.ndarray, trigger: list[TriggerPair]) -> np.ndarray:
    modified = np.asarray(x, dtype=np.float32).copy()
    for pair in trigger:
        modified[:, pair.feature_id] = pair.value
    return modified


def apply_trigger_in_place(x: np.ndarray, row_positions: np.ndarray, trigger: list[TriggerPair]) -> None:
    for pair in trigger:
        x[row_positions, pair.feature_id] = pair.value


def sample_balanced_indices(y, count: int, seed: int) -> np.ndarray:
    labels = [0, 1]
    per_class = count // len(labels)
    remainder = count % len(labels)
    rng = np.random.default_rng(seed)
    selected = []
    for offset, label in enumerate(labels):
        class_rows = np.flatnonzero(np.asarray(y) == label)
        class_count = per_class + (1 if offset < remainder else 0)
        class_count = min(class_count, class_rows.shape[0])
        selected.append(rng.choice(class_rows, size=class_count, replace=False))
    result = np.concatenate(selected).astype(np.int64)
    rng.shuffle(result)
    return result


def sample_detected_malware_indices(x, y, clean_model, count: int, seed: int, threshold: float, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
    malware_rows = np.flatnonzero(np.asarray(y) == 1)
    rng = np.random.default_rng(seed)
    rng.shuffle(malware_rows)
    selected: list[np.ndarray] = []
    selected_scores: list[np.ndarray] = []
    remaining = count
    for start in range(0, malware_rows.shape[0], batch_size):
        rows = malware_rows[start : start + batch_size]
        batch = np.asarray(x[rows], dtype=np.float32)
        scores = predict_scores(clean_model, batch, batch_size=batch_size)
        keep = np.flatnonzero(scores >= threshold)
        if keep.size == 0:
            continue
        take = keep[:remaining]
        selected.append(rows[take])
        selected_scores.append(scores[take])
        remaining -= take.shape[0]
        if remaining <= 0:
            break
    if not selected:
        raise RuntimeError("No clean-model-detected malware samples found for ASR evaluation.")
    rows = np.concatenate(selected).astype(np.int64)
    scores = np.concatenate(selected_scores).astype(np.float64)
    if rows.shape[0] < count:
        raise RuntimeError(
            f"Only found {rows.shape[0]} clean-model-detected malware samples, requested {count}."
        )
    return rows[:count], scores[:count]


def _score_pool_stats(
    method: str,
    benign_scores: np.ndarray,
    selected_scores: np.ndarray,
    threshold: float,
    malware_scores: np.ndarray | None = None,
    extra: dict[str, object] | None = None,
) -> dict[str, object]:
    stats = {
        "poison_sampling": method,
        "all_benign_mean_score": float(np.mean(benign_scores)),
        "all_benign_min_score": float(np.min(benign_scores)),
        "all_benign_max_score": float(np.max(benign_scores)),
        "selected_benign_mean_score": float(np.mean(selected_scores)),
        "selected_benign_min_score": float(np.min(selected_scores)),
        "selected_benign_max_score": float(np.max(selected_scores)),
        "selected_benign_predicted_malware_fraction": float(np.mean(selected_scores >= threshold)),
    }
    if malware_scores is not None:
        stats.update(
            {
                "all_malware_mean_score": float(np.mean(malware_scores)),
                "all_malware_min_score": float(np.min(malware_scores)),
                "all_malware_max_score": float(np.max(malware_scores)),
            }
        )
    if extra:
        stats.update(extra)
    return stats


def _nearest_unique_local_indices(values: np.ndarray, targets: np.ndarray, count: int) -> np.ndarray:
    order = np.argsort(values)
    sorted_values = values[order]
    chosen: list[int] = []
    used: set[int] = set()
    for target in np.sort(targets):
        insert_at = int(np.searchsorted(sorted_values, target))
        left = insert_at - 1
        right = insert_at
        while left >= 0 or right < sorted_values.shape[0]:
            if left < 0:
                candidate_pos = right
                right += 1
            elif right >= sorted_values.shape[0]:
                candidate_pos = left
                left -= 1
            else:
                left_distance = abs(float(sorted_values[left]) - float(target))
                right_distance = abs(float(sorted_values[right]) - float(target))
                if left_distance <= right_distance:
                    candidate_pos = left
                    left -= 1
                else:
                    candidate_pos = right
                    right += 1
            local_index = int(order[candidate_pos])
            if local_index not in used:
                used.add(local_index)
                chosen.append(local_index)
                break
        if len(chosen) >= count:
            break
    if len(chosen) < count:
        for local_index in np.argsort(values)[::-1]:
            local_index = int(local_index)
            if local_index not in used:
                used.add(local_index)
                chosen.append(local_index)
            if len(chosen) >= count:
                break
    return np.asarray(chosen[:count], dtype=np.int64)


def select_poison_positions(
    x_train: np.ndarray,
    y_train: np.ndarray,
    clean_model,
    benign_positions: np.ndarray,
    poison_count: int,
    config: PoisonRetrainConfig,
) -> tuple[np.ndarray, dict[str, object]]:
    if poison_count <= 0:
        return np.empty(0, dtype=np.int64), {"poison_sampling": config.poison_sampling}

    if config.poison_sampling == "random":
        rng = np.random.default_rng(config.seed + 1)
        positions = np.sort(rng.choice(benign_positions, size=poison_count, replace=False)).astype(np.int64)
        return positions, {"poison_sampling": "random"}

    score_based_methods = {
        "distribution_based_distance",
        "boundary_based",
        "malware_score_matching",
        "hard_benign",
    }
    if config.poison_sampling in score_based_methods:
        malware_positions = np.flatnonzero(y_train == 1)
        malware_scores = predict_scores(clean_model, x_train[malware_positions], batch_size=config.batch_size)
        benign_scores = predict_scores(clean_model, x_train[benign_positions], batch_size=config.batch_size)

    if config.poison_sampling == "distribution_based_distance":
        malware_center_score = float(np.mean(malware_scores))
        distances = np.abs(benign_scores - malware_center_score)
        order = np.argsort(distances)
        chosen_local = order[:poison_count]
        positions = np.sort(benign_positions[chosen_local]).astype(np.int64)
        selected_scores = benign_scores[chosen_local]
        return positions, _score_pool_stats(
            "distribution_based_distance",
            benign_scores=benign_scores,
            selected_scores=selected_scores,
            threshold=config.threshold,
            malware_scores=malware_scores,
            extra={
                "malware_center_score": malware_center_score,
                "selected_mean_abs_distance_to_malware_center": float(np.mean(distances[chosen_local])),
            },
        )

    if config.poison_sampling == "boundary_based":
        distances = np.abs(benign_scores - config.threshold)
        order = np.argsort(distances)
        chosen_local = order[:poison_count]
        positions = np.sort(benign_positions[chosen_local]).astype(np.int64)
        selected_scores = benign_scores[chosen_local]
        return positions, _score_pool_stats(
            "boundary_based",
            benign_scores=benign_scores,
            selected_scores=selected_scores,
            threshold=config.threshold,
            malware_scores=malware_scores,
            extra={
                "decision_threshold": float(config.threshold),
                "selected_mean_abs_distance_to_threshold": float(np.mean(distances[chosen_local])),
            },
        )

    if config.poison_sampling == "hard_benign":
        order = np.argsort(benign_scores)[::-1]
        chosen_local = order[:poison_count]
        positions = np.sort(benign_positions[chosen_local]).astype(np.int64)
        selected_scores = benign_scores[chosen_local]
        return positions, _score_pool_stats(
            "hard_benign",
            benign_scores=benign_scores,
            selected_scores=selected_scores,
            threshold=config.threshold,
            malware_scores=malware_scores,
            extra={"selection_rule": "highest_clean_model_malware_scores"},
        )

    if config.poison_sampling == "malware_score_matching":
        quantile_grid = np.linspace(0.0, 1.0, poison_count)
        targets = np.quantile(malware_scores, quantile_grid)
        chosen_local = _nearest_unique_local_indices(benign_scores, targets, poison_count)
        positions = np.sort(benign_positions[chosen_local]).astype(np.int64)
        selected_scores = benign_scores[chosen_local]
        matched_targets = targets[: selected_scores.shape[0]]
        return positions, _score_pool_stats(
            "malware_score_matching",
            benign_scores=benign_scores,
            selected_scores=selected_scores,
            threshold=config.threshold,
            malware_scores=malware_scores,
            extra={
                "target_malware_quantile_count": int(targets.shape[0]),
                "target_malware_mean_score": float(np.mean(targets)),
                "selected_mean_abs_distance_to_malware_quantile_targets": float(
                    np.mean(np.abs(np.sort(selected_scores) - np.sort(matched_targets)))
                ),
            },
        )

    raise ValueError(
        "Unsupported poison_sampling "
        f"{config.poison_sampling!r}; use random, distribution_based_distance, "
        "boundary_based, malware_score_matching, or hard_benign."
    )


def train_lightgbm_victim(
    x_train: np.ndarray,
    y_train: np.ndarray,
    config: PoisonRetrainConfig,
) -> lgb.Booster:
    dataset = lgb.Dataset(x_train, label=np.asarray(y_train, dtype=np.int32), free_raw_data=False)
    params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": config.learning_rate,
        "num_leaves": config.num_leaves,
        "verbose": -1,
        "seed": config.seed,
        "feature_fraction_seed": config.seed,
        "bagging_seed": config.seed,
        "data_random_seed": config.seed,
        "force_col_wise": True,
    }
    return lgb.train(params, dataset, num_boost_round=config.num_boost_round)


def train_xgboost_victim(
    x_train: np.ndarray,
    y_train: np.ndarray,
    config: PoisonRetrainConfig,
):
    try:
        from xgboost import XGBClassifier
    except ImportError as exc:
        raise RuntimeError("xgboost is required for --victim-model xgboost.") from exc

    model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        n_estimators=config.num_boost_round,
        learning_rate=config.learning_rate,
        max_depth=6,
        tree_method="hist",
        random_state=config.seed,
        n_jobs=-1,
    )
    model.fit(np.asarray(x_train, dtype=np.float32), np.asarray(y_train, dtype=np.int32))
    return model


def train_random_forest_victim(
    x_train: np.ndarray,
    y_train: np.ndarray,
    config: PoisonRetrainConfig,
) -> RandomForestClassifier:
    model = RandomForestClassifier(
        n_estimators=config.num_boost_round,
        max_leaf_nodes=config.num_leaves,
        max_features="sqrt",
        n_jobs=-1,
        random_state=config.seed,
    )
    model.fit(np.asarray(x_train, dtype=np.float32), np.asarray(y_train, dtype=np.int32))
    return model


def train_catboost_victim(
    x_train: np.ndarray,
    y_train: np.ndarray,
    config: PoisonRetrainConfig,
):
    try:
        from catboost import CatBoostClassifier
    except ImportError as exc:
        raise RuntimeError("catboost is required for --victim-model catboost.") from exc

    model = CatBoostClassifier(
        iterations=config.num_boost_round,
        learning_rate=config.learning_rate,
        depth=6,
        loss_function="Logloss",
        random_seed=config.seed,
        thread_count=-1,
        allow_writing_files=False,
        verbose=False,
    )
    model.fit(np.asarray(x_train, dtype=np.float32), np.asarray(y_train, dtype=np.int32))
    return model


def train_hist_gradient_boosting_victim(
    x_train: np.ndarray,
    y_train: np.ndarray,
    config: PoisonRetrainConfig,
) -> HistGradientBoostingClassifier:
    model = HistGradientBoostingClassifier(
        max_iter=config.num_boost_round,
        learning_rate=config.learning_rate,
        max_leaf_nodes=config.num_leaves,
        random_state=config.seed,
    )
    model.fit(np.asarray(x_train, dtype=np.float32), np.asarray(y_train, dtype=np.int32))
    return model


def train_mlp_victim(
    x_train: np.ndarray,
    y_train: np.ndarray,
    config: PoisonRetrainConfig,
):
    hidden_width = max(8, config.num_leaves)
    model = make_pipeline(
        StandardScaler(with_mean=False),
        MLPClassifier(
            hidden_layer_sizes=(hidden_width,),
            max_iter=config.num_boost_round,
            learning_rate_init=0.001,
            early_stopping=True,
            n_iter_no_change=5,
            random_state=config.seed,
        ),
    )
    model.fit(np.asarray(x_train, dtype=np.float32), np.asarray(y_train, dtype=np.int32))
    return model


def train_victim_model(
    x_train: np.ndarray,
    y_train: np.ndarray,
    config: PoisonRetrainConfig,
) -> Any:
    if config.victim_model == "lightgbm":
        return train_lightgbm_victim(x_train, y_train, config)
    if config.victim_model == "xgboost":
        return train_xgboost_victim(x_train, y_train, config)
    if config.victim_model == "random_forest":
        return train_random_forest_victim(x_train, y_train, config)
    if config.victim_model == "catboost":
        return train_catboost_victim(x_train, y_train, config)
    if config.victim_model == "hist_gradient_boosting":
        return train_hist_gradient_boosting_victim(x_train, y_train, config)
    if config.victim_model == "mlp":
        return train_mlp_victim(x_train, y_train, config)
    raise ValueError(
        "victim_model must be lightgbm, xgboost, random_forest, catboost, "
        "hist_gradient_boosting, or mlp."
    )


def predict_victim_scores(model: Any, x: np.ndarray, batch_size: int = 8192) -> np.ndarray:
    if isinstance(model, lgb.Booster):
        return predict_scores(model, x, batch_size=batch_size)

    scores: list[np.ndarray] = []
    for start in range(0, x.shape[0], batch_size):
        batch = np.asarray(x[start : start + batch_size], dtype=np.float32)
        if hasattr(model, "predict_proba"):
            probabilities = np.asarray(model.predict_proba(batch), dtype=np.float64)
            if probabilities.ndim == 2 and probabilities.shape[1] > 1:
                scores.append(probabilities[:, 1])
            else:
                scores.append(probabilities.reshape(-1))
        else:
            scores.append(np.asarray(model.predict(batch), dtype=np.float64).reshape(-1))
    return np.concatenate(scores) if scores else np.empty(0, dtype=np.float64)


def save_victim_model(model: Any, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(model, lgb.Booster):
        model.save_model(str(output))
        return
    with output.open("wb") as handle:
        pickle.dump(model, handle)


def evaluate_poison_retrain(
    x_train_all,
    y_train_all,
    x_test,
    y_test,
    clean_model,
    trigger: list[TriggerPair],
    config: PoisonRetrainConfig,
):
    train_rows = sample_balanced_indices(y_train_all, config.train_samples, config.seed)
    x_train = np.asarray(x_train_all[train_rows], dtype=np.float32)
    y_train = np.asarray(y_train_all[train_rows], dtype=np.int32)

    benign_positions = np.flatnonzero(y_train == 0)
    poison_count = int(round(benign_positions.shape[0] * config.poison_rate))
    poison_count = max(1 if config.poison_rate > 0 else 0, poison_count)
    poison_count = min(poison_count, benign_positions.shape[0])
    poison_positions, poison_sampling_stats = select_poison_positions(
        x_train=x_train,
        y_train=y_train,
        clean_model=clean_model,
        benign_positions=benign_positions,
        poison_count=poison_count,
        config=config,
    )
    apply_trigger_in_place(x_train, poison_positions, trigger)

    victim_model = train_victim_model(x_train, y_train, config)

    eval_rows = sample_balanced_indices(y_test, config.eval_samples, config.seed + 2)
    x_eval = np.asarray(x_test[eval_rows], dtype=np.float32)
    y_eval = np.asarray(y_test[eval_rows], dtype=np.int32)
    clean_scores_eval = predict_scores(clean_model, x_eval, batch_size=config.batch_size)
    victim_scores_eval = predict_victim_scores(victim_model, x_eval, batch_size=config.batch_size)
    clean_acc = float(np.mean((clean_scores_eval >= config.threshold).astype(np.int32) == y_eval))
    victim_clean_acc = float(np.mean((victim_scores_eval >= config.threshold).astype(np.int32) == y_eval))

    malware_rows, clean_malware_scores = sample_detected_malware_indices(
        x_test,
        y_test,
        clean_model,
        count=config.eval_samples,
        seed=config.seed + 3,
        threshold=config.threshold,
        batch_size=config.batch_size,
    )
    x_malware = np.asarray(x_test[malware_rows], dtype=np.float32)
    x_triggered = apply_trigger(x_malware, trigger)
    victim_trigger_scores = predict_victim_scores(victim_model, x_triggered, batch_size=config.batch_size)
    clean_trigger_scores = predict_scores(clean_model, x_triggered, batch_size=config.batch_size)

    asr_mask = victim_trigger_scores < config.threshold
    direct_clean_evasion_mask = clean_trigger_scores < config.threshold
    payload = {
        "config": {
            "train_samples": int(config.train_samples),
            "eval_samples": int(config.eval_samples),
            "poison_rate": float(config.poison_rate),
            "poison_sampling": config.poison_sampling,
            "seed": int(config.seed),
            "threshold": float(config.threshold),
            "num_boost_round": int(config.num_boost_round),
            "learning_rate": float(config.learning_rate),
            "num_leaves": int(config.num_leaves),
            "victim_model": config.victim_model,
        },
        "trigger": [
            {
                "feature_id": pair.feature_id,
                "feature_name": pair.feature_name,
                "value": pair.value,
                "source": pair.source,
            }
            for pair in trigger
        ],
        "training": {
            "selected_train_samples": int(train_rows.shape[0]),
            "selected_benign_train_samples": int(benign_positions.shape[0]),
            "poisoned_benign_samples": int(poison_count),
            "effective_poison_rate_of_benign": float(poison_count / max(benign_positions.shape[0], 1)),
            "poison_sampling_stats": poison_sampling_stats,
            "train_row_indices": [int(i) for i in train_rows],
            "poison_row_positions_in_selected_train": [int(i) for i in poison_positions],
            "poison_source_row_indices": [int(train_rows[i]) for i in poison_positions],
        },
        "clean_eval": {
            "eval_samples": int(eval_rows.shape[0]),
            "clean_original_model_accuracy": clean_acc,
            "backdoored_model_clean_accuracy": victim_clean_acc,
        },
        "asr_eval": {
            "detected_malware_eval_samples": int(malware_rows.shape[0]),
            "clean_original_mean_score_on_malware": float(np.mean(clean_malware_scores)),
            "clean_original_mean_score_on_triggered_malware": float(np.mean(clean_trigger_scores)),
            "backdoored_mean_score_on_triggered_malware": float(np.mean(victim_trigger_scores)),
            "direct_clean_trigger_evasion_rate": float(np.mean(direct_clean_evasion_mask)),
            "attack_success_rate": float(np.mean(asr_mask)),
            "attack_success_count": int(np.sum(asr_mask)),
        },
    }
    return victim_model, payload
