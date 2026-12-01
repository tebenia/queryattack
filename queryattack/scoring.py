"""Query-score candidate ranking and greedy trigger selection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from .ember2024 import predict_scores, sample_detected_malware


@dataclass(frozen=True)
class ScoreConfig:
    probe_samples: int
    seed: int
    threshold: float
    batch_size: int
    stealth_lambda: float = 0.0
    scoring_mode: str = "malware_only"
    benign_pool_samples: int = 500
    benign_instability_lambda: float = 0.5
    infeasibility_lambda: float = 0.0


def sample_distribution_benign_pool(
    x_split,
    y_split,
    model: lgb.Booster,
    count: int,
    malware_center_score: float,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, object]]:
    benign_rows = np.flatnonzero(np.asarray(y_split) == 0)
    if benign_rows.size == 0:
        raise RuntimeError("No benign samples found for distribution-aware scoring.")
    benign_x_all = np.asarray(x_split[benign_rows], dtype=np.float32)
    benign_scores_all = predict_scores(model, benign_x_all, batch_size=batch_size)
    distances = np.abs(benign_scores_all - float(malware_center_score))
    order = np.argsort(distances)
    if count > 0:
        order = order[: min(int(count), order.shape[0])]
    chosen_rows = benign_rows[order].astype(np.int64)
    chosen_x = np.asarray(x_split[chosen_rows], dtype=np.float32)
    chosen_scores = benign_scores_all[order].astype(np.float64)
    metadata = {
        "benign_pool_samples": int(chosen_rows.shape[0]),
        "benign_pool_selection": "distribution_based_distance",
        "malware_center_score": float(malware_center_score),
        "all_benign_mean_score": float(np.mean(benign_scores_all)),
        "selected_benign_mean_score": float(np.mean(chosen_scores)),
        "selected_benign_min_score": float(np.min(chosen_scores)),
        "selected_benign_max_score": float(np.max(chosen_scores)),
        "selected_mean_abs_distance_to_malware_center": float(np.mean(distances[order])),
    }
    return chosen_rows, chosen_x, chosen_scores, metadata


def _rarity_penalty(candidate: pd.Series) -> float:
    benign_fraction = float(candidate.get("benign_exact_fraction", 0.0))
    return float(1.0 - min(max(benign_fraction, 0.0), 1.0))


def _distribution_aware_rank_score(
    attack_gain: float,
    benign_instability_penalty: float,
    rarity_penalty: float,
    infeasibility_penalty: float,
    config: ScoreConfig,
) -> float:
    return float(
        attack_gain
        - config.benign_instability_lambda * benign_instability_penalty
        - config.stealth_lambda * rarity_penalty
        - config.infeasibility_lambda * infeasibility_penalty
    )


def score_candidates(
    candidates: pd.DataFrame,
    x_split,
    y_split,
    model: lgb.Booster,
    config: ScoreConfig,
) -> tuple[pd.DataFrame, dict[str, object]]:
    rows, probe_x, original_scores = sample_detected_malware(
        x_split,
        y_split,
        model=model,
        count=config.probe_samples,
        seed=config.seed,
        threshold=config.threshold,
        batch_size=config.batch_size,
    )
    scoring_mode = str(config.scoring_mode)
    benign_rows = np.empty(0, dtype=np.int64)
    benign_pool_x: np.ndarray | None = None
    benign_original_scores: np.ndarray | None = None
    benign_metadata: dict[str, object] = {}
    if scoring_mode == "distribution_aware":
        benign_rows, benign_pool_x, benign_original_scores, benign_metadata = sample_distribution_benign_pool(
            x_split,
            y_split,
            model=model,
            count=config.benign_pool_samples,
            malware_center_score=float(np.mean(original_scores)),
            batch_size=config.batch_size,
        )
    elif scoring_mode != "malware_only":
        raise ValueError("scoring_mode must be malware_only or distribution_aware.")

    scored_records: list[dict[str, object]] = []
    for _, candidate in candidates.iterrows():
        feature_id = int(candidate["feature_id"])
        value = float(candidate["candidate_value"])
        modified = probe_x.copy()
        modified[:, feature_id] = value
        modified_scores = predict_scores(model, modified, batch_size=config.batch_size)
        score_drop = original_scores - modified_scores
        rarity_penalty = _rarity_penalty(candidate)
        benign_instability_penalty = 0.0
        benign_mean_score_change = 0.0
        benign_flip_to_malware_fraction = 0.0
        benign_modified_mean_score = np.nan
        if scoring_mode == "distribution_aware":
            if benign_pool_x is None or benign_original_scores is None:
                raise RuntimeError("Distribution-aware scoring was requested without a benign pool.")
            modified_benign = benign_pool_x.copy()
            modified_benign[:, feature_id] = value
            modified_benign_scores = predict_scores(model, modified_benign, batch_size=config.batch_size)
            benign_score_change = modified_benign_scores - benign_original_scores
            benign_instability_penalty = float(np.mean(np.maximum(0.0, benign_score_change)))
            benign_mean_score_change = float(np.mean(benign_score_change))
            benign_flip_to_malware_fraction = float(
                np.mean((benign_original_scores < config.threshold) & (modified_benign_scores >= config.threshold))
            )
            benign_modified_mean_score = float(np.mean(modified_benign_scores))
            rank_score = _distribution_aware_rank_score(
                attack_gain=float(np.mean(score_drop)),
                benign_instability_penalty=benign_instability_penalty,
                rarity_penalty=rarity_penalty,
                infeasibility_penalty=0.0,
                config=config,
            )
        else:
            rank_score = float(np.mean(score_drop) - config.stealth_lambda * rarity_penalty)
        scored_records.append(
            {
                **candidate.to_dict(),
                "scoring_mode": scoring_mode,
                "probe_samples": int(probe_x.shape[0]),
                "original_mean_score": float(np.mean(original_scores)),
                "modified_mean_score": float(np.mean(modified_scores)),
                "mean_score_drop": float(np.mean(score_drop)),
                "median_score_drop": float(np.median(score_drop)),
                "min_score_drop": float(np.min(score_drop)),
                "max_score_drop": float(np.max(score_drop)),
                "flip_to_benign_count": int(np.sum(modified_scores < config.threshold)),
                "flip_to_benign_fraction": float(np.mean(modified_scores < config.threshold)),
                "benign_pool_samples": int(0 if benign_pool_x is None else benign_pool_x.shape[0]),
                "benign_original_mean_score": float("nan")
                if benign_original_scores is None
                else float(np.mean(benign_original_scores)),
                "benign_modified_mean_score": benign_modified_mean_score,
                "benign_mean_score_change": benign_mean_score_change,
                "benign_instability_penalty": benign_instability_penalty,
                "benign_flip_to_malware_fraction": benign_flip_to_malware_fraction,
                "infeasibility_penalty": 0.0,
                "rarity_penalty": rarity_penalty,
                "rank_score": rank_score,
            }
        )

    frame = pd.DataFrame.from_records(scored_records)
    frame = frame.sort_values(
        ["rank_score", "mean_score_drop", "flip_to_benign_fraction"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    metadata = {
        "probe_row_indices": [int(i) for i in rows],
        "probe_samples": int(probe_x.shape[0]),
        "threshold": float(config.threshold),
        "scoring_mode": scoring_mode,
        "stealth_lambda": float(config.stealth_lambda),
        "benign_instability_lambda": float(config.benign_instability_lambda),
        "infeasibility_lambda": float(config.infeasibility_lambda),
        "original_mean_score": float(np.mean(original_scores)),
        "original_min_score": float(np.min(original_scores)),
        "original_max_score": float(np.max(original_scores)),
    }
    if scoring_mode == "distribution_aware":
        metadata["benign_pool_row_indices"] = [int(i) for i in benign_rows]
        metadata.update(benign_metadata)
    return frame, metadata


@dataclass(frozen=True)
class GreedyConfig:
    probe_samples: int
    seed: int
    threshold: float
    batch_size: int
    max_trigger_size: int
    top_candidates: int
    min_incremental_drop: float
    unique_features: bool = True
    benign_pool_samples: int = 500
    benign_instability_lambda: float = 0.5
    stealth_lambda: float = 0.0
    infeasibility_lambda: float = 0.0


@dataclass(frozen=True)
class AdaptiveDiscreteConfig:
    probe_samples: int
    seed: int
    threshold: float
    batch_size: int
    max_trigger_size: int
    top_candidates: int
    min_incremental_gain: float
    unique_features: bool = True
    require_positive_gain: bool = False
    clip_eps: float = 1e-6
    score_drop_weight: float = 0.0
    flip_bonus: float = 0.0
    stealth_lambda: float = 0.0


def _logit(values: np.ndarray, eps: float) -> np.ndarray:
    clipped = np.clip(np.asarray(values, dtype=np.float64), eps, 1.0 - eps)
    return np.log(clipped / (1.0 - clipped))


def _positive_logit_margin(scores: np.ndarray, threshold: float, eps: float) -> np.ndarray:
    threshold_logit = float(_logit(np.asarray([threshold], dtype=np.float64), eps)[0])
    return np.maximum(0.0, _logit(scores, eps) - threshold_logit)


def _margin_loss(scores: np.ndarray, threshold: float, eps: float) -> float:
    return float(np.mean(_positive_logit_margin(scores, threshold, eps)))


def _candidate_rows(candidates_frame: pd.DataFrame, top_candidates: int) -> pd.DataFrame:
    candidates = candidates_frame.copy()
    if "rank_score" in candidates.columns:
        candidates = candidates.sort_values("rank_score", ascending=False)
    else:
        candidates = candidates.sort_values(["feature_id", "candidate_source", "candidate_value"])
    if top_candidates > 0:
        candidates = candidates.head(top_candidates)
    return candidates.reset_index(drop=True)


def adaptive_discrete_select(
    candidates_frame: pd.DataFrame,
    x_split,
    y_split,
    model: lgb.Booster,
    config: AdaptiveDiscreteConfig,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    candidates = _candidate_rows(candidates_frame, config.top_candidates)
    rows, probe_x, original_scores = sample_detected_malware(
        x_split,
        y_split,
        model=model,
        count=config.probe_samples,
        seed=config.seed,
        threshold=config.threshold,
        batch_size=config.batch_size,
    )

    current_x = probe_x.copy()
    current_scores = original_scores.copy()
    current_loss = _margin_loss(current_scores, config.threshold, config.clip_eps)
    selected: list[dict[str, object]] = []
    used_features: set[int] = set()

    for step in range(config.max_trigger_size):
        best_record: dict[str, object] | None = None
        best_x: np.ndarray | None = None
        best_scores: np.ndarray | None = None
        best_loss = np.inf
        best_adjusted_gain = -np.inf

        for _, candidate in candidates.iterrows():
            feature_id = int(candidate["feature_id"])
            if config.unique_features and feature_id in used_features:
                continue

            value = float(candidate["candidate_value"])
            trial_x = current_x.copy()
            trial_x[:, feature_id] = value
            trial_scores = predict_scores(model, trial_x, batch_size=config.batch_size)
            trial_loss = _margin_loss(trial_scores, config.threshold, config.clip_eps)
            margin_gain = float(current_loss - trial_loss)
            score_drop = float(np.mean(current_scores - trial_scores))
            new_flip_fraction = float(np.mean((current_scores >= config.threshold) & (trial_scores < config.threshold)))
            rarity_penalty = _rarity_penalty(candidate)
            adjusted_gain = float(
                margin_gain
                + config.score_drop_weight * score_drop
                + config.flip_bonus * new_flip_fraction
                - config.stealth_lambda * rarity_penalty
            )

            if adjusted_gain > best_adjusted_gain:
                best_adjusted_gain = adjusted_gain
                best_loss = trial_loss
                best_x = trial_x
                best_scores = trial_scores
                best_record = {
                    "step": int(step + 1),
                    "feature_id": feature_id,
                    "feature_name": str(candidate["feature_name"]),
                    "candidate_source": str(candidate["candidate_source"]),
                    "candidate_value": value,
                    "single_pair_rank_score": float(candidate.get("rank_score", np.nan)),
                    "single_pair_mean_score_drop": float(candidate.get("mean_score_drop", np.nan)),
                    "incremental_margin_gain": margin_gain,
                    "incremental_mean_score_drop": score_drop,
                    "incremental_new_flip_fraction": new_flip_fraction,
                    "incremental_rarity_penalty": rarity_penalty,
                    "incremental_adaptive_score": adjusted_gain,
                    "trigger_margin_loss": trial_loss,
                    "trigger_mean_score": float(np.mean(trial_scores)),
                    "trigger_flip_to_benign_fraction": float(np.mean(trial_scores < config.threshold)),
                }

        if best_record is None or best_x is None or best_scores is None:
            break
        if config.require_positive_gain and best_adjusted_gain <= config.min_incremental_gain:
            break

        current_x = best_x
        current_scores = best_scores
        current_loss = best_loss
        used_features.add(int(best_record["feature_id"]))
        selected.append(best_record)

    original_loss = _margin_loss(original_scores, config.threshold, config.clip_eps)
    metadata = {
        "probe_row_indices": [int(i) for i in rows],
        "probe_samples": int(probe_x.shape[0]),
        "threshold": float(config.threshold),
        "clip_eps": float(config.clip_eps),
        "original_mean_score": float(np.mean(original_scores)),
        "final_mean_score": float(np.mean(current_scores)),
        "total_mean_score_drop": float(np.mean(original_scores - current_scores)),
        "original_margin_loss": float(original_loss),
        "final_margin_loss": float(current_loss),
        "total_margin_gain": float(original_loss - current_loss),
        "final_flip_to_benign_fraction": float(np.mean(current_scores < config.threshold)),
        "max_trigger_size": int(config.max_trigger_size),
        "top_candidates": int(config.top_candidates),
        "min_incremental_gain": float(config.min_incremental_gain),
        "unique_features": bool(config.unique_features),
        "require_positive_gain": bool(config.require_positive_gain),
        "score_drop_weight": float(config.score_drop_weight),
        "flip_bonus": float(config.flip_bonus),
        "stealth_lambda": float(config.stealth_lambda),
    }
    return selected, metadata


@dataclass(frozen=True)
class QueryScoreVariantConfig:
    probe_samples: int
    seed: int
    threshold: float
    batch_size: int
    max_trigger_size: int
    top_candidates: int
    min_incremental_gain: float
    unique_features: bool = True
    require_positive_gain: bool = False
    objective: str = "mean"
    drop_quantile: float = 0.25
    lcb_z: float = 1.0
    strata: int = 3
    flip_bonus: float = 0.0
    stealth_lambda: float = 0.0
    beam_width: int = 5


@dataclass(frozen=True)
class QueryScorePruneConfig:
    probe_samples: int
    seed: int
    threshold: float
    batch_size: int
    objective: str = "mean"
    drop_quantile: float = 0.25
    lcb_z: float = 1.0
    strata: int = 3
    flip_bonus: float = 0.0
    max_objective_loss: float = 0.0
    min_trigger_size: int = 1


def _queryscore_drop_metrics(
    score_drop: np.ndarray,
    before_scores: np.ndarray,
    after_scores: np.ndarray,
    stratify_scores: np.ndarray,
    threshold: float,
    objective: str,
    drop_quantile: float,
    lcb_z: float,
    strata: int,
    flip_bonus: float,
) -> dict[str, object]:
    drops = np.asarray(score_drop, dtype=np.float64)
    mean_drop = float(np.mean(drops))
    std_drop = float(np.std(drops))
    sem_drop = float(std_drop / np.sqrt(max(drops.shape[0], 1)))
    quantile_drop = float(np.quantile(drops, float(drop_quantile)))
    new_flip_fraction = float(np.mean((before_scores >= threshold) & (after_scores < threshold)))
    flip_fraction = float(np.mean(after_scores < threshold))

    objective_name = str(objective)
    if objective_name == "mean":
        objective_score = mean_drop
    elif objective_name == "robust_lcb":
        objective_score = mean_drop - float(lcb_z) * sem_drop
    elif objective_name == "quantile":
        objective_score = quantile_drop
    elif objective_name == "stratified":
        order = np.argsort(np.asarray(stratify_scores, dtype=np.float64))
        bins = [part for part in np.array_split(order, max(int(strata), 1)) if part.size > 0]
        bin_means = np.asarray([float(np.mean(drops[part])) for part in bins], dtype=np.float64)
        objective_score = float(np.mean(bin_means) - np.std(bin_means)) if bin_means.size else mean_drop
    else:
        raise ValueError("objective must be mean, robust_lcb, quantile, or stratified.")

    objective_score = float(objective_score + float(flip_bonus) * new_flip_fraction)
    metrics: dict[str, object] = {
        "objective": objective_name,
        "objective_score": objective_score,
        "mean_score_drop": mean_drop,
        "median_score_drop": float(np.median(drops)),
        "std_score_drop": std_drop,
        "sem_score_drop": sem_drop,
        "quantile_score_drop": quantile_drop,
        "new_flip_to_benign_fraction": new_flip_fraction,
        "flip_to_benign_fraction": flip_fraction,
    }
    if objective_name == "stratified":
        metrics.update(
            {
                "strata": int(max(int(strata), 1)),
                "stratified_bin_mean_min": float(np.min(bin_means)) if bin_means.size else float("nan"),
                "stratified_bin_mean_max": float(np.max(bin_means)) if bin_means.size else float("nan"),
                "stratified_bin_mean_std": float(np.std(bin_means)) if bin_means.size else float("nan"),
            }
        )
    return metrics


def _triggered_scores_from_records(
    probe_x: np.ndarray,
    model: lgb.Booster,
    trigger_records: list[dict[str, object]],
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    modified = probe_x.copy()
    for pair in trigger_records:
        modified[:, int(pair["feature_id"])] = float(pair["candidate_value"])
    scores = predict_scores(model, modified, batch_size=batch_size)
    return modified, scores


def queryscore_greedy_variant_select(
    candidates_frame: pd.DataFrame,
    x_split,
    y_split,
    model: lgb.Booster,
    config: QueryScoreVariantConfig,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    candidates = _candidate_rows(candidates_frame, config.top_candidates)
    rows, probe_x, original_scores = sample_detected_malware(
        x_split,
        y_split,
        model=model,
        count=config.probe_samples,
        seed=config.seed,
        threshold=config.threshold,
        batch_size=config.batch_size,
    )

    current_x = probe_x.copy()
    current_scores = original_scores.copy()
    selected: list[dict[str, object]] = []
    used_features: set[int] = set()

    for step in range(config.max_trigger_size):
        best_record: dict[str, object] | None = None
        best_x: np.ndarray | None = None
        best_scores: np.ndarray | None = None
        best_score = -np.inf

        for _, candidate in candidates.iterrows():
            feature_id = int(candidate["feature_id"])
            if config.unique_features and feature_id in used_features:
                continue
            trial_x = current_x.copy()
            trial_x[:, feature_id] = float(candidate["candidate_value"])
            trial_scores = predict_scores(model, trial_x, batch_size=config.batch_size)
            metrics = _queryscore_drop_metrics(
                score_drop=current_scores - trial_scores,
                before_scores=current_scores,
                after_scores=trial_scores,
                stratify_scores=original_scores,
                threshold=config.threshold,
                objective=config.objective,
                drop_quantile=config.drop_quantile,
                lcb_z=config.lcb_z,
                strata=config.strata,
                flip_bonus=config.flip_bonus,
            )
            rarity_penalty = _rarity_penalty(candidate)
            adjusted_score = float(metrics["objective_score"]) - config.stealth_lambda * rarity_penalty
            if adjusted_score > best_score:
                best_score = adjusted_score
                best_x = trial_x
                best_scores = trial_scores
                best_record = {
                    "step": int(step + 1),
                    "feature_id": feature_id,
                    "feature_name": str(candidate["feature_name"]),
                    "candidate_source": str(candidate["candidate_source"]),
                    "candidate_value": float(candidate["candidate_value"]),
                    "single_pair_rank_score": float(candidate.get("rank_score", np.nan)),
                    "single_pair_mean_score_drop": float(candidate.get("mean_score_drop", np.nan)),
                    "incremental_objective_score": float(metrics["objective_score"]),
                    "incremental_adjusted_score": adjusted_score,
                    "incremental_rarity_penalty": rarity_penalty,
                    "trigger_mean_score": float(np.mean(trial_scores)),
                    "trigger_flip_to_benign_fraction": float(np.mean(trial_scores < config.threshold)),
                    **{f"incremental_{k}": v for k, v in metrics.items() if k != "objective"},
                }

        if best_record is None or best_x is None or best_scores is None:
            break
        if config.require_positive_gain and best_score <= config.min_incremental_gain:
            break
        current_x = best_x
        current_scores = best_scores
        used_features.add(int(best_record["feature_id"]))
        selected.append(best_record)

    final_metrics = _queryscore_drop_metrics(
        score_drop=original_scores - current_scores,
        before_scores=original_scores,
        after_scores=current_scores,
        stratify_scores=original_scores,
        threshold=config.threshold,
        objective=config.objective,
        drop_quantile=config.drop_quantile,
        lcb_z=config.lcb_z,
        strata=config.strata,
        flip_bonus=config.flip_bonus,
    )
    metadata = {
        "probe_row_indices": [int(i) for i in rows],
        "probe_samples": int(probe_x.shape[0]),
        "threshold": float(config.threshold),
        "objective": str(config.objective),
        "drop_quantile": float(config.drop_quantile),
        "lcb_z": float(config.lcb_z),
        "strata": int(config.strata),
        "flip_bonus": float(config.flip_bonus),
        "stealth_lambda": float(config.stealth_lambda),
        "search_method": "greedy",
        "original_mean_score": float(np.mean(original_scores)),
        "final_mean_score": float(np.mean(current_scores)),
        "total_mean_score_drop": float(np.mean(original_scores - current_scores)),
        "final_flip_to_benign_fraction": float(np.mean(current_scores < config.threshold)),
        "max_trigger_size": int(config.max_trigger_size),
        "top_candidates": int(config.top_candidates),
        "min_incremental_gain": float(config.min_incremental_gain),
        "unique_features": bool(config.unique_features),
        "require_positive_gain": bool(config.require_positive_gain),
        **{f"final_{k}": v for k, v in final_metrics.items() if k != "objective"},
    }
    return selected, metadata


def queryscore_beam_variant_select(
    candidates_frame: pd.DataFrame,
    x_split,
    y_split,
    model: lgb.Booster,
    config: QueryScoreVariantConfig,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    candidates = _candidate_rows(candidates_frame, config.top_candidates)
    rows, probe_x, original_scores = sample_detected_malware(
        x_split,
        y_split,
        model=model,
        count=config.probe_samples,
        seed=config.seed,
        threshold=config.threshold,
        batch_size=config.batch_size,
    )
    beam: list[dict[str, object]] = [
        {
            "selected": [],
            "used_features": set(),
            "x": probe_x.copy(),
            "scores": original_scores.copy(),
            "pattern_objective_score": 0.0,
            "pattern_adjusted_score": 0.0,
            "rarity_sum": 0.0,
        }
    ]

    for step in range(config.max_trigger_size):
        expansions: list[dict[str, object]] = []
        for branch in beam:
            used_features = set(branch["used_features"])
            current_x = branch["x"]
            current_scores = branch["scores"]
            for _, candidate in candidates.iterrows():
                feature_id = int(candidate["feature_id"])
                if config.unique_features and feature_id in used_features:
                    continue
                trial_x = current_x.copy()
                trial_x[:, feature_id] = float(candidate["candidate_value"])
                trial_scores = predict_scores(model, trial_x, batch_size=config.batch_size)
                incremental_metrics = _queryscore_drop_metrics(
                    score_drop=current_scores - trial_scores,
                    before_scores=current_scores,
                    after_scores=trial_scores,
                    stratify_scores=original_scores,
                    threshold=config.threshold,
                    objective=config.objective,
                    drop_quantile=config.drop_quantile,
                    lcb_z=config.lcb_z,
                    strata=config.strata,
                    flip_bonus=config.flip_bonus,
                )
                if (
                    config.require_positive_gain
                    and float(incremental_metrics["objective_score"]) <= config.min_incremental_gain
                ):
                    continue
                pattern_metrics = _queryscore_drop_metrics(
                    score_drop=original_scores - trial_scores,
                    before_scores=original_scores,
                    after_scores=trial_scores,
                    stratify_scores=original_scores,
                    threshold=config.threshold,
                    objective=config.objective,
                    drop_quantile=config.drop_quantile,
                    lcb_z=config.lcb_z,
                    strata=config.strata,
                    flip_bonus=config.flip_bonus,
                )
                rarity_penalty = _rarity_penalty(candidate)
                rarity_sum = float(branch["rarity_sum"]) + rarity_penalty
                pattern_adjusted_score = float(pattern_metrics["objective_score"]) - config.stealth_lambda * rarity_sum
                record = {
                    "step": int(step + 1),
                    "feature_id": feature_id,
                    "feature_name": str(candidate["feature_name"]),
                    "candidate_source": str(candidate["candidate_source"]),
                    "candidate_value": float(candidate["candidate_value"]),
                    "single_pair_rank_score": float(candidate.get("rank_score", np.nan)),
                    "single_pair_mean_score_drop": float(candidate.get("mean_score_drop", np.nan)),
                    "incremental_objective_score": float(incremental_metrics["objective_score"]),
                    "pattern_objective_score": float(pattern_metrics["objective_score"]),
                    "pattern_adjusted_score": pattern_adjusted_score,
                    "trigger_mean_score": float(np.mean(trial_scores)),
                    "trigger_flip_to_benign_fraction": float(np.mean(trial_scores < config.threshold)),
                    **{
                        f"incremental_{k}": v
                        for k, v in incremental_metrics.items()
                        if k != "objective"
                    },
                }
                expansions.append(
                    {
                        "selected": list(branch["selected"]) + [record],
                        "used_features": used_features | {feature_id},
                        "x": trial_x,
                        "scores": trial_scores,
                        "pattern_objective_score": float(pattern_metrics["objective_score"]),
                        "pattern_adjusted_score": pattern_adjusted_score,
                        "rarity_sum": rarity_sum,
                    }
                )
        if not expansions:
            break
        expansions.sort(
            key=lambda item: (
                float(item["pattern_adjusted_score"]),
                float(np.mean(original_scores - item["scores"])),
                float(np.mean(item["scores"] < config.threshold)),
            ),
            reverse=True,
        )
        beam = expansions[: max(int(config.beam_width), 1)]

    best = max(
        beam,
        key=lambda item: (
            float(item["pattern_adjusted_score"]),
            float(np.mean(original_scores - item["scores"])),
            float(np.mean(item["scores"] < config.threshold)),
        ),
    )
    final_scores = np.asarray(best["scores"], dtype=np.float64)
    final_metrics = _queryscore_drop_metrics(
        score_drop=original_scores - final_scores,
        before_scores=original_scores,
        after_scores=final_scores,
        stratify_scores=original_scores,
        threshold=config.threshold,
        objective=config.objective,
        drop_quantile=config.drop_quantile,
        lcb_z=config.lcb_z,
        strata=config.strata,
        flip_bonus=config.flip_bonus,
    )
    metadata = {
        "probe_row_indices": [int(i) for i in rows],
        "probe_samples": int(probe_x.shape[0]),
        "threshold": float(config.threshold),
        "objective": str(config.objective),
        "drop_quantile": float(config.drop_quantile),
        "lcb_z": float(config.lcb_z),
        "strata": int(config.strata),
        "flip_bonus": float(config.flip_bonus),
        "stealth_lambda": float(config.stealth_lambda),
        "search_method": "beam",
        "beam_width": int(config.beam_width),
        "original_mean_score": float(np.mean(original_scores)),
        "final_mean_score": float(np.mean(final_scores)),
        "total_mean_score_drop": float(np.mean(original_scores - final_scores)),
        "final_flip_to_benign_fraction": float(np.mean(final_scores < config.threshold)),
        "max_trigger_size": int(config.max_trigger_size),
        "top_candidates": int(config.top_candidates),
        "min_incremental_gain": float(config.min_incremental_gain),
        "unique_features": bool(config.unique_features),
        "require_positive_gain": bool(config.require_positive_gain),
        **{f"final_{k}": v for k, v in final_metrics.items() if k != "objective"},
    }
    return list(best["selected"]), metadata


def queryscore_prune_trigger(
    trigger_records: list[dict[str, object]],
    x_split,
    y_split,
    model: lgb.Booster,
    config: QueryScorePruneConfig,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    rows, probe_x, original_scores = sample_detected_malware(
        x_split,
        y_split,
        model=model,
        count=config.probe_samples,
        seed=config.seed,
        threshold=config.threshold,
        batch_size=config.batch_size,
    )
    kept = [dict(item) for item in trigger_records]
    _, current_scores = _triggered_scores_from_records(probe_x, model, kept, config.batch_size)
    current_metrics = _queryscore_drop_metrics(
        score_drop=original_scores - current_scores,
        before_scores=original_scores,
        after_scores=current_scores,
        stratify_scores=original_scores,
        threshold=config.threshold,
        objective=config.objective,
        drop_quantile=config.drop_quantile,
        lcb_z=config.lcb_z,
        strata=config.strata,
        flip_bonus=config.flip_bonus,
    )
    current_objective = float(current_metrics["objective_score"])
    removals: list[dict[str, object]] = []

    while len(kept) > config.min_trigger_size:
        best_removal: dict[str, object] | None = None
        best_remaining: list[dict[str, object]] | None = None
        best_scores: np.ndarray | None = None
        best_metrics: dict[str, object] | None = None
        best_objective = -np.inf

        for remove_index, removed in enumerate(kept):
            trial = [item for idx, item in enumerate(kept) if idx != remove_index]
            _, trial_scores = _triggered_scores_from_records(probe_x, model, trial, config.batch_size)
            trial_metrics = _queryscore_drop_metrics(
                score_drop=original_scores - trial_scores,
                before_scores=original_scores,
                after_scores=trial_scores,
                stratify_scores=original_scores,
                threshold=config.threshold,
                objective=config.objective,
                drop_quantile=config.drop_quantile,
                lcb_z=config.lcb_z,
                strata=config.strata,
                flip_bonus=config.flip_bonus,
            )
            trial_objective = float(trial_metrics["objective_score"])
            if trial_objective > best_objective:
                best_objective = trial_objective
                best_remaining = trial
                best_scores = trial_scores
                best_metrics = trial_metrics
                best_removal = {
                    "removed_feature_id": int(removed["feature_id"]),
                    "removed_feature_name": str(removed["feature_name"]),
                    "removed_candidate_value": float(removed["candidate_value"]),
                    "objective_before": current_objective,
                    "objective_after": trial_objective,
                    "objective_loss": float(current_objective - trial_objective),
                }

        if (
            best_removal is None
            or best_remaining is None
            or best_scores is None
            or best_metrics is None
            or float(best_removal["objective_loss"]) > config.max_objective_loss
        ):
            break
        removals.append(best_removal)
        kept = best_remaining
        current_scores = best_scores
        current_metrics = best_metrics
        current_objective = best_objective

    selected: list[dict[str, object]] = []
    for step, item in enumerate(kept, start=1):
        selected.append({**item, "step": int(step)})

    metadata = {
        "probe_row_indices": [int(i) for i in rows],
        "probe_samples": int(probe_x.shape[0]),
        "threshold": float(config.threshold),
        "objective": str(config.objective),
        "drop_quantile": float(config.drop_quantile),
        "lcb_z": float(config.lcb_z),
        "strata": int(config.strata),
        "flip_bonus": float(config.flip_bonus),
        "search_method": "backward_prune",
        "max_objective_loss": float(config.max_objective_loss),
        "min_trigger_size": int(config.min_trigger_size),
        "original_trigger_size": int(len(trigger_records)),
        "final_trigger_size": int(len(selected)),
        "removed_count": int(len(removals)),
        "removals": removals,
        "original_mean_score": float(np.mean(original_scores)),
        "final_mean_score": float(np.mean(current_scores)),
        "total_mean_score_drop": float(np.mean(original_scores - current_scores)),
        "final_flip_to_benign_fraction": float(np.mean(current_scores < config.threshold)),
        **{f"final_{k}": v for k, v in current_metrics.items() if k != "objective"},
    }
    return selected, metadata


def greedy_select(
    scored_candidates: pd.DataFrame,
    x_split,
    y_split,
    model: lgb.Booster,
    config: GreedyConfig,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    candidates = scored_candidates.sort_values("rank_score", ascending=False).head(config.top_candidates)
    rows, probe_x, original_scores = sample_detected_malware(
        x_split,
        y_split,
        model=model,
        count=config.probe_samples,
        seed=config.seed,
        threshold=config.threshold,
        batch_size=config.batch_size,
    )

    current_x = probe_x.copy()
    current_scores = original_scores.copy()
    selected: list[dict[str, object]] = []
    used_features: set[int] = set()

    for step in range(config.max_trigger_size):
        best_record: dict[str, object] | None = None
        best_scores: np.ndarray | None = None
        best_x: np.ndarray | None = None
        best_incremental_drop = -np.inf

        for _, candidate in candidates.iterrows():
            feature_id = int(candidate["feature_id"])
            if config.unique_features and feature_id in used_features:
                continue
            trial_x = current_x.copy()
            trial_x[:, feature_id] = float(candidate["candidate_value"])
            trial_scores = predict_scores(model, trial_x, batch_size=config.batch_size)
            incremental_drop = float(np.mean(current_scores - trial_scores))
            if incremental_drop > best_incremental_drop:
                best_incremental_drop = incremental_drop
                best_scores = trial_scores
                best_x = trial_x
                best_record = {
                    "step": int(step + 1),
                    "feature_id": feature_id,
                    "feature_name": str(candidate["feature_name"]),
                    "candidate_source": str(candidate["candidate_source"]),
                    "candidate_value": float(candidate["candidate_value"]),
                    "single_pair_rank_score": float(candidate["rank_score"]),
                    "single_pair_mean_score_drop": float(candidate["mean_score_drop"]),
                    "incremental_mean_score_drop": incremental_drop,
                }

        if best_record is None or best_scores is None or best_x is None:
            break
        if best_incremental_drop < config.min_incremental_drop:
            break

        current_x = best_x
        current_scores = best_scores
        used_features.add(int(best_record["feature_id"]))
        best_record["trigger_mean_score"] = float(np.mean(current_scores))
        best_record["trigger_flip_to_benign_fraction"] = float(np.mean(current_scores < config.threshold))
        selected.append(best_record)

    metadata = {
        "probe_row_indices": [int(i) for i in rows],
        "probe_samples": int(probe_x.shape[0]),
        "threshold": float(config.threshold),
        "original_mean_score": float(np.mean(original_scores)),
        "final_mean_score": float(np.mean(current_scores)),
        "total_mean_score_drop": float(np.mean(original_scores - current_scores)),
        "final_flip_to_benign_fraction": float(np.mean(current_scores < config.threshold)),
        "max_trigger_size": int(config.max_trigger_size),
        "top_candidates": int(config.top_candidates),
        "min_incremental_drop": float(config.min_incremental_drop),
        "unique_features": bool(config.unique_features),
    }
    return selected, metadata


def distribution_aware_greedy_select(
    candidates_frame: pd.DataFrame,
    x_split,
    y_split,
    model: lgb.Booster,
    config: GreedyConfig,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    if "rank_score" in candidates_frame.columns:
        candidates = candidates_frame.sort_values("rank_score", ascending=False).head(config.top_candidates)
    else:
        candidates = candidates_frame.head(config.top_candidates)
    rows, probe_x, original_scores = sample_detected_malware(
        x_split,
        y_split,
        model=model,
        count=config.probe_samples,
        seed=config.seed,
        threshold=config.threshold,
        batch_size=config.batch_size,
    )
    benign_rows, benign_pool_x, benign_original_scores, benign_metadata = sample_distribution_benign_pool(
        x_split,
        y_split,
        model=model,
        count=config.benign_pool_samples,
        malware_center_score=float(np.mean(original_scores)),
        batch_size=config.batch_size,
    )

    current_malware_x = probe_x.copy()
    current_malware_scores = original_scores.copy()
    current_benign_x = benign_pool_x.copy()
    current_benign_scores = benign_original_scores.copy()
    selected: list[dict[str, object]] = []
    used_features: set[int] = set()

    score_config = ScoreConfig(
        probe_samples=config.probe_samples,
        seed=config.seed,
        threshold=config.threshold,
        batch_size=config.batch_size,
        stealth_lambda=config.stealth_lambda,
        scoring_mode="distribution_aware",
        benign_pool_samples=config.benign_pool_samples,
        benign_instability_lambda=config.benign_instability_lambda,
        infeasibility_lambda=config.infeasibility_lambda,
    )

    for step in range(config.max_trigger_size):
        best_record: dict[str, object] | None = None
        best_malware_x: np.ndarray | None = None
        best_malware_scores: np.ndarray | None = None
        best_benign_x: np.ndarray | None = None
        best_benign_scores: np.ndarray | None = None
        best_score = -np.inf

        for _, candidate in candidates.iterrows():
            feature_id = int(candidate["feature_id"])
            if config.unique_features and feature_id in used_features:
                continue
            value = float(candidate["candidate_value"])
            trial_malware_x = current_malware_x.copy()
            trial_malware_x[:, feature_id] = value
            trial_malware_scores = predict_scores(model, trial_malware_x, batch_size=config.batch_size)
            attack_gain = float(np.mean(current_malware_scores - trial_malware_scores))

            trial_benign_x = current_benign_x.copy()
            trial_benign_x[:, feature_id] = value
            trial_benign_scores = predict_scores(model, trial_benign_x, batch_size=config.batch_size)
            benign_score_change = trial_benign_scores - current_benign_scores
            benign_instability_penalty = float(np.mean(np.maximum(0.0, benign_score_change)))
            rarity_penalty = _rarity_penalty(candidate)
            infeasibility_penalty = float(candidate.get("infeasibility_penalty", 0.0))
            adjusted_score = _distribution_aware_rank_score(
                attack_gain=attack_gain,
                benign_instability_penalty=benign_instability_penalty,
                rarity_penalty=rarity_penalty,
                infeasibility_penalty=infeasibility_penalty,
                config=score_config,
            )
            if adjusted_score > best_score:
                best_score = adjusted_score
                best_malware_x = trial_malware_x
                best_malware_scores = trial_malware_scores
                best_benign_x = trial_benign_x
                best_benign_scores = trial_benign_scores
                best_record = {
                    "step": int(step + 1),
                    "feature_id": feature_id,
                    "feature_name": str(candidate["feature_name"]),
                    "candidate_source": str(candidate["candidate_source"]),
                    "candidate_value": value,
                    "single_pair_rank_score": float(candidate.get("rank_score", np.nan)),
                    "single_pair_mean_score_drop": float(candidate.get("mean_score_drop", np.nan)),
                    "incremental_mean_score_drop": attack_gain,
                    "incremental_benign_instability_penalty": benign_instability_penalty,
                    "incremental_rarity_penalty": rarity_penalty,
                    "incremental_infeasibility_penalty": infeasibility_penalty,
                    "incremental_distribution_aware_score": adjusted_score,
                    "incremental_benign_mean_score_change": float(np.mean(benign_score_change)),
                    "incremental_benign_flip_to_malware_fraction": float(
                        np.mean((current_benign_scores < config.threshold) & (trial_benign_scores >= config.threshold))
                    ),
                }

        if (
            best_record is None
            or best_malware_x is None
            or best_malware_scores is None
            or best_benign_x is None
            or best_benign_scores is None
        ):
            break
        if best_score < config.min_incremental_drop:
            break

        current_malware_x = best_malware_x
        current_malware_scores = best_malware_scores
        current_benign_x = best_benign_x
        current_benign_scores = best_benign_scores
        used_features.add(int(best_record["feature_id"]))
        best_record["trigger_mean_score"] = float(np.mean(current_malware_scores))
        best_record["trigger_flip_to_benign_fraction"] = float(np.mean(current_malware_scores < config.threshold))
        best_record["benign_pool_mean_score"] = float(np.mean(current_benign_scores))
        best_record["benign_pool_predicted_malware_fraction"] = float(np.mean(current_benign_scores >= config.threshold))
        selected.append(best_record)

    metadata = {
        "probe_row_indices": [int(i) for i in rows],
        "benign_pool_row_indices": [int(i) for i in benign_rows],
        "probe_samples": int(probe_x.shape[0]),
        "threshold": float(config.threshold),
        "scoring_mode": "distribution_aware_greedy",
        "original_mean_score": float(np.mean(original_scores)),
        "final_mean_score": float(np.mean(current_malware_scores)),
        "total_mean_score_drop": float(np.mean(original_scores - current_malware_scores)),
        "final_flip_to_benign_fraction": float(np.mean(current_malware_scores < config.threshold)),
        "original_benign_pool_mean_score": float(np.mean(benign_original_scores)),
        "final_benign_pool_mean_score": float(np.mean(current_benign_scores)),
        "final_benign_pool_predicted_malware_fraction": float(np.mean(current_benign_scores >= config.threshold)),
        "max_trigger_size": int(config.max_trigger_size),
        "top_candidates": int(config.top_candidates),
        "min_incremental_drop": float(config.min_incremental_drop),
        "unique_features": bool(config.unique_features),
        "benign_instability_lambda": float(config.benign_instability_lambda),
        "stealth_lambda": float(config.stealth_lambda),
        "infeasibility_lambda": float(config.infeasibility_lambda),
    }
    metadata.update(benign_metadata)
    return selected, metadata


def save_frame(frame: pd.DataFrame, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
