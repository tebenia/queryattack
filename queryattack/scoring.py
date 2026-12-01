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


def score_candidates(
    candidates: pd.DataFrame,
    x_split,
    y_split,
    model: lgb.Booster,
    config: ScoreConfig,
) -> tuple[pd.DataFrame, dict[str, object]]:
    rows, probe_x, original_scores = sample_detected_malware(
        x_split, y_split, model=model, count=config.probe_samples,
        seed=config.seed, threshold=config.threshold, batch_size=config.batch_size,
    )
    scored_records: list[dict[str, object]] = []
    for _, candidate in candidates.iterrows():
        modified = probe_x.copy()
        modified[:, int(candidate["feature_id"])] = float(candidate["candidate_value"])
        modified_scores = predict_scores(model, modified, batch_size=config.batch_size)
        score_drop = original_scores - modified_scores
        scored_records.append({
            **candidate.to_dict(),
            "scoring_mode": "malware_only",
            "probe_samples": int(probe_x.shape[0]),
            "original_mean_score": float(np.mean(original_scores)),
            "modified_mean_score": float(np.mean(modified_scores)),
            "mean_score_drop": float(np.mean(score_drop)),
            "median_score_drop": float(np.median(score_drop)),
            "min_score_drop": float(np.min(score_drop)),
            "max_score_drop": float(np.max(score_drop)),
            "flip_to_benign_count": int(np.sum(modified_scores < config.threshold)),
            "flip_to_benign_fraction": float(np.mean(modified_scores < config.threshold)),
            "rank_score": float(np.mean(score_drop)),
        })
    frame = pd.DataFrame.from_records(scored_records)
    frame = frame.sort_values(
        ["rank_score", "mean_score_drop", "flip_to_benign_fraction"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    metadata = {
        "probe_row_indices": [int(i) for i in rows],
        "probe_samples": int(probe_x.shape[0]),
        "threshold": float(config.threshold),
        "scoring_mode": "malware_only",
        "original_mean_score": float(np.mean(original_scores)),
        "original_min_score": float(np.min(original_scores)),
        "original_max_score": float(np.max(original_scores)),
    }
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


def _candidate_rows(candidates_frame: pd.DataFrame, top_candidates: int) -> pd.DataFrame:
    candidates = candidates_frame.copy()
    if "rank_score" in candidates.columns:
        candidates = candidates.sort_values("rank_score", ascending=False)
    else:
        candidates = candidates.sort_values(["feature_id", "candidate_source", "candidate_value"])
    if top_candidates > 0:
        candidates = candidates.head(top_candidates)
    return candidates.reset_index(drop=True)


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


def _queryscore_drop_metrics(
    score_drop: np.ndarray,
    before_scores: np.ndarray,
    after_scores: np.ndarray,
    threshold: float,
    objective: str,
    drop_quantile: float,
) -> dict[str, object]:
    drops = np.asarray(score_drop, dtype=np.float64)
    mean_drop = float(np.mean(drops))
    std_drop = float(np.std(drops))
    quantile_drop = float(np.quantile(drops, float(drop_quantile)))
    if objective == "mean":
        objective_score = mean_drop
    elif objective == "quantile":
        objective_score = quantile_drop
    else:
        raise ValueError("objective must be mean or quantile.")
    return {
        "objective": objective,
        "objective_score": objective_score,
        "mean_score_drop": mean_drop,
        "median_score_drop": float(np.median(drops)),
        "std_score_drop": std_drop,
        "sem_score_drop": float(std_drop / np.sqrt(max(drops.shape[0], 1))),
        "quantile_score_drop": quantile_drop,
        "new_flip_to_benign_fraction": float(np.mean((before_scores >= threshold) & (after_scores < threshold))),
        "flip_to_benign_fraction": float(np.mean(after_scores < threshold)),
    }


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
                threshold=config.threshold,
                objective=config.objective,
                drop_quantile=config.drop_quantile,
            )
            adjusted_score = float(metrics["objective_score"])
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
        threshold=config.threshold,
        objective=config.objective,
        drop_quantile=config.drop_quantile,
    )
    metadata = {
        "probe_row_indices": [int(i) for i in rows],
        "probe_samples": int(probe_x.shape[0]),
        "threshold": float(config.threshold),
        "objective": str(config.objective),
        "drop_quantile": float(config.drop_quantile),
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


def save_frame(frame: pd.DataFrame, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
