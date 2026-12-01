"""Candidate feature-value construction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .ember2024 import FeatureInfo, sample_indices_for_label


@dataclass(frozen=True)
class CandidateConfig:
    quantiles: tuple[float, ...]
    benign_samples: int
    seed: int
    include_mode: bool = True


def _quantile_method_kwargs() -> dict[str, str]:
    version = tuple(int(part) for part in np.__version__.split(".")[:2])
    if version >= (1, 22):
        return {"method": "nearest"}
    return {"interpolation": "nearest"}


def build_candidates(
    x_train,
    y_train,
    features: list[FeatureInfo],
    config: CandidateConfig,
) -> pd.DataFrame:
    benign_rows = sample_indices_for_label(y_train, label=0, count=config.benign_samples, seed=config.seed)
    feature_ids = np.array([feature.feature_id for feature in features], dtype=np.int64)
    benign_values = np.asarray(x_train[np.ix_(benign_rows, feature_ids)], dtype=np.float32)

    records: list[dict[str, object]] = []
    for column, feature in enumerate(features):
        values = benign_values[:, column]
        seen: set[tuple[str, float]] = set()

        for q in config.quantiles:
            value = float(np.quantile(values, q, **_quantile_method_kwargs()))
            key = (f"quantile_{int(round(q * 100)):02d}", value)
            if key in seen:
                continue
            seen.add(key)
            count = int(np.sum(values == value))
            records.append(
                {
                    "feature_id": feature.feature_id,
                    "feature_name": feature.feature_name,
                    "candidate_source": key[0],
                    "candidate_value": value,
                    "benign_sample_count": int(values.shape[0]),
                    "benign_exact_count": count,
                    "benign_exact_fraction": float(count / max(values.shape[0], 1)),
                }
            )

        if config.include_mode:
            unique_values, counts = np.unique(values, return_counts=True)
            if unique_values.size:
                mode_pos = int(np.argmax(counts))
                value = float(unique_values[mode_pos])
                source = "mode"
                duplicate = any(
                    record["feature_id"] == feature.feature_id
                    and float(record["candidate_value"]) == value
                    and str(record["candidate_source"]) == source
                    for record in records
                )
                if not duplicate:
                    records.append(
                        {
                            "feature_id": feature.feature_id,
                            "feature_name": feature.feature_name,
                            "candidate_source": source,
                            "candidate_value": value,
                            "benign_sample_count": int(values.shape[0]),
                            "benign_exact_count": int(counts[mode_pos]),
                            "benign_exact_fraction": float(counts[mode_pos] / max(values.shape[0], 1)),
                        }
                    )

    frame = pd.DataFrame.from_records(records)
    if not frame.empty:
        frame = (
            frame.groupby(["feature_id", "feature_name", "candidate_value"], as_index=False)
            .agg(
                candidate_source=("candidate_source", lambda values: "+".join(sorted(set(map(str, values))))),
                benign_sample_count=("benign_sample_count", "first"),
                benign_exact_count=("benign_exact_count", "max"),
                benign_exact_fraction=("benign_exact_fraction", "max"),
            )
            .reset_index(drop=True)
        )
    return frame.sort_values(["feature_id", "candidate_source", "candidate_value"]).reset_index(drop=True)
