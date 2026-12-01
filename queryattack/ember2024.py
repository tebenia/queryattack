"""EMBER2024 data, feature, and model helpers."""

from __future__ import annotations

import importlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import lightgbm as lgb
import numpy as np


DEFAULT_FEATURE_DIM = 2568
EMBER2018_BASE_FEATURE_DIM = 2351
EMBER2018_FEATURE_DIM_V2 = 2381

DATA_DIRECTORY_NAMES = [
    "EXPORT_TABLE",
    "IMPORT_TABLE",
    "RESOURCE_TABLE",
    "EXCEPTION_TABLE",
    "CERTIFICATE_TABLE",
    "BASE_RELOCATION_TABLE",
    "DEBUG",
    "ARCHITECTURE",
    "GLOBAL_PTR",
    "TLS_TABLE",
    "LOAD_CONFIG_TABLE",
    "BOUND_IMPORT",
    "IAT",
    "DELAY_IMPORT_DESCRIPTOR",
    "CLR_RUNTIME_HEADER",
]


@dataclass(frozen=True)
class FeatureInfo:
    feature_id: int
    feature_name: str


@dataclass(frozen=True)
class EmberPaths:
    project_root: Path
    defense_repo: Path
    ember2024_root: Path
    ember2018_data_dir: Path
    dataset: str
    platform: str
    model_path: Path
    feature_version: int

    @property
    def data_dir(self) -> Path:
        if self.dataset == "ember2018":
            return self.ember2018_data_dir
        return self.ember2024_root / "data" / self.platform

    @property
    def dataset_id(self) -> str:
        if self.dataset == "ember2018":
            return "ember"
        return f"ember2024_{self.platform.lower()}"

    @property
    def label_dtype(self):
        if self.dataset == "ember2018":
            return np.float32
        return np.int32

    @property
    def feature_space_name(self) -> str:
        if self.dataset == "ember2018":
            return f"EMBER2018 feature vector v{self.feature_version}"
        return f"EMBER2024 {self.platform} feature vector"

    @property
    def train_x_path(self) -> Path:
        return self.data_dir / "X_train.dat"

    @property
    def train_y_path(self) -> Path:
        return self.data_dir / "y_train.dat"

    @property
    def test_x_path(self) -> Path:
        return self.data_dir / "X_test.dat"

    @property
    def test_y_path(self) -> Path:
        return self.data_dir / "y_test.dat"


def resolve_path(value: str | Path, base: Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base / path
    return path.resolve()


def default_paths(
    project_root: Path,
    dataset: str = "ember2024_win64",
    defense_repo: str | Path = "../Defense GMM-Maha",
    ember2024_root: str | Path = "../ember2024/EMBER2024",
    ember2018_data_dir: str | Path = "../malwarebackdoors/ember2018",
    platform: str = "Win64",
    model_path: str | Path | None = None,
    feature_version: int = 2,
) -> EmberPaths:
    defense = resolve_path(defense_repo, project_root)
    ember_root = resolve_path(ember2024_root, project_root)
    ember2018_dir = resolve_path(ember2018_data_dir, project_root)
    normalized_dataset = normalize_dataset(dataset, platform)
    if normalized_dataset == "ember2024_win32":
        platform = "Win32"
    elif normalized_dataset == "ember2024_win64":
        platform = "Win64"
    if model_path is None:
        if normalized_dataset == "ember2018":
            model = ember2018_dir / "ember_model_2018.txt"
        else:
            model = ember_root / "Model" / f"EMBER2024_{platform}.model"
    else:
        model = resolve_path(model_path, project_root)
    return EmberPaths(
        project_root=project_root.resolve(),
        defense_repo=defense,
        ember2024_root=ember_root,
        ember2018_data_dir=ember2018_dir,
        dataset=normalized_dataset,
        platform=platform,
        model_path=model,
        feature_version=int(feature_version),
    )


def normalize_dataset(dataset: str, platform: str = "Win64") -> str:
    value = str(dataset).lower()
    if value in {"ember", "ember2018", "ember_2018"}:
        return "ember2018"
    if value in {"ember2024", "ember2024_win64", "win64"}:
        return "ember2024_win64"
    if value in {"ember2024_win32", "win32"}:
        return "ember2024_win32"
    if value == "auto":
        return f"ember2024_{platform.lower()}"
    raise ValueError("Use dataset ember2018, ember2024_win64, or ember2024_win32.")


def require_existing_path(path: Path, label: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"{label} does not exist: {path}")
    return path


def import_defense_modules(defense_repo: Path):
    require_existing_path(defense_repo, "Defense repo")
    repo_str = str(defense_repo)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)
    feature_utils = importlib.import_module("src.features.ember2024_feature_utils")
    constants = importlib.import_module("src.attack.constants")
    return feature_utils, constants


def build_ember2018_feature_names(feature_version: int = 2) -> list[str]:
    feature_utils = importlib.import_module("src.features.ember_feature_utils")
    feature_names = list(feature_utils.build_feature_names())
    if int(feature_version) == 1:
        return feature_names
    for directory_name in DATA_DIRECTORY_NAMES:
        name = directory_name.lower()
        feature_names.append(f"datadirectory_{name}_size")
        feature_names.append(f"datadirectory_{name}_virtual_address")
    if len(feature_names) != EMBER2018_FEATURE_DIM_V2:
        raise ValueError(f"Expected {EMBER2018_FEATURE_DIM_V2} EMBER2018 v2 features, built {len(feature_names)}")
    return feature_names


def load_feature_group(
    defense_repo: Path,
    group: str,
    dataset_id: str = "ember2024_win64",
    feature_version: int = 2,
) -> list[FeatureInfo]:
    feature_utils, constants = import_defense_modules(defense_repo)
    if dataset_id == "ember":
        ember_feature_utils = importlib.import_module("src.features.ember_feature_utils")
        feature_names = build_ember2018_feature_names(feature_version=feature_version)
        non_hashed = list(ember_feature_utils.get_non_hashed_features())
        if int(feature_version) == 2:
            non_hashed += list(range(EMBER2018_BASE_FEATURE_DIM, len(feature_names)))
    else:
        feature_names = list(feature_utils.build_feature_names())
        non_hashed = [int(i) for i in feature_utils.get_non_hashed_features()]
    name_to_id = {name: idx for idx, name in enumerate(feature_names)}

    if group == "problem_space_conservative":
        names = list(constants.problem_space_conservative_features[dataset_id])
        ids = [name_to_id[name] for name in names if name in name_to_id]
    elif group == "severi_exact_overlap":
        names = list(constants.severi_exact_overlap_features[dataset_id])
        ids = [name_to_id[name] for name in names if name in name_to_id]
    elif group in {"feature_space_feasible", "feasible"}:
        excluded = set(constants.features_to_exclude[dataset_id])
        ids = []
        for feature_id in non_hashed:
            feature_name = feature_names[feature_id]
            if feature_name not in excluded:
                ids.append(int(feature_id))
    elif group == "non_hashed":
        ids = [int(i) for i in non_hashed]
    elif group == "all":
        ids = list(range(len(feature_names)))
    else:
        raise ValueError(
            f"Unknown feature group {group!r}. Use problem_space_conservative, "
            "severi_exact_overlap, feature_space_feasible, non_hashed, or all."
        )

    return [FeatureInfo(feature_id=int(i), feature_name=feature_names[int(i)]) for i in ids]


def feature_dim(defense_repo: Path, dataset_id: str = "ember2024_win64", feature_version: int = 2) -> int:
    feature_utils, constants = import_defense_modules(defense_repo)
    if dataset_id == "ember":
        if int(feature_version) == 1:
            return EMBER2018_BASE_FEATURE_DIM
        return int(getattr(constants, "num_features", {}).get("ember", EMBER2018_FEATURE_DIM_V2))
    return int(getattr(feature_utils, "NUM_EMBER2024_FEATURES", DEFAULT_FEATURE_DIM))


def load_split(data_dir: Path, split: str, n_features: int, label_dtype=np.int32):
    x_path = data_dir / f"X_{split}.dat"
    y_path = data_dir / f"y_{split}.dat"
    require_existing_path(x_path, f"EMBER2024 {split} feature file")
    require_existing_path(y_path, f"EMBER2024 {split} label file")
    y = np.memmap(y_path, dtype=label_dtype, mode="r")
    expected_values = y.shape[0] * n_features
    actual_values = x_path.stat().st_size // np.dtype(np.float32).itemsize
    if actual_values != expected_values:
        raise ValueError(
            f"{x_path} has {actual_values} float32 values, expected {expected_values} "
            f"from {y.shape[0]} rows and {n_features} features."
        )
    x = np.memmap(x_path, dtype=np.float32, mode="r", shape=(y.shape[0], n_features))
    return x, y


def label_counts(y: np.ndarray) -> dict[int, int]:
    labels, counts = np.unique(np.asarray(y), return_counts=True)
    return {int(label): int(count) for label, count in zip(labels, counts)}


def sample_indices_for_label(y, label: int, count: int, seed: int) -> np.ndarray:
    indices = np.flatnonzero(np.asarray(y) == int(label))
    if count <= 0 or count >= indices.shape[0]:
        return np.asarray(indices, dtype=np.int64)
    rng = np.random.default_rng(seed)
    chosen = rng.choice(indices, size=count, replace=False)
    return np.asarray(np.sort(chosen), dtype=np.int64)


def load_lightgbm(model_path: Path) -> lgb.Booster:
    require_existing_path(model_path, "LightGBM model")
    return lgb.Booster(model_file=str(model_path))


def predict_scores(model: lgb.Booster, x: np.ndarray, batch_size: int = 8192) -> np.ndarray:
    scores: list[np.ndarray] = []
    for start in range(0, x.shape[0], batch_size):
        batch = np.asarray(x[start : start + batch_size], dtype=np.float32)
        scores.append(np.asarray(model.predict(batch), dtype=np.float64))
    return np.concatenate(scores) if scores else np.empty(0, dtype=np.float64)


def sample_detected_malware(
    x,
    y,
    model: lgb.Booster,
    count: int,
    seed: int,
    threshold: float,
    batch_size: int = 8192,
):
    malware_indices = np.flatnonzero(np.asarray(y) == 1)
    rng = np.random.default_rng(seed)
    rng.shuffle(malware_indices)

    selected_rows: list[np.ndarray] = []
    selected_scores: list[np.ndarray] = []
    remaining = count
    for start in range(0, malware_indices.shape[0], batch_size):
        rows = malware_indices[start : start + batch_size]
        batch = np.asarray(x[rows], dtype=np.float32)
        scores = np.asarray(model.predict(batch), dtype=np.float64)
        keep = np.flatnonzero(scores >= threshold)
        if keep.size == 0:
            continue
        take = keep[:remaining]
        selected_rows.append(rows[take])
        selected_scores.append(scores[take])
        remaining -= take.shape[0]
        if remaining <= 0:
            break

    if not selected_rows:
        raise RuntimeError("No detected malware probes found. Check labels, model, and threshold.")

    rows = np.concatenate(selected_rows).astype(np.int64)
    scores = np.concatenate(selected_scores).astype(np.float64)
    if rows.shape[0] < count:
        raise RuntimeError(
            f"Only found {rows.shape[0]} detected malware probes, requested {count}. "
            "Reduce --probe-samples or --threshold."
        )
    probe_x = np.asarray(x[rows[:count]], dtype=np.float32)
    return rows[:count], probe_x, scores[:count]


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def row_records(features: Iterable[FeatureInfo]) -> list[dict[str, int | str]]:
    return [{"feature_id": f.feature_id, "feature_name": f.feature_name} for f in features]
