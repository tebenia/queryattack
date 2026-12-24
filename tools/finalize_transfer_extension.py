"""Finalize saved five-seed, four-rate transfer summaries."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "artifacts" / "cross_model_transfer_rates_03_05_07_10_seed2026_2030_five_seeds_extension"
SEEDS = [2026, 2027, 2028, 2029, 2030]
RATES = [3, 5, 7, 10]
MODEL_DIRS = {
    "HistGradientBoosting": "hgb",
    "XGBoost": "xgboost",
    "RandomForest": "random_forest",
    "MLP": "mlp",
    "CatBoost": "catboost",
}
OLD_SEED2026_ROOT = ROOT / "artifacts" / "cross_model_transfer_rates_03_05_07_10_seed2026_hgb_xgboost"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_hgb_xgb_rows(model: str, output_root: Path) -> pd.DataFrame:
    model_dir = output_root / MODEL_DIRS[model]
    old_csv = OLD_SEED2026_ROOT / MODEL_DIRS[model] / "per_rate_results.csv"
    if not old_csv.is_file():
        raise FileNotFoundError(old_csv)
    frames = [pd.read_csv(old_csv)]
    for seed in SEEDS[1:]:
        path = model_dir / f"seed_{seed}" / "per_rate_results.csv"
        if not path.is_file():
            raise FileNotFoundError(path)
        frames.append(pd.read_csv(path))
    frame = pd.concat(frames, ignore_index=True)
    manifest_path = model_dir / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    threshold = float(manifest["clean_threshold"])
    if "threshold" not in frame.columns:
        frame.insert(4, "threshold", threshold)
    else:
        frame["threshold"] = frame["threshold"].fillna(threshold)
    return frame


def load_fixed_model_rows(model: str, output_root: Path) -> pd.DataFrame:
    model_dir = output_root / MODEL_DIRS[model]
    frames = []
    for rate in RATES:
        path = model_dir / f"per_rate_results_{rate}pct_5seeds.csv"
        if not path.is_file():
            raise FileNotFoundError(path)
        frames.append(pd.read_csv(path))
    return pd.concat(frames, ignore_index=True)


def validate_frame(model: str, frame: pd.DataFrame) -> None:
    expected = {(model, rate, seed) for rate in RATES for seed in SEEDS}
    actual = {
        (str(row.model), int(row.rate_pct), int(row.seed))
        for row in frame.itertuples(index=False)
    }
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise AssertionError(f"{model}: missing={missing}, extra={extra}")
    if len(frame) != 20:
        raise AssertionError(f"{model}: expected 20 rows, found {len(frame)}")


def add_summary(frame: pd.DataFrame) -> pd.DataFrame:
    tcrit = 2.7764451051977987
    rows = []
    metric_columns = (
        "clean_ASR_pct",
        "control_ASR_pct",
        "poisoned_ASR_pct",
        "poison_minus_control_ASR_pp",
        "control_accuracy_pct",
        "poisoned_accuracy_pct",
    )
    for (model, rate), group in frame.groupby(["model", "rate_pct"], sort=True):
        output = {"model": model, "rate_pct": int(rate), "n_seeds": int(len(group))}
        for column in metric_columns:
            values = group[column].to_numpy(dtype=float)
            mean = float(np.mean(values))
            sd = float(np.std(values, ddof=1))
            half = tcrit * sd / np.sqrt(len(values))
            output[f"{column}_mean"] = mean
            output[f"{column}_sd"] = sd
            output[f"{column}_ci95_low"] = mean - half
            output[f"{column}_ci95_high"] = mean + half
        rows.append(output)
    return pd.DataFrame(rows).sort_values(["model", "rate_pct"])


def write_root_checksums(root: Path) -> dict[str, str]:
    checksums = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name != "checksums.sha256":
            checksums[str(path.relative_to(root))] = sha256(path)
    path = root / "checksums.sha256"
    path.write_text(
        "".join(f"{digest}  {relative}\n" for relative, digest in checksums.items()),
        encoding="utf-8",
    )
    return checksums


def run(output_root: Path) -> dict:
    frames = {}
    for model in MODEL_DIRS:
        if model in {"HistGradientBoosting", "XGBoost"}:
            frame = load_hgb_xgb_rows(model, output_root)
        else:
            frame = load_fixed_model_rows(model, output_root)
        validate_frame(model, frame)
        frames[model] = frame
        model_dir = output_root / MODEL_DIRS[model]
        frame.to_csv(model_dir / "per_rate_results_all_seeds.csv", index=False)
        add_summary(frame).to_csv(model_dir / "mean_sd_ci95_by_rate.csv", index=False)
        if model in {"HistGradientBoosting", "XGBoost"}:
            previous = json.loads((model_dir / "run_manifest.json").read_text(encoding="utf-8"))
            write_json(
                model_dir / "run_manifest.json",
                {
                    **previous,
                    "status": "complete",
                    "model": model,
                    "seeds": SEEDS,
                    "rates_pct": RATES,
                    "seed_2026_source": str(OLD_SEED2026_ROOT / MODEL_DIRS[model]),
                    "new_seeds": SEEDS[1:],
                    "finalized_from_saved_seed_rate_artifacts": True,
                    "summary_rows": 20,
                },
            )

    combined = pd.concat(frames.values(), ignore_index=True)
    combined = combined.sort_values(["model", "rate_pct", "seed"])
    combined.to_csv(output_root / "per_rate_results_all_models.csv", index=False)
    summary = add_summary(combined)
    summary.to_csv(output_root / "mean_sd_ci95_by_model_rate.csv", index=False)
    manifest = {
        "status": "complete",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "models": list(MODEL_DIRS),
        "seeds": SEEDS,
        "rates_pct": RATES,
        "rows_per_model": {model: int(len(frame)) for model, frame in frames.items()},
        "total_result_rows": int(len(combined)),
        "trigger_sha256": "5c36f4798ae4b5608b3d8d5685c35a48fcdaa18cab39c0e21ecf3f84641d2496",
        "holdout_manifest_sha256": "2b223adbc0a13a495b57aa2ea55e857f8ff47af088939ed21bcd14b6b9e0ba14",
        "optuna_rerun": False,
        "finalization": "HGB and XGBoost seed-2027--2030 files were complete; the interrupted orchestration stage was repaired by rebuilding authoritative summaries and manifests from saved rows.",
        "holdout": "sample-disjoint weeks 21-44 confirmation set; not forward-time",
        "seed_interpretation": "fixed trigger, nested carrier identities, and partitions; model randomness varies by seed",
    }
    write_json(output_root / "run_manifest.json", manifest)
    (output_root / "README.md").write_text(
        "# Five-seed, four-rate transfer extension\n\n"
        "This finalized extension contains HistGradientBoosting, XGBoost, RandomForest, "
        "MLP, and CatBoost results for seeds 2026--2030 and rates 3%, 5%, 7%, and 10%. "
        "The HGB and XGBoost seed-2027--2030 model/rate artifacts were already present; "
        "the interrupted orchestration finalization was repaired from those saved files. "
        "The trigger, nested hard-benign carrier identities, partitions, and confirmation "
        "holdout remain fixed.\n",
        encoding="utf-8",
    )
    checksums = write_root_checksums(output_root)
    return {"status": "complete", "models": list(MODEL_DIRS), "rows": len(combined), "checksum_entries": len(checksums)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = run(args.output_root.resolve())
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
