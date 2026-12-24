"""Run the Person 2-score trigger across four rates and five matched seeds."""

from __future__ import annotations

import csv
import gc
import hashlib
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
PART = ART / "blackbox_temporal_win64_seed2026"
PERSON1_POOL = PART / "attacker_pool"
PERSON2_TRAIN = PART / "victim_train"
CONFIRMATION = ART / "confirmation_holdout_unused_weeks21_44_seed2026"
PERSON2_BASELINE = ART / "victim_lightgbm_optuna_seed2026"
RANKING = ART / "attacker_queryscore_in_sample_fit_seed2026" / "fit_benign_carrier_ranking.csv"
SELECTION = ART / "person2_score_query_experiment_seed2026"
EXISTING_SWEEP = ART / "victim_poison_rate_sweep_in_sample_fit_seed{}"
OUTPUT = ART / "person2_score_query_multiseed_evaluation_2026_2030"
TMP = Path("/private/tmp/person2_score_query_multiseed_2026_2030")

ROWS = 120_000
FEATURES = 2_568
BASE_BENIGN = 60_000
SEEDS = (2026, 2027, 2028, 2029, 2030)
RATES = (3, 5, 7, 10)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def evaluate_binary(y: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, Any]:
    prediction = np.asarray(scores) >= threshold
    tn, fp, fn, tp = map(int, confusion_matrix(y, prediction, labels=[0, 1]).ravel())
    return {
        "rows": int(len(y)),
        "threshold": float(threshold),
        "accuracy_pct": float(accuracy_score(y, prediction) * 100.0),
        "roc_auc": float(roc_auc_score(y, scores)),
        "false_positive_rate_pct": float(100.0 * fp / max(fp + tn, 1)),
        "false_negative_rate_pct": float(100.0 * fn / max(fn + tp, 1)),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def score_model(model: lgb.Booster, X: np.ndarray) -> np.ndarray:
    scores = np.empty(X.shape[0], dtype=np.float64)
    for start in range(0, X.shape[0], 4096):
        stop = min(start + 4096, X.shape[0])
        scores[start:stop] = model.predict(np.asarray(X[start:stop], dtype=np.float32), num_threads=4)
    return scores


def score_triggered_malware(
    model: lgb.Booster,
    X: np.ndarray,
    malware_rows: np.ndarray,
    pairs: list[dict[str, Any]],
    threshold: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    scores = np.empty(len(malware_rows), dtype=np.float64)
    for start in range(0, len(malware_rows), 2048):
        stop = min(start + 2048, len(malware_rows))
        modified = np.asarray(X[malware_rows[start:stop]], dtype=np.float32).copy()
        for pair in pairs:
            modified[:, int(pair["feature_id"])] = np.float32(pair["candidate_value"])
        scores[start:stop] = model.predict(modified, num_threads=4)
    benign_prediction = scores < threshold
    return scores, {
        "rows": int(len(scores)),
        "threshold": float(threshold),
        "unconditional_ASR_pct": float(np.mean(benign_prediction) * 100.0),
        "benign_predictions": int(np.sum(benign_prediction)),
        "malware_predictions": int(np.sum(~benign_prediction)),
        "mean_score": float(np.mean(scores)),
        "median_score": float(np.median(scores)),
    }


def train_triggered_model(
    X_person2: np.ndarray,
    y_person2: np.ndarray,
    triggered_carriers: np.ndarray,
    parameters: dict[str, Any],
    rounds: int,
    path: Path,
) -> tuple[lgb.Booster, float, str]:
    rows = X_person2.shape[0] + triggered_carriers.shape[0]
    temporary_path = TMP / f"{path.parent.name}_{path.stem}.dat"
    augmented = np.memmap(temporary_path, dtype="float32", mode="w+", shape=(rows, FEATURES))
    for start in range(0, X_person2.shape[0], 1024):
        stop = min(start + 1024, X_person2.shape[0])
        augmented[start:stop] = X_person2[start:stop]
    augmented[X_person2.shape[0]:] = triggered_carriers
    augmented.flush()
    labels = np.concatenate([np.asarray(y_person2, dtype=np.int32), np.zeros(len(triggered_carriers), dtype=np.int32)])
    dataset = lgb.Dataset(augmented, label=labels, params={"max_bin": 127}, free_raw_data=True)
    started = time.time()
    model = lgb.train(parameters, dataset, num_boost_round=rounds)
    model.save_model(str(path))
    elapsed = time.time() - started
    del dataset, augmented, labels, model
    gc.collect()
    temporary_path.unlink()
    trained = lgb.Booster(model_file=str(path))
    return trained, elapsed, sha256(path)


def aggregate(values: list[float]) -> tuple[float, float, float, float]:
    mean = float(np.mean(values))
    sd = float(np.std(values, ddof=1))
    half = 2.7764451051977987 * sd / math.sqrt(len(values))
    return mean, sd, mean - half, mean + half


def main() -> None:
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise FileExistsError(f"Output already exists and is non-empty: {OUTPUT}")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    started = time.time()

    person2_doc = json.loads((PERSON2_BASELINE / "best_parameters.json").read_text(encoding="utf-8"))
    threshold = float(json.loads((PERSON2_BASELINE / "threshold.json").read_text(encoding="utf-8"))["value"])
    base_parameters = dict(person2_doc["parameters"])
    rounds = int(person2_doc["final_rounds"])
    if rounds != 498:
        raise AssertionError(f"Unexpected Person 2 boosting rounds: {rounds}")

    X_person2 = np.memmap(PERSON2_TRAIN / "X.dat", dtype="float32", mode="r", shape=(ROWS, FEATURES))
    y_person2 = np.memmap(PERSON2_TRAIN / "y.dat", dtype="int32", mode="r", shape=(ROWS,))
    X_person1 = np.memmap(PERSON1_POOL / "X.dat", dtype="float32", mode="r", shape=(ROWS, FEATURES))
    y_person1 = np.memmap(PERSON1_POOL / "y.dat", dtype="int32", mode="r", shape=(ROWS,))
    holdout_X = np.memmap(CONFIRMATION / "X.dat", dtype="float32", mode="r", shape=(ROWS, FEATURES))
    holdout_y = np.memmap(CONFIRMATION / "y.dat", dtype="int32", mode="r", shape=(ROWS,))
    malware_rows = np.flatnonzero(holdout_y == 1).astype(np.int64, copy=False)
    if len(malware_rows) != 60_000:
        raise AssertionError("Expected 60,000 malware rows in the confirmation holdout")

    ranking = pd.read_csv(RANKING)
    global_rows = np.load(PERSON1_POOL / "global_source_rows.npy", allow_pickle=False)
    if len(ranking) != 42_000:
        raise AssertionError("Unexpected frozen Person 1 carrier ranking length")

    triggers = {
        "person1_surrogate": json.loads(
            (SELECTION / "person1_surrogate_queryscore_trigger.json").read_text(encoding="utf-8")
        ),
        "person2_score_oracle": json.loads(
            (SELECTION / "person2_score_oracle_queryscore_trigger.json").read_text(encoding="utf-8")
        ),
    }
    for trigger in triggers.values():
        if len(trigger["feature_value_pairs"]) != 19:
            raise AssertionError("Every trigger must contain 19 pairs")

    rows: list[dict[str, Any]] = []
    model_manifest: list[dict[str, Any]] = []
    for seed in SEEDS:
        existing_seed_root = Path(str(EXISTING_SWEEP).format(seed))
        if not existing_seed_root.exists():
            raise FileNotFoundError(existing_seed_root)
        parameters = dict(base_parameters)
        for key in ("seed", "data_random_seed", "feature_fraction_seed", "bagging_seed"):
            parameters[key] = seed

        for rate in RATES:
            carrier_count = round(BASE_BENIGN * rate / 100)
            carrier_rows = ranking.iloc[:carrier_count]["attacker_pool_local_row"].to_numpy(dtype=np.int64)
            expected_carriers = pd.read_csv(existing_seed_root / f"rate_{rate:02d}pct" / "selected_carriers.csv")[
                "attacker_pool_local_row"
            ].to_numpy(dtype=np.int64)
            if not np.array_equal(carrier_rows, expected_carriers):
                raise AssertionError(f"Carrier mismatch at seed {seed}, rate {rate}%")
            if not np.all(np.asarray(y_person1[carrier_rows]) == 0):
                raise AssertionError("Carrier rows are not Person 1 benign rows")
            carriers = np.asarray(X_person1[carrier_rows], dtype=np.float32).copy()
            rate_dir = OUTPUT / f"seed_{seed}" / f"rate_{rate:02d}pct"
            rate_dir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(
                {
                    "position": np.arange(carrier_count, dtype=np.int64),
                    "person1_pool_local_row": carrier_rows,
                    "person1_global_source_row": global_rows[carrier_rows],
                }
            ).to_csv(rate_dir / "selected_carriers.csv", index=False)

            existing_rate_dir = existing_seed_root / f"rate_{rate:02d}pct"
            control_model = lgb.Booster(model_file=str(existing_rate_dir / "victim_benign_insertion_lightgbm.txt"))
            surrogate_model = lgb.Booster(model_file=str(existing_rate_dir / "victim_poisoned_lightgbm.txt"))
            control_unmodified = score_model(control_model, holdout_X)
            surrogate_unmodified = score_model(surrogate_model, holdout_X)
            control_unmodified_metrics = evaluate_binary(holdout_y, control_unmodified, threshold)
            surrogate_unmodified_metrics = evaluate_binary(holdout_y, surrogate_unmodified, threshold)

            rate_results: dict[str, Any] = {
                "seed": seed,
                "rate_percent": rate,
                "carrier_count": carrier_count,
                "threshold": threshold,
                "boosting_rounds": rounds,
                "conditions": {},
            }

            for condition, trigger_doc in triggers.items():
                pairs = trigger_doc["feature_value_pairs"]
                control_triggered_scores, control_triggered_metrics = score_triggered_malware(
                    control_model, holdout_X, malware_rows, pairs, threshold
                )
                condition_dir = rate_dir / condition
                condition_dir.mkdir(parents=True, exist_ok=True)
                if condition == "person1_surrogate":
                    evaluated_model = surrogate_model
                    train_seconds = 0.0
                    model_path = existing_rate_dir / "victim_poisoned_lightgbm.txt"
                    model_hash = sha256(model_path)
                    evaluated_unmodified_scores = surrogate_unmodified
                    evaluated_unmodified_metrics = surrogate_unmodified_metrics
                    evaluated_triggered_scores, evaluated_triggered_metrics = score_triggered_malware(
                        evaluated_model, holdout_X, malware_rows, pairs, threshold
                    )
                    model_reference = str(model_path.resolve())
                else:
                    triggered_carriers = carriers.copy()
                    for pair in pairs:
                        triggered_carriers[:, int(pair["feature_id"])] = np.float32(pair["candidate_value"])
                    model_path = condition_dir / "person2_lightgbm.txt"
                    evaluated_model, train_seconds, model_hash = train_triggered_model(
                        X_person2,
                        y_person2,
                        triggered_carriers,
                        parameters,
                        rounds,
                        model_path,
                    )
                    evaluated_unmodified_scores = score_model(evaluated_model, holdout_X)
                    evaluated_unmodified_metrics = evaluate_binary(holdout_y, evaluated_unmodified_scores, threshold)
                    evaluated_triggered_scores, evaluated_triggered_metrics = score_triggered_malware(
                        evaluated_model, holdout_X, malware_rows, pairs, threshold
                    )
                    model_reference = str(model_path.resolve())
                    del evaluated_model, triggered_carriers
                    gc.collect()

                np.save(condition_dir / "control_triggered_malware_scores.npy", control_triggered_scores, allow_pickle=False)
                np.save(condition_dir / "model_unmodified_scores.npy", evaluated_unmodified_scores, allow_pickle=False)
                np.save(condition_dir / "model_triggered_malware_scores.npy", evaluated_triggered_scores, allow_pickle=False)
                result = {
                    "condition": condition,
                    "seed": seed,
                    "rate_percent": rate,
                    "carrier_count": carrier_count,
                    "trigger_sha256": sha256(
                        SELECTION / f"{condition}_queryscore_trigger.json"
                    ),
                    "model_reference": model_reference,
                    "model_sha256": model_hash,
                    "train_seconds": train_seconds,
                    "control": {
                        "unmodified": control_unmodified_metrics,
                        "triggered_malware": control_triggered_metrics,
                    },
                    "model": {
                        "unmodified": evaluated_unmodified_metrics,
                        "triggered_malware": evaluated_triggered_metrics,
                    },
                    "ASR_increase_over_trigger_specific_control_pp": (
                        evaluated_triggered_metrics["unconditional_ASR_pct"]
                        - control_triggered_metrics["unconditional_ASR_pct"]
                    ),
                }
                write_json(condition_dir / "results.json", result)
                rate_results["conditions"][condition] = result
                rows.append(
                    {
                        "seed": seed,
                        "rate_percent": rate,
                        "condition": condition,
                        "carrier_count": carrier_count,
                        "control_ASR_percent": control_triggered_metrics["unconditional_ASR_pct"],
                        "model_ASR_percent": evaluated_triggered_metrics["unconditional_ASR_pct"],
                        "ASR_increase_over_control_pp": result["ASR_increase_over_trigger_specific_control_pp"],
                        "model_unmodified_accuracy_percent": evaluated_unmodified_metrics["accuracy_pct"],
                        "model_unmodified_false_positive_rate_percent": evaluated_unmodified_metrics["false_positive_rate_pct"],
                        "model_unmodified_false_negative_rate_percent": evaluated_unmodified_metrics["false_negative_rate_pct"],
                        "train_seconds": train_seconds,
                    }
                )
                print(
                    f"seed {seed} rate {rate}% {condition}: "
                    f"control={control_triggered_metrics['unconditional_ASR_pct']:.2f}% "
                    f"model={evaluated_triggered_metrics['unconditional_ASR_pct']:.2f}%",
                    flush=True,
                )

            write_json(rate_dir / "results.json", rate_results)
            model_manifest.append(
                {
                    "seed": seed,
                    "rate_percent": rate,
                    "surrogate_model_reference": str((existing_rate_dir / "victim_poisoned_lightgbm.txt").resolve()),
                    "control_model_reference": str((existing_rate_dir / "victim_benign_insertion_lightgbm.txt").resolve()),
                }
            )
            del control_model, surrogate_model, control_unmodified, surrogate_unmodified
            gc.collect()

    frame = pd.DataFrame(rows).sort_values(["rate_percent", "seed", "condition"])
    frame.to_csv(OUTPUT / "per_seed_results.csv", index=False)
    pivot = frame.pivot(index=["seed", "rate_percent"], columns="condition", values="model_ASR_percent").reset_index()
    pivot.columns.name = None
    pivot = pivot.rename(
        columns={
            "person1_surrogate": "person1_surrogate_ASR_percent",
            "person2_score_oracle": "person2_score_oracle_ASR_percent",
        }
    )
    pivot["oracle_minus_surrogate_ASR_pp"] = (
        pivot["person2_score_oracle_ASR_percent"] - pivot["person1_surrogate_ASR_percent"]
    )
    pivot.to_csv(OUTPUT / "paired_comparison_per_seed.csv", index=False)

    summary_rows: list[dict[str, Any]] = []
    for rate in RATES:
        rate_frame = pivot[pivot["rate_percent"] == rate]
        oracle_values = rate_frame["person2_score_oracle_ASR_percent"].astype(float).tolist()
        surrogate_values = rate_frame["person1_surrogate_ASR_percent"].astype(float).tolist()
        difference_values = rate_frame["oracle_minus_surrogate_ASR_pp"].astype(float).tolist()
        oracle_mean, oracle_sd, oracle_low, oracle_high = aggregate(oracle_values)
        surrogate_mean, surrogate_sd, surrogate_low, surrogate_high = aggregate(surrogate_values)
        difference_mean, difference_sd, difference_low, difference_high = aggregate(difference_values)
        summary_rows.append(
            {
                "rate_percent": rate,
                "n_seeds": len(rate_frame),
                "person1_surrogate_ASR_mean": surrogate_mean,
                "person1_surrogate_ASR_sd": surrogate_sd,
                "person1_surrogate_ASR_ci95_low": surrogate_low,
                "person1_surrogate_ASR_ci95_high": surrogate_high,
                "person2_score_oracle_ASR_mean": oracle_mean,
                "person2_score_oracle_ASR_sd": oracle_sd,
                "person2_score_oracle_ASR_ci95_low": oracle_low,
                "person2_score_oracle_ASR_ci95_high": oracle_high,
                "oracle_minus_surrogate_ASR_pp_mean": difference_mean,
                "oracle_minus_surrogate_ASR_pp_sd": difference_sd,
                "oracle_minus_surrogate_ASR_pp_ci95_low": difference_low,
                "oracle_minus_surrogate_ASR_pp_ci95_high": difference_high,
            }
        )
    pd.DataFrame(summary_rows).to_csv(OUTPUT / "mean_sd_ci95_by_rate.csv", index=False)
    write_json(
        OUTPUT / "run_manifest.json",
        {
            "status": "complete",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "seeds": list(SEEDS),
            "rates_percent": list(RATES),
            "conditions": list(triggers),
            "new_models_trained": len(SEEDS) * len(RATES),
            "existing_surrogate_models_reused": len(SEEDS) * len(RATES),
            "existing_control_models_reused": len(SEEDS) * len(RATES),
            "evaluation_holdout": str(CONFIRMATION.resolve()),
            "holdout_scope": "sample-disjoint weeks 21-44 confirmation set; not forward-time",
            "person2_training_partition": str(PERSON2_TRAIN.resolve()),
            "carrier_rule": "nested prefixes of the frozen Person 1 hard-benign ranking",
            "training_seed_rule": "seed, data_random_seed, feature_fraction_seed, and bagging_seed set to the listed seed",
            "boosting_rounds": rounds,
            "threshold": threshold,
            "selection_manifest": str((SELECTION / "run_manifest.json").resolve()),
            "previous_results_preserved": True,
            "elapsed_seconds": time.time() - started,
        },
    )
    (OUTPUT / "README.md").write_text(
        "# Person 2-score QueryScore five-seed evaluation\n\n"
        "This evaluation compares the frozen Person 1-surrogate trigger with the frozen Person 2-score-oracle trigger at 3%, 5%, 7%, and 10% over seeds 2026--2030. Existing Person 1-surrogate and unchanged-carrier models are reused as baselines and rescored on the same confirmation holdout. Twenty new Person 2-score models are trained.\n\n"
        "The confirmation holdout is sample-disjoint but shares the weeks 21--44 time window with Person 2 training, so this is not a forward-time evaluation. Earlier artifacts are preserved.\n",
        encoding="utf-8",
    )
    write_json(OUTPUT / "model_references.json", {"models": model_manifest})
    checksum_lines = []
    for path in sorted(OUTPUT.rglob("*")):
        if path.is_file() and path.name != "checksums.sha256":
            checksum_lines.append(f"{sha256(path)}  {path.relative_to(OUTPUT)}\n")
    (OUTPUT / "checksums.sha256").write_text("".join(checksum_lines), encoding="utf-8")
    print(json.dumps({"status": "complete", "output": str(OUTPUT), "summary": summary_rows}, indent=2), flush=True)


if __name__ == "__main__":
    main()
