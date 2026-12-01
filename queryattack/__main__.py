"""Command line interface for queryattack."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

_mpl_config_dir = Path(os.environ.get("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "queryattack-matplotlib")))
try:
    _mpl_config_dir.mkdir(parents=True, exist_ok=True)
except OSError:
    _mpl_config_dir = Path(tempfile.gettempdir()) / "queryattack-matplotlib"
    _mpl_config_dir.mkdir(parents=True, exist_ok=True)
os.environ["MPLCONFIGDIR"] = str(_mpl_config_dir)

import pandas as pd

from .candidates import CandidateConfig, build_candidates
from .ember2024 import (
    default_paths,
    feature_dim,
    label_counts,
    load_feature_group,
    load_lightgbm,
    load_split,
    row_records,
    write_json,
)
from .poison import PoisonRetrainConfig, evaluate_poison_retrain, load_trigger, save_victim_model
from .scoring import (
    AdaptiveDiscreteConfig,
    GreedyConfig,
    QueryScorePruneConfig,
    QueryScoreVariantConfig,
    ScoreConfig,
    adaptive_discrete_select,
    distribution_aware_greedy_select,
    greedy_select,
    queryscore_beam_variant_select,
    queryscore_greedy_variant_select,
    queryscore_prune_trigger,
    save_frame,
    score_candidates,
)


def add_common_paths(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--dataset",
        default="ember2024_win64",
        choices=["ember2018", "ember2024", "ember2024_win64", "ember2024_win32"],
        help="Dataset preset to use.",
    )
    parser.add_argument("--defense-repo", default="../Defense GMM-Maha", help="Path to the Defense GMM-Maha repo.")
    parser.add_argument("--ember2024-root", default="../ember2024/EMBER2024", help="Path to EMBER2024 root.")
    parser.add_argument("--ember2018-data-dir", default="../malwarebackdoors/ember2018", help="Path to EMBER2018 vectorized data/model folder.")
    parser.add_argument("--platform", default="Win64", choices=["Win64", "Win32"], help="EMBER2024 platform split.")
    parser.add_argument("--feature-version", type=int, default=2, help="EMBER2018 feature version.")
    parser.add_argument("--model-path", default=None, help="Optional explicit LightGBM model path.")
    parser.add_argument(
        "--feature-group",
        default="problem_space_conservative",
        help="Feature group from Defense GMM-Maha constants.",
    )


def project_root() -> Path:
    return Path.cwd().resolve()


def load_runtime(args):
    platform = "Win32" if args.dataset == "ember2024_win32" else args.platform
    paths = default_paths(
        project_root(),
        dataset=args.dataset,
        defense_repo=args.defense_repo,
        ember2024_root=args.ember2024_root,
        ember2018_data_dir=args.ember2018_data_dir,
        platform=platform,
        model_path=args.model_path,
        feature_version=args.feature_version,
    )
    n_features = feature_dim(paths.defense_repo, dataset_id=paths.dataset_id, feature_version=paths.feature_version)
    features = load_feature_group(
        paths.defense_repo,
        args.feature_group,
        dataset_id=paths.dataset_id,
        feature_version=paths.feature_version,
    )
    return paths, n_features, features


def command_map(args) -> None:
    paths, n_features, features = load_runtime(args)
    x_train, y_train = load_split(paths.data_dir, "train", n_features, label_dtype=paths.label_dtype)
    x_test, y_test = load_split(paths.data_dir, "test", n_features, label_dtype=paths.label_dtype)
    payload = {
        "dataset": paths.dataset,
        "dataset_id": paths.dataset_id,
        "defense_repo": str(paths.defense_repo),
        "ember2024_root": str(paths.ember2024_root),
        "ember2018_data_dir": str(paths.ember2018_data_dir),
        "data_dir": str(paths.data_dir),
        "model_path": str(paths.model_path),
        "platform": paths.platform,
        "feature_version": int(paths.feature_version),
        "feature_dim": int(n_features),
        "train_shape": [int(x_train.shape[0]), int(x_train.shape[1])],
        "test_shape": [int(x_test.shape[0]), int(x_test.shape[1])],
        "train_label_counts": label_counts(y_train),
        "test_label_counts": label_counts(y_test),
        "feature_group": args.feature_group,
        "feature_count": len(features),
        "features": row_records(features),
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    if args.output:
        write_json(Path(args.output), payload)


def command_build_candidates(args) -> None:
    paths, n_features, features = load_runtime(args)
    x_train, y_train = load_split(paths.data_dir, "train", n_features, label_dtype=paths.label_dtype)
    config = CandidateConfig(
        quantiles=tuple(float(q) for q in args.candidate_quantiles),
        benign_samples=int(args.benign_samples),
        seed=int(args.seed),
        include_mode=not args.no_mode,
    )
    frame = build_candidates(x_train, y_train, features, config)
    save_frame(frame, Path(args.output))
    print(f"Wrote {len(frame)} candidates to {args.output}")


def command_score_candidates(args) -> None:
    paths, n_features, _ = load_runtime(args)
    x_split, y_split = load_split(paths.data_dir, args.split, n_features, label_dtype=paths.label_dtype)
    model = load_lightgbm(paths.model_path)
    candidates = pd.read_csv(args.candidates)
    config = ScoreConfig(
        probe_samples=int(args.probe_samples),
        seed=int(args.seed),
        threshold=float(args.threshold),
        batch_size=int(args.batch_size),
        stealth_lambda=float(args.stealth_lambda),
        scoring_mode=str(args.scoring_mode),
        benign_pool_samples=int(args.benign_pool_samples),
        benign_instability_lambda=float(args.benign_instability_lambda),
        infeasibility_lambda=float(args.infeasibility_lambda),
    )
    frame, metadata = score_candidates(candidates, x_split, y_split, model, config)
    save_frame(frame, Path(args.output))
    if args.metadata_output:
        write_json(Path(args.metadata_output), metadata)
    print(f"Wrote {len(frame)} scored candidates to {args.output}")
    print(json.dumps({k: v for k, v in metadata.items() if k != "probe_row_indices"}, indent=2, sort_keys=True))


def command_greedy_select(args) -> None:
    paths, n_features, _ = load_runtime(args)
    x_split, y_split = load_split(paths.data_dir, args.split, n_features, label_dtype=paths.label_dtype)
    model = load_lightgbm(paths.model_path)
    scored_candidates = pd.read_csv(args.candidates)
    config = GreedyConfig(
        probe_samples=int(args.probe_samples),
        seed=int(args.seed),
        threshold=float(args.threshold),
        batch_size=int(args.batch_size),
        max_trigger_size=int(args.max_trigger_size),
        top_candidates=int(args.top_candidates),
        min_incremental_drop=float(args.min_incremental_drop),
        unique_features=not args.allow_repeated_features,
    )
    selected, metadata = greedy_select(scored_candidates, x_split, y_split, model, config)
    trigger_payload = {
        "dataset": paths.dataset,
        "dataset_id": paths.dataset_id,
        "platform": paths.platform,
        "feature_space": paths.feature_space_name,
        "selection_method": "query_score_greedy",
        "trigger": selected,
        "metadata": metadata,
    }
    write_json(Path(args.output_json), trigger_payload)
    save_frame(pd.DataFrame.from_records(selected), Path(args.output_csv))
    print(f"Wrote trigger JSON to {args.output_json}")
    print(f"Wrote trigger CSV to {args.output_csv}")
    print(json.dumps({k: v for k, v in metadata.items() if k != "probe_row_indices"}, indent=2, sort_keys=True))


def command_adaptive_discrete_select(args) -> None:
    paths, n_features, _ = load_runtime(args)
    x_split, y_split = load_split(paths.data_dir, args.split, n_features, label_dtype=paths.label_dtype)
    model = load_lightgbm(paths.model_path)
    candidates = pd.read_csv(args.candidates)
    config = AdaptiveDiscreteConfig(
        probe_samples=int(args.probe_samples),
        seed=int(args.seed),
        threshold=float(args.threshold),
        batch_size=int(args.batch_size),
        max_trigger_size=int(args.max_trigger_size),
        top_candidates=int(args.top_candidates),
        min_incremental_gain=float(args.min_incremental_gain),
        unique_features=not args.allow_repeated_features,
        require_positive_gain=bool(args.require_positive_gain),
        clip_eps=float(args.clip_eps),
        score_drop_weight=float(args.score_drop_weight),
        flip_bonus=float(args.flip_bonus),
        stealth_lambda=float(args.stealth_lambda),
    )
    selected, metadata = adaptive_discrete_select(candidates, x_split, y_split, model, config)
    trigger_payload = {
        "dataset": paths.dataset,
        "dataset_id": paths.dataset_id,
        "platform": paths.platform,
        "feature_space": paths.feature_space_name,
        "selection_method": "adaptive_discrete_query_score",
        "trigger": selected,
        "metadata": metadata,
    }
    write_json(Path(args.output_json), trigger_payload)
    save_frame(pd.DataFrame.from_records(selected), Path(args.output_csv))
    print(f"Wrote adaptive discrete trigger JSON to {args.output_json}")
    print(f"Wrote adaptive discrete trigger CSV to {args.output_csv}")
    print(json.dumps({k: v for k, v in metadata.items() if k != "probe_row_indices"}, indent=2, sort_keys=True))


def command_queryscore_select(args) -> None:
    paths, n_features, _ = load_runtime(args)
    x_split, y_split = load_split(paths.data_dir, args.split, n_features, label_dtype=paths.label_dtype)
    model = load_lightgbm(paths.model_path)
    candidates = pd.read_csv(args.candidates)
    config = QueryScoreVariantConfig(
        probe_samples=int(args.probe_samples),
        seed=int(args.seed),
        threshold=float(args.threshold),
        batch_size=int(args.batch_size),
        max_trigger_size=int(args.max_trigger_size),
        top_candidates=int(args.top_candidates),
        min_incremental_gain=float(args.min_incremental_gain),
        unique_features=not args.allow_repeated_features,
        require_positive_gain=bool(args.require_positive_gain),
        objective=str(args.objective),
        drop_quantile=float(args.drop_quantile),
        lcb_z=float(args.lcb_z),
        strata=int(args.strata),
        flip_bonus=float(args.flip_bonus),
        stealth_lambda=float(args.stealth_lambda),
        beam_width=int(args.beam_width),
    )
    if args.search == "beam":
        selected, metadata = queryscore_beam_variant_select(candidates, x_split, y_split, model, config)
    else:
        selected, metadata = queryscore_greedy_variant_select(candidates, x_split, y_split, model, config)
    trigger_payload = {
        "dataset": paths.dataset,
        "dataset_id": paths.dataset_id,
        "platform": paths.platform,
        "feature_space": paths.feature_space_name,
        "selection_method": f"queryscore_{args.search}_{args.objective}",
        "trigger": selected,
        "metadata": metadata,
    }
    write_json(Path(args.output_json), trigger_payload)
    save_frame(pd.DataFrame.from_records(selected), Path(args.output_csv))
    print(f"Wrote QueryScore trigger JSON to {args.output_json}")
    print(f"Wrote QueryScore trigger CSV to {args.output_csv}")
    print(json.dumps({k: v for k, v in metadata.items() if k != "probe_row_indices"}, indent=2, sort_keys=True))


def command_queryscore_prune(args) -> None:
    paths, n_features, _ = load_runtime(args)
    x_split, y_split = load_split(paths.data_dir, args.split, n_features, label_dtype=paths.label_dtype)
    model = load_lightgbm(paths.model_path)
    trigger = load_trigger(Path(args.trigger))
    trigger_records = [
        {
            "feature_id": pair.feature_id,
            "feature_name": pair.feature_name,
            "candidate_source": pair.source,
            "candidate_value": pair.value,
        }
        for pair in trigger
    ]
    config = QueryScorePruneConfig(
        probe_samples=int(args.probe_samples),
        seed=int(args.seed),
        threshold=float(args.threshold),
        batch_size=int(args.batch_size),
        objective=str(args.objective),
        drop_quantile=float(args.drop_quantile),
        lcb_z=float(args.lcb_z),
        strata=int(args.strata),
        flip_bonus=float(args.flip_bonus),
        max_objective_loss=float(args.max_objective_loss),
        min_trigger_size=int(args.min_trigger_size),
    )
    selected, metadata = queryscore_prune_trigger(trigger_records, x_split, y_split, model, config)
    trigger_payload = {
        "dataset": paths.dataset,
        "dataset_id": paths.dataset_id,
        "platform": paths.platform,
        "feature_space": paths.feature_space_name,
        "selection_method": f"queryscore_pruned_{args.objective}",
        "trigger": selected,
        "metadata": metadata,
    }
    write_json(Path(args.output_json), trigger_payload)
    save_frame(pd.DataFrame.from_records(selected), Path(args.output_csv))
    print(f"Wrote pruned QueryScore trigger JSON to {args.output_json}")
    print(f"Wrote pruned QueryScore trigger CSV to {args.output_csv}")
    print(json.dumps({k: v for k, v in metadata.items() if k != "probe_row_indices"}, indent=2, sort_keys=True))


def command_distribution_aware_select(args) -> None:
    paths, n_features, _ = load_runtime(args)
    x_split, y_split = load_split(paths.data_dir, args.split, n_features, label_dtype=paths.label_dtype)
    model = load_lightgbm(paths.model_path)
    candidates = pd.read_csv(args.candidates)
    config = GreedyConfig(
        probe_samples=int(args.probe_samples),
        seed=int(args.seed),
        threshold=float(args.threshold),
        batch_size=int(args.batch_size),
        max_trigger_size=int(args.max_trigger_size),
        top_candidates=int(args.top_candidates),
        min_incremental_drop=float(args.min_incremental_score),
        unique_features=not args.allow_repeated_features,
        benign_pool_samples=int(args.benign_pool_samples),
        benign_instability_lambda=float(args.benign_instability_lambda),
        stealth_lambda=float(args.stealth_lambda),
        infeasibility_lambda=float(args.infeasibility_lambda),
    )
    selected, metadata = distribution_aware_greedy_select(candidates, x_split, y_split, model, config)
    trigger_payload = {
        "dataset": paths.dataset,
        "dataset_id": paths.dataset_id,
        "platform": paths.platform,
        "feature_space": paths.feature_space_name,
        "selection_method": "distribution_aware_query_score_greedy",
        "trigger": selected,
        "metadata": metadata,
    }
    write_json(Path(args.output_json), trigger_payload)
    save_frame(pd.DataFrame.from_records(selected), Path(args.output_csv))
    print(f"Wrote distribution-aware trigger JSON to {args.output_json}")
    print(f"Wrote distribution-aware trigger CSV to {args.output_csv}")
    print(
        json.dumps(
            {k: v for k, v in metadata.items() if k not in {"probe_row_indices", "benign_pool_row_indices"}},
            indent=2,
            sort_keys=True,
        )
    )


def command_make_q95_trigger(args) -> None:
    paths, _, features = load_runtime(args)
    candidates = pd.read_csv(args.candidates)
    q95 = candidates[candidates["candidate_source"].astype(str).str.contains("quantile_95", regex=False)].copy()
    q95 = q95.sort_values("feature_id").reset_index(drop=True)
    if q95.empty:
        raise ValueError(f"No quantile_95 candidates found in {args.candidates}")
    expected_features = len(features) if args.expected_features is None else int(args.expected_features)
    if expected_features is not None and q95["feature_id"].nunique() != expected_features:
        raise ValueError(
            f"Found {q95['feature_id'].nunique()} Q95 features, expected {expected_features}. "
            "Check the candidate CSV and feature group."
        )

    trigger = []
    for step, row in enumerate(q95.itertuples(index=False), start=1):
        trigger.append(
            {
                "step": step,
                "feature_id": int(row.feature_id),
                "feature_name": str(row.feature_name),
                "candidate_source": str(row.candidate_source),
                "candidate_value": float(row.candidate_value),
                "benign_exact_fraction": float(row.benign_exact_fraction),
            }
        )
    payload = {
        "dataset": paths.dataset,
        "dataset_id": paths.dataset_id,
        "platform": args.platform,
        "feature_space": paths.feature_space_name,
        "selection_method": "all_features_quantile_95",
        "trigger": trigger,
        "metadata": {
            "candidate_file": str(args.candidates),
            "trigger_size": len(trigger),
        },
    }
    write_json(Path(args.output_json), payload)
    save_frame(pd.DataFrame.from_records(trigger), Path(args.output_csv))
    print(f"Wrote Q95 trigger JSON to {args.output_json}")
    print(f"Wrote Q95 trigger CSV to {args.output_csv}")
    print(json.dumps(payload["metadata"], indent=2, sort_keys=True))


def command_poison_retrain(args) -> None:
    paths, n_features, _ = load_runtime(args)
    x_train, y_train = load_split(paths.data_dir, "train", n_features, label_dtype=paths.label_dtype)
    x_test, y_test = load_split(paths.data_dir, "test", n_features, label_dtype=paths.label_dtype)
    clean_model = load_lightgbm(paths.model_path)
    trigger = load_trigger(Path(args.trigger), max_pairs=args.max_trigger_pairs)
    config = PoisonRetrainConfig(
        train_samples=int(args.train_samples),
        eval_samples=int(args.eval_samples),
        poison_rate=float(args.poison_rate),
        poison_sampling=str(args.poison_sampling),
        seed=int(args.seed),
        threshold=float(args.threshold),
        batch_size=int(args.batch_size),
        num_boost_round=int(args.num_boost_round),
        learning_rate=float(args.learning_rate),
        num_leaves=int(args.num_leaves),
        victim_model=str(args.victim_model),
    )
    victim_model, payload = evaluate_poison_retrain(
        x_train,
        y_train,
        x_test,
        y_test,
        clean_model=clean_model,
        trigger=trigger,
        config=config,
    )
    write_json(Path(args.output_json), payload)
    if args.model_output:
        model_output = Path(args.model_output)
        save_victim_model(victim_model, model_output)
    summary = {
        "victim_model": payload["config"]["victim_model"],
        "poison_sampling": payload["config"]["poison_sampling"],
        "poisoned_benign_samples": payload["training"]["poisoned_benign_samples"],
        "backdoored_model_clean_accuracy": payload["clean_eval"]["backdoored_model_clean_accuracy"],
        "attack_success_rate": payload["asr_eval"]["attack_success_rate"],
        "direct_clean_trigger_evasion_rate": payload["asr_eval"]["direct_clean_trigger_evasion_rate"],
        "backdoored_mean_score_on_triggered_malware": payload["asr_eval"]["backdoored_mean_score_on_triggered_malware"],
    }
    print(f"Wrote poison/retrain metrics to {args.output_json}")
    if args.model_output:
        print(f"Wrote backdoored model to {args.model_output}")
    print(json.dumps(summary, indent=2, sort_keys=True))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m queryattack",
        description="Query-score trigger value selection for EMBER feature-space experiments.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    map_parser = subparsers.add_parser("map-ember2024", help="Print and optionally save path/feature mapping.")
    add_common_paths(map_parser)
    map_parser.add_argument("--output", default=None, help="Optional JSON output path.")
    map_parser.set_defaults(func=command_map)

    map_dataset_parser = subparsers.add_parser("map-dataset", help="Print and optionally save path/feature mapping.")
    add_common_paths(map_dataset_parser)
    map_dataset_parser.add_argument("--output", default=None, help="Optional JSON output path.")
    map_dataset_parser.set_defaults(func=command_map)

    candidate_parser = subparsers.add_parser("build-candidates", help="Build benign-distribution candidate values.")
    add_common_paths(candidate_parser)
    candidate_parser.add_argument("--candidate-quantiles", nargs="+", type=float, default=[0.05, 0.50, 0.95])
    candidate_parser.add_argument("--benign-samples", type=int, default=20000)
    candidate_parser.add_argument("--seed", type=int, default=42)
    candidate_parser.add_argument("--no-mode", action="store_true", help="Disable per-feature benign mode candidates.")
    candidate_parser.add_argument("--output", default="outputs/win64_candidates.csv")
    candidate_parser.set_defaults(func=command_build_candidates)

    score_parser = subparsers.add_parser("score-candidates", help="Rank candidates by malware-score drop from queries.")
    add_common_paths(score_parser)
    score_parser.add_argument("--candidates", default="outputs/win64_candidates.csv")
    score_parser.add_argument("--split", default="test", choices=["train", "test"])
    score_parser.add_argument("--probe-samples", type=int, default=500)
    score_parser.add_argument("--seed", type=int, default=123)
    score_parser.add_argument("--threshold", type=float, default=0.5)
    score_parser.add_argument("--batch-size", type=int, default=8192)
    score_parser.add_argument(
        "--scoring-mode",
        default="malware_only",
        choices=["malware_only", "distribution_aware"],
        help="Candidate objective to use for rank_score.",
    )
    score_parser.add_argument("--benign-pool-samples", type=int, default=500)
    score_parser.add_argument("--benign-instability-lambda", type=float, default=0.5)
    score_parser.add_argument("--stealth-lambda", type=float, default=0.0, help="Rarity/detectability penalty weight.")
    score_parser.add_argument("--infeasibility-lambda", type=float, default=0.0)
    score_parser.add_argument("--output", default="outputs/win64_scored_pairs.csv")
    score_parser.add_argument("--metadata-output", default="outputs/win64_score_metadata.json")
    score_parser.set_defaults(func=command_score_candidates)

    greedy_parser = subparsers.add_parser("greedy-select", help="Build a multi-pair trigger from scored candidates.")
    add_common_paths(greedy_parser)
    greedy_parser.add_argument("--candidates", default="outputs/win64_scored_pairs.csv")
    greedy_parser.add_argument("--split", default="test", choices=["train", "test"])
    greedy_parser.add_argument("--probe-samples", type=int, default=500)
    greedy_parser.add_argument("--seed", type=int, default=123)
    greedy_parser.add_argument("--threshold", type=float, default=0.5)
    greedy_parser.add_argument("--batch-size", type=int, default=8192)
    greedy_parser.add_argument("--max-trigger-size", type=int, default=7)
    greedy_parser.add_argument("--top-candidates", type=int, default=40)
    greedy_parser.add_argument("--min-incremental-drop", type=float, default=0.001)
    greedy_parser.add_argument("--allow-repeated-features", action="store_true")
    greedy_parser.add_argument("--output-json", default="outputs/win64_trigger.json")
    greedy_parser.add_argument("--output-csv", default="outputs/win64_trigger.csv")
    greedy_parser.set_defaults(func=command_greedy_select)

    adaptive_parser = subparsers.add_parser(
        "adaptive-discrete-select",
        help="Build a trigger with adaptive discrete QueryScore margin selection.",
    )
    add_common_paths(adaptive_parser)
    adaptive_parser.add_argument("--candidates", default="outputs/win64_candidates.csv")
    adaptive_parser.add_argument("--split", default="test", choices=["train", "test"])
    adaptive_parser.add_argument("--probe-samples", type=int, default=500)
    adaptive_parser.add_argument("--seed", type=int, default=123)
    adaptive_parser.add_argument("--threshold", type=float, default=0.5)
    adaptive_parser.add_argument("--batch-size", type=int, default=8192)
    adaptive_parser.add_argument("--max-trigger-size", type=int, default=19)
    adaptive_parser.add_argument(
        "--top-candidates",
        type=int,
        default=0,
        help="Candidate budget after optional rank_score sorting; 0 means all candidates.",
    )
    adaptive_parser.add_argument("--min-incremental-gain", type=float, default=0.0)
    adaptive_parser.add_argument(
        "--require-positive-gain",
        action="store_true",
        help="Stop when the best adjusted incremental gain is not above --min-incremental-gain.",
    )
    adaptive_parser.add_argument("--allow-repeated-features", action="store_true")
    adaptive_parser.add_argument("--clip-eps", type=float, default=1e-6)
    adaptive_parser.add_argument("--score-drop-weight", type=float, default=0.0)
    adaptive_parser.add_argument("--flip-bonus", type=float, default=0.0)
    adaptive_parser.add_argument("--stealth-lambda", type=float, default=0.0)
    adaptive_parser.add_argument("--output-json", default="outputs/win64_adaptive_discrete_trigger.json")
    adaptive_parser.add_argument("--output-csv", default="outputs/win64_adaptive_discrete_trigger.csv")
    adaptive_parser.set_defaults(func=command_adaptive_discrete_select)

    queryscore_parser = subparsers.add_parser(
        "queryscore-select",
        help="Build a trigger with QueryScore objective/search variants.",
    )
    add_common_paths(queryscore_parser)
    queryscore_parser.add_argument("--candidates", default="outputs/win64_candidates.csv")
    queryscore_parser.add_argument("--split", default="test", choices=["train", "test"])
    queryscore_parser.add_argument("--probe-samples", type=int, default=500)
    queryscore_parser.add_argument("--seed", type=int, default=123)
    queryscore_parser.add_argument("--threshold", type=float, default=0.5)
    queryscore_parser.add_argument("--batch-size", type=int, default=8192)
    queryscore_parser.add_argument("--max-trigger-size", type=int, default=19)
    queryscore_parser.add_argument(
        "--top-candidates",
        type=int,
        default=0,
        help="Candidate budget after optional rank_score sorting; 0 means all candidates.",
    )
    queryscore_parser.add_argument("--min-incremental-gain", type=float, default=0.0)
    queryscore_parser.add_argument("--require-positive-gain", action="store_true")
    queryscore_parser.add_argument("--allow-repeated-features", action="store_true")
    queryscore_parser.add_argument(
        "--objective",
        default="mean",
        choices=["mean", "robust_lcb", "quantile", "stratified"],
        help="QueryScore objective used to rank candidate additions.",
    )
    queryscore_parser.add_argument("--drop-quantile", type=float, default=0.25)
    queryscore_parser.add_argument("--lcb-z", type=float, default=1.0)
    queryscore_parser.add_argument("--strata", type=int, default=3)
    queryscore_parser.add_argument("--flip-bonus", type=float, default=0.0)
    queryscore_parser.add_argument("--stealth-lambda", type=float, default=0.0)
    queryscore_parser.add_argument("--search", default="greedy", choices=["greedy", "beam"])
    queryscore_parser.add_argument("--beam-width", type=int, default=5)
    queryscore_parser.add_argument("--output-json", default="outputs/win64_queryscore_variant_trigger.json")
    queryscore_parser.add_argument("--output-csv", default="outputs/win64_queryscore_variant_trigger.csv")
    queryscore_parser.set_defaults(func=command_queryscore_select)

    prune_parser = subparsers.add_parser(
        "queryscore-prune-trigger",
        help="Backward-prune a trigger using a QueryScore objective.",
    )
    add_common_paths(prune_parser)
    prune_parser.add_argument("--trigger", default="outputs/win64_queryscore_all19_trigger.json")
    prune_parser.add_argument("--split", default="test", choices=["train", "test"])
    prune_parser.add_argument("--probe-samples", type=int, default=500)
    prune_parser.add_argument("--seed", type=int, default=123)
    prune_parser.add_argument("--threshold", type=float, default=0.5)
    prune_parser.add_argument("--batch-size", type=int, default=8192)
    prune_parser.add_argument(
        "--objective",
        default="mean",
        choices=["mean", "robust_lcb", "quantile", "stratified"],
        help="QueryScore objective used to decide whether a pair can be removed.",
    )
    prune_parser.add_argument("--drop-quantile", type=float, default=0.25)
    prune_parser.add_argument("--lcb-z", type=float, default=1.0)
    prune_parser.add_argument("--strata", type=int, default=3)
    prune_parser.add_argument("--flip-bonus", type=float, default=0.0)
    prune_parser.add_argument(
        "--max-objective-loss",
        type=float,
        default=0.0,
        help="Maximum allowed objective loss from one removal.",
    )
    prune_parser.add_argument("--min-trigger-size", type=int, default=1)
    prune_parser.add_argument("--output-json", default="outputs/win64_queryscore_pruned_trigger.json")
    prune_parser.add_argument("--output-csv", default="outputs/win64_queryscore_pruned_trigger.csv")
    prune_parser.set_defaults(func=command_queryscore_prune)

    distaware_parser = subparsers.add_parser(
        "distribution-aware-select",
        help="Build a trigger with distribution-aware QueryScore greedy selection.",
    )
    add_common_paths(distaware_parser)
    distaware_parser.add_argument("--candidates", default="outputs/win64_scored_pairs.csv")
    distaware_parser.add_argument("--split", default="test", choices=["train", "test"])
    distaware_parser.add_argument("--probe-samples", type=int, default=500)
    distaware_parser.add_argument("--benign-pool-samples", type=int, default=500)
    distaware_parser.add_argument("--seed", type=int, default=123)
    distaware_parser.add_argument("--threshold", type=float, default=0.5)
    distaware_parser.add_argument("--batch-size", type=int, default=8192)
    distaware_parser.add_argument("--max-trigger-size", type=int, default=7)
    distaware_parser.add_argument("--top-candidates", type=int, default=40)
    distaware_parser.add_argument("--min-incremental-score", type=float, default=0.0)
    distaware_parser.add_argument("--allow-repeated-features", action="store_true")
    distaware_parser.add_argument("--benign-instability-lambda", type=float, default=0.5)
    distaware_parser.add_argument("--stealth-lambda", type=float, default=0.0, help="Rarity/detectability penalty weight.")
    distaware_parser.add_argument("--infeasibility-lambda", type=float, default=0.0)
    distaware_parser.add_argument("--output-json", default="outputs/win64_distaware_trigger.json")
    distaware_parser.add_argument("--output-csv", default="outputs/win64_distaware_trigger.csv")
    distaware_parser.set_defaults(func=command_distribution_aware_select)

    q95_parser = subparsers.add_parser("make-q95-trigger", help="Create an all-feature Q95 trigger from candidates.")
    add_common_paths(q95_parser)
    q95_parser.add_argument("--candidates", default="outputs/win64_candidates.csv")
    q95_parser.add_argument("--expected-features", type=int, default=None)
    q95_parser.add_argument("--output-json", default="outputs/win64_q95_trigger.json")
    q95_parser.add_argument("--output-csv", default="outputs/win64_q95_trigger.csv")
    q95_parser.set_defaults(func=command_make_q95_trigger)

    poison_parser = subparsers.add_parser(
        "poison-retrain",
        help="Poison benign training rows with a trigger, retrain a victim model, and evaluate ASR.",
    )
    add_common_paths(poison_parser)
    poison_parser.add_argument("--trigger", default="outputs/win64_trigger.json")
    poison_parser.add_argument("--max-trigger-pairs", type=int, default=None)
    poison_parser.add_argument("--train-samples", type=int, default=100000)
    poison_parser.add_argument("--eval-samples", type=int, default=5000)
    poison_parser.add_argument("--poison-rate", type=float, default=0.01, help="Fraction of selected benign training rows to poison.")
    poison_parser.add_argument(
        "--poison-sampling",
        default="random",
        choices=[
            "random",
            "distribution_based_distance",
            "boundary_based",
            "malware_score_matching",
            "hard_benign",
        ],
        help="How to choose benign training rows to poison.",
    )
    poison_parser.add_argument("--seed", type=int, default=2026)
    poison_parser.add_argument("--threshold", type=float, default=0.5)
    poison_parser.add_argument("--batch-size", type=int, default=8192)
    poison_parser.add_argument("--num-boost-round", type=int, default=100)
    poison_parser.add_argument("--learning-rate", type=float, default=0.05)
    poison_parser.add_argument("--num-leaves", type=int, default=64)
    poison_parser.add_argument(
        "--victim-model",
        default="lightgbm",
        choices=[
            "lightgbm",
            "xgboost",
            "random_forest",
            "catboost",
            "hist_gradient_boosting",
            "mlp",
        ],
        help="Victim model family to retrain after poisoning.",
    )
    poison_parser.add_argument("--output-json", default="outputs/win64_poison_retrain.json")
    poison_parser.add_argument("--model-output", default="outputs/win64_backdoored_model.txt")
    poison_parser.set_defaults(func=command_poison_retrain)

    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
