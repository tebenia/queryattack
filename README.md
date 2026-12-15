# queryattack

Feature-space QueryScore trigger selection, hard-benign poison-carrier sampling, victim retraining, and model-transfer evaluation for EMBER2018 and EMBER2024.

## Supported flow

1. Inspect dataset paths and features with `map-dataset`.
2. Build benign candidate values with `build-candidates`.
3. Rank individual candidates with `score-candidates`.
4. Select an original mean-score-drop trigger with `greedy-select`, or use `queryscore-select` for mean or Q25 selection.
5. Run `poison-retrain` with hard-benign carriers, or random carriers as the comparison baseline.

QueryScore measures reductions in predicted malware probability. Hard-benign sampling selects benign rows with the highest clean-model malware scores. The default poison sampler is `hard_benign`.

## Local paths and setup

Run commands from this repository. The defaults assume these sibling directories.

```text
../Defense GMM-Maha
../ember2024/EMBER2024
../malwarebackdoors/ember2018
```

```bash
python3 -m pip install -e .
python3 -m queryattack --help
python3 -m queryattack map-dataset --output outputs/win64_map.json
```

Use `--dataset ember2018` for EMBER2018. EMBER2024 Win64 is the default. Common path options include `--defense-repo`, `--ember2024-root`, `--ember2018-data-dir`, and `--model-path`. The default feature group is `problem_space_conservative`.

## Candidate generation and scoring

Candidate quantiles and modes summarize benign values. These candidate sources are inputs to QueryScore.

```bash
python3 -m queryattack build-candidates \
  --candidate-quantiles 0.05 0.50 0.95 \
  --benign-samples 20000 \
  --output outputs/win64_candidates.csv

python3 -m queryattack score-candidates \
  --candidates outputs/win64_candidates.csv \
  --split train \
  --probe-samples 500 \
  --output outputs/win64_scored_pairs.csv \
  --metadata-output outputs/win64_score_metadata.json
```

Scored CSVs contain the candidate feature/value, mean score drop, modified mean score, flip-to-benign fraction, and rank score. Rank score equals mean score drop.

## Original QueryScore

The original greedy entry point uses ranked candidates and stops when the best incremental mean score drop falls below `--min-incremental-drop`.

```bash
python3 -m queryattack greedy-select \
  --candidates outputs/win64_scored_pairs.csv \
  --split train \
  --probe-samples 500 \
  --max-trigger-size 19 \
  --top-candidates 100 \
  --output-json outputs/win64_queryscore_trigger.json \
  --output-csv outputs/win64_queryscore_trigger.csv
```

The mean objective is also available through `queryscore-select --objective mean`. That entry point uses a fixed feature budget unless `--require-positive-gain` is supplied. Its stopping rule therefore differs from the original `greedy-select` command.

## QueryScore Q25

Q25 maximizes the 25th percentile of incremental per-probe score drops. `--drop-quantile` controls that percentile. A value of `0.25` selects Q25.

```bash
python3 -m queryattack queryscore-select \
  --candidates outputs/win64_candidates.csv \
  --split train \
  --probe-samples 500 \
  --max-trigger-size 19 \
  --objective quantile \
  --drop-quantile 0.25 \
  --output-json outputs/win64_queryscore_q25_trigger.json \
  --output-csv outputs/win64_queryscore_q25_trigger.csv
```

Trigger JSONs retain dataset identification, selection method, feature/value records, and probe metadata. CSVs provide one row per selected feature/value pair.

## Hard-benign poisoning and retraining

```bash
python3 -m queryattack poison-retrain \
  --trigger outputs/win64_queryscore_trigger.json \
  --poison-sampling hard_benign \
  --train-samples 50000 \
  --eval-samples 3000 \
  --poison-rate 0.02 \
  --num-boost-round 50 \
  --output-json outputs/win64_queryscore_hard_benign.json \
  --model-output outputs/win64_queryscore_hard_benign_model.txt
```

`--poison-rate` is the fraction of selected benign training rows that receives the trigger. `--poison-sampling random` runs the comparison baseline.

Victim choices are `lightgbm`, `xgboost`, `random_forest`, `catboost`, `hist_gradient_boosting`, and `mlp`. XGBoost and CatBoost require their corresponding optional packages. Specify a distinct `--output-json` and `--model-output` for each run. Model serialization follows the selected victim family.

The result JSON includes training and poison identities, sampler statistics, clean-evaluation metrics, triggered-malware ASR, and direct clean-model trigger evasion.

## Evaluation scope

This implementation edits feature vectors. Conservative feature-group naming does not establish that the selected trigger has been realized in functioning PE files.

The current retraining routine chooses carriers within its selected training subset. Its ASR evaluates malware initially detected by the supplied clean source model. These are prototype assumptions. The independent attacker/victim partitions and matched clean-victim controls in the thesis guidance remain follow-up work.

For new guidance, see `docs/thesis_research_guidance.md`. Freeze development data separately from final evaluation data. Use explicit dataset and model paths when reproducing older results.

## Temporal black-box experiment data

Research guidance is in `docs/thesis_research_guidance.md` and the two-column plan is in `docs/thesis_research_plan_matrix.csv`.

The four prepared datasets and their manifests are in `artifacts/blackbox_temporal_win64_seed2026/`. See its `README.md`, `partition_summary.csv`, and `independent_validation.json`. The preparation command, run from this repository, is `python3 tools/prepare_blackbox_temporal_data.py --help`.

Consolidated historical results are in `outputs/blackbox_lightgbm_transfer_results.csv`; the earlier transfer ledger is `outputs/queryattack_model_transfer_summary.csv`.

The current temporal allocation is 120,000 attacker samples, 120,000 victim training samples, 80,000 victim validation samples, and 119,993 final-test samples. Sampling uses seed 2026 within week/class strata at 60%, 50%, 100%, and 100%, respectively. The preceding 20% allocation is retained separately in `artifacts/blackbox_temporal_win64_seed2026_previous_20percent/`.

## Clean attacker model

Train only on the prepared attacker pool with `python3 tools/train_attacker_model.py --help`. Install optional training dependencies with `python3 -m pip install -e '.[training]'`.

The completed 10-trial run is in `artifacts/attacker_lightgbm_optuna_seed2026/`. The clean LightGBM surrogate fits attacker weeks 1-14 (84,000 rows), with three chronological folds for tuning. Weeks 15-17 (18,000 rows) provide post-tuning evaluation at threshold 0.5; weeks 18-20 (18,000 rows) remain reserved for carrier selection. Victim data and final test are not used. See `best_parameters.json`, `development_metrics.json`, `run_manifest.json`, and `independent_validation.json`.

## Clean victim model

Run `python3 tools/train_victim_model.py --help` for the clean victim trainer. The completed run is in `artifacts/victim_lightgbm_optuna_seed2026/`: 10 Optuna trials on the saved chronological victim-training folds, final fitting on 120,000 victim-training samples, and threshold selection on 80,000 victim-validation samples by maximum balanced accuracy. Metrics at the selected threshold and at 0.5 are saved. Attacker data and final test are not consumed.
