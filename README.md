# queryattack

`queryattack` is a small standalone prototype for the next-step idea we discussed:
select EMBER2024 trigger feature-value pairs without using target-model SHAP.

The current implementation is intentionally narrow and honest:

- It works in EMBER2024 feature space.
- It uses the 19 `problem_space_conservative` Win64 features by default.
- It builds candidate values from benign training samples, such as Q05/Q50/Q95.
- It queries a fixed classifier by calling `predict` and measures how much each candidate value lowers malware probability.
- It outputs ranked feature-value pairs and a greedy trigger JSON.
- It does not yet poison/retrain a victim model, and it does not realize triggers in PE binaries.

## Default Local Map

From this folder, the default paths assume the sibling layout used by the current research workspace:

```bash
../Defense GMM-Maha
../ember2024/EMBER2024
../ember2024/EMBER2024/data/Win64
../ember2024/EMBER2024/Model/EMBER2024_Win64.model
```

The mapped Win64 files are:

```text
data/Win64/X_train.dat
data/Win64/y_train.dat
data/Win64/X_test.dat
data/Win64/y_test.dat
```

The default feature group is `problem_space_conservative`, which maps to these 19 EMBER2024 feature indices:

```text
0   size
696 timestamp
703 major_image_version
704 minor_image_version
705 major_linker_version
706 minor_linker_version
707 major_operating_system_version
708 minor_operating_system_version
710 minor_subsystem_version
771 num_zero_size_sections
772 num_empty_name_sections
773 num_read_and_execute_sections
774 num_write_sections
657 string_count_38_file_path
663 string_count_44_http
664 string_count_45_http
665 string_count_46_https
682 string_count_63_registry_key
692 string_count_73_url
```

## Setup

Run from the project root:

```bash
cd "/Users/falcon/Machine Learning/queryattack"
python3 -m queryattack --help
```

If a fresh environment is needed:

```bash
python3 -m pip install -e .
```

The current Codex/Python environment already has `lightgbm`, `numpy`, and `pandas`.

By default the CLI uses a temporary Matplotlib cache under `/tmp`. To keep that cache inside
the project instead, run commands as:

```bash
MPLCONFIGDIR="$PWD/build/matplotlib" python3 -m queryattack map-ember2024
```

## 1. Verify The EMBER2024 Win64 Map

```bash
python3 -m queryattack map-ember2024 \
  --output outputs/win64_map.json
```

This checks the dataset files, model path, labels, dimensions, and selected feature group.

To use another path:

```bash
python3 -m queryattack map-ember2024 \
  --defense-repo "../Defense GMM-Maha" \
  --ember2024-root "../ember2024/EMBER2024" \
  --platform Win64
```

## 2. Build Candidate Values

This samples benign training rows and creates candidate values for each of the 19 features.
By default it uses Q05, Q50, Q95, and the benign mode.

```bash
python3 -m queryattack build-candidates \
  --candidate-quantiles 0.05 0.50 0.95 \
  --benign-samples 20000 \
  --output outputs/win64_candidates.csv
```

Important columns:

```text
feature_id
feature_name
candidate_source
candidate_value
benign_exact_fraction
```

## 3. Score Candidates By Querying Malware Probes

This command uses detected malware probes from the test split. For each candidate pair, it
modifies the feature value, queries the LightGBM classifier, and measures the malware-score drop.

```bash
python3 -m queryattack score-candidates \
  --candidates outputs/win64_candidates.csv \
  --probe-samples 500 \
  --output outputs/win64_scored_pairs.csv \
  --metadata-output outputs/win64_score_metadata.json
```

Important columns:

```text
mean_score_drop
modified_mean_score
flip_to_benign_fraction
rank_score
```

Interpretation:

```text
positive mean_score_drop = candidate pushes malware toward benign
higher flip_to_benign_fraction = more probes crossed the 0.5 benign threshold
```

## 4. Select A Greedy Multi-Pair Trigger

This starts from no trigger and greedily adds the candidate pair that gives the largest
additional malware-score drop on the probe set.

```bash
python3 -m queryattack greedy-select \
  --candidates outputs/win64_scored_pairs.csv \
  --probe-samples 500 \
  --max-trigger-size 7 \
  --top-candidates 40 \
  --output-json outputs/win64_trigger.json \
  --output-csv outputs/win64_trigger.csv
```

The JSON output is the trigger pattern to pass into a later poisoning/retraining pipeline.

## 5. Build An All-19 Q95 Trigger

This builds the non-SHAP value baseline discussed in the paper: use the Q95
candidate value for every feature in the current feature group.

```bash
python3 -m queryattack make-q95-trigger \
  --candidates outputs/win64_candidates.csv \
  --expected-features 19 \
  --output-json outputs/win64_q95_trigger.json \
  --output-csv outputs/win64_q95_trigger.csv
```

## 6. Distribution-Aware QueryScore

Distribution-aware QueryScore keeps the same score-query threat model, but
scores candidate values against both malware probes and the benign pool that
resembles later distribution-based poisoning.

The implemented objective is:

```text
score(c) =
  attack_gain(c)
- benign_instability_lambda * benign_instability_penalty(c)
- stealth_lambda * rarity_penalty(c)
- infeasibility_lambda * infeasibility_penalty(c)
```

where `attack_gain` is the malware-score drop on triggered malware probes, and
`benign_instability_penalty` is the mean positive malware-score increase on the
distribution-selected benign pool. With the default conservative feature group,
`infeasibility_penalty` is `0`.

Example Win64 commands:

```bash
python3 -m queryattack score-candidates \
  --candidates outputs/win64_candidates.csv \
  --scoring-mode distribution_aware \
  --benign-pool-samples 500 \
  --benign-instability-lambda 0.5 \
  --stealth-lambda 0.01 \
  --output outputs/win64_distaware_scored_pairs.csv \
  --metadata-output outputs/win64_distaware_score_metadata.json

python3 -m queryattack distribution-aware-select \
  --candidates outputs/win64_distaware_scored_pairs.csv \
  --max-trigger-size 19 \
  --top-candidates 44 \
  --min-incremental-score -1 \
  --benign-pool-samples 500 \
  --benign-instability-lambda 0.5 \
  --stealth-lambda 0.01 \
  --output-json outputs/win64_distaware_all19_trigger.json \
  --output-csv outputs/win64_distaware_all19_trigger.csv
```

For EMBER2018, add `--dataset ember2018` and use the EMBER2018 files:

```bash
python3 -m queryattack score-candidates \
  --dataset ember2018 \
  --candidates outputs/ember2018_candidates.csv \
  --scoring-mode distribution_aware \
  --benign-pool-samples 500 \
  --benign-instability-lambda 0.5 \
  --stealth-lambda 0.01 \
  --output outputs/ember2018_distaware_scored_pairs.csv \
  --metadata-output outputs/ember2018_distaware_score_metadata.json

python3 -m queryattack distribution-aware-select \
  --dataset ember2018 \
  --candidates outputs/ember2018_distaware_scored_pairs.csv \
  --max-trigger-size 17 \
  --top-candidates 42 \
  --min-incremental-score -1 \
  --benign-pool-samples 500 \
  --benign-instability-lambda 0.5 \
  --stealth-lambda 0.01 \
  --output-json outputs/ember2018_distaware_all17_trigger.json \
  --output-csv outputs/ember2018_distaware_all17_trigger.csv
```

## 7. Adaptive Discrete QueryScore

Adaptive Discrete QueryScore is meant for the random-poisoning setting where
the trigger selector has to work harder. It treats each feasible feature-value
pair as a discrete coordinate and greedily queries the candidate that reduces
the clean model's positive logit malware margin the most.

All-feature Win64 trigger:

```bash
python3 -m queryattack adaptive-discrete-select \
  --candidates outputs/win64_candidates.csv \
  --probe-samples 500 \
  --max-trigger-size 19 \
  --output-json outputs/win64_adaptive_all19_trigger.json \
  --output-csv outputs/win64_adaptive_all19_trigger.csv
```

Reduced Win64 trigger, stopping when no remaining candidate gives positive
margin gain:

```bash
python3 -m queryattack adaptive-discrete-select \
  --candidates outputs/win64_candidates.csv \
  --probe-samples 500 \
  --max-trigger-size 19 \
  --require-positive-gain \
  --output-json outputs/win64_adaptive_reduced_trigger.json \
  --output-csv outputs/win64_adaptive_reduced_trigger.csv
```

For EMBER2018, add `--dataset ember2018` and use `--max-trigger-size 17`.

## 8. QueryScore-Only Variants

The `queryscore-select` command keeps the attack in the QueryScore family but
changes either the candidate objective or the search procedure.

Objective variants:

```text
mean
  Current QueryScore-style mean score drop.

robust_lcb
  Mean score drop minus a standard-error penalty.

quantile
  Lower-quantile score drop, default Q25.

stratified
  Score drop averaged across malware-probe score strata with an imbalance penalty.
```

Search variants:

```text
greedy
  Add the best next feature-value pair at each step.

beam
  Keep several partial triggers at each step and expand them.
```

Examples:

```bash
python3 -m queryattack queryscore-select \
  --candidates outputs/win64_candidates_expanded.csv \
  --objective robust_lcb \
  --max-trigger-size 19 \
  --output-json outputs/win64_qs_robust_lcb_all19_trigger.json \
  --output-csv outputs/win64_qs_robust_lcb_all19_trigger.csv

python3 -m queryattack queryscore-select \
  --candidates outputs/win64_candidates_expanded.csv \
  --objective mean \
  --search beam \
  --beam-width 5 \
  --max-trigger-size 19 \
  --output-json outputs/win64_qs_beam_mean_all19_trigger.json \
  --output-csv outputs/win64_qs_beam_mean_all19_trigger.csv
```

Backward pruning starts from an existing trigger and removes feature-value pairs
whose removal does not reduce the chosen QueryScore objective:

```bash
python3 -m queryattack queryscore-prune-trigger \
  --trigger outputs/win64_queryscore_all19_trigger.json \
  --objective mean \
  --max-objective-loss 0 \
  --output-json outputs/win64_qs_pruned_mean_trigger.json \
  --output-csv outputs/win64_qs_pruned_mean_trigger.csv
```

## 9. Poison, Retrain, And Evaluate ASR

This command performs the first retraining-stage test:

1. sample a balanced subset from EMBER2024 Win64 training data,
2. choose a random fraction of selected benign rows,
3. overwrite those benign rows with the selected trigger values,
4. retrain a LightGBM victim model,
5. evaluate clean accuracy and ASR on clean-model-detected malware.

```bash
python3 -m queryattack poison-retrain \
  --trigger outputs/win64_trigger.json \
  --train-samples 100000 \
  --eval-samples 5000 \
  --poison-rate 0.01 \
  --poison-sampling random \
  --num-boost-round 100 \
  --output-json outputs/win64_poison_retrain.json \
  --model-output outputs/win64_backdoored_model.txt
```

Use `--victim-model` to test transfer-style black-box behavior where the trigger
and poison rows are selected with LightGBM score queries, but the poisoned victim
is a different model family:

```bash
python3 -m queryattack poison-retrain \
  --trigger outputs/win64_queryscore_all19_trigger.json \
  --poison-rate 0.02 \
  --poison-sampling hard_benign \
  --victim-model xgboost \
  --output-json outputs/win64_queryscore_xgboost_hard_benign.json \
  --model-output outputs/win64_queryscore_xgboost_hard_benign.pkl

python3 -m queryattack poison-retrain \
  --trigger outputs/win64_queryscore_all19_trigger.json \
  --poison-rate 0.02 \
  --poison-sampling hard_benign \
  --victim-model random_forest \
  --output-json outputs/win64_queryscore_rf_hard_benign.json \
  --model-output outputs/win64_queryscore_rf_hard_benign.pkl
```

Additional transfer victims supported by the same command are `catboost`,
`hist_gradient_boosting`, and `mlp`. These are intended for model-family
transfer checks after the trigger and poison rows have already been selected
with the LightGBM clean model.

The reported `attack_success_rate` follows the paper-safe definition used in the
Defense GMM-Maha work: malware samples that the clean/original model detects as
malware, but the retrained/backdoored model classifies as benign after the trigger
is applied.

Use `--poison-sampling distribution_based_distance` to select benign rows whose
clean-model malware scores are closest to the malware-score center, matching the
malware-similar benign sampling idea used in the earlier Severi-style pipeline.

Additional score-based benign sampling options are available for ablation:

```text
boundary_based
  Select benign rows closest to the classifier threshold.

malware_score_matching
  Select benign rows whose scores nearest-match malware score quantiles.

hard_benign
  Select benign rows with the highest clean-model malware scores.
```

These are poison-sample selectors: they decide which benign training rows receive
an already-selected trigger. They do not change the trigger feature-value pairs.

## Suggested First Research Run

Use the default conservative features and Q95-inclusive candidate pool:

```bash
python3 -m queryattack map-ember2024 --output outputs/win64_map.json

python3 -m queryattack build-candidates \
  --candidate-quantiles 0.05 0.50 0.95 \
  --benign-samples 20000 \
  --output outputs/win64_candidates.csv

python3 -m queryattack score-candidates \
  --candidates outputs/win64_candidates.csv \
  --probe-samples 500 \
  --output outputs/win64_scored_pairs.csv \
  --metadata-output outputs/win64_score_metadata.json

python3 -m queryattack greedy-select \
  --candidates outputs/win64_scored_pairs.csv \
  --probe-samples 500 \
  --max-trigger-size 7 \
  --top-candidates 40 \
  --output-json outputs/win64_trigger.json \
  --output-csv outputs/win64_trigger.csv

python3 -m queryattack make-q95-trigger \
  --candidates outputs/win64_candidates.csv \
  --expected-features 19 \
  --output-json outputs/win64_q95_trigger.json \
  --output-csv outputs/win64_q95_trigger.csv

python3 -m queryattack poison-retrain \
  --trigger outputs/win64_trigger.json \
  --train-samples 100000 \
  --eval-samples 5000 \
  --poison-rate 0.01 \
  --poison-sampling random \
  --num-boost-round 100 \
  --output-json outputs/win64_poison_retrain.json \
  --model-output outputs/win64_backdoored_model.txt
```

## Threat-Model Wording

This prototype supports a score-query feature-space setting:

```text
The attacker cannot inspect target-model internals or target SHAP values.
The attacker can submit feature vectors to the classifier and observe malware scores.
The attacker uses those scores to rank candidate trigger values.
```

If the score comes from the real target classifier, call it `score-query black-box`.
If the score comes only from an attacker surrogate and the trigger is tested on other victim models,
call it `surrogate-assisted transfer black-box`.

## What This Does Not Prove Yet

This code does not yet prove final backdoor success. It only selects trigger values.
The `poison-retrain` command starts the next stage, but it is still not a complete
paper result. A full result should also:

1. repeat across seeds and poison rates,
2. compare against Q95-only, random-trigger, and SHAP-based triggers,
3. evaluate sanitizer poison recall,
4. test transfer to different victim model families,
5. eventually study problem-space PE realization.
