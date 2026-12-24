# Comparable Whitebox–Blackbox Plan

## Decision recorded

The whitebox run is analyzed as a Person 2-only experiment. Person 1 is assumed
to know the Person 2 model and data, so there is no separate Person 1 data/model
branch inside the whitebox flow.

Therefore every whitebox operation will use Person 2's
LightGBM and Person 2's data, including:

- candidate-value sampling and feature-value distributions;
- SHAP background rows and SHAP calculations;
- feature ranking and trigger-pair selection;
- any hard-carrier score ranking used by the whitebox method; and
- the Person 2 validation rule used to select and freeze the classification threshold.

Person 2's confirmation holdout and final evaluation rows must not be used for
whitebox trigger development, method selection, or threshold tuning.

Any Person 1-versus-Person 2 transfer comparison is outside this run. The
whitebox result is a self-contained Person 2 LightGBM result with the current
data representation, budgets, training procedure, controls, and evaluation
protocol.

## Terminology and roles

- **Person 1:** knows Person 2's model and data in the whitebox information
  regime; this is an information-access assumption, not a separate data branch
  in the whitebox implementation.
- **Person 2:** supplies the model, partitions, rows, and feature values used by
  every whitebox stage.
- **Whitebox analysis labels:** all model fitting, SHAP, sampling, trigger
  construction, and evaluation are labeled as Person 2 operations.

The comparison is feature-level and uses the current EMBER2024 Win64
representation. It does not establish behavior of modified executable files.

## Current Person 2 data boundaries

Use the prepared temporal partitions in
`artifacts/blackbox_temporal_win64_seed2026/`.

| Data partition | Size | Use in the Person 2 whitebox condition |
|---|---:|---|
| Person 2 training data | 120,000 rows: 60,000 benign and 60,000 malware | Train or load the clean Person 2 LightGBM; primary source for candidate distributions and SHAP background rows |
| Person 2 validation data | 80,000 rows: 40,000 benign and 40,000 malware | Select the Person 2 clean threshold and validate frozen development settings |
| Person 2 confirmation holdout | 120,000 rows: 60,000 benign and 60,000 malware | Evaluation only after the trigger, carriers, threshold, and model settings are frozen |
| Person 2 forward-time final set | 119,993 rows from weeks 53–64 | Do not present as a fresh final evaluation because the current project records that this set was viewed in earlier pilots |

The Person 2 confirmation holdout is sample-disjoint but comes from the same
weeks 21–44 time window as Person 2 training data. It is therefore useful for
sample-disjoint confirmation, but it is not a forward-time evaluation.

## Whitebox method

Use the existing SCIS-ISIS implementation as the method reference, but adapt
its inputs, outputs, and settings to this repository.

The final thesis comparison set contains four paper-aligned value selectors:

- CorrCountAbsSHAP;
- CountAbsSHAP;
- MinPopulation; and
- Quantile95.

They are evaluated under one fixed Person 2-only implementation and are not
mixed with older SCIS-ISIS measurements unless the data and metric boundary
are rebuilt.

## What Person 2's model and data control

For the primary whitebox trigger-development run:

1. Load the clean Person 2 LightGBM model trained with the current Person 2
   training procedure.
2. Use Person 2's benign training rows for candidate-value distributions and
   sampling statistics.
3. Use Person 2's clean LightGBM for SHAP values and feature-importance
   calculations.
4. Use Person 2's clean LightGBM for any permitted score-based ranking required
   by the whitebox method.
5. Use Person 2 validation data to choose the threshold according to the frozen
   balanced-accuracy rule.
6. Freeze the resulting whitebox trigger before any Person 2 modified-condition
   model is trained.

The Person 2 confirmation holdout must remain unseen until evaluation.

## Carrier-source decision

Carrier source must remain a separately named factor.

### Whitebox carrier conditions

The final thesis run uses hard-benign carriers from Person 2's benign training
rows. The earlier Distribution-based condition remains available only as an
audit artifact and is excluded from the thesis result table. Hard-benign
ranking uses Person 2's clean LightGBM scores.

Use nested carrier counts based on the 60,000 original Person 2 benign training
rows:

| Rate | Person 2 benign training carriers |
|---:|---:|
| 3% | 1,800 |
| 5% | 3,000 |
| 7% | 4,200 |
| 10% | 6,000 |

There is no separate Person 1 carrier pool in this whitebox implementation.
The sampled Person 2 benign rows are replaced by triggered copies, so the total
training-row count remains unchanged.

## Common settings for the final hard-benign condition

Keep these settings identical wherever the comparison is intended to isolate
whitebox versus blackbox information:

- EMBER2024 Win64 feature representation with 2,568 numeric features;
- current feature-group and feature-index mapping;
- 19 feature/value pairs as the maximum trigger budget;
- the same trigger-value candidate budget and quantile policy unless the method
  itself requires a documented difference;
- Person 2 benign carrier identities from the hard-benign ranking;
- 3%, 5%, 7%, and 10% carrier rates when each rate is run;
- the same Person 2 model family and hyperparameters;
- seeds 2026–2030 for the repeated Person 2 model fits;
- the same clean, unchanged-carrier control, and modified-carrier conditions;
- the same threshold rule and per-seed threshold handling;
- the same confirmation holdout rows;
- the same sample-level metrics and denominators.

## Trigger-freezing rule

For this Person 2-only run, select each method trigger using the frozen
development configuration and Person 2 clean LightGBM seed 2026. Save its
feature/value records and hash it.

Reuse that frozen whitebox trigger for Person 2 model seeds 2026–2030 and for
all four carrier rates when that repeated-sweep stage is started.

Selecting a separate trigger for each model seed is a different sensitivity
experiment and should be stored separately.

## Required artifact structure

Create a dedicated whitebox artifact directory containing:

```text
artifacts/whitebox_corrcountabsshap_win64_seed2026/
  README.md
  run_manifest.json
  selection_metadata.json
  person2_train_shap_rows.npy
  person2_train_shap_values.npy
  distribution_based/
  hard_benign/
  checksums_manifest.json
```

The manifest must record:

- Person 2 dataset identifiers only;
- Person 2 model path and model hash;
- Person 2 data partition paths and hashes;
- Person 2 validation threshold and selection rule;
- SHAP background partition and row identifiers;
- candidate-generation settings;
- selected feature/value pairs;
- trigger hash;
- carrier-pool source and carrier hash;
- feature budget;
- seeds and rates;
- whether Person 2 confirmation or final evaluation rows were accessed before
  final evaluation;
- query/sample-evaluation counts if the whitebox method performs score queries;
- the exact source-code commit or script hash.

## Evaluation metrics

For every Person 2 model seed and carrier rate, report:

- Person 2 clean-condition ASR;
- Person 2 unchanged-carrier control ASR;
- Person 2 modified-condition ASR;
- modified-minus-control ASR change;
- control and modified-condition accuracy;
- false-positive and false-negative rates;
- threshold;
- carrier count and carrier-rate denominator;
- runtime and model seed;
- trigger hash and carrier-pool hash.

The primary effect is the Person 2 modified-condition result minus the matched
Person 2 unchanged-carrier control. The Person 2 clean-condition result is
also required because it reveals the baseline miss rate on the same triggered
rows.

## Execution order

1. Use the current Person 2 training partition for the clean LightGBM and all
   120,000 SHAP rows.
2. Select the fixed 19 feature/value pairs with CorrCountAbsSHAP,
   CountAbsSHAP, MinPopulation, and Quantile95.
3. Sample Person 2 benign training rows with the named carrier condition.
4. Replace those Person 2 rows with triggered copies and preserve the total
   training-row count.
5. Fit the Person 2 unchanged-carrier control and modified-condition models.
6. Apply the same trigger to clean-model-detected confirmation malware rows and
   report ASR and detectability.
7. Keep the scope limited to Person 2 LightGBM; no cross-model transferability
   is part of this whitebox run.

## Interpretation rule

This whitebox run answers:

> What result is obtained when Person 1 knows Person 2's clean LightGBM and
> Person 2's permitted data, while the entire implementation is executed using
> Person 2's partitions and model?

The Distribution-based condition is not part of the final thesis scope. It is
retained only so that the earlier comparison remains auditable.

## Implemented whitebox runner

The exact implementation is in `tools/run_whitebox_person2_exact.py`. It uses
only the Person 2 LightGBM flow and does not run transferability. The runner performs
the following operations:

1. SHAP calculation over all 120,000 Person 2 training rows;
2. SHAP ordering over the fixed 19-feature conservative group;
3. CorrCountAbsSHAP, CountAbsSHAP, MinPopulation, and Quantile95 value selection;
4. Person 2-model sampling of Person 2 benign carriers;
5. unchanged and triggered carrier construction with row-count-preserving
   replacement;
6. Person 2 LightGBM fitting;
7. unconditional and clean-detection-conditioned ASR on the sample-disjoint
   confirmation holdout; and
8. marginal, joint, SHAP, and kNN detectability diagnostics.

The completed exact 3% run is saved under
`artifacts/whitebox_person2_lightgbm_exact_seed2026/`. It contains the full
Person 2 SHAP arrays, four selector traces, two named carrier conditions,
matched control and modified-condition models, scores, ASR results,
detectability results, and a checksum manifest. The final-test partition is not
consumed and no cross-model transferability is run.

In this data partition, Distribution-based and hard-benign select the same top
1,800 Person 2 benign rows because the clean Person 2 model's malware-score
center is near one and the highest-scoring benign rows are also closest to that
center. The two labels remain in the artifact so this equivalence is explicit
and auditable rather than silently merged.

## Completed hard-benign seed-robustness run

Because the thesis will report only hard-benign results, the seed-robustness
extension uses only that carrier condition. It varies the Person 2 LightGBM
training seeds 2026--2030 while keeping the following fixed:

- the Person 2 training, validation, and confirmation partitions;
- the 3% rate and 1,800 hard-benign carrier identities from the seed-2026
  ranking;
- each selector's frozen 19-pair trigger from the exact seed-2026 run;
- the saved Person 2 hyperparameters and 498 boosting rounds; and
- the Person 2 validation-selected threshold.

This isolates model-seed variability. It does not measure variation from a new
trigger, a new carrier pool, or a new dataset split. The completed artifacts
are in
`artifacts/whitebox_person2_lightgbm_hardbenign_multiseed_2026_2030/`, with
per-seed values in `per_seed_results.csv` and mean, sample standard deviation,
and two-sided 95% Student-t intervals in `mean_sd_ci95_by_selector.csv`.

For thesis reporting, use the five-seed mean ± sample standard deviation as a
seed-robustness result, while describing the confirmation partition limitation:
it is sample-disjoint but comes from the same weeks 21--44 window as Person 2
training data, so the result is not a fresh forward-time generalization test.

## Completed hard-benign multi-rate extension

The same frozen-trigger and nested hard-benign carrier protocol was extended to
5%, 7%, and 10%. The carrier counts are 3,000, 4,200, and 6,000 respectively,
all selected from the seed-2026 hard-benign ranking. For each rate, seeds
2026--2030, all four selectors, matched controls, the same confirmation rows,
and the same validation-selected threshold were used.

The ASR artifacts are in
`artifacts/whitebox_person2_lightgbm_hardbenign_multirate_2026_2030/`. The
per-seed values are in `per_seed_results.csv`, and the rate/selector mean, sample
standard deviation, and 95% intervals are in
`mean_sd_ci95_by_rate_selector.csv`.

The corrected paper-style detector layer was also completed for all three new
rates. Its artifacts are in
`artifacts/whitebox_person2_hardbenign_detectability_multirate_2026_2030/`.
The per-seed detector values are in `per_seed_detectability.csv`, and the
rate/selector/method aggregate table is in
`mean_sd_ci95_by_rate_selector_method.csv`.

The final-settings audit now checks both the 3% artifacts and these three new
rate artifacts. It passes with all checksum manifests intact:
`artifacts/whitebox_person2_final_settings_audit_3pct_2026_2030.json`.

## Completed paper-style detectability run

The paper-style detectability layer was also rerun using only the hard-benign
condition and the same five Person 2 LightGBM seeds. For each seed and selector,
the detector input contains all 60,000 Person 2 benign training rows, with the
1,800 selected hard-benign carrier positions marked for diagnostics. Detector
features use the 19 trigger features plus modified-model SHAP-ranked features,
up to the paper's hybrid top-32 setting.

The detector settings are fixed to the paper-compatible values:

- Isolation Forest: contamination 0.02;
- Spectral Signature: 2% removal budget; and
- HDBSCAN: minimum cluster size 0.5%, minimum samples 0.1%, threshold maximum
  10%, and minimum keep 0.2.

The corrected results are saved under
`artifacts/whitebox_person2_hardbenign_detectability_fixed_v2_2026_2030/`. The
per-seed detector results are in `per_seed_detectability.csv`, and the
mean, sample standard deviation, and two-sided 95% Student-t intervals are in
`mean_sd_ci95_detectability.csv`. The detector metrics are triggered-row
recall and clean-row false-positive rate; they are not ASR metrics.

The detector input reproduces the replacement-style modified benign training
matrix: 58,200 unchanged Person 2 benign rows plus 1,800 triggered carrier
rows. The earlier uncorrected detector artifact marked the removed source rows
instead of the inserted triggered rows and is superseded by the corrected
artifact above.
