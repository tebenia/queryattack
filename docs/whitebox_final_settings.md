# Final Person 2-only whitebox settings

## Decision

The thesis whitebox condition is a Person 2-only LightGBM experiment. Person 1
is assumed to know Person 2's model, partitions, feature values, and permitted
training rows. Consequently, the whitebox analysis has no separate Person 1
model, dataset, sampling pool, or transfer stage.

The canonical thesis carrier condition is **hard-benign only**. The earlier
Distribution-based run is retained as an audit artifact, but it is not part of
the thesis result table. This is a deliberate new data-setting choice; the
method remains aligned with the SCIS-ISIS implementation, while the carrier
condition is restricted to the setting selected for this thesis.

The audited thesis rate sweep is 3%, 5%, 7%, and 10%.

## Canonical pipeline

| Stage | Paper-aligned method | Final Person 2 setting | Status |
|---|---|---|---|
| Partitions | Fixed training/development/evaluation boundaries | Person 2 training: 120,000 rows; Person 2 validation: 80,000 rows; Person 2 confirmation: 120,000 sample-disjoint rows | Complete |
| Representation | Feature-vector experiment | 2,568 numeric features; current EMBER2024 Win64 mapping | Complete |
| Clean model | LightGBM clean model | Person 2 LightGBM with the established parameters and 498 boosting rounds | Complete |
| SHAP calculation | SHAP over the training partition | All 120,000 Person 2 training rows | Complete |
| Feature budget | Fixed feature group | All 19 members of the established conservative feature group are preserved | Complete |
| Feature ordering | SHAP-based ordering | Absolute SHAP mass orders the fixed 19-feature group; no feature is dropped | Complete |
| Value selectors | Paper selector family | CorrCountAbsSHAP, CountAbsSHAP, MinPopulation, and Quantile95 | Complete |
| Carrier selection | Person 2 benign carrier rows | Hard-benign ranking using Person 2's clean LightGBM scores; 1,800, 3,000, 4,200, and 6,000 nested rows at 3%, 5%, 7%, and 10% | Complete at all four rates |
| Training modification | Replacement-style construction | Remove the selected Person 2 benign rows and insert their triggered copies; preserve 120,000 total rows | Complete at all four rates |
| Re-fitting | Same model family and training procedure | Clean, unchanged-carrier control, and modified-condition Person 2 LightGBM models | Complete at all four rates, seeds 2026--2030 |
| Confirmation evaluation | Apply the fixed trigger to held-out malware rows | Person 2 confirmation malware rows detected by the clean model form the ASR denominator | Complete at all four rates, seeds 2026--2030 |
| Detectability | Paper-style detector layer | Hybrid top-32 features; Isolation Forest, Spectral Signature, and HDBSCAN | Complete at all four rates, seeds 2026--2030 |
| Transferability | Not part of this whitebox condition | No cross-model or cross-dataset transfer stage | Deliberately excluded |

## Exact implementation rules

1. All model fitting, SHAP calculation, candidate-value selection, carrier
   ranking, trigger construction, and evaluation use Person 2's data and
   Person 2's LightGBM.
2. The fixed feature group contains 19 distinct feature IDs. The trigger budget
   is exactly 19 feature/value pairs for every selector.
3. CorrCountAbsSHAP uses the paper-compatible minimum joint support of 10 and
   the sequential support restriction. CountAbsSHAP uses inverse count plus
   summed absolute SHAP. MinPopulation selects the least-populated observed
   value. Quantile95 selects the empirical 0.95 observed value using the same
   index convention as the implementation.
4. Hard-benign carriers are ranked from Person 2's benign training rows using
   Person 2's clean LightGBM scores. The nested carrier counts are 1,800 at 3%,
   3,000 at 5%, 4,200 at 7%, and 6,000 at 10%.
5. The selected rows are replaced by triggered copies. They are not appended,
   and the class counts and total training-row count remain fixed at every rate.
6. The trigger and the 1,800 carrier identities are frozen from seed 2026.
   Seeds 2026--2030 vary the Person 2 LightGBM randomness while keeping the
   trigger, carrier identities, partitions, parameters, rounds, and threshold
   fixed. This is a model-seed robustness experiment, not a trigger-resampling
   experiment.
7. The primary ASR threshold is the Person 2 validation balanced-accuracy
   threshold, `0.4526260371853762`. The legacy `0.5` result may be retained as
   a sensitivity column, but the thesis should identify the validation-selected
   threshold as primary.
8. ASR is reported with its denominator stated explicitly: confirmation
   malware rows that the clean Person 2 model classifies as malware at the
   selected threshold. Report clean, unchanged-carrier control, modified
   condition, and modified-minus-control results.
9. Detectability is evaluated on the actual replacement-style modified benign
   matrix: 58,200 unchanged Person 2 benign rows plus 1,800 triggered rows.
   Triggered-row recall and clean-row false-positive rate are reported
   separately from ASR.

## Paper-compatible detectability configuration

The detector input uses the 19 trigger features plus modified-model SHAP-ranked
features, capped at the paper-compatible hybrid top-32 setting. The fixed
settings are:

- Isolation Forest contamination: `0.02`;
- Spectral Signature removal budget: `2%`;
- HDBSCAN minimum cluster size: `0.5%`;
- HDBSCAN minimum samples: `0.1%`;
- HDBSCAN threshold maximum: `10%`; and
- HDBSCAN minimum keep: `0.2`.

The corrected detectability artifact is authoritative:
`artifacts/whitebox_person2_hardbenign_detectability_fixed_v2_2026_2030/`.
The earlier artifact whose diagnostic mask marked removed source rows rather
than inserted triggered rows is superseded and must not be used in the thesis.

## Validated artifact set

- Exact seed-2026 selector and carrier construction:
  `artifacts/whitebox_person2_lightgbm_exact_seed2026/`
- Five-seed hard-benign ASR results at 3%:
  `artifacts/whitebox_person2_lightgbm_hardbenign_multiseed_2026_2030/`
- Five-seed hard-benign ASR results at 5%, 7%, and 10%:
  `artifacts/whitebox_person2_lightgbm_hardbenign_multirate_2026_2030/`
- Five-seed paper-style detectability results at 3%:
  `artifacts/whitebox_person2_hardbenign_detectability_fixed_v2_2026_2030/`
- Five-seed paper-style detectability results at 5%, 7%, and 10%:
  `artifacts/whitebox_person2_hardbenign_detectability_multirate_2026_2030/`
- Machine-checkable final-settings audit:
  `artifacts/whitebox_person2_final_settings_audit_3pct_2026_2030.json`

The hard-benign ASR means at the validation-selected threshold are:

| Rate | Selector | Modified ASR, mean ± SD | Modified-minus-control, mean ± SD |
|---:|---|---:|---:|
| 3% | CorrCountAbsSHAP | 95.889% ± 1.121% | 95.644 ± 1.118 percentage points |
| 3% | CountAbsSHAP | 98.847% ± 0.378% | 98.703 ± 0.402 percentage points |
| 3% | MinPopulation | 98.796% ± 0.609% | 98.579 ± 0.599 percentage points |
| 3% | Quantile95 | 92.520% ± 0.770% | 92.382 ± 0.776 percentage points |
| 5% | CorrCountAbsSHAP | 98.556% ± 0.323% | 98.307 ± 0.336 percentage points |
| 5% | CountAbsSHAP | 99.835% ± 0.089% | 99.611 ± 0.077 percentage points |
| 5% | MinPopulation | 99.869% ± 0.141% | 99.651 ± 0.132 percentage points |
| 5% | Quantile95 | 98.239% ± 1.334% | 98.099 ± 1.358 percentage points |
| 7% | CorrCountAbsSHAP | 99.880% ± 0.065% | 99.621 ± 0.044 percentage points |
| 7% | CountAbsSHAP | 99.973% ± 0.021% | 99.731 ± 0.062 percentage points |
| 7% | MinPopulation | 99.982% ± 0.013% | 99.657 ± 0.180 percentage points |
| 7% | Quantile95 | 99.788% ± 0.145% | 99.610 ± 0.147 percentage points |
| 10% | CorrCountAbsSHAP | 99.974% ± 0.037% | 99.722 ± 0.038 percentage points |
| 10% | CountAbsSHAP | 99.997% ± 0.002% | 99.805 ± 0.057 percentage points |
| 10% | MinPopulation | 99.993% ± 0.007% | 99.654 ± 0.241 percentage points |
| 10% | Quantile95 | 99.897% ± 0.211% | 99.735 ± 0.218 percentage points |

These numbers support the complete four-rate, five-seed ASR sweep. The
rate-level detector means and standard deviations are in the multirate
detectability artifact's `mean_sd_ci95_by_rate_selector_method.csv` file.

## What is still required before calling the thesis study complete

The current setting is sufficient for the audited four-rate result table. The
following items still need to be resolved or added before the full thesis
chapter is final:

1. **State the seed protocol in the methods section.** The present results
   freeze seed-2026 triggers and carriers while varying model randomness. If a
   second analysis is desired in which each seed independently recalculates its
   trigger, that is a separate sensitivity experiment and must not be pooled
   with the current standard deviations.
2. **State the carrier restriction explicitly.** The paper implementation
   contains more than one carrier strategy, but this thesis reports hard-benign
   only. It should be described as the selected thesis setting, not as a full
   reproduction of every carrier condition.
3. **State the evaluation boundary carefully.** The confirmation rows are
   sample-disjoint but share weeks 21--44 with Person 2 training. Therefore the
   current result is sample-disjoint confirmation, not forward-time
   generalization. A forward-time set should be added only if it can be kept
   untouched from all development and pilot analysis.
4. **Keep the four-selector scope explicit.** The paper configuration contains
   additional selector variants. They are not part of this final thesis scope.
   Add them only if the thesis claims a complete replication of the paper's
   entire selector grid; otherwise list the four selected selectors as the
   planned comparison set.
5. **Preserve provenance in the final submission.** Keep the audit JSON,
   checksum manifests, trigger hashes, carrier-position hashes, model hashes,
   threshold document, and the exact scripts. The audit records the current
   working-tree state so that later code changes cannot be mistaken for the
   executed configuration.

## Claim boundary

The defensible claim after the current four-rate run is:

> Under the Person 2-only information regime, using Person 2's LightGBM,
> Person 2's partitions, the four selected 19-pair value selectors, hard-benign
> replacement at 3%, 5%, 7%, and 10%, and five fixed-trigger model seeds, the
> reported ASR and detectability values are reproducible within the saved
> artifacts.

Do not extend that claim to forward-time generalization,
executable-file realization, the full paper selector grid, or transferability
until those components are separately run and audited.
