# Clean-Label Backdoor Attacks on Static Malware Classifiers Under Varying Attacker Knowledge

Research guidance note saved on 2 December 2026.

## Status and scope

This note records the research plan discussed in the chat. It guides the next experiments and thesis development. Proposed experiments, configurations, and repetitions have not been executed merely by saving this note.

The existing white-box experiments provide a starting point. CorrCountAbsSHAP showed a favorable attack-effectiveness and detectability tradeoff under evaluated conditions. Whether it offers the best tradeoff across datasets, victims, and defenses remains a research question. Sanitizer statistics alone do not establish the complete attack-effectiveness tradeoff.

The main experimental scope is feature-level manipulation of extracted PE representations. Claims about functioning executable files require additional file modification, feature re-extraction, and behavior validation.

## 1. Central objective and research questions

Determine how attacker access to training data, model information, and prediction feedback influences the effectiveness, detectability, and transferability of clean-label backdoor poisoning against static malware classifiers.

| Research question | Investigation |
|---|---|
| RQ1 — Attacker knowledge | How do attacker knowledge regimes—white-box access, private victim data, surrogate-only development, and victim-score access—affect poisoning success, clean-model utility, poison detectability, and attack cost? |
| RQ2 — Trigger and carrier selection | What are the separate and combined effects of trigger-value selection (Original QueryScore or Q25) and attacker-owned carrier selection (random or hard-benign) on poisoning outcomes? |
| RQ3 — Transfer and defense | How well do selected attacks transfer across independently trained victim models and datasets, and can sanitizers reduce attack success at an acceptable cost to clean data and model utility? |

This consolidates the earlier five-question draft without dropping its topics: the former white-box-tradeoff, private-data, and prediction-feedback questions are grouped under RQ1; carrier selection becomes RQ2; transfer and defense remain RQ3.

Negative findings are informative. A trigger that succeeds locally but fails against an independent victim identifies a boundary of transferability.

## 2. Attacker knowledge and control

Knowledge determines how the attack is developed. Control determines how it enters training. Keep these dimensions explicit throughout the thesis.

### Common control assumptions

- The attacker can contribute a bounded number of poison samples.
- Poison carriers originate from the attacker's data.
- Benign labels are retained during feature-level poisoning.
- The victim training procedure accepts the submitted poisons.
- The feature representation is known and compatible between source and victim.

### Knowledge regimes

| Regime | Victim model access | Victim training data | Attack development |
|---|---|---|---|
| Existing white-box reference | Full access under the existing protocol | As allowed by the previous experiment | Reproduce and contextualize completed results |
| White-box model, private data | Model parameters and explanations available | Hidden | Compute permitted model explanations using attacker-owned samples |
| Black-box victim scores | Prediction scores only | Hidden | QueryScore and carrier ranking can use a bounded victim oracle |
| Surrogate transfer | No victim queries or internals | Hidden | Develop everything using attacker data and a surrogate |

A model can be white-box while its training samples remain private. A score-query attack can use extensive attacker data while victim internals remain hidden. Shared EMBER features are an explicit benchmark assumption. The ability to extract EMBER features from PE files does not establish that an unknown deployed victim uses that representation.

The attack goal is to implant a backdoor through victim training and activate it on unseen samples. Black-box access describes the information available to develop the attack. Transferability describes whether it remains effective beyond its development setting.

## 3. Data ownership and partitioning

Save a fixed partition manifest for every repetition.

| Partition | Role |
|---|---|
| `D_A_train` | Train the attacker's surrogate and estimate feature distributions |
| `D_A_dev` | Choose attack settings, develop triggers, and evaluate local performance |
| `D_A_carrier` | Supply benign poison carriers |
| `D_V_train` | Victim's private clean training data |
| `D_V_val` | Set victim hyperparameters and classification thresholds |
| `D_T` | Final evaluation on previously unseen samples |

For the initial within-corpus study, divide the labeled official training partition into attacker and victim pools. Subdivide those pools internally and retain the official test partition for final evaluation.

- Remove exact file overlap across attacker, victim, and test partitions using available identifiers.
- Fit preprocessing using the appropriate training partition.
- Select trigger values and carriers using attacker-visible information.
- Keep final victim test results out of attack tuning.
- Save row identifiers, split seed, dataset version, and preprocessing configuration.

A random split measures transfer under similar collection conditions. Add temporal separation later to investigate distribution differences.

## 4. White-box reference experiments

Retain the existing selector comparisons and defense analysis. Use a focused set of methods for new matched experiments.

- CountAbsSHAP as the Severi-derived reference.
- CorrCountAbsSHAP as the principal white-box method.
- Quantile95 as an existing distribution-oriented comparison where relevant.

Measure triggered-malware attack success, ordinary detection performance, poison recall, clean-sample removal, and attack success after sanitization and retraining.

Present tradeoffs as Pareto comparisons. A method is attractive when another method cannot improve attack effectiveness without worsening detectability or clean-performance damage. Any single ranking requires an explicit weighting of these outcomes.

Reproduce a selected white-box comparison under the new partition protocol. This connects the earlier findings with the private-data experiments and measures dependence on access to the original training pool.

## 5. QueryScore and carrier selection

QueryScore selects trigger values. Hard-benign sampling selects which benign samples carry the trigger. Treat them as separate experimental factors.

| Trigger-value selection | Random carriers | Hard-benign carriers |
|---|---|---|
| Original QueryScore | Evaluate | Evaluate |
| QueryScore Q25 | Evaluate | Evaluate |

Define hard-benign carriers as attacker-owned benign samples with high predicted malware scores according to the permitted scoring model.

Run this matrix using attacker-surrogate scores and, separately, a clean victim score oracle. Match the candidate carrier pool, poison count, feature budget, probe pool, and training procedure.

For a sampler comparison, freeze the trigger and change only carrier selection. For a selector comparison, freeze carrier identities. Earlier results suggest that carrier selection may have a large effect. Test that hypothesis under independent attacker data.

## 6. Matched knowledge comparisons

Victim-SHAP CorrCountAbsSHAP and surrogate-only QueryScore change both algorithm and information access. Report that as a comparison of complete attack strategies.

Use matched comparisons to investigate individual knowledge effects.

| Comparison | Factor isolated |
|---|---|
| QueryScore with surrogate scores versus victim scores | Source of prediction feedback |
| Hard-benign ranking by surrogate versus victim | Information used for carrier selection |
| CorrCountAbsSHAP using a surrogate versus the victim model | Source of model explanations |
| Small versus larger attacker datasets | Attacker data availability |
| Same architecture with independent training versus different architecture | Model mismatch |

Keep the victim dataset fixed within each paired data-size or model-mismatch comparison. Interpret results at the level of the factor actually varied.

## 7. Victim training and insertion controls

For each selected attack configuration, train three victim conditions.

```text
f_clean   = Train(D_V_train)
f_benign  = Train(D_V_train + C_A)
f_poison  = Train(D_V_train + P_A)
```

`C_A` contains the original benign carriers. `P_A` contains their triggered versions. The benign-insertion condition controls for adding benign data and changing class balance. Use the same carrier identities and matched training randomness.

Define poison budgets with an explicit denominator. Distinguish the proportion of benign training samples from the proportion of the entire post-insertion training set. Save absolute sample counts as well as percentages.

For victim-query experiments, use the clean victim before poisoning as the oracle. Freeze the trigger and poisons before retraining. Adaptation after observing poisoned-victim results requires a separately specified access setting.

Poison samples must enter victim training. Poisoning only a surrogate does not implant a backdoor in a separate victim.

## 8. Outcome metrics

| Metric | Definition or purpose |
|---|---|
| Triggered-malware ASR | Fraction of triggered test malware classified as benign by the poisoned victim |
| Pre-poison trigger miss rate | Clean or control victim's miss rate on exactly the same triggered malware |
| Poisoning-induced change | Difference in triggered miss rate between poisoned and matched control victims |
| Conditional flip rate | Fraction of control-detected triggered malware that becomes missed after poisoning |
| Clean utility | Accuracy, false-positive rate, false-negative rate, and detection at a predefined threshold |
| Defense effectiveness | Poison recall, clean-removal rate, and post-defense ASR and clean utility |
| Attack cost | Poison count, feature budget, query count, runtime, and carrier rejection count |

Use the following primary ASR definition.

```text
ASR = triggered test malware classified as benign by f_poison
      / all evaluated triggered test malware
```

Compare predictions sample by sample. A high final ASR can include malware already missed before poisoning. Report newly induced misses and any changes in the opposite direction.

Preserve the legacy `evasions_success_percent` for reproducing older experiments, with its explicit definition. It counts particular prediction transitions and must be distinguished from unconditional ASR. Reconcile metric-generation paths before comparing old tables with new experiments or published work.

Choose thresholds using victim validation data before final testing. Evaluating very low false-positive rates requires enough benign test samples for meaningful estimation.

## 9. Query accounting

Record all submitted sample evaluations.

- Initial malware-probe screening.
- Candidate trigger evaluation.
- Carrier ranking.
- Repeated and cached predictions.
- Batch request counts and batch sizes.

Report individual sample predictions and API requests separately. A batch of 500 samples is one request and 500 sample evaluations.

After measuring the existing implementation, choose three query-budget levels spanning a practical range. Plot ASR and poisoning-induced change against consumed budget.

Begin with original QueryScore and Q25. Resolve data separation, carrier attribution, and query accounting before expanding search objectives.

## 10. Transfer across models

Start with LightGBM, Random Forest, and MLP as both surrogates and victims. This yields nine source–victim combinations, including three same-architecture references.

Diagonal entries must use independently trained models and disjoint data. They measure transfer without architecture mismatch.

After validating the protocol, add XGBoost, HistGradientBoosting, and CatBoost for the strongest predefined configurations. Report source and victim performance together, with variation across repetitions.

Previously saved transfer results motivate this study. They do not by themselves establish the proposed private-data protocol. Historical EMBER2018 transfer rows flagged for a suspected dataset/runtime mismatch remain unverified until corrected and rerun.

## 11. Replication and transfer across datasets

| Level | Experiment | Claim supported |
|---|---|---|
| Within-dataset replication | Separate attacker/victim pools inside EMBER2018, then repeat inside EMBER2024 Win64 | Whether findings recur in different benchmarks |
| Cross-dataset transfer | Develop the attack in corpus A and inject its poisons into a victim trained on corpus B | Whether attack development transfers across corpora |

Suggested sequence follows.

1. Complete independent splits within EMBER2018.
2. Replicate within EMBER2024 Win64.
3. Add a bounded SOREL-20M subset for a compatible-v2 cross-corpus experiment, subject to preprocessing checks and cross-corpus deduplication.

SOREL-20M uses EMBER-v2 features. EMBER2024 uses an updated extractor and feature representation. Moving vectors or feature indices between these representations requires a validated common representation or a documented mapping. Check feature order, scaling, loader transformations, and extraction versions.

For cross-corpus poisoning, include the unmodified-carrier control. Otherwise, adding benign samples from another corpus can be confused with a trigger effect.

Transferring a fixed trigger and rerunning the same selection algorithm on another dataset are separate experiments.

## 12. Defense evaluation

Reuse existing sanitizers and the existing defense configuration where applicable.

- Isolation Forest.
- HDBSCAN.
- Spectral Signature.

Apply them to a predefined subset of attack configurations spanning high and low effectiveness. Compare poison recall at common removal budgets, then retrain and measure remaining ASR and clean utility.

Include random removal with the same number of removed rows. This tests whether a sanitizer's benefit comes from identifying poisons or simply discarding data.

The evaluator can use poison identities to calculate metrics. Sanitizer tuning must use only information allowed by the stated defense setting.

## 13. PE realization boundary

The main thesis can investigate feature-level poisoning with its scope stated consistently. Preserving benign labels in a table does not validate behavior preservation in modified executables.

For a bounded practical extension, select a small, predefined set of triggers and carriers. Measure successful modification rate, trigger agreement after re-extraction, incidental changes to other features, retention of benign or malicious behavior, and attack performance using re-extracted vectors.

File extraction is a many-to-one mapping. The attacker can start from an existing executable without reconstructing it from a feature vector. The unresolved requirement is to produce suitable modified files whose extracted measurements activate the trigger while preserving required behavior.

## 14. Staged execution

This sequence is proposed and subject to measured runtime.

| Stage | Work | Completion criterion |
|---|---|---|
| 1 — Protocol and audit | Reconcile metrics, dataset identities, splits, access regimes, and query accounting | Inspectable manifests and one end-to-end run |
| 2 — White-box reference | Reproduce selected tradeoffs and add the private-data white-box reference | Matched baseline tables |
| 3 — QueryScore and carriers | Original/Q25 × random/hard-benign under surrogate and victim-score access | Selector and sampler effects separated |
| 4 — Model transfer | Three-model matrix, then selected expanded victims | Transfer heatmaps with repeated runs |
| 5 — Dataset generalization | Second benchmark and compatible cross-corpus study | Replication and transfer claims distinguished |
| 6 — Defense and validation | Matched sanitizer comparisons and bounded PE checks if included | Post-defense results and feasibility limitations |
| 7 — Synthesis | Statistical analysis, figures, and chapter integration | Each research question answered with evidence and limits |

Use three independent repetitions for development and five for final core comparisons if runtime permits. Separate data-partition randomness from model-training randomness. Report variation across complete runs and use paired comparisons where configurations share the same split and test set.

Freeze final configurations using development results before evaluating the final test set.

### Immediate implementation priorities

1. Create partition manifests with disjoint attacker, victim, and test identities.
2. Restrict poison-carrier selection to attacker-owned samples.
3. Add matched benign-insertion controls.
4. Reconcile legacy and proposed success metrics.
5. Instrument the query ledger.
6. Validate one complete run before expanding the experiment matrix.

## 15. Thesis structure and intended contribution

1. Introduction and research questions.
2. Background, related work, and attacker-access assumptions.
3. Dataset construction and evaluation protocol.
4. White-box attack and detectability tradeoffs.
5. QueryScore, carrier selection, and private-data experiments.
6. Model and dataset transfer.
7. Defenses, realization limits, and discussion.
8. Conclusions.

The intended contribution is an empirical account of how specific forms of attacker knowledge affect the stages of clean-label backdoor poisoning. CorrCountAbsSHAP provides the white-box reference. QueryScore tests the value of prediction feedback. Hard-benign sampling tests carrier information. Independent models and datasets establish how far those effects transfer.

## References and existing evidence

- Severi et al. (2021), *Explanation-Guided Backdoor Poisoning Attacks Against Malware Classifiers*. Relevant sections include the threat model, transfer experiments, and problem-space considerations. [Paper](https://www.usenix.org/system/files/sec21-severi.pdf)
- Arp et al., *Dos and Don'ts of Machine Learning in Computer Security*. Guidance for leakage prevention and security ML evaluation. [Paper](https://arxiv.org/abs/2010.09470)
- SOREL-20M official repository. Feature extraction, storage, preprocessing, and dataset access. [Repository](https://github.com/sophos/SOREL-20M)
- EMBER2024 official repository. Updated feature representation and benchmark structure. [Repository](https://github.com/FutureComputing4AI/EMBER2024)
- Existing sanitizer summary in `../Defense GMM-Maha/notebooks/experiment_2/results/exports/sanitizer_metrics_mean_std.csv`.
- Existing transfer summary in `outputs/queryattack_model_transfer_summary.csv`.
- Feature-policy and realization caveats in `../Defense GMM-Maha/docs/severi_ember2024_feature_mapping.md`.
- Legacy attack implementation and metrics in `../Defense GMM-Maha/src/attack/attack_utils.py`.
