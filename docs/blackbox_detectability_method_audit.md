# Black-box detectability method audit

## Finding

The earlier black-box detectability run was methodologically different from the
finalized white-box detector layer, so its values should not be compared
directly with the white-box results.

## Difference found

| Component | Earlier black-box run | Final comparable procedure |
|---|---|---|
| Detector reference matrix | 60,000 clean Person 2 benign rows; carrier rows were scored out of sample | The actual black-box insertion matrix: 60,000 Person 2 benign rows plus the triggered Person 1 carrier rows |
| Detector features | The 19 trigger coordinates only | Hybrid top-32: the 19 trigger features followed by SHAP-ranked features |
| Scaling | MinMax scaling to `[-1, 1]` | MinMax scaling to `[-1, 1]` |
| Isolation Forest | `contamination="auto"` | `contamination=0.02` |
| Spectral Signature | Thresholds calibrated at nominal 1% and 5% clean-reference FPR | Fixed 2% removal budget |
| HDBSCAN | Fixed row-count parameters with out-of-sample prediction | Percentage-based parameters: 0.5% minimum cluster, 0.1% minimum samples, 10% threshold maximum, and 0.2 minimum keep |
| Main metrics | AUROC, average precision, and carrier detection at nominal FPR | Triggered-row recall and clean-row false-positive rate after the removal mask |

## Corrected black-box procedure

The corrected run preserves the black-box ownership boundary while aligning the
detector procedure with the white-box/paper procedure:

1. Use Person 1's frozen LightGBM-derived 19-feature trigger and nested
   hard-benign Person 1 carrier prefixes at 3%, 5%, 7%, and 10%.
2. Construct the actual insertion matrix from Person 2's 60,000 benign
   training rows plus the triggered Person 1 carrier rows.
3. Rank the additional detector features with Person 1's frozen LightGBM SHAP
   values on that actual matrix, after preserving the 19 trigger coordinates;
   cap the detector representation at hybrid top-32.
4. Apply the same MinMax scaling, Isolation Forest, Spectral Signature, and
   HDBSCAN settings as the white-box detector layer.
5. Apply each detector's removal mask to the actual matrix and report
   triggered-row recall and clean-row false-positive rate.

This is the closest ownership-preserving black-box equivalent of the white-box
procedure. The matrix remains insertion-style because that is part of the
black-box transfer setup; the detector algorithms, feature construction,
removal settings, and metrics are now aligned.

The one deliberate information-boundary difference is the SHAP source: the
black-box run uses Person 1's frozen source LightGBM, whereas the white-box run
can use the modified Person 2 LightGBM. Using the modified Person 2 model here
would give Person 1 information that the black-box condition is intended to
withhold. This difference is therefore documented rather than hidden; the
detector family, scaling, removal budgets, and metric definitions are the
comparable parts.

## Reproducibility artifact

The corrected run is stored in
`artifacts/blackbox_detectability_queryscore_paperstyle_2026_2030/`.
It covers all four requested rates and all three detector methods, uses detector
random state `42`, and includes a checksum manifest. The run does not use the
final confirmation holdout and does not retrain the transfer models.

