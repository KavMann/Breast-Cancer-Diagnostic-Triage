# Breast Lesion Triage Under Limited Specialist Review

When a diagnostic centre can give only one in five cases a second read, which cases should it refer? This study compares a simple asymmetric priority rule with a learned referral rule on three breast-lesion datasets. The models classify **already identified lesions** from stored features. Each cohort has its own classifier and referral rules.

**The workload unit changes the answer.** On the BUS-BRA holdout, the learned rule left fewer weighted errors when the queue was capped at 75 images. The simple rule left fewer when capped at 43 patients. The paired intervals include zero under both budgets, so these results support testing the simple rule as a baseline; they do not establish a clinical winner.

## BUS-BRA: image slots versus patient appointments

The holdout contains 375 images from 213 patients. Weighted error is **10 × retained false negatives + retained false positives** (lower is better). Referred images are excluded from that score; no specialist decision is assumed. Under the patient budget, each patient's highest image score determines priority, and all of that patient's images enter review.

| Budget | Rule | Patients referred | Images referred | Retained FN | Retained FP | Weighted error |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 75 images | Asymmetric | 58 | 75 | 9 | 17 | 107 |
| 75 images | Learned | 61 | 75 | 8 | 18 | 98 |
| 43 patients | Asymmetric | 43 | 76 | 8 | 15 | 95 |
| 43 patients | Learned | 43 | 78 | 12 | 14 | 134 |

Of the 43 patients in each queue, 35 were selected by both rules. The eight patients unique to the asymmetric queue accounted for seven false-negative images, versus three in the learned-only queue. The latter included one more false-positive image. That accounts for the 39-point gap at this penalty. The paired differences (learned minus asymmetric) were **−9** (95% interval −40.6 to +37.6) by image and **+39** (−40 to +98) by patient. The 10,000 paired bootstrap draws resample whole patients with frozen model scores.

## Across cohorts

At roughly 20% image or record capacity, asymmetric versus learned weighted error was **3 vs 12** on BrEaST, **107 vs 98** on BUS-BRA and **72 vs 72** on UCI Mass. The [scenario table](analysis/results/scenarios.csv) also tests 10%, 20% and 30% review capacity with illustrative false-negative penalties of 5, 10 and 20. The ordering can change with capacity.

| Cohort | Holdout records / images | ROC AUC | Average precision | False negatives / false positives at 0.5 |
| --- | ---: | ---: | ---: | ---: |
| BrEaST | 48 | 0.948 | 0.921 | 1 / 3 |
| BUS-BRA | 375 | 0.922 | 0.840 | 32 / 22 |
| UCI Mass | 193 | 0.881 | 0.857 | 9 / 28 |

Logistic regression ranked first by development average precision in all three cohorts. For the UCI Mass encoding check, the same 768 development records and identical folds gave **0.8099** average precision with numeric shape and margin versus **0.8058** with one-hot coding. Other features, the classifier and calibration were fixed. The check did not evaluate the holdout; the primary analysis retains numeric coding.

## Reproduce the report

From the repository root, install the pinned dependencies in a Python 3.12 virtual environment. To audit the original run and regenerate the final analyses:

```bash
python -m pip install -r requirements.txt
python verify_results.py
python analysis/patient_analysis.py . reproduced
python analysis/patient_overlap.py . reproduced
python analysis/plot_patient_intervals.py reproduced
python analysis/uci_encoding_check.py . reproduced
```

Compare your files in `reproduced/` with the [saved analysis results](analysis/results/). The workload table corresponds to Table III, the scenarios to Table IV, and `patient_uncertainty.png` to Figure 9. The UCI check verifies the source hashes and the published numeric baseline before comparing encodings.

The [base model run](https://github.com/KavMann/Breast-Cancer-Diagnostic-Triage/tree/6c48c1ebf9b639bf2c8966952aff702eaae63bcc) took 39.1 seconds on a hosted AMD EPYC 9V74 CPU with four threads requested and CPU XGBoost. That time excludes the subsequent patient and encoding checks. The [patient analysis snapshot](https://github.com/KavMann/Breast-Cancer-Diagnostic-Triage/tree/51ff5fc9614c12a6a95638bf95df4423a7e7bda6) predates the UCI encoding check. To refit the base models in a separate working copy, use `python run_models.py --device cpu --threads 4`; this rewrites base outputs. Windows users can use `run_windows.cmd`.

## Methods and limits

- Five model families: logistic regression, RBF SVM, random forest, histogram gradient boosting and XGBoost.
- Five development folds for model selection by average precision; three inner folds for sigmoid calibration. Imputation and standardisation are inside every calibration estimator.
- Patient-disjoint splitting for BUS-BRA at the holdout, selection and calibration levels.
- Fresh model fits and probabilities on the saved historical holdouts. These holdouts were previously examined, so this is not untouched external validation.
- Exact-match repair of the BrEaST margin indicator. The input CSV is unchanged; the correction is applied in memory, with its count recorded in metadata.
- Three referral rankings: symmetric uncertainty, an asymmetric grey-zone rule, and a logistic gate trained using development out-of-fold errors. The random baseline is an exact mathematical expectation based on the new error counts, not a simulated observation.
- At each capacity, round(n * capacity) highest-ranked items are referred. Ties use stable input order. Residual errors are measured only in retained items; clinicians are not assumed perfect.
- Bootstrap AUC intervals use 1,000 replicates and patient resampling for BUS-BRA. Permutation importance uses 20 image/record-level repeats; error bars are permutation SD, not confidence intervals.

The historical holdouts had been inspected previously; the study did not perform external validation or observe reader decisions, review time, or patient outcomes. The intervals condition on fitted scores and do not capture retraining or site variation. Some inherited BrEaST exclusions used outcome information, and the raw masks were not reprocessed.

## Evidence and dataset credit

- [Data sources, attribution, licences and feature provenance](data/README.md)
- [Historical split manifest](data/splits_manifest.json), [model run metadata](outputs/run_metadata.json) and [verification log](outputs/verification.txt)
- [Development and holdout predictions](outputs/predictions/), [metric tables](outputs/tables/), [fitted models](outputs/models/) and [base-run figures](outputs/figures/)
- Earlier base-run reports: [PDF](outputs/Breast_Cancer_Triage_Report.pdf) and [Word](outputs/Breast_Cancer_Triage_Report.docx). These predate the patient-budget analysis and encoding check.

- BrEaST: Pawlowska et al., Scientific Data (2024), https://doi.org/10.1038/s41597-024-02984-z
- BUS-BRA: Gomez-Flores et al., Medical Physics (2024), https://doi.org/10.1002/mp.16812
- UCI Mammographic Mass: Elter (2007), https://doi.org/10.24432/C53K6Z
