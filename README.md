# Breast Cancer Diagnostic Triage

This package accompanies a standalone study of breast lesion classification and specialist referral using BrEaST, BUS-BRA and UCI Mammographic Mass feature tables. All performance figures are calculated from executed models and saved predictions.

Read the [standalone PDF report](outputs/Breast_Cancer_Triage_Report.pdf) or [editable Word report](outputs/Breast_Cancer_Triage_Report.docx). Individual PNG and vector PDF figures are in [outputs/figures](outputs/figures/).

## Recorded results

The completed run on 21 November 2026 took **39.1 seconds**, including model fitting, bootstrap intervals, permutation importance and figure export. Logistic regression was selected separately in each cohort.

| Cohort | Holdout records / images | ROC AUC | Average precision | False negatives / false positives at 0.5 |
| --- | ---: | ---: | ---: | ---: |
| BrEaST | 48 | 0.948 | 0.921 | 1 / 3 |
| BUS-BRA | 375 | 0.922 | 0.840 | 32 / 22 |
| UCI Mass | 193 | 0.881 | 0.857 | 9 / 28 |

![Holdout ROC and precision-recall curves](outputs/figures/01_discrimination.png)

![Executed model and referral workflow](outputs/figures/08_model_workflow.png)

At approximately 20% referral, asymmetric priority has lower retained weighted error on BrEaST, the learned gate has lower error on BUS-BRA, and they tie on UCI Mass. The report explains the evaluation and limitations.

## What was executed

- Five model families: logistic regression, RBF SVM, random forest, histogram gradient boosting and XGBoost.
- Five development folds for model selection by average precision; three inner folds for sigmoid calibration. Imputation and standardisation are inside every calibration estimator.
- Patient-disjoint splitting for BUS-BRA at the holdout, selection and calibration levels.
- Fresh model fits and probabilities on the saved historical holdouts. These holdouts were previously examined, so this is not untouched external validation.
- Exact-match repair of the BrEaST margin indicator. The input CSV is unchanged; the correction is applied in memory, with its count recorded in metadata.
- Three referral rankings: symmetric uncertainty, an asymmetric grey-zone rule, and a logistic gate trained using development out-of-fold errors. The random baseline is an exact mathematical expectation based on the new error counts, not a simulated observation.
- At each capacity, round(n * capacity) highest-ranked items are referred. Ties use stable input order. Residual errors are measured only in retained items; clinicians are not assumed perfect.
- Bootstrap AUC intervals use 1,000 replicates and patient resampling for BUS-BRA. Permutation importance uses 20 image/record-level repeats; error bars are permutation SD, not confidence intervals.

## Actual execution hardware

The recorded run used hosted Linux CPU computation. The runtime exposed an AMD EPYC 9V74 CPU; four threads were requested. No accessible NVIDIA GPU was reported. See `outputs/run_metadata.json` and `outputs/run.log` for the actual runtime, package versions, input hashes, selected models and timestamps.

## Run on a Windows PC

Install Python 3.12 from https://www.python.org/downloads/ if it is not already installed. Clone the repository or download and extract its ZIP first. Double-click `run_windows.cmd` to create a project-local virtual environment, install the pinned dependencies and run CPU training. This uses the CPU on whichever computer launches it. The script replaces this extracted copy's `outputs/` files on rerun; retain an original copy if you need both runs.

For an optional CUDA XGBoost run, open Command Prompt in this folder and run:

```bat
run_windows.cmd cuda
```

Only XGBoost is configured to use CUDA. The other model families remain on CPU. The script checks the fitted XGBoost configuration and fails if CUDA was requested but CPU fallback occurred. This CUDA path was not tested on an RTX 5070 here; it requires a compatible installed NVIDIA driver and XGBoost build. GPU configuration follows https://xgboost.readthedocs.io/en/stable/gpu/ .

A small tabular dataset need not train faster on a GPU. The CPU path is sufficient to recreate all figures.

## Run manually

```bash
python -m venv .venv
# Activate .venv using the command for your operating system.
python -m pip install -r requirements.txt
python run_models.py --device cpu --threads 4
python verify_results.py
python build_report.py
```

`build_report.py` updates the Word report from the newly generated tables. If model selection, referral ordering or leading features change, it stops and asks for a narrative review rather than writing stale conclusions. Export that DOCX to PDF using Word or LibreOffice after a new run; the included PDF describes the delivered hosted run.

## Evidence

- `data/`: original saved feature tables and historical split indices.
- `outputs/predictions/`: all candidate development OOF probabilities and selected-model holdout probabilities, labels, referral scores and 20% referral indicators.
- `outputs/tables/`: model selection scores, holdout metrics, full referral curves and permutation importance.
- `outputs/models/`: newly fitted calibrated classifiers and referral gates.
- `outputs/figures/`: eight new figures, each in PNG and PDF format.
- `outputs/run_metadata.json`: input/source SHA-256, execution hardware and versions.
- `outputs/verification.txt`: independent recomputation checks against saved predictions.

The numeric results and plots describe the documented experiment. Development cross-validation supports model selection; it is not an unbiased nested evaluation of the final selected procedure. No cross-cohort transfer experiment was performed.

The classifier and gate expect the ordered feature columns in metadata. Apply the same BrEaST margin correction at inference. Gate inputs append `p_hat` and `p_margin`; never load untrusted joblib files.

## Dataset sources

See [data attribution and licenses](data/README.md) for public-source provenance, anonymization information, CC BY 4.0 terms and descriptions of the derived tables.

The feature tables were carried forward from the user's saved project package, `Breast_Cancer_Triage_GitHub_Ready.zip`. Raw ultrasound images and masks are not included; radiomic extraction was not rerun or independently audited.

- BrEaST: Pawlowska et al., Scientific Data (2024), https://doi.org/10.1038/s41597-024-02984-z
- BUS-BRA: Gomez-Flores et al., Medical Physics (2024), https://doi.org/10.1002/mp.16812
- UCI Mammographic Mass: Elter (2007), https://doi.org/10.24432/C53K6Z

This is an academic research prototype; the experiment measures model errors, not clinical outcomes.

## Repository scope

This version contains the executed feature-table experiment and its matching outputs. The superseded `src/` pipeline, `configs/`, root `models/`, `export_models.py`, `predict.py`, and `run_all` launchers were removed from the current tree to avoid mixing incompatible artifacts. They remain available in Git history. Raw-image preprocessing is outside this executable package; use the dataset sources above for original images and masks.

The training script and all input tables retain the SHA-256 hashes recorded in the original run metadata. Documentation changes do not imply a new training run.
