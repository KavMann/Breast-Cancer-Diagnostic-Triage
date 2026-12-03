# Public benchmark data and attribution

These feature tables derive from public research datasets. They are not private clinical records supplied by the repository owner. Case/image/patient identifiers are benchmark identifiers, used for linking and grouped evaluation; they are not patient names or medical record numbers.

## BrEaST / Breast-Lesions-USG

- Dataset: Pawłowska, A., Ćwierz-Pieńkowska, A., Domalik, A., Jaguś, D., Kasprzak, P., Matkowski, R., Fura, Ł., Nowicki, A., & Zolek, N. (2024). A Curated Benchmark Dataset for Ultrasound Based Breast Lesion Analysis (Breast-Lesions-USG), Version 1. The Cancer Imaging Archive. https://doi.org/10.7937/9WKK-Q141
- Publication: https://doi.org/10.1038/s41597-024-02984-z
- Publisher and clinical spreadsheet: https://www.cancerimagingarchive.net/collection/breast-lesions-usg/
- License: CC BY 4.0. The TCIA page licenses the clinical spreadsheet as well as images/segmentations under CC BY 4.0.
- The publication describes anonymization before transfer, removing or replacing sensitive DICOM tags and removing identifying text from images.
- This project retains a 240-case analytic subset, adds radiomic and binary features, and applies an exact-match margin correction during training. The original 256-case source was not re-extracted in this run. Some cohort exclusions were outcome-informed; see the report.

## BUS-BRA

- Creators: Wilfrido Gómez-Flores, Maria Julia Gregorio-Calas and Wagner Coelho de Albuquerque Pereira.
- Dataset: https://doi.org/10.5281/zenodo.8231412
- Publisher record and license: https://zenodo.org/records/8231412
- Publication: BUS-BRA: A Breast Ultrasound Dataset for Assessing Computer-aided Diagnosis Systems. Medical Physics 51, 3110–3123 (2024). https://doi.org/10.1002/mp.16812
- License: CC BY 4.0, as specified on the Zenodo dataset record. The publisher describes the dataset as publicly available and anonymized, covering 1,064 patients.
- This project uses 1,875 image rows, adds derived features and patient grouping, and retains patient-disjoint development/holdout partitions. IDs such as bus_0001-l are dataset image IDs.

## UCI Mammographic Mass

- Creator/citation: Elter, M. (2007). Mammographic Mass. UCI Machine Learning Repository. https://doi.org/10.24432/C53K6Z
- Publisher record: https://archive.ics.uci.edu/dataset/161/mammographic+mass
- License: CC BY 4.0, as specified by UCI.
- This project retains 961 benchmark records and adds outcome and binary-feature columns. The publisher's table includes age, BI-RADS attributes and benign/malignant severity; no personal identifier is present in this feature table.

## Reuse and run provenance

CC BY 4.0 license terms: https://creativecommons.org/licenses/by/4.0/
Retain the original dataset attribution, license links and descriptions of changes when reusing these derived tables. This notice concerns the source data; it does not assign a new blanket license to unrelated project code.

The processed CSV bytes and fixed split manifest are the inputs used in the recorded run. Their SHA-256 values are recorded in outputs/run_metadata.json and verified by verify_results.py. Derived radiomic extraction was carried forward from the supplied project package and was not independently audited against original images. Predictions and labels in outputs/predictions refer only to these same public benchmark rows.
