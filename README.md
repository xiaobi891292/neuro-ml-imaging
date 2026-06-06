# Manuscript public code

This repository provides cleaned analysis code for the manuscript:

**Discrimination of Generalized Anxiety and Major Depressive Disorders by Machine Learning of Resting-State Functional MRI**

## Files

- `manuscript_ml_pipeline.py` — main public analysis script
- `requirements.txt` — Python package requirements
- `README.md` — this file

Participant-level data are **not** included.

## Private input file

The script expects a private feature file named:

```text
features.xlsx
```

Expected columns:

```text
Label
CLASS
gender
age
education
FD
```

Optional columns:

```text
BMI
drug / Medication_Load / medication_load / Medication / fluoxetine_equivalent
```

Group coding:

```text
0 = MDD
1 = GAD
2 = HCs
```

## Install

A clean Python environment is recommended.

```bash
conda create -n gad_mdd_ml python=3.10 -y
conda activate gad_mdd_ml
pip install -r requirements.txt
```

## Run

Place the private `features.xlsx` in the same folder as the script, then run:

```bash
python manuscript_ml_pipeline.py
```

Outputs will be saved to:

```text
public_outputs/
```

Main output:

```text
public_outputs/ALL_MODEL_PERFORMANCE.csv
```

## Manuscript alignment

The script implements:

- 3 binary comparisons: GAD vs MDD, GAD vs HCs, MDD vs HCs
- 5 models: XGBoost, Random Forest, SVM-RBF, Logistic Regression, Gradient Boosting
- RobustScaler
- SelectKBest with dynamic k
- mutual_info_classif for tree-based models
- f_classif for SVM and Logistic Regression
- SMOTE when class imbalance ratio exceeds 2:1
- leakage-safe nuisance residualization
- 5-fold outer stratified CV
- 5-fold inner stratified CV
- Bayesian optimization with 50 iterations
- AUC, accuracy, precision, recall, F1, average precision, and composite score
- demographic baseline model
- AUC directionality diagnostics
- permutation importance and SHAP summaries where supported

## Data privacy

The participant-level clinical and neuroimaging data are not shared publicly because of institutional ethical restrictions and privacy regulations concerning psychiatric patient data.
