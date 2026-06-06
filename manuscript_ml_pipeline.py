# -*- coding: utf-8 -*-
"""
manuscript_ml_pipeline.py

Cleaned public analysis code for:
"Discrimination of Generalized Anxiety and Major Depressive Disorders by Machine Learning of Resting-State Functional MRI"

This script is designed for public sharing with the manuscript. It reproduces the
machine-learning pipeline described in the Methods section:

- Three binary classification tasks:
    1) GAD vs MDD
    2) GAD vs HCs
    3) MDD vs HCs

- Five classifiers:
    XGBoost, Random Forest, SVM-RBF, Logistic Regression, Gradient Boosting

- Nuisance residualization:
    neuroimaging features are residualized for motion/demographic/medication covariates
    inside the model-selection pipeline to avoid data leakage.

- Feature scaling:
    RobustScaler

- Feature selection:
    SelectKBest, with k dynamically set according to sample size:
        k=10 for n<30
        k=20 for n<50
        k=30 for n<100
        k=50 otherwise

    Tree-based models use mutual_info_classif.
    Linear/kernel models use f_classif.

- SMOTE:
    Applied only when class imbalance ratio exceeds 2:1.

- Validation:
    5-fold outer stratified CV for performance estimation.
    5-fold inner stratified CV with Bayesian optimization, 50 iterations, for tuning.

- Metrics:
    ROC AUC, accuracy, precision, recall, F1, average precision, and composite score:
        0.4 * ROC_AUC + 0.3 * F1 + 0.3 * average_precision

- Interpretation:
    fold-wise selected features, permutation importance, and SHAP summaries where supported.

- Baseline model:
    demographic-only logistic regression using age, sex/gender, and education.
    The script reports original, reversed, and corrected AUC to address ROC directionality.

Data privacy:
    Participant-level features.xlsx is not included in the public repository.

Expected private input columns:
    Required:
        Label, CLASS, gender, age, education, FD
    Optional:
        BMI
        drug / Medication_Load / medication_load / Medication / fluoxetine_equivalent, etc.

CLASS coding:
    0 = MDD
    1 = GAD
    2 = HCs
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time
import warnings
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

warnings.filterwarnings("ignore")
sys.setrecursionlimit(10000)

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVC

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

from xgboost import XGBClassifier

try:
    from skopt import BayesSearchCV
    from skopt.space import Categorical, Integer, Real
except Exception as exc:
    raise ImportError(
        "scikit-optimize is required for manuscript-consistent Bayesian optimization. "
        "Install it with: pip install scikit-optimize"
    ) from exc

try:
    import shap
    HAS_SHAP = True
except Exception:
    HAS_SHAP = False

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except Exception:
    HAS_MATPLOTLIB = False



@dataclass(frozen=True)
class Config:
    input_file: str = "features.xlsx"
    output_dir: str = "public_outputs"

    random_state: int = 42
    outer_folds: int = 5
    inner_folds: int = 5
    bayes_iterations: int = 50

    # Set to True only for a quick technical test. Keep False for manuscript results.
    fast_test_mode: bool = False

    id_col: str = "Label"
    group_col: str = "CLASS"

    # Manuscript feature count. The script logs whether the private file matches this.
    expected_imaging_features: int = 8634

    # Required covariates matching manuscript wording:
    # mean FD, age, sex/gender, medication variables.
    # education is additionally used in the demographic baseline.
    base_covariates: Tuple[str, ...] = ("gender", "age", "FD")

    # Optional covariates if present in the private file.
    optional_covariates: Tuple[str, ...] = ("BMI",)

    medication_candidates: Tuple[str, ...] = (
        "drug",
        "Medication",
        "medication",
        "Medication_Load",
        "Medication Load",
        "medication_load",
        "Medication_Load_FE",
        "Fluoxetine_equivalent",
        "fluoxetine_equivalent",
    )

    baseline_cols: Tuple[str, ...] = ("gender", "age", "education")


CFG = Config()
OUTPUT_DIR = Path(CFG.output_dir)
OUTPUT_DIR.mkdir(exist_ok=True)


GROUP_MAPPING: Dict[int, str] = {
    0: "MDD",
    1: "GAD",
    2: "HCs",
}

COMPARISONS: List[Tuple[str, int, int]] = [
    ("GAD_vs_MDD", 1, 0),
    ("GAD_vs_HCs", 1, 2),
    ("MDD_vs_HCs", 0, 2),
]

# Fixed hyperparameters reported as optimized settings in Supplementary Table S1.
# Bayesian search spaces below are centered around/cover these values.
TABLE_S1_OPTIMIZED_VALUES = {
    "SVM": {"C": 1.0, "kernel": "rbf", "class_weight": "balanced"},
    "RandomForest": {
        "n_estimators": 200,
        "max_depth": 10,
        "min_samples_split": 5,
        "class_weight": "balanced_subsample",
    },
    "XGBoost": {
        "n_estimators": 200,
        "max_depth": 5,
        "learning_rate": 0.1,
        "scale_pos_weight": "adjusted_for_class_imbalance",
    },
    "Logistic": {
        "C": 0.5,
        "solver": "liblinear",
        "class_weight": "balanced",
        "penalty": "l2",
    },
    "GradientBoosting": {
        "n_estimators": 200,
        "max_depth": 5,
        "learning_rate": 0.1,
    },
}



# Data utilities


def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    return df


def package_versions() -> Dict[str, str]:
    import sklearn
    import imblearn
    import xgboost
    import skopt

    versions = {
        "python": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "imbalanced_learn": imblearn.__version__,
        "xgboost": xgboost.__version__,
        "scikit_optimize": skopt.__version__,
        "shap": getattr(shap, "__version__", "not_installed") if HAS_SHAP else "not_installed",
    }
    return versions


def existing_columns(df: pd.DataFrame, candidates: Tuple[str, ...]) -> List[str]:
    return [c for c in candidates if c in df.columns]


def get_covariate_columns(df: pd.DataFrame) -> Tuple[List[str], List[str], List[str]]:
    base = existing_columns(df, CFG.base_covariates)
    optional = existing_columns(df, CFG.optional_covariates)
    medication = existing_columns(df, CFG.medication_candidates)

    covariates = list(dict.fromkeys(base + optional + medication))
    missing_required = [c for c in CFG.base_covariates if c not in df.columns]
    return covariates, medication, missing_required


def validate_input(df: pd.DataFrame) -> Dict[str, object]:
    required = [CFG.id_col, CFG.group_col, "gender", "age", "education", "FD"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required columns: {missing}. "
            f"First 30 columns are: {list(df.columns[:30])}"
        )

    covariates, medication_cols, missing_required_covs = get_covariate_columns(df)

    validation = {
        "shape": list(df.shape),
        "first_30_columns": list(df.columns[:30]),
        "group_counts": {str(k): int(v) for k, v in df[CFG.group_col].value_counts(dropna=False).items()},
        "covariates_used": covariates,
        "medication_covariates_found": medication_cols,
        "missing_required_covariates": missing_required_covs,
    }

    if len(medication_cols) == 0:
        validation["medication_warning"] = (
            "No medication covariate column was found in the provided feature file. "
            "If medication was controlled in the manuscript analysis, use the final private "
            "feature file that contains medication variables."
        )

    return validation


def prepare_contrast(
    df: pd.DataFrame,
    positive_code: int,
    negative_code: int,
) -> Tuple[pd.DataFrame, pd.Series, List[str], List[str], pd.DataFrame, Dict[str, object]]:
    data = df[df[CFG.group_col].isin([positive_code, negative_code])].copy()
    data["Binary_Label"] = (data[CFG.group_col] == positive_code).astype(int)

    covariates, medication_cols, missing_required_covs = get_covariate_columns(data)
    baseline_cols = existing_columns(data, CFG.baseline_cols)

    exclude = set([CFG.id_col, CFG.group_col, "Binary_Label"] + covariates)
    numeric_cols = list(data.select_dtypes(include=[np.number]).columns)
    imaging_cols = [c for c in numeric_cols if c not in exclude]

    # Remove constant/all-missing imaging columns for numerical stability.
    usable_imaging = []
    for c in imaging_cols:
        x = pd.to_numeric(data[c], errors="coerce")
        if x.notna().sum() > 0 and x.nunique(dropna=True) > 1:
            usable_imaging.append(c)
    imaging_cols = usable_imaging

    X = data[imaging_cols + covariates].copy()
    y = data["Binary_Label"].astype(int)
    X_baseline = data[baseline_cols].copy()

    # Numeric coercion and imputation are performed inside the residualizer for X.
    for c in X_baseline.columns:
        X_baseline[c] = pd.to_numeric(X_baseline[c], errors="coerce")
        X_baseline[c] = X_baseline[c].fillna(X_baseline[c].median())

    feature_warning = None
    if len(imaging_cols) != CFG.expected_imaging_features:
        feature_warning = (
            f"Usable imaging features in this input for this contrast: {len(imaging_cols)}; "
            f"manuscript expected: {CFG.expected_imaging_features}. "
            "Use the final private manuscript feature file to reproduce reported results exactly."
        )

    meta = {
        "positive_code": positive_code,
        "negative_code": negative_code,
        "positive_name": GROUP_MAPPING[positive_code],
        "negative_name": GROUP_MAPPING[negative_code],
        "n_samples": int(len(y)),
        "class_counts": {str(k): int(v) for k, v in y.value_counts().items()},
        "n_imaging_features": int(len(imaging_cols)),
        "expected_imaging_features": CFG.expected_imaging_features,
        "feature_warning": feature_warning,
        "covariates_used": covariates,
        "medication_covariates_found": medication_cols,
        "missing_required_covariates": missing_required_covs,
        "baseline_cols": baseline_cols,
    }

    return X, y, imaging_cols, covariates, X_baseline, meta



# Pipeline components


class LeakageSafeResidualizer(BaseEstimator, TransformerMixin):
    """
    Residualize imaging features with respect to nuisance covariates.

    Input is a DataFrame containing imaging columns + covariate columns.
    During each fit, linear residualization models are fitted on the current training fold only.
    Transform returns residualized imaging features only.

    This allows residualization to be part of the scikit-learn/imblearn pipeline, ensuring that
    residualization, scaling, feature selection, SMOTE, and classification are all fit only on
    training folds in both inner and outer CV.
    """

    def __init__(self, covariate_cols: Optional[List[str]] = None):
        self.covariate_cols = covariate_cols if covariate_cols is not None else []

    def fit(self, X, y=None):
        X = self._as_dataframe(X)

        self.actual_covariate_cols_ = [c for c in self.covariate_cols if c in X.columns]
        self.feature_cols_ = [c for c in X.columns if c not in self.actual_covariate_cols_]
        self.feature_medians_ = {}

        feature_df = X[self.feature_cols_].copy()
        for c in self.feature_cols_:
            feature_df[c] = pd.to_numeric(feature_df[c], errors="coerce")
            med = feature_df[c].median()
            self.feature_medians_[c] = 0.0 if pd.isna(med) else float(med)
            feature_df[c] = feature_df[c].fillna(self.feature_medians_[c])

        if len(self.actual_covariate_cols_) == 0:
            self.has_covariates_ = False
            return self

        self.has_covariates_ = True
        C = self._fit_covariates(X[self.actual_covariate_cols_])

        self.residual_model_ = LinearRegression()
        self.residual_model_.fit(C, feature_df.to_numpy(dtype=float))

        return self

    def transform(self, X):
        X = self._as_dataframe(X)

        feature_df = X[self.feature_cols_].copy()
        for c in self.feature_cols_:
            feature_df[c] = pd.to_numeric(feature_df[c], errors="coerce")
            feature_df[c] = feature_df[c].fillna(self.feature_medians_[c])

        values = feature_df.to_numpy(dtype=float)

        if not getattr(self, "has_covariates_", False):
            return values

        C = self._transform_covariates(X[self.actual_covariate_cols_])
        predicted = self.residual_model_.predict(C)
        return values - predicted

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_cols_, dtype=object)

    def _fit_covariates(self, C: pd.DataFrame):
        C = pd.get_dummies(C.copy(), drop_first=True)
        for c in C.columns:
            C[c] = pd.to_numeric(C[c], errors="coerce")

        self.covariate_encoded_cols_ = list(C.columns)
        self.covariate_medians_ = C.median(numeric_only=True).fillna(0.0)

        C = C.fillna(self.covariate_medians_)
        return C.to_numpy(dtype=float)

    def _transform_covariates(self, C: pd.DataFrame):
        C = pd.get_dummies(C.copy(), drop_first=True)
        for c in C.columns:
            C[c] = pd.to_numeric(C[c], errors="coerce")

        for col in self.covariate_encoded_cols_:
            if col not in C.columns:
                C[col] = 0.0

        C = C[self.covariate_encoded_cols_]
        C = C.fillna(self.covariate_medians_)
        return C.to_numpy(dtype=float)

    @staticmethod
    def _as_dataframe(X) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X.copy()
        return pd.DataFrame(X)


def dynamic_k(n_samples: int, n_features: int) -> int:
    if n_samples < 30:
        return min(10, n_features)
    if n_samples < 50:
        return min(20, n_features)
    if n_samples < 100:
        return min(30, n_features)
    return min(50, n_features)


def make_pipeline(model_name: str, y_train: np.ndarray, n_features: int, covariates: List[str]) -> ImbPipeline:
    k = dynamic_k(len(y_train), n_features)

    if model_name in ["RandomForest", "XGBoost", "GradientBoosting"]:
        score_func = mutual_info_classif
    else:
        score_func = f_classif

    counts = np.bincount(y_train)
    min_count = int(np.min(counts))
    max_count = int(np.max(counts))
    imbalance_ratio = max_count / max(min_count, 1)

    if min_count > 3 and imbalance_ratio > 2:
        smote_step = SMOTE(random_state=CFG.random_state, k_neighbors=min(3, min_count - 1))
    else:
        smote_step = "passthrough"

    if model_name == "SVM":
        clf = SVC(
            probability=True,
            kernel="rbf",
            C=TABLE_S1_OPTIMIZED_VALUES["SVM"]["C"],
            class_weight="balanced",
            random_state=CFG.random_state,
            cache_size=1000,
        )
    elif model_name == "RandomForest":
        clf = RandomForestClassifier(
            random_state=CFG.random_state,
            n_jobs=1,
            class_weight="balanced_subsample",
            n_estimators=TABLE_S1_OPTIMIZED_VALUES["RandomForest"]["n_estimators"],
            max_depth=TABLE_S1_OPTIMIZED_VALUES["RandomForest"]["max_depth"],
            min_samples_split=TABLE_S1_OPTIMIZED_VALUES["RandomForest"]["min_samples_split"],
        )
    elif model_name == "XGBoost":
        neg = counts[0] if len(counts) > 0 else 1
        pos = counts[1] if len(counts) > 1 else 1
        clf = XGBClassifier(
            random_state=CFG.random_state,
            n_jobs=1,
            eval_metric="logloss",
            n_estimators=TABLE_S1_OPTIMIZED_VALUES["XGBoost"]["n_estimators"],
            max_depth=TABLE_S1_OPTIMIZED_VALUES["XGBoost"]["max_depth"],
            learning_rate=TABLE_S1_OPTIMIZED_VALUES["XGBoost"]["learning_rate"],
            scale_pos_weight=neg / max(pos, 1),
        )
    elif model_name == "Logistic":
        clf = LogisticRegression(
            penalty="l2",
            solver="liblinear",
            C=TABLE_S1_OPTIMIZED_VALUES["Logistic"]["C"],
            class_weight="balanced",
            random_state=CFG.random_state,
            max_iter=1000,
        )
    elif model_name == "GradientBoosting":
        clf = GradientBoostingClassifier(
            random_state=CFG.random_state,
            n_estimators=TABLE_S1_OPTIMIZED_VALUES["GradientBoosting"]["n_estimators"],
            max_depth=TABLE_S1_OPTIMIZED_VALUES["GradientBoosting"]["max_depth"],
            learning_rate=TABLE_S1_OPTIMIZED_VALUES["GradientBoosting"]["learning_rate"],
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")

    return ImbPipeline(
        steps=[
            ("residualizer", LeakageSafeResidualizer(covariate_cols=covariates)),
            ("scaler", RobustScaler()),
            ("feature_selector", SelectKBest(score_func=score_func, k=k)),
            ("smote", smote_step),
            ("classifier", clf),
        ]
    )


def search_space(model_name: str):
    """
    Bayesian optimization spaces. These are consistent with Table S1 optimized values
    and should be reported as search ranges if a journal asks for exact search space.
    """
    if model_name == "SVM":
        return {
            "classifier__C": Real(0.01, 100.0, prior="log-uniform"),
            "classifier__gamma": Categorical(["scale", "auto"]),
        }
    if model_name == "RandomForest":
        return {
            "classifier__n_estimators": Integer(100, 300),
            "classifier__max_depth": Integer(3, 15),
            "classifier__min_samples_split": Integer(2, 10),
            "classifier__min_samples_leaf": Integer(1, 5),
            "classifier__max_features": Categorical(["sqrt", "log2"]),
        }
    if model_name == "XGBoost":
        return {
            "classifier__n_estimators": Integer(100, 300),
            "classifier__max_depth": Integer(2, 8),
            "classifier__learning_rate": Real(0.01, 0.3, prior="log-uniform"),
            "classifier__subsample": Real(0.6, 1.0),
            "classifier__colsample_bytree": Real(0.6, 1.0),
            "classifier__reg_alpha": Real(1e-4, 2.0, prior="log-uniform"),
            "classifier__reg_lambda": Real(1e-4, 5.0, prior="log-uniform"),
        }
    if model_name == "Logistic":
        return {
            "classifier__C": Real(0.01, 100.0, prior="log-uniform"),
        }
    if model_name == "GradientBoosting":
        return {
            "classifier__n_estimators": Integer(100, 300),
            "classifier__max_depth": Integer(2, 8),
            "classifier__learning_rate": Real(0.01, 0.3, prior="log-uniform"),
            "classifier__subsample": Real(0.6, 1.0),
            "classifier__min_samples_split": Integer(2, 10),
            "classifier__min_samples_leaf": Integer(1, 5),
        }
    raise ValueError(model_name)



# Metrics and model evaluation

def compute_metrics(y_true, y_pred, y_prob) -> Dict[str, float]:
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "avg_precision": float(average_precision_score(y_true, y_prob)),
    }


def summarize_cv(fold_rows, y_true_all, y_prob_all, y_pred_all) -> Dict[str, object]:
    fold_df = pd.DataFrame(fold_rows)
    summary: Dict[str, object] = {"fold_metrics": fold_df}

    for metric in ["roc_auc", "accuracy", "precision", "recall", "f1", "avg_precision"]:
        summary[f"{metric}_mean"] = float(fold_df[metric].mean())
        summary[f"{metric}_std"] = float(fold_df[metric].std(ddof=0))

    summary["composite_score"] = float(
        0.4 * summary["roc_auc_mean"]
        + 0.3 * summary["f1_mean"]
        + 0.3 * summary["avg_precision_mean"]
    )

    y_true_all = np.asarray(y_true_all)
    y_prob_all = np.asarray(y_prob_all)
    y_pred_all = np.asarray(y_pred_all)

    summary["pooled_auc"] = float(roc_auc_score(y_true_all, y_prob_all))
    summary["pooled_reversed_auc"] = float(1.0 - summary["pooled_auc"])
    summary["pooled_corrected_auc"] = float(max(summary["pooled_auc"], summary["pooled_reversed_auc"]))
    summary["auc_direction_note"] = (
        "reversed_probability_direction"
        if summary["pooled_reversed_auc"] > summary["pooled_auc"]
        else "original_probability_direction"
    )
    summary["y_true"] = y_true_all
    summary["y_prob"] = y_prob_all
    summary["y_pred"] = y_pred_all

    return summary


def run_demographic_baseline(X_baseline: pd.DataFrame, y: pd.Series) -> Dict[str, object]:
    Xb = pd.get_dummies(X_baseline.copy(), drop_first=True)
    for c in Xb.columns:
        Xb[c] = pd.to_numeric(Xb[c], errors="coerce")
        Xb[c] = Xb[c].fillna(Xb[c].median())

    outer_cv = StratifiedKFold(
        n_splits=CFG.outer_folds,
        shuffle=True,
        random_state=CFG.random_state,
    )

    pipe = Pipeline(
        steps=[
            ("scaler", RobustScaler()),
            (
                "classifier",
                LogisticRegression(
                    penalty="l2",
                    solver="liblinear",
                    class_weight="balanced",
                    random_state=CFG.random_state,
                    max_iter=1000,
                ),
            ),
        ]
    )

    fold_rows = []
    y_true_all, y_prob_all, y_pred_all = [], [], []

    for fold, (train_idx, test_idx) in enumerate(outer_cv.split(Xb, y), start=1):
        pipe.fit(Xb.iloc[train_idx], y.iloc[train_idx])
        prob = pipe.predict_proba(Xb.iloc[test_idx])[:, 1]
        pred = pipe.predict(Xb.iloc[test_idx])

        row = compute_metrics(y.iloc[test_idx], pred, prob)
        row["fold"] = fold
        fold_rows.append(row)

        y_true_all.extend(y.iloc[test_idx].tolist())
        y_prob_all.extend(prob.tolist())
        y_pred_all.extend(pred.tolist())

    return summarize_cv(fold_rows, y_true_all, y_prob_all, y_pred_all)


def run_nested_model(
    X: pd.DataFrame,
    y: pd.Series,
    imaging_cols: List[str],
    covariates: List[str],
    model_name: str,
) -> Dict[str, object]:
    outer_cv = StratifiedKFold(
        n_splits=CFG.outer_folds,
        shuffle=True,
        random_state=CFG.random_state,
    )
    inner_cv = StratifiedKFold(
        n_splits=CFG.inner_folds,
        shuffle=True,
        random_state=CFG.random_state,
    )

    fold_rows = []
    y_true_all, y_prob_all, y_pred_all = [], [], []
    best_params = []
    selected_features = []
    fitted_estimators = []
    interpretation_records = []

    for fold, (train_idx, test_idx) in enumerate(outer_cv.split(X, y), start=1):
        print(f"    {model_name}: outer fold {fold}/{CFG.outer_folds}")

        X_train = X.iloc[train_idx].copy()
        X_test = X.iloc[test_idx].copy()
        y_train = y.iloc[train_idx].copy()
        y_test = y.iloc[test_idx].copy()

        pipe = make_pipeline(
            model_name=model_name,
            y_train=y_train.to_numpy(),
            n_features=len(imaging_cols),
            covariates=covariates,
        )

        optimizer = BayesSearchCV(
            estimator=pipe,
            search_spaces=search_space(model_name),
            n_iter=CFG.bayes_iterations,
            scoring="roc_auc",
            cv=inner_cv,
            n_jobs=1,
            random_state=CFG.random_state,
            refit=True,
            error_score="raise",
        )

        start = time.time()
        optimizer.fit(X_train, y_train)
        elapsed = time.time() - start

        prob = optimizer.predict_proba(X_test)[:, 1]
        pred = optimizer.predict(X_test)

        row = compute_metrics(y_test, pred, prob)
        row["fold"] = fold
        row["best_inner_auc"] = float(optimizer.best_score_)
        row["time_sec"] = float(elapsed)
        fold_rows.append(row)

        y_true_all.extend(y_test.tolist())
        y_prob_all.extend(prob.tolist())
        y_pred_all.extend(pred.tolist())

        best_estimator = optimizer.best_estimator_
        fitted_estimators.append(best_estimator)
        best_params.append({str(k): str(v) for k, v in optimizer.best_params_.items()})

        # selected feature names after residualization and SelectKBest
        try:
            residual_names = best_estimator.named_steps["residualizer"].get_feature_names_out()
            selector = best_estimator.named_steps["feature_selector"]
            support = selector.get_support()
            fold_selected = [str(residual_names[i]) for i, keep in enumerate(support) if keep]
        except Exception:
            fold_selected = []

        selected_features.append({"fold": fold, "selected_features": fold_selected})

        interpretation_records.append(
            {
                "fold": fold,
                "estimator": best_estimator,
                "X_test": X_test,
                "y_test": y_test.to_numpy(),
                "roc_auc": row["roc_auc"],
                "selected_features": fold_selected,
            }
        )

        print(
            f"      AUC={row['roc_auc']:.4f}, F1={row['f1']:.4f}, "
            f"inner AUC={row['best_inner_auc']:.4f}, time={elapsed:.1f}s"
        )

    summary = summarize_cv(fold_rows, y_true_all, y_prob_all, y_pred_all)
    summary["best_params"] = best_params
    summary["selected_features"] = selected_features
    summary["fitted_estimators"] = fitted_estimators
    summary["interpretation_records"] = interpretation_records

    return summary



# Interpretation

def save_interpretation_outputs(
    comparison_name: str,
    model_name: str,
    result: Dict[str, object],
) -> None:
    records = result.get("interpretation_records", [])
    if len(records) == 0:
        return

    best_record = max(records, key=lambda r: r["roc_auc"])
    estimator = best_record["estimator"]
    X_test = best_record["X_test"]
    y_test = best_record["y_test"]

    # Permutation importance on the best held-out outer fold.
    try:
        print(f"  Permutation importance: {comparison_name} / {model_name}")
        perm = permutation_importance(
            estimator,
            X_test,
            y_test,
            scoring="roc_auc",
            n_repeats=20,
            random_state=CFG.random_state,
            n_jobs=1,
        )
        perm_df = pd.DataFrame(
            {
                "feature": list(X_test.columns),
                "importance_mean": perm.importances_mean,
                "importance_std": perm.importances_std,
            }
        ).sort_values("importance_mean", ascending=False)
        perm_df.to_csv(OUTPUT_DIR / f"permutation_importance_{comparison_name}_{model_name}.csv", index=False)
    except Exception as exc:
        (OUTPUT_DIR / f"ERROR_permutation_{comparison_name}_{model_name}.txt").write_text(repr(exc), encoding="utf-8")

    # SHAP after residualization, scaling, and feature selection.
    if not HAS_SHAP:
        (OUTPUT_DIR / f"SHAP_NOT_RUN_{comparison_name}_{model_name}.txt").write_text(
            "shap is not installed. Install with: pip install shap",
            encoding="utf-8",
        )
        return

    try:
        print(f"  SHAP: {comparison_name} / {model_name}")

        residualizer = estimator.named_steps["residualizer"]
        scaler = estimator.named_steps["scaler"]
        selector = estimator.named_steps["feature_selector"]
        classifier = estimator.named_steps["classifier"]

        X_res = residualizer.transform(X_test)
        residual_names = residualizer.get_feature_names_out()
        X_scaled = scaler.transform(X_res)
        X_selected = selector.transform(X_scaled)

        support = selector.get_support()
        selected_names = [str(residual_names[i]) for i, keep in enumerate(support) if keep]
        X_selected_df = pd.DataFrame(X_selected, columns=selected_names)

        if model_name in ["XGBoost", "RandomForest", "GradientBoosting"]:
            explainer = shap.TreeExplainer(classifier)
            shap_values = explainer.shap_values(X_selected_df)
            if isinstance(shap_values, list):
                values = shap_values[1] if len(shap_values) > 1 else shap_values[0]
            else:
                values = shap_values
        elif model_name == "Logistic":
            explainer = shap.LinearExplainer(classifier, X_selected_df)
            values = explainer.shap_values(X_selected_df)
        else:
            (OUTPUT_DIR / f"SHAP_SKIPPED_{comparison_name}_{model_name}.txt").write_text(
                "RBF-SVM Kernel SHAP is computationally intensive and was skipped in the public script.",
                encoding="utf-8",
            )
            return

        shap_summary = pd.DataFrame(
            {
                "feature": selected_names,
                "mean_abs_shap": np.abs(values).mean(axis=0),
            }
        ).sort_values("mean_abs_shap", ascending=False)
        shap_summary.to_csv(OUTPUT_DIR / f"shap_summary_{comparison_name}_{model_name}.csv", index=False)

        if HAS_MATPLOTLIB:
            shap.summary_plot(values, X_selected_df, show=False, max_display=20)
            plt.tight_layout()
            plt.savefig(OUTPUT_DIR / f"shap_summary_{comparison_name}_{model_name}.png", dpi=300, bbox_inches="tight")
            plt.close()
    except Exception as exc:
        (OUTPUT_DIR / f"ERROR_SHAP_{comparison_name}_{model_name}.txt").write_text(repr(exc), encoding="utf-8")


def plot_roc_curves(comparison_name: str, model_results: Dict[str, Dict[str, object]]) -> None:
    if not HAS_MATPLOTLIB:
        return

    plt.figure(figsize=(5, 5))
    for model_name, res in model_results.items():
        fpr, tpr, _ = roc_curve(res["y_true"], res["y_prob"])
        plt.plot(fpr, tpr, linewidth=1, label=f"{model_name} AUC={res['pooled_auc']:.3f}")

    plt.plot([0, 1], [0, 1], "--", linewidth=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(comparison_name)
    plt.legend(fontsize=6, frameon=False)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"ROC_{comparison_name}.png", dpi=300, bbox_inches="tight")
    plt.close()


def result_row(comparison_name: str, model_name: str, result: Dict[str, object], meta: Dict[str, object]) -> Dict[str, object]:
    return {
        "Comparison": comparison_name,
        "Model": model_name,
        "Positive_Class": meta["positive_name"],
        "Negative_Class": meta["negative_name"],
        "N": meta["n_samples"],
        "N_Imaging_Features": meta["n_imaging_features"],
        "Expected_Manuscript_Features": meta["expected_imaging_features"],
        "Feature_Warning": meta["feature_warning"],
        "Covariates_Used": "; ".join(meta["covariates_used"]),
        "Medication_Covariates_Found": "; ".join(meta["medication_covariates_found"]),
        "ROC_AUC": f"{result['roc_auc_mean']:.4f} ± {result['roc_auc_std']:.4f}",
        "Accuracy": f"{result['accuracy_mean']:.4f} ± {result['accuracy_std']:.4f}",
        "Precision": f"{result['precision_mean']:.4f} ± {result['precision_std']:.4f}",
        "Recall": f"{result['recall_mean']:.4f} ± {result['recall_std']:.4f}",
        "F1": f"{result['f1_mean']:.4f} ± {result['f1_std']:.4f}",
        "Average_Precision": f"{result['avg_precision_mean']:.4f} ± {result['avg_precision_std']:.4f}",
        "Composite_Score": f"{result['composite_score']:.4f}",
        "Pooled_AUC": f"{result['pooled_auc']:.4f}",
        "Pooled_Reversed_AUC": f"{result['pooled_reversed_auc']:.4f}",
        "Pooled_Corrected_AUC": f"{result['pooled_corrected_auc']:.4f}",
        "AUC_Direction_Note": result["auc_direction_note"],
    }


def get_best_imaging_model(model_results: Dict[str, Dict[str, object]]) -> Tuple[Optional[str], Optional[Dict[str, object]]]:
    best_name, best_result, best_score = None, None, -np.inf
    for name, result in model_results.items():
        if name == "Demographic_Baseline":
            continue
        score = result.get("composite_score", -np.inf)
        if score > best_score:
            best_name, best_result, best_score = name, result, score
    return best_name, best_result



# Main

def main() -> None:
    if not os.path.exists(CFG.input_file):
        raise FileNotFoundError(
            f"Cannot find {CFG.input_file}. Place the private feature file in the same folder "
            f"as this script or edit CFG.input_file."
        )

    df = pd.read_excel(CFG.input_file)
    df = clean_columns(df)

    validation = validate_input(df)
    print(json.dumps(validation, indent=2, ensure_ascii=False))

    model_names = ["Logistic", "RandomForest"] if CFG.fast_test_mode else [
        "XGBoost",
        "RandomForest",
        "SVM",
        "Logistic",
        "GradientBoosting",
    ]

    all_rows: List[Dict[str, object]] = []
    run_warnings: List[str] = []
    if "medication_warning" in validation:
        run_warnings.append(validation["medication_warning"])

    for comparison_name, positive_code, negative_code in COMPARISONS:
        print("\n" + "=" * 80)
        print(f"{comparison_name}: positive={GROUP_MAPPING[positive_code]}, negative={GROUP_MAPPING[negative_code]}")
        print("=" * 80)

        X, y, imaging_cols, covariates, X_baseline, meta = prepare_contrast(df, positive_code, negative_code)
        print(json.dumps({k: v for k, v in meta.items() if k not in ["feature_warning"]}, indent=2, ensure_ascii=False))

        if meta["feature_warning"]:
            print("WARNING:", meta["feature_warning"])
            run_warnings.append(f"{comparison_name}: {meta['feature_warning']}")
        if len(meta["medication_covariates_found"]) == 0:
            run_warnings.append(f"{comparison_name}: No medication covariate column found.")

        model_results: Dict[str, Dict[str, object]] = {}

        # Demographic baseline
        print("  Running demographic baseline...")
        baseline = run_demographic_baseline(X_baseline, y)
        model_results["Demographic_Baseline"] = baseline
        baseline["fold_metrics"].to_csv(OUTPUT_DIR / f"fold_metrics_{comparison_name}_Demographic_Baseline.csv", index=False)
        all_rows.append(result_row(comparison_name, "Demographic_Baseline", baseline, meta))
        print(
            f"    Baseline pooled AUC={baseline['pooled_auc']:.4f}; "
            f"reversed={baseline['pooled_reversed_auc']:.4f}; "
            f"corrected={baseline['pooled_corrected_auc']:.4f}"
        )

        # Imaging models
        for model_name in model_names:
            print(f"  Running imaging model: {model_name}")
            try:
                result = run_nested_model(X, y, imaging_cols, covariates, model_name)
                model_results[model_name] = result
                result["fold_metrics"].to_csv(OUTPUT_DIR / f"fold_metrics_{comparison_name}_{model_name}.csv", index=False)

                with open(OUTPUT_DIR / f"best_params_{comparison_name}_{model_name}.json", "w", encoding="utf-8") as f:
                    json.dump(result["best_params"], f, indent=2, ensure_ascii=False)

                with open(OUTPUT_DIR / f"selected_features_{comparison_name}_{model_name}.json", "w", encoding="utf-8") as f:
                    json.dump(result["selected_features"], f, indent=2, ensure_ascii=False)

                all_rows.append(result_row(comparison_name, model_name, result, meta))
                print(
                    f"    {model_name}: AUC={result['roc_auc_mean']:.4f} ± {result['roc_auc_std']:.4f}, "
                    f"Composite={result['composite_score']:.4f}"
                )
            except Exception as exc:
                error_file = OUTPUT_DIR / f"ERROR_{comparison_name}_{model_name}.txt"
                error_file.write_text(repr(exc), encoding="utf-8")
                print(f"    ERROR in {comparison_name} / {model_name}: {repr(exc)}")

        best_name, best_result = get_best_imaging_model(model_results)
        if best_name is not None and best_result is not None:
            print(f"  Best imaging model for interpretation: {best_name}")
            save_interpretation_outputs(comparison_name, best_name, best_result)

        plot_roc_curves(comparison_name, model_results)

    performance = pd.DataFrame(all_rows)
    performance.to_csv(OUTPUT_DIR / "ALL_MODEL_PERFORMANCE.csv", index=False)

    run_info = {
        "configuration": asdict(CFG),
        "group_mapping": GROUP_MAPPING,
        "comparisons": COMPARISONS,
        "table_s1_optimized_values": TABLE_S1_OPTIMIZED_VALUES,
        "package_versions": package_versions(),
        "warnings": run_warnings,
        "shap_available": HAS_SHAP,
        "matplotlib_available": HAS_MATPLOTLIB,
    }

    with open(OUTPUT_DIR / "RUN_INFO.json", "w", encoding="utf-8") as f:
        json.dump(run_info, f, indent=2, ensure_ascii=False)

    print("\nDone.")
    print(f"Main results: {OUTPUT_DIR / 'ALL_MODEL_PERFORMANCE.csv'}")
    print(f"Run information: {OUTPUT_DIR / 'RUN_INFO.json'}")


if __name__ == "__main__":
    main()
