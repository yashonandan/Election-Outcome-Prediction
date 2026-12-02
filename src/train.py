"""Model training, comparison, evaluation, persistence, and SHAP analysis."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from src.preprocessing import (
    CATEGORICAL_FEATURES,
    MODEL_FEATURES,
    NUMERIC_FEATURES,
    build_feature_schema,
    get_model_frame,
)
from src.utils import save_joblib, save_json


LOGGER = logging.getLogger(__name__)


def _make_one_hot_encoder() -> OneHotEncoder:
    """Create an encoder compatible with multiple scikit-learn versions."""

    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def build_preprocessor() -> ColumnTransformer:
    """Build a reusable preprocessing pipeline for numeric and categorical inputs."""

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", _make_one_hot_encoder()),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def build_model_candidates(y_train: pd.Series, random_state: int = 42) -> Dict[str, object]:
    """Define all algorithms required by the project."""

    models: Dict[str, object] = {
        "Decision Tree": DecisionTreeClassifier(
            random_state=random_state,
            class_weight="balanced",
            max_depth=None,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            random_state=random_state,
            class_weight="balanced",
            n_jobs=-1,
        ),
        "Support Vector Machine": SVC(
            kernel="rbf",
            probability=True,
            class_weight="balanced",
            random_state=random_state,
        ),
    }

    # XGBoost is imported lazily so the rest of the pipeline still reports a
    # clear message if the dependency is unavailable in a local environment.
    try:
        from xgboost import XGBClassifier

        positive = max(int((y_train == 1).sum()), 1)
        negative = max(int((y_train == 0).sum()), 1)
        models["XGBoost"] = XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            scale_pos_weight=negative / positive,
            random_state=random_state,
            n_jobs=-1,
        )
    except ImportError:
        LOGGER.warning("xgboost is not installed; skipping XGBoost until requirements are installed.")

    return models


def _positive_probability(model: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """Return positive-class probabilities for any classifier in the project."""

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X)
        return probabilities[:, 1]
    scores = model.decision_function(X)
    return (scores - scores.min()) / (scores.max() - scores.min())


def _cross_validation_score(model: Pipeline, X: pd.DataFrame, y: pd.Series) -> float:
    """Compute a safe stratified cross-validation F1 score."""

    class_counts = y.value_counts()
    if len(class_counts) < 2 or class_counts.min() < 2:
        return float("nan")

    splits = min(5, int(class_counts.min()))
    cv = StratifiedKFold(n_splits=splits, shuffle=True, random_state=42)
    scores = cross_val_score(model, X, y, cv=cv, scoring="f1", n_jobs=-1)
    return float(np.mean(scores))


def evaluate_candidate(
    name: str,
    estimator: object,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    X_full: pd.DataFrame,
    y_full: pd.Series,
) -> Tuple[Pipeline, Dict[str, object]]:
    """Fit one algorithm and compute the required evaluation metrics."""

    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", estimator),
        ]
    )
    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    probabilities = _positive_probability(pipeline, X_test)

    roc_auc = float("nan")
    if len(np.unique(y_test)) == 2:
        roc_auc = float(roc_auc_score(y_test, probabilities))

    metrics = {
        "model": name,
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1_score": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": roc_auc,
        "cross_validation_f1": _cross_validation_score(pipeline, X_full, y_full),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
    }
    return pipeline, metrics


def save_roc_curve(model_name: str, pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series, reports_dir: Path) -> None:
    """Save a ROC curve for a fitted model."""

    if len(np.unique(y_test)) != 2:
        return

    probabilities = _positive_probability(pipeline, X_test)
    false_positive_rate, true_positive_rate, _ = roc_curve(y_test, probabilities)
    auc_score = roc_auc_score(y_test, probabilities)

    plt.figure(figsize=(7, 6))
    plt.plot(false_positive_rate, true_positive_rate, label=f"AUC = {auc_score:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve - {model_name}")
    plt.legend(loc="lower right")
    plt.tight_layout()
    path = reports_dir / "figures" / f"roc_curve_{model_name.lower().replace(' ', '_')}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=160, bbox_inches="tight")
    plt.close()


def get_transformed_feature_names(preprocessor: ColumnTransformer) -> List[str]:
    """Return readable feature names after one-hot encoding."""

    try:
        return list(preprocessor.get_feature_names_out())
    except AttributeError:
        return MODEL_FEATURES


def save_model_importance(best_pipeline: Pipeline, reports_dir: Path) -> pd.DataFrame:
    """Save model-native feature importance when the estimator exposes it."""

    preprocessor = best_pipeline.named_steps["preprocessor"]
    classifier = best_pipeline.named_steps["classifier"]
    feature_names = get_transformed_feature_names(preprocessor)

    if hasattr(classifier, "feature_importances_"):
        importance = classifier.feature_importances_
    elif hasattr(classifier, "coef_"):
        importance = np.abs(classifier.coef_).ravel()
    else:
        importance = np.zeros(len(feature_names))

    importance_df = (
        pd.DataFrame({"feature": feature_names, "importance": importance})
        .sort_values("importance", ascending=False)
        .head(50)
    )
    importance_df.to_csv(reports_dir / "feature_importance.csv", index=False)
    return importance_df


def _positive_shap_values(shap_values: object) -> np.ndarray:
    """Extract positive-class SHAP values across SHAP return formats."""

    if isinstance(shap_values, list):
        values = shap_values[1] if len(shap_values) > 1 else shap_values[0]
    elif hasattr(shap_values, "values"):
        values = shap_values.values
    else:
        values = np.asarray(shap_values)

    values = np.asarray(values)
    if values.ndim == 3:
        values = values[:, :, 1] if values.shape[2] > 1 else values[:, :, 0]
    return values


def generate_shap_artifacts(best_pipeline: Pipeline, X: pd.DataFrame, reports_dir: Path, max_samples: int = 200) -> None:
    """Generate SHAP feature importance, summary plot, and bar plot."""

    try:
        import shap
    except ImportError:
        LOGGER.warning("shap is not installed; install requirements to generate SHAP plots.")
        return

    sample_size = min(max_samples, len(X))
    sample = X.sample(sample_size, random_state=42) if len(X) > sample_size else X.copy()
    preprocessor = best_pipeline.named_steps["preprocessor"]
    classifier = best_pipeline.named_steps["classifier"]
    transformed = preprocessor.transform(sample)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    feature_names = get_transformed_feature_names(preprocessor)

    # Tree-based explainers are fast for Decision Tree, Random Forest, and XGBoost.
    if hasattr(classifier, "feature_importances_"):
        explainer = shap.TreeExplainer(classifier)
        shap_values = explainer.shap_values(transformed)
    else:
        background = transformed[: min(50, transformed.shape[0])]
        explainer = shap.KernelExplainer(lambda data: classifier.predict_proba(data)[:, 1], background)
        shap_values = explainer.shap_values(transformed, nsamples=100)

    values = _positive_shap_values(shap_values)
    shap_importance = (
        pd.DataFrame({"feature": feature_names, "mean_abs_shap": np.abs(values).mean(axis=0)})
        .sort_values("mean_abs_shap", ascending=False)
        .head(50)
    )
    shap_importance.to_csv(reports_dir / "shap_feature_importance.csv", index=False)

    plt.figure()
    shap.summary_plot(values, transformed, feature_names=feature_names, show=False, max_display=20)
    plt.tight_layout()
    plt.savefig(reports_dir / "figures" / "shap_summary_plot.png", dpi=160, bbox_inches="tight")
    plt.close()

    plt.figure()
    shap.summary_plot(values, transformed, feature_names=feature_names, plot_type="bar", show=False, max_display=20)
    plt.tight_layout()
    plt.savefig(reports_dir / "figures" / "shap_bar_plot.png", dpi=160, bbox_inches="tight")
    plt.close()


def save_supporting_artifacts(best_pipeline: Pipeline, processed_df: pd.DataFrame, models_dir: Path, reports_dir: Path) -> None:
    """Save the trained model and feature schema."""

    save_joblib(best_pipeline, models_dir / "model.pkl")
    schema = build_feature_schema(processed_df)
    save_json(schema, models_dir / "feature_schema.json")
    save_model_importance(best_pipeline, reports_dir)


def train_and_compare_models(
    processed_df: pd.DataFrame,
    models_dir: Path,
    reports_dir: Path,
    random_state: int = 42,
    skip_shap: bool = False,
) -> Dict[str, object]:
    """Train all required algorithms, compare them, and save the best model."""

    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "figures").mkdir(parents=True, exist_ok=True)

    X, y = get_model_frame(processed_df)
    if y.nunique() < 2:
        raise ValueError("Training requires both winner and non-winner examples.")

    stratify = y if y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=random_state,
        stratify=stratify,
    )

    fitted_models: Dict[str, Pipeline] = {}
    metric_rows: List[Dict[str, object]] = []

    for model_name, estimator in build_model_candidates(y_train, random_state=random_state).items():
        LOGGER.info("Training %s", model_name)
        pipeline, metrics = evaluate_candidate(model_name, estimator, X_train, X_test, y_train, y_test, X, y)
        fitted_models[model_name] = pipeline
        metric_rows.append(metrics)
        save_roc_curve(model_name, pipeline, X_test, y_test, reports_dir)

    comparison = pd.DataFrame(metric_rows).sort_values(
        by=["f1_score", "roc_auc", "accuracy"],
        ascending=False,
        na_position="last",
    )
    comparison.to_csv(reports_dir / "model_comparison.csv", index=False)

    best_model_name = str(comparison.iloc[0]["model"])
    LOGGER.info("Best model selected automatically: %s", best_model_name)

    # Refit the selected algorithm on the full cleaned dataset before saving.
    best_estimator = fitted_models[best_model_name].named_steps["classifier"]
    best_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", best_estimator),
        ]
    )
    best_pipeline.fit(X, y)

    save_supporting_artifacts(best_pipeline, processed_df, models_dir, reports_dir)
    if not skip_shap:
        generate_shap_artifacts(best_pipeline, X, reports_dir)

    save_json(
        {
            "best_model": best_model_name,
            "metrics": comparison.to_dict(orient="records"),
            "model_features": MODEL_FEATURES,
        },
        models_dir / "training_summary.json",
    )

    return {
        "best_model": best_model_name,
        "comparison": comparison,
        "model_path": models_dir / "model.pkl",
    }

