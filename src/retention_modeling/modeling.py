from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

from .config import PipelineConfig
from .evaluation import compute_classification_metrics


@dataclass(slots=True)
class FitArtifacts:
    model_name: str
    best_estimator: Pipeline
    best_params: dict[str, Any]
    cv_best_score: float
    metrics: dict[str, Any]
    train_time_seconds: float
    inference_time_ms_per_sample: float


def split_dataset(
    user_level_df: pd.DataFrame,
    config: PipelineConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, list[str], list[str]]:
    target = user_level_df["label"].astype(int)
    feature_df = user_level_df.drop(columns=["label", "user_id"])

    categorical_cols = [
        col for col in feature_df.columns if feature_df[col].dtype == "object"
    ]
    numeric_cols = [col for col in feature_df.columns if col not in categorical_cols]

    x_train, x_test, y_train, y_test = train_test_split(
        feature_df,
        target,
        test_size=config.test_size,
        stratify=target,
        random_state=config.random_state,
    )
    return x_train, x_test, y_train, y_test, numeric_cols, categorical_cols


def build_preprocessor(numeric_cols: list[str], categorical_cols: list[str]) -> ColumnTransformer:
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", MinMaxScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("cat", categorical_pipe, categorical_cols),
        ],
        remainder="drop",
    )


def model_search_spaces(random_state: int) -> dict[str, tuple[Any, dict[str, list[Any]]]]:
    return {
        "Logistic Regression": (
            LogisticRegression(max_iter=3000, solver="liblinear", random_state=random_state),
            {
                "classifier__C": [1.0, 10.0],
                "classifier__class_weight": [None],
            },
        ),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=random_state),
            {
                "classifier__max_depth": [5, None],
                "classifier__min_samples_leaf": [1, 5],
                "classifier__criterion": ["gini"],
            },
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=random_state, n_estimators=200),
            {
                "classifier__n_estimators": [200],
                "classifier__max_depth": [10, None],
                "classifier__min_samples_leaf": [1, 3],
            },
        ),
        "Multilayer Perceptron": (
            MLPClassifier(max_iter=500, random_state=random_state),
            {
                "classifier__hidden_layer_sizes": [(64,), (128,)],
                "classifier__alpha": [0.0001, 0.001],
                "classifier__learning_rate_init": [0.001],
            },
        ),
        "Gradient Boosting": (
            GradientBoostingClassifier(random_state=random_state),
            {
                "classifier__n_estimators": [100, 200],
                "classifier__learning_rate": [0.05, 0.1],
                "classifier__max_depth": [2, 3],
                "classifier__subsample": [1.0],
            },
        ),
    }


def fit_all_models(
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    numeric_cols: list[str],
    categorical_cols: list[str],
    config: PipelineConfig,
) -> list[FitArtifacts]:
    preprocessor = build_preprocessor(numeric_cols, categorical_cols)
    search_spaces = model_search_spaces(config.random_state)
    cv = StratifiedKFold(n_splits=config.cv_folds, shuffle=True, random_state=config.random_state)

    results: list[FitArtifacts] = []
    for model_name, (classifier, param_grid) in search_spaces.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", classifier),
            ]
        )

        grid = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            scoring="roc_auc",
            cv=cv,
            n_jobs=config.n_jobs,
            refit=True,
            return_train_score=False,
        )

        train_start = perf_counter()
        grid.fit(x_train, y_train)
        train_time = perf_counter() - train_start

        inference_start = perf_counter()
        y_score = _predict_scores(grid.best_estimator_, x_test)
        y_pred = grid.best_estimator_.predict(x_test)
        inference_elapsed = perf_counter() - inference_start
        inference_ms_per_sample = (inference_elapsed / max(len(x_test), 1)) * 1000.0

        metrics = compute_classification_metrics(
            y_true=y_test.to_numpy(),
            y_pred=np.asarray(y_pred),
            y_score=np.asarray(y_score),
        )

        results.append(
            FitArtifacts(
                model_name=model_name,
                best_estimator=grid.best_estimator_,
                best_params=grid.best_params_,
                cv_best_score=float(grid.best_score_),
                metrics=metrics,
                train_time_seconds=float(train_time),
                inference_time_ms_per_sample=float(inference_ms_per_sample),
            )
        )

    return results


def _predict_scores(estimator: Pipeline, x: pd.DataFrame) -> np.ndarray:
    classifier = estimator.named_steps["classifier"]
    if hasattr(classifier, "predict_proba"):
        return estimator.predict_proba(x)[:, 1]
    if hasattr(classifier, "decision_function"):
        raw = estimator.decision_function(x)
        raw = np.asarray(raw)
        raw_min = raw.min()
        raw_max = raw.max()
        if raw_max == raw_min:
            return np.zeros_like(raw, dtype=float)
        return (raw - raw_min) / (raw_max - raw_min)
    raise AttributeError("Classifier does not expose predict_proba or decision_function.")


def model_performance_table(fits: list[FitArtifacts]) -> pd.DataFrame:
    rows = []
    for fit in fits:
        rows.append(
            {
                "Model": fit.model_name,
                "Accuracy": fit.metrics["accuracy"],
                "Precision": fit.metrics["precision"],
                "Recall": fit.metrics["recall"],
                "F1-Score": fit.metrics["f1_score"],
                "AUC": fit.metrics["auc"],
                "Specificity": fit.metrics["specificity"],
                "Training Time (s)": fit.train_time_seconds,
                "Inference Time (ms/sample)": fit.inference_time_ms_per_sample,
            }
        )
    return pd.DataFrame(rows).sort_values("AUC", ascending=False).reset_index(drop=True)


def cv_summary_table(fits: list[FitArtifacts]) -> pd.DataFrame:
    rows = []
    for fit in fits:
        row = {"Model": fit.model_name, "Best CV ROC AUC": fit.cv_best_score}
        row.update({f"Best Param: {k}": v for k, v in fit.best_params.items()})
        rows.append(row)
    return pd.DataFrame(rows).sort_values("Best CV ROC AUC", ascending=False).reset_index(drop=True)


def extract_feature_importance(fit: FitArtifacts) -> pd.DataFrame:
    estimator = fit.best_estimator
    preprocessor = estimator.named_steps["preprocessor"]
    classifier = estimator.named_steps["classifier"]

    feature_names = preprocessor.get_feature_names_out()

    if hasattr(classifier, "feature_importances_"):
        importance = classifier.feature_importances_
    elif hasattr(classifier, "coef_"):
        coef = np.asarray(classifier.coef_)
        importance = np.abs(coef[0])
    else:
        raise ValueError(f"Model {fit.model_name} does not expose feature importances or coefficients.")

    table = pd.DataFrame({"feature": feature_names, "importance": importance})
    table = table.sort_values("importance", ascending=False).reset_index(drop=True)
    return table
