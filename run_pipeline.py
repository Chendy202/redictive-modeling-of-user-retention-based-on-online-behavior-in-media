from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import pandas as pd

from retention_modeling.config import PipelineConfig
from retention_modeling.data import build_interactions, load_movielens_1m
from retention_modeling.features import FeatureBuilder
from retention_modeling.modeling import (
    cv_summary_table,
    extract_feature_importance,
    fit_all_models,
    model_performance_table,
    split_dataset,
)
from retention_modeling.plots import (
    save_class_histogram,
    save_confusion_matrices,
    save_feature_boxplots,
    save_feature_importance,
    save_metric_comparison,
    save_precision_recall_curves,
    save_roc_curves,
)
from retention_modeling.utils import ensure_dir, save_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the full user-retention modeling pipeline.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory containing ratings.dat, users.dat, and movies.dat")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for processed data, tables, metrics, and figures")
    parser.add_argument("--threshold-days", type=int, default=30, help="Retention threshold in days")
    parser.add_argument("--min-history-interactions", type=int, default=20, help="Minimum number of historical interactions per user")
    parser.add_argument("--test-size", type=float, default=0.20, help="Held-out test fraction")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed")
    parser.add_argument("--cv-folds", type=int, default=5, help="Number of stratified CV folds")
    parser.add_argument("--label-strategy", choices=["last_gap", "end_window"], default="last_gap", help="Retention label construction strategy")
    parser.add_argument("--n-jobs", type=int, default=-1, help="Parallel jobs for GridSearchCV")
    return parser.parse_args()


def summary_tables(user_level_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    breakdown_rows = []
    total_users = len(user_level_df)
    for label_value, group in user_level_df.groupby("label"):
        occupation_mode = group["occupation_name"].mode()
        breakdown_rows.append(
            {
                "label": int(label_value),
                "user_count": int(len(group)),
                "percent_users": float(len(group) / total_users * 100.0),
                "avg_ratings_per_user": float(group["rating_count"].mean()),
                "avg_age_code": float(group["age_code"].mean()),
                "pct_male": float((group["gender"] == "M").mean() * 100.0),
                "pct_female": float((group["gender"] == "F").mean() * 100.0),
                "top_occupation": occupation_mode.iloc[0] if not occupation_mode.empty else "NA",
            }
        )
    class_breakdown = pd.DataFrame(breakdown_rows).sort_values("label").reset_index(drop=True)

    feature_summary = (
        user_level_df.groupby("label")[[
            "rating_frequency_per_day",
            "avg_inter_rating_time_days",
            "genre_diversity_entropy",
            "binge_index",
            "recency_days",
            "rating_variance",
            "mean_rating",
            "genre_affinity_drama",
            "genre_affinity_action",
            "genre_affinity_comedy",
        ]]
        .mean()
        .reset_index()
    )

    return class_breakdown, feature_summary


def main() -> None:
    args = parse_args()
    config = PipelineConfig(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        threshold_days=args.threshold_days,
        min_history_interactions=args.min_history_interactions,
        test_size=args.test_size,
        random_state=args.random_state,
        cv_folds=args.cv_folds,
        label_strategy=args.label_strategy,
        n_jobs=args.n_jobs,
    )

    processed_dir = ensure_dir(config.output_dir / "processed")
    tables_dir = ensure_dir(config.output_dir / "tables")
    metrics_dir = ensure_dir(config.output_dir / "metrics")
    figures_dir = ensure_dir(config.output_dir / "figures")

    ratings, users, movies = load_movielens_1m(config.data_dir)
    interactions = build_interactions(ratings=ratings, users=users, movies=movies)

    feature_builder = FeatureBuilder(
        threshold_days=config.threshold_days,
        min_history_interactions=config.min_history_interactions,
        label_strategy=config.label_strategy,
    )
    user_level_df = feature_builder.build(interactions)
    if user_level_df.empty:
        raise RuntimeError("No user-level records were generated. Check the dataset path and label strategy.")

    save_csv(user_level_df, processed_dir / "user_level_dataset.csv")

    class_breakdown, feature_summary = summary_tables(user_level_df)
    save_csv(class_breakdown, tables_dir / "table_class_breakdown.csv")
    save_csv(feature_summary, tables_dir / "table_feature_summary.csv")

    x_train, x_test, y_train, y_test, numeric_cols, categorical_cols = split_dataset(user_level_df, config)
    fits = fit_all_models(x_train, x_test, y_train, y_test, numeric_cols, categorical_cols, config)

    performance_df = model_performance_table(fits)
    save_csv(performance_df, metrics_dir / "model_performance.csv")

    cv_df = cv_summary_table(fits)
    save_csv(cv_df, metrics_dir / "cv_summary.csv")

    best_fit = max(fits, key=lambda fit: fit.metrics["auc"])
    importance_df = extract_feature_importance(best_fit)
    save_csv(importance_df, tables_dir / "table_feature_importance.csv")

    best_params_serializable = {
        fit.model_name: {key: str(value) for key, value in fit.best_params.items()} for fit in fits
    }
    with open(metrics_dir / "best_params.json", "w", encoding="utf-8") as fp:
        json.dump(best_params_serializable, fp, indent=2)

    save_class_histogram(user_level_df, figures_dir / "figure2_class_histogram.png")
    save_feature_boxplots(user_level_df, figures_dir / "figure3_feature_boxplots.png")
    save_roc_curves(fits, figures_dir / "figure4_roc_curves.png")
    save_precision_recall_curves(fits, figures_dir / "figure5_precision_recall_curves.png")
    save_confusion_matrices(fits, figures_dir / "figure6_confusion_matrices.png")
    save_metric_comparison(performance_df, figures_dir / "figure7_metric_comparison.png")
    save_feature_importance(importance_df, figures_dir / "figure8_feature_importance.png")

    print("Pipeline finished successfully.")
    print(f"Outputs written to: {config.output_dir}")


if __name__ == "__main__":
    main()
