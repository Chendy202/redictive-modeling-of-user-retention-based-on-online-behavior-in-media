from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Iterable

import numpy as np
import pandas as pd
from scipy.stats import entropy

from .utils import GENRE_COLUMNS, safe_divide, zip_to_region

SECONDS_PER_DAY = 24 * 60 * 60


@dataclass(slots=True)
class FeatureBuilder:
    threshold_days: int = 30
    min_history_interactions: int = 20
    label_strategy: str = "last_gap"

    def build(self, interactions: pd.DataFrame) -> pd.DataFrame:
        if self.label_strategy not in {"last_gap", "end_window"}:
            raise ValueError("label_strategy must be 'last_gap' or 'end_window'.")

        dataset_end = interactions["timestamp"].max()
        records: list[dict] = []

        for user_id, user_df in interactions.groupby("user_id", sort=False):
            user_df = user_df.sort_values("timestamp").reset_index(drop=True)
            if len(user_df) < self.min_history_interactions:
                continue

            record = self._build_single_user_record(user_id=user_id, user_df=user_df, dataset_end=dataset_end)
            if record is not None:
                records.append(record)

        return pd.DataFrame(records)

    def _build_single_user_record(
        self,
        user_id: int,
        user_df: pd.DataFrame,
        dataset_end: pd.Timestamp,
    ) -> dict | None:
        if self.label_strategy == "last_gap":
            if len(user_df) < self.min_history_interactions + 1:
                return None
            history_df = user_df.iloc[:-1].copy()
            future_gap_days = (user_df["timestamp"].iloc[-1] - user_df["timestamp"].iloc[-2]).total_seconds() / SECONDS_PER_DAY
            label = int(future_gap_days <= self.threshold_days)
            reference_end = dataset_end
        else:
            history_df = user_df.copy()
            future_gap_days = (dataset_end - user_df["timestamp"].iloc[-1]).total_seconds() / SECONDS_PER_DAY
            label = int(future_gap_days <= self.threshold_days)
            reference_end = dataset_end

        if len(history_df) < self.min_history_interactions:
            return None

        base_row = history_df.iloc[-1]
        timestamps_ns = history_df["timestamp"].astype("int64").to_numpy()
        ratings = history_df["rating"].astype(float).to_numpy()
        num_ratings = len(history_df)

        first_ts = history_df["timestamp"].iloc[0]
        last_ts = history_df["timestamp"].iloc[-1]
        active_span_days = max((last_ts - first_ts).total_seconds() / SECONDS_PER_DAY, 1.0)

        daily_counts = history_df.assign(day=history_df["timestamp"].dt.date).groupby("day").size()
        weekly_counts = history_df.assign(week=history_df["timestamp"].dt.tz_localize(None).dt.to_period("W").astype(str)).groupby("week").size()

        hour_series = history_df["timestamp"].dt.hour
        dow_series = history_df["timestamp"].dt.dayofweek

        inter_times = np.diff(timestamps_ns).astype(float) / (1_000_000_000.0 * SECONDS_PER_DAY)
        if inter_times.size == 0:
            inter_times = np.array([0.0], dtype=float)

        genre_proportions = self._genre_proportions(history_df)
        genre_entropy = self._genre_entropy(genre_proportions)

        record = {
            "user_id": user_id,
            "label": label,
            "future_gap_days": future_gap_days,
            "rating_count": num_ratings,
            "mean_rating": float(np.mean(ratings)),
            "rating_variance": float(np.var(ratings)),
            "rating_std": float(np.std(ratings)),
            "rating_min": float(np.min(ratings)),
            "rating_max": float(np.max(ratings)),
            "rating_frequency_per_day": num_ratings / active_span_days,
            "active_span_days": active_span_days,
            "avg_inter_rating_time_days": float(np.mean(inter_times)),
            "median_inter_rating_time_days": float(np.median(inter_times)),
            "std_inter_rating_time_days": float(np.std(inter_times)),
            "recency_days": max((reference_end - last_ts).total_seconds() / SECONDS_PER_DAY, 0.0),
            "binge_index": int(daily_counts.max()),
            "ratings_std_per_week": float(np.std(weekly_counts.to_numpy(dtype=float))) if len(weekly_counts) > 1 else 0.0,
            "ratings_mean_per_week": float(np.mean(weekly_counts.to_numpy(dtype=float))),
            "weekend_ratio": safe_divide(int((dow_series >= 5).sum()), num_ratings),
            "morning_ratio": safe_divide(int(((hour_series >= 5) & (hour_series < 12)).sum()), num_ratings),
            "afternoon_ratio": safe_divide(int(((hour_series >= 12) & (hour_series < 17)).sum()), num_ratings),
            "evening_ratio": safe_divide(int(((hour_series >= 17) & (hour_series < 22)).sum()), num_ratings),
            "night_ratio": safe_divide(int(((hour_series >= 22) | (hour_series < 5)).sum()), num_ratings),
            "genre_diversity_entropy": genre_entropy,
            "top_genre_share": max(genre_proportions.values()) if genre_proportions else 0.0,
            "unique_movies": int(history_df["movie_id"].nunique()),
            "rewatch_ratio": 1.0 - safe_divide(history_df["movie_id"].nunique(), num_ratings, default=1.0),
            "gender": str(base_row["gender"]),
            "age_group": str(base_row["age_group"]),
            "age_code": int(base_row["age_code"]) if "age_code" in history_df.columns else np.nan,
            "occupation_name": str(base_row["occupation_name"]),
            "occupation_code": int(base_row["occupation_code"]),
            "zip_region": zip_to_region(base_row["zip_code"]),
        }

        for genre in GENRE_COLUMNS:
            normalized_name = self._normalize_genre_column_name(genre)
            record[f"genre_affinity_{normalized_name}"] = genre_proportions.get(genre, 0.0)

        return record

    def _genre_proportions(self, history_df: pd.DataFrame) -> dict[str, float]:
        counts = {genre: 0.0 for genre in GENRE_COLUMNS}
        total = float(len(history_df))
        if total == 0:
            return counts

        for genres in history_df["genre_list"]:
            genres = genres if isinstance(genres, Iterable) and not isinstance(genres, str) else [genres]
            genres = [g for g in genres if g]
            if not genres:
                continue
            for genre in genres:
                if genre in counts:
                    counts[genre] += 1.0

        return {genre: safe_divide(count, total) for genre, count in counts.items()}

    def _genre_entropy(self, genre_proportions: dict[str, float]) -> float:
        probs = np.array([value for value in genre_proportions.values() if value > 0], dtype=float)
        if probs.size == 0:
            return 0.0
        probs = probs / probs.sum()
        return float(entropy(probs, base=np.e))

    @staticmethod
    def _normalize_genre_column_name(genre: str) -> str:
        return (
            genre.lower()
            .replace("'", "")
            .replace("-", "_")
            .replace(" ", "_")
        )
