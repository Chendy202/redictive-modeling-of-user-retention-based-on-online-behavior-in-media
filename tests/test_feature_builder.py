from __future__ import annotations

import pandas as pd

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from retention_modeling.features import FeatureBuilder


def test_feature_builder_last_gap_generates_expected_columns() -> None:
    timestamps = pd.date_range("2001-01-01", periods=25, freq="7D", tz="UTC")
    df = pd.DataFrame(
        {
            "user_id": [1] * 25,
            "movie_id": list(range(1, 26)),
            "rating": [4] * 25,
            "timestamp": timestamps,
            "gender": ["M"] * 25,
            "age_group": ["25-34"] * 25,
            "occupation_name": ["programmer"] * 25,
            "occupation_code": [12] * 25,
            "zip_code": ["12345"] * 25,
            "genre_list": [["Drama", "Action"]] * 25,
        }
    )

    builder = FeatureBuilder(threshold_days=30, min_history_interactions=20, label_strategy="last_gap")
    out = builder.build(df)

    assert len(out) == 1
    assert "rating_frequency_per_day" in out.columns
    assert "avg_inter_rating_time_days" in out.columns
    assert "genre_diversity_entropy" in out.columns
    assert "genre_affinity_drama" in out.columns
    assert out["label"].iloc[0] == 1
