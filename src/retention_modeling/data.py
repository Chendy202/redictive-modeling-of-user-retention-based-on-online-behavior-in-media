from __future__ import annotations

from pathlib import Path
from typing import Tuple

import pandas as pd

from .utils import MOVIELENS_AGE_MAP, MOVIELENS_OCCUPATION_MAP


RATINGS_COLUMNS = ["user_id", "movie_id", "rating", "timestamp"]
USERS_COLUMNS = ["user_id", "gender", "age_code", "occupation_code", "zip_code"]
MOVIES_COLUMNS = ["movie_id", "title", "genres"]


class DataFileMissingError(FileNotFoundError):
    pass


def _assert_exists(path: Path) -> None:
    if not path.exists():
        raise DataFileMissingError(
            f"Required file not found: {path}. "
            "Download MovieLens 1M and place ratings.dat, users.dat, and movies.dat under data/raw/ml-1m/."
        )


def load_movielens_1m(data_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ratings_path = data_dir / "ratings.dat"
    users_path = data_dir / "users.dat"
    movies_path = data_dir / "movies.dat"

    for path in (ratings_path, users_path, movies_path):
        _assert_exists(path)

    ratings = pd.read_csv(
        ratings_path,
        sep="::",
        engine="python",
        names=RATINGS_COLUMNS,
        encoding="latin-1",
    )
    users = pd.read_csv(
        users_path,
        sep="::",
        engine="python",
        names=USERS_COLUMNS,
        encoding="latin-1",
    )
    movies = pd.read_csv(
        movies_path,
        sep="::",
        engine="python",
        names=MOVIES_COLUMNS,
        encoding="latin-1",
    )

    ratings["timestamp"] = pd.to_datetime(ratings["timestamp"], unit="s", utc=True)
    users["age_group"] = users["age_code"].map(MOVIELENS_AGE_MAP).fillna(users["age_code"].astype(str))
    users["occupation_name"] = (
        users["occupation_code"].map(MOVIELENS_OCCUPATION_MAP).fillna(users["occupation_code"].astype(str))
    )
    movies["genre_list"] = movies["genres"].fillna("").apply(lambda x: [g for g in str(x).split("|") if g])

    return ratings, users, movies


def build_interactions(
    ratings: pd.DataFrame,
    users: pd.DataFrame,
    movies: pd.DataFrame,
) -> pd.DataFrame:
    interactions = ratings.merge(users, on="user_id", how="left").merge(movies, on="movie_id", how="left")
    interactions = interactions.sort_values(["user_id", "timestamp", "movie_id"]).reset_index(drop=True)
    return interactions
