import json
import os
import re

import numpy as np
import pandas as pd

from src.config import (
    RATINGS_PATH,
    MOVIES_PATH,
    TAGS_PATH,
    LINKS_PATH,
    PROCESSED_DIR,
    SPLIT_PATH,
    CATALOGUE_PATH,
    MOVIES_PARQUET,
    REPORTS_DIR,
    DATASET_SUMMARY_FILE,
    TRAIN_FRACTION,
    VALIDATION_FRACTION,
    MIN_RATINGS_IN_CATALOGUE,
)

YEAR_PATTERN = re.compile(r"\((\d{4})\)\s*$")


# --------------------------------------------------
# MOVIES
# --------------------------------------------------

def parse_title(title):
    """'Toy Story (1995)' -> ('Toy Story', 1995). Year is None if missing."""
    title = title.strip()
    match = YEAR_PATTERN.search(title)
    if not match:
        return title, None
    clean = title[: match.start()].strip()
    # "Matrix, The" -> "The Matrix"
    article = re.match(r"^(.*), (The|A|An)$", clean)
    if article:
        clean = f"{article.group(2)} {article.group(1)}"
    return clean, int(match.group(1))


def load_movies():
    movies = pd.read_csv(MOVIES_PATH)
    links = pd.read_csv(LINKS_PATH)
    tags = pd.read_csv(TAGS_PATH)

    parsed = movies["title"].apply(parse_title)
    movies["clean_title"] = [p[0] for p in parsed]
    movies["year"] = [p[1] for p in parsed]
    movies["genre_list"] = movies["genres"].replace("(no genres listed)", "").str.split("|")
    movies["genre_list"] = movies["genre_list"].apply(lambda g: [x for x in g if x])

    # All user tags for a movie as one lower-case text field
    tags["tag"] = tags["tag"].astype(str).str.lower().str.strip()
    tag_text = tags.groupby("movieId")["tag"].apply(lambda t: " | ".join(sorted(set(t))))
    movies["tags"] = movies["movieId"].map(tag_text).fillna("")

    movies = movies.merge(links[["movieId", "imdbId"]], on="movieId", how="left")
    return movies


# --------------------------------------------------
# TIME-BASED SPLIT PER USER
# --------------------------------------------------

def split_by_time(ratings):
    """
    For each user, order ratings by time and label them
    train (first 70%), validation (next 10%) or test (latest 20%).
    Every user appears in every part, and no part sees a later rating.
    """
    ratings = ratings.sort_values(["userId", "timestamp", "movieId"]).copy()
    position = ratings.groupby("userId").cumcount()
    count = ratings.groupby("userId")["movieId"].transform("size")
    share = position / count

    ratings["split"] = np.where(
        share < TRAIN_FRACTION, "train",
        np.where(share < TRAIN_FRACTION + VALIDATION_FRACTION, "validation", "test"),
    )
    return ratings


def build_catalogue(ratings, movies, parts=("train",)):
    """Movies with enough ratings in the given parts become recommendable."""
    seen = ratings[ratings["split"].isin(parts)]
    stats = seen.groupby("movieId")["rating"].agg(n_ratings="size", avg_rating="mean")
    stats = stats[stats["n_ratings"] >= MIN_RATINGS_IN_CATALOGUE]
    catalogue = movies[movies["movieId"].isin(stats.index)].merge(stats, on="movieId")
    return catalogue.sort_values("movieId").reset_index(drop=True)


# --------------------------------------------------
# SUMMARY (used by the dashboard)
# --------------------------------------------------

def build_summary(ratings, movies, catalogue):
    genre_counts = movies.explode("genre_list")["genre_list"].value_counts()
    rated = ratings.merge(movies[["movieId", "year"]], on="movieId")
    per_user = ratings.groupby("userId").size()
    per_movie = ratings.groupby("movieId").size()
    yearly = pd.to_datetime(ratings["timestamp"], unit="s").dt.year.value_counts().sort_index()
    return {
        "ratings": int(len(ratings)),
        "users": int(ratings["userId"].nunique()),
        "movies": int(len(movies)),
        "rated_movies": int(ratings["movieId"].nunique()),
        "catalogue_movies": int(len(catalogue)),
        "density": float(len(ratings) / (ratings["userId"].nunique() * ratings["movieId"].nunique())),
        "mean_rating": float(ratings["rating"].mean()),
        "median_ratings_per_user": float(per_user.median()),
        "share_movies_under_5": float((per_movie < 5).mean()),
        "start_date": str(pd.to_datetime(ratings["timestamp"].min(), unit="s").date()),
        "end_date": str(pd.to_datetime(ratings["timestamp"].max(), unit="s").date()),
        "rating_distribution": {str(k): int(v) for k, v in ratings["rating"].value_counts().sort_index().items()},
        "genres": {k: int(v) for k, v in genre_counts.items()},
        "ratings_per_year": {str(k): int(v) for k, v in yearly.items()},
        "movie_decades": {
            str(int(k)): int(v)
            for k, v in (rated["year"].dropna() // 10 * 10).value_counts().sort_index().items()
        },
        "split_sizes": {k: int(v) for k, v in ratings["split"].value_counts().items()},
    }


if __name__ == "__main__":

    ratings = pd.read_csv(RATINGS_PATH)
    movies = load_movies()
    print(f"Ratings: {len(ratings):,} | users: {ratings['userId'].nunique()} | movies: {len(movies):,}")

    ratings = split_by_time(ratings)
    print("\nSplit sizes:")
    print(ratings["split"].value_counts().to_string())

    catalogue = build_catalogue(ratings, movies)
    print(f"\nCatalogue (>= {MIN_RATINGS_IN_CATALOGUE} training ratings): {len(catalogue):,} movies")

    test = ratings[ratings["split"] == "test"]
    covered = test["movieId"].isin(catalogue["movieId"]).mean()
    print(f"Test ratings whose movie is in the catalogue: {covered:.1%}")

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)
    ratings.to_parquet(SPLIT_PATH, index=False)
    movies.to_parquet(MOVIES_PARQUET, index=False)
    catalogue.to_parquet(CATALOGUE_PATH, index=False)

    with open(DATASET_SUMMARY_FILE, "w") as file:
        json.dump(build_summary(ratings, movies, catalogue), file, indent=4)

    print("\nSaved:", SPLIT_PATH, "|", CATALOGUE_PATH, "|", DATASET_SUMMARY_FILE)
