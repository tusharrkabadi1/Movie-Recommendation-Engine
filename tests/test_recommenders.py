import numpy as np
import pandas as pd
import pytest

from src.preprocessing import parse_title, split_by_time, build_catalogue
from src.models import (
    PopularityRecommender,
    ContentRecommender,
    ItemCFRecommender,
    SVDRecommender,
    HybridRecommender,
)
from src.evaluation import ndcg_at_k


def toy_data():
    """Two taste groups: users 1-3 love movies 10-12, users 4-6 love movies 20-22."""
    rows, ts = [], 0
    for user in range(1, 7):
        group_a = user <= 3
        for movie in [10, 11, 12, 20, 21, 22]:
            liked = (movie < 20) == group_a
            ts += 1
            rows.append({"userId": user, "movieId": movie, "rating": 5.0 if liked else 1.0, "timestamp": ts})
    ratings = pd.DataFrame(rows)
    movies = pd.DataFrame({
        "movieId": [10, 11, 12, 20, 21, 22],
        "clean_title": list("ABCDEF"),
        "year": [1990, 1991, 1992, 2010, 2011, 2012],
        "genre_list": [["Comedy"], ["Comedy"], ["Comedy"], ["Horror"], ["Horror"], ["Horror"]],
        "tags": ["funny", "funny", "funny", "scary", "scary", "scary"],
    })
    return ratings, movies


def test_parse_title_moves_article_and_reads_year():
    assert parse_title("Matrix, The (1999)") == ("The Matrix", 1999)
    assert parse_title("Toy Story (1995)") == ("Toy Story", 1995)
    assert parse_title("No Year Here") == ("No Year Here", None)


def test_split_is_chronological_per_user():
    ratings, _ = toy_data()
    split = split_by_time(ratings)
    order = {"train": 0, "validation": 1, "test": 2}
    for _, group in split.groupby("userId"):
        stages = group.sort_values("timestamp")["split"].map(order).to_numpy()
        assert (np.diff(stages) >= 0).all(), "a later rating landed in an earlier split"
    assert set(split["split"]) <= {"train", "validation", "test"}


def test_catalogue_respects_minimum_ratings():
    ratings, movies = toy_data()
    ratings["split"] = "train"
    catalogue = build_catalogue(ratings, movies)
    assert set(catalogue["movieId"]) == {10, 11, 12, 20, 21, 22}   # each has 6 ratings
    ratings = ratings[~((ratings["movieId"] == 22) & (ratings["userId"] > 2))]
    assert 22 not in set(build_catalogue(ratings, movies)["movieId"])


@pytest.mark.parametrize("make", [
    lambda: ItemCFRecommender(neighbours=3),
    lambda: SVDRecommender(factors=2),
    lambda: ContentRecommender(neighbours=3),
])
def test_personal_models_recommend_the_matching_taste_group(make):
    ratings, movies = toy_data()
    ratings["split"] = "train"
    catalogue = build_catalogue(ratings, movies)
    model = make().fit(ratings, catalogue)
    # a new user who loved movie 10 and hated movie 20
    recs, _ = model.recommend(np.array([10, 20]), np.array([5.0, 1.0]), k=2)
    assert set(recs) == {11, 12}


def test_recommend_never_returns_rated_movies():
    ratings, movies = toy_data()
    ratings["split"] = "train"
    catalogue = build_catalogue(ratings, movies)
    model = PopularityRecommender().fit(ratings, catalogue)
    recs, _ = model.recommend(np.array([10, 11]), np.array([4.0, 4.0]), k=4)
    assert not {10, 11} & set(recs)


def test_predictions_stay_on_the_star_scale():
    ratings, movies = toy_data()
    ratings["split"] = "train"
    catalogue = build_catalogue(ratings, movies)
    model = HybridRecommender(SVDRecommender(factors=2), ContentRecommender(neighbours=3), 0.5).fit(ratings, catalogue)
    preds = model.predict(ratings["userId"].to_numpy(), ratings["movieId"].to_numpy())
    assert preds.min() >= 0.5 and preds.max() <= 5.0
    # liked movies should be predicted higher than disliked ones
    assert preds[ratings["rating"] == 5].mean() > preds[ratings["rating"] == 1].mean()


def test_ndcg_perfect_and_empty():
    assert ndcg_at_k([1, 2, 3], {1, 2, 3}, 3) == pytest.approx(1.0)
    assert ndcg_at_k([4, 5, 6], {1, 2}, 3) == 0.0
    assert ndcg_at_k([9, 1], {1}, 2) == pytest.approx(1 / np.log2(3))
