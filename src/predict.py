"""Load the trained recommenders and answer questions about users and movies."""

import joblib
import numpy as np
import pandas as pd

from src.config import (
    MODELS_FILE,
    BEST_MODEL_NAME_FILE,
    CATALOGUE_FILE,
    SPLIT_PATH,
    TOP_K,
)


def load_models():
    models = joblib.load(MODELS_FILE)
    with open(BEST_MODEL_NAME_FILE) as file:
        best_name = file.read().strip()
    return models, best_name


def load_catalogue():
    return pd.read_csv(CATALOGUE_FILE).set_index("movieId")


def load_history():
    """Ratings the models were fitted on (train + validation)."""
    ratings = pd.read_parquet(SPLIT_PATH)
    return ratings[ratings["split"] != "test"]


def as_table(movie_ids, scores, catalogue):
    table = catalogue.loc[movie_ids, ["clean_title", "year", "genres", "avg_rating", "n_ratings"]].copy()
    table.insert(0, "rank", np.arange(1, len(movie_ids) + 1))
    table["score"] = scores
    return table.reset_index()


def recommend_for_user(model, user_id, history, catalogue, k=TOP_K):
    """Top-k unseen catalogue movies for an existing user."""
    seen = history[history["userId"] == user_id]
    if seen.empty:
        raise ValueError(f"Unknown user {user_id}")
    ids, scores = model.recommend(seen["movieId"].to_numpy(), seen["rating"].to_numpy(), k=k)
    return as_table(ids, scores, catalogue)


def recommend_for_new_user(model, liked_ids, catalogue, k=TOP_K, disliked_ids=()):
    """
    Cold start: someone who has only said which movies they like (and optionally dislike).
    Liked movies count as 5 stars and disliked as 1 star, then the model folds them in.
    """
    movie_ids = list(liked_ids) + list(disliked_ids)
    ratings = [5.0] * len(liked_ids) + [1.0] * len(disliked_ids)
    ids, scores = model.recommend(np.array(movie_ids), np.array(ratings), k=k)
    return as_table(ids, scores, catalogue)


def similar_movies(model, movie_id, catalogue, k=TOP_K):
    """Movies the model would recommend to someone whose only rating is 5 stars for this movie."""
    ids, scores = model.recommend(np.array([movie_id]), np.array([5.0]), k=k)
    return as_table(ids, scores, catalogue)


def find_movie(catalogue, text):
    """Case-insensitive title search within the catalogue."""
    mask = catalogue["clean_title"].str.contains(text, case=False, regex=False)
    return catalogue[mask].sort_values("n_ratings", ascending=False)


if __name__ == "__main__":

    models, best_name = load_models()
    model = models[best_name]
    catalogue = load_catalogue()
    history = load_history()
    columns = ["rank", "clean_title", "year", "genres"]

    print(f"Model: {best_name}\n")

    print("Top 5 for user 1:")
    print(recommend_for_user(model, 1, history, catalogue, k=5)[columns].to_string(index=False))

    toy_story = find_movie(catalogue, "Toy Story").index[0]
    matrix = find_movie(catalogue, "The Matrix").index[0]
    print("\nNew user who likes Toy Story and The Matrix:")
    print(recommend_for_new_user(model, [toy_story, matrix], catalogue, k=5)[columns].to_string(index=False))

    print("\nSimilar to Toy Story:")
    print(similar_movies(model, toy_story, catalogue, k=5)[columns].to_string(index=False))
