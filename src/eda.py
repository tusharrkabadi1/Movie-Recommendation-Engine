import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import SPLIT_PATH, MOVIES_PARQUET, FIGURES_DIR, RELEVANT_RATING

SURFACE = "#151b23"
GRID = "#262f3a"
TEXT = "#eef2f6"
MUTED = "#9aa7b4"
BLUE = "#338ced"
ORANGE = "#e76624"


def styled_axes(figsize=(10, 5)):
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    ax.tick_params(colors=MUTED)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(GRID)
    ax.title.set_color(TEXT)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    return fig, ax


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, name), dpi=140, facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":

    ratings = pd.read_parquet(SPLIT_PATH)
    movies = pd.read_parquet(MOVIES_PARQUET)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    n_users, n_movies = ratings["userId"].nunique(), ratings["movieId"].nunique()
    per_user = ratings.groupby("userId").size()
    per_movie = ratings.groupby("movieId").size().sort_values(ascending=False)

    print("\n========== DATASET OVERVIEW ==========")
    print(f"Ratings: {len(ratings):,} | users: {n_users} | rated movies: {n_movies:,}")
    print(f"Matrix density: {len(ratings) / (n_users * n_movies):.2%} of user-movie pairs are rated")
    print(f"Mean rating: {ratings['rating'].mean():.2f} | share >= {RELEVANT_RATING}: "
          f"{(ratings['rating'] >= RELEVANT_RATING).mean():.1%}")

    print("\n========== USER ACTIVITY ==========")
    print(f"Ratings per user: min {per_user.min()}, median {per_user.median():.0f}, max {per_user.max()}")
    print(f"Top 10% of users give {per_user.nlargest(int(n_users * 0.1)).sum() / len(ratings):.1%} of ratings")

    print("\n========== LONG TAIL OF MOVIES ==========")
    print(f"Movies rated once: {(per_movie == 1).mean():.1%}")
    print(f"Movies rated < 5 times: {(per_movie < 5).mean():.1%}")
    top_share = per_movie.head(int(n_movies * 0.1)).sum() / len(ratings)
    print(f"Top 10% of movies receive {top_share:.1%} of ratings")

    print("\n========== GENRES ==========")
    genre_counts = movies.explode("genre_list")["genre_list"].value_counts()
    print(genre_counts.head(10).to_string())

    # Rating distribution
    counts = ratings["rating"].value_counts().sort_index()
    fig, ax = styled_axes((10, 4.5))
    ax.bar(counts.index.astype(str), counts.values / 1000, color=BLUE, width=0.7)
    ax.set_title("How users rate: half-star scale, skewed positive")
    ax.set_xlabel("Rating (stars)")
    ax.set_ylabel("Ratings (thousands)")
    save(fig, "rating_distribution.png")

    # Long tail of movie popularity
    fig, ax = styled_axes((10, 4.5))
    ax.plot(np.arange(1, len(per_movie) + 1), per_movie.values, color=ORANGE, linewidth=2)
    ax.set_yscale("log")
    ax.set_title(f"Long tail: top 10% of movies get {top_share:.0%} of all ratings")
    ax.set_xlabel("Movies, most rated first")
    ax.set_ylabel("Ratings per movie (log scale)")
    save(fig, "movie_long_tail.png")

    # Ratings per user
    fig, ax = styled_axes((10, 4.5))
    ax.hist(per_user.values, bins=np.logspace(np.log10(20), np.log10(per_user.max()), 30), color=BLUE)
    ax.set_xscale("log")
    ax.set_title("Ratings per user (every user has at least 20)")
    ax.set_xlabel("Ratings per user (log scale)")
    ax.set_ylabel("Users")
    save(fig, "ratings_per_user.png")

    # Genres
    top_genres = genre_counts.head(12).sort_values()
    fig, ax = styled_axes((10, 5))
    ax.barh(top_genres.index, top_genres.values, color=BLUE, height=0.65)
    ax.set_title("Most common genres in the catalogue")
    ax.set_xlabel("Movies")
    save(fig, "genres.png")

    print(f"\nFigures saved to {FIGURES_DIR}")
