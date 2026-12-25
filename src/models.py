"""
Recommenders with one shared interface.

Every model is fitted on a ratings table and a catalogue of recommendable
movies, and then answers two questions:

    predict(user_ids, movie_ids)  -> predicted star ratings (for RMSE / MAE)
    scores(movie_ids, ratings)    -> a score for every catalogue movie, given a
                                     list of movies someone rated (for top-N
                                     ranking). Works for existing users and
                                     for brand-new users alike (cold start).
"""

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from src.config import RANDOM_STATE

ITEM_SHRINK = 10   # damping for movie bias: few ratings -> pulled towards 0
USER_SHRINK = 5    # damping for user bias


# --------------------------------------------------
# SHARED BASE: rating biases and catalogue index
# --------------------------------------------------

class BaseRecommender:

    name = "Base"

    def fit(self, ratings, catalogue):
        self.catalogue_ids = catalogue["movieId"].to_numpy()
        self.index = {movie: pos for pos, movie in enumerate(self.catalogue_ids)}
        self.n_items = len(self.catalogue_ids)

        # Baseline: global mean + damped movie bias + damped user bias
        self.global_mean = ratings["rating"].mean()
        dev = ratings["rating"] - self.global_mean
        item_group = dev.groupby(ratings["movieId"])
        self.item_bias = (item_group.sum() / (item_group.size() + ITEM_SHRINK)).to_dict()

        item_part = ratings["movieId"].map(self.item_bias)
        user_dev = (dev - item_part).groupby(ratings["userId"])
        self.user_bias = (user_dev.sum() / (user_dev.size() + USER_SHRINK)).to_dict()
        self.user_mean = ratings.groupby("userId")["rating"].mean().to_dict()

        # Each user's training history, kept for kNN-style predictions
        self.history = {
            user: (group["movieId"].to_numpy(), group["rating"].to_numpy())
            for user, group in ratings.groupby("userId")
        }
        return self

    def baseline(self, user_ids, movie_ids):
        users = np.array([self.user_bias.get(u, 0.0) for u in user_ids])
        items = np.array([self.item_bias.get(m, 0.0) for m in movie_ids])
        return self.global_mean + users + items

    def _rating_vector(self, movie_ids, ratings):
        """
        User's ratings over the catalogue: (centred ratings, 0/1 'has rated' mask).
        Movies outside the catalogue are dropped.
        """
        vector = np.zeros(self.n_items, dtype=np.float32)
        rated = np.zeros(self.n_items, dtype=np.float32)
        ratings = np.asarray(ratings, dtype=float)
        centre = ratings.mean() if len(ratings) else 0.0
        for movie, rating in zip(movie_ids, ratings):
            pos = self.index.get(movie)
            if pos is not None:
                vector[pos] = rating - centre
                rated[pos] = 1.0
        return vector, rated

    def predict(self, user_ids, movie_ids):
        return np.clip(self.baseline(user_ids, movie_ids), 0.5, 5.0)

    def recommend(self, movie_ids, ratings, k=10, exclude=None):
        """Top-k catalogue movies for someone who rated `movie_ids`."""
        scores = self.scores(movie_ids, ratings).astype(float)
        blocked = set(movie_ids) if exclude is None else set(exclude)
        for movie in blocked:
            pos = self.index.get(movie)
            if pos is not None:
                scores[pos] = -np.inf
        top = np.argpartition(-scores, min(k, len(scores) - 1))[:k]
        top = top[np.argsort(-scores[top])]
        return self.catalogue_ids[top], scores[top]


# --------------------------------------------------
# 1. POPULARITY BASELINE
# --------------------------------------------------

class PopularityRecommender(BaseRecommender):
    """Same list for everyone: the most-rated catalogue movies, ties broken by average rating."""

    name = "Popularity"

    def fit(self, ratings, catalogue):
        super().fit(ratings, catalogue)
        stats = ratings.groupby("movieId")["rating"].agg(["size", "mean"])
        stats = stats.reindex(self.catalogue_ids).fillna(0)
        self.popularity = (stats["size"] + stats["mean"] / 10).to_numpy(dtype=np.float32)
        return self

    def scores(self, movie_ids, ratings):
        return self.popularity.copy()


# --------------------------------------------------
# 2. ITEM-TO-ITEM NEIGHBOURHOOD MODELS (content and collaborative)
# --------------------------------------------------

class ItemKNNRecommender(BaseRecommender):
    """
    Scores a movie by how similar it is to movies the user rated above their
    own average (and how dissimilar to ones they rated below it).
    Subclasses only decide how 'similar' is measured.
    """

    def __init__(self, neighbours=50):
        self.neighbours = neighbours

    def similarity_matrix(self, ratings, catalogue):
        raise NotImplementedError

    def fit(self, ratings, catalogue):
        super().fit(ratings, catalogue)
        sim = self.similarity_matrix(ratings, catalogue).astype(np.float32)
        np.fill_diagonal(sim, 0)
        sim[sim < 0] = 0

        # Keep only each movie's strongest neighbours
        k = min(self.neighbours, self.n_items - 1)
        cutoff = -np.partition(-sim, k, axis=1)[:, k][:, None]
        sim[sim <= cutoff] = 0
        # stored sparse: row = movie, columns = its kept neighbours
        self.similarity = sparse.csr_matrix(sim)
        self.similarity_by_column = self.similarity.tocsc()

        # Each user's catalogue positions and what the baseline missed on them
        self.residuals = {}
        for user, (seen, stars) in self.history.items():
            positions = np.array([self.index.get(m, -1) for m in seen])
            mask = positions >= 0
            residual = stars[mask] - self.baseline([user] * mask.sum(), seen[mask])
            self.residuals[user] = (positions[mask], residual)
        return self

    def scores(self, movie_ids, ratings):
        vector, rated = self._rating_vector(movie_ids, ratings)
        # also add a small pull towards movies similar to anything they rated
        return self.similarity.T @ (vector + 0.01 * rated)

    def predict(self, user_ids, movie_ids):
        base = self.baseline(user_ids, movie_ids)
        preds = base.copy()
        for row, (user, movie) in enumerate(zip(user_ids, movie_ids)):
            target = self.index.get(movie)
            if target is None or user not in self.residuals:
                continue
            positions, residual = self.residuals[user]
            weights = self.similarity_by_column[:, target].toarray().ravel()[positions]
            if weights.sum() <= 0:
                continue
            preds[row] = base[row] + (weights @ residual) / weights.sum()
        return np.clip(preds, 0.5, 5.0)


class ContentRecommender(ItemKNNRecommender):
    """Similarity from what a movie is: genres, user tags and decade (TF-IDF + cosine)."""

    name = "Content-based"

    def similarity_matrix(self, ratings, catalogue):
        self.features = movie_feature_matrix(catalogue)
        return (self.features @ self.features.T).toarray()


class ItemCFRecommender(ItemKNNRecommender):
    """Similarity from who rated it: cosine between movies' mean-centred rating columns."""

    name = "Item-based CF"

    def __init__(self, neighbours=50, shrinkage=25):
        super().__init__(neighbours)
        self.shrinkage = shrinkage

    def similarity_matrix(self, ratings, catalogue):
        matrix = centred_matrix(ratings, self.index, self.n_items)
        columns = normalize(matrix.T.tocsr())
        cosine = (columns @ columns.T).toarray()
        # Significance shrinkage: a similarity based on few shared raters is pulled towards 0
        watched = (matrix != 0).astype(np.float32).T.tocsr()
        shared = (watched @ watched.T).toarray()
        return cosine * shared / (shared + self.shrinkage)


def movie_text(catalogue):
    genres = catalogue["genre_list"].apply(lambda g: " ".join("genre_" + x.lower().replace("-", "_").replace(" ", "_") for x in g))
    decade = catalogue["year"].apply(lambda y: f"decade_{int(y) // 10 * 10}" if pd.notna(y) else "")
    tags = catalogue["tags"].fillna("").str.replace("|", " ", regex=False)
    # genres repeated so they are not drowned out by long tag lists
    return genres + " " + genres + " " + decade + " " + tags


def movie_feature_matrix(catalogue):
    vectorizer = TfidfVectorizer(min_df=2, sublinear_tf=True, token_pattern=r"[a-z0-9_]{2,}")
    return normalize(vectorizer.fit_transform(movie_text(catalogue)))


def centred_matrix(ratings, index, n_items):
    """Users x catalogue sparse matrix of ratings minus each user's mean."""
    known = ratings[ratings["movieId"].isin(index)]
    users = known["userId"].astype("category")
    centred = known["rating"] - known.groupby("userId")["rating"].transform("mean")
    return sparse.csr_matrix(
        (centred.to_numpy(dtype=np.float32), (users.cat.codes, known["movieId"].map(index))),
        shape=(users.cat.categories.size, n_items),
    )


# --------------------------------------------------
# 3. MATRIX FACTORISATION
# --------------------------------------------------

class SVDRecommender(BaseRecommender):
    """
    Truncated SVD of the users x movies matrix.
    - Ranking: 'PureSVD' on the raw rating matrix (missing = 0), so the
      factors learn both taste and how widely watched a movie is.
    - Rating prediction: baseline + low-rank fit of what the baseline misses.
    New users are folded in by projecting their ratings onto the movie factors.
    """

    name = "Matrix factorisation (SVD)"

    def __init__(self, factors=20):
        self.factors = factors

    def fit(self, ratings, catalogue):
        super().fit(ratings, catalogue)
        known = ratings[ratings["movieId"].isin(self.index)]
        users = known["userId"].astype("category")
        self.user_index = {u: i for i, u in enumerate(users.cat.categories)}
        rows, cols = users.cat.codes.to_numpy(), known["movieId"].map(self.index).to_numpy()
        shape = (len(self.user_index), self.n_items)

        raw = sparse.csr_matrix((known["rating"].to_numpy(dtype=np.float32), (rows, cols)), shape=shape)
        self.rank_svd = TruncatedSVD(self.factors, random_state=RANDOM_STATE).fit(raw)
        self.item_factors = self.rank_svd.components_.T.astype(np.float32)   # items x factors

        residual = known["rating"].to_numpy() - self.baseline(known["userId"], known["movieId"])
        res = sparse.csr_matrix((residual.astype(np.float32), (rows, cols)), shape=shape)
        res_svd = TruncatedSVD(self.factors, random_state=RANDOM_STATE)
        self.res_user = res_svd.fit_transform(res).astype(np.float32)
        self.res_item = res_svd.components_.astype(np.float32)
        return self

    def scores(self, movie_ids, ratings):
        vector = np.zeros(self.n_items, dtype=np.float32)
        for movie, rating in zip(movie_ids, ratings):
            pos = self.index.get(movie)
            if pos is not None:
                vector[pos] = rating
        return (vector @ self.item_factors) @ self.item_factors.T

    def predict(self, user_ids, movie_ids):
        preds = self.baseline(user_ids, movie_ids)
        for row, (user, movie) in enumerate(zip(user_ids, movie_ids)):
            u, i = self.user_index.get(user), self.index.get(movie)
            if u is not None and i is not None:
                preds[row] += self.res_user[u] @ self.res_item[:, i]
        return np.clip(preds, 0.5, 5.0)


# --------------------------------------------------
# 4. HYBRID
# --------------------------------------------------

def standardise(values):
    values = np.asarray(values, dtype=np.float64)
    spread = values.std()
    return (values - values.mean()) / spread if spread > 0 else values * 0


class HybridRecommender(BaseRecommender):
    """Weighted blend of a collaborative model and the content model (scores standardised first)."""

    name = "Hybrid (CF + content)"

    def __init__(self, collaborative, content, weight=0.5):
        self.collaborative = collaborative
        self.content = content
        self.weight = weight

    def fit(self, ratings, catalogue):
        super().fit(ratings, catalogue)
        self.collaborative.fit(ratings, catalogue)
        self.content.fit(ratings, catalogue)
        return self

    def scores(self, movie_ids, ratings):
        cf = standardise(self.collaborative.scores(movie_ids, ratings))
        content = standardise(self.content.scores(movie_ids, ratings))
        return self.weight * cf + (1 - self.weight) * content

    def predict(self, user_ids, movie_ids):
        cf = self.collaborative.predict(user_ids, movie_ids)
        content = self.content.predict(user_ids, movie_ids)
        return self.weight * cf + (1 - self.weight) * content
