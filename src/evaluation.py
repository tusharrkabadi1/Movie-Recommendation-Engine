import os

import joblib
import numpy as np
import pandas as pd

from src.config import (
    SPLIT_PATH,
    MODELS_FILE,
    BEST_MODEL_NAME_FILE,
    TEST_METRICS_FILE,
    SEGMENT_METRICS_FILE,
    RELEVANT_RATING,
    TOP_K,
    REPORTS_DIR,
    RANDOM_STATE,
    BOOTSTRAP_ROUNDS,
)


# --------------------------------------------------
# METRICS
# --------------------------------------------------

def rating_metrics(model, target):
    """RMSE and MAE of predicted stars on every rating in `target`."""
    preds = model.predict(target["userId"].to_numpy(), target["movieId"].to_numpy())
    errors = preds - target["rating"].to_numpy()
    return {"RMSE": float(np.sqrt(np.mean(errors ** 2))), "MAE": float(np.mean(np.abs(errors)))}


def ndcg_at_k(recommended, relevant, k):
    gains = np.array([1.0 if movie in relevant else 0.0 for movie in recommended[:k]])
    discounts = 1 / np.log2(np.arange(2, len(gains) + 2))
    ideal = (1 / np.log2(np.arange(2, min(len(relevant), k) + 2))).sum()
    return float((gains * discounts).sum() / ideal) if ideal > 0 else 0.0


def ranking_per_user(model, history, target, k=TOP_K):
    """
    For each user: recommend k catalogue movies they have not rated in `history`,
    then check them against the movies they later rated >= RELEVANT_RATING in `target`.
    """
    liked = target[(target["rating"] >= RELEVANT_RATING) & target["movieId"].isin(model.index)]
    liked_sets = liked.groupby("userId")["movieId"].apply(set)
    past = {user: group for user, group in history.groupby("userId")}

    rows, shown = [], set()
    for user, relevant in liked_sets.items():
        seen = past.get(user)
        if seen is None:
            continue
        recs, _ = model.recommend(seen["movieId"].to_numpy(), seen["rating"].to_numpy(), k=k)
        shown.update(recs.tolist())
        hits = len(set(recs) & relevant)
        rows.append({
            "userId": user,
            "history_size": len(seen),
            "relevant": len(relevant),
            "hits": hits,
            "precision": hits / k,
            "recall": hits / len(relevant),
            "ndcg": ndcg_at_k(list(recs), relevant, k),
        })
    return pd.DataFrame(rows), shown


def ranking_metrics(model, history, target, k=TOP_K):
    per_user, shown = ranking_per_user(model, history, target, k)
    return {
        f"Precision@{k}": float(per_user["precision"].mean()),
        f"Recall@{k}": float(per_user["recall"].mean()),
        f"NDCG@{k}": float(per_user["ndcg"].mean()),
        f"Hit rate@{k}": float((per_user["hits"] > 0).mean()),
        "Coverage": len(shown) / model.n_items,
        "Users evaluated": int(len(per_user)),
    }


def evaluate_model(model, history, target, k=TOP_K):
    return {**ranking_metrics(model, history, target, k), **rating_metrics(model, target)}


def activity_bucket(history_size):
    return pd.cut(
        history_size,
        bins=[0, 30, 100, 300, np.inf],
        labels=["Light (up to 30)", "Regular (31-100)", "Heavy (101-300)", "Very heavy (300+)"],
    )


# --------------------------------------------------
# FINAL TEST-SET EVALUATION
# --------------------------------------------------

if __name__ == "__main__":

    ratings = pd.read_parquet(SPLIT_PATH)
    history = ratings[ratings["split"] != "test"]
    test = ratings[ratings["split"] == "test"]

    models = joblib.load(MODELS_FILE)
    with open(BEST_MODEL_NAME_FILE) as file:
        best_name = file.read().strip()

    print(f"Test set: {len(test):,} ratings from {test['userId'].nunique()} users "
          f"(each user's latest 20%). Models were refitted on train + validation.\n")

    rows = []
    for name, model in models.items():
        metrics = evaluate_model(model, history, test)
        rows.append({"Model": name, **metrics})
        print(f"{name:<28} NDCG@{TOP_K} {metrics[f'NDCG@{TOP_K}']:.4f} | "
              f"Precision@{TOP_K} {metrics[f'Precision@{TOP_K}']:.4f} | "
              f"Recall@{TOP_K} {metrics[f'Recall@{TOP_K}']:.4f} | RMSE {metrics['RMSE']:.4f}")

    results = pd.DataFrame(rows).sort_values(f"NDCG@{TOP_K}", ascending=False)

    # Bootstrap over users: how much would NDCG move with a different sample of 600 users?
    per_user = {name: ranking_per_user(model, history, test)[0].set_index("userId")["ndcg"]
                for name, model in models.items()}
    users = per_user[best_name].index
    rng = np.random.default_rng(RANDOM_STATE)
    draws = rng.integers(0, len(users), size=(BOOTSTRAP_ROUNDS, len(users)))
    low, high, diff_low, diff_high = {}, {}, {}, {}
    for name, scores in per_user.items():
        values = scores.reindex(users).to_numpy()
        means = values[draws].mean(axis=1)
        low[name], high[name] = np.percentile(means, [2.5, 97.5])
        # paired difference against the selected model (same users in each draw)
        gap = (per_user[best_name].reindex(users).to_numpy() - values)[draws].mean(axis=1)
        diff_low[name], diff_high[name] = np.percentile(gap, [2.5, 97.5])
    results["NDCG low"] = results["Model"].map(low)
    results["NDCG high"] = results["Model"].map(high)
    results["Selected minus model (low)"] = results["Model"].map(diff_low)
    results["Selected minus model (high)"] = results["Model"].map(diff_high)

    print(f"\n95% bootstrap intervals for NDCG@{TOP_K}, and for '{best_name}' minus each model:")
    for _, row in results.iterrows():
        print(f"{row['Model']:<28} [{row['NDCG low']:.4f}, {row['NDCG high']:.4f}]   "
              f"difference [{row['Selected minus model (low)']:+.4f}, {row['Selected minus model (high)']:+.4f}]")

    os.makedirs(REPORTS_DIR, exist_ok=True)
    results.to_csv(TEST_METRICS_FILE, index=False)

    # How the chosen model and the popularity baseline do for light vs heavy users
    segment_rows = []
    for name in [best_name, "Popularity"]:
        per_user, _ = ranking_per_user(models[name], history, test)
        per_user["Activity"] = activity_bucket(per_user["history_size"])
        grouped = per_user.groupby("Activity", observed=True).agg(
            users=("userId", "size"),
            precision=("precision", "mean"),
            recall=("recall", "mean"),
            ndcg=("ndcg", "mean"),
        ).reset_index()
        grouped.insert(0, "Model", name)
        segment_rows.append(grouped)

    by_activity = pd.concat(segment_rows, ignore_index=True)
    by_activity.to_csv(SEGMENT_METRICS_FILE, index=False)

    print(f"\nSelected model: {best_name}")
    print("\nBy user activity (ratings before the test period):")
    print(by_activity.round(4).to_string(index=False))
    print("\nSaved:", TEST_METRICS_FILE, "|", SEGMENT_METRICS_FILE)
