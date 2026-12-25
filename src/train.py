import os
import time

import joblib
import pandas as pd

from src.config import (
    SPLIT_PATH,
    MOVIES_PARQUET,
    MODELS_DIR,
    REPORTS_DIR,
    MODELS_FILE,
    BEST_MODEL_NAME_FILE,
    TUNING_FILE,
    VALIDATION_FILE,
    CATALOGUE_FILE,
    SVD_FACTORS,
    KNN_NEIGHBOURS,
    HYBRID_WEIGHTS,
    TOP_K,
)
from src.preprocessing import build_catalogue
from src.models import (
    PopularityRecommender,
    ContentRecommender,
    ItemCFRecommender,
    SVDRecommender,
    HybridRecommender,
)
from src.evaluation import evaluate_model

METRIC = f"NDCG@{TOP_K}"


def make_model(name, setting):
    if name == "Popularity":
        return PopularityRecommender()
    if name == "Content-based":
        return ContentRecommender(neighbours=int(setting))
    if name == "Item-based CF":
        return ItemCFRecommender(neighbours=int(setting))
    if name == "Matrix factorisation (SVD)":
        return SVDRecommender(factors=int(setting))
    raise ValueError(name)


def make_hybrid(cf_name, cf_setting, content_setting, weight):
    return HybridRecommender(
        make_model(cf_name, cf_setting),
        make_model("Content-based", content_setting),
        weight=weight,
    )


if __name__ == "__main__":

    ratings = pd.read_parquet(SPLIT_PATH)
    movies = pd.read_parquet(MOVIES_PARQUET)

    train = ratings[ratings["split"] == "train"]
    validation = ratings[ratings["split"] == "validation"]
    catalogue = build_catalogue(ratings, movies, parts=("train",))
    print(f"Tuning on {len(train):,} training ratings, scoring on {len(validation):,} validation ratings")
    print(f"Catalogue: {len(catalogue):,} movies\n")

    # --------------------------------------------------
    # 1. TUNE EACH MODEL ON THE VALIDATION SLICE
    # --------------------------------------------------

    grid = {
        "Popularity": [None],
        "Content-based": KNN_NEIGHBOURS,
        "Item-based CF": KNN_NEIGHBOURS,
        "Matrix factorisation (SVD)": SVD_FACTORS,
    }

    tuning_rows = []
    for name, settings in grid.items():
        for setting in settings:
            start = time.time()
            model = make_model(name, setting).fit(train, catalogue)
            metrics = evaluate_model(model, train, validation)
            tuning_rows.append({"Model": name, "Setting": setting, **metrics, "Seconds": time.time() - start})
            print(f"{name:<28} setting={str(setting):<5} {METRIC} {metrics[METRIC]:.4f}  RMSE {metrics['RMSE']:.4f}")

    tuning = pd.DataFrame(tuning_rows)
    best_setting = tuning.loc[tuning.groupby("Model")[METRIC].idxmax()].set_index("Model")["Setting"].to_dict()

    # Hybrid: the stronger collaborative model blended with the tuned content model
    cf_rows = tuning[tuning["Model"].isin(["Item-based CF", "Matrix factorisation (SVD)"])]
    cf_name = cf_rows.loc[cf_rows[METRIC].idxmax(), "Model"]
    for weight in HYBRID_WEIGHTS:
        start = time.time()
        model = make_hybrid(cf_name, best_setting[cf_name], best_setting["Content-based"], weight).fit(train, catalogue)
        metrics = evaluate_model(model, train, validation)
        tuning_rows.append({"Model": "Hybrid (CF + content)", "Setting": weight, **metrics, "Seconds": time.time() - start})
        print(f"{'Hybrid (CF + content)':<28} weight={weight:<5} {METRIC} {metrics[METRIC]:.4f}  RMSE {metrics['RMSE']:.4f}")

    tuning = pd.DataFrame(tuning_rows)
    best_rows = tuning.loc[tuning.groupby("Model")[METRIC].idxmax()].sort_values(METRIC, ascending=False)
    best_setting = best_rows.set_index("Model")["Setting"].to_dict()

    os.makedirs(REPORTS_DIR, exist_ok=True)
    tuning.to_csv(TUNING_FILE, index=False)
    best_rows.to_csv(VALIDATION_FILE, index=False)

    print("\nBest setting per model (validation):")
    print(best_rows[["Model", "Setting", METRIC, f"Precision@{TOP_K}", f"Recall@{TOP_K}", "Coverage", "RMSE"]]
          .round(4).to_string(index=False))

    # --------------------------------------------------
    # 2. SELECT THE MODEL
    # --------------------------------------------------

    # The product is a top-10 list, so ranking quality decides; RMSE is reported only.
    best_name = best_rows.iloc[0]["Model"]
    print(f"\nSelected model: {best_name} (highest validation {METRIC})")
    print(f"Collaborative part of the hybrid: {cf_name}")

    # --------------------------------------------------
    # 3. REFIT EVERY MODEL ON TRAIN + VALIDATION
    # --------------------------------------------------

    history = ratings[ratings["split"] != "test"]
    final_catalogue = build_catalogue(ratings, movies, parts=("train", "validation"))

    final_models = {}
    for name, setting in best_setting.items():
        if name == "Hybrid (CF + content)":
            model = make_hybrid(cf_name, best_setting[cf_name], best_setting["Content-based"], setting)
        else:
            model = make_model(name, None if pd.isna(setting) else int(setting))
        final_models[name] = model.fit(history, final_catalogue)

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(final_models, MODELS_FILE, compress=3)
    with open(BEST_MODEL_NAME_FILE, "w") as file:
        file.write(best_name)

    final_catalogue.drop(columns=["genre_list"]).to_csv(CATALOGUE_FILE, index=False)

    size_mb = os.path.getsize(MODELS_FILE) / 1e6
    print(f"\nRefitted {len(final_models)} models on {len(history):,} ratings "
          f"({len(final_catalogue):,} catalogue movies). Saved {MODELS_FILE} ({size_mb:.1f} MB)")
