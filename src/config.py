"""Shared paths and settings for the movie recommendation project."""

# --------------------------------------------------
# DATA PATHS
# --------------------------------------------------

RAW_DIR = "data/raw/ml-latest-small"
RATINGS_PATH = f"{RAW_DIR}/ratings.csv"
MOVIES_PATH = f"{RAW_DIR}/movies.csv"
TAGS_PATH = f"{RAW_DIR}/tags.csv"
LINKS_PATH = f"{RAW_DIR}/links.csv"

PROCESSED_DIR = "data/processed"
SPLIT_PATH = "data/processed/ratings_split.parquet"
MOVIES_PARQUET = "data/processed/movies.parquet"
CATALOGUE_PATH = "data/processed/catalogue.parquet"

# --------------------------------------------------
# OUTPUT FOLDERS AND FILES
# --------------------------------------------------

MODELS_DIR = "models"
REPORTS_DIR = "reports"
FIGURES_DIR = "reports/figures"

MODELS_FILE = "models/recommenders.pkl"
BEST_MODEL_NAME_FILE = "models/best_model_name.txt"

DATASET_SUMMARY_FILE = "reports/dataset_summary.json"
TUNING_FILE = "reports/tuning_results.csv"
VALIDATION_FILE = "reports/validation_comparison.csv"
TEST_METRICS_FILE = "reports/test_metrics.csv"
SEGMENT_METRICS_FILE = "reports/metrics_by_user_activity.csv"
CATALOGUE_FILE = "reports/catalogue.csv"

# --------------------------------------------------
# SPLIT AND CATALOGUE
# --------------------------------------------------

# Each user's ratings are ordered by time: the first 70% train the models,
# the next 10% are used to tune settings, the latest 20% are the test.
TRAIN_FRACTION = 0.70
VALIDATION_FRACTION = 0.10

# Movies need enough ratings (in the training data) to be recommended reliably
MIN_RATINGS_IN_CATALOGUE = 5

# A rating of 4 stars or more counts as "liked" for ranking metrics
RELEVANT_RATING = 4.0

TOP_K = 10

# --------------------------------------------------
# HYPERPARAMETER GRIDS (tuned on the validation slice)
# --------------------------------------------------

SVD_FACTORS = [10, 20, 40, 80]
KNN_NEIGHBOURS = [20, 50, 100]
HYBRID_WEIGHTS = [0.25, 0.5, 0.75, 0.9]   # weight on collaborative scores; the rest is content

SIMILAR_MOVIES_KEPT = 50

BOOTSTRAP_ROUNDS = 1000

RANDOM_STATE = 42
