# Movie Recommendation Engine

### Personalised Top-10 Recommendations, Evaluated on What Users Watched Next

A recommender system that learns each viewer's taste from 100,836 MovieLens ratings and suggests what to watch next. It builds and compares five approaches, from a popularity baseline to a hybrid of matrix factorisation and content similarity. Every model is evaluated on each user's *later* ratings. An interactive Streamlit dashboard recommends movies for existing users, for brand-new users who pick a few favourites, and finds movies similar to any title.

---

## Project Overview

Streaming catalogues hold thousands of titles, but a viewer only looks at a handful. Showing everyone the same chart of hits ignores taste, and showing obscure picks loses trust. A good recommender has to rank, for each person, the few movies they are most likely to enjoy.

This project uses the **MovieLens latest-small** dataset to:

- Split each user's ratings by time, so models are always tested on the future
- Build five recommenders: popularity, content-based (TF-IDF), item-based collaborative filtering, matrix factorisation (truncated SVD) and a hybrid
- Tune each one on a validation slice and select by ranking quality (NDCG@10)
- Measure precision, recall, NDCG, hit rate and catalogue coverage on a held-out test slice, with bootstrap confidence intervals
- Handle cold start: recommend for someone with no history who just names movies they like
- Provide an interactive dashboard for exploring the recommendations

---

## Dashboard Screenshots

### 1. Overview

![Overview](screenshots/1_overview.png)

Four headline KPIs, the rating distribution, the long tail of movie popularity, the most common genres and ratings per year.

### 2. Recommend for a User

![Recommend for a User](screenshots/2_recommend-for-a-user.png)

Top-10 picks for any of the 610 users, built only from ratings before their test period. A ✓ marks picks the user went on to rate 4★ or more. The example user (211, with 72 ratings before the test period) was chosen to show this check; across all users, 46% get at least one such hit.

### 3. Build Your Taste

![Build Your Taste](screenshots/3_build-your-taste.png)

Cold start: pick movies you like (and optionally dislike) or start from a preset. The model folds them in as ratings and returns ten suggestions, with a chart comparing the genre mix of your picks and the recommendations.

### 4. Similar Movies

![Similar Movies](screenshots/4_similar-movies.png)

Movies like a chosen title, by three notions of "similar": watched and liked by the same people (item-based CF), same genres, tags and era (content), or the selected model.

### 5. Model Comparison

![Model Comparison](screenshots/5_model-comparison.png)

Test-set NDCG, precision and recall for all five models, with bootstrap intervals on NDCG. Also shown: catalogue coverage, star-rating error, validation tuning curves and results by user activity.

### 6. About

![About](screenshots/6_about.png)

Data and split, the five models, the evaluation method, limitations and the commands to reproduce everything.

---

## Key Features

- **Leakage-free evaluation**: every user's ratings are ordered by time; train (first 70%), validation (next 10%) and test (latest 20%) never overlap in time
- **Five approaches compared** on the same users with the same metrics, including a non-personalised baseline
- **Validation-based selection**: settings and the final model are chosen on the validation slice; the test slice is used once
- **Honest uncertainty**: 1,000-round paired bootstrap over users shows which differences are real
- **Cold-start recommendations** for new users from a few liked or disliked titles
- **Similar-movie search** by co-rating patterns or by content
- **Interactive dashboard** with consistent model colours, hover details and a data table under every chart

---

## Machine Learning Approach

| Model | How it scores a movie for a user |
|---|---|
| **Popularity** | Number of ratings (same list for everyone) |
| **Content-based** | TF-IDF of genres, user tags and decade → cosine similarity between movies → weighted by how much the user liked each movie they rated |
| **Item-based CF** | Cosine similarity of mean-centred rating columns, shrunk towards 0 when few users rated both movies (significance weighting), top-k neighbours kept |
| **Matrix factorisation (SVD)** | Truncated SVD of the user × movie matrix; a user's ratings are projected onto the movie factors (this also works for new users) |
| **Hybrid** | Standardised SVD score × w + standardised content score × (1 − w) |

**Rating prediction.** Every model also predicts star ratings for RMSE and MAE. The baseline is the global mean plus damped user and movie biases. Each model adds its own correction to that baseline: neighbour residuals for the kNN models, and a low-rank fit of the residuals for SVD.

**Catalogue.** Only movies with at least 5 training ratings can be recommended: 2,764 movies during tuning, and 3,039 after refitting on train + validation. 62% of all movies have fewer than 5 ratings, which is too little evidence to recommend them.

**Relevance.** A test movie the user rated **4★ or more** counts as liked. For each user, the 10 highest-scoring catalogue movies they have not already rated are compared with the movies they liked in the test period.

**Tuning grid** (validation NDCG@10):

| Model | Values tried | Best |
|---|---|---|
| SVD latent factors | 10, 20, 40, 80 | 20 |
| Item-based CF neighbours | 20, 50, 100 | 20 |
| Content-based neighbours | 20, 50, 100 | 20 |
| Hybrid weight on SVD | 0.25, 0.5, 0.75, 0.9 | 0.75 |

After selection, every model is refitted on train + validation and evaluated once on the test slice.

---

## Technology Stack

| Area | Tools |
|---|---|
| Language | Python 3.14 |
| Data | pandas, NumPy, PyArrow |
| Modelling | scikit-learn (TruncatedSVD, TfidfVectorizer), SciPy sparse matrices |
| Visualisation | Plotly (dashboard), Matplotlib (report figures) |
| App | Streamlit |
| Testing | pytest |

---

## Dataset

**MovieLens latest-small** from [GroupLens Research](https://grouplens.org/datasets/movielens/latest/), University of Minnesota.

| | |
|---|---|
| Ratings | 100,836 (0.5 to 5 stars, half-star steps) |
| Users | 610 (each rated at least 20 movies) |
| Movies | 9,742 (9,724 rated) |
| Period | March 1996 to September 2018 |
| Extra files | movie titles and genres, 3,683 free-text user tags, IMDb/TMDb links |

Key facts from the EDA (`python -m src.eda`):

- Only **1.7%** of the user × movie grid is filled
- The top 10% of movies receive **60%** of all ratings, and 35% of movies are rated only once
- The top 10% of users give **48%** of all ratings (median 70 ratings per user, max 2,698)
- The mean rating is 3.50★, and 48% of ratings are 4★ or more

The dataset is used under GroupLens's usage licence for research and education. It is not redistributed in this repository.

---

## Model Performance

### Test set (each user's latest 20% of ratings; 586 users with at least one liked test movie)

| Model | NDCG@10 (95% CI) | Precision@10 | Recall@10 | Hit rate@10 | Coverage | RMSE |
|---|---|---|---|---|---|---|
| Item-based CF | 0.113 (0.099–0.127) | 0.087 | 0.084 | 44.0% | 13.5% | 0.936 |
| **Hybrid (selected)** | **0.111 (0.098–0.123)** | 0.088 | 0.096 | 46.3% | 19.7% | 0.892 |
| Matrix factorisation (SVD) | 0.110 (0.097–0.123) | 0.089 | 0.096 | 45.7% | 17.1% | 0.897 |
| Popularity | 0.075 (0.064–0.087) | 0.057 | 0.055 | 31.4% | 3.2% | 0.902 |
| Content-based | 0.020 (0.016–0.026) | 0.018 | 0.016 | 14.3% | 45.2% | 0.942 |

### Validation slice (used for selection)

| Model | NDCG@10 | Precision@10 | Recall@10 | Coverage | RMSE |
|---|---|---|---|---|---|
| **Hybrid (w = 0.75)** | **0.104** | 0.059 | 0.122 | 21.0% | 0.870 |
| SVD (20 factors) | 0.102 | 0.057 | 0.117 | 17.7% | 0.877 |
| Item-based CF (20 neighbours) | 0.088 | 0.054 | 0.099 | 14.7% | 0.913 |
| Popularity | 0.063 | 0.036 | 0.074 | 3.1% | 0.882 |
| Content-based (20 neighbours) | 0.018 | 0.011 | 0.022 | 46.6% | 0.920 |

### What the results show

- **Personalisation clearly works.** The hybrid's NDCG@10 is 47% above popularity. The paired bootstrap interval for the difference is +0.023 to +0.048, so it excludes zero.
- **The three collaborative models are tied.** The hybrid was best on validation. On the test set, item-based CF is slightly ahead (0.113 vs 0.111), but both paired intervals for the difference include zero (hybrid minus item CF: −0.014 to +0.010; hybrid minus SVD: −0.003 to +0.004). The hybrid is kept because it was chosen before the test set was looked at. It also has the best recall, hit rate and star-rating error, and wider coverage than SVD or item CF alone.
- **Content alone ranks poorly but explores.** It recommends 45% of the catalogue, against 3% for popularity. Adding 25% of it to SVD raised validation NDCG and coverage.
- **Heavier users get better lists.** Hybrid NDCG@10 is 0.096 for users with up to 30 prior ratings and 0.201 for users with more than 300. The hybrid beats popularity in every activity group (`reports/metrics_by_user_activity.csv`).
- **Absolute precision looks low** because offline evaluation is strict: a movie the user would have loved but never rated counts as a miss.

---

## Project Architecture

```
movie-recommendation-engine/
├── app.py                      # Streamlit dashboard
├── requirements.txt
├── .streamlit/config.toml      # dark theme
├── data/
│   ├── raw/                    # ml-latest-small/ (not committed)
│   └── processed/              # time-split ratings and catalogue (generated)
├── models/
│   ├── recommenders.pkl        # all five fitted models
│   └── best_model_name.txt
├── reports/
│   ├── figures/                # EDA charts
│   ├── dataset_summary.json
│   ├── tuning_results.csv
│   ├── validation_comparison.csv
│   ├── test_metrics.csv        # incl. bootstrap intervals
│   ├── metrics_by_user_activity.csv
│   └── catalogue.csv
├── screenshots/                # dashboard screenshots used above
├── src/
│   ├── config.py               # paths, split fractions, grids
│   ├── preprocessing.py        # titles, tags, time split, catalogue
│   ├── eda.py                  # exploratory analysis and figures
│   ├── models.py               # the five recommenders (shared interface)
│   ├── train.py                # tuning, selection, refit and save
│   ├── evaluation.py           # metrics, test evaluation, bootstrap
│   ├── predict.py              # user, cold-start and similar-movie helpers
│   └── theme.py                # dashboard design system
└── tests/
    └── test_recommenders.py
```

---

## Installation and Setup

### 1. Clone the repository

```powershell
git clone https://github.com/tusharrkabadi1/Movie-Recommendation-Engine.git
cd Movie-Recommendation-Engine
```

### 2. Create a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
pip install -r requirements.txt
```

### 4. Add the dataset

Download `ml-latest-small.zip` from [GroupLens](https://grouplens.org/datasets/movielens/latest/). Unzip it so that the files are in `data/raw/ml-latest-small/`.

---

## Usage

Run the pipeline in order, then launch the dashboard:

```powershell
python -m src.preprocessing   # parse titles and tags, split by time, build catalogue
python -m src.eda             # exploratory analysis and figures
python -m src.train           # tune, compare, select and save the models (~1 min)
python -m src.evaluation      # test-set metrics and bootstrap intervals
python -m src.predict         # example recommendations
python -m pytest              # run the tests
streamlit run app.py          # open the dashboard
```

---

## Limitations

- **Small, dated sample**: 610 users who rated between 1996 and 2018. Tastes, catalogues and viewing habits have changed since then.
- **Offline evaluation only**: metrics count what users happened to rate, not what they would have enjoyed. An online A/B test is the real measure.
- **Popularity bias**: the collaborative models favour well-known titles and recommend only 13–20% of the catalogue.
- **Catalogue threshold**: movies with fewer than 5 ratings are never recommended, so new releases need time to appear.
- **Top models are statistically tied**: the choice between hybrid, SVD and item CF should not be read as a clear win.
- **Implicit signals ignored**: only explicit star ratings are used, with no watch time, clicks or context.

---

## Future Improvements

- Train with implicit-feedback objectives (e.g. ALS or BPR) and compare
- Re-rank for diversity and novelty, and measure the trade-off against accuracy
- Use richer content features (plot summaries or embeddings via the TMDb links)
- Evaluate on the larger MovieLens 25M dataset
- Deploy the dashboard to Streamlit Community Cloud
