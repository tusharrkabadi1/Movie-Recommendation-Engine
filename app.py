import json
import html

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.config import (
    MODELS_FILE,
    BEST_MODEL_NAME_FILE,
    DATASET_SUMMARY_FILE,
    CATALOGUE_FILE,
    SPLIT_PATH,
    TUNING_FILE,
    VALIDATION_FILE,
    TEST_METRICS_FILE,
    SEGMENT_METRICS_FILE,
    RELEVANT_RATING,
    TOP_K,
)
from src.predict import recommend_for_user, recommend_for_new_user, similar_movies
from src import theme
from src.theme import SERIES, TEXT_MUTED, TEXT, BORDER, SURFACE, show_chart


# =========================================================
# PAGE CONFIGURATION
# =========================================================
st.set_page_config(
    page_title="Movie Recommender | MovieLens",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)
ACCENT = SERIES[1]
theme.inject_css(ACCENT)

# Fixed colour per model, so a model keeps its colour on every chart
MODEL_ORDER = ["Hybrid (CF + content)", "Matrix factorisation (SVD)", "Item-based CF", "Content-based", "Popularity"]
MODEL_COLORS = {
    "Hybrid (CF + content)": SERIES[1],
    "Matrix factorisation (SVD)": SERIES[0],
    "Item-based CF": SERIES[2],
    "Content-based": SERIES[3],
    "Popularity": SERIES[6],
}
SHORT = {
    "Hybrid (CF + content)": "Hybrid",
    "Matrix factorisation (SVD)": "SVD",
    "Item-based CF": "Item CF",
    "Content-based": "Content",
    "Popularity": "Popularity",
}

TASTE_PRESETS = {
    "Animation & family": ["Toy Story", "Finding Nemo", "Monsters, Inc.", "Shrek"],
    "Sci-fi classics": ["Star Wars: Episode IV - A New Hope", "Alien", "Blade Runner", "The Terminator"],
    "Crime & thrillers": ["Pulp Fiction", "The Usual Suspects", "Seven (a.k.a. Se7en)", "Reservoir Dogs"],
    "Romantic comedies": ["Notting Hill", "When Harry Met Sally...", "Sleepless in Seattle", "Pretty Woman"],
}

st.markdown(
    f"""
    <style>
    .movie-row {{
        display: grid; grid-template-columns: 44px 1fr auto; align-items: center; gap: 14px;
        background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 12px;
        padding: 12px 16px; margin-bottom: 8px;
    }}
    .movie-rank {{
        width: 34px; height: 34px; border-radius: 10px; display: flex; align-items: center;
        justify-content: center; font-weight: 700; color: {TEXT};
        background: {ACCENT}33; border: 1px solid {ACCENT}66;
    }}
    .movie-title {{ color: {TEXT}; font-weight: 600; font-size: 0.98rem; }}
    .movie-year {{ color: {TEXT_MUTED}; font-weight: 400; }}
    .movie-genres {{ margin-top: 5px; display: flex; flex-wrap: wrap; gap: 5px; }}
    .genre {{
        font-size: 0.7rem; padding: 2px 8px; border-radius: 999px; color: #cfd8e0;
        background: rgba(255,255,255,0.05); border: 1px solid {BORDER};
    }}
    .movie-stats {{ text-align: right; color: {TEXT_MUTED}; font-size: 0.8rem; line-height: 1.5; }}
    .movie-stats b {{ color: {TEXT}; font-size: 0.92rem; }}
    .hit {{ color: #0aac23; font-weight: 600; }}
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# DATA LOADING
# =========================================================
@st.cache_resource
def load_models():
    models = joblib.load(MODELS_FILE)
    with open(BEST_MODEL_NAME_FILE) as file:
        return models, file.read().strip()


@st.cache_data
def load_json(path):
    with open(path) as file:
        return json.load(file)


@st.cache_data
def load_csv(path):
    return pd.read_csv(path)


@st.cache_data
def load_ratings():
    return pd.read_parquet(SPLIT_PATH)


def pct(value, digits=0):
    return f"{value * 100:.{digits}f}%"


def view_data(frame, label="View data"):
    with st.expander(label):
        st.dataframe(frame, width="stretch", hide_index=True)


def label_of(movie_id):
    row = catalogue.loc[movie_id]
    year = "" if pd.isna(row["year"]) else f" ({int(row['year'])})"
    return f"{row['clean_title']}{year}"


def movie_list(table, hits=None):
    """Recommendations as styled rows: rank, title, genres, average rating."""
    hits = hits or {}
    rows = []
    for _, movie in table.iterrows():
        year = "" if pd.isna(movie["year"]) else f'<span class="movie-year">({int(movie["year"])})</span>'
        genres = "".join(f'<span class="genre">{html.escape(g)}</span>'
                         for g in str(movie["genres"]).split("|") if g and g != "(no genres listed)")
        hit = ""
        if movie["movieId"] in hits:
            hit = f'<br><span class="hit">✓ later rated {hits[movie["movieId"]]:.1f}★</span>'
        rows.append(
            f'<div class="movie-row"><div class="movie-rank">{int(movie["rank"])}</div>'
            f'<div><div class="movie-title">{html.escape(movie["clean_title"])} {year}</div>'
            f'<div class="movie-genres">{genres}</div></div>'
            f'<div class="movie-stats"><b>{movie["avg_rating"]:.2f}★</b> avg<br>'
            f'{int(movie["n_ratings"])} ratings{hit}</div></div>'
        )
    st.markdown("".join(rows), unsafe_allow_html=True)


def model_picker(key, default):
    names = [m for m in MODEL_ORDER if m in models]
    return st.selectbox("Model", names, index=names.index(default), key=key,
                        format_func=lambda m: f"{m} (selected)" if m == best_name else m)


try:
    models, best_name = load_models()
    summary = load_json(DATASET_SUMMARY_FILE)
    catalogue = load_csv(CATALOGUE_FILE).set_index("movieId")
    tuning = load_csv(TUNING_FILE)
    validation = load_csv(VALIDATION_FILE)
    test_metrics = load_csv(TEST_METRICS_FILE)
    by_activity = load_csv(SEGMENT_METRICS_FILE)
    ratings = load_ratings()
except FileNotFoundError as error:
    st.error(
        f"Missing file: {error.filename}. Run the pipeline first: "
        "`python -m src.preprocessing`, `python -m src.train`, `python -m src.evaluation`."
    )
    st.stop()

history = ratings[ratings["split"] != "test"]
future = ratings[ratings["split"] == "test"]
test_metrics = test_metrics.set_index("Model").loc[[m for m in MODEL_ORDER if m in test_metrics["Model"].values]]
best = test_metrics.loc[best_name]
popularity = test_metrics.loc["Popularity"]
catalogue_options = catalogue.sort_values("n_ratings", ascending=False).index.tolist()
title_lookup = {row["clean_title"]: movie for movie, row in catalogue.iterrows()}


# =========================================================
# SIDEBAR
# =========================================================
with st.sidebar:
    st.markdown("## Model")
    st.markdown(f"**{best_name}**")
    st.caption(f"NDCG@{TOP_K} {best[f'NDCG@{TOP_K}']:.3f} · Precision@{TOP_K} {best[f'Precision@{TOP_K}']:.3f} on the test set")
    st.markdown("## Data")
    st.markdown(f"{summary['ratings']:,} ratings · {summary['users']} users")
    st.caption(f"{summary['start_date']} → {summary['end_date']} · MovieLens latest-small")
    st.markdown("## Models compared")
    for name in MODEL_ORDER:
        st.markdown(f'<span style="color:{MODEL_COLORS[name]}">●</span> {name}', unsafe_allow_html=True)
    st.markdown("---")
    st.caption("MovieLens data by GroupLens Research, University of Minnesota.")


# =========================================================
# HERO AND KPIs
# =========================================================
theme.hero(
    "Personalisation",
    "Movie Recommendation Engine",
    "Learns each viewer's taste from 100k MovieLens ratings and suggests what to watch next. "
    "Five approaches are compared on what users actually went on to rate.",
    chips=["Hybrid: SVD + content", "Time-based evaluation", "Cold-start ready", "Scikit-learn · SciPy"],
)

lift = best[f"NDCG@{TOP_K}"] / popularity[f"NDCG@{TOP_K}"] - 1
k1, k2, k3, k4 = st.columns(4)
k1.metric("Ratings", f"{summary['ratings']:,}", f"{summary['users']} users · {summary['rated_movies']:,} movies", delta_color="off")
k2.metric("Matrix filled", pct(summary["density"], 1), "of user–movie pairs rated", delta_color="off")
k3.metric(f"Hit rate@{TOP_K}", pct(best[f"Hit rate@{TOP_K}"]), "users with ≥ 1 liked pick", delta_color="off")
k4.metric("Lift over popularity", f"+{lift:.0%}", f"NDCG@{TOP_K}, test set", delta_color="off")

overview_tab, user_tab, taste_tab, similar_tab, model_tab, about_tab = st.tabs(
    ["Overview", "Recommend for a User", "Build Your Taste", "Similar Movies", "Model Comparison", "About"]
)


# =========================================================
# OVERVIEW
# =========================================================
with overview_tab:
    theme.section("The data at a glance", "Every rating from 610 MovieLens users, 1996–2018")

    col1, col2 = st.columns(2)
    with col1:
        dist = pd.Series(summary["rating_distribution"])
        fig = go.Figure(go.Bar(
            x=dist.index, y=dist.values, marker_color=ACCENT,
            hovertemplate="%{x} stars<br>%{y:,} ratings<extra></extra>",
        ))
        fig.update_layout(title="Rating distribution", xaxis_title="Stars", yaxis_title="Ratings")
        show_chart(fig, 340)
        view_data(dist.rename_axis("stars").reset_index(name="ratings"))
    with col2:
        per_movie = ratings.groupby("movieId").size().sort_values(ascending=False).reset_index(drop=True)
        fig = go.Figure(go.Scatter(
            x=np.arange(1, len(per_movie) + 1), y=per_movie.values, mode="lines",
            line=dict(color=SERIES[0], width=2),
            hovertemplate="Movie #%{x:,}<br>%{y} ratings<extra></extra>",
        ))
        fig.update_layout(title="Long tail of movie popularity", xaxis_title="Movies, most rated first",
                          yaxis_title="Ratings (log scale)", yaxis_type="log",
                          yaxis_tickvals=[1, 3, 10, 30, 100, 300])
        show_chart(fig, 340)
        view_data(pd.DataFrame({"position": np.arange(1, 21), "ratings": per_movie.head(20).values}),
                  "View data (top 20)")

    col3, col4 = st.columns(2)
    with col3:
        genres = pd.Series(summary["genres"]).head(12).sort_values()
        fig = go.Figure(go.Bar(
            x=genres.values, y=genres.index, orientation="h", marker_color=SERIES[0],
            hovertemplate="%{y}<br>%{x:,} movies<extra></extra>",
        ))
        fig.update_layout(title="Most common genres", xaxis_title="Movies")
        show_chart(fig, 380)
        view_data(genres.sort_values(ascending=False).rename_axis("genre").reset_index(name="movies"))
    with col4:
        yearly = pd.Series(summary["ratings_per_year"])
        fig = go.Figure(go.Bar(
            x=yearly.index, y=yearly.values, marker_color=SERIES[0],
            hovertemplate="%{x}<br>%{y:,} ratings<extra></extra>",
        ))
        fig.update_layout(title="Ratings given per year", yaxis_title="Ratings")
        show_chart(fig, 380)
        view_data(yearly.rename_axis("year").reset_index(name="ratings"))

    c1, c2, c3 = st.columns(3)
    with c1:
        theme.card("Sparse", f"Only {pct(summary['density'], 1)} of the user × movie grid is filled. "
                   "Recommenders must fill in the other 98% from patterns.")
    with c2:
        theme.card("Long tail", f"{pct(summary['share_movies_under_5'])} of movies have fewer than 5 ratings. "
                   "They are kept out of the recommendable catalogue because there is too little evidence.")
    with c3:
        theme.card("Positive skew", f"Average rating is {summary['mean_rating']:.2f}★ and 4★ is the most common. "
                   f"A rating of {RELEVANT_RATING:.0f}★ or more counts as “liked” in evaluation.")


# =========================================================
# RECOMMEND FOR A USER
# =========================================================
with user_tab:
    theme.section("Recommendations for an existing user",
                  "Built only from ratings before their test period, then checked against what they rated next")

    user_ids = sorted(history["userId"].unique())
    c1, c2 = st.columns([1, 1])
    with c1:
        user_id = st.selectbox("User", user_ids, index=user_ids.index(211) if 211 in user_ids else 0,
                               format_func=lambda u: f"User {u}")
    with c2:
        chosen = model_picker("user_model", best_name)

    seen = history[history["userId"] == user_id].merge(
        catalogue[["clean_title", "genres"]], left_on="movieId", right_index=True, how="left")
    later = future[future["userId"] == user_id]
    later_liked = later[later["rating"] >= RELEVANT_RATING].set_index("movieId")["rating"].to_dict()

    recs = recommend_for_user(models[chosen], user_id, history, catalogue)
    hits = {m: later_liked[m] for m in recs["movieId"] if m in later_liked}

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Movies rated", f"{len(seen):,}", "before the test period", delta_color="off")
    m2.metric("Their average", f"{seen['rating'].mean():.2f}★", f"vs {summary['mean_rating']:.2f}★ overall", delta_color="off")
    m3.metric("Liked later", f"{len(later_liked)}", f"movies rated ≥ {RELEVANT_RATING:.0f}★ afterwards", delta_color="off")
    m4.metric("Picks they liked", f"{len(hits)} / {TOP_K}", "recommendations confirmed", delta_color="off")

    left, right = st.columns([1.35, 1])
    with left:
        theme.section(f"Top {TOP_K} picks", "✓ marks a movie this user went on to rate highly")
        movie_list(recs, hits)
    with right:
        theme.section("Their taste profile", "Genres of the movies they rated 4★ or more")
        liked_genres = (seen[seen["rating"] >= RELEVANT_RATING]["genres"].dropna()
                        .str.split("|").explode().value_counts().head(8).sort_values())
        fig = go.Figure(go.Bar(
            x=liked_genres.values, y=liked_genres.index, orientation="h", marker_color=ACCENT,
            hovertemplate="%{y}<br>%{x} liked movies<extra></extra>",
        ))
        fig.update_layout(xaxis_title="Liked movies", margin=dict(t=20))
        show_chart(fig, 300)
        favourites = (seen.dropna(subset=["clean_title"]).sort_values(["rating", "timestamp"], ascending=False)
                      .head(8)[["clean_title", "rating"]]
                      .rename(columns={"clean_title": "Title", "rating": "Stars"}))
        st.markdown("**Their top-rated movies**")
        st.dataframe(favourites, width="stretch", hide_index=True)


# =========================================================
# BUILD YOUR TASTE (COLD START)
# =========================================================
with taste_tab:
    theme.section("New here? Pick a few movies you like",
                  "No account history needed: the model folds your picks in as 5★ ratings (and dislikes as 1★)")

    preset = st.radio("Start from a preset", list(TASTE_PRESETS) + ["Custom"], horizontal=True)
    default_ids = [title_lookup[t] for t in TASTE_PRESETS.get(preset, []) if t in title_lookup]

    c1, c2 = st.columns([1.4, 1])
    with c1:
        liked = st.multiselect("Movies you like", catalogue_options, default=default_ids,
                               format_func=label_of, key=f"liked_{preset}",
                               placeholder="Start typing a title…")
    with c2:
        disliked = st.multiselect("Movies you dislike (optional)", catalogue_options,
                                  format_func=label_of, key=f"disliked_{preset}",
                                  placeholder="Optional")
    chosen = model_picker("taste_model", best_name)

    if not liked:
        theme.callout("Choose at least one movie you like, or pick a preset above.")
    else:
        recs = recommend_for_new_user(models[chosen], liked, catalogue, disliked_ids=disliked)
        left, right = st.columns([1.35, 1])
        with left:
            theme.section(f"Your top {TOP_K}")
            movie_list(recs)
        with right:
            theme.section("Why these?", "Genre mix of your picks vs the recommendations")
            def genre_share(ids):
                return catalogue.loc[ids, "genres"].str.split("|").explode().value_counts(normalize=True)
            mix = pd.DataFrame({"Your picks": genre_share(liked), "Recommended": genre_share(recs["movieId"])}).fillna(0)
            mix = mix.loc[mix.max(axis=1).sort_values(ascending=False).index[:8]].iloc[::-1]
            fig = go.Figure()
            for i, column in enumerate(mix.columns):
                fig.add_trace(go.Bar(
                    x=mix[column], y=mix.index, orientation="h", name=column,
                    marker_color=[ACCENT, SERIES[0]][i],
                    hovertemplate="%{y}<br>%{x:.0%} of " + column.lower() + "<extra></extra>",
                ))
            fig.update_layout(barmode="group", xaxis_tickformat=".0%", margin=dict(t=20),
                              legend=dict(orientation="h", y=1.08, x=0))
            show_chart(fig, 380)
            view_data((mix.iloc[::-1] * 100).round(1).rename_axis("genre").reset_index())


# =========================================================
# SIMILAR MOVIES
# =========================================================
with similar_tab:
    theme.section("Movies like this one", "Pick a movie and a notion of “similar”")

    SOURCES = {
        "Watched and liked by the same people (Item-based CF)": "Item-based CF",
        "Same genres, tags and era (Content-based)": "Content-based",
        f"Selected model ({best_name})": best_name,
    }
    c1, c2 = st.columns([1.2, 1])
    with c1:
        default_movie = title_lookup.get("The Dark Knight", catalogue_options[0])
        movie_id = st.selectbox("Movie", catalogue_options, index=catalogue_options.index(default_movie),
                                format_func=label_of)
    with c2:
        source = st.selectbox("Similar by", list(SOURCES))

    picked = catalogue.loc[movie_id]
    genre_chips = " · ".join(str(picked["genres"]).split("|"))
    theme.callout(f"<b>{html.escape(label_of(movie_id))}</b> &nbsp;·&nbsp; {genre_chips} &nbsp;·&nbsp; "
                  f"{picked['avg_rating']:.2f}★ from {int(picked['n_ratings'])} ratings")

    similar = similar_movies(models[SOURCES[source]], movie_id, catalogue)
    left, right = st.columns([1.35, 1])
    with left:
        movie_list(similar)
    with right:
        theme.section("How strong is each match?", "Score relative to the closest match")
        strength = similar.assign(match=similar["score"] / similar["score"].max())
        strength = strength.iloc[::-1]
        fig = go.Figure(go.Bar(
            x=strength["match"], y=[f"{r}. {t[:28]}" for r, t in zip(strength["rank"], strength["clean_title"])],
            orientation="h", marker_color=MODEL_COLORS.get(SOURCES[source], ACCENT),
            hovertemplate="%{y}<br>%{x:.0%} of top match<extra></extra>",
        ))
        fig.update_layout(xaxis_tickformat=".0%", xaxis_range=[0, 1.05], margin=dict(t=20))
        show_chart(fig, 420)


# =========================================================
# MODEL COMPARISON
# =========================================================
with model_tab:
    theme.section("How the five approaches compare on the test set",
                  "Each user's latest 20% of ratings, never seen in training or tuning")

    metrics = [f"NDCG@{TOP_K}", f"Precision@{TOP_K}", f"Recall@{TOP_K}"]
    fig = make_subplots(rows=1, cols=3, subplot_titles=metrics, horizontal_spacing=0.08)
    order = test_metrics.sort_values(f"NDCG@{TOP_K}").index
    for col, metric in enumerate(metrics, start=1):
        fig.add_trace(go.Bar(
            x=test_metrics.loc[order, metric], y=[SHORT[m] for m in order], orientation="h",
            marker_color=[MODEL_COLORS[m] for m in order], showlegend=False,
            text=None if col == 1 else [f"{v:.3f}" for v in test_metrics.loc[order, metric]],
            textposition="outside",
            cliponaxis=False,
            error_x=dict(
                type="data", symmetric=False, color=TEXT_MUTED, thickness=1.5, width=4,
                array=(test_metrics.loc[order, "NDCG high"] - test_metrics.loc[order, metric]).tolist(),
                arrayminus=(test_metrics.loc[order, metric] - test_metrics.loc[order, "NDCG low"]).tolist(),
            ) if col == 1 else None,
            hovertemplate="%{y}<br>" + metric + " %{x:.4f}<extra></extra>",
        ), row=1, col=col)
        if col == 1:   # value labels sit just past the whisker so they never overlap it
            for m in order:
                fig.add_annotation(x=test_metrics.loc[m, "NDCG high"], y=SHORT[m], xanchor="left", xshift=6,
                                   text=f"{test_metrics.loc[m, metric]:.3f}", showarrow=False,
                                   font=dict(color=TEXT, size=12), row=1, col=1)
        top = test_metrics["NDCG high"].max() if col == 1 else test_metrics[metric].max()
        fig.update_xaxes(range=[0, top * 1.3], row=1, col=col)
    fig.update_layout(margin=dict(t=50))
    show_chart(fig, 330)
    st.caption(f"Whiskers on NDCG@{TOP_K}: 95% bootstrap interval over users ({int(best['Users evaluated'])} users, 1,000 resamples).")
    view_data(test_metrics.reset_index().round(4))

    tied = [m for m in test_metrics.index if m != best_name
            and test_metrics.loc[m, "Selected minus model (low)"] < 0 < test_metrics.loc[m, "Selected minus model (high)"]]
    theme.callout(
        f"<b>{best_name}</b> was chosen because it had the best NDCG@{TOP_K} on the validation slice. "
        f"On the test set it is <b>{lift:.0%} above popularity</b>, a gap the bootstrap confirms "
        f"(95% interval of the difference {popularity['Selected minus model (low)']:+.3f} to "
        f"{popularity['Selected minus model (high)']:+.3f}). It is <b>statistically tied</b> with "
        f"{' and '.join(SHORT[m] for m in tied)}: their intervals for the difference include zero. "
        "Content-based alone ranks poorly but covers far more of the catalogue."
    )

    col1, col2 = st.columns(2)
    with col1:
        fig = go.Figure(go.Bar(
            x=[SHORT[m] for m in test_metrics.index], y=test_metrics["Coverage"],
            marker_color=[MODEL_COLORS[m] for m in test_metrics.index],
            text=[pct(v) for v in test_metrics["Coverage"]], textposition="outside", cliponaxis=False,
            hovertemplate="%{x}<br>%{y:.1%} of catalogue recommended<extra></extra>",
        ))
        fig.update_layout(title="Catalogue coverage: share of movies ever recommended",
                          yaxis_tickformat=".0%", yaxis_range=[0, test_metrics["Coverage"].max() * 1.25])
        show_chart(fig, 340)
    with col2:
        fig = go.Figure(go.Scatter(
            x=[SHORT[m] for m in test_metrics.index], y=test_metrics["RMSE"], mode="markers+text",
            marker=dict(color=[MODEL_COLORS[m] for m in test_metrics.index], size=16,
                        line=dict(color=SURFACE, width=2)),
            text=[f"{v:.3f}" for v in test_metrics["RMSE"]], textposition="top center",
            textfont=dict(color=TEXT), cliponaxis=False,
            hovertemplate="%{x}<br>RMSE %{y:.4f}<extra></extra>",
        ))
        fig.update_layout(title="Star-rating error (RMSE, lower is better)", yaxis_title="RMSE (stars)",
                          yaxis_range=[test_metrics["RMSE"].min() - 0.03, test_metrics["RMSE"].max() + 0.03])
        show_chart(fig, 340)

    theme.section("Tuning on the validation slice", "Each user's ratings between the training and test periods")
    tuned = [("Matrix factorisation (SVD)", "Latent factors"), ("Item-based CF", "Neighbours kept"),
             ("Content-based", "Neighbours kept"), ("Hybrid (CF + content)", "Weight on SVD")]
    fig = make_subplots(rows=1, cols=4, subplot_titles=[SHORT[m] for m, _ in tuned], horizontal_spacing=0.06)
    for col, (name, axis) in enumerate(tuned, start=1):
        rows = tuning[tuning["Model"] == name]
        fig.add_trace(go.Scatter(
            x=rows["Setting"], y=rows[f"NDCG@{TOP_K}"], mode="lines+markers",
            line=dict(color=MODEL_COLORS[name], width=2), marker=dict(size=9),
            showlegend=False, hovertemplate=axis + " %{x}<br>NDCG@10 %{y:.4f}<extra></extra>",
        ), row=1, col=col)
        fig.update_xaxes(title_text=axis, row=1, col=col)
    fig.update_yaxes(title_text=f"Validation NDCG@{TOP_K}", row=1, col=1)
    fig.update_layout(margin=dict(t=50))
    show_chart(fig, 320)
    view_data(tuning.round(4))

    theme.section("Who benefits most?", "Test NDCG by how many movies the user had rated before")
    fig = go.Figure()
    for name in ["Popularity", best_name]:
        rows = by_activity[by_activity["Model"] == name].iloc[::-1]
        fig.add_trace(go.Bar(
            y=rows["Activity"], x=rows["ndcg"], name=name, orientation="h", marker_color=MODEL_COLORS[name],
            text=[f"{v:.3f}" for v in rows["ndcg"]], textposition="outside", cliponaxis=False,
            hovertemplate="%{y}<br>NDCG %{x:.3f}<extra>" + SHORT[name] + "</extra>",
        ))
    fig.update_layout(barmode="group", xaxis_title=f"NDCG@{TOP_K}", margin=dict(t=30),
                      xaxis_range=[0, by_activity["ndcg"].max() * 1.15],
                      legend=dict(orientation="h", y=1.08, x=0, traceorder="reversed"))
    show_chart(fig, 380)
    view_data(by_activity.round(4))


# =========================================================
# ABOUT
# =========================================================
with about_tab:
    theme.section("How it works")
    c1, c2, c3 = st.columns(3)
    with c1:
        theme.card("Data & split",
                   "MovieLens latest-small: 100,836 ratings (0.5–5★) from 610 users. Each user's ratings are "
                   "ordered by time: the first 70% train the models, the next 10% tune them, and the latest 20% "
                   "are the test. Models never see the future.")
    with c2:
        theme.card("Five recommenders",
                   "<b>Popularity</b>: most-rated movies. <b>Content-based</b>: TF-IDF on genres, tags and decade. "
                   "<b>Item-based CF</b>: cosine similarity of rating columns. <b>SVD</b>: truncated SVD of the "
                   "rating matrix. <b>Hybrid</b>: standardised blend of SVD and content scores.")
    with c3:
        theme.card("Evaluation",
                   f"For every user, {TOP_K} unseen catalogue movies are recommended and compared with movies they "
                   f"later rated ≥ {RELEVANT_RATING:.0f}★. Precision, recall, NDCG, hit rate and catalogue coverage "
                   "are reported, plus RMSE for star predictions. The model is chosen on validation NDCG.")

    theme.section("Limitations")
    st.markdown(
        "- **Small and old data**: 610 users who rated between 1996 and 2018; tastes and catalogues have moved on.\n"
        "- **Offline metrics are strict**: a movie the user would have loved but never rated counts as a miss, "
        "so absolute precision looks low. The comparison between models is what matters.\n"
        "- **Popularity bias**: SVD and the hybrid favour well-known titles; they recommend about a fifth of the catalogue.\n"
        "- **Catalogue limit**: movies with fewer than 5 ratings are never recommended.\n"
        "- **Top models are tied**: hybrid, SVD and item-based CF are within bootstrap noise of each other "
        "on the test set; all three clearly beat popularity."
    )
    theme.section("Run it yourself")
    st.code(
        "python -m src.preprocessing\npython -m src.eda\npython -m src.train\n"
        "python -m src.evaluation\nstreamlit run app.py",
        language="bash",
    )

theme.footer("Movie Recommendation Engine · ML + AI Portfolio · tusharrkabadi1")
