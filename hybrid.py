
from pathlib import Path
from functools import lru_cache

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

MODEL_DIR = Path("models")
CATALOG_PATH = Path("data/deploy/movie_catalog.csv")

KNN_WEIGHT = 0.5
CONTENT_WEIGHT = 0.5
NEGATIVE_WEIGHT = 0.5

FEATURES = [
    "knn_score",
    "content_score",
    "hybrid_score",
    "log_rating_count",
    "seed_count",
]


@lru_cache(maxsize=1)
def load_models():
    """Load the trained model and neighbor tables once."""

    dtypes = {
        "movieId": "int32",
        "neighborId": "int32",
        "similarity": "float32",
    }

    knn = pd.read_csv(
        MODEL_DIR / "knn_neighbors_full.csv",
        dtype=dtypes,
    ).set_index("movieId")

    content = pd.read_csv(
        MODEL_DIR / "content_neighbors_full.csv",
        dtype=dtypes,
    ).set_index("movieId")

    movies = pd.read_csv(CATALOG_PATH)

    xgb = XGBClassifier()
    xgb.load_model(MODEL_DIR / "xgboost_ranker.json")

    return knn, content, movies, xgb


def get_scores(neighbors, seed_movies):
    """Average similarity, treating missing neighbors as zero."""

    if not seed_movies:
        return pd.Series(dtype="float32")

    available = list(set(seed_movies) & set(neighbors.index))

    if not available:
        return pd.Series(dtype="float32")

    selected = neighbors.loc[available]

    return (
        selected.groupby("neighborId")["similarity"].sum()
        / len(seed_movies)
    )



def recommend_hybrid(
    liked_movies,
    disliked_movies=None,
    exclude_movies=None,
    top_n=10,
    selected_genres=None,
):

    """Generate Hybrid candidates and re-rank with XGBoost."""

    knn, content, movies, xgb = load_models()

    liked_movies = list(dict.fromkeys(
        int(mid) for mid in liked_movies
    ))
    disliked_movies = list(dict.fromkeys(
        int(mid) for mid in (disliked_movies or [])
    ))
    exclude_movies = list(dict.fromkeys(
        int(mid) for mid in (exclude_movies or [])
    ))

    disliked_set = set(disliked_movies)
    liked_movies = [
        mid for mid in liked_movies
        if mid not in disliked_set
    ]

    if not liked_movies:
        return pd.DataFrame()

    # 1. Generate scores from both models
    knn_scores = get_scores(knn, liked_movies)
    content_scores = get_scores(content, liked_movies)

    candidate_ids = knn_scores.index.union(
        content_scores.index
    )

    if len(candidate_ids) == 0:
        return pd.DataFrame()

    candidates = pd.DataFrame({
        "movieId": candidate_ids.astype(int),
        "knn_score": knn_scores.reindex(
            candidate_ids, fill_value=0
        ).to_numpy(),
        "content_score": content_scores.reindex(
            candidate_ids, fill_value=0
        ).to_numpy(),
    })

    # 2. Calculate original 50/50 Hybrid score
    candidates["hybrid_score"] = (
        KNN_WEIGHT * candidates["knn_score"]
        + CONTENT_WEIGHT * candidates["content_score"]
    )

    # 3. Exclude already selected / hidden movies
    excluded = set(
        liked_movies + disliked_movies + exclude_movies
    )

    candidates = candidates[
        ~candidates["movieId"].isin(excluded)
    ].copy()

    if candidates.empty:
        return pd.DataFrame()

    # 4. Add movie information and popularity
    candidates = candidates.merge(
        movies[
            ["movieId", "title", "genres", "rating_count"]
        ],
        on="movieId",
        how="inner",
    )

    if candidates.empty:
        return pd.DataFrame()

    # Filter recommendations by selected genres
    if selected_genres:
        genre_set = set(selected_genres)

        candidates = candidates[
            candidates["genres"].fillna("").apply(
                lambda genres: bool(
                    set(genres.split("|")) & genre_set
                )
            )
        ].copy()

        if candidates.empty:
            return pd.DataFrame()

    candidates["log_rating_count"] = np.log1p(
        candidates["rating_count"].fillna(0)
    )

    candidates["seed_count"] = len(liked_movies)

    # 5. Predict preference probability using XGBoost
    candidates["xgboost_score"] = xgb.predict_proba(
        candidates[FEATURES]
    )[:, 1]

    # 6. Apply negative feedback penalty
    if disliked_movies:
        knn_negative = get_scores(knn, disliked_movies)
        content_negative = get_scores(
            content, disliked_movies
        )

        negative_scores = (
            KNN_WEIGHT * knn_negative
        ).add(
            CONTENT_WEIGHT * content_negative,
            fill_value=0,
        )

        candidates["negative_score"] = (
            candidates["movieId"]
            .map(negative_scores)
            .fillna(0)
        )
    else:
        candidates["negative_score"] = 0.0

    candidates["final_score"] = (
        candidates["xgboost_score"]
        - NEGATIVE_WEIGHT * candidates["negative_score"]
    )

    # 7. Return final Top-N recommendations
    results = (
        candidates
        .sort_values("final_score", ascending=False)
        .head(top_n)
        .copy()
    )

    # Keep hybrid_score for compatibility with app.py.
    # It remains the original 50/50 similarity score.
    return results[
        [
            "movieId",
            "title",
            "genres",
            "hybrid_score",
            "xgboost_score",
            "final_score",
        ]
    ].reset_index(drop=True)


if __name__ == "__main__":
    results = recommend_hybrid(
        liked_movies=[2571, 260],
        disliked_movies=[480],
        top_n=10,
    )

    print("\n=== Hybrid + XGBoost Recommendations ===")
    print(
        results[
            [
                "title",
                "hybrid_score",
                "xgboost_score",
                "final_score",
            ]
        ].to_string(index=False)
    )
