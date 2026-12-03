
from pathlib import Path
import pandas as pd

DATA_DIR = Path("data/sample")
MODEL_DIR = Path("models")

# Hybrid model weights
KNN_WEIGHT = 0.5
CONTENT_WEIGHT = 0.5

# Load data
movies = pd.read_csv(DATA_DIR / "movies.csv")

knn_sim = pd.read_csv(
    MODEL_DIR / "knn_similarity.csv",
    index_col=0
)

content_sim = pd.read_csv(
    MODEL_DIR / "content_similarity.csv",
    index_col=0
)

# Convert movie IDs to integers
knn_sim.index = knn_sim.index.astype(int)
knn_sim.columns = knn_sim.columns.astype(int)

content_sim.index = content_sim.index.astype(int)
content_sim.columns = content_sim.columns.astype(int)

# Ensure both matrices use the same movie order
movie_ids = knn_sim.index

content_sim = content_sim.loc[movie_ids, movie_ids]
knn_sim = knn_sim.loc[movie_ids, movie_ids]



# Negative feedback strength
NEGATIVE_WEIGHT = 0.5


def recommend_hybrid(
    liked_movies,
    disliked_movies=None,
    exclude_movies=None,
    top_n=10
):
    """
    Generate hybrid recommendations using user feedback.

    liked_movies: watched and liked movie IDs
    disliked_movies: watched and disliked movie IDs
    exclude_movies: movie IDs to hide from results
    top_n: number of recommendations
    """

    disliked_movies = disliked_movies or []
    exclude_movies = exclude_movies or []

    # Keep only movie IDs available in the model
    valid_ids = set(movie_ids)

    liked_movies = list(set(liked_movies) & valid_ids)
    disliked_movies = list(set(disliked_movies) & valid_ids)

    # Prevent contradictory feedback
    liked_movies = [
        mid for mid in liked_movies
        if mid not in disliked_movies
    ]

    if not liked_movies:
        return pd.DataFrame()

    # 1. Combine KNN and Content-Based similarity
    hybrid_sim = (
        KNN_WEIGHT * knn_sim
        + CONTENT_WEIGHT * content_sim
    )

    # 2. Positive preference scores
    positive_scores = hybrid_sim.loc[liked_movies].mean(axis=0)

    # 3. Negative preference scores
    if disliked_movies:
        negative_scores = hybrid_sim.loc[
            disliked_movies
        ].mean(axis=0)
    else:
        negative_scores = pd.Series(
            0.0,
            index=movie_ids
        )

    # 4. Final personalized scores
    final_scores = (
        positive_scores
        - NEGATIVE_WEIGHT * negative_scores
    )

    # 5. Exclude already watched / hidden movies
    excluded = set(
        liked_movies + disliked_movies + exclude_movies
    )

    final_scores = final_scores.drop(
        list(excluded),
        errors="ignore"
    )

    # 6. Select Top-N movies
    top_movies = final_scores.nlargest(top_n)

    results = pd.DataFrame({
        "movieId": top_movies.index,
        "hybrid_score": top_movies.values
    })

    results = results.merge(
        movies[["movieId", "title", "genres"]],
        on="movieId",
        how="left"
    )

    return results


# Test the updated recommendation function
if __name__ == "__main__":

    liked_movies = [2571, 260]
    disliked_movies = [480]

    recommendations = recommend_hybrid(
        liked_movies=liked_movies,
        disliked_movies=disliked_movies,
        top_n=10
    )

    print("\n=== Recommendations With Feedback ===")
    print(
        recommendations[
            ["title", "genres", "hybrid_score"]
        ].to_string(index=False)
    )



# Example: user likes two movies
if __name__ == "__main__":
    liked_movies = [2571, 260]
    # 2571 = The Matrix
    # 260 = Star Wars: Episode IV

    recommendations = recommend_hybrid(
        liked_movies,
        top_n=10
    )

    print("\n=== Hybrid Recommendations ===")
    print(
        recommendations[
            ["title", "genres", "hybrid_score"]
        ].to_string(index=False)
    )
