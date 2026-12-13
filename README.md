
# 🎬 Movie Recommendation System

A personalized movie recommendation app built with Python, machine learning, and Streamlit.

The app uses the MovieLens 20M dataset to recommend movies based on user preferences, combining collaborative filtering, content-based filtering, and XGBoost re-ranking.

## Dataset

We use the MovieLens 20M dataset from GroupLens, containing:

- Over 20 million movie ratings
- Approximately 138,000 users
- Over 27,000 movies
- Movie genres and Tag Genome features

Source: https://grouplens.org/datasets/movielens/

## Machine Learning Approach

### 1. Item-Based Collaborative Filtering (KNN)

- Builds a sparse movie-user rating matrix.
- Uses cosine similarity to identify similar movies based on user rating patterns.
- Stores the top 100 nearest neighbors for each movie.

### 2. Content-Based Filtering

- Uses movie genres and Tag Genome relevance scores.
- Calculates cosine similarity between movie feature vectors.
- Stores up to 100 similar movies per movie.
- Uses genre similarity when Tag Genome information is unavailable.

### 3. Hybrid Recommendation

- Generates candidate movies from the KNN and content-based top-100 neighbor lists based on the user's selected favorites.
- Combines KNN and content-based similarity scores with equal weights (50/50).
- Uses these scores as features for XGBoost re-ranking rather than directly ranking by hybrid similarity alone.

### 4. XGBoost Re-Ranking

- Trains an XGBoost classifier using historical MovieLens user ratings.
- Randomly samples up to 2,000 users and retains users with sufficient positive and negative ratings.
- Uses 10 positively rated movies as seeds and up to 30 additional rated movies as training targets per eligible user.
- Uses five features: KNN similarity, content similarity, hybrid score, log-transformed rating count, and seed count.
- Predicts user preference probabilities to re-rank candidate movies.

## App Features

1. Select preferred movie genres.
2. Choose favorite movies or search by title.
3. Get personalized movie recommendations.
4. Like, dislike, or mark recommended movies as not seen.
5. Save movies to a watchlist and export it as CSV.
6. Refine recommendations based on feedback.

Movie posters are retrieved dynamically using the TMDb API.

## Technology Stack

- Python
- Pandas, NumPy, SciPy
- Scikit-learn
- XGBoost
- Streamlit
- TMDb API
