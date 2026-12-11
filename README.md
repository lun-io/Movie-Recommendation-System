
# 🎬 CineMatch — Movie Recommendation System

CineMatch is a personalized movie recommendation app built with Python, machine learning, and Streamlit.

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

- Combines KNN and content-based similarity scores with equal weights (50/50).
- Generates candidate movies based on the user's selected favorites.

### 4. XGBoost Re-Ranking

- Uses historical MovieLens ratings to train an XGBoost classifier.
- Considers KNN similarity, content similarity, hybrid score, and movie popularity.
- Re-ranks recommendation candidates based on predicted user preference.
- Supports iterative recommendations using user feedback.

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

## Run Locally

Install dependencies:

```bash
pip install -r requirements.txt
```

Configure the TMDb API key using Streamlit Secrets.

Start the app:

```bash
streamlit run app.py
```

## Current Status

Full-dataset version with KNN, content-based filtering, hybrid candidate generation, and XGBoost re-ranking.

The XGBoost evaluation is preliminary. Further evaluation with leakage-free data splits is needed to establish recommendation performance.

## Data Credits

MovieLens dataset: GroupLens Research

Movie posters and metadata: The Movie Database (TMDb)
