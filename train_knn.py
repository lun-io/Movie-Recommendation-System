
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors

# File paths
DATA_DIR = Path("data/raw")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

# Parameters
K = 100
BATCH_SIZE = 250

# 1. Load full MovieLens 20M ratings
print("Loading full ratings dataset...")

ratings = pd.read_csv(
    DATA_DIR / "ratings.csv",
    usecols=["userId", "movieId", "rating"],
    dtype={
        "userId": np.int32,
        "movieId": np.int32,
        "rating": np.float32,
    },
)

print(f"Total ratings: {len(ratings):,}")

# 2. Encode movie and user IDs as matrix positions
movie_indices, movie_ids = pd.factorize(
    ratings["movieId"], sort=True
)
user_indices, user_ids = pd.factorize(
    ratings["userId"], sort=True
)

# 3. Create sparse Movie-User rating matrix
movie_user_matrix = csr_matrix(
    (
        ratings["rating"].to_numpy(dtype=np.float32),
        (movie_indices, user_indices),
    ),
    shape=(len(movie_ids), len(user_ids)),
    dtype=np.float32,
)

del ratings, movie_indices, user_indices

print(f"Movies: {len(movie_ids):,}")
print(f"Users: {len(user_ids):,}")
print(f"Matrix shape: {movie_user_matrix.shape}")

# 4. Train Item-Based KNN
print("Fitting KNN model...")

knn = NearestNeighbors(
    n_neighbors=min(K + 1, len(movie_ids)),
    metric="cosine",
    algorithm="brute",
    n_jobs=-1,
)

knn.fit(movie_user_matrix)

# 5. Find Top-K neighbors in batches
results = []
total_movies = len(movie_ids)

for start in range(0, total_movies, BATCH_SIZE):
    end = min(start + BATCH_SIZE, total_movies)

    distances, indices = knn.kneighbors(
        movie_user_matrix[start:end]
    )

    for local_idx in range(end - start):
        movie_id = int(movie_ids[start + local_idx])
        neighbors_added = 0

        for distance, neighbor_idx in zip(
            distances[local_idx], indices[local_idx]
        ):
            neighbor_id = int(movie_ids[neighbor_idx])

            if neighbor_id == movie_id:
                continue

            results.append({
                "movieId": movie_id,
                "neighborId": neighbor_id,
                "similarity": float(1 - distance),
            })

            neighbors_added += 1

            if neighbors_added >= K:
                break

    print(f"Processed {end:,}/{total_movies:,} movies")

# 6. Save Top-K neighbors
neighbors_df = pd.DataFrame(results)

output_path = MODEL_DIR / "knn_neighbors_full.csv"
neighbors_df.to_csv(output_path, index=False)

print("\n=== Full Item-Based KNN Completed ===")
print(f"Movies: {total_movies:,}")
print(f"Users: {len(user_ids):,}")
print(f"Neighbors per movie: up to {K}")
print(f"Total neighbor records: {len(neighbors_df):,}")
print(f"Saved to: {output_path}")

# 7. Example: The Matrix (1999)
example = neighbors_df[
    neighbors_df["movieId"] == 2571
].head(10)

print("\n=== Top 10 Neighbors for The Matrix ===")
print(example.to_string(index=False))
