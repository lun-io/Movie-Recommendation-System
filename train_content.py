
from pathlib import Path
import csv

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.preprocessing import MultiLabelBinarizer, normalize

# File paths
DATA_DIR = Path("data/raw")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

# Parameters
K = 100
BATCH_SIZE = 200
GENRE_WEIGHT = 0.5
GENOME_WEIGHT = 0.5

# 1. Load all movies
print("Loading full movie dataset...")

movies = pd.read_csv(DATA_DIR / "movies.csv")
movies = movies.sort_values("movieId").reset_index(drop=True)

movie_ids = movies["movieId"].to_numpy()
n_movies = len(movie_ids)

print(f"Total movies: {n_movies:,}")

# 2. Create genre features
print("Building genre features...")

genre_lists = movies["genres"].fillna("").apply(
    lambda x: [
        genre for genre in x.split("|")
        if genre and genre != "(no genres listed)"
    ]
)

mlb = MultiLabelBinarizer(sparse_output=True)
genre_matrix = mlb.fit_transform(genre_lists).astype(np.float32)

# Normalize for cosine similarity
genre_matrix = normalize(genre_matrix, norm="l2")

print(f"Genre features: {genre_matrix.shape[1]}")

# 3. Load Tag Genome
print("Loading Tag Genome features...")

genome = pd.read_csv(
    DATA_DIR / "genome-scores.csv",
    usecols=["movieId", "tagId", "relevance"],
    dtype={
        "movieId": np.int32,
        "tagId": np.int32,
        "relevance": np.float32
    }
)

# Match Genome rows to the complete movie list
movie_index = pd.Index(movie_ids)
tag_ids = np.sort(genome["tagId"].unique())
tag_index = pd.Index(tag_ids)

rows = movie_index.get_indexer(genome["movieId"])
cols = tag_index.get_indexer(genome["tagId"])

valid = (rows >= 0) & (cols >= 0)

genome_matrix = csr_matrix(
    (
        genome.loc[valid, "relevance"].to_numpy(),
        (rows[valid], cols[valid])
    ),
    shape=(n_movies, len(tag_ids)),
    dtype=np.float32
)

# Track which movies have Genome information
has_genome = np.asarray(
    genome_matrix.getnnz(axis=1) > 0
)

genome_matrix = normalize(genome_matrix, norm="l2")

print(f"Genome features: {len(tag_ids)}")
print(f"Movies with Genome: {has_genome.sum():,}")

del genome, rows, cols, valid

# 4. Calculate similarities in batches
print("Calculating Content-Based similarities...")

output_path = MODEL_DIR / "content_neighbors_full.csv"
total_records = 0

with open(output_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["movieId", "neighborId", "similarity"])

    for start in range(0, n_movies, BATCH_SIZE):
        end = min(start + BATCH_SIZE, n_movies)

        # Genre cosine similarity
        genre_sim = (
            genre_matrix[start:end] @ genre_matrix.T
        ).toarray()

        # Genome cosine similarity
        genome_sim = (
            genome_matrix[start:end] @ genome_matrix.T
        ).toarray()

        # Combine both similarities
        scores = (
            GENRE_WEIGHT * genre_sim
            + GENOME_WEIGHT * genome_sim
        )

        # If either movie lacks Genome, use genre only
        both_have_genome = (
            has_genome[start:end, None]
            & has_genome[None, :]
        )

        scores[~both_have_genome] = (
            genre_sim[~both_have_genome]
        )

        # Find Top-K for each movie
        for local_idx in range(end - start):
            current_idx = start + local_idx
            movie_id = int(movie_ids[current_idx])

            similarities = scores[local_idx]

            # Exclude the movie itself
            similarities[current_idx] = -np.inf

            k = min(K, n_movies - 1)

            top_indices = np.argpartition(
                similarities, -k
            )[-k:]

            top_indices = top_indices[
                np.argsort(similarities[top_indices])[::-1]
            ]

            for neighbor_idx in top_indices:
                similarity = float(similarities[neighbor_idx])

                # Do not save unrelated zero-score movies
                if similarity <= 0:
                    continue

                writer.writerow([
                    movie_id,
                    int(movie_ids[neighbor_idx]),
                    similarity
                ])

                total_records += 1

        print(f"Processed {end:,}/{n_movies:,} movies")

print("\n=== Full Content-Based Completed ===")
print(f"Movies: {n_movies:,}")
print(f"Neighbors per movie: up to {K}")
print(f"Total neighbor records: {total_records:,}")
print(f"Saved to: {output_path}")
