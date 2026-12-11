
from pathlib import Path
from collections import Counter

import pandas as pd

RAW_DIR = Path("data/raw")
DEPLOY_DIR = Path("data/deploy")
DEPLOY_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load all movies
movies = pd.read_csv(
    RAW_DIR / "movies.csv"
)

print(f"Total movies: {len(movies):,}")

# 2. Count ratings per movie
print("Counting ratings...")

rating_counts = Counter()

for chunk in pd.read_csv(
    RAW_DIR / "ratings.csv",
    usecols=["movieId"],
    chunksize=500_000
):
    rating_counts.update(
        chunk["movieId"].value_counts().to_dict()
    )

movies["rating_count"] = (
    movies["movieId"]
    .map(rating_counts)
    .fillna(0)
    .astype(int)
)

# 3. Load TMDb ID mapping
links = pd.read_csv(
    RAW_DIR / "links.csv",
    usecols=["movieId", "tmdbId"]
)

# 4. Build deployment catalog
catalog = movies.merge(
    links,
    on="movieId",
    how="left"
)

catalog = catalog.sort_values(
    "rating_count",
    ascending=False
)

# 5. Save catalog
output_path = DEPLOY_DIR / "movie_catalog.csv"

catalog.to_csv(output_path, index=False)

print("\n=== Full Deployment Catalog ===")
print(f"Movies: {len(catalog):,}")
print(f"Movies with TMDb ID: {catalog['tmdbId'].notna().sum():,}")
print(f"Saved to: {output_path}")
