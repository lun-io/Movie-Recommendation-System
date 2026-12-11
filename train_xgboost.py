
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import roc_auc_score, accuracy_score

RAW_DIR = Path("data/raw")
MODEL_DIR = Path("models")
CATALOG_PATH = Path("data/deploy/movie_catalog.csv")

MODEL_DIR.mkdir(exist_ok=True)

# Training parameters
MAX_USERS = 2000
SEED_MOVIES = 10
TARGET_MOVIES = 30
RANDOM_STATE = 42

FEATURES = [
    "knn_score",
    "content_score",
    "hybrid_score",
    "log_rating_count",
    "seed_count",
]

rng = np.random.default_rng(RANDOM_STATE)

# 1. Load movie popularity
print("Loading movie catalog...")

catalog = pd.read_csv(
    CATALOG_PATH,
    usecols=["movieId", "rating_count"]
)

popularity = catalog.set_index("movieId")[
    "rating_count"
].to_dict()

# 2. Select users from full MovieLens ratings
print("Selecting training users...")

all_users = set()

for chunk in pd.read_csv(
    RAW_DIR / "ratings.csv",
    usecols=["userId"],
    chunksize=500_000,
):
    all_users.update(chunk["userId"].unique())

selected_users = set(
    rng.choice(
        sorted(all_users),
        size=min(MAX_USERS, len(all_users)),
        replace=False,
    ).tolist()
)

# 3. Load ratings for selected users
print("Loading selected users' ratings...")

rating_chunks = []

for chunk in pd.read_csv(
    RAW_DIR / "ratings.csv",
    usecols=["userId", "movieId", "rating"],
    chunksize=500_000,
):
    filtered = chunk[
        chunk["userId"].isin(selected_users)
    ]

    if not filtered.empty:
        rating_chunks.append(filtered)

ratings = pd.concat(rating_chunks, ignore_index=True)

# 4. Build user profiles and target examples
print("Preparing training examples...")

profiles = []
seed_ids = set()

for user_id, group in ratings.groupby("userId"):
    positives = group[group["rating"] >= 4.0]
    negatives = group[group["rating"] <= 3.0]

    if len(positives) < SEED_MOVIES + 2:
        continue

    if len(negatives) < 2:
        continue

    positives = positives.sample(
        frac=1, random_state=RANDOM_STATE
    )

    seeds = positives.head(SEED_MOVIES)[
        "movieId"
    ].astype(int).tolist()

    positive_targets = positives.iloc[SEED_MOVIES:]
    targets = pd.concat([
        positive_targets,
        negatives,
    ])

    targets = targets.sample(
        n=min(TARGET_MOVIES, len(targets)),
        random_state=RANDOM_STATE,
    )

    profiles.append((
        int(user_id),
        seeds,
        targets[["movieId", "rating"]].copy()
    ))

    seed_ids.update(seeds)

print(f"Eligible users: {len(profiles):,}")

if len(profiles) < 20:
    raise ValueError(
        "Not enough eligible users. Increase MAX_USERS."
    )

# 5. Load Top-100 neighbor scores
print("Loading KNN and Content-Based scores...")

def load_neighbor_lookup(filename):
    neighbors = pd.read_csv(
        MODEL_DIR / filename,
        dtype={
            "movieId": "int32",
            "neighborId": "int32",
            "similarity": "float32",
        },
    )

    neighbors = neighbors[
        neighbors["movieId"].isin(seed_ids)
    ]

    lookup = defaultdict(dict)

    for row in neighbors.itertuples(index=False):
        lookup[int(row.movieId)][
            int(row.neighborId)
        ] = float(row.similarity)

    return lookup


knn_lookup = load_neighbor_lookup(
    "knn_neighbors_full.csv"
)

content_lookup = load_neighbor_lookup(
    "content_neighbors_full.csv"
)

# 6. Generate XGBoost training features
print("Building feature matrix...")

records = []

for user_id, seeds, targets in profiles:
    for target in targets.itertuples(index=False):
        movie_id = int(target.movieId)
        rating = float(target.rating)

        knn_score = np.mean([
            knn_lookup.get(seed, {}).get(movie_id, 0.0)
            for seed in seeds
        ])

        content_score = np.mean([
            content_lookup.get(seed, {}).get(movie_id, 0.0)
            for seed in seeds
        ])

        records.append({
            "userId": user_id,
            "knn_score": knn_score,
            "content_score": content_score,
            "hybrid_score": (
                0.5 * knn_score
                + 0.5 * content_score
            ),
            "log_rating_count": np.log1p(
                popularity.get(movie_id, 0)
            ),
            "seed_count": len(seeds),
            "label": int(rating >= 4.0),
        })

dataset = pd.DataFrame(records)

print(f"Training examples: {len(dataset):,}")
print("Label distribution:")
print(dataset["label"].value_counts())

if dataset["label"].nunique() < 2:
    raise ValueError("Training requires both labels.")

# 7. Split by user
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=RANDOM_STATE,
)

train_idx, test_idx = next(
    splitter.split(
        dataset,
        dataset["label"],
        groups=dataset["userId"],
    )
)

X_train = dataset.iloc[train_idx][FEATURES]
y_train = dataset.iloc[train_idx]["label"]

X_test = dataset.iloc[test_idx][FEATURES]
y_test = dataset.iloc[test_idx]["label"]

# 8. Train XGBoost
print("Training XGBoost...")

model = XGBClassifier(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="binary:logistic",
    eval_metric="logloss",
    tree_method="hist",
    random_state=RANDOM_STATE,
    n_jobs=-1,
)

model.fit(X_train, y_train)

# 9. Initial evaluation
probabilities = model.predict_proba(X_test)[:, 1]
predictions = (probabilities >= 0.5).astype(int)

print("\n=== XGBoost Initial Results ===")

if y_test.nunique() == 2:
    print(
        f"ROC AUC: "
        f"{roc_auc_score(y_test, probabilities):.4f}"
    )

print(
    f"Accuracy: "
    f"{accuracy_score(y_test, predictions):.4f}"
)

print("\nFeature importance:")
for name, importance in zip(
    FEATURES, model.feature_importances_
):
    print(f"{name}: {importance:.4f}")

# 10. Save model
output_path = MODEL_DIR / "xgboost_ranker.json"
model.save_model(output_path)

print(f"\nModel saved to: {output_path}")
