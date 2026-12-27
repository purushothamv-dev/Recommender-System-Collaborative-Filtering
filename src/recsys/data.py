"""Ratings loading, validation, splitting and synthetic data generation."""

from pathlib import Path

import numpy as np
import pandas as pd 

REQUIRED_COLUMNS = ("user_id", "item_id", "rating")


def item_title(item_id: int) -> str:
    return f"Item-{int(item_id):03d}"


def generate_synthetic_ratings(n_users: int = 300, n_items: int = 150, density: float = 0.15,
                               latent_dims: int = 4, seed: int = 42) -> pd.DataFrame:
    """Ratings from a hidden low-rank taste model, so collaborative filtering has real structure."""
    rng = np.random.default_rng(seed)
    users = rng.normal(0, 1, (n_users, latent_dims))
    items = rng.normal(0, 1, (n_items, latent_dims))
    affinity = users @ items.T
    affinity = (affinity - affinity.mean()) / affinity.std()
    ratings = np.clip(np.round(3 + 1.2 * affinity + rng.normal(0, 0.5, affinity.shape)), 1, 5).astype(int)

    observed = rng.random(affinity.shape) < density
    u, i = np.nonzero(observed)
    return pd.DataFrame({"user_id": u, "item_id": i, "rating": ratings[u, i]})


def load_ratings(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    df = df.dropna(subset=list(REQUIRED_COLUMNS)).copy()
    df["user_id"] = df["user_id"].astype(int)
    df["item_id"] = df["item_id"].astype(int)
    df["rating"] = df["rating"].astype(float)
    if not df["rating"].between(1, 5).all():
        raise ValueError("Ratings must be between 1 and 5")
    return df.drop_duplicates(subset=["user_id", "item_id"]).reset_index(drop=True)


def split_ratings(df: pd.DataFrame, test_size: float, seed: int):
    test = df.sample(frac=test_size, random_state=seed)
    train = df.drop(test.index)
    return train.reset_index(drop=True), test.reset_index(drop=True)
