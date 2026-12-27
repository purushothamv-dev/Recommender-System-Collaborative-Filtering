"""Train all candidate recommenders, pick the best by precision@k, save artifacts."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd 

from .config import Config
from .data import split_ratings
from .evaluate import ranking_metrics, rating_errors
from .models import ALS, ItemKNN, Popularity


def build_candidates(cfg: Config) -> dict:
    return {
        "popularity": Popularity(),
        "item_knn": ItemKNN(),
        "als": ALS(factors=cfg.als_factors, reg=cfg.als_reg, iters=cfg.als_iters,
                   random_state=cfg.random_state),
    }


def train_and_save(df: pd.DataFrame, cfg: Config) -> dict:
    train, test = split_ratings(df, cfg.test_size, cfg.random_state)
    n_users = int(df["user_id"].max()) + 1
    n_items = int(df["item_id"].max()) + 1

    results = {}
    best_name, best_precision, best_scores = None, -1.0, None
    for name, model in build_candidates(cfg).items():
        scores = model.fit(train, n_users, n_items).predict_matrix()
        metrics = {**rating_errors(scores, test),
                   **ranking_metrics(scores, train, test, cfg.top_k, cfg.relevant_rating)}
        results[name] = metrics
        if metrics["precision_at_k"] > best_precision:
            best_name, best_precision, best_scores = name, metrics["precision_at_k"], scores

    out = Path(cfg.artifacts_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump({"name": best_name, "scores": best_scores, "train": train}, out / "model.joblib")

    summary = {
        "best_model": best_name,
        "models": results,
        "train_ratings": int(len(train)),
        "test_ratings": int(len(test)),
        "users": n_users,
        "items": n_items,
    }
    (out / "metrics.json").write_text(json.dumps(summary, indent=2))
    return summary


def recommend(model_path, user_id: int, n: int = 10) -> list:
    """Top-n unseen items for a user, using the saved score matrix."""
    bundle = joblib.load(model_path)
    scores, train = bundle["scores"], bundle["train"]
    if not 0 <= user_id < scores.shape[0]:
        raise ValueError(f"user_id must be between 0 and {scores.shape[0] - 1}")

    from .data import item_title

    row = scores[user_id].copy()
    seen = train.loc[train["user_id"] == user_id, "item_id"].to_numpy()
    row[seen] = -np.inf
    top = np.argsort(-row)[:n]
    return [
        {"item": item_title(i), "predicted_rating": round(float(row[i]), 2)}
        for i in top
    ]
