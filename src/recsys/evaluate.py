"""Rating-prediction errors and top-k ranking metrics."""

import numpy as np
import pandas as pd  


def rating_errors(scores: np.ndarray, test: pd.DataFrame) -> dict:
    pred = np.clip(scores[test["user_id"].to_numpy(), test["item_id"].to_numpy()], 1, 5)
    err = pred - test["rating"].to_numpy() 
    return {
        "rmse": round(float(np.sqrt(np.mean(err ** 2))), 4),
        "mae": round(float(np.mean(np.abs(err))), 4),
    }


def ranking_metrics(scores: np.ndarray, train: pd.DataFrame, test: pd.DataFrame,
                    k: int = 10, relevant_rating: int = 4) -> dict:
    """For each user with liked test items, rank unseen items and measure precision@k and recall@k."""
    shape = scores.shape
    seen = np.zeros(shape, dtype=bool)
    seen[train["user_id"].to_numpy(), train["item_id"].to_numpy()] = True

    liked = test[test["rating"] >= relevant_rating]
    relevant = np.zeros(shape, dtype=bool)
    relevant[liked["user_id"].to_numpy(), liked["item_id"].to_numpy()] = True

    users = np.unique(liked["user_id"].to_numpy())
    if len(users) == 0:
        return {"precision_at_k": 0.0, "recall_at_k": 0.0, "users_evaluated": 0}

    masked = np.where(seen[users], -np.inf, scores[users])
    top = np.argsort(-masked, axis=1)[:, :k]
    hits = np.take_along_axis(relevant[users], top, axis=1).sum(axis=1)
    n_relevant = relevant[users].sum(axis=1)

    return {
        "precision_at_k": round(float(np.mean(hits / k)), 4),
        "recall_at_k": round(float(np.mean(hits / n_relevant)), 4),
        "users_evaluated": int(len(users)),
    }
