"""Three recommenders sharing one interface: fit(), then predict_matrix().

predict_matrix() returns a (n_users, n_items) array of predicted ratings.
The matrices are dense, which suits demo- to medium-sized catalogues.
"""

import numpy as np
import pandas as pd 


def _dense(train: pd.DataFrame, n_users: int, n_items: int):
    R = np.zeros((n_users, n_items))
    M = np.zeros((n_users, n_items), dtype=bool)
    R[train["user_id"].to_numpy(), train["item_id"].to_numpy()] = train["rating"].to_numpy()
    M[train["user_id"].to_numpy(), train["item_id"].to_numpy()] = True
    return R, M


class Popularity:
    """Damped average rating per item, the same for every user."""

    name = "popularity"

    def __init__(self, damping: float = 5.0):
        self.damping = damping

    def fit(self, train, n_users, n_items):
        self.n_users = n_users
        mu = train["rating"].mean()
        stats = train.groupby("item_id")["rating"].agg(["sum", "count"])
        scores = np.full(n_items, mu)
        scores[stats.index.to_numpy()] = (stats["sum"] + self.damping * mu) / (stats["count"] + self.damping)
        self.item_scores = scores
        return self

    def predict_matrix(self):
        return np.tile(self.item_scores, (self.n_users, 1))


class ItemKNN:
    """Item-item cosine similarity; predicts from the user's ratings of similar items."""

    name = "item_knn"

    def fit(self, train, n_users, n_items):
        self.R, self.M = _dense(train, n_users, n_items)
        self.mu = float(train["rating"].mean())
        norms = np.linalg.norm(self.R, axis=0)
        norms[norms == 0] = 1.0
        S = (self.R.T @ self.R) / np.outer(norms, norms)
        np.fill_diagonal(S, 0.0)
        self.S = S
        return self

    def predict_matrix(self):
        numerator = self.R @ self.S.T
        denominator = self.M.astype(float) @ np.abs(self.S).T
        safe = np.where(denominator > 0, denominator, 1.0)
        return np.where(denominator > 0, numerator / safe, self.mu)


class ALS:
    """Matrix factorization by alternating least squares with L2 regularization."""

    name = "als"

    def __init__(self, factors: int = 8, reg: float = 3.0, iters: int = 15, random_state: int = 42):
        self.k = factors
        self.reg = reg
        self.iters = iters
        self.random_state = random_state

    def fit(self, train, n_users, n_items):
        R, M = _dense(train, n_users, n_items)
        self.mu = float(train["rating"].mean())
        Rc = np.where(M, R - self.mu, 0.0)

        rng = np.random.default_rng(self.random_state)
        P = rng.normal(0, 0.1, (n_users, self.k))
        Q = rng.normal(0, 0.1, (n_items, self.k))
        eye = np.eye(self.k)

        for _ in range(self.iters):
            for u in range(n_users):
                idx = M[u]
                if not idx.any():
                    P[u] = 0.0
                    continue
                Qi = Q[idx]
                P[u] = np.linalg.solve(Qi.T @ Qi + self.reg * eye, Qi.T @ Rc[u, idx])
            for i in range(n_items):
                idx = M[:, i]
                if not idx.any():
                    Q[i] = 0.0
                    continue
                Pu = P[idx]
                Q[i] = np.linalg.solve(Pu.T @ Pu + self.reg * eye, Pu.T @ Rc[idx, i])

        self.P, self.Q = P, Q
        return self

    def predict_matrix(self):
        return self.P @ self.Q.T + self.mu
