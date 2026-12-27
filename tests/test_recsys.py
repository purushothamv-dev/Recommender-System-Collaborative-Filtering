import json
from dataclasses import replace

import numpy as np. 
import pandas as pd
import pytest

from recsys.cli import main
from recsys.config import Config
from recsys.data import generate_synthetic_ratings, split_ratings
from recsys.evaluate import  ranking_metrics, rating_errors
from recsys.models import ALS, ItemKNN, Popularity
from recsys.train import recommend, train_and_save


@pytest.fixture
def ratings():
    return generate_synthetic_ratings(n_users=120, n_items=60, density=0.2, seed=3)


def test_generate_is_reproducible_and_in_range():
    a = generate_synthetic_ratings(50, 30, 0.3, seed=1)
    b = generate_synthetic_ratings(50, 30, 0.3, seed=1)
    pd.testing.assert_frame_equal(a, b)
    assert a["rating"].between(1, 5).all()
    assert not a.duplicated(["user_id", "item_id"]).any()


def test_split_is_disjoint_and_complete(ratings):
    train, test = split_ratings(ratings, 0.2, seed=0)
    assert len(train) + len(test) == len(ratings)
    merged = pd.merge(train, test, on=["user_id", "item_id"])
    assert merged.empty


def test_models_return_full_score_matrix(ratings):
    train, _ = split_ratings(ratings, 0.2, seed=0)
    n_users, n_items = 120, 60
    for model in (Popularity(), ItemKNN(), ALS(factors=4, iters=5)):
        scores = model.fit(train, n_users, n_items).predict_matrix()
        assert scores.shape == (n_users, n_items), model.name
        assert np.isfinite(scores).all(), model.name


def test_als_beats_global_mean_on_rmse(ratings):
    train, test = split_ratings(ratings, 0.2, seed=0)
    mean_scores = np.full((120, 60), train["rating"].mean())
    als_scores = ALS(factors=8, reg=3.0, iters=15).fit(train, 120, 60).predict_matrix()
    assert rating_errors(als_scores, test)["rmse"] < rating_errors(mean_scores, test)["rmse"]


def test_ranking_metrics_perfect_ranker_scores_high():
    train = pd.DataFrame({"user_id": [0], "item_id": [0], "rating": [5.0]})
    test = pd.DataFrame({"user_id": [0, 0], "item_id": [1, 2], "rating": [5.0, 5.0]})
    scores = np.zeros((1, 5))
    scores[0, 1] = scores[0, 2] = 10.0  # the two liked items rank first
    metrics = ranking_metrics(scores, train, test, k=2)
    assert metrics["precision_at_k"] == 1.0
    assert metrics["recall_at_k"] == 1.0


def test_recommend_excludes_seen_items(tmp_path, ratings):
    cfg = replace(Config(), artifacts_dir=tmp_path, als_iters=5)
    train_and_save(ratings, cfg)
    user = int(ratings["user_id"].iloc[0])
    seen = set(ratings.loc[ratings["user_id"] == user, "item_id"])
    recs = recommend(tmp_path / "model.joblib", user, n=10)
    assert len(recs) == 10
    assert not any(int(r["item"].split("-")[1]) in seen for r in recs)


def test_train_saves_artifacts(tmp_path, ratings):
    cfg = replace(Config(), artifacts_dir=tmp_path, als_iters=5)
    summary = train_and_save(ratings, cfg)
    assert summary["best_model"] in {"popularity", "item_knn", "als"}
    assert (tmp_path / "model.joblib").exists()
    saved = json.loads((tmp_path / "metrics.json").read_text())
    assert saved["best_model"] == summary["best_model"]


def test_recommend_rejects_unknown_user(tmp_path, ratings):
    cfg = replace(Config(), artifacts_dir=tmp_path, als_iters=3)
    train_and_save(ratings, cfg)
    with pytest.raises(ValueError):
        recommend(tmp_path / "model.joblib", 10_000, n=5)


def test_cli_generate_train_recommend(tmp_path):
    data = tmp_path / "ratings.csv"
    assert main(["generate-data", "--users", "80", "--items", "40", "--out", str(data)]) == 0
    art = tmp_path / "art"
    assert main(["train", "--data", str(data), "--artifacts", str(art)]) == 0
    assert main(["recommend", "--model", str(art / "model.joblib"), "--user", "0", "-n", "5"]) == 0
