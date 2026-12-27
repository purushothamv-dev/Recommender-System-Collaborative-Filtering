# Recommender-System-Collaborative-Filtering

A collaborative-filtering recommender that compares three approaches on user–item ratings: a damped popularity baseline, item-based cosine similarity, and matrix factorization trained with alternating least squares (ALS). It evaluates them on rating error (RMSE, MAE) and top-k ranking (precision@k, recall@k), keeps the best model, and recommends unseen items for any user.

## Features

- **Three recommenders** with one shared interface: `fit()` then `predict_matrix()`.
- **Evaluation**: RMSE and MAE for rating prediction, plus precision@k and recall@k for ranking. Items a user already rated are never recommended back.
- **Synthetic data**: ratings generated from a hidden low-rank taste model, so the methods have real structure to learn.
- **CLI**: `generate-data`, `train` and `recommend` subcommands.
- **Dependencies**: NumPy, pandas and joblib only.
- **Quality**: pytest suite, GitHub Actions CI, and a Dockerfile.

## Quick start 

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

recsys generate-data --users 300 --items 150 --out data/ratings.csv
recsys train --data data/ratings.csv --artifacts artifacts
recsys recommend --user 7 -n 10
pytest -q
```

## Input format

A CSV with `user_id, item_id, rating`. IDs are integers, and ratings are between 1 and 5. Duplicate user–item pairs are dropped.

## Outputs

| File | Contents |
| --- | --- |
| `model.joblib` | Best model's score matrix and the training ratings (used to exclude seen items) |
| `metrics.json` | RMSE, MAE, precision@k and recall@k for each model, and the chosen model |

## How the models work

- **Popularity**: each item's average rating, damped toward the global mean so items with few ratings don't dominate.
- **Item KNN**: cosine similarity between item rating vectors. A user's predicted rating for an item is a similarity-weighted average of their ratings on other items.
- **ALS**: factorizes the rating matrix into user and item factors with L2 regularization, alternating between solving for users and for items.

Selection uses precision@k on the held-out test split, because the goal is a good top-k list.

## Project layout

```
src/recsys/
  config.py     # Split size, top-k, ALS settings, paths
  data.py       # Ratings loading, splitting, synthetic generator
  models.py     # Popularity, ItemKNN and ALS recommenders
  evaluate.py   # Rating errors and ranking metrics
  train.py      # Model comparison, saving and recommend()
  cli.py        # Command-line interface
tests/          # pytest suite
.github/workflows/ci.yml
Dockerfile
```

## Scaling

The models use dense user-by-item matrices, which work well for catalogues of a few thousand items. For larger data, switch to sparse matrices (for example, `scipy.sparse`) or a library such as `implicit`.

## Docker

```bash
docker build -t recsys .
docker run --rm -v "$PWD/data:/app/data" -v "$PWD/artifacts:/app/artifacts" recsys recommend --user 7 -n 10
```

## License

MIT. Add a `LICENSE` file before publishing.
