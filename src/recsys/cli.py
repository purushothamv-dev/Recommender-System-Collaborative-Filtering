"""Command-line interface: recsys {generate-data,train,recommend}."""

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

from .config import Config
from .data import generate_synthetic_ratings, load_ratings
from .train import recommend, train_and_save 


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="recsys", description="Collaborative-filtering recommender.")
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate-data", help="Create a synthetic ratings CSV.")
    gen.add_argument("--users", type=int, default=300)
    gen.add_argument("--items", type=int, default=150)
    gen.add_argument("--density", type=float, default=0.15)
    gen.add_argument("--seed", type=int, default=42)
    gen.add_argument("--out", type=Path, default=Path("data/ratings.csv"))

    train = sub.add_parser("train", help="Compare recommenders and save the best.")
    train.add_argument("--data", type=Path, required=True)
    train.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    train.add_argument("--top-k", type=int, default=10)

    rec = sub.add_parser("recommend", help="Recommend unseen items for a user.")
    rec.add_argument("--model", type=Path, default=Path("artifacts/model.joblib"))
    rec.add_argument("--user", type=int, required=True)
    rec.add_argument("-n", type=int, default=10)

    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "generate-data":
        df = generate_synthetic_ratings(n_users=args.users, n_items=args.items,
                                        density=args.density, seed=args.seed)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.out, index=False)
        print(f"Wrote {len(df)} ratings to {args.out}")

    elif args.command == "train":
        cfg = replace(Config(), artifacts_dir=args.artifacts, top_k=args.top_k)
        summary = train_and_save(load_ratings(args.data), cfg)
        print(json.dumps(summary, indent=2))

    elif args.command == "recommend":
        for row in recommend(args.model, args.user, args.n):
            print(f"{row['item']}  predicted rating {row['predicted_rating']}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
