"""Configuration for training and recommendation."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    test_size: float = 0.2
    top_k: int = 10
    relevant_rating: int = 4      # ratings at or above this count as "liked" in ranking metrics
    als_factors: int = 8
    als_reg: float = 3.0          # 0.1 overfits badly on sparse data; 3.0 gave the best held-out RMSE in tuning
    als_iters: int = 15
    random_state: int = 42
    artifacts_dir: Path = Path("artifacts")
