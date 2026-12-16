"""Shared helpers: paths, configuration, seeding, logging and file I/O."""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

# Repository root, resolved relative to this file (no machine-specific paths).
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "outputs"
MODELS_DIR = OUTPUT_DIR / "models"
METRICS_DIR = OUTPUT_DIR / "metrics"
PLOTS_DIR = OUTPUT_DIR / "plots"
LOGS_DIR = OUTPUT_DIR / "logs"
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "config.yaml"


def ensure_output_dirs() -> None:
    for directory in (MODELS_DIR, METRICS_DIR, PLOTS_DIR, LOGS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    config_path = Path(path) if path else DEFAULT_CONFIG
    with open(config_path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def set_global_seeds(seed: int) -> None:
    """Seed Python and NumPy global generators (agents also use their own Generator)."""
    random.seed(seed)
    np.random.seed(seed)


def get_logger(name: str, log_file: str | None = None) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    logger.propagate = False  # avoid duplicate lines via parent loggers in worker processes
    formatter = logging.Formatter("%(asctime)s | %(name)s | %(levelname)s | %(message)s")
    stream = logging.StreamHandler()
    stream.setFormatter(formatter)
    logger.addHandler(stream)
    if log_file:
        ensure_output_dirs()
        file_handler = logging.FileHandler(LOGS_DIR / log_file, mode="a", encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    return logger


def _to_serialisable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _to_serialisable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_serialisable(v) for v in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None  # strict JSON: NaN/inf are written as null
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def save_json(data: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(_to_serialisable(data), handle, indent=2, allow_nan=False)


def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def moving_average(values: np.ndarray, window: int) -> np.ndarray:
    """Trailing moving average; the first entries use the available history."""
    values = np.asarray(values, dtype=float)
    cumsum = np.cumsum(np.insert(values, 0, 0.0))
    out = np.empty_like(values)
    for i in range(len(values)):
        start = max(0, i + 1 - window)
        out[i] = (cumsum[i + 1] - cumsum[start]) / (i + 1 - start)
    return out


def summarise_episodes(episodes: list[dict[str, Any]]) -> dict[str, float]:
    """Aggregate per-episode records into the project's core metrics."""
    rewards = np.array([e["reward"] for e in episodes], dtype=float)
    lengths = np.array([e["length"] for e in episodes], dtype=float)
    successes = np.array([e["success"] for e in episodes], dtype=float)
    solved_lengths = lengths[successes == 1]
    summary = {
        "n_episodes": int(len(episodes)),
        "success_rate": float(successes.mean()),
        "mean_reward": float(rewards.mean()),
        "std_reward": float(rewards.std()),
        "mean_length": float(lengths.mean()),
        "mean_length_successful": float(solved_lengths.mean()) if len(solved_lengths) else float("nan"),
        "min_length": float(lengths.min()),
        "max_length": float(lengths.max()),
    }
    if all("final_velocity" in e for e in episodes) and len(solved_lengths):
        # Speed at the moment the goal is reached - not part of the reward (see ethics section)
        arrival = np.array([e["final_velocity"] for e in episodes if e["success"] == 1])
        summary["mean_arrival_velocity"] = float(arrival.mean())
        summary["max_arrival_velocity"] = float(arrival.max())
    return summary
