"""Chronological validation and probabilistic calibration metrics (no random k-fold leakage)."""

from __future__ import annotations

from typing import Sequence, TypeVar

import numpy as np

T = TypeVar("T")


def chronological_split(items: Sequence[T], train_ratio: float = 0.8) -> tuple[list[T], list[T]]:
    """Split an already time-ordered sequence into past train and future test slices."""
    if not 0.1 <= train_ratio <= 0.95:
        raise ValueError("train_ratio must be in [0.1, 0.95]")
    cut = int(len(items) * train_ratio)
    return list(items[:cut]), list(items[cut:])


def ranked_probability_score(probs: np.ndarray, outcomes: np.ndarray) -> float:
    """
    Mean Ranked Probability Score for ordered 3-way football outcomes [Home, Draw, Away].
    probs: shape (N, 3) summing to 1.
    outcomes: shape (N,) with integer class 0=Home, 1=Draw, 2=Away.
    """
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(outcomes, dtype=np.int64)
    if p.ndim == 1:
        p = p[None, :]
        y = y[None]
    cum_p = np.cumsum(p, axis=1)
    # Cumulative indicators: H->[1,1,1], D->[0,1,1], A->[0,0,1]
    cum_y = (np.arange(p.shape[1])[None, :] >= y[:, None]).astype(np.float64)
    # Divide by (K - 1) = 2 per Constantinou & Fenton (2012)
    return float(np.mean(np.sum((cum_p - cum_y) ** 2, axis=1) / (p.shape[1] - 1)))


def brier_score(probs: np.ndarray, targets: np.ndarray) -> float:
    """Binary Brier score (lower is better)."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    return float(np.mean((p - y) ** 2))


def log_loss_multiclass(probs: np.ndarray, outcomes: np.ndarray, eps: float = 1e-12) -> float:
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)
    y = np.asarray(outcomes, dtype=np.int64)
    return float(-np.mean(np.log(p[np.arange(len(y)), y])))


def expected_calibration_error(probs: np.ndarray, targets: np.ndarray, n_bins: int = 10) -> float:
    """
    Expected Calibration Error (ECE).
    Supports binary (1D probs, 0/1 targets) or multiclass max-confidence (2D probs, class targets).
    """
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(targets)
    if p.ndim == 2:
        conf = np.max(p, axis=1)
        correct = (np.argmax(p, axis=1) == y).astype(np.float64)
    else:
        conf = p
        correct = y.astype(np.float64)

    n = len(conf)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (conf >= lo) & (conf < hi if i < n_bins - 1 else conf <= hi)
        if np.any(mask):
            w = np.sum(mask) / n
            ece += w * abs(float(np.mean(correct[mask])) - float(np.mean(conf[mask])))
    return float(ece)


def predictive_log_likelihood_scores(score_probs: list[float], eps: float = 1e-12) -> float:
    """Out-of-sample mean log-likelihood assigned to actual final scores."""
    arr = np.clip(np.asarray(score_probs, dtype=np.float64), eps, 1.0)
    return float(np.mean(np.log(arr)))
