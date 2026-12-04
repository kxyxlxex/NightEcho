"""Temperature scaling (step 4.7) and platt scaling (step 5.8)."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """single temperature minimising the negative log likelihood of out-of-fold logits."""
    ok = y >= 0
    z, t = np.asarray(logits)[ok], np.asarray(y)[ok].astype(int)
    if len(t) == 0:
        return 1.0

    def nll(log_t):
        lp = log_softmax(z / np.exp(log_t), axis=1)
        return -lp[np.arange(len(t)), t].mean()

    res = minimize_scalar(nll, bounds=(np.log(0.05), np.log(20.0)), method="bounded")
    return float(np.exp(res.x))


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    return softmax(np.asarray(logits) / temperature, axis=1)


class Platt:
    """sigmoid(a * score + b) fitted by maximum likelihood with platt's smoothed targets."""

    def __init__(self):
        self.a = 1.0
        self.b = 0.0

    def fit(self, score: np.ndarray, y: np.ndarray) -> "Platt":
        from scipy.optimize import minimize
        s = np.asarray(score, dtype=float)
        y = np.asarray(y, dtype=float)
        npos, nneg = y.sum(), len(y) - y.sum()
        tgt = np.where(y > 0, (npos + 1) / (npos + 2), 1 / (nneg + 2))

        def loss(p):
            z = p[0] * s + p[1]
            return np.sum(np.logaddexp(0, z) - tgt * z)

        sd = s.std() or 1.0
        res = minimize(loss, x0=[1.0 / sd, -s.mean() / sd], method="BFGS")
        self.a, self.b = float(res.x[0]), float(res.x[1])
        return self

    def __call__(self, score: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-(self.a * np.asarray(score, dtype=float) + self.b)))

    def to_dict(self) -> dict:
        return {"a": self.a, "b": self.b}
