"""Statistics for validation (steps 7.4-7.6, 9.4 and 10.4)."""

from __future__ import annotations

import math

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score


def auc(y, s) -> float:
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def bootstrap_auc_ci(y, s, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> dict:
    """step 7.4: percentile ci from resampling subjects with replacement."""
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            vals.append(roc_auc_score(y[i], s[i]))
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)]) if vals else (np.nan, np.nan)
    return {"auc": auc(y, s), "ci_low": float(lo), "ci_high": float(hi), "n_boot_used": len(vals)}


def _midrank(x):
    order = np.argsort(x)
    z = x[order]
    n = len(x)
    t = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and z[j] == z[i]:
            j += 1
        t[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n)
    out[order] = t
    return out


def delong_test(y, s1, s2) -> dict:
    """step 7.6: paired delong test for two correlated aucs (sun and xu fast algorithm)."""
    y = np.asarray(y).astype(int)
    preds = np.vstack([np.asarray(s1, float), np.asarray(s2, float)])
    pos, neg = preds[:, y == 1], preds[:, y == 0]
    m, n = pos.shape[1], neg.shape[1]
    tx = np.array([_midrank(p) for p in pos])
    ty = np.array([_midrank(q) for q in neg])
    tz = np.array([_midrank(np.concatenate([p, q])) for p, q in zip(pos, neg)])
    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    s = np.cov(v01) / m + np.cov(v10) / n
    var = s[0, 0] + s[1, 1] - 2 * s[0, 1]
    diff = aucs[0] - aucs[1]
    z = diff / math.sqrt(var) if var > 0 else 0.0
    p = 2 * stats.norm.sf(abs(z))
    return {"auc1": float(aucs[0]), "auc2": float(aucs[1]), "diff": float(diff), "z": float(z), "p": float(p)}


def delong_ci(y, s, alpha: float = 0.05) -> dict:
    """auc with its delong standard error and normal ci (clipped to 0-1)."""
    y = np.asarray(y).astype(int)
    s = np.asarray(s, float)
    pos, neg = s[y == 1], s[y == 0]
    m, n = len(pos), len(neg)
    if m < 2 or n < 2:
        return {"auc": auc(y, s), "se": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    tx, ty, tz = _midrank(pos), _midrank(neg), _midrank(np.concatenate([pos, neg]))
    a = tz[:m].sum() / (m * n) - (m + 1.0) / (2.0 * n)
    v01 = (tz[:m] - tx) / n
    v10 = 1.0 - (tz[m:] - ty) / m
    se = math.sqrt(np.var(v01, ddof=1) / m + np.var(v10, ddof=1) / n)
    z = stats.norm.ppf(1 - alpha / 2)
    return {"auc": float(a), "se": float(se), "ci_low": float(max(0.0, a - z * se)), "ci_high": float(min(1.0, a + z * se))}


def permutation_auc_p(y, s, n_perm: int = 10000, seed: int = 0) -> dict:
    """one-sided p for auc > 0.5: share of label shuffles with an auc at least as high."""
    y, s = np.asarray(y).astype(int), np.asarray(s, float)
    obs = auc(y, s)
    rng = np.random.default_rng(seed)
    null = np.array([roc_auc_score(rng.permutation(y), s) for _ in range(n_perm)])
    return {"auc": obs, "p_one_sided": float((1 + (null >= obs - 1e-12).sum()) / (1 + n_perm)),
            "null_mean": float(null.mean()), "null_95": float(np.percentile(null, 95)), "n_perm": n_perm}


def wilcoxon_paired(a, b) -> dict:
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 2 or np.allclose(a[ok], b[ok]):
        return {"statistic": float("nan"), "p": 1.0, "n": int(ok.sum())}
    r = stats.wilcoxon(a[ok], b[ok])
    return {"statistic": float(r.statistic), "p": float(r.pvalue), "n": int(ok.sum()),
            "median_diff": float(np.median(a[ok] - b[ok]))}


def mcnemar_exact(x_only: int, y_only: int) -> dict:
    """two-sided exact mcnemar test on the discordant counts."""
    n = x_only + y_only
    p = 1.0 if n == 0 else min(1.0, 2.0 * stats.binom.cdf(min(x_only, y_only), n, 0.5))
    return {"b": int(x_only), "c": int(y_only), "p": float(p)}


def wilson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    z = stats.norm.ppf(1 - alpha / 2)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(max(0.0, c - h)), float(min(1.0, c + h))


def hanley_mcneil_se(a: float, n_pos: int, n_neg: int) -> float:
    q1 = a / (2 - a)
    q2 = 2 * a * a / (1 + a)
    v = (a * (1 - a) + (n_pos - 1) * (q1 - a * a) + (n_neg - 1) * (q2 - a * a)) / (n_pos * n_neg)
    return math.sqrt(v)


def hanley_mcneil_ci(a: float, n_pos: int, n_neg: int) -> dict:
    """step 10.4: with 30 rbd and 30 controls, auc 0.85 gives about +/- 0.10."""
    se = hanley_mcneil_se(a, n_pos, n_neg)
    return {"auc": a, "se": se, "half_width": 1.96 * se, "ci_low": a - 1.96 * se, "ci_high": a + 1.96 * se}


def bland_altman(a, b) -> dict:
    """step 9.4: bias and 95% limits of agreement of a minus b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    d = a[ok] - b[ok]
    bias = float(d.mean()) if len(d) else float("nan")
    sd = float(d.std(ddof=1)) if len(d) > 1 else float("nan")
    return {"n": int(len(d)), "bias": bias, "sd": sd, "loa_low": bias - 1.96 * sd, "loa_high": bias + 1.96 * sd,
            "mae": float(np.abs(d).mean()) if len(d) else float("nan")}
