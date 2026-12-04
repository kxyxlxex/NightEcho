"""Subject-level rbd classifiers (steps 5.8-5.9).

Two models, both class weighted: l2 logistic regression (baseline) and
xgboost (main). Platt scaling and the >= 90% sensitivity threshold are fitted
on out-of-fold scores from inner folds of the training subjects only, then
the model is refit on all training subjects.

``to_json`` writes everything the phone needs; ``JsonModel`` evaluates that
json in python so the kotlin evaluator can be checked against it.
"""

from __future__ import annotations

import json
import math

import numpy as np
from sklearn.model_selection import StratifiedKFold

from ..staging.calibration import Platt

TARGET_SENSITIVITY = 0.90


def sensitivity_threshold(scores: np.ndarray, y: np.ndarray, target: float = TARGET_SENSITIVITY) -> float:
    """highest threshold that keeps at least the target share of positives at or above it."""
    pos = np.sort(np.asarray(scores)[np.asarray(y) == 1])
    if len(pos) == 0:
        return 0.5
    k = int(math.ceil(target * len(pos)))
    return float(pos[len(pos) - k])


class RbdClassifier:
    def __init__(self, kind: str = "xgb", features: list[str] | None = None, seed: int = 0,
                 inner_folds: int = 4):
        if kind not in ("lr", "xgb"):
            raise ValueError("kind must be lr or xgb")
        self.kind = kind
        self.features = list(features or [])
        self.seed = seed
        self.inner_folds = inner_folds
        self.platt = Platt()
        self.threshold = 0.5
        self.used: list[str] = []
        self.fit_subjects: list[str] = []
        self.oof_scores: np.ndarray | None = None

    # ---------------------------------------------------------------- base models
    def _make(self, y: np.ndarray):
        if self.kind == "lr":
            from sklearn.impute import SimpleImputer
            from sklearn.linear_model import LogisticRegression
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler
            return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                 LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000))
        from xgboost import XGBClassifier
        pos = max(1, int(y.sum()))
        neg = max(1, int(len(y) - y.sum()))
        return XGBClassifier(n_estimators=200, max_depth=2, learning_rate=0.05, subsample=0.8,
                             colsample_bytree=0.8, min_child_weight=1, reg_lambda=1.0,
                             scale_pos_weight=neg / pos, random_state=self.seed, n_jobs=1,
                             tree_method="exact", base_score=0.5)

    def _score(self, model, x: np.ndarray) -> np.ndarray:
        if self.kind == "lr":
            return model.decision_function(x)
        return model.predict(x, output_margin=True)

    # ---------------------------------------------------------------- fit / predict
    def fit(self, x_df, y: np.ndarray, subjects: list[str] | None = None) -> "RbdClassifier":
        y = np.asarray(y).astype(int)
        cols = [c for c in self.features if c in x_df.columns and np.isfinite(x_df[c].to_numpy(float)).any()]
        self.used = cols
        x = x_df[cols].to_numpy(dtype=float)
        self.fit_subjects = list(subjects) if subjects is not None else []
        folds = min(self.inner_folds, int(min(y.sum(), len(y) - y.sum())))
        oof = np.full(len(y), np.nan)
        if folds >= 2:
            skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=self.seed)
            for tr, te in skf.split(x, y):
                m = self._make(y[tr]).fit(x[tr], y[tr])
                oof[te] = self._score(m, x[te])
            self.platt.fit(oof, y)
            self.threshold = sensitivity_threshold(self.platt(oof), y)
        self.oof_scores = oof
        self.model = self._make(y).fit(x, y)
        return self

    def raw(self, x_df) -> np.ndarray:
        return self._score(self.model, x_df[self.used].to_numpy(dtype=float))

    def risk(self, x_df) -> np.ndarray:
        return self.platt(self.raw(x_df))

    def decide(self, x_df) -> np.ndarray:
        return self.risk(x_df) >= self.threshold

    def importance(self) -> dict:
        if self.kind == "lr":
            coef = self.model[-1].coef_[0]
            return dict(zip(self.used, coef.tolist()))
        return dict(zip(self.used, self.model.feature_importances_.tolist()))

    # ---------------------------------------------------------------- export
    def to_json(self) -> dict:
        out = {"kind": self.kind, "features": self.used, "platt": self.platt.to_dict(),
               "threshold": self.threshold, "target_sensitivity": TARGET_SENSITIVITY}
        if self.kind == "lr":
            imp, sc, lr = self.model[0], self.model[1], self.model[2]
            out.update(impute=imp.statistics_.tolist(), mean=sc.mean_.tolist(), scale=sc.scale_.tolist(),
                       coef=lr.coef_[0].tolist(), intercept=float(lr.intercept_[0]))
        else:
            booster = self.model.get_booster()
            cfg = json.loads(booster.save_config())
            base = float(cfg["learner"]["learner_model_param"]["base_score"].strip("[]"))
            out["base_margin"] = math.log(base / (1 - base))
            out["trees"] = [json.loads(t) for t in booster.get_dump(dump_format="json")]
        return out


class JsonModel:
    """reference evaluator for the exported json (the kotlin version mirrors this)."""

    def __init__(self, spec: dict):
        self.spec = spec

    @staticmethod
    def _leaf(node: dict, x: np.ndarray) -> float:
        while "leaf" not in node:
            f = int(node["split"][1:]) if isinstance(node["split"], str) and node["split"].startswith("f") else None
            v = x[f] if f is not None else np.nan
            if not np.isfinite(v):
                nxt = node["missing"]
            else:
                nxt = node["yes"] if v < node["split_condition"] else node["no"]
            node = next(c for c in node["children"] if c["nodeid"] == nxt)
        return float(node["leaf"])

    def raw(self, x: np.ndarray) -> float:
        s = self.spec
        x = np.asarray(x, dtype=float)
        if s["kind"] == "lr":
            v = np.where(np.isfinite(x), x, s["impute"])
            z = (v - np.array(s["mean"])) / np.array(s["scale"])
            return float(np.dot(z, s["coef"]) + s["intercept"])
        return s["base_margin"] + sum(self._leaf(t, x) for t in s["trees"])

    def risk(self, x: np.ndarray) -> float:
        p = self.spec["platt"]
        return 1.0 / (1.0 + math.exp(-(p["a"] * self.raw(x) + p["b"])))
