"""Baseline sleep stager (step 4.1): gradient-boosted trees on epoch features.

Predicts wake, nrem or rem with class-balanced sample weights so rem, the
minority stage, is not ignored.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_PARAMS = dict(n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.8,
                      colsample_bytree=0.8, min_child_weight=5, reg_lambda=1.0, tree_method="hist")


def class_weights(y: np.ndarray, n_classes: int = 3) -> np.ndarray:
    y = np.asarray(y)
    counts = np.bincount(y[y >= 0], minlength=n_classes).astype(float)
    counts[counts == 0] = 1.0
    w = len(y[y >= 0]) / (n_classes * counts)
    return w


class GbtStager:
    def __init__(self, columns: list[str], seed: int = 0, n_jobs: int | None = None, **params):
        self.columns = list(columns)
        self.params = {**DEFAULT_PARAMS, **params}
        self.seed = seed
        self.n_jobs = n_jobs
        self.model = None

    def fit(self, df: pd.DataFrame) -> "GbtStager":
        from xgboost import XGBClassifier
        d = df[df["target"] >= 0]
        y = d["target"].to_numpy()
        w = class_weights(y)[y]
        self.model = XGBClassifier(objective="multi:softprob", num_class=3, random_state=self.seed,
                                   n_jobs=self.n_jobs, **self.params)
        self.model.fit(d[self.columns].to_numpy(np.float32), y, sample_weight=w)
        return self

    def logits(self, df: pd.DataFrame) -> np.ndarray:
        return self.model.predict(df[self.columns].to_numpy(np.float32), output_margin=True)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(df[self.columns].to_numpy(np.float32))
