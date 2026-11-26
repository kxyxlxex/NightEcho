"""Model explanation with treeshap (step 7.7).

Uses xgboost's built-in exact treeshap (``pred_contribs``), which gives the
same values as ``shap.TreeExplainer`` without version coupling to the shap
package. The clinical sense check asks whether rem-window events matter more
than nrem events, as they should if the model has learned rbd and not plm.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def tree_shap(model, x_df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    from xgboost import DMatrix
    booster = model.get_booster()
    contrib = booster.predict(DMatrix(x_df[columns].to_numpy(dtype=float)), pred_contribs=True)
    return pd.DataFrame(contrib[:, :-1], columns=columns, index=x_df.index)


def mean_abs(shap_df: pd.DataFrame) -> pd.Series:
    return shap_df.abs().mean().sort_values(ascending=False)


def clinical_sense(ranking: pd.Series) -> dict:
    """rem-gated index should outrank nrem movement features."""
    r = list(ranking.index)
    rem = min((r.index(c) for c in ("rbd_index_median", "rbd_index_spread") if c in r), default=None)
    nrem = min((r.index(c) for c in ("nrem_rate", "nrem_periodicity") if c in r), default=None)
    ok = rem is not None and (nrem is None or rem < nrem)
    return {"top_features": r[:5], "rem_index_rank": rem, "nrem_rank": nrem, "rem_outranks_nrem": bool(ok)}
