"""Stage 1 simulation benchmark: nested leave-one-subject-out (phases 4, 5 and 7).

For each outer fold (one held-out subject):

1. sleep stager: inner folds give out-of-fold logits for every training
   night (and pick the nn grid setting); temperature is fitted on those
   out-of-fold logits; the stager is refit on all training subjects and
   scores the held-out subject once,
2. rem gate threshold tau is chosen on training subjects only,
3. nightly rbd index and night features for every night, with and without gates,
4. subject-level classifiers (logistic regression and xgboost; gated,
   ungated and motion-only), each with platt scaling and a >= 90%
   sensitivity threshold fitted on inner folds,
5. leakage checks before and after fitting; any failure stops the run.

Results are written per fold so long runs can be split across machines and
resumed.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import cohen_kappa_score

from ..rbd.classifier import RbdClassifier
from ..rbd.gates import GateConfig
from ..rbd.index import FULL_FEATURES, MOTION_ONLY, night_features, subject_features
from ..staging.calibration import apply_temperature, fit_temperature
from ..staging.gbt import GbtStager
from ..staging.nn import NnConfig, NnStager, param_grid
from ..validation.leakage import FitAudit, check_disjoint, check_versions
from ..validation.splits import splits_hash
from ..validation.stats import auc
from .resume import write_config
from .store import SimStore

VARIANTS = {
    "xgb_gated": ("xgb", "gated", FULL_FEATURES),
    "lr_gated": ("lr", "gated", FULL_FEATURES),
    "xgb_ungated": ("xgb", "ungated", FULL_FEATURES),
    "lr_ungated": ("lr", "ungated", FULL_FEATURES),
    "xgb_motion": ("xgb", "gated", MOTION_ONLY + ["age"]),
    "lr_motion": ("lr", "gated", MOTION_ONLY + ["age"]),
}
NN_EXTRA = ("br_cv", "ctx_min_since_remlike")


@dataclass
class Stage1Config:
    stager: str = "gbt"
    nn_epochs: int = 15
    nn_grid: list = field(default_factory=param_grid)
    nn_extra: bool = False
    pretrained: str | None = None
    taus: tuple = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
    seed: int = 0
    gbt_jobs: int = 1


def _extra(df: pd.DataFrame) -> np.ndarray:
    e = df[list(NN_EXTRA)].to_numpy(dtype=np.float32).copy()
    e[:, 1] /= 60.0
    return np.nan_to_num(e)


class _Stager:
    """wraps the gbt and nn stagers behind one fit / logits interface."""

    def __init__(self, store: SimStore, cfg: Stage1Config, columns: list[str]):
        self.store, self.cfg, self.columns = store, cfg, columns
        self.pre = None
        if cfg.stager == "nn" and cfg.pretrained:
            import torch
            self.pre = torch.load(cfg.pretrained, map_location="cpu")

    def fit(self, keys, setting: dict | None = None):
        if self.cfg.stager == "gbt":
            return GbtStager(self.columns, seed=self.cfg.seed, n_jobs=self.cfg.gbt_jobs).fit(self.store.feature_frame(keys))
        nc = NnConfig(epochs=self.cfg.nn_epochs, seed=self.cfg.seed,
                      extra_cols=NN_EXTRA if self.cfg.nn_extra else (), **(setting or {}))
        nights = []
        for k in keys:
            sig, y = self.store.signals(*k)
            ex = _extra(self.store.features(*k)) if self.cfg.nn_extra else None
            nights.append((sig, y, ex))
        return NnStager(nc).fit(nights, pretrained_state=self.pre)

    def logits(self, model, key) -> np.ndarray:
        if self.cfg.stager == "gbt":
            return model.logits(self.store.features(*key))
        sig, _ = self.store.signals(*key)
        ex = _extra(self.store.features(*key)) if self.cfg.nn_extra else None
        return model.logits(sig, ex)


def _kappa(keys, logits: dict, store: SimStore) -> float:
    yt, yp = [], []
    for k in keys:
        y = store.features(*k)["target"].to_numpy()
        ok = y >= 0
        yt.append(y[ok])
        yp.append(np.argmax(logits[k], axis=1)[ok])
    return float(cohen_kappa_score(np.concatenate(yt), np.concatenate(yp)))


def _nights_table(store: SimStore, keys, probs: dict, tau: float, gates: bool) -> pd.DataFrame:
    rows = []
    for k in keys:
        sim = store.sim(*k)
        p = probs[k]
        usable = None if sim.missing is None else ~np.asarray(sim.missing, bool)
        f = night_features(sim.bursts, p[:, 2], p[:, 0], store.disturbances(*k), sim.lock_bin, sim.motion,
                           sim.vocal, GateConfig(tau=tau), gates=gates, usable=usable)
        rows.append({"subject_id": k[0], "version": k[1], **f})
    return pd.DataFrame(rows)


def _subjects_table(nights: pd.DataFrame, subjects: pd.DataFrame) -> pd.DataFrame:
    rows = []
    info = subjects.set_index("subject_id")
    for sid, d in nights.groupby("subject_id"):
        r = info.loc[sid]
        intake = {"age": r.get("age", np.nan), "antidepressant": r.get("antidepressant", np.nan),
                  "rbd1q": r.get("rbd1q", np.nan)}
        rows.append({"subject_id": sid, "diagnosis": r["diagnosis"], "y": int(r["diagnosis"] == "rbd"),
                     **subject_features(d, intake)})
    return pd.DataFrame(rows)


def _choose_tau(store, keys, probs, subjects, taus, audit) -> tuple[float, dict]:
    scores = {}
    for tau in taus:
        st = _subjects_table(_nights_table(store, keys, probs, tau, True), subjects)
        scores[tau] = auc(st["y"], st["rbd_index_median"].fillna(0.0))
    best = max(taus, key=lambda t: (np.nan_to_num(scores[t], nan=-1), -abs(t - 0.5)))
    audit.record("rem_gate_tau", {k[0] for k in keys})
    return float(best), {str(t): float(v) for t, v in scores.items()}


def run_fold(store: SimStore, splits: dict, fold: int, subjects: pd.DataFrame, cfg: Stage1Config,
             out_dir: Path) -> dict:
    t0 = time.time()
    f = splits["outer"][fold]
    test_s, train_s = f["test"], f["train"]
    audit = FitAudit()
    check_disjoint(train_s, test_s)
    train_keys = store.nights_of(train_s)
    test_keys = store.nights_of(test_s)
    check_versions(train_keys, test_keys)
    if not test_keys:
        raise RuntimeError(f"no simulated nights for held-out subject {test_s}")
    columns = store.columns()
    stager = _Stager(store, cfg, columns)
    grid = cfg.nn_grid if cfg.stager == "nn" else [None]
    # step 4.5: inner folds give out-of-fold logits and pick the grid setting
    oof_by_setting = []
    for setting in grid:
        oof = {}
        for i, inner in enumerate(f["inner"]):
            tr = store.nights_of(inner["train"])
            te = store.nights_of(inner["test"])
            check_disjoint(inner["train"], test_s)
            model = stager.fit(tr, setting)
            audit.record(f"stager_inner{i}", inner["train"])
            for k in te:
                oof[k] = stager.logits(model, k)
        oof_by_setting.append((setting, oof, _kappa(train_keys, oof, store)))
    setting, oof, inner_kappa = max(oof_by_setting, key=lambda t: t[2])
    # step 4.7: temperature on out-of-fold logits only
    z = np.concatenate([oof[k] for k in train_keys])
    y = np.concatenate([store.features(*k)["target"].to_numpy() for k in train_keys])
    temp = fit_temperature(z, y)
    audit.record("temperature", train_s)
    model = stager.fit(train_keys, setting)
    audit.record("stager_refit", train_s)
    probs = {k: apply_temperature(oof[k], temp) for k in train_keys}
    test_logits = {k: stager.logits(model, k) for k in test_keys}
    for k in test_keys:
        probs[k] = apply_temperature(test_logits[k], temp)
    # step 5.2: tau on training subjects only
    tau, tau_scores = _choose_tau(store, train_keys, probs, subjects, cfg.taus, audit)
    tables = {}
    for gating in ("gated", "ungated"):
        nt = _nights_table(store, train_keys + test_keys, probs, tau, gating == "gated")
        tables[gating] = _subjects_table(nt, subjects)
        if gating == "gated":
            nights_test = nt[nt["subject_id"].isin(test_s)].to_dict("records")
    results = {}
    shap_row = {}
    for name, (kind, gating, feats) in VARIANTS.items():
        tab = tables[gating]
        tr = tab[tab["subject_id"].isin(train_s)]
        te = tab[tab["subject_id"].isin(test_s)]
        clf = RbdClassifier(kind, feats, seed=cfg.seed).fit(tr, tr["y"].to_numpy(), tr["subject_id"].tolist())
        audit.record(f"classifier_{name}", clf.fit_subjects)
        risk = float(clf.risk(te)[0])
        results[name] = {"risk": risk, "raw": float(clf.raw(te)[0]), "threshold": clf.threshold,
                         "refer": bool(risk >= clf.threshold), "features": clf.used}
        if name == "xgb_gated":
            from ..validation.explain import tree_shap
            shap_row = tree_shap(clf.model, te, clf.used).iloc[0].to_dict()
            spec = clf.to_json()
            test_features = {c: (None if pd.isna(v) else float(v)) for c, v in te[clf.used].iloc[0].items()}
    audit.check(test_s)
    sid = test_s[0]
    row = subjects.set_index("subject_id").loc[sid]
    epochs = []
    for k in test_keys:
        fe = store.features(*k)
        p = probs[k]
        epochs.append(pd.DataFrame({"subject_id": k[0], "version": k[1], "epoch": fe["epoch"], "target": fe["target"],
                                    "diagnosis": fe["diagnosis"], "p_wake": p[:, 0], "p_nrem": p[:, 1], "p_rem": p[:, 2]}))
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(epochs).to_parquet(out_dir / f"fold{fold:03d}_epochs.parquet", index=False)
    result = {
        "fold": fold, "subject_id": sid, "diagnosis": row["diagnosis"], "y": int(row["diagnosis"] == "rbd"),
        "stager": cfg.stager, "setting": setting, "inner_kappa": inner_kappa, "temperature": temp,
        "tau": tau, "tau_scores": tau_scores, "variants": results, "shap": shap_row,
        "nights": nights_test, "audit": audit.to_list(), "leakage_checks": "passed",
        "seconds": time.time() - t0, "xgb_gated_model": spec, "subject_features": test_features,
    }
    (out_dir / f"fold{fold:03d}.json").write_text(json.dumps(result, default=float, indent=1))
    return result


def run_stage1(store: SimStore, splits: dict, subjects: pd.DataFrame, cfg: Stage1Config, out_dir: Path,
               folds: list[int] | None = None, jobs: int = 1) -> list[dict]:
    out_dir = Path(out_dir)
    folds = folds if folds is not None else list(range(len(splits["outer"])))
    write_config(out_dir, {**asdict(cfg), "splits_sha256": splits_hash(splits)}, "fold*.json")
    todo = [i for i in folds if not (out_dir / f"fold{i:03d}.json").exists()]
    if jobs > 1 and todo:
        from joblib import Parallel, delayed
        Parallel(n_jobs=jobs)(delayed(run_fold)(store, splits, i, subjects, cfg, out_dir) for i in todo)
    else:
        for i in todo:
            run_fold(store, splits, i, subjects, cfg, out_dir)
    return [json.loads((out_dir / f"fold{i:03d}.json").read_text()) for i in folds]


def load_results(out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    out_dir = Path(out_dir)
    res = [json.loads(p.read_text()) for p in sorted(out_dir.glob("fold*.json"))]
    rows = []
    for r in res:
        base = {"subject_id": r["subject_id"], "diagnosis": r["diagnosis"], "y": r["y"], "tau": r["tau"]}
        for name, v in r["variants"].items():
            base[f"{name}_risk"] = v["risk"]
            base[f"{name}_refer"] = v["refer"]
        rows.append(base)
    epochs = pd.concat([pd.read_parquet(p) for p in sorted(out_dir.glob("fold*_epochs.parquet"))], ignore_index=True)
    return pd.DataFrame(rows), epochs, res


def softmax_probs(logits):
    return softmax(logits, axis=1)
