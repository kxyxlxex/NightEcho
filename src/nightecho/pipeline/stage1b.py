"""Stage 1b: the rbd-trap fix under repeated stratified 4-fold cross-validation.

Pre-registered in ``docs/analysis_plan_stage1b.md``. For each repeat and outer
fold (6 held-out subjects):

1. two gradient-boosted stagers: ``qc`` (stage 1 features plus the
   quiet-context breathing features, primary) and ``base`` (stage 1 features).
   Each gets inner-fold out-of-fold logits for the training subjects, a
   temperature fitted on those, and a refit on all training subjects that
   scores the held-out subjects once,
2. nightly rbd indices under three fixed gates (context + tau 0.5, the
   primary; context + night share; own epoch + tau 0.5) and the staging-free
   whole-night index; nothing is chosen from the data,
3. subject scores: median over valid nights, or over all nights when none is
   valid. the primary score is used as is, with no fitted classifier,
4. one logistic regression on the primary index and two whole-night features,
   fitted on training subjects only (platt scaling and the >= 90% sensitivity
   threshold from inner folds),
5. staging counts on the held-out nights, with and without the context step,
6. leakage checks before and after fitting; any failure stops the run.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..features.context import QC_COLUMNS, quiet_context_features
from ..rbd.classifier import RbdClassifier
from ..rbd.gates import GateConfig, gate_probs, moving_epochs
from ..rbd.index import night_features
from ..staging.calibration import apply_temperature, fit_temperature
from ..staging.gbt import GbtStager
from ..validation.leakage import FitAudit, check_disjoint, check_versions
from ..validation.splits import splits_hash
from .store import SimStore

PRIMARY = "index_qc_context_tau"
SCORES = {
    "index_qc_context_tau": ("qc", "context_tau"),
    "index_qc_context_share": ("qc", "context_share"),
    "index_qc_own_tau": ("qc", "own_tau"),
    "index_base_context_tau": ("base", "context_tau"),
    "index_base_own_tau": ("base", "own_tau"),
}
WHOLE_NIGHT_SCORE = "wn_index"
LR_FEATURES = [PRIMARY, "wn_index", "wn_periodic_frac"]


@dataclass
class Stage1bConfig:
    context_epochs: int = 10
    min_quiet: int = 3
    rem_share: float = 0.20
    tau: float = 0.5
    qc_half_width: int = 10
    seed: int = 0
    gbt_jobs: int = 1

    def gate(self, name: str) -> GateConfig:
        if name == "context_share":
            return GateConfig(context_epochs=self.context_epochs, min_quiet=self.min_quiet, rem_share=self.rem_share)
        if name == "context_tau":
            return GateConfig(context_epochs=self.context_epochs, min_quiet=self.min_quiet, tau=self.tau)
        if name == "own_tau":
            return GateConfig(tau=self.tau)
        raise ValueError(name)


class _Features:
    """stage 1 feature frames, with the quiet-context columns added once per night."""

    def __init__(self, store: SimStore, half_width: int):
        self.store, self.hw, self.cache = store, half_width, {}

    def get(self, key) -> pd.DataFrame:
        if key not in self.cache:
            df = self.store.features(*key)
            self.cache[key] = pd.concat([df, quiet_context_features(df, self.hw)], axis=1)
        return self.cache[key]

    def frame(self, keys) -> pd.DataFrame:
        return pd.concat([self.get(k) for k in keys], ignore_index=True)


def _usable(sim) -> np.ndarray | None:
    return None if sim.missing is None else ~np.asarray(sim.missing, bool)


def _fit_stager(feats: _Features, keys, columns, cfg: Stage1bConfig) -> GbtStager:
    return GbtStager(columns, seed=cfg.seed, n_jobs=cfg.gbt_jobs).fit(feats.frame(keys))


def _stager_probs(store, feats, fold, train_keys, test_keys, columns, cfg, audit, name) -> tuple[dict, float]:
    oof = {}
    for i, inner in enumerate(fold["inner"]):
        check_disjoint(inner["train"], fold["test"])
        m = _fit_stager(feats, store.nights_of(inner["train"]), columns, cfg)
        audit.record(f"{name}_stager_inner{i}", inner["train"])
        for k in store.nights_of(inner["test"]):
            oof[k] = m.logits(feats.get(k))
    z = np.concatenate([oof[k] for k in train_keys])
    y = np.concatenate([feats.get(k)["target"].to_numpy() for k in train_keys])
    temp = fit_temperature(z, y)
    audit.record(f"{name}_temperature", fold["train"])
    model = _fit_stager(feats, train_keys, columns, cfg)
    audit.record(f"{name}_stager_refit", fold["train"])
    probs = {k: apply_temperature(oof[k], temp) for k in train_keys}
    for k in test_keys:
        probs[k] = apply_temperature(model.logits(feats.get(k)), temp)
    return probs, temp


def _nights(store, keys, probs, gate: GateConfig) -> pd.DataFrame:
    rows = []
    for k in keys:
        sim = store.sim(*k)
        p = probs[k]
        f = night_features(sim.bursts, p[:, 2], p[:, 0], store.disturbances(*k), sim.lock_bin, sim.motion,
                           sim.vocal, gate, gates=True, usable=_usable(sim))
        rows.append({"subject_id": k[0], "version": k[1], **f})
    return pd.DataFrame(rows)


def subject_scores(nights: pd.DataFrame, col: str, valid_only: bool = True) -> dict[str, float]:
    """median over valid nights; all nights when a subject has no valid night."""
    out = {}
    for sid, d in nights.groupby("subject_id"):
        v = d[d["valid"]] if valid_only and d["valid"].any() else d
        x = v[col].to_numpy(dtype=float)
        out[sid] = float(np.median(x[np.isfinite(x)])) if np.isfinite(x).any() else float("nan")
    return out


def staging_counts(target: np.ndarray, probs: np.ndarray, moving: np.ndarray, usable: np.ndarray,
                   cfg: Stage1bConfig) -> dict:
    """confusion counts, and how many scored rem epochs the rem gate accepts (tau, detected sleep)
    with the epoch's own probabilities and with the context gate, overall and on movement epochs."""
    y = np.asarray(target).astype(int)
    ok = y >= 0
    conf = np.zeros((3, 3), int)
    np.add.at(conf, (y[ok], probs.argmax(axis=1)[ok]), 1)
    own = (probs[:, 2] >= cfg.tau) & (probs[:, 0] < 0.5)
    gr, gw = gate_probs(probs[:, 2], probs[:, 0], usable & ~moving, cfg.gate("context_tau"))
    ctx = (gr >= cfg.tau) & (gw < 0.5)
    rem = ok & (y == 2)
    rem_mv = rem & moving
    return {
        "confusion": conf.tolist(),
        "n_rem": int(rem.sum()), "rem_own": int(own[rem].sum()), "rem_ctx": int(ctx[rem].sum()),
        "n_rem_moving": int(rem_mv.sum()), "rem_moving_own": int(own[rem_mv].sum()),
        "rem_moving_ctx": int(ctx[rem_mv].sum()),
        "n_nonrem_moving": int((ok & (y != 2) & moving).sum()),
        "nonrem_moving_ctx": int(ctx[ok & (y != 2) & moving].sum()),
        "nonrem_moving_own": int(own[ok & (y != 2) & moving].sum()),
    }


def run_fold(store: SimStore, splits: dict, repeat: int, fold_i: int, subjects: pd.DataFrame,
             cfg: Stage1bConfig, out_dir: Path) -> dict:
    t0 = time.time()
    SimStore.clear_cache()
    fold = splits["repeats"][repeat]["outer"][fold_i]
    test_s, train_s = fold["test"], fold["train"]
    audit = FitAudit()
    check_disjoint(train_s, test_s)
    train_keys, test_keys = store.nights_of(train_s), store.nights_of(test_s)
    check_versions(train_keys, test_keys)
    if not test_keys:
        raise RuntimeError(f"no simulated nights for held-out subjects {test_s}")
    feats = _Features(store, cfg.qc_half_width)
    base_cols = store.columns()
    columns = {"qc": base_cols + list(QC_COLUMNS), "base": base_cols}
    probs, temps = {}, {}
    for name, cols in columns.items():
        probs[name], temps[name] = _stager_probs(store, feats, fold, train_keys, test_keys, cols, cfg, audit, name)
    all_keys = train_keys + test_keys
    tables = {}
    for stager, gate in set(SCORES.values()):
        tables[(stager, gate)] = _nights(store, all_keys, probs[stager], cfg.gate(gate))
    info = subjects.set_index("subject_id")
    rows = {sid: {"subject_id": sid, "diagnosis": info.loc[sid, "diagnosis"],
                  "y": int(info.loc[sid, "diagnosis"] == "rbd"), "age": float(info.loc[sid, "age"])}
            for sid in train_s + test_s}
    for score, key in SCORES.items():
        for sid, v in subject_scores(tables[key], "rbd_index").items():
            rows[sid][score] = v
    primary_nights = tables[SCORES[PRIMARY]]
    for col in ("wn_index", "wn_periodic_frac", "wn_second_half_share"):
        for sid, v in subject_scores(primary_nights, col, valid_only=False).items():
            rows[sid][col] = v
    tab = pd.DataFrame(rows.values())
    tr, te = tab[tab["subject_id"].isin(train_s)], tab[tab["subject_id"].isin(test_s)]
    clf = RbdClassifier("lr", LR_FEATURES, seed=cfg.seed).fit(tr, tr["y"].to_numpy(), tr["subject_id"].tolist())
    audit.record("classifier_lr", clf.fit_subjects)
    risk, raw = clf.risk(te), clf.raw(te)
    audit.check(test_s)
    out_subjects = {}
    for i, (_, r) in enumerate(te.iterrows()):
        out_subjects[r["subject_id"]] = {
            "diagnosis": r["diagnosis"], "y": int(r["y"]), "age": r["age"],
            "scores": {c: r[c] for c in [*SCORES, "wn_index", "wn_periodic_frac", "wn_second_half_share"]},
            "lr": {"risk": float(risk[i]), "raw": float(raw[i]), "threshold": clf.threshold,
                   "refer": bool(risk[i] >= clf.threshold)},
        }
    staging = {name: {} for name in columns}
    for name in columns:
        for k in test_keys:
            sim = store.sim(*k)
            fe = feats.get(k)
            n = len(fe)
            usable = np.ones(n, bool) if sim.missing is None else ~np.asarray(sim.missing, bool)[:n]
            c = staging_counts(fe["target"].to_numpy(), probs[name][k], moving_epochs(sim.bursts, n), usable, cfg)
            staging[name][f"{k[0]}__v{k[1]}"] = c
    nights_test = primary_nights[primary_nights["subject_id"].isin(test_s)].to_dict("records")
    result = {
        "repeat": repeat, "fold": fold_i, "test": test_s, "subjects": out_subjects, "staging": staging,
        "temperature": temps, "lr_features": clf.used, "lr_coef": clf.importance(),
        "nights_primary": nights_test, "audit": audit.to_list(), "leakage_checks": "passed",
        "seconds": time.time() - t0,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"r{repeat:02d}_f{fold_i}.json").write_text(json.dumps(result, default=float, indent=1))
    return result


def run_stage1b(store: SimStore, splits: dict, subjects: pd.DataFrame, cfg: Stage1bConfig, out_dir: Path,
                repeats: list[int] | None = None, jobs: int = 1) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    repeats = repeats if repeats is not None else list(range(len(splits["repeats"])))
    tasks = [(r, f) for r in repeats for f in range(len(splits["repeats"][r]["outer"]))]
    todo = [t for t in tasks if not (out_dir / f"r{t[0]:02d}_f{t[1]}.json").exists()]
    (out_dir / "config.json").write_text(json.dumps({**asdict(cfg), "splits_sha256": splits_hash(splits)}, indent=1))
    if jobs > 1 and todo:
        from joblib import Parallel, delayed
        Parallel(n_jobs=jobs)(delayed(run_fold)(store, splits, r, f, subjects, cfg, out_dir) for r, f in todo)
    else:
        for r, f in todo:
            run_fold(store, splits, r, f, subjects, cfg, out_dir)
    return [out_dir / f"r{r:02d}_f{f}.json" for r, f in tasks]


def load_results(out_dir: Path) -> tuple[pd.DataFrame, list[dict]]:
    """one row per (repeat, held-out subject) with every score."""
    res = [json.loads(p.read_text()) for p in sorted(Path(out_dir).glob("r*_f*.json"))]
    rows = []
    for r in res:
        for sid, s in r["subjects"].items():
            rows.append({"repeat": r["repeat"], "fold": r["fold"], "subject_id": sid, "diagnosis": s["diagnosis"],
                         "y": s["y"], "age": s["age"], **s["scores"], "lr_risk": s["lr"]["risk"],
                         "lr_refer": s["lr"]["refer"]})
    return pd.DataFrame(rows), res
