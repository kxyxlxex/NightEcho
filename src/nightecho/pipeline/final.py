"""Deployable models for the phone (step 8.7), trained after Stage 1.

Stage 1 estimates how well the method works on unseen people. The phone needs
one model trained on everyone: the CNN-BiLSTM stager (exported to tensorflow
lite), its temperature, the REM-gate tau, and the RBD classifier with its
Platt scaling and >= 90% sensitivity threshold. Temperature, tau and the RBD
training features come from 4-fold out-of-fold stager predictions, exactly as
inside each Stage 1 outer fold.
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from ..deploy.export import export_rbd_model, export_stager_tflite, stager_metadata
from ..rbd.classifier import RbdClassifier
from ..rbd.index import FULL_FEATURES
from ..staging.calibration import apply_temperature, fit_temperature
from ..staging.nn import NnConfig, NnStager, cut_window, window_starts
from .stage1 import _choose_tau, _nights_table, _subjects_table
from ..validation.leakage import FitAudit
from .store import SimStore


def chosen_setting(results_dir: Path | None) -> dict:
    if results_dir is None or not Path(results_dir).exists():
        return {"lr": 1e-3, "freeze": 0}
    picks = [json.dumps(json.loads(p.read_text()).get("setting"), sort_keys=True)
             for p in Path(results_dir).glob("fold*.json")]
    picks = [p for p in picks if p != "null"]
    return json.loads(Counter(picks).most_common(1)[0][0]) if picks else {"lr": 1e-3, "freeze": 0}


def train_final(store: SimStore, subjects: pd.DataFrame, assets: Path, setting: dict, epochs: int = 15,
                pretrained: dict | None = None, seed: int = 0, folds: int = 4, validated: bool = False) -> dict:
    keys = store.keys()
    subs = sorted({k[0] for k in keys})
    y_sub = np.array([int(subjects.set_index("subject_id").loc[s, "diagnosis"] == "rbd") for s in subs])
    k = max(2, min(folds, int(min(y_sub.sum(), len(y_sub) - y_sub.sum()))))
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)

    def nights(ks):
        return [(*store.signals(*kk), None) for kk in ks]

    oof = {}
    for tr, te in skf.split(np.zeros(len(subs)), y_sub):
        tr_keys = store.nights_of([subs[i] for i in tr])
        te_keys = store.nights_of([subs[i] for i in te])
        m = NnStager(NnConfig(epochs=epochs, seed=seed, **setting)).fit(nights(tr_keys), pretrained_state=pretrained)
        for kk in te_keys:
            oof[kk] = m.logits(store.signals(*kk)[0])
    z = np.concatenate([oof[kk] for kk in keys])
    y = np.concatenate([store.features(*kk)["target"].to_numpy() for kk in keys])
    temp = fit_temperature(z, y)
    probs = {kk: apply_temperature(oof[kk], temp) for kk in keys}
    tau, _ = _choose_tau(store, keys, probs, subjects, (0.2, 0.3, 0.4, 0.5, 0.6, 0.7), FitAudit())
    tab = _subjects_table(_nights_table(store, keys, probs, tau, True), subjects)
    clf = RbdClassifier("xgb", FULL_FEATURES, seed=seed).fit(tab, tab["y"].to_numpy(), tab["subject_id"].tolist())
    final = NnStager(NnConfig(epochs=epochs, seed=seed, **setting)).fit(nights(keys), pretrained_state=pretrained)
    assets = Path(assets)
    assets.mkdir(parents=True, exist_ok=True)
    windows = []
    for kk in keys[:10]:
        sig = store.signals(*kk)[0]
        for s in window_starts(len(sig))[:3]:
            windows.append(cut_window(sig, s, final.cfg.seq_len)[0])
    tfl = export_stager_tflite(final, windows, assets / "stager.tflite", int8=True)
    stager_metadata(final, temp, tau, assets / "stager_meta.json")
    examples = tab[clf.used].head(8).to_dict("records")
    export_rbd_model(clf.to_json(), assets / "rbd_model.json", examples, validated=validated)
    card = {"date": date.today().isoformat(), "subjects": len(subs), "rbd_subjects": int(y_sub.sum()),
            "nights": len(keys), "datasets": sorted({store.sim(*kk).dataset for kk in keys[:50]}),
            "stager_setting": setting, "temperature": temp, "tau": tau, "rbd_threshold": clf.threshold,
            "tflite": tfl, "validated": validated,
            "note": "research prototype trained on simulated sonar; not a medical device"}
    (assets / "model_card.json").write_text(json.dumps(card, indent=1, default=float))
    return card
