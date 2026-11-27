"""Locked validation splits (step 7.1).

One outer fold per subject (leave one subject out) and 4 inner folds of the
remaining subjects, stratified by rbd label. All simulated versions of a
subject follow the subject, because folds are lists of subject ids.

``lock_splits`` writes a sha-256 lock file. The stage 1 pipeline refuses to
run when splits.json no longer matches its lock, so splits cannot quietly
change after results are seen.
"""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

DEFAULT_SEED = 20261101


def make_splits(subjects: list[str], labels: list[int], n_inner: int = 4, seed: int = DEFAULT_SEED,
                note: str = "") -> dict:
    order = np.argsort(subjects)
    subjects = [subjects[i] for i in order]
    labels = [int(labels[i]) for i in order]
    if len(set(subjects)) != len(subjects):
        raise ValueError("subject ids must be unique")
    outer = []
    for i, test in enumerate(subjects):
        train = [s for s in subjects if s != test]
        y = np.array([labels[subjects.index(s)] for s in train])
        k = min(n_inner, int(min(y.sum(), len(y) - y.sum()))) if 0 < y.sum() < len(y) else 0
        inner = []
        if k >= 2:
            skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed + i)
            for tr, te in skf.split(np.zeros(len(train)), y):
                inner.append({"train": [train[j] for j in tr], "test": [train[j] for j in te]})
        outer.append({"fold": i, "test": [test], "train": train, "inner": inner})
    return {
        "schema": 1,
        "created": date.today().isoformat(),
        "seed": seed,
        "rule": f"leave-one-subject-out; {n_inner} inner folds stratified by rbd label; versions follow subjects",
        "note": note,
        "subjects": subjects,
        "labels": labels,
        "outer": outer,
    }


def make_repeated_splits(subjects: list[str], labels: list[int], repeats: int = 10, n_outer: int = 4,
                         n_inner: int = 4, seed: int = DEFAULT_SEED, note: str = "") -> dict:
    """stage 1b: repeated stratified k-fold over subjects, each with inner folds.

    leave-one-out auc is biased and very variable at 24 subjects; repeating a
    stratified 4-fold split averages out the luck of any one split.
    """
    order = np.argsort(subjects)
    subjects = [subjects[i] for i in order]
    labels = np.array([int(labels[i]) for i in order])
    if len(set(subjects)) != len(subjects):
        raise ValueError("subject ids must be unique")
    reps = []
    for r in range(repeats):
        outer = []
        skf = StratifiedKFold(n_splits=n_outer, shuffle=True, random_state=seed + 1000 * r)
        for f, (tr, te) in enumerate(skf.split(np.zeros(len(subjects)), labels)):
            train = [subjects[j] for j in tr]
            y = labels[tr]
            k = min(n_inner, int(min(y.sum(), len(y) - y.sum())))
            inner = []
            if k >= 2:
                iskf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed + 1000 * r + 1 + f)
                for itr, ite in iskf.split(np.zeros(len(train)), y):
                    inner.append({"train": [train[j] for j in itr], "test": [train[j] for j in ite]})
            outer.append({"fold": f, "test": [subjects[j] for j in te], "train": train, "inner": inner})
        reps.append({"repeat": r, "outer": outer})
    return {
        "schema": 2,
        "created": date.today().isoformat(),
        "seed": seed,
        "rule": (f"{repeats} repeats of stratified {n_outer}-fold cross-validation over subjects; "
                 f"{n_inner} inner folds stratified by rbd label; versions follow subjects"),
        "note": note,
        "subjects": subjects,
        "labels": labels.tolist(),
        "repeats": reps,
    }


def _canonical(splits: dict) -> bytes:
    return json.dumps(splits, sort_keys=True, separators=(",", ":")).encode()


def splits_hash(splits: dict) -> str:
    return hashlib.sha256(_canonical(splits)).hexdigest()


def save_splits(splits: dict, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(splits, indent=1) + "\n")
    return path


def lock_splits(path: Path) -> Path:
    path = Path(path)
    lock = path.with_suffix(".lock")
    if lock.exists():
        raise FileExistsError(f"{lock} already exists; splits are locked")
    lock.write_text(splits_hash(json.loads(path.read_text())) + "\n")
    return lock


def load_splits(path: Path, require_lock: bool = True) -> dict:
    path = Path(path)
    splits = json.loads(path.read_text())
    lock = path.with_suffix(".lock")
    if require_lock:
        if not lock.exists():
            raise RuntimeError(f"{path} is not locked; run `nightecho splits --lock` before training")
        if lock.read_text().strip() != splits_hash(splits):
            raise RuntimeError(f"{path} changed after it was locked")
    return splits
