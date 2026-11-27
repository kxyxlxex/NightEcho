"""Automated leakage tests (step 7.2). Any failure raises and stops the run.

Checks:
* a subject never appears in both training and testing,
* a subject's simulated versions are never split across folds,
* every fitted scaler, temperature, threshold, gate setting or model records
  the subjects it was fitted on, and none of them may include the test subject.
"""

from __future__ import annotations

from dataclasses import dataclass, field


class LeakageError(RuntimeError):
    pass


@dataclass
class FitAudit:
    records: list[tuple[str, frozenset]] = field(default_factory=list)

    def record(self, component: str, subjects) -> None:
        self.records.append((component, frozenset(subjects)))

    def check(self, test_subjects) -> None:
        test = set(test_subjects)
        for comp, subs in self.records:
            bad = test & subs
            if bad:
                raise LeakageError(f"{comp} was fitted on held-out subject(s) {sorted(bad)}")

    def to_list(self) -> list[dict]:
        return [{"component": c, "n_subjects": len(s)} for c, s in self.records]


def check_disjoint(train_subjects, test_subjects) -> None:
    both = set(train_subjects) & set(test_subjects)
    if both:
        raise LeakageError(f"subject(s) in both train and test: {sorted(both)}")


def check_versions(train_keys: list[tuple[str, int]], test_keys: list[tuple[str, int]]) -> None:
    """keys are (subject_id, version) pairs for the simulated nights on each side."""
    tr = {s for s, _ in train_keys}
    te = {s for s, _ in test_keys}
    split = tr & te
    if split:
        raise LeakageError(f"simulated versions split across folds for {sorted(split)}")


def check_splits(splits: dict) -> None:
    subjects = set(splits["subjects"])
    seen_test = []
    for fold in splits["outer"]:
        test, train = fold["test"], fold["train"]
        check_disjoint(train, test)
        if set(train) | set(test) != subjects:
            raise LeakageError(f"fold {fold['fold']} does not cover every subject exactly once")
        seen_test += test
        covered = []
        for inner in fold["inner"]:
            check_disjoint(inner["train"], inner["test"])
            if set(test) & (set(inner["train"]) | set(inner["test"])):
                raise LeakageError(f"held-out subject inside inner folds of fold {fold['fold']}")
            covered += inner["test"]
        if fold["inner"] and sorted(covered) != sorted(train):
            raise LeakageError(f"inner folds of fold {fold['fold']} do not partition its training subjects")
    if sorted(seen_test) != sorted(subjects):
        raise LeakageError("outer folds do not hold out every subject exactly once")


def check_repeated_splits(splits: dict) -> None:
    """every repeat must be a full set of outer folds that passes check_splits."""
    if not splits.get("repeats"):
        raise LeakageError("no repeats in splits")
    for rep in splits["repeats"]:
        check_splits({"subjects": splits["subjects"], "outer": rep["outer"]})
