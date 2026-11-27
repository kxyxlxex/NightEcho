"""Stage 1b statistics and write-up (pre-registered in docs/analysis_plan_stage1b.md).

Each subject is held out once per repeat. Its scores are averaged over the
repeats, and the aucs below are computed on those averages; the spread of the
per-repeat aucs is reported alongside.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..pipeline.stage1b import PRIMARY, SCORES
from .stats import auc, bootstrap_auc_ci, delong_ci, delong_test, permutation_auc_p, wilson_ci

PASS_AUC = 0.85
SCORE_COLUMNS = [*SCORES, "wn_index", "lr_risk"]
LABELS = {
    "index_qc_context_tau": "rbd index, quiet-context stager, context gate (tau 0.5) [primary]",
    "index_qc_context_share": "rbd index, quiet-context stager, context gate (most rem-like 20% of sleep)",
    "index_qc_own_tau": "rbd index, quiet-context stager, own-epoch gate (tau 0.5)",
    "index_base_context_tau": "rbd index, stage 1 stager, context gate (tau 0.5)",
    "index_base_own_tau": "rbd index, stage 1 stager, own-epoch gate (tau 0.5)",
    "wn_index": "whole-night movement index (no staging)",
    "lr_risk": "logistic regression: primary index + whole-night index + periodic share",
}


def kappa_from_confusion(conf) -> float:
    c = np.asarray(conf, float)
    n = c.sum()
    if n == 0:
        return float("nan")
    po = np.trace(c) / n
    pe = float(c.sum(axis=0) @ c.sum(axis=1)) / n ** 2
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def _ratio(k: int, n: int) -> float:
    return float(k / n) if n else float("nan")


def staging_summary(folds: list[dict], diagnosis: dict[str, str]) -> dict:
    out = {}
    stagers = sorted({s for f in folds for s in f["staging"]})
    for name in stagers:
        per_rep = {}
        groups = {"rbd": {}, "other": {}, "all": {}}
        conf_all = np.zeros((3, 3), int)
        for f in folds:
            for night, c in f["staging"][name].items():
                sid = night.rsplit("__v", 1)[0]
                g = "rbd" if diagnosis.get(sid) == "rbd" else "other"
                per_rep.setdefault(f["repeat"], np.zeros((3, 3), int))
                per_rep[f["repeat"]] += np.asarray(c["confusion"])
                conf_all += np.asarray(c["confusion"])
                for acc in (groups[g], groups["all"]):
                    for k in ("n_rem", "rem_own", "rem_ctx", "n_rem_moving", "rem_moving_own", "rem_moving_ctx",
                              "n_nonrem_moving", "nonrem_moving_own", "nonrem_moving_ctx"):
                        acc[k] = acc.get(k, 0) + c.get(k, 0)
        kap = [kappa_from_confusion(c) for c in per_rep.values()]
        rec = np.diag(conf_all) / np.maximum(conf_all.sum(axis=1), 1)
        out[name] = {
            "kappa_mean_over_repeats": float(np.mean(kap)) if kap else float("nan"),
            "recall": {"wake": float(rec[0]), "nrem": float(rec[1]), "rem": float(rec[2])},
            "groups": {g: {
                "rem_recall_own": _ratio(a.get("rem_own", 0), a.get("n_rem", 0)),
                "rem_recall_context": _ratio(a.get("rem_ctx", 0), a.get("n_rem", 0)),
                "rem_moving_epochs": int(a.get("n_rem_moving", 0)),
                "rem_moving_recall_own": _ratio(a.get("rem_moving_own", 0), a.get("n_rem_moving", 0)),
                "rem_moving_recall_context": _ratio(a.get("rem_moving_ctx", 0), a.get("n_rem_moving", 0)),
                "nonrem_moving_epochs": int(a.get("n_nonrem_moving", 0)),
                "nonrem_moving_accepted_own": _ratio(a.get("nonrem_moving_own", 0), a.get("n_nonrem_moving", 0)),
                "nonrem_moving_accepted_context": _ratio(a.get("nonrem_moving_ctx", 0), a.get("n_nonrem_moving", 0)),
            } for g, a in groups.items()},
        }
    return out


def summarize(df: pd.DataFrame, folds: list[dict], n_boot: int = 2000, n_perm: int = 10000) -> dict:
    n_rep = int(df["repeat"].nunique())
    agg = {c: "mean" for c in SCORE_COLUMNS}
    agg.update(diagnosis="first", y="first", age="first", lr_refer="mean", repeat="count")
    subj = df.groupby("subject_id").agg(agg).rename(columns={"repeat": "n_scored", "lr_refer": "refer_share"})
    y = subj["y"].to_numpy(int)
    out = {
        "n_subjects": int(len(subj)), "n_rbd": int(y.sum()), "n_repeats": n_rep,
        "complete": bool((subj["n_scored"] == n_rep).all()),
        "leakage_checks": "passed" if all(f["leakage_checks"] == "passed" for f in folds) else "failed",
    }
    aucs = {}
    for c in SCORE_COLUMNS:
        s = subj[c].fillna(subj[c].median()).to_numpy(float)
        per = pd.Series([auc(d["y"], d[c].fillna(d[c].median())) for _, d in df.groupby("repeat")])
        aucs[c] = {**bootstrap_auc_ci(y, s, n_boot=n_boot, seed=0), "delong": delong_ci(y, s),
                   "per_repeat_mean": float(per.mean()), "per_repeat_min": float(per.min()),
                   "per_repeat_max": float(per.max())}
    out["aucs"] = aucs
    prim = subj[PRIMARY].fillna(subj[PRIMARY].median()).to_numpy(float)
    out["primary"] = {"score": PRIMARY, **aucs[PRIMARY], "target": PASS_AUC,
                      "met": bool(aucs[PRIMARY]["auc"] > PASS_AUC),
                      "permutation": permutation_auc_p(y, prim, n_perm=n_perm, seed=0)}

    def col(c):
        return subj[c].fillna(subj[c].median()).to_numpy(float)
    out["comparisons"] = {
        "context_gate_vs_own_epoch_gate": delong_test(y, prim, col("index_qc_own_tau")),
        "quiet_context_stager_vs_stage1_stager": delong_test(y, prim, col("index_base_context_tau")),
        "primary_vs_whole_night_index": delong_test(y, prim, col("wn_index")),
    }
    refer = subj["refer_share"].to_numpy(float) >= 0.5
    tp, fn = int((refer & (y == 1)).sum()), int((~refer & (y == 1)).sum())
    tn, fp = int((~refer & (y == 0)).sum()), int((refer & (y == 0)).sum())
    out["screening_lr"] = {
        "rule": "refer when referred in at least half of the repeats",
        "sensitivity": _ratio(tp, tp + fn), "sensitivity_ci": wilson_ci(tp, tp + fn),
        "specificity": _ratio(tn, tn + fp), "specificity_ci": wilson_ci(tn, tn + fp),
        "mimic_false_positives": {g: {"referred": int(refer[(subj["diagnosis"] == g).to_numpy()].sum()),
                                      "n": int((subj["diagnosis"] == g).sum())}
                                  for g in sorted(subj.loc[subj["y"] == 0, "diagnosis"].unique())},
    }
    out["age_reference_auc"] = auc(y, subj["age"].fillna(subj["age"].median()))
    out["staging"] = staging_summary(folds, subj["diagnosis"].to_dict())
    out["subjects"] = subj.reset_index().to_dict("records")
    return out


def results_markdown(s: dict) -> str:
    p = s["primary"]
    lines = [
        "# Stage 1b results",
        "",
        f"{s['n_subjects']} subjects ({s['n_rbd']} RBD), {s['n_repeats']} repeats of stratified 4-fold "
        f"cross-validation; leakage checks {s['leakage_checks']}.",
        "",
        "## Primary outcome",
        "",
        "| | value |",
        "|---|---|",
        f"| AUC, {LABELS[PRIMARY]} | **{p['auc']:.2f}** (95% bootstrap CI {p['ci_low']:.2f}-{p['ci_high']:.2f}) |",
        f"| per-repeat AUC, mean (range) | {p['per_repeat_mean']:.2f} ({p['per_repeat_min']:.2f}-{p['per_repeat_max']:.2f}) |",
        f"| permutation p (one-sided, AUC > 0.5) | {p['permutation']['p_one_sided']:.4f} |",
        f"| target | > {p['target']} |",
        f"| verdict | **{'met' if p['met'] else 'missed'}** |",
        "",
        "## Secondary scores",
        "",
        "| score | AUC (95% bootstrap CI) | per-repeat mean (range) |",
        "|---|---|---|",
    ]
    for c, a in s["aucs"].items():
        lines.append(f"| {LABELS[c]} | {a['auc']:.2f} ({a['ci_low']:.2f}-{a['ci_high']:.2f}) | "
                     f"{a['per_repeat_mean']:.2f} ({a['per_repeat_min']:.2f}-{a['per_repeat_max']:.2f}) |")
    lines += ["", f"Age alone (reference, not a model): AUC {s['age_reference_auc']:.2f}.", "", "## Comparisons (DeLong)", ""]
    for name, d in s["comparisons"].items():
        lines.append(f"- {name.replace('_', ' ')}: {d['auc1']:.2f} vs {d['auc2']:.2f}, difference {d['diff']:+.2f}, p = {d['p']:.2f}")
    sc = s["screening_lr"]
    lines += ["", "## Screening operating point (logistic regression)", "",
              f"- sensitivity {sc['sensitivity']:.2f} (95% CI {sc['sensitivity_ci'][0]:.2f}-{sc['sensitivity_ci'][1]:.2f}), "
              f"specificity {sc['specificity']:.2f} (95% CI {sc['specificity_ci'][0]:.2f}-{sc['specificity_ci'][1]:.2f})",
              "- referred mimics: " + ", ".join(f"{g} {v['referred']}/{v['n']}" for g, v in sc["mimic_false_positives"].items()),
              "", "## Staging and the RBD trap", "",
              "Share of scored epochs the REM gate accepts (p_rem >= 0.5 in detected sleep), with the epoch's own "
              "probabilities / with the context gate. Higher is better for REM epochs, lower for the rest.",
              "",
              "| stager | kappa | REM recall (argmax) | RBD: REM epochs | RBD: REM epochs with movement | "
              "others: REM epochs with movement | all: non-REM epochs with movement |",
              "|---|---|---|---|---|---|---|"]
    for name, st in s["staging"].items():
        r, o, a = st["groups"]["rbd"], st["groups"]["other"], st["groups"]["all"]
        lines.append(f"| {name} | {st['kappa_mean_over_repeats']:.2f} | {st['recall']['rem']:.2f} | "
                     f"{r['rem_recall_own']:.2f} / {r['rem_recall_context']:.2f} | "
                     f"{r['rem_moving_recall_own']:.2f} / {r['rem_moving_recall_context']:.2f} (n={r['rem_moving_epochs']}) | "
                     f"{o['rem_moving_recall_own']:.2f} / {o['rem_moving_recall_context']:.2f} (n={o['rem_moving_epochs']}) | "
                     f"{a['nonrem_moving_accepted_own']:.2f} / {a['nonrem_moving_accepted_context']:.2f} "
                     f"(n={a['nonrem_moving_epochs']}) |")
    return "\n".join(lines) + "\n"


def write_report(df: pd.DataFrame, folds: list[dict], out_dir: Path, n_boot: int = 2000, n_perm: int = 10000) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    s = summarize(df, folds, n_boot=n_boot, n_perm=n_perm)
    (out_dir / "summary.json").write_text(json.dumps(s, indent=1, default=float))
    (out_dir / "results.md").write_text(results_markdown(s))
    pd.DataFrame(s["subjects"]).to_csv(out_dir / "subjects_averaged.csv", index=False)
    return s
