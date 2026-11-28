"""Results figure, table and limits paragraph (step 7.8) from stage 1 fold outputs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from ..staging.evaluate import group_of, rbd_trap, staging_report
from .explain import clinical_sense
from .metrics import brier, brier_per_subject, mimic_fpr, reliability, screening_metrics
from .stats import bootstrap_auc_ci, delong_test, mcnemar_exact, wilcoxon_paired

PRIMARY = "xgb_gated"


def summarize(subjects: pd.DataFrame, epochs: pd.DataFrame, folds: list[dict], n_boot: int = 2000,
              synthetic: bool = False) -> dict:
    s = subjects
    y = s["y"].to_numpy()
    out: dict = {"n_subjects": int(len(s)), "n_rbd": int(y.sum()), "synthetic_data": synthetic}
    out["primary"] = {"variant": PRIMARY, **bootstrap_auc_ci(y, s[f"{PRIMARY}_risk"], n_boot)}
    out["primary"]["target_auc"] = 0.85
    out["primary"]["pass"] = bool(out["primary"]["auc"] > 0.85)
    out["variants"] = {}
    for v in [c[:-5] for c in s.columns if c.endswith("_risk")]:
        m = screening_metrics(y, s[f"{v}_refer"])
        out["variants"][v] = {**bootstrap_auc_ci(y, s[f"{v}_risk"], n_boot), **m,
                              "brier": brier(y, s[f"{v}_risk"])}
    s2 = s.rename(columns={f"{PRIMARY}_refer": "refer"})
    out["mimic_fpr"] = mimic_fpr(s2).to_dict("records")
    out["reliability"] = reliability(y, s[f"{PRIMARY}_risk"]).to_dict("records")
    # step 7.6 comparisons
    out["delong_full_vs_motion"] = delong_test(y, s[f"{PRIMARY}_risk"], s["xgb_motion_risk"])
    out["wilcoxon_brier_full_vs_motion"] = wilcoxon_paired(brier_per_subject(y, s[f"{PRIMARY}_risk"]),
                                                            brier_per_subject(y, s["xgb_motion_risk"]))
    mimic = s["diagnosis"].isin(["plm", "sdb", "nfle", "insomnia"]).to_numpy()
    g = s.loc[mimic, f"{PRIMARY}_refer"].to_numpy().astype(bool)
    u = s.loc[mimic, "xgb_ungated_refer"].to_numpy().astype(bool)
    mc = mcnemar_exact(int((u & ~g).sum()), int((g & ~u).sum()))
    out["mcnemar_gates_mimic_fp"] = {**mc, "fp_with_gates": int(g.sum()), "fp_without_gates": int(u.sum()),
                                     "n_mimic": int(mimic.sum()),
                                     "pass": bool(g.sum() < u.sum() and mc["p"] < 0.05)}
    # staging (step 4.8), on held-out subjects only
    e = epochs[epochs["target"] >= 0]
    pred = e[["p_wake", "p_nrem", "p_rem"]].to_numpy().argmax(axis=1)
    rep = staging_report(e["target"].to_numpy(), pred, e["diagnosis"].map(group_of).to_numpy())
    out["staging"] = rep
    out["rbd_trap"] = rbd_trap(rep)
    shap = pd.DataFrame([f["shap"] for f in folds if f.get("shap")])
    if len(shap):
        rank = shap.abs().mean().sort_values(ascending=False)
        out["shap_mean_abs"] = rank.to_dict()
        out["shap_check"] = clinical_sense(rank)
    out["tau_chosen"] = pd.Series([f["tau"] for f in folds]).value_counts().to_dict()
    return out


def _err(value, low, high) -> list[list[float]]:
    # nested lists: matplotlib warns on a 2 x 1 array when there is a single bar
    return np.clip(np.vstack([np.asarray(value, float) - np.asarray(low, float),
                              np.asarray(high, float) - np.asarray(value, float)]), 0, None).tolist()


def figure(subjects: pd.DataFrame, summary: dict, path: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    y = subjects["y"].to_numpy()
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    for v, lab in ((PRIMARY, "full model (gated)"), ("xgb_ungated", "no gates"), ("xgb_motion", "motion only")):
        fpr, tpr, _ = roc_curve(y, subjects[f"{v}_risk"])
        a = summary["variants"][v]
        ax[0].plot(fpr, tpr, label=f"{lab}: auc {a['auc']:.2f} ({a['ci_low']:.2f}-{a['ci_high']:.2f})")
    ax[0].plot([0, 1], [0, 1], ":", color="grey")
    ax[0].set(xlabel="false-positive rate", ylabel="sensitivity", title="subject-level roc (held-out)")
    ax[0].legend(fontsize=7, loc="lower right")
    rel = pd.DataFrame(summary["reliability"])
    ax[1].errorbar(rel["mean_risk"], rel["observed"], yerr=_err(rel["observed"], rel["ci_low"], rel["ci_high"]), fmt="o-")
    ax[1].plot([0, 1], [0, 1], ":", color="grey")
    ax[1].set(xlabel="predicted risk", ylabel="observed rbd rate", title="calibration", xlim=(0, 1), ylim=(0, 1))
    mf = pd.DataFrame(summary["mimic_fpr"])
    if len(mf):
        ax[2].bar(mf["diagnosis"], mf["fpr"], yerr=_err(mf["fpr"], mf["ci_low"], mf["ci_high"]))
    ax[2].set(ylabel="false-positive rate", title="referrals in non-rbd groups", ylim=(0, 1))
    if summary.get("synthetic_data"):
        fig.suptitle("SYNTHETIC DATA: pipeline check only, not evidence", color="crimson")
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def table_markdown(summary: dict) -> str:
    lines = ["| model | auc (95% ci) | sensitivity | specificity | brier |", "|---|---|---|---|---|"]
    for v, m in summary["variants"].items():
        lines.append(f"| {v} | {m['auc']:.3f} ({m['ci_low']:.3f}-{m['ci_high']:.3f}) | "
                     f"{m['sensitivity']:.2f} ({m['sensitivity_ci'][0]:.2f}-{m['sensitivity_ci'][1]:.2f}) | "
                     f"{m['specificity']:.2f} ({m['specificity_ci'][0]:.2f}-{m['specificity_ci'][1]:.2f}) | "
                     f"{m['brier']:.3f} |")
    return "\n".join(lines)


def limits_paragraph(summary: dict) -> str:
    p = summary["primary"]
    verdict = "met" if p["pass"] else "missed"
    data = "synthetic nights (a pipeline check only)" if summary.get("synthetic_data") else "simulated sonar derived from CAP sleep studies"
    return (
        f"On {summary['n_subjects']} held-out subjects ({summary['n_rbd']} with RBD) built from {data}, the "
        f"pre-registered target (subject-level AUC > 0.85) was {verdict}: AUC {p['auc']:.2f} "
        f"(95% CI {p['ci_low']:.2f}-{p['ci_high']:.2f}). These results come from simulated sonar, not real "
        "phone recordings, so they show that the signal chain and gates can separate RBD under the simulator's "
        "assumptions, not that a phone will. CAP has one night per person; the three simulated versions of each "
        "night test robustness to setup (distance, partner, noise, phone), not night-to-night variation. With "
        f"{summary['n_rbd']} RBD subjects the confidence interval is wide. Real-world accuracy needs Stage 2-4."
    )


def write_report(subjects: pd.DataFrame, epochs: pd.DataFrame, folds: list[dict], out_dir: Path,
                 synthetic: bool = False, n_boot: int = 2000) -> dict:
    out_dir = Path(out_dir)
    summary = summarize(subjects, epochs, folds, n_boot, synthetic)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    subjects.to_csv(out_dir / "subjects_held_out.csv", index=False)
    figure(subjects, summary, out_dir / "results_figure.png")
    md = ["# Stage 1 results", "", "SYNTHETIC DATA: pipeline check only." if synthetic else "", "",
          table_markdown(summary), "", "## Limits", "", limits_paragraph(summary), ""]
    (out_dir / "results.md").write_text("\n".join(md))
    return summary
