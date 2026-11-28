"""``nightecho`` command line: one subcommand per proposal step.

Run ``nightecho -h`` for the list. Kyle's original commands (inventory,
stages, inspect) still work through ``nightecho cap ...``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .cap import ROOT


def _p(path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def _records(args) -> list[str]:
    from .cap import GROUPS
    recs = list(args.records or [])
    for g in (args.groups or "").split(","):
        g = g.strip()
        if g:
            prefix = next(p for p, (_, d) in GROUPS.items() if d == g or p == g)
            recs += [f"{prefix}{i}" for i in range(1, GROUPS[prefix][0] + 1)]
    return recs


def _print(obj) -> None:
    print(json.dumps(obj, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


# ------------------------------------------------------------------ phase 1
def cmd_cap(args):
    from . import cap
    sys.argv = ["nightecho"] + args.rest
    cap.main()


def cmd_age_sex(args):
    from .datasets.cap_data import BASE_URL, read_age_sex
    from urllib.request import urlopen
    raw = _p("data/raw/cap")
    raw.mkdir(parents=True, exist_ok=True)
    xlsx = raw / "gender-age.xlsx"
    if not xlsx.exists():
        with urlopen(f"{BASE_URL}/gender-age.xlsx", timeout=60) as r:
            xlsx.write_bytes(r.read())
    df = read_age_sex(xlsx)
    out = _p("data/metadata/cap_age_sex.csv")
    df.to_csv(out, index=False)
    print(f"saved {len(df)} rows to {out.relative_to(ROOT)}")


def cmd_download(args):
    from .datasets.cap_data import checksums, download, remote_size
    recs = _records(args)
    if not recs:
        sys.exit("name records with --records or --groups")
    sums = checksums()
    names = [f"{r}.{ext}" for r in recs for ext in ("edf", "txt")]
    sizes = {n: remote_size(n) for n in names}
    total = sum(sizes.values())
    print(f"{len(recs)} records, {len(names)} files, {total / 1e9:.2f} GB", flush=True)
    if not args.yes and input("download? [y/N] ").strip().lower() != "y":
        sys.exit("cancelled")
    for n in names:
        print("downloading", n, f"{sizes[n] / 1e6:.1f} MB", flush=True)
        download(n, expected_sha=sums.get(n))
        if args.stream and n.endswith(".txt"):
            rec = n[:-4]
            try:
                _preprocess_one(rec, candidate_legs=True)
            except Exception as e:  # keep going; the cohort table shows what is missing
                print(rec, "preprocess failed:", e)
            (_p("data/raw/cap") / f"{rec}.edf").unlink(missing_ok=True)
            print("preprocessed and removed", f"{rec}.edf")


def _age_sex():
    p = _p("data/metadata/cap_age_sex.csv")
    return pd.read_csv(p) if p.exists() else None


def _preprocess_one(rec: str, allow_uncalibrated: bool = False, candidate_legs: bool = True):
    from .datasets.cap_data import PROCESSED, load_night
    night = load_night(rec, age_sex=_age_sex(), allow_uncalibrated=allow_uncalibrated,
                       use_candidate_legs=candidate_legs)
    night.save(PROCESSED / f"{rec}.npz")
    return night


def cmd_preprocess(args):
    for rec in _records(args):
        try:
            n = _preprocess_one(rec, args.allow_uncalibrated)
            print(rec, "ok", n.n_epochs, "epochs, missing:", n.meta["missing_channels"])
        except Exception as e:  # report and continue: the data card records failures
            print(rec, "failed:", e)


def cmd_cohort(args):
    from .datasets.cap_data import cohort_table
    df = cohort_table(age_sex=_age_sex())
    out = _p("data/metadata/cohort.csv")
    df.to_csv(out, index=False)
    print(f"saved {out.relative_to(ROOT)}: {int(df['include'].sum())} of {len(df)} records included")
    print(df.groupby("diagnosis")["include"].agg(["sum", "count"]).to_string())


def cmd_legs(args):
    """evidence table for the unverified dx/sx leg channels (a person decides)."""
    from .datasets.night import PsgNight
    rows = []
    for p in sorted(_p(args.input).glob("*.npz")):
        m = PsgNight.load(p).meta
        ev = m.get("leg_evidence", {})
        src = m.get("channel_sources", {})
        rows.append({"record_id": p.stem, "left_labels": "|".join(src.get("tib_left", [])),
                     "right_labels": "|".join(src.get("tib_right", [])),
                     "left_verified": m.get("verified", {}).get("tib_left"),
                     "right_verified": m.get("verified", {}).get("tib_right"),
                     **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in ev.items()}})
    df = pd.DataFrame(rows)
    out = _p("data/metadata/leg_channel_evidence.csv")
    df.to_csv(out, index=False)
    print(df.to_string())
    print("saved", out.relative_to(ROOT))


def cmd_qc(args):
    from .datasets.night import PsgNight
    from .datasets.qc import qc_plot
    src = _p(args.input)
    for p in sorted(src.glob("*.npz")):
        if args.records and p.stem not in args.records:
            continue
        out = qc_plot(PsgNight.load(p), _p(args.out) / f"{p.stem}.png")
        print("saved", out)


def cmd_datacard(args):
    from .datasets.night import PsgNight
    from .datasets.qc import data_card
    cohort = pd.read_csv(_p("data/metadata/cohort.csv"))
    nights = [PsgNight.load(p) for p in sorted(_p(args.input).glob("*.npz"))]
    print("saved", data_card(cohort, nights, _p(args.out)))


def cmd_download_p18(args):
    """1.7: stream physionet 2018 training nights (download, preprocess, delete)."""
    import shutil
    from .datasets.pretrain_sets import load_p18, p18_download, p18_records, p18_size
    recs = p18_records()[: args.limit]
    est = p18_size(recs[0]) * len(recs)
    print(f"{len(recs)} records, about {est / 1e9:.1f} GB to stream (disk use stays near one record)", flush=True)
    if not args.yes and input("download? [y/N] ").strip().lower() != "y":
        sys.exit("cancelled")
    raw, out = _p("data/raw/physionet2018"), _p(args.out)
    for rec in recs:
        if (out / f"p18-{rec}.npz").exists():
            continue
        from .datasets.cap_data import retry
        folder = retry(lambda: p18_download(rec, raw))
        try:
            load_p18(folder).save(out / f"p18-{rec}.npz")
            print("saved", rec, flush=True)
        except Exception as e:
            print(rec, "failed:", e, flush=True)
        shutil.rmtree(folder, ignore_errors=True)


def cmd_pretrain_prep(args):
    from .datasets.pretrain_sets import load_mesa, load_p18
    out = _p(args.out)
    if args.p18:
        for folder in sorted(Path(args.p18).iterdir())[: args.limit]:
            if folder.is_dir():
                load_p18(folder).save(out / f"p18-{folder.name}.npz")
                print("saved", folder.name)
    if args.mesa:
        for edf in sorted(Path(args.mesa).glob("*.edf"))[: args.limit]:
            xml = edf.with_name(edf.stem + "-nsrr.xml")
            load_mesa(edf, xml).save(out / f"mesa-{edf.stem}.npz")
            print("saved", edf.stem)


def cmd_synthetic(args):
    from .datasets.synthetic import CAP_GROUPS, synthetic_cohort
    groups = json.loads(args.groups) if args.groups else CAP_GROUPS
    out = _p(args.out)
    for n in synthetic_cohort(groups, seed=args.seed, hours=args.hours, dataset=args.dataset):
        n.save(out / f"{n.subject_id}.npz")
    print(f"saved {sum(groups.values())} synthetic nights to {out}")


# ------------------------------------------------------------------ phases 2-3
def _sim_one(path: str, version: int, out: str, feat: str, donor_paths: list[str], mode: str,
            legs: list[str] | None = None):
    from .datasets.night import PsgNight
    from .features.extract import night_features, save_features
    from .sim.psg2sonar import simulate
    from .sonar.params import config_for
    night = PsgNight.load(path)
    if legs is not None:
        # only legs the cohort table accepts (verified, calibrated, not clipped)
        for side in ("tib_left", "tib_right"):
            if side not in legs:
                setattr(night, side, None)
    donors = {Path(p).stem: PsgNight.load(p) for p in donor_paths}
    donors = {k: v for k, v in donors.items() if v.subject_id != night.subject_id}
    sim = simulate(night, version, config_for(mode), donors)
    sim.save(Path(out) / f"{sim.key}.npz")
    df, events = night_features(sim)
    save_features(df, events, Path(feat) / f"{sim.key}.parquet")
    return sim.key


def _donor_paths(args) -> list[str]:
    if args.donors:
        return [str(p) for p in sorted(_p(args.donors).glob("*.npz"))]
    from .datasets.synthetic import synthetic_cohort
    d = _p("data/processed/donors_synthetic")
    if not any(d.glob("*.npz")):
        for n in synthetic_cohort({"control": 12}, seed=999, dataset="donor"):
            n.save(d / f"{n.subject_id}.npz")
    return [str(p) for p in sorted(d.glob("*.npz"))]


def cmd_simulate(args):
    from joblib import Parallel, delayed
    nights = [p for p in sorted(_p(args.input).glob("*.npz"))]
    legs = {}
    if args.cohort:
        c = pd.read_csv(_p(args.cohort)).fillna({"legs_used": ""})
        keep = c[c["include"]]
        legs = {r: str(l).split(";") if l else [] for r, l in zip(keep["record_id"], keep["legs_used"])}
        nights = [p for p in nights if p.stem in legs]
        print(f"{len(nights)} included nights from {args.cohort}")
    donors = _donor_paths(args)
    jobs = [(str(p), v) for p in nights for v in range(args.versions)]
    out, feat = _p(args.out), _p(args.features)
    keys = Parallel(n_jobs=args.jobs, verbose=5)(
        delayed(_sim_one)(p, v, str(out), str(feat), donors, args.mode, legs.get(Path(p).stem) if legs else None)
        for p, v in jobs)
    print(f"simulated {len(keys)} night versions into {out}")


def cmd_sanity(args):
    from .sim.psg2sonar import SimNight
    from .sim.sanity import sanity_check
    paths = sorted(_p(args.sim).glob("*.npz"))
    rng = np.random.default_rng(args.seed)
    if args.n and args.n < len(paths):
        # stratify the random draw by diagnosis so every group is represented
        by = {}
        for p in paths:
            by.setdefault(SimNight.load(p).diagnosis, []).append(p)
        pick = [rng.choice(v) for v in by.values()]
        rest = [p for p in paths if p not in pick]
        pick += list(rng.choice(rest, size=max(0, args.n - len(pick)), replace=False))
        paths = pick
    rows = [sanity_check(SimNight.load(p)) for p in paths]
    df = pd.DataFrame(rows)
    out = _p(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(df[["subject_id", "version", "diagnosis", "breath_r", "lm_recall", "lm_leg_in_range_window", "pass"]].to_string())
    print(f"passed {int(df['pass'].sum())} of {len(df)}; legs outside the 1.5 m window on "
          f"{int((~df['lm_leg_in_range_window']).sum())} nights (reported, not counted)")


# ------------------------------------------------------------------ phases 4-7
def _subjects_from_store(store) -> pd.DataFrame:
    rows = {}
    for s, v in store.keys():
        if s not in rows:
            sim = store.sim(s, v)
            rows[s] = {"subject_id": s, "diagnosis": sim.diagnosis, "age": sim.age}
    return pd.DataFrame(rows.values())


def cmd_splits(args):
    from .pipeline.store import SimStore
    from .validation.leakage import check_splits
    from .validation.splits import lock_splits, make_splits, save_splits
    out = _p(args.out)
    if args.lock:
        print("locked:", lock_splits(out))
        return
    if args.cohort:
        c = pd.read_csv(_p(args.cohort))
        subj = c[c["include"].astype(bool)]
    else:
        subj = _subjects_from_store(SimStore(_p(args.sim), _p(args.features)))
    ids = subj["subject_id"].tolist()
    labels = (subj["diagnosis"] == "rbd").astype(int).tolist()
    if args.repeats:
        from .validation.leakage import check_repeated_splits
        from .validation.splits import make_repeated_splits
        sp = make_repeated_splits(ids, labels, repeats=args.repeats, note=args.note)
        check_repeated_splits(sp)
        save_splits(sp, out)
        print(f"saved {out}: {len(sp['subjects'])} subjects, {args.repeats} repeats of {len(sp['repeats'][0]['outer'])} folds")
        return
    sp = make_splits(ids, labels, note=args.note)
    check_splits(sp)
    save_splits(sp, out)
    print(f"saved {out}: {len(sp['subjects'])} subjects, {len(sp['outer'])} outer folds")


def cmd_pretrain(args):
    import torch
    from .pipeline.store import SimStore
    from .staging.nn import NnConfig, NnStager
    from sklearn.metrics import cohen_kappa_score
    store = SimStore(_p(args.sim), _p(args.features))
    keys = store.keys()
    subs = sorted({k[0] for k in keys})
    rng = np.random.default_rng(0)
    val = set(rng.choice(subs, size=min(args.val, len(subs) // 5), replace=False).tolist()) if args.val else set()
    train = [k for k in keys if k[0] not in val]
    print(f"pre-training on {len(train)} nights, holding out {len(val)} subjects", flush=True)
    st = NnStager(NnConfig(epochs=args.epochs, lr=args.lr)).fit([(*store.signals(*k), None) for k in train], verbose=True)
    out = _p(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(st.state_dict(), out)
    print("saved pretrained stager to", out)
    if val:
        yt, yp = [], []
        for k in [k for k in keys if k[0] in val]:
            sig, y = store.signals(*k)
            z = st.logits(sig)
            ok = y >= 0
            yt.append(y[ok]); yp.append(z.argmax(1)[ok])
        yt, yp = np.concatenate(yt), np.concatenate(yp)
        rec = {c: float((yp[yt == i] == i).mean()) for i, c in enumerate(("wake", "nrem", "rem")) if (yt == i).any()}
        report = {"held_out_subjects": len(val), "kappa": float(cohen_kappa_score(yt, yp)), "recall": rec}
        out.with_suffix(".json").write_text(json.dumps(report, indent=1))
        _print(report)


def cmd_stage1(args):
    from .pipeline.stage1 import Stage1Config, run_stage1
    from .pipeline.store import SimStore
    from .staging.nn import param_grid
    from .validation.leakage import check_splits
    from .validation.splits import load_splits
    store = SimStore(_p(args.sim), _p(args.features))
    splits = load_splits(_p(args.splits), require_lock=not args.allow_unlocked)
    check_splits(splits)
    grid = param_grid() if not args.fast else [{"lr": 1e-3, "freeze": 0}]
    cfg = Stage1Config(stager=args.stager, nn_epochs=args.nn_epochs, nn_grid=grid, nn_extra=args.nn_extra,
                       pretrained=str(_p(args.pretrained)) if args.pretrained else None)
    folds = None
    if args.folds:
        a, b = args.folds.split("-")
        folds = list(range(int(a), int(b) + 1))
    run_stage1(store, splits, _subjects_from_store(store), cfg, _p(args.out), folds, args.jobs)
    print("fold results in", _p(args.out))


def cmd_report(args):
    from .pipeline.stage1 import load_results
    from .validation.report import write_report
    subjects, epochs, folds = load_results(_p(args.results))
    s = write_report(subjects, epochs, folds, _p(args.results) / "report", synthetic=args.synthetic, n_boot=args.n_boot)
    _print({"primary": s["primary"], "mcnemar": s["mcnemar_gates_mimic_fp"],
            "delong": s["delong_full_vs_motion"], "rbd_trap": s["rbd_trap"]})


def cmd_stage1b(args):
    from .pipeline.stage1b import Stage1bConfig, run_stage1b
    from .pipeline.store import SimStore
    from .validation.leakage import check_repeated_splits
    from .validation.splits import load_splits
    store = SimStore(_p(args.sim), _p(args.features))
    splits = load_splits(_p(args.splits), require_lock=not args.allow_unlocked)
    check_repeated_splits(splits)
    reps = None
    if args.repeats:
        a, b = args.repeats.split("-")
        reps = list(range(int(a), int(b) + 1))
    run_stage1b(store, splits, _subjects_from_store(store), Stage1bConfig(), _p(args.out), reps, args.jobs)
    print("fold results in", _p(args.out))


def cmd_report_1b(args):
    from .pipeline.stage1b import load_results
    from .validation.report_1b import write_report
    df, folds = load_results(_p(args.results))
    s = write_report(df, folds, _p(args.results) / "report", n_boot=args.n_boot, n_perm=args.n_perm)
    _print({"primary": {k: s["primary"][k] for k in ("auc", "ci_low", "ci_high", "met")},
            "comparisons": s["comparisons"], "complete": s["complete"]})


def cmd_staging_check(args):
    """exploratory: nn staging on cap sonar, zero-shot from pre-training and 4-fold fine-tuned."""
    import torch
    from sklearn.model_selection import StratifiedKFold
    from .pipeline.store import SimStore
    from .staging.evaluate import group_of, staging_report
    from .staging.nn import NnConfig, NnStager
    store = SimStore(_p(args.sim), _p(args.features))
    keys = store.keys()
    subj = _subjects_from_store(store).set_index("subject_id")
    pre = torch.load(_p(args.pretrained), map_location="cpu") if args.pretrained else None

    def evaluate(preds):
        yt = np.concatenate([store.signals(*k)[1] for k in keys])
        yp = np.concatenate([preds[k] for k in keys])
        g = np.concatenate([[group_of(subj.loc[k[0], "diagnosis"])] * len(preds[k]) for k in keys])
        rep = staging_report(yt, yp, g)
        return {grp: {"kappa": round(v["kappa"], 3), "rem_recall": round(v["recall"]["rem"], 3)} for grp, v in rep.items()}

    out = {}
    if pre is not None:
        zs = NnStager(NnConfig()).init(pre)
        out["zero_shot"] = evaluate({k: zs.logits(store.signals(*k)[0]).argmax(1) for k in keys})
        _print({"zero_shot": out["zero_shot"]})
    subs = sorted({k[0] for k in keys})
    y = np.array([int(subj.loc[s_, "diagnosis"] == "rbd") for s_ in subs])
    preds = {}
    for i, (tr, te) in enumerate(StratifiedKFold(4, shuffle=True, random_state=0).split(np.zeros(len(subs)), y)):
        trk = store.nights_of([subs[j] for j in tr])
        m = NnStager(NnConfig(epochs=args.epochs, lr=args.lr, freeze=args.freeze)).fit(
            [(*store.signals(*k), None) for k in trk], pretrained_state=pre, verbose=True)
        for k in store.nights_of([subs[j] for j in te]):
            preds[k] = m.logits(store.signals(*k)[0]).argmax(1)
        print(f"fold {i + 1}/4 done", flush=True)
    out["fine_tuned_4fold"] = evaluate(preds)
    out["settings"] = {"epochs": args.epochs, "lr": args.lr, "freeze": args.freeze, "pretrained": bool(pre)}
    _print(out)
    if args.out:
        Path(_p(args.out)).parent.mkdir(parents=True, exist_ok=True)
        Path(_p(args.out)).write_text(json.dumps(out, indent=1))


def cmd_final_model(args):
    from .deploy.export import require_validated
    validated = require_validated(_p(args.results) if args.results else None, args.unvalidated)
    import torch
    from .pipeline.final import chosen_setting, train_final
    from .pipeline.store import SimStore
    store = SimStore(_p(args.sim), _p(args.features))
    pre = torch.load(_p(args.pretrained), map_location="cpu") if args.pretrained else None
    card = train_final(store, _subjects_from_store(store), _p(args.assets),
                       chosen_setting(_p(args.results) if args.results else None), args.nn_epochs, pre,
                       validated=validated)
    _print(card)


def cmd_scripted(args):
    from .sim.scripted import evaluate
    rows = []
    for i in range(args.sessions):
        r = evaluate(seed=i, partner=bool(i % 2))
        rows.append({"session": i, "partner": r["partner"], **{f"exit_{k}": v for k, v in r["bed_exit"].items()},
                     **{f"move_{k}": v for k, v in r["enactment"].items()}})
    df = pd.DataFrame(rows)
    print(df.to_string())
    print("all sessions pass o5:", bool(df["exit_pass"].all()))


# ------------------------------------------------------------------ phase 8 and 9-10 helpers
def cmd_chirp(args):
    from .sonar.chirp import make_test_wav
    from .sonar.params import config_for
    print("saved", make_test_wav(_p(args.out), args.minutes, config_for(args.mode), args.volume))


def cmd_phone_check(args):
    from .sonar.phone_check import phone_check
    _print(phone_check(Path(args.wav), _p(args.png)))


def cmd_process(args):
    from .sonar.phone_check import process_recording
    _print(process_recording(Path(args.wav), _p(args.out), args.mode))


def cmd_parity(args):
    from .deploy.parity import write_parity_vectors
    _print(write_parity_vectors(_p(args.out)))


def cmd_export(args):
    from .deploy.export import export_rbd_model, export_sonar_params, require_validated
    assets = _p(args.assets)
    validated = require_validated(_p(args.results), args.unvalidated) if args.results else False
    for p in export_sonar_params(assets):
        print("saved", p)
    if args.results:
        folds = [json.loads(p.read_text()) for p in sorted(_p(args.results).glob("fold*.json"))]
        # the deployed model is refit on all subjects (final-model); this ships the first fold's model
        spec = folds[0]["xgb_gated_model"]
        ex = [f["subject_features"] for f in folds[:8]]
        print("saved", export_rbd_model(spec, assets / "rbd_model.json", ex, validated=validated))
    if args.yamnet:
        from .sonar.voice import fetch_yamnet
        print("saved", fetch_yamnet(assets))


def cmd_power(args):
    from .validation.stats import hanley_mcneil_ci
    _print(hanley_mcneil_ci(args.auc, args.pos, args.neg))


def cmd_bland_altman(args):
    from .validation.stage3 import belt_epoch_rates, load_belt, stage2_analysis
    t, f = load_belt(args.belt)
    _print(stage2_analysis(pd.read_csv(args.phone), belt_epoch_rates(t, f, args.offset)))


def cmd_stage3(args):
    from .validation.stage3 import stage3_analysis
    _print(stage3_analysis(pd.read_csv(args.video), pd.read_csv(args.app), args.quiet_hours))


def cmd_demo(args):
    """synthetic end to end: cohort, simulation, features, splits, stage 1 (gbt), report."""
    base = _p(args.workdir)
    ns = argparse.Namespace
    groups = {"control": 4, "rbd": 6, "plm": 3, "sdb": 2, "nfle": 4, "insomnia": 2}
    cmd_synthetic(ns(groups=json.dumps(groups), seed=1, hours=args.hours, dataset="synthetic", out=base / "psg"))
    cmd_simulate(ns(input=base / "psg", out=base / "sim", features=base / "features", versions=args.versions,
                    donors=None, jobs=args.jobs, mode="adult", cohort=None))
    cmd_sanity(ns(sim=base / "sim", n=0, seed=0, out=base / "sanity.csv"))
    cmd_splits(ns(sim=base / "sim", features=base / "features", out=base / "splits.json", lock=False,
                  note="synthetic demo", cohort=None, repeats=0))
    cmd_splits(ns(sim=None, features=None, out=base / "splits.json", lock=True, note="", cohort=None, repeats=0))
    cmd_stage1(ns(sim=base / "sim", features=base / "features", splits=base / "splits.json", allow_unlocked=False,
                  stager=args.stager, nn_epochs=3, fast=True, nn_extra=False, pretrained=None, folds=None,
                  jobs=args.jobs, out=base / "stage1"))
    cmd_report(ns(results=base / "stage1", synthetic=True, n_boot=500))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="nightecho", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, fn, help_):
        p = sub.add_parser(name, help=help_)
        p.set_defaults(fn=fn)
        return p

    p = add("cap", cmd_cap, "kyle's cap tools: inventory | stages | inspect")
    p.add_argument("rest", nargs=argparse.REMAINDER)
    add("age-sex", cmd_age_sex, "1.4: fetch cap's age and sex sheet into data/metadata")
    for name, fn, h in (("download", cmd_download, "1.1: download cap records (asks first)"),
                        ("preprocess", cmd_preprocess, "1.2-1.6: load, map, align and resample cap nights")):
        p = add(name, fn, h)
        p.add_argument("--records", nargs="*")
        p.add_argument("--groups", default="", help="comma list, e.g. rbd,control")
        if name == "download":
            p.add_argument("--yes", action="store_true")
            p.add_argument("--stream", action="store_true", help="preprocess each night then delete its edf")
        else:
            p.add_argument("--allow-uncalibrated", action="store_true")
    add("cohort", cmd_cohort, "1.4: cohort table with channels, age, sex, include/exclude")
    p = add("legs", cmd_legs, "1.2: evidence that dx/sx channels are tibialis emg (a person decides)")
    p.add_argument("--input", default="data/processed/cap")
    p = add("qc", cmd_qc, "1.5: quality plot per night")
    p.add_argument("--input", default="data/processed/cap")
    p.add_argument("--records", nargs="*")
    p.add_argument("--out", default="reports/qc")
    p = add("datacard", cmd_datacard, "1.8: data card")
    p.add_argument("--input", default="data/processed/cap")
    p.add_argument("--out", default="docs/data-card-generated.md")
    p = add("download-p18", cmd_download_p18, "1.7: stream physionet 2018 pre-training nights (asks first)")
    p.add_argument("--limit", type=int, default=200)
    p.add_argument("--yes", action="store_true")
    p.add_argument("--out", default="data/processed/pretrain")
    p = add("pretrain-prep", cmd_pretrain_prep, "1.7: preprocess physionet 2018 or mesa nights")
    p.add_argument("--p18")
    p.add_argument("--mesa")
    p.add_argument("--limit", type=int, default=200)
    p.add_argument("--out", default="data/processed/pretrain")
    p = add("synthetic", cmd_synthetic, "synthetic psg nights for dry runs")
    p.add_argument("--groups")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--hours", type=float)
    p.add_argument("--dataset", default="synthetic")
    p.add_argument("--out", default="data/processed/synthetic")
    p = add("simulate", cmd_simulate, "2.1-2.8 and 3.1-3.8: simulated sonar nights and their features")
    p.add_argument("--input", default="data/processed/cap")
    p.add_argument("--out", default="data/sim/cap")
    p.add_argument("--features", default="data/features/cap")
    p.add_argument("--versions", type=int, default=3)
    p.add_argument("--donors", help="folder of donor nights for bed partners (default: synthetic donors)")
    p.add_argument("--cohort", help="cohort.csv: simulate only included records and their accepted legs")
    p.add_argument("--mode", default="adult")
    p.add_argument("--jobs", type=int, default=1)
    p = add("sanity", cmd_sanity, "2.7: chain recovers simulated breathing and limb movements")
    p.add_argument("--sim", default="data/sim/cap")
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="reports/sanity.csv")
    p = add("splits", cmd_splits, "7.1: make or lock splits.json")
    p.add_argument("--sim", default="data/sim/cap")
    p.add_argument("--features", default="data/features/cap")
    p.add_argument("--out", default="data/metadata/splits.json")
    p.add_argument("--lock", action="store_true")
    p.add_argument("--note", default="")
    p.add_argument("--repeats", type=int, default=0, help="stage 1b: repeats of stratified 4-fold (0: leave one out)")
    p.add_argument("--cohort", help="take subjects from cohort.csv (include == True) instead of --sim")
    p = add("pretrain", cmd_pretrain, "4.4: pre-train the nn stager on simulated pre-training nights")
    p.add_argument("--sim", default="data/sim/pretrain")
    p.add_argument("--features", default="data/features/pretrain")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--val", type=int, default=20, help="subjects held out to check staging")
    p.add_argument("--out", default="models/stager_pretrained.pt")
    p = add("stage1", cmd_stage1, "4-7: nested leave-one-subject-out benchmark")
    p.add_argument("--sim", default="data/sim/cap")
    p.add_argument("--features", default="data/features/cap")
    p.add_argument("--splits", default="data/metadata/splits.json")
    p.add_argument("--allow-unlocked", action="store_true")
    p.add_argument("--stager", choices=["gbt", "nn"], default="nn")
    p.add_argument("--nn-epochs", type=int, default=15)
    p.add_argument("--nn-extra", action="store_true", help="4.6 extra features")
    p.add_argument("--pretrained")
    p.add_argument("--fast", action="store_true", help="one grid setting (dry runs only)")
    p.add_argument("--folds", help="range like 0-25 to split a run across machines")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--out", default="reports/stage1")
    p = add("stage1b", cmd_stage1b, "stage 1b: rbd-trap fix, repeated stratified 4-fold (docs/analysis_plan_stage1b.md)")
    p.add_argument("--sim", default="data/sim/cap")
    p.add_argument("--features", default="data/features/cap")
    p.add_argument("--splits", default="data/metadata/splits_stage1b.json")
    p.add_argument("--allow-unlocked", action="store_true")
    p.add_argument("--repeats", help="range like 0-4 to split a run across machines")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--out", default="reports/stage1b")
    p = add("report-1b", cmd_report_1b, "stage 1b statistics and results table")
    p.add_argument("--results", default="reports/stage1b")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--n-perm", type=int, default=10000)
    p = add("report", cmd_report, "7.4-7.8: statistics, figure, table, limits")
    p.add_argument("--results", default="reports/stage1")
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--n-boot", type=int, default=2000)
    p = add("staging-check", cmd_staging_check, "exploratory: nn staging on cap sonar with and without pre-training")
    p.add_argument("--sim", default="data/sim/cap")
    p.add_argument("--features", default="data/features/cap")
    p.add_argument("--pretrained")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--freeze", type=int, default=0)
    p.add_argument("--out")
    p = add("final-model", cmd_final_model, "8.7: train the phone's stager and rbd model on everyone and export them")
    p.add_argument("--sim", default="data/sim/cap")
    p.add_argument("--features", default="data/features/cap")
    p.add_argument("--results", help="stage 1 results folder (picks the most chosen nn setting)")
    p.add_argument("--pretrained")
    p.add_argument("--nn-epochs", type=int, default=15)
    p.add_argument("--assets", default="app/src/main/assets")
    p.add_argument("--unvalidated", action="store_true",
                   help="export even though no run met its target (app testing only; the app says so)")
    p = add("scripted", cmd_scripted, "o5 check on simulated scripted bedroom trials")
    p.add_argument("--sessions", type=int, default=6)
    p = add("chirp-wav", cmd_chirp, "8.1: looping chirp wav")
    p.add_argument("--minutes", type=float, default=10)
    p.add_argument("--mode", default="adult")
    p.add_argument("--volume", type=float, default=0.2)
    p.add_argument("--out", default="reports/chirp_10min_48k.wav")
    p = add("phone-check", cmd_phone_check, "8.2: band and direct-path check of a recording")
    p.add_argument("wav")
    p.add_argument("--png", default="reports/phone_check.png")
    p = add("process-recording", cmd_process, "8.3: breathing from a real recording")
    p.add_argument("wav")
    p.add_argument("--mode", default="adult")
    p.add_argument("--out", default="reports/recording")
    p = add("parity", cmd_parity, "8.6: python vectors for the kotlin parity tests")
    p.add_argument("--out", default="app/src/test/resources/parity")
    p = add("export", cmd_export, "8.7: sonar params, rbd model json, yamnet for the app")
    p.add_argument("--assets", default="app/src/main/assets")
    p.add_argument("--results", help="stage 1 results folder; its rbd model is exported only if the run met its target")
    p.add_argument("--unvalidated", action="store_true",
                   help="export the rbd model even though its run missed the target (app testing only)")
    p.add_argument("--yamnet", action="store_true")
    p = add("power", cmd_power, "10.4: hanley-mcneil ci for a planned pilot")
    p.add_argument("--auc", type=float, default=0.85)
    p.add_argument("--pos", type=int, default=30)
    p.add_argument("--neg", type=int, default=30)
    p = add("bland-altman", cmd_bland_altman, "9.4: phone vs belt breathing rate")
    p.add_argument("--phone", required=True)
    p.add_argument("--belt", required=True)
    p.add_argument("--offset", type=float, default=0.0)
    p = add("stage3", cmd_stage3, "9.6: scripted-trial recall, false alarms and delay")
    p.add_argument("--video", required=True)
    p.add_argument("--app", required=True)
    p.add_argument("--quiet-hours", type=float, required=True)
    p = add("demo", cmd_demo, "synthetic end-to-end dry run of phases 2-7")
    p.add_argument("--workdir", default="data/demo")
    p.add_argument("--hours", type=float, default=6.0)
    p.add_argument("--versions", type=int, default=2)
    p.add_argument("--stager", default="gbt")
    p.add_argument("--jobs", type=int, default=2)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
