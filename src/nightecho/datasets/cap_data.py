"""CAP sleep database: download (1.1), one-call night loading (1.2-1.3, 1.6) and cohort table (1.4).

Builds on Kyle's tools: ``cap.read_stages``, ``cap.edf_header`` and
``prep.channel_map``. The label grid comes from ``aligned_grid`` below, which
also handles hypnograms off the 30 s grid. Channel labels that
Kyle left unmapped on purpose (generic DX1-DX2 / SX1-SX2 pairs) are only
used after a person records the decision in
``data/metadata/channel_overrides.csv``.
"""

from __future__ import annotations

import csv
import hashlib
from datetime import datetime
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from ..cap import GROUPS, ROOT, edf_header, read_stages
from ..prep import channel_map
from . import preprocess
from .edf import read_channels
from .night import STAGE_CODES, PsgNight

BASE_URL = "https://physionet.org/files/capslpdb/1.0.0"
META = ROOT / "data/metadata"
RAW = ROOT / "data/raw/cap"
PROCESSED = ROOT / "data/processed/cap"
PREFIX_DIAG = {p: d for p, (_, d) in GROUPS.items()}


def diagnosis_of(record: str) -> str:
    prefix = record.rstrip("0123456789")
    return PREFIX_DIAG[prefix]


# ---------------------------------------------------------------- demographics (1.4)
def normalise_id(raw: str) -> str:
    """the published sheet has typos (sbd1, rdb11, trailing spaces)."""
    s = str(raw).strip().lower()
    for bad, good in (("sbd", "sdb"), ("rdb", "rbd")):
        if s.startswith(bad):
            s = good + s[len(bad):]
    return s


def read_age_sex(path: Path) -> pd.DataFrame:
    if Path(path).suffix == ".csv":
        return pd.read_csv(path)
    from openpyxl import load_workbook
    ws = load_workbook(path, read_only=True).active
    rows = [{"record_id": normalise_id(r[0]), "sex": str(r[1]).strip().upper(), "age": float(r[2])}
            for r in ws.iter_rows(values_only=True) if r and r[0]]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- channels (1.2)
def overrides(path: Path = META / "channel_overrides.csv") -> dict[str, dict[str, str]]:
    """record -> {standard name: edf label}, from rows a person has verified."""
    out: dict[str, dict[str, str]] = {}
    if not Path(path).exists():
        return out
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if row.get("verified_by", "").strip():
                out.setdefault(row["record_id"], {})[row["standard_name"]] = row["label"]
    return out


def resolve_channels(record: str, channels: list[dict]) -> tuple[dict[str, str], list[str]]:
    mapped = channel_map(channels)
    mapped.update(overrides().get(record, {}))
    labels = {c["label"] for c in channels}
    mapped = {k: v for k, v in mapped.items() if v in labels}
    missing = sorted({"thorax", "abdomen", "airflow", "tib_left", "tib_right"} - set(mapped))
    return mapped, missing


# ---------------------------------------------------------------- download (1.1)
def checksums(raw: Path = RAW) -> dict[str, str]:
    path = raw / "SHA256SUMS.txt"
    if not path.exists():
        raw.mkdir(parents=True, exist_ok=True)
        def get():
            with urlopen(f"{BASE_URL}/SHA256SUMS.txt", timeout=60) as r:
                return r.read()
        path.write_bytes(retry(get))
    out = {}
    for line in path.read_text().splitlines():
        if line.strip():
            h, name = line.split(maxsplit=1)
            out[name.strip()] = h
    return out


def retry(fn, tries: int = 6, wait_s: float = 5.0):
    """run fn, retrying network errors with growing waits (physionet times out now and then)."""
    import time
    from urllib.error import URLError
    for k in range(tries):
        try:
            return fn()
        except (URLError, TimeoutError, ConnectionError, OSError) as e:
            if k == tries - 1:
                raise
            print(f"network error ({e}); retrying in {wait_s * (k + 1):.0f} s", flush=True)
            time.sleep(wait_s * (k + 1))


def remote_size(name: str) -> int:
    def head():
        with urlopen(Request(f"{BASE_URL}/{name}", method="HEAD"), timeout=60) as r:
            return int(r.headers["Content-Length"])
    return retry(head)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(name: str, raw: Path = RAW, expected_sha: str | None = None) -> Path:
    raw.mkdir(parents=True, exist_ok=True)
    dest = raw / name
    if dest.exists() and (expected_sha is None or sha256(dest) == expected_sha):
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")

    def get():
        with urlopen(f"{BASE_URL}/{name}", timeout=120) as r, open(tmp, "wb") as f:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
    retry(get)
    if expected_sha is not None and sha256(tmp) != expected_sha:
        tmp.unlink()
        raise ValueError(f"checksum mismatch for {name}")
    tmp.replace(dest)
    return dest


# ---------------------------------------------------------------- one night (1.2, 1.3, 1.6)
def _norm(label: str) -> str:
    return "".join(c for c in label.lower() if c.isalnum())


# unverified leg candidates: sx = sinistra (left), dx = destra (right); single
# electrodes (dx1, dx2) form a bipolar derivation
CANDIDATE_LEGS = {"tib_left": [("sx1sx2",), ("tibsin",), ("sx1", "sx2")],
                  "tib_right": [("dx1dx2",), ("dx1", "dx2")]}


def candidate_legs(channels: list[dict]) -> dict[str, tuple[str, ...]]:
    by = {_norm(c["label"]): c["label"] for c in channels}
    out = {}
    for side, options in CANDIDATE_LEGS.items():
        for opt in options:
            if all(o in by for o in opt):
                out[side] = tuple(by[o] for o in opt)
                break
    return out


def _find(channels: list[dict], names: tuple[str, ...]) -> tuple[str, ...] | None:
    by = {_norm(c["label"]): c["label"] for c in channels}
    for n in names:
        if n in by:
            return (by[n],)
    if "emg1" in by and "emg2" in by and "emg1emg2" in names:
        return (by["emg1"], by["emg2"])
    return None


def aligned_grid(stages: list[dict], header: dict) -> tuple[list[dict], float, int]:
    """30 s label grid that follows the hypnogram, not the edf clock.

    kyle's aligned_epochs starts the grid at edf time zero and wraps the clock
    offset into 0-24 h. two cap records break that: ins3 starts scoring 10 s off
    the 30 s grid (every epoch straddles two scored epochs) and rbd14 starts
    scoring 30 s before the edf does (wrapped to almost 24 h). here the offset
    is signed and the grid starts at its 30 s phase; the signals are trimmed by
    the same phase so epoch k still covers samples k*300 to (k+1)*300.
    """
    start = datetime.strptime(header["recording_time"], "%H.%M.%S")
    first = datetime.strptime(stages[0]["clock_time"], "%H:%M:%S")
    offset = (first - start).total_seconds() % 86400
    if offset > 43200:
        offset -= 86400
    phase = int(offset % 30)
    origin = stages[0]["onset_seconds"]
    intervals = [(r["onset_seconds"] - origin + offset, r["onset_seconds"] - origin + offset + r["duration_seconds"],
                  r["stage"]) for r in stages]
    duration = header["data_records"] * header["record_duration_seconds"]
    epochs = []
    onset = phase
    while onset + 30 <= duration:
        hits = [(a, b, st) for a, b, st in intervals if a < onset + 30 and b > onset]
        stage = "unknown"
        if len(hits) == 1 and hits[0][0] <= onset and hits[0][1] >= onset + 30:
            stage = hits[0][2]
        epochs.append({"onset_seconds": onset, "duration_seconds": 30, "stage": stage})
        onset += 30
    return epochs, offset, phase


def load_night(record: str, raw: Path = RAW, age_sex: pd.DataFrame | None = None,
               allow_uncalibrated: bool = False, use_candidate_legs: bool = False) -> PsgNight:
    """read the edf, map channels, align 30 s labels (r&k to aasm), preprocess to 10 hz.

    with use_candidate_legs, unverified dx/sx leg channels are preprocessed too and
    marked unverified in meta; the cohort table only counts them after a person
    records the decision in channel_overrides.csv.
    """
    from . import evidence
    edf = raw / f"{record}.edf"
    header = edf_header(edf)
    channels = header["channels"]
    mapped, missing = resolve_channels(record, channels)
    sources: dict[str, tuple[str, ...]] = {k: (v,) for k, v in mapped.items()}
    verified = {k: True for k in mapped}
    if use_candidate_legs:
        for side, labs in candidate_legs(channels).items():
            if side not in sources:
                sources[side] = labs
                verified[side] = False
    chin = _find(channels, ("emg1emg2", "chin1chin2", "emgemg"))
    eeg = _find(channels, ("c4a1", "c3a2", "f4c4"))
    want = sorted({l for labs in list(sources.values()) + [chin or (), eeg or ()] for l in labs})
    chans, _ = read_channels(edf, want, allow_uncalibrated=True)
    epochs, offset, phase = aligned_grid(read_stages(raw / f"{record}.txt"), header)
    stages = np.array([STAGE_CODES[e["stage"]] for e in epochs], dtype=np.int8)
    n_ep = len(stages)

    def combined(labs):
        a = chans[labs[0]]
        cut = int(round(phase * a.fs))
        if len(labs) == 1:
            return a.data[cut:], a.rail[cut:], a.fs, a.unit, a.calibrated, a.step
        b = chans[labs[1]]
        if a.fs != b.fs or a.unit != b.unit:
            raise ValueError(f"{record}: electrodes {labs} differ in rate or unit")
        return (a.data - b.data)[cut:], (a.rail | b.rail)[cut:], a.fs, a.unit, a.calibrated and b.calibrated, a.step

    sig, qc, units, calib, raw_legs, leg_fs = {}, {}, {}, {}, {}, {}
    for name, labs in sources.items():
        data, rail, fs, unit, ok, step = combined(labs)
        units[name], calib[name] = unit, ok
        # respiratory signals are z-scored later, so only the legs need a valid microvolt scale
        if not ok and not allow_uncalibrated and name in ("tib_left", "tib_right"):
            qc[f"{name}_calibrated"] = False
            continue
        qc[f"{name}_calibrated"] = ok
        qc[f"{name}_rail_epoch_frac"], qc[f"{name}_flat_epoch_frac"] = evidence.epoch_fractions(rail, data, fs, n_ep)
        if name in ("tib_left", "tib_right"):
            uv = data * {"uv": 1.0, "mv": 1e3, "v": 1e6}.get(unit.strip().lower().replace("µ", "u"), np.nan) if ok else data
            raw_legs[name], leg_fs[name] = uv, fs
            sig[name] = preprocess.emg_envelope(uv, fs, n_ep, rail)
        else:
            if name == "thorax":
                qc["thorax_p2p_counts"] = evidence.quantisation_counts(data, step, fs, n_ep)
            sig[name] = preprocess.respiratory(data, fs, n_ep, rail)
    qc["chest_abdomen_agreement"] = evidence.chest_abdomen_agreement(sig.get("thorax"), sig.get("abdomen"))
    leg_ev = {}
    if raw_legs:
        c = combined(chin) if chin else None
        e = combined(eeg) if eeg else None
        leg_ev = evidence.leg_evidence(raw_legs, leg_fs, c[0] if c else None, c[2] if c else None,
                                       e[0] if e else None, e[2] if e else None)
    start = datetime.strptime(header["recording_time"], "%H.%M.%S")
    age = sex = None
    if age_sex is not None:
        hit = age_sex[age_sex["record_id"] == record]
        if len(hit):
            age, sex = float(hit["age"].iloc[0]), str(hit["sex"].iloc[0])
    return PsgNight(
        subject_id=record, record_id=record, dataset="cap", diagnosis=diagnosis_of(record), stages=stages,
        start_clock_s=float(start.hour * 3600 + start.minute * 60 + start.second + phase),
        age=float("nan") if age is None else age, sex=sex or "",
        meta={"missing_channels": missing, "channel_sources": {k: list(v) for k, v in sources.items()},
              "verified": verified, "annotation_offset_s": offset, "grid_phase_s": phase, "units": units, "calibrated": calib,
              "qc": qc, "leg_evidence": leg_ev},
        **sig,
    )


# ---------------------------------------------------------------- cohort (1.4)
# quality rules fixed before any stage 1 run (also stated in docs/analysis_plan.md)
QC_RULES = {"rail_epoch_max": 0.2, "thorax_counts_min": 10.0, "agreement_min": 0.5, "clean_scored_hours_min": 4.0}


def _usable_legs(rec: str, meta: dict) -> list[str]:
    ov = overrides().get(rec, {})
    qc = meta.get("qc", {})
    out = []
    for side in ("tib_left", "tib_right"):
        if side not in meta.get("channel_sources", {}):
            continue
        if not (meta.get("verified", {}).get(side) or side in ov):
            continue
        if not qc.get(f"{side}_calibrated", False):
            continue
        if qc.get(f"{side}_rail_epoch_frac", 1.0) > QC_RULES["rail_epoch_max"]:
            continue
        out.append(side)
    return out


def cohort_table(audit_csv: Path = META / "channel_audit.csv", age_sex: pd.DataFrame | None = None,
                 qc_csv: Path = META / "qc_decisions.csv", processed: Path = PROCESSED) -> pd.DataFrame:
    """record id, diagnosis, age, sex, channels used, include/exclude and every reason."""
    audit = pd.read_csv(audit_csv)
    decisions = pd.read_csv(qc_csv) if Path(qc_csv).exists() else pd.DataFrame(columns=["record_id", "decision", "reason"])
    rows = []
    for _, r in audit.iterrows():
        rec = r["record_id"]
        reasons = []
        npz = Path(processed) / f"{rec}.npz"
        row = {"record_id": rec, "subject_id": rec, "diagnosis": r["diagnosis"], "preprocessed": npz.exists()}
        if r["diagnosis"] == "narcolepsy":
            reasons.append("narcolepsy protocol exclusion")
        if npz.exists():
            night = PsgNight.load(npz)
            meta, qc = night.meta, night.meta.get("qc", {})
            legs = _usable_legs(rec, meta)
            clean_h = float("nan")
            if night.thorax is not None:
                ep = night.thorax[: night.n_epochs * 300].reshape(night.n_epochs, 300)
                clean_h = float(((night.stages >= 0) & ~np.isnan(ep).any(axis=1)).sum() / 120.0)
            row.update({"legs_used": ";".join(legs), "clean_scored_hours": clean_h,
                        "thorax_rail_epoch_frac": qc.get("thorax_rail_epoch_frac"),
                        "thorax_p2p_counts": qc.get("thorax_p2p_counts"),
                        "chest_abdomen_agreement": qc.get("chest_abdomen_agreement"),
                        "scored_epochs": int((night.stages >= 0).sum())})
            if night.thorax is None:
                reasons.append("no chest belt")
            else:
                # clipped epochs are masked as not recorded; the night needs 4 h of clean scored data
                if not clean_h >= QC_RULES["clean_scored_hours_min"]:
                    reasons.append(f"only {clean_h:.1f} h of scored epochs with an unclipped chest belt")
                if qc.get("thorax_p2p_counts", np.inf) < QC_RULES["thorax_counts_min"]:
                    reasons.append("breaths span <10 digital counts")
                agr = qc.get("chest_abdomen_agreement")
                if agr is not None and np.isfinite(agr) and agr < QC_RULES["agreement_min"]:
                    reasons.append(f"chest and abdomen disagree (median r {agr:.2f})")
            if not legs:
                cand = [s for s in ("tib_left", "tib_right") if s in meta.get("channel_sources", {})]
                reasons.append("leg emg not verified" if cand and not any(meta.get("verified", {}).get(s) for s in cand)
                               and not overrides().get(rec) else "no usable leg emg")
        else:
            chans = [{"label": c.strip()} for c in str(r["channels"]).split("|")]
            mapped, _ = resolve_channels(rec, chans)
            row["legs_used"] = ""
            if r["diagnosis"] != "narcolepsy":
                reasons.append("not downloaded" if "thorax" in mapped else "no labelled chest belt")
        hit = decisions[decisions["record_id"] == rec]
        for _, d in hit.iterrows():
            if str(d["decision"]).lower() == "exclude":
                reasons.append(f"review: {d['reason']}")
        row["include"] = not reasons
        row["exclusion_reason"] = "; ".join(reasons)
        if age_sex is not None:
            a = age_sex[age_sex["record_id"] == rec]
            row["age"] = float(a["age"].iloc[0]) if len(a) else np.nan
            row["sex"] = str(a["sex"].iloc[0]) if len(a) else ""
        rows.append(row)
    return pd.DataFrame(rows)
