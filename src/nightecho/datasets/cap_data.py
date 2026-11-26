"""CAP sleep database: download (1.1), one-call night loading (1.2-1.3, 1.6) and cohort table (1.4).

Builds on Kyle's tools: ``cap.read_stages``, ``cap.edf_header``,
``prep.channel_map`` and ``prep.aligned_epochs``. Channel labels that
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
from ..prep import aligned_epochs, channel_map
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
        with urlopen(f"{BASE_URL}/SHA256SUMS.txt", timeout=60) as r:
            path.write_bytes(r.read())
    out = {}
    for line in path.read_text().splitlines():
        if line.strip():
            h, name = line.split(maxsplit=1)
            out[name.strip()] = h
    return out


def remote_size(name: str) -> int:
    req = Request(f"{BASE_URL}/{name}", method="HEAD")
    with urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Length"])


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
    with urlopen(f"{BASE_URL}/{name}", timeout=120) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    if expected_sha is not None and sha256(tmp) != expected_sha:
        tmp.unlink()
        raise ValueError(f"checksum mismatch for {name}")
    tmp.replace(dest)
    return dest


# ---------------------------------------------------------------- one night (1.2, 1.3, 1.6)
def load_night(record: str, raw: Path = RAW, age_sex: pd.DataFrame | None = None,
               allow_uncalibrated: bool = False) -> PsgNight:
    """read the edf, map channels, align 30 s labels (r&k to aasm), preprocess to 10 hz."""
    edf = raw / f"{record}.edf"
    header = edf_header(edf)
    mapped, missing = resolve_channels(record, header["channels"])
    chans, _ = read_channels(edf, list(mapped.values()), allow_uncalibrated)
    epochs, offset = aligned_epochs(read_stages(raw / f"{record}.txt"), header)
    stages = np.array([STAGE_CODES[e["stage"]] for e in epochs], dtype=np.int8)
    n_ep = len(stages)
    sig = {}
    for name, label in mapped.items():
        ch = chans[label]
        if name in ("tib_left", "tib_right"):
            uv = ch.to_microvolts() if ch.calibrated else ch.data
            sig[name] = preprocess.emg_envelope(uv, ch.fs, n_ep, ch.rail)
        else:
            sig[name] = preprocess.respiratory(ch.data, ch.fs, n_ep, ch.rail)
    start = datetime.strptime(header["recording_time"], "%H.%M.%S")
    age = sex = None
    if age_sex is not None:
        hit = age_sex[age_sex["record_id"] == record]
        if len(hit):
            age, sex = float(hit["age"].iloc[0]), str(hit["sex"].iloc[0])
    return PsgNight(
        subject_id=record, record_id=record, dataset="cap", diagnosis=diagnosis_of(record), stages=stages,
        start_clock_s=float(start.hour * 3600 + start.minute * 60 + start.second),
        age=float("nan") if age is None else age, sex=sex or "",
        meta={"missing_channels": missing, "channel_mapping": mapped, "annotation_offset_s": offset,
              "units": {k: chans[v].unit for k, v in mapped.items()},
              "calibrated": {k: chans[v].calibrated for k, v in mapped.items()}},
        **sig,
    )


# ---------------------------------------------------------------- cohort (1.4)
def cohort_table(audit_csv: Path = META / "channel_audit.csv", age_sex: pd.DataFrame | None = None,
                 qc_csv: Path = META / "qc_decisions.csv") -> pd.DataFrame:
    """record id, diagnosis, age, sex, channels present, include/exclude and the reason."""
    audit = pd.read_csv(audit_csv)
    ov = overrides()
    qc = pd.read_csv(qc_csv) if Path(qc_csv).exists() else pd.DataFrame(columns=["record_id", "decision", "reason"])
    qc = qc.set_index("record_id")
    rows = []
    for _, r in audit.iterrows():
        rec = r["record_id"]
        chans = [{"label": c.strip()} for c in str(r["channels"]).split("|")]
        mapped, missing = resolve_channels(rec, chans)
        reasons = []
        if r["diagnosis"] == "narcolepsy":
            reasons.append("narcolepsy protocol exclusion")
        if "thorax" not in mapped:
            reasons.append("no verified chest belt")
        if not ({"tib_left", "tib_right"} & set(mapped)):
            reasons.append("no verified leg emg")
        if rec in qc.index and str(qc.loc[rec, "decision"]).lower() == "exclude":
            reasons.append(f"qc: {qc.loc[rec, 'reason']}")
        row = {"record_id": rec, "subject_id": rec, "diagnosis": r["diagnosis"],
               "channels_present": ";".join(sorted(mapped)), "missing": ";".join(missing),
               "overrides_used": ";".join(sorted(ov.get(rec, {}))),
               "include": not reasons, "exclusion_reason": "; ".join(reasons)}
        if age_sex is not None:
            hit = age_sex[age_sex["record_id"] == rec]
            row["age"] = float(hit["age"].iloc[0]) if len(hit) else np.nan
            row["sex"] = str(hit["sex"].iloc[0]) if len(hit) else ""
        rows.append(row)
    return pd.DataFrame(rows)
