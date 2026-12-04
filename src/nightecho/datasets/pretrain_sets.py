"""Pre-training sets (step 1.7): PhysioNet 2018 challenge and MESA (NSRR).

PhysioNet 2018: each training record folder holds ``<rec>.hea``,
``<rec>.mat`` (13 channels at 200 hz, including CHEST and ABD) and
``<rec>-arousal.mat`` (matlab v7.3 / hdf5 with data/sleep_stages/*).

MESA: ``mesa-sleep-XXXX.edf`` with Thor, Abdo, Flow and Leg channels, and
``mesa-sleep-XXXX-nsrr.xml`` with ScoredEvent stage annotations. MESA needs
an approved NSRR data request; nothing here downloads it.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from ..cap import edf_header
from . import preprocess
from .edf import read_channels
from .night import EPOCH_S, PsgNight

P18_URL = "https://physionet.org/files/challenge-2018/1.0.0/training"
P18_STAGES = ("wake", "nonrem1", "nonrem2", "nonrem3", "rem")
NSRR_STAGE = {"0": 0, "1": 1, "2": 2, "3": 3, "4": 3, "5": 4}


def p18_records() -> list[str]:
    from urllib.request import urlopen
    with urlopen(f"{P18_URL}/RECORDS", timeout=60) as r:
        return [line.strip().rstrip("/") for line in r.read().decode().splitlines() if line.strip()]


def p18_files(rec: str) -> list[str]:
    return [f"{rec}/{rec}.hea", f"{rec}/{rec}.mat", f"{rec}/{rec}-arousal.mat"]


def p18_size(rec: str) -> int:
    from urllib.request import Request, urlopen
    total = 0
    for name in p18_files(rec):
        with urlopen(Request(f"{P18_URL}/{name}", method="HEAD"), timeout=60) as r:
            total += int(r.headers["Content-Length"])
    return total


def p18_download(rec: str, dest: Path) -> Path:
    from urllib.request import urlopen
    folder = Path(dest) / rec
    folder.mkdir(parents=True, exist_ok=True)
    for name in p18_files(rec):
        out = Path(dest) / name
        if out.exists():
            continue
        tmp = out.with_suffix(out.suffix + ".part")
        with urlopen(f"{P18_URL}/{name}", timeout=120) as r, open(tmp, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        tmp.replace(out)
    return folder


def p18_stages(arousal_mat: Path, fs: float = 200.0) -> np.ndarray:
    import h5py
    with h5py.File(arousal_mat, "r") as f:
        g = f["data"]["sleep_stages"]
        mats = [np.asarray(g[k]).reshape(-1) for k in P18_STAGES]
    n = len(mats[0])
    per = int(EPOCH_S * fs)
    n_ep = n // per
    out = np.full(n_ep, -1, dtype=np.int8)
    for code, m in enumerate(mats):
        frac = m[: n_ep * per].reshape(n_ep, per).mean(axis=1)
        out[frac > 0.5] = code
    return out


def load_p18(folder: Path) -> PsgNight:
    import wfdb
    folder = Path(folder)
    rec = folder.name
    hdr = wfdb.rdheader(str(folder / rec))
    want = [n for n in hdr.sig_name if n.upper() in ("CHEST", "ABD", "AIRFLOW")]
    r = wfdb.rdrecord(str(folder / rec), channel_names=want)
    names = [n.upper() for n in r.sig_name]
    stages = p18_stages(folder / f"{rec}-arousal.mat", r.fs)
    n_ep = len(stages)
    sig = {}
    for std, name in (("thorax", "CHEST"), ("abdomen", "ABD"), ("airflow", "AIRFLOW")):
        if name in names:
            sig[std] = preprocess.respiratory(r.p_signal[:, names.index(name)], r.fs, n_ep)
    return PsgNight(subject_id=f"p18-{rec}", record_id=rec, dataset="physionet2018", diagnosis="pretrain",
                    stages=stages, meta={"note": "no leg emg in this set"}, **sig)


def nsrr_stages(xml_path: Path, n_epochs: int) -> np.ndarray:
    out = np.full(n_epochs, -1, dtype=np.int8)
    root = ET.parse(xml_path).getroot()
    for ev in root.iter("ScoredEvent"):
        etype = (ev.findtext("EventType") or "").lower()
        if not etype.startswith("stages"):
            continue
        code = NSRR_STAGE.get((ev.findtext("EventConcept") or "").split("|")[-1].strip())
        if code is None:
            continue
        start = float(ev.findtext("Start"))
        dur = float(ev.findtext("Duration"))
        a, b = int(round(start / EPOCH_S)), int(round((start + dur) / EPOCH_S))
        out[a: min(b, n_epochs)] = code
    return out


def load_mesa(edf: Path, xml: Path) -> PsgNight:
    header = edf_header(edf)
    labels = {c["label"].strip(): c["label"] for c in header["channels"]}
    want = {"thorax": "Thor", "abdomen": "Abdo", "airflow": "Flow", "tib_left": "Leg"}
    use = {k: labels[v] for k, v in want.items() if v in labels}
    chans, _ = read_channels(Path(edf), list(use.values()), allow_uncalibrated=True)
    n_ep = int(header["data_records"] * header["record_duration_seconds"] // EPOCH_S)
    stages = nsrr_stages(xml, n_ep)
    sig = {}
    for k, lab in use.items():
        ch = chans[lab]
        if k == "tib_left":
            sig[k] = preprocess.emg_envelope(ch.to_microvolts() if ch.calibrated else ch.data, ch.fs, n_ep, ch.rail)
        else:
            sig[k] = preprocess.respiratory(ch.data, ch.fs, n_ep, ch.rail)
    sid = Path(edf).stem
    return PsgNight(subject_id=f"mesa-{sid}", record_id=sid, dataset="mesa", diagnosis="pretrain",
                    stages=stages, **sig)
