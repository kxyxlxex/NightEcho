"""Fast numpy reader for selected EDF channels.

Uses Kyle's header parser (``nightecho.cap.edf_header``) and the same
calibration rules as ``nightecho.waveform.load_night``, but decodes whole
channels with numpy instead of one sample at a time, so full nights at
200-512 hz load in seconds.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np

from ..cap import edf_header


@dataclass
class Channel:
    label: str
    unit: str
    fs: float
    data: np.ndarray
    calibrated: bool
    rail: np.ndarray
    step: float = 1.0

    def to_microvolts(self) -> np.ndarray:
        u = self.unit.strip().lower().replace("µ", "u")
        scale = {"uv": 1.0, "mv": 1e3, "v": 1e6}.get(u)
        if scale is None:
            raise ValueError(f"{self.label}: cannot convert unit {self.unit!r} to microvolts")
        return self.data * scale


def read_channels(path: Path, labels: list[str], allow_uncalibrated: bool = False) -> tuple[dict, dict]:
    path = Path(path)
    header = edf_header(path)
    chans = header["channels"]
    with path.open("rb") as f:
        fixed = f.read(256)
    if fixed[:8].strip() != b"0" or fixed[192:197] == b"EDF+D":
        raise ValueError("expected a continuous 16-bit EDF")
    header_bytes = int(fixed[184:192])
    duration = Fraction(fixed[244:252].decode("ascii").strip())
    counts = [round(c["sample_rate_hz"] * duration) for c in chans]
    n_rec = header["data_records"]
    stride = sum(counts)
    if path.stat().st_size != header_bytes + 2 * stride * n_rec:
        raise ValueError("EDF file size does not match its header")
    raw = np.memmap(path, dtype="<i2", mode="r", offset=header_bytes, shape=(n_rec, stride))
    offsets = np.concatenate([[0], np.cumsum(counts)])
    by_label = {c["label"]: i for i, c in enumerate(chans)}
    out = {}
    for label in labels:
        i = by_label[label]
        c = chans[i]
        dig = np.asarray(raw[:, offsets[i]: offsets[i + 1]]).reshape(-1).astype(np.float64)
        lo, hi = float(c["physical_min"]), float(c["physical_max"])
        dmin, dmax = int(c["digital_min"]), int(c["digital_max"])
        ok = np.isfinite(lo) and np.isfinite(hi) and lo < hi and -32768 <= dmin < dmax <= 32767
        unit = c["unit"]
        if not ok:
            if not allow_uncalibrated:
                raise ValueError(f"invalid EDF calibration for {label}")
            lo, hi, dmin, dmax, unit = -32768.0, 32767.0, -32768, 32767, "digital counts"
        # saturation happens at the 16-bit storage limits. many cap headers declare a
        # narrower digital range (for example +-3276) while storing the full range with
        # the same scale, so values past the declared range are not clipping
        rail = (dig <= -32768) | (dig >= 32767)
        data = lo + (dig - dmin) * (hi - lo) / (dmax - dmin)
        out[label] = Channel(label, unit, float(counts[i] / duration), data, ok, rail, (hi - lo) / (dmax - dmin))
    return out, header
