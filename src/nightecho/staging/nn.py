"""Main sleep stager (steps 4.2-4.5): 1-d cnn per epoch, bidirectional lstm across epochs.

Input per epoch: 30 s of the 10 hz sonar streams (300 samples x 3 channels:
breathing, motion, valid flag), channels last so the same tensor layout goes
to tensorflow lite on the phone. The night is cut into windows of 120 epochs
(1 hour) with 50% overlap; overlapping logits are averaged.

Normalisation is done per window (median epoch breathing spread, median
motion), so the phone can run the same window ending at the current epoch
every 30 s. Kotlin port of the normalisation: ``StagerInput.kt``.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np

EPOCH_SAMPLES = 300
N_CH = 3
SEQ_LEN = 120
STRIDE = 60


def night_inputs(breath_mm: np.ndarray, motion: np.ndarray, quality: np.ndarray, n_epochs: int) -> np.ndarray:
    """raw (n_epochs, 300, 3) array: breathing mm, motion, valid flag."""
    n = n_epochs * EPOCH_SAMPLES

    def fit(a, fill):
        a = np.asarray(a, dtype=np.float64)[:n]
        return np.concatenate([a, np.full(n - len(a), fill)]) if len(a) < n else a

    b = fit(breath_mm, np.nan)
    m = fit(motion, np.nan)
    q = fit(np.asarray(quality, dtype=float), 0.0)
    v = (np.isfinite(b) & (q > 0)).astype(np.float64)
    out = np.stack([b, m, v], axis=1).reshape(n_epochs, EPOCH_SAMPLES, N_CH)
    return out.astype(np.float32)


def normalize_window(win: np.ndarray) -> np.ndarray:
    """per-window scaling shared with the phone (see module docstring)."""
    w = np.asarray(win, dtype=np.float64)
    b, m, v = w[..., 0], w[..., 1], w[..., 2] > 0.5
    bz = np.where(v, np.nan_to_num(b), 0.0)
    ep_valid = v.mean(axis=1) >= 0.5
    if ep_valid.any():
        sds = np.array([bz[i][v[i]].std() for i in np.where(ep_valid)[0]])
        scale = float(np.median(sds))
    else:
        scale = 1.0
    scale = scale if scale > 1e-6 else 1.0
    bn = np.clip(bz / scale, -10.0, 10.0) * v
    mf = np.isfinite(m)
    mscale = float(np.median(m[mf])) if mf.any() else 1.0
    mscale = mscale if mscale > 1e-9 else 1.0
    mn = np.where(mf, np.log1p(np.maximum(np.nan_to_num(m), 0.0) / mscale), 0.0)
    return np.stack([bn, mn, v.astype(np.float64)], axis=-1).astype(np.float32)


def window_starts(n_epochs: int, seq_len: int = SEQ_LEN, stride: int = STRIDE) -> list[int]:
    if n_epochs <= seq_len:
        return [0]
    starts = list(range(0, n_epochs - seq_len + 1, stride))
    if starts[-1] != n_epochs - seq_len:
        starts.append(n_epochs - seq_len)
    return starts


def cut_window(sig: np.ndarray, start: int, seq_len: int = SEQ_LEN, extra: np.ndarray | None = None):
    n = len(sig)
    x = np.zeros((seq_len, EPOCH_SAMPLES, N_CH), dtype=np.float32)
    take = min(seq_len, n - start)
    x[:take] = sig[start: start + take]
    x[take:, :, 0] = np.nan
    x[take:, :, 1] = np.nan
    x = normalize_window(x)
    e = None
    if extra is not None:
        e = np.zeros((seq_len, extra.shape[1]), dtype=np.float32)
        e[:take] = np.nan_to_num(extra[start: start + take])
    return x, e, take


@dataclass
class NnConfig:
    seq_len: int = SEQ_LEN
    stride: int = STRIDE
    lr: float = 1e-3
    epochs: int = 15
    batch: int = 16
    weight_decay: float = 1e-4
    freeze: int = 0
    emb: int = 64
    hidden: int = 32
    dropout: float = 0.2
    seed: int = 0
    extra_cols: tuple = field(default_factory=tuple)
    device: str = "auto"


def _torch():
    import torch
    return torch


def build_model(cfg: NnConfig, n_extra: int = 0):
    torch = _torch()
    nn = torch.nn

    class Stager(nn.Module):
        def __init__(self):
            super().__init__()
            self.cnn = nn.Sequential(
                nn.Conv1d(N_CH, 16, 7, padding=3), nn.ReLU(), nn.MaxPool1d(4),
                nn.Conv1d(16, 32, 5, padding=2), nn.ReLU(), nn.MaxPool1d(4),
                nn.Conv1d(32, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool1d(1),
            )
            self.fuse = nn.Sequential(nn.Linear(32 + n_extra, cfg.emb), nn.ReLU(), nn.Dropout(cfg.dropout))
            self.lstm = nn.LSTM(cfg.emb, cfg.hidden, batch_first=True, bidirectional=True)
            self.head = nn.Linear(2 * cfg.hidden, 3)
            self.n_extra = n_extra

        def embed(self, x):
            b, l, t, c = x.shape
            z = self.cnn(x.reshape(b * l, t, c).permute(0, 2, 1)).reshape(b, l, 32)
            return z

        def forward(self, x, extra=None):
            z = self.embed(x)
            if self.n_extra:
                z = torch.cat([z, extra], dim=-1)
            h, _ = self.lstm(self.fuse(z))
            return self.head(h)

    return Stager()


def apply_freeze(model, level: int) -> None:
    """level 0 trains everything, 1 freezes the cnn, 2 also freezes the fusion layer."""
    groups = [model.cnn, model.fuse][:level]
    for g in groups:
        for p in g.parameters():
            p.requires_grad = False


class NnStager:
    def __init__(self, cfg: NnConfig | None = None):
        self.cfg = cfg or NnConfig()
        self.model = None
        self.n_extra = len(self.cfg.extra_cols)

    def _device(self):
        torch = _torch()
        if self.cfg.device != "auto":
            return torch.device(self.cfg.device)
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def init(self, pretrained_state: dict | None = None) -> "NnStager":
        torch = _torch()
        torch.manual_seed(self.cfg.seed)
        self.model = build_model(self.cfg, self.n_extra)
        if pretrained_state is not None:
            self.model.load_state_dict(pretrained_state)
        return self

    def state_dict(self) -> dict:
        return {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}

    def fit(self, nights: list[tuple[np.ndarray, np.ndarray, np.ndarray | None]],
            pretrained_state: dict | None = None, verbose: bool = False) -> "NnStager":
        """nights: list of (signals (n_ep,300,3), targets (n_ep,), extra (n_ep,f) or none)."""
        torch = _torch()
        cfg = self.cfg
        if self.model is None:
            self.init(pretrained_state)
        apply_freeze(self.model, cfg.freeze)
        dev = self._device()
        model = self.model.to(dev)
        rng = np.random.default_rng(cfg.seed)
        index = [(i, s) for i, (sig, y, _) in enumerate(nights) for s in window_starts(len(sig), cfg.seq_len, cfg.stride)]
        ys = np.concatenate([y for _, y, _ in nights])
        counts = np.bincount(ys[ys >= 0], minlength=3).astype(float)
        counts[counts == 0] = 1.0
        w = torch.tensor(counts.sum() / (3 * counts), dtype=torch.float32, device=dev)
        loss_fn = torch.nn.CrossEntropyLoss(weight=w, ignore_index=-1)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
        import time
        t0 = time.time()
        for ep in range(cfg.epochs):
            model.train()
            order = rng.permutation(len(index))
            total, steps = 0.0, 0
            for b0 in range(0, len(order), cfg.batch):
                xs, es, ts = [], [], []
                for k in order[b0: b0 + cfg.batch]:
                    i, s = index[k]
                    sig, y, ex = nights[i]
                    x, e, take = cut_window(sig, s, cfg.seq_len, ex)
                    t = np.full(cfg.seq_len, -1, dtype=np.int64)
                    t[:take] = y[s: s + take]
                    xs.append(x)
                    ts.append(t)
                    es.append(e if e is not None else np.zeros((cfg.seq_len, 0), np.float32))
                x = torch.from_numpy(np.stack(xs)).to(dev)
                t = torch.from_numpy(np.stack(ts)).to(dev)
                e = torch.from_numpy(np.stack(es)).to(dev)
                out = model(x, e)
                loss = loss_fn(out.reshape(-1, 3), t.reshape(-1))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 5.0)
                opt.step()
                total += float(loss.detach())
                steps += 1
            if verbose:
                print(f"epoch {ep + 1}/{cfg.epochs} loss {total / max(steps, 1):.4f} ({time.time() - t0:.0f} s)", flush=True)
        self.model = model.cpu()
        return self

    def logits(self, sig: np.ndarray, extra: np.ndarray | None = None) -> np.ndarray:
        torch = _torch()
        cfg = self.cfg
        model = self.model.eval()
        n = len(sig)
        acc = np.zeros((n, 3))
        cnt = np.zeros(n)
        with torch.no_grad():
            for s in window_starts(n, cfg.seq_len, cfg.stride):
                x, e, take = cut_window(sig, s, cfg.seq_len, extra)
                e = e if e is not None else np.zeros((cfg.seq_len, 0), np.float32)
                out = model(torch.from_numpy(x[None]), torch.from_numpy(e[None]))[0].numpy()
                acc[s: s + take] += out[:take]
                cnt[s: s + take] += 1
        return acc / np.maximum(cnt, 1)[:, None]

    def config_dict(self) -> dict:
        d = asdict(self.cfg)
        d["extra_cols"] = list(self.cfg.extra_cols)
        return d


def param_grid(lrs=(1e-3, 3e-4, 1e-4), freezes=(0, 1, 2)) -> list[dict]:
    """step 4.5 inner grid: 3 learning rates x 3 freeze depths."""
    return [{"lr": lr, "freeze": fz} for lr in lrs for fz in freezes]


def count_fits(n_outer: int, n_configs: int = 9, n_inner: int = 4) -> int:
    return n_outer * n_configs * n_inner


assert count_fits(103) == 3708
_ = math
