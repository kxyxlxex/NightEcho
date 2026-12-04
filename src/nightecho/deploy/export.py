"""Export models and parameters to the phone (step 8.7).

* sonar parameters (filter taps, chirp, constants) for every mode,
* the sleep stager as tensorflow lite with int8 weights: the pytorch weights
  are copied into an identical keras network, converted, and checked against
  pytorch on real windows before the file is accepted,
* the rbd classifier as json (tflite has no tree ensembles; the json is
  evaluated exactly by ``RbdModel.kt`` and ``JsonModel`` in python).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from ..sonar.params import ADULT, NARROW, PEDIATRIC, export_params
from ..staging.nn import EPOCH_SAMPLES, N_CH, NnConfig


def export_sonar_params(assets: Path) -> list[Path]:
    out = []
    for cfg in (ADULT, PEDIATRIC, NARROW):
        p = Path(assets) / f"sonar_params_{cfg.mode}.json"
        export_params(cfg, p)
        out.append(p)
    return out


def keras_mirror(cfg: NnConfig, n_extra: int = 0):
    """the same network in keras with fixed shapes: signals [1, l, 300, 3] -> logits [1, l, 3].

    each epoch's 1-d convolution is a 2-d convolution with a (1, k) kernel over
    the [epochs, samples] plane, which keeps every op a plain tflite builtin.
    """
    import tensorflow as tf
    L = tf.keras.layers
    sig = tf.keras.Input(shape=(cfg.seq_len, EPOCH_SAMPLES, N_CH), batch_size=1, name="signals")
    x = L.Conv2D(16, (1, 7), padding="same", activation="relu", name="c1")(sig)
    x = L.MaxPooling2D((1, 4))(x)
    x = L.Conv2D(32, (1, 5), padding="same", activation="relu", name="c2")(x)
    x = L.MaxPooling2D((1, 4))(x)
    x = L.Conv2D(32, (1, 3), padding="same", activation="relu", name="c3")(x)
    width = ((EPOCH_SAMPLES // 4) // 4)
    x = L.AveragePooling2D((1, width))(x)
    x = L.Reshape((cfg.seq_len, 32))(x)
    inputs = [sig]
    if n_extra:
        ex = tf.keras.Input(shape=(cfg.seq_len, n_extra), batch_size=1, name="extra")
        x = L.Concatenate(axis=-1)([x, ex])
        inputs.append(ex)
    x = L.Dense(cfg.emb, activation="relu", name="fuse")(x)
    x = L.Bidirectional(L.LSTM(cfg.hidden, return_sequences=True), name="bilstm")(x)
    out = L.Dense(3, name="head")(x)
    return tf.keras.Model(inputs, out)


def copy_weights(state: dict, km) -> None:
    def t(name):
        return state[name].detach().cpu().numpy() if hasattr(state[name], "detach") else np.asarray(state[name])

    for i, name in ((0, "c1"), (3, "c2"), (6, "c3")):
        km.get_layer(name).set_weights([t(f"cnn.{i}.weight").transpose(2, 1, 0)[None], t(f"cnn.{i}.bias")])
    km.get_layer("fuse").set_weights([t("fuse.0.weight").T, t("fuse.0.bias")])
    bi = km.get_layer("bilstm")
    for layer, suf in ((bi.forward_layer, ""), (bi.backward_layer, "_reverse")):
        layer.set_weights([t(f"lstm.weight_ih_l0{suf}").T, t(f"lstm.weight_hh_l0{suf}").T,
                           t(f"lstm.bias_ih_l0{suf}") + t(f"lstm.bias_hh_l0{suf}")])
    km.get_layer("head").set_weights([t("head.weight").T, t("head.bias")])


def export_stager_tflite(stager, windows: list[np.ndarray], out: Path, int8: bool = True) -> dict:
    """convert in a tensorflow-only subprocess, then compare tflite with pytorch here."""
    import subprocess
    import sys
    import tempfile
    import torch
    cfg = stager.cfg
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as d:
        wd = Path(d)
        np.savez(wd / "weights.npz", **{k: v.detach().cpu().numpy() for k, v in stager.state_dict().items()})
        np.save(wd / "windows.npy", np.stack(windows).astype(np.float32))
        (wd / "job.json").write_text(json.dumps({"seq_len": cfg.seq_len, "emb": cfg.emb, "hidden": cfg.hidden,
                                                 "n_extra": stager.n_extra, "int8": int8, "out": str(out.resolve())}))
        env = {**os.environ, "TF_CPP_MIN_LOG_LEVEL": "2", "CUDA_VISIBLE_DEVICES": "-1"}
        r = subprocess.run([sys.executable, "-m", "nightecho.deploy.tflite_worker", str(wd)],
                           capture_output=True, text=True, env=env)
        if r.returncode != 0 or not (wd / "done.json").exists():
            tail = "\n".join((r.stdout + r.stderr).strip().splitlines()[-40:])
            raise RuntimeError(f"tflite conversion failed (exit {r.returncode}):\n{tail}")
        tfl = np.load(wd / "tflite_out.npy")
    stager.model.eval()
    worst, agree = 0.0, []
    for a, w in zip(tfl, windows[:20]):
        with torch.no_grad():
            b = stager.model(torch.from_numpy(w[None]), torch.zeros((1, cfg.seq_len, 0)))[0].numpy()
        pa = np.exp(a - a.max(1, keepdims=True)); pa /= pa.sum(1, keepdims=True)
        pb = np.exp(b - b.max(1, keepdims=True)); pb /= pb.sum(1, keepdims=True)
        worst = max(worst, float(np.abs(pa - pb).max()))
        agree.append(float((pa.argmax(1) == pb.argmax(1)).mean()))
    return {"path": str(out), "bytes": out.stat().st_size, "int8": int8, "max_prob_diff": worst,
            "argmax_agreement": float(np.mean(agree)) if agree else float("nan")}


def stager_metadata(stager, temperature: float, tau: float, path: Path) -> Path:
    meta = {"seq_len": stager.cfg.seq_len, "stride": stager.cfg.stride, "epoch_samples": EPOCH_SAMPLES,
            "channels": ["breath_norm", "motion_log_norm", "valid"], "classes": ["wake", "nrem", "rem"],
            "temperature": temperature, "rem_gate_tau": tau, "input_layout": "[1, seq_len, 300, 3] channels last"}
    Path(path).write_text(json.dumps(meta, indent=1))
    return Path(path)


def validation_status(results_dir: Path | None) -> dict:
    """whether a stage 1 or 1b run met its pre-registered target, from its report/summary.json."""
    if results_dir is None:
        return {"validated": False, "reason": "no results folder given"}
    # the report step writes report/summary.json; published copies keep it at the top
    path = next((p for p in (Path(results_dir) / "report" / "summary.json", Path(results_dir) / "summary.json")
                 if p.exists()), None)
    if path is None:
        return {"validated": False, "reason": f"no report in {results_dir}; run the report step first"}
    primary = json.loads(path.read_text()).get("primary", {})
    met = bool(primary.get("met", primary.get("pass", False)))
    return {"validated": met, "auc": primary.get("auc"),
            "reason": f"primary AUC {primary.get('auc', float('nan')):.2f} " + ("met" if met else "missed") + " the target"}


def require_validated(results_dir: Path | None, unvalidated: bool) -> bool:
    """stop unless the run met its target, or the user asked for an unvalidated model for app testing."""
    st = validation_status(results_dir)
    if not st["validated"] and not unvalidated:
        raise SystemExit(f"not exporting an rbd model: {st['reason']}. The app would show referrals from it. "
                         "Pass --unvalidated to export it anyway for app testing; the app then says the result "
                         "means nothing yet.")
    return st["validated"]


def export_rbd_model(spec: dict, path: Path, examples: list[dict] | None = None, validated: bool = False) -> Path:
    """write the classifier json with a few worked examples for the kotlin parity test."""
    from ..rbd.classifier import JsonModel
    payload = dict(spec)
    # the app shows a referral only from a model whose run met its pre-registered target
    payload["validated"] = bool(validated)
    if examples:
        jm = JsonModel(spec)
        payload["examples"] = [{"x": [e.get(f, None) for f in spec["features"]],
                                "risk": jm.risk(np.array([np.nan if e.get(f) is None else e[f] for f in spec["features"]], float))}
                               for e in examples]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, default=float))
    return Path(path)
