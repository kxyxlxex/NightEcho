"""Tensorflow-only worker for the tflite export.

Loading pytorch and tensorflow in one process can crash the tflite converter,
so ``export_stager_tflite`` runs this module in a separate interpreter that
never imports torch. Usage: python -m nightecho.deploy.tflite_worker <workdir>
where workdir holds weights.npz, windows.npy and job.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def main(workdir: str) -> None:
    import tensorflow as tf
    from .export import copy_weights, keras_mirror
    from ..staging.nn import NnConfig

    wd = Path(workdir)
    job = json.loads((wd / "job.json").read_text())
    cfg = NnConfig(seq_len=job["seq_len"], emb=job["emb"], hidden=job["hidden"])
    weights = dict(np.load(wd / "weights.npz"))
    windows = np.load(wd / "windows.npy")
    km = keras_mirror(cfg, job["n_extra"])
    copy_weights(weights, km)
    conv = tf.lite.TFLiteConverter.from_keras_model(km)
    if job["int8"]:
        # int8 weights with float activations (dynamic-range quantisation). full integer
        # calibration with a representative dataset crashes the converter on the lstm.
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
    blob = conv.convert()
    Path(job["out"]).write_bytes(blob)
    interp = tf.lite.Interpreter(model_content=blob)
    interp.allocate_tensors()
    i_in, i_out = interp.get_input_details()[0], interp.get_output_details()[0]
    outs = []
    for w in windows[:20]:
        interp.set_tensor(i_in["index"], w[None].astype(np.float32))
        interp.invoke()
        outs.append(interp.get_tensor(i_out["index"])[0])
    np.save(wd / "tflite_out.npy", np.stack(outs))
    (wd / "done.json").write_text(json.dumps({"bytes": len(blob)}))


if __name__ == "__main__":
    main(sys.argv[1])
