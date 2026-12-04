"""Resuming a run from the fold files already in its output folder.

A run writes one file per fold and skips folds whose file exists, so a run
can be split across machines or restarted. This refuses to resume when the
folder holds folds made with different settings (for example the
gradient-boosted stager's folds when the neural stager is asked for).
"""

from __future__ import annotations

import json
from pathlib import Path

# settings that do not change results
IGNORED = ("gbt_jobs",)


def _normal(config: dict) -> dict:
    c = json.loads(json.dumps({k: v for k, v in config.items() if k not in IGNORED}, default=str))
    # the same weights file may sit in a different folder on another machine
    if c.get("pretrained"):
        c["pretrained"] = Path(c["pretrained"]).name
    return c


def write_config(out_dir: Path, config: dict, fold_pattern: str) -> None:
    """check config.json against existing folds, then write the new one."""
    out_dir = Path(out_dir)
    old_path = out_dir / "config.json"
    if old_path.exists() and any(out_dir.glob(fold_pattern)):
        old, new = _normal(json.loads(old_path.read_text())), _normal(config)
        diff = sorted(k for k in old.keys() & new.keys() if old[k] != new[k])
        if diff:
            raise ValueError(f"{out_dir} already holds folds made with different settings "
                             f"({', '.join(diff)}); choose another --out")
    out_dir.mkdir(parents=True, exist_ok=True)
    old_path.write_text(json.dumps(config, indent=1, default=str))
