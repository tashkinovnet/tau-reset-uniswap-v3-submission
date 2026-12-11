"""Параметры исследования и пути внутри репозитория."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
CFG = json.loads((ROOT / "protocol.json").read_text())
UPSTREAM = ROOT / "vendor/fractal-defi-5a28120.zip"


def block_grid(validation=False):
    first = CFG["data_last_block"] if validation else CFG["data_first_block"]
    last = CFG["validation_last_block"] if validation else CFG["data_last_block"]
    step = CFG["decision_every_blocks"]
    if step <= 0 or first >= last or (last - first) % step:
        raise ValueError("Границы выборки должны лежать на сетке блоков")
    return range(first, last + 1, step)


def data_dir(validation=False):
    path = ROOT / "data"
    return path / "validation" if validation else path


def strategy_id(tau, reserve, recheck=False, prefix="tau"):
    return f"{prefix}{tau}_r{reserve * 100:.8g}" + ("_check" if recheck else "")
