"""Чтение снимков и сверка восстановленной цены с контрактом."""

import csv
import gzip
import hashlib
import sys
from dataclasses import dataclass
from math import sqrt

import numpy as np
import pandas as pd

from config import CFG, OUT, UPSTREAM, block_grid, data_dir

sys.path.insert(0, str(UPSTREAM))
Q96 = 2**96


def ints(path):
    with gzip.open(path, "rt") as stream:
        return [{k: int(v) for k, v in row.items()} for row in csv.DictReader(stream)]


@dataclass
class Bar:
    block: int
    time: pd.Timestamp
    price: float
    tick: int
    reserve_usdc: float
    reserve_weth: float
    supply: int
    path: np.ndarray  # корни цены, начиная с предыдущего снимка
    pool_liq: int


def fee_units(path, lo, hi):
    """Комиссия на единицу L только за часть сделки внутри диапазона."""
    clipped = np.clip(path, sqrt(lo), sqrt(hi))
    delta = np.diff(clipped)
    multiplier = CFG["swap_fee"] / (1 - CFG["swap_fee"])
    usdc = multiplier * delta.clip(min=0).sum()
    weth = multiplier * np.diff(1 / clipped).clip(min=0).sum()
    return usdc, weth


def price_from_x96(value):
    """Цена WETH в USDC из корня контрактной котировки token1/token0."""
    return (1e6 * Q96 / value) ** 2


def price_from_tick(tick):
    return 1e12 / 1.0001**tick


def load(validation=False):
    """Сверяем цены и полнодиапазонные начисления с состоянием контракта."""
    folder = data_dir(validation)
    hashes = {
        name: hashlib.sha256((folder / name).read_bytes()).hexdigest()
        for name in CFG["source_hashes"]
    }
    expected = CFG.get("validation_hashes") if validation else CFG["source_hashes"]
    if expected is not None and hashes != expected:
        raise ValueError(f"Контрольные суммы {folder} отличаются от протокола")
    snapshots = ints(folder / "ethereum.csv.gz")
    swaps = ints(folder / "swaps.csv.gz")
    grid = block_grid(validation)
    assert [r["block"] for r in snapshots] == list(grid)
    first, last = grid[0], grid[-1]
    keys = [(s["block"], s["log_index"]) for s in swaps]
    assert keys == sorted(set(keys)) and first < keys[0][0] <= keys[-1][0] <= last
    ix = 0
    bars = []
    errors = [0.0, 0.0]
    totals = [0.0, 0.0]
    prev = snapshots[0]
    for r in snapshots:
        assert (
            r["protocol"] == 0
            and min(r["supply"], r["reserve0"], r["reserve1"], r["liquidity"]) > 0
        )
        path = [prev["sqrtPriceX96"]]
        while ix < len(swaps) and swaps[ix]["block"] <= r["block"]:
            s = swaps[ix]
            assert s["amount0"] * s["amount1"] <= 0
            path.append(s["sqrtPriceX96"])
            ix += 1
        assert path[-1] == r["sqrtPriceX96"], f"swap path mismatch: {r['block']}"
        # Цена контракта выражена в wei WETH за миллионную долю USDC.
        sq = 1e6 * Q96 / np.array(path, dtype=float)
        bar = Bar(
            r["block"],
            pd.Timestamp(r["unixtime"], unit="s", tz="UTC"),
            sq[-1] ** 2,
            r["tick"],
            r["reserve0"] / 1e6,
            r["reserve1"] / 1e18,
            r["supply"],
            sq,
            r["liquidity"],
        )
        assert not bars or bar.time > bars[-1].time
        bars.append(bar)
        estimated = fee_units(sq, 0, float("inf"))
        # Единице L в целых токенах соответствуют 10^12 единиц контракта. Счётчики имеют формат Q128.
        for j, scale in enumerate((1e6, 1e-6)):
            exact = ((r[f"fg{j}"] - prev[f"fg{j}"]) % 2**256) * scale / 2**128
            errors[j] += abs(estimated[j] - exact)
            totals[j] += exact
        prev = r
    audit = dict(
        data_sha256=hashes,
        blocks=len(bars),
        swaps=ix,
        start=str(bars[0].time),
        end=str(bars[-1].time),
        absolute_relative_error_usdc=errors[0] / totals[0],
        absolute_relative_error_weth=errors[1] / totals[1],
        max_gap_seconds=max(
            (b.time - a.time).total_seconds() for a, b in zip(bars, bars[1:])
        ),
    )
    assert ix == len(swaps) and max(errors[i] / totals[i] for i in (0, 1)) < 0.01, audit
    return bars, audit
