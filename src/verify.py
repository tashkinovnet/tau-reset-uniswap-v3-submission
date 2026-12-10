"""Проверки расчётов и контрольных значений статьи для исходного протокола."""

import json
from math import isclose
import numpy as np
import pandas as pd
from market import CFG, OUT, fee_units, load
from strategies import CAP, lp_run


def verify():
    bars, audit = load()
    report = json.loads((OUT / "audit.json").read_text())
    assert audit["swaps"] == 50968 and len(bars) == 2161
    assert (
        abs(report["source"]["rerun_final"] - report["source"]["archived_final"])
        < 0.005
    )
    # Цена пересекает сразу обе границы и возвращается к начальной точке.
    x, y = fee_units(np.array([1.0, 4.0, 1.0]), 4, 9)
    assert isclose(x, 0.003 / 0.997) and isclose(y, 0.003 / 0.997 / 6)
    assert fee_units(np.array([1.0, 1.1]), 4, 9) == (0.0, 0.0)
    df = pd.read_csv(OUT / "metrics.csv").set_index("strategy")
    assert report["chosen_tau"] == 15 and report["chosen_reserve"] == 0.1
    assert isclose(df.loc["tau_10", "pnl"], -21894.23, abs_tol=0.005)
    assert isclose(
        df.loc["tau_10", "final"] - df.loc["tau_0", "final"], 2413.42, abs_tol=0.005
    )
    marks = pd.read_csv(OUT / "paths.csv")
    test = [b for b in bars if b.block >= CFG["train_last_block"]]
    base, _ = lp_run(test, 15)
    for name, group in marks.groupby("strategy"):
        assert len(group) == len(test)
        first = group.iloc[0]
        assert isclose(first.equity + first.gas + first.swap_cost, CAP, abs_tol=1e-6)
        assert isclose(group.iloc[-1].equity, df.loc[name, "final"])
        if name.startswith("tau_"):
            assert np.allclose(group.lower, base.lower)
            assert np.allclose(group.upper, base.upper)
            assert np.allclose(group.resets, base.resets)
            assert np.array_equal(
                np.diff(group.resets), 1 - base.in_range.iloc[:-1].astype(int).values
            )
    # Сокращение истории не должно менять уже принятые решения.
    prefix, events = lp_run(test[:500], 15, 0.1)
    assert np.allclose(
        prefix.equity, marks[marks.strategy == "tau_10"].equity.iloc[:500]
    )
    assert len(events) > 0 and df.loc["tau_10", "down_events"] == 7
    assert (
        df.loc["tau_20", "max_gap"] == 0 and df.loc["tau_10", "fully_covered_pct"] == 0
    )
    print(
        "Проверены комиссии, стоимость входа, сигналы, задержка, покрытие и контрольные цифры статьи."
    )


if __name__ == "__main__":
    verify()
