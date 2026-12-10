"""Повторяем пример библиотеки, выбираем ширину и проверяем стратегию на новых данных."""

import argparse
import hashlib
import json
import zipfile

import numpy as np
import pandas as pd

from market import CFG, OUT, ROOT, UPSTREAM, load
from strategies import CAP, CLAIM, lp_run, passive_benchmark
from fractal.core.base import Observation
from fractal.core.entities import UniswapV3LPGlobalState
from fractal.strategies.tau_reset_strategy import TauResetParams, TauResetStrategy


def upstream_reference():
    with (
        zipfile.ZipFile(UPSTREAM) as z,
        z.open("examples/tau_reset/tau_strategy_result.csv") as file,
    ):
        data = pd.read_csv(file)
    obs = []
    for _, row in data.iterrows():
        fields = {
            k: float(row["UNISWAP_V3_" + k])
            for k in ("price", "fees", "volume", "liquidity", "tvl")
        }
        obs.append(
            Observation(
                timestamp=pd.Timestamp(row.timestamp).to_pydatetime(),
                states={"UNISWAP_V3": UniswapV3LPGlobalState(**fields)},
            )
        )
    s = TauResetStrategy(
        params=TauResetParams(TAU=90, INITIAL_BALANCE=1_000_000),
        token0_decimals=6,
        token1_decimals=18,
        tick_spacing=60,
    )
    for o in obs:
        s.step(o)
    return dict(
        observations=len(data),
        start=data.timestamp.iloc[0],
        end=data.timestamp.iloc[-1],
        archived_final=data.net_balance.iloc[-1],
        rerun_final=s.total_balance,
        capital=1_000_000,
        tau=90,
    )


def metrics(label, df, events=None):
    eq = np.r_[CAP, df.equity.to_numpy()]
    end = df.iloc[-1]
    result = dict(
        strategy=label,
        final=end.equity,
        pnl=end.equity - CAP,
        return_pct=100 * (end.equity / CAP - 1),
        mdd_pct=100 * (1 - eq / np.maximum.accumulate(eq)).max(),
        fee=end.lp_fee,
        gas=end.gas,
        swap_cost=end.swap_cost,
        turnover=end.turnover,
        resets=end.resets,
    )
    if "share" in df:
        result.update(
            max_share_pct=100 * df.share.max(),
            grid_in_range_pct=100 * df.in_range.mean(),
        )
    if events is not None:
        result["down_events"] = len(events)
        if len(events):
            result.update(
                avg_coverage_pct=100 * events.coverage.mean(),
                fully_covered_pct=100 * (events.gap == 0).mean(),
                avg_gap=events.gap.mean(),
                max_gap=events.gap.max(),
            )
    return result


def save(name, table):
    pd.DataFrame(table).to_csv(OUT / name, index=False, float_format="%.10f")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    bars, audit = load()
    cut = CFG["train_last_block"]
    train = [b for b in bars if b.block <= cut]
    test = [b for b in bars if b.block >= cut]
    assert train[-1] is test[0]  # общая граничная цена, интервалы доходности разные
    ref = upstream_reference()
    calibration = []
    for tau in CFG["tau_candidates"]:
        trajectory, events = lp_run(train, tau)
        calibration.append(dict(tau=tau, **metrics("tau", trajectory, events)))
    eligible = [
        r for r in calibration if r["down_events"] >= CFG["min_train_down_signals"]
    ]
    tau = max(eligible, key=lambda r: r["pnl"])["tau"]
    reserves = CFG["reserve_fractions"]
    chosen = min(r for r in reserves if r * CAP >= CLAIM * CFG["min_coverage"] - 1e-8)
    save("calibration.csv", calibration)
    rows, paths, events_all = [], [], []
    for name in ("hold", "v2"):
        frame = passive_benchmark(test, tau, name)
        rows.append(metrics(name, frame))
        paths.append(frame.assign(strategy=name))
    for name, r, options in (
        [("v3_passive", 0, {"passive": True})]
        + [(f"tau_{int(r * 100)}", r, {}) for r in reserves]
        + [("mixed_10", chosen, {"mix": True}), ("source_tau90", 0, {})]
    ):
        frame, events = lp_run(
            test, 90 if name == "source_tau90" else tau, r, **options
        )
        rows.append(metrics(name, frame, events))
        paths.append(frame.assign(strategy=name))
        if len(events):
            events_all.append(events.assign(strategy=name))
    all_paths = pd.concat(paths, ignore_index=True)
    all_events = pd.concat(events_all, ignore_index=True)
    save("metrics.csv", rows)
    save("paths.csv", all_paths)
    save("stress_events.csv", all_events)
    robust = []
    for width in CFG["tau_candidates"]:
        for scale in (0.5, 1.0, 2.0):
            for r in (0, chosen):
                frame, events = lp_run(test, width, r, cost_scale=scale)
                robust.append(
                    dict(
                        tau=width,
                        cost_scale=scale,
                        reserve=r,
                        **metrics("tau", frame, events),
                    )
                )
    save("sensitivity.csv", robust)
    haircuts = []
    for factor in (0.0, 0.9, 1.0):
        for r in (0, chosen):
            frame, events = lp_run(test, tau, r, fee_scale=factor)
            haircuts.append(
                dict(fee_scale=factor, reserve=r, **metrics("tau", frame, events))
            )
    save("fee_sensitivity.csv", haircuts)
    # Для разбора отдельных недель переносим позиции через границы окон.
    weeks = []
    base = all_paths[all_paths.strategy == "tau_0"].reset_index(drop=True)
    cash = all_paths[all_paths.strategy == "tau_10"].reset_index(drop=True)
    for a in range(0, len(base) - 1, 168):
        z = min(a + 168, len(base) - 1)

        def change(frame, a=a, z=z):
            return frame.iloc[z].equity - (frame.iloc[a].equity if a else CAP)

        weeks.append(
            dict(
                start=base.iloc[a].time,
                end=base.iloc[z].time,
                eth_pct=100 * (base.iloc[z].price / base.iloc[a].price - 1),
                pnl_0=change(base),
                pnl_10=change(cash),
                delta=change(cash) - change(base),
            )
        )
    save("windows.csv", weeks)
    # Считаем изменения капитала на двух половинах теста без повторного входа.
    halves = []
    for name, path in all_paths.groupby("strategy"):
        mid = len(path) // 2
        for period, a, z in [("I", 0, mid), ("II", mid, len(path) - 1)]:
            start_nav = CAP if a == 0 else path.iloc[a].equity
            halves.append(
                dict(
                    half=period,
                    strategy=name,
                    start=path.iloc[a].time,
                    end=path.iloc[z].time,
                    pnl=path.iloc[z].equity - start_nav,
                    eth_return_pct=100 * (path.iloc[z].price / path.iloc[a].price - 1),
                )
            )
    save("regimes.csv", halves)
    audit.update(
        train_end=str(train[-1].time),
        train_n=len(train),
        test_n=len(test),
        test_start_price=test[0].price,
        test_end_price=test[-1].price,
        chosen_tau=tau,
        chosen_reserve=chosen,
        source=ref,
        data_sha256={
            f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted((ROOT / "data").glob("*.gz"))
        },
    )
    (OUT / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(
        pd.DataFrame(rows)[["strategy", "pnl", "fee", "mdd_pct", "resets"]].to_string(
            index=False
        )
    )
    if not args.no_plots:
        from plots import plot_results

        plot_results(all_paths, pd.DataFrame(rows), all_events, tau)


if __name__ == "__main__":
    main()
