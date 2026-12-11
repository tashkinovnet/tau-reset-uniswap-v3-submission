"""Повторяем пример библиотеки, выбираем ширину и проверяем стратегию на новых данных."""

import argparse
import gzip
import json
import zipfile

import pandas as pd

from config import CFG, OUT, UPSTREAM, data_dir, strategy_id
from market import load
from metrics import coverage, coverage_summary, metrics, own_dates, passive_il, windows
from strategies import lp_run, passive_benchmark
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


def save(name, table):
    pd.DataFrame(table).to_csv(OUT / name, index=False, float_format="%.10f")


def partition(bars, block):
    index = next(i for i, bar in enumerate(bars) if bar.block == block)
    return bars[: index + 1], bars[index:]


def choose(calibration, min_down):
    eligible = [r for r in calibration if r["own_down"] >= min_down]
    return (
        max(eligible, key=lambda r: (r["pnl"], -r["tau"]))["tau"] if eligible else None
    )


def calibrate(bars):
    ranked = []
    for tau in CFG["tau_candidates"]:
        path, orders = lp_run(bars, tau)
        ranked.append(dict(tau=tau, **metrics(path, orders)))
    return ranked


def compare(bars, economic, stress, chosen, sample):
    capital = CFG["initial_usdc"]
    claim = CFG["claim_usdc"]
    rows, paths, all_orders, all_claims, period_rows, demand_rows = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    strategies = {}
    widths = sorted({economic, stress})
    reserves = sorted({0.0, *CFG["reserve_fractions"]})
    empty_orders = pd.DataFrame()
    for tau in widths:
        for reserve in reserves:
            strategies[strategy_id(tau, reserve)] = (
                tau,
                reserve,
                False,
                *lp_run(bars, tau, reserve),
            )
            strategies[strategy_id(tau, reserve, prefix="passive")] = (
                tau,
                reserve,
                False,
                *lp_run(bars, tau, reserve, passive=True),
            )
            strategies[strategy_id(tau, reserve, prefix="hold")] = (
                tau,
                reserve,
                False,
                passive_benchmark(bars, tau, "hold", reserve=reserve),
                empty_orders,
            )
        key = strategy_id(tau, chosen, True)
        strategies[key] = (tau, chosen, True, *lp_run(bars, tau, chosen, recheck=True))

    for reserve in reserves:
        strategies[f"v2_r{reserve * 100:.8g}"] = (
            None,
            reserve,
            False,
            passive_benchmark(bars, stress, "v2", reserve=reserve),
            empty_orders,
        )

    for tau, reserve, mix, prefix in (
        (CFG["reference_tau"], 0.0, False, "example"),
        (stress, chosen, True, "mixed"),
    ):
        key = strategy_id(tau, reserve, prefix=prefix)
        strategies[key] = (tau, reserve, False, *lp_run(bars, tau, reserve, mix=mix))

    common_blocks = own_dates(strategies[strategy_id(stress, 0.0)][-1])
    times = pd.DatetimeIndex([bar.time for bar in bars])
    mondays = pd.date_range(times[0].ceil("D"), times[-1], freq="W-MON")
    calendar_blocks = [bars[i].block for i in times.searchsorted(mondays)]
    for key, (tau, reserve, recheck, path, orders) in strategies.items():
        own = own_dates(orders)
        common = coverage(path, common_blocks, claim)
        own_claims = coverage(path, own, claim)
        calendar = coverage(path, calendar_blocks, claim)
        row = dict(
            sample=sample,
            strategy=key,
            tau=tau,
            reserve=reserve,
            recheck=recheck,
            **metrics(path, orders, capital),
        )
        row.update({f"common_{k}": v for k, v in coverage_summary(common).items()})
        row.update({f"own_{k}": v for k, v in coverage_summary(own_claims).items()})
        row.update({f"calendar_{k}": v for k, v in coverage_summary(calendar).items()})
        rows.append(row)
        paths.append(path.assign(strategy=key))
        if not orders.empty:
            all_orders.append(orders.assign(strategy=key))
        all_claims.extend(
            [
                common.assign(strategy=key, basis="common"),
                own_claims.assign(strategy=key, basis="own"),
                calendar.assign(strategy=key, basis="calendar_monday"),
            ]
        )
        period_rows.extend(
            dict(sample=sample, strategy=key, **window) for window in windows(path)
        )
        demand_rows.extend(
            dict(
                sample=sample,
                strategy=key,
                claim=d,
                **coverage_summary(coverage(path, common_blocks, d)),
            )
            for d in CFG["claim_grid"]
        )

    frame = pd.DataFrame(rows)
    by_strategy = frame.set_index("strategy")
    for row in frame.itertuples():
        frame.loc[row.Index, "pnl_vs_v2"] = (
            row.pnl - by_strategy.loc[f"v2_r{row.reserve * 100:.8g}", "pnl"]
        )
        if row.strategy.startswith("tau"):
            for base in ("hold", "passive"):
                benchmark = strategy_id(int(row.tau), row.reserve, prefix=base)
                if benchmark in by_strategy.index:
                    frame.loc[row.Index, f"pnl_vs_{base}"] = (
                        row.pnl - by_strategy.loc[benchmark, "pnl"]
                    )

    suffix = "" if sample == "original" else "_validation"
    save(f"metrics{suffix}.csv", frame)
    # Отдельные записи для каждой траектории, чтобы не хранить все пути в памяти читателя CSV.
    path_df = pd.concat(paths, ignore_index=True)
    if sample == "validation":
        serialized = path_df.to_csv(index=False, float_format="%.10f").encode()
        (OUT / "paths_validation.csv.gz").write_bytes(
            gzip.compress(serialized, mtime=0)
        )
    else:
        save("paths.csv", path_df)
        save(
            "windows.csv",
            [
                dict(strategy=key, **window)
                for key, path in path_df.groupby("strategy")
                for window in windows(path, days=7)
            ],
        )
    save(
        f"orders{suffix}.csv",
        pd.concat(all_orders, ignore_index=True) if all_orders else [],
    )
    save(f"stress_events{suffix}.csv", pd.concat(all_claims, ignore_index=True))
    save(f"regimes{suffix}.csv", period_rows)
    save(f"claim_sensitivity{suffix}.csv", demand_rows)
    save(
        f"passive_il{suffix}.csv",
        passive_il(strategies[strategy_id(stress, 0.0, prefix="passive")][-2]),
    )
    return frame, path_df, pd.DataFrame(period_rows)


def sensitivity(test, economic, stress, chosen):
    base_rows, fee_rows, capital_rows, delays, cost_parts = [], [], [], [], []
    widths = sorted({economic, stress})
    _, orders = lp_run(test, stress)
    blocks = own_dates(orders)
    for tau in CFG["tau_candidates"]:
        for reserve in (0.0, chosen):
            for cost in CFG["gas_slippage_scales"]:
                path, orders = lp_run(test, tau, reserve, cost_scale=cost)
                base_rows.append(
                    dict(
                        tau=tau,
                        reserve=reserve,
                        cost_scale=cost,
                        **metrics(path, orders),
                    )
                )
    for tau in widths:
        for reserve in (0.0, chosen):
            for fee in CFG["fee_scales"]:
                path, orders = lp_run(test, tau, reserve, fee_scale=fee)
                fee_rows.append(
                    dict(
                        tau=tau, reserve=reserve, fee_scale=fee, **metrics(path, orders)
                    )
                )
            for delay in CFG["execution_delays"]:
                for recheck in (False, True):
                    path, orders = lp_run(
                        test, tau, reserve, delay=delay, recheck=recheck
                    )
                    delays.append(
                        dict(
                            tau=tau,
                            reserve=reserve,
                            delay=delay,
                            recheck=recheck,
                            **metrics(path, orders),
                        )
                    )
        for scale in CFG["gas_slippage_scales"]:
            for gas, slip in ((scale, 1.0), (1.0, scale)):
                path, orders = lp_run(
                    test, tau, chosen, gas_scale=gas, slippage_scale=slip
                )
                cost_parts.append(
                    dict(
                        tau=tau,
                        reserve=chosen,
                        gas_scale=gas,
                        slippage_scale=slip,
                        **metrics(path, orders),
                    )
                )
                if gas == slip == 1.0:
                    break
        for capital in CFG["capital_grid"]:
            path, orders = lp_run(test, tau, chosen, capital=capital)
            result = metrics(path, orders, capital)
            for proportional in (False, True):
                claim = CFG["claim_usdc"] * (
                    capital / CFG["initial_usdc"] if proportional else 1
                )
                capital_rows.append(
                    dict(
                        tau=tau,
                        capital=capital,
                        reserve=chosen,
                        proportional_claim=proportional,
                        claim=claim,
                        **result,
                        **coverage_summary(coverage(path, blocks, claim)),
                    )
                )
    save("sensitivity.csv", base_rows)
    save("cost_components.csv", cost_parts)
    save("fee_sensitivity.csv", fee_rows)
    save("delays.csv", delays)
    save("capital.csv", capital_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    bars, audit = load()
    train, test = partition(bars, CFG["train_last_block"])
    calibration = calibrate(train)
    economic = choose(calibration, 0)
    stress = choose(calibration, CFG["min_train_down_signals"])
    if stress is None:
        raise ValueError("Ни одна ширина не соответствует порогу стрессовых событий")
    r_min = CFG["claim_usdc"] * CFG["min_coverage"] / CFG["initial_usdc"]
    chosen = min(r for r in CFG["reserve_fractions"] if r >= r_min - 1e-12)

    cutoff_results = []
    for split in [CFG["train_last_block"], *CFG["alternative_splits"]]:
        early, late = partition(bars, split)
        ranked = calibration if split == CFG["train_last_block"] else calibrate(early)
        for threshold in CFG["stress_thresholds"]:
            tau = choose(ranked, threshold)
            record = {"split_block": split, "threshold": threshold, "tau": tau}
            if tau is not None:
                training = next(r for r in ranked if r["tau"] == tau)
                path, orders = lp_run(late, tau)
                record.update(
                    train_pnl=training["pnl"],
                    train_events=training["own_down"],
                    test_pnl=metrics(path, orders)["pnl"],
                )
            cutoff_results.append(record)
    save("calibration.csv", calibration)
    save("thresholds.csv", cutoff_results)
    main = compare(test, economic, stress, chosen, "original")
    sensitivity(test, economic, stress, chosen)
    source = upstream_reference()
    audit.update(
        train_end=str(train[-1].time),
        train_n=len(train),
        test_n=len(test),
        test_start_price=test[0].price,
        test_end_price=test[-1].price,
        tau_economic=economic,
        tau_stress=stress,
        chosen_reserve=chosen,
        analytical_full_reserve=CFG["claim_usdc"] / CFG["initial_usdc"],
        source=source,
    )
    validation = None
    files_present = all(
        (data_dir(True) / name).is_file() for name in CFG["source_hashes"]
    )
    if CFG.get("validation_hashes") and not files_present:
        raise FileNotFoundError(
            "Исторический набор проверки указан в протоколе, но отсутствует"
        )
    if files_present:
        validation_bars, validation_audit = load(validation=True)
        assert (
            validation_bars[0].block == bars[-1].block
            and validation_bars[0].price == bars[-1].price
        )
        validation = compare(validation_bars, economic, stress, chosen, "validation")
        audit["validation"] = validation_audit

    (OUT / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    from effects import generate_effects
    from report_tables import generate

    generate_effects(audit, main, validation)

    generate(
        audit, main[0], pd.DataFrame(calibration), validation[0] if validation else None
    )
    if not args.no_plots:
        from plots import plot_results

        plot_results(audit, main, validation)


if __name__ == "__main__":
    main()
