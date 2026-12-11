"""Чувствительность к моменту исполнения на фиксированной сетке наблюдений."""

from itertools import product

import pandas as pd

from config import CFG, OUT
from effects import LEDGER_FIELDS, ledger_delta
from metrics import metrics
from strategies import lp_run


def delay_experiment(bars, widths, chosen_reserve, sample):
    records, episodes = [], []
    delays = sorted(CFG["execution_delays"])
    stride = CFG["decision_every_blocks"]
    for tau, reserve, delay, check in product(
        widths, sorted({0.0, chosen_reserve}), delays, (False, True)
    ):
        path, orders = lp_run(bars, tau, reserve, delay=delay, recheck=check)
        end = path.iloc[-1]
        params = dict(
            sample=sample,
            tau=tau,
            reserve=reserve,
            delay=delay,
            delay_blocks=delay * stride,
            recheck=check,
        )
        records.append(
            dict(
                **params,
                observation_blocks=stride,
                observations=len(bars),
                start_block=bars[0].block,
                end_block=bars[-1].block,
                **metrics(path, orders),
                **{
                    key: end[key]
                    for key in ("price_exposure", "inventory_move", "fee_revaluation")
                },
            )
        )
        if (
            sample == "validation"
            and tau == max(widths)
            and reserve == chosen_reserve
            and delay in delays[:2]
            and not check
            and not orders.empty
        ):
            snapshots = path.set_index("block")
            for order in orders.to_dict("records"):
                signal = snapshots.loc[order["signal_block"]]
                row = dict(**params, **order, equity_at_signal=signal.equity)
                if order["action"] != "pending":
                    execution = snapshots.loc[int(order["execution_block"])]
                    row.update(
                        equity_at_execution=execution.equity,
                        lp_fees_to_execution=execution.lp_fee,
                        fees_weth_after=execution.fee_weth,
                        fees_usdc_after=execution.fee_usdc,
                        costs_to_execution=execution.gas + execution.swap_cost,
                    )
                episodes.append(row)
    return pd.DataFrame(records), pd.DataFrame(episodes)


def ledger(row):
    """Нормализуем имена столбцов итоговых метрик для общей бухгалтерии."""
    return {
        **{key: row[key] for key in LEDGER_FIELDS if key != "lp_fee"},
        "equity": row["final"],
        "lp_fee": row["fee"],
    }


def save_delay_analysis(samples):
    checks, attribution = [], []
    for table, _ in samples:
        sample = table["sample"].iat[0]
        suffix = "_validation" if sample == "validation" else ""
        table.to_csv(OUT / f"delays{suffix}.csv", index=False, float_format="%.10f")
        for (tau, reserve, delay), part in table.groupby(
            ["tau", "reserve", "delay"], sort=False
        ):
            plain, check = (
                part.loc[part.recheck == flag].iloc[0] for flag in (False, True)
            )
            checks.append(
                dict(
                    sample=sample,
                    tau=tau,
                    reserve=reserve,
                    delay=delay,
                    delay_blocks=plain.delay_blocks,
                    plain_pnl=plain.pnl,
                    checked_pnl=check.pnl,
                    delta_pnl=check.pnl - plain.pnl,
                    delta_fee=check.fee - plain.fee,
                    delta_cost=check.total_cost - plain.total_cost,
                    delta_mdd_pp=check.mdd_pct - plain.mdd_pct,
                    delta_resets=int(check.resets - plain.resets),
                    plain_resets=int(plain.resets),
                    checked_resets=int(check.resets),
                    canceled=int(check.canceled),
                )
            )
            attribution.append(
                dict(
                    sample=sample,
                    tau=tau,
                    reserve=reserve,
                    comparison="recheck",
                    delay_blocks=plain.delay_blocks,
                    reference_blocks=plain.delay_blocks,
                    recheck=True,
                    **ledger_delta(ledger(plain), ledger(check)),
                )
            )
        for (tau, reserve, check), part in table.groupby(
            ["tau", "reserve", "recheck"], sort=False
        ):
            ordered = part.sort_values("delay")
            baseline = ordered.iloc[0]
            for _, row in ordered.iloc[1:].iterrows():
                attribution.append(
                    dict(
                        sample=sample,
                        tau=tau,
                        reserve=reserve,
                        comparison="delay",
                        delay_blocks=row.delay_blocks,
                        reference_blocks=baseline.delay_blocks,
                        recheck=check,
                        **ledger_delta(ledger(baseline), ledger(row)),
                    )
                )
    for name, data in (
        ("delay_comparison", pd.DataFrame(checks)),
        ("delay_attribution", pd.DataFrame(attribution)),
        (
            "delay_episode",
            pd.concat([episode for _, episode in samples], ignore_index=True),
        ),
    ):
        data.to_csv(OUT / f"{name}.csv", index=False, float_format="%.10f")
