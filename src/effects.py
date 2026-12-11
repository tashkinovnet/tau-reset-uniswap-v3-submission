"""Парные сравнения, факторные разности и бухгалтерия отмены поручения."""

import pandas as pd

from config import CFG, OUT, strategy_id


LEDGER_FIELDS = (
    "price_exposure",
    "inventory_move",
    "lp_fee",
    "fee_revaluation",
    "gas",
    "swap_fee_paid",
    "slippage_paid",
)


def ledger_delta(before, after):
    """Разность счетов двух траекторий. Экономия даёт положительный вклад."""
    parts = {
        key: (after[key] - before[key]) * (-1 if key in LEDGER_FIELDS[-3:] else 1)
        for key in LEDGER_FIELDS
    }
    total = after["equity"] - before["equity"]
    error = total - sum(parts.values())
    if abs(error) > 1e-6:
        raise ArithmeticError("Разложение разницы итогового капитала не сошлось")
    return dict(
        **parts,
        delta_pnl=total,
        accounting_error=error,
        direct_cost_contribution=sum(parts[key] for key in LEDGER_FIELDS[-3:]),
    )


def effects(audit, result):
    frame, paths, _ = result
    by = frame.set_index("strategy")
    sample = frame["sample"].iat[0]
    widths = sorted({audit["tau_economic"], audit["tau_stress"]})
    selected = audit["chosen_reserve"]
    old_width = audit["tau_stress"]
    portfolios = paths.groupby("strategy", sort=False)
    matched, management, factors, reserve_effects, decomposition = [], [], [], [], []
    for r in sorted({0.0, *CFG["reserve_fractions"]}):
        management_at_width = {}
        for tau in widths:
            keys = {
                name: strategy_id(tau, r, prefix=prefix)
                for name, prefix in (
                    ("active", "tau"),
                    ("passive", "passive"),
                    ("hold", "hold"),
                )
            }
            a, p = by.loc[keys["active"]], by.loc[keys["passive"]]
            h = by.loc[keys["hold"]]
            identity = dict(sample=sample, tau=tau, reserve=r)
            first, last = (
                portfolios.get_group(keys["active"]).iloc[[0, -1]].itertuples()
            )
            hold_entry = portfolios.get_group(keys["hold"]).iloc[0]
            matched.append(
                dict(
                    **identity,
                    start_block=first.block,
                    end_block=last.block,
                    initial_capital=CFG["initial_usdc"],
                    price=first.price,
                    lower=first.lower,
                    upper=first.upper,
                    initial_weth=first.principal_weth,
                    initial_usdc=first.principal_usdc,
                    entry_cost=first.swap_cost + first.gas,
                    hold_weth=hold_entry.principal_weth,
                    hold_usdc=hold_entry.principal_usdc,
                    hold_entry_cost=hold_entry.swap_cost + hold_entry.gas,
                    **{
                        f"{kind}_{col}": by.loc[key, col]
                        for kind, key in keys.items()
                        for col in ("pnl", "mdd_pct", "fee", "total_cost", "turnover")
                    },
                    v2_pnl=by.loc[f"v2_r{r * 100:.8g}", "pnl"],
                )
            )
            delta = a.pnl - p.pnl
            management_at_width[tau] = delta
            old_p = by.loc[strategy_id(old_width, r, prefix="passive"), "pnl"]
            old_h = by.loc[strategy_id(old_width, r, prefix="hold"), "pnl"]
            management.append(
                dict(
                    **identity,
                    delta_pnl_reset=delta,
                    delta_mdd_pp=a.mdd_pct - p.mdd_pct,
                    delta_fees=a.fee - p.fee,
                    delta_costs=a.total_cost - p.total_cost,
                    delta_turnover=a.turnover - p.turnover,
                    delta_vs_hold=a.pnl - h.pnl,
                    old_pnl_vs_passive=a.pnl - old_p if r in (0, selected) else None,
                    old_pnl_vs_hold=a.pnl - old_h if r in (0, selected) else None,
                )
            )
            factors.append(
                dict(**identity, rule="active-minus-passive", delta_pnl=delta)
            )
            for prefix in ("tau", "passive"):
                key = strategy_id(tau, r, prefix=prefix)
                zero = strategy_id(tau, 0, prefix=prefix)
                base = by.loc[zero]
                row = by.loc[key]
                factors.append(
                    dict(
                        **identity,
                        rule=f"reserve-within-{prefix}",
                        delta_pnl=row.pnl - base.pnl,
                    )
                )
                if prefix == "tau":
                    series = portfolios.get_group(key)
                    reference = portfolios.get_group(zero)
                    price_moves = series.price.diff()
                    exposure_delta = (
                        series.price_exposure.diff()
                        - reference.price_exposure.diff().to_numpy()
                    )
                    reserve_effects.append(
                        dict(
                            **identity,
                            delta_pnl=row.pnl - base.pnl,
                            delta_fee=row.fee - base.fee,
                            delta_cost=row.total_cost - base.total_cost,
                            delta_mdd_pp=row.mdd_pct - base.mdd_pct,
                            exposure_up_usdc=exposure_delta[price_moves > 0].sum(),
                            exposure_down_usdc=exposure_delta[price_moves < 0].sum(),
                            **{
                                f"{basis}_{field}": row[f"{basis}_{field}"]
                                for basis in ("common", "calendar", "own")
                                for field in (
                                    "events",
                                    "avg_coverage_pct",
                                    "min_coverage_pct",
                                )
                            },
                            **{
                                f"delta_{basis}_avg_coverage_pp": row[
                                    f"{basis}_avg_coverage_pct"
                                ]
                                - base[f"{basis}_avg_coverage_pct"]
                                for basis in ("common", "calendar")
                            },
                        )
                    )
        if len(widths) == 2:
            narrow, wide = widths
            for prefix in ("tau", "passive"):
                width_delta = (
                    by.loc[strategy_id(wide, r, prefix=prefix), "pnl"]
                    - by.loc[strategy_id(narrow, r, prefix=prefix), "pnl"]
                )
                factors.append(
                    dict(
                        sample=sample,
                        tau=wide,
                        reference_tau=narrow,
                        reserve=r,
                        rule=f"width-within-{prefix}",
                        delta_pnl=width_delta,
                    )
                )
            factors.append(
                dict(
                    sample=sample,
                    tau=wide,
                    reference_tau=narrow,
                    reserve=r,
                    rule="width-by-management",
                    delta_pnl=management_at_width[wide] - management_at_width[narrow],
                )
            )

    for tau in widths:
        plain, check = [strategy_id(tau, selected, flag) for flag in (False, True)]
        no, yes = (portfolios.get_group(key).iloc[-1] for key in (plain, check))
        decomposition.append(
            dict(
                sample=sample,
                tau=tau,
                reserve=selected,
                **ledger_delta(no, yes),
                **{
                    f"{kind}_{field}": int(by.loc[key, field])
                    for kind, key in (("plain", plain), ("check", check))
                    for field in ("resets", "canceled", "signals", "pending")
                },
            )
        )
    return matched, management, factors, reserve_effects, decomposition


def episode(audit, result, sample):
    """Фиксируем первый сигнал, отмену и следующие события обеих траекторий."""
    _, paths, _ = result
    reserve = audit["chosen_reserve"]
    tau = audit["tau_stress"]
    plain, check = [strategy_id(tau, reserve, flag) for flag in (False, True)]
    suffix = "_validation" if sample == "validation" else ""
    orders = pd.read_csv(OUT / f"orders{suffix}.csv")
    orders = orders[orders.strategy.isin([plain, check])]
    cancel = orders[(orders.strategy == check) & (orders.action == "cancel")]
    if cancel.empty:
        return pd.DataFrame()
    event = cancel.iloc[0]
    first = event.signal_block
    last = int(event.execution_block)
    selected = []
    for key in (plain, check):
        route = paths[paths.strategy == key].set_index("block")
        records = orders[
            (orders.strategy == key) & (orders.signal_block >= first)
        ].head(3)
        stages = {"signal": first, "first_decision": last, "end": route.index[-1]}
        for n, order in enumerate(records.iloc[1:].itertuples(), 1):
            stages[f"next_signal_{n}"] = order.signal_block
            if pd.notna(order.execution_block):
                stages[f"next_decision_{n}"] = int(order.execution_block)
        for stage, block in stages.items():
            current = route.loc[block]
            action = records[records.execution_block == block]
            selected.append(
                dict(
                    sample=sample,
                    strategy=key,
                    stage=stage,
                    block=block,
                    action=action.action.iloc[0] if len(action) else "",
                    returned=action.returned.iloc[0] if len(action) else None,
                    **{
                        field: current[field]
                        for field in (
                            "time",
                            "price",
                            "lower",
                            "upper",
                            "principal_weth",
                            "principal_usdc",
                            "fee_weth",
                            "fee_usdc",
                            "lp_fee",
                            "gas",
                            "swap_cost",
                            "equity",
                            "resets",
                        )
                    },
                )
            )
    return pd.DataFrame(selected)


def generate_effects(audit, main, validation):
    names = (
        "matched_benchmarks",
        "management_effects",
        "factor_effects",
        "reserve_effects",
        "recheck_decomposition",
    )
    groups = [effects(audit, main)]
    samples = [episode(audit, main, "original")]
    if validation is not None:
        groups.append(effects(audit, validation))
        samples.append(episode(audit, validation, "validation"))
    for name, parts in zip(names, zip(*groups)):
        rows = [row for part in parts for row in part]
        pd.DataFrame(rows).to_csv(
            OUT / f"{name}.csv", index=False, float_format="%.10f"
        )
    pd.concat(samples, ignore_index=True).to_csv(
        OUT / "recheck_episode.csv", index=False, float_format="%.10f"
    )
