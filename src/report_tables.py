"""Таблицы и числовые подстановки статьи из результатов прогона."""

import pandas as pd

from config import CFG, OUT, strategy_id


def num(x, digits=0):
    if pd.isna(x):
        return r"\textemdash"
    return f"{x:,.{digits}f}".replace(",", " ").replace(" ", r"\,").replace(".", "{,}")


def render_rows(rows):
    return "".join(" & ".join(map(str, row)) + r"\\" + "\n" for row in rows)


def table(name, rows):
    (OUT / f"generated_{name.lower()}.tex").write_text(
        "\\newcommand{\\" + name + "Rows}{%\n" + render_rows(rows) + "}\n"
    )


def generate(audit, records, calibration, validation):
    econ, stress, reserve = (
        audit["tau_economic"],
        audit["tau_stress"],
        audit["chosen_reserve"],
    )
    tag = f"r{reserve * 100:.8g}"
    base_key = strategy_id(stress, 0)
    stress_key, econ_key = strategy_id(stress, reserve), strategy_id(econ, reserve)
    check_stress, check_econ = (
        strategy_id(stress, reserve, True),
        strategy_id(econ, reserve, True),
    )
    full = audit["analytical_full_reserve"]
    idx = records.set_index("strategy")
    keys = [
        ("Хранение", "hold_r0"),
        ("Uniswap V2", "v2_r0"),
        ("Пассивный V3", strategy_id(stress, 0, prefix="passive")),
        (r"Пример $\tau=90$", strategy_id(CFG["reference_tau"], 0, prefix="example")),
        ("Хранение + резерв", "hold_" + tag),
        ("V2 + резерв", "v2_" + tag),
        ("Пассивный V3 + резерв", strategy_id(stress, reserve, prefix="passive")),
        (r"Смешанный резерв $B$", strategy_id(stress, reserve, prefix="mixed")),
    ]
    for tau, label in ((stress, "B"), (econ, "A")):
        for r in (0.0, reserve, full):
            key = strategy_id(tau, r)
            if key in idx.index and key not in [k for _, k in keys]:
                keys.append((rf"$\tau_{label}={tau}$, резерв {r * 100:g}\%", key))
    body = []
    for label, key in keys:
        row = idx.loc[key]
        body.append(
            (
                label,
                num(row.pnl),
                num(row.mdd_pct, 2),
                num(row.fee),
                num(row.total_cost),
                num(row.common_avg_coverage_pct, 1),
            )
        )
    table("Main", body)
    table(
        "Calibration",
        (
            (
                int(r.tau),
                int(r.own_down),
                int(r.resets),
                num(r.fee),
                num(r.total_cost),
                num(r.pnl),
            )
            for r in calibration.itertuples()
        ),
    )
    table(
        "Recheck",
        (
            (
                rf"$\tau={int(idx.loc[k].tau)}$",
                label,
                int(idx.loc[k].resets),
                int(idx.loc[k].canceled),
                num(idx.loc[k].total_cost),
                num(idx.loc[k].pnl),
            )
            for k, label in (
                (stress_key, "Всегда"),
                (check_stress, "Проверка"),
                (econ_key, "Всегда"),
                (check_econ, "Проверка"),
            )
        ),
    )
    a, b = idx.loc[econ_key], idx.loc[stress_key]
    selected = calibration.set_index("tau")
    il = pd.read_csv(OUT / "passive_il.csv").il_pct.iloc[-1]
    macro = dict(
        TauA=econ,
        TauB=stress,
        Reserve=num(100 * reserve),
        FullReserve=num(100 * full),
        TrainA=num(selected.loc[econ].pnl),
        TrainB=num(selected.loc[stress].pnl),
        TrainHitsA=int(selected.loc[econ].own_down),
        TrainHitsB=int(selected.loc[stress].own_down),
        TrainGap=num(selected.loc[econ].pnl - selected.loc[stress].pnl),
        TauGap=num(a.pnl - b.pnl),
        ResGap=num(b.pnl - idx.loc[base_key].pnl),
        FeeGap=num(idx.loc[base_key].fee - b.fee),
        AResult=num(a.pnl),
        BResult=num(b.pnl),
        BReturn=num(b.return_pct, 2),
        BMdd=num(b.mdd_pct, 2),
        BFinal=num(b.final, 2),
        BFee=num(b.fee, 2),
        BGas=num(b.gas),
        BSwap=num(b.swap_cost, 2),
        BTrade=num(b.turnover, 2),
        BIncomeRisk=num(b.active_max_ratio_pct, 2),
        BMinCoverage=num(b.common_min_coverage_pct, 2),
        BMeanCoverage=num(b.common_avg_coverage_pct, 2),
        BCommonCount=int(b.common_events),
        ChangeB=num(idx.loc[check_stress].pnl - b.pnl),
        ChangeA=num(idx.loc[check_econ].pnl - a.pnl),
        PassiveIL=num(il, 2),
        StartPrice=num(audit["test_start_price"], 2),
        EndPrice=num(audit["test_end_price"], 2),
        VTwoCash=num(idx.loc["v2_" + tag].pnl),
        HasValidation=1 if validation is not None else 0,
    )
    if validation is not None:
        v = validation.set_index("strategy")
        info = audit["validation"]
        macro.update(
            ValSwaps=num(info["swaps"]),
            ValBars=num(info["blocks"]),
            ValA=num(v.loc[econ_key].pnl),
            ValB=num(v.loc[stress_key].pnl),
            ValCheckA=num(v.loc[check_econ].pnl),
            ValCheckB=num(v.loc[check_stress].pnl),
            ValHold=num(v.loc["hold_" + tag].pnl),
            ValVTwo=num(v.loc["v2_" + tag].pnl),
            ValReserveGapA=num(v.loc[econ_key].pnl - v.loc[strategy_id(econ, 0)].pnl),
            ValRegimes=len(pd.read_csv(OUT / "regimes_validation.csv").regime.unique()),
        )
    (OUT / "generated_metrics.tex").write_text(
        "".join(r"\newcommand{\%s}{%s}" % entry + "\n" for entry in macro.items())
    )
