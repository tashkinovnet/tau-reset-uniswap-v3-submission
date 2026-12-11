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
    hold = strategy_id(stress, reserve, prefix="hold")
    base_key = strategy_id(stress, 0)
    stress_key, econ_key = strategy_id(stress, reserve), strategy_id(econ, reserve)
    check_stress, check_econ = (
        strategy_id(stress, reserve, True),
        strategy_id(econ, reserve, True),
    )
    full = audit["analytical_full_reserve"]
    idx = records.set_index("strategy")
    keys = [
        ("Хранение", strategy_id(stress, 0, prefix="hold")),
        ("Uniswap V2", "v2_r0"),
        ("Пассивный V3", strategy_id(stress, 0, prefix="passive")),
        (r"Пример $\tau=90$", strategy_id(CFG["reference_tau"], 0, prefix="example")),
        ("Хранение + резерв", hold),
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
            ValHold=num(v.loc[hold].pnl),
            ValVTwo=num(v.loc["v2_" + tag].pnl),
            ValReserveGapA=num(v.loc[econ_key].pnl - v.loc[strategy_id(econ, 0)].pnl),
            ValRegimes=len(pd.read_csv(OUT / "regimes_validation.csv").regime.unique()),
        )
    (OUT / "generated_metrics.tex").write_text(
        "".join(r"\newcommand{\%s}{%s}" % entry + "\n" for entry in macro.items())
    )
    final_tables(audit, records, validation)


def final_tables(audit, records, validation):
    """Таблицы статьи и компактный блок README считаются из одних CSV."""
    reserve = audit["chosen_reserve"]
    widths = sorted({audit["tau_economic"], audit["tau_stress"]})
    samples = [("original", "Фев–апр", records)]
    if validation is not None:
        samples.append(("validation", "Апр–июль", validation))
    management = pd.read_csv(OUT / "management_effects.csv").set_index(
        ["sample", "tau", "reserve"]
    )
    decomp = pd.read_csv(OUT / "recheck_decomposition.csv").set_index(["sample", "tau"])
    res = pd.read_csv(OUT / "reserve_effects.csv").set_index(
        ["sample", "tau", "reserve"]
    )
    recheck_rows, management_rows, baseline_rows = [], [], []
    readme = [
        f"Во всех строках резерв {reserve:.0%}. Суммы в USDC, положительный знак означает больший PnL.",
        "",
        "| Период 2025 | τ | Hold | V2 | Пассивный V3 | Активный V3 | ΔPnL | ΔMDD, п. п. |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    new_bases = [
        "| Период | τ | PnL к пассивному раньше | После сопоставления | PnL к Hold раньше | После сопоставления |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    macros = {}
    for sample, label, frame in samples:
        idx = frame.set_index("strategy")
        suffix = "Val" if sample == "validation" else "Orig"
        for tau in widths:
            a = idx.loc[strategy_id(tau, reserve)]
            p = idx.loc[strategy_id(tau, reserve, prefix="passive")]
            h = idx.loc[strategy_id(tau, reserve, prefix="hold")]
            v2 = idx.loc[f"v2_r{reserve * 100:.8g}"]
            reserve_effect = res.loc[(sample, tau, reserve)]
            d = management.loc[(sample, tau, reserve)]
            r = decomp.loc[(sample, tau)]
            width_label = ("Narrow" if tau == widths[0] else "Wide") + suffix
            macros.update(
                {
                    "ResetPnl" + width_label: num(d.delta_pnl_reset, 2),
                    "ResetMdd" + width_label: num(d.delta_mdd_pp, 2),
                    "ReservePnl" + width_label: num(reserve_effect.delta_pnl, 2),
                    "CheckPnl" + width_label: num(r.delta_pnl, 2),
                    "CheckCosts" + width_label: num(r.direct_cost_contribution, 2),
                    "CheckPrice" + width_label: num(r.price_exposure, 2),
                }
            )
            c = idx.loc[strategy_id(tau, reserve, True)]
            recheck_rows.append(
                (
                    label,
                    tau,
                    f"{int(a.resets)} / {int(c.resets)}",
                    int(c.canceled),
                    num(c.total_cost - a.total_cost),
                    num(c.pnl - a.pnl),
                )
            )
            management_rows.append(
                (
                    label,
                    tau,
                    num(p.pnl),
                    num(a.pnl),
                    num(d.delta_pnl_reset),
                    num(d.delta_mdd_pp, 2),
                    num(d.delta_fees),
                    num(d.delta_costs),
                )
            )
            baseline_rows.append((label, tau, num(h.pnl), num(v2.pnl)))
            readme.append(
                md_row(
                    label,
                    tau,
                    h.pnl,
                    v2.pnl,
                    p.pnl,
                    a.pnl,
                    d.delta_pnl_reset,
                    f"{d.delta_mdd_pp:+.2f}".replace(".", ",").replace("-", "−"),
                )
            )
            new_bases.append(
                md_row(
                    label,
                    tau,
                    d.old_pnl_vs_passive,
                    d.delta_pnl_reset,
                    d.old_pnl_vs_hold,
                    d.delta_vs_hold,
                    digits=2,
                )
            )
        macros["CommonCount" + suffix] = int(a.common_events)
        macros["CalendarCount" + suffix] = int(a.calendar_events)

    table("Management", management_rows)
    table("Benchmarks", baseline_rows)
    table("CheckEffects", recheck_rows)
    (OUT / "generated_effects.tex").write_text(
        "".join(r"\newcommand{\%s}{%s}" % entry + "\n" for entry in macros.items())
    )
    path = OUT.parent / "README.md"
    content = path.read_text()
    content = replace_section(content, "comparison", readme)
    changelog = OUT.parent / "CHANGELOG.md"
    changelog.write_text(replace_section(changelog.read_text(), "revision", new_bases))
    content = execution_tables(content, audit, records, validation is not None)
    content = replace_section(
        content,
        "hypotheses",
        hypotheses(samples, widths, reserve, management, res, decomp),
    )
    path.write_text(content)


def md_row(*cells, digits=0):
    def plain(cell):
        if pd.isna(cell):
            return "—"
        if isinstance(cell, str):
            return cell
        if isinstance(cell, int):
            return str(cell)
        return (
            f"{cell:,.{digits}f}".replace(",", " ").replace(".", ",").replace("-", "−")
        )

    return "| " + " | ".join(map(plain, cells)) + " |"


def replace_section(text, name, rows):
    start, end = f"<!-- {name}:start -->", f"<!-- {name}:end -->"
    before, remainder = text.split(start, 1)
    _, after = remainder.split(end, 1)
    return before + start + "\n" + "\n".join(rows) + "\n" + end + after


def hypotheses(samples, widths, reserve, management, res, decomp):
    narrow, wide = widths
    values = []
    for sample, _, frame in samples:
        idx = frame.set_index("strategy")
        a, b = (idx.loc[strategy_id(t, reserve)] for t in widths)
        ra, rb = (res.loc[(sample, t, reserve)] for t in widths)
        ma, mb = (management.loc[(sample, t, reserve)] for t in widths)
        check = decomp.loc[(sample, narrow)]
        values.append(
            (
                f"{a.fee - b.fee:+,.0f} USDC",
                f"{a.turnover - b.turnover:+,.0f} / {a.total_cost - b.total_cost:+,.0f} USDC",
                f"{ra.exposure_down_usdc:+,.0f} / {rb.exposure_down_usdc:+,.0f} USDC",
                f"{ra.exposure_up_usdc:+,.0f} / {rb.exposure_up_usdc:+,.0f} USDC",
                f"{b.pnl - a.pnl:+,.0f} USDC за ширину / резерв {ra.delta_pnl:+,.0f} / {rb.delta_pnl:+,.0f}",
                f"{-check.direct_cost_contribution:+,.0f} USDC к расходам",
                f"{ma.delta_pnl_reset:+,.0f} / {mb.delta_pnl_reset:+,.0f} USDC",
                f"{ma.delta_mdd_pp:+.2f} / {mb.delta_mdd_pp:+.2f}",
            )
        )
    descriptions = [
        (
            "H1 Узкий диапазон приносит больше комиссий",
            "Начисления активного 15 минус 30",
            "Да для активных на обоих периодах. У пассивных влияет время в диапазоне.",
        ),
        (
            "H2 Узкий диапазон повышает оборот и расходы",
            "Оборот и расходы активного 15 минус 30",
            "Да на обоих периодах при заданной модели затрат.",
        ),
        (
            "H3 Резерв смягчает падение WETH",
            "Изменение вклада цены на шагах вниз, 15 / 30",
            "Да по компоненту переоценки на исследованной истории.",
        ),
        (
            "H4 Резерв уменьшает участие в росте",
            "Изменение вклада цены на шагах вверх, 15 / 30",
            "Да по тому же компоненту.",
        ),
        (
            "H5 Эффект ширины может превышать эффект резерва",
            "Ширина 30 минус 15 и резерв 10% минус 0%",
            "На первом периоде превышает по модулю. На втором меньше.",
        ),
        (
            "H6 Повторная проверка иногда экономит",
            "Расходы с проверкой минус без, τ = 15",
            "Знак меняется между периодами.",
        ),
        (
            "H7 Перестройки могут улучшить PnL",
            "Активный минус пассивный при той же ширине",
            "Да в четырёх парах, общий вывод требует новых данных.",
        ),
        (
            "H8 Перестройки могут увеличивать MDD",
            "Просадка активного минус пассивного, п. п.",
            "На втором периоде выросла при обеих ширинах.",
        ),
    ]
    rows = [
        "| Гипотеза | Проверка | Февраль–апрель | Апрель–июль | Вывод с ограничением |",
        "|---|---|---:|---:|---|",
    ]
    for i, (h, method, conclusion) in enumerate(descriptions):
        observations = [
            sample[i].replace(",", " ").replace(".", ",").replace("-", "−")
            for sample in values
        ]
        rows.append(md_row(h, method, *observations, conclusion))
    return rows


def execution_tables(readme, audit, records, with_validation):
    """Подставляем результаты задержки и заявки в статью и README."""
    r = audit["chosen_reserve"]
    full = audit["analytical_full_reserve"]
    narrow, wide = sorted((audit["tau_stress"], audit["tau_economic"]))
    compar = pd.read_csv(OUT / "delay_comparison.csv")
    rows = compar[compar.reserve == r]
    start = CFG["decision_every_blocks"]
    middle = start * sorted(CFG["execution_delays"])[1]
    comments = [
        "| Период 2025 | τ | Задержка, блоки | Обычный PnL | PnL с проверкой | Изменение PnL | Перестройки обычн. / пров. | Отмены |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    tex_rows = []
    for item in rows.itertuples():
        label = "Фев–апр" if item.sample == "original" else "Апр–июль"
        resets = f"{item.plain_resets} / {item.checked_resets}"
        comments.append(
            md_row(
                label,
                item.tau,
                item.delay_blocks,
                item.plain_pnl,
                item.checked_pnl,
                item.delta_pnl,
                resets,
                item.canceled,
                digits=2,
            )
        )
        tex_rows.append(
            (
                label,
                item.tau,
                item.delay_blocks,
                num(item.plain_pnl, 2),
                num(item.checked_pnl, 2),
                num(item.delta_pnl, 2),
                resets,
                item.canceled,
            )
        )
    table("DelayGrid", tex_rows)
    by = records.set_index("strategy")
    cov = []
    for reserve in (0, r, full):
        row = by.loc[strategy_id(audit["tau_stress"], reserve)]
        covered = round(row.common_events * row.common_fully_covered_pct / 100)
        cov.append(
            (
                reserve,
                row.common_avg_coverage_pct,
                row.common_min_coverage_pct,
                row.common_avg_gap,
                covered,
                int(row.common_events),
            )
        )
    table(
        "Coverage",
        (
            (
                rf"{100 * reserve:.0f}\%",
                num(avg, 2),
                num(low, 2),
                num(gap),
                f"{covered} / {count}",
            )
            for reserve, avg, low, gap, covered, count in cov
        ),
    )
    macro = dict(
        StepBlocks=start,
        DelayMiddle=middle,
        DelayMax=rows.delay_blocks.max(),
        CoverZero=num(cov[0][1], 2),
        CoverTarget=num(cov[1][1], 2),
        CoverTargetMin=num(cov[1][2], 2),
        CoverGap=num(cov[1][3]),
        CoverFullCount=cov[2][4],
        CoverZeroGap=num(cov[0][3]),
    )
    readme = replace_section(readme, "delays", comments)
    cover_rows = [
        "| Резерв | Среднее покрытие, % | Минимум, % | Средний дефицит, USDC | Полностью покрыто |",
        "|---:|---:|---:|---:|---:|",
    ]
    cover_rows += [
        md_row(
            f"{reserve:.0%}",
            avg,
            low,
            f"{gap:,.0f}".replace(",", " "),
            f"{covered} / {count}",
            digits=2,
        )
        for reserve, avg, low, gap, covered, count in cov
    ]
    readme = replace_section(readme, "coverage", cover_rows)
    if with_validation:
        deltas = pd.read_csv(OUT / "delay_attribution.csv")
        data = deltas[(deltas["sample"] == "validation") & (deltas.reserve == r)]
        wide_change = data[
            (data.tau == wide)
            & (data.comparison == "delay")
            & (data.delay_blocks == middle)
            & ~data.recheck
        ].iloc[0]
        narrow_check = data[
            (data.tau == narrow)
            & (data.comparison == "recheck")
            & (data.delay_blocks == start)
        ].iloc[0]
        price_pct = 100 * narrow_check.price_exposure / narrow_check.delta_pnl
        cost_pct = 100 * narrow_check.direct_cost_contribution / narrow_check.delta_pnl
        validation = rows[rows["sample"] == "validation"].set_index(
            ["tau", "delay_blocks"]
        )
        wide_short, wide_middle, narrow_middle = (
            validation.loc[key]
            for key in ((wide, start), (wide, middle), (narrow, middle))
        )
        episode = pd.read_csv(OUT / "delay_episode.csv")
        left, right = (
            episode[episode.delay_blocks == d].set_index("signal_block")
            for d in (start, middle)
        )
        shared = left.index.intersection(right.index)
        different = shared[
            left.loc[shared, "new_upper"].ne(right.loc[shared, "new_upper"])
        ]
        if len(different):
            a, b = (part.loc[different[0]] for part in (left, right))
            macro.update(
                DelaySignalTime=a.signal_time[11:19],
                DelaySignalPrice=num(a.signal_price, 2),
                DelaySignalDay=pd.Timestamp(a.signal_time).strftime("%d.%m.%Y"),
                DelayOldLo=num(a.old_lower, 2),
                DelayOldHi=num(a.old_upper, 2),
                DelayExeShort=num(a.execution_price, 2),
                DelayExeMiddle=num(b.execution_price, 2),
                DelayUpperShort=num(a.new_upper, 2),
                DelayUpperMiddle=num(b.new_upper, 2),
            )
            table(
                "DelayEpisode",
                (
                    (
                        item.delay_blocks,
                        item.execution_time[11:19],
                        num(item.execution_price, 2),
                        num(item.weth_before, 4),
                        num(item.usdc_before, 2),
                        num(item.new_weth, 4),
                        num(item.new_usdc, 2),
                        num(item.new_lower, 2),
                        num(item.new_upper, 2),
                        num(item.equity_at_execution, 2),
                    )
                    for item in (a, b)
                ),
            )
        macro.update(
            DelayWideDelta=num(wide_change.delta_pnl, 2),
            DelayWideDeltaRound=num(wide_change.delta_pnl),
            DelayWidePrice=num(wide_change.price_exposure, 2),
            DelayWideCosts=num(wide_change.direct_cost_contribution, 2),
            DelayWideInventory=num(wide_change.inventory_move, 2),
            DelayWideFees=num(wide_change.lp_fee, 2),
            DelayWideFeeMark=num(wide_change.fee_revaluation, 2),
            DelayWideGas=num(wide_change.gas, 2),
            DelayWideSwap=num(wide_change.swap_fee_paid + wide_change.slippage_paid, 2),
            DelayWideShortPnl=num(wide_short.plain_pnl, 2),
            DelayWideMiddlePnl=num(wide_middle.plain_pnl, 2),
            DelayNarrowMiddlePnl=num(narrow_middle.plain_pnl, 2),
            DelayWideShortResets=wide_short.plain_resets,
            DelayWideMiddleResets=wide_middle.plain_resets,
            CheckPricePct=num(price_pct),
            CheckCostsPct=num(cost_pct),
        )
        readme = replace_section(
            readme,
            "delay-components",
            [
                "| τ = 30, апрель–июль, без проверки | Вклад, USDC |",
                "|---|---:|",
                md_row("ΔPnL, 600 минус 300", wide_change.delta_pnl, digits=2),
                md_row(
                    "Переоценка WETH на остатках каждого шага",
                    wide_change.price_exposure,
                    digits=2,
                ),
                md_row("Изменение состава AMM", wide_change.inventory_move, digits=2),
                md_row("Начисленные комиссии LP", wide_change.lp_fee, digits=2),
                md_row(
                    "Переоценка начисленных комиссий",
                    wide_change.fee_revaluation,
                    digits=2,
                ),
                md_row("Газ", wide_change.gas, digits=2),
                md_row(
                    "Комиссии собственных обменов и проскальзывание",
                    wide_change.swap_fee_paid + wide_change.slippage_paid,
                    digits=2,
                ),
            ],
        )
        readme = replace_section(
            readme,
            "check-components",
            [
                f"При τ = {narrow} и задержке {start} блоков на втором периоде "
                f"переоценка WETH на остатках каждого шага составила около {price_pct:.0f}% "
                f"от величины ухудшения PnL, а дополнительные прямые затраты — около {cost_pct:.0f}%."
            ],
        )
    (OUT / "generated_execution.tex").write_text(
        "".join(r"\newcommand{\%s}{%s}" % entry + "\n" for entry in macro.items())
    )
    return readme
