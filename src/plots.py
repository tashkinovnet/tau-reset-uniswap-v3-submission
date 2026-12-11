"""Графики исследования в общей шкале и цветовой схеме."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from config import CFG, OUT, strategy_id

BLUE = "#234D73"
TEAL = "#007D72"
ORANGE = "#BD522F"
PURPLE = "#6F588A"
GREY = "#798594"


def style(ax, ylabel, xlabel=None):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#BCD0DB")
    ax.grid(axis="y", color="#E0E7EB", lw=0.65)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=5, colors=BLUE)
    ax.set_ylabel(ylabel, color=BLUE)
    if xlabel:
        ax.set_xlabel(xlabel, color=BLUE)


def finish(fig, name, *, png=False):
    fig.savefig(
        OUT / f"{name}.pdf",
        bbox_inches="tight",
        pad_inches=0.08,
        metadata={"CreationDate": None},
    )
    if png:
        fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def time_axis(ax):
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=7))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))


def plot_results(audit, main, validation):
    frame, paths, periods = main
    econ, stress, r = (
        audit["tau_economic"],
        audit["tau_stress"],
        audit["chosen_reserve"],
    )
    a, b = strategy_id(econ, r), strategy_id(stress, r)
    tag = f"r{r * 100:.8g}"
    lines = [
        (b, f"τ={stress}", TEAL),
        (a, f"τ={econ}", BLUE),
        (strategy_id(stress, r, prefix="hold"), "Хранение", GREY),
        ("v2_" + tag, "V2", ORANGE),
        (strategy_id(stress, r, prefix="passive"), "V3 пассивный", PURPLE),
    ]
    plt.rcParams.update({"font.size": 9.2, "text.color": BLUE, "pdf.fonttype": 42})

    fig, ax = plt.subplots(figsize=(7.1, 2.2))
    base = paths[paths.strategy == b]
    changes = base[base.resets.diff() == 1]
    ax.fill_between(
        base.time,
        base.lower,
        base.upper,
        step="post",
        color="#CFE9E5",
        label=f"Диапазон τ={stress}",
    )
    ax.plot(base.time, base.price, color=BLUE, lw=1.15, label="Цена WETH")
    ax.scatter(
        changes.time, changes.price, color=ORANGE, s=14, zorder=4, label="Перестройка"
    )
    time_axis(ax)
    style(ax, "USDC за WETH")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)
    finish(fig, "range")

    fig, ax = plt.subplots(figsize=(7.1, 2.2))
    for key, label, color in lines:
        part = paths[paths.strategy == key]
        ax.plot(part.time, part.equity / 1000, lw=1.2, color=color, label=label)
    time_axis(ax)
    style(ax, "Капитал, тыс. USDC")
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=5, frameon=False, fontsize=8
    )
    finish(fig, "equity")

    fig, (ax, cov) = plt.subplots(1, 2, figsize=(7.1, 2.25), layout="constrained")
    idx = frame.set_index("strategy")
    for tau, color in [(stress, TEAL), (econ, BLUE)]:
        data = idx.loc[
            [strategy_id(tau, reserve) for reserve in CFG["reserve_fractions"]]
        ]
        x = data.reserve * 100
        ax.plot(x, data.pnl / 1000, color=color, marker="o", ms=3, label=f"τ={tau}")
        cov.plot(x, data.common_avg_coverage_pct, color=color, marker="o", ms=3)
    style(ax, "PnL, тыс. USDC", "Резерв, %")
    style(cov, "Среднее покрытие, %", "Резерв, %")
    ax.legend(frameon=False)
    finish(fig, "reserve")

    calibration = pd.read_csv(OUT / "calibration.csv")
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    for col, name, color in (
        ("pnl", "Чистый PnL", BLUE),
        ("fee", "Комиссии LP", TEAL),
        ("total_cost", "Расходы", ORANGE),
    ):
        ax.plot(
            calibration.tau.astype(str),
            calibration[col] / 1000,
            marker="o",
            color=color,
            label=name,
        )
    style(ax, "тыс. USDC", "Полуширина τ, шаги по 60 тиков")
    ax.axhline(0, color=GREY, lw=0.6)
    ax.legend(frameon=False, ncol=3)
    finish(fig, "width")

    fig, ax = plt.subplots(figsize=(6.4, 2.7))
    reference = idx.loc[[key for key, _, _ in lines]]
    ax.bar(
        [label for _, label, _ in lines],
        reference.pnl / 1000,
        color=[c for _, _, c in lines],
    )
    style(ax, "PnL, тыс. USDC", f"Резерв {r * 100:g}% начального капитала")
    finish(fig, "equal_reserve")

    fig, ax = plt.subplots(figsize=(6.4, 2.7))
    n = range(2)
    for check, offset, color, label in (
        (False, -0.18, BLUE, "Всегда"),
        (True, 0.18, TEAL, "Повторная проверка"),
    ):
        vals = [idx.loc[strategy_id(t, r, check), "pnl"] / 1000 for t in (stress, econ)]
        ax.bar([i + offset for i in n], vals, width=0.34, color=color, label=label)
    ax.set_xticks(list(n), [f"τ={stress}", f"τ={econ}"])
    style(ax, "PnL, тыс. USDC", f"Резерв {r * 100:g}%")
    ax.legend(frameon=False)
    finish(fig, "recheck")

    if validation:
        periods = pd.concat([periods, validation[2]], ignore_index=True)
    row = periods[periods.strategy == a]
    if not row.empty:
        fig, ax = plt.subplots(figsize=(7.1, 2.7))
        colors = {"up": TEAL, "sideways": GREY, "down": ORANGE}
        ax.bar(
            row.calendar_start,
            row.portfolio_return_pct,
            width=9,
            color=row.regime.map(colors),
            label="Доходность портфеля",
        )
        ax.plot(
            row.calendar_start,
            row.weth_return_pct,
            color=BLUE,
            marker="o",
            label="Доходность WETH",
        )
        time_axis(ax)
        style(ax, "Доходность за окно, %", "Начало окна, UTC")
        ax.legend(frameon=False, ncol=2)
        finish(fig, "regimes")

    plot_effects(audit, main, validation)
    plot_execution_delays(audit, validation is not None)


def plot_effects(audit, main, validation):
    reserve = audit["chosen_reserve"]
    widths = sorted({audit["tau_economic"], audit["tau_stress"]})
    samples = [("original", "25.02–11.04", main)]
    if validation is not None:
        samples.append(("validation", "11.04–11.07", validation))
    fig, axes = plt.subplots(
        1,
        len(samples),
        figsize=(8.0, 2.6),
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    colors = [TEAL, BLUE]
    for ax, (_, title, (_, paths, _)) in zip(axes[0], samples):
        for tau, color in zip(widths, colors):
            for prefix, line, label in (
                ("tau", "-", "активный"),
                ("passive", "--", "пассивный"),
            ):
                path = paths[paths.strategy == strategy_id(tau, reserve, prefix=prefix)]
                ax.plot(
                    path.time,
                    path.equity / 1000,
                    line,
                    color=color,
                    label=f"τ={tau}, {label}",
                    lw=1.1,
                )
        time_axis(ax)
        style(ax, "Капитал, тыс. USDC" if ax == axes[0, 0] else "")
        ax.set_title(title + " · 2025")
    axes[0, 0].legend(frameon=False, loc="best", fontsize=7.4)
    finish(fig, "matched_equity", png=True)

    effects = pd.read_csv(OUT / "management_effects.csv")
    effects = effects[effects.reserve == reserve]
    fig, ax = plt.subplots(figsize=(6, 2.6), layout="constrained")
    positions = range(len(samples))
    for j, (tau, color) in enumerate(zip(widths, colors)):
        values = effects[effects.tau == tau].set_index("sample").delta_pnl_reset
        ax.bar(
            [i + (j - 0.5) * 0.3 for i in positions],
            [values[sample] / 1000 for sample, _, _ in samples],
            width=0.28,
            color=color,
            label=f"τ={tau}",
        )
    ax.set_xticks(list(positions), [label for _, label, _ in samples])
    style(ax, "Активный − пассивный, тыс. USDC")
    ax.legend(frameon=False)
    finish(fig, "management_pnl", png=True)

    fig, axes = plt.subplots(
        1, len(samples), figsize=(7.1, 2.5), squeeze=False, layout="constrained"
    )
    re = pd.read_csv(OUT / "reserve_effects.csv")
    for ax, (sample, label, _) in zip(axes[0], samples):
        for tau, color in zip(widths, colors):
            data = re[(re["sample"] == sample) & (re.tau == tau)]
            ax.plot(
                data.reserve * 100,
                data.delta_pnl / 1000,
                color=color,
                marker="o",
                ms=3,
                label=f"τ={tau}",
            )
        ax.axhline(0, color=GREY, lw=0.7)
        ax.set_title(label)
        style(ax, "ΔPnL к резерву 0%, тыс. USDC", "Резерв, %")
    axes[0, 0].legend(frameon=False)
    finish(fig, "reserve_effect", png=True)

    data = pd.read_csv(OUT / "recheck_episode.csv")
    tau = audit["tau_stress"]
    fig, axes = plt.subplots(
        1, len(samples), figsize=(7.8, 2.5), squeeze=False, layout="constrained"
    )
    for ax, (sample, label, (_, paths, _)) in zip(axes[0], samples):
        decision = data[
            (data["sample"] == sample)
            & (data.action == "cancel")
            & (data.stage == "first_decision")
        ]
        for flag, color, name in ((False, BLUE, "Всегда"), (True, TEAL, "Проверка")):
            path = paths[paths.strategy == strategy_id(tau, reserve, flag)]
            ax.plot(path.time, path.equity / 1000, color=color, label=name, lw=1.05)
        if not decision.empty:
            ax.axvline(
                pd.Timestamp(decision.time.iat[0]),
                color=ORANGE,
                ls=":",
                label="Первая отмена",
            )
        ax.set_title(label)
        time_axis(ax)
        style(ax, "Капитал, тыс. USDC")
    axes[0, 0].legend(frameon=False, fontsize=8)
    finish(fig, "recheck_paths", png=True)

    decomp = pd.read_csv(OUT / "recheck_decomposition.csv")
    data = decomp[decomp.tau == tau].set_index("sample")
    fields = {
        "price_exposure": "Экспозиция WETH",
        "inventory_move": "Состав AMM",
        "lp_fee": "Комиссии LP",
        "fee_revaluation": "Курс начислений",
        "direct_cost_contribution": "Газ и обмены",
        "delta_pnl": "Чистый эффект",
    }
    fig, ax = plt.subplots(figsize=(6.3, 3.0), layout="constrained")
    for j, (sample, label, _) in enumerate(samples):
        ax.barh(
            [i + (j - 0.5) * 0.34 for i in range(len(fields))],
            [data.loc[sample, key] / 1000 for key in fields],
            height=0.32,
            color=colors[j],
            label=label,
        )
    ax.set_yticks(range(len(fields)), fields.values())
    ax.invert_yaxis()
    ax.axvline(0, color=GREY, lw=0.65)
    style(ax, "", "Вклад в ΔPnL, тыс. USDC")
    ax.legend(frameon=False)
    finish(fig, "recheck_attribution", png=True)


def plot_execution_delays(audit, with_validation):
    specs = [("delays.csv", "25.02–11.04.2025")]
    if with_validation:
        specs.append(("delays_validation.csv", "11.04–11.07.2025"))
    fig, axes = plt.subplots(
        1,
        len(specs),
        figsize=(8.3, 3.7),
        sharey=True,
        squeeze=False,
    )
    labels = {False: "обычное исполнение", True: "проверка цены"}
    widths = sorted({audit["tau_stress"], audit["tau_economic"]})
    for i, (ax, (file, title)) in enumerate(zip(axes[0], specs)):
        data = pd.read_csv(OUT / file)
        data = data[data.reserve == audit["chosen_reserve"]]
        for tau, color in zip(widths, (TEAL, BLUE)):
            for flag, line, marker in ((False, "-", "o"), (True, "--", "s")):
                selected = data[(data.tau == tau) & (data.recheck == flag)]
                ax.plot(
                    selected.delay_blocks,
                    selected.pnl / 1000,
                    line,
                    marker=marker,
                    ms=4,
                    color=color,
                    label=f"τ={tau}, {labels[flag]}",
                )
        ax.set_xticks(sorted(data.delay_blocks.unique()))
        ax.set_title(title)
        ax.axhline(0, lw=0.6, color=GREY)
        style(ax, "PnL, тыс. USDC" if i == 0 else "", "Задержка, блоки")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", frameon=False, ncol=2)
    fig.subplots_adjust(top=0.77, bottom=0.16, wspace=0.14)
    finish(fig, "execution_delays", png=True)
