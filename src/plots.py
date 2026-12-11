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


def finish(fig, name):
    fig.savefig(
        OUT / f"{name}.pdf",
        bbox_inches="tight",
        pad_inches=0.08,
        metadata={"CreationDate": None},
    )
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
        ("hold_" + tag, "Хранение", GREY),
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
