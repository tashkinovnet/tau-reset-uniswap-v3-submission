"""Векторные графики для статьи."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from market import OUT

INK, TEAL, ORANGE, SKY = "#162D46", "#007D72", "#C44E2F", "#487BBD"


def finish(fig, ax, name, columns):
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", color="#DDE5EA", lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=5, colors=INK)
    ax.legend(
        frameon=False,
        ncol=columns,
        loc="lower left",
        bbox_to_anchor=(0, 1.01),
        borderaxespad=0,
        columnspacing=1.4,
        fontsize=9.3,
    )
    ax.margins(x=0.008)
    fig.savefig(
        OUT / f"{name}.pdf",
        bbox_inches="tight",
        pad_inches=0.05,
        metadata={"CreationDate": None},
    )
    plt.close(fig)


def plot_results(paths, metrics, events, tau):
    plt.rcParams.update({"font.size": 9.5, "text.color": INK, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(7.4, 2.55))
    base = paths[paths.strategy == "tau_10"]
    hits = events[events.strategy == "tau_10"]
    ax.fill_between(
        base.time,
        base.lower,
        base.upper,
        step="post",
        color="#D4ECE8",
        label=f"Диапазон при τ = {tau}",
    )
    for column in ("lower", "upper"):
        ax.step(base.time, base[column], where="post", color=TEAL, lw=0.8)
    ax.plot(base.time, base.price, lw=1, color=INK, label="Цена WETH, USDC")
    ax.scatter(hits.time, hits.price, color=ORANGE, s=22, zorder=4, label="Выход вниз")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
    finish(fig, ax, "range", 3)
    fig, ax = plt.subplots(figsize=(7.4, 2.6))
    styles = [
        ("hold", "Хранение", "#728095", 1.1),
        ("v2", "V2", SKY, 1.1),
        ("v3_passive", "V3 пассивная", "#AA8B65", 1.1),
        ("tau_0", "Без резерва", ORANGE, 1.1),
        ("tau_10", "Резерв 10%", TEAL, 1.55),
    ]
    for code, label, color, width in styles:
        part = paths[paths.strategy == code]
        ax.plot(part.time, part.equity / 1000, color=color, lw=width, label=label)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
    finish(fig, ax, "equity", 5)
    fig, ax = plt.subplots(figsize=(7.4, 1.75))
    m = metrics.set_index("strategy").loc[["tau_0", "tau_5", "tau_10", "tau_20"]]
    x = [0, 5, 10, 20]
    ax.plot(
        x,
        m.pnl / 1000,
        color=TEAL,
        marker="o",
        lw=1.8,
        label="Чистый результат, тыс. USDC",
    )
    for i, (r, (_, row)) in enumerate(zip(x, m.iterrows())):
        ax.annotate(
            f"покрытие {row.avg_coverage_pct:.1f}%".replace(".", ","),
            (r, row.pnl / 1000),
            xytext=(0, 10),
            textcoords="offset points",
            ha=["left", "center", "center", "right"][i],
            fontsize=8.8,
        )
    ax.set_xticks(x, [f"{r}%" for r in x])
    ax.set_ylim(-25.2, -17.6)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}"))
    finish(fig, ax, "reserve", 1)
