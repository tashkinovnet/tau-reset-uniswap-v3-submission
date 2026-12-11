"""Метрики и единый сценарий заявки на заданных блоках."""

from math import sqrt

import numpy as np
import pandas as pd

from config import CFG


def own_dates(orders):
    if orders.empty:
        return []
    return orders.loc[orders.down, "signal_block"].tolist()


def coverage(path, blocks, claim):
    """Каждая заявка независима. В портфеле учитывается USDC до операций."""
    events = (
        path.set_index("block")
        .loc[blocks, ["time", "price", "pre_action_cash"]]
        .reset_index()
    )
    events = events.rename(columns={"pre_action_cash": "free_usdc"})
    events["claim"] = claim
    events["coverage"] = (events.free_usdc / claim).clip(upper=1)
    events["gap"] = (claim - events.free_usdc).clip(lower=0)
    return events


def coverage_summary(events):
    result = {"events": len(events)}
    if not events.empty:
        result.update(
            avg_coverage_pct=100 * events.coverage.mean(),
            min_coverage_pct=100 * events.coverage.min(),
            fully_covered_pct=100 * (events.gap == 0).mean(),
            avg_gap=events.gap.mean(),
            max_gap=events.gap.max(),
        )
    return result


def metrics(path, orders, capital=None):
    capital = CFG["initial_usdc"] if capital is None else capital
    equity = np.r_[capital, path.equity.to_numpy()]
    end = path.iloc[-1]
    result = dict(
        final=end.equity,
        pnl=end.equity - capital,
        return_pct=100 * (end.equity / capital - 1),
        mdd_pct=100 * (1 - equity / np.maximum.accumulate(equity)).max(),
        fee=end.lp_fee,
        gas=end.gas,
        swap_fee_paid=end.swap_fee_paid,
        slippage_paid=end.slippage_paid,
        swap_cost=end.swap_cost,
        total_cost=end.swap_cost + end.gas,
        turnover=end.turnover,
        relative_turnover=end.turnover / capital,
        resets=int(end.resets),
        signals=int(end.signals),
        canceled=int(end.canceled),
        pending=int(end.signals - end.resets - end.canceled),
        own_down=len(own_dates(orders)),
    )
    if "share" in path:
        active = path.loc[path.in_range, "share"]
        result.update(
            max_ratio_pct=100 * path.share.max(),
            median_ratio_pct=100 * path.share.median(),
            p95_ratio_pct=100 * path.share.quantile(0.95),
            high_ratio_frequency_pct=100
            * (path.share > CFG["high_liquidity_ratio"]).mean(),
            active_median_ratio_pct=100 * active.median(),
            active_p95_ratio_pct=100 * active.quantile(0.95),
            active_max_ratio_pct=100 * active.max(),
            active_high_ratio_frequency_pct=100
            * (active > CFG["high_liquidity_ratio"]).mean(),
            active_max_hypothetical_share_pct=100 * (active / (1 + active)).max(),
            grid_in_range_pct=100 * path.in_range.mean(),
            time_in_range_pct=100 * end.active_seconds / end.elapsed
            if end.elapsed
            else np.nan,
        )
    return result


def passive_il(path):
    """IL чистой позиции без cash, комиссий и издержек, относительно её входа."""
    entry = path.iloc[0]
    lo, hi = sqrt(entry.lower), sqrt(entry.upper)
    root = np.sqrt(path.price).clip(lower=lo, upper=hi)
    root_entry = sqrt(entry.price)
    weth_per_l, usdc_per_l = 1 / root - 1 / hi, root - lo
    lp = usdc_per_l + weth_per_l * path.price
    hold = root_entry - lo + (1 / root_entry - 1 / hi) * path.price
    return path[["time", "block", "price"]].assign(il_pct=100 * (lp / hold - 1))


def windows(path, days=None):
    """Полные календарные окна UTC. Режим определяем после окончания окна."""
    rule = pd.Timedelta(days=CFG["regime_days"] if days is None else days)
    first_day = path.time.iloc[0].ceil("D")
    boundaries = pd.date_range(first_day, path.time.iloc[-1], freq=rule)
    points = path.time.searchsorted(boundaries)
    out = []
    for day, left, right in zip(boundaries, points[:-1], points[1:]):
        a, b = path.iloc[left], path.iloc[right]
        market_pct = 100 * (b.price / a.price - 1)
        threshold = CFG["regime_threshold_pct"]
        regime = (
            "up"
            if market_pct > threshold
            else "down"
            if market_pct < -threshold
            else "sideways"
        )
        out.append(
            dict(
                calendar_start=day,
                start=a.time,
                end=b.time,
                regime=regime,
                weth_return_pct=market_pct,
                portfolio_return_pct=100 * (b.equity / a.equity - 1),
                pnl=b.equity - a.equity,
            )
        )
    return out
