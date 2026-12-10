"""Учёт резерва, открытых позиций и отложенных перестроек."""

from math import sqrt

import pandas as pd

from market import CFG, fee_units
from fractal.core.entities import (
    UniswapV3LPConfig,
    UniswapV3LPEntity,
    UniswapV3LPGlobalState,
)

CAP = CFG["initial_usdc"]
CLAIM = CFG["claim_usdc"]


def bounds(tick, tau):
    spacing = CFG["tick_spacing"]
    center = round(tick / spacing) * spacing
    # Рост тика соответствует снижению цены WETH в USDC.
    return tuple(
        1e12 / 1.0001**t for t in (center + tau * spacing, center - tau * spacing)
    )


def opening_eth_share(bar, tau):
    lo, hi = bounds(bar.tick, tau)
    p = bar.price
    a = sqrt(p) - sqrt(lo)
    b = (1 / sqrt(p) - 1 / sqrt(hi)) * p
    return b / (a + b)


def lp_run(
    bars, tau, reserve=0.0, *, passive=False, mix=False, cost_scale=1.0, fee_scale=1.0
):
    """Храним комиссии в исходных токенах. На последнем шаге оцениваем открытую позицию."""
    rate = CFG["swap_fee"] + CFG["slippage"] * cost_scale
    mint = CFG["gas_mint_usdc"] * cost_scale
    close = CFG["gas_close_usdc"] * cost_scale
    e = UniswapV3LPEntity(
        UniswapV3LPConfig(
            token0_decimals=6,
            token1_decimals=18,
            pool_fee_rate=CFG["swap_fee"],
            slippage_pct=CFG["slippage"] * cost_scale,
        )
    )
    ledger = []
    e.attach_execution_recorder(
        lambda action, volume, cost: ledger.append((volume, cost))
    )
    outside = CAP * reserve
    idle_eth = 0.0
    if mix:
        spend = outside * opening_eth_share(bars[0], tau)
        idle_eth = spend * (1 - rate) / bars[0].price
        outside -= spend
        ledger.append((spend, spend * rate))
    e.action_deposit(CAP * (1 - reserve))
    fee0 = fee1 = earned = gas = 0.0
    resets = 0
    pending = False
    rows, events = [], []
    for i, b in enumerate(bars):
        p = b.price
        st = e.internal_state
        if e.is_position:
            f0, f1 = fee_units(b.path, st.price_lower, st.price_upper)
            f0 *= st.liquidity * fee_scale
            f1 *= st.liquidity * fee_scale
            fee0 += f0
            fee1 += f1
            earned += f0 + f1 * p
        # Fractal переоценивает позицию. Комиссии до сбора учитываем отдельно.
        e.update_state(UniswapV3LPGlobalState(price=p))
        if i == 0 or pending:
            if pending:
                e.action_close_position()
                if fee1 > 0:
                    ledger.append((fee1 * p, fee1 * p * rate))
                e.action_deposit(fee0 + fee1 * p * (1 - rate))
                e.action_withdraw(close)
                gas += close
                fee0 = fee1 = 0.0
                resets += 1
            lo, hi = bounds(b.tick, tau)
            e.action_withdraw(mint)
            gas += mint
            e.action_open_position(st.cash, lo, hi)
            pending = False
        down = p < st.price_lower
        up = p > st.price_upper
        if not passive and (down or up):
            pending = True  # поручение исполняется на следующем наблюдении
            if down:
                free = outside + st.cash
                events.append(
                    dict(
                        time=b.time,
                        block=b.block,
                        price=p,
                        lower=st.price_lower,
                        reserve=outside,
                        free_usdc=free,
                        claim=CLAIM,
                        coverage=min(1.0, free / CLAIM),
                        gap=max(0.0, CLAIM - free),
                    )
                )
        equity = outside + idle_eth * p + e.balance + fee0 + fee1 * p
        rows.append(
            dict(
                time=b.time,
                block=b.block,
                price=p,
                equity=equity,
                lp_fee=earned,
                gas=gas,
                swap_cost=sum(c for _, c in ledger),
                turnover=sum(v for v, _ in ledger),
                resets=resets,
                lower=st.price_lower,
                upper=st.price_upper,
                cash=outside + st.cash,
                in_range=st.price_lower <= p < st.price_upper,
                share=e.internal_state.liquidity * 1e12 / b.pool_liq,
            )
        )
        assert equity > 0 and st.cash >= -1e-7
    return pd.DataFrame(rows), pd.DataFrame(events)


def passive_benchmark(bars, tau, kind):
    b = bars[0]
    p0 = b.price
    rate = CFG["swap_fee"] + CFG["slippage"]
    gas = 3.0 if kind == "hold" else CFG["gas_mint_usdc"]
    cash = CAP - gas
    if kind == "hold":
        spend = cash * opening_eth_share(b, tau)
        stable, eth = cash - spend, spend * (1 - rate) / p0
    else:
        assert kind == "v2"
        # Расходы на покупку WETH уменьшают доступную долю резервов V2.
        share = cash / (b.reserve_usdc + b.reserve_weth * p0 / (1 - rate))
        units = share * b.supply
        spend = share * b.reserve_weth * p0 / (1 - rate)
    rows = []
    for b in bars:
        if kind == "v2":
            stable = units * b.reserve_usdc / b.supply
            eth = units * b.reserve_weth / b.supply
        rows.append(
            dict(
                time=b.time,
                block=b.block,
                price=b.price,
                equity=stable + eth * b.price,
                gas=gas,
                turnover=spend,
                resets=0,
                lp_fee=0.0 if kind == "hold" else float("nan"),
                swap_cost=spend * rate,
            )
        )
    return pd.DataFrame(rows)
