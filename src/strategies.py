"""Оценка портфелей и исполнение поручений на сетке снимков Ethereum."""

from math import sqrt
from numbers import Integral

import pandas as pd

from market import CFG, fee_units, price_from_tick
from fractal.core.entities import (
    UniswapV3LPConfig,
    UniswapV3LPEntity,
    UniswapV3LPGlobalState,
)


def tick_bounds(tick, tau):
    spacing = CFG["tick_spacing"]
    center = round(tick / spacing) * spacing
    return center - tau * spacing, center + tau * spacing


def bounds(tick, tau):
    lower, upper = tick_bounds(tick, tau)
    return price_from_tick(upper), price_from_tick(lower)


def active_tick(tick, lower, upper):
    """slot0.tick задаёт состояние при точном пересечении границы."""
    return lower <= tick < upper


def outside_range(price, lower, upper):
    """Сигнал стратегии использует строгий выход цены за обе границы."""
    return price < lower or price > upper


def opening_eth_share(bar, tau):
    lo, hi = bounds(bar.tick, tau)
    root = sqrt(bar.price)
    stable = root - sqrt(lo)
    weth_value = (1 / root - 1 / sqrt(hi)) * bar.price
    return weth_value / (stable + weth_value)


def lp_run(
    bars,
    tau,
    reserve=0.0,
    *,
    passive=False,
    mix=False,
    recheck=False,
    cost_scale=1.0,
    gas_scale=None,
    slippage_scale=None,
    fee_scale=1.0,
    delay=None,
    capital=None,
):
    """Позицию ведёт Fractal, комиссии начисляются по пересечённым интервалам."""
    capital = CFG["initial_usdc"] if capital is None else capital
    delay = CFG["default_execution_delay"] if delay is None else delay
    fee_rate = CFG["swap_fee"]
    gas_scale = cost_scale if gas_scale is None else gas_scale
    slippage_scale = cost_scale if slippage_scale is None else slippage_scale
    slippage = CFG["slippage"] * slippage_scale
    rate = fee_rate + slippage
    mint = CFG["gas_mint_usdc"] * gas_scale
    close = CFG["gas_close_usdc"] * gas_scale
    lp = UniswapV3LPEntity(
        UniswapV3LPConfig(
            token0_decimals=6,
            token1_decimals=18,
            pool_fee_rate=fee_rate,
            slippage_pct=slippage,
        )
    )
    if (
        not bars
        or not 0 <= reserve < 1
        or capital * (1 - reserve) <= mint
        or not isinstance(delay, Integral)
        or delay < 1
    ):
        raise ValueError("Недопустимая выборка, доля резерва, капитал или задержка")
    trades = []
    lp.attach_execution_recorder(
        lambda action, volume, cost: trades.append((volume, cost))
    )
    external_usdc = capital * reserve
    external_eth = 0.0
    if mix:
        spend = external_usdc * opening_eth_share(bars[0], tau)
        external_eth = spend * (1 - rate) / bars[0].price
        external_usdc -= spend
        trades.append((spend, spend * rate))
    lp.action_deposit(capital * (1 - reserve))

    fee0 = fee1 = earned = gas = 0.0
    price_exposure = inventory_move = fee_revaluation = 0.0
    turnover = trading_cost = 0.0
    signals = resets = canceled = scored = 0
    pending = None
    rows, orders = [], []
    tick_low = tick_high = 0
    state = lp.internal_state
    previous_price = bars[0].price
    active_seconds = elapsed = 0.0

    for i, bar in enumerate(bars):
        price = bar.price
        prior_principal = lp.balance if lp.is_position else state.cash
        prior_eth = lp.volatile_amount if lp.is_position else 0.0
        delta_price = price - previous_price
        price_exposure += (prior_eth + external_eth) * delta_price
        fee_revaluation += fee1 * delta_price

        f0 = f1 = 0.0
        if lp.is_position:
            f0, f1 = fee_units(bar.path, state.price_lower, state.price_upper)
            f0 *= state.liquidity * fee_scale
            f1 *= state.liquidity * fee_scale
            fee0 += f0
            fee1 += f1
            earned += f0 + f1 * price
        lp.update_state(UniswapV3LPGlobalState(price=price))
        inventory_move += lp.balance - prior_principal - prior_eth * delta_price
        free = external_usdc + state.cash  # USDC доступные до операций в этом блоке
        before = (lp.stable_amount, lp.volatile_amount, fee0, fee1)
        if i:
            seconds = (bar.time - bars[i - 1].time).total_seconds()
            elapsed += seconds
            active_seconds += seconds * rows[-1]["in_range"]

        execute = i == 0
        if pending is not None and i == pending["index"] + delay:
            returned = not outside_range(price, state.price_lower, state.price_upper)
            execute = not (recheck and returned)
            canceled += not execute
            pending.update(
                execution_block=bar.block,
                execution_time=bar.time,
                execution_price=price,
                returned=returned,
                action="reset" if execute else "cancel",
                usdc_before=before[0],
                weth_before=before[1],
                collect_usdc=fee0 if execute else 0.0,
                collect_weth=fee1 if execute else 0.0,
            )
            if execute:
                lp.action_close_position()
                if fee1 > 0:
                    trades.append((fee1 * price, fee1 * price * rate))
                lp.action_deposit(fee0 + fee1 * price * (1 - rate))
                lp.action_withdraw(close)
                gas += close
                fee0 = fee1 = 0.0
                resets += 1
        if execute:
            tick_low, tick_high = tick_bounds(bar.tick, tau)
            lo, hi = price_from_tick(tick_high), price_from_tick(tick_low)
            lp.action_withdraw(mint)
            gas += mint
            lp.action_open_position(state.cash, lo, hi)

        new_trades = trades[scored:]
        step_trade = sum(cost for _, cost in new_trades)
        turnover += sum(volume for volume, _ in new_trades)
        trading_cost += step_trade
        scored = len(trades)
        if pending is not None and "action" in pending:
            pending.update(
                new_lower=state.price_lower,
                new_upper=state.price_upper,
                new_usdc=lp.stable_amount,
                new_weth=lp.volatile_amount,
                execution_gas=(mint + close) if execute else 0.0,
                execution_trading_cost=step_trade,
            )
            pending = None

        if (
            not passive
            and pending is None
            and outside_range(price, state.price_lower, state.price_upper)
        ):
            signals += 1
            pending = dict(
                index=i,
                signal_block=bar.block,
                signal_time=bar.time,
                signal_price=price,
                old_lower=state.price_lower,
                old_upper=state.price_upper,
                down=price < state.price_lower,
                free_usdc=free,
            )
            orders.append(pending)

        equity = external_usdc + external_eth * price + lp.balance + fee0 + fee1 * price
        # Денежное равенство на каждом снимке, включая газ первого входа.
        explained = (
            price_exposure
            + inventory_move
            + earned
            + fee_revaluation
            - gas
            - trading_cost
        )
        if abs(equity - capital - explained) > 1e-6 or state.cash < -1e-7:
            raise ArithmeticError(f"Нарушен баланс позиции в блоке {bar.block}")
        rows.append(
            dict(
                time=bar.time,
                block=bar.block,
                price=price,
                equity=equity,
                lp_fee=earned,
                fee_usdc=fee0,
                fee_weth=fee1,
                gas=gas,
                swap_fee_paid=turnover * fee_rate,
                slippage_paid=turnover * slippage,
                swap_cost=trading_cost,
                turnover=turnover,
                resets=resets,
                signals=signals,
                canceled=canceled,
                lower=state.price_lower,
                upper=state.price_upper,
                cash=external_usdc + state.cash,
                pre_action_cash=free if i else external_usdc + state.cash,
                principal_usdc=lp.stable_amount,
                principal_weth=lp.volatile_amount,
                interval_fee0=f0,
                interval_fee1=f1,
                in_range=active_tick(bar.tick, tick_low, tick_high),
                share=state.liquidity * 1e12 / bar.pool_liq,
                elapsed=elapsed,
                active_seconds=active_seconds,
                price_exposure=price_exposure,
                inventory_move=inventory_move,
                fee_revaluation=fee_revaluation,
            )
        )
        previous_price = price

    if pending is not None:
        pending["action"] = "pending"
    return pd.DataFrame(rows), pd.DataFrame(orders)


def passive_benchmark(bars, tau, kind, *, reserve=0.0, capital=None):
    """Резерв отделён до входа. Фиксированный газ списывается целиком."""
    capital = CFG["initial_usdc"] if capital is None else capital
    first = bars[0]
    swap_fee = CFG["swap_fee"]
    slippage = CFG["slippage"]
    rate = swap_fee + slippage
    reserve_usdc = capital * reserve
    gas = CFG["hold_gas_usdc"] if kind == "hold" else CFG["gas_mint_usdc"]
    cash = capital - reserve_usdc - gas
    if kind == "hold":
        spend = cash * opening_eth_share(first, tau)
        stable, eth = cash - spend, spend * (1 - rate) / first.price
    elif kind == "v2":
        share = cash / (
            first.reserve_usdc + first.reserve_weth * first.price / (1 - rate)
        )
        units = share * first.supply
        spend = share * first.reserve_weth * first.price / (1 - rate)
    else:
        raise ValueError(f"Неизвестный портфель: {kind}")

    rows = []
    for bar in bars:
        if kind == "v2":
            stable = units * bar.reserve_usdc / bar.supply
            eth = units * bar.reserve_weth / bar.supply
        equity = reserve_usdc + stable + eth * bar.price
        # USDC внутри V2 нельзя использовать без отдельной операции снятия.
        available = reserve_usdc + (stable if kind == "hold" else 0.0)
        rows.append(
            dict(
                time=bar.time,
                block=bar.block,
                price=bar.price,
                equity=equity,
                pre_action_cash=available,
                principal_usdc=stable,
                principal_weth=eth,
                gas=gas,
                turnover=spend,
                resets=0,
                signals=0,
                canceled=0,
                lp_fee=0.0 if kind == "hold" else float("nan"),
                swap_cost=spend * rate,
                swap_fee_paid=spend * swap_fee,
                slippage_paid=spend * slippage,
            )
        )
    return pd.DataFrame(rows)
