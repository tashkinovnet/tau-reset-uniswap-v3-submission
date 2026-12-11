"""Тесты формул, правил исполнения и сохранённых результатов."""

from dataclasses import replace
from math import isclose, log, sqrt
from unittest import TestCase, main

import numpy as np
import pandas as pd

from config import CFG, OUT, data_dir, strategy_id
from market import Q96, fee_units, load, price_from_tick, price_from_x96
from metrics import coverage, metrics, own_dates, passive_il
from run import calibrate, choose, partition, upstream_reference
from strategies import (
    active_tick,
    bounds,
    lp_run,
    outside_range,
    passive_benchmark,
    tick_bounds,
)
from fractal.core.entities import (
    UniswapV3LPConfig,
    UniswapV3LPEntity,
    UniswapV3LPGlobalState,
)


class Formulas(TestCase):
    def test_decimals_and_inverse_tick(self):
        for tick in (193800, 200040, 202200):
            price = price_from_tick(tick)
            x96 = round(Q96 * 1.0001 ** (tick / 2))
            self.assertAlmostEqual(price_from_x96(x96), price, places=9)
            self.assertEqual(round(log(1e12 / price, 1.0001)), tick)

    def test_bounds_and_activity(self):
        a, b = tick_bounds(200003, 15)
        self.assertEqual((a, b), (199080, 200880))
        lo, hi = bounds(200003, 15)
        self.assertTrue(lo < price_from_tick(200003) < hi)
        self.assertTrue(active_tick(a, a, b))
        self.assertFalse(active_tick(b, a, b))
        self.assertFalse(active_tick(a - 1, a, b))
        self.assertTrue(active_tick(b - 1, a, b))
        self.assertFalse(outside_range(lo, lo, hi))
        self.assertFalse(outside_range(hi, lo, hi))

    def test_token_amounts(self):
        lp = UniswapV3LPEntity(UniswapV3LPConfig(token0_decimals=6, token1_decimals=18))
        lp.update_state(UniswapV3LPGlobalState(price=4))
        lp.action_deposit(1000)
        lp.action_open_position(1000, 1, 9)
        liquidity = lp.internal_state.liquidity
        for price in (0.5, 1, 4, 9, 10):
            lp.update_state(UniswapV3LPGlobalState(price=price))
            root = min(3, max(1, sqrt(price)))
            self.assertAlmostEqual(lp.stable_amount, liquidity * (root - 1))
            self.assertAlmostEqual(lp.volatile_amount, liquidity * (1 / root - 1 / 3))
        self.assertEqual(lp.volatile_amount, 0)

    def test_fee_clipping(self):
        f = CFG["swap_fee"] / (1 - CFG["swap_fee"])
        cases = [
            ([1, 1.5], (0, 0)),
            ([2.5, 2.5], (0, 0)),
            ([2, 3], (f, 0)),
            ([1, 4], (f, 0)),
            ([4, 1], (0, f / 6)),
            ([1, 4, 1], (f, f / 6)),
            ([2.5, 2.25], (0, f * (1 / 2.25 - 1 / 2.5))),
        ]
        for prices, expected in cases:
            self.assertTrue(np.allclose(fee_units(np.asarray(prices), 4, 9), expected))

    def test_peak_to_trough(self):
        f = pd.DataFrame(
            dict(
                equity=[90, 120, 88, 115],
                gas=0,
                swap_cost=0,
                lp_fee=0,
                swap_fee_paid=0,
                slippage_paid=0,
                turnover=0,
                resets=0,
                signals=0,
                canceled=0,
            )
        )
        result = metrics(f, pd.DataFrame(), 100)
        self.assertAlmostEqual(result["pnl"], 15)
        self.assertAlmostEqual(result["mdd_pct"], 100 * (1 - 88 / 120))

    def test_coverage(self):
        frame = pd.DataFrame(
            dict(
                block=[1, 2], time=[1, 2], price=[2.0, 2.0], pre_action_cash=[5.0, 15.0]
            )
        )
        out = coverage(frame, [1, 2], 10.0)
        self.assertEqual(list(out.coverage), [0.5, 1.0])
        self.assertEqual(list(out.gap), [5.0, 0.0])


class Historical(TestCase):
    @classmethod
    def setUpClass(cls):
        bars, cls.audit = load()
        cls.train, cls.test = partition(bars, CFG["train_last_block"])
        cls.ranked = calibrate(cls.train)
        cls.tau = choose(cls.ranked, CFG["min_train_down_signals"])
        cls.base, cls.orders = lp_run(cls.test, cls.tau, 0.1)
        cls.rechecked, cls.rechecked_orders = lp_run(
            cls.test, cls.tau, 0.1, recheck=True
        )

    def test_data_and_split(self):
        self.assertEqual(self.audit["data_sha256"], CFG["source_hashes"])
        self.assertEqual(self.audit["swaps"], 50968)
        self.assertEqual(self.audit["blocks"], 2161)
        self.assertIs(self.train[-1], self.test[0])
        self.assertEqual(len(self.train) - 1 + len(self.test) - 1, 2160)
        if CFG.get("validation_hashes"):
            extension, audit = load(True)
            self.assertEqual(audit["data_sha256"], CFG["validation_hashes"])
            self.assertEqual(extension[0].price, self.test[-1].price)
            self.assertEqual(extension[0].block, self.test[-1].block)

    def test_calibration_and_legacy(self):
        self.assertEqual(choose(self.ranked, 0), 30)
        self.assertEqual(self.tau, 15)
        self.assertAlmostEqual(self.base.equity.iloc[-1], 78105.7734230111, places=7)

    def test_reference(self):
        replay = upstream_reference()
        self.assertAlmostEqual(
            replay["rerun_final"], replay["archived_final"], places=7
        )

    def test_delay_and_cancel(self):
        for recheck, orders in [(False, self.orders), (True, self.rechecked_orders)]:
            resolved = orders[orders.action != "pending"]
            self.assertTrue(
                (
                    (resolved.execution_block - resolved.signal_block)
                    == CFG["decision_every_blocks"]
                ).all()
            )
            self.assertTrue(
                (resolved.action.eq("cancel") == (resolved.returned & recheck)).all()
            )
        self.assertEqual(self.orders.returned.sum(), 2)
        self.assertEqual(self.rechecked_orders.action.eq("cancel").sum(), 3)
        self.assertTrue(
            (
                self.rechecked_orders.loc[
                    self.rechecked_orders.action == "cancel", "execution_gas"
                ]
                == 0
            ).all()
        )

    def test_prefix_and_current_state(self):
        for path, recheck in [(self.base, False), (self.rechecked, True)]:
            prefix, orders = lp_run(self.test[:501], self.tau, 0.1, recheck=recheck)
            pd.testing.assert_frame_equal(
                prefix, path.iloc[:501].reset_index(drop=True)
            )
            for order in orders.itertuples():
                self.assertIn(order.signal_block, prefix.block.to_numpy())
                if order.action != "pending":
                    self.assertLessEqual(order.execution_block, prefix.block.iloc[-1])

    def test_no_double_count_and_initial_gas(self):
        bar = self.test[0]
        next_bar = replace(
            bar,
            block=bar.block + 300,
            time=bar.time + pd.Timedelta(hours=1),
            path=np.sqrt([bar.price, bar.price * 1.01, bar.price]),
        )
        path, _ = lp_run([bar, next_bar], 15, 0.1, passive=True)
        a, b = path.iloc[0], path.iloc[1]
        self.assertAlmostEqual(a.equity + a.gas + a.swap_cost, CFG["initial_usdc"])
        self.assertAlmostEqual(b.equity - a.equity, b.lp_fee)
        self.assertAlmostEqual(b.fee_usdc + b.fee_weth * b.price, b.lp_fee)
        muted, _ = lp_run([bar, next_bar], 15, 0.1, passive=True, fee_scale=0.0)
        self.assertAlmostEqual(muted.equity.iloc[-1], a.equity)
        self.assertAlmostEqual(muted.lp_fee.iloc[-1], 0)

    def test_accounting_reconciles(self):
        p = self.rechecked
        net = (
            p.price_exposure
            + p.inventory_move
            + p.lp_fee
            + p.fee_revaluation
            - p.gas
            - p.swap_cost
        )
        self.assertTrue(np.allclose(net, p.equity - CFG["initial_usdc"], atol=1e-7))
        self.assertTrue(
            np.allclose(p.swap_cost, p.swap_fee_paid + p.slippage_paid, atol=1e-7)
        )
        self.assertTrue((p.cash >= 0).all())

    def test_parameters_and_fixed_cost(self):
        for kind in ("hold", "v2"):
            frame = passive_benchmark(self.test, 15, kind, reserve=0.1, capital=25000)
            self.assertAlmostEqual(
                frame.equity.iloc[0] + frame.swap_cost.iloc[0] + frame.gas.iloc[0],
                25000,
            )
            if kind == "v2":
                self.assertAlmostEqual(frame.pre_action_cash.iloc[-1], 2500)
        path, orders = lp_run(self.test, 30, 0.15, capital=25000, delay=2)
        self.assertEqual(path.gas.iloc[0], CFG["gas_mint_usdc"])
        self.assertTrue(
            ((orders.execution_block - orders.signal_block).dropna() == 600).all()
        )

    def test_common_and_own_events(self):
        original, _ = lp_run(self.test, 15)
        dates = own_dates(self.orders)
        self.assertEqual(len(dates), 7)
        saved = pd.read_csv(OUT / "stress_events.csv")
        panel = saved[saved.basis == "common"]
        for _, part in panel.groupby("strategy"):
            self.assertEqual(list(part.block), dates)
        for p in (original, self.base):
            cover = coverage(p, dates, 15000)
            self.assertTrue(
                np.allclose(cover.coverage, np.minimum(1, cover.free_usdc / 15000))
            )
            self.assertTrue(
                np.allclose(cover.gap, np.maximum(0, 15000 - cover.free_usdc))
            )
        full, _ = lp_run(self.test, 15, 0.15)
        self.assertTrue((coverage(full, dates, 15000).gap == 0).all())

    def test_generated_tables_and_calendar(self):
        original = pd.read_csv(OUT / "metrics.csv").set_index("strategy")
        key = strategy_id(15, 0.1)
        p = self.base
        for name, value in metrics(p, self.orders).items():
            self.assertTrue(
                isclose(value, original.loc[key, name], rel_tol=1e-8, abs_tol=1e-8),
                name,
            )
        regime = pd.read_csv(OUT / "regimes.csv")
        rows = regime[regime.strategy == key]
        bytime = p.set_index("time")
        for r in rows.itertuples():
            self.assertAlmostEqual(
                r.pnl, bytime.loc[r.end, "equity"] - bytime.loc[r.start, "equity"]
            )
        self.assertEqual(passive_il(p.iloc[:2]).il_pct.iloc[0], 0)


if __name__ == "__main__":
    main(verbosity=2)
