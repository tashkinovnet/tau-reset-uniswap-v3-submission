"""Тесты формул, правил исполнения и сохранённых результатов."""

from dataclasses import replace
from math import isclose, log, sqrt
from unittest import TestCase, main

import numpy as np
import pandas as pd

from config import CFG, OUT, strategy_id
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


class MatchedResults(TestCase):
    @classmethod
    def setUpClass(cls):
        import json

        cls.audit = json.loads((OUT / "audit.json").read_text())
        cls.samples = {}
        for sample, suffix, extension in (
            ("original", "", ".csv"),
            ("validation", "_validation", ".csv.gz"),
        ):
            if sample == "validation" and "validation" not in cls.audit:
                continue
            cls.samples[sample] = (
                pd.read_csv(OUT / f"metrics{suffix}.csv").set_index("strategy"),
                pd.read_csv(OUT / f"paths{suffix}{extension}", low_memory=False),
                pd.read_csv(OUT / f"orders{suffix}.csv"),
            )

    def test_matched_entries_and_benchmarks(self):
        for sample, (table, paths, _) in self.samples.items():
            for tau in {self.audit["tau_economic"], self.audit["tau_stress"]}:
                for r in CFG["reserve_fractions"]:
                    with self.subTest(sample=sample, tau=tau, reserve=r):
                        a, p, h = [
                            strategy_id(tau, r, prefix=k)
                            for k in ("tau", "passive", "hold")
                        ]
                        data = [
                            paths[paths.strategy == key].reset_index(drop=True)
                            for key in (a, p, h)
                        ]
                        for base in data[1:]:
                            pd.testing.assert_frame_equal(
                                data[0][["block", "time", "price"]],
                                base[["block", "time", "price"]],
                            )
                        columns = [
                            "lower",
                            "upper",
                            "principal_weth",
                            "principal_usdc",
                            "equity",
                            "cash",
                            "gas",
                            "swap_cost",
                            "share",
                        ]
                        pd.testing.assert_series_equal(
                            data[0].loc[0, columns], data[1].loc[0, columns]
                        )
                        for entry in (d.iloc[0] for d in data):
                            self.assertAlmostEqual(
                                entry.equity + entry.gas + entry.swap_cost,
                                CFG["initial_usdc"],
                            )
                        self.assertTrue(
                            (data[1][["resets", "signals", "canceled"]] == 0)
                            .all()
                            .all()
                        )
                        hold = data[2].iloc[0]
                        lp = data[0].iloc[0]
                        # Сопоставляем пропорции до разных затрат на вход.
                        self.assertAlmostEqual(
                            hold.turnover / (CFG["initial_usdc"] * (1 - r) - hold.gas),
                            lp.turnover / (CFG["initial_usdc"] * (1 - r) - lp.gas),
                        )
                        for base, key in (("hold", h), ("passive", p)):
                            self.assertAlmostEqual(
                                table.loc[a, f"pnl_vs_{base}"],
                                table.loc[a, "pnl"] - table.loc[key, "pnl"],
                            )
                            check = strategy_id(tau, r, True)
                            if check in table.index:
                                self.assertAlmostEqual(
                                    table.loc[check, f"pnl_vs_{base}"],
                                    table.loc[check, "pnl"] - table.loc[key, "pnl"],
                                )

    def test_effects_and_decomposition(self):
        pairs = pd.read_csv(OUT / "management_effects.csv").set_index(
            ["sample", "tau", "reserve"]
        )
        factors = pd.read_csv(OUT / "factor_effects.csv")
        for (sample, tau, r), effect in pairs.iterrows():
            values = self.samples[sample][0]
            a, p = [
                values.loc[strategy_id(tau, r, prefix=k)] for k in ("tau", "passive")
            ]
            for field, column in (
                ("delta_pnl_reset", "pnl"),
                ("delta_mdd_pp", "mdd_pct"),
                ("delta_fees", "fee"),
                ("delta_costs", "total_cost"),
            ):
                self.assertAlmostEqual(effect[field], a[column] - p[column])
        for row in factors.itertuples():
            table = self.samples[row.sample][0]

            def pnl(tau, r, prefix):
                return table.loc[strategy_id(int(tau), r, prefix=prefix), "pnl"]

            if row.rule == "width-by-management":
                expected = (
                    pairs.loc[(row.sample, row.tau, row.reserve), "delta_pnl_reset"]
                    - pairs.loc[
                        (row.sample, row.reference_tau, row.reserve), "delta_pnl_reset"
                    ]
                )
            elif row.rule == "active-minus-passive":
                expected = pnl(row.tau, row.reserve, "tau") - pnl(
                    row.tau, row.reserve, "passive"
                )
            else:
                prefix = row.rule.split("-")[-1]
                width = row.rule.startswith("width")
                expected = pnl(row.tau, row.reserve, prefix) - pnl(
                    row.reference_tau if width else row.tau,
                    row.reserve if width else 0,
                    prefix,
                )
            self.assertAlmostEqual(row.delta_pnl, expected)
        for row in pd.read_csv(OUT / "recheck_decomposition.csv").itertuples():
            table = self.samples[row.sample][0]
            ordinary, checked = [
                table.loc[strategy_id(row.tau, row.reserve, f)] for f in (False, True)
            ]
            self.assertAlmostEqual(row.delta_pnl, checked.pnl - ordinary.pnl)
            self.assertAlmostEqual(
                row.delta_pnl,
                row.price_exposure
                + row.inventory_move
                + row.lp_fee
                + row.fee_revaluation
                + row.gas
                + row.swap_fee_paid
                + row.slippage_paid,
            )
            self.assertAlmostEqual(
                row.direct_cost_contribution, ordinary.total_cost - checked.total_cost
            )

    def test_order_and_cash_reconciliation(self):
        for _, (table, paths, orders) in self.samples.items():
            for key, path in paths.groupby("strategy"):
                entry, end = path.iloc[0], path.iloc[-1]
                self.assertTrue(
                    np.allclose(
                        path.swap_cost,
                        path.swap_fee_paid + path.slippage_paid,
                        atol=2e-8,
                        rtol=0,
                    )
                )
                row = table.loc[key]
                part = orders[orders.strategy == key]
                counts = part.action.value_counts()
                self.assertEqual(row.signals, len(part))
                for metric, action in (
                    ("resets", "reset"),
                    ("canceled", "cancel"),
                    ("pending", "pending"),
                ):
                    self.assertEqual(row[metric], counts.get(action, 0))
                if not pd.isna(entry.lower):
                    explained = (
                        path.price_exposure
                        + path.inventory_move
                        + path.lp_fee
                        + path.fee_revaluation
                    )
                    self.assertTrue(
                        np.allclose(
                            explained - path.gas - path.swap_cost,
                            path.equity - CFG["initial_usdc"],
                            atol=1e-6,
                            rtol=0,
                        )
                    )
                self.assertAlmostEqual(row.pnl, end.equity - CFG["initial_usdc"])
                settled = part[part.action != "pending"]
                self.assertTrue(
                    (
                        (settled.execution_block - settled.signal_block)
                        == CFG["decision_every_blocks"]
                    ).all()
                )
                canceled = settled[settled.action == "cancel"]
                self.assertTrue(
                    (
                        (canceled.execution_price >= canceled.old_lower)
                        & (canceled.execution_price <= canceled.old_upper)
                    ).all()
                )
                self.assertTrue(
                    (canceled[["execution_trading_cost", "execution_gas"]] == 0)
                    .all()
                    .all()
                )

    def test_validation_prefix_through_first_cancel(self):
        if "validation" not in self.samples:
            self.skipTest("Дополнительная выборка отсутствует")
        bars, _ = load(True)
        r, tau = self.audit["chosen_reserve"], self.audit["tau_stress"]
        path, orders = lp_run(bars, tau, r, recheck=True)
        canceled = orders[orders.action == "cancel"].iloc[0]
        n = next(
            i + 1 for i, bar in enumerate(bars) if bar.block == canceled.execution_block
        )
        prefix, prefix_orders = lp_run(bars[:n], tau, r, recheck=True)
        pd.testing.assert_frame_equal(prefix, path.iloc[:n])
        self.assertEqual(prefix_orders.iloc[-1].action, "cancel")

    def test_article_values_are_from_csv(self):
        from report_tables import num

        m = pd.read_csv(OUT / "management_effects.csv")
        table = (OUT / "generated_management.tex").read_text()
        readme = (OUT.parent / "README.md").read_text()
        reserve = self.audit["chosen_reserve"]
        for row in m[m.reserve == reserve].itertuples():
            source, _, _ = self.samples[row.sample]
            a, p = [
                source.loc[strategy_id(row.tau, reserve, prefix=k)].pnl
                for k in ("tau", "passive")
            ]
            cells = " & ".join(
                (
                    str(row.tau),
                    num(p),
                    num(a),
                    num(row.delta_pnl_reset),
                    num(row.delta_mdd_pp, 2),
                    num(row.delta_fees),
                    num(row.delta_costs),
                )
            )
            self.assertIn(cells, table)
            self.assertIn(
                f"{row.delta_mdd_pp:+.2f}".replace(".", ",").replace("-", "−"), readme
            )


class ExecutionSensitivity(TestCase):
    @classmethod
    def setUpClass(cls):
        import json

        cls.audit = json.loads((OUT / "audit.json").read_text())
        cls.reserve = cls.audit["chosen_reserve"]
        cls.widths = {cls.audit["tau_stress"], cls.audit["tau_economic"]}
        cls.stride = CFG["decision_every_blocks"]

    def test_delay_grid_and_reference(self):
        from itertools import product

        for sample, suffix in (("original", ""), ("validation", "_validation")):
            if sample == "validation" and "validation" not in self.audit:
                continue
            table = pd.read_csv(OUT / f"delays{suffix}.csv")
            self.assertTrue((table["sample"] == sample).all())
            grid = list(
                product(
                    self.widths,
                    {0.0, self.reserve},
                    CFG["execution_delays"],
                    (False, True),
                )
            )
            actual = list(
                table[["tau", "reserve", "delay", "recheck"]].itertuples(
                    index=False, name=None
                )
            )
            self.assertCountEqual(actual, grid)
            self.assertTrue((table.observation_blocks == self.stride).all())
            self.assertTrue((table.delay_blocks == self.stride * table.delay).all())
            self.assertTrue(
                (
                    table.end_block - table.start_block
                    == self.stride * (table.observations - 1)
                ).all()
            )
            self.assertTrue(
                (table.signals == table.resets + table.canceled + table.pending).all()
            )
            stable = pd.read_csv(OUT / f"metrics{suffix}.csv").set_index("strategy")
            for row in table[
                table.delay == CFG["default_execution_delay"]
            ].itertuples():
                key = strategy_id(row.tau, row.reserve, row.recheck)
                if key in stable.index:
                    self.assertAlmostEqual(stable.loc[key, "pnl"], row.pnl)
                    self.assertAlmostEqual(stable.loc[key, "mdd_pct"], row.mdd_pct)
                else:
                    self.assertAlmostEqual(row.final - CFG["initial_usdc"], row.pnl)
                self.assertGreaterEqual(row.time_in_range_pct, 0)
                self.assertLessEqual(row.time_in_range_pct, 100)

    def test_delay_accounting_and_report(self):
        from report_tables import num

        delays = pd.concat(
            [
                pd.read_csv(OUT / f)
                for f in ("delays.csv", "delays_validation.csv")
                if (OUT / f).is_file()
            ]
        ).set_index(["sample", "tau", "reserve", "delay_blocks", "recheck"])
        sums = pd.read_csv(OUT / "delay_attribution.csv")
        for row in sums.itertuples():
            before = (
                row.sample,
                row.tau,
                row.reserve,
                row.reference_blocks,
                row.recheck if row.comparison == "delay" else False,
            )
            after = row.sample, row.tau, row.reserve, row.delay_blocks, row.recheck
            base, changed = (delays.loc[key] for key in (before, after))
            self.assertAlmostEqual(row.delta_pnl, changed.pnl - base.pnl)
            self.assertAlmostEqual(
                row.direct_cost_contribution, base.total_cost - changed.total_cost
            )
            self.assertAlmostEqual(
                row.delta_pnl,
                row.price_exposure
                + row.inventory_move
                + row.lp_fee
                + row.fee_revaluation
                + row.gas
                + row.swap_fee_paid
                + row.slippage_paid,
            )
        tex = (OUT / "generated_delaygrid.tex").read_text()
        readme = (OUT.parent / "README.md").read_text()
        pairs = pd.read_csv(OUT / "delay_comparison.csv")
        for row in pairs[pairs.reserve == self.reserve].itertuples():
            before = row.sample, row.tau, row.reserve, row.delay_blocks, False
            after = row.sample, row.tau, row.reserve, row.delay_blocks, True
            base, changed = (delays.loc[key] for key in (before, after))
            for out, field in (
                ("delta_pnl", "pnl"),
                ("delta_fee", "fee"),
                ("delta_cost", "total_cost"),
                ("delta_mdd_pp", "mdd_pct"),
                ("delta_resets", "resets"),
            ):
                self.assertAlmostEqual(getattr(row, out), changed[field] - base[field])
            cells = " & ".join(
                (
                    str(row.tau),
                    str(row.delay_blocks),
                    num(row.plain_pnl, 2),
                    num(row.checked_pnl, 2),
                    num(row.delta_pnl, 2),
                )
            )
            self.assertIn(cells, tex)
            self.assertIn(f"| {row.tau} | {row.delay_blocks} |", readme)

    def test_waiting_fees_cancel_and_pending(self):
        bar = load()[0][0]
        tau = self.audit["tau_stress"]
        _, upper = bounds(bar.tick, tau)
        prices = [bar.price, upper * 1.03, upper * 0.99, upper * 0.98]
        bars = [bar]
        for i in range(1, len(prices)):
            price = prices[i]
            tick = int(log(1e12 / price, 1.0001))
            bars.append(
                replace(
                    bar,
                    price=price,
                    tick=tick,
                    time=bar.time + pd.Timedelta(hours=i),
                    block=bar.block + i * self.stride,
                    path=np.sqrt(prices[i - 1 : i + 1]),
                )
            )
        delay = 2
        kept, checked = lp_run(bars, tau, self.reserve, delay=delay, recheck=True)
        prefix, open_orders = lp_run(
            bars[:-1], tau, self.reserve, delay=delay, recheck=True
        )
        plain, executed = lp_run(bars, tau, self.reserve, delay=delay)
        self.assertEqual(list(open_orders.action), ["pending"])
        self.assertEqual(metrics(prefix, open_orders)["pending"], 1)
        pd.testing.assert_frame_equal(kept.iloc[:-1], prefix)
        pd.testing.assert_frame_equal(plain.iloc[:-1], prefix)
        self.assertEqual(list(checked.action), ["cancel"])
        self.assertEqual(list(executed.action), ["reset"])
        self.assertEqual(
            checked.execution_block.iloc[0] - checked.signal_block.iloc[0],
            delay * self.stride,
        )
        self.assertEqual(checked.execution_price.iloc[0], bars[3].price)
        self.assertEqual(kept.lower.iloc[-1], kept.lower.iloc[0])
        self.assertEqual(kept.gas.iloc[-1], kept.gas.iloc[0])
        self.assertGreater(kept.lp_fee.iloc[2], kept.lp_fee.iloc[1])
        self.assertAlmostEqual(plain.lp_fee.iloc[-1], kept.lp_fee.iloc[-1])
        self.assertGreater(
            executed.collect_weth.iloc[0] + executed.collect_usdc.iloc[0], 0
        )
        self.assertEqual(checked.collect_weth.iloc[0] + checked.collect_usdc.iloc[0], 0)

    def test_report_coverage_matches_events(self):
        from report_tables import render_rows, num

        events = pd.read_csv(OUT / "stress_events.csv")
        tau = self.audit["tau_stress"]
        rendered = []
        for reserve in (0, self.reserve, self.audit["analytical_full_reserve"]):
            part = events[
                (events.strategy == strategy_id(tau, reserve))
                & (events.basis == "common")
            ]
            covered = int((part.gap == 0).sum())
            rendered.append(
                (
                    rf"{100 * reserve:.0f}\%",
                    num(part.coverage.mean() * 100, 2),
                    num(part.coverage.min() * 100, 2),
                    num(part.gap.mean()),
                    f"{covered} / {len(part)}",
                )
            )
        self.assertIn(
            render_rows(rendered), (OUT / "generated_coverage.tex").read_text()
        )


if __name__ == "__main__":
    main(verbosity=2)
