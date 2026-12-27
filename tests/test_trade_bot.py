import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import trade_bot  # noqa: E402


def _make_latest(date_str: str, ranked: list[dict], bull: bool = True, breadth: float = 60.0, nifty: float = 24000.0):
    return {
        "metadata": {
            "market_data_date": date_str,
            "market_regime_bull": bull,
            "universe_breadth_ema50_pct": breadth,
            "benchmark_close": nifty,
        },
        "ranked": ranked,
    }


def _write_chart(chart_dir: Path, sym: str, date_str: str, o: float, h: float, l: float, c: float):
    chart_dir.mkdir(parents=True, exist_ok=True)
    (chart_dir / f"{sym}.json").write_text(
        json.dumps({"candles": [{"time": date_str, "open": o, "high": h, "low": l, "close": c}]}),
        encoding="utf-8",
    )


class TradeBotTests(unittest.TestCase):
    def test_t1_open_fill_sizing_cap_and_idempotency(self):
        with TemporaryDirectory() as tmp:
            charts = Path(tmp)
            state = trade_bot.create_initial_state({"initial_capital_inr": 1_000_000.0})
            # Day 1: Signal generated at close 500, ATR14 = 10 -> risk/sh = 25 -> risk_qty = 400; 15% cap = 150k / 500 = 300
            day1 = _make_latest("2026-01-01", [{
                "symbol": "ALPHA.NS", "name": "Alpha Ltd", "sector": "IT",
                "priority_status": "Priority", "priority_score": 88.0,
                "setup": "Trend pullback", "setup_detail": "Leader RSI(2) Dip",
                "close": 500.0, "atr14": 10.0, "ema50": 470.0, "max_entry_price": 507.5,
                "mom_sharpe_pct_rank": 0.92,
            }])
            state = trade_bot.step_bot(state, day1, chart_dir=charts)
            self.assertEqual(len(state["open_positions"]), 0)
            self.assertEqual(len(state["pending_entries"]), 1)

            # Idempotent re-run on same date does nothing
            state_dup = trade_bot.step_bot(state, day1, chart_dir=charts)
            self.assertEqual(len(state_dup["equity_curve"]), 1)

            # Day 2: Opens at 502 (<= 507.5 max entry), fills 300 shares (capped by 15% weight)
            _write_chart(charts, "ALPHA.NS", "2026-01-02", 502.0, 515.0, 498.0, 512.0)
            day2 = _make_latest("2026-01-02", [{
                "symbol": "ALPHA.NS", "name": "Alpha Ltd", "sector": "IT",
                "priority_status": "Qualified watch", "priority_score": 70.0,
                "close": 512.0, "atr14": 10.0, "ema50": 472.0,
            }], nifty=24120.0)
            state = trade_bot.step_bot(state, day2, chart_dir=charts)
            self.assertEqual(len(state["open_positions"]), 1)
            pos = state["open_positions"][0]
            self.assertEqual(pos["entry_price"], 502.0)
            # 15% of ~1,000,238 / 502 = 298 shares
            self.assertTrue(295 <= pos["qty"] <= 300)
            self.assertAlmostEqual(pos["initial_stop"], 502.0 - 25.0, places=2)
            self.assertGreater(state["cash_sweep_earned_inr"], 0.0)

    def test_gap_up_skips_order_and_logs_audit(self):
        with TemporaryDirectory() as tmp:
            charts = Path(tmp)
            state = trade_bot.create_initial_state()
            day1 = _make_latest("2026-01-01", [{
                "symbol": "GAPPER.NS", "sector": "Auto",
                "priority_status": "Priority", "priority_score": 90.0,
                "close": 100.0, "atr14": 3.0, "ema50": 90.0, "max_entry_price": 101.5,
            }])
            state = trade_bot.step_bot(state, day1, chart_dir=charts)
            # Day 2 opens at 103.0 (+3% > +1.5% cap)
            _write_chart(charts, "GAPPER.NS", "2026-01-02", 103.0, 105.0, 102.0, 104.0)
            day2 = _make_latest("2026-01-02", [])
            state = trade_bot.step_bot(state, day2, chart_dir=charts)
            self.assertEqual(len(state["open_positions"]), 0)
            self.assertEqual(len(state["skipped_orders"]), 1)
            self.assertIn("Gap-up", state["skipped_orders"][0]["reason"])

    def test_stop_hit_and_ema50_queued_exit(self):
        with TemporaryDirectory() as tmp:
            charts = Path(tmp)
            state = trade_bot.create_initial_state()
            day1 = _make_latest("2026-01-01", [
                {"symbol": "STOP.NS", "sector": "IT", "priority_status": "Priority", "priority_score": 90.0,
                 "close": 100.0, "atr14": 2.0, "ema50": 95.0, "max_entry_price": 101.5},
                {"symbol": "TREND.NS", "sector": "Pharma", "priority_status": "Priority", "priority_score": 85.0,
                 "close": 200.0, "atr14": 4.0, "ema50": 198.0, "max_entry_price": 203.0},
            ])
            state = trade_bot.step_bot(state, day1, chart_dir=charts)

            # Day 2: Both fill; STOP.NS hits intraday low 94.0 <= 95.0 stop; TREND.NS closes 196.0 < 198.0 EMA50
            _write_chart(charts, "STOP.NS", "2026-01-02", 100.0, 101.0, 94.0, 96.0)
            _write_chart(charts, "TREND.NS", "2026-01-02", 200.0, 201.0, 195.0, 196.0)
            day2 = _make_latest("2026-01-02", [
                {"symbol": "STOP.NS", "close": 96.0, "atr14": 2.0, "ema50": 95.0},
                {"symbol": "TREND.NS", "close": 196.0, "atr14": 4.0, "ema50": 198.0},
            ])
            state = trade_bot.step_bot(state, day2, chart_dir=charts)
            self.assertEqual(len(state["closed_trades"]), 1)
            self.assertEqual(state["closed_trades"][0]["symbol"], "STOP.NS")
            self.assertEqual(state["closed_trades"][0]["exit_reason"], "Initial 2.5x ATR Stop")
            self.assertEqual(len(state["pending_exits"]), 1)
            self.assertEqual(state["pending_exits"][0]["symbol"], "TREND.NS")

            # Day 3: TREND.NS exits at Open 194.5
            _write_chart(charts, "TREND.NS", "2026-01-03", 194.5, 196.0, 193.0, 195.0)
            day3 = _make_latest("2026-01-03", [])
            state = trade_bot.step_bot(state, day3, chart_dir=charts)
            self.assertEqual(len(state["open_positions"]), 0)
            self.assertEqual(len(state["closed_trades"]), 2)
            self.assertEqual(state["closed_trades"][1]["exit_price"], 194.5)
            self.assertIn("EMA50", state["closed_trades"][1]["exit_reason"])

    def test_bear_regime_and_low_breadth_block_entries(self):
        state = trade_bot.create_initial_state()
        row = {
            "symbol": "BULL.NS", "sector": "IT", "priority_status": "Priority",
            "priority_score": 92.0, "close": 100.0, "atr14": 2.0, "ema50": 95.0,
        }
        s1 = trade_bot.step_bot(state, _make_latest("2026-01-01", [row], bull=False, breadth=60.0))
        self.assertEqual(len(s1["pending_entries"]), 0)
        s2 = trade_bot.step_bot(state, _make_latest("2026-01-02", [row], bull=True, breadth=40.0))
        self.assertEqual(len(s2["pending_entries"]), 0)


    def test_drawdown_throttle_circuit_breaker_and_recovery(self):
        state = trade_bot.create_initial_state({"initial_capital_inr": 1_000_000.0})
        # Simulate equity dropping -11% below peak (890k vs 1,000k peak)
        state["cash_inr"] = 890_000.0
        state["peak_equity_inr"] = 1_000_000.0
        s1 = trade_bot.step_bot(state, _make_latest("2026-01-05", []))
        self.assertTrue(s1["drawdown_throttle_active"])
        self.assertEqual(s1["effective_risk_pct"], 0.5)
        self.assertEqual(s1["effective_max_weight_pct"], 10.0)

        # Simulate recovery to 960k (-4% DD >= -5% release threshold)
        s1["cash_inr"] = 960_000.0
        s2 = trade_bot.step_bot(s1, _make_latest("2026-01-06", []))
        self.assertFalse(s2["drawdown_throttle_active"])
        self.assertEqual(s2["effective_risk_pct"], 1.0)
        self.assertEqual(s2["effective_max_weight_pct"], 15.0)

    def test_earnings_blackout_blocks_queuing_and_fill(self):
        state = trade_bot.create_initial_state()
        row = {
            "symbol": "EARN.NS", "detailed_sector": "Banking", "priority_status": "Priority",
            "priority_score": 92.0, "close": 100.0, "atr14": 2.0, "ema50": 95.0,
            "earnings_blackout": True, "days_to_earnings": 2,
        }
        s1 = trade_bot.step_bot(state, _make_latest("2026-01-01", [row]))
        self.assertEqual(len(s1["pending_entries"]), 0)

    def test_analytics_heatmap_and_detailed_sectors(self):
        from src.sectors import classify_detailed_sector, build_detailed_sector_summary
        self.assertEqual(classify_detailed_sector("Financial Services", "Banks - Regional"), "Banking")
        self.assertEqual(classify_detailed_sector("Industrials", "Aerospace & Defense"), "Aerospace & Defense")
        self.assertEqual(classify_detailed_sector("Basic Materials", "Specialty Chemicals"), "Specialty Chemicals & Agri")
        summary = build_detailed_sector_summary([
            {"symbol": "A.NS", "detailed_sector": "Banking", "score": 8, "close": 110, "ema20": 105, "ema50": 100, "ema200": 90,
             "relative_strength_ratio_63": 1.15, "priority_status": "Priority", "priority_score": 85, "setup": "Trend pullback"}
        ])
        self.assertEqual(summary[0]["sector"], "Banking")
        self.assertEqual(summary[0]["quadrant"], "Leading")

        state = trade_bot.create_initial_state()
        s1 = trade_bot.step_bot(state, _make_latest("2026-01-15", [], bull=True))
        s2 = trade_bot.step_bot(s1, _make_latest("2026-02-15", [], bull=False))
        self.assertEqual(len(s2["analytics"]["monthly_returns"]), 1)
        self.assertIn("1", s2["analytics"]["monthly_returns"][0]["months"])
        self.assertIn("2", s2["analytics"]["monthly_returns"][0]["months"])
        self.assertEqual(s2["analytics"]["regime_attribution"]["bull_days"], 1)
        self.assertEqual(s2["analytics"]["regime_attribution"]["bear_days"], 1)

if __name__ == "__main__":
    unittest.main()
