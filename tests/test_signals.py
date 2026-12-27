import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from signals import build, signal


def tech(**o):
    r = {
        "symbol": "X.NS",
        "close": 120.0,
        "ema50": 110.0,
        "priority_score": 90.0,
        "priority_eligible": True,
        "setup": "Leader RSI(2) Dip",
        "adx14": 30.0,
        "plus_di14": 30.0,
        "minus_di14": 10.0,
        "atr14": 4.0,
        "atr_pct": 3.33,
        "atr_stop_estimate": 110.0,
        "relative_strength_ratio_63": 1.2,
        "earnings_blackout": False,
        "detailed_sector": "IT Services & Software",
    }
    r.update(o)
    return r


def fund(c=80.0, flags=0, **o):
    s = {
        "symbol": "X",
        "name": "X Ltd",
        "sector": "Technology",
        "detailed_sector": "IT Services & Software",
        "is_financial": False,
        "analysis_complete": True,
        "scores": {"composite": c},
        "red_flag_count": flags,
        "diversified_top_pick": False,
    }
    s.update(o)
    return s


class SignalTests(unittest.TestCase):
    def test_buy(self):
        s = signal(tech(), fund())
        self.assertEqual(s["sig"], "buy")
        self.assertTrue(s["strong"])
        self.assertEqual(s["target"], 140.0)
        self.assertEqual(s["target_3r"], 150.0)
        self.assertEqual(s["max_entry"], round(120.0 * 1.015, 2))

    def test_sell_on_broken_trend_and_weak_fundamentals(self):
        s = signal(tech(close=100.0, minus_di14=35.0, priority_eligible=False), fund(50.0))
        self.assertEqual(s["sig"], "sell")

    def test_red_flag_blocks_buy(self):
        self.assertEqual(signal(tech(), fund(80.0, 1))["sig"], "hold")

    def test_incomplete_fundamental_data_never_triggers_buy_or_sell(self):
        s = signal(tech(close=100.0, minus_di14=35.0, priority_eligible=False), fund(None, 0, analysis_complete=False))
        self.assertEqual(s["sig"], "hold")
        self.assertIn("Incomplete fund data", s["why"])

    def test_earnings_blackout_downgrades_buy_to_watch(self):
        s = signal(tech(earnings_blackout=True, earnings_days_away=2), fund(82.0, 0))
        self.assertEqual(s["sig"], "watch")
        self.assertTrue(any("Earnings" in w for w in s["why"]))

    def test_market_gate_closed_downgrades_buy_to_watch(self):
        closed_mkt = {"regime": "bear", "breadth_pct": 32.0, "breadth_min_pct": 45.0, "gate_open": False, "gate_reason": "NIFTY Bear regime"}
        s = signal(tech(), fund(82.0, 0), market=closed_mkt)
        self.assertEqual(s["sig"], "watch")
        self.assertTrue(any("Bear" in w for w in s["why"]))

    def test_build_applies_24_sector_diversity_cap_on_buys(self):
        ranked = []
        stocks = []
        for i, sym in enumerate(["BK1", "BK2", "BK3", "BK4"]):
            ranked.append(tech(symbol=f"{sym}.NS", priority_score=92.0 - i, detailed_sector="Banking"))
            stocks.append(fund(85.0 - i, 0, symbol=sym, detailed_sector="Banking", is_financial=True))
        ranked.append(tech(symbol="IT1.NS", priority_score=86.0, detailed_sector="IT Services & Software"))
        stocks.append(fund(80.0, 0, symbol="IT1", detailed_sector="IT Services & Software", is_financial=False))

        out = build(
            {"metadata": {"market_data_date": "2026-12-27", "market_regime": "bull", "breadth_above_ema50_pct": 62.0}, "ranked": ranked},
            {"meta": {"generated_at_ist": "2026-12-27 18:30 IST"}, "stocks": stocks},
        )
        self.assertEqual(out["counts"]["buy"], 5)
        self.assertEqual(out["counts"]["buy_diversified"], 3)  # Max 2 Banking + 1 IT
        div_syms = [x["sym"] for x in out["items"] if x["diversified_buy"]]
        self.assertEqual(div_syms, ["BK1", "BK2", "IT1"])


if __name__ == "__main__":
    unittest.main()
