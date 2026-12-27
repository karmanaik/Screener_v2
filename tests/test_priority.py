import unittest

from src.priority import rank_candidates


def candidate(**overrides):
    row = {
        "symbol": "TEST.NS",
        "score": 9,
        "score_max": 10,
        "setup": "Trend pullback",
        "weekly_bull": True,
        "close": 120.0,
        "ema50": 110.0,
        "ema200": 100.0,
        "adx14": 35.0,
        "plus_di14": 30.0,
        "minus_di14": 15.0,
        "relative_strength_ratio_63": 1.2,
        "average_daily_traded_value_20_inr": 1_000_000_000,
        "volume_ratio_20": 2.0,
        "rsi14": 60.0,
        "distance_ema20_pct": 2.0,
        "market_cap_inr": 100_000_000_000,
    }
    row.update(overrides)
    return row


class PriorityRankingTests(unittest.TestCase):
    def test_strong_candidate_enters_priority_band(self):
        result = rank_candidates([candidate()], {})[0]
        self.assertEqual(result["priority_status"], "Priority")
        self.assertTrue(result["priority_eligible"])
        self.assertGreaterEqual(result["priority_score"], 82)
        self.assertEqual(result["score"], 9)  # original book score is unchanged

    def test_daily_trend_alignment_is_required(self):
        result = rank_candidates([candidate(close=105)], {})[0]
        self.assertFalse(result["priority_eligible"])
        self.assertIn("daily_trend", result["priority_failed_checks"])

    def test_breakout_needs_volume_confirmation(self):
        result = rank_candidates([candidate(setup="Breakout", volume_ratio_20=1.2)], {})[0]
        self.assertFalse(result["priority_eligible"])
        self.assertIn("breakout_volume", result["priority_failed_checks"])

    def test_overextended_or_overbought_candidate_is_not_priority(self):
        row = candidate(distance_ema20_pct=15, rsi14=82)
        result = rank_candidates([row], {})[0]
        self.assertFalse(result["priority_eligible"])
        self.assertIn("not_overextended", result["priority_failed_checks"])
        self.assertIn("rsi_zone", result["priority_failed_checks"])

    def test_illiquid_candidate_is_not_priority(self):
        result = rank_candidates([candidate(average_daily_traded_value_20_inr=50_000_000)], {})[0]
        self.assertFalse(result["priority_eligible"])
        self.assertIn("liquidity", result["priority_failed_checks"])

    def test_priority_candidates_sort_before_other_stocks(self):
        good = candidate(symbol="GOOD.NS")
        weak = candidate(symbol="WEAK.NS", weekly_bull=False)
        result = rank_candidates([weak, good], {})
        self.assertEqual(result[0]["symbol"], "GOOD.NS")
        self.assertEqual(result[0]["priority_rank"], 1)
        self.assertIsNone(result[1]["priority_rank"])

    def test_leader_rsi2_dip_outranks_extended_momentum(self):
        dip = candidate(
            symbol="DIP.NS", score=7, setup="Trend pullback", setup_detail="Leader RSI(2) Dip",
            leader_rsi2_dip=True, rsi2=8.0, volume_ratio_20=0.8, distance_ema20_pct=-0.5,
        )
        chase = candidate(
            symbol="CHASE.NS", score=8, setup="Momentum continuation",
            volume_ratio_20=2.2, distance_ema20_pct=7.0, change_1d_pct=6.5, rsi14=71.0,
        )
        ranked = rank_candidates([chase, dip], {})
        self.assertEqual(ranked[0]["symbol"], "DIP.NS")
        self.assertGreater(ranked[0]["priority_score"], ranked[1]["priority_score"])

    def test_bear_regime_blocks_priority_when_enabled(self):
        row = candidate(market_regime_bull=False)
        res = rank_candidates([row], {"priority": {"require_bull_regime": True}})[0]
        self.assertFalse(res["priority_eligible"])
        self.assertIn("market_regime", res["priority_failed_checks"])

    def test_high_atr_pct_blocked_by_volatility_cap(self):
        row = candidate(atr_pct=6.8)
        res = rank_candidates([row], {"priority": {"max_atr_pct": 5.5}})[0]
        self.assertFalse(res["priority_eligible"])
        self.assertIn("volatility_cap", res["priority_failed_checks"])

    def test_sector_cap_limits_priority_per_sector(self):
        rows = [
            candidate(symbol=f"IT{i}.NS", sector="Technology", score=9, relative_strength_ratio_63=1.2 + i * 0.01)
            for i in range(3)
        ]
        ranked = rank_candidates(rows, {"priority": {"max_priority_per_sector": 2}})
        pri_count = sum(1 for r in ranked if r["priority_status"] == "Priority")
        self.assertEqual(pri_count, 2)
        self.assertEqual(ranked[2]["priority_status"], "Qualified watch")


if __name__ == "__main__":
    unittest.main()
