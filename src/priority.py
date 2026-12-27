from __future__ import annotations

import math
from typing import Any


def _number(row: dict[str, Any], key: str, default: float = 0.0) -> float:
    value = row.get(key)
    try:
        number = float(value) if value is not None else default
    except (TypeError, ValueError):
        return default
    # NaN/inf (e.g. zero-volume history) must never leak into gates or the score.
    return number if math.isfinite(number) else default


def _attach_cross_sectional_metrics(rows: list[dict[str, Any]]) -> float | None:
    """
    Compute cross-sectional Sharpe-momentum percentile (0..1) and internal
    universe breadth (% of stocks closing above EMA50) across all rows.
    """
    if not rows:
        return None

    # Universe breadth (% above EMA50)
    valid_e50 = [
        r for r in rows
        if r.get("close") is not None and r.get("ema50") is not None
        and _number(r, "ema50") > 0
    ]
    breadth_pct: float | None = None
    if valid_e50:
        above = sum(1 for r in valid_e50 if _number(r, "close") > _number(r, "ema50"))
        breadth_pct = round(above / len(valid_e50) * 100.0, 1)

    # Cross-sectional Sharpe-momentum percentile rank (only when >= 20 stocks have mom_sharpe_126)
    scored_pairs = [
        (idx, float(r["mom_sharpe_126"]))
        for idx, r in enumerate(rows)
        if r.get("mom_sharpe_126") is not None and math.isfinite(float(r["mom_sharpe_126"]))
    ]
    if len(scored_pairs) >= 20:
        scored_pairs.sort(key=lambda x: x[1])
        n = len(scored_pairs)
        for rank_i, (row_idx, _) in enumerate(scored_pairs, start=1):
            rows[row_idx]["mom_sharpe_pct_rank"] = round(rank_i / n, 4)

    for r in rows:
        r["universe_breadth_ema50_pct"] = breadth_pct
    return breadth_pct


def rank_candidates(
    rows: list[dict[str, Any]],
    config: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """
    Compute a 0-100 review-priority score calibrated from 9-year NSE multi-cycle
    portfolio backtesting (V4-B):
      - Cross-sectional Top 25% Sharpe-weighted momentum (when full universe present)
      - Internal universe breadth (% > EMA50 >= 45%) + NIFTY 50 bull regime
      - Tail-risk volatility cap (ATR% <= 5.5%)
      - Anti-chasing setup ranking favoring Leader RSI(2) Dip & Quiet Pullback
      - Sector diversification cap (max 2 Priority slots per sector)
    Preserves the original 0-10 book score unchanged.
    """
    cfg = (config or {}).get("priority", {})
    min_book_score = int(cfg.get("min_book_score", 6))
    min_turnover = float(cfg.get("min_average_daily_traded_value_inr", 100_000_000))
    min_rs = float(cfg.get("min_relative_strength_ratio_63", 1.0))
    min_mom_pct = float(cfg.get("min_mom_sharpe_percentile", 0.75))
    max_atr_pct = float(cfg.get("max_atr_pct", 5.5))
    min_breadth_pct = float(cfg.get("min_universe_breadth_ema50_pct", 45.0))
    max_per_sector = cfg.get("max_priority_per_sector", 2)
    max_per_sector = int(max_per_sector) if max_per_sector is not None else None
    min_adx = float(cfg.get("min_adx", 15))
    min_rsi = float(cfg.get("min_rsi", 40))
    max_rsi = float(cfg.get("max_rsi", 72))
    min_ema20_distance = float(cfg.get("min_ema20_distance_pct", -4.0))
    max_ema20_distance = float(cfg.get("max_ema20_distance_pct", 7.5))
    min_priority_score = float(cfg.get("min_priority_score", 78))
    breakout_min_volume = float(cfg.get("breakout_min_volume_ratio", 1.5))
    min_priority_liquidity = float(cfg.get("min_priority_liquidity_inr", min_turnover))
    require_bull_regime = bool(cfg.get("require_bull_regime", False))
    blackout_days = int(cfg.get("block_earnings_blackout_days", 3))

    working = [dict(source) for source in rows]
    universe_breadth = _attach_cross_sectional_metrics(working)
    enforce_breadth = bool(require_bull_regime and len(working) >= 20 and universe_breadth is not None)

    decorated: list[dict[str, Any]] = []
    for row in working:
        score = _number(row, "score")
        rsi = _number(row, "rsi14", -1)
        rsi2 = _number(row, "rsi2", 50.0)
        adx = _number(row, "adx14", -1)
        plus_di = _number(row, "plus_di14", -1)
        minus_di = _number(row, "minus_di14", -1)
        rs = _number(row, "relative_strength_ratio_63", 0)
        rs126 = _number(row, "relative_strength_ratio_126", rs)
        mom_pct = row.get("mom_sharpe_pct_rank")
        atr_pct = row.get("atr_pct")
        turnover = _number(row, "average_daily_traded_value_20_inr", 0)
        volume_ratio = _number(row, "volume_ratio_20", 0)
        vol_dryup = _number(row, "vol_dryup_5v20", 1.0)
        ema20_distance = _number(row, "distance_ema20_pct", 999)
        dist_52w = _number(row, "dist_52w_high_pct", -10.0) if row.get("dist_52w_high_pct") is not None else -10.0
        ret_1d = _number(row, "change_1d_pct", 0.0)
        close = _number(row, "close")
        ema50 = _number(row, "ema50")
        ema200 = _number(row, "ema200")
        weekly_bull = bool(row.get("weekly_bull"))
        obv_above_ema20 = bool(row.get("obv_above_ema20", row.get("obv_rising_20", score >= 8)))
        market_regime = row.get("market_regime_bull")
        setup = str(row.get("setup") or "Watch")
        is_rsi2_dip = bool(row.get("leader_rsi2_dip"))
        is_quiet_pb = bool(row.get("quiet_leader_pullback"))
        is_bo_55d = bool(row.get("leader_breakout_55d"))

        checks = {
            "book_score": score >= min_book_score or is_rsi2_dip,
            "weekly_trend": weekly_bull,
            "daily_trend": close > ema50 and ema50 > ema200,
            "liquidity": turnover >= min_priority_liquidity,
            "relative_strength": rs >= min_rs,
            "adx_direction": (adx >= min_adx and plus_di > minus_di) or is_rsi2_dip,
            "rsi_zone": min_rsi <= rsi <= max_rsi,
            "not_overextended": min_ema20_distance <= ema20_distance <= max_ema20_distance,
            "actionable_setup": setup in {"Breakout", "Trend pullback", "Momentum continuation"},
            "breakout_volume": setup != "Breakout" or volume_ratio >= breakout_min_volume,
        }
        if mom_pct is not None:
            checks["sharpe_momentum_top_quartile"] = float(mom_pct) >= min_mom_pct
        if atr_pct is not None and math.isfinite(float(atr_pct)):
            checks["volatility_cap"] = float(atr_pct) <= max_atr_pct
        if require_bull_regime and market_regime is not None:
            checks["market_regime"] = bool(market_regime)
        if enforce_breadth and universe_breadth is not None:
            checks["universe_breadth"] = universe_breadth >= min_breadth_pct
        days_to_earn = row.get("days_to_earnings")
        is_earn_blackout = bool(row.get("earnings_blackout")) or (
            days_to_earn is not None and 0 <= int(days_to_earn) <= blackout_days
        )
        if is_earn_blackout:
            checks["earnings_guard"] = False

        eligible = all(checks.values())

        # Anti-chasing 100-point V4-B priority score
        priority = min(28.0, score * 2.8)
        priority += 8.0 if weekly_bull else 0.0
        priority += 6.0 if (close > ema50 and ema50 > ema200) else (3.0 if close > ema50 else 0.0)
        if dist_52w >= -10.0:
            priority += 6.0
        elif dist_52w >= -20.0:
            priority += 4.0

        # Cross-sectional Sharpe momentum (preferred when available) or dual-horizon RS
        if mom_pct is not None:
            priority += max(0.0, min(18.0, (float(mom_pct) - 0.5) * 36.0))
        else:
            if rs >= 1.0:
                priority += min(12.0, 6.0 + (rs - 1.0) * 30.0)
            if rs126 >= 1.05:
                priority += 6.0
            elif rs126 >= 1.0:
                priority += 3.0

        # Setup quality + context-aware volume (V4-B prioritizes RSI(2) Dip & Quiet Pullback)
        if is_rsi2_dip:
            priority += 17.0
            if rsi2 <= 10.0:
                priority += 3.0
            if volume_ratio <= 1.0:
                priority += 2.0
        elif is_quiet_pb:
            priority += 13.0
            if vol_dryup <= 0.80:
                priority += 5.0
            elif vol_dryup <= 0.90:
                priority += 3.0
        elif is_bo_55d:
            priority += 11.0
            if volume_ratio >= 1.8:
                priority += 5.0
            elif volume_ratio >= 1.5:
                priority += 3.0
        elif setup == "Trend pullback":
            priority += 10.0
            if vol_dryup <= 0.85:
                priority += 5.0
            elif volume_ratio <= 1.0:
                priority += 3.0
        elif setup == "Breakout":
            priority += 8.0
            if volume_ratio >= 1.8:
                priority += 5.0
            elif volume_ratio >= 1.5:
                priority += 3.0
        elif setup == "Momentum continuation":
            priority += 6.0
            if plus_di > minus_di and 18 <= adx <= 32:
                priority += 4.0

        # Liquidity (up to 10 pts) & accumulation (up to 5 pts)
        turnover_crore = max(turnover / 10_000_000, 0.1)
        priority += max(0.0, min(10.0, (math.log10(turnover_crore / 10.0) + 1.0) * 10.0))
        priority += 5.0 if obv_above_ema20 else 0.0

        # Anti-chasing & regime penalties
        priority -= max(0.0, min(20.0, ema20_distance - 5.0)) * 2.0
        priority -= max(0.0, min(20.0, rsi - 70.0)) * 0.8
        if ret_1d > 5.0:
            priority -= min(10.0, (ret_1d - 5.0) * 1.5)
        if atr_pct is not None and float(atr_pct) > max_atr_pct:
            priority -= min(12.0, (float(atr_pct) - max_atr_pct) * 3.0)
        if market_regime is False:
            priority -= 6.0
        if enforce_breadth and universe_breadth is not None and universe_breadth < min_breadth_pct:
            priority -= 6.0

        priority = round(max(0.0, min(100.0, priority)), 1)

        failed_checks = [name for name, passed in checks.items() if not passed]
        reasons = []
        if is_rsi2_dip:
            reasons.append("Leader RSI(2) mean-reversion dip in Stage-2 uptrend")
        elif is_quiet_pb:
            reasons.append("Quiet volume-dry-up pullback to EMA20")
        elif is_bo_55d:
            reasons.append("Fresh 55-day leader breakout from tight base")
        elif setup == "Breakout" and volume_ratio >= breakout_min_volume:
            reasons.append("breakout has volume confirmation")
        elif setup == "Trend pullback":
            reasons.append("trend pullback structure")
        elif setup == "Momentum continuation":
            reasons.append("momentum continuation structure")

        if mom_pct is not None and float(mom_pct) >= min_mom_pct:
            reasons.append(f"top {int(round((1.0 - float(mom_pct)) * 100))}% Sharpe-weighted momentum")
        if weekly_bull and close > ema50 and ema50 > ema200:
            reasons.append("daily and weekly trend alignment")
        if rs >= min_rs:
            reasons.append("outperforming NIFTY over 63 sessions")
        if turnover >= min_priority_liquidity:
            reasons.append("adequate average traded value")

        flags = []
        if market_regime is False:
            flags.append("NIFTY 50 below EMA50 (bear/choppy regime)")
        if enforce_breadth and universe_breadth is not None and universe_breadth < min_breadth_pct:
            flags.append(f"weak universe breadth ({universe_breadth:.1f}% > EMA50)")
        if atr_pct is not None and float(atr_pct) > max_atr_pct:
            flags.append(f"high daily volatility (ATR {float(atr_pct):.1f}% > {max_atr_pct:.1f}%)")
        if is_earn_blackout:
            flags.append(f"earnings blackout (within {blackout_days}d)")
        if ema20_distance > 5.5:
            flags.append("extended above EMA20")
        if rsi > 72:
            flags.append("RSI elevated")
        if ret_1d > 5.5:
            flags.append("large single-day spike (chase risk)")
        if setup == "Breakout" and volume_ratio < breakout_min_volume:
            flags.append("breakout volume below 1.5x average")
        if turnover < min_priority_liquidity:
            flags.append("below priority liquidity floor")
        if close < ema50:
            flags.append("below EMA50")

        row["priority_score"] = priority
        row["priority_eligible"] = eligible
        row["priority_status"] = (
            "Priority" if eligible and priority >= min_priority_score
            else "Qualified watch" if eligible
            else "Not shortlisted"
        )
        row["priority_reasons"] = reasons
        row["priority_failed_checks"] = failed_checks
        row["priority_risk_flags"] = flags
        decorated.append(row)

    decorated.sort(
        key=lambda row: (
            row["priority_status"] == "Priority",
            row["priority_eligible"],
            row["priority_score"],
            _number(row, "score"),
            _number(row, "relative_strength_ratio_63"),
            _number(row, "market_cap_inr"),
        ),
        reverse=True,
    )

    # Apply V4-B sector diversification cap (max N Priority slots per classified sector)
    if max_per_sector is not None and max_per_sector > 0:
        sector_counts: dict[str, int] = {}
        for row in decorated:
            if row["priority_status"] != "Priority":
                continue
            sec = str(row.get("sector") or "").strip()
            if not sec or sec.lower() in {"unclassified", "unknown", "n/a"}:
                continue
            if sector_counts.get(sec, 0) >= max_per_sector:
                row["priority_status"] = "Qualified watch"
                row["priority_risk_flags"].append(
                    f"sector cap reached ({max_per_sector} Priority stocks already in {sec})"
                )
            else:
                sector_counts[sec] = sector_counts.get(sec, 0) + 1

        decorated.sort(
            key=lambda row: (
                row["priority_status"] == "Priority",
                row["priority_eligible"],
                row["priority_score"],
                _number(row, "score"),
                _number(row, "relative_strength_ratio_63"),
                _number(row, "market_cap_inr"),
            ),
            reverse=True,
        )

    for index, row in enumerate(decorated, start=1):
        row["overall_rank"] = index
    priority_rank = 0
    for row in decorated:
        if row["priority_status"] == "Priority":
            priority_rank += 1
            row["priority_rank"] = priority_rank
        else:
            row["priority_rank"] = None
    return decorated
