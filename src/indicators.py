from __future__ import annotations

import math

import numpy as np
import pandas as pd


def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False, min_periods=period).mean()


def rsi_wilder(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out = 100.0 - (100.0 / (1.0 + rs))
    # Preserve warmup NaNs; flat bars (0 gain & 0 loss) -> 50.0; pure up bars -> 100.0.
    valid = avg_gain.notna() & avg_loss.notna()
    out = out.where(~(valid & (avg_loss == 0.0) & (avg_gain > 0.0)), 100.0)
    out = out.where(~(valid & (avg_loss == 0.0) & (avg_gain == 0.0)), 50.0)
    return out


def atr_wilder(frame: pd.DataFrame, period: int = 14) -> pd.Series:
    prev_close = frame["Close"].shift(1)
    tr = pd.concat(
        [
            frame["High"] - frame["Low"],
            (frame["High"] - prev_close).abs(),
            (frame["Low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def adx_dmi(frame: pd.DataFrame, period: int = 14) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Wilder-smoothed ADX with positive and negative directional indicators."""
    high, low = frame["High"].astype(float), frame["Low"].astype(float)
    prev_high, prev_low = high.shift(1), low.shift(1)
    up_move = high - prev_high
    down_move = prev_low - low
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)
    atr = atr_wilder(frame, period)
    smooth_plus = plus_dm.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    smooth_minus = minus_dm.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    plus_di = 100.0 * smooth_plus / atr.replace(0.0, np.nan)
    minus_di = 100.0 * smooth_minus / atr.replace(0.0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
    adx = dx.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    return adx, plus_di, minus_di


def obv_series(close: pd.Series, volume: pd.Series) -> pd.Series:
    direction = np.sign(close.diff()).fillna(0.0)
    return (direction * volume).cumsum()


def cmf_series(frame: pd.DataFrame, period: int = 20) -> pd.Series:
    high = frame["High"].astype(float)
    low = frame["Low"].astype(float)
    close = frame["Close"].astype(float)
    volume = frame["Volume"].astype(float)
    bar_range = (high - low).replace(0.0, np.nan)
    mfm = (((close - low) - (high - close)) / bar_range).fillna(0.0)
    mfv = mfm * volume
    vol_sum = volume.rolling(period, min_periods=period).sum().replace(0.0, np.nan)
    return mfv.rolling(period, min_periods=period).sum() / vol_sum


def kst_intermediate_daily(close: pd.Series) -> tuple[pd.Series, pd.Series]:
    """
    Pring Table 15.2 intermediate daily starting formula:
    ROC 10/13/15/20, SMA smoothing 10/13/15/20, weights 1/2/3/4.
    The usual signal line in this implementation is a 9-session SMA.
    """
    periods = (10, 13, 15, 20)
    smooth = (10, 13, 15, 20)
    weights = (1, 2, 3, 4)
    components = []
    for roc_period, smooth_period in zip(periods, smooth):
        roc = close.pct_change(roc_period) * 100.0
        components.append(roc.rolling(smooth_period, min_periods=smooth_period).mean())
    kst = sum(component * weight for component, weight in zip(components, weights))
    signal = kst.rolling(9, min_periods=9).mean()
    return kst, signal


def weekly_bars(frame: pd.DataFrame, include_current_week: bool = False) -> pd.DataFrame:
    weekly = frame.resample("W-FRI").agg(
        {
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last",
            "Volume": "sum",
        }
    )
    if not include_current_week:
        weekly = weekly.loc[weekly.index <= frame.index[-1]]
    return weekly.dropna(subset=["Close"])


def _safe_float(value: float | int | None) -> float | None:
    if value is None:
        return None
    f = float(value)
    return f if math.isfinite(f) else None


def evaluate_market_regime(benchmark: pd.DataFrame | None) -> dict:
    """Evaluate NIFTY 50 trend regime: Close > EMA50 and EMA20 >= EMA50 * 0.995."""
    if benchmark is None or benchmark.empty or "Close" not in benchmark.columns:
        return {"market_regime_bull": None, "benchmark_above_ema50": None}
    b_close = benchmark["Close"].astype(float).dropna()
    if len(b_close) < 50:
        return {"market_regime_bull": None, "benchmark_above_ema50": None}
    b_e20 = float(ema(b_close, 20).iloc[-1])
    b_e50 = float(ema(b_close, 50).iloc[-1])
    b_last = float(b_close.iloc[-1])
    above_50 = bool(b_last > b_e50)
    bull = bool(above_50 and b_e20 >= b_e50 * 0.995)
    return {"market_regime_bull": bull, "benchmark_above_ema50": above_50}


def analyze_symbol(
    symbol: str,
    frame: pd.DataFrame,
    benchmark: pd.DataFrame | None,
    market_cap_inr: int,
    name: str = "",
    config: dict | None = None,
) -> dict:
    cfg = config or {}
    screen_cfg = cfg.get("screen", {})
    lookback_rs = int(screen_cfg.get("relative_strength_lookback", 63))
    lookback_rs_long = int(screen_cfg.get("relative_strength_long_lookback", 126))
    breakout_lookback = int(screen_cfg.get("breakout_lookback", 20))
    leader_breakout_lookback = int(screen_cfg.get("leader_breakout_lookback", 55))
    obv_lookback = int(screen_cfg.get("obv_lookback", 20))
    vol_threshold = float(screen_cfg.get("volume_ratio_min", 1.2))
    pullback_max = float(screen_cfg.get("pullback_to_ema20_max_pct", 3.0))

    # V3 backtest-calibrated pre-move parameters
    leader_rs_63_min = float(screen_cfg.get("leader_rs_63_min", 1.05))
    leader_rs_126_min = float(screen_cfg.get("leader_rs_126_min", 1.05))
    leader_max_dist_52w = float(screen_cfg.get("leader_max_dist_52w_high_pct", -20.0))
    rsi2_dip_max = float(screen_cfg.get("rsi2_dip_max", 20.0))
    rsi2_dip_ret3d_max = float(screen_cfg.get("rsi2_dip_ret3d_max_pct", -1.5))
    rsi2_dip_vol_max = float(screen_cfg.get("rsi2_dip_vol_ratio_max", 1.2))
    quiet_pb_dryup_max = float(screen_cfg.get("quiet_pullback_vol_dryup_max", 0.85))
    leader_bo_rs63_min = float(screen_cfg.get("leader_breakout_rs_63_min", 1.10))
    leader_bo_range10_max = float(screen_cfg.get("leader_breakout_max_range_10d_pct", 11.0))
    leader_bo_1d_max = float(screen_cfg.get("leader_breakout_max_1d_pct", 6.0))

    frame = frame.copy().dropna(subset=["Open", "High", "Low", "Close", "Volume"])
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    if len(frame) < int(cfg.get("market_data", {}).get("min_history_bars", 210)):
        raise ValueError(f"{symbol}: insufficient history ({len(frame)} bars)")

    open_ = frame["Open"].astype(float)
    high = frame["High"].astype(float)
    low = frame["Low"].astype(float)
    close = frame["Close"].astype(float)
    volume = frame["Volume"].astype(float)

    e10, e20, e50, e100, e200 = (
        ema(close, 10), ema(close, 20), ema(close, 50), ema(close, 100), ema(close, 200)
    )
    rsi = rsi_wilder(close, 14)
    rsi2 = rsi_wilder(close, 2)
    atr = atr_wilder(frame, 14)
    adx, plus_di, minus_di = adx_dmi(frame, 14)
    average_daily_traded_value_20 = (close * volume).rolling(20, min_periods=20).mean()

    macd = ema(close, 12) - ema(close, 26)
    macd_signal = ema(macd, 9)
    macd_hist = macd - macd_signal

    kst, kst_signal = kst_intermediate_daily(close)
    obv = obv_series(close, volume)
    obv_ema20 = ema(obv, 20)
    cmf20 = cmf_series(frame, 20)

    # Guard against zero-volume history producing inf
    prior_volume_avg = volume.shift(1).rolling(20, min_periods=20).mean().replace(0.0, np.nan)
    volume_ratio = volume / prior_volume_avg
    vol_avg5 = volume.rolling(5, min_periods=5).mean()
    vol_dryup_5v20 = vol_avg5 / prior_volume_avg

    prior_20d_high = high.shift(1).rolling(breakout_lookback, min_periods=breakout_lookback).max()
    breakout_series = close > prior_20d_high
    breakout = bool(breakout_series.iloc[-1])
    fresh_breakout_20d = bool(
        breakout and (len(breakout_series) < 2 or not bool(breakout_series.iloc[-2]))
    )

    prior_55d_high = high.shift(1).rolling(
        leader_breakout_lookback, min_periods=leader_breakout_lookback
    ).max()
    breakout_55d_series = close > prior_55d_high
    breakout_55d = bool(pd.notna(prior_55d_high.iloc[-1]) and breakout_55d_series.iloc[-1])
    fresh_breakout_55d = bool(
        breakout_55d and (len(breakout_55d_series) < 2 or not bool(breakout_55d_series.iloc[-2]))
    )

    # Prior 10-session base range %
    prior_10d_high = high.shift(1).rolling(10, min_periods=10).max()
    prior_10d_low = low.shift(1).rolling(10, min_periods=10).min()
    prev_close_val = float(close.iloc[-2]) if len(close) >= 2 else float(close.iloc[-1])
    range_10d_pct = (
        float((prior_10d_high.iloc[-1] - prior_10d_low.iloc[-1]) / prev_close_val * 100.0)
        if pd.notna(prior_10d_high.iloc[-1]) and pd.notna(prior_10d_low.iloc[-1]) and prev_close_val > 0
        else None
    )

    # Completed weekly bars (kept for backward compatibility) + live intra-week bar (eliminates 4-day Mon-Thu lag)
    weekly_completed = weekly_bars(frame, include_current_week=False)
    weekly_live = weekly_bars(frame, include_current_week=True)
    w_src = weekly_live if len(weekly_live) >= 26 else weekly_completed
    weekly_close = w_src["Close"]
    weekly_e13 = ema(weekly_close, 13)
    weekly_e26 = ema(weekly_close, 26)
    weekly_bull = bool(
        len(weekly_close) >= 26
        and pd.notna(weekly_e13.iloc[-1])
        and pd.notna(weekly_e26.iloc[-1])
        and weekly_close.iloc[-1] > weekly_e13.iloc[-1] > weekly_e26.iloc[-1]
    )

    last_open = float(open_.iloc[-1])
    last_high = float(high.iloc[-1])
    last_low = float(low.iloc[-1])
    last_close = float(close.iloc[-1])
    last_e20 = float(e20.iloc[-1])
    last_e50 = float(e50.iloc[-1])
    last_e200 = float(e200.iloc[-1])
    last_rsi = float(rsi.iloc[-1])
    last_rsi2 = _safe_float(rsi2.iloc[-1])
    last_atr = float(atr.iloc[-1])
    last_volume_ratio = _safe_float(volume_ratio.iloc[-1])
    last_vol_dryup = _safe_float(vol_dryup_5v20.iloc[-1])
    last_macd_hist = float(macd_hist.iloc[-1])
    last_kst = _safe_float(kst.iloc[-1])
    last_kst_signal = _safe_float(kst_signal.iloc[-1])
    last_cmf20 = _safe_float(cmf20.iloc[-1])

    e50_rising = bool(len(e50) > 10 and pd.notna(e50.iloc[-11]) and last_e50 > float(e50.iloc[-11]))
    e200_rising = bool(len(e200) > 20 and pd.notna(e200.iloc[-21]) and last_e200 > float(e200.iloc[-21]))

    bar_range = last_high - last_low
    close_pos = (last_close - last_low) / bar_range if bar_range > 0 else 0.5

    def _chg(n: int) -> float | None:
        return round((last_close / float(close.iloc[-1 - n]) - 1.0) * 100.0, 2) if len(close) > n else None

    ret_1d = _chg(1)
    ret_3d = _chg(3)
    ret_5d = _chg(5)
    ret_20d = _chg(20)

    # V4 Quant: Sharpe-weighted 6m/3m momentum (smooth trends beat volatile spikes)
    daily_ret = close.pct_change()
    vol_126 = daily_ret.rolling(126, min_periods=90).std() * math.sqrt(252.0)
    ret_126_raw = close.pct_change(126)
    ret_63_raw = close.pct_change(63)
    mom_sharpe_series = (0.6 * ret_126_raw + 0.4 * ret_63_raw) / vol_126.replace(0.0, np.nan)
    last_mom_sharpe = _safe_float(mom_sharpe_series.iloc[-1])
    last_atr_pct = round((last_atr / last_close) * 100.0, 2) if last_close > 0 else None

    # Book-based 0-10 score (preserved)
    daily_trend_1 = last_close > last_e50
    daily_trend_2 = last_e50 > last_e200
    trend_points = int(daily_trend_1) + int(daily_trend_2) + int(weekly_bull)

    momentum_rsi = 50 <= last_rsi <= 70
    momentum_signal = (last_macd_hist > 0) or (
        last_kst is not None and last_kst_signal is not None and last_kst > last_kst_signal
    )
    momentum_points = int(momentum_rsi) + int(momentum_signal)

    obv_values = obv.dropna()
    obv_rising = bool(
        len(obv_values) > obv_lookback
        and obv_values.iloc[-1] > obv_values.iloc[-1 - obv_lookback]
    )
    obv_above_ema20 = bool(pd.notna(obv_ema20.iloc[-1]) and float(obv.iloc[-1]) > float(obv_ema20.iloc[-1]))
    volume_expansion = bool(last_volume_ratio is not None and last_volume_ratio >= vol_threshold)
    participation_points = int(volume_expansion) + int(obv_rising)

    relative_strength_ratio = None
    relative_strength_ratio_126 = None
    if benchmark is not None and not benchmark.empty:
        aligned = pd.concat(
            [close.rename("stock"), benchmark["Close"].rename("benchmark")], axis=1
        ).dropna()
        if len(aligned) > lookback_rs:
            stock_return = aligned["stock"].iloc[-1] / aligned["stock"].iloc[-1 - lookback_rs]
            benchmark_return = (
                aligned["benchmark"].iloc[-1] / aligned["benchmark"].iloc[-1 - lookback_rs]
            )
            if benchmark_return > 0:
                relative_strength_ratio = float(stock_return / benchmark_return)
        if len(aligned) > lookback_rs_long:
            stock_return_l = aligned["stock"].iloc[-1] / aligned["stock"].iloc[-1 - lookback_rs_long]
            benchmark_return_l = (
                aligned["benchmark"].iloc[-1] / aligned["benchmark"].iloc[-1 - lookback_rs_long]
            )
            if benchmark_return_l > 0:
                relative_strength_ratio_126 = float(stock_return_l / benchmark_return_l)

    relative_points = int(relative_strength_ratio is not None and relative_strength_ratio > 1.0)
    regime_info = evaluate_market_regime(benchmark)

    hi52, lo52 = float(high.tail(252).max()), float(low.tail(252).min())
    dist_52w_high_pct = round((last_close / hi52 - 1.0) * 100.0, 2) if hi52 else None
    dist_ema20_signed = (last_close / last_e20 - 1.0) * 100.0 if last_e20 else None
    dist_ema50_signed = (last_close / last_e50 - 1.0) * 100.0 if last_e50 else None

    # --- V3 Backtest-Proven Pre-Move Setups ---
    rs63_ok = relative_strength_ratio is None or relative_strength_ratio >= leader_rs_63_min
    rs126_ok = relative_strength_ratio_126 is None or relative_strength_ratio_126 >= leader_rs_126_min
    stage2_leader = bool(
        daily_trend_1
        and daily_trend_2
        and e50_rising
        and e200_rising
        and (dist_52w_high_pct is not None and dist_52w_high_pct >= leader_max_dist_52w)
        and rs63_ok
        and rs126_ok
    )

    # 1. Leader RSI(2) Dip (#1 backtest champion: PF 1.58, +2.53% 20d alpha, 12.7% stop-hit)
    leader_rsi2_dip = bool(
        stage2_leader
        and last_e20 > last_e50
        and last_rsi2 is not None
        and last_rsi2 <= rsi2_dip_max
        and (last_volume_ratio is None or last_volume_ratio <= rsi2_dip_vol_max)
        and (dist_ema50_signed is not None and dist_ema50_signed >= 0.0)
        and (ret_3d is not None and ret_3d <= rsi2_dip_ret3d_max)
    )

    # 2. Quiet Leader Pullback (lowest stop-hit 10.8%; fixes falling-knife bug)
    quiet_leader_pullback = bool(
        stage2_leader
        and last_e20 > last_e50
        and obv_above_ema20
        and dist_ema20_signed is not None
        and -2.0 <= dist_ema20_signed <= 1.5
        and (last_vol_dryup is not None and last_vol_dryup <= quiet_pb_dryup_max)
        and (last_volume_ratio is not None and last_volume_ratio <= 1.0)
        and (ret_1d is not None and -2.0 <= ret_1d <= 1.0)
        and 45.0 <= last_rsi <= 60.0
    )

    # 3. 55-Day Leader Breakout (#2 champion: 62.4% 20d WR, lowest MAE -5.22%, PF 1.40)
    accum_strong = obv_above_ema20 and (last_cmf20 is not None and last_cmf20 > 0.02)
    leader_breakout_55d = bool(
        stage2_leader
        and accum_strong
        and (relative_strength_ratio is None or relative_strength_ratio >= leader_bo_rs63_min)
        and fresh_breakout_55d
        and (dist_52w_high_pct is not None and dist_52w_high_pct >= -8.0)
        and (range_10d_pct is not None and range_10d_pct <= leader_bo_range10_max)
        and (last_volume_ratio is not None and last_volume_ratio >= 1.5)
        and close_pos >= 0.60
        and (dist_ema20_signed is not None and dist_ema20_signed <= 7.0)
        and (ret_1d is not None and ret_1d <= leader_bo_1d_max)
    )

    # General non-falling-knife pullback (for book score compatibility)
    not_falling_knife = bool(
        (ret_1d is None or ret_1d >= -2.5)
        and (last_volume_ratio is None or last_volume_ratio <= 1.35 or last_close >= last_open)
    )
    pullback = bool(
        leader_rsi2_dip
        or quiet_leader_pullback
        or (
            dist_ema20_signed is not None
            and -pullback_max <= dist_ema20_signed <= pullback_max
            and last_e20 > last_e50
            and 40.0 <= last_rsi <= 65.0
            and not_falling_knife
        )
    )
    structure_points = 2 if (breakout or leader_breakout_55d or pullback) else 0

    total_score = (
        trend_points + momentum_points + participation_points + relative_points + structure_points
    )

    # Map V3 setups cleanly onto backward-compatible `setup` + granular `setup_detail`
    tight_20d_breakout = bool(
        fresh_breakout_20d
        and weekly_bull
        and volume_expansion
        and close_pos >= 0.55
        and (dist_ema20_signed is not None and dist_ema20_signed <= 8.0)
    )
    momentum_setup = bool(
        last_close > last_e20 > last_e50
        and 50.0 <= last_rsi <= 68.0
        and last_macd_hist > 0
        and (dist_ema20_signed is not None and dist_ema20_signed <= 6.5)
    )

    if leader_rsi2_dip:
        setup = "Trend pullback"
        setup_detail = "Leader RSI(2) Dip"
    elif leader_breakout_55d:
        setup = "Breakout"
        setup_detail = "55d Leader Breakout"
    elif quiet_leader_pullback:
        setup = "Trend pullback"
        setup_detail = "Quiet Leader Pullback"
    elif tight_20d_breakout:
        setup = "Breakout"
        setup_detail = "Tight 20d Breakout"
    elif pullback and weekly_bull:
        setup = "Trend pullback"
        setup_detail = "EMA20 Trend Pullback"
    elif momentum_setup:
        setup = "Momentum continuation"
        setup_detail = "Momentum Continuation"
    else:
        setup = "Watch"
        setup_detail = "Watch"

    atr_stop_multiple = float(cfg.get("risk", {}).get("atr_stop_multiple", 2.5))
    stop = last_close - last_atr * atr_stop_multiple

    account_equity = cfg.get("risk", {}).get("account_equity_inr")
    quantity = None
    risk_budget = None
    max_gap_up_pct = float(cfg.get("priority", {}).get("max_entry_gap_up_pct", 1.5))
    max_entry_price = round(last_close * (1.0 + max_gap_up_pct / 100.0), 4)
    if account_equity is not None and float(account_equity) > 0:
        eq_val = float(account_equity)
        risk_budget = eq_val * float(cfg.get("risk", {}).get("risk_pct_per_trade", 1.0)) / 100.0
        risk_per_share = last_close - stop
        risk_qty = int(risk_budget // risk_per_share) if risk_per_share > 0 else 0
        max_wt = float(cfg.get("risk", {}).get("max_position_weight_pct", 15.0)) / 100.0
        cap_qty = int((eq_val * max_wt) // last_close) if last_close > 0 else risk_qty
        quantity = min(risk_qty, cap_qty)

    return {
        "symbol": symbol,
        "name": name,
        "market_cap_inr": int(market_cap_inr),
        "market_cap_crore": round(market_cap_inr / 10_000_000, 2),
        "date": frame.index[-1].date().isoformat(),
        "close": round(last_close, 4),
        "ema20": round(last_e20, 4),
        "ema50": round(last_e50, 4),
        "ema200": round(last_e200, 4),
        "weekly_bull": weekly_bull,
        "rsi14": round(last_rsi, 2),
        "rsi2": round(last_rsi2, 2) if last_rsi2 is not None else None,
        "macd_histogram": round(last_macd_hist, 6),
        "kst": round(last_kst, 6) if last_kst is not None else None,
        "kst_signal": round(last_kst_signal, 6) if last_kst_signal is not None else None,
        "volume_ratio_20": round(last_volume_ratio, 3) if last_volume_ratio is not None else None,
        "vol_dryup_5v20": round(last_vol_dryup, 3) if last_vol_dryup is not None else None,
        "obv_rising_20": obv_rising,
        "obv_above_ema20": obv_above_ema20,
        "cmf20": round(last_cmf20, 4) if last_cmf20 is not None else None,
        "relative_strength_ratio_63": (
            round(relative_strength_ratio, 4) if relative_strength_ratio is not None else None
        ),
        "relative_strength_ratio_126": (
            round(relative_strength_ratio_126, 4) if relative_strength_ratio_126 is not None else None
        ),
        "market_regime_bull": regime_info["market_regime_bull"],
        "stage2_leader": stage2_leader,
        "breakout_20d": breakout,
        "fresh_breakout_20d": fresh_breakout_20d,
        "breakout_55d": breakout_55d,
        "leader_breakout_55d": leader_breakout_55d,
        "pullback_ema20": pullback,
        "leader_rsi2_dip": leader_rsi2_dip,
        "quiet_leader_pullback": quiet_leader_pullback,
        "range_10d_pct": round(range_10d_pct, 2) if range_10d_pct is not None else None,
        "close_pos_in_bar": round(close_pos, 3),
        "setup": setup,
        "setup_detail": setup_detail,
        "change_1d_pct": ret_1d,
        "change_3d_pct": ret_3d,
        "change_5d_pct": ret_5d,
        "change_20d_pct": ret_20d,
        "above_ema10": bool(last_close > float(e10.iloc[-1])),
        "above_ema20": bool(last_close > last_e20),
        "above_ema50": bool(last_close > last_e50),
        "above_ema100": bool(last_close > float(e100.iloc[-1])),
        "above_ema200": bool(last_close > last_e200),
        "dist_52w_high_pct": dist_52w_high_pct,
        "new_52w_high": bool(last_close >= hi52 * 0.999),
        "new_52w_low": bool(last_close <= lo52 * 1.001),
        "score": total_score,
        "score_max": 10,
        "score_breakdown": {
            "trend": trend_points,
            "momentum": momentum_points,
            "participation": participation_points,
            "relative_strength": relative_points,
            "price_structure": structure_points,
        },
        "mom_sharpe_126": round(last_mom_sharpe, 4) if last_mom_sharpe is not None else None,
        "atr14": round(last_atr, 4),
        "atr_pct": last_atr_pct,
        "max_entry_price": max_entry_price,
        "adx14": round(float(adx.iloc[-1]), 2) if pd.notna(adx.iloc[-1]) else None,
        "plus_di14": round(float(plus_di.iloc[-1]), 2) if pd.notna(plus_di.iloc[-1]) else None,
        "minus_di14": round(float(minus_di.iloc[-1]), 2) if pd.notna(minus_di.iloc[-1]) else None,
        "average_daily_traded_value_20_inr": (
            round(float(average_daily_traded_value_20.iloc[-1]), 2)
            if pd.notna(average_daily_traded_value_20.iloc[-1])
            else None
        ),
        "distance_ema20_pct": round(dist_ema20_signed, 2) if dist_ema20_signed is not None else None,
        "distance_ema50_pct": round(dist_ema50_signed, 2) if dist_ema50_signed is not None else None,
        "distance_ema200_pct": round((last_close / last_e200 - 1.0) * 100.0, 2) if last_e200 else None,
        "atr_stop_estimate": round(stop, 4),
        "risk_budget_inr": round(risk_budget, 2) if risk_budget is not None else None,
        "estimated_quantity": quantity,
    }
