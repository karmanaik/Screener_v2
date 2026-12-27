"""V4-B Rule-Based Auto Paper-Trading Bot for live forward-validation.

Executes strictly causal t+1 Open entries/exits and intraday ATR/Chandelier stops
matching the 9-year validated V4-B technical strategy:
  - Entries: Priority candidates when NIFTY > EMA50, Universe Breadth >= 45%,
    and not inside an Earnings Blackout window (<= 3d)
  - Execution: Queued at EOD t, filled at t+1 Open if Open <= Signal Close * 1.015
  - Sizing: min(effective_risk / (2.5 * ATR14), effective_max_weight, available cash)
  - Portfolio Drawdown Throttle (Circuit Breaker): If live equity drops >= 10% below
    peak, halves per-trade risk (1.0% -> 0.5%) and trims max weight (15% -> 10%) until
    equity recovers within 5% of peak.
  - Constraints: Max 10 open slots, max 2 per detailed Indian sector, 25 bps RT cost
  - Exits:
      1. Initial 2.5x ATR stop or 3.0x ATR Chandelier trail (intraday low <= stop)
      2. Close < EMA50 (queued for t+1 Open exit)
      3. 40 trading days max hold (queued for t+1 Open exit)
  - Idle Cash: Tracks 6.0% p.a. liquid fund sweep separately alongside pure equity P&L.

Stdlib only (zero external dependencies). Strictly independent of the fundamental screener.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_CONFIG: dict[str, Any] = {
    "strategy_name": "V4-B Quant Pre-Move (Top 25% Sharpe + RSI2 Dip + Breadth>=45%)",
    "initial_capital_inr": 1_000_000.0,
    "max_slots": 10,
    "risk_pct_per_trade": 1.0,
    "max_position_weight_pct": 15.0,
    "max_per_sector": 2,
    "atr_stop_multiple": 2.5,
    "chandelier_atr_multiple": 3.0,
    "max_hold_days": 40,
    "max_entry_gap_up_pct": 1.5,
    "round_trip_cost_bps": 25.0,
    "cash_sweep_annual_pct": 6.0,
    "min_breadth_ema50_pct": 45.0,
    "require_bull_regime": True,
    "block_earnings_blackout_days": 3,
    "drawdown_throttle_trigger_pct": -10.0,
    "drawdown_throttle_release_pct": -5.0,
    "drawdown_throttle_risk_scale": 0.5,
    "drawdown_throttle_weight_cap_pct": 10.0,
}


def _safe_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _safe_sym(symbol: str) -> str:
    return str(symbol or "").strip().upper().replace("/", "_").replace("\\", "_")


def _compute_analytics(
    initial_capital: float,
    closed_trades: list[dict[str, Any]],
    equity_curve: list[dict[str, Any]],
) -> dict[str, Any]:
    # 1. Monthly returns heatmap from equity_curve
    monthly_rows: list[dict[str, Any]] = []
    if equity_curve:
        by_year_month: dict[tuple[int, int], float] = {}
        for pt in equity_curve:
            d = str(pt.get("date") or "")
            if len(d) >= 7:
                try:
                    yr, mo = int(d[:4]), int(d[5:7])
                    by_year_month[(yr, mo)] = float(pt.get("equity", initial_capital))
                except ValueError:
                    pass
        ordered_ym = sorted(by_year_month.keys())
        prev_eq = initial_capital
        year_buckets: dict[int, dict[str, Any]] = {}
        for yr, mo in ordered_ym:
            end_eq = by_year_month[(yr, mo)]
            ret = ((end_eq / prev_eq) - 1.0) * 100.0 if prev_eq > 0 else 0.0
            bucket = year_buckets.setdefault(yr, {"year": yr, "months": {}, "_start_eq": prev_eq, "_end_eq": end_eq})
            bucket["months"][str(mo)] = round(ret, 2)
            bucket["_end_eq"] = end_eq
            prev_eq = end_eq
        for yr in sorted(year_buckets.keys()):
            b = year_buckets[yr]
            ytd = ((b["_end_eq"] / b["_start_eq"]) - 1.0) * 100.0 if b["_start_eq"] > 0 else 0.0
            monthly_rows.append({"year": yr, "months": b["months"], "ytd_pct": round(ytd, 2)})

    # 2. Exit-reason attribution
    def _group_trades(key: str) -> list[dict[str, Any]]:
        groups: dict[str, list[dict[str, Any]]] = {}
        for t in closed_trades:
            label = str(t.get(key) or "Other")
            groups.setdefault(label, []).append(t)
        out = []
        for label, items in groups.items():
            n = len(items)
            wins = sum(1 for x in items if float(x.get("net_pnl_inr", 0.0)) > 0)
            tot_pnl = sum(float(x.get("net_pnl_inr", 0.0)) for x in items)
            avg_ret = sum(float(x.get("return_pct", 0.0)) for x in items) / n
            avg_hold = sum(int(x.get("hold_days", 0)) for x in items) / n
            out.append({
                "label": label,
                "trades": n,
                "win_rate_pct": round(100.0 * wins / n, 1),
                "total_pnl_inr": round(tot_pnl, 2),
                "avg_return_pct": round(avg_ret, 2),
                "avg_hold_days": round(avg_hold, 1),
            })
        out.sort(key=lambda x: (x["total_pnl_inr"], x["trades"]), reverse=True)
        return out

    # 3. Regime attribution
    bull_inv: list[float] = []
    bear_inv: list[float] = []
    bull_rets: list[float] = []
    bear_rets: list[float] = []
    prev_eq = initial_capital
    for pt in equity_curve:
        eq = float(pt.get("equity", initial_capital))
        day_ret = ((eq / prev_eq) - 1.0) if prev_eq > 0 else 0.0
        prev_eq = eq
        reg = pt.get("regime_bull")
        inv = float(pt.get("invested_pct", 0.0))
        if reg is True:
            bull_inv.append(inv)
            bull_rets.append(day_ret)
        elif reg is False:
            bear_inv.append(inv)
            bear_rets.append(day_ret)

    def _compound_pct(rets: list[float]) -> float | None:
        if not rets:
            return None
        acc = 1.0
        for r in rets:
            acc *= (1.0 + r)
        return round((acc - 1.0) * 100.0, 2)

    regime_attr = {
        "bull_days": len(bull_inv),
        "bear_days": len(bear_inv),
        "avg_invested_bull_pct": round(sum(bull_inv) / len(bull_inv), 1) if bull_inv else None,
        "avg_invested_bear_pct": round(sum(bear_inv) / len(bear_inv), 1) if bear_inv else None,
        "bull_cum_return_pct": _compound_pct(bull_rets),
        "bear_cum_return_pct": _compound_pct(bear_rets),
    }

    return {
        "monthly_returns": monthly_rows,
        "exit_attribution": _group_trades("exit_reason"),
        "sector_attribution": _group_trades("sector"),
        "regime_attribution": regime_attr,
    }


def create_initial_state(config: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    init_cap = float(cfg["initial_capital_inr"])
    return {
        "version": "v4-b-paper-1.1",
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "updated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "last_processed_date": None,
        "config": cfg,
        "cash_inr": round(init_cap, 2),
        "cash_sweep_earned_inr": 0.0,
        "peak_equity_inr": round(init_cap, 2),
        "current_drawdown_pct": 0.0,
        "drawdown_throttle_active": False,
        "effective_risk_pct": float(cfg["risk_pct_per_trade"]),
        "effective_max_weight_pct": float(cfg["max_position_weight_pct"]),
        "open_positions": [],
        "pending_entries": [],
        "pending_exits": [],
        "closed_trades": [],
        "skipped_orders": [],
        "equity_curve": [],
        "stats": _compute_stats(init_cap, init_cap, 0.0, [], [], []),
        "analytics": _compute_analytics(init_cap, [], []),
    }


def _load_latest_ohlc(chart_dir: Path | None, symbol: str, target_date: str) -> dict[str, float] | None:
    if chart_dir is None or not chart_dir.is_dir():
        return None
    candidates = [
        chart_dir / f"{_safe_sym(symbol)}.json",
        chart_dir / f"{_safe_sym(symbol.removesuffix('.NS'))}.json",
    ]
    for path in candidates:
        if not path.exists():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        bars = payload.get("candles") or payload.get("bars") or payload.get("data") or []
        if not isinstance(bars, list) or not bars:
            continue
        for bar in reversed(bars[-5:]):
            if isinstance(bar, dict):
                bar_date = str(bar.get("time") or bar.get("date") or "")[:10]
                if bar_date == target_date:
                    o = _safe_float(bar.get("open"))
                    h = _safe_float(bar.get("high"))
                    l = _safe_float(bar.get("low"))
                    c = _safe_float(bar.get("close"))
                    if c is not None and c > 0:
                        return {
                            "open": o if (o is not None and o > 0) else c,
                            "high": h if (h is not None and h > 0) else c,
                            "low": l if (l is not None and l > 0) else c,
                            "close": c,
                        }
            elif isinstance(bar, list) and len(bar) >= 5:
                bar_date = str(bar[0])[:10]
                if bar_date == target_date:
                    o, h, l, c = [_safe_float(x) for x in bar[1:5]]
                    if c is not None and c > 0:
                        return {
                            "open": o if (o is not None and o > 0) else c,
                            "high": h if (h is not None and h > 0) else c,
                            "low": l if (l is not None and l > 0) else c,
                            "close": c,
                        }
    return None


def _compute_stats(
    initial_capital: float,
    current_equity: float,
    cash_sweep_earned: float,
    open_positions: list[dict[str, Any]],
    closed_trades: list[dict[str, Any]],
    equity_curve: list[dict[str, Any]],
) -> dict[str, Any]:
    total_ret = ((current_equity / initial_capital) - 1.0) * 100.0 if initial_capital > 0 else 0.0
    equity_ex_sweep = current_equity - cash_sweep_earned
    ret_ex_sweep = ((equity_ex_sweep / initial_capital) - 1.0) * 100.0 if initial_capital > 0 else 0.0

    max_dd = 0.0
    sharpe = None
    cagr = None
    avg_invested = 0.0
    nifty_ret = None
    alpha_vs_nifty = None

    if equity_curve:
        peak = initial_capital
        daily_rets: list[float] = []
        prev_eq = initial_capital
        invested_vals: list[float] = []
        for pt in equity_curve:
            eq = float(pt.get("equity", initial_capital))
            if eq > peak:
                peak = eq
            if peak > 0:
                dd = ((eq / peak) - 1.0) * 100.0
                if dd < max_dd:
                    max_dd = dd
            if prev_eq > 0:
                daily_rets.append((eq / prev_eq) - 1.0)
            prev_eq = eq
            invested_vals.append(float(pt.get("invested_pct", 0.0)))

        avg_invested = sum(invested_vals) / len(invested_vals)
        n_days = len(equity_curve)
        if n_days >= 20 and initial_capital > 0 and current_equity > 0:
            years = n_days / 252.0
            cagr = ((current_equity / initial_capital) ** (1.0 / years) - 1.0) * 100.0
        if len(daily_rets) >= 5:
            mean_r = sum(daily_rets) / len(daily_rets)
            var_r = sum((r - mean_r) ** 2 for r in daily_rets) / max(len(daily_rets) - 1, 1)
            std_r = math.sqrt(var_r)
            if std_r > 1e-12:
                sharpe = (mean_r / std_r) * math.sqrt(252.0)

        first_nifty = _safe_float(equity_curve[0].get("nifty_close"))
        last_nifty = _safe_float(equity_curve[-1].get("nifty_close"))
        if first_nifty and last_nifty and first_nifty > 0:
            nifty_ret = ((last_nifty / first_nifty) - 1.0) * 100.0
            alpha_vs_nifty = total_ret - nifty_ret

    calmar = (cagr / abs(max_dd)) if (cagr is not None and max_dd < -0.01) else None

    n_trades = len(closed_trades)
    wins = [t for t in closed_trades if float(t.get("net_pnl_inr", 0.0)) > 0]
    losses = [t for t in closed_trades if float(t.get("net_pnl_inr", 0.0)) <= 0]
    win_rate = (len(wins) / n_trades * 100.0) if n_trades > 0 else None
    gross_profit = sum(float(t.get("net_pnl_inr", 0.0)) for t in wins)
    gross_loss = abs(sum(float(t.get("net_pnl_inr", 0.0)) for t in losses))
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else (None if n_trades == 0 else 99.99)
    avg_trade_pct = (
        sum(float(t.get("return_pct", 0.0)) for t in closed_trades) / n_trades
        if n_trades > 0
        else None
    )
    avg_hold_days = (
        sum(int(t.get("hold_days", 0)) for t in closed_trades) / n_trades
        if n_trades > 0
        else None
    )
    realized_pnl = sum(float(t.get("net_pnl_inr", 0.0)) for t in closed_trades)
    unrealized_pnl = sum(float(p.get("unrealized_pnl_inr", 0.0)) for p in open_positions)
    invested_value = sum(float(p.get("market_value_inr", 0.0)) for p in open_positions)
    invested_pct = (invested_value / current_equity * 100.0) if current_equity > 0 else 0.0

    return {
        "equity_inr": round(current_equity, 2),
        "equity_ex_sweep_inr": round(equity_ex_sweep, 2),
        "invested_value_inr": round(invested_value, 2),
        "invested_pct": round(invested_pct, 1),
        "avg_invested_pct": round(avg_invested, 1),
        "total_return_pct": round(total_ret, 2),
        "total_return_ex_sweep_pct": round(ret_ex_sweep, 2),
        "realized_pnl_inr": round(realized_pnl, 2),
        "unrealized_pnl_inr": round(unrealized_pnl, 2),
        "cash_sweep_earned_inr": round(cash_sweep_earned, 2),
        "cagr_pct": round(cagr, 2) if cagr is not None else None,
        "max_drawdown_pct": round(max_dd, 2),
        "sharpe_ratio": round(sharpe, 2) if sharpe is not None else None,
        "calmar_ratio": round(calmar, 2) if calmar is not None else None,
        "total_trades": n_trades,
        "winning_trades": len(wins),
        "losing_trades": len(losses),
        "win_rate_pct": round(win_rate, 1) if win_rate is not None else None,
        "profit_factor": round(profit_factor, 2) if profit_factor is not None else None,
        "avg_trade_pct": round(avg_trade_pct, 2) if avg_trade_pct is not None else None,
        "avg_hold_days": round(avg_hold_days, 1) if avg_hold_days is not None else None,
        "nifty_return_pct": round(nifty_ret, 2) if nifty_ret is not None else None,
        "alpha_vs_nifty_pct": round(alpha_vs_nifty, 2) if alpha_vs_nifty is not None else None,
    }


def step_bot(
    state: dict[str, Any],
    latest_payload: dict[str, Any],
    chart_dir: Path | None = None,
) -> dict[str, Any]:
    """Advance the paper-trading bot by one market day using latest.json."""
    cfg = {**DEFAULT_CONFIG, **(state.get("config") or {})}
    meta = latest_payload.get("metadata") or {}
    market_date = str(meta.get("market_data_date") or meta.get("run_date_ist") or "")[:10]
    if not market_date:
        return state

    if state.get("last_processed_date") == market_date:
        return state

    ranked = latest_payload.get("ranked") or []
    by_sym: dict[str, dict[str, Any]] = {}
    for row in ranked:
        sym = str(row.get("symbol") or "").strip().upper()
        if sym:
            by_sym[sym] = row

    leg_cost_rate = (float(cfg["round_trip_cost_bps"]) / 2.0) / 10_000.0
    cash = float(state.get("cash_inr", cfg["initial_capital_inr"]))
    cash_sweep_earned = float(state.get("cash_sweep_earned_inr", 0.0))
    peak_equity = float(state.get("peak_equity_inr", cfg["initial_capital_inr"]))
    throttle_active = bool(state.get("drawdown_throttle_active", False))

    open_positions: list[dict[str, Any]] = [dict(p) for p in state.get("open_positions", [])]
    pending_entries: list[dict[str, Any]] = [dict(o) for o in state.get("pending_entries", [])]
    pending_exits: list[dict[str, Any]] = [dict(o) for o in state.get("pending_exits", [])]
    closed_trades: list[dict[str, Any]] = list(state.get("closed_trades", []))
    skipped_orders: list[dict[str, Any]] = list(state.get("skipped_orders", []))
    equity_curve: list[dict[str, Any]] = list(state.get("equity_curve", []))

    def get_bar(symbol: str) -> dict[str, float] | None:
        ohlc = _load_latest_ohlc(chart_dir, symbol, market_date)
        row = by_sym.get(symbol)
        if ohlc:
            return ohlc
        if row:
            c = _safe_float(row.get("close"))
            if c and c > 0:
                o = _safe_float(row.get("open")) or c
                h = _safe_float(row.get("high")) or max(o, c)
                l = _safe_float(row.get("low")) or min(o, c)
                return {"open": o, "high": h, "low": l, "close": c}
        return None

    # 1. Accrue 1 trading day of liquid cash sweep on uninvested cash
    if state.get("last_processed_date") is not None and cash > 0 and float(cfg["cash_sweep_annual_pct"]) > 0:
        daily_yield = cash * ((float(cfg["cash_sweep_annual_pct"]) / 100.0) / 252.0)
        cash += daily_yield
        cash_sweep_earned += daily_yield

    # 2. Execute queued t+1 Open exits from yesterday's EOD signals
    pending_exit_map = {str(x["symbol"]): x for x in pending_exits}
    surviving_positions: list[dict[str, Any]] = []
    for pos in open_positions:
        sym = pos["symbol"]
        if sym in pending_exit_map:
            bar = get_bar(sym)
            exit_px = bar["open"] if bar else float(pos["current_price"])
            qty = int(pos["qty"])
            gross_proceeds = qty * exit_px
            exit_cost = gross_proceeds * leg_cost_rate
            net_proceeds = gross_proceeds - exit_cost
            cash += net_proceeds
            net_pnl = net_proceeds - float(pos["entry_cost_total_inr"])
            ret_pct = (net_pnl / float(pos["entry_cost_total_inr"])) * 100.0 if pos["entry_cost_total_inr"] > 0 else 0.0
            closed_trades.append({
                "symbol": sym,
                "name": pos.get("name", ""),
                "sector": pos.get("sector", "Unclassified"),
                "setup": pos.get("setup", ""),
                "entry_date": pos["entry_date"],
                "exit_date": market_date,
                "entry_price": round(float(pos["entry_price"]), 2),
                "exit_price": round(exit_px, 2),
                "qty": qty,
                "hold_days": int(pos.get("hold_days", 1)),
                "net_pnl_inr": round(net_pnl, 2),
                "return_pct": round(ret_pct, 2),
                "exit_reason": pending_exit_map[sym].get("reason", "Queued EOD Exit"),
            })
        else:
            surviving_positions.append(pos)
    open_positions = surviving_positions
    pending_exits = []

    # 3. Pre-open equity & Portfolio Drawdown Throttle check
    mtm_open_val = 0.0
    for pos in open_positions:
        bar = get_bar(pos["symbol"])
        px = bar["open"] if bar else float(pos["current_price"])
        mtm_open_val += int(pos["qty"]) * px
    pre_open_equity = cash + mtm_open_val

    if pre_open_equity > peak_equity:
        peak_equity = pre_open_equity
    pre_open_dd = ((pre_open_equity / peak_equity) - 1.0) * 100.0 if peak_equity > 0 else 0.0
    if pre_open_dd <= float(cfg["drawdown_throttle_trigger_pct"]):
        throttle_active = True
    elif pre_open_dd >= float(cfg["drawdown_throttle_release_pct"]):
        throttle_active = False

    eff_risk_pct = (
        float(cfg["risk_pct_per_trade"]) * float(cfg["drawdown_throttle_risk_scale"])
        if throttle_active
        else float(cfg["risk_pct_per_trade"])
    )
    eff_weight_pct = (
        min(float(cfg["max_position_weight_pct"]), float(cfg["drawdown_throttle_weight_cap_pct"]))
        if throttle_active
        else float(cfg["max_position_weight_pct"])
    )

    sector_counts: dict[str, int] = {}
    for pos in open_positions:
        sec = str(pos.get("sector") or "Unclassified")
        if sec != "Unclassified":
            sector_counts[sec] = sector_counts.get(sec, 0) + 1
    open_symbols = {pos["symbol"] for pos in open_positions}

    # Execute queued t+1 Open entries
    blackout_days = int(cfg.get("block_earnings_blackout_days", 3))
    for order in pending_entries:
        sym = str(order["symbol"])
        if sym in open_symbols:
            continue
        row_today = by_sym.get(sym) or {}
        d_earn = row_today.get("days_to_earnings")
        if bool(row_today.get("earnings_blackout")) or (d_earn is not None and 0 <= int(d_earn) <= blackout_days):
            skipped_orders.append({
                "date": market_date,
                "symbol": sym,
                "reason": f"Earnings blackout (<= {blackout_days}d)",
                "signal_close": order.get("signal_close"),
                "open_price": None,
            })
            continue
        if len(open_positions) >= int(cfg["max_slots"]):
            skipped_orders.append({
                "date": market_date,
                "symbol": sym,
                "reason": f"Max slots ({cfg['max_slots']}) full",
                "signal_close": order.get("signal_close"),
                "open_price": None,
            })
            continue
        sec = str(order.get("sector") or "Unclassified")
        if sec != "Unclassified" and sector_counts.get(sec, 0) >= int(cfg["max_per_sector"]):
            skipped_orders.append({
                "date": market_date,
                "symbol": sym,
                "reason": f"Sector cap ({cfg['max_per_sector']} in {sec})",
                "signal_close": order.get("signal_close"),
                "open_price": None,
            })
            continue
        bar = get_bar(sym)
        if not bar:
            skipped_orders.append({
                "date": market_date,
                "symbol": sym,
                "reason": "Missing t+1 price bar",
                "signal_close": order.get("signal_close"),
                "open_price": None,
            })
            continue
        fill_px = bar["open"]
        max_entry = _safe_float(order.get("max_entry_price"))
        if max_entry and fill_px > max_entry:
            gap_pct = ((fill_px / float(order["signal_close"])) - 1.0) * 100.0 if order.get("signal_close") else 0.0
            skipped_orders.append({
                "date": market_date,
                "symbol": sym,
                "reason": f"Gap-up +{gap_pct:.2f}% > +{cfg['max_entry_gap_up_pct']}% cap",
                "signal_close": order.get("signal_close"),
                "open_price": round(fill_px, 2),
            })
            continue

        atr14 = _safe_float(order.get("atr14"))
        if not atr14 or atr14 <= 0:
            skipped_orders.append({
                "date": market_date,
                "symbol": sym,
                "reason": "Invalid ATR14",
                "signal_close": order.get("signal_close"),
                "open_price": round(fill_px, 2),
            })
            continue

        risk_per_share = float(cfg["atr_stop_multiple"]) * atr14
        risk_budget = pre_open_equity * (eff_risk_pct / 100.0)
        weight_budget = pre_open_equity * (eff_weight_pct / 100.0)
        qty_risk = int(risk_budget // risk_per_share) if risk_per_share > 0 else 0
        qty_cap = int(weight_budget // fill_px)
        qty_cash = int(cash // (fill_px * (1.0 + leg_cost_rate)))
        qty = min(qty_risk, qty_cap, qty_cash)
        if qty <= 0:
            skipped_orders.append({
                "date": market_date,
                "symbol": sym,
                "reason": "Insufficient cash or risk budget for 1 share",
                "signal_close": order.get("signal_close"),
                "open_price": round(fill_px, 2),
            })
            continue

        gross_cost = qty * fill_px
        entry_cost = gross_cost * leg_cost_rate
        total_cost = gross_cost + entry_cost
        cash -= total_cost
        init_stop = fill_px - risk_per_share
        open_positions.append({
            "symbol": sym,
            "name": order.get("name", ""),
            "sector": sec,
            "setup": order.get("setup", ""),
            "entry_date": market_date,
            "entry_price": round(fill_px, 2),
            "qty": qty,
            "entry_cost_total_inr": round(total_cost, 2),
            "atr14_at_entry": round(atr14, 2),
            "initial_stop": round(init_stop, 2),
            "active_stop": round(init_stop, 2),
            "highest_close": round(fill_px, 2),
            "current_price": round(fill_px, 2),
            "market_value_inr": round(qty * fill_px, 2),
            "unrealized_pnl_inr": round(-entry_cost, 2),
            "unrealized_pnl_pct": round((-entry_cost / total_cost) * 100.0, 2),
            "hold_days": 0,
            "throttled_entry": throttle_active,
        })
        open_symbols.add(sym)
        if sec != "Unclassified":
            sector_counts[sec] = sector_counts.get(sec, 0) + 1
    pending_entries = []

    # 4. Evaluate intraday stops & EOD exit rules
    next_open_positions: list[dict[str, Any]] = []
    for pos in open_positions:
        sym = pos["symbol"]
        bar = get_bar(sym)
        row = by_sym.get(sym)
        pos["hold_days"] = int(pos.get("hold_days", 0)) + 1

        if not bar:
            next_open_positions.append(pos)
            continue

        active_stop = float(pos["active_stop"])
        if bar["low"] <= active_stop:
            exit_px = min(bar["open"], active_stop)
            qty = int(pos["qty"])
            gross_proceeds = qty * exit_px
            exit_cost = gross_proceeds * leg_cost_rate
            net_proceeds = gross_proceeds - exit_cost
            cash += net_proceeds
            net_pnl = net_proceeds - float(pos["entry_cost_total_inr"])
            ret_pct = (net_pnl / float(pos["entry_cost_total_inr"])) * 100.0 if pos["entry_cost_total_inr"] > 0 else 0.0
            reason = (
                "Chandelier 3.0x ATR Trail"
                if active_stop > float(pos["initial_stop"]) + 1e-6
                else "Initial 2.5x ATR Stop"
            )
            closed_trades.append({
                "symbol": sym,
                "name": pos.get("name", ""),
                "sector": pos.get("sector", "Unclassified"),
                "setup": pos.get("setup", ""),
                "entry_date": pos["entry_date"],
                "exit_date": market_date,
                "entry_price": round(float(pos["entry_price"]), 2),
                "exit_price": round(exit_px, 2),
                "qty": qty,
                "hold_days": pos["hold_days"],
                "net_pnl_inr": round(net_pnl, 2),
                "return_pct": round(ret_pct, 2),
                "exit_reason": reason,
            })
            continue

        close_px = bar["close"]
        atr_now = _safe_float((row or {}).get("atr14")) or float(pos["atr14_at_entry"])
        highest_close = max(float(pos.get("highest_close", close_px)), close_px)
        chandelier_stop = highest_close - float(cfg["chandelier_atr_multiple"]) * atr_now
        new_stop = max(active_stop, chandelier_stop)

        qty = int(pos["qty"])
        mkt_val = qty * close_px
        est_net_val = mkt_val * (1.0 - leg_cost_rate)
        unreal_pnl = est_net_val - float(pos["entry_cost_total_inr"])
        unreal_pct = (unreal_pnl / float(pos["entry_cost_total_inr"])) * 100.0 if pos["entry_cost_total_inr"] > 0 else 0.0

        pos["highest_close"] = round(highest_close, 2)
        pos["active_stop"] = round(new_stop, 2)
        pos["current_price"] = round(close_px, 2)
        pos["market_value_inr"] = round(mkt_val, 2)
        pos["unrealized_pnl_inr"] = round(unreal_pnl, 2)
        pos["unrealized_pnl_pct"] = round(unreal_pct, 2)

        ema50 = _safe_float((row or {}).get("ema50"))
        if ema50 is not None and close_px < ema50:
            pending_exits.append({
                "symbol": sym,
                "signal_date": market_date,
                "reason": "Trend Break (Close < EMA50)",
            })
        elif pos["hold_days"] >= int(cfg["max_hold_days"]):
            pending_exits.append({
                "symbol": sym,
                "signal_date": market_date,
                "reason": f"Time Cap ({cfg['max_hold_days']}d Max Hold)",
            })

        next_open_positions.append(pos)

    open_positions = next_open_positions

    # 5. Queue new t+1 Open entries from today's V4-B Priority signals
    regime_bull = meta.get("market_regime_bull")
    breadth_pct = _safe_float(meta.get("universe_breadth_ema50_pct"))
    regime_ok = (regime_bull is True) if cfg["require_bull_regime"] else True
    breadth_ok = (breadth_pct is None) or (breadth_pct >= float(cfg["min_breadth_ema50_pct"]))

    if regime_ok and breadth_ok:
        pending_exit_syms = {x["symbol"] for x in pending_exits}
        held_after_exits = [p for p in open_positions if p["symbol"] not in pending_exit_syms]
        held_syms = {p["symbol"] for p in open_positions}
        proj_sector_counts: dict[str, int] = {}
        for p in held_after_exits:
            sec = str(p.get("sector") or "Unclassified")
            if sec != "Unclassified":
                proj_sector_counts[sec] = proj_sector_counts.get(sec, 0) + 1

        slots_available = max(0, int(cfg["max_slots"]) - len(held_after_exits))
        if slots_available > 0:
            candidates = [
                r for r in ranked
                if r.get("priority_status") == "Priority"
                and not bool(r.get("earnings_blackout"))
                and str(r.get("symbol") or "").strip().upper() not in held_syms
            ]
            candidates.sort(
                key=lambda r: (
                    float(r.get("priority_score") or 0.0),
                    float(r.get("mom_sharpe_pct_rank") or 0.0),
                ),
                reverse=True,
            )
            for cand in candidates:
                if len(pending_entries) >= slots_available:
                    break
                sym = str(cand["symbol"]).strip().upper()
                sec = str(cand.get("detailed_sector") or cand.get("sector") or "Unclassified")
                if sec != "Unclassified" and proj_sector_counts.get(sec, 0) >= int(cfg["max_per_sector"]):
                    continue
                close_px = _safe_float(cand.get("close"))
                atr14 = _safe_float(cand.get("atr14"))
                if not close_px or close_px <= 0 or not atr14 or atr14 <= 0:
                    continue
                max_entry = _safe_float(cand.get("max_entry_price")) or round(
                    close_px * (1.0 + float(cfg["max_entry_gap_up_pct"]) / 100.0), 2
                )
                pending_entries.append({
                    "symbol": sym,
                    "name": cand.get("name", ""),
                    "sector": sec,
                    "setup": cand.get("setup_detail") or cand.get("setup") or "",
                    "signal_date": market_date,
                    "signal_close": round(close_px, 2),
                    "max_entry_price": round(max_entry, 2),
                    "atr14": round(atr14, 2),
                    "priority_score": round(float(cand.get("priority_score") or 0.0), 1),
                    "mom_sharpe_pct_rank": cand.get("mom_sharpe_pct_rank"),
                })
                if sec != "Unclassified":
                    proj_sector_counts[sec] = proj_sector_counts.get(sec, 0) + 1

    # 6. Record EOD equity curve snapshot & update circuit breaker / live analytics
    invested_value = sum(float(p.get("market_value_inr", 0.0)) for p in open_positions)
    current_equity = cash + invested_value
    invested_pct = (invested_value / current_equity * 100.0) if current_equity > 0 else 0.0
    nifty_close = _safe_float(meta.get("benchmark_close"))

    if current_equity > peak_equity:
        peak_equity = current_equity
    current_dd = ((current_equity / peak_equity) - 1.0) * 100.0 if peak_equity > 0 else 0.0
    if current_dd <= float(cfg["drawdown_throttle_trigger_pct"]):
        throttle_active = True
    elif current_dd >= float(cfg["drawdown_throttle_release_pct"]):
        throttle_active = False

    eff_risk_pct = (
        float(cfg["risk_pct_per_trade"]) * float(cfg["drawdown_throttle_risk_scale"])
        if throttle_active
        else float(cfg["risk_pct_per_trade"])
    )
    eff_weight_pct = (
        min(float(cfg["max_position_weight_pct"]), float(cfg["drawdown_throttle_weight_cap_pct"]))
        if throttle_active
        else float(cfg["max_position_weight_pct"])
    )

    equity_curve.append({
        "date": market_date,
        "equity": round(current_equity, 2),
        "equity_ex_sweep": round(current_equity - cash_sweep_earned, 2),
        "cash": round(cash, 2),
        "invested_value": round(invested_value, 2),
        "invested_pct": round(invested_pct, 1),
        "open_positions": len(open_positions),
        "nifty_close": round(nifty_close, 2) if nifty_close is not None else None,
        "regime_bull": regime_bull,
        "breadth_pct": round(breadth_pct, 1) if breadth_pct is not None else None,
        "drawdown_pct": round(current_dd, 2),
        "throttled": throttle_active,
    })

    skipped_orders = skipped_orders[-200:]
    init_cap = float(cfg["initial_capital_inr"])

    return {
        **state,
        "version": "v4-b-paper-1.1",
        "updated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "last_processed_date": market_date,
        "config": cfg,
        "cash_inr": round(cash, 2),
        "cash_sweep_earned_inr": round(cash_sweep_earned, 2),
        "peak_equity_inr": round(peak_equity, 2),
        "current_drawdown_pct": round(current_dd, 2),
        "drawdown_throttle_active": throttle_active,
        "effective_risk_pct": round(eff_risk_pct, 2),
        "effective_max_weight_pct": round(eff_weight_pct, 2),
        "market_regime_bull": regime_bull,
        "universe_breadth_ema50_pct": round(breadth_pct, 1) if breadth_pct is not None else None,
        "open_positions": open_positions,
        "pending_entries": pending_entries,
        "pending_exits": pending_exits,
        "closed_trades": closed_trades,
        "skipped_orders": skipped_orders,
        "equity_curve": equity_curve,
        "stats": _compute_stats(
            init_cap,
            current_equity,
            cash_sweep_earned,
            open_positions,
            closed_trades,
            equity_curve,
        ),
        "analytics": _compute_analytics(init_cap, closed_trades, equity_curve),
    }


def export_trades_csv(closed_trades: list[dict[str, Any]], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "symbol", "name", "sector", "setup", "entry_date", "exit_date",
        "entry_price", "exit_price", "qty", "hold_days", "net_pnl_inr",
        "return_pct", "exit_reason",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in closed_trades:
            writer.writerow({k: row.get(k, "") for k in fields})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run V4-B Auto Paper-Trading Bot for one market day.")
    parser.add_argument("--latest", type=Path, default=Path("outputs/latest.json"))
    parser.add_argument("--chart-dir", type=Path, default=Path("outputs/chart_data"))
    parser.add_argument("--state", type=Path, default=Path("docs/bot/state.json"))
    parser.add_argument("--csv", type=Path, default=Path("docs/bot/trades.csv"))
    parser.add_argument("--initial-capital", type=float, default=1_000_000.0)
    args = parser.parse_args(argv)

    if args.state.exists():
        state = json.loads(args.state.read_text(encoding="utf-8"))
    else:
        state = create_initial_state({"initial_capital_inr": args.initial_capital})

    if args.latest.exists():
        latest_payload = json.loads(args.latest.read_text(encoding="utf-8"))
        state = step_bot(state, latest_payload, chart_dir=args.chart_dir)
    else:
        print(f"NOTE: {args.latest} not found; preserving bot state at {args.state}")

    args.state.parent.mkdir(parents=True, exist_ok=True)
    args.state.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    export_trades_csv(state.get("closed_trades", []), args.csv)
    st = state.get("stats", {})
    print(
        f"V4-B Trade Bot updated ({state.get('last_processed_date') or 'init'}): "
        f"Equity ₹{st.get('equity_inr', 0):,.0f} ({st.get('total_return_pct', 0):+.2f}%) | "
        f"Throttle={'ON' if state.get('drawdown_throttle_active') else 'OFF'} "
        f"(Risk {state.get('effective_risk_pct', 1.0)}%) | "
        f"Open {len(state.get('open_positions', []))}/{state['config']['max_slots']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
