"""Combine Technical (V4-B) + Fundamental (V1.5-Clean) outputs into actionable Buy/Watch/Sell/Hold signals (trades.json)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from src.sectors import classify_detailed_sector
except Exception:
    def classify_detailed_sector(sector: Any, industry: Any = None) -> str:  # type: ignore[misc]
        return str(sector or "Unclassified")


def _f(v: Any, d: float = 0.0) -> float:
    try:
        x = float(v)
        return x if x == x and abs(x) != float("inf") else d
    except (TypeError, ValueError):
        return d


def _opt_f(v: Any) -> float | None:
    try:
        if v is None or isinstance(v, bool):
            return None
        x = float(v)
        return x if x == x and abs(x) != float("inf") else None
    except (TypeError, ValueError):
        return None


def _market_context(tech: dict[str, Any]) -> dict[str, Any]:
    meta = tech.get("metadata") or {}
    regime = str(meta.get("market_regime") or "bull").lower()
    breadth = _opt_f(meta.get("breadth_above_ema50_pct"))
    breadth_min = _f(meta.get("breadth_min_pct"), 45.0)
    regime_ok = regime != "bear"
    breadth_ok = True if breadth is None else (breadth >= breadth_min)
    return {
        "regime": regime,
        "breadth_pct": round(breadth, 1) if breadth is not None else None,
        "breadth_min_pct": breadth_min,
        "gate_open": bool(regime_ok and breadth_ok),
        "gate_reason": (
            "Market healthy (NIFTY Bull & Breadth OK)"
            if (regime_ok and breadth_ok)
            else ("NIFTY Bear regime" if not regime_ok else f"Breadth {breadth:.1f}% < {breadth_min:.0f}%")
        ),
    }


def signal(r: dict[str, Any], s: dict[str, Any], market: dict[str, Any] | None = None) -> dict[str, Any]:
    """Compute confluence Buy/Watch/Sell/Hold signal for one symbol from Technical + Fundamental records."""
    mkt = market or {"regime": "bull", "breadth_pct": None, "breadth_min_pct": 45.0, "gate_open": True}
    raw_f = _opt_f((s.get("scores") or {}).get("composite"))
    analysis_complete = (s.get("analysis_complete") is not False) and (raw_f is not None)
    F = raw_f if raw_f is not None else 0.0
    flags = int(s.get("red_flag_count") or 0)
    P = _f(r.get("priority_score"))
    comb = (F + P) / 2.0

    close = _f(r.get("close"))
    ema50 = _f(r.get("ema50"))
    atr14 = _f(r.get("atr14"))
    atr_pct = _opt_f(r.get("atr_pct"))
    if atr_pct is None and close > 0 and atr14 > 0:
        atr_pct = (atr14 / close) * 100.0
    rs63 = _f(r.get("relative_strength_ratio_63"))
    earnings_blackout = bool(r.get("earnings_blackout"))
    earnings_days = r.get("earnings_days_away")

    down = close < ema50 and _f(r.get("minus_di14")) > _f(r.get("plus_di14")) and _f(r.get("adx14")) >= 20
    vol_ok = True if atr_pct is None else (atr_pct <= 5.5)
    gate_open = bool(mkt.get("gate_open", True))

    sig = "hold"
    why: list[str] = []

    if not analysis_complete:
        sig = "hold"
        why.append("Incomplete fund data")
    elif (
        F >= 65.0
        and flags == 0
        and bool(r.get("priority_eligible"))
        and comb >= 75.0
        and gate_open
        and not earnings_blackout
        and vol_ok
    ):
        sig = "buy"
        why = [f"Fund {F:.0f}", f"Tech {P:.0f}", str(r.get("setup") or "Leader"), "Clean"]
        if rs63 > 1.0:
            why.append(f"RS {rs63:.2f}x")
        if s.get("diversified_top_pick"):
            why.append("Fund Top-30")
    elif (
        (down and (F < 60.0 or flags > 0))
        or flags >= 3
        or (F < 40.0 and close < ema50)
        or (close < ema50 and flags >= 2)
    ):
        sig = "sell"
        if down:
            why.append("Trend broken")
        elif close < ema50:
            why.append("Below EMA50")
        if flags:
            why.append(f"{flags} red flags")
        if F < 60.0:
            why.append(f"Fund {F:.0f}")
    elif F >= 65.0 and flags == 0 and close > ema50 and comb >= 68.0:
        sig = "watch"
        why.append(f"Fund {F:.0f} Clean")
        if not gate_open:
            why.append(str(mkt.get("gate_reason") or "Market gate closed"))
        if earnings_blackout:
            why.append(f"Earnings in {earnings_days}d" if earnings_days is not None else "Earnings blackout")
        if not vol_ok and atr_pct is not None:
            why.append(f"ATR {atr_pct:.1f}% > 5.5%")
        if not r.get("priority_eligible"):
            why.append("Awaiting tech setup")
        elif comb < 75.0:
            why.append(f"Comb {comb:.0f} < 75")
    else:
        if F < 65.0:
            why.append(f"Fund {F:.0f}")
        if flags:
            why.append(f"{flags} red flags")
        if not r.get("priority_eligible"):
            why.append("Tech gates")
        if not gate_open and F >= 65.0 and flags == 0:
            why.append("Market gate")
        if earnings_blackout:
            why.append("Earnings blackout")
        if F >= 65.0 and not flags and r.get("priority_eligible") and comb < 75.0:
            why.append(f"Score {comb:.0f}")

    stop = _f(r.get("atr_stop_estimate"))
    if stop <= 0 and close > 0 and atr14 > 0:
        stop = close - 2.5 * atr14
    risk = max(0.0, close - stop) if stop > 0 else 0.0
    risk_pct = (risk / close * 100.0) if (close > 0 and risk > 0) else None
    max_entry = round(close * 1.015, 2) if close > 0 else None

    dsec = (
        s.get("detailed_sector")
        or r.get("detailed_sector")
        or classify_detailed_sector(s.get("sector") or r.get("sector"), s.get("industry") or r.get("industry"))
    )

    return {
        "sym": s.get("symbol"),
        "name": s.get("name"),
        "sector": s.get("sector") or r.get("sector") or "",
        "detailed_sector": dsec,
        "is_financial": bool(s.get("is_financial")),
        "sig": sig,
        "comb": round(comb, 1),
        "F": round(F, 1),
        "P": round(P, 1),
        "setup": r.get("setup") or "",
        "entry": round(close, 2),
        "max_entry": max_entry,
        "stop": round(stop, 2),
        "risk": round(risk, 2),
        "risk_pct": round(risk_pct, 1) if risk_pct is not None else None,
        "target": round(close + 2.0 * risk, 2) if risk > 0 else None,
        "target_3r": round(close + 3.0 * risk, 2) if risk > 0 else None,
        "rs63": round(rs63, 2) if rs63 > 0 else None,
        "atr_pct": round(atr_pct, 2) if atr_pct is not None else None,
        "earnings_blackout": earnings_blackout,
        "earnings_days": earnings_days,
        "fund_top_pick": bool(s.get("diversified_top_pick")),
        "diversified_buy": False,
        "why": why,
        "strong": sig == "buy" and comb >= 84.0,
    }


def apply_buy_sector_cap(items: list[dict[str, Any]], max_per_sector: int = 2, max_fin: int = 3) -> None:
    """Tag actionable BUY signals under V4-B sector diversity limits (Max 2 per detailed sector,
    Max 3 Financials) so the user can filter to a balanced portfolio without hiding runner-ups."""
    buys = sorted([x for x in items if x["sig"] == "buy"], key=lambda x: x["comb"], reverse=True)
    sec_cnt: dict[str, int] = {}
    fin_cnt = 0
    for item in buys:
        dsec = item.get("detailed_sector") or "Unclassified"
        if item.get("is_financial") and fin_cnt >= max_fin:
            item["diversified_buy"] = False
            item["why"] = list(item["why"]) + ["Fin cap"]
            continue
        if sec_cnt.get(dsec, 0) >= max_per_sector:
            item["diversified_buy"] = False
            item["why"] = list(item["why"]) + ["Sector cap"]
            continue
        item["diversified_buy"] = True
        sec_cnt[dsec] = sec_cnt.get(dsec, 0) + 1
        if item.get("is_financial"):
            fin_cnt += 1


def build(tech: dict[str, Any], fund: dict[str, Any]) -> dict[str, Any]:
    fm = {s["symbol"]: s for s in fund.get("stocks", [])}
    mkt = _market_context(tech)
    items: list[dict[str, Any]] = []
    for r in tech.get("ranked", []):
        s = fm.get(str(r.get("symbol", "")).removesuffix(".NS"))
        if s:
            items.append(signal(r, s, market=mkt))
    apply_buy_sector_cap(items, max_per_sector=2, max_fin=3)
    return {
        "technical_date": (tech.get("metadata") or {}).get("market_data_date"),
        "fundamental_date": ((fund.get("meta") or {}).get("generated_at_ist") or "")[:10],
        "model_version": "Confluence V2 (Tech V4-B + Fund V1.5-Clean)",
        "market": mkt,
        "counts": {
            "buy": sum(1 for x in items if x["sig"] == "buy"),
            "buy_diversified": sum(1 for x in items if x["sig"] == "buy" and x["diversified_buy"]),
            "watch": sum(1 for x in items if x["sig"] == "watch"),
            "sell": sum(1 for x in items if x["sig"] == "sell"),
            "hold": sum(1 for x in items if x["sig"] == "hold"),
            "total": len(items),
        },
        "items": items,
    }


def main(out: Path, tech_path: Path | None = None, fund_path: Path | None = None) -> None:
    t = tech_path if (tech_path and tech_path.exists()) else (ROOT / "outputs" / "latest.json")
    f = fund_path if (fund_path and fund_path.exists()) else (ROOT / "docs" / "fundamental" / "data" / "screener_results.json")
    if not (t.exists() and f.exists()):
        print("trades.json skipped (missing data)")
        return
    data = build(json.loads(t.read_text(encoding="utf-8")), json.loads(f.read_text(encoding="utf-8")))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    print(
        f"trades.json: {len(data['items'])} items "
        f"(buy={data['counts']['buy']} [{data['counts']['buy_diversified']} div], "
        f"watch={data['counts']['watch']}, sell={data['counts']['sell']})"
    )
