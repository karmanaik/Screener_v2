"""Detailed Indian market sectoral taxonomy (~24 thematic NSE sectors).

Maps Yahoo Finance's coarse 11 GICS sectors + 100+ industries into granular,
decision-useful Indian equity sectors so sectoral breadth, rotation, and
diversification caps reflect real market structure (e.g., Banking vs NBFC vs
Insurance vs Capital Markets; Defense vs Capital Goods vs Infrastructure).
"""
from __future__ import annotations

from typing import Any

# Ordered keyword rules checked against lowercased (industry, sector)
_INDUSTRY_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Banking", ("bank",)),
    ("Insurance", ("insurance",)),
    ("Capital Markets & AMC", ("asset management", "capital markets", "financial data", "stock exchange")),
    ("NBFC & Credit Services", ("credit services", "mortgage finance", "financial conglomerates", "consumer finance", "shell companies")),
    ("Aerospace & Defense", ("aerospace", "defense", "defence")),
    ("IT Services & Software", ("information technology", "software", "it services", "cloud")),
    ("Electronics & Semiconductors", ("electronic", "semiconductor", "communication equipment", "scientific & technical", "computer hardware")),
    ("Pharmaceuticals & Biotech", ("drug manufacturers", "pharma", "biotech")),
    ("Healthcare & Hospitals", ("medical care", "hospital", "diagnostic", "healthcare", "medical instruments", "medical devices", "health information")),
    ("Automobiles & Auto Parts", ("auto manufacturers", "auto parts", "auto & truck", "recreational vehicles", "motorcycle")),
    ("Textiles & Apparel", ("textile", "apparel")),
    ("Consumer Durables & Appliances", ("furnishings", "appliances", "home improvement", "footwear", "luxury goods", "residential construction")),
    ("Retail, Hotels & Leisure", ("retail", "restaurant", "lodging", "hotel", "resort", "travel", "leisure", "gambling", "personal services")),
    ("FMCG & Packaged Foods", ("packaged foods", "household & personal", "beverages", "confectioners", "tobacco", "farm products", "grocery", "food distribution")),
    ("Specialty Chemicals & Agri", ("specialty chemicals", "chemicals", "agricultural inputs", "fertilizer")),
    ("Metals & Mining", ("steel", "aluminum", "aluminium", "copper", "metal fabrication", "metals & mining", "gold", "silver", "coal", "coking")),
    ("Cement & Building Materials", ("building materials", "cement", "building products", "lumber", "paper", "packaging & containers")),
    ("Oil, Gas & Energy", ("oil & gas", "refining", "petroleum", "energy")),
    ("Power & Renewables", ("utilities", "renewable", "solar", "independent power", "regulated electric", "regulated gas")),
    ("Logistics & Transport", ("marine shipping", "freight", "logistics", "railroad", "airline", "airport", "trucking", "rental & leasing")),
    ("Capital Goods & Electricals", ("industrial machinery", "electrical equipment", "industrial distribution", "tools & accessories", "heavy construction machinery", "pollution", "security & protection")),
    ("Infrastructure & EPC", ("engineering & construction", "infrastructure", "conglomerates", "consulting services", "staffing", "waste management", "business equipment")),
    ("Real Estate", ("real estate", "reit")),
    ("Telecom & Media", ("telecom", "entertainment", "broadcasting", "internet content", "advertising", "publishing")),
)

_SECTOR_FALLBACK: dict[str, str] = {
    "financial services": "NBFC & Credit Services",
    "technology": "IT Services & Software",
    "healthcare": "Pharmaceuticals & Biotech",
    "consumer cyclical": "Retail, Hotels & Leisure",
    "consumer defensive": "FMCG & Packaged Foods",
    "industrials": "Capital Goods & Electricals",
    "basic materials": "Specialty Chemicals & Agri",
    "energy": "Oil, Gas & Energy",
    "utilities": "Power & Renewables",
    "real estate": "Real Estate",
    "communication services": "Telecom & Media",
}


def classify_detailed_sector(sector: Any, industry: Any = None) -> str:
    """Return a granular Indian market sector from (sector, industry)."""
    sec = str(sector or "").strip()
    ind = str(industry or "").strip()
    sec_l = sec.lower()
    ind_l = ind.lower()

    if ind_l and ind_l not in ("unclassified", "unknown", "n/a", "other", "none"):
        for label, keywords in _INDUSTRY_RULES:
            if any(kw in ind_l for kw in keywords):
                return label

    if sec_l and sec_l not in ("unclassified", "unknown", "n/a", "other", "none"):
        if sec_l in _SECTOR_FALLBACK:
            return _SECTOR_FALLBACK[sec_l]
        return sec

    return "Unclassified"


def build_detailed_sector_summary(
    rows: list[dict[str, Any]],
    field: str = "detailed_sector",
) -> list[dict[str, Any]]:
    """Build rich sectoral breadth, momentum, and RRG rotation quadrant stats."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        label = str(row.get(field) or "").strip()
        if not label or label.lower() in ("unclassified", "unknown", "n/a"):
            continue
        groups.setdefault(label, []).append(row)

    result: list[dict[str, Any]] = []
    for label, members in groups.items():
        n = len(members)
        if n == 0:
            continue

        def _avg(key: str) -> float | None:
            vals = [float(x[key]) for x in members if x.get(key) is not None]
            return round(sum(vals) / len(vals), 2) if vals else None

        pct_ema20 = round(100.0 * sum(1 for x in members if float(x.get("close") or 0) > float(x.get("ema20") or 0)) / n, 1)
        pct_ema50 = round(100.0 * sum(1 for x in members if float(x.get("close") or 0) > float(x.get("ema50") or 0)) / n, 1)
        pct_ema200 = round(100.0 * sum(1 for x in members if float(x.get("close") or 0) > float(x.get("ema200") or 0)) / n, 1)
        strong_rs_cnt = sum(1 for x in members if float(x.get("relative_strength_ratio_63") or 0) > 1.0)
        strong_rs_pct = round(100.0 * strong_rs_cnt / n, 1)
        avg_rs_63 = _avg("relative_strength_ratio_63")
        avg_mom = _avg("mom_sharpe_pct_rank")
        avg_1d = _avg("change_1d_pct")
        avg_5d = _avg("change_5d_pct")
        avg_score = round(sum(float(x.get("score") or 0) for x in members) / n, 2)
        priority_cnt = sum(1 for x in members if x.get("priority_status") == "Priority")
        breakouts = sum(1 for x in members if x.get("setup") == "Breakout")
        pullbacks = sum(1 for x in members if x.get("setup") == "Trend pullback")

        # Classic 4-quadrant market rotation classification
        rs_strong = (avg_rs_63 or 0.0) >= 1.0
        breadth_strong = pct_ema50 >= 50.0
        if rs_strong and breadth_strong:
            quadrant = "Leading"
        elif (not rs_strong) and breadth_strong:
            quadrant = "Improving"
        elif rs_strong and (not breadth_strong):
            quadrant = "Weakening"
        else:
            quadrant = "Lagging"

        leaders = sorted(
            members,
            key=lambda x: (float(x.get("priority_score") or 0), float(x.get("mom_sharpe_pct_rank") or 0)),
            reverse=True,
        )[:3]
        top_leaders = [str(x.get("symbol", "")).removesuffix(".NS") for x in leaders if x.get("symbol")]

        result.append({
            "sector": label,
            "stocks": n,
            "average_score": avg_score,
            "avg_1d_pct": avg_1d,
            "avg_5d_pct": avg_5d,
            "avg_rs_63": avg_rs_63,
            "avg_mom_pct_rank": round(avg_mom * 100.0, 1) if avg_mom is not None else None,
            "above_ema50": sum(1 for x in members if float(x.get("close") or 0) > float(x.get("ema50") or 0)),
            "pct_above_ema20": pct_ema20,
            "pct_above_ema50": pct_ema50,
            "pct_above_ema200": pct_ema200,
            "breakouts": breakouts,
            "pullbacks": pullbacks,
            "strong_rs": strong_rs_cnt,
            "strong_rs_pct": strong_rs_pct,
            "priority_count": priority_cnt,
            "quadrant": quadrant,
            "top_leaders": top_leaders,
        })

    result.sort(
        key=lambda x: (
            x["priority_count"],
            x["avg_rs_63"] or 0.0,
            x["pct_above_ema50"],
            x["stocks"],
        ),
        reverse=True,
    )
    return result
