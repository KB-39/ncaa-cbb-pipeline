"""Public prediction-market client & live EV scorer for Kalshi & Polymarket CBB contracts."""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Any

import joblib
import numpy as np
import pandas as pd
import requests
from scipy.stats import norm

import config
from data_fetcher import (
    build_espn_session,
    fetch_json,
    safe_float,
    utc_iso_to_eastern_date,
)
from models import compute_ot_prob, mixture_over_prob
from predict import (
    _TOTAL_COVER_PRECISION_WEIGHT,
    _fair_market_margin_from_spread,
    american_to_implied_prob,
    power_devig_probs,
)

logger = logging.getLogger(__name__)

# Market data MUST hit api.elections.kalshi.com first; external-api.kalshi.com is the trading host
KALSHI_BASE_URLS = (
    "https://api.elections.kalshi.com/trade-api/v2",
    "https://external-api.kalshi.com/trade-api/v2",
)
KALSHI_CBB_SERIES = {
    "KXNCAAMBGAME": "moneyline",
    "KXNCAAMBSPREAD": "spread",
    "KXNCAAMBTOTAL": "total",
}
KALSHI_CBB_MAKER_FEE_RATE = 0.0175

POLY_US_BASE_URL = "https://gateway.polymarket.us"
POLY_GAMMA_BASE_URL = "https://gamma-api.polymarket.com"
POLY_CLOB_BASE_URL = "https://clob.polymarket.com"
POLY_DATA_API_BASE_URL = "https://data-api.polymarket.com"

# Guard against half, quarter, team-total, and player-prop markets masquerading as full-game lines
_NON_FULLGAME_RE = re.compile(
    r"\b(1st half|2nd half|first half|second half|1h|2h|half|quarter|1q|2q|3q|4q|"
    r"team total|points race|race to|first to|overtime|double|triple|rebounds|assists|points\+|player)\b",
    re.IGNORECASE,
)

_KALSHI_TICKER_DATE_RE = re.compile(r"-(\d{2})([A-Z]{3})(\d{2})")
_MONTH_MAP = {
    "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
    "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12,
}

_TEAM_SYNONYMS: dict[str, tuple[str, ...]] = {
    "connecticut": ("uconn",),
    "uconn": ("connecticut",),
    "ole miss": ("mississippi",),
    "mississippi": ("ole miss",),
    "nc state": ("north carolina state",),
    "north carolina state": ("nc state",),
    "pitt": ("pittsburgh",),
    "pittsburgh": ("pitt",),
    "umass": ("massachusetts",),
    "massachusetts": ("umass",),
    "lsu": ("louisiana state",),
    "smu": ("southern methodist",),
    "tcu": ("texas christian",),
    "ucf": ("central florida",),
    "byu": ("brigham young",),
    "vcu": ("virginia commonwealth",),
    "unlv": ("nevada las vegas",),
    "utep": ("texas el paso",),
    "utsa": ("texas san antonio",),
    "fiu": ("florida international",),
    "fau": ("florida atlantic",),
    "fdu": ("fairleigh dickinson",),
    "umbc": ("maryland baltimore county",),
    "njit": ("new jersey tech",),
    "liu": ("long island", "long island university"),
    "long island": ("liu", "long island university"),
    "siue": ("siu edwardsville", "southern illinois edwardsville"),
    "uic": ("illinois chicago",),
    "santa barbara": ("uc santa barbara", "ucsb"),
    "uc santa barbara": ("santa barbara", "ucsb"),
    "csu northridge": ("cal state northridge", "csun"),
    "cal state northridge": ("csu northridge", "csun"),
    "etsu": ("east tennessee state",),
    "east tennessee state": ("etsu",),
    "app state": ("appalachian state",),
    "appalachian state": ("app state",),
    "sam houston": ("sam houston state",),
    "sam houston state": ("sam houston",),
    "charleston": ("college of charleston",),
    "college of charleston": ("charleston",),
    "lmu": ("loyola marymount",),
    "loyola marymount": ("lmu",),
    "loyola chicago": ("loyola-chicago",),
    "omaha": ("nebraska omaha",),
    "miami oh": ("miami ohio",),
    "miami ohio": ("miami oh",),
    "se louisiana": ("southeastern louisiana",),
    "s illinois": ("southern illinois",),
    "e washington": ("eastern washington",),
    "n dakota st": ("north dakota state",),
    "w carolina": ("western carolina",),
    "c michigan": ("central michigan",),
    "w michigan": ("western michigan",),
    "hou christian": ("houston christian",),
    "purdue fw": ("purdue fort wayne",),
    "mcneese": ("mcneese state",),
    "nicholls": ("nicholls state",),
    "grambling": ("grambling state",),
}


# ==============================================================================
# 1. EXACT EXCHANGE FEE SCHEDULES & BINARY EV MATH
# ==============================================================================
def kalshi_taker_fee(price: float) -> float:
    """Kalshi standard taker fee per $1 binary contract: 0.07 * p * (1 - p)."""
    p = float(np.clip(price, 0.0, 1.0))
    return 0.07 * p * (1.0 - p)


def kalshi_maker_fee(price: float, maker_fee_rate: float = KALSHI_CBB_MAKER_FEE_RATE) -> float:
    """Kalshi CBB series maker fee per $1 contract: 0.0175 * p * (1 - p)."""
    if maker_fee_rate <= 0.0:
        return 0.0
    p = float(np.clip(price, 0.0, 1.0))
    return float(maker_fee_rate) * p * (1.0 - p)


def polymarket_us_taker_fee(price: float, taker_rate: float = 0.11) -> float:
    """Polymarket US conservative retail Tier-1 taker fee: 0.11 * p * (1 - p) (API rate: 0.0695)."""
    p = float(np.clip(price, 0.0, 1.0))
    return float(taker_rate) * p * (1.0 - p)


def polymarket_global_taker_fee(price: float) -> float:
    """Polymarket Global sports taker fee per $1 contract: 0.05 * p * (1 - p)."""
    p = float(np.clip(price, 0.0, 1.0))
    return 0.05 * p * (1.0 - p)


def exchange_fee_for_venue(venue: str, price: float, execution: str = "taker") -> float:
    """Return exact per-contract fee in [0, 1] dollars for Kalshi / Polymarket US / Polymarket."""
    v = venue.lower()
    ex = execution.lower()
    if ex == "maker":
        if "kalshi" in v:
            return kalshi_maker_fee(price, KALSHI_CBB_MAKER_FEE_RATE)
        return 0.0
    if "kalshi" in v:
        return kalshi_taker_fee(price)
    if "polymarket us" in v:
        return polymarket_us_taker_fee(price, 0.0695 if ex == "taker_api" else 0.11)
    if "polymarket" in v:
        return polymarket_global_taker_fee(price)
    return 0.0


def evaluate_binary_contract_ev(
    model_prob: float,
    buy_price: float,
    fee_per_contract: float,
) -> dict[str, float]:
    """Compute exact cost, net edge, and ROI on risked capital for a $1 binary contract."""
    q = float(np.clip(model_prob, 0.01, 0.99))
    p = float(np.clip(buy_price, 0.01, 0.99))
    cost = p + max(0.0, float(fee_per_contract))
    if cost <= 0.0 or cost >= 1.0:
        return {"cost": cost, "ev_dollars": -1.0, "edge_pct": -100.0, "roi_pct": -100.0}
    ev = q - cost
    return {
        "cost": round(cost, 4),
        "ev_dollars": round(ev, 4),
        "edge_pct": round(ev * 100.0, 2),
        "roi_pct": round((ev / cost) * 100.0, 2),
    }


def solve_max_maker_bid(
    model_prob: float,
    venue: str,
    min_edge: float = 0.03,
) -> float | None:
    """Solve highest whole-cent limit bid maintaining >= min_edge net after venue maker fees."""
    q = float(np.clip(model_prob, 0.01, 0.99))
    best_p: float | None = None
    for cents in range(1, 100):
        px = cents / 100.0
        fee = exchange_fee_for_venue(venue, px, "maker")
        if q - (px + fee) >= min_edge:
            best_p = px
        else:
            break
    return best_p


def compute_binary_kelly_units(model_prob: float, cost: float) -> float:
    """Exact fractional Kelly stake for a $1 binary contract (capped at MAX_STAKE_UNITS)."""
    if cost <= 0.01 or cost >= 0.99:
        return 0.0
    q = float(np.clip(model_prob, 0.01, 0.99))
    full_k = (q - cost) / (1.0 - cost)
    if full_k <= 0.0:
        return 0.0
    frac = float(getattr(config, "KELLY_FRACTION", 0.25))
    max_u = float(getattr(config, "MAX_STAKE_UNITS", 1.0))
    return round(float(np.clip(frac * full_k, 0.0, max_u)), 2)


# ==============================================================================
# 2. ASCII-FOLDING NORMALIZATION & D-I TEAM RESOLUTION
# ==============================================================================
def _norm_school_text(val: Any) -> str:
    raw = unicodedata.normalize("NFKD", str(val or ""))
    ascii_txt = raw.encode("ascii", "ignore").decode("ascii").lower().strip()
    ascii_txt = ascii_txt.replace("&", " and ")
    ascii_txt = re.sub(r"\bst\.?\b", "state", ascii_txt)
    ascii_txt = re.sub(r"\buniv\.?\b", "university", ascii_txt)
    ascii_txt = re.sub(r"[^a-z0-9\s]", " ", ascii_txt)
    return re.sub(r"\s+", " ", ascii_txt).strip()


def build_di_team_matcher(
    di_teams: dict[str, dict[str, str]] | None = None,
) -> list[tuple[str, str]]:
    """Build length-descending (normalized_phrase, team_id) pairs so longer names match first."""
    if di_teams is None and config.DI_TEAMS_FILE.exists():
        try:
            with open(config.DI_TEAMS_FILE, "r", encoding="utf-8") as fh:
                di_teams = json.load(fh)
        except Exception:
            di_teams = {}
    if not di_teams:
        return []

    alias_map: dict[str, str] = {}
    abbr_counts: dict[str, int] = {}
    for info in di_teams.values():
        ab = str(info.get("abbreviation") or "").lower().strip()
        if ab:
            abbr_counts[ab] = abbr_counts.get(ab, 0) + 1

    for tid, info in di_teams.items():
        tid_s = str(tid)
        short_n = str(info.get("shortDisplayName") or "").strip()
        disp_n = str(info.get("displayName") or "").strip()
        abbr_n = str(info.get("abbreviation") or "").strip()

        candidates: list[str] = [short_n, disp_n]
        if disp_n and " " in disp_n:
            parts = disp_n.split()
            if len(parts) >= 2:
                candidates.append(" ".join(parts[:-1]))
            if len(parts) >= 3:
                candidates.append(" ".join(parts[:-2]))
        if short_n:
            candidates.append(re.sub(r"\bSt\b", "State", short_n))
            candidates.append(re.sub(r"\bSt\b", "Saint", short_n))
        if abbr_n and len(abbr_n) >= 3 and abbr_counts.get(abbr_n.lower(), 0) == 1:
            candidates.append(abbr_n)

        expanded: list[str] = []
        for cand in candidates:
            norm_c = _norm_school_text(cand)
            if not norm_c:
                continue
            expanded.append(norm_c)
            if norm_c in _TEAM_SYNONYMS:
                expanded.extend(_TEAM_SYNONYMS[norm_c])

        for norm_c in expanded:
            if len(norm_c) >= 3 and norm_c not in alias_map:
                alias_map[norm_c] = tid_s

    return sorted(alias_map.items(), key=lambda x: len(x[0]), reverse=True)


def match_team_id_in_text(
    text: str,
    matcher: list[tuple[str, str]],
    exclude_ids: set[str] | None = None,
) -> str | None:
    """Match the longest unambiguous D-I school name inside a market title/outcome."""
    norm_t = f" {_norm_school_text(text)} "
    if len(norm_t.strip()) < 2:
        return None
    excl = exclude_ids or set()
    for phrase, tid in matcher:
        if tid in excl:
            continue
        if f" {phrase} " in norm_t:
            return tid
    return None


def match_two_teams_in_title(
    title: str,
    matcher: list[tuple[str, str]],
) -> tuple[str | None, str | None]:
    """Extract two distinct team IDs safely (handles 'Michigan State at Michigan' overlaps)."""
    norm_t = _norm_school_text(title)
    hits: list[tuple[int, str]] = []
    used_spans: list[tuple[int, int]] = []
    used_ids: set[str] = set()

    padded = f" {norm_t} "
    for phrase, tid in matcher:
        if tid in used_ids:
            continue
        needle = f" {phrase} "
        search_from = 0
        while True:
            idx = padded.find(needle, search_from)
            if idx < 0:
                break
            span_end = idx + len(phrase)
            if not any(not (span_end <= s0 or idx >= s1) for s0, s1 in used_spans):
                used_spans.append((idx, span_end))
                used_ids.add(tid)
                hits.append((idx, tid))
                break
            search_from = idx + 1
        if len(hits) >= 2:
            break

    if len(hits) < 2:
        return None, None
    hits.sort(key=lambda x: x[0])
    return hits[0][1], hits[1][1]


def _parse_kalshi_event_date(event_ticker: str, fallback_iso: str = "") -> str:
    m = _KALSHI_TICKER_DATE_RE.search(str(event_ticker or "").upper())
    if m:
        yy, mon_str, dd = int(m.group(1)), m.group(2), int(m.group(3))
        mm = _MONTH_MAP.get(mon_str)
        if mm:
            try:
                return f"{2000 + yy:04d}-{mm:02d}-{dd:02d}"
            except Exception:
                pass
    if fallback_iso:
        return utc_iso_to_eastern_date(fallback_iso)
    return ""


def _parse_price_prob(val: Any, is_dollars: bool | None = None) -> float | None:
    if val is None or val == "":
        return None
    f = safe_float(val)
    if f is None:
        return None
    if is_dollars is True:
        return float(f) if 0.0 <= f <= 1.0 else None
    if is_dollars is False:
        f_adj = f / 100.0 if (isinstance(val, int) or f > 1.0) else f
        return float(f_adj) if 0.0 <= f_adj <= 1.0 else None
    if f > 1.0 and f <= 100.0:
        f = f / 100.0
    if 0.0 <= f <= 1.0:
        return float(f)
    return None


def _pick_price(mapping: dict[str, Any], *keys: str) -> float | None:
    for k in keys:
        if k in mapping and mapping[k] is not None:
            is_dlr = k.endswith("_dollars") or isinstance(mapping[k], str)
            p = _parse_price_prob(mapping[k], is_dollars=is_dlr if k.endswith("_dollars") else None)
            if p is not None:
                return p
    return None


def _parse_json_list(val: Any) -> list[Any]:
    if isinstance(val, list):
        return val
    if isinstance(val, str) and val.strip().startswith("["):
        try:
            parsed = json.loads(val)
            return parsed if isinstance(parsed, list) else []
        except Exception:
            return []
    return []


# ==============================================================================
# 3. KALSHI CLIENT (LIVE EVENTS/MARKETS + HISTORICAL ARCHIVE + YES/NO EMISSION)
# ==============================================================================
def _kalshi_get(
    session: requests.Session,
    path: str,
    params: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    for base in KALSHI_BASE_URLS:
        data = fetch_json(session, f"{base}{path}", params=params)
        if data is not None:
            return data
    return None


def fetch_kalshi_cbb_markets(
    status: str = "open",
    max_pages_per_series: int = 4,
    di_teams: dict[str, dict[str, str]] | None = None,
) -> list[dict[str, Any]]:
    """
    Fetch open or settled Kalshi Men's CBB Moneyline, Spread, and Total contracts.
    Emits both YES and NO sides for Spread & Total ladders so underdogs & unders are priced.
    """
    matcher = build_di_team_matcher(di_teams)
    if not matcher:
        return []

    session = build_espn_session()
    contracts: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()

    def _add_parsed(raw_m: dict[str, Any], s_ticker: str, m_type: str, ev_title: str = "", archived: bool = False) -> None:
        if ev_title and not raw_m.get("title"):
            raw_m = {**raw_m, "title": ev_title}
        for c in _parse_kalshi_market_entries(raw_m, s_ticker, m_type, matcher, archived=archived):
            ck = (c["ticker"], c.get("contract_side", "YES"))
            if ck not in seen_keys:
                seen_keys.add(ck)
                contracts.append(c)

    try:
        for series_ticker, mkt_type in KALSHI_CBB_SERIES.items():
            if status == "open":
                cursor = ""
                ev_ok = False
                for _ in range(max_pages_per_series):
                    ev_params: dict[str, Any] = {
                        "series_ticker": series_ticker,
                        "status": "open",
                        "with_nested_markets": "true",
                        "limit": 200,
                    }
                    if cursor:
                        ev_params["cursor"] = cursor
                    ev_payload = _kalshi_get(session, "/events", params=ev_params)
                    if not ev_payload:
                        break
                    events = ev_payload.get("events") or []
                    if events:
                        ev_ok = True
                    for ev in events:
                        ev_title = str(ev.get("title") or "").strip()
                        for m in ev.get("markets") or []:
                            _add_parsed(m, series_ticker, mkt_type, ev_title=ev_title, archived=False)
                    cursor = str(ev_payload.get("cursor") or "")
                    if not cursor or len(events) < 200:
                        break
                if ev_ok:
                    continue

            cursor = ""
            for _ in range(max_pages_per_series):
                params: dict[str, Any] = {
                    "series_ticker": series_ticker,
                    "status": status,
                    "mve_filter": "exclude",
                    "limit": 1000,
                }
                if cursor:
                    params["cursor"] = cursor
                payload = _kalshi_get(session, "/markets", params=params)
                if not payload:
                    break
                raw_mkts = payload.get("markets") or []
                for m in raw_mkts:
                    _add_parsed(m, series_ticker, mkt_type, archived=False)
                cursor = str(payload.get("cursor") or "")
                if not cursor or len(raw_mkts) < 1000:
                    break

            if status == "settled":
                h_cursor = ""
                for _ in range(max_pages_per_series):
                    h_params: dict[str, Any] = {
                        "series_ticker": series_ticker,
                        "limit": 200,
                    }
                    if h_cursor:
                        h_params["cursor"] = h_cursor
                    h_payload = _kalshi_get(session, "/historical/markets", params=h_params)
                    if not h_payload:
                        break
                    h_mkts = h_payload.get("markets") or []
                    for m in h_mkts:
                        _add_parsed(m, series_ticker, mkt_type, archived=True)
                    h_cursor = str(h_payload.get("cursor") or "")
                    if not h_cursor or len(h_mkts) < 200:
                        break
    finally:
        session.close()

    logger.info("Fetched %d Kalshi %s CBB contract sides.", len(contracts), status)
    return contracts


def _parse_kalshi_market_entries(
    m: dict[str, Any],
    series_ticker: str,
    mkt_type: str,
    matcher: list[tuple[str, str]],
    archived: bool = False,
) -> list[dict[str, Any]]:
    ticker = str(m.get("ticker") or "").strip()
    event_ticker = str(m.get("event_ticker") or "").strip()
    title = str(m.get("title") or "").strip()
    yes_sub = str(m.get("yes_sub_title") or m.get("subtitle") or "").strip()
    no_sub = str(m.get("no_sub_title") or "").strip()
    if not ticker or not title:
        return []
    if _NON_FULLGAME_RE.search(f"{title} {yes_sub}"):
        return []

    t1, t2 = match_two_teams_in_title(title, matcher)
    if not t1 or not t2:
        return []

    ev_date = _parse_kalshi_event_date(
        event_ticker,
        fallback_iso=str(m.get("expected_expiration_time") or m.get("close_time") or ""),
    )

    yes_bid = _pick_price(m, "yes_bid_dollars", "yes_bid")
    yes_ask = _pick_price(m, "yes_ask_dollars", "yes_ask")
    no_bid = _pick_price(m, "no_bid_dollars", "no_bid")
    no_ask = _pick_price(m, "no_ask_dollars", "no_ask")

    if yes_ask is None and no_bid is not None:
        yes_ask = round(1.0 - no_bid, 4)
    if yes_bid is None and no_ask is not None:
        yes_bid = round(1.0 - no_ask, 4)
    if no_bid is None and yes_ask is not None:
        no_bid = round(1.0 - yes_ask, 4)
    if no_ask is None and yes_bid is not None:
        no_ask = round(1.0 - yes_bid, 4)

    last_px = _pick_price(m, "last_price_dollars", "previous_price_dollars", "last_price")
    yes_mid = (
        round(0.5 * (yes_bid + yes_ask), 4)
        if yes_bid is not None and yes_ask is not None and yes_ask > 0
        else last_px
    )
    no_mid = (
        round(0.5 * (no_bid + no_ask), 4)
        if no_bid is not None and no_ask is not None and no_ask > 0
        else (round(1.0 - last_px, 4) if last_px is not None else None)
    )

    res_raw = str(m.get("result") or "").lower().strip()
    settled_yes = True if res_raw == "yes" else (False if res_raw == "no" else None)
    vol = float(safe_float(m.get("volume_fp") or m.get("volume"), 0.0) or 0.0)
    oi = float(safe_float(m.get("open_interest_fp") or m.get("open_interest"), 0.0) or 0.0)

    strike = safe_float(m.get("floor_strike"))
    out: list[dict[str, Any]] = []

    if mkt_type == "moneyline":
        target_tid = match_team_id_in_text(yes_sub, matcher)
        if target_tid is None:
            suffix = ticker.split("-")[-1].lower()
            target_tid = match_team_id_in_text(suffix, matcher)
        if target_tid not in (t1, t2):
            return []
        other_tid = t2 if target_tid == t1 else t1

        out.append({
            "venue": "Kalshi",
            "series_ticker": series_ticker,
            "market_type": "moneyline",
            "ticker": ticker,
            "contract_side": "YES",
            "event_ticker": event_ticker,
            "event_date": ev_date,
            "title": title,
            "team1_id": t1,
            "team2_id": t2,
            "target_team_id": target_tid,
            "side_label": yes_sub or target_tid,
            "line": None,
            "yes_bid": yes_bid,
            "yes_ask": yes_ask,
            "yes_mid": yes_mid,
            "last_price": last_px,
            "settled_yes": settled_yes,
            "volume": vol,
            "open_interest": oi,
            "is_historical_archive": archived,
        })
        if no_bid is not None or no_ask is not None:
            out.append({
                "venue": "Kalshi",
                "series_ticker": series_ticker,
                "market_type": "moneyline",
                "ticker": ticker,
                "contract_side": "NO",
                "event_ticker": event_ticker,
                "event_date": ev_date,
                "title": title,
                "team1_id": t1,
                "team2_id": t2,
                "target_team_id": other_tid,
                "side_label": no_sub or f"NO {yes_sub}",
                "line": None,
                "yes_bid": no_bid,
                "yes_ask": no_ask,
                "yes_mid": no_mid,
                "last_price": (round(1.0 - last_px, 4) if last_px is not None else None),
                "settled_yes": (not settled_yes) if settled_yes is not None else None,
                "volume": vol,
                "open_interest": oi,
                "is_historical_archive": archived,
            })
        return out

    if mkt_type == "spread":
        target_tid = match_team_id_in_text(yes_sub, matcher)
        if target_tid not in (t1, t2):
            return []
        other_tid = t2 if target_tid == t1 else t1
        if strike is None:
            num_m = re.search(r"over\s+([0-9]+(?:\.[0-9]+)?)", yes_sub, re.IGNORECASE)
            strike = safe_float(num_m.group(1)) if num_m else None
        if strike is None:
            return []

        abs_strike = abs(float(strike))
        out.append({
            "venue": "Kalshi",
            "series_ticker": series_ticker,
            "market_type": "spread",
            "ticker": ticker,
            "contract_side": "YES",
            "event_ticker": event_ticker,
            "event_date": ev_date,
            "title": title,
            "team1_id": t1,
            "team2_id": t2,
            "target_team_id": target_tid,
            "side_label": yes_sub,
            "line": -abs_strike,
            "yes_bid": yes_bid,
            "yes_ask": yes_ask,
            "yes_mid": yes_mid,
            "last_price": last_px,
            "settled_yes": settled_yes,
            "volume": vol,
            "open_interest": oi,
            "is_historical_archive": archived,
        })
        out.append({
            "venue": "Kalshi",
            "series_ticker": series_ticker,
            "market_type": "spread",
            "ticker": ticker,
            "contract_side": "NO",
            "event_ticker": event_ticker,
            "event_date": ev_date,
            "title": title,
            "team1_id": t1,
            "team2_id": t2,
            "target_team_id": other_tid,
            "side_label": no_sub or f"Opponent +{abs_strike:.1f}",
            "line": abs_strike,
            "yes_bid": no_bid,
            "yes_ask": no_ask,
            "yes_mid": no_mid,
            "last_price": (round(1.0 - last_px, 4) if last_px is not None else None),
            "settled_yes": (not settled_yes) if settled_yes is not None else None,
            "volume": vol,
            "open_interest": oi,
            "is_historical_archive": archived,
        })
        return out

    if mkt_type == "total":
        if strike is None:
            num_m = re.search(r"([0-9]+(?:\.[0-9]+)?)", yes_sub)
            strike = safe_float(num_m.group(1)) if num_m else None
        if strike is None:
            return []
        line_val = float(strike)
        yes_side = "UNDER" if "under" in yes_sub.lower() else "OVER"
        no_side = "OVER" if yes_side == "UNDER" else "UNDER"

        out.append({
            "venue": "Kalshi",
            "series_ticker": series_ticker,
            "market_type": "total",
            "ticker": ticker,
            "contract_side": "YES",
            "event_ticker": event_ticker,
            "event_date": ev_date,
            "title": title,
            "team1_id": t1,
            "team2_id": t2,
            "target_team_id": None,
            "side_label": yes_side,
            "line": line_val,
            "yes_bid": yes_bid,
            "yes_ask": yes_ask,
            "yes_mid": yes_mid,
            "last_price": last_px,
            "settled_yes": settled_yes,
            "volume": vol,
            "open_interest": oi,
            "is_historical_archive": archived,
        })
        out.append({
            "venue": "Kalshi",
            "series_ticker": series_ticker,
            "market_type": "total",
            "ticker": ticker,
            "contract_side": "NO",
            "event_ticker": event_ticker,
            "event_date": ev_date,
            "title": title,
            "team1_id": t1,
            "team2_id": t2,
            "target_team_id": None,
            "side_label": no_side,
            "line": line_val,
            "yes_bid": no_bid,
            "yes_ask": no_ask,
            "yes_mid": no_mid,
            "last_price": (round(1.0 - last_px, 4) if last_px is not None else None),
            "settled_yes": (not settled_yes) if settled_yes is not None else None,
            "volume": vol,
            "open_interest": oi,
            "is_historical_archive": archived,
        })
        return out

    return []


def enrich_kalshi_pretip_prices(
    contracts: list[dict[str, Any]],
    tipoff_utc_by_pair: dict[tuple[str, str, str], str],
    max_requests: int = 250,
) -> list[dict[str, Any]]:
    """
    Fetch strictly pre-tip Kalshi 60m candlesticks (routing archived tickers to
    /historical/markets/{ticker}/candlesticks) so backtests never leak in-game prices.
    """
    by_ticker: dict[str, list[dict[str, Any]]] = {}
    targets: list[tuple[str, str, bool, int]] = []
    seen_tickers: set[str] = set()

    for c in contracts:
        tk = str(c["ticker"])
        by_ticker.setdefault(tk, []).append(c)
        if tk in seen_tickers:
            continue
        key_a = (c["event_date"], c["team1_id"], c["team2_id"])
        key_b = (c["event_date"], c["team2_id"], c["team1_id"])
        tip_iso = tipoff_utc_by_pair.get(key_a) or tipoff_utc_by_pair.get(key_b)
        if not tip_iso:
            continue
        try:
            dt = datetime.fromisoformat(tip_iso.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            tip_ts = int(dt.timestamp())
            seen_tickers.add(tk)
            targets.append((tk, str(c["series_ticker"]), bool(c.get("is_historical_archive", False)), tip_ts))
        except Exception:
            continue
        if len(targets) >= max_requests:
            break

    if not targets:
        return contracts

    session = build_espn_session()

    def _pull_candle(
        item: tuple[str, str, bool, int],
    ) -> tuple[str, float | None, float | None, float | None]:
        tk, s_tk, is_arch, tip_ts = item
        params = {
            "start_ts": tip_ts - 7200,
            "end_ts": tip_ts,
            "period_interval": 60,
        }
        paths = (
            [f"/historical/markets/{tk}/candlesticks", f"/series/{s_tk}/markets/{tk}/candlesticks"]
            if is_arch
            else [f"/series/{s_tk}/markets/{tk}/candlesticks", f"/historical/markets/{tk}/candlesticks"]
        )
        payload = None
        for p in paths:
            payload = _kalshi_get(session, p, params=params)
            if payload and payload.get("candlesticks"):
                break
        if not payload:
            return tk, None, None, None
        candles = payload.get("candlesticks") or []
        valid = [cd for cd in candles if int(cd.get("end_period_ts") or 0) <= tip_ts]
        if not valid:
            return tk, None, None, None
        last_c = valid[-1]
        bid = _pick_price(last_c.get("yes_bid") or {}, "close_dollars", "close")
        ask = _pick_price(last_c.get("yes_ask") or {}, "close_dollars", "close")
        px = _pick_price(last_c.get("price") or {}, "close_dollars", "close")
        return tk, bid, ask, px

    updated = 0
    try:
        with ThreadPoolExecutor(max_workers=min(6, config.MAX_WORKERS)) as pool:
            futures = [pool.submit(_pull_candle, t) for t in targets]
            for fut in as_completed(futures):
                try:
                    tk, y_bid, y_ask, y_px = fut.result()
                except Exception:
                    continue
                if y_bid is None and y_ask is None and y_px is None:
                    continue
                for c in by_ticker.get(tk, []):
                    is_no = str(c.get("contract_side", "YES")) == "NO"
                    if not is_no:
                        bid, ask, px = y_bid, y_ask, y_px
                    else:
                        bid = round(1.0 - y_ask, 4) if y_ask is not None else None
                        ask = round(1.0 - y_bid, 4) if y_bid is not None else None
                        px = round(1.0 - y_px, 4) if y_px is not None else None
                    c["yes_bid"] = bid if bid is not None else c["yes_bid"]
                    c["yes_ask"] = ask if ask is not None else c["yes_ask"]
                    c["last_price"] = px if px is not None else c["last_price"]
                    if bid is not None and ask is not None and ask > 0:
                        c["yes_mid"] = round(0.5 * (bid + ask), 4)
                    elif px is not None:
                        c["yes_mid"] = px
                    c["pretip_verified"] = True
                updated += 1
    finally:
        session.close()

    logger.info("Enriched %d/%d settled Kalshi tickers with pre-tip candlesticks.", updated, len(targets))
    return contracts


# ==============================================================================
# 4. POLYMARKET CLIENT (POLYMARKET US FULL-EVENT + GAMMA + CLOB PRE-TIP)
# ==============================================================================
def fetch_polymarket_cbb_markets(
    closed: bool = False,
    di_teams: dict[str, dict[str, str]] | None = None,
    fetch_us_bbo: bool = True,
    target_team_pairs: set[tuple[str, str]] | None = None,
) -> list[dict[str, Any]]:
    """
    Fetch open or closed CBB contracts from Polymarket US (expanding matched eligible
    events via /v1/events/slug/{slug} to retrieve spreads/totals) with Gamma fallback.
    """
    matcher = build_di_team_matcher(di_teams)
    if not matcher:
        return []

    session = build_espn_session()
    contracts: list[dict[str, Any]] = []
    try:
        # 1. Active Polymarket US Gateway discovery
        if not closed:
            us_payload = fetch_json(
                session,
                f"{POLY_US_BASE_URL}/v2/leagues/cbb/events",
                params={"limit": 1000, "active": "true", "closed": "false"},
            )
            us_events = (us_payload or {}).get("events") or []

            matched_events: list[dict[str, Any]] = []
            slugs_to_expand: list[str] = []
            direct_events: list[dict[str, Any]] = []
            for ev in us_events:
                slug = str(ev.get("slug") or "").strip()
                t1, t2 = match_two_teams_in_title(str(ev.get("title") or ""), matcher)
                if not t1 or not t2:
                    continue
                if target_team_pairs is not None:
                    pair = (min(t1, t2), max(t1, t2))
                    if pair not in target_team_pairs:
                        continue
                matched_events.append(ev)
                if slug:
                    slugs_to_expand.append(slug)
                else:
                    direct_events.append(ev)

            if slugs_to_expand:
                def _pull_us_event(slug: str) -> dict[str, Any] | None:
                    resp = fetch_json(
                        session,
                        f"{POLY_US_BASE_URL}/v1/events/slug/{slug}",
                        params={"groups": "true"},
                    )
                    if isinstance(resp, dict) and "event" in resp and isinstance(resp["event"], dict):
                        return resp["event"]
                    return resp

                expanded_by_slug: dict[str, dict[str, Any]] = {}
                with ThreadPoolExecutor(max_workers=min(8, config.MAX_WORKERS)) as pool:
                    fut_map = {pool.submit(_pull_us_event, s): s for s in slugs_to_expand[:120]}
                    for fut in as_completed(fut_map):
                        s = fut_map[fut]
                        try:
                            ev_full = fut.result()
                            if ev_full and ev_full.get("markets"):
                                expanded_by_slug[s] = ev_full
                        except Exception:
                            pass

                for ev in matched_events:
                    s = str(ev.get("slug") or "").strip()
                    if not s:
                        continue
                    use_ev = expanded_by_slug.get(s, ev)
                    contracts.extend(_parse_polymarket_event(use_ev, matcher, venue="Polymarket US"))

            for ev in direct_events:
                contracts.extend(_parse_polymarket_event(ev, matcher, venue="Polymarket US"))

            if contracts and fetch_us_bbo:
                _enrich_polymarket_us_bbo(session, contracts, max_bbo=500)

        # 2. Polymarket Gamma API (for closed historical replay or active fallback)
        if not contracts:
            sports_list = fetch_json(session, f"{POLY_GAMMA_BASE_URL}/sports")
            cbb_series: list[Any] = []
            if isinstance(sports_list, list):
                for sp in sports_list:
                    code = str(sp.get("sport") or "").lower()
                    if any(tok in code for tok in ("cbb", "ncaab", "ncaam", "ncaa-basketball", "college-basketball")):
                        raw_ser = sp.get("series")
                        if isinstance(raw_ser, list):
                            cbb_series.extend(raw_ser)
                        elif raw_ser:
                            cbb_series.append(raw_ser)

            query_specs: list[dict[str, Any]] = [
                {"series_id": s, "tag_id": "100639"} for s in dict.fromkeys(cbb_series)
            ]
            query_specs.extend(
                {"tag_slug": slug, "tag_id": "100639"}
                for slug in ("ncaa-basketball", "cbb", "ncaab")
            )
            query_specs.extend(
                {"tag_slug": slug}
                for slug in ("ncaa-basketball", "cbb", "ncaab")
            )

            seen_gamma_tickers: set[str] = set()
            for q_spec in query_specs:
                spec_hits = 0
                for page in range(3 if closed else 1):
                    gamma_params: dict[str, Any] = {
                        "limit": 100,
                        "offset": page * 100,
                        "closed": "true" if closed else "false",
                        "order": "closed_time" if closed else "volume_24hr",
                        "ascending": "false",
                        **q_spec,
                    }
                    gamma_events = fetch_json(session, f"{POLY_GAMMA_BASE_URL}/events", params=gamma_params)
                    if not isinstance(gamma_events, list) or not gamma_events:
                        break
                    for ev in gamma_events:
                        for c in _parse_polymarket_event(ev, matcher, venue="Polymarket"):
                            if c["ticker"] not in seen_gamma_tickers:
                                seen_gamma_tickers.add(c["ticker"])
                                contracts.append(c)
                                spec_hits += 1
                    if len(gamma_events) < 100:
                        break
                if spec_hits > 0:
                    break
    finally:
        session.close()

    logger.info("Fetched %d Polymarket CBB contract sides (closed=%s).", len(contracts), closed)
    return contracts


def enrich_polymarket_pretip_prices(
    contracts: list[dict[str, Any]],
    tipoff_utc_by_pair: dict[tuple[str, str, str], str],
    max_requests: int = 200,
) -> list[dict[str, Any]]:
    """
    Fetch strictly pre-tip Polymarket probabilities via CLOB prices-history / Data API v2
    so settled Polymarket CBB contracts can be replayed without resolution leakage.
    """
    targets: list[tuple[dict[str, Any], int]] = []
    for c in contracts:
        tok = str(c.get("clob_token_id") or "").strip()
        if not tok or not c.get("event_date"):
            continue
        key_a = (c["event_date"], c["team1_id"], c["team2_id"])
        key_b = (c["event_date"], c["team2_id"], c["team1_id"])
        tip_iso = tipoff_utc_by_pair.get(key_a) or tipoff_utc_by_pair.get(key_b)
        if not tip_iso:
            continue
        try:
            dt = datetime.fromisoformat(tip_iso.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            tip_ts = int(dt.timestamp())
            targets.append((c, tip_ts))
        except Exception:
            continue
        if len(targets) >= max_requests:
            break

    if not targets:
        return contracts

    session = build_espn_session()

    def _pull_poly_hist(item: tuple[dict[str, Any], int]) -> tuple[dict[str, Any], float | None]:
        c, tip_ts = item
        tok = str(c["clob_token_id"])
        p_clob = fetch_json(
            session,
            f"{POLY_CLOB_BASE_URL}/prices-history",
            params={
                "market": tok,
                "startTs": tip_ts - 7200,
                "endTs": tip_ts,
                "fidelity": 15,
            },
        )
        hist = (p_clob or {}).get("history") or []
        valid = [pt for pt in hist if int(pt.get("t") or 0) <= tip_ts]
        if valid:
            px = _parse_price_prob(valid[-1].get("p"))
            if px is not None:
                return c, px

        p_v2 = fetch_json(
            session,
            f"{POLY_DATA_API_BASE_URL}/v2/prices-history",
            params={
                "token_id": tok,
                "start": tip_ts - 7200,
                "end": tip_ts,
                "bucket_seconds": 900,
            },
        )
        rows = (p_v2 or {}).get("history") or (p_v2 or {}).get("prices") or []
        if isinstance(rows, list) and rows:
            px = _parse_price_prob(rows[-1].get("p") or rows[-1].get("price"))
            if px is not None:
                return c, px
        return c, None

    updated = 0
    try:
        with ThreadPoolExecutor(max_workers=min(6, config.MAX_WORKERS)) as pool:
            futures = [pool.submit(_pull_poly_hist, t) for t in targets]
            for fut in as_completed(futures):
                try:
                    c, px = fut.result()
                except Exception:
                    continue
                if px is not None and 0.02 <= px <= 0.98:
                    c["yes_mid"] = round(px, 4)
                    c["last_price"] = round(px, 4)
                    c["pretip_verified"] = True
                    updated += 1
    finally:
        session.close()

    logger.info("Enriched %d/%d settled Polymarket contracts with pre-tip CLOB prices.", updated, len(targets))
    return contracts


def _parse_polymarket_event(
    ev: dict[str, Any],
    matcher: list[tuple[str, str]],
    venue: str,
) -> list[dict[str, Any]]:
    title = str(ev.get("title") or "").strip()
    t1, t2 = match_two_teams_in_title(title, matcher)
    if not t1 or not t2:
        return []

    ev_date_raw = str(ev.get("startTime") or ev.get("eventDate") or ev.get("startDate") or "")
    ev_date = utc_iso_to_eastern_date(ev_date_raw) if ev_date_raw else ""

    out: list[dict[str, Any]] = []
    seen_slug_side: set[tuple[str, str]] = set()

    for m in ev.get("markets") or []:
        if not isinstance(m, dict):
            continue
        smt = str(m.get("sportsMarketType") or m.get("sportsMarketTypeV2") or "").lower().strip()
        question = str(m.get("question") or m.get("groupItemTitle") or title).strip()
        slug = str(m.get("slug") or m.get("id") or "").strip()
        if not slug:
            continue
        if _NON_FULLGAME_RE.search(f"{smt} {question}"):
            continue

        if "moneyline" in smt or "winner" in question.lower() or smt == "moneyline":
            mkt_type = "moneyline"
        elif "spread" in smt or "spread" in question.lower():
            mkt_type = "spread"
        elif "total" in smt or "o/u" in question.lower() or "over/under" in question.lower():
            mkt_type = "total"
        else:
            continue

        market_sides = m.get("marketSides") or []
        clob_tokens = _parse_json_list(m.get("clobTokenIds"))
        line_val = safe_float(m.get("line"))
        is_closed = bool(m.get("closed", ev.get("closed", False)))
        vol = float(safe_float(m.get("volumeNum") or m.get("volume"), 0.0) or 0.0)

        # Path A: Polymarket US Retail `marketSides` (explicit `long: True/False`)
        if isinstance(market_sides, list) and len(market_sides) >= 2:
            for i, ms in enumerate(market_sides[:2]):
                out_lbl = str(ms.get("description") or "").strip()
                team_obj = ms.get("team") or {}
                team_hints = " ".join(
                    str(team_obj.get(k) or "") for k in ("name", "alias", "abbreviation")
                ).strip()
                px = _parse_price_prob(ms.get("price"))
                is_long = bool(ms.get("long")) if "long" in ms else (i == 0)
                c_side = "YES" if is_long else "NO"

                if (slug, c_side) in seen_slug_side:
                    continue

                target_tid: str | None = None
                eff_line = line_val
                side_lbl = out_lbl

                if mkt_type in ("moneyline", "spread"):
                    target_tid = match_team_id_in_text(f"{team_hints} {out_lbl}", matcher)
                    if target_tid not in (t1, t2):
                        continue
                    if mkt_type == "spread":
                        signed_m = re.search(r"([+-]\s*\d+(?:\.\d+)?)", out_lbl)
                        if signed_m:
                            eff_line = float(signed_m.group(1).replace(" ", ""))
                        elif eff_line is not None:
                            eff_line = float(eff_line) if is_long else -float(eff_line)
                        else:
                            continue
                else:
                    if eff_line is None:
                        num_m = re.search(r"(\d+(?:\.\d+)?)", out_lbl)
                        eff_line = safe_float(num_m.group(1)) if num_m else None
                    if eff_line is None:
                        continue
                    low_l = out_lbl.lower()
                    side_lbl = "OVER" if "over" in low_l else ("UNDER" if "under" in low_l else out_lbl.upper())
                    if side_lbl not in ("OVER", "UNDER"):
                        continue

                seen_slug_side.add((slug, c_side))
                out.append({
                    "venue": venue,
                    "series_ticker": "CBB",
                    "market_type": mkt_type,
                    "ticker": f"{slug}::{c_side}",
                    "raw_slug": slug,
                    "clob_token_id": str(clob_tokens[i]) if i < len(clob_tokens) else "",
                    "contract_side": c_side,
                    "is_long_side": is_long,
                    "outcome_idx": i,
                    "event_ticker": str(ev.get("slug") or ev.get("id") or ""),
                    "event_date": ev_date,
                    "title": question,
                    "team1_id": t1,
                    "team2_id": t2,
                    "target_team_id": target_tid,
                    "side_label": side_lbl,
                    "line": eff_line,
                    "yes_bid": None,
                    "yes_ask": None,
                    "yes_mid": px,
                    "last_price": px,
                    "settled_yes": (True if px >= 0.99 else (False if px <= 0.01 else None)) if (is_closed and px is not None) else None,
                    "volume": vol,
                    "open_interest": 0.0,
                })
            continue

        # Path B: Polymarket Gamma `outcomes` / `outcomePrices`
        outcomes = _parse_json_list(m.get("outcomes"))
        prices = [_parse_price_prob(x) for x in _parse_json_list(m.get("outcomePrices"))]
        if len(outcomes) < 2 or len(prices) < 2:
            continue

        bid_0 = _parse_price_prob(m.get("bestBid"))
        ask_0 = _parse_price_prob(m.get("bestAsk"))

        for i in (0, 1):
            out_lbl = str(outcomes[i]).strip()
            px = prices[i]
            if px is None:
                continue
            c_side = "YES" if i == 0 else "NO"
            if (slug, c_side) in seen_slug_side:
                continue

            target_tid = None
            side_lbl = out_lbl
            eff_line = line_val

            if mkt_type in ("moneyline", "spread"):
                target_tid = match_team_id_in_text(out_lbl, matcher)
                if target_tid not in (t1, t2):
                    continue
                if mkt_type == "spread":
                    signed_m = re.search(r"([+-]\s*\d+(?:\.\d+)?)", out_lbl)
                    if signed_m:
                        eff_line = float(signed_m.group(1).replace(" ", ""))
                    elif eff_line is not None:
                        eff_line = float(eff_line) if i == 0 else -float(eff_line)
                    else:
                        continue
            else:
                if eff_line is None:
                    continue
                side_lbl = "OVER" if "over" in out_lbl.lower() else ("UNDER" if "under" in out_lbl.lower() else out_lbl.upper())
                if side_lbl not in ("OVER", "UNDER"):
                    continue

            yes_bid = bid_0 if i == 0 else (round(1.0 - ask_0, 4) if ask_0 is not None else None)
            yes_ask = ask_0 if i == 0 else (round(1.0 - bid_0, 4) if bid_0 is not None else None)
            seen_slug_side.add((slug, c_side))
            out.append({
                "venue": venue,
                "series_ticker": "CBB",
                "market_type": mkt_type,
                "ticker": f"{slug}::{c_side}",
                "raw_slug": slug,
                "clob_token_id": str(clob_tokens[i]) if i < len(clob_tokens) else "",
                "contract_side": c_side,
                "is_long_side": (i == 0),
                "outcome_idx": i,
                "event_ticker": str(ev.get("slug") or ev.get("id") or ""),
                "event_date": ev_date,
                "title": question,
                "team1_id": t1,
                "team2_id": t2,
                "target_team_id": target_tid,
                "side_label": side_lbl,
                "line": eff_line,
                "yes_bid": yes_bid,
                "yes_ask": yes_ask,
                "yes_mid": px,
                "last_price": px,
                "settled_yes": (True if px >= 0.99 else (False if px <= 0.01 else None)) if (is_closed and px is not None) else None,
                "volume": vol,
                "open_interest": 0.0,
            })

    return out


def _enrich_polymarket_us_bbo(
    session: requests.Session,
    contracts: list[dict[str, Any]],
    max_bbo: int = 500,
) -> None:
    """Populate live bestBid/bestAsk for Polymarket US markets via /v1/markets/{slug}/bbo."""
    by_slug: dict[str, list[dict[str, Any]]] = {}
    for c in contracts:
        slug = c.get("raw_slug")
        if slug and c.get("yes_ask") is None:
            by_slug.setdefault(str(slug), []).append(c)

    slugs = list(by_slug.keys())[:max_bbo]
    if not slugs:
        return

    def _pull_bbo(slug: str) -> tuple[str, float | None, float | None, float | None]:
        payload = fetch_json(session, f"{POLY_US_BASE_URL}/v1/markets/{slug}/bbo")
        md = (payload or {}).get("marketData") or {}
        bid = _parse_price_prob((md.get("bestBid") or {}).get("value"))
        ask = _parse_price_prob((md.get("bestAsk") or {}).get("value"))
        cur = _parse_price_prob((md.get("currentPx") or {}).get("value"))
        return slug, bid, ask, cur

    with ThreadPoolExecutor(max_workers=min(8, config.MAX_WORKERS)) as pool:
        futures = [pool.submit(_pull_bbo, s) for s in slugs]
        for fut in as_completed(futures):
            try:
                slug, bid, ask, cur = fut.result()
            except Exception:
                continue
            for c in by_slug.get(slug, []):
                is_long = bool(c.get("is_long_side", int(c.get("outcome_idx", 0)) == 0))
                if is_long:
                    c["yes_bid"] = bid
                    c["yes_ask"] = ask
                    if bid is not None and ask is not None and ask > 0:
                        c["yes_mid"] = round(0.5 * (bid + ask), 4)
                    elif cur is not None:
                        c["yes_mid"] = cur
                else:
                    c["yes_bid"] = round(1.0 - ask, 4) if ask is not None else None
                    c["yes_ask"] = round(1.0 - bid, 4) if bid is not None else None
                    if c["yes_bid"] is not None and c["yes_ask"] is not None and c["yes_ask"] > 0:
                        c["yes_mid"] = round(0.5 * (c["yes_bid"] + c["yes_ask"]), 4)
                    elif cur is not None:
                        c["yes_mid"] = round(1.0 - cur, 4)


# ==============================================================================
# 5. LIVE REAL-MONEY EXCHANGE SCANNER & ANCHORED LADDER EV SCORING
# ==============================================================================
def _recover_game_sigmas(
    row: dict[str, Any],
    meta_sp_sigma: float,
    meta_tot_sigma: float,
) -> tuple[float, float]:
    """Use exact exported heteroscedastic sigmas from pred_df, falling back cleanly."""
    raw_sp_s = safe_float(row.get("eff_spread_std"))
    raw_tot_s = safe_float(row.get("eff_total_std"))
    if (
        raw_sp_s is not None and 9.0 <= raw_sp_s <= 15.5
        and raw_tot_s is not None and 11.5 <= raw_tot_s <= 19.5
    ):
        return float(raw_sp_s), float(raw_tot_s)

    p_m = float(row.get("proj_home_margin") or 0.0)
    h_wp = float(row.get("home_win_prob") or 50.0) / 100.0
    min_sp = float(row.get("min_spread_edge") or config.SPREAD_EDGE_THRESHOLD)
    min_tot = float(row.get("min_total_edge") or config.TOTAL_EDGE_THRESHOLD)

    sp_std = meta_sp_sigma
    if abs(p_m) >= 1.5 and 0.03 <= h_wp <= 0.97:
        z = float(norm.ppf(h_wp))
        if abs(z) > 0.05:
            sp_std = float(np.clip(p_m / z, 9.0, 15.5))
    elif min_sp > config.SPREAD_EDGE_THRESHOLD:
        sp_std = float(np.clip(min_sp / config.SPREAD_EDGE_SIGMA_MULT, 9.0, 15.5))

    tot_std = meta_tot_sigma
    if min_tot > config.TOTAL_EDGE_THRESHOLD:
        tot_std = float(np.clip(min_tot / config.TOTAL_EDGE_SIGMA_MULT, 11.5, 19.5))

    return sp_std, tot_std


def fetch_and_score_live_exchanges(
    pred_df: pd.DataFrame,
    di_teams: dict[str, dict[str, str]] | None = None,
    min_maker_edge_pct: float = 3.5,
    max_bid_ask_spread: float = 0.12,
    min_arb_maker_edge_pct: float = 4.5,
    max_arb_bid_ask_spread: float = 0.08,
) -> pd.DataFrame:
    """
    Fetch open Kalshi & Polymarket US contracts for today's eligible unstarted D-I games,
    enforce Dead-Zone Disagreement Gate + direct open-to-current adverse-steam guard +
    hardened pure-arb stale-feed buffers, and emit ranked Maker Limit & Taker targets.
    """
    if pred_df is None or pred_df.empty:
        return pd.DataFrame()

    pre_df = pred_df[
        (pred_df["game_state"].astype(str).str.lower() == "pre")
        & (pred_df["home_games_played"].fillna(0).astype(int) >= config.MIN_TRAINING_GAMES_PLAYED)
        & (pred_df["away_games_played"].fillna(0).astype(int) >= config.MIN_TRAINING_GAMES_PLAYED)
    ].copy()
    if pre_df.empty:
        return pd.DataFrame()

    meta_sp_sigma = float(config.DEFAULT_SPREAD_SIGMA)
    meta_tot_sigma = float(config.DEFAULT_TOTAL_SIGMA)
    if config.MODEL_META_FILE.exists():
        try:
            meta = joblib.load(config.MODEL_META_FILE)
            meta_sp_sigma = float(meta.get("spread_sigma", meta_sp_sigma))
            meta_tot_sigma = float(meta.get("total_sigma", meta_tot_sigma))
        except Exception:
            pass

    slate_lookup: dict[tuple[str, str, str], dict[str, Any]] = {}
    pair_lookup: dict[tuple[str, str], list[dict[str, Any]]] = {}
    target_pairs: set[tuple[str, str]] = set()
    for r in pre_df.to_dict(orient="records"):
        b_sp_chk = safe_float(r.get("book_spread"))
        if b_sp_chk is not None and abs(b_sp_chk) > config.MAX_ACTIVE_BOOK_SPREAD:
            continue
        h_id = str(r["home_team_id"])
        a_id = str(r["away_team_id"])
        gd = str(r["game_date"])[:10]
        p_key = (min(h_id, a_id), max(h_id, a_id))
        target_pairs.add(p_key)
        slate_lookup[(gd, *p_key)] = r
        pair_lookup.setdefault(p_key, []).append(r)

    if not target_pairs:
        logger.info("No eligible non-buy-game pre-tip matchups left for exchange scan.")
        return pd.DataFrame()

    kalshi_open = fetch_kalshi_cbb_markets(status="open", max_pages_per_series=4, di_teams=di_teams)
    poly_open = fetch_polymarket_cbb_markets(
        closed=False,
        di_teams=di_teams,
        fetch_us_bbo=True,
        target_team_pairs=target_pairs,
    )
    all_open = kalshi_open + poly_open
    if not all_open:
        logger.info("No open Kalshi or Polymarket CBB contracts returned.")
        return pd.DataFrame()

    trust_scale = max(1.0, float(getattr(config, "SPREAD_CONCAVE_SCALE", 7.5)))
    spread_prec_w = float(getattr(config, "SPREAD_PRECISION_WEIGHT", 0.48))
    ml_post_w = float(getattr(config, "ML_POSTERIOR_WEIGHT", 0.22))
    ot_pts = float(getattr(config, "OT_AVG_ADDED_PTS", 16.5))
    max_adv_sp = float(getattr(config, "MAX_ADVERSE_SPREAD_STEAM_PTS", 1.5))
    max_adv_tot = float(getattr(config, "MAX_ADVERSE_TOTAL_STEAM_PTS", 2.0))

    scored_rows: list[dict[str, Any]] = []
    for c in all_open:
        t1, t2 = str(c["team1_id"]), str(c["team2_id"])
        p_key = (min(t1, t2), max(t1, t2))
        gd = str(c.get("event_date") or "")[:10]

        game = slate_lookup.get((gd, *p_key))
        if game is None and not gd:
            cands = pair_lookup.get(p_key, [])
            if len(cands) == 1:
                game = cands[0]
        if game is None:
            continue

        bid = safe_float(c.get("yes_bid"))
        ask = safe_float(c.get("yes_ask"))
        if bid is None or ask is None or bid < 0.03 or ask > 0.97 or bid >= ask:
            continue
        spread_width = round(ask - bid, 4)
        if spread_width > max_bid_ask_spread:
            continue

        h_id = str(game["home_team_id"])
        a_id = str(game["away_team_id"])
        h_name = str(game["home_team_name"])
        a_name = str(game["away_team_name"])
        sp_std, tot_std = _recover_game_sigmas(game, meta_sp_sigma, meta_tot_sigma)

        min_sp_edge = max(config.SPREAD_EDGE_THRESHOLD, config.SPREAD_EDGE_SIGMA_MULT * sp_std)
        min_tot_edge = max(config.TOTAL_EDGE_THRESHOLD, config.TOTAL_EDGE_SIGMA_MULT * tot_std)
        filter_note = str(game.get("filter_note") or "")

        p_margin = float(game["proj_home_margin"])
        p_total = float(game["proj_total_pts"])
        p_ot = float(compute_ot_prob(p_margin))
        mu_reg = p_total - (p_ot * ot_pts)

        b_sp = safe_float(game.get("book_spread"))
        b_tot = safe_float(game.get("book_total"))
        o_sp = safe_float(game.get("open_spread"))
        o_tot = safe_float(game.get("open_total"))
        h_sj = game.get("home_spread_juice")
        a_sj = game.get("away_spread_juice")
        h_ml = game.get("home_ml")
        a_ml = game.get("away_ml")

        if b_sp is not None and abs(b_sp) > config.MAX_ACTIVE_BOOK_SPREAD:
            continue

        mkt_type = str(c["market_type"])
        model_prob: float | None = None
        target_label = ""
        side_dedup_key = ""
        book_ref_str = ""
        is_pure_arb = False

        if mkt_type == "moneyline":
            is_home_t = str(c["target_team_id"]) == h_id
            if "Adverse Steam" in filter_note:
                continue
            if o_sp is not None and b_sp is not None:
                adv_sp = (b_sp - o_sp) if is_home_t else (o_sp - b_sp)
                if adv_sp >= max_adv_sp:
                    continue

            imp_h = american_to_implied_prob(h_ml)
            imp_a = american_to_implied_prob(a_ml)
            if imp_h is None or imp_a is None:
                continue
            nv_h, _ = power_devig_probs(imp_h, imp_a)
            if b_sp is not None:
                fair_m = _fair_market_margin_from_spread(
                    b_sp,
                    int(h_sj) if h_sj is not None and not pd.isna(h_sj) else None,
                    int(a_sj) if a_sj is not None and not pd.isna(a_sj) else None,
                    sp_std,
                )
            else:
                fair_m = sp_std * float(norm.ppf(np.clip(nv_h, 0.02, 0.98)))
            disagree = p_margin - fair_m
            if abs(disagree) > config.SPREAD_MAX_SANE_EDGE:
                continue
            if abs(disagree) >= min_sp_edge:
                z_post_h = float(norm.ppf(np.clip(nv_h, 0.01, 0.99))) + ml_post_w * (disagree / sp_std)
                post_h = float(np.clip(norm.cdf(z_post_h), 0.01, 0.99))
            else:
                post_h = nv_h
                is_pure_arb = True

            model_prob = post_h if is_home_t else (1.0 - post_h)
            t_name = h_name if is_home_t else a_name
            target_label = f"{t_name} ML"
            side_dedup_key = f"ML_{c['target_team_id']}"
            nv_pct = nv_h * 100.0 if is_home_t else (1.0 - nv_h) * 100.0
            book_ref_str = f"NV {nv_pct:.1f}% ({'Arb' if is_pure_arb else f'+{abs(disagree):.1f}p'})"

        elif mkt_type == "spread":
            is_home_t = str(c["target_team_id"]) == h_id
            if "Adverse Steam" in filter_note:
                continue
            if o_sp is not None and b_sp is not None:
                adv_sp = (b_sp - o_sp) if is_home_t else (o_sp - b_sp)
                if adv_sp >= max_adv_sp:
                    continue

            if b_sp is not None:
                fair_m = _fair_market_margin_from_spread(
                    b_sp,
                    int(h_sj) if h_sj is not None and not pd.isna(h_sj) else None,
                    int(a_sj) if a_sj is not None and not pd.isna(a_sj) else None,
                    sp_std,
                )
            else:
                imp_h = american_to_implied_prob(h_ml)
                imp_a = american_to_implied_prob(a_ml)
                if imp_h is None or imp_a is None:
                    continue
                nv_h, _ = power_devig_probs(imp_h, imp_a)
                fair_m = sp_std * float(norm.ppf(np.clip(nv_h, 0.02, 0.98)))
            disagree = p_margin - fair_m
            if abs(disagree) > config.SPREAD_MAX_SANE_EDGE:
                continue
            if abs(disagree) >= min_sp_edge:
                eff_disagree = trust_scale * float(np.tanh(disagree / trust_scale))
                mu_post_home = fair_m + spread_prec_w * eff_disagree
            else:
                mu_post_home = fair_m
                is_pure_arb = True

            line_v = float(c["line"])
            mu_post_team = mu_post_home if is_home_t else -mu_post_home
            model_prob = float(np.clip(norm.cdf((mu_post_team + line_v) / sp_std), 0.01, 0.99))
            t_name = h_name if is_home_t else a_name
            target_label = f"{t_name} {line_v:+.1f}"
            side_dedup_key = f"SP_{c['target_team_id']}"
            bk_disp = f"Book {(-b_sp if not is_home_t else b_sp):+.1f}" if b_sp is not None else "Book ML"
            book_ref_str = f"{bk_disp} ({'Arb' if is_pure_arb else f'+{abs(disagree):.1f}p'})"

        elif mkt_type == "total":
            s_lbl = str(c["side_label"]).upper()
            if "Tot Steam" in filter_note:
                continue
            if o_tot is not None and b_tot is not None:
                adv_tot = (o_tot - b_tot) if s_lbl == "OVER" else (b_tot - o_tot)
                if adv_tot >= max_adv_tot:
                    continue

            if b_tot is None or abs(p_total - b_tot) > config.TOTAL_MAX_SANE_EDGE:
                continue
            tot_diff = p_total - b_tot
            book_reg_equiv = b_tot - (p_ot * ot_pts)
            if abs(tot_diff) >= min_tot_edge:
                mu_reg_post = book_reg_equiv + _TOTAL_COVER_PRECISION_WEIGHT * (mu_reg - book_reg_equiv)
            else:
                mu_reg_post = book_reg_equiv
                is_pure_arb = True
            line_v = float(c["line"])
            p_over = float(mixture_over_prob(line_v, mu_reg_post, tot_std, p_ot))
            model_prob = p_over if s_lbl == "OVER" else (1.0 - p_over)
            target_label = f"{s_lbl} {line_v:.1f}"
            side_dedup_key = f"TOT_{s_lbl}"
            book_ref_str = f"Book {b_tot:.1f} ({'Arb' if is_pure_arb else f'+{abs(tot_diff):.1f}p'})"
        else:
            continue

        # Stricter real-money buffers for pure book-vs-exchange arbitrage vs model-backed plays
        lo_p, hi_p = (0.20, 0.80) if is_pure_arb else (0.15, 0.85)
        if model_prob is None or not (lo_p <= model_prob <= hi_p):
            continue

        if is_pure_arb and spread_width > max_arb_bid_ask_spread:
            continue

        mid_px = 0.5 * (bid + ask)
        if is_pure_arb and (model_prob - mid_px) > 0.12:
            continue

        venue = str(c["venue"])
        maker_bid = round(min(bid + 0.01, ask - 0.01), 2) if spread_width >= 0.02 else round(bid, 2)
        maker_fee = exchange_fee_for_venue(venue, maker_bid, "maker")
        ev_maker = evaluate_binary_contract_ev(model_prob, maker_bid, maker_fee)

        req_edge = min_arb_maker_edge_pct if is_pure_arb else min_maker_edge_pct
        if ev_maker["edge_pct"] < req_edge:
            continue

        taker_fee = exchange_fee_for_venue(venue, ask, "taker")
        ev_taker = evaluate_binary_contract_ev(model_prob, ask, taker_fee)
        max_bid = solve_max_maker_bid(model_prob, venue, min_edge=0.03)
        kelly_u = compute_binary_kelly_units(model_prob, ev_maker["cost"])

        exec_mode = "TAKER / LIMIT" if ev_taker["edge_pct"] >= 3.0 else "MAKER LIMIT"
        overlaps_book = (
            (mkt_type == "spread" and str(game.get("spread_pick_side")) in ("HOME", "AWAY") and (
                (str(c["target_team_id"]) == h_id and game.get("spread_pick_side") == "HOME")
                or (str(c["target_team_id"]) == a_id and game.get("spread_pick_side") == "AWAY")
            ))
            or (mkt_type == "total" and str(game.get("total_pick_side")) == str(c["side_label"]).upper())
            or (mkt_type == "moneyline" and str(game.get("ml_pick_side")) in ("HOME", "AWAY") and (
                (str(c["target_team_id"]) == h_id and game.get("ml_pick_side") == "HOME")
                or (str(c["target_team_id"]) == a_id and game.get("ml_pick_side") == "AWAY")
            ))
        )

        scored_rows.append({
            "game_id": str(game["game_id"]),
            "tipoff_utc": str(game.get("tipoff_utc") or ""),
            "tipoff_ct": str(game.get("tipoff_ct") or "TBD"),
            "matchup": f"{a_name} {'vs' if game.get('is_neutral') else '@'} {h_name}",
            "venue": venue,
            "market_type": mkt_type,
            "ticker": str(c["ticker"]),
            "contract_side": str(c.get("contract_side") or "YES"),
            "target_label": target_label,
            "side_dedup_key": side_dedup_key,
            "book_ref": book_ref_str,
            "model_fair_pct": round(model_prob * 100.0, 1),
            "bid_cents": int(round(bid * 100)),
            "ask_cents": int(round(ask * 100)),
            "maker_bid_cents": int(round(maker_bid * 100)),
            "max_bid_cents": int(round(max_bid * 100)) if max_bid is not None else int(round(maker_bid * 100)),
            "maker_edge_pct": ev_maker["edge_pct"],
            "maker_roi_pct": ev_maker["roi_pct"],
            "taker_edge_pct": ev_taker["edge_pct"],
            "exec_mode": exec_mode,
            "kelly_units": kelly_u,
            "overlaps_book": overlaps_book,
            "volume": float(c.get("volume") or 0.0),
        })

    if not scored_rows:
        return pd.DataFrame()

    df = pd.DataFrame(scored_rows)
    df = (
        df.sort_values(["maker_edge_pct", "taker_edge_pct", "volume"], ascending=[False, False, False])
        .drop_duplicates(subset=["game_id", "venue", "side_dedup_key"], keep="first")
        .sort_values(["maker_edge_pct", "tipoff_utc"], ascending=[False, True])
        .reset_index(drop=True)
    )
    logger.info("Found %d +EV Kalshi/Polymarket contracts (model >=%.1f%% / arb >=%.1f%%).", len(df), min_maker_edge_pct, min_arb_maker_edge_pct)
    return df
