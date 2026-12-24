"""Public prediction-market client for Kalshi & Polymarket (US + Global) CBB contracts."""

from __future__ import annotations

import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Any

import numpy as np
import requests

import config
from data_fetcher import (
    build_espn_session,
    fetch_json,
    safe_float,
    utc_iso_to_eastern_date,
)

logger = logging.getLogger(__name__)

KALSHI_BASE_URLS = (
    "https://external-api.kalshi.com/trade-api/v2",
    "https://api.elections.kalshi.com/trade-api/v2",
)
KALSHI_CBB_SERIES = {
    "KXNCAAMBGAME": "moneyline",
    "KXNCAAMBSPREAD": "spread",
    "KXNCAAMBTOTAL": "total",
}

POLY_US_BASE_URL = "https://gateway.polymarket.us"
POLY_GAMMA_BASE_URL = "https://gamma-api.polymarket.com"
POLY_CLOB_BASE_URL = "https://clob.polymarket.com"

_KALSHI_TICKER_DATE_RE = re.compile(r"-(\d{2})([A-Z]{3})(\d{2})")
_MONTH_MAP = {
    "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
    "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12,
}


# ==============================================================================
# 1. EXACT EXCHANGE FEE SCHEDULES & BINARY EV MATH
# ==============================================================================
def kalshi_taker_fee(price: float) -> float:
    """Kalshi standard taker fee per $1 binary contract: 0.07 * p * (1 - p)."""
    p = float(np.clip(price, 0.0, 1.0))
    return 0.07 * p * (1.0 - p)


def kalshi_maker_fee(price: float, maker_fee_rate: float = 0.0) -> float:
    """Kalshi maker fee per $1 contract (0.0 on standard CBB series; 0.0175 on maker-fee series)."""
    if maker_fee_rate <= 0.0:
        return 0.0
    p = float(np.clip(price, 0.0, 1.0))
    return float(maker_fee_rate) * p * (1.0 - p)


def polymarket_us_taker_fee(price: float) -> float:
    """Polymarket US taker fee per $1 contract: 0.0695 * p * (1 - p)."""
    p = float(np.clip(price, 0.0, 1.0))
    return 0.0695 * p * (1.0 - p)


def polymarket_global_taker_fee(price: float) -> float:
    """Polymarket Global sports taker fee per $1 contract: 0.05 * p * (1 - p)."""
    p = float(np.clip(price, 0.0, 1.0))
    return 0.05 * p * (1.0 - p)


def exchange_fee_for_venue(venue: str, price: float, execution: str = "taker") -> float:
    """Return per-contract fee in [0, 1] dollars for Kalshi / Polymarket US / Polymarket."""
    if execution.lower() == "maker":
        return 0.0
    v = venue.lower()
    if "kalshi" in v:
        return kalshi_taker_fee(price)
    if "polymarket us" in v:
        return polymarket_us_taker_fee(price)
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


# ==============================================================================
# 2. NORMALIZATION & D-I TEAM RESOLUTION
# ==============================================================================
def _norm_school_text(val: Any) -> str:
    s = str(val or "").lower().strip()
    s = s.replace("&", " and ")
    s = re.sub(r"\bst\.?\b", "state", s)
    s = re.sub(r"\buniv\.?\b", "university", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def build_di_team_matcher(di_teams: dict[str, dict[str, str]] | None = None) -> list[tuple[str, str]]:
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

        candidates = [short_n, disp_n]
        if disp_n and " " in disp_n:
            parts = disp_n.split()
            if len(parts) >= 2:
                candidates.append(" ".join(parts[:-1]))
        if short_n:
            candidates.append(re.sub(r"\bSt\b", "State", short_n))
        if abbr_n and len(abbr_n) >= 3 and abbr_counts.get(abbr_n.lower(), 0) == 1:
            candidates.append(abbr_n)

        for cand in candidates:
            norm_c = _norm_school_text(cand)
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
    """Extract (away_or_team1_id, home_or_team2_id) cleanly from a matchup title."""
    norm_t = _norm_school_text(title)
    hits: list[tuple[int, str]] = []
    used_spans: list[tuple[int, int]] = []
    used_ids: set[str] = set()

    padded = f" {norm_t} "
    for phrase, tid in matcher:
        if tid in used_ids:
            continue
        needle = f" {phrase} "
        idx = padded.find(needle)
        if idx < 0:
            continue
        span_end = idx + len(phrase)
        if any(not (span_end <= s0 or idx >= s1) for s0, s1 in used_spans):
            continue
        used_spans.append((idx, span_end))
        used_ids.add(tid)
        hits.append((idx, tid))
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


def _parse_price_prob(val: Any) -> float | None:
    f = safe_float(val)
    if f is None:
        return None
    if f > 1.0 and f <= 100.0:
        f = f / 100.0
    if 0.0 <= f <= 1.0:
        return float(f)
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
# 3. KALSHI CLIENT (OPEN + SETTLED CBB CONTRACTS & PRE-TIP CANDLESTICKS)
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
    """Fetch open or settled Kalshi Men's CBB Moneyline, Spread, and Total markets."""
    matcher = build_di_team_matcher(di_teams)
    if not matcher:
        return []

    session = build_espn_session()
    contracts: list[dict[str, Any]] = []
    try:
        for series_ticker, mkt_type in KALSHI_CBB_SERIES.items():
            cursor = ""
            for _ in range(max_pages_per_series):
                params: dict[str, Any] = {
                    "series_ticker": series_ticker,
                    "status": status,
                    "limit": 1000,
                }
                if cursor:
                    params["cursor"] = cursor
                payload = _kalshi_get(session, "/markets", params=params)
                if not payload:
                    break
                raw_mkts = payload.get("markets") or []
                for m in raw_mkts:
                    parsed = _parse_kalshi_market_entry(m, series_ticker, mkt_type, matcher)
                    if parsed is not None:
                        contracts.append(parsed)
                cursor = str(payload.get("cursor") or "")
                if not cursor or len(raw_mkts) < 1000:
                    break
    finally:
        session.close()

    logger.info("Fetched %d Kalshi %s CBB contracts.", len(contracts), status)
    return contracts


def _parse_kalshi_market_entry(
    m: dict[str, Any],
    series_ticker: str,
    mkt_type: str,
    matcher: list[tuple[str, str]],
) -> dict[str, Any] | None:
    ticker = str(m.get("ticker") or "").strip()
    event_ticker = str(m.get("event_ticker") or "").strip()
    title = str(m.get("title") or "").strip()
    yes_sub = str(m.get("yes_sub_title") or m.get("subtitle") or "").strip()
    if not ticker or not title:
        return None

    t1, t2 = match_two_teams_in_title(title, matcher)
    if not t1 or not t2:
        return None

    ev_date = _parse_kalshi_event_date(
        event_ticker,
        fallback_iso=str(m.get("expected_expiration_time") or m.get("close_time") or ""),
    )

    yes_bid = _parse_price_prob(m.get("yes_bid_dollars") or m.get("yes_bid"))
    yes_ask = _parse_price_prob(m.get("yes_ask_dollars") or m.get("yes_ask"))
    last_px = _parse_price_prob(
        m.get("last_price_dollars") or m.get("previous_price_dollars") or m.get("last_price")
    )
    yes_mid = (
        round(0.5 * (yes_bid + yes_ask), 4)
        if yes_bid is not None and yes_ask is not None and yes_ask > 0
        else last_px
    )

    res_raw = str(m.get("result") or "").lower().strip()
    settled_yes = True if res_raw == "yes" else (False if res_raw == "no" else None)

    strike = safe_float(m.get("floor_strike"))
    target_tid: str | None = None
    side_label = yes_sub or title
    line_val: float | None = None

    if mkt_type == "moneyline":
        target_tid = match_team_id_in_text(yes_sub, matcher)
        if target_tid is None:
            # Fallback: suffix on ticker (e.g. ...-PEAY)
            suffix = ticker.split("-")[-1].lower()
            target_tid = match_team_id_in_text(suffix, matcher)
        if target_tid not in (t1, t2):
            return None
        side_label = yes_sub or target_tid
    elif mkt_type == "spread":
        target_tid = match_team_id_in_text(yes_sub, matcher)
        if target_tid not in (t1, t2):
            return None
        if strike is None:
            num_m = re.search(r"over\s+([0-9]+(?:\.[0-9]+)?)", yes_sub, re.IGNORECASE)
            strike = safe_float(num_m.group(1)) if num_m else None
        if strike is None:
            return None
        # "Team wins by over X.5 points" -> Team -X.5 spread
        line_val = -abs(float(strike))
        side_label = f"{yes_sub}"
    elif mkt_type == "total":
        if strike is None:
            num_m = re.search(r"([0-9]+(?:\.[0-9]+)?)", yes_sub)
            strike = safe_float(num_m.group(1)) if num_m else None
        if strike is None:
            return None
        line_val = float(strike)
        low_sub = yes_sub.lower()
        side_label = "UNDER" if "under" in low_sub else "OVER"

    return {
        "venue": "Kalshi",
        "series_ticker": series_ticker,
        "market_type": mkt_type,
        "ticker": ticker,
        "event_ticker": event_ticker,
        "event_date": ev_date,
        "title": title,
        "team1_id": t1,
        "team2_id": t2,
        "target_team_id": target_tid,
        "side_label": side_label,
        "line": line_val,
        "yes_bid": yes_bid,
        "yes_ask": yes_ask,
        "yes_mid": yes_mid,
        "last_price": last_px,
        "settled_yes": settled_yes,
        "volume": float(safe_float(m.get("volume_fp") or m.get("volume"), 0.0) or 0.0),
    }


def enrich_kalshi_pretip_prices(
    contracts: list[dict[str, Any]],
    tipoff_utc_by_pair: dict[tuple[str, str, str], str],
    max_requests: int = 250,
) -> list[dict[str, Any]]:
    """
    Fetch strictly pre-tip Kalshi 60m candlesticks for settled contracts so backtests
    never leak live/in-game settlement prices.
    """
    targets: list[tuple[dict[str, Any], int]] = []
    for c in contracts:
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

    def _pull_candle(item: tuple[dict[str, Any], int]) -> tuple[dict[str, Any], float | None, float | None, float | None]:
        c, tip_ts = item
        path = f"/series/{c['series_ticker']}/markets/{c['ticker']}/candlesticks"
        payload = _kalshi_get(
            session,
            path,
            params={
                "start_ts": tip_ts - 7200,
                "end_ts": tip_ts,
                "period_interval": 60,
            },
        )
        if not payload:
            return c, None, None, None
        candles = payload.get("candlesticks") or []
        valid = [cd for cd in candles if int(cd.get("end_period_ts") or 0) <= tip_ts]
        if not valid:
            return c, None, None, None
        last_c = valid[-1]
        bid = _parse_price_prob((last_c.get("yes_bid") or {}).get("close_dollars") or (last_c.get("yes_bid") or {}).get("close"))
        ask = _parse_price_prob((last_c.get("yes_ask") or {}).get("close_dollars") or (last_c.get("yes_ask") or {}).get("close"))
        px = _parse_price_prob((last_c.get("price") or {}).get("close_dollars") or (last_c.get("price") or {}).get("close"))
        return c, bid, ask, px

    updated = 0
    try:
        with ThreadPoolExecutor(max_workers=min(6, config.MAX_WORKERS)) as pool:
            futures = [pool.submit(_pull_candle, t) for t in targets]
            for fut in as_completed(futures):
                try:
                    c, bid, ask, px = fut.result()
                except Exception:
                    continue
                if bid is not None or ask is not None or px is not None:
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

    logger.info("Enriched %d/%d settled Kalshi contracts with pre-tip candlesticks.", updated, len(targets))
    return contracts


# ==============================================================================
# 4. POLYMARKET CLIENT (POLYMARKET US GATEWAY + GLOBAL GAMMA FALLBACK)
# ==============================================================================
def fetch_polymarket_cbb_markets(
    closed: bool = False,
    di_teams: dict[str, dict[str, str]] | None = None,
    fetch_us_bbo: bool = True,
) -> list[dict[str, Any]]:
    """
    Fetch open or closed College Basketball contracts from Polymarket US
    (gateway.polymarket.us) with Polymarket Gamma API fallback.
    """
    matcher = build_di_team_matcher(di_teams)
    if not matcher:
        return []

    session = build_espn_session()
    contracts: list[dict[str, Any]] = []
    try:
        # 1. Try Polymarket US Gateway (CFTC-regulated US endpoint)
        us_params = {
            "limit": 500,
            "active": "false" if closed else "true",
            "closed": "true" if closed else "false",
        }
        us_payload = fetch_json(
            session,
            f"{POLY_US_BASE_URL}/v2/leagues/cbb/events",
            params=us_params,
        )
        us_events = (us_payload or {}).get("events") or []
        for ev in us_events:
            contracts.extend(_parse_polymarket_event(ev, matcher, venue="Polymarket US"))

        if contracts and fetch_us_bbo and not closed:
            _enrich_polymarket_us_bbo(session, contracts, max_bbo=120)

        # 2. Fallback to Polymarket Gamma Global if US gateway returned empty
        if not contracts:
            sports_list = fetch_json(session, f"{POLY_GAMMA_BASE_URL}/sports")
            cbb_series = None
            if isinstance(sports_list, list):
                for sp in sports_list:
                    code = str(sp.get("sport") or "").lower()
                    if code in ("cbb", "ncaab", "ncaam", "college-basketball"):
                        cbb_series = sp.get("series")
                        break
            gamma_params: dict[str, Any] = {
                "limit": 100,
                "closed": "true" if closed else "false",
            }
            if cbb_series:
                gamma_params["series_id"] = cbb_series
            else:
                gamma_params["tag_slug"] = "ncaab"
            gamma_events = fetch_json(session, f"{POLY_GAMMA_BASE_URL}/events", params=gamma_params)
            if isinstance(gamma_events, list):
                for ev in gamma_events:
                    contracts.extend(_parse_polymarket_event(ev, matcher, venue="Polymarket"))
    finally:
        session.close()

    logger.info("Fetched %d Polymarket CBB contracts (closed=%s).", len(contracts), closed)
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
    for m in ev.get("markets") or []:
        if not isinstance(m, dict):
            continue
        smt = str(m.get("sportsMarketType") or "").lower().strip()
        question = str(m.get("question") or title).strip()
        slug = str(m.get("slug") or m.get("id") or "").strip()
        if not slug:
            continue

        if "moneyline" in smt or "winner" in question.lower():
            mkt_type = "moneyline"
        elif "spread" in smt or "spread" in question.lower():
            mkt_type = "spread"
        elif "total" in smt or "o/u" in question.lower() or "over/under" in question.lower():
            mkt_type = "total"
        else:
            continue

        outcomes = _parse_json_list(m.get("outcomes"))
        prices = [_parse_price_prob(x) for x in _parse_json_list(m.get("outcomePrices"))]
        market_sides = m.get("marketSides") or []

        if (not outcomes or not prices) and isinstance(market_sides, list) and len(market_sides) >= 2:
            outcomes = [str(ms.get("description") or "") for ms in market_sides]
            prices = [_parse_price_prob(ms.get("price")) for ms in market_sides]

        if len(outcomes) < 2 or len(prices) < 2:
            continue

        line_val = safe_float(m.get("line"))
        bid_0 = _parse_price_prob(m.get("bestBid"))
        ask_0 = _parse_price_prob(m.get("bestAsk"))
        is_closed = bool(m.get("closed", ev.get("closed", False)))

        # Emit one binary contract record per outcome side (YES on side i)
        for i in (0, 1):
            out_lbl = str(outcomes[i]).strip()
            px = prices[i]
            if px is None:
                continue

            target_tid: str | None = None
            side_lbl = out_lbl
            eff_line = line_val

            if mkt_type in ("moneyline", "spread"):
                target_tid = match_team_id_in_text(out_lbl, matcher)
                if target_tid not in (t1, t2):
                    continue
                if mkt_type == "spread":
                    if eff_line is None:
                        continue
                    eff_line = float(eff_line) if i == 0 else -float(eff_line)
            else:
                if eff_line is None:
                    continue
                side_lbl = "OVER" if "over" in out_lbl.lower() else ("UNDER" if "under" in out_lbl.lower() else out_lbl.upper())
                if side_lbl not in ("OVER", "UNDER"):
                    continue

            yes_bid = bid_0 if i == 0 else (round(1.0 - ask_0, 4) if ask_0 is not None else None)
            yes_ask = ask_0 if i == 0 else (round(1.0 - bid_0, 4) if bid_0 is not None else None)
            settled_yes = None
            if is_closed and px is not None:
                if px >= 0.99:
                    settled_yes = True
                elif px <= 0.01:
                    settled_yes = False

            out.append(
                {
                    "venue": venue,
                    "series_ticker": "CBB",
                    "market_type": mkt_type,
                    "ticker": f"{slug}::{i}",
                    "raw_slug": slug,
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
                    "settled_yes": settled_yes,
                    "volume": float(safe_float(m.get("volumeNum") or m.get("volume"), 0.0) or 0.0),
                }
            )
    return out


def _enrich_polymarket_us_bbo(
    session: requests.Session,
    contracts: list[dict[str, Any]],
    max_bbo: int = 120,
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

    with ThreadPoolExecutor(max_workers=min(6, config.MAX_WORKERS)) as pool:
        futures = [pool.submit(_pull_bbo, s) for s in slugs]
        for fut in as_completed(futures):
            try:
                slug, bid, ask, cur = fut.result()
            except Exception:
                continue
            for c in by_slug.get(slug, []):
                i = int(c.get("outcome_idx", 0))
                if i == 0:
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
