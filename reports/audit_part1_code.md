# NCAA D-I CBB Quant Pipeline — Audit Part 1 (Complete Source Code)
Generated: Dec 6, 2026 11:30 AM CST

## Audit Prompt
```text
Act as an institutional Quantitative Sports Betting Researcher and Senior Python Engineer.
Audit this complete NCAA Division I Men's Basketball pipeline brutally and honestly.

Two files are provided:
- audit_part1_code.md: 100% of all Python source modules (zero truncation).
- audit_part2_data.md: 5-fold date-strict walk-forward CV metrics, live metadata, and graded historical_projections.csv.

Check every single item below against the actual code and data:
1. Data & Leakage Audit: Verify .shift(1), point-in-time iterative SOS (strictly date < game_date), trailing league baselines, Four Factors, and 5-fold date-strict rolling-origin CV.
2. Basketball & Spread/Totals Math: Verify 40-min/2-half/OT possession formulas, HCA-neutralized SOS, damped additive pace adjustment, direct symmetric margin + total reconstruction, and absence of artificial tail compression.
3. Odds, EV & Grading Audit: Verify coherent single-book extraction (no .american line fallback), abs(val)>=100 guard, sticky pre-game lines, conditional maturity-scaled uncertainty, de-vigged blended ML EV, de-correlated spread/ML rules, and grading/push/unit math.
4. Concrete Remaining Risks: Identify any remaining structural flaws or feature gaps and propose mathematical improvements (no bandaids).
```

## Complete Python Source Code

### File: `config.py`
```python
"""Central configuration for the NCAA D-I Men's Basketball Quant Pipeline."""

from pathlib import Path

# ==============================================================================
# 1. VERSION, P&L LEDGER & REPOSITORY PATHS
# ==============================================================================
MODEL_VERSION = "3.3-hardened"
LIVE_PNL_START_DATE = "2026-12-06"

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

HISTORICAL_GAMES_FILE = DATA_DIR / "historical_games.parquet"
DI_TEAMS_FILE = DATA_DIR / "di_teams.json"
PROJECTIONS_LOG_FILE = DATA_DIR / "historical_projections.csv"
PICK_HISTORY_SNAPSHOTS_FILE = DATA_DIR / "pick_history_snapshots.csv"

MODEL_MARGIN_FILE = MODELS_DIR / "model_margin.pkl"
MODEL_HOME_FILE = MODELS_DIR / "model_home.pkl"
MODEL_AWAY_FILE = MODELS_DIR / "model_away.pkl"
MODEL_TOTAL_FILE = MODELS_DIR / "model_total.pkl"
MODEL_META_FILE = MODELS_DIR / "model_meta.pkl"

SIGNALS_REPORT_FILE = REPORTS_DIR / "cbb_signals.md"
README_FILE = BASE_DIR / "README.md"


def ensure_directories() -> None:
    """Create required output directories if they do not exist."""
    for directory in (DATA_DIR, MODELS_DIR, REPORTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# 2. TIMEZONES
# ==============================================================================
EASTERN_TZ = "America/New_York"
CENTRAL_TZ = "America/Chicago"


# ==============================================================================
# 3. ESPN PUBLIC CBB API ENDPOINTS & PARAMETERS
# ==============================================================================
ESPN_BASE_URL = (
    "https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball"
)
ESPN_SCOREBOARD_URL = f"{ESPN_BASE_URL}/scoreboard"
ESPN_SUMMARY_URL = f"{ESPN_BASE_URL}/summary"
ESPN_TEAMS_URL = f"{ESPN_BASE_URL}/teams"
ESPN_INJURIES_URL = f"{ESPN_BASE_URL}/injuries"

# groups=50 is required to pull all ~362 NCAA Division I teams instead of Top 25
ESPN_DI_GROUP = 50
ESPN_SCOREBOARD_LIMIT = 400
ESPN_TEAMS_LIMIT = 500


# ==============================================================================
# 4. NETWORKING & CONCURRENCY
# ==============================================================================
REQUEST_TIMEOUT = 15
MAX_RETRIES = 4
BACKOFF_FACTOR = 0.6
MAX_WORKERS = 16
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


# ==============================================================================
# 5. REAL HISTORICAL & ACTIVE NCAA D-I SEASONS
# ==============================================================================
SEASONS = {
    2025: ("2024-11-04", "2025-04-08"),
    2026: ("2025-11-03", "2026-04-07"),
    2027: ("2026-11-02", "2027-04-06"),
}

INCREMENTAL_LOOKBACK_DAYS = 3
BACKFILL_CHECKPOINT_INTERVAL = 500


# ==============================================================================
# 6. NCAA MEN'S BASKETBALL SPECIFIC MATH & FILTERING
# ==============================================================================
REGULATION_HALF_COUNT = 2
REGULATION_GAME_MINUTES = 40.0
REGULATION_TEAM_MINUTES = 200.0
OT_PERIOD_TEAM_MINUTES = 25.0

POSSESSION_COEFFICIENT = 0.96
FTA_POSSESSION_WEIGHT = 0.475

MIN_VALID_TEAM_MINUTES = 200.0
MIN_VALID_FGA = 25


# ==============================================================================
# 7. FEATURE ENGINEERING, ITERATIVE SOS & ENSEMBLE WEIGHTS
# ==============================================================================
DEFAULT_LEAGUE_ORTG = 104.5
DEFAULT_LEAGUE_PACE = 68.5
PRIOR_GAMES_WEIGHT = 1.8
PRIOR_SEASON_CARRYOVER_DECAY = 0.25
SOS_ITERATIONS = 10
SOS_HCA_HALF_ORTG = 2.30
PACE_TEMPO_ADJ_COEF = 0.75
BLOWOUT_CAP_MARGIN = 32.0

ROLLING_WINDOW_10 = 10
ROLLING_WINDOW_5 = 5

SPREAD_SEASON_WEIGHT = 0.60
SPREAD_RECENT10_WEIGHT = 0.40

TOTAL_SEASON_WEIGHT = 0.45
TOTAL_RECENT10_WEIGHT = 0.35
TOTAL_RECENT5_WEIGHT = 0.20

# Identity shrinkage (no artificial tail compression)
SPREAD_SHRINKAGE_THRESHOLD = 999.0
SPREAD_SHRINKAGE_FACTOR = 1.0

MIN_TRAINING_GAMES_PLAYED = 3
RECENCY_HALF_LIFE_DAYS = 450.0


# ==============================================================================
# 8. ODDS BOUNDS, CONDITIONAL EV & RISK GUARDS
# ==============================================================================
MIN_AMERICAN_ODDS_ABS = 100
DEFAULT_JUICE = -110
MAX_VALID_SPREAD_ABS = 65.0
MIN_VALID_TOTAL = 90.0
MAX_VALID_TOTAL = 220.0

SPREAD_EDGE_SIGMA_MULT = 0.30
SPREAD_EDGE_THRESHOLD = 3.2
SPREAD_MAX_SANE_EDGE = 8.5
MAX_ACTIVE_BOOK_SPREAD = 18.0

SWEET_SPOT_EDGE_MIN = 3.2
SWEET_SPOT_EDGE_MAX = 6.5
SWEET_SPOT_MAX_BOOK_SPREAD = 14.0

TOTAL_EDGE_SIGMA_MULT = 0.30
TOTAL_EDGE_THRESHOLD = 4.0
TOTAL_MAX_SANE_EDGE = 12.0

ML_MODEL_BLEND_WEIGHT = 0.55
ML_MARKET_BLEND_WEIGHT = 0.45
ML_EDGE_THRESHOLD = 0.045
ML_MIN_WIN_PROB = 0.50
ML_MAX_CHALK_ODDS = -165

DEFAULT_SPREAD_SIGMA = 11.2
DEFAULT_TOTAL_SIGMA = 13.4

# Injuries: ESPN global + per-team /roster + Competitive-Game Rotation DNP Detector
INJURY_ACTIVE_LOOKBACK_DAYS = 14
INJURY_ALLOWED_STATUSES = ("Out", "Doubtful")
INJURY_MAX_GAME_IMPACT_PTS = 3.5
INJURY_TOTAL_MULT = 0.0  # Uncalibrated total injury adjustment disabled until validated
RECENT_DNP_LOOKBACK_DAYS = 7
RECENT_DNP_MIN_MPG = 20.0
RECENT_DNP_MIN_PPG = 8.0
RECENT_DNP_MAX_PREV_MARGIN = 15.0  # Avoid flagging coach rest in >15pt blowouts
```

### File: `data_fetcher.py`
```python
"""ESPN NCAA Division I Men's Basketball data ingestion, rosters & coherent odds."""

from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

import config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

RECENT_PLAYER_MINUTES_FILE = config.DATA_DIR / "recent_player_minutes.parquet"

_PREFERRED_BOOK_PROVIDERS = (
    "consensus",
    "espn bet",
    "espnbet",
    "draftkings",
    "fanduel",
    "caesars",
    "betmgm",
)
_SIMULATOR_PROVIDERS = ("numberfire", "teamrankings", "bpi")


# ==============================================================================
# 1. HTTP SESSION & TIMEZONE HELPERS
# ==============================================================================
def build_espn_session() -> requests.Session:
    """Create a pooled requests.Session with retries for cloud execution."""
    session = requests.Session()
    retry = Retry(
        total=config.MAX_RETRIES,
        connect=config.MAX_RETRIES,
        read=config.MAX_RETRIES,
        status=config.MAX_RETRIES,
        backoff_factor=config.BACKOFF_FACTOR,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
    )
    adapter = HTTPAdapter(
        max_retries=retry,
        pool_connections=max(16, config.MAX_WORKERS * 2),
        pool_maxsize=max(16, config.MAX_WORKERS * 2),
    )
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"User-Agent": config.USER_AGENT})
    return session


def fetch_json(
    session: requests.Session,
    url: str,
    params: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Perform a safe GET request returning parsed JSON or None."""
    try:
        resp = session.get(url, params=params, timeout=config.REQUEST_TIMEOUT)
        if resp.status_code != 200:
            return None
        return resp.json()
    except Exception as exc:
        logger.debug("Request failed (%s): %s", url, exc)
        return None


def get_eastern_today() -> date:
    """Return current calendar date in US Eastern time."""
    return datetime.now(ZoneInfo(config.EASTERN_TZ)).date()


def get_central_now_str() -> str:
    """Return formatted current timestamp in US Central time."""
    now_ct = datetime.now(ZoneInfo(config.CENTRAL_TZ))
    tz_abbr = now_ct.tzname() or "CT"
    return now_ct.strftime(f"%b %d, %Y %I:%M %p {tz_abbr}").replace(" 0", " ")


def utc_iso_to_eastern_date(utc_str: str) -> str:
    """Convert ESPN UTC ISO timestamp into YYYY-MM-DD in America/New_York."""
    if not utc_str:
        return get_eastern_today().isoformat()
    clean = utc_str.replace("Z", "+00:00")
    dt = datetime.fromisoformat(clean)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=ZoneInfo("UTC"))
    return dt.astimezone(ZoneInfo(config.EASTERN_TZ)).date().isoformat()


def utc_iso_to_central_display(utc_str: str) -> str:
    """Convert ESPN UTC ISO timestamp into readable Central tip-off time."""
    if not utc_str:
        return "TBD"
    try:
        clean = utc_str.replace("Z", "+00:00")
        dt = datetime.fromisoformat(clean)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=ZoneInfo("UTC"))
        dt_ct = dt.astimezone(ZoneInfo(config.CENTRAL_TZ))
        time_str = dt_ct.strftime("%I:%M %p").lstrip("0")
        return f"{time_str} CT"
    except Exception:
        return "TBD"


# ==============================================================================
# 2. SAFE PRIMITIVE & SINGLE-SOURCE COHERENT ODDS PARSING
# ==============================================================================
def safe_int(val: Any, default: int = 0) -> int:
    """Convert value to int safely."""
    if val is None or val == "" or val == "--":
        return default
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return default


def safe_float(val: Any, default: float | None = None) -> float | None:
    """Convert value to float safely."""
    if val is None or val == "" or val == "--":
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def parse_made_attempted(val: Any) -> tuple[int, int]:
    """Parse ESPN made-attempted string like '28-63' into (28, 63)."""
    if not val or not isinstance(val, str) or "-" not in val:
        return 0, 0
    parts = val.split("-", 1)
    return safe_int(parts[0], 0), safe_int(parts[1], 0)


def parse_minutes_str(val: Any) -> float:
    """Parse ESPN player minutes ('28', '28.5', '28:15', '--') into float."""
    if val is None:
        return 0.0
    s = str(val).strip()
    if not s or s in ("--", "-", "DNP", "N/A"):
        return 0.0
    if ":" in s:
        parts = s.split(":", 1)
        return safe_int(parts[0], 0) + (safe_int(parts[1], 0) / 60.0)
    num = safe_float(s, 0.0)
    return float(num) if num is not None else 0.0


def parse_american_odds(val: Any) -> int | None:
    """
    Validate and convert American betting odds.

    CRITICAL GUARD: Rejects values with abs(val) < 100 so ESPN trend
    percentages (e.g., 49.07%, 51%) are never mistaken for betting odds.
    """
    if val is None:
        return None
    if isinstance(val, str):
        s = val.strip().upper()
        if not s or s in ("--", "OFF", "N/A", "NONE"):
            return None
        if s in ("EVEN", "EV", "PK"):
            return 100
        num = safe_float(s.replace("+", ""))
    else:
        num = safe_float(val)

    if num is None:
        return None
    if abs(num) < config.MIN_AMERICAN_ODDS_ABS:
        return None
    return int(round(num))


def parse_point_spread_value(val: Any) -> float | None:
    """Parse point spread line ('-4.5', '+4.5', 'PK', 'EVEN') with strict CBB bounds."""
    if val is None:
        return None
    if isinstance(val, str):
        s = val.strip().upper()
        if not s or s in ("--", "OFF", "N/A"):
            return None
        if s in ("PK", "PICK", "EVEN", "EV"):
            return 0.0
        num = safe_float(s.replace("+", ""))
    else:
        num = safe_float(val)
    if num is None or abs(num) > config.MAX_VALID_SPREAD_ABS:
        return None
    return float(num)


def parse_total_line_value(val: Any) -> float | None:
    """Parse Over/Under total line with strict NCAA D-I bounds [90, 220]."""
    num = safe_float(val)
    if num is None or not (config.MIN_VALID_TOTAL <= num <= config.MAX_VALID_TOTAL):
        return None
    return float(num)


def _provider_rank(odd_entry: dict[str, Any]) -> tuple[int, int]:
    """Rank ESPN odds providers so real sportsbooks beat predictive simulators."""
    provider = odd_entry.get("provider") or {}
    name = str(provider.get("name") or "").strip().lower()
    priority = safe_int(provider.get("priority"), 99)

    if any(sim in name for sim in _SIMULATOR_PROVIDERS):
        return (2, priority)
    for idx, pref in enumerate(_PREFERRED_BOOK_PROVIDERS):
        if pref in name:
            return (0, idx)
    return (1, priority)


def _odds_completeness_score(parsed: dict[str, Any]) -> int:
    return (
        (3 if parsed.get("book_spread") is not None else 0)
        + (3 if parsed.get("book_total") is not None else 0)
        + (2 if parsed.get("home_ml") is not None and parsed.get("away_ml") is not None else 0)
        + (1 if parsed.get("home_spread_juice") is not None else 0)
        + (1 if parsed.get("over_juice") is not None else 0)
    )


def _extract_single_provider_odds(primary_odd: dict[str, Any]) -> dict[str, Any]:
    """
    Extract Spread, Total, Juice, and ML from ONE coherent sportsbook entry.
    Strictly NEVER reads .american or unsigned alternateDisplayValue fields as point lines.
    """
    home_odds = primary_odd.get("homeTeamOdds") or {}
    away_odds = primary_odd.get("awayTeamOdds") or {}
    home_cur = home_odds.get("current") or {}
    away_cur = away_odds.get("current") or {}
    odd_cur = primary_odd.get("current") or {}

    nested_ps = primary_odd.get("pointSpread") or {}
    nested_tot = primary_odd.get("total") or {}
    nested_ml = primary_odd.get("moneyline") or {}

    # 1. Point Spread line ONLY (.line / spread — NEVER .american or alternateDisplayValue)
    book_spread = None
    for cand in (
        primary_odd.get("spread"),
        ((nested_ps.get("home") or {}).get("close") or {}).get("line"),
        ((nested_ps.get("home") or {}).get("open") or {}).get("line"),
    ):
        val = parse_point_spread_value(cand)
        if val is not None:
            book_spread = val
            break

    # 2. Total line ONLY (.line / overUnder — NEVER .american or alternateDisplayValue)
    book_total = None
    for cand in (
        primary_odd.get("overUnder"),
        ((nested_tot.get("over") or {}).get("close") or {}).get("line"),
        ((nested_tot.get("over") or {}).get("open") or {}).get("line"),
    ):
        val = parse_total_line_value(cand)
        if val is not None:
            book_total = val
            break

    # 3. Spread Juice (strictly abs >= 100)
    home_spread_juice = None
    for cand in (
        home_odds.get("spreadOdds"),
        (home_cur.get("spread") or {}).get("american"),
        ((nested_ps.get("home") or {}).get("close") or {}).get("odds"),
    ):
        odds_val = parse_american_odds(cand)
        if odds_val is not None:
            home_spread_juice = odds_val
            break

    away_spread_juice = None
    for cand in (
        away_odds.get("spreadOdds"),
        (away_cur.get("spread") or {}).get("american"),
        ((nested_ps.get("away") or {}).get("close") or {}).get("odds"),
    ):
        odds_val = parse_american_odds(cand)
        if odds_val is not None:
            away_spread_juice = odds_val
            break

    # 4. Total Juice (strictly abs >= 100)
    over_juice = None
    for cand in (
        primary_odd.get("overOdds"),
        (odd_cur.get("over") or {}).get("american"),
        ((nested_tot.get("over") or {}).get("close") or {}).get("odds"),
    ):
        odds_val = parse_american_odds(cand)
        if odds_val is not None:
            over_juice = odds_val
            break

    under_juice = None
    for cand in (
        primary_odd.get("underOdds"),
        (odd_cur.get("under") or {}).get("american"),
        ((nested_tot.get("under") or {}).get("close") or {}).get("odds"),
    ):
        odds_val = parse_american_odds(cand)
        if odds_val is not None:
            under_juice = odds_val
            break

    # 5. Moneylines (strictly abs >= 100)
    home_ml = None
    for cand in (
        home_odds.get("moneyLine"),
        (home_cur.get("moneyLine") or {}).get("american"),
        ((nested_ml.get("home") or {}).get("close") or {}).get("odds"),
    ):
        odds_val = parse_american_odds(cand)
        if odds_val is not None:
            home_ml = odds_val
            break

    away_ml = None
    for cand in (
        away_odds.get("moneyLine"),
        (away_cur.get("moneyLine") or {}).get("american"),
        ((nested_ml.get("away") or {}).get("close") or {}).get("odds"),
    ):
        odds_val = parse_american_odds(cand)
        if odds_val is not None:
            away_ml = odds_val
            break

    provider_name = str((primary_odd.get("provider") or {}).get("name") or "").strip()
    return {
        "book_spread": book_spread,
        "book_total": book_total,
        "home_spread_juice": home_spread_juice,
        "away_spread_juice": away_spread_juice,
        "over_juice": over_juice,
        "under_juice": under_juice,
        "home_ml": home_ml,
        "away_ml": away_ml,
        "odds_provider": provider_name or None,
    }


def extract_odds_from_list(odds_list: list[dict[str, Any]] | None) -> dict[str, Any]:
    """
    Select the single highest-priority real sportsbook offering coherent lines,
    preventing synthetic cross-sportsbook line/juice mixing.
    """
    empty_res: dict[str, Any] = {
        "book_spread": None,
        "book_total": None,
        "home_spread_juice": None,
        "away_spread_juice": None,
        "over_juice": None,
        "under_juice": None,
        "home_ml": None,
        "away_ml": None,
        "odds_provider": None,
    }
    if not odds_list:
        return empty_res

    ranked = sorted(
        [o for o in odds_list if isinstance(o, dict)],
        key=_provider_rank,
    )

    real_books = [
        o for o in ranked
        if not any(sim in str((o.get("provider") or {}).get("name") or "").lower() for sim in _SIMULATOR_PROVIDERS)
    ]
    if not real_books:
        return empty_res

    best_parsed: dict[str, Any] | None = None
    best_completeness = -1
    for entry in real_books:
        parsed = _extract_single_provider_odds(entry)
        score = _odds_completeness_score(parsed)
        if score >= 8:
            return parsed
        if score > best_completeness:
            best_completeness = score
            best_parsed = parsed

    return best_parsed if best_parsed is not None else empty_res


# ==============================================================================
# 3. DIVISION I TEAM DIRECTORY (KEYED BY NUMERIC TEAM ID)
# ==============================================================================
def fetch_di_teams(session: requests.Session | None = None) -> dict[str, dict[str, str]]:
    """
    Fetch official NCAA Division I Men's Basketball team catalog from ESPN.
    Keys strictly by ESPN numeric team['id'] (never 3-letter abbreviations).
    """
    config.ensure_directories()
    own_session = session is None
    sess = session or build_espn_session()

    teams_map: dict[str, dict[str, str]] = {}
    try:
        payload = fetch_json(
            sess,
            config.ESPN_TEAMS_URL,
            params={"groups": config.ESPN_DI_GROUP, "limit": config.ESPN_TEAMS_LIMIT},
        )
        team_entries = _extract_teams_from_payload(payload)

        if len(team_entries) < 300:
            fallback_payload = fetch_json(
                sess,
                config.ESPN_TEAMS_URL,
                params={"limit": 1000},
            )
            fallback_entries = _extract_teams_from_payload(fallback_payload)
            if len(fallback_entries) > len(team_entries):
                team_entries = fallback_entries

        for team in team_entries:
            tid = str(team.get("id") or "").strip()
            if not tid:
                continue
            short_name = (
                team.get("shortDisplayName")
                or team.get("displayName")
                or team.get("location")
                or tid
            )
            teams_map[tid] = {
                "id": tid,
                "shortDisplayName": str(short_name).strip(),
                "displayName": str(team.get("displayName") or short_name).strip(),
                "abbreviation": str(team.get("abbreviation") or "").strip(),
            }

        if len(teams_map) >= 300:
            with open(config.DI_TEAMS_FILE, "w", encoding="utf-8") as fh:
                json.dump(teams_map, fh, indent=2, sort_keys=True)
            logger.info("Synced %d Division I teams from ESPN.", len(teams_map))
            return teams_map
    finally:
        if own_session:
            sess.close()

    if config.DI_TEAMS_FILE.exists():
        with open(config.DI_TEAMS_FILE, "r", encoding="utf-8") as fh:
            cached = json.load(fh)
        logger.warning("Using cached D-I team directory (%d teams).", len(cached))
        return cached

    return teams_map


def _extract_teams_from_payload(payload: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not payload:
        return []
    teams: list[dict[str, Any]] = []
    for sport in payload.get("sports") or []:
        for league in sport.get("leagues") or []:
            for item in league.get("teams") or []:
                team = item.get("team") if isinstance(item, dict) else None
                if isinstance(team, dict):
                    teams.append(team)
    return teams


# ==============================================================================
# 4. SCOREBOARD & SUMMARY BOX-SCORE PARSING
# ==============================================================================
def fetch_scoreboard_day(
    session: requests.Session,
    date_iso: str,
    di_teams: dict[str, dict[str, str]] | None = None,
) -> list[dict[str, Any]]:
    """
    Fetch all Division I games for a single Eastern date (YYYY-MM-DD).
    Enforces groups=50&limit=400 so all ~362 D-I games are returned.
    """
    if not di_teams:
        logger.warning("fetch_scoreboard_day called without di_teams catalog; falling back to conferenceId filter.")

    yyyymmdd = date_iso.replace("-", "")
    payload = fetch_json(
        session,
        config.ESPN_SCOREBOARD_URL,
        params={
            "dates": yyyymmdd,
            "groups": config.ESPN_DI_GROUP,
            "limit": config.ESPN_SCOREBOARD_LIMIT,
        },
    )
    if not payload:
        return []

    events_out: list[dict[str, Any]] = []
    for event in payload.get("events") or []:
        gid = str(event.get("id") or "").strip()
        comps = event.get("competitions") or []
        if not gid or not comps:
            continue

        comp = comps[0]
        competitors = comp.get("competitors") or []
        if len(competitors) != 2:
            continue

        home_comp = next((c for c in competitors if c.get("homeAway") == "home"), None)
        away_comp = next((c for c in competitors if c.get("homeAway") == "away"), None)
        if not home_comp or not away_comp:
            continue

        home_team = home_comp.get("team") or {}
        away_team = away_comp.get("team") or {}
        home_id = str(home_team.get("id") or "").strip()
        away_id = str(away_team.get("id") or "").strip()
        if not home_id or not away_id:
            continue

        if di_teams:
            if home_id not in di_teams or away_id not in di_teams:
                continue
        else:
            if not home_team.get("conferenceId") or not away_team.get("conferenceId"):
                continue

        status_obj = comp.get("status") or event.get("status") or {}
        status_type = status_obj.get("type") or {}
        state = str(status_type.get("state") or "pre").lower()
        completed = bool(status_type.get("completed", False))

        tipoff_utc = str(comp.get("date") or event.get("date") or "")
        eastern_date = utc_iso_to_eastern_date(tipoff_utc) if tipoff_utc else date_iso

        season_obj = event.get("season") or {}
        season_year = safe_int(season_obj.get("year"), 0)
        season_type = safe_int(season_obj.get("type"), 2)

        home_name = (
            (di_teams.get(home_id, {}) if di_teams else {}).get("shortDisplayName")
            or home_team.get("shortDisplayName")
            or home_team.get("displayName")
            or home_id
        )
        away_name = (
            (di_teams.get(away_id, {}) if di_teams else {}).get("shortDisplayName")
            or away_team.get("shortDisplayName")
            or away_team.get("displayName")
            or away_id
        )

        periods = max(
            config.REGULATION_HALF_COUNT,
            safe_int(status_obj.get("period"), 0),
            len(home_comp.get("linescores") or []),
            len(away_comp.get("linescores") or []),
        )

        odds_data = extract_odds_from_list(comp.get("odds"))

        events_out.append(
            {
                "game_id": gid,
                "season": season_year,
                "season_type": season_type,
                "game_date": eastern_date,
                "tipoff_utc": tipoff_utc,
                "tipoff_ct": utc_iso_to_central_display(tipoff_utc),
                "game_state": state,
                "completed": completed,
                "is_neutral": bool(comp.get("neutralSite", False)),
                "periods": periods,
                "home_team_id": home_id,
                "home_team_name": str(home_name).strip(),
                "away_team_id": away_id,
                "away_team_name": str(away_name).strip(),
                "home_pts": safe_int(home_comp.get("score"), 0) if state != "pre" else None,
                "away_pts": safe_int(away_comp.get("score"), 0) if state != "pre" else None,
                **odds_data,
            }
        )

    return events_out


def _parse_team_box_stats(team_entry: dict[str, Any]) -> dict[str, int]:
    """Parse ESPN boxscore.teams[].statistics into integer box-score metrics."""
    stats_map: dict[str, str] = {}
    for item in team_entry.get("statistics") or []:
        name = item.get("name")
        if name:
            stats_map[str(name)] = str(item.get("displayValue") or "")

    fgm, fga = parse_made_attempted(
        stats_map.get("fieldGoalsMade-fieldGoalsAttempted")
    )
    fg3m, fg3a = parse_made_attempted(
        stats_map.get("threePointFieldGoalsMade-threePointFieldGoalsAttempted")
    )
    ftm, fta = parse_made_attempted(
        stats_map.get("freeThrowsMade-freeThrowsAttempted")
    )

    if fga == 0 and "fieldGoalsAttempted" in stats_map:
        fgm = safe_int(stats_map.get("fieldGoalsMade"), 0)
        fga = safe_int(stats_map.get("fieldGoalsAttempted"), 0)
    if fg3a == 0 and "threePointFieldGoalsAttempted" in stats_map:
        fg3m = safe_int(stats_map.get("threePointFieldGoalsMade"), 0)
        fg3a = safe_int(stats_map.get("threePointFieldGoalsAttempted"), 0)
    if fta == 0 and "freeThrowsAttempted" in stats_map:
        ftm = safe_int(stats_map.get("freeThrowsMade"), 0)
        fta = safe_int(stats_map.get("freeThrowsAttempted"), 0)

    oreb = safe_int(stats_map.get("offensiveRebounds"), 0)
    dreb = safe_int(stats_map.get("defensiveRebounds"), 0)
    reb = safe_int(stats_map.get("totalRebounds"), oreb + dreb)
    ast = safe_int(stats_map.get("assists"), 0)
    stl = safe_int(stats_map.get("steals"), 0)
    blk = safe_int(stats_map.get("blocks"), 0)
    tov = max(
        safe_int(stats_map.get("totalTurnovers"), 0),
        safe_int(stats_map.get("turnovers"), 0),
    )
    pf = safe_int(stats_map.get("fouls"), safe_int(stats_map.get("personalFouls"), 0))

    return {
        "fgm": fgm,
        "fga": fga,
        "fg3m": fg3m,
        "fg3a": fg3a,
        "ftm": ftm,
        "fta": fta,
        "oreb": oreb,
        "dreb": dreb,
        "reb": reb,
        "ast": ast,
        "stl": stl,
        "blk": blk,
        "tov": tov,
        "pf": pf,
    }


def _extract_player_minutes_from_summary(
    summary_json: dict[str, Any],
    game_id: str,
    game_date: str,
) -> list[dict[str, Any]]:
    """Extract per-player minutes and scoring for active-rotation injury filtering."""
    rows: list[dict[str, Any]] = []
    players_groups = (summary_json.get("boxscore") or {}).get("players") or []
    for team_group in players_groups:
        team_id = str((team_group.get("team") or {}).get("id") or "").strip()
        if not team_id:
            continue
        stat_blocks = team_group.get("statistics") or []
        if not stat_blocks:
            continue
        block = stat_blocks[0]
        labels = [str(lbl).upper() for lbl in (block.get("labels") or [])]
        if "MIN" not in labels:
            continue
        min_idx = labels.index("MIN")
        pts_idx = labels.index("PTS") if "PTS" in labels else None

        for ath_row in block.get("athletes") or []:
            athlete = ath_row.get("athlete") or {}
            aid = str(athlete.get("id") or "").strip()
            aname = str(athlete.get("displayName") or athlete.get("shortName") or "").strip()
            stats = ath_row.get("stats") or []
            if not aid or min_idx >= len(stats):
                continue
            mins = parse_minutes_str(stats[min_idx])
            pts = (
                safe_int(stats[pts_idx], 0)
                if pts_idx is not None and pts_idx < len(stats)
                else 0
            )
            if mins > 0:
                rows.append(
                    {
                        "game_id": game_id,
                        "game_date": game_date,
                        "team_id": team_id,
                        "athlete_id": aid,
                        "athlete_name": aname,
                        "minutes": round(mins, 2),
                        "pts": pts,
                    }
                )
    return rows


def parse_summary_to_game_record(
    event_meta: dict[str, Any],
    summary_json: dict[str, Any],
    collect_player_minutes: bool = False,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """
    Parse ESPN summary JSON into a validated 40-min/OT-adjusted game box score.
    Returns (game_record_or_None, player_minutes_rows).
    """
    header_comps = (summary_json.get("header") or {}).get("competitions") or []
    if not header_comps:
        return None, []
    h_comp = header_comps[0]

    status_obj = h_comp.get("status") or {}
    if not (status_obj.get("type") or {}).get("completed", False):
        return None, []

    competitors = h_comp.get("competitors") or []
    home_comp = next((c for c in competitors if c.get("homeAway") == "home"), None)
    away_comp = next((c for c in competitors if c.get("homeAway") == "away"), None)
    if not home_comp or not away_comp:
        return None, []

    home_id = event_meta["home_team_id"]
    away_id = event_meta["away_team_id"]
    home_pts = safe_int(home_comp.get("score"), 0)
    away_pts = safe_int(away_comp.get("score"), 0)
    if home_pts <= 0 or away_pts <= 0:
        return None, []

    is_neutral = bool(h_comp.get("neutralSite", event_meta.get("is_neutral", False)))

    periods = max(
        config.REGULATION_HALF_COUNT,
        safe_int(status_obj.get("period"), 0),
        len(home_comp.get("linescores") or []),
        len(away_comp.get("linescores") or []),
        safe_int(event_meta.get("periods"), config.REGULATION_HALF_COUNT),
    )
    ot_periods = max(0, periods - config.REGULATION_HALF_COUNT)
    team_min = config.REGULATION_TEAM_MINUTES + (ot_periods * config.OT_PERIOD_TEAM_MINUTES)

    # Strict team_min invariant: must be {200, 225, 250, ...}
    if team_min < config.MIN_VALID_TEAM_MINUTES or (int(round(team_min)) - 200) % 25 != 0:
        logger.debug("Skipping game %s due to invalid team_min=%.1f", event_meta["game_id"], team_min)
        return None, []

    box_teams = (summary_json.get("boxscore") or {}).get("teams") or []
    home_box = None
    away_box = None
    for bt in box_teams:
        bt_id = str((bt.get("team") or {}).get("id") or "").strip()
        ha = bt.get("homeAway")
        if bt_id == home_id or ha == "home":
            home_box = bt
        elif bt_id == away_id or ha == "away":
            away_box = bt

    if not home_box or not away_box:
        return None, []

    hs = _parse_team_box_stats(home_box)
    aws = _parse_team_box_stats(away_box)

    if hs["fga"] < config.MIN_VALID_FGA or aws["fga"] < config.MIN_VALID_FGA:
        return None, []

    home_poss = config.POSSESSION_COEFFICIENT * (
        hs["fga"] - hs["oreb"] + hs["tov"] + (config.FTA_POSSESSION_WEIGHT * hs["fta"])
    )
    away_poss = config.POSSESSION_COEFFICIENT * (
        aws["fga"] - aws["oreb"] + aws["tov"] + (config.FTA_POSSESSION_WEIGHT * aws["fta"])
    )
    if home_poss <= 25.0 or away_poss <= 25.0:
        return None, []

    game_poss = 0.5 * (home_poss + away_poss)
    game_pace = config.REGULATION_GAME_MINUTES * (game_poss / (team_min / 5.0))

    record = {
        "game_id": event_meta["game_id"],
        "season": safe_int(event_meta.get("season"), 0),
        "season_type": safe_int(event_meta.get("season_type"), 2),
        "game_date": event_meta["game_date"],
        "tipoff_utc": event_meta.get("tipoff_utc", ""),
        "is_neutral": is_neutral,
        "periods": periods,
        "team_min": float(team_min),
        "home_team_id": home_id,
        "home_team_name": event_meta["home_team_name"],
        "away_team_id": away_id,
        "away_team_name": event_meta["away_team_name"],
        "home_pts": home_pts,
        "away_pts": away_pts,
        "home_fgm": hs["fgm"],
        "home_fga": hs["fga"],
        "home_fg3m": hs["fg3m"],
        "home_fg3a": hs["fg3a"],
        "home_ftm": hs["ftm"],
        "home_fta": hs["fta"],
        "home_oreb": hs["oreb"],
        "home_dreb": hs["dreb"],
        "home_reb": hs["reb"],
        "home_ast": hs["ast"],
        "home_stl": hs["stl"],
        "home_blk": hs["blk"],
        "home_tov": hs["tov"],
        "home_pf": hs["pf"],
        "away_fgm": aws["fgm"],
        "away_fga": aws["fga"],
        "away_fg3m": aws["fg3m"],
        "away_fg3a": aws["fg3a"],
        "away_ftm": aws["ftm"],
        "away_fta": aws["fta"],
        "away_oreb": aws["oreb"],
        "away_dreb": aws["dreb"],
        "away_reb": aws["reb"],
        "away_ast": aws["ast"],
        "away_stl": aws["stl"],
        "away_blk": aws["blk"],
        "away_tov": aws["tov"],
        "away_pf": aws["pf"],
        "home_poss": round(home_poss, 4),
        "away_poss": round(away_poss, 4),
        "game_poss": round(game_poss, 4),
        "game_pace": round(game_pace, 4),
    }

    player_rows = (
        _extract_player_minutes_from_summary(
            summary_json, event_meta["game_id"], event_meta["game_date"]
        )
        if collect_player_minutes
        else []
    )
    return record, player_rows


# ==============================================================================
# 5. HISTORICAL BACKFILL & INCREMENTAL SYNC
# ==============================================================================
def _enumerate_season_dates(
    today_et: date,
    incremental_from: date | None = None,
) -> list[tuple[int, str]]:
    """List (season_year, YYYY-MM-DD) pairs up through today Eastern."""
    date_list: list[tuple[int, str]] = []
    for season_year, (start_str, end_str) in sorted(config.SEASONS.items()):
        start_dt = date.fromisoformat(start_str)
        end_dt = min(date.fromisoformat(end_str), today_et)
        if incremental_from is not None:
            start_dt = max(start_dt, incremental_from)
        if start_dt > end_dt:
            continue
        cur = start_dt
        while cur <= end_dt:
            date_list.append((season_year, cur.isoformat()))
            cur += timedelta(days=1)
    return date_list


def _infer_season_year(game_date_str: str) -> int:
    d = date.fromisoformat(game_date_str)
    return d.year + 1 if d.month >= 10 else d.year


def _save_historical_games(df: pd.DataFrame) -> None:
    df = df.drop_duplicates(subset=["game_id"]).sort_values(
        ["game_date", "tipoff_utc", "game_id"]
    )
    df.to_parquet(config.HISTORICAL_GAMES_FILE, index=False)


def _save_recent_player_minutes(
    existing_df: pd.DataFrame,
    new_rows: list[dict[str, Any]],
    cutoff_date: str,
) -> pd.DataFrame:
    if new_rows:
        new_df = pd.DataFrame(new_rows)
        combined = (
            pd.concat([existing_df, new_df], ignore_index=True)
            if not existing_df.empty
            else new_df
        )
    else:
        combined = existing_df.copy()

    if not combined.empty:
        combined = combined[combined["game_date"] >= cutoff_date].drop_duplicates(
            subset=["game_id", "team_id", "athlete_id"]
        )
        combined.to_parquet(RECENT_PLAYER_MINUTES_FILE, index=False)
    return combined


def sync_historical_games(
    di_teams: dict[str, dict[str, str]] | None = None,
    force_full: bool = False,
) -> pd.DataFrame:
    """
    Sync 100% real completed NCAA D-I games from ESPN across configured seasons.
    """
    config.ensure_directories()
    session = build_espn_session()
    try:
        di_map = di_teams or fetch_di_teams(session)
        today_et = get_eastern_today()
        minutes_cutoff = (today_et - timedelta(days=21)).isoformat()

        if config.HISTORICAL_GAMES_FILE.exists() and not force_full:
            hist_df = pd.read_parquet(config.HISTORICAL_GAMES_FILE)
            hist_df["game_id"] = hist_df["game_id"].astype(str)
            hist_df["home_team_id"] = hist_df["home_team_id"].astype(str)
            hist_df["away_team_id"] = hist_df["away_team_id"].astype(str)
        else:
            hist_df = pd.DataFrame()

        if RECENT_PLAYER_MINUTES_FILE.exists() and not force_full:
            mins_df = pd.read_parquet(RECENT_PLAYER_MINUTES_FILE)
        else:
            mins_df = pd.DataFrame()

        existing_ids = set(hist_df["game_id"].tolist()) if not hist_df.empty else set()

        incremental_from: date | None = None
        if not hist_df.empty and not force_full:
            latest_saved = date.fromisoformat(str(hist_df["game_date"].max()))
            incremental_from = latest_saved - timedelta(days=config.INCREMENTAL_LOOKBACK_DAYS)

        dates_to_scan = _enumerate_season_dates(today_et, incremental_from=incremental_from)
        if not dates_to_scan:
            logger.info("Historical game cache is already up to date (%d games).", len(hist_df))
            return hist_df

        logger.info("Scanning %d ESPN scoreboard dates for completed D-I games...", len(dates_to_scan))

        completed_candidates: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=config.MAX_WORKERS) as pool:
            future_map = {
                pool.submit(fetch_scoreboard_day, session, d_str, di_map): (s_yr, d_str)
                for s_yr, d_str in dates_to_scan
            }
            for fut in as_completed(future_map):
                s_yr, _ = future_map[fut]
                try:
                    day_events = fut.result()
                except Exception:
                    day_events = []
                for ev in day_events:
                    if ev["completed"] and ev["game_id"] not in existing_ids:
                        if not ev["season"]:
                            ev["season"] = s_yr or _infer_season_year(ev["game_date"])
                        completed_candidates.append(ev)

        seen_candidates: dict[str, dict[str, Any]] = {}
        for ev in completed_candidates:
            seen_candidates[ev["game_id"]] = ev
        to_fetch = list(seen_candidates.values())

        if not to_fetch:
            logger.info("No new completed D-I games to fetch (total cached: %d).", len(hist_df))
            return hist_df

        logger.info("Fetching %d new completed D-I box scores in parallel...", len(to_fetch))

        chunk_size = config.BACKFILL_CHECKPOINT_INTERVAL
        total_added = 0

        for start_idx in range(0, len(to_fetch), chunk_size):
            chunk = to_fetch[start_idx : start_idx + chunk_size]
            new_records: list[dict[str, Any]] = []
            new_player_mins: list[dict[str, Any]] = []

            def _fetch_and_parse(ev_meta: dict[str, Any]) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
                summ = fetch_json(
                    session,
                    config.ESPN_SUMMARY_URL,
                    params={"event": ev_meta["game_id"]},
                )
                if not summ:
                    return None, []
                collect_mins = ev_meta["game_date"] >= minutes_cutoff
                return parse_summary_to_game_record(ev_meta, summ, collect_player_minutes=collect_mins)

            with ThreadPoolExecutor(max_workers=config.MAX_WORKERS) as pool:
                futures = [pool.submit(_fetch_and_parse, ev) for ev in chunk]
                for fut in as_completed(futures):
                    try:
                        rec, p_rows = fut.result()
                    except Exception:
                        rec, p_rows = None, []
                    if rec is not None:
                        new_records.append(rec)
                    if p_rows:
                        new_player_mins.extend(p_rows)

            if new_records:
                chunk_df = pd.DataFrame(new_records)
                hist_df = (
                    pd.concat([hist_df, chunk_df], ignore_index=True)
                    if not hist_df.empty
                    else chunk_df
                )
                _save_historical_games(hist_df)
                total_added += len(new_records)

            if new_player_mins or not mins_df.empty:
                mins_df = _save_recent_player_minutes(mins_df, new_player_mins, minutes_cutoff)

            logger.info(
                "Historical checkpoint: +%d games saved (%d/%d processed, total=%d).",
                len(new_records),
                min(start_idx + chunk_size, len(to_fetch)),
                len(to_fetch),
                len(hist_df),
            )

        logger.info("Historical sync complete: added %d games (total=%d).", total_added, len(hist_df))
        return hist_df
    finally:
        session.close()


# ==============================================================================
# 6. LIVE SLATE, SOURCE-FIRST ODDS & MULTI-SOURCE INJURIES / DNPs
# ==============================================================================
def _needs_summary_enrichment(game: dict[str, Any]) -> bool:
    """Determine if a slate game needs summary?event= call for odds/injuries."""
    if game.get("game_state") == "pre":
        return True
    required_fields = (
        "book_spread",
        "book_total",
        "home_ml",
        "away_ml",
        "home_spread_juice",
        "over_juice",
    )
    return any(game.get(f) is None for f in required_fields)


def _extract_injuries_from_summary(
    summary_json: dict[str, Any],
) -> list[dict[str, str]]:
    """Extract team injury entries embedded inside a game summary payload."""
    entries: list[dict[str, str]] = []
    for team_block in summary_json.get("injuries") or []:
        team_obj = team_block.get("team") or {}
        team_id = str(team_obj.get("id") or team_block.get("id") or "").strip()
        if not team_id:
            continue
        for inj in team_block.get("injuries") or []:
            athlete = inj.get("athlete") or {}
            aid = str(athlete.get("id") or "").strip()
            aname = str(athlete.get("displayName") or athlete.get("shortName") or "").strip()
            status = str(inj.get("status") or "").strip()
            if aid and status:
                entries.append(
                    {
                        "team_id": team_id,
                        "athlete_id": aid,
                        "athlete_name": aname,
                        "status": status,
                    }
                )
    return entries


def _fetch_team_roster_injuries(
    session: requests.Session,
    team_ids: set[str],
) -> list[dict[str, str]]:
    """Poll ESPN per-team /teams/{id}/roster in parallel for athlete injury tags."""
    if not team_ids:
        return []

    entries: list[dict[str, str]] = []

    def _pull_roster(tid: str) -> list[dict[str, str]]:
        url = f"{config.ESPN_TEAMS_URL}/{tid}/roster"
        payload = fetch_json(session, url)
        if not payload:
            return []
        raw_athletes = payload.get("athletes") or []
        players: list[dict[str, Any]] = []
        for item in raw_athletes:
            if isinstance(item, dict) and isinstance(item.get("items"), list):
                players.extend([p for p in item["items"] if isinstance(p, dict)])
            elif isinstance(item, dict):
                players.append(item)

        found: list[dict[str, str]] = []
        for p in players:
            aid = str(p.get("id") or "").strip()
            aname = str(p.get("displayName") or p.get("shortName") or "").strip()
            for inj in p.get("injuries") or []:
                status = str(inj.get("status") or "").strip()
                if aid and status:
                    found.append(
                        {
                            "team_id": tid,
                            "athlete_id": aid,
                            "athlete_name": aname,
                            "status": status,
                        }
                    )
        return found

    with ThreadPoolExecutor(max_workers=config.MAX_WORKERS) as pool:
        futures = [pool.submit(_pull_roster, tid) for tid in sorted(team_ids)]
        for fut in as_completed(futures):
            try:
                entries.extend(fut.result())
            except Exception:
                pass
    return entries


def fetch_todays_slate(
    target_date: str | None = None,
    di_teams: dict[str, dict[str, str]] | None = None,
) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    """
    Fetch today's US Eastern D-I slate with source-first coherent odds selection
    (never mixes fields across different sportsbooks between scoreboard & pickcenter).
    """
    session = build_espn_session()
    try:
        di_map = di_teams or fetch_di_teams(session)
        date_iso = target_date or get_eastern_today().isoformat()
        games = fetch_scoreboard_day(session, date_iso, di_teams=di_map)
        if not games:
            logger.info("No D-I games found on ESPN scoreboard for %s.", date_iso)
            return pd.DataFrame(), []

        to_enrich = [g for g in games if _needs_summary_enrichment(g)]
        raw_injuries: list[dict[str, str]] = []

        odds_fields = (
            "book_spread",
            "book_total",
            "home_spread_juice",
            "away_spread_juice",
            "over_juice",
            "under_juice",
            "home_ml",
            "away_ml",
            "odds_provider",
        )

        if to_enrich:
            def _fetch_summ(gid: str) -> dict[str, Any] | None:
                return fetch_json(session, config.ESPN_SUMMARY_URL, params={"event": gid})

            with ThreadPoolExecutor(max_workers=config.MAX_WORKERS) as pool:
                future_map = {pool.submit(_fetch_summ, g["game_id"]): g for g in to_enrich}
                for fut in as_completed(future_map):
                    game = future_map[fut]
                    try:
                        summ = fut.result()
                    except Exception:
                        summ = None
                    if not summ:
                        continue

                    h_comps = (summ.get("header") or {}).get("competitions") or []
                    if h_comps:
                        game["is_neutral"] = bool(
                            h_comps[0].get("neutralSite", game["is_neutral"])
                        )

                    # Source-first selection: take ALL fields from whichever source is more complete
                    sb_score = _odds_completeness_score(game)
                    pick_odds = extract_odds_from_list(summ.get("pickcenter"))
                    pc_score = _odds_completeness_score(pick_odds)
                    if pc_score > sb_score:
                        for f in odds_fields:
                            game[f] = pick_odds[f]

                    raw_injuries.extend(_extract_injuries_from_summary(summ))

        slate_df = pd.DataFrame(games).sort_values(["tipoff_utc", "game_id"]).reset_index(drop=True)
        logger.info("Loaded %d D-I slate games for %s (ET).", len(slate_df), date_iso)
        return slate_df, raw_injuries
    finally:
        session.close()


def _normalize_injury_status(raw_status: str) -> str:
    """Map ESPN MBB injury labels without ever parsing Questionable comments."""
    s = str(raw_status or "").strip().title()
    if s.startswith("Out") or "Suspend" in s:
        return "Out"
    if s.startswith("Doubtful"):
        return "Doubtful"
    return s


def _detect_recent_rotation_dnps(
    recent_df: pd.DataFrame,
    slate_team_ids: set[str],
    today_et: date,
    hist_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Detect key rotation players (>=20 MPG, >=8 PPG over >=3 prior games in 14d)
    who sat out their team's most recent completed game within 7 days, ONLY when
    that previous game was competitive (<=15pt margin or OT) to avoid coach rest noise.
    """
    if recent_df.empty or not slate_team_ids:
        return pd.DataFrame()

    game_ctx: dict[str, tuple[float, int]] = {}
    if hist_df is not None and not hist_df.empty:
        for r in hist_df[["game_id", "home_pts", "away_pts", "periods"]].to_dict(orient="records"):
            game_ctx[str(r["game_id"])] = (
                abs(float(r["home_pts"]) - float(r["away_pts"])),
                safe_int(r.get("periods"), 2),
            )

    dnp_cutoff = (today_et - timedelta(days=config.RECENT_DNP_LOOKBACK_DAYS)).isoformat()
    sub = recent_df[recent_df["team_id"].isin(slate_team_ids)].copy()
    if sub.empty:
        return pd.DataFrame()

    dnp_rows: list[dict[str, Any]] = []
    for tid, tgrp in sub.groupby("team_id"):
        games_sorted = (
            tgrp[["game_id", "game_date"]]
            .drop_duplicates()
            .sort_values(["game_date", "game_id"])
        )
        if len(games_sorted) < 4:
            continue
        last_gid = str(games_sorted["game_id"].iloc[-1])
        last_gdate = str(games_sorted["game_date"].iloc[-1])
        if last_gdate < dnp_cutoff:
            continue

        # Competitive-game check to skip routine coach rest in blowouts
        if last_gid in game_ctx:
            margin_abs, periods_cnt = game_ctx[last_gid]
            if margin_abs > config.RECENT_DNP_MAX_PREV_MARGIN and periods_cnt <= 2:
                continue

        last_active_ids = set(tgrp[tgrp["game_id"].astype(str) == last_gid]["athlete_id"].astype(str))
        prior_rows = tgrp[tgrp["game_id"].astype(str) != last_gid]
        if prior_rows.empty:
            continue

        p_agg = prior_rows.groupby("athlete_id", as_index=False).agg(
            athlete_name=("athlete_name", "last"),
            games_prior=("game_id", "nunique"),
            avg_min=("minutes", "mean"),
            avg_pts=("pts", "mean"),
        )
        missing = p_agg[
            (~p_agg["athlete_id"].astype(str).isin(last_active_ids))
            & (p_agg["games_prior"] >= 3)
            & (p_agg["avg_min"] >= config.RECENT_DNP_MIN_MPG)
            & (p_agg["avg_pts"] >= config.RECENT_DNP_MIN_PPG)
        ]
        for r in missing.to_dict(orient="records"):
            mpg = float(r["avg_min"])
            ppg = float(r["avg_pts"])
            imp = round((ppg * 0.14 + mpg * 0.03) * 0.70, 2)
            dnp_rows.append(
                {
                    "team_id": str(tid),
                    "athlete_id": str(r["athlete_id"]),
                    "athlete_name": str(r["athlete_name"]),
                    "status": "Recent DNP",
                    "status_clean": "Recent DNP",
                    "games_14d": int(r["games_prior"]),
                    "total_min_14d": round(mpg * int(r["games_prior"]), 1),
                    "total_pts_14d": round(ppg * int(r["games_prior"]), 1),
                    "team_games_14d": int(len(games_sorted)),
                    "is_ghost": False,
                    "mpg_14d": round(mpg, 1),
                    "ppg_14d": round(ppg, 1),
                    "impact_pts": imp,
                }
            )

    return pd.DataFrame(dnp_rows) if dnp_rows else pd.DataFrame()


def fetch_injuries(
    slate_team_ids: set[str] | None = None,
    summary_injuries: list[dict[str, str]] | None = None,
    hist_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Combine ESPN global /injuries, game summary injuries, per-team /roster
    injury tags, and competitive-game Rotation DNP detection with Ghost Player filtering.
    """
    session = build_espn_session()
    global_entries: list[dict[str, str]] = []
    summary_entries: list[dict[str, str]] = list(summary_injuries or [])
    roster_entries: list[dict[str, str]] = []

    try:
        payload = fetch_json(session, config.ESPN_INJURIES_URL)
        if payload:
            for team_block in payload.get("injuries") or []:
                team_id = str(
                    team_block.get("id")
                    or (team_block.get("team") or {}).get("id")
                    or ""
                ).strip()
                if not team_id:
                    continue
                for inj in team_block.get("injuries") or []:
                    athlete = inj.get("athlete") or {}
                    aid = str(athlete.get("id") or "").strip()
                    aname = str(
                        athlete.get("displayName") or athlete.get("shortName") or ""
                    ).strip()
                    status = str(inj.get("status") or "").strip()
                    if aid and status:
                        global_entries.append(
                            {
                                "team_id": team_id,
                                "athlete_id": aid,
                                "athlete_name": aname,
                                "status": status,
                            }
                        )

        if slate_team_ids:
            roster_entries = _fetch_team_roster_injuries(session, slate_team_ids)
    finally:
        session.close()

    combined_entries = global_entries + summary_entries + roster_entries

    today_et = get_eastern_today()
    if RECENT_PLAYER_MINUTES_FILE.exists():
        mins_df = pd.read_parquet(RECENT_PLAYER_MINUTES_FILE)
        cutoff = (today_et - timedelta(days=config.INJURY_ACTIVE_LOOKBACK_DAYS)).isoformat()
        recent = mins_df[mins_df["game_date"] >= cutoff].copy()
    else:
        recent = pd.DataFrame()

    inj_df = pd.DataFrame()
    if combined_entries:
        raw_df = pd.DataFrame(combined_entries).drop_duplicates(subset=["team_id", "athlete_id"])
        if slate_team_ids:
            raw_df = raw_df[raw_df["team_id"].isin(slate_team_ids)]
        if not raw_df.empty:
            raw_df["status_clean"] = raw_df["status"].map(_normalize_injury_status)
            raw_df = raw_df[raw_df["status_clean"].isin(config.INJURY_ALLOWED_STATUSES)].copy()
        if not raw_df.empty:
            if not recent.empty:
                team_games_14d = recent.groupby("team_id")["game_id"].nunique().to_dict()
                player_agg = (
                    recent.groupby(["team_id", "athlete_id"], as_index=False)
                    .agg(
                        games_14d=("game_id", "nunique"),
                        total_min_14d=("minutes", "sum"),
                        total_pts_14d=("pts", "sum"),
                    )
                )
                raw_df = raw_df.merge(player_agg, on=["team_id", "athlete_id"], how="left")
                raw_df["games_14d"] = raw_df["games_14d"].fillna(0).astype(int)
                raw_df["total_min_14d"] = raw_df["total_min_14d"].fillna(0.0)
                raw_df["total_pts_14d"] = raw_df["total_pts_14d"].fillna(0.0)
                raw_df["team_games_14d"] = raw_df["team_id"].map(team_games_14d).fillna(0).astype(int)

                raw_df["is_ghost"] = (raw_df["total_min_14d"] <= 0.0) & (raw_df["team_games_14d"] > 0)
                raw_df["mpg_14d"] = raw_df.apply(
                    lambda r: (r["total_min_14d"] / r["games_14d"]) if r["games_14d"] > 0 else 0.0,
                    axis=1,
                )
                raw_df["ppg_14d"] = raw_df.apply(
                    lambda r: (r["total_pts_14d"] / r["games_14d"]) if r["games_14d"] > 0 else 0.0,
                    axis=1,
                )
            else:
                raw_df["games_14d"] = 0
                raw_df["total_min_14d"] = 0.0
                raw_df["total_pts_14d"] = 0.0
                raw_df["team_games_14d"] = 0
                raw_df["is_ghost"] = False
                raw_df["mpg_14d"] = 0.0
                raw_df["ppg_14d"] = 0.0

            status_mult = raw_df["status_clean"].map({"Out": 1.0, "Doubtful": 0.65}).fillna(0.0)
            raw_impact = (raw_df["ppg_14d"] * 0.16 + raw_df["mpg_14d"] * 0.04) * status_mult
            raw_df["impact_pts"] = raw_impact.where(~raw_df["is_ghost"], 0.0).round(2)
            inj_df = raw_df

    dnp_count = 0
    if slate_team_ids and not recent.empty:
        dnp_df = _detect_recent_rotation_dnps(recent, slate_team_ids, today_et, hist_df=hist_df)
        if not dnp_df.empty:
            dnp_count = len(dnp_df)
            inj_df = (
                pd.concat([inj_df, dnp_df], ignore_index=True)
                if not inj_df.empty
                else dnp_df
            )
            inj_df = inj_df.drop_duplicates(subset=["team_id", "athlete_id"], keep="first")

    logger.info(
        "Injury sources -> global=%d, summary=%d, roster=%d, dnp=%d | slate_active=%d",
        len(global_entries),
        len(summary_entries),
        len(roster_entries),
        dnp_count,
        len(inj_df) if not inj_df.empty else 0,
    )
    return inj_df.reset_index(drop=True) if not inj_df.empty else pd.DataFrame()
```

### File: `features.py`
```python
"""Zero-lookahead NCAA D-I feature engineering with unified point-in-time SOS."""

from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np
import pandas as pd

import config

DEFAULT_EFG_PCT = 0.505
DEFAULT_OREB_PCT = 0.285
DEFAULT_FG3A_RATE = 0.365
DEFAULT_FTA_RATE = 0.310
DEFAULT_TOV_RATE = 0.178

MARGIN_FEATURE_COLS = [
    "kenpom_margin",
    "maturity_x_kenpom",
    "anch_ortg_diff",
    "anch_drtg_diff",
    "efg_diff",
    "opp_efg_diff",
    "tov_diff",
    "oreb_diff",
    "ftr_diff",
    "is_home_court",
    "rest_diff",
    "b2b_diff",
]

TOTAL_FEATURE_COLS = [
    "tot_kenpom_sum",
    "tot_exp_pace",
    "home_tot_ortg",
    "home_tot_drtg",
    "away_tot_ortg",
    "away_tot_drtg",
    "tot_efg_mean",
    "tot_opp_efg_mean",
    "tot_fg3a_rate_mean",
    "tot_fta_rate_mean",
    "tot_tov_rate_mean",
    "tot_oreb_pct_mean",
    "home_is_b2b",
    "away_is_b2b",
    "is_home_court",
    "sample_maturity",
]

SPREAD_FEATURE_COLS = MARGIN_FEATURE_COLS


def _infer_season_year(game_date_str: str) -> int:
    d = date.fromisoformat(str(game_date_str)[:10])
    return d.year + 1 if d.month >= 10 else d.year


def _damp_blowout_points(
    pts_for: np.ndarray,
    pts_against: np.ndarray,
    cap: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Soft-cap extreme garbage-time blowout margins (> cap) inside SOS ratings."""
    diff = pts_for - pts_against
    abs_diff = np.abs(diff)
    excess = np.maximum(0.0, abs_diff - cap)
    adj = np.sign(diff) * 0.25 * excess
    return pts_for - adj, pts_against + adj


def build_team_game_panel(hist_df: pd.DataFrame) -> pd.DataFrame:
    """
    Explode historical games into a two-sided team-game panel keyed by numeric team_id.
    Computes all Four Factors (eFG%, opp eFG%, OREB%, TOV%, FTA Rate).
    """
    if hist_df.empty:
        return pd.DataFrame()

    df = hist_df.copy()
    df["game_id"] = df["game_id"].astype(str)
    df["home_team_id"] = df["home_team_id"].astype(str)
    df["away_team_id"] = df["away_team_id"].astype(str)
    df["game_date"] = df["game_date"].astype(str).str.slice(0, 10)
    df["tipoff_utc"] = df.get("tipoff_utc", pd.Series("", index=df.index)).fillna("").astype(str)

    if "season" not in df.columns:
        df["season"] = df["game_date"].map(_infer_season_year)
    else:
        missing_s = df["season"].isna() | (df["season"] <= 0)
        if missing_s.any():
            df.loc[missing_s, "season"] = df.loc[missing_s, "game_date"].map(_infer_season_year)
    df["season"] = df["season"].astype(int)

    h_pts = df["home_pts"].astype(float).to_numpy()
    a_pts = df["away_pts"].astype(float).to_numpy()
    h_pts_sos, a_pts_sos = _damp_blowout_points(h_pts, a_pts, float(config.BLOWOUT_CAP_MARGIN))

    h_fga = df["home_fga"].astype(float).clip(lower=1.0)
    a_fga = df["away_fga"].astype(float).clip(lower=1.0)
    h_fgm = df["home_fgm"].astype(float)
    a_fgm = df["away_fgm"].astype(float)
    h_fg3m = df["home_fg3m"].astype(float)
    a_fg3m = df["away_fg3m"].astype(float)
    h_fg3a = df["home_fg3a"].astype(float)
    a_fg3a = df["away_fg3a"].astype(float)
    h_fta = df["home_fta"].astype(float)
    a_fta = df["away_fta"].astype(float)
    h_oreb = df["home_oreb"].astype(float)
    a_oreb = df["away_oreb"].astype(float)
    h_dreb = df["home_dreb"].astype(float)
    a_dreb = df["away_dreb"].astype(float)
    h_tov = df["home_tov"].astype(float)
    a_tov = df["away_tov"].astype(float)
    h_poss = df["home_poss"].astype(float).clip(lower=10.0)
    a_poss = df["away_poss"].astype(float).clip(lower=10.0)

    h_efg = ((h_fgm + 0.5 * h_fg3m) / h_fga).clip(0.25, 0.80)
    a_efg = ((a_fgm + 0.5 * a_fg3m) / a_fga).clip(0.25, 0.80)
    h_oreb_pct = (h_oreb / (h_oreb + a_dreb).clip(lower=1.0)).clip(0.05, 0.65)
    a_oreb_pct = (a_oreb / (a_oreb + h_dreb).clip(lower=1.0)).clip(0.05, 0.65)

    home_side = pd.DataFrame(
        {
            "game_id": df["game_id"],
            "season": df["season"],
            "game_date": df["game_date"],
            "tipoff_utc": df["tipoff_utc"],
            "team_id": df["home_team_id"],
            "opp_id": df["away_team_id"],
            "is_home_listed": 1,
            "is_neutral": df["is_neutral"].astype(int),
            "pts_for": h_pts,
            "pts_against": a_pts,
            "pts_for_sos": h_pts_sos,
            "pts_against_sos": a_pts_sos,
            "efg_pct": h_efg,
            "opp_efg_pct": a_efg,
            "oreb_pct": h_oreb_pct,
            "fg3a_rate": (h_fg3a / h_fga).clip(0.05, 0.75),
            "fta_rate": (h_fta / h_fga).clip(0.05, 0.90),
            "tov_rate": (h_tov / h_poss).clip(0.04, 0.40),
            "game_poss": df["game_poss"].astype(float).clip(lower=10.0),
            "game_pace": df["game_pace"].astype(float).clip(lower=40.0, upper=100.0),
        }
    )

    away_side = pd.DataFrame(
        {
            "game_id": df["game_id"],
            "season": df["season"],
            "game_date": df["game_date"],
            "tipoff_utc": df["tipoff_utc"],
            "team_id": df["away_team_id"],
            "opp_id": df["home_team_id"],
            "is_home_listed": 0,
            "is_neutral": df["is_neutral"].astype(int),
            "pts_for": a_pts,
            "pts_against": h_pts,
            "pts_for_sos": a_pts_sos,
            "pts_against_sos": h_pts_sos,
            "efg_pct": a_efg,
            "opp_efg_pct": h_efg,
            "oreb_pct": a_oreb_pct,
            "fg3a_rate": (a_fg3a / a_fga).clip(0.05, 0.75),
            "fta_rate": (a_fta / a_fga).clip(0.05, 0.90),
            "tov_rate": (a_tov / a_poss).clip(0.04, 0.40),
            "game_poss": df["game_poss"].astype(float).clip(lower=10.0),
            "game_pace": df["game_pace"].astype(float).clip(lower=40.0, upper=100.0),
        }
    )

    panel = pd.concat([home_side, away_side], ignore_index=True)
    panel["raw_ortg"] = 100.0 * (panel["pts_for"] / panel["game_poss"])
    panel["raw_drtg"] = 100.0 * (panel["pts_against"] / panel["game_poss"])

    sos_ortg_raw = 100.0 * (panel["pts_for_sos"] / panel["game_poss"])
    sos_drtg_raw = 100.0 * (panel["pts_against_sos"] / panel["game_poss"])

    hca_sign = np.where(
        panel["is_neutral"] == 1,
        0.0,
        np.where(panel["is_home_listed"] == 1, -1.0, 1.0),
    )
    panel["neut_ortg"] = sos_ortg_raw + (hca_sign * config.SOS_HCA_HALF_ORTG)
    panel["neut_drtg"] = sos_drtg_raw - (hca_sign * config.SOS_HCA_HALF_ORTG)
    panel["game_date_dt"] = pd.to_datetime(panel["game_date"])
    return panel


def _compute_trailing_league_baselines(panel: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly pre-date trailing league-average ORtg and Pace."""
    daily = (
        panel.groupby("game_date", as_index=False)
        .agg(
            n_obs=("raw_ortg", "count"),
            sum_ortg=("raw_ortg", "sum"),
            sum_pace=("game_pace", "sum"),
        )
        .sort_values("game_date")
        .reset_index(drop=True)
    )
    prior_n = 200.0
    cum_n = daily["n_obs"].shift(1).fillna(0.0).cumsum()
    cum_ortg = daily["sum_ortg"].shift(1).fillna(0.0).cumsum()
    cum_pace = daily["sum_pace"].shift(1).fillna(0.0).cumsum()

    daily["lg_ortg_pre"] = (prior_n * config.DEFAULT_LEAGUE_ORTG + cum_ortg) / (prior_n + cum_n)
    daily["lg_pace_pre"] = (prior_n * config.DEFAULT_LEAGUE_PACE + cum_pace) / (prior_n + cum_n)

    cum_n_post = daily["n_obs"].cumsum()
    cum_ortg_post = daily["sum_ortg"].cumsum()
    cum_pace_post = daily["sum_pace"].cumsum()
    daily["lg_ortg_post"] = (prior_n * config.DEFAULT_LEAGUE_ORTG + cum_ortg_post) / (prior_n + cum_n_post)
    daily["lg_pace_post"] = (prior_n * config.DEFAULT_LEAGUE_PACE + cum_pace_post) / (prior_n + cum_n_post)

    return daily[["game_date", "lg_ortg_pre", "lg_pace_pre", "lg_ortg_post", "lg_pace_post"]]


def _blend_series(
    n_prev: pd.Series,
    roll_vals: pd.Series,
    fallback: pd.Series,
    window: int,
) -> pd.Series:
    k = np.minimum(n_prev.to_numpy(dtype=float), float(window))
    rv = roll_vals.fillna(fallback).to_numpy(dtype=float)
    fb = fallback.to_numpy(dtype=float)
    blended = np.where(
        n_prev.to_numpy(dtype=float) <= 0.0,
        fb,
        (k * rv + (window - k) * fb) / float(window),
    )
    return pd.Series(blended, index=n_prev.index)


def _solve_sos_state(
    ti_sub: np.ndarray,
    oi_sub: np.ndarray,
    og_sub: np.ndarray,
    dg_sub: np.ndarray,
    pg_sub: np.ndarray,
    prior_o: np.ndarray,
    prior_d: np.ndarray,
    prior_p: np.ndarray,
    lg_o: float,
    n_teams: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Single canonical point-in-time iterative SOS solver shared identically
    between historical per-day training and live slate snapshot serving.
    """
    w_prior = float(config.PRIOR_GAMES_WEIGHT)
    n_iters = int(config.SOS_ITERATIONS)
    pace_coef = float(config.PACE_TEMPO_ADJ_COEF)

    if len(ti_sub) == 0:
        return (
            prior_o.copy(),
            prior_d.copy(),
            prior_p.copy(),
            np.empty(0, dtype=float),
            np.empty(0, dtype=float),
            np.empty(0, dtype=float),
        )

    cnt = np.bincount(ti_sub, minlength=n_teams).astype(float)
    po = prior_o.copy()
    pd_ = prior_d.copy()
    pp = prior_p.copy()
    for _ in range(n_iters):
        ao = og_sub * np.clip(lg_o / pd_[oi_sub], 0.70, 1.40)
        ad = dg_sub * np.clip(lg_o / po[oi_sub], 0.70, 1.40)
        ap = np.clip(pg_sub + pace_coef * (pg_sub - pp[oi_sub]), 48.0, 92.0)

        po = (w_prior * prior_o + np.bincount(ti_sub, weights=ao, minlength=n_teams)) / (w_prior + cnt)
        pd_ = (w_prior * prior_d + np.bincount(ti_sub, weights=ad, minlength=n_teams)) / (w_prior + cnt)
        pp_target = (w_prior * prior_p + np.bincount(ti_sub, weights=ap, minlength=n_teams)) / (w_prior + cnt)
        pp = 0.5 * pp + 0.5 * pp_target

    g_sos_o = og_sub * np.clip(lg_o / pd_[oi_sub], 0.70, 1.40)
    g_sos_d = dg_sub * np.clip(lg_o / po[oi_sub], 0.70, 1.40)
    g_sos_p = np.clip(pg_sub + pace_coef * (pg_sub - pp[oi_sub]), 48.0, 92.0)
    return po, pd_, pp, g_sos_o, g_sos_d, g_sos_p


def compute_team_panel_with_sos(
    hist_df: pd.DataFrame,
    snapshot_before_date: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """
    Run Point-in-Time 10-Pass HCA-Neutralized Iterative KenPom SOS + Four Factors.
    When snapshot_before_date is given, snapshots strictly exclude games on/after
    that date so live serving matches the exact training boundary (< game_date).
    """
    panel = build_team_game_panel(hist_df)
    if panel.empty:
        return pd.DataFrame(), pd.DataFrame(), {
            "lg_ortg": config.DEFAULT_LEAGUE_ORTG,
            "lg_pace": config.DEFAULT_LEAGUE_PACE,
        }

    daily_lg = _compute_trailing_league_baselines(panel)
    lg_pre_map = dict(zip(daily_lg["game_date"], zip(daily_lg["lg_ortg_pre"], daily_lg["lg_pace_pre"])))

    w_prior = float(config.PRIOR_GAMES_WEIGHT)
    decay = float(config.PRIOR_SEASON_CARRYOVER_DECAY)
    w10 = int(config.ROLLING_WINDOW_10)
    w5 = int(config.ROLLING_WINDOW_5)
    seasons = sorted(panel["season"].unique().tolist())

    prev_team_priors: dict[str, dict[str, float]] = {}
    prev_lg_ortg = float(config.DEFAULT_LEAGUE_ORTG)
    prev_lg_pace = float(config.DEFAULT_LEAGUE_PACE)

    enriched_seasons: list[pd.DataFrame] = []
    latest_season_snapshots: dict[str, dict[str, Any]] = {}

    four_factor_specs = (
        ("efg_pct", DEFAULT_EFG_PCT, "efg"),
        ("opp_efg_pct", DEFAULT_EFG_PCT, "opp_efg"),
        ("oreb_pct", DEFAULT_OREB_PCT, "oreb"),
        ("fg3a_rate", DEFAULT_FG3A_RATE, "fg3"),
        ("fta_rate", DEFAULT_FTA_RATE, "fta"),
        ("tov_rate", DEFAULT_TOV_RATE, "tov"),
    )

    for season_yr in seasons:
        sdf = (
            panel[panel["season"] == season_yr]
            .sort_values(["team_id", "game_date", "tipoff_utc", "game_id"])
            .copy()
            .reset_index(drop=True)
        )

        grp = sdf.groupby("team_id", sort=False)
        sdf["n_prev"] = grp.cumcount()

        prev_dt = grp["game_date_dt"].shift(1)
        raw_rest = (sdf["game_date_dt"] - prev_dt).dt.days
        sdf["rest_days_pre"] = raw_rest.clip(lower=1, upper=14).fillna(7.0)
        sdf["is_b2b_pre"] = np.where(raw_rest.notna() & (raw_rest <= 1), 1.0, 0.0)

        sdf["lg_ortg_pre"] = sdf["game_date"].map(lambda d: lg_pre_map[d][0])
        sdf["lg_pace_pre"] = sdf["game_date"].map(lambda d: lg_pre_map[d][1])

        for col, default_val, short in four_factor_specs:
            cum_col = grp[col].transform(lambda x: x.shift(1).fillna(0.0).cumsum())
            s_pre = (w_prior * default_val + cum_col) / (w_prior + sdf["n_prev"])
            r10 = grp[col].transform(lambda x: x.shift(1).rolling(w10, min_periods=1).mean())
            r5 = grp[col].transform(lambda x: x.shift(1).rolling(w5, min_periods=1).mean())
            p10 = _blend_series(sdf["n_prev"], r10, s_pre, w10)
            p5 = _blend_series(sdf["n_prev"], r5, p10, w5)
            sdf[f"{short}_anch_pre"] = config.SPREAD_SEASON_WEIGHT * s_pre + config.SPREAD_RECENT10_WEIGHT * p10
            sdf[f"{short}_tot_pre"] = (
                config.TOTAL_SEASON_WEIGHT * s_pre
                + config.TOTAL_RECENT10_WEIGHT * p10
                + config.TOTAL_RECENT5_WEIGHT * p5
            )

        sdf = sdf.sort_values(["game_date", "tipoff_utc", "game_id", "team_id"]).reset_index(drop=True)

        season_teams = sorted(set(sdf["team_id"].unique()) | set(sdf["opp_id"].unique()))
        t_to_idx = {t: i for i, t in enumerate(season_teams)}
        n_teams = len(season_teams)

        ti_all = sdf["team_id"].map(t_to_idx).to_numpy(dtype=np.int32)
        oi_all = sdf["opp_id"].map(t_to_idx).to_numpy(dtype=np.int32)
        og_all = sdf["neut_ortg"].to_numpy(dtype=float)
        dg_all = sdf["neut_drtg"].to_numpy(dtype=float)
        pg_all = sdf["game_pace"].to_numpy(dtype=float)
        dates_all = sdf["game_date"].to_numpy()

        unique_days, day_bounds = np.unique(dates_all, return_index=True)

        season_start_lg_o = float(sdf["lg_ortg_pre"].iloc[0])
        season_start_lg_p = float(sdf["lg_pace_pre"].iloc[0])

        prior_o = np.full(n_teams, season_start_lg_o, dtype=float)
        prior_d = np.full(n_teams, season_start_lg_o, dtype=float)
        prior_p = np.full(n_teams, season_start_lg_p, dtype=float)
        for t, idx_t in t_to_idx.items():
            if t in prev_team_priors:
                pr = prev_team_priors[t]
                prior_o[idx_t] = season_start_lg_o + decay * (pr["sos_ortg_season"] - prev_lg_ortg)
                prior_d[idx_t] = season_start_lg_o + decay * (pr["sos_drtg_season"] - prev_lg_ortg)
                prior_p[idx_t] = season_start_lg_p + decay * (pr["sos_pace_season"] - prev_lg_pace)

        team_rows = [np.where(ti_all == t)[0] for t in range(n_teams)]
        team_dates = [dates_all[idxs] for idxs in team_rows]

        n_rows = len(sdf)
        sos_o_s_arr = np.zeros(n_rows, dtype=float)
        sos_d_s_arr = np.zeros(n_rows, dtype=float)
        sos_p_s_arr = np.zeros(n_rows, dtype=float)
        sos_o_10_arr = np.zeros(n_rows, dtype=float)
        sos_d_10_arr = np.zeros(n_rows, dtype=float)
        sos_p_10_arr = np.zeros(n_rows, dtype=float)
        sos_o_5_arr = np.zeros(n_rows, dtype=float)
        sos_d_5_arr = np.zeros(n_rows, dtype=float)
        sos_p_5_arr = np.zeros(n_rows, dtype=float)

        for d_idx, d_str in enumerate(unique_days):
            end = int(day_bounds[d_idx])
            d_end = int(day_bounds[d_idx + 1]) if d_idx + 1 < len(unique_days) else n_rows
            lg_o, _ = lg_pre_map[str(d_str)]

            po, pd_, pp, g_sos_o, g_sos_d, g_sos_p = _solve_sos_state(
                ti_all[:end], oi_all[:end], og_all[:end], dg_all[:end], pg_all[:end],
                prior_o, prior_d, prior_p, lg_o, n_teams,
            )

            for r in range(end, d_end):
                t = int(ti_all[r])
                sos_o_s_arr[r] = po[t]
                sos_d_s_arr[r] = pd_[t]
                sos_p_s_arr[r] = pp[t]

                k_games = int(np.searchsorted(team_dates[t], d_str, side="left"))
                if k_games <= 0:
                    sos_o_10_arr[r] = po[t]
                    sos_d_10_arr[r] = pd_[t]
                    sos_p_10_arr[r] = pp[t]
                    sos_o_5_arr[r] = po[t]
                    sos_d_5_arr[r] = pd_[t]
                    sos_p_5_arr[r] = pp[t]
                else:
                    idxs10 = team_rows[t][max(0, k_games - w10) : k_games]
                    k10 = min(k_games, w10)
                    o10 = (k10 * float(g_sos_o[idxs10].mean()) + (w10 - k10) * po[t]) / float(w10)
                    d10 = (k10 * float(g_sos_d[idxs10].mean()) + (w10 - k10) * pd_[t]) / float(w10)
                    p10 = (k10 * float(g_sos_p[idxs10].mean()) + (w10 - k10) * pp[t]) / float(w10)

                    idxs5 = idxs10[-w5:]
                    k5 = min(k_games, w5)
                    o5 = (k5 * float(g_sos_o[idxs5].mean()) + (w5 - k5) * o10) / float(w5)
                    d5 = (k5 * float(g_sos_d[idxs5].mean()) + (w5 - k5) * d10) / float(w5)
                    p5 = (k5 * float(g_sos_p[idxs5].mean()) + (w5 - k5) * p10) / float(w5)

                    sos_o_10_arr[r] = o10
                    sos_d_10_arr[r] = d10
                    sos_p_10_arr[r] = p10
                    sos_o_5_arr[r] = o5
                    sos_d_5_arr[r] = d5
                    sos_p_5_arr[r] = p5

        sdf["anch_ortg_pre"] = config.SPREAD_SEASON_WEIGHT * sos_o_s_arr + config.SPREAD_RECENT10_WEIGHT * sos_o_10_arr
        sdf["anch_drtg_pre"] = config.SPREAD_SEASON_WEIGHT * sos_d_s_arr + config.SPREAD_RECENT10_WEIGHT * sos_d_10_arr
        sdf["anch_pace_pre"] = config.SPREAD_SEASON_WEIGHT * sos_p_s_arr + config.SPREAD_RECENT10_WEIGHT * sos_p_10_arr

        sdf["tot_ortg_pre"] = (
            config.TOTAL_SEASON_WEIGHT * sos_o_s_arr
            + config.TOTAL_RECENT10_WEIGHT * sos_o_10_arr
            + config.TOTAL_RECENT5_WEIGHT * sos_o_5_arr
        )
        sdf["tot_drtg_pre"] = (
            config.TOTAL_SEASON_WEIGHT * sos_d_s_arr
            + config.TOTAL_RECENT10_WEIGHT * sos_d_10_arr
            + config.TOTAL_RECENT5_WEIGHT * sos_d_5_arr
        )
        sdf["tot_pace_pre"] = (
            config.TOTAL_SEASON_WEIGHT * sos_p_s_arr
            + config.TOTAL_RECENT10_WEIGHT * sos_p_10_arr
            + config.TOTAL_RECENT5_WEIGHT * sos_p_5_arr
        )

        enriched_seasons.append(sdf)

        # Canonical snapshot slice (identical solver, strictly < snapshot_before_date if provided)
        if snapshot_before_date and season_yr == seasons[-1]:
            snap_end = int(np.searchsorted(dates_all, snapshot_before_date, side="left"))
        else:
            snap_end = n_rows

        if snap_end > 0:
            max_snap_date = str(dates_all[snap_end - 1])
            end_lg_o = float(daily_lg.loc[daily_lg["game_date"] <= max_snap_date, "lg_ortg_post"].iloc[-1])
            end_lg_p = float(daily_lg.loc[daily_lg["game_date"] <= max_snap_date, "lg_pace_post"].iloc[-1])
        else:
            end_lg_o = season_start_lg_o
            end_lg_p = season_start_lg_p

        po_full, pd_full, pp_full, full_sos_o, full_sos_d, full_sos_p = _solve_sos_state(
            ti_all[:snap_end], oi_all[:snap_end], og_all[:snap_end], dg_all[:snap_end], pg_all[:snap_end],
            prior_o, prior_d, prior_p, end_lg_o, n_teams,
        )

        sdf_snap = sdf.iloc[:snap_end]
        season_end_priors: dict[str, dict[str, float]] = {}
        for tid, tgrp in sdf_snap.groupby("team_id", sort=False):
            t_idx = t_to_idx[tid]
            n_tot = len(tgrp)
            k_snap = int(np.searchsorted(team_dates[t_idx], dates_all[snap_end - 1], side="right")) if snap_end > 0 else 0
            t_idxs = team_rows[t_idx][:k_snap]

            s_ortg = float(po_full[t_idx])
            s_drtg = float(pd_full[t_idx])
            s_pace = float(pp_full[t_idx])

            def _arr_tail_blend(arr: np.ndarray, fb_val: float, win: int) -> float:
                k = min(len(t_idxs), win)
                if k == 0:
                    return fb_val
                tail = float(arr[t_idxs[-win:]].mean())
                return (k * tail + (win - k) * fb_val) / float(win)

            def _ser_tail_blend(ser: pd.Series, fb_val: float, win: int) -> float:
                k = min(n_tot, win)
                tail = float(ser.tail(win).mean())
                return (k * tail + (win - k) * fb_val) / float(win)

            o10 = _arr_tail_blend(full_sos_o, s_ortg, w10)
            d10 = _arr_tail_blend(full_sos_d, s_drtg, w10)
            p10 = _arr_tail_blend(full_sos_p, s_pace, w10)
            o5 = _arr_tail_blend(full_sos_o, o10, w5)
            d5 = _arr_tail_blend(full_sos_d, d10, w5)
            p5 = _arr_tail_blend(full_sos_p, p10, w5)

            snap: dict[str, Any] = {
                "team_id": tid,
                "season": season_yr,
                "games_played": n_tot,
                "last_game_date": str(tgrp["game_date"].iloc[-1]),
                "sos_ortg_season": s_ortg,
                "sos_drtg_season": s_drtg,
                "sos_pace_season": s_pace,
                "anch_ortg": config.SPREAD_SEASON_WEIGHT * s_ortg + config.SPREAD_RECENT10_WEIGHT * o10,
                "anch_drtg": config.SPREAD_SEASON_WEIGHT * s_drtg + config.SPREAD_RECENT10_WEIGHT * d10,
                "anch_pace": config.SPREAD_SEASON_WEIGHT * s_pace + config.SPREAD_RECENT10_WEIGHT * p10,
                "tot_ortg": config.TOTAL_SEASON_WEIGHT * s_ortg + config.TOTAL_RECENT10_WEIGHT * o10 + config.TOTAL_RECENT5_WEIGHT * o5,
                "tot_drtg": config.TOTAL_SEASON_WEIGHT * s_drtg + config.TOTAL_RECENT10_WEIGHT * d10 + config.TOTAL_RECENT5_WEIGHT * d5,
                "tot_pace": config.TOTAL_SEASON_WEIGHT * s_pace + config.TOTAL_RECENT10_WEIGHT * p10 + config.TOTAL_RECENT5_WEIGHT * p5,
            }

            for col, default_val, short in four_factor_specs:
                f_s = (w_prior * default_val + float(tgrp[col].sum())) / (w_prior + n_tot)
                f_10 = _ser_tail_blend(tgrp[col], f_s, w10)
                f_5 = _ser_tail_blend(tgrp[col], f_10, w5)
                snap[f"{short}_anch"] = config.SPREAD_SEASON_WEIGHT * f_s + config.SPREAD_RECENT10_WEIGHT * f_10
                snap[f"{short}_tot"] = (
                    config.TOTAL_SEASON_WEIGHT * f_s
                    + config.TOTAL_RECENT10_WEIGHT * f_10
                    + config.TOTAL_RECENT5_WEIGHT * f_5
                )

            season_end_priors[tid] = snap
            latest_season_snapshots[tid] = snap

        prev_team_priors = season_end_priors
        prev_lg_ortg = end_lg_o
        prev_lg_pace = end_lg_p

    panel_out = pd.concat(enriched_seasons, ignore_index=True)
    snapshots_df = pd.DataFrame(list(latest_season_snapshots.values()))
    league_meta = {
        "lg_ortg": float(end_lg_o),
        "lg_pace": float(end_lg_p),
        "latest_season": int(seasons[-1]),
    }
    return panel_out, snapshots_df, league_meta


def _assemble_matchup_row(
    home_feats: dict[str, Any],
    away_feats: dict[str, Any],
    is_neutral: bool,
    lg_ortg: float,
    h_gp: int,
    a_gp: int,
) -> dict[str, Any]:
    """Assemble identical symmetric Margin and Totals feature vectors."""
    is_home_court = 0.0 if is_neutral else 1.0
    exp_anch_pace = 0.5 * (float(home_feats["anch_pace"]) + float(away_feats["anch_pace"]))
    tot_exp_pace = 0.5 * (float(home_feats["tot_pace"]) + float(away_feats["tot_pace"]))

    h_kp = ((float(home_feats["anch_ortg"]) + float(away_feats["anch_drtg"]) - lg_ortg) / 100.0) * exp_anch_pace
    a_kp = ((float(away_feats["anch_ortg"]) + float(home_feats["anch_drtg"]) - lg_ortg) / 100.0) * exp_anch_pace
    kenpom_margin = h_kp - a_kp

    tot_kp = (
        (
            float(home_feats["tot_ortg"])
            + float(away_feats["tot_drtg"])
            + float(away_feats["tot_ortg"])
            + float(home_feats["tot_drtg"])
            - 2.0 * lg_ortg
        )
        / 100.0
    ) * tot_exp_pace

    maturity = min(float(min(h_gp, a_gp)), 15.0) / 15.0

    return {
        "kenpom_margin": kenpom_margin,
        "maturity_x_kenpom": maturity * kenpom_margin,
        "anch_ortg_diff": float(home_feats["anch_ortg"]) - float(away_feats["anch_ortg"]),
        "anch_drtg_diff": float(home_feats["anch_drtg"]) - float(away_feats["anch_drtg"]),
        "efg_diff": float(home_feats["efg_anch"]) - float(away_feats["efg_anch"]),
        "opp_efg_diff": float(home_feats["opp_efg_anch"]) - float(away_feats["opp_efg_anch"]),
        "tov_diff": float(home_feats["tov_anch"]) - float(away_feats["tov_anch"]),
        "oreb_diff": float(home_feats["oreb_anch"]) - float(away_feats["oreb_anch"]),
        "ftr_diff": float(home_feats["fta_anch"]) - float(away_feats["fta_anch"]),
        "is_home_court": is_home_court,
        "rest_diff": float(home_feats["rest_days"]) - float(away_feats["rest_days"]),
        "b2b_diff": float(home_feats["is_b2b"]) - float(away_feats["is_b2b"]),
        "tot_kenpom_sum": tot_kp,
        "tot_exp_pace": tot_exp_pace,
        "home_tot_ortg": float(home_feats["tot_ortg"]),
        "home_tot_drtg": float(home_feats["tot_drtg"]),
        "away_tot_ortg": float(away_feats["tot_ortg"]),
        "away_tot_drtg": float(away_feats["tot_drtg"]),
        "tot_efg_mean": 0.5 * (float(home_feats["efg_tot"]) + float(away_feats["efg_tot"])),
        "tot_opp_efg_mean": 0.5 * (float(home_feats["opp_efg_tot"]) + float(away_feats["opp_efg_tot"])),
        "tot_fg3a_rate_mean": 0.5 * (float(home_feats["fg3_tot"]) + float(away_feats["fg3_tot"])),
        "tot_fta_rate_mean": 0.5 * (float(home_feats["fta_tot"]) + float(away_feats["fta_tot"])),
        "tot_tov_rate_mean": 0.5 * (float(home_feats["tov_tot"]) + float(away_feats["tov_tot"])),
        "tot_oreb_pct_mean": 0.5 * (float(home_feats["oreb_tot"]) + float(away_feats["oreb_tot"])),
        "home_is_b2b": float(home_feats["is_b2b"]),
        "away_is_b2b": float(away_feats["is_b2b"]),
        "sample_maturity": maturity,
    }


def build_historical_matchup_frame(hist_df: pd.DataFrame) -> pd.DataFrame:
    """Build strictly pre-game historical game-level feature dataset."""
    panel, _, _ = compute_team_panel_with_sos(hist_df)
    if panel.empty:
        return pd.DataFrame()

    home_p = panel[panel["is_home_listed"] == 1].copy()
    away_p = panel[panel["is_home_listed"] == 0].copy()

    rename_cols = {
        "n_prev": "n_prev",
        "anch_ortg_pre": "anch_ortg",
        "anch_drtg_pre": "anch_drtg",
        "anch_pace_pre": "anch_pace",
        "tot_ortg_pre": "tot_ortg",
        "tot_drtg_pre": "tot_drtg",
        "tot_pace_pre": "tot_pace",
        "efg_anch_pre": "efg_anch",
        "opp_efg_anch_pre": "opp_efg_anch",
        "tov_anch_pre": "tov_anch",
        "oreb_anch_pre": "oreb_anch",
        "fta_anch_pre": "fta_anch",
        "efg_tot_pre": "efg_tot",
        "opp_efg_tot_pre": "opp_efg_tot",
        "fg3_tot_pre": "fg3_tot",
        "fta_tot_pre": "fta_tot",
        "tov_tot_pre": "tov_tot",
        "oreb_tot_pre": "oreb_tot",
        "rest_days_pre": "rest_days",
        "is_b2b_pre": "is_b2b",
    }

    h_sub = home_p[
        ["game_id", "season", "game_date", "tipoff_utc", "team_id", "opp_id", "is_neutral", "lg_ortg_pre", "pts_for", "pts_against", *rename_cols.keys()]
    ].rename(columns={k: f"h_{v}" for k, v in rename_cols.items()})
    h_sub = h_sub.rename(
        columns={
            "team_id": "home_team_id",
            "opp_id": "away_team_id",
            "pts_for": "target_home_pts",
            "pts_against": "target_away_pts",
        }
    )

    a_sub = away_p[["game_id", *rename_cols.keys()]].rename(
        columns={k: f"a_{v}" for k, v in rename_cols.items()}
    )

    merged = h_sub.merge(a_sub, on="game_id", how="inner")
    merged["is_home_court"] = np.where(merged["is_neutral"].astype(int) == 1, 0.0, 1.0)
    exp_anch_pace = 0.5 * (merged["h_anch_pace"] + merged["a_anch_pace"])
    h_kp = ((merged["h_anch_ortg"] + merged["a_anch_drtg"] - merged["lg_ortg_pre"]) / 100.0) * exp_anch_pace
    a_kp = ((merged["a_anch_ortg"] + merged["h_anch_drtg"] - merged["lg_ortg_pre"]) / 100.0) * exp_anch_pace

    merged["kenpom_margin"] = h_kp - a_kp
    merged["sample_maturity"] = np.minimum(np.minimum(merged["h_n_prev"], merged["a_n_prev"]).astype(float), 15.0) / 15.0
    merged["maturity_x_kenpom"] = merged["sample_maturity"] * merged["kenpom_margin"]
    merged["anch_ortg_diff"] = merged["h_anch_ortg"] - merged["a_anch_ortg"]
    merged["anch_drtg_diff"] = merged["h_anch_drtg"] - merged["a_anch_drtg"]
    merged["efg_diff"] = merged["h_efg_anch"] - merged["a_efg_anch"]
    merged["opp_efg_diff"] = merged["h_opp_efg_anch"] - merged["a_opp_efg_anch"]
    merged["tov_diff"] = merged["h_tov_anch"] - merged["a_tov_anch"]
    merged["oreb_diff"] = merged["h_oreb_anch"] - merged["a_oreb_anch"]
    merged["ftr_diff"] = merged["h_fta_anch"] - merged["a_fta_anch"]
    merged["rest_diff"] = merged["h_rest_days"] - merged["a_rest_days"]
    merged["b2b_diff"] = merged["h_is_b2b"] - merged["a_is_b2b"]

    merged["tot_exp_pace"] = 0.5 * (merged["h_tot_pace"] + merged["a_tot_pace"])
    merged["tot_kenpom_sum"] = (
        (merged["h_tot_ortg"] + merged["a_tot_drtg"] + merged["a_tot_ortg"] + merged["h_tot_drtg"] - 2.0 * merged["lg_ortg_pre"])
        / 100.0
    ) * merged["tot_exp_pace"]
    merged["home_tot_ortg"] = merged["h_tot_ortg"]
    merged["home_tot_drtg"] = merged["h_tot_drtg"]
    merged["away_tot_ortg"] = merged["a_tot_ortg"]
    merged["away_tot_drtg"] = merged["a_tot_drtg"]
    merged["tot_efg_mean"] = 0.5 * (merged["h_efg_tot"] + merged["a_efg_tot"])
    merged["tot_opp_efg_mean"] = 0.5 * (merged["h_opp_efg_tot"] + merged["a_opp_efg_tot"])
    merged["tot_fg3a_rate_mean"] = 0.5 * (merged["h_fg3_tot"] + merged["a_fg3_tot"])
    merged["tot_fta_rate_mean"] = 0.5 * (merged["h_fta_tot"] + merged["a_fta_tot"])
    merged["tot_tov_rate_mean"] = 0.5 * (merged["h_tov_tot"] + merged["a_tov_tot"])
    merged["tot_oreb_pct_mean"] = 0.5 * (merged["h_oreb_tot"] + merged["a_oreb_tot"])
    merged["home_is_b2b"] = merged["h_is_b2b"]
    merged["away_is_b2b"] = merged["a_is_b2b"]

    merged["home_n_prev"] = merged["h_n_prev"].astype(int)
    merged["away_n_prev"] = merged["a_n_prev"].astype(int)
    merged["target_total_pts"] = merged["target_home_pts"] + merged["target_away_pts"]
    merged["target_home_margin"] = merged["target_home_pts"] - merged["target_away_pts"]

    keep_cols = [
        "game_id",
        "season",
        "game_date",
        "tipoff_utc",
        "home_team_id",
        "away_team_id",
        "is_neutral",
        "home_n_prev",
        "away_n_prev",
        "target_home_pts",
        "target_away_pts",
        "target_total_pts",
        "target_home_margin",
        *MARGIN_FEATURE_COLS,
        *[c for c in TOTAL_FEATURE_COLS if c not in MARGIN_FEATURE_COLS],
    ]
    return (
        merged[keep_cols]
        .sort_values(["game_date", "tipoff_utc", "game_id"])
        .reset_index(drop=True)
    )


def build_slate_features(
    hist_df: pd.DataFrame,
    slate_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build live prediction features strictly < slate_date with identical SOS solver."""
    if slate_df.empty:
        return pd.DataFrame()

    slate_date = str(slate_df["game_date"].min())
    _, snapshots_df, league_meta = compute_team_panel_with_sos(
        hist_df, snapshot_before_date=slate_date
    )
    hist_matchups = build_historical_matchup_frame(hist_df)

    hist_by_gid: dict[str, dict[str, Any]] = {}
    if not hist_matchups.empty:
        for row in hist_matchups.to_dict(orient="records"):
            hist_by_gid[str(row["game_id"])] = row

    snap_map: dict[str, dict[str, Any]] = {}
    if not snapshots_df.empty:
        for row in snapshots_df.to_dict(orient="records"):
            snap_map[str(row["team_id"])] = row

    lg_ortg = float(league_meta["lg_ortg"])
    lg_pace = float(league_meta["lg_pace"])
    current_season = int(league_meta.get("latest_season", max(config.SEASONS.keys())))
    decay = float(config.PRIOR_SEASON_CARRYOVER_DECAY)

    def _get_live_team_feats(tid: str, game_date_str: str) -> tuple[dict[str, Any], int]:
        g_dt = date.fromisoformat(str(game_date_str)[:10])
        if tid in snap_map:
            s = snap_map[tid]
            if int(s["season"]) == current_season:
                last_dt = date.fromisoformat(s["last_game_date"])
                delta_days = (g_dt - last_dt).days
                rest_days = float(min(14, max(1, delta_days)))
                is_b2b = 1.0 if delta_days <= 1 else 0.0
                return {**s, "rest_days": rest_days, "is_b2b": is_b2b}, int(s["games_played"])
            adj_o = lg_ortg + decay * (float(s["sos_ortg_season"]) - lg_ortg)
            adj_d = lg_ortg + decay * (float(s["sos_drtg_season"]) - lg_ortg)
            adj_p = lg_pace + decay * (float(s["sos_pace_season"]) - lg_pace)
            return {
                "anch_ortg": adj_o,
                "anch_drtg": adj_d,
                "anch_pace": adj_p,
                "tot_ortg": adj_o,
                "tot_drtg": adj_d,
                "tot_pace": adj_p,
                "efg_anch": DEFAULT_EFG_PCT,
                "opp_efg_anch": DEFAULT_EFG_PCT,
                "tov_anch": DEFAULT_TOV_RATE,
                "oreb_anch": DEFAULT_OREB_PCT,
                "fta_anch": DEFAULT_FTA_RATE,
                "efg_tot": DEFAULT_EFG_PCT,
                "opp_efg_tot": DEFAULT_EFG_PCT,
                "fg3_tot": DEFAULT_FG3A_RATE,
                "fta_tot": DEFAULT_FTA_RATE,
                "tov_tot": DEFAULT_TOV_RATE,
                "oreb_tot": DEFAULT_OREB_PCT,
                "rest_days": 7.0,
                "is_b2b": 0.0,
            }, 0

        return {
            "anch_ortg": lg_ortg,
            "anch_drtg": lg_ortg,
            "anch_pace": lg_pace,
            "tot_ortg": lg_ortg,
            "tot_drtg": lg_ortg,
            "tot_pace": lg_pace,
            "efg_anch": DEFAULT_EFG_PCT,
            "opp_efg_anch": DEFAULT_EFG_PCT,
            "tov_anch": DEFAULT_TOV_RATE,
            "oreb_anch": DEFAULT_OREB_PCT,
            "fta_anch": DEFAULT_FTA_RATE,
            "efg_tot": DEFAULT_EFG_PCT,
            "opp_efg_tot": DEFAULT_EFG_PCT,
            "fg3_tot": DEFAULT_FG3A_RATE,
            "fta_tot": DEFAULT_FTA_RATE,
            "tov_tot": DEFAULT_TOV_RATE,
            "oreb_tot": DEFAULT_OREB_PCT,
            "rest_days": 7.0,
            "is_b2b": 0.0,
        }, 0

    feature_rows: list[dict[str, Any]] = []
    for row in slate_df.to_dict(orient="records"):
        gid = str(row["game_id"])
        if gid in hist_by_gid:
            h_row = hist_by_gid[gid]
            feats = {
                col: h_row[col]
                for col in set(MARGIN_FEATURE_COLS) | set(TOTAL_FEATURE_COLS)
            }
            feats["game_id"] = gid
            feats["home_games_played"] = int(h_row["home_n_prev"])
            feats["away_games_played"] = int(h_row["away_n_prev"])
            feature_rows.append(feats)
            continue

        h_feats, h_gp = _get_live_team_feats(str(row["home_team_id"]), str(row["game_date"]))
        a_feats, a_gp = _get_live_team_feats(str(row["away_team_id"]), str(row["game_date"]))
        feats = _assemble_matchup_row(
            h_feats,
            a_feats,
            is_neutral=bool(row.get("is_neutral", False)),
            lg_ortg=lg_ortg,
            h_gp=h_gp,
            a_gp=a_gp,
        )
        feats["game_id"] = gid
        feats["home_games_played"] = h_gp
        feats["away_games_played"] = a_gp
        feature_rows.append(feats)

    feat_df = pd.DataFrame(feature_rows)
    return slate_df.merge(feat_df, on="game_id", how="left")
```

### File: `models.py`
```python
"""Symmetric Margin + Totals models with Regime-Pure Nested Walk-Forward CV."""

from __future__ import annotations

import logging
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    root_mean_squared_error,
)
from sklearn.preprocessing import StandardScaler

import config
from data_fetcher import get_central_now_str
from features import (
    MARGIN_FEATURE_COLS,
    TOTAL_FEATURE_COLS,
    build_historical_matchup_frame,
)

logger = logging.getLogger(__name__)

_RIDGE_ALPHAS = np.logspace(-2.0, 4.5, 45)


class QuantBlendModel:
    """
    Configurable StandardScaler+RidgeCV / HistGradientBoostingRegressor blend
    supporting recency sample weights cleanly.
    """

    def __init__(self, ridge_weight: float = 1.0) -> None:
        self.ridge_weight = float(ridge_weight)
        self.scaler = StandardScaler()
        self.ridge = RidgeCV(alphas=_RIDGE_ALPHAS)
        self.hgbr = HistGradientBoostingRegressor(
            max_iter=200,
            max_depth=4,
            learning_rate=0.045,
            min_samples_leaf=45,
            l2_regularization=3.0,
            random_state=42,
        )

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> "QuantBlendModel":
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        X_scaled = self.scaler.fit_transform(X_arr)
        self.ridge.fit(X_scaled, y_arr, sample_weight=sample_weight)
        if self.ridge_weight < 1.0:
            self.hgbr.fit(X_arr, y_arr, sample_weight=sample_weight)
        return self

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        p_ridge = self.ridge.predict(self.scaler.transform(X_arr))
        if self.ridge_weight >= 1.0:
            return p_ridge
        p_hgbr = self.hgbr.predict(X_arr)
        return self.ridge_weight * p_ridge + (1.0 - self.ridge_weight) * p_hgbr


def apply_spread_shrinkage(
    raw_home_pts: np.ndarray | pd.Series | float,
    raw_away_pts: np.ndarray | pd.Series | float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Symmetric spread adjustment preserving exact mean total and:
        proj_home_pts - proj_away_pts == proj_home_margin == -proj_spread
    When SPREAD_SHRINKAGE_FACTOR >= 1.0, acts as an exact identity transform.
    """
    h = np.asarray(raw_home_pts, dtype=float)
    a = np.asarray(raw_away_pts, dtype=float)

    factor = float(config.SPREAD_SHRINKAGE_FACTOR)
    if factor >= 1.0:
        return h, a

    raw_margin = h - a
    abs_margin = np.abs(raw_margin)
    thresh = float(config.SPREAD_SHRINKAGE_THRESHOLD)

    excess = np.maximum(0.0, abs_margin - thresh)
    shrunk_abs = np.where(abs_margin > thresh, thresh + factor * excess, abs_margin)
    reduction = np.maximum(0.0, abs_margin - shrunk_abs)
    signed_adj = np.sign(raw_margin) * 0.5 * reduction
    return h - signed_adj, a + signed_adj


def _compute_recency_weights(dates: pd.Series) -> np.ndarray:
    dt = pd.to_datetime(dates)
    days_ago = (dt.max() - dt).dt.days.to_numpy(dtype=float)
    return np.exp(-days_ago / float(config.RECENCY_HALF_LIFE_DAYS))


def _build_regime_pure_folds(train_df: pd.DataFrame) -> list[tuple[int, str, str, str]]:
    """
    Build chronological walk-forward folds strictly within single seasons so NO
    validation fold ever spans the offseason.
    """
    seasons = sorted(train_df["season"].unique().tolist())
    folds: list[tuple[int, str, str, str]] = []
    fold_num = 1

    for s_idx, s_yr in enumerate(seasons):
        s_dates = sorted(train_df.loc[train_df["season"] == s_yr, "game_date"].unique().tolist())
        if len(s_dates) < 10:
            continue
        if s_idx == 0 and len(seasons) >= 2:
            # First season serves purely as warm-up training history
            continue
        if s_idx < len(seasons) - 1:
            # Prior complete season: evaluate second half across 4 within-season folds
            eval_slice = s_dates[len(s_dates) // 2 :]
            for chunk in np.array_split(eval_slice, 4):
                if len(chunk) > 0:
                    folds.append((fold_num, f"S{s_yr} Late", str(chunk[0]), str(chunk[-1])))
                    fold_num += 1
        else:
            # Active season: evaluate in 1 or 2 regime-pure early/mid-season folds
            n_sub = 2 if len(s_dates) >= 60 else 1
            for chunk in np.array_split(s_dates, n_sub):
                if len(chunk) > 0:
                    folds.append((fold_num, f"S{s_yr} Active", str(chunk[0]), str(chunk[-1])))
                    fold_num += 1

    # Fallback if only 1 season exists
    if not folds:
        all_dates = sorted(train_df["game_date"].unique().tolist())
        eval_slice = all_dates[max(10, len(all_dates) // 2) :]
        for idx, chunk in enumerate(np.array_split(eval_slice, 4), start=1):
            if len(chunk) > 0:
                folds.append((idx, "SingleSeason", str(chunk[0]), str(chunk[-1])))
    return folds


def _evaluate_nested_walk_forward(train_df: pd.DataFrame) -> dict[str, Any]:
    """
    Regime-pure nested walk-forward CV:
    - Outer fold k evaluates strictly on games after prior folds (< f_start).
    - Inner history (< f_start) picks blend vs Ridge using a strict >= 0.05 MAE hurdle.
    - Reports both pure Ridge (w=1.0) and nested-selected side by side.
    """
    folds = _build_regime_pure_folds(train_df)
    weight_grid = (1.0, 0.70, 0.55)

    ridge_m_preds, ridge_t_preds = [], []
    nested_m_preds, nested_t_preds = [], []
    actual_margins, actual_totals = [], []
    hist_m_by_w: dict[float, list[np.ndarray]] = {w: [] for w in weight_grid}
    hist_t_by_w: dict[float, list[np.ndarray]] = {w: [] for w in weight_grid}
    hist_m_true: list[np.ndarray] = []
    hist_t_true: list[np.ndarray] = []

    fold_summaries: list[dict[str, Any]] = []

    for f_idx, regime_lbl, f_start, f_end in folds:
        f_tr = train_df[train_df["game_date"] < f_start]
        f_val = train_df[(train_df["game_date"] >= f_start) & (train_df["game_date"] <= f_end)]
        if len(f_tr) < 120 or len(f_val) == 0:
            continue

        # Inner selection strictly from ALREADY completed prior outer folds (zero leakage)
        w_m_inner = 1.0
        w_t_inner = 1.0
        if hist_m_true:
            y_prior_m = np.concatenate(hist_m_true)
            y_prior_t = np.concatenate(hist_t_true)
            mae_prior_m = {w: float(mean_absolute_error(y_prior_m, np.concatenate(hist_m_by_w[w]))) for w in weight_grid}
            mae_prior_t = {w: float(mean_absolute_error(y_prior_t, np.concatenate(hist_t_by_w[w]))) for w in weight_grid}
            best_m = min(weight_grid, key=lambda w: mae_prior_m[w])
            best_t = min(weight_grid, key=lambda w: mae_prior_t[w])
            if mae_prior_m[best_m] <= mae_prior_m[1.0] - 0.05:
                w_m_inner = best_m
            if mae_prior_t[best_t] <= mae_prior_t[1.0] - 0.05:
                w_t_inner = best_t

        sw = _compute_recency_weights(f_tr["game_date"])
        X_tr_m, y_tr_m = f_tr[MARGIN_FEATURE_COLS].to_numpy(float), f_tr["target_home_margin"].to_numpy(float)
        X_val_m, y_val_m = f_val[MARGIN_FEATURE_COLS].to_numpy(float), f_val["target_home_margin"].to_numpy(float)

        X_tr_t, y_tr_t = f_tr[TOTAL_FEATURE_COLS].to_numpy(float), f_tr["target_total_pts"].to_numpy(float)
        X_val_t, y_val_t = f_val[TOTAL_FEATURE_COLS].to_numpy(float), f_val["target_total_pts"].to_numpy(float)

        scaler_m = StandardScaler().fit(X_tr_m)
        ridge_m = RidgeCV(alphas=_RIDGE_ALPHAS).fit(scaler_m.transform(X_tr_m), y_tr_m, sample_weight=sw)
        hgbr_m = HistGradientBoostingRegressor(
            max_iter=200, max_depth=4, learning_rate=0.045, min_samples_leaf=45, l2_regularization=3.0, random_state=42
        ).fit(X_tr_m, y_tr_m, sample_weight=sw)
        pm_r = ridge_m.predict(scaler_m.transform(X_val_m))
        pm_h = hgbr_m.predict(X_val_m)

        scaler_t = StandardScaler().fit(X_tr_t)
        ridge_t = RidgeCV(alphas=_RIDGE_ALPHAS).fit(scaler_t.transform(X_tr_t), y_tr_t, sample_weight=sw)
        hgbr_t = HistGradientBoostingRegressor(
            max_iter=200, max_depth=4, learning_rate=0.045, min_samples_leaf=45, l2_regularization=3.0, random_state=42
        ).fit(X_tr_t, y_tr_t, sample_weight=sw)
        pt_r = ridge_t.predict(scaler_t.transform(X_val_t))
        pt_h = hgbr_t.predict(X_val_t)

        pm_nested = w_m_inner * pm_r + (1.0 - w_m_inner) * pm_h
        pt_nested = w_t_inner * pt_r + (1.0 - w_t_inner) * pt_h

        ridge_m_preds.append(pm_r)
        ridge_t_preds.append(pt_r)
        nested_m_preds.append(pm_nested)
        nested_t_preds.append(pt_nested)
        actual_margins.append(y_val_m)
        actual_totals.append(y_val_t)

        for w in weight_grid:
            hist_m_by_w[w].append(w * pm_r + (1.0 - w) * pm_h)
            hist_t_by_w[w].append(w * pt_r + (1.0 - w) * pt_h)
        hist_m_true.append(y_val_m)
        hist_t_true.append(y_val_t)

        fold_summaries.append(
            {
                "fold": f_idx,
                "regime": regime_lbl,
                "start_date": f_start,
                "end_date": f_end,
                "n_train": int(len(f_tr)),
                "n_val": int(len(f_val)),
                "inner_w_m": w_m_inner,
                "inner_w_t": w_t_inner,
                "ridge_spread_mae": round(float(mean_absolute_error(y_val_m, pm_r)), 2),
                "nested_spread_mae": round(float(mean_absolute_error(y_val_m, pm_nested)), 2),
                "ridge_total_mae": round(float(mean_absolute_error(y_val_t, pt_r)), 2),
                "nested_total_mae": round(float(mean_absolute_error(y_val_t, pt_nested)), 2),
            }
        )

    y_m_all = np.concatenate(actual_margins)
    y_t_all = np.concatenate(actual_totals)

    pm_ridge_all = np.concatenate(ridge_m_preds)
    pt_ridge_all = np.concatenate(ridge_t_preds)
    pm_nested_all = np.concatenate(nested_m_preds)
    pt_nested_all = np.concatenate(nested_t_preds)

    ridge_s_mae = float(mean_absolute_error(y_m_all, pm_ridge_all))
    nested_s_mae = float(mean_absolute_error(y_m_all, pm_nested_all))
    ridge_t_mae = float(mean_absolute_error(y_t_all, pt_ridge_all))
    nested_t_mae = float(mean_absolute_error(y_t_all, pt_nested_all))

    # Production weight chosen strictly if nested blend beats Ridge by >= 0.05 MAE
    prod_w_m = 1.0
    if nested_s_mae <= ridge_s_mae - 0.05 and fold_summaries:
        prod_w_m = float(fold_summaries[-1]["inner_w_m"])

    prod_w_t = 1.0
    if nested_t_mae <= ridge_t_mae - 0.05 and fold_summaries:
        prod_w_t = float(fold_summaries[-1]["inner_w_t"])

    eval_pm = pm_nested_all if prod_w_m < 1.0 else pm_ridge_all
    eval_pt = pt_nested_all if prod_w_t < 1.0 else pt_ridge_all

    # Separate residual mean and residual std (plus raw unclipped RMSE)
    m_resid = y_m_all - eval_pm
    t_resid = y_t_all - eval_pt

    m_resid_mean = float(np.mean(m_resid))
    m_resid_std = float(np.std(m_resid, ddof=1))
    m_rmse_raw = float(root_mean_squared_error(y_m_all, eval_pm))
    spread_sigma = float(np.clip(m_resid_std, 8.5, 14.5))

    t_resid_mean = float(np.mean(t_resid))
    t_resid_std = float(np.std(t_resid, ddof=1))
    t_rmse_raw = float(root_mean_squared_error(y_t_all, eval_pt))
    total_sigma = float(np.clip(t_resid_std, 10.0, 17.5))

    non_tie = y_m_all != 0.0
    y_bin = (y_m_all[non_tie] > 0.0).astype(int)
    p_win = np.clip(norm.cdf((eval_pm[non_tie] + m_resid_mean) / m_resid_std), 0.01, 0.99)
    winner_acc = float(np.mean((eval_pm[non_tie] > 0.0) == (y_m_all[non_tie] > 0.0)))
    oos_log_loss = float(log_loss(y_bin, p_win, labels=[0, 1]))
    oos_brier = float(brier_score_loss(y_bin, p_win))

    return {
        "best_margin_ridge_weight": float(prod_w_m),
        "best_total_ridge_weight": float(prod_w_t),
        "spread_resid_mean": round(m_resid_mean, 4),
        "spread_resid_std": round(m_resid_std, 4),
        "spread_rmse_raw": round(m_rmse_raw, 4),
        "spread_sigma": round(spread_sigma, 4),
        "total_resid_mean": round(t_resid_mean, 4),
        "total_resid_std": round(t_resid_std, 4),
        "total_rmse_raw": round(t_rmse_raw, 4),
        "total_sigma": round(total_sigma, 4),
        "cv_metrics": {
            "n_oos_games": int(len(y_m_all)),
            "val_start_date": fold_summaries[0]["start_date"],
            "val_end_date": fold_summaries[-1]["end_date"],
            "spread_mae": round(float(mean_absolute_error(y_m_all, eval_pm)), 2),
            "ridge_only_spread_mae": round(ridge_s_mae, 2),
            "nested_spread_mae": round(nested_s_mae, 2),
            "total_mae": round(float(mean_absolute_error(y_t_all, eval_pt)), 2),
            "ridge_only_total_mae": round(ridge_t_mae, 2),
            "nested_total_mae": round(nested_t_mae, 2),
            "winner_acc": round(winner_acc, 4),
            "log_loss": round(oos_log_loss, 4),
            "brier_score": round(oos_brier, 4),
        },
        "cv_folds": fold_summaries,
    }


def train_and_evaluate_models(hist_df: pd.DataFrame) -> dict[str, Any]:
    """
    Evaluate regime-pure nested walk-forward CV, select optimal Ridge vs Blend
    weights strictly by OOS improvement, and refit on all completed D-I games.
    """
    config.ensure_directories()
    matchups = build_historical_matchup_frame(hist_df)
    if matchups.empty:
        raise ValueError("Cannot train models: historical matchup dataset is empty.")

    train_df = matchups[
        (matchups["home_n_prev"] >= config.MIN_TRAINING_GAMES_PLAYED)
        & (matchups["away_n_prev"] >= config.MIN_TRAINING_GAMES_PLAYED)
    ].copy()

    required_cols = list(
        set(MARGIN_FEATURE_COLS)
        | set(TOTAL_FEATURE_COLS)
        | {"target_home_pts", "target_away_pts", "target_total_pts", "target_home_margin"}
    )
    train_df = train_df.dropna(subset=required_cols).sort_values(
        ["game_date", "tipoff_utc", "game_id"]
    ).reset_index(drop=True)

    if len(train_df) < 150:
        raise ValueError(f"Insufficient completed training games ({len(train_df)} rows).")

    cv_info = _evaluate_nested_walk_forward(train_df)
    w_m = cv_info["best_margin_ridge_weight"]
    w_t = cv_info["best_total_ridge_weight"]

    full_weights = _compute_recency_weights(train_df["game_date"])
    model_margin = QuantBlendModel(ridge_weight=w_m).fit(
        train_df[MARGIN_FEATURE_COLS], train_df["target_home_margin"], sample_weight=full_weights
    )
    model_total = QuantBlendModel(ridge_weight=w_t).fit(
        train_df[TOTAL_FEATURE_COLS], train_df["target_total_pts"], sample_weight=full_weights
    )

    meta: dict[str, Any] = {
        "model_version": config.MODEL_VERSION,
        "n_train_games": int(len(train_df)),
        "latest_game_date": str(train_df["game_date"].max()),
        "trained_at_ct": get_central_now_str(),
        "margin_feature_cols": MARGIN_FEATURE_COLS,
        "total_feature_cols": TOTAL_FEATURE_COLS,
        "margin_ridge_weight": w_m,
        "total_ridge_weight": w_t,
        "spread_resid_mean": cv_info["spread_resid_mean"],
        "spread_resid_std": cv_info["spread_resid_std"],
        "spread_rmse_raw": cv_info["spread_rmse_raw"],
        "spread_sigma": cv_info["spread_sigma"],
        "total_resid_mean": cv_info["total_resid_mean"],
        "total_resid_std": cv_info["total_resid_std"],
        "total_rmse_raw": cv_info["total_rmse_raw"],
        "total_sigma": cv_info["total_sigma"],
        "cv_metrics": cv_info["cv_metrics"],
        "cv_folds": cv_info["cv_folds"],
        "ridge_alpha_grid": {
            "min_alpha": float(_RIDGE_ALPHAS[0]),
            "max_alpha": float(_RIDGE_ALPHAS[-1]),
            "n_grid": int(len(_RIDGE_ALPHAS)),
            "margin": round(float(model_margin.ridge.alpha_), 4),
            "total": round(float(model_total.ridge.alpha_), 4),
        },
    }

    joblib.dump(model_margin, config.MODEL_MARGIN_FILE)
    joblib.dump(model_total, config.MODEL_TOTAL_FILE)
    joblib.dump(meta, config.MODEL_META_FILE)

    cvm = cv_info["cv_metrics"]
    logger.info(
        "Trained CBB (%s) on %d games | Nested OOS Spread MAE=%.2f (w=%.2f, resid_std=%.2f) | Total MAE=%.2f (w=%.2f) | SU=%.1f%% | LogLoss=%.4f",
        config.MODEL_VERSION,
        len(train_df),
        cvm["spread_mae"],
        w_m,
        cv_info["spread_resid_std"],
        cvm["total_mae"],
        w_t,
        cvm["winner_acc"] * 100.0,
        cvm["log_loss"],
    )
    return meta


def load_models() -> tuple[QuantBlendModel, QuantBlendModel, dict[str, Any]]:
    """Load persisted symmetric Margin model, Dedicated Total model, and metadata."""
    model_margin = joblib.load(config.MODEL_MARGIN_FILE)
    model_total = joblib.load(config.MODEL_TOTAL_FILE)
    meta = joblib.load(config.MODEL_META_FILE)
    return model_margin, model_total, meta


def models_need_retrain(hist_df: pd.DataFrame) -> bool:
    """Return True if artifacts missing, model version upgraded, or new games exist."""
    required = (
        config.MODEL_MARGIN_FILE,
        config.MODEL_TOTAL_FILE,
        config.MODEL_META_FILE,
    )
    if any(not p.exists() for p in required):
        return True
    try:
        meta = joblib.load(config.MODEL_META_FILE)
        if str(meta.get("model_version", "")) != str(config.MODEL_VERSION):
            return True
        latest_hist = str(hist_df["game_date"].max()) if not hist_df.empty else ""
        return str(latest_hist) > str(meta.get("latest_game_date", ""))
    except Exception:
        return True
```

### File: `predict.py`
```python
"""Live slate predictions, OOD cold-start guard, strict de-correlation & guard audit."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

import config
from data_fetcher import safe_float
from features import MARGIN_FEATURE_COLS, TOTAL_FEATURE_COLS, build_slate_features
from models import apply_spread_shrinkage, load_models

logger = logging.getLogger(__name__)


# ==============================================================================
# 1. ODDS & PROBABILITY CONVERSIONS
# ==============================================================================
def american_to_implied_prob(odds: int | float | None) -> float | None:
    """Convert American odds to implied break-even probability."""
    if odds is None or pd.isna(odds):
        return None
    val = float(odds)
    if abs(val) < config.MIN_AMERICAN_ODDS_ABS:
        return None
    if val < 0:
        return abs(val) / (abs(val) + 100.0)
    return 100.0 / (val + 100.0)


def american_to_profit_per_unit(odds: int | float | None) -> float:
    """Convert American odds into net profit per 1.0 unit risked on a win."""
    if odds is None or pd.isna(odds) or abs(float(odds)) < config.MIN_AMERICAN_ODDS_ABS:
        val = float(config.DEFAULT_JUICE)
    else:
        val = float(odds)
    if val < 0:
        return 100.0 / abs(val)
    return val / 100.0


def _clean_opt_float(val: Any) -> float | None:
    if val is None or pd.isna(val):
        return None
    return float(val)


def _clean_opt_int(val: Any) -> int | None:
    if val is None or pd.isna(val):
        return None
    v = int(round(float(val)))
    return v if abs(v) >= config.MIN_AMERICAN_ODDS_ABS else None


# ==============================================================================
# 2. STICKY PRE-GAME LINE PERSISTENCE
# ==============================================================================
def _load_existing_log_map() -> dict[str, dict[str, Any]]:
    if not config.PROJECTIONS_LOG_FILE.exists():
        return {}
    try:
        log_df = pd.read_csv(config.PROJECTIONS_LOG_FILE, dtype={"game_id": str})
        if log_df.empty:
            return {}
        return {str(r["game_id"]): r for r in log_df.to_dict(orient="records")}
    except Exception:
        return {}


def apply_sticky_pregame_lines(slate_df: pd.DataFrame) -> pd.DataFrame:
    """Preserve pre-game book lines so post-tip-off runs never overwrite lines to N/A."""
    if slate_df.empty:
        return slate_df

    log_map = _load_existing_log_map()
    if not log_map:
        return slate_df

    df = slate_df.copy()
    odds_cols = (
        "book_spread",
        "book_total",
        "home_spread_juice",
        "away_spread_juice",
        "over_juice",
        "under_juice",
        "home_ml",
        "away_ml",
        "odds_provider",
    )

    for idx, row in df.iterrows():
        gid = str(row["game_id"])
        prev = log_map.get(gid)
        if not prev:
            continue

        state = str(row.get("game_state", "pre")).lower()
        for col in odds_cols:
            prev_val = prev.get(col)
            if prev_val is None or pd.isna(prev_val) or str(prev_val).strip() == "":
                continue
            cur_val = row.get(col)
            cur_missing = cur_val is None or pd.isna(cur_val) or str(cur_val).strip() == ""
            if state != "pre" or cur_missing:
                df.at[idx, col] = prev_val

    return df


# ==============================================================================
# 3. INJURY IMPACT AGGREGATION
# ==============================================================================
def _aggregate_team_injury_impacts(
    inj_df: pd.DataFrame,
) -> tuple[dict[str, float], dict[str, list[str]]]:
    """Summarize capped injury point impact and human-readable notes per team_id."""
    if inj_df is None or inj_df.empty:
        return {}, {}

    impacts: dict[str, float] = {}
    notes: dict[str, list[str]] = {}

    for tid, grp in inj_df.groupby("team_id"):
        tid_str = str(tid)
        active_rows = grp[~grp["is_ghost"]]
        tot_imp = min(
            float(config.INJURY_MAX_GAME_IMPACT_PTS),
            float(active_rows["impact_pts"].sum()) if not active_rows.empty else 0.0,
        )
        impacts[tid_str] = round(tot_imp, 2)

        team_notes: list[str] = []
        for r in grp.to_dict(orient="records"):
            name = r.get("athlete_name") or "Player"
            status = r.get("status_clean") or r.get("status") or "Out"
            if r.get("is_ghost"):
                team_notes.append(f"{name} ({status}, 0m/14d baked in)")
            else:
                imp = float(r.get("impact_pts") or 0.0)
                if imp >= 0.3:
                    team_notes.append(f"{name} ({status}, -{imp:.1f}p)")
                else:
                    team_notes.append(f"{name} ({status})")
        notes[tid_str] = team_notes

    return impacts, notes


# ==============================================================================
# 4. AUTOMATED RUNTIME GUARD AUDIT
# ==============================================================================
def audit_active_picks(pred_df: pd.DataFrame) -> None:
    """
    Scan every active pre-game signal and raise RuntimeError if any risk guard
    is ever violated in production.
    """
    if pred_df.empty:
        return

    violations: list[str] = []
    pre_active = pred_df[
        (pred_df["game_state"].astype(str).str.lower() == "pre")
        & (pred_df["has_active_pick"] == True)  # noqa: E712
    ]

    for row in pre_active.to_dict(orient="records"):
        gid = str(row["game_id"])
        h_gp = int(row.get("home_games_played", 0))
        a_gp = int(row.get("away_games_played", 0))
        if h_gp < config.MIN_TRAINING_GAMES_PLAYED or a_gp < config.MIN_TRAINING_GAMES_PLAYED:
            violations.append(f"{gid}: OOD games_played ({h_gp}, {a_gp}) < {config.MIN_TRAINING_GAMES_PLAYED}")

        s_side = str(row.get("spread_pick_side") or "PASS")
        if s_side != "PASS":
            b_sp = float(row.get("book_spread"))
            s_edge = float(row.get("spread_edge_pts") or 0.0)
            if abs(b_sp) > config.MAX_ACTIVE_BOOK_SPREAD:
                violations.append(f"{gid}: |book_spread|={abs(b_sp)} > {config.MAX_ACTIVE_BOOK_SPREAD}")
            if s_edge > config.SPREAD_MAX_SANE_EDGE:
                violations.append(f"{gid}: spread_edge={s_edge} > {config.SPREAD_MAX_SANE_EDGE}")

        t_side = str(row.get("total_pick_side") or "PASS")
        if t_side != "PASS":
            t_edge = float(row.get("total_edge_pts") or 0.0)
            if t_edge > config.TOTAL_MAX_SANE_EDGE:
                violations.append(f"{gid}: total_edge={t_edge} > {config.TOTAL_MAX_SANE_EDGE}")

        m_side = str(row.get("ml_pick_side") or "PASS")
        if m_side != "PASS":
            m_odds = int(row.get("ml_pick_odds"))
            m_prob = float(row.get("ml_model_prob") or 0.0) / 100.0
            if m_odds < config.ML_MAX_CHALK_ODDS:
                violations.append(f"{gid}: ml_odds={m_odds} < {config.ML_MAX_CHALK_ODDS}")
            if m_prob < config.ML_MIN_WIN_PROB:
                violations.append(f"{gid}: ml_prob={m_prob:.3f} < {config.ML_MIN_WIN_PROB}")
            if s_side == m_side:
                violations.append(f"{gid}: correlated same-side spread+ML ({s_side})")

    if violations:
        raise RuntimeError("Production guard audit failed: " + " | ".join(violations))


# ==============================================================================
# 5. SLATE INFERENCE & CONDITIONAL MARKET-CALIBRATED SIGNALS
# ==============================================================================
def generate_slate_predictions(
    hist_df: pd.DataFrame,
    slate_df: pd.DataFrame,
    inj_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Generate symmetric Margin, Dedicated Totals, and strictly de-correlated
    market-blended +EV signals with OOD cold-start protection.
    """
    if slate_df.empty:
        return pd.DataFrame()

    sticky_slate = apply_sticky_pregame_lines(slate_df)
    feat_df = build_slate_features(hist_df, sticky_slate)
    model_margin, model_total, meta = load_models()

    base_spread_std = float(meta.get("spread_resid_std", meta.get("spread_sigma", config.DEFAULT_SPREAD_SIGMA)))
    spread_resid_mean = float(meta.get("spread_resid_mean", 0.0))
    base_total_std = float(meta.get("total_resid_std", meta.get("total_sigma", config.DEFAULT_TOTAL_SIGMA)))
    team_impacts, team_inj_notes = _aggregate_team_injury_impacts(
        inj_df if inj_df is not None else pd.DataFrame()
    )

    raw_margin = model_margin.predict(feat_df[MARGIN_FEATURE_COLS])
    raw_total = model_total.predict(feat_df[TOTAL_FEATURE_COLS])

    h_inj_vec = np.array([team_impacts.get(str(t), 0.0) for t in feat_df["home_team_id"]], dtype=float)
    a_inj_vec = np.array([team_impacts.get(str(t), 0.0) for t in feat_df["away_team_id"]], dtype=float)

    adj_margin = raw_margin - h_inj_vec + a_inj_vec
    adj_total = raw_total - (float(config.INJURY_TOTAL_MULT) * (h_inj_vec + a_inj_vec))

    raw_home = 0.5 * (adj_total + adj_margin)
    raw_away = 0.5 * (adj_total - adj_margin)
    proj_home_vec, proj_away_vec = apply_spread_shrinkage(raw_home, raw_away)

    maturity_vec = feat_df.get("sample_maturity", pd.Series(0.5, index=feat_df.index)).fillna(0.5).to_numpy(float)

    log_map = _load_existing_log_map()
    frozen_fields = (
        "proj_home_pts",
        "proj_away_pts",
        "proj_home_margin",
        "proj_spread",
        "proj_total_pts",
        "home_win_prob",
        "away_win_prob",
        "spread_pick_side",
        "spread_pick_team",
        "spread_pick_line",
        "spread_pick_juice",
        "spread_edge_pts",
        "is_sweet_spot",
        "total_pick_side",
        "total_pick_line",
        "total_pick_juice",
        "total_edge_pts",
        "ml_pick_side",
        "ml_pick_team",
        "ml_pick_odds",
        "ml_edge_pct",
        "ml_model_prob",
    )

    ml_skip_counts = {
        "missing_odds": 0,
        "ood_early": 0,
        "chalk_guard": 0,
        "prob_guard": 0,
        "decorr_guard": 0,
        "edge_below_thresh": 0,
    }
    ml_picked_count = 0

    out_rows: list[dict[str, Any]] = []
    for idx, row in feat_df.iterrows():
        gid = str(row["game_id"])
        state = str(row.get("game_state", "pre")).lower()
        prev_logged = log_map.get(gid)

        h_name = str(row["home_team_name"])
        a_name = str(row["away_team_name"])
        h_id = str(row["home_team_id"])
        a_id = str(row["away_team_id"])
        h_gp = int(row.get("home_games_played", 0))
        a_gp = int(row.get("away_games_played", 0))

        h_notes = team_inj_notes.get(h_id, [])
        a_notes = team_inj_notes.get(a_id, [])
        inj_note_parts = []
        if a_notes:
            inj_note_parts.append(f"{a_name}: {', '.join(a_notes)}")
        if h_notes:
            inj_note_parts.append(f"{h_name}: {', '.join(h_notes)}")
        inj_summary = " | ".join(inj_note_parts)

        # Freeze pre-game projection & picks once game starts/finishes
        if state != "pre" and prev_logged and pd.notna(prev_logged.get("proj_home_pts")):
            frozen = {
                "game_id": gid,
                "model_version": str(prev_logged.get("model_version") or config.MODEL_VERSION),
                "season": int(row.get("season") or 0),
                "game_date": str(row["game_date"]),
                "tipoff_utc": str(row.get("tipoff_utc") or ""),
                "tipoff_ct": str(row.get("tipoff_ct") or "TBD"),
                "game_state": state,
                "completed": bool(row.get("completed", False)),
                "is_neutral": bool(row.get("is_neutral", False)),
                "home_team_id": h_id,
                "home_team_name": h_name,
                "away_team_id": a_id,
                "away_team_name": a_name,
                "home_pts": row.get("home_pts"),
                "away_pts": row.get("away_pts"),
                "home_games_played": h_gp,
                "away_games_played": a_gp,
                "book_spread": _clean_opt_float(prev_logged.get("book_spread")),
                "book_total": _clean_opt_float(prev_logged.get("book_total")),
                "home_spread_juice": _clean_opt_int(prev_logged.get("home_spread_juice")),
                "away_spread_juice": _clean_opt_int(prev_logged.get("away_spread_juice")),
                "over_juice": _clean_opt_int(prev_logged.get("over_juice")),
                "under_juice": _clean_opt_int(prev_logged.get("under_juice")),
                "home_ml": _clean_opt_int(prev_logged.get("home_ml")),
                "away_ml": _clean_opt_int(prev_logged.get("away_ml")),
                "odds_provider": prev_logged.get("odds_provider") or row.get("odds_provider"),
                "lines_captured": bool(prev_logged.get("lines_captured", True)),
                "home_inj_impact": float(h_inj_vec[idx]),
                "away_inj_impact": float(a_inj_vec[idx]),
                "injury_notes": inj_summary or str(prev_logged.get("injury_notes") or ""),
                "filter_note": "",
            }
            for f in frozen_fields:
                frozen[f] = prev_logged.get(f)
            frozen["has_active_pick"] = (
                str(frozen.get("spread_pick_side", "PASS")) != "PASS"
                or str(frozen.get("total_pick_side", "PASS")) != "PASS"
                or str(frozen.get("ml_pick_side", "PASS")) != "PASS"
            )
            frozen["max_edge_score"] = _compute_edge_sort_score(frozen)
            out_rows.append(frozen)
            continue

        p_home = round(float(proj_home_vec[idx]), 2)
        p_away = round(float(proj_away_vec[idx]), 2)
        p_margin = round(p_home - p_away, 2)
        p_spread = round(-p_margin, 2)
        p_total = round(float(adj_total[idx]), 2)

        mat = float(np.clip(maturity_vec[idx], 0.0, 1.0))
        eff_spread_std = float(np.clip(base_spread_std * (1.0 + 0.16 * (1.0 - mat)), 8.5, 16.5))
        eff_total_std = float(np.clip(base_total_std * (1.0 + 0.12 * (1.0 - mat)), 10.0, 19.5))

        min_spread_edge = max(config.SPREAD_EDGE_THRESHOLD, config.SPREAD_EDGE_SIGMA_MULT * eff_spread_std)
        min_total_edge = max(config.TOTAL_EDGE_THRESHOLD, config.TOTAL_EDGE_SIGMA_MULT * eff_total_std)

        raw_h_prob = float(np.clip(norm.cdf((p_margin + spread_resid_mean) / eff_spread_std), 0.01, 0.99))
        raw_a_prob = float(1.0 - raw_h_prob)

        book_spread = _clean_opt_float(row.get("book_spread"))
        book_total = _clean_opt_float(row.get("book_total"))
        h_s_juice = _clean_opt_int(row.get("home_spread_juice"))
        a_s_juice = _clean_opt_int(row.get("away_spread_juice"))
        o_juice = _clean_opt_int(row.get("over_juice"))
        u_juice = _clean_opt_int(row.get("under_juice"))
        h_ml = _clean_opt_int(row.get("home_ml"))
        a_ml = _clean_opt_int(row.get("away_ml"))
        lines_captured = bool(
            (book_spread is not None) or (book_total is not None) or (h_ml is not None and a_ml is not None)
        )

        filter_reasons: list[str] = []
        is_ood_early = (
            h_gp < config.MIN_TRAINING_GAMES_PLAYED or a_gp < config.MIN_TRAINING_GAMES_PLAYED
        )
        if is_ood_early:
            filter_reasons.append(f"OOD (<{config.MIN_TRAINING_GAMES_PLAYED}g)")

        # --- 1. Spread Play ---
        spread_pick_side = "PASS"
        spread_pick_team = ""
        spread_pick_line = None
        spread_pick_juice = None
        spread_edge_pts = 0.0
        is_sweet_spot = False

        if not is_ood_early and book_spread is not None:
            home_cover_edge = p_margin + book_spread
            best_edge = abs(home_cover_edge)
            if abs(book_spread) > config.MAX_ACTIVE_BOOK_SPREAD:
                if best_edge >= min_spread_edge:
                    filter_reasons.append(f"Buy-Game (>{config.MAX_ACTIVE_BOOK_SPREAD:.0f}pt)")
            elif best_edge > config.SPREAD_MAX_SANE_EDGE:
                filter_reasons.append(f"Divergence (>{config.SPREAD_MAX_SANE_EDGE:.1f}pt)")
            elif best_edge >= min_spread_edge:
                spread_edge_pts = round(best_edge, 2)
                if home_cover_edge > 0:
                    spread_pick_side = "HOME"
                    spread_pick_team = h_name
                    spread_pick_line = round(book_spread, 1)
                    spread_pick_juice = h_s_juice if h_s_juice is not None else config.DEFAULT_JUICE
                else:
                    spread_pick_side = "AWAY"
                    spread_pick_team = a_name
                    spread_pick_line = round(-book_spread, 1)
                    spread_pick_juice = a_s_juice if a_s_juice is not None else config.DEFAULT_JUICE
                is_sweet_spot = (
                    config.SWEET_SPOT_EDGE_MIN <= spread_edge_pts <= config.SWEET_SPOT_EDGE_MAX
                    and abs(book_spread) <= config.SWEET_SPOT_MAX_BOOK_SPREAD
                )

        # --- 2. Dedicated Totals Play ---
        total_pick_side = "PASS"
        total_pick_line = None
        total_pick_juice = None
        total_edge_pts = 0.0

        if not is_ood_early and book_total is not None:
            tot_diff = p_total - book_total
            abs_tot_diff = abs(tot_diff)
            if abs_tot_diff > config.TOTAL_MAX_SANE_EDGE:
                filter_reasons.append(f"Total Gap (>{config.TOTAL_MAX_SANE_EDGE:.0f}pt)")
            elif abs_tot_diff >= min_total_edge:
                total_edge_pts = round(abs_tot_diff, 2)
                total_pick_line = round(book_total, 1)
                if tot_diff > 0:
                    total_pick_side = "OVER"
                    total_pick_juice = o_juice if o_juice is not None else config.DEFAULT_JUICE
                else:
                    total_pick_side = "UNDER"
                    total_pick_juice = u_juice if u_juice is not None else config.DEFAULT_JUICE

        # --- 3. Strict De-Correlated Market-Blended +EV Moneyline ---
        imp_h = american_to_implied_prob(h_ml)
        imp_a = american_to_implied_prob(a_ml)
        if imp_h is not None and imp_a is not None and (imp_h + imp_a) > 0.0:
            novig_h = imp_h / (imp_h + imp_a)
            novig_a = imp_a / (imp_h + imp_a)
            blend_h = (config.ML_MODEL_BLEND_WEIGHT * raw_h_prob) + (config.ML_MARKET_BLEND_WEIGHT * novig_h)
            blend_a = (config.ML_MODEL_BLEND_WEIGHT * raw_a_prob) + (config.ML_MARKET_BLEND_WEIGHT * novig_a)
        else:
            blend_h = raw_h_prob
            blend_a = raw_a_prob

        ml_pick_side = "PASS"
        ml_pick_team = ""
        ml_pick_odds = None
        ml_edge_pct = 0.0
        ml_model_prob = None

        if is_ood_early:
            ml_skip_counts["ood_early"] += 1
        elif imp_h is None or imp_a is None:
            ml_skip_counts["missing_odds"] += 1
        else:
            ml_candidates: list[tuple[float, str, str, int, float]] = []
            for side_lbl, team_lbl, ml_odds_val, imp_val, blend_p in (
                ("HOME", h_name, h_ml, imp_h, blend_h),
                ("AWAY", a_name, a_ml, imp_a, blend_a),
            ):
                if ml_odds_val is None or imp_val is None:
                    continue
                if spread_pick_side == side_lbl:
                    ml_skip_counts["decorr_guard"] += 1
                    continue
                if ml_odds_val < config.ML_MAX_CHALK_ODDS:
                    ml_skip_counts["chalk_guard"] += 1
                    continue
                if blend_p < config.ML_MIN_WIN_PROB:
                    ml_skip_counts["prob_guard"] += 1
                    continue
                edge_ev = blend_p - imp_val
                if edge_ev >= config.ML_EDGE_THRESHOLD:
                    ml_candidates.append((edge_ev, side_lbl, team_lbl, ml_odds_val, blend_p))
                else:
                    ml_skip_counts["edge_below_thresh"] += 1

            if ml_candidates:
                ml_candidates.sort(key=lambda x: x[0], reverse=True)
                best_ml_edge, ml_pick_side, ml_pick_team, ml_pick_odds, ml_blend_p = ml_candidates[0]
                ml_edge_pct = round(best_ml_edge * 100.0, 2)
                ml_model_prob = round(ml_blend_p * 100.0, 1)
                ml_picked_count += 1

        rec = {
            "game_id": gid,
            "model_version": config.MODEL_VERSION,
            "season": int(row.get("season") or 0),
            "game_date": str(row["game_date"]),
            "tipoff_utc": str(row.get("tipoff_utc") or ""),
            "tipoff_ct": str(row.get("tipoff_ct") or "TBD"),
            "game_state": state,
            "completed": bool(row.get("completed", False)),
            "is_neutral": bool(row.get("is_neutral", False)),
            "home_team_id": h_id,
            "home_team_name": h_name,
            "away_team_id": a_id,
            "away_team_name": a_name,
            "home_pts": row.get("home_pts"),
            "away_pts": row.get("away_pts"),
            "home_games_played": h_gp,
            "away_games_played": a_gp,
            "book_spread": book_spread,
            "book_total": book_total,
            "home_spread_juice": h_s_juice,
            "away_spread_juice": a_s_juice,
            "over_juice": o_juice,
            "under_juice": u_juice,
            "home_ml": h_ml,
            "away_ml": a_ml,
            "odds_provider": row.get("odds_provider") or "",
            "lines_captured": lines_captured,
            "home_inj_impact": float(h_inj_vec[idx]),
            "away_inj_impact": float(a_inj_vec[idx]),
            "injury_notes": inj_summary,
            "filter_note": " · ".join(filter_reasons),
            "proj_home_pts": p_home,
            "proj_away_pts": p_away,
            "proj_home_margin": p_margin,
            "proj_spread": p_spread,
            "proj_total_pts": p_total,
            "home_win_prob": round(raw_h_prob * 100.0, 1),
            "away_win_prob": round(raw_a_prob * 100.0, 1),
            "spread_pick_side": spread_pick_side,
            "spread_pick_team": spread_pick_team,
            "spread_pick_line": spread_pick_line,
            "spread_pick_juice": spread_pick_juice,
            "spread_edge_pts": spread_edge_pts,
            "is_sweet_spot": bool(is_sweet_spot),
            "total_pick_side": total_pick_side,
            "total_pick_line": total_pick_line,
            "total_pick_juice": total_pick_juice,
            "total_edge_pts": total_edge_pts,
            "ml_pick_side": ml_pick_side,
            "ml_pick_team": ml_pick_team,
            "ml_pick_odds": ml_pick_odds,
            "ml_edge_pct": ml_edge_pct,
            "ml_model_prob": ml_model_prob,
        }
        rec["has_active_pick"] = (
            spread_pick_side != "PASS" or total_pick_side != "PASS" or ml_pick_side != "PASS"
        )
        rec["max_edge_score"] = _compute_edge_sort_score(rec)
        out_rows.append(rec)

    pred_df = pd.DataFrame(out_rows).sort_values(
        ["has_active_pick", "max_edge_score", "tipoff_utc", "game_id"],
        ascending=[False, False, True, True],
    ).reset_index(drop=True)

    logger.info("ML guard telemetry (picked=%d): %s", ml_picked_count, ml_skip_counts)
    audit_active_picks(pred_df)
    return pred_df


def _compute_edge_sort_score(rec: dict[str, Any]) -> float:
    """Rank active signals consistently by normalized edge strength."""
    s_edge = safe_float(rec.get("spread_edge_pts"), 0.0) or 0.0
    t_edge = safe_float(rec.get("total_edge_pts"), 0.0) or 0.0
    m_edge = safe_float(rec.get("ml_edge_pct"), 0.0) or 0.0
    sweet_bonus = 1.5 if bool(rec.get("is_sweet_spot", False)) else 0.0
    return round(max(s_edge + sweet_bonus, t_edge * 0.85, m_edge * 0.55), 3)
```

### File: `forward_log.py`
```python
"""Append-only forward logging, snapshot history trail & real-juice grading."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

import config
from data_fetcher import get_central_now_str
from predict import american_to_profit_per_unit

logger = logging.getLogger(__name__)

LOG_COLUMNS = [
    "game_id",
    "model_version",
    "season",
    "game_date",
    "tipoff_utc",
    "tipoff_ct",
    "game_state",
    "completed",
    "is_neutral",
    "home_team_id",
    "home_team_name",
    "away_team_id",
    "away_team_name",
    "proj_home_pts",
    "proj_away_pts",
    "proj_home_margin",
    "proj_spread",
    "proj_total_pts",
    "home_win_prob",
    "away_win_prob",
    "book_spread",
    "book_total",
    "home_spread_juice",
    "away_spread_juice",
    "over_juice",
    "under_juice",
    "home_ml",
    "away_ml",
    "odds_provider",
    "lines_captured",
    "spread_pick_side",
    "spread_pick_team",
    "spread_pick_line",
    "spread_pick_juice",
    "spread_edge_pts",
    "is_sweet_spot",
    "total_pick_side",
    "total_pick_line",
    "total_pick_juice",
    "total_edge_pts",
    "ml_pick_side",
    "ml_pick_team",
    "ml_pick_odds",
    "ml_edge_pct",
    "ml_model_prob",
    "injury_notes",
    "actual_home_pts",
    "actual_away_pts",
    "spread_result",
    "spread_units",
    "total_result",
    "total_units",
    "ml_result",
    "ml_units",
    "graded",
]

SNAPSHOT_COLS = [
    "snapshot_logged_at_ct",
    "game_id",
    "model_version",
    "game_date",
    "game_state",
    "away_team_name",
    "home_team_name",
    "book_spread",
    "book_total",
    "odds_provider",
    "spread_pick_side",
    "spread_pick_line",
    "spread_edge_pts",
    "total_pick_side",
    "total_pick_line",
    "total_edge_pts",
    "ml_pick_side",
    "ml_pick_odds",
    "ml_edge_pct",
]


def load_projections_log() -> pd.DataFrame:
    """Load forward log CSV safely with canonical column order and dtypes."""
    if not config.PROJECTIONS_LOG_FILE.exists():
        return pd.DataFrame(columns=LOG_COLUMNS)
    try:
        df = pd.read_csv(
            config.PROJECTIONS_LOG_FILE,
            dtype={"game_id": str, "home_team_id": str, "away_team_id": str},
        )
        for col in LOG_COLUMNS:
            if col not in df.columns:
                df[col] = np.nan
        return df[LOG_COLUMNS].copy()
    except Exception as exc:
        logger.warning("Failed to read %s (%s); starting fresh.", config.PROJECTIONS_LOG_FILE, exc)
        return pd.DataFrame(columns=LOG_COLUMNS)


def save_projections_log(df: pd.DataFrame) -> None:
    """Persist sorted, deduplicated forward projections log."""
    config.ensure_directories()
    if df.empty:
        pd.DataFrame(columns=LOG_COLUMNS).to_csv(config.PROJECTIONS_LOG_FILE, index=False)
        return
    clean = (
        df.drop_duplicates(subset=["game_id"], keep="last")
        .sort_values(["game_date", "tipoff_utc", "game_id"])
        .reset_index(drop=True)
    )
    clean[LOG_COLUMNS].to_csv(config.PROJECTIONS_LOG_FILE, index=False)


def _append_pick_snapshots(pred_df: pd.DataFrame) -> None:
    """
    Maintain an append-only audit trail of pre-game active picks & line shifts
    so picks that disappear due to line movement are never silently erased.
    """
    if pred_df.empty:
        return
    active_pre = pred_df[
        (pred_df["game_state"].astype(str).str.lower() == "pre")
        & (pred_df["has_active_pick"] == True)  # noqa: E712
    ].copy()
    if active_pre.empty:
        return

    now_ct = get_central_now_str()
    active_pre["snapshot_logged_at_ct"] = now_ct
    for col in SNAPSHOT_COLS:
        if col not in active_pre.columns:
            active_pre[col] = np.nan
    new_snaps = active_pre[SNAPSHOT_COLS].copy()

    if config.PICK_HISTORY_SNAPSHOTS_FILE.exists():
        try:
            old_snaps = pd.read_csv(config.PICK_HISTORY_SNAPSHOTS_FILE, dtype={"game_id": str})
        except Exception:
            old_snaps = pd.DataFrame(columns=SNAPSHOT_COLS)
    else:
        old_snaps = pd.DataFrame(columns=SNAPSHOT_COLS)

    sig_cols = [
        "spread_pick_side",
        "spread_pick_line",
        "total_pick_side",
        "total_pick_line",
        "ml_pick_side",
        "ml_pick_odds",
    ]
    latest_sigs: dict[str, tuple[Any, ...]] = {}
    if not old_snaps.empty:
        for r in old_snaps.to_dict(orient="records"):
            latest_sigs[str(r["game_id"])] = tuple(str(r.get(c, "")) for c in sig_cols)

    changed_rows = [
        r for r in new_snaps.to_dict(orient="records")
        if latest_sigs.get(str(r["game_id"])) != tuple(str(r.get(c, "")) for c in sig_cols)
    ]
    if changed_rows:
        combined = pd.concat([old_snaps, pd.DataFrame(changed_rows)], ignore_index=True)
        combined[SNAPSHOT_COLS].to_csv(config.PICK_HISTORY_SNAPSHOTS_FILE, index=False)


def _grade_single_row(row: dict[str, Any], actual_h: float, actual_a: float) -> dict[str, Any]:
    """Grade Spread, Dedicated Total, and +EV ML picks using scraped odds or -110 backfill."""
    out = dict(row)
    out["actual_home_pts"] = int(round(actual_h))
    out["actual_away_pts"] = int(round(actual_a))
    out["game_state"] = "post"
    out["completed"] = True
    out["graded"] = True

    actual_margin = actual_h - actual_a
    actual_total = actual_h + actual_a

    # 1. Spread Grading
    s_side = str(out.get("spread_pick_side") or "PASS")
    s_line = out.get("spread_pick_line")
    if s_side in ("HOME", "AWAY") and s_line is not None and not pd.isna(s_line):
        line_val = float(s_line)
        cover_margin = (actual_margin + line_val) if s_side == "HOME" else (-actual_margin + line_val)
        juice = out.get("spread_pick_juice")
        if juice is None or pd.isna(juice) or abs(float(juice)) < config.MIN_AMERICAN_ODDS_ABS:
            juice = config.DEFAULT_JUICE
            out["spread_pick_juice"] = config.DEFAULT_JUICE
        if cover_margin > 0:
            out["spread_result"] = "WIN"
            out["spread_units"] = round(american_to_profit_per_unit(juice), 4)
        elif cover_margin < 0:
            out["spread_result"] = "LOSS"
            out["spread_units"] = -1.0
        else:
            out["spread_result"] = "PUSH"
            out["spread_units"] = 0.0
    else:
        out["spread_result"] = ""
        out["spread_units"] = np.nan

    # 2. Total Grading
    t_side = str(out.get("total_pick_side") or "PASS")
    t_line = out.get("total_pick_line")
    if t_side in ("OVER", "UNDER") and t_line is not None and not pd.isna(t_line):
        line_val = float(t_line)
        juice = out.get("total_pick_juice")
        if juice is None or pd.isna(juice) or abs(float(juice)) < config.MIN_AMERICAN_ODDS_ABS:
            juice = config.DEFAULT_JUICE
            out["total_pick_juice"] = config.DEFAULT_JUICE
        diff = actual_total - line_val if t_side == "OVER" else line_val - actual_total
        if diff > 0:
            out["total_result"] = "WIN"
            out["total_units"] = round(american_to_profit_per_unit(juice), 4)
        elif diff < 0:
            out["total_result"] = "LOSS"
            out["total_units"] = -1.0
        else:
            out["total_result"] = "PUSH"
            out["total_units"] = 0.0
    else:
        out["total_result"] = ""
        out["total_units"] = np.nan

    # 3. Moneyline Grading
    m_side = str(out.get("ml_pick_side") or "PASS")
    m_odds = out.get("ml_pick_odds")
    if m_side in ("HOME", "AWAY") and m_odds is not None and not pd.isna(m_odds):
        if abs(float(m_odds)) < config.MIN_AMERICAN_ODDS_ABS:
            m_odds = config.DEFAULT_JUICE
        win_margin = actual_margin if m_side == "HOME" else -actual_margin
        if win_margin > 0:
            out["ml_result"] = "WIN"
            out["ml_units"] = round(american_to_profit_per_unit(m_odds), 4)
        elif win_margin < 0:
            out["ml_result"] = "LOSS"
            out["ml_units"] = -1.0
        else:
            out["ml_result"] = "PUSH"
            out["ml_units"] = 0.0
    else:
        out["ml_result"] = ""
        out["ml_units"] = np.nan

    return out


def grade_historical_projections(hist_df: pd.DataFrame) -> pd.DataFrame:
    """Grade any completed games in historical_projections.csv using ESPN results."""
    log_df = load_projections_log()
    if log_df.empty or hist_df.empty:
        return log_df

    hist_lookup: dict[str, dict[str, Any]] = {}
    for r in hist_df[["game_id", "home_team_id", "away_team_id", "home_pts", "away_pts"]].to_dict(
        orient="records"
    ):
        hist_lookup[str(r["game_id"])] = r

    updated_rows: list[dict[str, Any]] = []
    changed = False

    for row in log_df.to_dict(orient="records"):
        gid = str(row["game_id"])
        hist_match = hist_lookup.get(gid)

        if hist_match is not None:
            if (
                str(hist_match["home_team_id"]) == str(row["home_team_id"])
                and str(hist_match["away_team_id"]) == str(row["away_team_id"])
            ):
                needs_grade = not bool(row.get("graded") is True)
                needs_unit_backfill = (
                    (row.get("spread_result") in ("WIN", "LOSS") and pd.isna(row.get("spread_units")))
                    or (row.get("total_result") in ("WIN", "LOSS") and pd.isna(row.get("total_units")))
                    or (row.get("ml_result") in ("WIN", "LOSS") and pd.isna(row.get("ml_units")))
                )
                if needs_grade or needs_unit_backfill:
                    row = _grade_single_row(
                        row, float(hist_match["home_pts"]), float(hist_match["away_pts"])
                    )
                    changed = True

        updated_rows.append(row)

    out_df = pd.DataFrame(updated_rows, columns=LOG_COLUMNS)
    if changed:
        save_projections_log(out_df)
        logger.info("Updated and graded forward projection log (%d total rows).", len(out_df))
    return out_df


def upsert_todays_projections(pred_df: pd.DataFrame, hist_df: pd.DataFrame) -> pd.DataFrame:
    """
    Upsert today's predictions into historical_projections.csv and append pick
    snapshots to pick_history_snapshots.csv.
    """
    log_df = load_projections_log()
    if pred_df.empty:
        return grade_historical_projections(hist_df)

    _append_pick_snapshots(pred_df)

    existing_map: dict[str, dict[str, Any]] = {}
    if not log_df.empty:
        for r in log_df.to_dict(orient="records"):
            existing_map[str(r["game_id"])] = r

    for row in pred_df.to_dict(orient="records"):
        gid = str(row["game_id"])
        prev = existing_map.get(gid)
        cur_state = str(row.get("game_state", "pre")).lower()

        if prev is not None and str(prev.get("game_state", "pre")).lower() != "pre":
            prev["game_state"] = cur_state
            prev["completed"] = bool(row.get("completed", False))
            if row.get("home_pts") is not None and not pd.isna(row.get("home_pts")):
                prev["actual_home_pts"] = int(row["home_pts"])
            if row.get("away_pts") is not None and not pd.isna(row.get("away_pts")):
                prev["actual_away_pts"] = int(row["away_pts"])
            existing_map[gid] = prev
            continue

        new_entry = {col: row.get(col, np.nan) for col in LOG_COLUMNS}
        new_entry["game_id"] = gid
        new_entry["home_team_id"] = str(row["home_team_id"])
        new_entry["away_team_id"] = str(row["away_team_id"])
        new_entry["actual_home_pts"] = (
            int(row["home_pts"])
            if row.get("home_pts") is not None and not pd.isna(row.get("home_pts"))
            else np.nan
        )
        new_entry["actual_away_pts"] = (
            int(row["away_pts"])
            if row.get("away_pts") is not None and not pd.isna(row.get("away_pts"))
            else np.nan
        )
        new_entry["graded"] = False
        existing_map[gid] = new_entry

    merged_df = pd.DataFrame(list(existing_map.values()), columns=LOG_COLUMNS)
    save_projections_log(merged_df)
    return grade_historical_projections(hist_df)


def _summarize_bucket(df: pd.DataFrame, res_col: str, unit_col: str) -> dict[str, Any]:
    sub = df[df[res_col].isin(["WIN", "LOSS", "PUSH"])].copy()
    if sub.empty:
        return {
            "wins": 0,
            "losses": 0,
            "pushes": 0,
            "record": "0-0-0",
            "win_pct": "—",
            "units": "+0.00u",
            "roi": "—",
            "n_bets": 0,
        }
    wins = int((sub[res_col] == "WIN").sum())
    losses = int((sub[res_col] == "LOSS").sum())
    pushes = int((sub[res_col] == "PUSH").sum())
    decided = wins + losses
    win_pct = f"{(wins / decided) * 100.0:.1f}%" if decided > 0 else "—"
    net_units = float(sub[unit_col].fillna(0.0).sum())
    risked = float(decided)
    roi = f"{(net_units / risked) * 100.0:+.1f}%" if risked > 0 else "—"
    return {
        "wins": wins,
        "losses": losses,
        "pushes": pushes,
        "record": f"{wins}-{losses}-{pushes}",
        "win_pct": win_pct,
        "units": f"{net_units:+.2f}u",
        "roi": roi,
        "n_bets": len(sub),
    }


def compute_live_performance_summary(log_df: pd.DataFrame) -> dict[str, Any]:
    """Aggregate live forward P&L and MAE metrics starting from LIVE_PNL_START_DATE."""
    start_date = str(getattr(config, "LIVE_PNL_START_DATE", "") or "")
    if log_df.empty:
        graded = pd.DataFrame(columns=LOG_COLUMNS)
    else:
        mask = log_df["graded"] == True  # noqa: E712
        if start_date:
            mask = mask & (log_df["game_date"].astype(str) >= start_date)
        graded = log_df[mask].copy()

    sweet_df = graded[graded["is_sweet_spot"] == True] if not graded.empty else graded  # noqa: E712

    spread_mae = None
    total_mae = None
    if not graded.empty:
        valid_scores = graded.dropna(
            subset=["actual_home_pts", "actual_away_pts", "proj_home_margin", "proj_total_pts"]
        )
        if not valid_scores.empty:
            act_margin = valid_scores["actual_home_pts"].astype(float) - valid_scores["actual_away_pts"].astype(float)
            act_tot = valid_scores["actual_home_pts"].astype(float) + valid_scores["actual_away_pts"].astype(float)
            spread_mae = round(float(np.mean(np.abs(act_margin - valid_scores["proj_home_margin"].astype(float)))), 2)
            total_mae = round(float(np.mean(np.abs(act_tot - valid_scores["proj_total_pts"].astype(float)))), 2)

    return {
        "n_graded_games": int(len(graded)),
        "sweet_spot": _summarize_bucket(sweet_df, "spread_result", "spread_units"),
        "all_spreads": _summarize_bucket(graded, "spread_result", "spread_units"),
        "totals": _summarize_bucket(graded, "total_result", "total_units"),
        "moneylines": _summarize_bucket(graded, "ml_result", "ml_units"),
        "live_spread_mae": spread_mae,
        "live_total_mae": total_mae,
    }


def get_previous_slate_results(log_df: pd.DataFrame, today_et: str) -> tuple[str | None, pd.DataFrame]:
    """Return (most_recent_prior_date, graded_rows_df) strictly before today_et."""
    if log_df.empty:
        return None, pd.DataFrame()
    prior = log_df[
        (log_df["game_date"].astype(str) < str(today_et))
        & (log_df["graded"] == True)  # noqa: E712
    ].copy()
    if prior.empty:
        return None, pd.DataFrame()
    prev_date = str(prior["game_date"].max())
    day_df = prior[prior["game_date"].astype(str) == prev_date].copy()
    active_prev = day_df[
        day_df["spread_result"].isin(["WIN", "LOSS", "PUSH"])
        | day_df["total_result"].isin(["WIN", "LOSS", "PUSH"])
        | day_df["ml_result"].isin(["WIN", "LOSS", "PUSH"])
    ].copy()
    if active_prev.empty:
        active_prev = day_df.head(15).copy()
    return prev_date, active_prev.sort_values(["tipoff_utc", "game_id"]).reset_index(drop=True)
```

### File: `signals.py`
```python
"""Zero-clutter vertical mobile cockpit renderer for README.md & reports/cbb_signals.md."""

from __future__ import annotations

import logging
from typing import Any

import joblib
import pandas as pd

import config
from data_fetcher import get_central_now_str
from forward_log import (
    compute_live_performance_summary,
    get_previous_slate_results,
)

logger = logging.getLogger(__name__)


def _fmt_odds(val: Any) -> str:
    if val is None or pd.isna(val) or str(val).strip() == "":
        return ""
    iv = int(round(float(val)))
    if abs(iv) < config.MIN_AMERICAN_ODDS_ABS:
        return ""
    return f"+{iv}" if iv > 0 else str(iv)


def _fmt_spread(val: Any) -> str:
    if val is None or pd.isna(val) or str(val).strip() == "":
        return "—"
    fv = float(val)
    if abs(fv) < 0.05:
        return "PK"
    return f"+{fv:.1f}" if fv > 0 else f"{fv:.1f}"


def _format_matchup_cell(row: dict[str, Any]) -> str:
    away = str(row["away_team_name"])
    home = str(row["home_team_name"])
    sep = "vs" if bool(row.get("is_neutral", False)) else "@"
    neutral_tag = " (N)" if bool(row.get("is_neutral", False)) else ""
    state = str(row.get("game_state", "pre")).lower()

    if state == "post" and pd.notna(row.get("home_pts")) and pd.notna(row.get("away_pts")):
        time_tag = f"Final {int(row['away_pts'])}-{int(row['home_pts'])}"
    elif state == "in" and pd.notna(row.get("home_pts")) and pd.notna(row.get("away_pts")):
        time_tag = f"Live {int(row['away_pts'])}-{int(row['home_pts'])}"
    else:
        time_tag = str(row.get("tipoff_ct") or "TBD")

    proj_sc = f"{float(row['proj_away_pts']):.0f}-{float(row['proj_home_pts']):.0f}"
    return f"**{away}** {sep} **{home}**{neutral_tag}<br><sub>{time_tag} · Proj {proj_sc}</sub>"


def _format_vertical_active_plays(
    row: dict[str, Any],
    graded_info: dict[str, Any] | None = None,
) -> str:
    """Stack active Spread, Total, and +EV ML picks vertically for zero horizontal scroll."""
    parts: list[str] = []

    def _grade_tag(res_key: str, unit_key: str) -> str:
        if not graded_info or not graded_info.get("graded"):
            return ""
        r = str(graded_info.get(res_key) or "")
        if r not in ("WIN", "LOSS", "PUSH"):
            return ""
        u = float(graded_info.get(unit_key) or 0.0)
        ic = "✅" if r == "WIN" else ("❌" if r == "LOSS" else "➖")
        return f" {ic} {u:+.2f}u"

    s_side = str(row.get("spread_pick_side") or "PASS")
    if s_side != "PASS":
        team = str(row.get("spread_pick_team") or "")
        line = _fmt_spread(row.get("spread_pick_line"))
        juice = _fmt_odds(row.get("spread_pick_juice")) or str(config.DEFAULT_JUICE)
        edge = float(row.get("spread_edge_pts") or 0.0)
        proj_sp = float(row.get("proj_spread") or 0.0)
        team_mod = _fmt_spread(proj_sp if s_side == "HOME" else -proj_sp)
        star = "⭐ " if bool(row.get("is_sweet_spot", False)) else ""
        gtag = _grade_tag("spread_result", "spread_units")
        parts.append(
            f"{star}**{team} {line}** ({juice}){gtag}<br><sub>Mod {team_mod} · +{edge:.1f} pt</sub>"
        )

    t_side = str(row.get("total_pick_side") or "PASS")
    if t_side != "PASS":
        line = float(row.get("total_pick_line") or 0.0)
        juice = _fmt_odds(row.get("total_pick_juice")) or str(config.DEFAULT_JUICE)
        edge = float(row.get("total_edge_pts") or 0.0)
        proj_tot = float(row.get("proj_total_pts") or 0.0)
        icon = "🔥 " if t_side == "OVER" else "❄️ "
        gtag = _grade_tag("total_result", "total_units")
        parts.append(
            f"{icon}**{t_side} {line:.1f}** ({juice}){gtag}<br><sub>Mod {proj_tot:.1f} · +{edge:.1f} pt</sub>"
        )

    ml_side = str(row.get("ml_pick_side") or "PASS")
    if ml_side != "PASS":
        ml_team = str(row.get("ml_pick_team") or "")
        ml_odds = _fmt_odds(row.get("ml_pick_odds"))
        ml_edge = float(row.get("ml_edge_pct") or 0.0)
        ml_prob = float(
            row.get("ml_model_prob")
            or (row.get("home_win_prob") if ml_side == "HOME" else row.get("away_win_prob"))
            or 50.0
        )
        gtag = _grade_tag("ml_result", "ml_units")
        parts.append(
            f"💰 **{ml_team} {ml_odds}** (+EV){gtag}<br><sub>{ml_prob:.0f}% blended · +{ml_edge:.1f}% EV</sub>"
        )

    return "<br>".join(parts) if parts else "Pass"


def _build_top_edges_spotlight(upcoming_active_df: pd.DataFrame) -> list[str]:
    """Return up to 3 crisp single-line spotlight edges for upcoming unstarted games."""
    if upcoming_active_df.empty:
        return ["- No unstarted qualifying edges remaining today."]

    candidates: list[tuple[float, str, str]] = []
    for row in upcoming_active_df.to_dict(orient="records"):
        gid = str(row["game_id"])
        matchup = f"{row['away_team_name']} {'vs' if row['is_neutral'] else '@'} {row['home_team_name']}"
        tip = str(row.get("tipoff_ct") or "TBD")

        s_side = str(row.get("spread_pick_side") or "PASS")
        if s_side != "PASS":
            edge = float(row["spread_edge_pts"])
            sweet = "⭐ Sweet Spot" if bool(row.get("is_sweet_spot")) else "Spread"
            juice = _fmt_odds(row.get("spread_pick_juice")) or str(config.DEFAULT_JUICE)
            line = _fmt_spread(row.get("spread_pick_line"))
            proj_sp = float(row["proj_spread"])
            team_model_line = proj_sp if s_side == "HOME" else -proj_sp
            txt = (
                f"- **{sweet}:** **{row['spread_pick_team']} {line}** ({juice}) · *{matchup}* ({tip}) "
                f"— Mod `{_fmt_spread(team_model_line)}` vs `{line}` (**+{edge:.1f} pt**)"
            )
            candidates.append((edge + (1.5 if bool(row.get("is_sweet_spot")) else 0.0), gid, txt))

        t_side = str(row.get("total_pick_side") or "PASS")
        if t_side != "PASS":
            edge = float(row["total_edge_pts"])
            icon = "🔥" if t_side == "OVER" else "❄️"
            juice = _fmt_odds(row.get("total_pick_juice")) or str(config.DEFAULT_JUICE)
            txt = (
                f"- **{icon} Total:** **{t_side} {float(row['total_pick_line']):.1f}** ({juice}) · *{matchup}* ({tip}) "
                f"— Mod `{float(row['proj_total_pts']):.1f}` vs `{float(row['book_total']):.1f}` (**+{edge:.1f} pt**)"
            )
            candidates.append((edge * 0.85, gid, txt))

        if row.get("ml_pick_side") != "PASS":
            edge_pct = float(row["ml_edge_pct"])
            ml_odds = _fmt_odds(row.get("ml_pick_odds"))
            prob = float(row.get("ml_model_prob") or 50.0)
            txt = (
                f"- **💰 +EV ML:** **{row['ml_pick_team']} {ml_odds}** · *{matchup}* ({tip}) "
                f"— Blended **{prob:.1f}%** (**+{edge_pct:.1f}% EV**)"
            )
            candidates.append((edge_pct * 0.65, gid, txt))

    candidates.sort(key=lambda x: x[0], reverse=True)

    chosen: list[str] = []
    seen_games: set[str] = set()
    for _, gid, txt in candidates:
        if gid not in seen_games:
            chosen.append(txt)
            seen_games.add(gid)
        if len(chosen) == 3:
            return chosen

    for _, _, txt in candidates:
        if txt not in chosen:
            chosen.append(txt)
        if len(chosen) == 3:
            break
    return chosen


def _format_prev_result_badge(res: Any, units: Any) -> str:
    r = str(res or "")
    if r not in ("WIN", "LOSS", "PUSH"):
        return ""
    u = float(units) if units is not None and not pd.isna(units) else 0.0
    icon = "✅" if r == "WIN" else ("❌" if r == "LOSS" else "➖")
    return f"{icon} {u:+.2f}u"


def _summarize_prev_day(prev_df: pd.DataFrame) -> str:
    if prev_df.empty:
        return "0-0 · +0.00u"
    wins = losses = pushes = 0
    net_u = 0.0
    for res_col, u_col in (
        ("spread_result", "spread_units"),
        ("total_result", "total_units"),
        ("ml_result", "ml_units"),
    ):
        sub = prev_df[prev_df[res_col].isin(["WIN", "LOSS", "PUSH"])]
        wins += int((sub[res_col] == "WIN").sum())
        losses += int((sub[res_col] == "LOSS").sum())
        pushes += int((sub[res_col] == "PUSH").sum())
        net_u += float(sub[u_col].fillna(0.0).sum())
    rec = f"{wins}-{losses}-{pushes}" if pushes else f"{wins}-{losses}"
    return f"{rec} · {net_u:+.2f}u"


def render_dashboard(
    pred_df: pd.DataFrame,
    log_df: pd.DataFrame,
    inj_df: pd.DataFrame,
    slate_date_et: str,
) -> str:
    """Build zero-clutter mobile cockpit synced to README.md and reports/cbb_signals.md."""
    config.ensure_directories()
    now_ct = get_central_now_str()
    perf = compute_live_performance_summary(log_df)

    meta: dict[str, Any] = {}
    if config.MODEL_META_FILE.exists():
        try:
            meta = joblib.load(config.MODEL_META_FILE)
        except Exception:
            meta = {}
    cv = meta.get("cv_metrics") or {}

    log_by_gid: dict[str, dict[str, Any]] = {}
    if not log_df.empty:
        for r in log_df.to_dict(orient="records"):
            log_by_gid[str(r["game_id"])] = r

    total_games = int(len(pred_df)) if not pred_df.empty else 0

    if not pred_df.empty:
        is_pre = pred_df["game_state"].astype(str).str.lower() == "pre"
        is_active = pred_df["has_active_pick"] == True  # noqa: E712

        upcoming_active_df = (
            pred_df[is_pre & is_active]
            .sort_values(["tipoff_utc", "max_edge_score", "game_id"], ascending=[True, False, True])
            .copy()
        )
        live_finished_df = (
            pred_df[~is_pre]
            .sort_values(["has_active_pick", "tipoff_utc", "game_id"], ascending=[False, True, True])
            .copy()
        )
        upcoming_pass_df = (
            pred_df[is_pre & (~is_active)]
            .sort_values(["tipoff_utc", "game_id"])
            .copy()
        )
    else:
        upcoming_active_df = pd.DataFrame()
        live_finished_df = pd.DataFrame()
        upcoming_pass_df = pd.DataFrame()

    n_sp = int((upcoming_active_df["spread_pick_side"] != "PASS").sum()) if not upcoming_active_df.empty else 0
    n_tot = int((upcoming_active_df["total_pick_side"] != "PASS").sum()) if not upcoming_active_df.empty else 0
    n_ml = int((upcoming_active_df["ml_pick_side"] != "PASS").sum()) if not upcoming_active_df.empty else 0

    team_name_map: dict[str, str] = {}
    if not pred_df.empty:
        for r in pred_df[["home_team_id", "home_team_name", "away_team_id", "away_team_name"]].to_dict(
            orient="records"
        ):
            team_name_map[str(r["home_team_id"])] = str(r["home_team_name"])
            team_name_map[str(r["away_team_id"])] = str(r["away_team_name"])

    lines: list[str] = []

    # 1. Header & Status
    lines.append("# 🏀 NCAA D-I Basketball Quantitative Signals")
    lines.append(
        f"🟢 **Live** · `{slate_date_et}` (ET) · {now_ct}<br>"
        f"<sub>**Slate:** {total_games} games · **{len(upcoming_active_df)} Upcoming Plays** · {len(live_finished_df)} Live/Final</sub>"
    )
    lines.append("")

    # 2. Compact Live Performance & P&L
    lines.append("## 📊 Live Performance & P&L")
    lines.append("")
    lines.append("| Bucket | W-L-P | Net (ROI) |")
    lines.append("| :--- | :---: | :---: |")
    for label, key in (
        ("⭐ Sweet Spot", "sweet_spot"),
        ("All Spreads", "all_spreads"),
        ("Totals", "totals"),
        ("💰 +EV MLs", "moneylines"),
    ):
        b = perf[key]
        rec_str = f"{b['record']} ({b['win_pct']})" if b["win_pct"] != "—" else b["record"]
        net_str = f"{b['units']} ({b['roi']})" if b["roi"] != "—" else b["units"]
        lines.append(f"| {label} | {rec_str} | {net_str} |")
    lines.append("")

    live_s_mae = f"{perf['live_spread_mae']:.2f}" if perf["live_spread_mae"] is not None else "—"
    live_t_mae = f"{perf['live_total_mae']:.2f}" if perf["live_total_mae"] is not None else "—"
    cv_s_mae = f"{cv['spread_mae']:.2f}" if "spread_mae" in cv else "—"
    cv_t_mae = f"{cv['total_mae']:.2f}" if "total_mae" in cv else "—"
    cv_win = f"{cv['winner_acc'] * 100.0:.1f}%" if "winner_acc" in cv else "—"
    n_train = meta.get("n_train_games", 0)
    lines.append(
        f"<sub>**Calibration ({meta.get('model_version', '3.0')}):** Live MAE `{live_s_mae}` / `{live_t_mae}` "
        f"({perf['n_graded_games']}g) · OOS MAE `{cv_s_mae}` / `{cv_t_mae}` · SU `{cv_win}` (`{n_train:,}` games)</sub>"
    )
    lines.append("")

    # 3. Top 3 Upcoming Plays
    lines.append("## 🎯 Top Upcoming Edges")
    lines.extend(_build_top_edges_spotlight(upcoming_active_df))
    lines.append("")

    # 4. Upcoming Action Board (pre-game only — zero live/finished clutter!)
    lines.append("## ⚡ Upcoming Action Board")
    lines.append(
        f"<sub>**Unstarted Plays Only (Chronological CT):** {len(upcoming_active_df)} Games "
        f"({n_sp} Spread · {n_tot} Total · {n_ml} +EV ML)</sub>"
    )
    lines.append("")
    if upcoming_active_df.empty:
        lines.append("_No unstarted qualifying plays remaining right now. Check Live & Finished drawer below._")
    else:
        lines.append("| Matchup (CT) | Active Plays & Model |")
        lines.append("| :--- | :--- |")
        for row in upcoming_active_df.to_dict(orient="records"):
            lines.append(
                f"| {_format_matchup_cell(row)} | {_format_vertical_active_plays(row)} |"
            )
    lines.append("")

    # 5. Clean Collapsible Drawers (Live/Finished, Yesterday, Injuries, Pass+Math)
    n_lf_active = int((live_finished_df["has_active_pick"] == True).sum()) if not live_finished_df.empty else 0  # noqa: E712
    lines.append("<details>")
    lines.append(
        f"<summary>🔴 Live & Finished Today ({len(live_finished_df)} games · {n_lf_active} active)</summary>"
    )
    lines.append("")
    if live_finished_df.empty:
        lines.append("_No games have tipped off yet today._")
    else:
        lines.append("| Matchup & Score | Plays / Status |")
        lines.append("| :--- | :--- |")
        for row in live_finished_df.to_dict(orient="records"):
            gid = str(row["game_id"])
            g_info = log_by_gid.get(gid)
            if bool(row.get("has_active_pick", False)):
                status_cell = _format_vertical_active_plays(row, graded_info=g_info)
            else:
                b_sp = _fmt_spread(row.get("book_spread"))
                p_sp = _fmt_spread(row.get("proj_spread"))
                b_tot = f"{float(row['book_total']):.1f}" if pd.notna(row.get("book_total")) else "—"
                status_cell = f"Pass<br><sub>Sp {p_sp}/{b_sp} · Tot {float(row['proj_total_pts']):.1f}/{b_tot}</sub>"
            lines.append(f"| {_format_matchup_cell(row)} | {status_cell} |")
    lines.append("")
    lines.append("</details>")
    lines.append("")

    prev_date, prev_df = get_previous_slate_results(log_df, slate_date_et)
    lines.append("<details>")
    if prev_date is None or prev_df.empty:
        lines.append("<summary>📋 Yesterday's Graded Slate (Pending)</summary>")
        lines.append("")
        lines.append("_Awaiting first completed prior-day slate for automated grading._")
    else:
        prev_summary = _summarize_prev_day(prev_df)
        lines.append(f"<summary>📋 Yesterday's Graded Slate ({prev_date} · {prev_summary})</summary>")
        lines.append("")
        lines.append("| Matchup & Score | Graded Plays |")
        lines.append("| :--- | :--- |")
        for row in prev_df.to_dict(orient="records"):
            matchup = f"**{row['away_team_name']}** {'vs' if row.get('is_neutral') else '@'} **{row['home_team_name']}**"
            score = (
                f"Final {int(row['actual_away_pts'])}-{int(row['actual_home_pts'])}"
                if pd.notna(row.get("actual_home_pts")) and pd.notna(row.get("actual_away_pts"))
                else "Pending"
            )
            badges: list[str] = []
            sb = _format_prev_result_badge(row.get("spread_result"), row.get("spread_units"))
            if sb:
                badges.append(f"{row['spread_pick_team']} {_fmt_spread(row['spread_pick_line'])} {sb}")
            tb = _format_prev_result_badge(row.get("total_result"), row.get("total_units"))
            if tb:
                badges.append(f"{row['total_pick_side']} {float(row['total_pick_line']):.1f} {tb}")
            mb = _format_prev_result_badge(row.get("ml_result"), row.get("ml_units"))
            if mb:
                badges.append(f"{row['ml_pick_team']} {_fmt_odds(row['ml_pick_odds'])} {mb}")
            play_txt = "<br>".join(badges) if badges else "Pass"
            lines.append(f"| {matchup}<br><sub>{score}</sub> | {play_txt} |")
    lines.append("")
    lines.append("</details>")
    lines.append("")

    inj_count = int(len(inj_df)) if inj_df is not None and not inj_df.empty else 0
    lines.append("<details>")
    lines.append(f"<summary>🏥 Injury Report & Ghost Filter ({inj_count} listed)</summary>")
    lines.append("")
    if inj_df is None or inj_df.empty:
        lines.append("_No active Out/Doubtful injury reports affecting today's D-I slate._")
    else:
        lines.append("| Team / Player | Status | 14d & Impact |")
        lines.append("| :--- | :---: | :---: |")
        for r in inj_df.sort_values(["is_ghost", "impact_pts"], ascending=[True, False]).to_dict(
            orient="records"
        ):
            t_id = str(r["team_id"])
            t_name = team_name_map.get(t_id, t_id)
            tag = (
                "Ghost (0m/14d · 0.0)"
                if r.get("is_ghost")
                else f"-{float(r.get('impact_pts') or 0.0):.2f} pts"
            )
            stats_14d = f"{float(r.get('mpg_14d') or 0.0):.1f}m / {float(r.get('ppg_14d') or 0.0):.1f}p"
            lines.append(
                f"| **{t_name}**<br><sub>{r.get('athlete_name', 'Player')}</sub> "
                f"| {r.get('status_clean', '')} "
                f"| {tag}<br><sub>{stats_14d}</sub> |"
            )
    lines.append("")
    lines.append("</details>")
    lines.append("")

    lines.append("<details>")
    lines.append(f"<summary>📐 Upcoming Pass & Full Math ({len(upcoming_pass_df)} pass · {total_games} total)</summary>")
    lines.append("")
    if upcoming_pass_df.empty:
        lines.append("_No remaining upcoming Pass / Off-Board games today._")
    else:
        lines.append("| Matchup (CT) | Spread (Mod/Bk) | Total & ML |")
        lines.append("| :--- | :---: | :---: |")
        for row in upcoming_pass_df.to_dict(orient="records"):
            b_tot = f"{float(row['book_total']):.1f}" if pd.notna(row.get("book_total")) else "—"
            a_ml = _fmt_odds(row.get("away_ml")) or "—"
            h_ml = _fmt_odds(row.get("home_ml")) or "—"
            h_wp = float(row.get("home_win_prob") or 50.0)
            fnote = f" · {row['filter_note']}" if row.get("filter_note") else ""
            lines.append(
                f"| {_format_matchup_cell(row)} "
                f"| Mod {_fmt_spread(row.get('proj_spread'))}<br><sub>Bk {_fmt_spread(row.get('book_spread'))}{fnote}</sub> "
                f"| Mod {float(row['proj_total_pts']):.1f} / Bk {b_tot}<br><sub>Home {h_wp:.0f}% · {a_ml}/{h_ml}</sub> |"
            )
    lines.append("")
    lines.append("</details>")

    markdown_text = "\n".join(lines).strip() + "\n"
    config.SIGNALS_REPORT_FILE.write_text(markdown_text, encoding="utf-8")
    config.README_FILE.write_text(markdown_text, encoding="utf-8")
    logger.info(
        "Synced dashboard to %s and %s (%d upcoming active, %d live/final).",
        config.README_FILE,
        config.SIGNALS_REPORT_FILE,
        len(upcoming_active_df),
        len(live_finished_df),
    )
    return markdown_text
```

### File: `run_pipeline.py`
```python
"""End-to-end orchestrator for the NCAA Division I Men's Basketball Quant Pipeline."""

from __future__ import annotations

import argparse
import logging

import pandas as pd

import config
from data_fetcher import (
    fetch_di_teams,
    fetch_injuries,
    fetch_todays_slate,
    get_eastern_today,
    sync_historical_games,
)
from export_audit import export_audit_bundle
from forward_log import grade_historical_projections, upsert_todays_projections
from models import models_need_retrain, train_and_evaluate_models
from predict import generate_slate_predictions
from signals import render_dashboard

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def main(force_retrain: bool = False, force_backfill: bool = False) -> None:
    """Execute full daily CBB data sync, training, grading, inference, and reporting."""
    config.ensure_directories()
    today_et = get_eastern_today().isoformat()
    logger.info("Starting NCAA CBB Quantitative Pipeline for %s (ET)...", today_et)

    di_teams = fetch_di_teams()

    hist_df = sync_historical_games(di_teams=di_teams, force_full=force_backfill)
    if hist_df.empty:
        raise RuntimeError("Historical ESPN dataset is empty; cannot train or predict.")

    if force_retrain or models_need_retrain(hist_df):
        train_and_evaluate_models(hist_df)
    else:
        logger.info("Using up-to-date persisted models (%s).", config.MODEL_META_FILE)

    log_df = grade_historical_projections(hist_df)

    slate_df, summary_injuries = fetch_todays_slate(target_date=today_et, di_teams=di_teams)

    if slate_df.empty:
        inj_df = pd.DataFrame()
        pred_df = pd.DataFrame()
        logger.info("No D-I games on today's slate (%s).", today_et)
    else:
        slate_team_ids = set(slate_df["home_team_id"].astype(str)) | set(
            slate_df["away_team_id"].astype(str)
        )
        inj_df = fetch_injuries(
            slate_team_ids=slate_team_ids,
            summary_injuries=summary_injuries,
            hist_df=hist_df,
        )
        pred_df = generate_slate_predictions(hist_df, slate_df, inj_df=inj_df)
        log_df = upsert_todays_projections(pred_df, hist_df)

    render_dashboard(pred_df=pred_df, log_df=log_df, inj_df=inj_df, slate_date_et=today_et)

    try:
        export_audit_bundle()
    except Exception as exc:
        logger.warning("Audit bundle export failed: %s", exc)

    logger.info("NCAA CBB Quantitative Pipeline completed successfully.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run NCAA CBB Quant Pipeline")
    parser.add_argument("--retrain", action="store_true", help="Force model retraining")
    parser.add_argument("--backfill", action="store_true", help="Force full historical resync")
    args = parser.parse_args()
    main(force_retrain=args.retrain, force_backfill=args.backfill)
```

### File: `export_audit.py`
```python
"""Export compact 2-part audit files so DeepSeek reads 100% of code and data."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import pandas as pd

import config
from data_fetcher import get_central_now_str

logger = logging.getLogger(__name__)

AUDIT_CODE_FILE = config.REPORTS_DIR / "audit_part1_code.md"
AUDIT_DATA_FILE = config.REPORTS_DIR / "audit_part2_data.md"
AUDIT_INDEX_FILE = config.REPORTS_DIR / "deepseek_audit_bundle.md"

SOURCE_FILES = (
    "config.py",
    "data_fetcher.py",
    "features.py",
    "models.py",
    "predict.py",
    "forward_log.py",
    "signals.py",
    "run_pipeline.py",
    "export_audit.py",
)

AUDIT_PROMPT = """Act as an institutional Quantitative Sports Betting Researcher and Senior Python Engineer.
Audit this complete NCAA Division I Men's Basketball pipeline brutally and honestly.

Two files are provided:
- audit_part1_code.md: 100% of all Python source modules (zero truncation).
- audit_part2_data.md: 5-fold date-strict walk-forward CV metrics, live metadata, and graded historical_projections.csv.

Check every single item below against the actual code and data:
1. Data & Leakage Audit: Verify .shift(1), point-in-time iterative SOS (strictly date < game_date), trailing league baselines, Four Factors, and 5-fold date-strict rolling-origin CV.
2. Basketball & Spread/Totals Math: Verify 40-min/2-half/OT possession formulas, HCA-neutralized SOS, damped additive pace adjustment, direct symmetric margin + total reconstruction, and absence of artificial tail compression.
3. Odds, EV & Grading Audit: Verify coherent single-book extraction (no .american line fallback), abs(val)>=100 guard, sticky pre-game lines, conditional maturity-scaled uncertainty, de-vigged blended ML EV, de-correlated spread/ML rules, and grading/push/unit math.
4. Concrete Remaining Risks: Identify any remaining structural flaws or feature gaps and propose mathematical improvements (no bandaids)."""


def export_audit_bundle(max_csv_rows: int = 120) -> Path:
    """
    Generate reports/audit_part1_code.md and reports/audit_part2_data.md
    so external LLMs (DeepSeek) can read 100% of the codebase without truncation.
    """
    config.ensure_directories()
    now_ct = get_central_now_str()

    # 1. Part 1: Prompt + 100% of Python Source Code
    code_parts: list[str] = [
        "# NCAA D-I CBB Quant Pipeline — Audit Part 1 (Complete Source Code)",
        f"Generated: {now_ct}",
        "",
        "## Audit Prompt",
        "```text",
        AUDIT_PROMPT,
        "```",
        "",
        "## Complete Python Source Code",
        "",
    ]
    for fname in SOURCE_FILES:
        fpath = config.BASE_DIR / fname
        code_parts.append(f"### File: `{fname}`")
        if fpath.exists():
            code_parts.append("```python")
            code_parts.append(fpath.read_text(encoding="utf-8").rstrip())
            code_parts.append("```")
        else:
            code_parts.append(f"_Missing: {fname}_")
        code_parts.append("")

    code_text = "\n".join(code_parts).strip() + "\n"
    AUDIT_CODE_FILE.write_text(code_text, encoding="utf-8")

    # 2. Part 2: Model Metadata + Compact Graded History
    data_parts: list[str] = [
        "# NCAA D-I CBB Quant Pipeline — Audit Part 2 (Metrics & Graded Logs)",
        f"Generated: {now_ct}",
        "",
        "## 1. Model Metadata & 5-Fold Walk-Forward CV (`models/model_meta.pkl`)",
    ]
    if config.MODEL_META_FILE.exists():
        try:
            meta = joblib.load(config.MODEL_META_FILE)
            data_parts.append("```json")
            data_parts.append(json.dumps(meta, indent=2, default=str))
            data_parts.append("```")
        except Exception as exc:
            data_parts.append(f"_Failed to load model_meta.pkl: {exc}_")
    else:
        data_parts.append("_model_meta.pkl not found._")
    data_parts.append("")

    data_parts.append("## 2. Forward Projections & Graded Results (`data/historical_projections.csv`)")
    if config.PROJECTIONS_LOG_FILE.exists():
        try:
            df = pd.read_csv(config.PROJECTIONS_LOG_FILE, dtype={"game_id": str})
            compact_cols = [
                c
                for c in (
                    "game_date",
                    "game_state",
                    "away_team_name",
                    "home_team_name",
                    "proj_home_margin",
                    "proj_total_pts",
                    "book_spread",
                    "book_total",
                    "odds_provider",
                    "spread_pick_side",
                    "spread_pick_line",
                    "spread_pick_juice",
                    "spread_edge_pts",
                    "is_sweet_spot",
                    "total_pick_side",
                    "total_pick_line",
                    "total_edge_pts",
                    "ml_pick_side",
                    "ml_pick_odds",
                    "ml_edge_pct",
                    "ml_model_prob",
                    "actual_away_pts",
                    "actual_home_pts",
                    "spread_result",
                    "spread_units",
                    "total_result",
                    "total_units",
                    "ml_result",
                    "ml_units",
                    "graded",
                )
                if c in df.columns
            ]
            sub = df[compact_cols].tail(max_csv_rows)
            data_parts.append(f"Total logged rows: {len(df)} (showing latest {len(sub)})")
            data_parts.append("```csv")
            data_parts.append(sub.to_csv(index=False).strip())
            data_parts.append("```")
        except Exception as exc:
            data_parts.append(f"_Failed to read historical_projections.csv: {exc}_")
    else:
        data_parts.append("_historical_projections.csv not created yet._")

    data_text = "\n".join(data_parts).strip() + "\n"
    AUDIT_DATA_FILE.write_text(data_text, encoding="utf-8")

    # 3. Lightweight Index File
    index_text = (
        "# DeepSeek Audit Files (2-Part Split)\n\n"
        f"Updated: {now_ct}\n\n"
        "Upload **both** files below into DeepSeek so nothing gets truncated:\n"
        f"1. `reports/audit_part1_code.md` ({len(code_text) / 1024.0:.1f} KB — 100% of Python code + audit prompt)\n"
        f"2. `reports/audit_part2_data.md` ({len(data_text) / 1024.0:.1f} KB — 5-fold CV metadata + graded CSV)\n"
    )
    AUDIT_INDEX_FILE.write_text(index_text, encoding="utf-8")
    logger.info(
        "Exported 2-part DeepSeek audit files: part1=%.1f KB, part2=%.1f KB.",
        len(code_text) / 1024.0,
        len(data_text) / 1024.0,
    )
    return AUDIT_CODE_FILE
```
