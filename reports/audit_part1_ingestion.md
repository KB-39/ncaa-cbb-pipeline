# Audit Part 1 — Config & ESPN Ingestion (`v3.3-hardened`)
Generated: Dec 6, 2026 11:32 AM CST

## Audit Prompt
```text
Act as an institutional Quantitative Sports Betting Researcher and Senior Python Engineer.
Audit this upgraded v3.3-hardened NCAA D-I Men's Basketball pipeline brutally and honestly.

Four compact files are provided (~28 KB each, 100% untruncated):
- audit_part1_ingestion.md: Audit prompt + config.py + data_fetcher.py
- audit_part2_math.md: features.py + models.py
- audit_part3_execution.md: predict.py + forward_log.py + run_pipeline.py
- audit_part4_ui_and_data.md: signals.py + model_meta.pkl CV JSON + latest historical_projections.csv rows

Verify all P0/P1/P2 fixes and check for ANY remaining defects:
1. Odds & Scraping: Verify source-first odds priority (no scoreboard/pickcenter mixing), removal of alternateDisplayValue fallback, strict [90,220] / [-65,65] / abs>=100 bounds, and multi-source injury + competitive-game DNP logging.
2. SOS & Train-Serve Parity: Verify _solve_sos_state parity (< snapshot_before_date), Four Factors on Margin & Totals, regime-pure nested walk-forward CV (no offseason-spanning fold), wider Ridge grid, and separate resid_mean / resid_std.
3. Execution & Guards: Verify OOD PASS (<3g), strict same-side spread+ML de-correlation, runtime guard assertions (audit_active_picks), append-only pick_history_snapshots.csv, and ML skip telemetry.
4. Remaining Risks: Identify any remaining structural flaws or quantitative risks.
```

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
