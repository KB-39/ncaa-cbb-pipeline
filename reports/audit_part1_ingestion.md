# Audit Part 1 — Config & ESPN Ingestion (`5.2-production`)
Generated: Dec 25, 2026 12:35 AM CST

## Audit Prompt
```text
Act as an elite Quantitative Sports Betting Researcher, Senior Statistician, and Principal Python Engineer.
Audit this production-grade NCAA D-I Men's Basketball quantitative prediction pipeline brutally and honestly.

Check every single item below across the provided files:
1. Data Integrity & Leakage: Verify .shift(1), point-in-time SOS solver parity (_solve_sos_state), trailing league baselines, 7-day schedule fatigue, open/current odds extraction, and regime-pure walk-forward validation. Confirm zero lookahead bias or train-serve skew.
2. Mathematical Formulation: Verify 40-min/2-half/OT possession formulas, HCA-neutralized SOS, shot-quality & 3PT% luck regression, transitioning D-I priors, schedule-strength interaction, venue-specific HCA, team volatility tracking, anti-symmetric Margin RidgeCV with concave precision shrinkage, era-centered 40-min regulation Totals with decoupled pace/efficiency horizons, 2-component Regulation+OT mixture CDF, Power-method de-vigging, Probit Bayesian ML updating, and 6-feature heteroscedastic sigma.
3. Injury & Availability Coverage: Verify full-season player minutes + AST extraction, share_in_rating decay vs multi-game unlisted DNPs, CBS/Covers/ESPN team-endpoint merging with exact athlete_id resolution, and Google News RSS News Watch alerts.
4. Odds & Risk Guards: Verify source-first odds selection, line bounds [-65, 65] / [90, 220], buy-game caps (>16.5 pt), divergence caps, toxic adverse-steam guards (spread & total), juice-adjusted edge floors, de-correlation rules, fractional Kelly sizing, and runtime guard assertions.
5. Execution & Grading: Verify sticky pre-game lines, immutable locked signals, CLV tracking, ID/team-keyed grading (neutral-site resilience), and append-only snapshot audit trail.
```

### File: `config.py`
```python
"""Central configuration for the NCAA D-I Men's Basketball Quant Pipeline."""

from pathlib import Path

# ==============================================================================
# 1. VERSION, P&L LEDGER & REPOSITORY PATHS
# ==============================================================================
MODEL_VERSION = "5.2-production"
LIVE_PNL_START_DATE = "2026-12-13"

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

HISTORICAL_GAMES_FILE = DATA_DIR / "historical_games.parquet"
DI_TEAMS_FILE = DATA_DIR / "di_teams.json"
PROJECTIONS_LOG_FILE = DATA_DIR / "historical_projections.csv"
PICK_HISTORY_SNAPSHOTS_FILE = DATA_DIR / "pick_history_snapshots.csv"

MODEL_MARGIN_FILE = MODELS_DIR / "model_margin.pkl"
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
REQUEST_TIMEOUT = 8
MAX_RETRIES = 2
BACKOFF_FACTOR = 0.4
MAX_WORKERS = 8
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

PRIOR_GAMES_WEIGHT = 5.5
FOUR_FACTOR_PRIOR_WEIGHT = 6.0
PRIOR_FTA_WEIGHT = 80.0
PRIOR_OFF_FG3A_WEIGHT = 220.0
PRIOR_DEF_FG3A_WEIGHT = 420.0
PRIOR_SEASON_CARRYOVER_DECAY = 0.42
FOUR_FACTOR_CARRYOVER_DECAY = 0.25

# Empirical Team Volatility & Venue HCA priors
PRIOR_VOL_WEIGHT = 8.0
DEFAULT_TEAM_VOL = 13.5
PRIOR_HCA_GAMES_WEIGHT = 25.0
HCA_CARRYOVER_DECAY = 0.65

# First-year transitioning D-II -> D-I prior penalty (pts / 100 poss)
TRANSITION_DI_ORTG_PENALTY = 7.0
TRANSITION_DI_DRTG_PENALTY = 7.0

SOS_ITERATIONS = 10
FOUR_FACTOR_SOS_ITERATIONS = 6
SOS_HCA_HALF_ORTG = 2.30
SOS_RECENCY_HALF_LIFE_DAYS = 0.0
SOS_3PT_LUCK_DAMP_WEIGHT = 0.0
PACE_TEMPO_ADJ_COEF = 0.85
BLOWOUT_CAP_MARGIN = 32.0

ROLLING_WINDOW_10 = 10
ROLLING_WINDOW_5 = 5

SPREAD_SEASON_WEIGHT = 0.70
SPREAD_RECENT10_WEIGHT = 0.30

# Decoupled Totals Horizons: stable efficiency (70/30), responsive pace (60/25/15)
TOTAL_EFF_SEASON_WEIGHT = 0.70
TOTAL_EFF_RECENT10_WEIGHT = 0.30
TOTAL_PACE_SEASON_WEIGHT = 0.60
TOTAL_PACE_RECENT10_WEIGHT = 0.25
TOTAL_PACE_RECENT5_WEIGHT = 0.15

# Legacy aliases for audit compatibility
TOTAL_SEASON_WEIGHT = TOTAL_EFF_SEASON_WEIGHT
TOTAL_RECENT10_WEIGHT = TOTAL_EFF_RECENT10_WEIGHT
TOTAL_RECENT5_WEIGHT = 0.0

# Two-Component Regulation + Overtime Mixture Model (eliminates Mean > Median Over bias)
OT_BASE_PROB_CLOSE = 0.085
OT_PROB_SCALE_MARGIN = 10.0
OT_AVG_ADDED_PTS = 16.5
OT_EXTRA_SIGMA = 6.5

# Prevent double-counting lagging CV drift on top of full-data refit models
APPLY_CV_RESID_BIAS_LIVE = False

# Identity shrinkage (no artificial tail compression)
SPREAD_SHRINKAGE_THRESHOLD = 999.0
SPREAD_SHRINKAGE_FACTOR = 1.0

MIN_TRAINING_GAMES_PLAYED = 3
RECENCY_HALF_LIFE_DAYS = 240.0


# ==============================================================================
# 8. ODDS BOUNDS, CONDITIONAL EV & RISK GUARDS
# ==============================================================================
MIN_AMERICAN_ODDS_ABS = 100
MAX_AMERICAN_ODDS_ABS = 25000
DEFAULT_JUICE = -110
MAX_VALID_SPREAD_ABS = 65.0
MIN_VALID_TOTAL = 90.0
MAX_VALID_TOTAL = 220.0
TOTAL_PLAUSIBILITY_MAX_DEV = 35.0

# Spread precision & concave Bayesian saturation (tightened to OOS-verified Sweet Spot)
SPREAD_EDGE_SIGMA_MULT = 0.36
SPREAD_EDGE_THRESHOLD = 4.3
MIN_SPREAD_EDGE_PCT = 3.5
SPREAD_MAX_SANE_EDGE = 6.5
SPREAD_PRECISION_WEIGHT = 0.48
SPREAD_CONCAVE_SCALE = 7.5
MAX_ACTIVE_BOOK_SPREAD = 14.0

# Toxic adverse steam guards (open -> current movement against our pick)
MAX_ADVERSE_SPREAD_STEAM_PTS = 1.5
MAX_ADVERSE_TOTAL_STEAM_PTS = 2.0

SWEET_SPOT_EDGE_MIN = 4.3
SWEET_SPOT_EDGE_MAX = 6.5
SWEET_SPOT_MAX_BOOK_SPREAD = 14.0

# Totals EV priced via exact Regulation+OT Mixture CDF (calibrated ~0.38*sigma_reg)
TOTAL_EDGE_SIGMA_MULT = 0.38
TOTAL_EDGE_THRESHOLD = 6.0
MIN_TOTAL_EDGE_PCT = 3.0
TOTAL_MAX_SANE_EDGE = 11.0

# Moneyline Probit Bayesian Updating + Power De-Vig + Fractional Kelly
# Aligned to SPREAD_EDGE_THRESHOLD (4.3) to eliminate 3.0-4.3 negative-EV dead zone
ML_POSTERIOR_WEIGHT = 0.22
ML_EDGE_THRESHOLD = 0.025
ML_MIN_SPREAD_GAP = 4.3
ML_MIN_WIN_PROB = 0.35
ML_MAX_CHALK_ODDS = -220
ML_MAX_DOG_ODDS = 300

KELLY_FRACTION = 0.25
MAX_STAKE_UNITS = 1.0

DEFAULT_SPREAD_SIGMA = 11.6
DEFAULT_TOTAL_SIGMA = 15.8

# ==============================================================================
# 9. MULTI-SOURCE INJURIES, FULL-SEASON DNP TRACKING & NEWS WATCH
# ==============================================================================
ENABLE_TEAM_INJURY_POLL = True
ENABLE_CBS_INJURY_SCRAPE = True
ENABLE_COVERS_INJURY_SCRAPE = True
ENABLE_NEWS_WATCH_RSS = True
NEWS_WATCH_LOOKBACK_HOURS = 48

# Full current season player-minute retention (catches multi-week unlisted illnesses)
PLAYER_MINUTES_LOOKBACK_DAYS = 180
INJURY_ACTIVE_LOOKBACK_DAYS = 180
INJURY_GHOST_MIN_TEAM_GAMES = 3
INJURY_ALLOWED_STATUSES = ("Out", "Doubtful")
INJURY_MAX_GAME_IMPACT_PTS = 5.0
INJURY_TOTAL_MULT = 0.35
INJURY_MULTI_GAME_DECAY = 0.72

RECENT_DNP_LOOKBACK_DAYS = 7
RECENT_DNP_MIN_MPG = 18.0
RECENT_DNP_MIN_PPG = 7.5
RECENT_DNP_MIN_APG = 3.5
RECENT_DNP_MAX_PREV_WIN_MARGIN = 15.0
RECENT_DNP_1G_MULT = 0.40
RECENT_DNP_MULTI_MULT = 1.00
RECENT_DNP_IMPACT_MULT = RECENT_DNP_1G_MULT
```

### File: `data_fetcher.py`
```python
"""ESPN NCAA D-I ingestion, coherent open/live odds, multi-source injuries & news watch."""

from __future__ import annotations

import html as html_lib
import json
import logging
import re
import unicodedata
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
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
    "espnbet",
    "draftkings",
    "fanduel",
    "caesars",
    "betmgm",
)
_SIMULATOR_PROVIDERS = ("numberfire", "teamrankings", "bpi")

_CBS_INJURIES_URL = "https://www.cbssports.com/college-basketball/injuries/"
_COVERS_INJURIES_URL = "https://www.covers.com/sport/basketball/ncaab/injuries"
_GOOGLE_NEWS_RSS_URL = "https://news.google.com/rss/search"
_INJURY_NEWS_RE = re.compile(
    r"\b(out|injur\w*|illness|sick|virus|flu|sidelined|suspend\w*|will miss|miss\w* game|"
    r"ruled out|doubtful|questionable|game-time decision|gtd|concussion|ankle|knee|hamstring|foot|shoulder|torn)\b",
    re.IGNORECASE,
)


# ==============================================================================
# 1. HTTP SESSION & TIMEZONE HELPERS
# ==============================================================================
def build_espn_session() -> requests.Session:
    """Create a pooled requests.Session with bounded retries for cloud execution."""
    session = requests.Session()
    retry = Retry(
        total=config.MAX_RETRIES,
        connect=config.MAX_RETRIES,
        read=config.MAX_RETRIES,
        status=config.MAX_RETRIES,
        backoff_factor=config.BACKOFF_FACTOR,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
        respect_retry_after_header=False,
    )
    adapter = HTTPAdapter(
        max_retries=retry,
        pool_connections=max(8, config.MAX_WORKERS * 2),
        pool_maxsize=max(8, config.MAX_WORKERS * 2),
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


def fetch_text(
    session: requests.Session,
    url: str,
    params: dict[str, Any] | None = None,
    timeout: int = 6,
) -> str | None:
    """Perform a safe GET request returning raw text/HTML/XML or None."""
    try:
        resp = session.get(url, params=params, timeout=timeout)
        if resp.status_code != 200:
            return None
        return resp.text
    except Exception as exc:
        logger.debug("Text request failed (%s): %s", url, exc)
        return None


def get_eastern_today() -> date:
    """Return current calendar date in US Eastern time."""
    return datetime.now(ZoneInfo(config.EASTERN_TZ)).date()


def get_central_now_str() -> str:
    """Return formatted current timestamp in US Central time."""
    now_ct = datetime.now(ZoneInfo(config.CENTRAL_TZ))
    tz_abbr = now_ct.tzname() or "CT"
    return now_ct.strftime(f"%b %d, %Y %I:%M %p {tz_abbr}").replace(" 0", " ")


def _get_active_season_start(today_et: date) -> str:
    """Return YYYY-MM-DD start date of the active NCAA D-I season."""
    today_iso = today_et.isoformat()
    for _, (s_start, s_end) in sorted(config.SEASONS.items()):
        if s_start <= today_iso <= s_end:
            return s_start
    past_starts = [s_start for s_start, _ in config.SEASONS.values() if s_start <= today_iso]
    if past_starts:
        return max(past_starts)
    lookback = int(getattr(config, "PLAYER_MINUTES_LOOKBACK_DAYS", 180))
    return (today_et - timedelta(days=lookback)).isoformat()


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
    """Reject values with abs(val) < 100 or abs(val) > 25000."""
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
    if abs(num) < config.MIN_AMERICAN_ODDS_ABS or abs(num) > config.MAX_AMERICAN_ODDS_ABS:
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
    if isinstance(val, str):
        s = val.strip().lstrip("OoUu")
        num = safe_float(s)
    else:
        num = safe_float(val)
    if num is None or not (config.MIN_VALID_TOTAL <= num <= config.MAX_VALID_TOTAL):
        return None
    return float(num)


def _norm_provider_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name or "").lower())


def _norm_text_key(name: str) -> str:
    raw = unicodedata.normalize("NFKD", html_lib.unescape(str(name or "")))
    s = raw.encode("ascii", "ignore").decode("ascii").lower()
    s = re.sub(r"\bst\.?(?=\s|$)", "state", s)
    s = re.sub(r"\b(jr|sr|ii|iii|iv|v)\.?$", "", s.strip())
    return re.sub(r"[^a-z0-9]", "", s)


def _provider_rank(odd_entry: dict[str, Any]) -> tuple[int, int]:
    """Rank ESPN odds providers so real sportsbooks beat predictive simulators."""
    provider = odd_entry.get("provider") or {}
    norm_name = _norm_provider_key(str(provider.get("name") or ""))
    priority = safe_int(provider.get("priority"), 99)

    if any(sim in norm_name for sim in _SIMULATOR_PROVIDERS):
        return (2, priority)
    for idx, pref in enumerate(_PREFERRED_BOOK_PROVIDERS):
        if pref in norm_name:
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
    """Extract Spread, Total, Juice, ML & Opening Lines from ONE coherent sportsbook entry."""
    home_odds = primary_odd.get("homeTeamOdds") or {}
    away_odds = primary_odd.get("awayTeamOdds") or {}
    home_cur = home_odds.get("current") or {}
    away_cur = away_odds.get("current") or {}
    odd_cur = primary_odd.get("current") or {}

    nested_ps = primary_odd.get("pointSpread") or {}
    nested_tot = primary_odd.get("total") or {}
    nested_ml = primary_odd.get("moneyline") or {}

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

    open_spread = None
    for cand in (
        ((nested_ps.get("home") or {}).get("open") or {}).get("line"),
        ((home_odds.get("open") or {}).get("pointSpread") or {}).get("alternateDisplayValue"),
        (home_odds.get("open") or {}).get("spread"),
    ):
        val = parse_point_spread_value(cand)
        if val is not None:
            open_spread = val
            break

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

    open_total = None
    for cand in (
        ((nested_tot.get("over") or {}).get("open") or {}).get("line"),
        (primary_odd.get("open") or {}).get("overUnder"),
    ):
        val = parse_total_line_value(cand)
        if val is not None:
            open_total = val
            break

    home_spread_juice = None
    for cand in (
        home_odds.get("spreadOdds"),
        (home_cur.get("spread") or {}).get("american"),
        ((nested_ps.get("home") or {}).get("close") or {}).get("odds"),
        ((nested_ps.get("home") or {}).get("open") or {}).get("odds"),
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
        ((nested_ps.get("away") or {}).get("open") or {}).get("odds"),
    ):
        odds_val = parse_american_odds(cand)
        if odds_val is not None:
            away_spread_juice = odds_val
            break

    over_juice = None
    for cand in (
        primary_odd.get("overOdds"),
        (odd_cur.get("over") or {}).get("american"),
        ((nested_tot.get("over") or {}).get("close") or {}).get("odds"),
        ((nested_tot.get("over") or {}).get("open") or {}).get("odds"),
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
        ((nested_tot.get("under") or {}).get("open") or {}).get("odds"),
    ):
        odds_val = parse_american_odds(cand)
        if odds_val is not None:
            under_juice = odds_val
            break

    home_ml = None
    for cand in (
        home_odds.get("moneyLine"),
        (home_cur.get("moneyLine") or {}).get("american"),
        ((nested_ml.get("home") or {}).get("close") or {}).get("odds"),
        ((nested_ml.get("home") or {}).get("open") or {}).get("odds"),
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
        ((nested_ml.get("away") or {}).get("open") or {}).get("odds"),
    ):
        odds_val = parse_american_odds(cand)
        if odds_val is not None:
            away_ml = odds_val
            break

    if book_spread is not None and home_ml is not None and away_ml is not None:
        if (home_ml <= -180 and away_ml >= 140 and book_spread >= 3.0) or (
            away_ml <= -180 and home_ml >= 140 and book_spread <= -3.0
        ):
            logger.warning(
                "Cross-market odds mismatch rejected (spread=%.1f, home_ml=%d, away_ml=%d)",
                book_spread,
                home_ml,
                away_ml,
            )
            book_spread = None

    if open_spread is not None and book_spread is not None and abs(open_spread - book_spread) > 12.0:
        open_spread = None
    if open_total is not None and book_total is not None and abs(open_total - book_total) > 15.0:
        open_total = None

    provider_name = str((primary_odd.get("provider") or {}).get("name") or "").strip()
    return {
        "book_spread": book_spread,
        "book_total": book_total,
        "open_spread": open_spread,
        "open_total": open_total,
        "home_spread_juice": home_spread_juice,
        "away_spread_juice": away_spread_juice,
        "over_juice": over_juice,
        "under_juice": under_juice,
        "home_ml": home_ml,
        "away_ml": away_ml,
        "odds_provider": provider_name or None,
    }


def extract_odds_from_list(odds_list: list[dict[str, Any]] | None) -> dict[str, Any]:
    """Select single highest-priority real sportsbook offering coherent lines."""
    empty_res: dict[str, Any] = {
        "book_spread": None,
        "book_total": None,
        "open_spread": None,
        "open_total": None,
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
        if not any(
            sim in _norm_provider_key(str((o.get("provider") or {}).get("name") or ""))
            for sim in _SIMULATOR_PROVIDERS
        )
    ]
    if not real_books:
        return empty_res

    best_parsed: dict[str, Any] | None = None
    best_completeness = -1
    for entry in real_books:
        parsed = _extract_single_provider_odds(entry)
        score = _odds_completeness_score(parsed)
        if score >= 10:
            return parsed
        if score > best_completeness:
            best_completeness = score
            best_parsed = parsed

    return best_parsed if best_parsed is not None else empty_res


# ==============================================================================
# 3. DIVISION I TEAM DIRECTORY (KEYED BY NUMERIC TEAM ID)
# ==============================================================================
def fetch_di_teams(session: requests.Session | None = None) -> dict[str, dict[str, str]]:
    """Fetch official NCAA Division I team catalog from ESPN."""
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
    """Fetch all Division I games for a single Eastern date (YYYY-MM-DD)."""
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
    """Extract per-player minutes, scoring & assists for full-season DNP tracking."""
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
        ast_idx = labels.index("AST") if "AST" in labels else None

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
            ast = (
                safe_int(stats[ast_idx], 0)
                if ast_idx is not None and ast_idx < len(stats)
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
                        "ast": ast,
                    }
                )
    return rows


def parse_summary_to_game_record(
    event_meta: dict[str, Any],
    summary_json: dict[str, Any],
    collect_player_minutes: bool = False,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Parse ESPN summary JSON into a validated 40-min/OT-adjusted game box score."""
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
# 5. HISTORICAL BACKFILL & FULL-SEASON PLAYER MINUTES SYNC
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
        if "ast" not in combined.columns:
            combined["ast"] = 0
        combined["ast"] = combined["ast"].fillna(0).astype(int)
        combined = combined[combined["game_date"] >= cutoff_date].drop_duplicates(
            subset=["game_id", "team_id", "athlete_id"],
            keep="last",
        )
        combined.to_parquet(RECENT_PLAYER_MINUTES_FILE, index=False)
    return combined


def sync_historical_games(
    di_teams: dict[str, dict[str, str]] | None = None,
    force_full: bool = False,
) -> pd.DataFrame:
    """Sync 100% real completed NCAA D-I games & full-season player minutes/assists."""
    config.ensure_directories()
    session = build_espn_session()
    try:
        di_map = di_teams or fetch_di_teams(session)
        today_et = get_eastern_today()
        minutes_cutoff = _get_active_season_start(today_et)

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

        needs_ast_upgrade = (not mins_df.empty) and ("ast" not in mins_df.columns)
        existing_ids = set(hist_df["game_id"].tolist()) if not hist_df.empty else set()

        incremental_from: date | None = None
        if not hist_df.empty and not force_full:
            latest_saved = date.fromisoformat(str(hist_df["game_date"].max()))
            incremental_from = latest_saved - timedelta(days=config.INCREMENTAL_LOOKBACK_DAYS)

        dates_to_scan = _enumerate_season_dates(today_et, incremental_from=incremental_from)
        completed_candidates: list[dict[str, Any]] = []

        if dates_to_scan:
            logger.info("Scanning %d ESPN scoreboard dates for completed D-I games...", len(dates_to_scan))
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

        if not hist_df.empty:
            season_games = hist_df[hist_df["game_date"] >= minutes_cutoff].to_dict(orient="records")
            if mins_df.empty or needs_ast_upgrade:
                missing_mins_games = season_games
            else:
                cached_minutes_gids = set(mins_df["game_id"].astype(str).tolist())
                missing_mins_games = [
                    g for g in season_games
                    if str(g["game_id"]) not in cached_minutes_gids
                ]
            if missing_mins_games:
                logger.info(
                    "Backfilling full-season player minutes/assists for %d games (>= %s)...",
                    len(missing_mins_games),
                    minutes_cutoff,
                )
                completed_candidates.extend(missing_mins_games)

        seen_candidates: dict[str, dict[str, Any]] = {}
        for ev in completed_candidates:
            seen_candidates[str(ev["game_id"])] = ev
        to_fetch = list(seen_candidates.values())

        if not to_fetch:
            logger.info("Historical game cache is already up to date (%d games).", len(hist_df))
            return hist_df

        logger.info("Fetching %d D-I box scores in parallel...", len(to_fetch))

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
                    if rec is not None and str(rec["game_id"]) not in existing_ids:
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
                existing_ids.update(chunk_df["game_id"].tolist())

            if new_player_mins or not mins_df.empty:
                mins_df = _save_recent_player_minutes(mins_df, new_player_mins, minutes_cutoff)

            logger.info(
                "Historical checkpoint: +%d games, +%d player minute rows (total_games=%d).",
                len(new_records),
                len(new_player_mins),
                len(hist_df),
            )

        logger.info("Historical sync complete: added %d games (total=%d).", total_added, len(hist_df))
        return hist_df
    finally:
        session.close()


# ==============================================================================
# 6. LIVE SLATE, SOURCE-FIRST ODDS & MULTI-SOURCE INJURIES / FULL-SEASON DNPs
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
) -> list[dict[str, Any]]:
    """Extract team injury entries embedded inside a game summary payload."""
    entries: list[dict[str, Any]] = []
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
            inj_date = str(inj.get("date") or "")[:10]
            if aid and status:
                entries.append(
                    {
                        "team_id": team_id,
                        "athlete_id": aid,
                        "athlete_name": aname,
                        "status": status,
                        "inj_date": inj_date,
                        "source": "summary",
                        "source_priority": 0,
                    }
                )
    return entries


def _fetch_team_endpoint_injuries(
    session: requests.Session,
    team_ids: set[str],
) -> list[dict[str, Any]]:
    """Poll ESPN per-team /teams/{id}/injuries endpoint in parallel."""
    if not team_ids:
        return []

    entries: list[dict[str, Any]] = []

    def _pull_injuries(tid: str) -> list[dict[str, Any]]:
        url = f"{config.ESPN_TEAMS_URL}/{tid}/injuries"
        payload = fetch_json(session, url)
        if not payload:
            return []
        found: list[dict[str, Any]] = []
        raw_items = payload.get("injuries") or payload.get("items") or []
        for item in raw_items:
            if not isinstance(item, dict):
                continue
            athlete = item.get("athlete") or {}
            aid = str(athlete.get("id") or "").strip()
            aname = str(athlete.get("displayName") or athlete.get("shortName") or "").strip()
            status = str(item.get("status") or "").strip()
            inj_date = str(item.get("date") or "")[:10]
            if aid and status:
                found.append(
                    {
                        "team_id": tid,
                        "athlete_id": aid,
                        "athlete_name": aname,
                        "status": status,
                        "inj_date": inj_date,
                        "source": "team_endpoint",
                        "source_priority": 1,
                    }
                )
        return found

    with ThreadPoolExecutor(max_workers=config.MAX_WORKERS) as pool:
        futures = [pool.submit(_pull_injuries, tid) for tid in sorted(team_ids)]
        for fut in as_completed(futures):
            try:
                entries.extend(fut.result())
            except Exception:
                pass
    return entries


def _build_team_name_lookup() -> dict[str, str]:
    """Build normalized team name -> team_id map from cached D-I directory."""
    if not config.DI_TEAMS_FILE.exists():
        return {}
    try:
        with open(config.DI_TEAMS_FILE, "r", encoding="utf-8") as fh:
            di_map = json.load(fh)
    except Exception:
        return {}
    lookup: dict[str, str] = {}
    for tid, info in di_map.items():
        for field in ("shortDisplayName", "displayName"):
            raw = str(info.get(field) or "").strip()
            if not raw:
                continue
            key = _norm_text_key(raw)
            if key and key not in lookup:
                lookup[key] = str(tid)
            if field == "displayName" and " " in raw:
                parts = raw.split()
                if len(parts) >= 2:
                    school_only = _norm_text_key(" ".join(parts[:-1]))
                    if school_only and school_only not in lookup:
                        lookup[school_only] = str(tid)
    return lookup


def _strip_html(raw: str) -> str:
    txt = re.sub(r"<[^>]+>", " ", raw)
    return re.sub(r"\s+", " ", html_lib.unescape(txt)).strip()


def _resolve_athlete_id(
    name_map: dict[tuple[str, str], str],
    tid: str,
    player_name: str,
) -> str | None:
    pkey = _norm_text_key(player_name)
    if not pkey:
        return None
    return name_map.get((tid, pkey))


def _fetch_cbs_injuries(
    session: requests.Session,
    slate_team_ids: set[str],
    team_lookup: dict[str, str],
    athlete_lookup: dict[tuple[str, str], str],
) -> list[dict[str, Any]]:
    """Best-effort pure-stdlib scraper for CBS Sports CBB injury tables."""
    if not team_lookup or not athlete_lookup:
        return []
    page = fetch_text(session, _CBS_INJURIES_URL, timeout=6)
    if not page:
        return []

    entries: list[dict[str, Any]] = []
    sections = re.split(r'class="TeamName"[^>]*>', page)
    for sec in sections[1:]:
        hdr_match = re.match(r"(.+?)</(?:span|div|a|h\d)>", sec, re.DOTALL)
        if not hdr_match:
            continue
        t_name = _strip_html(hdr_match.group(1))
        tid = team_lookup.get(_norm_text_key(t_name))
        if not tid or (slate_team_ids and tid not in slate_team_ids):
            continue
        for row_html in re.findall(r'<tr[^>]*class="[^"]*TableBase-bodyTr[^"]*"[^>]*>(.*?)</tr>', sec, re.DOTALL):
            cells = [_strip_html(c) for c in re.findall(r"<td[^>]*>(.*?)</td>", row_html, re.DOTALL)]
            if len(cells) < 4:
                continue
            p_name = cells[0].split(" - ")[0].strip()
            status_txt = cells[-1]
            status_norm = _normalize_injury_status(status_txt)
            if status_norm not in config.INJURY_ALLOWED_STATUSES:
                continue
            aid = _resolve_athlete_id(athlete_lookup, tid, p_name)
            if aid:
                entries.append(
                    {
                        "team_id": tid,
                        "athlete_id": aid,
                        "athlete_name": p_name,
                        "status": status_norm,
                        "inj_date": "",
                        "source": "cbs",
                        "source_priority": 1,
                    }
                )
    return entries


def _fetch_covers_injuries(
    session: requests.Session,
    slate_team_ids: set[str],
    team_lookup: dict[str, str],
    athlete_lookup: dict[tuple[str, str], str],
) -> list[dict[str, Any]]:
    """Best-effort pure-stdlib scraper for Covers.com CBB injury tables."""
    if not team_lookup or not athlete_lookup:
        return []
    page = fetch_text(session, _COVERS_INJURIES_URL, timeout=6)
    if not page:
        return []

    entries: list[dict[str, Any]] = []
    team_blocks = re.findall(
        r'class="covers-CoversMatchups-teamName[^"]*"[^>]*>(.*?)</[^>]+>(.*?)(?=class="covers-CoversMatchups-teamName|$)',
        page,
        re.DOTALL,
    )
    for t_hdr, body in team_blocks:
        t_name = _strip_html(t_hdr)
        tid = team_lookup.get(_norm_text_key(t_name))
        if not tid or (slate_team_ids and tid not in slate_team_ids):
            continue
        for row_html in re.findall(r"<tr[^>]*>(.*?)</tr>", body, re.DOTALL):
            cells = [_strip_html(c) for c in re.findall(r"<td[^>]*>(.*?)</td>", row_html, re.DOTALL)]
            if len(cells) < 3:
                continue
            p_name = cells[0]
            status_norm = _normalize_injury_status(" ".join(cells[1:4]))
            if status_norm not in config.INJURY_ALLOWED_STATUSES:
                continue
            aid = _resolve_athlete_id(athlete_lookup, tid, p_name)
            if aid:
                entries.append(
                    {
                        "team_id": tid,
                        "athlete_id": aid,
                        "athlete_name": p_name,
                        "status": status_norm,
                        "inj_date": "",
                        "source": "covers",
                        "source_priority": 1,
                    }
                )
    return entries


def fetch_todays_slate(
    target_date: str | None = None,
    di_teams: dict[str, dict[str, str]] | None = None,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Fetch today's US Eastern D-I slate with source-first coherent odds selection."""
    session = build_espn_session()
    try:
        di_map = di_teams or fetch_di_teams(session)
        date_iso = target_date or get_eastern_today().isoformat()
        games = fetch_scoreboard_day(session, date_iso, di_teams=di_map)
        if not games:
            logger.info("No D-I games found on ESPN scoreboard for %s.", date_iso)
            return pd.DataFrame(), []

        to_enrich = [g for g in games if _needs_summary_enrichment(g)]
        raw_injuries: list[dict[str, Any]] = []

        odds_fields = (
            "book_spread",
            "book_total",
            "open_spread",
            "open_total",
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

                    sb_score = _odds_completeness_score(game)
                    pick_odds = extract_odds_from_list(summ.get("pickcenter"))
                    pc_score = _odds_completeness_score(pick_odds)
                    if pc_score > sb_score:
                        for f in odds_fields:
                            game[f] = pick_odds[f]
                    else:
                        same_book = (
                            not game.get("odds_provider")
                            or _norm_provider_key(str(pick_odds.get("odds_provider") or ""))
                            == _norm_provider_key(str(game.get("odds_provider") or ""))
                        )
                        if same_book:
                            for f in ("open_spread", "open_total"):
                                if game.get(f) is None and pick_odds.get(f) is not None:
                                    game[f] = pick_odds[f]

                    raw_injuries.extend(_extract_injuries_from_summary(summ))

        slate_df = (
            pd.DataFrame(games)
            .drop_duplicates(subset=["game_id"])
            .sort_values(["tipoff_utc", "game_id"])
            .reset_index(drop=True)
        )
        logger.info("Loaded %d D-I slate games for %s (ET).", len(slate_df), date_iso)
        return slate_df, raw_injuries
    finally:
        session.close()


def _normalize_injury_status(raw_status: str) -> str:
    """Map ESPN/CBS/Covers MBB injury labels cleanly."""
    s = str(raw_status or "").strip().title()
    if "Out" in s or "Suspend" in s or "Season" in s or "Indefinite" in s:
        return "Out"
    if "Doubtful" in s:
        return "Doubtful"
    return s


def _compute_team_player_recency(
    recent_df: pd.DataFrame,
) -> tuple[
    dict[str, list[tuple[str, str]]],
    dict[tuple[str, str], dict[str, Any]],
    dict[tuple[str, str], str],
]:
    """Build per-team ordered games, full-season player history & name lookup."""
    if recent_df.empty:
        return {}, {}, {}

    if "ast" not in recent_df.columns:
        recent_df = recent_df.copy()
        recent_df["ast"] = 0

    team_games: dict[str, list[tuple[str, str]]] = {}
    player_stats: dict[tuple[str, str], dict[str, Any]] = {}
    athlete_lookup: dict[tuple[str, str], str] = {}

    for tid, tgrp in recent_df.groupby("team_id"):
        tid_s = str(tid)
        ordered = (
            tgrp[["game_id", "game_date"]]
            .drop_duplicates()
            .sort_values(["game_date", "game_id"])
        )
        g_list = [(str(r["game_id"]), str(r["game_date"])) for r in ordered.to_dict(orient="records")]
        team_games[tid_s] = g_list
        gids_ordered = [g[0] for g in g_list]

        for aid, agrp in tgrp.groupby("athlete_id"):
            aid_s = str(aid)
            played_gids = set(agrp["game_id"].astype(str))
            missed_consec = 0
            for gid_check in reversed(gids_ordered):
                if gid_check in played_gids:
                    break
                missed_consec += 1

            agrp_sorted = agrp.sort_values(["game_date", "game_id"])
            last_row = agrp_sorted.iloc[-1]
            aname = str(last_row.get("athlete_name") or "").strip()
            if aname:
                athlete_lookup[(tid_s, _norm_text_key(aname))] = aid_s

            player_stats[(tid_s, aid_s)] = {
                "games_szn": int(agrp["game_id"].nunique()),
                "total_min_szn": float(agrp["minutes"].sum()),
                "total_pts_szn": float(agrp["pts"].sum()),
                "total_ast_szn": float(agrp["ast"].fillna(0.0).sum()),
                "last_played_gid": str(last_row["game_id"]),
                "last_played_date": str(last_row["game_date"]),
                "last_game_mins": float(last_row["minutes"]),
                "missed_consec": int(missed_consec),
            }

    return team_games, player_stats, athlete_lookup


def _compute_share_in_rating(games_with_player: int, team_games: int) -> float:
    """
    Fraction of the team's effective season rating still containing games the
    missing player actually played (includes half-prior for established >=3g regulars).
    """
    if team_games <= 0 or games_with_player <= 0:
        return 0.0
    prior_term = 0.5 * float(config.PRIOR_GAMES_WEIGHT) if games_with_player >= 3 else 0.0
    return float(min(1.0, (games_with_player + prior_term) / (team_games + prior_term)))


def _detect_recent_rotation_dnps(
    recent_df: pd.DataFrame,
    slate_team_ids: set[str],
    today_et: date,
    team_games_map: dict[str, list[tuple[str, str]]],
    player_stats_map: dict[tuple[str, str], dict[str, Any]],
    hist_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Full-season rotation DNP detector: catches both 1-game surprises (0.40x) and
    multi-week unlisted illnesses (1.00x, share_in_rating weighted, APG included).
    """
    if recent_df.empty or not slate_team_ids:
        return pd.DataFrame()

    if "ast" not in recent_df.columns:
        recent_df = recent_df.copy()
        recent_df["ast"] = 0

    team_game_margin: dict[tuple[str, str], tuple[float, int]] = {}
    if hist_df is not None and not hist_df.empty:
        for r in hist_df[["game_id", "home_team_id", "away_team_id", "home_pts", "away_pts", "periods"]].to_dict(orient="records"):
            gid = str(r["game_id"])
            h_pts = float(r["home_pts"])
            a_pts = float(r["away_pts"])
            per = safe_int(r.get("periods"), 2)
            team_game_margin[(gid, str(r["home_team_id"]))] = (h_pts - a_pts, per)
            team_game_margin[(gid, str(r["away_team_id"]))] = (a_pts - h_pts, per)

    dnp_cutoff = (today_et - timedelta(days=config.RECENT_DNP_LOOKBACK_DAYS)).isoformat()
    min_mpg = float(config.RECENT_DNP_MIN_MPG)
    min_ppg = float(config.RECENT_DNP_MIN_PPG)
    min_apg = float(getattr(config, "RECENT_DNP_MIN_APG", 3.5))
    mult_1g = float(getattr(config, "RECENT_DNP_1G_MULT", 0.40))
    mult_multi = float(getattr(config, "RECENT_DNP_MULTI_MULT", 1.00))

    sub = recent_df[recent_df["team_id"].isin(slate_team_ids)].copy()
    if sub.empty:
        return pd.DataFrame()

    dnp_rows: list[dict[str, Any]] = []
    for tid, tgrp in sub.groupby("team_id"):
        tid_s = str(tid)
        g_list = team_games_map.get(tid_s, [])
        n_team_games = len(g_list)
        if n_team_games < 2:
            continue
        last_gid, last_gdate = g_list[-1]
        if last_gdate < dnp_cutoff:
            continue

        if (last_gid, tid_s) in team_game_margin:
            t_margin, periods_cnt = team_game_margin[(last_gid, tid_s)]
            if t_margin > config.RECENT_DNP_MAX_PREV_WIN_MARGIN and periods_cnt <= 2:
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
            avg_ast=("ast", "mean"),
        )
        min_req_games = 1 if n_team_games <= 4 else 2
        missing = p_agg[
            (~p_agg["athlete_id"].astype(str).isin(last_active_ids))
            & (p_agg["games_prior"] >= min_req_games)
            & (p_agg["avg_min"] >= min_mpg)
            & ((p_agg["avg_pts"] >= min_ppg) | (p_agg["avg_ast"] >= min_apg))
        ]
        for r in missing.to_dict(orient="records"):
            aid_s = str(r["athlete_id"])
            p_info = player_stats_map.get((tid_s, aid_s), {})
            missed_consec = max(1, int(p_info.get("missed_consec", 1)))
            games_prior = int(r["games_prior"])

            # Retire long-term absences already baked into recent & season ratings
            if missed_consec >= 8 or (games_prior < 2 and n_team_games >= 5):
                continue

            mpg = float(r["avg_min"])
            ppg = float(r["avg_pts"])
            apg = float(r["avg_ast"])
            share = _compute_share_in_rating(games_prior, n_team_games)
            conf_mult = mult_multi if missed_consec >= 2 else mult_1g
            raw_imp = ppg * 0.17 + apg * 0.16 + mpg * 0.04
            imp = round(raw_imp * share * conf_mult, 2)
            status_lbl = f"DNP ({missed_consec}g)" if missed_consec >= 2 else "Recent DNP"

            dnp_rows.append(
                {
                    "team_id": tid_s,
                    "athlete_id": aid_s,
                    "athlete_name": str(r["athlete_name"]),
                    "status": status_lbl,
                    "status_clean": status_lbl,
                    "games_14d": games_prior,
                    "total_min_14d": round(mpg * games_prior, 1),
                    "total_pts_14d": round(ppg * games_prior, 1),
                    "team_games_14d": n_team_games,
                    "missed_consec": missed_consec,
                    "is_ghost": False,
                    "mpg_14d": round(mpg, 1),
                    "ppg_14d": round(ppg, 1),
                    "apg_14d": round(apg, 1),
                    "impact_pts": imp,
                }
            )

    return pd.DataFrame(dnp_rows) if dnp_rows else pd.DataFrame()


def fetch_injuries(
    slate_team_ids: set[str] | None = None,
    summary_injuries: list[dict[str, Any]] | None = None,
    hist_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Combine ESPN summary, team endpoints, global injuries, CBS/Covers fallbacks,
    and full-season share_in_rating DNP tracking (including APG star weighting).
    """
    today_et = get_eastern_today()
    season_start = _get_active_season_start(today_et)
    if RECENT_PLAYER_MINUTES_FILE.exists():
        mins_df = pd.read_parquet(RECENT_PLAYER_MINUTES_FILE)
        recent = mins_df[mins_df["game_date"] >= season_start].copy()
        if "ast" not in recent.columns:
            recent["ast"] = 0
    else:
        recent = pd.DataFrame()

    team_games_map, player_stats_map, athlete_lookup = _compute_team_player_recency(recent)
    team_lookup = _build_team_name_lookup()

    session = build_espn_session()
    global_entries: list[dict[str, Any]] = []
    summary_entries: list[dict[str, Any]] = list(summary_injuries or [])
    team_endpoint_entries: list[dict[str, Any]] = []
    cbs_entries: list[dict[str, Any]] = []
    covers_entries: list[dict[str, Any]] = []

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
                    inj_date = str(inj.get("date") or "")[:10]
                    if aid and status:
                        global_entries.append(
                            {
                                "team_id": team_id,
                                "athlete_id": aid,
                                "athlete_name": aname,
                                "status": status,
                                "inj_date": inj_date,
                                "source": "global",
                                "source_priority": 2,
                            }
                        )

        if slate_team_ids and bool(getattr(config, "ENABLE_TEAM_INJURY_POLL", True)):
            team_endpoint_entries = _fetch_team_endpoint_injuries(session, slate_team_ids)

        if slate_team_ids and bool(getattr(config, "ENABLE_CBS_INJURY_SCRAPE", True)):
            cbs_entries = _fetch_cbs_injuries(session, slate_team_ids, team_lookup, athlete_lookup)

        if slate_team_ids and bool(getattr(config, "ENABLE_COVERS_INJURY_SCRAPE", True)):
            covers_entries = _fetch_covers_injuries(session, slate_team_ids, team_lookup, athlete_lookup)
    finally:
        session.close()

    combined_entries = (
        summary_entries + team_endpoint_entries + cbs_entries + covers_entries + global_entries
    )

    inj_df = pd.DataFrame()
    if combined_entries:
        raw_df = pd.DataFrame(combined_entries)
        if slate_team_ids:
            raw_df = raw_df[raw_df["team_id"].isin(slate_team_ids)]
        if not raw_df.empty:
            raw_df["status_clean"] = raw_df["status"].map(_normalize_injury_status)
            status_rank_map = {"Out": 0, "Doubtful": 1}
            raw_df["status_rank"] = raw_df["status_clean"].map(status_rank_map).fillna(9)
            raw_df = (
                raw_df.sort_values(["source_priority", "status_rank"])
                .drop_duplicates(subset=["team_id", "athlete_id"], keep="first")
                .copy()
            )
            raw_df = raw_df[raw_df["status_clean"].isin(config.INJURY_ALLOWED_STATUSES)].copy()

        if not raw_df.empty:
            rows_enriched: list[dict[str, Any]] = []
            for r in raw_df.to_dict(orient="records"):
                tid = str(r["team_id"])
                aid = str(r["athlete_id"])
                t_games = team_games_map.get(tid, [])
                n_team_games = len(t_games)
                p_info = player_stats_map.get((tid, aid))

                if p_info is None:
                    games_szn = 0
                    tot_min = 0.0
                    tot_pts = 0.0
                    tot_ast = 0.0
                    mpg = 0.0
                    ppg = 0.0
                    apg = 0.0
                    missed_consec = n_team_games
                    last_played_date = ""
                    last_game_mins = 0.0
                else:
                    games_szn = int(p_info["games_szn"])
                    tot_min = float(p_info["total_min_szn"])
                    tot_pts = float(p_info["total_pts_szn"])
                    tot_ast = float(p_info["total_ast_szn"])
                    mpg = tot_min / games_szn if games_szn > 0 else 0.0
                    ppg = tot_pts / games_szn if games_szn > 0 else 0.0
                    apg = tot_ast / games_szn if games_szn > 0 else 0.0
                    missed_consec = int(p_info["missed_consec"])
                    last_played_date = str(p_info["last_played_date"])
                    last_game_mins = float(p_info["last_game_mins"])

                inj_date = str(r.get("inj_date") or "")
                source = str(r.get("source") or "global")

                is_ghost = (tot_min <= 0.0) and (n_team_games >= config.INJURY_GHOST_MIN_TEAM_GAMES)

                is_stale_return = False
                if missed_consec == 0 and n_team_games > 0:
                    if inj_date and last_played_date > inj_date:
                        is_stale_return = True
                    elif source != "summary" and games_szn >= 2 and last_game_mins >= max(10.0, 0.55 * mpg):
                        is_stale_return = True

                status_mult = 1.0 if r["status_clean"] == "Out" else 0.65
                share = _compute_share_in_rating(games_szn, n_team_games) if missed_consec >= 1 else 1.0
                raw_imp = (ppg * 0.17 + apg * 0.16 + mpg * 0.04) * status_mult * share

                final_imp = 0.0 if (is_ghost or is_stale_return) else round(raw_imp, 2)

                rows_enriched.append(
                    {
                        "team_id": tid,
                        "athlete_id": aid,
                        "athlete_name": str(r.get("athlete_name") or ""),
                        "status": str(r["status"]),
                        "status_clean": str(r["status_clean"]),
                        "games_14d": games_szn,
                        "total_min_14d": round(tot_min, 1),
                        "total_pts_14d": round(tot_pts, 1),
                        "team_games_14d": n_team_games,
                        "missed_consec": missed_consec,
                        "is_ghost": bool(is_ghost or is_stale_return),
                        "mpg_14d": round(mpg, 1),
                        "ppg_14d": round(ppg, 1),
                        "apg_14d": round(apg, 1),
                        "impact_pts": final_imp,
                    }
                )
            inj_df = pd.DataFrame(rows_enriched)

    dnp_count = 0
    if slate_team_ids and not recent.empty:
        dnp_df = _detect_recent_rotation_dnps(
            recent,
            slate_team_ids,
            today_et,
            team_games_map=team_games_map,
            player_stats_map=player_stats_map,
            hist_df=hist_df,
        )
        if not dnp_df.empty:
            dnp_count = len(dnp_df)
            inj_df = (
                pd.concat([inj_df, dnp_df], ignore_index=True)
                if not inj_df.empty
                else dnp_df
            )
            inj_df = inj_df.drop_duplicates(subset=["team_id", "athlete_id"], keep="first")

    logger.info(
        "Injury sources -> summary=%d, team_ep=%d, cbs=%d, covers=%d, global=%d, dnp=%d | slate_active=%d",
        len(summary_entries),
        len(team_endpoint_entries),
        len(cbs_entries),
        len(covers_entries),
        len(global_entries),
        dnp_count,
        len(inj_df) if not inj_df.empty else 0,
    )
    return inj_df.reset_index(drop=True) if not inj_df.empty else pd.DataFrame()


def _expand_news_team_name(tname: str) -> str:
    """Expand ESPN shortDisplayName abbreviations and fold accents for news search."""
    raw = unicodedata.normalize("NFKD", str(tname or ""))
    s = raw.encode("ascii", "ignore").decode("ascii").strip()
    s = re.sub(r"^SE\s+", "Southeastern ", s)
    s = re.sub(r"^SW\s+", "Southwestern ", s)
    s = re.sub(r"^NE\s+", "Northeastern ", s)
    s = re.sub(r"^NW\s+", "Northwestern ", s)
    s = re.sub(r"^N\s+", "North ", s)
    s = re.sub(r"^S\s+", "South ", s)
    s = re.sub(r"^E\s+", "East ", s)
    s = re.sub(r"^W\s+", "West ", s)
    s = re.sub(r"^C\s+", "Central ", s)
    s = re.sub(r"\bMiami OH$", "Miami Ohio", s, flags=re.IGNORECASE)
    s = re.sub(r"\bSt\.?$", "State", s)
    return re.sub(r"\s+", " ", s).strip()


def _build_news_school_regex(clean_name: str) -> re.Pattern[str]:
    """Match exact school phrase and prevent 'Oregon' matching 'Oregon State'."""
    norm = re.sub(r"\bst\.?\b", "st", clean_name.lower()).strip()
    if norm == "uconn":
        return re.compile(r"\b(?:uconn|connecticut)\b", re.IGNORECASE)
    if norm in ("miami ohio", "miami oh"):
        return re.compile(r"\bmiami\s*\(?\s*oh(?:io)?\s*\)?\b", re.IGNORECASE)
    if norm == "miami":
        return re.compile(r"\bmiami\b(?!\s*\(?\s*oh(?:io)?\b)", re.IGNORECASE)

    base_pat = re.escape(norm).replace(r"\ st\ ", r"\ st\.?\ ")
    if norm.startswith("st "):
        base_pat = r"(?:st\.?|saint)" + base_pat[2:]
    elif norm.startswith("saint "):
        base_pat = r"(?:saint|st\.?)" + base_pat[5:]

    if not re.search(r"\b(state|st\.?|tech|a&m)\s*$", norm, re.IGNORECASE):
        return re.compile(
            rf"\b{base_pat}\b(?!\s+(?:state|st\.?|tech|a&m|a\s*&\s*m|southern)\b)",
            re.IGNORECASE,
        )
    return re.compile(rf"\b{base_pat}\b", re.IGNORECASE)


def fetch_active_pick_news_watch(pred_df: pd.DataFrame) -> dict[str, list[str]]:
    """
    Zero-auth Google News RSS check strictly for teams on Today's Action Board.
    Returns {team_id: [headline, ...]} as informational alerts (never mutates math).
    """
    if (
        pred_df is None
        or pred_df.empty
        or not bool(getattr(config, "ENABLE_NEWS_WATCH_RSS", True))
    ):
        return {}

    active_pre = pred_df[
        (pred_df["game_state"].astype(str).str.lower() == "pre")
        & (pred_df["has_active_pick"] == True)  # noqa: E712
    ]
    if active_pre.empty:
        return {}

    teams_to_check: dict[str, str] = {}
    for r in active_pre[["home_team_id", "home_team_name", "away_team_id", "away_team_name"]].to_dict(
        orient="records"
    ):
        teams_to_check[str(r["home_team_id"])] = str(r["home_team_name"])
        teams_to_check[str(r["away_team_id"])] = str(r["away_team_name"])
        if len(teams_to_check) >= 24:
            break

    lookback_h = float(getattr(config, "NEWS_WATCH_LOOKBACK_HOURS", 48))
    cutoff_utc = datetime.now(timezone.utc) - timedelta(hours=lookback_h)
    alerts: dict[str, list[str]] = {}
    session = build_espn_session()

    def _query_team(tid: str, tname: str) -> tuple[str, list[str]]:
        clean_name = _expand_news_team_name(tname)
        school_re = _build_news_school_regex(clean_name)
        query = f'"{clean_name}" basketball (out OR injury OR injured OR illness OR sidelined OR miss)'
        xml_txt = fetch_text(
            session,
            _GOOGLE_NEWS_RSS_URL,
            params={"q": query, "hl": "en-US", "gl": "US", "ceid": "US:en"},
            timeout=5,
        )
        if not xml_txt:
            return tid, []
        hits: list[str] = []
        try:
            root = ET.fromstring(xml_txt)
        except ET.ParseError:
            return tid, []

        for item in root.findall("./channel/item"):
            raw_title = str(item.findtext("title") or "").strip()
            pub_raw = str(item.findtext("pubDate") or "").strip()
            if not raw_title:
                continue
            headline = raw_title.rsplit(" - ", 1)[0].strip()
            headline_ascii = unicodedata.normalize("NFKD", headline).encode("ascii", "ignore").decode("ascii")
            if not _INJURY_NEWS_RE.search(headline_ascii):
                continue
            if not school_re.search(headline_ascii):
                continue
            if pub_raw:
                try:
                    pub_dt = parsedate_to_datetime(pub_raw)
                    if pub_dt.tzinfo is None:
                        pub_dt = pub_dt.replace(tzinfo=timezone.utc)
                    if pub_dt < cutoff_utc:
                        continue
                except Exception:
                    pass
            if headline and headline not in hits:
                hits.append(headline[:110])
            if len(hits) >= 2:
                break
        return tid, hits

    try:
        with ThreadPoolExecutor(max_workers=min(6, len(teams_to_check))) as pool:
            futures = [pool.submit(_query_team, tid, tname) for tid, tname in teams_to_check.items()]
            for fut in as_completed(futures):
                try:
                    tid, hits = fut.result()
                except Exception:
                    continue
                if hits:
                    alerts[tid] = hits
    finally:
        session.close()

    if alerts:
        logger.info("News Watch flagged %d team(s) on active plays.", len(alerts))
    return alerts
```
