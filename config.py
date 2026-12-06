"""Central configuration for the NCAA D-I Men's Basketball Quant Pipeline."""

from pathlib import Path

# ==============================================================================
# 1. VERSION, P&L LEDGER & REPOSITORY PATHS
# ==============================================================================
MODEL_VERSION = "3.1-roster"
LIVE_PNL_START_DATE = "2026-12-06"  # Reset live P&L cleanly for v3.x while preserving CSV history

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

HISTORICAL_GAMES_FILE = DATA_DIR / "historical_games.parquet"
DI_TEAMS_FILE = DATA_DIR / "di_teams.json"
PROJECTIONS_LOG_FILE = DATA_DIR / "historical_projections.csv"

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

MIN_VALID_TEAM_MINUTES = 190.0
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
BLOWOUT_CAP_MARGIN = 32.0  # Preserves 25-32 pt blowouts while damping >32 pt garbage time

ROLLING_WINDOW_10 = 10
ROLLING_WINDOW_5 = 5

# Spread Horizon: 60% Season + 40% 10G
SPREAD_SEASON_WEIGHT = 0.60
SPREAD_RECENT10_WEIGHT = 0.40

# Dedicated Totals Horizon: 45% Season + 35% 10G + 20% 5G
TOTAL_SEASON_WEIGHT = 0.45
TOTAL_RECENT10_WEIGHT = 0.35
TOTAL_RECENT5_WEIGHT = 0.20

# Ridge vs HGBR Ensemble Weights (Spreads rely heavily on linear Ridge extrapolation)
SPREAD_RIDGE_WEIGHT = 0.85
TOTAL_RIDGE_WEIGHT = 0.55

# Symmetric shrinkage only on truly extreme blowouts (> 26.0 pts)
SPREAD_SHRINKAGE_THRESHOLD = 26.0
SPREAD_SHRINKAGE_FACTOR = 0.90

MIN_TRAINING_GAMES_PLAYED = 3
RECENCY_HALF_LIFE_DAYS = 450.0


# ==============================================================================
# 8. ODDS EXTRACTION, MARKET-BLENDED EV & RISK GUARDS
# ==============================================================================
MIN_AMERICAN_ODDS_ABS = 100
DEFAULT_JUICE = -110

SPREAD_EDGE_THRESHOLD = 3.2
SPREAD_MAX_SANE_EDGE = 8.5
MAX_ACTIVE_BOOK_SPREAD = 18.0

SWEET_SPOT_EDGE_MIN = 3.2
SWEET_SPOT_EDGE_MAX = 6.5
SWEET_SPOT_MAX_BOOK_SPREAD = 14.0

TOTAL_EDGE_THRESHOLD = 4.0
TOTAL_MAX_SANE_EDGE = 12.0

ML_MODEL_BLEND_WEIGHT = 0.55
ML_MARKET_BLEND_WEIGHT = 0.45
ML_EDGE_THRESHOLD = 0.045
ML_MIN_WIN_PROB = 0.50
ML_MAX_CHALK_ODDS = -165
ML_DECORR_DOG_MIN_ODDS = 115

DEFAULT_SPREAD_SIGMA = 10.8
DEFAULT_TOTAL_SIGMA = 13.0

# Injuries: ESPN global + per-team /roster + Recent-Game Rotation DNP Detector
INJURY_ACTIVE_LOOKBACK_DAYS = 14
INJURY_ALLOWED_STATUSES = ("Out", "Doubtful")
INJURY_MAX_GAME_IMPACT_PTS = 3.5
RECENT_DNP_LOOKBACK_DAYS = 7
RECENT_DNP_MIN_MPG = 18.0
RECENT_DNP_MIN_PPG = 6.0
