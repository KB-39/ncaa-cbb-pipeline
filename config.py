"""Central configuration for the NCAA D-I Men's Basketball Quant Pipeline."""

from pathlib import Path

# ==============================================================================
# 1. VERSION & REPOSITORY PATHS
# ==============================================================================
MODEL_VERSION = "2.1-pace"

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
# Lock daily ESPN scoreboard queries to US Eastern; render all UX in US Central.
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
USER_AGENT = "Mozilla/5.0 (compatible; CBBQuantPipeline/2.1)"


# ==============================================================================
# 5. REAL HISTORICAL & ACTIVE NCAA D-I SEASONS
# ==============================================================================
# Keyed by ESPN spring season year (e.g., 2025 = 2024-25 season)
SEASONS = {
    2025: ("2024-11-04", "2025-04-08"),
    2026: ("2025-11-03", "2026-04-07"),
    2027: ("2026-11-02", "2027-04-06"),
}

# Number of recent days to re-check on incremental daily runs
INCREMENTAL_LOOKBACK_DAYS = 3
# Checkpoint partial historical backfills every N games so runs are resumable
BACKFILL_CHECKPOINT_INTERVAL = 500


# ==============================================================================
# 6. NCAA MEN'S BASKETBALL SPECIFIC MATH & FILTERING
# ==============================================================================
# College basketball uses 2 x 20-minute halves (200 team minutes in regulation).
# Overtime starts at period == 3, adding 5 game mins (25 team mins) per OT.
REGULATION_HALF_COUNT = 2
REGULATION_GAME_MINUTES = 40.0
REGULATION_TEAM_MINUTES = 200.0
OT_PERIOD_TEAM_MINUTES = 25.0

# Possessions & Pace
POSSESSION_COEFFICIENT = 0.96
FTA_POSSESSION_WEIGHT = 0.475

# Box-score integrity guards (filters corrupted / non-D1 exhibition stubs)
MIN_VALID_TEAM_MINUTES = 190.0
MIN_VALID_FGA = 25


# ==============================================================================
# 7. FEATURE ENGINEERING, ITERATIVE SOS & SHRINKAGE
# ==============================================================================
DEFAULT_LEAGUE_ORTG = 104.5
DEFAULT_LEAGUE_PACE = 68.5
PRIOR_GAMES_WEIGHT = 2.0
PRIOR_SEASON_CARRYOVER_DECAY = 0.55
SOS_ITERATIONS = 10
SOS_HCA_HALF_ORTG = 2.30  # Neutralizes ~3.2 pt home court advantage inside SOS solver
PACE_TEMPO_ADJ_COEF = 0.75

ROLLING_WINDOW_10 = 10
ROLLING_WINDOW_5 = 5

# Separate Horizon Weights
SPREAD_SEASON_WEIGHT = 0.60
SPREAD_RECENT10_WEIGHT = 0.40

TOTAL_RECENT10_WEIGHT = 0.50
TOTAL_RECENT5_WEIGHT = 0.50

# Symmetric Bayesian shrinkage for extreme D-I spread gaps (> 15.0 pts)
SPREAD_SHRINKAGE_THRESHOLD = 15.0
SPREAD_SHRINKAGE_FACTOR = 0.80

# Minimum historical games in training data for a team-row to enter fit
MIN_TRAINING_GAMES_PLAYED = 3


# ==============================================================================
# 8. ODDS EXTRACTION, BETTING EDGES & INJURY GUARDS
# ==============================================================================
# Guard against ESPN percentage splits (e.g., 49.07%) masquerading as odds
MIN_AMERICAN_ODDS_ABS = 100
DEFAULT_JUICE = -110

# Selective institutional signal thresholds
SPREAD_EDGE_THRESHOLD = 3.5
SWEET_SPOT_EDGE_MIN = 4.0
SWEET_SPOT_EDGE_MAX = 8.5
SWEET_SPOT_MAX_BOOK_SPREAD = 16.0

TOTAL_EDGE_THRESHOLD = 4.5

# +EV Moneyline Guards (prevents +400 longshots & -675 heavy chalk traps)
ML_EDGE_THRESHOLD = 0.06
ML_MIN_WIN_PROB = 0.48
ML_MAX_CHALK_ODDS = -300

# Default fallback residual standard deviations (overwritten dynamically by CV)
DEFAULT_SPREAD_SIGMA = 10.8
DEFAULT_TOTAL_SIGMA = 13.0

# Injuries: ignore chronic Ghost Players (0 mins in last 14 days) & Questionable
INJURY_ACTIVE_LOOKBACK_DAYS = 14
INJURY_ALLOWED_STATUSES = ("Out", "Doubtful")
INJURY_MAX_GAME_IMPACT_PTS = 3.5
