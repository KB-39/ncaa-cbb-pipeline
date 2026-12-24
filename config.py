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
