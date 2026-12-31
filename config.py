"""Central configuration for the Real-Time Predictive Football Companion."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent
load_dotenv(ROOT_DIR / ".env")

# Paths
DATA_DIR = ROOT_DIR / "data_cache"
MODELS_STORE_DIR = ROOT_DIR / "models_store"
FRONTEND_DIR = ROOT_DIR / "frontend"
DB_PATH = ROOT_DIR / "predictive.db"
DATA_DIR.mkdir(parents=True, exist_ok=True)
MODELS_STORE_DIR.mkdir(parents=True, exist_ok=True)

# API keys (optional — live ESPN Soccer API works with zero keys)
# OpenFoot API adds confirmed lineups + shot-level xG (~2-3 req/match) when Developer key is set
OPENFOOT_API_KEY = os.getenv("OPENFOOT_API_KEY", "").strip()
FOOTBALL_DATA_API_KEY = os.getenv("FOOTBALL_DATA_API_KEY", "").strip()
API_FOOTBALL_KEY = os.getenv("API_FOOTBALL_KEY", "").strip()

# Local YOLOv5 repository and weights (swap YOLO_WEIGHTS for a custom football .pt anytime)
YOLOV5_REPO_DIR = Path(
    os.getenv("YOLOV5_REPO_DIR", r"C:\Users\cescr\Downloads\yolov5-master\yolov5-master")
)
_raw_weights = os.getenv("YOLO_WEIGHTS", "models_store/yolov5m.pt").strip()
YOLO_WEIGHTS_PATH = Path(_raw_weights) if Path(_raw_weights).is_absolute() else (ROOT_DIR / _raw_weights)
POSE_WEIGHTS_PATH = MODELS_STORE_DIR / "yolov8n-pose.pt"
YOLO_IMGSZ = int(os.getenv("YOLO_IMGSZ", "960"))
YOLO_CONF_PLAYER = float(os.getenv("YOLO_CONF_PLAYER", "0.30"))
YOLO_CONF_BALL = float(os.getenv("YOLO_CONF_BALL", "0.15"))
YOLO_IOU = float(os.getenv("YOLO_IOU", "0.45"))

# Canonical SPADL pitch dimensions (meters); origin (0, 0) bottom-left, attack left -> right
PITCH_LENGTH_M = 105.0
PITCH_WIDTH_M = 68.0
GOAL_WIDTH_M = 7.32
GOAL_Y_MIN = (PITCH_WIDTH_M - GOAL_WIDTH_M) / 2.0
GOAL_Y_MAX = (PITCH_WIDTH_M + GOAL_WIDTH_M) / 2.0
GOAL_CENTER_RIGHT = (PITCH_LENGTH_M, PITCH_WIDTH_M / 2.0)

# Physiological & speed thresholds (SkillCorner / FIFA Men global conventions)
HSR_THRESHOLD_KMH = 20.0
SPRINT_THRESHOLD_KMH = 25.0
MIN_EVENT_DURATION_S = 0.7
PSV99_MIN_SPEED_MS = 4.0  # 14.4 km/h cutoff for PSV-99 calculation
RELATIVE_HSR_RATIO = 0.70
RELATIVE_SPRINT_RATIO = 0.90
MAX_PHYSIOLOGICAL_SPEED_MS = 11.5  # ~41.4 km/h outlier clamp
ACCEL_MOD_MS2 = 1.5
ACCEL_HIGH_MS2 = 3.0
DECEL_MOD_MS2 = -1.5
DECEL_HIGH_MS2 = -3.0

# Spearman physics pitch control parameters
SPEARMAN_BALL_SPEED_MS = 18.0
SPEARMAN_MAX_PLAYER_SPEED_MS = 9.2
SPEARMAN_MAX_ACCEL_MS2 = 5.0
SPEARMAN_REACTION_TIME_S = 0.7
SPEARMAN_TTI_SIGMA = 0.45
SPEARMAN_LAMBDA_ATT = 4.30
SPEARMAN_LAMBDA_DEF = 4.30
PITCH_CONTROL_GRID_X = 32
PITCH_CONTROL_GRID_Y = 21

# xT grid dimensions (Karun Singh 16x12)
XT_GRID_X = 16
XT_GRID_Y = 12

# Dixon-Coles, Elo, Season & H2H settings
DIXON_COLES_MAX_GOALS = 8
DIXON_COLES_XI = 0.0065  # ~373-day half-life per half-week unit (d_k / 3.5)
ELO_BASE = 1500.0
ELO_K_CLUB = 19.0
ELO_HOME_ADVANTAGE = 68.3
ELO_PROMOTED_INIT = 1380.0
EARLY_SEASON_MIN_TEAM_MATCHES = 6  # <6 played -> blend previous season; >=6 -> 100% current season
H2H_LOOKBACK_SEASONS = 5
H2H_PRIOR_WEIGHT = 0.10
LIVE_API_POLL_INTERVAL_S = 8.0  # 5-10s live match polling interval

# Gap detection & Share-Screen overlay
MIN_DEFENSIVE_GAP_M = 4.5
MIN_GAP_ENTRY_PCT = 25.0

# Live CV & screen capture
TARGET_FPS = 10.0
MIN_GRASS_RATIO_TACTICAL = 0.32
SCENE_CUT_HIST_CORR = 0.62
DRM_BLACK_LUMA_THRESHOLD = 3.0
DRM_BLACK_FRAME_STREAK = 15
BALL_MAX_EXTRAPOLATION_FRAMES = 8

# Supported live competitions across ESPN public API (+ optional paid/free key providers)
LEAGUE_CATALOG = {
    "PL": {
        "name": "Premier League (England)",
        "espn_slug": "eng.1",
        "openfoot_comp_id": "comp_premier_league_eng",
        "supports_knockout": False,
        "fd_org_code": "PL",
        "fd_uk_code": "E0",
        "openfootball_code": "en.1",
        "api_football_id": 39,
    },
    "PD": {
        "name": "La Liga (Spain)",
        "espn_slug": "esp.1",
        "openfoot_comp_id": "comp_laliga_es",
        "supports_knockout": False,
        "fd_org_code": "PD",
        "fd_uk_code": "SP1",
        "openfootball_code": "es.1",
        "api_football_id": 140,
    },
    "SA": {
        "name": "Serie A (Italy)",
        "espn_slug": "ita.1",
        "openfoot_comp_id": "comp_serie_a_it",
        "supports_knockout": False,
        "fd_org_code": "SA",
        "fd_uk_code": "I1",
        "openfootball_code": "it.1",
        "api_football_id": 135,
    },
    "BL1": {
        "name": "Bundesliga (Germany)",
        "espn_slug": "ger.1",
        "openfoot_comp_id": "comp_bundesliga_de",
        "supports_knockout": False,
        "fd_org_code": "BL1",
        "fd_uk_code": "D1",
        "openfootball_code": "de.1",
        "api_football_id": 78,
    },
    "FL1": {
        "name": "Ligue 1 (France)",
        "espn_slug": "fra.1",
        "openfoot_comp_id": "comp_ligue_1_fr",
        "supports_knockout": False,
        "fd_org_code": "FL1",
        "fd_uk_code": "F1",
        "openfootball_code": "fr.1",
        "api_football_id": 61,
    },
    "DED": {
        "name": "Eredivisie (Netherlands)",
        "espn_slug": "ned.1",
        "openfoot_comp_id": "comp_eredivisie_nl",
        "supports_knockout": False,
        "fd_org_code": "DED",
        "fd_uk_code": "N1",
        "openfootball_code": "nl.1",
        "api_football_id": 88,
    },
    "UCL": {
        "name": "UEFA Champions League",
        "espn_slug": "uefa.champions",
        "openfoot_comp_id": "comp_uefa_champions_league",
        "supports_knockout": True,
        "fd_org_code": "CL",
        "fd_uk_code": "",
        "openfootball_code": "",
        "api_football_id": 2,
    },
}

# Server
HOST = os.getenv("HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", "8000"))

# Action model bundle artifact
ACTIONS_BUNDLE_PATH = MODELS_STORE_DIR / "actions_bundle.joblib"
