"""Canonical SPADL-compatible schema, coordinate transforms, standings, H2H, and data validators."""

from __future__ import annotations

from datetime import datetime, timezone, timedelta
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field

from config import PITCH_LENGTH_M, PITCH_WIDTH_M

WIB_TZ = timezone(timedelta(hours=7))
SCHEMA_VERSION = "2.0.0"


class CoordinateSystem(str, Enum):
    SPADL = "spadl"            # [0..105, 0..68], origin bottom-left
    SKILLCORNER = "skillcorner"  # [-L/2..+L/2, -W/2..+W/2], origin center
    STATSBOMB = "statsbomb"    # [0..120, 0..80], origin top-left (y inverted)


def to_spadl_coords(
    x: float,
    y: float,
    system: CoordinateSystem,
    src_pitch_length: float = PITCH_LENGTH_M,
    src_pitch_width: float = PITCH_WIDTH_M,
    dst_pitch_length: float = PITCH_LENGTH_M,
    dst_pitch_width: float = PITCH_WIDTH_M,
) -> tuple[float, float]:
    """Convert provider coordinates to canonical SPADL meters [0..105, 0..68] origin bottom-left."""
    if system == CoordinateSystem.SPADL:
        sx = x * (dst_pitch_length / src_pitch_length)
        sy = y * (dst_pitch_width / src_pitch_width)
    elif system == CoordinateSystem.SKILLCORNER:
        sx = (x + src_pitch_length / 2.0) * (dst_pitch_length / src_pitch_length)
        sy = (y + src_pitch_width / 2.0) * (dst_pitch_width / src_pitch_width)
    elif system == CoordinateSystem.STATSBOMB:
        sx = (x / 120.0) * dst_pitch_length
        sy = ((80.0 - y) / 80.0) * dst_pitch_width
    else:
        raise ValueError(f"Unsupported coordinate system: {system}")

    sx = max(0.0, min(dst_pitch_length, float(sx)))
    sy = max(0.0, min(dst_pitch_width, float(sy)))
    return sx, sy


def normalize_attack_direction(
    x: float,
    y: float,
    attacks_right_to_left: bool,
    pitch_length: float = PITCH_LENGTH_M,
    pitch_width: float = PITCH_WIDTH_M,
) -> tuple[float, float]:
    """Ensure the possessing team always attacks left -> right."""
    if attacks_right_to_left:
        return pitch_length - x, pitch_width - y
    return x, y


def to_utc_and_wib(dt_input: datetime | str) -> tuple[str, str]:
    """Store UTC kickoff strictly separate from user's WIB (UTC+07:00) local time."""
    if isinstance(dt_input, str):
        raw = dt_input.strip().replace("Z", "+00:00")
        dt = datetime.fromisoformat(raw)
    else:
        dt = dt_input
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    utc_dt = dt.astimezone(timezone.utc)
    wib_dt = utc_dt.astimezone(WIB_TZ)
    return utc_dt.isoformat(), wib_dt.isoformat()


def exact_age_years(birth_date: str | None, match_date: str | datetime) -> float | None:
    """Compute exact decimal age on match date (never rough season year subtraction)."""
    if not birth_date:
        return None
    try:
        bd = datetime.fromisoformat(birth_date.replace("Z", "+00:00")).date()
        if isinstance(match_date, str):
            md = datetime.fromisoformat(match_date.replace("Z", "+00:00")).date()
        else:
            md = match_date.date()
        age = (md - bd).days / 365.2425
        return round(age, 3) if 14.0 <= age <= 50.0 else None
    except ValueError:
        return None


def resolve_90m_outcome(
    home_goals_90m: int,
    away_goals_90m: int,
    penalties_winner: Literal["home", "away"] | None = None,
) -> tuple[float, float, str | None]:
    """Return 90-minute result values (W_home, W_away) immune to knockout penalty shootouts."""
    if home_goals_90m > away_goals_90m:
        return 1.0, 0.0, "home_win_90m"
    if home_goals_90m < away_goals_90m:
        return 0.0, 1.0, "away_win_90m"
    note = f"draw_90m_pen_{penalties_winner}" if penalties_winner else "draw_90m"
    return 0.5, 0.5, note


class MatchRecord(BaseModel):
    match_id: str
    event_id: str | None = None
    provider_id: str
    schema_version: str = SCHEMA_VERSION
    league_code: str
    season: str
    kickoff_utc: str
    kickoff_wib: str
    home_team: str
    away_team: str
    home_goals_90m: int | None = None
    away_goals_90m: int | None = None
    ht_home_goals: int | None = None
    ht_away_goals: int | None = None
    round_type: Literal["league", "knockout"] = "league"
    penalties_winner: Literal["home", "away"] | None = None
    status: Literal["finished", "scheduled", "live"] = "finished"
    home_possession: float | None = None
    away_possession: float | None = None
    home_shots: int | None = None
    away_shots: int | None = None
    home_sot: int | None = None
    away_sot: int | None = None
    home_corners: int | None = None
    away_corners: int | None = None
    home_fouls: int | None = None
    away_fouls: int | None = None
    home_yellow: int | None = None
    away_yellow: int | None = None
    home_red: int | None = None
    away_red: int | None = None


class TeamStandingRecord(BaseModel):
    league_code: str
    season: str
    team: str
    team_id: str
    rank: int
    played: int
    wins: int
    draws: int
    losses: int
    gf: int
    ga: int
    gd: int
    points: int


class LiveFixtureItem(BaseModel):
    event_id: str
    league_code: str
    kickoff_utc: str
    kickoff_wib: str
    home_team: str
    away_team: str
    home_team_id: str
    away_team_id: str
    status: Literal["scheduled", "live", "halftime", "finished"]
    display_clock: str = ""
    home_goals: int | None = None
    away_goals: int | None = None


class PlayerStatRecord(BaseModel):
    player_id: str
    provider_id: str
    schema_version: str = SCHEMA_VERSION
    team: str
    name: str
    jersey: str | None = None
    position: str = "MF"  # Normalized: GK, CB, FB, MF, W, FW
    birth_date: str | None = None
    age_exact: float | None = None
    season_label: str = ""
    is_starter: bool = True
    appearances: int = 0
    starts: int = 0
    sub_ins: int = 0
    minutes: int = 0
    goals: int = 0
    assists: int = 0
    shots: int = 0
    shots_on_target: int = 0
    key_passes: int = 0
    passes_total: int = 0
    pass_accuracy: float | None = None
    tackles: int = 0
    saves: int = 0
    goals_conceded: int = 0
    yellow_cards: int = 0
    red_cards: int = 0
    rating_season: float | None = None
    recent_ratings: list[float] = Field(default_factory=list)


class HeadToHeadMatch(BaseModel):
    event_id: str
    date: str
    competition: str
    home_team: str
    away_team: str
    home_goals: int
    away_goals: int
    winner: Literal["home", "away", "draw"]
    scorers: list[str] = Field(default_factory=list)


class HeadToHeadSummary(BaseModel):
    has_met: bool = False
    lookback_seasons: int = 5
    total_matches: int = 0
    home_wins: int = 0
    draws: int = 0
    away_wins: int = 0
    home_goals_total: int = 0
    away_goals_total: int = 0
    recent_meetings: list[HeadToHeadMatch] = Field(default_factory=list)
    active_player_h2h: list[dict] = Field(default_factory=list)  # [{name, team, goals, assists, matches}]


class CanonicalAction(BaseModel):
    """SPADL-compatible event action with provider & detection provenance."""

    game_id: str
    period_id: int
    seconds: float
    team: str
    player: str
    start_x: float
    start_y: float
    end_x: float
    end_y: float
    action_type: str
    result: Literal["success", "fail", "offside", "owngoal", "yellow_card", "red_card"] = "success"
    bodypart: Literal["foot", "head", "other", "none"] = "foot"
    is_detected: bool = True
    provider_id: str = "statsbomb_open"
    original_event_id: str | None = None
    under_pressure: bool = False
    statsbomb_xg: float | None = None


class TrackingPoint(BaseModel):
    """Single tracked entity in canonical meters [0..105, 0..68]."""

    track_id: int
    team: Literal["home", "away", "gk_home", "gk_away", "referee", "ball", "unknown"]
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    speed_ms: float = 0.0
    speed_kmh: float = 0.0
    accel_ms2: float = 0.0
    psv99_kmh: float = 0.0
    pct_psv99: float = 0.0
    is_detected: bool = True
    confidence: float = 1.0
    bbox: list[float] = Field(default_factory=list)


def validate_match_records(records: list[MatchRecord]) -> tuple[list[MatchRecord], list[str]]:
    """Automated data validator filtering malformed rows while logging warnings."""
    valid: list[MatchRecord] = []
    warnings: list[str] = []
    seen: set[str] = set()

    for r in records:
        if r.match_id in seen:
            warnings.append(f"Duplicate match_id dropped: {r.match_id}")
            continue
        if r.home_team == r.away_team:
            warnings.append(f"Same home/away team dropped: {r.match_id} ({r.home_team})")
            continue
        try:
            k_utc = datetime.fromisoformat(r.kickoff_utc.replace("Z", "+00:00"))
            if k_utc.year < 1990 or k_utc.year > 2035:
                warnings.append(f"Anomalous kickoff year dropped: {r.match_id} ({r.kickoff_utc})")
                continue
        except ValueError:
            warnings.append(f"Invalid kickoff_utc dropped: {r.match_id} ({r.kickoff_utc})")
            continue

        if r.status == "finished":
            if r.home_goals_90m is None or r.away_goals_90m is None:
                warnings.append(f"Finished match missing 90m goals dropped: {r.match_id}")
                continue
            if r.home_goals_90m < 0 or r.away_goals_90m < 0 or r.home_goals_90m > 25 or r.away_goals_90m > 25:
                warnings.append(
                    f"Implausible score dropped: {r.match_id} ({r.home_goals_90m}-{r.away_goals_90m})"
                )
                continue
            if r.penalties_winner is not None and r.home_goals_90m != r.away_goals_90m:
                warnings.append(
                    f"Knockout warning {r.match_id}: penalties_winner={r.penalties_winner} with non-tied 90m score"
                )
        seen.add(r.match_id)
        valid.append(r)

    return valid, warnings
