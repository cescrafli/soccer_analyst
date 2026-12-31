"""Spearman physics Pitch Control (32x21), Field Tilt (all & level-score), Zone 14, and EPV."""

from __future__ import annotations

from typing import Any

import numpy as np

from backend.data.schema import TrackingPoint
from config import (
    PITCH_CONTROL_GRID_X,
    PITCH_CONTROL_GRID_Y,
    PITCH_LENGTH_M,
    PITCH_WIDTH_M,
    SPEARMAN_BALL_SPEED_MS,
    SPEARMAN_LAMBDA_ATT,
    SPEARMAN_LAMBDA_DEF,
    SPEARMAN_MAX_ACCEL_MS2,
    SPEARMAN_MAX_PLAYER_SPEED_MS,
    SPEARMAN_REACTION_TIME_S,
    SPEARMAN_TTI_SIGMA,
)

# Precomputed canonical pitch meshgrid [NY, NX]
_X_CENTERS = np.linspace(PITCH_LENGTH_M / (2 * PITCH_CONTROL_GRID_X), PITCH_LENGTH_M * (1 - 1 / (2 * PITCH_CONTROL_GRID_X)), PITCH_CONTROL_GRID_X)
_Y_CENTERS = np.linspace(PITCH_WIDTH_M / (2 * PITCH_CONTROL_GRID_Y), PITCH_WIDTH_M * (1 - 1 / (2 * PITCH_CONTROL_GRID_Y)), PITCH_CONTROL_GRID_Y)
GRID_XX, GRID_YY = np.meshgrid(_X_CENTERS, _Y_CENTERS)  # shape (21, 32)


def _time_to_intercept_grid(
    px: np.ndarray,
    py: np.ndarray,
    vx: np.ndarray,
    vy: np.ndarray,
    tx: np.ndarray,
    ty: np.ndarray,
    reaction_time: float = SPEARMAN_REACTION_TIME_S,
    max_speed: float = SPEARMAN_MAX_PLAYER_SPEED_MS,
    max_accel: float = SPEARMAN_MAX_ACCEL_MS2,
) -> np.ndarray:
    """
    Vectorized kinematic time-to-intercept (Spearman 2017/2018 approximation):
    accounts for reaction delay + current velocity momentum + acceleration ramp to vmax.
    Returns array shape (N_players, H, W).
    """
    # Position after reaction_time at current velocity
    rx = px[:, None, None] + vx[:, None, None] * reaction_time
    ry = py[:, None, None] + vy[:, None, None] * reaction_time
    dx = tx[None, :, :] - rx
    dy = ty[None, :, :] - ry
    dist = np.hypot(dx, dy) + 1e-6

    # Velocity component projected toward target
    v_proj = (vx[:, None, None] * dx + vy[:, None, None] * dy) / dist
    v_proj = np.clip(v_proj, -max_speed * 0.5, max_speed)

    # Acceleration distance to reach max_speed from v_proj
    dv = np.maximum(0.0, max_speed - v_proj)
    t_acc = dv / max_accel
    d_acc = v_proj * t_acc + 0.5 * max_accel * (t_acc ** 2)

    # Solve either constant-accel phase or accel + cruise phase
    disc = np.maximum(0.0, v_proj ** 2 + 2.0 * max_accel * dist)
    t_only_acc = (-v_proj + np.sqrt(disc)) / max_accel
    t_cruise = t_acc + (dist - d_acc) / max_speed
    t_move = np.where(dist <= d_acc, t_only_acc, t_cruise)
    return reaction_time + np.maximum(0.0, t_move)


def compute_pitch_control_surface(
    players: list[TrackingPoint],
    ball: TrackingPoint | None,
    attacking_team: str = "home",
    ball_speed_ms: float = SPEARMAN_BALL_SPEED_MS,
    n_steps: int = 8,
) -> tuple[np.ndarray, float, float]:
    """
    Compute Spearman physics Pitch Control P(home controls cell) across 32x21 grid.
    Returns (grid_home_prob shape (21, 32), home_space_pct, away_space_pct).
    """
    home_p = [p for p in players if p.team in {"home", "gk_home"}]
    away_p = [p for p in players if p.team in {"away", "gk_away"}]
    if not home_p or not away_p:
        return np.full((PITCH_CONTROL_GRID_Y, PITCH_CONTROL_GRID_X), 0.5, dtype=np.float32), 50.0, 50.0

    bx = ball.x if ball else PITCH_LENGTH_M / 2.0
    by = ball.y if ball else PITCH_WIDTH_M / 2.0
    t_ball = np.hypot(GRID_XX - bx, GRID_YY - by) / max(8.0, ball_speed_ms)

    def team_min_tti(group: list[TrackingPoint]) -> np.ndarray:
        px = np.array([p.x for p in group], dtype=np.float32)
        py = np.array([p.y for p in group], dtype=np.float32)
        vx = np.array([p.vx for p in group], dtype=np.float32)
        vy = np.array([p.vy for p in group], dtype=np.float32)
        # Increase uncertainty slightly for extrapolated off-screen/occluded tracks
        penalty = np.array([0.0 if p.is_detected else 0.35 for p in group], dtype=np.float32)[:, None, None]
        tti = _time_to_intercept_grid(px, py, vx, vy, GRID_XX, GRID_YY) + penalty
        return tti

    tti_h = team_min_tti(home_p)  # (Nh, H, W)
    tti_a = team_min_tti(away_p)  # (Na, H, W)

    lam_h = SPEARMAN_LAMBDA_ATT if attacking_team == "home" else SPEARMAN_LAMBDA_DEF
    lam_a = SPEARMAN_LAMBDA_ATT if attacking_team == "away" else SPEARMAN_LAMBDA_DEF

    # Fast discrete integration over arrival time window [t_ball - 0.5, t_ball + 4.5]
    dt = 0.65
    p_home = np.zeros_like(GRID_XX, dtype=np.float64)
    p_away = np.zeros_like(GRID_XX, dtype=np.float64)
    scale = np.pi / (np.sqrt(3.0) * SPEARMAN_TTI_SIGMA)

    for k in range(n_steps):
        t = t_ball + k * dt
        f_h = 1.0 / (1.0 + np.exp(-scale * (t[None, :, :] - tti_h)))
        f_a = 1.0 / (1.0 + np.exp(-scale * (t[None, :, :] - tti_a)))
        d_p_tot = (1.0 - p_home - p_away)
        # Probability each team intercepts during this step
        rate_h = np.sum(f_h, axis=0) * lam_h * dt
        rate_a = np.sum(f_a, axis=0) * lam_a * dt
        p_home += d_p_tot * np.clip(rate_h, 0.0, 1.0)
        p_away += d_p_tot * np.clip(rate_a, 0.0, 1.0)
        norm = np.maximum(1.0, p_home + p_away)
        p_home /= norm
        p_away /= norm

    denom = np.maximum(1e-6, p_home + p_away)
    pc_home = np.clip(p_home / denom, 0.0, 1.0).astype(np.float32)
    home_pct = round(float(np.mean(pc_home) * 100.0), 1)
    away_pct = round(100.0 - home_pct, 1)
    return pc_home, home_pct, away_pct


def point_pitch_control(pc_home: np.ndarray, x: float, y: float, team: str = "home") -> float:
    """Sample Pitch Control probability at exact pitch coordinate (x, y)."""
    ix = int(np.clip(x / PITCH_LENGTH_M * PITCH_CONTROL_GRID_X, 0, PITCH_CONTROL_GRID_X - 1))
    iy = int(np.clip(y / PITCH_WIDTH_M * PITCH_CONTROL_GRID_Y, 0, PITCH_CONTROL_GRID_Y - 1))
    val = float(pc_home[iy, ix])
    return val if team == "home" else (1.0 - val)


def is_zone_14(x: float, y: float, team: str = "home") -> bool:
    """6x3 grid central box directly ahead of the opponent's penalty area (Zone 14)."""
    eff_x = x if team == "home" else (PITCH_LENGTH_M - x)
    # 5th sixth of length (70..87.5m) & middle third of width (22.67..45.33m)
    return (70.0 <= eff_x <= 87.5) and (22.67 <= y <= 45.33)


def is_half_space(x: float, y: float, team: str = "home") -> bool:
    eff_x = x if team == "home" else (PITCH_LENGTH_M - x)
    return eff_x >= 60.0 and ((13.84 <= y < 22.67) or (45.33 < y <= 54.16))


class LiveTacticalAccumulator:
    """Tracks Field Tilt (all & level-score minutes), Zone 14, Half-Spaces, and rolling xT."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.final_third_s = {"home": 0.0, "away": 0.0}
        self.final_third_level_s = {"home": 0.0, "away": 0.0}
        self.zone14_entries = {"home": 0, "away": 0}
        self.half_space_entries = {"home": 0, "away": 0}
        self.box_entries = {"home": 0, "away": 0}
        self.xt_total = {"home": 0.0, "away": 0.0}
        self._last_ball_zone14: str | None = None
        self._last_ball_box: str | None = None
        self._last_ball_hs: str | None = None
        self._last_ball_xt: float = 0.0

    def update(
        self,
        dt: float,
        ball: TrackingPoint | None,
        possessing_team: str,
        current_xt: float,
        is_level_score: bool,
        tactical_view: bool,
    ) -> dict[str, Any]:
        if tactical_view and ball is not None and possessing_team in {"home", "away"}:
            eff_x = ball.x if possessing_team == "home" else (PITCH_LENGTH_M - ball.x)
            if eff_x >= 70.0:
                self.final_third_s[possessing_team] += dt
                if is_level_score:
                    self.final_third_level_s[possessing_team] += dt

            in_z14 = is_zone_14(ball.x, ball.y, possessing_team)
            if in_z14 and self._last_ball_zone14 != possessing_team:
                self.zone14_entries[possessing_team] += 1
            self._last_ball_zone14 = possessing_team if in_z14 else None

            in_hs = is_half_space(ball.x, ball.y, possessing_team)
            if in_hs and self._last_ball_hs != possessing_team:
                self.half_space_entries[possessing_team] += 1
            self._last_ball_hs = possessing_team if in_hs else None

            in_box = eff_x >= 88.5 and 13.84 <= ball.y <= 54.16
            if in_box and self._last_ball_box != possessing_team:
                self.box_entries[possessing_team] += 1
            self._last_ball_box = possessing_team if in_box else None

            delta_xt = max(0.0, current_xt - self._last_ball_xt)
            # Only accumulate plausible progression jumps
            if 0.002 <= delta_xt <= 0.35:
                self.xt_total[possessing_team] += delta_xt
            self._last_ball_xt = current_xt

        tot_ft = self.final_third_s["home"] + self.final_third_s["away"]
        tot_lvl = self.final_third_level_s["home"] + self.final_third_level_s["away"]
        return {
            "field_tilt_home_pct": round(100.0 * self.final_third_s["home"] / tot_ft, 1) if tot_ft > 1.0 else 50.0,
            "field_tilt_away_pct": round(100.0 * self.final_third_s["away"] / tot_ft, 1) if tot_ft > 1.0 else 50.0,
            "field_tilt_level_home_pct": round(100.0 * self.final_third_level_s["home"] / tot_lvl, 1) if tot_lvl > 1.0 else 50.0,
            "zone14_entries": dict(self.zone14_entries),
            "half_space_entries": dict(self.half_space_entries),
            "box_entries": dict(self.box_entries),
            "xt_total": {k: round(v, 3) for k, v in self.xt_total.items()},
        }
