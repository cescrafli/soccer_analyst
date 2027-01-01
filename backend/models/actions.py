"""
Action inference models:
- 16x12 Expected Threat (xT) Markov grid
- Action Policy classifier P(Pass | Shoot | Dribble) refined by body-pose lean
- Freeze-frame xG + Post-Shot xG (PSxG)
- Polar-cone xPass + Top-3 xReceiver options with +CxT and Packing
- Defensive Gap Penetration Detector (CELAH %) & Broadcast Visual Lines package
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from backend.data.schema import CanonicalAction, TrackingPoint
from backend.models.spatiotemporal import point_pitch_control
from config import (
    ACTIONS_BUNDLE_PATH,
    GOAL_Y_MAX,
    GOAL_Y_MIN,
    MIN_DEFENSIVE_GAP_M,
    MIN_GAP_ENTRY_PCT,
    PITCH_LENGTH_M,
    PITCH_WIDTH_M,
    XT_GRID_X,
    XT_GRID_Y,
)


def _goal_distance_and_angle(x: float, y: float) -> tuple[float, float]:
    dx = max(0.2, PITCH_LENGTH_M - x)
    dy1 = GOAL_Y_MAX - y
    dy2 = GOAL_Y_MIN - y
    dist = math.hypot(dx, PITCH_WIDTH_M / 2.0 - y)
    num = 7.32 * dx
    den = dx * dx + dy1 * dy2
    angle = math.atan2(num, den)
    if angle < 0:
        angle += math.pi
    return dist, float(max(0.01, min(math.pi, angle)))


def _free_goal_projection(
    sx: float,
    sy: float,
    defenders: list[tuple[float, float]],
    gk_pos: tuple[float, float] | None,
) -> tuple[float, float, int]:
    goal_ys = np.linspace(GOAL_Y_MIN + 0.15, GOAL_Y_MAX - 0.15, 15)
    blockers = list(defenders)
    if gk_pos is not None:
        blockers.append(gk_pos)
    if not blockers:
        return 1.0, 15.0, 0

    nearest_d = min(math.hypot(bx - sx, by - sy) for bx, by in blockers)
    in_cone = 0
    for bx, by in blockers:
        if sx < bx <= PITCH_LENGTH_M + 0.5:
            t = (bx - sx) / max(0.5, PITCH_LENGTH_M - sx)
            if 0.0 <= t <= 1.0:
                y_lo = sy + t * (GOAL_Y_MIN - sy) - 0.8
                y_hi = sy + t * (GOAL_Y_MAX - sy) + 0.8
                if y_lo <= by <= y_hi:
                    in_cone += 1

    open_rays = 0
    for gy in goal_ys:
        vx, vy = PITCH_LENGTH_M - sx, gy - sy
        seg_len2 = vx * vx + vy * vy + 1e-6
        blocked = False
        for bx, by in blockers:
            t = ((bx - sx) * vx + (by - sy) * vy) / seg_len2
            if 0.03 < t < 0.99:
                proj_x, proj_y = sx + t * vx, sy + t * vy
                rad = 0.80 if (gk_pos and (bx, by) == gk_pos) else 0.52
                if math.hypot(bx - proj_x, by - proj_y) <= rad:
                    blocked = True
                    break
        if not blocked:
            open_rays += 1
    return open_rays / len(goal_ys), float(min(30.0, nearest_d)), in_cone


def shot_features(
    sx: float,
    sy: float,
    defenders: list[tuple[float, float]],
    gk_pos: tuple[float, float] | None,
    is_head: int = 0,
    under_pressure: int = 0,
    one_on_one: int = 0,
) -> np.ndarray:
    dist, angle = _goal_distance_and_angle(sx, sy)
    free_proj, nearest_def, cone_defs = _free_goal_projection(sx, sy, defenders, gk_pos)
    gk_dist = math.hypot(gk_pos[0] - sx, gk_pos[1] - sy) if gk_pos else dist
    gk_x = gk_pos[0] if gk_pos else PITCH_LENGTH_M - 1.5
    gk_y = gk_pos[1] if gk_pos else PITCH_WIDTH_M / 2.0
    return np.array(
        [
            sx, abs(sy - PITCH_WIDTH_M / 2.0), dist, angle,
            is_head, under_pressure, one_on_one,
            free_proj, nearest_def, cone_defs,
            gk_dist, PITCH_LENGTH_M - gk_x, abs(gk_y - PITCH_WIDTH_M / 2.0),
        ],
        dtype=np.float32,
    )


def pass_features(
    sx: float,
    sy: float,
    ex: float,
    ey: float,
    defenders: list[tuple[float, float]],
    under_pressure: int = 0,
    is_cross: int = 0,
    is_head: int = 0,
) -> tuple[np.ndarray, int]:
    dx, dy = ex - sx, ey - sy
    length = math.hypot(dx, dy)
    angle = math.atan2(dy, dx)
    ux, uy = (dx / length, dy / length) if length > 0.2 else (1.0, 0.0)
    nx, ny = -uy, ux
    cone_pressure = 0.0
    min_def_target = 25.0
    min_def_line = 25.0
    packing = 0

    for dfx, dfy in defenders:
        if sx < dfx < ex:
            packing += 1
        d_tgt = math.hypot(dfx - ex, dfy - ey)
        if d_tgt < min_def_target:
            min_def_target = d_tgt
        rel_x, rel_y = dfx - sx, dfy - sy
        along = rel_x * ux + rel_y * uy
        perp = abs(rel_x * nx + rel_y * ny)
        if 0.0 <= along <= length + 1.0:
            if perp < min_def_line:
                min_def_line = perp
            sigma = 1.2 + 0.14 * along
            cone_pressure += math.exp(-0.5 * (perp / sigma) ** 2)

    feats = np.array(
        [
            sx, abs(sy - PITCH_WIDTH_M / 2.0), ex, abs(ey - PITCH_WIDTH_M / 2.0),
            length, dx, abs(angle), under_pressure, is_cross, is_head,
            cone_pressure, min(25.0, min_def_target), min(25.0, min_def_line), packing,
        ],
        dtype=np.float32,
    )
    return feats, packing


def policy_features(bx: float, by: float, defenders: list[tuple[float, float]], teammates_ahead: int) -> np.ndarray:
    dist, angle = _goal_distance_and_angle(bx, by)
    defs_5m = sum(1 for dx, dy in defenders if math.hypot(dx - bx, dy - by) <= 5.0)
    defs_10m = sum(1 for dx, dy in defenders if math.hypot(dx - bx, dy - by) <= 10.0)
    nearest_def = min((math.hypot(dx - bx, dy - by) for dx, dy in defenders), default=15.0)
    return np.array(
        [bx, abs(by - PITCH_WIDTH_M / 2.0), dist, angle, defs_5m, defs_10m, min(20.0, nearest_def), teammates_ahead],
        dtype=np.float32,
    )


def fit_xt_grid(actions: list[CanonicalAction], iterations: int = 8) -> np.ndarray:
    nx, ny = XT_GRID_X, XT_GRID_Y
    shots = np.zeros((ny, nx), dtype=np.float64)
    goals = np.zeros((ny, nx), dtype=np.float64)
    moves = np.zeros((ny, nx), dtype=np.float64)
    trans = np.zeros((ny * nx, ny * nx), dtype=np.float64)

    def cell(x: float, y: float) -> tuple[int, int]:
        return int(np.clip(y / PITCH_WIDTH_M * ny, 0, ny - 1)), int(np.clip(x / PITCH_LENGTH_M * nx, 0, nx - 1))

    for a in actions:
        y1, x1 = cell(a.start_x, a.start_y)
        if a.action_type == "shot":
            shots[y1, x1] += 1.0
            if a.result == "success":
                goals[y1, x1] += 1.0
        elif a.action_type in {"pass", "cross", "dribble"}:
            moves[y1, x1] += 1.0
            if a.result == "success":
                y2, x2 = cell(a.end_x, a.end_y)
                trans[y1 * nx + x1, y2 * nx + x2] += 1.0

    totals = shots + moves + 1e-6
    s_prob = shots / totals
    m_prob = moves / totals
    g_prob = (goals + 0.02) / (shots + 1.0)
    T = np.divide(trans, np.maximum(trans.sum(axis=1, keepdims=True), 1.0))
    V = np.zeros((ny, nx), dtype=np.float64)
    payoff_shot = s_prob * g_prob
    for _ in range(iterations):
        V = payoff_shot + m_prob * (T @ V.ravel()).reshape((ny, nx))
    return V.astype(np.float32)


def default_prior_xt_grid() -> np.ndarray:
    xs = np.linspace(0.03, 0.97, XT_GRID_X)
    ys = np.linspace(-0.5, 0.5, XT_GRID_Y)
    xx, yy = np.meshgrid(xs, ys)
    return (0.008 + 0.34 * np.exp(-3.9 * np.hypot(1.0 - xx, yy * 0.72))).astype(np.float32)


def _estimate_psxg(xg: float, shot_speed_ms: float, end_y: float) -> float:
    speed_factor = np.clip((shot_speed_ms - 16.0) / 18.0, -0.4, 0.7)
    corner_offset = min(1.0, abs(end_y - PITCH_WIDTH_M / 2.0) / 3.4)
    logit = math.log(max(1e-4, xg) / max(1e-4, 1.0 - xg))
    return float(1.0 / (1.0 + math.exp(-(logit + 0.55 * speed_factor + 0.50 * (corner_offset - 0.35)))))


def _cos_align(dir_xy: tuple[float, float] | None, target_dx: float, target_dy: float) -> float:
    if dir_xy is None:
        return 0.0
    tlen = math.hypot(target_dx, target_dy)
    if tlen < 1e-4:
        return 0.0
    return (dir_xy[0] * target_dx + dir_xy[1] * target_dy) / tlen


def detect_defensive_gaps(
    carrier: TrackingPoint,
    poss_team: str,
    teammates: list[TrackingPoint],
    opponents: list[TrackingPoint],
    pc_home: np.ndarray,
    body_dir_xy: tuple[float, float] | None = None,
    xpass_model: XGBClassifier | None = None,
    min_gap_m: float = MIN_DEFENSIVE_GAP_M,
) -> dict[str, Any] | None:
    """
    Identify the best exploitable horizontal/diagonal gap between two adjacent defenders
    ahead of the ball carrier and compute entry probability (CELAH %).
    """
    def norm(x: float, y: float) -> tuple[float, float]:
        return (x, y) if poss_team == "home" else (PITCH_LENGTH_M - x, PITCH_WIDTH_M - y)

    def unnorm(x: float, y: float) -> tuple[float, float]:
        return (x, y) if poss_team == "home" else (PITCH_LENGTH_M - x, PITCH_WIDTH_M - y)

    bx, by = norm(carrier.x, carrier.y)
    # Defenders positioned ahead of the ball (exclude goalkeeper deep on goal line)
    front_defs = []
    def_xy_norm = []
    for p in opponents:
        ox, oy = norm(p.x, p.y)
        def_xy_norm.append((ox, oy))
        if not p.team.startswith("gk_") and bx + 2.0 <= ox <= min(PITCH_LENGTH_M - 3.0, bx + 32.0):
            front_defs.append((p, ox, oy))

    if len(front_defs) < 2:
        return None

    front_defs.sort(key=lambda item: item[2])  # sort laterally by y
    best: dict[str, Any] | None = None
    body_dir_norm = (
        (body_dir_xy[0], body_dir_xy[1]) if (body_dir_xy and poss_team == "home")
        else ((-body_dir_xy[0], -body_dir_xy[1]) if body_dir_xy else None)
    )

    for i in range(len(front_defs) - 1):
        p_a, ax, ay = front_defs[i]
        p_b, bx_d, by_d = front_defs[i + 1]
        # Skip defenders standing far apart in depth (different lines)
        if abs(ax - bx_d) > 10.0:
            continue
        gap_w = math.hypot(bx_d - ax, by_d - ay)
        if gap_w < min_gap_m or gap_w > 24.0:
            continue

        # Target pocket sits slightly behind the midpoint of the two defenders
        mid_x = 0.5 * (ax + bx_d)
        mid_y = 0.5 * (ay + by_d)
        pocket_x = min(PITCH_LENGTH_M - 3.0, mid_x + 4.5)
        pocket_y = mid_y
        dist_pocket = math.hypot(pocket_x - bx, pocket_y - by)
        if dist_pocket < 5.0 or dist_pocket > 38.0:
            continue

        # Pass corridor success probability through the gap
        feats, packing = pass_features(bx, by, pocket_x, pocket_y, def_xy_norm)
        if xpass_model is not None:
            p_pass = float(xpass_model.predict_proba(feats.reshape(1, -1))[0, 1])
        else:
            p_pass = float(np.clip(0.92 - 0.009 * dist_pocket - 0.14 * float(feats[10]), 0.10, 0.96))

        # Pitch control in the pocket behind the defenders
        pkt_world_x, pkt_world_y = unnorm(pocket_x, pocket_y)
        pc_pocket = point_pitch_control(pc_home, pkt_world_x, pkt_world_y, poss_team)

        # Width bonus (wider gap = easier pass/dribble lane)
        width_score = float(np.clip((gap_w - min_gap_m) / 9.0, 0.0, 1.0))

        # Carrier body-lean alignment toward the gap corridor (+1 aligned, -1 back turned)
        align = _cos_align(body_dir_norm, pocket_x - bx, pocket_y - by)
        lean_factor = float(np.clip(0.5 + 0.5 * align, 0.0, 1.0))

        # Nearby attacking runner boost
        runner = None
        runner_bonus = 0.0
        if teammates:
            cand = min(
                teammates,
                key=lambda tm: math.hypot(norm(tm.x, tm.y)[0] - pocket_x, norm(tm.x, tm.y)[1] - pocket_y),
            )
            rx, ry = norm(cand.x, cand.y)
            d_run = math.hypot(rx - pocket_x, ry - pocket_y)
            if d_run <= 12.0:
                runner = cand
                runner_bonus = max(0.0, (12.0 - d_run) / 12.0) * 0.15

        entry_prob = float(
            np.clip(
                0.38 * p_pass + 0.27 * pc_pocket + 0.15 * width_score + 0.12 * lean_factor + runner_bonus,
                0.05,
                0.96,
            )
        )
        entry_pct = round(entry_prob * 100.0, 1)

        # Score favors central, dangerous, high-probability gaps
        centrality = 1.0 - min(1.0, abs(pocket_y - PITCH_WIDTH_M / 2.0) / (PITCH_WIDTH_M / 2.0))
        rank_score = entry_prob * (0.75 + 0.25 * centrality) + 0.05 * (pocket_x / PITCH_LENGTH_M)

        if best is None or rank_score > best["_rank"]:
            da_world = unnorm(ax, ay)
            db_world = unnorm(bx_d, by_d)
            best = {
                "_rank": rank_score,
                "defender_a_id": p_a.track_id,
                "defender_b_id": p_b.track_id,
                "defender_a_xy": [round(da_world[0], 1), round(da_world[1], 1)],
                "defender_b_xy": [round(db_world[0], 1), round(db_world[1], 1)],
                "from_xy": [round(carrier.x, 1), round(carrier.y, 1)],
                "pocket_xy": [round(pkt_world_x, 1), round(pkt_world_y, 1)],
                "gap_width_m": round(gap_w, 1),
                "entry_pct": entry_pct,
                "packing": packing,
                "runner_track_id": runner.track_id if runner else None,
                "body_aligned": align >= 0.45,
                "pitch_control_pct": round(pc_pocket * 100.0, 1),
            }

    if best is None:
        return None
    best.pop("_rank", None)
    return best


class ActionInferenceEngine:
    """Loads StatsBomb-trained bundle (xT, xG, xPass, ActionPolicy) and outputs lines for Video + 2D Pitch."""

    def __init__(self, bundle_path: Path = ACTIONS_BUNDLE_PATH) -> None:
        self.bundle_path = Path(bundle_path)
        self.xt_grid: np.ndarray = default_prior_xt_grid()
        self.xg_model: XGBClassifier | None = None
        self.xpass_model: XGBClassifier | None = None
        self.policy_model: LogisticRegression | None = None
        self.metrics: dict[str, Any] = {"status": "analytic_fallback"}
        self._last_carrier_id: int | None = None
        self._last_carrier_xy: tuple[float, float] | None = None
        self._ball_miss_frames: int = 0
        self._max_carrier_lock_frames: int = 18
        self.try_load()

    def reset_carrier(self) -> None:
        self._last_carrier_id = None
        self._last_carrier_xy = None
        self._ball_miss_frames = 0

    def select_carrier(
        self,
        outfield: list[TrackingPoint],
        ball: TrackingPoint | None,
        commit: bool = False,
    ) -> tuple[TrackingPoint | None, str, float]:
        """Resolve active carrier across live ball, brief ball-dropout lock, or movement-focus fallback."""
        if not outfield:
            return None, "none", 0.0

        if ball is not None:
            carrier = min(outfield, key=lambda p: math.hypot(p.x - ball.x, p.y - ball.y))
            dist_ball = math.hypot(carrier.x - ball.x, carrier.y - ball.y)
            if commit:
                self._last_carrier_id = carrier.track_id
                self._last_carrier_xy = (carrier.x, carrier.y)
                self._ball_miss_frames = 0
            return carrier, "ball_locked", dist_ball

        # Brief dropout continuity: keep last carrier locked for ~1.8s at 10 FPS
        if self._last_carrier_id is not None and self._ball_miss_frames < self._max_carrier_lock_frames:
            carrier = next((p for p in outfield if p.track_id == self._last_carrier_id), None)
            if carrier is None and self._last_carrier_xy is not None:
                cand = min(outfield, key=lambda p: math.hypot(p.x - self._last_carrier_xy[0], p.y - self._last_carrier_xy[1]))
                if math.hypot(cand.x - self._last_carrier_xy[0], cand.y - self._last_carrier_xy[1]) <= 2.5:
                    carrier = cand
            if carrier is not None:
                if commit:
                    self._last_carrier_id = carrier.track_id
                    self._last_carrier_xy = (carrier.x, carrier.y)
                    self._ball_miss_frames += 1
                return carrier, "carrier_lock", 0.0

        # Movement-focus mode: pick active focal player near tactical center when both teams exist
        has_home = any(p.team in {"home", "gk_home"} for p in outfield)
        has_away = any(p.team in {"away", "gk_away"} for p in outfield)
        if not (has_home and has_away):
            return None, "classifying_teams", 0.0

        med_x = float(np.median([p.x for p in outfield]))
        med_y = float(np.median([p.y for p in outfield]))

        def _focus_cost(p: TrackingPoint) -> float:
            team = "home" if p.team in {"home", "gk_home"} else "away"
            opp_ahead = sum(
                1 for o in outfield
                if ("home" if o.team in {"home", "gk_home"} else "away") != team
                and not o.team.startswith("gk_")
                and ((o.x >= p.x + 2.0) if team == "home" else (o.x <= p.x - 2.0))
            )
            # Prefer a player facing an active defensive block so CELAH % stays informative
            line_bonus = 6.0 if opp_ahead >= 2 else 0.0
            return math.hypot(p.x - med_x, p.y - med_y) - 0.8 * min(4.0, p.speed_ms) - line_bonus

        carrier = min(outfield, key=_focus_cost)
        return carrier, "movement_focus", 0.0

    def try_load(self) -> bool:
        if not self.bundle_path.exists():
            return False
        try:
            bundle = joblib.load(self.bundle_path)
            self.xt_grid = np.asarray(bundle["xt_grid"], dtype=np.float32)
            self.xg_model = bundle["xg_model"]
            self.xpass_model = bundle["xpass_model"]
            self.policy_model = bundle["policy_model"]
            self.metrics = bundle.get("metrics", {"status": "loaded"})
            return True
        except Exception:
            return False

    def lookup_xt(self, x: float, y: float, team: str = "home") -> float:
        ex = x if team == "home" else (PITCH_LENGTH_M - x)
        ey = y if team == "home" else (PITCH_WIDTH_M - y)
        ix = int(np.clip(ex / PITCH_LENGTH_M * XT_GRID_X, 0, XT_GRID_X - 1))
        iy = int(np.clip(ey / PITCH_WIDTH_M * XT_GRID_Y, 0, XT_GRID_Y - 1))
        return float(self.xt_grid[iy, ix])

    def infer_frame(
        self,
        players: list[TrackingPoint],
        ball: TrackingPoint | None,
        pc_home: np.ndarray,
        carrier_orientation: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not players:
            return {"active": False, "reason": "no_players"}

        outfield = [p for p in players if p.team in {"home", "away", "gk_home", "gk_away"}]
        carrier, carrier_source, dist_ball = self.select_carrier(outfield, ball, commit=True)
        if carrier is None:
            return {"active": False, "reason": carrier_source}

        poss_team = "home" if carrier.team in {"home", "gk_home"} else "away"

        def norm_xy(x: float, y: float) -> tuple[float, float]:
            return (x, y) if poss_team == "home" else (PITCH_LENGTH_M - x, PITCH_WIDTH_M - y)

        bx, by = norm_xy(carrier.x, carrier.y)
        teammates = [p for p in outfield if p.track_id != carrier.track_id and ("home" if "home" in p.team else "away") == poss_team]
        opponents = [p for p in outfield if ("home" if "home" in p.team else "away") != poss_team]

        def_xy = [norm_xy(p.x, p.y) for p in opponents]
        gk_opp = next((norm_xy(p.x, p.y) for p in opponents if p.team.startswith("gk_")), None)
        if gk_opp is None and def_xy:
            cand = max(def_xy, key=lambda pt: pt[0])
            if cand[0] >= 88.0:
                gk_opp = cand

        body_dir_xy = tuple(carrier_orientation["dir_xy"]) if carrier_orientation and carrier_orientation.get("dir_xy") else None
        body_dir_norm = (
            body_dir_xy if (body_dir_xy and poss_team == "home")
            else ((-body_dir_xy[0], -body_dir_xy[1]) if body_dir_xy else None)
        )

        # Stage A: Action Policy P(Pass | Shoot | Dribble) sharpened by body-lean alignment
        tm_ahead = sum(1 for p in teammates if norm_xy(p.x, p.y)[0] > bx + 1.0)
        p_feat = policy_features(bx, by, def_xy, tm_ahead).reshape(1, -1)
        if self.policy_model is not None:
            p_raw = self.policy_model.predict_proba(p_feat)[0]
            prob_map = {str(c): float(v) for c, v in zip(self.policy_model.classes_, p_raw)}
            p_pass = prob_map.get("pass", 0.65)
            p_shoot = prob_map.get("shot", 0.05)
            p_dribble = prob_map.get("dribble", 0.30)
        else:
            dist_g, _ = _goal_distance_and_angle(bx, by)
            p_shoot = float(np.clip(0.55 * math.exp(-dist_g / 11.0), 0.01, 0.55))
            p_dribble = 0.28
            p_pass = max(0.15, 1.0 - p_shoot - p_dribble)

        # Nudge policy gently when body lean visibly faces goal or turns away
        goal_align = _cos_align(body_dir_norm, PITCH_LENGTH_M - bx, PITCH_WIDTH_M / 2.0 - by)
        if bx >= 70.0 and goal_align > 0.55:
            p_shoot *= 1.0 + 0.35 * goal_align
        elif goal_align < -0.35:
            p_shoot *= 0.65
            p_pass *= 1.15
        s_tot = p_pass + p_shoot + p_dribble
        p_pass, p_shoot, p_dribble = p_pass / s_tot, p_shoot / s_tot, p_dribble / s_tot

        # Shot threat (xG freeze-frame)
        s_feat = shot_features(bx, by, def_xy, gk_opp).reshape(1, -1)
        free_proj = float(s_feat[0, 7])
        if self.xg_model is not None:
            xg_val = float(self.xg_model.predict_proba(s_feat)[0, 1])
        else:
            dist_g, angle_g = _goal_distance_and_angle(bx, by)
            xg_val = float(1.0 / (1.0 + math.exp(-(-0.8 - 0.14 * dist_g + 2.2 * angle_g + 0.8 * free_proj))))
        if bx < 68.0:
            xg_val *= 0.08

        shot_detected = False
        psxg_val = None
        ball_speed_kmh = 0.0
        if ball is not None:
            ball_speed_kmh = round(ball.speed_kmh, 1)
            ball_vx_norm = ball.vx if poss_team == "home" else -ball.vx
            if ball.speed_ms >= 13.5 and ball_vx_norm >= 10.0 and bx >= 72.0:
                shot_detected = True
                t_goal = max(0.05, (PITCH_LENGTH_M - bx) / max(1.0, ball_vx_norm))
                psxg_val = round(_estimate_psxg(xg_val, ball.speed_ms, ball.y + ball.vy * t_goal), 3)

        # Top pass options refined with body-lean alignment
        cur_xt = self.lookup_xt(carrier.x, carrier.y, poss_team)
        under_pressure = int(any(math.hypot(dx - bx, dy - by) <= 3.5 for dx, dy in def_xy))
        options: list[dict[str, Any]] = []
        for tm in teammates:
            tx, ty = norm_xy(tm.x, tm.y)
            d_pass = math.hypot(tx - bx, ty - by)
            if d_pass < 3.5 or d_pass > 55.0:
                continue
            feats, packing = pass_features(bx, by, tx, ty, def_xy, under_pressure=under_pressure)
            if self.xpass_model is not None:
                xpass = float(self.xpass_model.predict_proba(feats.reshape(1, -1))[0, 1])
            else:
                xpass = float(np.clip(0.94 - 0.008 * d_pass - 0.16 * float(feats[10]), 0.08, 0.97))

            pc_tgt = point_pitch_control(pc_home, tm.x, tm.y, poss_team)
            xpass_live = float(np.clip(0.65 * xpass + 0.35 * pc_tgt, 0.05, 0.98))
            tgt_xt = self.lookup_xt(tm.x, tm.y, poss_team)
            risk_penalty = (1.0 - xpass_live) * max(0.015, (1.0 - bx / PITCH_LENGTH_M) * 0.09)
            cxt_delta = xpass_live * (tgt_xt - cur_xt) - risk_penalty
            tm_align = _cos_align(body_dir_norm, tx - bx, ty - by)
            options.append(
                {
                    "track_id": tm.track_id,
                    "team": poss_team,
                    "from_xy": [round(carrier.x, 1), round(carrier.y, 1)],
                    "to_xy": [round(tm.x, 1), round(tm.y, 1)],
                    "distance_m": round(d_pass, 1),
                    "xpass_pct": round(xpass_live * 100.0, 1),
                    "pitch_control_pct": round(pc_tgt * 100.0, 1),
                    "delta_cxt": round(cxt_delta, 4),
                    "packing": packing,
                    "score_rank": cxt_delta + 0.025 * xpass_live + 0.018 * max(0.0, tm_align),
                }
            )

        options.sort(key=lambda o: o["score_rank"], reverse=True)
        top3 = options[:3]
        if top3:
            logits = np.array([o["score_rank"] * 18.0 for o in top3], dtype=np.float64)
            logits -= np.max(logits)
            shares = np.exp(logits) / np.sum(np.exp(logits))
            for o, sh in zip(top3, shares):
                o["xreceiver_pct"] = round(float(sh * 100.0), 1)
                o.pop("score_rank", None)

        # Defensive Gap Penetration Detection (CELAH %)
        best_gap = detect_defensive_gaps(
            carrier=carrier,
            poss_team=poss_team,
            teammates=teammates,
            opponents=opponents,
            pc_home=pc_home,
            body_dir_xy=body_dir_xy,
            xpass_model=self.xpass_model,
        )

        # Build clean broadcast visual lines: max 2 pass + 1 gap + 1 shoot near goal
        goal_x = PITCH_LENGTH_M if poss_team == "home" else 0.0
        shoot_line = None
        if bx >= 70.0 or p_shoot >= 0.18:
            shoot_line = {
                "from_xy": [round(carrier.x, 1), round(carrier.y, 1)],
                "to_xy": [round(goal_x, 1), round(PITCH_WIDTH_M / 2.0, 1)],
                "post_top_xy": [round(goal_x, 1), round(GOAL_Y_MAX, 1)],
                "post_bot_xy": [round(goal_x, 1), round(GOAL_Y_MIN, 1)],
                "pct": round(p_shoot * 100.0, 1),
                "xg_pct": round(xg_val * 100.0, 1),
            }

        visual_lines = {
            "pass_top2": top3[:2],
            "gap": best_gap if (best_gap and best_gap["entry_pct"] >= MIN_GAP_ENTRY_PCT) else None,
            "shoot": shoot_line,
            "lean": carrier_orientation,
        }

        return {
            "active": True,
            "carrier_source": carrier_source,
            "possessing_team": poss_team,
            "carrier_track_id": carrier.track_id,
            "carrier_xy": [round(carrier.x, 1), round(carrier.y, 1)],
            "carrier_dist_ball_m": round(dist_ball, 2),
            "current_xt": round(cur_xt, 4),
            "action_policy": {
                "pass_pct": round(p_pass * 100.0, 1),
                "shoot_pct": round(p_shoot * 100.0, 1),
                "dribble_pct": round(p_dribble * 100.0, 1),
            },
            "pass_options_top3": top3,
            "best_gap": best_gap,
            "carrier_orientation": carrier_orientation,
            "visual_lines": visual_lines,
            "shot_threat": {
                "xg": round(xg_val, 3),
                "free_goal_pct": round(free_proj * 100.0, 1),
                "defenders_in_cone": int(s_feat[0, 9]),
                "shot_detected": shot_detected,
                "psxg": psxg_val,
                "ball_speed_kmh": ball_speed_kmh,
            },
            "model_source": self.metrics.get("status", "unknown"),
        }
