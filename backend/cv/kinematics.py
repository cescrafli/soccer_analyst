"""10 Hz speed smoothing (5-point MA), dual absolute/%PSV-99 velocity, and BIP-normalized fatigue detection."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from backend.data.schema import TrackingPoint
from config import (
    ACCEL_HIGH_MS2,
    ACCEL_MOD_MS2,
    DECEL_HIGH_MS2,
    DECEL_MOD_MS2,
    HSR_THRESHOLD_KMH,
    MAX_PHYSIOLOGICAL_SPEED_MS,
    MIN_EVENT_DURATION_S,
    PSV99_MIN_SPEED_MS,
    RELATIVE_HSR_RATIO,
    RELATIVE_SPRINT_RATIO,
    SPRINT_THRESHOLD_KMH,
)


@dataclass
class TrackKinematicsBuffer:
    track_id: int
    team: str
    raw_xy: deque[tuple[float, float, float]] = field(default_factory=lambda: deque(maxlen=15))  # (t, x, y)
    smooth_xy: deque[tuple[float, float, float]] = field(default_factory=lambda: deque(maxlen=30))
    speeds_ms_above_cut: deque[float] = field(default_factory=lambda: deque(maxlen=400))
    last_vx: float = 0.0
    last_vy: float = 0.0
    last_speed_ms: float = 0.0
    last_accel_ms2: float = 0.0
    hsr_streak_s: float = 0.0
    sprint_streak_s: float = 0.0
    peak_kmh: float = 0.0
    psv99_kmh: float = 28.0  # Sensible initial pro prior until enough >4 m/s samples accrue
    hsr_distance_total_m: float = 0.0
    sprint_count: int = 0
    in_sprint: bool = False
    last_hsr_bip_s: float | None = None
    recovery_gaps_s: deque[float] = field(default_factory=lambda: deque(maxlen=20))


class KinematicsEngine:
    """
    Applies the FIFA EPTS Hawk-Eye-inspired 5-point moving average at 10 Hz,
    stores absolute speed (tactical/pitch control) + relative %PSV-99 (physiological fatigue),
    and freezes updates when the broadcast leaves tactical wide view.
    """

    def __init__(self) -> None:
        self.buffers: dict[int, TrackKinematicsBuffer] = {}
        self.bip_seconds: float = 0.0
        self._last_t: float | None = None
        # Rolling 1-second buckets for BIP-normalized team HSR rate (avoids peak regression-to-mean trap)
        self._bip_hsr_buckets: deque[tuple[float, float]] = deque(maxlen=3600)  # (bip_s, hsr_m)
        self._recovery_history: deque[tuple[float, float]] = deque(maxlen=200)  # (bip_s, gap_s)
        self.top_speed_events: deque[dict[str, Any]] = deque(maxlen=15)

    def reset(self) -> None:
        self.buffers.clear()
        self.bip_seconds = 0.0
        self._last_t = None
        self._bip_hsr_buckets.clear()
        self._recovery_history.clear()
        self.top_speed_events.clear()

    def update(
        self,
        t_now_s: float,
        entities: list[dict[str, Any]],  # {"track_id", "team", "x", "y", "is_detected", "conf", "bbox"}
        tactical_view: bool,
        calibrated: bool,
    ) -> tuple[list[TrackingPoint], dict[str, Any]]:
        if self._last_t is None:
            dt = 0.1
        else:
            dt = max(0.02, min(0.5, t_now_s - self._last_t))
        self._last_t = t_now_s

        points: list[TrackingPoint] = []
        speed_alerts: list[dict[str, Any]] = []
        frame_hsr_m = 0.0

        # Do not accumulate speed/BIP while paused on replay or close-up
        if tactical_view:
            self.bip_seconds += dt

        for ent in entities:
            tid = int(ent["track_id"])
            team = ent["team"]
            x, y = float(ent["x"]), float(ent["y"])
            is_det = bool(ent.get("is_detected", True))
            conf = float(ent.get("conf", 1.0))
            bbox = list(ent.get("bbox", []))

            if team == "ball":
                buf = self.buffers.get(-1)
                if buf is None:
                    buf = TrackKinematicsBuffer(track_id=-1, team="ball")
                    self.buffers[-1] = buf
                vx = vy = spd = 0.0
                if tactical_view and buf.raw_xy:
                    pt_prev, px_prev, py_prev = buf.raw_xy[-1]
                    bdt = max(0.03, t_now_s - pt_prev)
                    vx = (x - px_prev) / bdt
                    vy = (y - py_prev) / bdt
                    spd = min(38.0, float(np.hypot(vx, vy)))  # hard-struck shot <=38 m/s
                if tactical_view:
                    buf.raw_xy.append((t_now_s, x, y))
                points.append(
                    TrackingPoint(
                        track_id=-1,
                        team="ball",
                        x=round(x, 2),
                        y=round(y, 2),
                        vx=round(vx, 2),
                        vy=round(vy, 2),
                        speed_ms=round(spd, 2),
                        speed_kmh=round(spd * 3.6, 1),
                        is_detected=is_det,
                        confidence=round(conf, 3),
                        bbox=bbox,
                    )
                )
                continue

            buf = self.buffers.get(tid)
            if buf is None:
                buf = TrackKinematicsBuffer(track_id=tid, team=team)
                self.buffers[tid] = buf
            buf.team = team

            if not tactical_view:
                points.append(
                    TrackingPoint(
                        track_id=tid,
                        team=team,
                        x=round(x, 2),
                        y=round(y, 2),
                        vx=0.0,
                        vy=0.0,
                        speed_ms=0.0,
                        speed_kmh=0.0,
                        psv99_kmh=round(buf.psv99_kmh, 1),
                        is_detected=False,
                        confidence=round(conf, 3),
                        bbox=bbox,
                    )
                )
                continue

            buf.raw_xy.append((t_now_s, x, y))
            # 5-point moving average smoothing (matches FIFA EPTS protocol)
            win = list(buf.raw_xy)[-5:]
            sx = float(np.mean([p[1] for p in win]))
            sy = float(np.mean([p[2] for p in win]))
            buf.smooth_xy.append((t_now_s, sx, sy))

            vx = vy = speed_ms = accel_ms2 = 0.0
            if calibrated and len(buf.smooth_xy) >= 2:
                prev_t, prev_x, prev_y = buf.smooth_xy[-2]
                sdt = max(0.03, t_now_s - prev_t)
                raw_vx = (sx - prev_x) / sdt
                raw_vy = (sy - prev_y) / sdt
                raw_spd = float(np.hypot(raw_vx, raw_vy))
                if raw_spd > MAX_PHYSIOLOGICAL_SPEED_MS:
                    # Clamp impossible tracking jump (likely ID swap / homography glitch)
                    scale = MAX_PHYSIOLOGICAL_SPEED_MS / raw_spd
                    raw_vx *= scale
                    raw_vy *= scale
                    raw_spd = MAX_PHYSIOLOGICAL_SPEED_MS
                vx = 0.55 * buf.last_vx + 0.45 * raw_vx
                vy = 0.55 * buf.last_vy + 0.45 * raw_vy
                speed_ms = float(np.hypot(vx, vy))
                accel_ms2 = (speed_ms - buf.last_speed_ms) / sdt
                accel_ms2 = max(-6.5, min(6.5, accel_ms2))

            buf.last_vx, buf.last_vy = vx, vy
            buf.last_speed_ms = speed_ms
            buf.last_accel_ms2 = accel_ms2
            speed_kmh = speed_ms * 3.6
            if speed_kmh > buf.peak_kmh:
                buf.peak_kmh = speed_kmh

            if calibrated and speed_ms >= PSV99_MIN_SPEED_MS:
                buf.speeds_ms_above_cut.append(speed_ms)
                if len(buf.speeds_ms_above_cut) >= 12:
                    buf.psv99_kmh = max(24.0, float(np.percentile(buf.speeds_ms_above_cut, 99)) * 3.6)

            pct_psv99 = (speed_kmh / buf.psv99_kmh * 100.0) if buf.psv99_kmh > 0 else 0.0

            # Discrete event duration >= 0.7s (SkillCorner standard)
            rel_hsr_kmh = buf.psv99_kmh * RELATIVE_HSR_RATIO
            rel_sprint_kmh = buf.psv99_kmh * RELATIVE_SPRINT_RATIO
            if speed_kmh >= HSR_THRESHOLD_KMH:
                buf.hsr_streak_s += dt
                dist_step = speed_ms * dt
                buf.hsr_distance_total_m += dist_step
                frame_hsr_m += dist_step
                if buf.hsr_streak_s >= MIN_EVENT_DURATION_S:
                    if buf.last_hsr_bip_s is not None:
                        gap = self.bip_seconds - buf.last_hsr_bip_s
                        if 3.0 <= gap <= 240.0:
                            buf.recovery_gaps_s.append(gap)
                            self._recovery_history.append((self.bip_seconds, gap))
                    buf.last_hsr_bip_s = self.bip_seconds
            else:
                buf.hsr_streak_s = 0.0

            if speed_kmh >= max(SPRINT_THRESHOLD_KMH, rel_sprint_kmh):
                buf.sprint_streak_s += dt
                if buf.sprint_streak_s >= MIN_EVENT_DURATION_S and not buf.in_sprint:
                    buf.in_sprint = True
                    buf.sprint_count += 1
                    alert = {
                        "track_id": tid,
                        "team": team,
                        "speed_kmh": round(speed_kmh, 1),
                        "pct_psv99": round(pct_psv99, 1),
                        "bip_s": round(self.bip_seconds, 1),
                        "label": "Speed Alert (>90% PSV-99)",
                    }
                    speed_alerts.append(alert)
                    self.top_speed_events.append(alert)
            else:
                buf.sprint_streak_s = 0.0
                buf.in_sprint = False

            points.append(
                TrackingPoint(
                    track_id=tid,
                    team=team,
                    x=round(sx, 2),
                    y=round(sy, 2),
                    vx=round(vx, 2),
                    vy=round(vy, 2),
                    speed_ms=round(speed_ms, 2),
                    speed_kmh=round(speed_kmh, 1),
                    accel_ms2=round(accel_ms2, 2),
                    psv99_kmh=round(buf.psv99_kmh, 1),
                    pct_psv99=round(pct_psv99, 1),
                    is_detected=is_det,
                    confidence=round(conf, 3),
                    bbox=bbox,
                )
            )

        if tactical_view and calibrated:
            self._bip_hsr_buckets.append((self.bip_seconds, frame_hsr_m))

        summary = self._build_summary(speed_alerts, calibrated, tactical_view)
        return points, summary

    def _build_summary(self, frame_alerts: list[dict[str, Any]], calibrated: bool, tactical_view: bool) -> dict[str, Any]:
        # Composite BIP fatigue check (compares rolling 5-min BIP vs non-peak historical average, not peak 5-min)
        fatigue_flag = False
        fatigue_detail = "Collecting BIP baseline"
        hsr_per_min_recent = 0.0
        hsr_per_min_baseline = 0.0
        recovery_gap_delta_pct = 0.0

        if self.bip_seconds >= 300.0 and len(self._bip_hsr_buckets) > 30:
            cutoff_recent = self.bip_seconds - 300.0
            hsr_recent = sum(d for t, d in self._bip_hsr_buckets if t >= cutoff_recent)
            hsr_earlier = sum(d for t, d in self._bip_hsr_buckets if t < cutoff_recent)
            min_earlier = max(1.0, cutoff_recent / 60.0)
            hsr_per_min_recent = hsr_recent / 5.0
            hsr_per_min_baseline = hsr_earlier / min_earlier

            rec_recent = [g for t, g in self._recovery_history if t >= cutoff_recent]
            rec_early = [g for t, g in self._recovery_history if t < cutoff_recent]
            if rec_recent and rec_early:
                m_rec, m_ear = float(np.mean(rec_recent)), float(np.mean(rec_early))
                if m_ear > 0:
                    recovery_gap_delta_pct = (m_rec - m_ear) / m_ear * 100.0

            drop_pct = ((hsr_per_min_recent - hsr_per_min_baseline) / max(1.0, hsr_per_min_baseline)) * 100.0
            if drop_pct <= -15.0 and recovery_gap_delta_pct >= 15.0:
                fatigue_flag = True
                fatigue_detail = f"HSR/min BIP {drop_pct:.0f}% & recovery +{recovery_gap_delta_pct:.0f}%"
            else:
                fatigue_detail = f"HSR/min BIP {drop_pct:+.0f}% vs avg baseline"
        elif not calibrated:
            fatigue_detail = "Calibrate 4 pitch points for exact km/h"
        elif not tactical_view:
            fatigue_detail = "Paused (non-tactical camera)"

        top_speeds = sorted(
            [
                {
                    "track_id": b.track_id,
                    "team": b.team,
                    "speed_kmh": round(b.last_speed_ms * 3.6, 1),
                    "peak_kmh": round(b.peak_kmh, 1),
                    "psv99_kmh": round(b.psv99_kmh, 1),
                    "pct_psv99": round((b.last_speed_ms * 3.6) / max(1.0, b.psv99_kmh) * 100.0, 1),
                    "sprints": b.sprint_count,
                }
                for b in self.buffers.values()
                if b.track_id >= 0 and b.peak_kmh > 0
            ],
            key=lambda x: x["peak_kmh"],
            reverse=True,
        )[:5]

        return {
            "bip_minutes": round(self.bip_seconds / 60.0, 2),
            "hsr_per_min_bip_recent": round(hsr_per_min_recent, 1),
            "hsr_per_min_bip_baseline": round(hsr_per_min_baseline, 1),
            "recovery_gap_delta_pct": round(recovery_gap_delta_pct, 1),
            "fatigue_flag": fatigue_flag,
            "fatigue_detail": fatigue_detail,
            "top_speeds": top_speeds,
            "recent_alerts": list(self.top_speed_events)[-5:],
            "frame_alerts": frame_alerts,
            "thresholds": {
                "hsr_kmh": HSR_THRESHOLD_KMH,
                "sprint_kmh": SPRINT_THRESHOLD_KMH,
                "accel_mod_ms2": ACCEL_MOD_MS2,
                "accel_high_ms2": ACCEL_HIGH_MS2,
                "decel_mod_ms2": DECEL_MOD_MS2,
                "decel_high_ms2": DECEL_HIGH_MS2,
            },
        }
