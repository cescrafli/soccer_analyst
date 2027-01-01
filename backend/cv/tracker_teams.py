"""Lightweight ByteTrack multi-object tracker, HSV K-Means jersey team classifier, and Kalman ball tracker."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Literal

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans

from backend.cv.yolo_detector import RawDetection
from config import BALL_MAX_EXTRAPOLATION_FRAMES


def _iou(a: list[float], b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1e-6, (bx2 - bx1) * (by2 - by1))
    return inter / (area_a + area_b - inter)


def _extract_jersey_lab(frame_bgr: np.ndarray, bbox: list[float]) -> np.ndarray | None:
    """Extract upper-torso jersey color in CIE Lab (robust to stadium shadows), ignoring green turf."""
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    bw, bh = x2 - x1, y2 - y1
    if bw < 6 or bh < 12:
        return None
    tx1 = max(0, min(w - 1, x1 + int(bw * 0.20)))
    tx2 = max(tx1 + 1, min(w, x2 - int(bw * 0.20)))
    ty1 = max(0, min(h - 1, y1 + int(bh * 0.16)))
    ty2 = max(ty1 + 1, min(h, y1 + int(bh * 0.56)))
    crop = frame_bgr[ty1:ty2, tx1:tx2]
    if crop.size == 0:
        return None

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, np.array([30, 35, 35]), np.array([90, 255, 255]))
    fg = green == 0
    if int(np.count_nonzero(fg)) < 8:
        fg = np.ones(crop.shape[:2], dtype=bool)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    # Weight chromaticity (a, b) higher than luminance (L)
    feat = np.median(lab[fg], axis=0)
    feat[0] *= 0.45
    return feat


@dataclass
class TrackState:
    track_id: int
    bbox: list[float]
    cx: float
    cy: float
    vx: float = 0.0
    vy: float = 0.0
    hits: int = 1
    age: int = 1
    time_since_update: int = 0
    conf: float = 0.5
    cls_name: str = "player"
    team_votes: deque[str] = field(default_factory=lambda: deque(maxlen=25))
    trail: deque[tuple[float, float]] = field(default_factory=lambda: deque(maxlen=6))

    def predict(self) -> None:
        self.cx += self.vx
        self.cy += self.vy
        bw = self.bbox[2] - self.bbox[0]
        bh = self.bbox[3] - self.bbox[1]
        self.bbox = [self.cx - bw / 2.0, self.cy - bh / 2.0, self.cx + bw / 2.0, self.cy + bh / 2.0]
        self.age += 1
        self.time_since_update += 1

    def update(self, det: RawDetection) -> None:
        ncx = (det.bbox[0] + det.bbox[2]) / 2.0
        ncy = (det.bbox[1] + det.bbox[3]) / 2.0
        # Exponentially smoothed pixel velocity
        self.vx = 0.65 * self.vx + 0.35 * (ncx - self.cx)
        self.vy = 0.65 * self.vy + 0.35 * (ncy - self.cy)
        self.cx, self.cy = ncx, ncy
        self.bbox = list(det.bbox)
        self.conf = det.conf
        self.cls_name = det.cls_name
        self.hits += 1
        self.time_since_update = 0
        self.trail.append((round(ncx, 1), round(float(det.bbox[3]), 1)))

    @property
    def stable_team(self) -> Literal["home", "away", "gk_home", "gk_away", "referee", "unknown"]:
        if self.cls_name == "referee":
            return "referee"
        if not self.team_votes:
            return "unknown"
        return Counter(self.team_votes).most_common(1)[0][0]  # type: ignore[return-value]


class BallKalmanTracker:
    """Constant-velocity 4-state Kalman tracker interpolating short ball occlusions (<=8 frames)."""

    def __init__(self, max_extrap_frames: int = BALL_MAX_EXTRAPOLATION_FRAMES) -> None:
        self.max_extrap_frames = max_extrap_frames
        self.kf = cv2.KalmanFilter(4, 2)
        self.kf.transitionMatrix = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
        self.kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.08
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 0.5
        self.initialized = False
        self.missed = 0
        self.last_bbox: list[float] = []
        self.last_conf: float = 0.0

    def reset(self) -> None:
        self.initialized = False
        self.missed = 0
        self.last_bbox = []

    def update(self, ball_dets: list[RawDetection]) -> tuple[list[float] | None, float, bool]:
        """Return (bbox, confidence, is_detected). False means Kalman extrapolated."""
        if ball_dets:
            if self.initialized:
                pred = self.kf.predict()
                px, py = float(pred[0, 0]), float(pred[1, 0])
                # Choose highest-score detection plausible relative to predicted position
                best = min(
                    ball_dets,
                    key=lambda d: np.hypot((d.bbox[0] + d.bbox[2]) / 2 - px, (d.bbox[1] + d.bbox[3]) / 2 - py) - 60.0 * d.conf,
                )
            else:
                best = max(ball_dets, key=lambda d: d.conf)

            cx = (best.bbox[0] + best.bbox[2]) / 2.0
            cy = (best.bbox[1] + best.bbox[3]) / 2.0
            meas = np.array([[np.float32(cx)], [np.float32(cy)]])
            if not self.initialized:
                self.kf.statePost = np.array([[cx], [cy], [0.0], [0.0]], np.float32)
                self.initialized = True
            else:
                self.kf.correct(meas)
            self.missed = 0
            self.last_bbox = list(best.bbox)
            self.last_conf = best.conf
            return self.last_bbox, self.last_conf, True

        if self.initialized and self.missed < self.max_extrap_frames:
            pred = self.kf.predict()
            px, py = float(pred[0, 0]), float(pred[1, 0])
            bw = (self.last_bbox[2] - self.last_bbox[0]) if self.last_bbox else 10.0
            bh = (self.last_bbox[3] - self.last_bbox[1]) if self.last_bbox else 10.0
            self.missed += 1
            extrap_bbox = [px - bw / 2.0, py - bh / 2.0, px + bw / 2.0, py + bh / 2.0]
            return extrap_bbox, max(0.05, self.last_conf * (0.85 ** self.missed)), False

        self.reset()
        return None, 0.0, False


class ByteTrackTeamManager:
    """Two-stage ByteTrack + temporally stabilized K-Means HSV/Lab jersey clustering."""

    def __init__(self, high_thresh: float = 0.45, max_age: int = 18) -> None:
        self.high_thresh = high_thresh
        self.max_age = max_age
        self.next_id = 1
        self.tracks: list[TrackState] = []
        self.ball_tracker = BallKalmanTracker()

        self.team_centers: np.ndarray | None = None  # shape (2, 3) Lab weighted
        self.team_swapped = False
        self.team_colors_rgb: dict[str, tuple[int, int, int]] = {
            "home": (56, 189, 248),
            "away": (244, 63, 94),
        }

    def reset_for_scene_cut(self) -> None:
        self.tracks.clear()
        self.ball_tracker.reset()

    def reset_team_colors(self) -> None:
        self.team_centers = None
        for t in self.tracks:
            t.team_votes.clear()

    def swap_teams(self) -> None:
        self.team_swapped = not self.team_swapped
        self.team_colors_rgb["home"], self.team_colors_rgb["away"] = (
            self.team_colors_rgb["away"],
            self.team_colors_rgb["home"],
        )
        swap_map = {"home": "away", "away": "home", "gk_home": "gk_away", "gk_away": "gk_home"}
        for t in self.tracks:
            t.team_votes = deque([swap_map.get(v, v) for v in t.team_votes], maxlen=25)

    def _match(self, tracks: list[TrackState], dets: list[RawDetection], iou_thresh: float) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        if not tracks or not dets:
            return [], list(range(len(tracks))), list(range(len(dets)))
        cost = np.ones((len(tracks), len(dets)), dtype=np.float32)
        for ti, tr in enumerate(tracks):
            for di, det in enumerate(dets):
                iou = _iou(tr.bbox, det.bbox)
                cost[ti, di] = 1.0 - iou
        r_idx, c_idx = linear_sum_assignment(cost)
        matched, u_tr, u_det = [], set(range(len(tracks))), set(range(len(dets)))
        for r, c in zip(r_idx, c_idx):
            if 1.0 - cost[r, c] >= iou_thresh:
                matched.append((int(r), int(c)))
                u_tr.discard(int(r))
                u_det.discard(int(c))
        return matched, sorted(u_tr), sorted(u_det)

    def _fit_or_assign_teams(self, frame_bgr: np.ndarray, active_tracks: list[TrackState]) -> None:
        feats: list[np.ndarray] = []
        feat_tracks: list[TrackState] = []
        for tr in active_tracks:
            if tr.cls_name in {"referee", "goalkeeper"}:
                continue
            f = _extract_jersey_lab(frame_bgr, tr.bbox)
            if f is not None:
                feats.append(f)
                feat_tracks.append(tr)

        if not feats:
            return
        mat = np.vstack(feats)

        # Fit K-Means once when enough players are visible (or lock centroids to avoid flip-flop)
        if self.team_centers is None and len(mat) >= 6:
            km = KMeans(n_clusters=2, n_init=5, random_state=42)
            km.fit(mat)
            self.team_centers = km.cluster_centers_.astype(np.float32)
            self._update_rgb_swatches()

        if self.team_centers is None:
            return

        dists = np.linalg.norm(mat[:, None, :] - self.team_centers[None, :, :], axis=2)
        min_d = np.min(dists, axis=1)
        labels = np.argmin(dists, axis=1)
        # Adaptive outlier cutoff for referee/goalkeeper wearing distinct jersey color
        spread = float(np.median(min_d)) if len(min_d) > 0 else 15.0
        outlier_cutoff = max(28.0, spread * 2.6)

        for tr, lbl, d in zip(feat_tracks, labels, min_d):
            if d > outlier_cutoff:
                tr.team_votes.append("referee")
            else:
                eff_lbl = (1 - int(lbl)) if self.team_swapped else int(lbl)
                tr.team_votes.append("home" if eff_lbl == 0 else "away")

    def _update_rgb_swatches(self) -> None:
        if self.team_centers is None:
            return
        for idx, role in ((0, "home"), (1, "away")):
            c = self.team_centers[idx].copy()
            c[0] /= 0.45
            lab_px = np.uint8([[np.clip(c, 0, 255)]])
            bgr = cv2.cvtColor(lab_px, cv2.COLOR_LAB2BGR)[0, 0]
            target = ("away" if role == "home" else "home") if self.team_swapped else role
            self.team_colors_rgb[target] = (int(bgr[2]), int(bgr[1]), int(bgr[0]))

    def update(
        self,
        frame_bgr: np.ndarray,
        detections: list[RawDetection],
    ) -> tuple[list[TrackState], dict | None]:
        """Run ByteTrack association + jersey team voting + ball Kalman tracking."""
        person_dets = [d for d in detections if d.cls_name != "ball"]
        ball_dets = [d for d in detections if d.cls_name == "ball"]

        high_dets = [d for d in person_dets if d.conf >= self.high_thresh]
        low_dets = [d for d in person_dets if d.conf < self.high_thresh]

        for tr in self.tracks:
            tr.predict()

        # Stage 1: match high-confidence detections
        matched_1, u_tr_1, u_det_1 = self._match(self.tracks, high_dets, iou_thresh=0.20)
        for ti, di in matched_1:
            self.tracks[ti].update(high_dets[di])

        # Stage 2: rescue occluded tracks using low-confidence detections
        rem_tracks = [self.tracks[i] for i in u_tr_1]
        matched_2, u_tr_2, _ = self._match(rem_tracks, low_dets, iou_thresh=0.25)
        for r_i, d_i in matched_2:
            rem_tracks[r_i].update(low_dets[d_i])

        # Create new tracks from unmatched high-confidence detections
        for di in u_det_1:
            d = high_dets[di]
            cx, cy = (d.bbox[0] + d.bbox[2]) / 2.0, (d.bbox[1] + d.bbox[3]) / 2.0
            tr = TrackState(track_id=self.next_id, bbox=list(d.bbox), cx=cx, cy=cy, conf=d.conf, cls_name=d.cls_name)
            tr.trail.append((round(cx, 1), round(float(d.bbox[3]), 1)))
            self.tracks.append(tr)
            self.next_id += 1

        # Remove stale tracks
        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]

        active = [t for t in self.tracks if t.time_since_update == 0]
        self._fit_or_assign_teams(frame_bgr, active)

        ball_bbox, ball_conf, ball_detected = self.ball_tracker.update(ball_dets)
        ball_out = None
        if ball_bbox is not None:
            ball_out = {"bbox": ball_bbox, "conf": round(ball_conf, 3), "is_detected": ball_detected}

        return active, ball_out
