"""Scene-cut detector + hybrid 4-point Homography & Lucas-Kanade Optical Flow camera panning tracker."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from config import (
    MIN_GRASS_RATIO_TACTICAL,
    PITCH_LENGTH_M,
    PITCH_WIDTH_M,
    SCENE_CUT_HIST_CORR,
)

# Preset pitch reference landmarks in canonical SPADL meters [0..105, 0..68]
PITCH_LANDMARKS: dict[str, tuple[float, float]] = {
    "pitch_bl": (0.0, 0.0),
    "pitch_tl": (0.0, 68.0),
    "pitch_br": (105.0, 0.0),
    "pitch_tr": (105.0, 68.0),
    "halfway_bottom": (52.5, 0.0),
    "halfway_top": (52.5, 68.0),
    "center_spot": (52.5, 34.0),
    "center_circle_bottom": (52.5, 24.85),
    "center_circle_top": (52.5, 43.15),
    "left_pen_bl": (0.0, 13.84),
    "left_pen_tl": (0.0, 54.16),
    "left_pen_br": (16.5, 13.84),
    "left_pen_tr": (16.5, 54.16),
    "left_6yd_br": (5.5, 24.84),
    "left_6yd_tr": (5.5, 43.16),
    "left_pen_spot": (11.0, 34.0),
    "right_pen_bl": (88.5, 13.84),
    "right_pen_tl": (88.5, 54.16),
    "right_pen_br": (105.0, 13.84),
    "right_pen_tr": (105.0, 54.16),
    "right_6yd_bl": (99.5, 24.84),
    "right_6yd_tl": (99.5, 43.16),
    "right_pen_spot": (94.0, 34.0),
}


class HybridHomographyTracker:
    """
    Combines 1-time 4-point user calibration with background Optical Flow + RANSAC panning updates.
    Freezes automatically on scene cuts, replays, close-ups, and full-screen broadcast graphics.
    """

    def __init__(self) -> None:
        self.H: np.ndarray | None = None      # Maps image (px, py) -> pitch (x_m, y_m)
        self.H_inv: np.ndarray | None = None  # Maps pitch (x_m, y_m) -> image (px, py)
        self.calibrated = False
        self.last_good_H: np.ndarray | None = None

        self._prev_gray: np.ndarray | None = None
        self._prev_hist: np.ndarray | None = None
        self._prev_pts: np.ndarray | None = None
        self._tracked_features: int = 0

        self.tactical_view: bool = False
        self.scene_cut: bool = False
        self.grass_ratio: float = 0.0
        self.paused_reason: str = "awaiting_frame"
        self.drift_reanchor_needed: bool = False
        self._non_tactical_streak: int = 0

    def set_calibration(self, image_points: list[list[float]], pitch_points: list[list[float]]) -> dict[str, Any]:
        if len(image_points) < 4 or len(pitch_points) != len(image_points):
            raise ValueError("Provide at least 4 matching (image, pitch) point pairs.")
        src = np.asarray(image_points, dtype=np.float64)
        dst = np.asarray(pitch_points, dtype=np.float64)
        H, _ = cv2.findHomography(src, dst, method=cv2.RANSAC, ransacReprojThreshold=2.0)
        if H is None or not np.isfinite(H).all() or abs(np.linalg.det(H)) < 1e-12:
            raise ValueError("Degenerate calibration points (make sure points are not collinear).")

        self.H = H
        self.last_good_H = H.copy()
        self.H_inv = np.linalg.inv(H)
        self.calibrated = True
        self.drift_reanchor_needed = False
        self._prev_pts = None  # Re-seed optical flow corners on next frame
        return {"calibrated": True, "points": len(image_points), "matrix": H.round(6).tolist()}

    def clear_calibration(self) -> None:
        self.H = None
        self.H_inv = None
        self.last_good_H = None
        self.calibrated = False
        self._prev_pts = None

    def _compute_hist(self, frame_bgr: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        return hist

    def _build_bg_mask(self, shape_hw: tuple[int, int], player_bboxes: list[list[float]]) -> np.ndarray:
        h, w = shape_hw
        mask = np.full((h, w), 255, dtype=np.uint8)
        # Ignore top/bottom broadcast banners and scoreboard overlays slightly
        mask[: int(0.06 * h), :] = 0
        mask[int(0.94 * h) :, :] = 0
        for x1, y1, x2, y2 in player_bboxes:
            pad = 8
            cv2.rectangle(
                mask,
                (max(0, int(x1) - pad), max(0, int(y1) - pad)),
                (min(w - 1, int(x2) + pad), min(h - 1, int(y2) + pad)),
                0,
                -1,
            )
        return mask

    def update(
        self,
        frame_bgr: np.ndarray,
        grass_ratio: float,
        player_bboxes: list[list[float]],
    ) -> dict[str, Any]:
        """Update scene-cut status and pan/zoom homography via sparse LK optical flow."""
        self.grass_ratio = grass_ratio
        hist = self._compute_hist(frame_bgr)
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

        self.scene_cut = False
        if self._prev_hist is not None:
            corr = float(cv2.compareHist(self._prev_hist, hist, cv2.HISTCMP_CORREL))
            if corr < SCENE_CUT_HIST_CORR:
                self.scene_cut = True
        self._prev_hist = hist

        if grass_ratio < MIN_GRASS_RATIO_TACTICAL:
            self.tactical_view = False
            self.paused_reason = f"non_tactical_grass_{grass_ratio:.2f}"
            self._non_tactical_streak += 1
            self._prev_pts = None
            self._prev_gray = gray
            return self.status()

        if self.scene_cut:
            self._non_tactical_streak += 1
            self._prev_pts = None
            self._prev_gray = gray
            # After hard cut, flag potential camera reset while keeping tactical flag true once settled
            self.paused_reason = "scene_cut_freeze"
            self.tactical_view = False
            self.drift_reanchor_needed = True
            return self.status()

        self.tactical_view = True
        self.paused_reason = ""
        self._non_tactical_streak = 0

        if self.calibrated and self.H is not None and self._prev_gray is not None:
            if self._prev_pts is not None and len(self._prev_pts) >= 20:
                next_pts, st, _ = cv2.calcOpticalFlowPyrLK(
                    self._prev_gray,
                    gray,
                    self._prev_pts,
                    None,
                    winSize=(21, 21),
                    maxLevel=3,
                    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
                )
                if next_pts is not None and st is not None:
                    good_prev = self._prev_pts[st.ravel() == 1].reshape(-1, 2)
                    good_next = next_pts[st.ravel() == 1].reshape(-1, 2)
                    self._tracked_features = len(good_next)
                    if len(good_next) >= 12:
                        # delta_H maps prev_frame -> curr_frame
                        delta_H, inliers = cv2.findHomography(
                            good_prev, good_next, method=cv2.RANSAC, ransacReprojThreshold=3.0
                        )
                        if (
                            delta_H is not None
                            and inliers is not None
                            and int(inliers.sum()) >= 10
                            and abs(np.linalg.det(delta_H)) > 1e-4
                        ):
                            # Reject extreme warp spikes (>20% sudden scale jump in one 10Hz frame)
                            scale = float(np.sqrt(abs(np.linalg.det(delta_H[:2, :2]))))
                            if 0.85 <= scale <= 1.18:
                                candidate = self.H @ np.linalg.inv(delta_H)
                                if abs(candidate[2, 2]) > 1e-9:
                                    candidate /= candidate[2, 2]
                                    if np.isfinite(candidate).all():
                                        self.H = candidate
                                        self.H_inv = np.linalg.inv(candidate)
                                        self.last_good_H = candidate.copy()
                    else:
                        self.drift_reanchor_needed = True

            # Refresh Shi-Tomasi corners on pitch/background lines outside player bboxes
            if self._prev_pts is None or self._tracked_features < 60:
                bg_mask = self._build_bg_mask(gray.shape, player_bboxes)
                pts = cv2.goodFeaturesToTrack(gray, maxCorners=180, qualityLevel=0.02, minDistance=14, mask=bg_mask)
                self._prev_pts = pts
                self._tracked_features = len(pts) if pts is not None else 0

        self._prev_gray = gray
        return self.status()

    def pixel_to_pitch(self, px: float, py: float, frame_w: int = 1280, frame_h: int = 720) -> tuple[float, float]:
        """Project image pixel to canonical SPADL pitch meters [0..105, 0..68]."""
        if self.H is not None:
            vec = self.H @ np.array([px, py, 1.0], dtype=np.float64)
            if abs(vec[2]) > 1e-8:
                mx = float(vec[0] / vec[2])
                my = float(vec[1] / vec[2])
                return max(0.0, min(PITCH_LENGTH_M, mx)), max(0.0, min(PITCH_WIDTH_M, my))

        # Uncalibrated proportional fallback so minimap & UI stay responsive before 4-point click
        mx = (px / max(1.0, float(frame_w))) * PITCH_LENGTH_M
        my = ((float(frame_h) - py) / max(1.0, float(frame_h))) * PITCH_WIDTH_M
        return max(0.0, min(PITCH_LENGTH_M, mx)), max(0.0, min(PITCH_WIDTH_M, my))

    def pitch_to_pixel(self, mx: float, my: float, frame_w: int = 1280, frame_h: int = 720) -> tuple[float, float]:
        """Inverse project canonical pitch meters [0..105, 0..68] back to video frame pixels."""
        if self.H_inv is not None:
            vec = self.H_inv @ np.array([mx, my, 1.0], dtype=np.float64)
            if abs(vec[2]) > 1e-8:
                px = float(vec[0] / vec[2])
                py = float(vec[1] / vec[2])
                return max(0.0, min(float(frame_w), px)), max(0.0, min(float(frame_h), py))
        px = (mx / PITCH_LENGTH_M) * float(frame_w)
        py = (1.0 - my / PITCH_WIDTH_M) * float(frame_h)
        return max(0.0, min(float(frame_w), px)), max(0.0, min(float(frame_h), py))

    def status(self) -> dict[str, Any]:
        return {
            "calibrated": self.calibrated,
            "tactical_view": self.tactical_view,
            "scene_cut": self.scene_cut,
            "grass_ratio": round(self.grass_ratio, 3),
            "tracked_features": self._tracked_features,
            "paused_reason": self.paused_reason,
            "drift_reanchor_needed": self.drift_reanchor_needed,
        }
