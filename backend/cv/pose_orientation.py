"""Lightweight hybrid body-pose lean estimator (yolov8n-pose on ball-carrier crop + velocity fusion)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from config import POSE_WEIGHTS_PATH

# COCO 17-keypoint indices
L_SHOULDER, R_SHOULDER = 5, 6
L_HIP, R_HIP = 11, 12
L_ANKLE, R_ANKLE = 15, 16


def fuse_pose_and_velocity(
    pose_vec_img: tuple[float, float] | None,
    pose_conf: float,
    vel_pitch_xy: tuple[float, float],
    img_origin_px: tuple[float, float],
    to_pitch_fn: Any,
    to_pixel_fn: Any,
    carrier_pitch_xy: tuple[float, float],
    attacking_team: str = "home",
) -> dict[str, Any]:
    """
    Pure geometry combiner (unit-testable without GPU):
    fuses shoulder-hip-ankle lean vector (mapped to pitch space) with kinematic velocity.
    """
    vx, vy = vel_pitch_xy
    speed = math.hypot(vx, vy)
    vel_dir: tuple[float, float] | None = (vx / speed, vy / speed) if speed >= 0.6 else None

    pose_pitch_dir: tuple[float, float] | None = None
    if pose_vec_img is not None and pose_conf >= 0.30:
        px, py = img_origin_px
        dx_i, dy_i = pose_vec_img
        p0 = to_pitch_fn(px, py)
        p1 = to_pitch_fn(px + dx_i * 22.0, py + dy_i * 22.0)
        pdx, pdy = p1[0] - p0[0], p1[1] - p0[1]
        plen = math.hypot(pdx, pdy)
        if plen > 0.05:
            pose_pitch_dir = (pdx / plen, pdy / plen)

    # Combine available directional cues
    if pose_pitch_dir is not None and vel_dir is not None:
        w_pose = 0.60 if speed < 2.2 else 0.40
        w_vel = 1.0 - w_pose
        fx = w_pose * pose_pitch_dir[0] + w_vel * vel_dir[0]
        fy = w_pose * pose_pitch_dir[1] + w_vel * vel_dir[1]
        source = "pose+velocity"
    elif pose_pitch_dir is not None:
        fx, fy = pose_pitch_dir
        source = "pose"
    elif vel_dir is not None:
        fx, fy = vel_dir
        source = "velocity_fallback"
    else:
        fx, fy = (1.0, 0.0) if attacking_team == "home" else (-1.0, 0.0)
        source = "default_goalward"

    flen = math.hypot(fx, fy)
    dx, dy = (fx / flen, fy / flen) if flen > 1e-6 else (1.0, 0.0)
    angle_rad = math.atan2(dy, dx)

    # Normalize relative to attacking direction (left -> right) for human label
    eff_dx = dx if attacking_team == "home" else -dx
    eff_dy = dy if attacking_team == "home" else -dy
    if eff_dx >= 0.55 and abs(eff_dy) <= 0.65:
        lean_label = "Condong mengarah ke gawang"
    elif eff_dx <= -0.45:
        lean_label = "Menahan bola membelakangi gawang"
    elif eff_dy > 0.45:
        lean_label = "Membuka badan ke sisi kiri"
    else:
        lean_label = "Membuka badan ke sisi kanan"

    # Compute screen pixel arrow endpoint (4.5 m forward along body lean)
    tip_mx = max(0.0, min(105.0, carrier_pitch_xy[0] + dx * 4.5))
    tip_my = max(0.0, min(68.0, carrier_pitch_xy[1] + dy * 4.5))
    arrow_from = to_pixel_fn(carrier_pitch_xy[0], carrier_pitch_xy[1])
    arrow_to = to_pixel_fn(tip_mx, tip_my)

    return {
        "dir_xy": [round(dx, 3), round(dy, 3)],
        "facing_angle_rad": round(angle_rad, 3),
        "pitch_arrow_from": [round(carrier_pitch_xy[0], 1), round(carrier_pitch_xy[1], 1)],
        "pitch_arrow_to": [round(tip_mx, 1), round(tip_my, 1)],
        "img_arrow_from": [round(arrow_from[0], 1), round(arrow_from[1], 1)],
        "img_arrow_to": [round(arrow_to[0], 1), round(arrow_to[1], 1)],
        "lean_label": lean_label,
        "pose_conf": round(pose_conf, 2),
        "source": source,
    }


def extract_torso_lean_from_keypoints(kpts_xy: np.ndarray, kpts_conf: np.ndarray) -> tuple[tuple[float, float] | None, float]:
    """
    Estimate 2D image lean/facing vector from COCO 17 keypoints:
    combines upper-body lean (shoulder midpoint relative to hip/ankle base)
    and hip-shoulder facing shift.
    """
    if kpts_xy.shape[0] < 17 or kpts_conf.shape[0] < 17:
        return None, 0.0

    def valid(idx: int) -> bool:
        return float(kpts_conf[idx]) >= 0.25

    if not (valid(L_SHOULDER) and valid(R_SHOULDER) and valid(L_HIP) and valid(R_HIP)):
        return None, 0.0

    sh_mid = (kpts_xy[L_SHOULDER] + kpts_xy[R_SHOULDER]) / 2.0
    hip_mid = (kpts_xy[L_HIP] + kpts_xy[R_HIP]) / 2.0

    base_pts = [hip_mid]
    if valid(L_ANKLE):
        base_pts.append(kpts_xy[L_ANKLE])
    if valid(R_ANKLE):
        base_pts.append(kpts_xy[R_ANKLE])
    base_mid = np.mean(base_pts, axis=0)

    # Horizontal lean (shoulder ahead of hips/feet) + gentle vertical tilt indicator
    lean_dx = float(sh_mid[0] - base_mid[0])
    # Side-perspective perpendicular from shoulder line indicates chest opening
    sh_vec = kpts_xy[R_SHOULDER] - kpts_xy[L_SHOULDER]
    chest_dx = float(-sh_vec[1]) * 0.25
    chest_dy = float(sh_vec[0]) * 0.15

    vx = lean_dx * 0.8 + chest_dx
    vy = float((sh_mid[1] - hip_mid[1]) * 0.12 + chest_dy)
    norm = math.hypot(vx, vy)
    conf = float(np.mean([kpts_conf[L_SHOULDER], kpts_conf[R_SHOULDER], kpts_conf[L_HIP], kpts_conf[R_HIP]]))
    if norm < 1.5:
        return None, conf * 0.5
    return (vx / norm, vy / norm), conf


class PoseOrientationEstimator:
    """Runs yolov8n-pose.pt ONLY on the ball carrier crop (~3ms on RTX 5070 FP16)."""

    def __init__(self, weights_path: Path = POSE_WEIGHTS_PATH) -> None:
        self.weights_path = Path(weights_path)
        self.model: Any = None
        self.loaded = False
        self.load_error: str | None = None

    def ensure_loaded(self) -> bool:
        if self.loaded:
            return True
        if self.load_error is not None or not self.weights_path.exists():
            return False
        try:
            import torch
            from ultralytics import YOLO

            self.model = YOLO(str(self.weights_path))
            self._device = 0 if torch.cuda.is_available() else "cpu"
            self._half = torch.cuda.is_available()
            self.loaded = True
            return True
        except Exception as exc:
            self.load_error = str(exc)
            return False

    def estimate_carrier_pose(self, frame_bgr: np.ndarray, bbox: list[float]) -> tuple[tuple[float, float] | None, float]:
        if not bbox or len(bbox) < 4 or not self.ensure_loaded():
            return None, 0.0
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = bbox
        bw, bh = x2 - x1, y2 - y1
        pad_x, pad_y = bw * 0.35, bh * 0.25
        cx1 = max(0, int(x1 - pad_x))
        cy1 = max(0, int(y1 - pad_y))
        cx2 = min(w, int(x2 + pad_x))
        cy2 = min(h, int(y2 + pad_y))
        crop = frame_bgr[cy1:cy2, cx1:cx2]
        if crop.size == 0 or crop.shape[0] < 16 or crop.shape[1] < 12:
            return None, 0.0

        try:
            results = self.model.predict(
                crop,
                imgsz=256,
                device=self._device,
                half=self._half,
                verbose=False,
                conf=0.25,
                max_det=2,
            )
            if not results or results[0].keypoints is None or len(results[0].keypoints) == 0:
                return None, 0.0
            kpts = results[0].keypoints
            xy = kpts.xy[0].cpu().numpy()
            cf = kpts.conf[0].cpu().numpy() if kpts.conf is not None else np.ones(xy.shape[0])
            return extract_torso_lean_from_keypoints(xy, cf)
        except Exception:
            return None, 0.0
