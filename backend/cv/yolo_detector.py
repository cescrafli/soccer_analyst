"""Local YOLOv5 detector wrapper using C:\\Users\\cescr\\Downloads\\yolov5-master with RTX 5070 FP16."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from config import (
    YOLO_CONF_BALL,
    YOLO_CONF_PLAYER,
    YOLO_IMGSZ,
    YOLO_IOU,
    YOLO_WEIGHTS_PATH,
    YOLOV5_REPO_DIR,
)


@dataclass
class RawDetection:
    bbox: list[float]  # [x1, y1, x2, y2] in original frame pixels
    conf: float
    cls_name: str      # normalized: player, goalkeeper, referee, ball


def compute_pitch_mask(frame_bgr: np.ndarray) -> tuple[np.ndarray, float]:
    """Segment green grass pitch via HSV and return (convex_hull_mask, grass_ratio)."""
    h, w = frame_bgr.shape[:2]
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    # Broad grass green range handling sunlit, shaded, and artificial turf hues
    lower = np.array([28, 35, 35], dtype=np.uint8)
    upper = np.array([92, 255, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower, upper)
    grass_ratio = float(np.count_nonzero(mask)) / max(1, h * w)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull_mask = np.zeros((h, w), dtype=np.uint8)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) > 0.08 * h * w:
            hull = cv2.convexHull(largest)
            cv2.fillConvexPoly(hull_mask, hull, 255)
            # Small inward margin trims banner ads right on the edge
            return hull_mask, grass_ratio
    return mask, grass_ratio


class LocalYoloV5Detector:
    """Runs Ultralytics YOLOv5 v7.0 directly from YOLOV5_REPO_DIR with custom .pt swap support."""

    def __init__(
        self,
        repo_dir: Path = YOLOV5_REPO_DIR,
        weights_path: Path = YOLO_WEIGHTS_PATH,
        imgsz: int = YOLO_IMGSZ,
        conf_player: float = YOLO_CONF_PLAYER,
        conf_ball: float = YOLO_CONF_BALL,
        iou_thres: float = YOLO_IOU,
    ) -> None:
        self.repo_dir = Path(repo_dir)
        self.weights_path = Path(weights_path)
        self.imgsz = imgsz
        self.conf_player = conf_player
        self.conf_ball = conf_ball
        self.iou_thres = iou_thres

        self.model: Any = None
        self.device: Any = None
        self.fp16: bool = False
        self.names: dict[int, str] = {}
        self.player_cls_ids: set[int] = set()
        self.ball_cls_ids: set[int] = set()
        self.gk_cls_ids: set[int] = set()
        self.ref_cls_ids: set[int] = set()
        self.loaded = False
        self.device_label = "unloaded"

        self._letterbox = None
        self._nms = None
        self._scale_boxes = None

    def load(self, weights_path: Path | None = None) -> dict[str, Any]:
        if weights_path is not None:
            self.weights_path = Path(weights_path)
        if not self.repo_dir.exists():
            raise FileNotFoundError(f"YOLOv5 repo not found: {self.repo_dir}")
        if not self.weights_path.exists():
            raise FileNotFoundError(f"YOLOv5 weights not found: {self.weights_path}")

        repo_str = str(self.repo_dir)
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)

        import torch
        from models.common import DetectMultiBackend
        from utils.augmentations import letterbox
        from utils.general import non_max_suppression, scale_boxes
        from utils.torch_utils import select_device

        self._torch = torch
        self._letterbox = letterbox
        self._nms = non_max_suppression
        self._scale_boxes = scale_boxes

        self.device = select_device("0" if torch.cuda.is_available() else "cpu")
        self.fp16 = self.device.type != "cpu"
        self.model = DetectMultiBackend(str(self.weights_path), device=self.device, fp16=self.fp16)
        stride = int(self.model.stride)
        self.stride = stride
        self.imgsz_checked = max(stride, (self.imgsz // stride) * stride)
        self.model.warmup(imgsz=(1, 3, self.imgsz_checked, self.imgsz_checked))

        raw_names = self.model.names
        if isinstance(raw_names, list):
            self.names = {i: str(n) for i, n in enumerate(raw_names)}
        else:
            self.names = {int(k): str(v) for k, v in raw_names.items()}

        self._map_classes()
        self.loaded = True
        if torch.cuda.is_available():
            self.device_label = f"{torch.cuda.get_device_name(0)} (FP16)"
        else:
            self.device_label = "CPU (FP32)"
        return self.info()

    def _map_classes(self) -> None:
        self.player_cls_ids.clear()
        self.ball_cls_ids.clear()
        self.gk_cls_ids.clear()
        self.ref_cls_ids.clear()
        for cid, cname in self.names.items():
            low = cname.strip().lower()
            if low in {"person", "player"}:
                self.player_cls_ids.add(cid)
            elif low in {"sports ball", "ball", "football", "soccer ball", "soccer_ball"}:
                self.ball_cls_ids.add(cid)
            elif low in {"goalkeeper", "gk", "keeper"}:
                self.gk_cls_ids.add(cid)
            elif low in {"referee", "ref", "official"}:
                self.ref_cls_ids.add(cid)
        # Fallback to COCO IDs if custom mapping missed anything
        if not self.player_cls_ids and 0 in self.names:
            self.player_cls_ids.add(0)
        if not self.ball_cls_ids and 32 in self.names and "ball" in self.names[32].lower():
            self.ball_cls_ids.add(32)

    def info(self) -> dict[str, Any]:
        return {
            "loaded": self.loaded,
            "weights": str(self.weights_path),
            "device": self.device_label,
            "imgsz": self.imgsz,
            "fp16": self.fp16,
            "is_custom_football": bool(self.gk_cls_ids or self.ref_cls_ids),
            "classes_mapped": {
                "player": sorted(self.player_cls_ids),
                "ball": sorted(self.ball_cls_ids),
                "goalkeeper": sorted(self.gk_cls_ids),
                "referee": sorted(self.ref_cls_ids),
            },
        }

    def detect(
        self,
        frame_bgr: np.ndarray,
        pitch_mask: np.ndarray | None = None,
    ) -> list[RawDetection]:
        if not self.loaded:
            self.load()

        torch = self._torch
        im = self._letterbox(frame_bgr, self.imgsz_checked, stride=self.stride, auto=True)[0]
        im = im.transpose((2, 0, 1))[::-1]  # HWC BGR -> CHW RGB
        im = np.ascontiguousarray(im)
        tensor = torch.from_numpy(im).to(self.device)
        tensor = tensor.half() if self.fp16 else tensor.float()
        tensor /= 255.0
        if tensor.ndim == 3:
            tensor = tensor.unsqueeze(0)

        keep_classes = sorted(self.player_cls_ids | self.ball_cls_ids | self.gk_cls_ids | self.ref_cls_ids)
        min_conf = min(self.conf_player, self.conf_ball)
        with torch.inference_mode():
            pred = self.model(tensor)
            pred = self._nms(pred, conf_thres=min_conf, iou_thres=self.iou_thres, classes=keep_classes, max_det=100)

        detections: list[RawDetection] = []
        det = pred[0]
        if det is None or len(det) == 0:
            return detections

        # Clone out of InferenceMode before YOLOv5's in-place scale_boxes subtraction
        det = det.clone()
        det[:, :4] = self._scale_boxes(tensor.shape[2:], det[:, :4], frame_bgr.shape).round()
        h, w = frame_bgr.shape[:2]

        for *xyxy, conf_t, cls_t in det.cpu().numpy():
            cid = int(cls_t)
            conf = float(conf_t)
            x1, y1, x2, y2 = float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])
            bw, bh = x2 - x1, y2 - y1
            if bw < 3 or bh < 3:
                continue

            if cid in self.ball_cls_ids:
                if conf < self.conf_ball or bw > 0.08 * w or bh > 0.08 * h:
                    continue
                cls_name = "ball"
            elif cid in self.gk_cls_ids:
                if conf < self.conf_player:
                    continue
                cls_name = "goalkeeper"
            elif cid in self.ref_cls_ids:
                if conf < self.conf_player:
                    continue
                cls_name = "referee"
            else:
                if conf < self.conf_player or bh > 0.45 * h or bw > 0.25 * w:
                    continue
                cls_name = "player"

            # Filter sideline spectators / benches outside the green pitch convex hull
            if pitch_mask is not None and cls_name != "ball":
                fx = int(max(0, min(w - 1, (x1 + x2) / 2.0)))
                fy = int(max(0, min(h - 1, y2)))
                if pitch_mask[fy, fx] == 0:
                    continue

            detections.append(RawDetection(bbox=[x1, y1, x2, y2], conf=conf, cls_name=cls_name))

        return detections
