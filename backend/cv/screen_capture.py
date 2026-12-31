"""Native Windows screen capture fallback (mss), DRM black-frame detection, and optional scoreboard OCR."""

from __future__ import annotations

import re
import time
from typing import Any

import cv2
import mss
import numpy as np

from config import DRM_BLACK_FRAME_STREAK, DRM_BLACK_LUMA_THRESHOLD


class DrmBlackFrameDetector:
    """Detects protected OTT browser black frames so UI can prompt 1-click fallback to native mss."""

    def __init__(
        self,
        luma_thresh: float = DRM_BLACK_LUMA_THRESHOLD,
        streak_limit: int = DRM_BLACK_FRAME_STREAK,
    ) -> None:
        self.luma_thresh = luma_thresh
        self.streak_limit = streak_limit
        self.streak = 0

    def reset(self) -> None:
        self.streak = 0

    def check(self, frame_bgr: np.ndarray) -> tuple[bool, float]:
        # Sample thumbnail for sub-millisecond luma check
        tiny = cv2.resize(frame_bgr, (96, 54), interpolation=cv2.INTER_AREA)
        mean_luma = float(np.mean(tiny))
        if mean_luma < self.luma_thresh:
            self.streak += 1
        else:
            self.streak = 0
        return self.streak >= self.streak_limit, round(mean_luma, 2)


class NativeMssCapture:
    """Ultra-low-latency native Python screen/region grabber using mss."""

    def __init__(self) -> None:
        self._sct: mss.mss | None = None
        self.region: dict[str, int] | None = None

    @staticmethod
    def list_monitors() -> list[dict[str, Any]]:
        with mss.mss() as sct:
            return [
                {"index": i, "left": m["left"], "top": m["top"], "width": m["width"], "height": m["height"]}
                for i, m in enumerate(sct.monitors)
            ]

    def set_region(self, region: dict[str, int] | None) -> None:
        if region is None:
            self.region = None
            return
        w = int(region.get("width", 0))
        h = int(region.get("height", 0))
        if w < 100 or h < 100:
            raise ValueError("Capture region must be at least 100x100 pixels.")
        self.region = {
            "left": int(region.get("left", 0)),
            "top": int(region.get("top", 0)),
            "width": w,
            "height": h,
        }

    def grab(self, monitor_index: int = 1) -> np.ndarray:
        if self._sct is None:
            self._sct = mss.mss()
        target = self.region
        if target is None:
            idx = max(0, min(len(self._sct.monitors) - 1, monitor_index))
            target = self._sct.monitors[idx]
        raw = self._sct.grab(target)
        # BGRA -> BGR
        return np.asarray(raw)[:, :, :3].copy()

    def close(self) -> None:
        if self._sct is not None:
            self._sct.close()
            self._sct = None


class ScoreboardOcrReader:
    """
    Optional lightweight OCR (rapidocr v3 ONNX) running every >=3s on a user-selected scoreboard ROI
    to keep match minute and score synchronized without live API polling.
    """

    def __init__(self, interval_s: float = 3.0) -> None:
        self.interval_s = interval_s
        self.roi_norm: list[float] | None = None  # [x1, y1, x2, y2] in [0..1]
        self.enabled: bool = False
        self._engine: Any = None
        self._load_error: str | None = None
        self._last_run_t: float = 0.0
        self.last_result: dict[str, Any] = {}

    def set_roi(self, roi_norm: list[float] | None) -> None:
        if roi_norm is None:
            self.roi_norm = None
            self.enabled = False
            return
        if len(roi_norm) != 4:
            raise ValueError("ROI must be [x1, y1, x2, y2] normalized in [0..1].")
        x1, y1, x2, y2 = [max(0.0, min(1.0, float(v))) for v in roi_norm]
        if x2 - x1 < 0.02 or y2 - y1 < 0.01:
            raise ValueError("ROI box is too small.")
        self.roi_norm = [x1, y1, x2, y2]
        self.enabled = True

    def _ensure_engine(self) -> bool:
        if self._engine is not None:
            return True
        if self._load_error is not None:
            return False
        try:
            from rapidocr import RapidOCR

            self._engine = RapidOCR()
            return True
        except Exception as exc:
            self._load_error = str(exc)
            return False

    def maybe_read(self, frame_bgr: np.ndarray, now_t: float | None = None) -> dict[str, Any] | None:
        if not self.enabled or self.roi_norm is None:
            return None
        t = time.monotonic() if now_t is None else now_t
        if t - self._last_run_t < self.interval_s:
            return None
        self._last_run_t = t

        if not self._ensure_engine():
            return {"status": "ocr_unavailable", "detail": self._load_error}

        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = self.roi_norm
        crop = frame_bgr[int(y1 * h) : int(y2 * h), int(x1 * w) : int(x2 * w)]
        if crop.size == 0:
            return None

        # Upscale small broadcast scorebug for sharper digit recognition
        ch, cw = crop.shape[:2]
        if ch < 80:
            scale = 80.0 / max(1, ch)
            crop = cv2.resize(crop, (int(cw * scale), int(ch * scale)), interpolation=cv2.INTER_CUBIC)

        try:
            out = self._engine(crop)
            texts: list[str] = []
            # Support rapidocr v3 RapidOCROutput (.txts) and legacy tuple format
            if hasattr(out, "txts") and out.txts:
                texts = [str(x) for x in out.txts]
            elif isinstance(out, tuple) and out[0]:
                texts = [str(item[1]) for item in out[0] if len(item) >= 2]
            joined = " ".join(texts).strip()
            parsed = parse_scorebug_text(joined)
            self.last_result = {"raw": joined, **parsed, "status": "ok"}
            return self.last_result
        except Exception as exc:
            return {"status": "ocr_error", "detail": str(exc)[:120]}


def parse_scorebug_text(text: str) -> dict[str, Any]:
    """Extract plausible match minute (MM:SS or MM+A) and score pair (H-A) from raw OCR text."""
    result: dict[str, Any] = {"minute": None, "home_goals": None, "away_goals": None}
    if not text:
        return result

    # Match clock e.g. 67:14, 12.05, 45:00, 90+3
    m_clock = re.search(r"\b(\d{1,3})\s*[:.]\s*([0-5]\d)\b", text)
    if m_clock:
        mm, ss = int(m_clock.group(1)), int(m_clock.group(2))
        if 0 <= mm <= 125:
            result["minute"] = round(mm + ss / 60.0, 2)
    else:
        m_stop = re.search(r"\b(\d{1,2})\s*\+\s*(\d{1,2})\b", text)
        if m_stop:
            mm, add = int(m_stop.group(1)), int(m_stop.group(2))
            if mm in {45, 90, 105, 120} and add <= 18:
                result["minute"] = float(mm + add)

    # Remove clock/stoppage substrings before searching score digits so 12:34 or 90+3 aren't mistaken for score
    cleaned = re.sub(r"\b\d{1,3}\s*[:.]\s*[0-5]\d\b", " ", text)
    cleaned = re.sub(r"\b(?:45|90|105|120)\s*\+\s*\d{1,2}\b", " ", cleaned)
    m_score = re.search(r"\b([0-9])\s*[-–:]\s*([0-9])\b", cleaned)
    if m_score:
        result["home_goals"] = int(m_score.group(1))
        result["away_goals"] = int(m_score.group(2))
    else:
        # Fallback: two isolated single-digit numbers between team abbreviations e.g. "ARS 2 1 LIV"
        singles = re.findall(r"(?<![A-Za-z0-9])([0-9])(?![A-Za-z0-9])", cleaned)
        if len(singles) == 2:
            result["home_goals"] = int(singles[0])
            result["away_goals"] = int(singles[1])

    return result
