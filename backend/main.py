"""FastAPI backend: 100% Live ESPN API (zero match cache + 8s live sync), YOLOv5 + Pose Lean, Gap %, and WebSocket."""

from __future__ import annotations

import asyncio
import base64
import json
import math
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.cv.homography import PITCH_LANDMARKS, HybridHomographyTracker
from backend.cv.kinematics import KinematicsEngine
from backend.cv.pose_orientation import PoseOrientationEstimator, fuse_pose_and_velocity
from backend.cv.screen_capture import DrmBlackFrameDetector, NativeMssCapture, ScoreboardOcrReader
from backend.cv.tracker_teams import ByteTrackTeamManager
from backend.cv.yolo_detector import LocalYoloV5Detector, compute_pitch_mask
from backend.data.adapters import LiveMatchDataService
from backend.data.db import Database
from backend.models.actions import ActionInferenceEngine
from backend.models.bayesian_inplay import BayesianInPlayUpdater
from backend.models.prematch import build_prematch_snapshot
from backend.models.spatiotemporal import LiveTacticalAccumulator, compute_pitch_control_surface
from config import (
    ACTIONS_BUNDLE_PATH,
    FRONTEND_DIR,
    LEAGUE_CATALOG,
    LIVE_API_POLL_INTERVAL_S,
    MODELS_STORE_DIR,
    OPENFOOT_API_KEY,
    TARGET_FPS,
    YOLO_WEIGHTS_PATH,
)

@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Warm up YOLOv5 + CUDA NMS + pose model on the single CV executor thread without blocking port bind
    loop = asyncio.get_running_loop()
    loop.run_in_executor(state.executor, state.warmup_models)
    yield


app = FastAPI(title="Football Tactical Companion — 100% Live API", version="2.0.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


class LivePipelineState:
    """Singleton state for live CV pipeline, 100% live API matchup, and 8s live event sync."""

    def __init__(self) -> None:
        self.db = Database()  # Only stores local camera calibration profiles
        self.live_data = LiveMatchDataService()
        self.detector = LocalYoloV5Detector()
        self.pose = PoseOrientationEstimator()
        self.tracker = ByteTrackTeamManager()
        self.homography = HybridHomographyTracker()
        self.kinematics = KinematicsEngine()
        self.tactical = LiveTacticalAccumulator()
        self.actions = ActionInferenceEngine()
        self.bayesian = BayesianInPlayUpdater()
        self.drm_detector = DrmBlackFrameDetector()
        self.ocr_reader = ScoreboardOcrReader(interval_s=3.0)
        self.mss_capture = NativeMssCapture()

        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="yolo_cv")
        self.api_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="live_api")

        self.active_report: dict[str, Any] | None = None
        self.active_league_code: str = "PL"
        self.bound_event_id: str | None = None
        self.api_sync_enabled: bool = True
        self.last_api_live_tick: dict[str, Any] | None = None
        self._api_delay_queue: deque[tuple[float, dict[str, Any]]] = deque(maxlen=60)

        self.home_team: str = "Kandang"
        self.away_team: str = "Tandang"

        self.clock_running: bool = False
        self.clock_base_minute: float = 0.0
        self.clock_started_mono: float = time.monotonic()

        self.display_delay_s: float = 0.0
        self._delay_queue: deque[tuple[float, dict[str, Any]]] = deque(maxlen=400)

        self.last_frame_ts: float = 0.0
        self.last_proc_ms: float = 0.0
        self.last_shot_alert: dict[str, Any] | None = None
        self.frames_processed: int = 0
        self.fps_ema: float = 0.0

    def current_minute(self) -> float:
        if not self.clock_running:
            return self.clock_base_minute
        return min(125.0, self.clock_base_minute + (time.monotonic() - self.clock_started_mono) / 60.0)

    def set_minute(self, minute: float) -> None:
        self.clock_base_minute = max(0.0, min(125.0, float(minute)))
        self.clock_started_mono = time.monotonic()

    def start_clock(self, minute: float | None = None) -> None:
        if minute is not None:
            self.clock_base_minute = max(0.0, min(125.0, float(minute)))
        self.clock_started_mono = time.monotonic()
        self.clock_running = True

    def pause_clock(self) -> None:
        if self.clock_running:
            self.clock_base_minute = self.current_minute()
            self.clock_running = False

    def warmup_models(self) -> None:
        """Preload detector & pose weights and compile CUDA NMS kernels before the first live frame."""
        try:
            self.detector.load()
            dummy = np.zeros((540, 960, 3), dtype=np.uint8)
            self.detector.detect(dummy)
            if self.detector._torch is not None and self.detector._torch.cuda.is_available():
                import torchvision

                t = self.detector._torch
                boxes = t.tensor([[10.0, 10.0, 60.0, 140.0], [14.0, 14.0, 62.0, 142.0]], device=self.detector.device)
                scores = t.tensor([0.9, 0.8], device=self.detector.device)
                torchvision.ops.nms(boxes, scores, 0.45)
        except Exception as exc:
            print(f"[warmup] YOLOv5 warmup skipped: {exc}")
        try:
            self.pose.ensure_loaded()
        except Exception as exc:
            print(f"[warmup] Pose warmup skipped: {exc}")

    def reset_live(self) -> None:
        self.pause_clock()
        self.clock_base_minute = 0.0
        self.tracker.reset_for_scene_cut()
        self.actions.reset_carrier()
        self.kinematics.reset()
        self.tactical.reset()
        self.drm_detector.reset()
        self._delay_queue.clear()
        self._api_delay_queue.clear()
        self.last_shot_alert = None
        if self.active_report:
            dc = self.active_report["dixon_coles"]
            self.bayesian.reset(dc["lambda_home"], dc["mu_away"], dc["rho"], self.active_report.get("round_type", "league"))
        else:
            self.bayesian.reset()

    def apply_live_api_tick(self, tick: dict[str, Any]) -> dict[str, Any]:
        """Apply a matured live API tick (after anti-spoiler delay) into the Bayesian engine."""
        self.last_api_live_tick = tick
        st = tick.get("status")
        if st in {"live", "halftime", "finished"}:
            self.set_minute(float(tick.get("minute") or 0.0))
            if st == "live":
                self.clock_running = True
                self.clock_started_mono = time.monotonic()
            else:
                self.clock_running = False
            self.bayesian.home_goals = int(tick.get("home_goals") or 0)
            self.bayesian.away_goals = int(tick.get("away_goals") or 0)
            self.bayesian.home_red = int(tick.get("home_red") or 0)
            self.bayesian.away_red = int(tick.get("away_red") or 0)

        ft_tot = self.tactical.final_third_s["home"] + self.tactical.final_third_s["away"]
        ft_pct = (100.0 * self.tactical.final_third_s["home"] / ft_tot) if ft_tot > 1.0 else 50.0
        inplay = self.bayesian.compute(
            minute=self.current_minute(),
            xt_home=self.tactical.xt_total["home"],
            xt_away=self.tactical.xt_total["away"],
            field_tilt_home_pct=ft_pct,
            box_entries_home=self.tactical.box_entries["home"],
            box_entries_away=self.tactical.box_entries["away"],
            include_history=True,
        )
        return {"type": "live_api_tick", "tick": tick, "inplay": inplay}

    def _attach_pixel_lines(self, action_out: dict[str, Any], fw: int, fh: int) -> None:
        """Project pitch-space action/gap/shot lines back to video pixel coordinates."""
        vl = action_out.get("visual_lines")
        if not vl:
            return
        to_px = lambda mx, my: [round(v, 1) for v in self.homography.pitch_to_pixel(mx, my, fw, fh)]
        for opt in vl.get("pass_top2") or []:
            opt["img_from"] = to_px(opt["from_xy"][0], opt["from_xy"][1])
            opt["img_to"] = to_px(opt["to_xy"][0], opt["to_xy"][1])
        gap = vl.get("gap")
        if gap:
            gap["img_def_a"] = to_px(gap["defender_a_xy"][0], gap["defender_a_xy"][1])
            gap["img_def_b"] = to_px(gap["defender_b_xy"][0], gap["defender_b_xy"][1])
            gap["img_from"] = to_px(gap["from_xy"][0], gap["from_xy"][1])
            gap["img_pocket"] = to_px(gap["pocket_xy"][0], gap["pocket_xy"][1])
        shoot = vl.get("shoot")
        if shoot:
            shoot["img_from"] = to_px(shoot["from_xy"][0], shoot["from_xy"][1])
            shoot["img_to"] = to_px(shoot["to_xy"][0], shoot["to_xy"][1])
            shoot["img_post_top"] = to_px(shoot["post_top_xy"][0], shoot["post_top_xy"][1])
            shoot["img_post_bot"] = to_px(shoot["post_bot_xy"][0], shoot["post_bot_xy"][1])

    def process_frame(self, frame_bgr: np.ndarray, include_preview_jpeg: bool = False) -> dict[str, Any]:
        t0 = time.perf_counter()
        h, w = frame_bgr.shape[:2]

        drm_black, mean_luma = self.drm_detector.check(frame_bgr)
        if drm_black:
            return {
                "type": "telemetry",
                "drm_black_detected": True,
                "mean_luma": mean_luma,
                "camera": {"tactical_view": False, "paused_reason": "drm_black_frame", "calibrated": self.homography.calibrated},
                "home_team": self.home_team,
                "away_team": self.away_team,
                "inplay": self.bayesian.compute(self.current_minute()),
            }

        pitch_mask, grass_ratio = compute_pitch_mask(frame_bgr)
        raw_dets = self.detector.detect(frame_bgr, pitch_mask=pitch_mask)
        person_bboxes = [d.bbox for d in raw_dets if d.cls_name != "ball"]

        cam_status = self.homography.update(frame_bgr, grass_ratio, person_bboxes)
        if cam_status["scene_cut"]:
            self.tracker.reset_for_scene_cut()
            self.actions.reset_carrier()

        active_tracks, ball_raw = self.tracker.update(frame_bgr, raw_dets)
        track_meta_by_id = {tr.track_id: tr for tr in active_tracks}

        entities: list[dict[str, Any]] = []
        for tr in active_tracks:
            fx = (tr.bbox[0] + tr.bbox[2]) / 2.0
            fy = tr.bbox[3]
            mx, my = self.homography.pixel_to_pitch(fx, fy, frame_w=w, frame_h=h)
            role = tr.stable_team
            if tr.cls_name == "goalkeeper":
                role = "gk_home" if mx < 52.5 else "gk_away"
            entities.append(
                {
                    "track_id": tr.track_id, "team": role, "x": mx, "y": my,
                    "is_detected": True, "conf": tr.conf, "bbox": [round(v, 1) for v in tr.bbox],
                }
            )
        if ball_raw is not None:
            bb = ball_raw["bbox"]
            bmx, bmy = self.homography.pixel_to_pitch((bb[0] + bb[2]) / 2.0, (bb[1] + bb[3]) / 2.0, frame_w=w, frame_h=h)
            entities.append(
                {
                    "track_id": -1, "team": "ball", "x": bmx, "y": bmy,
                    "is_detected": ball_raw["is_detected"], "conf": ball_raw["conf"], "bbox": [round(v, 1) for v in bb],
                }
            )

        now_mono = time.monotonic()
        dt = max(0.03, min(0.5, now_mono - self.last_frame_ts)) if self.last_frame_ts > 0 else 0.1
        self.last_frame_ts = now_mono

        track_points, kin_summary = self.kinematics.update(
            now_mono, entities, tactical_view=cam_status["tactical_view"], calibrated=cam_status["calibrated"]
        )
        players_pt = [p for p in track_points if p.team != "ball"]
        ball_pt = next((p for p in track_points if p.team == "ball"), None)

        # Estimate body-pose lean for live carrier, briefly locked carrier, or movement-focus player
        carrier_orientation = None
        outfield = [p for p in players_pt if p.team in {"home", "away", "gk_home", "gk_away"}]
        carrier_cand, _, _ = self.actions.select_carrier(outfield, ball_pt, commit=False)
        if carrier_cand is not None:
            poss_team = "home" if carrier_cand.team in {"home", "gk_home"} else "away"
            pose_vec, pose_conf = self.pose.estimate_carrier_pose(frame_bgr, carrier_cand.bbox)
            img_origin = (
                ((carrier_cand.bbox[0] + carrier_cand.bbox[2]) / 2.0, carrier_cand.bbox[3])
                if len(carrier_cand.bbox) == 4
                else self.homography.pitch_to_pixel(carrier_cand.x, carrier_cand.y, w, h)
            )
            carrier_orientation = fuse_pose_and_velocity(
                pose_vec_img=pose_vec,
                pose_conf=pose_conf,
                vel_pitch_xy=(carrier_cand.vx, carrier_cand.vy),
                img_origin_px=img_origin,
                to_pitch_fn=lambda px, py: self.homography.pixel_to_pitch(px, py, w, h),
                to_pixel_fn=lambda mx, my: self.homography.pitch_to_pixel(mx, my, w, h),
                carrier_pitch_xy=(carrier_cand.x, carrier_cand.y),
                attacking_team=poss_team,
            )

        pc_home, pc_home_pct, pc_away_pct = compute_pitch_control_surface(players_pt, ball_pt)
        action_out = self.actions.infer_frame(players_pt, ball_pt, pc_home, carrier_orientation=carrier_orientation)
        self._attach_pixel_lines(action_out, w, h)

        poss_team = action_out.get("possessing_team", "home") if action_out.get("active") else "home"
        cur_xt = float(action_out.get("current_xt", 0.0)) if action_out.get("active") else 0.0
        tact_summary = self.tactical.update(
            dt=dt, ball=ball_pt, possessing_team=poss_team, current_xt=cur_xt,
            is_level_score=(self.bayesian.home_goals == self.bayesian.away_goals),
            tactical_view=cam_status["tactical_view"],
        )

        st_info = action_out.get("shot_threat", {}) if action_out.get("active") else {}
        if st_info.get("shot_detected"):
            self.last_shot_alert = {"minute": round(self.current_minute(), 1), "team": poss_team, **st_info}

        ocr_out = self.ocr_reader.maybe_read(frame_bgr, now_mono)
        if ocr_out and ocr_out.get("status") == "ok":
            if ocr_out.get("minute") is not None and abs(ocr_out["minute"] - self.current_minute()) >= 0.4:
                self.set_minute(ocr_out["minute"])
            oh, oa = ocr_out.get("home_goals"), ocr_out.get("away_goals")
            if oh is not None and oa is not None:
                if abs(oh - self.bayesian.home_goals) == 1 and oa == self.bayesian.away_goals:
                    self.bayesian.home_goals = oh
                    self.bayesian.record_event("Goal (OCR)", "home", self.current_minute())
                elif abs(oa - self.bayesian.away_goals) == 1 and oh == self.bayesian.home_goals:
                    self.bayesian.away_goals = oa
                    self.bayesian.record_event("Goal (OCR)", "away", self.current_minute())

        inplay = self.bayesian.compute(
            minute=self.current_minute(),
            xt_home=tact_summary["xt_total"]["home"],
            xt_away=tact_summary["xt_total"]["away"],
            field_tilt_home_pct=tact_summary["field_tilt_home_pct"],
            box_entries_home=tact_summary["box_entries"]["home"],
            box_entries_away=tact_summary["box_entries"]["away"],
            include_history=True,
        )

        proc_ms = (time.perf_counter() - t0) * 1000.0
        self.last_proc_ms = proc_ms
        self.fps_ema = (1000.0 / max(1.0, proc_ms)) if self.fps_ema == 0.0 else (0.85 * self.fps_ema + 0.15 * (1000.0 / max(1.0, proc_ms)))
        self.frames_processed += 1

        serialized_tracks: list[dict[str, Any]] = []
        for p in track_points:
            row = p.model_dump()
            if p.team != "ball":
                tr = track_meta_by_id.get(p.track_id)
                if tr is not None:
                    row["trail_px"] = [[tx, ty] for tx, ty in tr.trail]
                    spd_px = math.hypot(tr.vx, tr.vy)
                    if spd_px >= 1.2 and len(tr.bbox) == 4:
                        fx = (tr.bbox[0] + tr.bbox[2]) / 2.0
                        fy = float(tr.bbox[3])
                        arrow_len = min(48.0, spd_px * 6.5)
                        row["move_to_px"] = [
                            round(fx + (tr.vx / spd_px) * arrow_len, 1),
                            round(fy + (tr.vy / spd_px) * arrow_len, 1),
                        ]
            serialized_tracks.append(row)

        payload: dict[str, Any] = {
            "type": "telemetry",
            "frame_w": w, "frame_h": h,
            "proc_ms": round(proc_ms, 1),
            "fps": round(self.fps_ema, 1),
            "drm_black_detected": False,
            "mean_luma": mean_luma,
            "home_team": self.home_team,
            "away_team": self.away_team,
            "team_colors_rgb": self.tracker.team_colors_rgb,
            "camera": cam_status,
            "tracks": serialized_tracks,
            "pitch_control": {
                "grid": np.round(pc_home * 100.0).astype(np.uint8).tolist(),
                "home_pct": pc_home_pct,
                "away_pct": pc_away_pct,
            },
            "tactical": tact_summary,
            "kinematics": kin_summary,
            "actions": action_out,
            "last_shot_alert": self.last_shot_alert,
            "inplay": inplay,
            "live_api": self.last_api_live_tick,
            "ocr": self.ocr_reader.last_result if self.ocr_reader.enabled else None,
            "detector": self.detector.info(),
        }
        if include_preview_jpeg:
            pw = min(960, w)
            preview = cv2.resize(frame_bgr, (pw, int(h * (pw / w))), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", preview, [int(cv2.IMWRITE_JPEG_QUALITY), 68])
            if ok:
                payload["preview_jpeg_b64"] = base64.b64encode(buf.tobytes()).decode("ascii")
        return payload


state = LivePipelineState()


# --- Request models ---
class LiveAnalyzeRequest(BaseModel):
    league_code: str = "PL"
    home_team: str
    away_team: str
    round_type: str | None = None
    event_id: str | None = None


class CalibrationRequest(BaseModel):
    image_points: list[list[float]]
    pitch_points: list[list[float]]
    profile_id: str = "default"


class RoiRequest(BaseModel):
    roi_norm: list[float] | None = None


class MatchStateAction(BaseModel):
    action: str
    minute: float | None = None
    round_type: str | None = None
    home_team: str | None = None
    away_team: str | None = None
    display_delay_s: float | None = None
    api_sync_enabled: bool | None = None


class BindEventRequest(BaseModel):
    league_code: str
    event_id: str | None = None
    enabled: bool = True


class WeightsRequest(BaseModel):
    weights_path: str


class MssRegionRequest(BaseModel):
    region: dict[str, int] | None = None


# --- REST endpoints ---
@app.get("/")
def index() -> FileResponse:
    return FileResponse(str(FRONTEND_DIR / "index.html"))


@app.get("/api/health")
def health() -> dict[str, Any]:
    try:
        import torch
        cuda_ok = torch.cuda.is_available()
        gpu_name = torch.cuda.get_device_name(0) if cuda_ok else "CPU"
        torch_ver = torch.__version__
    except Exception:
        cuda_ok, gpu_name, torch_ver = False, "unknown", "unknown"
    pt_files = [str(p.relative_to(MODELS_STORE_DIR.parent)) for p in MODELS_STORE_DIR.glob("*.pt")]
    return {
        "status": "ok",
        "cuda_available": cuda_ok,
        "gpu_name": gpu_name,
        "torch_version": torch_ver,
        "weights_default": str(YOLO_WEIGHTS_PATH),
        "weights_available": pt_files,
        "pose_loaded": state.pose.loaded,
        "pose_weights_exists": state.pose.weights_path.exists(),
        "detector": state.detector.info(),
        "actions_bundle_exists": ACTIONS_BUNDLE_PATH.exists(),
        "actions_metrics": state.actions.metrics,
        "landmarks": PITCH_LANDMARKS,
        "live_poll_interval_s": LIVE_API_POLL_INTERVAL_S,
        "bound_event_id": state.bound_event_id,
        "api_sync_enabled": state.api_sync_enabled,
        "api_sources": {
            "espn_live_api": "active_no_key",
            "openfoot_api": "key_configured" if OPENFOOT_API_KEY else "optional_no_key",
        },
    }


@app.get("/api/leagues")
def get_leagues() -> dict[str, Any]:
    return {
        "leagues": [
            {"code": k, "name": v["name"], "supports_knockout": bool(v.get("supports_knockout"))}
            for k, v in LEAGUE_CATALOG.items()
        ]
    }


@app.get("/api/leagues/{league_code}/teams")
def get_league_teams_live(league_code: str) -> dict[str, Any]:
    """100% live zero-cache fetch: active-season clubs, standings, and live/upcoming fixtures."""
    if league_code not in LEAGUE_CATALOG:
        raise HTTPException(status_code=404, detail=f"Unknown competition code: {league_code}")
    try:
        return state.live_data.fetch_league_live(league_code)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Live API fetch failed: {exc}") from exc


@app.post("/api/prematch/analyze")
def analyze_live_matchup(req: LiveAnalyzeRequest) -> dict[str, Any]:
    """100% live fetch of current-season (<6 -> +prev season) stats, boxscores, rosters, and 5-season H2H."""
    if req.league_code not in LEAGUE_CATALOG:
        raise HTTPException(status_code=400, detail="Unsupported competition code.")
    if not req.home_team or not req.away_team or req.home_team == req.away_team:
        raise HTTPException(status_code=400, detail="Pilih dua tim yang berbeda.")

    try:
        bundle = state.live_data.fetch_full_matchup_live(
            league_code=req.league_code,
            home_team=req.home_team,
            away_team=req.away_team,
            round_type=req.round_type,
            event_id=req.event_id,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Gagal menarik data live: {exc}") from exc

    now_utc = datetime.now(timezone.utc)
    report = build_prematch_snapshot(
        matches=bundle["matches"],
        league_code=bundle["league_code"],
        home_team=bundle["home_team"],
        away_team=bundle["away_team"],
        match_date_utc=now_utc,
        round_type=bundle["round_type"],
        home_players=bundle["home_players"],
        away_players=bundle["away_players"],
        standings=bundle["standings"],
        h2h=bundle["h2h"],
        season_label=bundle["season_label"],
        season_mode=bundle["season_mode"],
        model_provider="espn_live_api",
        fetched_at_wib=bundle["fetched_at_wib"],
        bound_event_id=bundle["bound_event_id"],
    )
    report["league_name"] = bundle["league_name"]
    report["supports_knockout"] = bundle["supports_knockout"]
    report["played_home_current"] = bundle["played_home_current"]
    report["played_away_current"] = bundle["played_away_current"]
    report["upcoming_fixtures"] = bundle["upcoming_fixtures"]
    report["enrichment"] = bundle["enrichment"]

    # Activate as live Bayesian prior & bind event for 8s polling
    state.active_report = report
    state.active_league_code = bundle["league_code"]
    state.bound_event_id = bundle["bound_event_id"]
    state.home_team = bundle["home_team"]
    state.away_team = bundle["away_team"]
    state.last_api_live_tick = None
    dc = report["dixon_coles"]
    state.bayesian.reset(dc["lambda_home"], dc["mu_away"], dc["rho"], bundle["round_type"])
    return report


@app.post("/api/live/bind_event")
def bind_live_event(req: BindEventRequest) -> dict[str, Any]:
    state.active_league_code = req.league_code
    state.bound_event_id = req.event_id
    state.api_sync_enabled = req.enabled
    return {"league_code": state.active_league_code, "event_id": state.bound_event_id, "enabled": state.api_sync_enabled}


@app.get("/api/live/tick")
def get_live_tick() -> dict[str, Any]:
    """On-demand live match tick (also pushed every 8s automatically over /ws/live)."""
    if not state.bound_event_id or not state.api_sync_enabled:
        return {"active": False, "inplay": state.bayesian.compute(state.current_minute())}
    tick = state.live_data.fetch_live_tick(state.active_league_code, state.bound_event_id)
    if tick.get("status") == "unavailable":
        return {"active": False, "tick": tick, "inplay": state.bayesian.compute(state.current_minute())}
    return {"active": True, **state.apply_live_api_tick(tick)}


@app.post("/api/calibration/homography")
def set_calibration(req: CalibrationRequest) -> dict[str, Any]:
    try:
        res = state.homography.set_calibration(req.image_points, req.pitch_points)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    state.db.save_calibration(req.profile_id, {"image_points": req.image_points, "pitch_points": req.pitch_points})
    return res


@app.post("/api/calibration/clear")
def clear_calibration() -> dict[str, Any]:
    state.homography.clear_calibration()
    return {"calibrated": False}


@app.post("/api/calibration/scoreboard_roi")
def set_scoreboard_roi(req: RoiRequest) -> dict[str, Any]:
    try:
        state.ocr_reader.set_roi(req.roi_norm)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ocr_enabled": state.ocr_reader.enabled, "roi_norm": state.ocr_reader.roi_norm}


@app.post("/api/cv/weights")
def switch_weights(req: WeightsRequest) -> dict[str, Any]:
    path = Path(req.weights_path)
    if not path.is_absolute():
        path = (MODELS_STORE_DIR.parent / path).resolve()
    if not path.exists() or path.suffix.lower() != ".pt":
        raise HTTPException(status_code=400, detail=f"Invalid .pt weights path: {path}")
    return state.detector.load(path)


@app.post("/api/cv/swap_teams")
def swap_teams() -> dict[str, Any]:
    state.tracker.swap_teams()
    return {"swapped": state.tracker.team_swapped, "team_colors_rgb": state.tracker.team_colors_rgb}


@app.get("/api/capture/monitors")
def list_monitors() -> dict[str, Any]:
    return {"monitors": state.mss_capture.list_monitors()}


@app.post("/api/capture/mss_region")
def set_mss_region(req: MssRegionRequest) -> dict[str, Any]:
    try:
        state.mss_capture.set_region(req.region)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"region": state.mss_capture.region}


@app.post("/api/match/state")
def update_match_state(req: MatchStateAction) -> dict[str, Any]:
    act = req.action
    if act == "start_h1":
        state.start_clock(0.0 if req.minute is None else req.minute)
        state.bayesian.record_event("Kick-Off H1", "system", state.current_minute())
    elif act == "start_h2":
        state.start_clock(45.0 if req.minute is None else req.minute)
        state.bayesian.record_event("Kick-Off H2", "system", state.current_minute())
    elif act == "resume":
        state.start_clock()
    elif act == "pause":
        state.pause_clock()
    elif act == "set_minute" and req.minute is not None:
        state.set_minute(req.minute)
    elif act == "home_goal":
        state.bayesian.home_goals += 1
        state.bayesian.record_event("GOAL", "home", state.current_minute())
    elif act == "away_goal":
        state.bayesian.away_goals += 1
        state.bayesian.record_event("GOAL", "away", state.current_minute())
    elif act == "undo_home_goal":
        state.bayesian.home_goals = max(0, state.bayesian.home_goals - 1)
    elif act == "undo_away_goal":
        state.bayesian.away_goals = max(0, state.bayesian.away_goals - 1)
    elif act == "home_red":
        state.bayesian.home_red = min(4, state.bayesian.home_red + 1)
        state.bayesian.record_event("RED CARD", "home", state.current_minute())
    elif act == "away_red":
        state.bayesian.away_red = min(4, state.bayesian.away_red + 1)
        state.bayesian.record_event("RED CARD", "away", state.current_minute())
    elif act == "set_round_type" and req.round_type in {"league", "knockout"}:
        state.bayesian.round_type = req.round_type
    elif act == "set_teams":
        if req.home_team:
            state.home_team = req.home_team
        if req.away_team:
            state.away_team = req.away_team
    elif act == "set_delay" and req.display_delay_s is not None:
        state.display_delay_s = max(0.0, min(30.0, float(req.display_delay_s)))
    elif act == "set_api_sync" and req.api_sync_enabled is not None:
        state.api_sync_enabled = bool(req.api_sync_enabled)
    elif act == "reset":
        state.reset_live()
    else:
        raise HTTPException(status_code=400, detail=f"Unknown match action: {act}")

    ft_tot = state.tactical.final_third_s["home"] + state.tactical.final_third_s["away"]
    ft_pct = (100.0 * state.tactical.final_third_s["home"] / ft_tot) if ft_tot > 1.0 else 50.0
    inplay = state.bayesian.compute(
        minute=state.current_minute(),
        xt_home=state.tactical.xt_total["home"],
        xt_away=state.tactical.xt_total["away"],
        field_tilt_home_pct=ft_pct,
        box_entries_home=state.tactical.box_entries["home"],
        box_entries_away=state.tactical.box_entries["away"],
        include_history=True,
    )
    return {
        "clock_running": state.clock_running,
        "display_delay_s": state.display_delay_s,
        "api_sync_enabled": state.api_sync_enabled,
        "inplay": inplay,
    }


@app.websocket("/ws/live")
async def ws_live(websocket: WebSocket) -> None:
    await websocket.accept()
    loop = asyncio.get_running_loop()
    mss_task: asyncio.Task[None] | None = None
    mss_stop = asyncio.Event()
    ws_stop = asyncio.Event()
    monitor_index = 1

    async def send_with_delay(payload: dict[str, Any]) -> None:
        if state.display_delay_s <= 0.1:
            await websocket.send_json(payload)
            return
        now = time.monotonic()
        state._delay_queue.append((now + state.display_delay_s, payload))
        while state._delay_queue and state._delay_queue[0][0] <= now:
            _, item = state._delay_queue.popleft()
            await websocket.send_json(item)

    async def api_live_poll_loop() -> None:
        """Continuous 8s live API match sync loop gated by anti-spoiler delay buffer."""
        while not ws_stop.is_set():
            try:
                if state.api_sync_enabled and state.bound_event_id:
                    tick = await loop.run_in_executor(
                        state.api_executor,
                        state.live_data.fetch_live_tick,
                        state.active_league_code,
                        state.bound_event_id,
                    )
                    if tick.get("status") != "unavailable":
                        now = time.monotonic()
                        if state.display_delay_s <= 0.1:
                            await websocket.send_json(state.apply_live_api_tick(tick))
                        else:
                            state._api_delay_queue.append((now + state.display_delay_s, tick))
                # Release matured API ticks after anti-spoiler window
                now = time.monotonic()
                while state._api_delay_queue and state._api_delay_queue[0][0] <= now:
                    _, matured = state._api_delay_queue.popleft()
                    await websocket.send_json(state.apply_live_api_tick(matured))
            except Exception:
                pass
            await asyncio.sleep(LIVE_API_POLL_INTERVAL_S)

    async def mss_loop() -> None:
        interval = 1.0 / TARGET_FPS
        while not mss_stop.is_set():
            t_start = time.monotonic()
            try:
                frame = await loop.run_in_executor(state.executor, state.mss_capture.grab, monitor_index)
                payload = await loop.run_in_executor(state.executor, state.process_frame, frame, True)
                payload["capture_mode"] = "mss"
                await send_with_delay(payload)
            except Exception as exc:
                await websocket.send_json({"type": "error", "detail": f"mss capture error: {exc}"})
                await asyncio.sleep(0.5)
            await asyncio.sleep(max(0.01, interval - (time.monotonic() - t_start)))

    poll_task = asyncio.create_task(api_live_poll_loop())
    try:
        while True:
            msg = await websocket.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if "bytes" in msg and msg["bytes"]:
                try:
                    frame = cv2.imdecode(np.frombuffer(msg["bytes"], dtype=np.uint8), cv2.IMREAD_COLOR)
                    if frame is None:
                        continue
                    payload = await loop.run_in_executor(state.executor, state.process_frame, frame, False)
                    payload["capture_mode"] = "browser"
                    await send_with_delay(payload)
                except Exception as exc:
                    print(f"[ws_live] frame error: {exc}")
                    await websocket.send_json({"type": "error", "detail": f"frame error: {exc}"})
            elif "text" in msg and msg["text"]:
                try:
                    cmd = json.loads(msg["text"])
                except json.JSONDecodeError:
                    continue
                ctype = cmd.get("type")
                if ctype == "start_mss":
                    monitor_index = int(cmd.get("monitor_index", 1))
                    if cmd.get("region"):
                        state.mss_capture.set_region(cmd["region"])
                    mss_stop.clear()
                    if mss_task is None or mss_task.done():
                        mss_task = asyncio.create_task(mss_loop())
                    await websocket.send_json({"type": "status", "capture_mode": "mss", "running": True})
                elif ctype == "stop_mss":
                    mss_stop.set()
                    if mss_task and not mss_task.done():
                        mss_task.cancel()
                    await websocket.send_json({"type": "status", "capture_mode": "idle", "running": False})
                elif ctype == "ping":
                    await websocket.send_json({"type": "pong", "ts": time.time()})
    except WebSocketDisconnect:
        pass
    finally:
        ws_stop.set()
        mss_stop.set()
        poll_task.cancel()
        if mss_task and not mss_task.done():
            mss_task.cancel()
