"""Automated verification suite covering schema, Dixon-Coles/Elo, Pitch Control, kinematics, Bayesian, OCR, and API."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from backend.cv.kinematics import KinematicsEngine
from backend.cv.screen_capture import DrmBlackFrameDetector, parse_scorebug_text
from backend.data.schema import (
    CoordinateSystem,
    MatchRecord,
    TrackingPoint,
    exact_age_years,
    normalize_attack_direction,
    resolve_90m_outcome,
    to_spadl_coords,
    to_utc_and_wib,
    validate_match_records,
)
from backend.models.actions import ActionInferenceEngine, default_prior_xt_grid
from backend.models.bayesian_inplay import BayesianInPlayUpdater
from backend.models.evaluation import (
    brier_score,
    chronological_split,
    expected_calibration_error,
    ranked_probability_score,
)
from backend.models.prematch import (
    aging_curve_index,
    build_prematch_snapshot,
    clamp_rho,
    dixon_coles_tau,
    fit_dixon_coles,
    score_matrix_dc,
    summarize_score_matrix,
)
from backend.models.spatiotemporal import (
    LiveTacticalAccumulator,
    compute_pitch_control_surface,
    is_zone_14,
)


def test_coordinate_transforms_and_attack_direction() -> None:
    # SkillCorner center origin -> SPADL bottom-left [0..105, 0..68]
    assert to_spadl_coords(0.0, 0.0, CoordinateSystem.SKILLCORNER) == pytest.approx((52.5, 34.0))
    assert to_spadl_coords(-52.5, -34.0, CoordinateSystem.SKILLCORNER) == pytest.approx((0.0, 0.0))
    # StatsBomb [0..120, 0..80] with inverted y
    assert to_spadl_coords(120.0, 0.0, CoordinateSystem.STATSBOMB) == pytest.approx((105.0, 68.0))
    assert to_spadl_coords(60.0, 40.0, CoordinateSystem.STATSBOMB) == pytest.approx((52.5, 34.0))
    # Direction normalization
    assert normalize_attack_direction(10.0, 20.0, attacks_right_to_left=True) == pytest.approx((95.0, 48.0))


def test_timezone_and_knockout_90m_isolation() -> None:
    utc_s, wib_s = to_utc_and_wib("2026-06-15T18:00:00Z")
    assert utc_s.endswith("+00:00")
    assert "+07:00" in wib_s
    assert "2026-06-16T01:00:00" in wib_s

    # Knockout tied 1-1 in 90m with away penalty win must be 0.5 / 0.5 for 90m models
    wh, wa, note = resolve_90m_outcome(1, 1, penalties_winner="away")
    assert (wh, wa) == (0.5, 0.5)
    assert note == "draw_90m_pen_away"

    age = exact_age_years("2000-06-15", "2026-06-15")
    assert age == pytest.approx(26.0, abs=0.01)


def test_match_validator_filters_anomalies() -> None:
    good = MatchRecord(
        match_id="m1", provider_id="test", league_code="PL", season="2026/27",
        kickoff_utc="2026-10-01T15:00:00+00:00", kickoff_wib="2026-10-01T22:00:00+07:00",
        home_team="Arsenal", away_team="Liverpool", home_goals_90m=2, away_goals_90m=1,
    )
    bad_year = good.model_copy(update={"match_id": "m2", "kickoff_utc": "2099-01-01T00:00:00+00:00"})
    bad_neg = good.model_copy(update={"match_id": "m3", "home_goals_90m": -1})
    valid, warnings = validate_match_records([good, good, bad_year, bad_neg])
    assert len(valid) == 1
    assert len(warnings) == 3


def test_dixon_coles_numeric_identity_and_fit() -> None:
    lam, mu, rho = 1.60, 1.10, -0.10
    assert clamp_rho(rho, lam, mu) == pytest.approx(rho, abs=1e-5)
    # Four low-score tau shifts must conserve probability sum = 1.0
    mat = score_matrix_dc(lam, mu, rho, max_goals=8)
    assert float(mat.sum()) == pytest.approx(1.0, abs=1e-6)
    assert dixon_coles_tau(0, 0, lam, mu, rho) == pytest.approx(1.176, abs=1e-4)
    assert dixon_coles_tau(1, 1, lam, mu, rho) == pytest.approx(1.10, abs=1e-4)

    summary = summarize_score_matrix(mat)
    assert summary["p_home"] + summary["p_draw"] + summary["p_away"] == pytest.approx(1.0, abs=1e-3)

    # Synthetic league history to verify MLE fit & Elo snapshot generation
    rng = np.random.default_rng(42)
    teams = ["Arsenal", "Liverpool", "Chelsea", "Man City", "Spurs", "Villa"]
    matches = []
    base_dt = datetime(2026, 8, 15, 15, 0, tzinfo=timezone.utc)
    idx = 0
    for week in range(10):
        for i in range(0, len(teams), 2):
            h, a = teams[(i + week) % len(teams)], teams[(i + week + 1) % len(teams)]
            dt = base_dt + timedelta(days=7 * week)
            u, w = to_utc_and_wib(dt)
            matches.append(
                MatchRecord(
                    match_id=f"syn_{idx}", provider_id="syn", league_code="PL", season="2026/27",
                    kickoff_utc=u, kickoff_wib=w, home_team=h, away_team=a,
                    home_goals_90m=int(rng.poisson(1.6)), away_goals_90m=int(rng.poisson(1.1)),
                    home_shots=int(rng.integers(8, 20)), away_shots=int(rng.integers(5, 16)),
                    home_corners=int(rng.integers(2, 9)), away_corners=int(rng.integers(1, 7)),
                )
            )
            idx += 1

    dc = fit_dixon_coles(matches)
    assert dc.matches_used == len(matches)
    snap = build_prematch_snapshot(matches, "PL", "Arsenal", "Liverpool", base_dt + timedelta(days=80))
    assert 0.0 < snap["dixon_coles"]["p_home"] < 1.0
    assert snap["elo"]["home"] > 1000.0


def test_metrics_and_chronological_split() -> None:
    tr, te = chronological_split(list(range(100)), 0.8)
    assert tr[-1] == 79 and te[0] == 80

    # Perfect prediction -> RPS = 0, ECE = 0, Brier = 0
    probs = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    outs = np.array([0, 2])
    assert ranked_probability_score(probs, outs) == pytest.approx(0.0, abs=1e-9)
    assert expected_calibration_error(probs, outs) == pytest.approx(0.0, abs=1e-9)
    assert brier_score(np.array([0.0, 1.0]), np.array([0.0, 1.0])) == pytest.approx(0.0, abs=1e-9)


def test_aging_curve_widens_uncertainty_at_extremes() -> None:
    prime = aging_curve_index(26.0, "MF")
    young = aging_curve_index(19.0, "MF")
    old = aging_curve_index(33.0, "MF")
    assert prime["index_mean"] > young["index_mean"]
    assert prime["index_mean"] > old["index_mean"]
    assert (old["index_high"] - old["index_low"]) > (prime["index_high"] - prime["index_low"])


def test_pitch_control_and_action_inference() -> None:
    players = [
        TrackingPoint(track_id=1, team="home", x=72.0, y=34.0, vx=2.0, vy=0.0),
        TrackingPoint(track_id=2, team="home", x=84.0, y=28.0, vx=1.5, vy=0.2),
        TrackingPoint(track_id=3, team="home", x=86.0, y=42.0, vx=1.0, vy=-0.5),
        TrackingPoint(track_id=4, team="away", x=80.0, y=34.0, vx=-0.5, vy=0.0),
        TrackingPoint(track_id=5, team="gk_away", x=102.0, y=34.0),
    ]
    ball = TrackingPoint(track_id=-1, team="ball", x=72.5, y=34.0, vx=1.5, vy=0.0)
    pc, h_pct, a_pct = compute_pitch_control_surface(players, ball)
    assert pc.shape == (21, 32)
    assert float(pc.min()) >= 0.0 and float(pc.max()) <= 1.0
    assert h_pct + a_pct == pytest.approx(100.0, abs=0.2)
    assert is_zone_14(78.0, 34.0, "home") is True
    assert is_zone_14(20.0, 10.0, "home") is False

    acc = LiveTacticalAccumulator()
    tac = acc.update(0.5, ball, "home", 0.06, is_level_score=True, tactical_view=True)
    assert tac["zone14_entries"]["home"] == 1

    eng = ActionInferenceEngine()
    out = eng.infer_frame(players, ball, pc)
    assert out["active"] is True
    assert len(out["pass_options_top3"]) >= 1
    pol = out["action_policy"]
    assert pol["pass_pct"] + pol["shoot_pct"] + pol["dribble_pct"] == pytest.approx(100.0, abs=0.5)
    assert default_prior_xt_grid().shape == (12, 16)


def test_kinematics_smoothing_and_pause_freeze() -> None:
    kin = KinematicsEngine()
    # Normal progression at ~7 m/s (25.2 km/h)
    pts = []
    for i in range(15):
        pts, summary = kin.update(
            t_now_s=i * 0.1,
            entities=[{"track_id": 7, "team": "home", "x": 30.0 + i * 0.7, "y": 34.0}],
            tactical_view=True,
            calibrated=True,
        )
    assert 18.0 <= pts[0].speed_kmh <= 30.0
    assert summary["bip_minutes"] > 0.0

    # Non-tactical replay frame must freeze speed to 0 and NOT increment BIP
    bip_before = summary["bip_minutes"]
    pts_paused, sum_paused = kin.update(
        t_now_s=1.6,
        entities=[{"track_id": 7, "team": "home", "x": 99.0, "y": 10.0}],
        tactical_view=False,
        calibrated=True,
    )
    assert pts_paused[0].speed_kmh == 0.0
    assert sum_paused["bip_minutes"] == bip_before


def test_bayesian_inplay_endgame_convergence_and_red_card() -> None:
    bayes = BayesianInPlayUpdater(prior_lambda_home=1.5, prior_mu_away=1.3, rho=-0.06)
    p0 = bayes.compute(minute=0.0)
    bayes.away_red = 1
    p_red = bayes.compute(minute=25.0)
    assert p_red["p_home"] > p0["p_home"]

    # Leading 2-0 at minute 89 must converge near 100% home win
    bayes.away_red = 0
    bayes.home_goals = 2
    bayes.away_goals = 0
    p_end = bayes.compute(minute=89.5)
    assert p_end["p_home"] >= 0.96


def test_drm_detector_and_scoreboard_ocr_parser() -> None:
    det = DrmBlackFrameDetector(luma_thresh=3.0, streak_limit=3)
    black = np.zeros((180, 320, 3), dtype=np.uint8)
    assert det.check(black)[0] is False
    assert det.check(black)[0] is False
    assert det.check(black)[0] is True

    parsed = parse_scorebug_text("ARS 2 - 1 LIV  67:14")
    assert parsed["home_goals"] == 2
    assert parsed["away_goals"] == 1
    assert parsed["minute"] == pytest.approx(67.23, abs=0.05)

    parsed_stop = parse_scorebug_text("MCI 1 1 RMA 90+3")
    assert parsed_stop["home_goals"] == 1
    assert parsed_stop["away_goals"] == 1
    assert parsed_stop["minute"] == 93.0


def test_yolo_class_mapping_avoids_coco_substrings() -> None:
    from backend.cv.yolo_detector import LocalYoloV5Detector

    d = LocalYoloV5Detector()
    d.names = {0: "person", 32: "sports ball", 34: "baseball bat", 35: "baseball glove", 72: "refrigerator"}
    d._map_classes()
    assert d.player_cls_ids == {0}
    assert d.ball_cls_ids == {32}
    assert d.ref_cls_ids == set()
    assert d.gk_cls_ids == set()

    # Custom football model names
    d.names = {0: "ball", 1: "goalkeeper", 2: "player", 3: "referee"}
    d._map_classes()
    assert d.ball_cls_ids == {0}
    assert d.gk_cls_ids == {1}
    assert d.player_cls_ids == {2}
    assert d.ref_cls_ids == {3}


def test_h2h_adjustment_and_honest_tactical_profile() -> None:
    from backend.data.schema import HeadToHeadSummary, PlayerStatRecord
    from backend.models.prematch import apply_h2h_adjustment, compute_team_tactical_profile, extract_key_players

    # No meetings -> zero adjustment
    lam0, mu0, m0 = apply_h2h_adjustment(1.6, 1.2, HeadToHeadSummary(has_met=False))
    assert (lam0, mu0) == pytest.approx((1.6, 1.2))
    assert m0["applied"] == 0.0

    # Dominant H2H nudges expected goals up for home and down for away, bounded to [0.88, 1.12]
    h2h = HeadToHeadSummary(
        has_met=True, total_matches=6, home_wins=5, draws=1, away_wins=0,
        home_goals_total=15, away_goals_total=3,
    )
    lam1, mu1, m1 = apply_h2h_adjustment(1.4, 1.4, h2h, weight=0.10)
    assert lam1 > 1.4 and mu1 < 1.4
    assert 0.88 <= m1["home_mult"] <= 1.12
    assert 0.88 <= m1["away_mult"] <= 1.12

    # Missing boxscores -> honest None (never fake 50%)
    match_no_stats = MatchRecord(
        match_id="ns1", provider_id="espn_live_api", league_code="PL", season="2026/27",
        kickoff_utc="2026-12-28T15:00:00+00:00", kickoff_wib="2026-12-28T22:00:00+07:00",
        home_team="Arsenal", away_team="Chelsea", home_goals_90m=2, away_goals_90m=0,
    )
    prof = compute_team_tactical_profile([match_no_stats], "Arsenal", datetime(2026, 12, 31, 12, 0, tzinfo=timezone.utc))
    assert prof["possession_avg_pct"] is None
    assert prof["shots_for_pg"] is None
    assert prof["field_tilt_proxy_pooled_pct"] is None
    assert prof["rest_days"] == pytest.approx(2.9, abs=0.2)

    kp = extract_key_players([
        PlayerStatRecord(player_id="p1", provider_id="espn", team="Arsenal", name="A", appearances=10, starts=10, goals=1),
        PlayerStatRecord(player_id="p2", provider_id="espn", team="Arsenal", name="B", appearances=10, starts=9, goals=7, assists=3),
    ])
    assert kp[0]["name"] == "B"


def test_pose_lean_defensive_gap_and_visual_lines() -> None:
    from backend.cv.homography import HybridHomographyTracker
    from backend.cv.pose_orientation import fuse_pose_and_velocity
    from backend.models.actions import detect_defensive_gaps

    # Inverse homography round-trip
    hm = HybridHomographyTracker()
    hm.set_calibration([[100, 100], [860, 100], [920, 500], [40, 500]], [[0, 68], [105, 68], [105, 0], [0, 0]])
    px, py = hm.pitch_to_pixel(52.5, 34.0, 960, 540)
    mx, my = hm.pixel_to_pitch(px, py, 960, 540)
    assert mx == pytest.approx(52.5, abs=0.5)
    assert my == pytest.approx(34.0, abs=0.5)

    # Body-lean toward goal vs turned away
    lean_goal = fuse_pose_and_velocity(
        pose_vec_img=(1.0, 0.0), pose_conf=0.9, vel_pitch_xy=(2.0, 0.0),
        img_origin_px=(px, py),
        to_pitch_fn=lambda x, y: hm.pixel_to_pitch(x, y, 960, 540),
        to_pixel_fn=lambda x, y: hm.pitch_to_pixel(x, y, 960, 540),
        carrier_pitch_xy=(70.0, 34.0), attacking_team="home",
    )
    assert lean_goal["source"] == "pose+velocity"
    assert "gawang" in lean_goal["lean_label"].lower()

    # Clear defensive gap between y=26 and y=42 (width = 16m)
    carrier = TrackingPoint(track_id=1, team="home", x=72.0, y=34.0, vx=2.0, vy=0.0)
    teammates = [
        TrackingPoint(track_id=2, team="home", x=84.0, y=34.0, vx=3.0, vy=0.0),
        TrackingPoint(track_id=3, team="home", x=78.0, y=20.0),
        TrackingPoint(track_id=4, team="home", x=76.0, y=48.0),
    ]
    opponents = [
        TrackingPoint(track_id=10, team="away", x=82.0, y=26.0),
        TrackingPoint(track_id=11, team="away", x=82.0, y=42.0),
        TrackingPoint(track_id=12, team="gk_away", x=102.0, y=34.0),
    ]
    ball = TrackingPoint(track_id=-1, team="ball", x=72.3, y=34.0)
    pc, _, _ = compute_pitch_control_surface([carrier, *teammates, *opponents], ball)

    gap_aligned = detect_defensive_gaps(carrier, "home", teammates, opponents, pc, body_dir_xy=(1.0, 0.0))
    gap_away = detect_defensive_gaps(carrier, "home", teammates, opponents, pc, body_dir_xy=(-1.0, 0.0))
    assert gap_aligned is not None and gap_aligned["gap_width_m"] >= 14.0
    assert gap_aligned["entry_pct"] > gap_away["entry_pct"]

    eng = ActionInferenceEngine()
    out = eng.infer_frame([carrier, *teammates, *opponents], ball, pc, carrier_orientation=lean_goal)
    vl = out["visual_lines"]
    assert len(vl["pass_top2"]) <= 2
    assert vl["shoot"] is not None
    assert vl["gap"] is not None
    assert vl["lean"]["lean_label"] == lean_goal["lean_label"]


def test_openfoot_enrichment_adapter_states_and_parsing() -> None:
    from backend.data.adapters import OpenFootEnrichmentAdapter

    # Blank key skips cleanly without making HTTP calls
    ad_empty = OpenFootEnrichmentAdapter(api_key="")
    res_empty = ad_empty.fetch_match_enrichment("PL", "Arsenal", "Liverpool")
    assert res_empty["status"] == "skipped_no_key"
    assert res_empty["lineups"] is None

    # Fixture matcher & normalizers work on real OpenFoot JSON schema
    sample_items = [
        {
            "id": "match_fmb_epl_2026-27_20261101_liverpool_arsenal",
            "status": "finished",
            "kickoffAt": "2026-11-01T16:30:00Z",
            "homeTeam": {"name": "Liverpool"},
            "awayTeam": {"name": "Arsenal"},
        },
        {
            "id": "match_fmb_epl_2026-27_20270201_arsenal_liverpool",
            "status": "scheduled",
            "kickoffAt": "2027-02-01T20:00:00Z",
            "homeTeam": {"name": "Arsenal"},
            "awayTeam": {"name": "Liverpool"},
        },
    ]
    assert ad_empty._find_match_id(sample_items, "Arsenal", "Liverpool") == "match_fmb_epl_2026-27_20270201_arsenal_liverpool"

    lu = ad_empty._normalize_lineups({
        "home": {"formation": "4-3-3", "starting": [{"name": "David Raya", "position": "GK", "shirtNumber": 1}]},
        "away": {"formation": "4-2-3-1", "starting": [{"name": "Alisson", "position": "GK", "shirtNumber": 1}]},
    })
    assert lu["home"]["formation"] == "4-3-3"
    assert lu["home"]["starters"][0]["name"] == "David Raya"

    xg = ad_empty._normalize_xg({"homeXg": 1.84, "awayXg": 0.92, "shots": [{}, {}, {}]})
    assert xg == {"home_xg": 1.84, "away_xg": 0.92, "shots_count": 3}


def test_yolo_detect_inference_mode_scale_boxes_regression() -> None:
    """Regression: det.clone() must prevent RuntimeError when real boxes exit torch.inference_mode()."""
    import torch
    from backend.cv.yolo_detector import LocalYoloV5Detector

    det = LocalYoloV5Detector()
    det.loaded = True
    det._torch = torch
    det.device = torch.device("cpu")
    det.fp16 = False
    det.stride = 32
    det.imgsz_checked = 640
    det.names = {0: "person", 32: "sports ball"}
    det._map_classes()
    det._letterbox = lambda img, sz, stride=32, auto=True: (img,)
    det.model = lambda tensor: torch.zeros((1, 1, 6))
    # Produce an inference-mode tensor just like YOLOv5 NMS inside torch.inference_mode()
    det._nms = lambda *args, **kwargs: [torch.tensor([[100.0, 120.0, 140.0, 240.0, 0.9, 0.0]])]

    def inplace_scale_boxes(img1_shape, boxes, img0_shape):
        boxes[..., [0, 2]] -= 10.0  # Mirrors yolov5-master/utils/general.py:506
        return boxes

    det._scale_boxes = inplace_scale_boxes
    frame = np.zeros((540, 960, 3), dtype=np.uint8)
    out = det.detect(frame)
    assert len(out) == 1
    assert out[0].cls_name == "player"
    assert out[0].bbox == pytest.approx([90.0, 120.0, 130.0, 240.0])


def test_action_engine_carrier_lock_and_movement_focus_without_ball() -> None:
    from backend.cv.tracker_teams import ByteTrackTeamManager
    from backend.cv.yolo_detector import RawDetection

    players = [
        TrackingPoint(track_id=1, team="home", x=72.0, y=34.0, vx=2.0, vy=0.0, speed_ms=2.0),
        TrackingPoint(track_id=2, team="home", x=84.0, y=30.0, vx=1.5, vy=0.0, speed_ms=1.5),
        TrackingPoint(track_id=3, team="away", x=82.0, y=26.0),
        TrackingPoint(track_id=4, team="away", x=82.0, y=42.0),
        TrackingPoint(track_id=5, team="gk_away", x=102.0, y=34.0),
    ]
    ball = TrackingPoint(track_id=-1, team="ball", x=72.4, y=34.0)
    pc, _, _ = compute_pitch_control_surface(players, ball)
    eng = ActionInferenceEngine()

    # 1. Live ball locks carrier #1
    r1 = eng.infer_frame(players, ball, pc)
    assert r1["active"] is True and r1["carrier_source"] == "ball_locked" and r1["carrier_track_id"] == 1

    # 2. Brief ball dropout holds carrier_lock with CELAH % & pass lines intact
    r2 = eng.infer_frame(players, None, pc)
    assert r2["active"] is True and r2["carrier_source"] == "carrier_lock" and r2["carrier_track_id"] == 1
    assert r2["visual_lines"]["gap"] is not None

    # 3. After lock expires (no ball for 18+ frames), falls back to movement_focus
    eng.reset_carrier()
    r3 = eng.infer_frame(players, None, pc)
    assert r3["active"] is True and r3["carrier_source"] == "movement_focus"
    assert r3["visual_lines"]["gap"] is not None

    # 4. ByteTrack records short foot motion trail and clears it on scene cut
    mgr = ByteTrackTeamManager()
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    tracks1, _ = mgr.update(frame, [RawDetection(bbox=[100, 100, 130, 180], conf=0.8, cls_name="player")])
    tracks2, _ = mgr.update(frame, [RawDetection(bbox=[112, 100, 142, 180], conf=0.8, cls_name="player")])
    assert len(tracks2[0].trail) == 2 and tracks2[0].vx > 0
    mgr.reset_for_scene_cut()
    assert mgr.tracks == []

