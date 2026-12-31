"""Pre-match baseline engine: Dixon-Coles (1997), Elo, H2H (~10% adjustment), Live Season Profiles, Key Players, and Aging Curves."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.stats import poisson

from backend.data.schema import HeadToHeadSummary, MatchRecord, PlayerStatRecord, resolve_90m_outcome
from backend.models.evaluation import (
    chronological_split,
    expected_calibration_error,
    log_loss_multiclass,
    ranked_probability_score,
)
from config import (
    DIXON_COLES_MAX_GOALS,
    DIXON_COLES_XI,
    ELO_BASE,
    ELO_HOME_ADVANTAGE,
    ELO_K_CLUB,
    ELO_PROMOTED_INIT,
    H2H_PRIOR_WEIGHT,
)


def dixon_coles_tau(x: int, y: int, lam: float, mu: float, rho: float) -> float:
    if x == 0 and y == 0:
        return 1.0 - lam * mu * rho
    if x == 0 and y == 1:
        return 1.0 + lam * rho
    if x == 1 and y == 0:
        return 1.0 + mu * rho
    if x == 1 and y == 1:
        return 1.0 - rho
    return 1.0


def clamp_rho(rho: float, lam: float, mu: float) -> float:
    eps = 1e-6
    lo = -min(1.0 / max(lam, eps), 1.0 / max(mu, eps)) + eps
    hi = min(1.0, 1.0 / max(lam * mu, eps)) - eps
    return float(max(lo, min(hi, rho)))


def score_matrix_dc(
    lam: float,
    mu: float,
    rho: float,
    max_goals: int = DIXON_COLES_MAX_GOALS,
) -> np.ndarray:
    rho_safe = clamp_rho(rho, lam, mu)
    g = np.arange(max_goals + 1)
    p_home = poisson.pmf(g, max(lam, 1e-4))
    p_away = poisson.pmf(g, max(mu, 1e-4))
    mat = np.outer(p_home, p_away)
    for x in (0, 1):
        for y in (0, 1):
            mat[x, y] *= max(0.0, dixon_coles_tau(x, y, lam, mu, rho_safe))
    total = float(mat.sum())
    if total > 0:
        mat /= total
    return mat


def summarize_score_matrix(mat: np.ndarray) -> dict[str, Any]:
    n = mat.shape[0]
    p_home = float(np.tril(mat, k=-1).sum())
    p_draw = float(np.trace(mat))
    p_away = float(np.triu(mat, k=1).sum())
    btts = float(mat[1:, 1:].sum())
    idx_sum = np.add.outer(np.arange(n), np.arange(n))
    over_25 = float(mat[idx_sum >= 3].sum())
    flat_idx = np.argsort(mat.ravel())[::-1][:6]
    top_scores = [
        {"score": f"{i // n}-{i % n}", "prob": round(float(mat[i // n, i % n]), 4)}
        for i in flat_idx
    ]
    return {
        "p_home": round(p_home, 4),
        "p_draw": round(p_draw, 4),
        "p_away": round(p_away, 4),
        "btts_yes": round(btts, 4),
        "over_25": round(over_25, 4),
        "under_25": round(1.0 - over_25, 4),
        "top_scores": top_scores,
        "matrix": [[round(float(v), 4) for v in row] for row in mat[:6, :6]],
    }


def apply_h2h_adjustment(
    lam: float,
    mu: float,
    h2h: HeadToHeadSummary | None,
    weight: float = H2H_PRIOR_WEIGHT,
) -> tuple[float, float, dict[str, float]]:
    """
    Blend ~10% of 5-season Head-to-Head signal into current-season expected goals.
    Safely bounded to [0.88, 1.12] so historical results nudge rather than override current form.
    """
    if not h2h or not h2h.has_met or h2h.total_matches < 2:
        return lam, mu, {"home_mult": 1.0, "away_mult": 1.0, "applied": 0.0}

    n = float(h2h.total_matches)
    # Win-edge and goal-ratio signals in [-1..+1]
    win_edge = (h2h.home_wins - h2h.away_wins) / n
    h2h_lam = (h2h.home_goals_total + 1.0) / (n + 1.0)
    h2h_mu = (h2h.away_goals_total + 1.0) / (n + 1.0)

    blended_lam = (1.0 - weight) * lam + weight * (h2h_lam * (1.0 + 0.15 * win_edge))
    blended_mu = (1.0 - weight) * mu + weight * (h2h_mu * (1.0 - 0.15 * win_edge))

    h_mult = max(0.88, min(1.12, blended_lam / max(1e-4, lam)))
    a_mult = max(0.88, min(1.12, blended_mu / max(1e-4, mu)))
    return lam * h_mult, mu * a_mult, {"home_mult": round(h_mult, 3), "away_mult": round(a_mult, 3), "applied": weight}


@dataclass
class DixonColesParams:
    teams: list[str]
    attack: dict[str, float]
    defense: dict[str, float]
    home_adv: float
    rho: float
    xi: float
    matches_used: int

    def expected_goals(self, home_team: str, away_team: str) -> tuple[float, float]:
        a_h = self.attack.get(home_team, 0.0)
        d_h = self.defense.get(home_team, 0.0)
        a_a = self.attack.get(away_team, 0.0)
        d_a = self.defense.get(away_team, 0.0)
        lam = math.exp(max(-2.5, min(2.5, a_h + d_a + self.home_adv)))
        mu = math.exp(max(-2.5, min(2.5, a_a + d_h)))
        return lam, mu


def fit_dixon_coles(
    matches: list[MatchRecord],
    ref_date_utc: datetime | None = None,
    xi: float = DIXON_COLES_XI,
) -> DixonColesParams:
    finished = [m for m in matches if m.status == "finished" and m.home_goals_90m is not None and m.away_goals_90m is not None]
    teams = sorted({m.home_team for m in finished} | {m.away_team for m in finished})
    n_t = len(teams)
    if n_t < 2 or len(finished) < 10:
        return DixonColesParams(
            teams=teams,
            attack={t: 0.0 for t in teams},
            defense={t: 0.0 for t in teams},
            home_adv=0.25,
            rho=-0.05,
            xi=xi,
            matches_used=len(finished),
        )

    t_idx = {t: i for i, t in enumerate(teams)}
    ref = ref_date_utc or max(datetime.fromisoformat(m.kickoff_utc.replace("Z", "+00:00")) for m in finished)

    h_i = np.array([t_idx[m.home_team] for m in finished], dtype=np.int64)
    a_i = np.array([t_idx[m.away_team] for m in finished], dtype=np.int64)
    hg = np.array([int(m.home_goals_90m) for m in finished], dtype=np.int64)
    ag = np.array([int(m.away_goals_90m) for m in finished], dtype=np.int64)
    days_ago = np.array(
        [max(0.0, (ref - datetime.fromisoformat(m.kickoff_utc.replace("Z", "+00:00"))).total_seconds() / 86400.0) for m in finished],
        dtype=np.float64,
    )
    weights = np.exp(-xi * (days_ago / 3.5))

    def unpack(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
        att_part = theta[: n_t - 1]
        att = np.append(att_part, -np.sum(att_part))
        dfn = theta[n_t - 1 : 2 * n_t - 1]
        return att, dfn, float(theta[-2]), float(theta[-1])

    l2_reg = 0.02

    def neg_log_lik(theta: np.ndarray) -> float:
        att, dfn, h_adv, rho = unpack(theta)
        eta_h = np.clip(att[h_i] + dfn[a_i] + h_adv, -3.5, 3.5)
        eta_a = np.clip(att[a_i] + dfn[h_i], -3.5, 3.5)
        lam = np.exp(eta_h)
        mu = np.exp(eta_a)
        ll = hg * eta_h - lam + ag * eta_a - mu
        tau = np.ones_like(lam)
        m00 = (hg == 0) & (ag == 0)
        m01 = (hg == 0) & (ag == 1)
        m10 = (hg == 1) & (ag == 0)
        m11 = (hg == 1) & (ag == 1)
        tau[m00] = 1.0 - lam[m00] * mu[m00] * rho
        tau[m01] = 1.0 + lam[m01] * rho
        tau[m10] = 1.0 + mu[m10] * rho
        tau[m11] = 1.0 - rho
        if np.any(tau <= 1e-6):
            return 1e12
        ll += np.log(tau)
        reg = l2_reg * (float(np.sum(att ** 2)) + float(np.sum(dfn ** 2))) + 0.05 * ((rho + 0.05) ** 2)
        return -float(np.sum(weights * ll)) + reg

    avg_goals = max(0.3, float(np.mean(np.concatenate([hg, ag]))))
    x0 = np.zeros(2 * n_t + 1, dtype=np.float64)
    x0[n_t - 1 : 2 * n_t - 1] = math.log(avg_goals)
    x0[-2] = 0.25
    x0[-1] = -0.05
    bounds = [(-2.0, 2.0)] * (2 * n_t - 1) + [(-0.5, 1.0), (-0.40, 0.35)]
    res = minimize(neg_log_lik, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 250})
    att, dfn, h_adv, rho = unpack(res.x)

    return DixonColesParams(
        teams=teams,
        attack={t: round(float(att[i]), 4) for i, t in enumerate(teams)},
        defense={t: round(float(dfn[i]), 4) for i, t in enumerate(teams)},
        home_adv=round(h_adv, 4),
        rho=round(rho, 4),
        xi=xi,
        matches_used=len(finished),
    )


def compute_elo_ratings(
    matches: list[MatchRecord],
    k_base: float = ELO_K_CLUB,
    home_adv: float = ELO_HOME_ADVANTAGE,
) -> tuple[dict[str, float], dict[str, list[float]]]:
    finished = sorted(
        [m for m in matches if m.status == "finished" and m.home_goals_90m is not None and m.away_goals_90m is not None],
        key=lambda m: m.kickoff_utc,
    )
    ratings: dict[str, float] = {}
    history: dict[str, list[float]] = defaultdict(list)
    first_season = finished[0].season if finished else None

    for m in finished:
        for team in (m.home_team, m.away_team):
            if team not in ratings:
                if m.season == first_season or len(ratings) < 6:
                    ratings[team] = ELO_BASE
                else:
                    prev_vals = sorted(ratings.values())
                    q25 = prev_vals[max(0, len(prev_vals) // 4)]
                    ratings[team] = min(ELO_PROMOTED_INIT, q25)

        r_h, r_a = ratings[m.home_team], ratings[m.away_team]
        dr = (r_h + home_adv) - r_a
        w_e_home = 1.0 / (1.0 + 10.0 ** (-dr / 400.0))
        w_h, _, _ = resolve_90m_outcome(int(m.home_goals_90m), int(m.away_goals_90m), m.penalties_winner)
        margin = abs(int(m.home_goals_90m) - int(m.away_goals_90m))
        g_mult = 1.0 if margin <= 1 else (1.5 if margin == 2 else (1.75 if margin == 3 else 1.75 + (margin - 3) / 8.0))
        delta = k_base * g_mult * (w_h - w_e_home)
        ratings[m.home_team] = r_h + delta
        ratings[m.away_team] = r_a - delta
        history[m.home_team].append(round(ratings[m.home_team], 1))
        history[m.away_team].append(round(ratings[m.away_team], 1))

    return {k: round(v, 1) for k, v in ratings.items()}, dict(history)


def compute_team_tactical_profile(
    matches: list[MatchRecord],
    team: str,
    ref_date_utc: datetime,
    recent_window: int = 10,
) -> dict[str, Any]:
    """Compute real current-season performance averages (never emits fake 50% when stats are missing)."""
    team_matches = sorted(
        [m for m in matches if m.status == "finished" and team in (m.home_team, m.away_team)],
        key=lambda m: m.kickoff_utc,
    )
    if not team_matches:
        return {"team": team, "matches_total": 0, "rest_days": None, "congestion_alert": False}

    recent = team_matches[-recent_window:]
    last_dt = datetime.fromisoformat(team_matches[-1].kickoff_utc.replace("Z", "+00:00"))
    rest_days = round(max(0.0, (ref_date_utc - last_dt).total_seconds() / 86400.0), 1)

    gf_list, ga_list = [], []
    poss_list: list[float] = []
    shots_for_list: list[int] = []
    shots_ag_list: list[int] = []
    sot_for_list: list[int] = []
    corners_for_list: list[int] = []
    corners_ag_list: list[int] = []
    fouls_list: list[int] = []
    cards_list: list[int] = []
    home_pts = home_n = away_pts = away_n = 0
    form_badges: list[str] = []
    field_tilt_list: list[float] = []

    for m in recent:
        is_home = m.home_team == team
        gf = int(m.home_goals_90m if is_home else m.away_goals_90m)
        ga = int(m.away_goals_90m if is_home else m.home_goals_90m)
        gf_list.append(gf)
        ga_list.append(ga)
        w = 3 if gf > ga else (1 if gf == ga else 0)
        form_badges.append("W" if gf > ga else ("D" if gf == ga else "L"))
        if is_home:
            home_pts += w
            home_n += 1
        else:
            away_pts += w
            away_n += 1

        poss = m.home_possession if is_home else m.away_possession
        if poss is not None:
            poss_list.append(float(poss))
        sf = m.home_shots if is_home else m.away_shots
        sa = m.away_shots if is_home else m.home_shots
        if sf is not None:
            shots_for_list.append(sf)
        if sa is not None:
            shots_ag_list.append(sa)
        sotf = m.home_sot if is_home else m.away_sot
        if sotf is not None:
            sot_for_list.append(sotf)
        cf = m.home_corners if is_home else m.away_corners
        ca = m.away_corners if is_home else m.home_corners
        if cf is not None:
            corners_for_list.append(cf)
        if ca is not None:
            corners_ag_list.append(ca)
        if sf is not None and sa is not None and cf is not None and ca is not None:
            den = sf + cf + sa + ca
            if den > 0:
                field_tilt_list.append(100.0 * (sf + cf) / den)
        ff = m.home_fouls if is_home else m.away_fouls
        if ff is not None:
            fouls_list.append(ff)
        yf = m.home_yellow if is_home else m.away_yellow
        rf = m.home_red if is_home else m.away_red
        if yf is not None or rf is not None:
            cards_list.append((yf or 0) + 2 * (rf or 0))

    avg_sf = round(float(np.mean(shots_for_list)), 1) if shots_for_list else None
    avg_sa = round(float(np.mean(shots_ag_list)), 1) if shots_ag_list else None
    avg_sot = round(float(np.mean(sot_for_list)), 1) if sot_for_list else None
    avg_poss = round(float(np.mean(poss_list)), 1) if poss_list else None
    avg_cf = round(float(np.mean(corners_for_list)), 1) if corners_for_list else None
    tilt = round(float(np.mean(field_tilt_list)), 1) if field_tilt_list else None

    return {
        "team": team,
        "matches_total": len(team_matches),
        "recent_window": len(recent),
        "last_match_date": team_matches[-1].kickoff_utc[:10],
        "form": form_badges,
        "gf_per_game": round(float(np.mean(gf_list)), 2),
        "ga_per_game": round(float(np.mean(ga_list)), 2),
        "ppg_home_recent": round(home_pts / home_n, 2) if home_n else None,
        "ppg_away_recent": round(away_pts / away_n, 2) if away_n else None,
        "possession_avg_pct": avg_poss,
        "shots_for_pg": avg_sf,
        "shots_against_pg": avg_sa,
        "sot_for_pg": avg_sot,
        "corners_for_pg": avg_cf,
        "field_tilt_proxy_pooled_pct": tilt,
        "fouls_pg": round(float(np.mean(fouls_list)), 1) if fouls_list else None,
        "card_index_pg": round(float(np.mean(cards_list)), 2) if cards_list else None,
        "rest_days": rest_days,
        "congestion_alert": rest_days < 3.5,
    }


def extract_key_players(players: list[PlayerStatRecord], limit: int = 3) -> list[dict[str, Any]]:
    """Highlight top active contributors this season (goals, assists, shots on target, starts)."""
    ranked = sorted(
        [p for p in players if p.appearances > 0],
        key=lambda p: (p.goals * 3.0 + p.assists * 2.0 + p.shots_on_target * 0.35 + p.starts * 0.25),
        reverse=True,
    )
    out: list[dict[str, Any]] = []
    for p in ranked[:limit]:
        summary_parts = []
        if p.goals:
            summary_parts.append(f"{p.goals} gol")
        if p.assists:
            summary_parts.append(f"{p.assists} assist")
        if not summary_parts and p.saves:
            summary_parts.append(f"{p.saves} penyelamatan")
        if not summary_parts:
            summary_parts.append(f"{p.starts} inti")
        out.append(
            {
                "name": p.name,
                "position": p.position,
                "appearances": p.appearances,
                "starts": p.starts,
                "goals": p.goals,
                "assists": p.assists,
                "summary": f"{', '.join(summary_parts)} ({p.appearances} laga)",
            }
        )
    return out


def backtest_prematch_models(matches: list[MatchRecord]) -> dict[str, Any]:
    finished = sorted(
        [m for m in matches if m.status == "finished" and m.home_goals_90m is not None and m.away_goals_90m is not None],
        key=lambda m: m.kickoff_utc,
    )
    if len(finished) < 60:
        return {"status": "insufficient_history", "rows": len(finished)}
    train, test = chronological_split(finished, train_ratio=0.8)
    dc = fit_dixon_coles(train)
    probs, outcomes = [], []
    for m in test:
        lam, mu = dc.expected_goals(m.home_team, m.away_team)
        s = summarize_score_matrix(score_matrix_dc(lam, mu, dc.rho))
        probs.append([s["p_home"], s["p_draw"], s["p_away"]])
        outcomes.append(0 if m.home_goals_90m > m.away_goals_90m else (1 if m.home_goals_90m == m.away_goals_90m else 2))
    p_arr, y_arr = np.asarray(probs), np.asarray(outcomes)
    return {
        "status": "ok",
        "train_matches": len(train),
        "test_matches": len(test),
        "rps": round(ranked_probability_score(p_arr, y_arr), 4),
        "ece": round(expected_calibration_error(p_arr, y_arr), 4),
        "log_loss": round(log_loss_multiclass(p_arr, y_arr), 4),
    }


POSITION_PEAK_AGE: dict[str, float] = {
    "W": 24.8,
    "FW": 25.2,
    "MF": 26.2,
    "FB": 25.8,
    "CB": 27.6,
    "GK": 29.0,
}


def aging_curve_index(age: float, position: str) -> dict[str, Any]:
    peak = POSITION_PEAK_AGE.get(position, 26.0)
    diff = age - peak
    slope_old = 0.14 if position in {"CB", "GK"} else 0.22
    curve = max(72.0, min(102.0, 101.0 - (0.24 if diff < 0 else slope_old) * (diff ** 2)))
    half_width = min(14.0, 7.0 + max(0.0, 22.0 - age) * 1.1 + max(0.0, age - 28.0) * 1.2)
    cohort = "18-22" if age < 23 else ("23-27" if age < 28 else ("28-32" if age < 32 else "32+"))
    phase = "Rising" if age < peak - 1.5 else ("Prime" if age <= peak + 1.5 else "Experienced / Physical Decline")
    return {
        "cohort": cohort,
        "peak_age": peak,
        "index_mean": round(curve, 1),
        "index_low": round(max(60.0, curve - half_width), 1),
        "index_high": round(min(115.0, curve + half_width), 1),
        "phase": phase,
    }


def enrich_players_with_aging(players: list[PlayerStatRecord]) -> list[dict[str, Any]]:
    enriched: list[dict[str, Any]] = []
    for p in players:
        age = p.age_exact if p.age_exact is not None else 25.5
        curve = aging_curve_index(age, p.position)
        enriched.append({**p.model_dump(), "aging_curve": curve})
    return enriched


def build_prematch_snapshot(
    matches: list[MatchRecord],
    league_code: str,
    home_team: str,
    away_team: str,
    match_date_utc: datetime,
    round_type: str = "league",
    home_players: list[PlayerStatRecord] | None = None,
    away_players: list[PlayerStatRecord] | None = None,
    standings: dict[str, Any] | None = None,
    h2h: HeadToHeadSummary | None = None,
    season_label: str = "",
    season_mode: str = "current_season_pure",
    model_provider: str = "espn_live_api",
    fetched_at_wib: str = "",
    bound_event_id: str | None = None,
) -> dict[str, Any]:
    dc = fit_dixon_coles(matches, ref_date_utc=match_date_utc)
    lam_raw, mu_raw = dc.expected_goals(home_team, away_team)
    lam_adj, mu_adj, h2h_meta = apply_h2h_adjustment(lam_raw, mu_raw, h2h, weight=H2H_PRIOR_WEIGHT)
    mat = score_matrix_dc(lam_adj, mu_adj, dc.rho)
    probs = summarize_score_matrix(mat)

    elo_map, _ = compute_elo_ratings(matches)
    elo_h = elo_map.get(home_team, ELO_BASE)
    elo_a = elo_map.get(away_team, ELO_BASE)
    elo_dr = (elo_h + ELO_HOME_ADVANTAGE) - elo_a
    elo_win_exp = 1.0 / (1.0 + 10.0 ** (-elo_dr / 400.0))

    h_prof = compute_team_tactical_profile(matches, home_team, match_date_utc)
    a_prof = compute_team_tactical_profile(matches, away_team, match_date_utc)
    hp = home_players or []
    ap = away_players or []

    return {
        "league_code": league_code,
        "season_label": season_label,
        "season_mode": season_mode,
        "model_provider": model_provider,
        "fetched_at_wib": fetched_at_wib,
        "bound_event_id": bound_event_id,
        "round_type": round_type,
        "match_date_utc": match_date_utc.isoformat(),
        "home_team": home_team,
        "away_team": away_team,
        "standings": standings or {"home": None, "away": None},
        "h2h": h2h.model_dump() if h2h else HeadToHeadSummary().model_dump(),
        "h2h_adjustment": h2h_meta,
        "dixon_coles": {
            "lambda_home": round(lam_adj, 4),
            "mu_away": round(mu_adj, 4),
            "lambda_raw": round(lam_raw, 4),
            "mu_raw": round(mu_raw, 4),
            "home_adv_mult": round(math.exp(dc.home_adv), 3),
            "rho": dc.rho,
            "xi": dc.xi,
            "matches_used": dc.matches_used,
            **probs,
        },
        "elo": {
            "home": elo_h,
            "away": elo_a,
            "diff_with_home_adv": round(elo_dr, 1),
            "expected_score_home": round(elo_win_exp, 4),
        },
        "tactical_profiles": {"home": h_prof, "away": a_prof},
        "key_players": {
            "home": extract_key_players(hp, limit=3),
            "away": extract_key_players(ap, limit=3),
        },
        "players": {
            "home": enrich_players_with_aging(hp),
            "away": enrich_players_with_aging(ap),
        },
        "backtest": backtest_prematch_models(matches),
    }
