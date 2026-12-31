"""In-Play Stochastic Poisson Bayesian Win Probability Updater (KDD 2021 / arXiv:1906.05029 inspired)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.stats import poisson

from backend.models.prematch import clamp_rho, dixon_coles_tau


class BayesianInPlayUpdater:
    """
    Models remaining future goals for Home and Away as independent Poisson processes
    whose intensities evolve smoothly from the pre-match Dixon-Coles/Elo prior.
    Phase-sensitive weights:
      - Kickoff / early H1: pre-match prior dominates
      - Red cards: immediate multiplicative penalty on penalized team & boost to opponent
      - H2: accumulated live xT / Field Tilt / box threat gains stronger influence
      - Final 10%: current score differential naturally dominates as remaining time -> 0
    """

    def __init__(
        self,
        prior_lambda_home: float = 1.45,
        prior_mu_away: float = 1.15,
        rho: float = -0.06,
        round_type: str = "league",
    ) -> None:
        self.reset(prior_lambda_home, prior_mu_away, rho, round_type)

    def reset(
        self,
        prior_lambda_home: float = 1.45,
        prior_mu_away: float = 1.15,
        rho: float = -0.06,
        round_type: str = "league",
    ) -> None:
        self.prior_lam = max(0.25, float(prior_lambda_home))
        self.prior_mu = max(0.25, float(prior_mu_away))
        self.rho = float(rho)
        self.round_type = round_type
        self.minute: float = 0.0
        self.home_goals: int = 0
        self.away_goals: int = 0
        self.home_red: int = 0
        self.away_red: int = 0
        self.home_yellow: int = 0
        self.away_yellow: int = 0
        self.history: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []

    def set_prior(self, lam: float, mu: float, rho: float = -0.06, round_type: str = "league") -> None:
        self.prior_lam = max(0.25, float(lam))
        self.prior_mu = max(0.25, float(mu))
        self.rho = float(rho)
        self.round_type = round_type

    def record_event(self, label: str, team: str, minute: float | None = None) -> None:
        m = self.minute if minute is None else minute
        self.events.append({"minute": round(m, 1), "team": team, "label": label})

    def compute(
        self,
        minute: float,
        xt_home: float = 0.0,
        xt_away: float = 0.0,
        field_tilt_home_pct: float = 50.0,
        box_entries_home: int = 0,
        box_entries_away: int = 0,
        include_history: bool = False,
    ) -> dict[str, Any]:
        self.minute = max(0.0, min(120.0, float(minute)))
        total_reg = 90.0
        frac_elapsed = min(1.0, self.minute / total_reg)
        rem_frac = max(0.0, (total_reg - self.minute) / total_reg)

        # In-play Bayesian evidence strength ramps up during H2 as sample size grows
        h2_weight = 0.25 + 0.55 * min(1.0, max(0.0, (self.minute - 15.0) / 55.0))
        xt_diff = xt_home - xt_away
        tilt_diff = (field_tilt_home_pct - 50.0) / 50.0
        box_diff = (box_entries_home - box_entries_away) / max(4.0, box_entries_home + box_entries_away)

        # Log-rate Bayesian update from live signals (bounded to prevent noisy spikes)
        signal_h = np.clip(0.45 * xt_diff + 0.22 * tilt_diff + 0.18 * box_diff, -0.55, 0.55) * h2_weight
        lam_adj = self.prior_lam * math.exp(float(signal_h))
        mu_adj = self.prior_mu * math.exp(float(-signal_h))

        # Red card structural multiplier (literature: sharp drop for down-to-10 team & rise for opponent)
        if self.home_red > 0:
            lam_adj *= (0.64 ** self.home_red)
            mu_adj *= (1.26 ** self.home_red)
        if self.away_red > 0:
            mu_adj *= (0.64 ** self.away_red)
            lam_adj *= (1.26 ** self.away_red)

        # Subtle game-state tempo effect (leading team marginally lowers tempo, trailing pushes slightly)
        diff = self.home_goals - self.away_goals
        if diff >= 1:
            lam_adj *= 0.94
            mu_adj *= 1.05
        elif diff <= -1:
            lam_adj *= 1.05
            mu_adj *= 0.94

        lam_rem = max(0.002, lam_adj * rem_frac)
        mu_rem = max(0.002, mu_adj * rem_frac)

        # Remaining-goal exact 9x9 distribution with Dixon-Coles adjustment early on
        max_g = 7
        g = np.arange(max_g + 1)
        ph = poisson.pmf(g, lam_rem)
        pa = poisson.pmf(g, mu_rem)
        mat = np.outer(ph, pa)
        # Apply tau only proportionally to remaining time so end-of-match converges cleanly
        rho_eff = clamp_rho(self.rho * rem_frac, lam_rem, mu_rem)
        for x in (0, 1):
            for y in (0, 1):
                mat[x, y] *= max(0.0, dixon_coles_tau(x, y, lam_rem, mu_rem, rho_eff))
        s = float(mat.sum())
        if s > 0:
            mat /= s

        # Project remaining goals onto current scoreline
        p_home_win = p_draw = p_away_win = 0.0
        for gh in range(max_g + 1):
            for ga in range(max_g + 1):
                prob = float(mat[gh, ga])
                final_diff = (self.home_goals + gh) - (self.away_goals + ga)
                if final_diff > 0:
                    p_home_win += prob
                elif final_diff == 0:
                    p_draw += prob
                else:
                    p_away_win += prob

        # Extra Time projection for tied knockout matches (with ~12% physical fatigue drop)
        knockout_advance_home = None
        if self.round_type == "knockout":
            et_rem = (30.0 / 90.0) if self.minute <= 90.0 else max(0.0, (120.0 - self.minute) / 90.0)
            et_lam = max(0.002, lam_adj * et_rem * 0.88)
            et_mu = max(0.002, mu_adj * et_rem * 0.88)
            et_h = poisson.pmf(np.arange(5), et_lam)
            et_a = poisson.pmf(np.arange(5), et_mu)
            et_mat = np.outer(et_h, et_a)
            et_mat /= np.maximum(1e-9, et_mat.sum())
            p_et_hw = float(np.tril(et_mat, k=-1).sum())
            p_et_d = float(np.trace(et_mat))
            knockout_advance_home = round(p_home_win + p_draw * (p_et_hw + 0.5 * p_et_d), 4)

        phase_label = (
            "Kick-Off / Prior Dominates"
            if frac_elapsed < 0.15
            else "H1 (Cards & Duels)"
            if frac_elapsed < 0.50
            else "H2 (xT & Pressure)"
            if frac_elapsed < 0.90
            else "Endgame (Score Diff Dominates)"
        )

        point = {
            "minute": round(self.minute, 1),
            "p_home": round(p_home_win, 4),
            "p_draw": round(p_draw, 4),
            "p_away": round(p_away_win, 4),
            "lam_rem": round(lam_rem, 3),
            "mu_rem": round(mu_rem, 3),
            "home_goals": self.home_goals,
            "away_goals": self.away_goals,
            "home_red": self.home_red,
            "away_red": self.away_red,
            "phase": phase_label,
            "knockout_advance_home": knockout_advance_home,
        }
        if include_history:
            if not self.history or abs(self.minute - self.history[-1]["minute"]) >= 0.4 or self.history[-1]["home_goals"] != self.home_goals or self.history[-1]["away_goals"] != self.away_goals:
                self.history.append(point)
                if len(self.history) > 260:
                    self.history = self.history[-260:]
        return {**point, "history": self.history[-120:], "events": self.events[-20:]}
