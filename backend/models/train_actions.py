"""Offline one-time trainer building xT, freeze-frame xG, Polar-cone xPass, and ActionPolicy from StatsBomb Open Data."""

from __future__ import annotations

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

from backend.data.adapters import StatsBombOpenLoader
from backend.models.actions import fit_xt_grid, pass_features, policy_features, shot_features
from backend.models.evaluation import brier_score, chronological_split
from config import ACTIONS_BUNDLE_PATH


def train_and_save(max_matches: int = 24) -> dict:
    print(f"[StatsBomb Trainer] Fetching up to {max_matches} StatsBomb Open Data matches (cached locally)...")
    loader = StatsBombOpenLoader()
    actions, shots, passes, rep = loader.fetch_matches_events(max_matches=max_matches)
    print(f"[StatsBomb Trainer] Loaded report: {rep}")
    if len(actions) < 1000 or len(shots) < 80 or len(passes) < 500:
        raise RuntimeError(f"Insufficient StatsBomb data fetched: {rep}")

    # 1. Fit Karun Singh 16x12 xT grid
    xt_grid = fit_xt_grid(actions, iterations=8)

    # 2. Train Freeze-Frame Open-Play xG (XGBoost, chronological split)
    sh_train, sh_test = chronological_split(shots, train_ratio=0.8)
    X_sh_tr = np.vstack(
        [
            shot_features(s["sx"], s["sy"], s["defenders"], s["gk_pos"], s["is_head"], s["under_pressure"], s["one_on_one"])
            for s in sh_train
        ]
    )
    y_sh_tr = np.array([s["is_goal"] for s in sh_train], dtype=np.int32)
    X_sh_te = np.vstack(
        [
            shot_features(s["sx"], s["sy"], s["defenders"], s["gk_pos"], s["is_head"], s["under_pressure"], s["one_on_one"])
            for s in sh_test
        ]
    )
    y_sh_te = np.array([s["is_goal"] for s in sh_test], dtype=np.int32)

    xg_model = XGBClassifier(
        n_estimators=140,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        eval_metric="logloss",
        random_state=42,
        n_jobs=4,
    )
    xg_model.fit(X_sh_tr, y_sh_tr)
    p_sh_te = xg_model.predict_proba(X_sh_te)[:, 1]
    xg_brier = brier_score(p_sh_te, y_sh_te)
    xg_auc = float(roc_auc_score(y_sh_te, p_sh_te)) if len(set(y_sh_te)) > 1 else 0.5

    # 3. Train Polar-Cone xPass (XGBoost, chronological split)
    # Cap pass rows for fast training while keeping chronological split intact
    passes_sub = passes[-25000:] if len(passes) > 25000 else passes
    pa_train, pa_test = chronological_split(passes_sub, train_ratio=0.8)
    X_pa_tr = np.vstack(
        [
            pass_features(p["sx"], p["sy"], p["ex"], p["ey"], p["defenders"], p["under_pressure"], p["is_cross"], p["is_head"])[0]
            for p in pa_train
        ]
    )
    y_pa_tr = np.array([p["success"] for p in pa_train], dtype=np.int32)
    X_pa_te = np.vstack(
        [
            pass_features(p["sx"], p["sy"], p["ex"], p["ey"], p["defenders"], p["under_pressure"], p["is_cross"], p["is_head"])[0]
            for p in pa_test
        ]
    )
    y_pa_te = np.array([p["success"] for p in pa_test], dtype=np.int32)

    xpass_model = XGBClassifier(
        n_estimators=160,
        max_depth=4,
        learning_rate=0.06,
        subsample=0.85,
        colsample_bytree=0.85,
        eval_metric="logloss",
        random_state=42,
        n_jobs=4,
    )
    xpass_model.fit(X_pa_tr, y_pa_tr)
    p_pa_te = xpass_model.predict_proba(X_pa_te)[:, 1]
    xp_brier = brier_score(p_pa_te, y_pa_te)
    xp_auc = float(roc_auc_score(y_pa_te, p_pa_te)) if len(set(y_pa_te)) > 1 else 0.5

    # 4. Train Stage A Action Policy classifier: P(pass | shot | dribble)
    act_rows = [a for a in actions if a.action_type in {"pass", "cross", "shot", "dribble"}]
    act_rows = act_rows[-60000:] if len(act_rows) > 60000 else act_rows
    X_pol = np.vstack([policy_features(a.start_x, a.start_y, [], 3) for a in act_rows])
    y_pol = np.array(["pass" if a.action_type == "cross" else a.action_type for a in act_rows])
    policy_model = LogisticRegression(max_iter=400, l1_ratio=0.0, alpha=1.25)
    policy_model.fit(X_pol, y_pol)

    metrics = {
        "status": "statsbomb_trained",
        "matches_loaded": rep["matches_loaded"],
        "xg_shots_train": len(sh_train),
        "xg_brier": round(xg_brier, 4),
        "xg_auroc": round(xg_auc, 4),
        "xpass_train": len(pa_train),
        "xpass_brier": round(xp_brier, 4),
        "xpass_auroc": round(xp_auc, 4),
        "xt_max": round(float(np.max(xt_grid)), 4),
    }
    bundle = {
        "xt_grid": xt_grid,
        "xg_model": xg_model,
        "xpass_model": xpass_model,
        "policy_model": policy_model,
        "metrics": metrics,
    }
    ACTIONS_BUNDLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, ACTIONS_BUNDLE_PATH)
    print(f"[StatsBomb Trainer] Saved {ACTIONS_BUNDLE_PATH} | Metrics: {metrics}")
    return metrics


if __name__ == "__main__":
    train_and_save()
