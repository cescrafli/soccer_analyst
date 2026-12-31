"""Lightweight SQLite store strictly for local camera calibration profiles (match data is 100% live API)."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import DB_PATH


class Database:
    """Keeps camera calibration profiles persisted locally while purging legacy stale match caches."""

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS calibration_profiles (
                    profile_id TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                DROP TABLE IF EXISTS matches_history;
                DROP TABLE IF EXISTS players_cache;
                DROP TABLE IF EXISTS prematch_snapshots;
                DROP TABLE IF EXISTS live_sessions;
                """
            )

    def save_calibration(self, profile_id: str, payload: dict[str, Any]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO calibration_profiles (profile_id, payload_json, updated_at)
                VALUES (?,?,?)
                ON CONFLICT(profile_id) DO UPDATE SET
                    payload_json=excluded.payload_json,
                    updated_at=excluded.updated_at
                """,
                (profile_id, json.dumps(payload), now),
            )

    def get_calibration(self, profile_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM calibration_profiles WHERE profile_id = ?",
                (profile_id,),
            ).fetchone()
        return json.loads(row["payload_json"]) if row else None
