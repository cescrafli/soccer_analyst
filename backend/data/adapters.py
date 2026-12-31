"""100% live zero-cache ESPN Soccer API client (teams, standings, boxscores, rosters, H2H, 8s live ticks) + StatsBomb trainer loader."""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx

from backend.data.schema import (
    CanonicalAction,
    CoordinateSystem,
    HeadToHeadMatch,
    HeadToHeadSummary,
    LiveFixtureItem,
    MatchRecord,
    PlayerStatRecord,
    TeamStandingRecord,
    WIB_TZ,
    exact_age_years,
    to_spadl_coords,
    to_utc_and_wib,
    validate_match_records,
)
from config import (
    DATA_DIR,
    EARLY_SEASON_MIN_TEAM_MATCHES,
    H2H_LOOKBACK_SEASONS,
    LEAGUE_CATALOG,
    OPENFOOT_API_KEY,
)

# Common cross-provider team aliases for consistent naming
TEAM_ALIASES: dict[str, str] = {
    "man united": "Manchester United",
    "manchester united fc": "Manchester United",
    "man city": "Manchester City",
    "manchester city fc": "Manchester City",
    "nottm forest": "Nottingham Forest",
    "nott'm forest": "Nottingham Forest",
    "nottingham forest fc": "Nottingham Forest",
    "wolves": "Wolverhampton Wanderers",
    "wolverhampton": "Wolverhampton Wanderers",
    "spurs": "Tottenham Hotspur",
    "tottenham": "Tottenham Hotspur",
    "west ham": "West Ham United",
    "newcastle": "Newcastle United",
    "brighton": "Brighton & Hove Albion",
    "brighton and hove albion": "Brighton & Hove Albion",
    "afc bournemouth": "Bournemouth",
    "ath madrid": "Atletico Madrid",
    "atletico de madrid": "Atletico Madrid",
    "atlético madrid": "Atletico Madrid",
    "ath bilbao": "Athletic Club",
    "athletic bilbao": "Athletic Club",
    "barca": "Barcelona",
    "fc barcelona": "Barcelona",
    "real madrid cf": "Real Madrid",
    "inter": "Inter Milan",
    "internazionale": "Inter Milan",
    "bayern munich": "Bayern Munich",
    "fc bayern munchen": "Bayern Munich",
    "fc bayern münchen": "Bayern Munich",
    "dortmund": "Borussia Dortmund",
    "ein frankfurt": "Eintracht Frankfurt",
    "leverkusen": "Bayer Leverkusen",
    "bayer 04 leverkusen": "Bayer Leverkusen",
    "psg": "Paris Saint-Germain",
    "paris sg": "Paris Saint-Germain",
    "paris saint germain": "Paris Saint-Germain",
    "marseille": "Olympique Marseille",
    "lyon": "Olympique Lyon",
}


def canonicalize_team_name(name: str) -> str:
    raw = re.sub(r"\s+", " ", (name or "").strip())
    key = raw.lower()
    if key in TEAM_ALIASES:
        return TEAM_ALIASES[key]
    cleaned = re.sub(r"\b(FC|AFC|CF|SC|AC|AS|SV|VfB|VfL|UD|CD|SD|SS|US)\b", "", raw, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" -.")
    return TEAM_ALIASES.get(cleaned.lower(), cleaned or raw)


def _normalize_position(pos_raw: str | None) -> str:
    p = (pos_raw or "").strip().upper()
    if p in {"G", "GK", "GOALKEEPER"}:
        return "GK"
    if p in {"D", "DF", "DEFENDER", "CB"}:
        return "CB"
    if p in {"RB", "LB", "RWB", "LWB", "FB"}:
        return "FB"
    if p in {"W", "LW", "RW", "WINGER"}:
        return "W"
    if p in {"F", "FW", "ST", "CF", "FORWARD", "ATTACKER"}:
        return "FW"
    return "MF"


def _safe_int(val: Any) -> int | None:
    if val is None or val == "":
        return None
    if isinstance(val, dict):
        val = val.get("value") if val.get("value") is not None else val.get("displayValue")
    try:
        return int(round(float(val)))
    except (ValueError, TypeError):
        return None


def _safe_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    if isinstance(val, dict):
        val = val.get("value") if val.get("value") is not None else val.get("displayValue")
    try:
        return float(str(val).replace("%", "").strip())
    except (ValueError, TypeError):
        return None


def _parse_clock_minutes(display_clock: str, status_state: str = "") -> float:
    txt = (display_clock or "").strip().upper()
    if status_state == "halftime" or txt == "HT":
        return 45.0
    if status_state == "finished" or txt == "FT":
        return 90.0
    m = re.search(r"(\d{1,3})\s*\+\s*(\d{1,2})", txt)
    if m:
        return float(int(m.group(1)) + int(m.group(2)))
    m2 = re.search(r"(\d{1,3})\s*[:.]\s*(\d{2})", txt)
    if m2:
        return round(int(m2.group(1)) + int(m2.group(2)) / 60.0, 2)
    m3 = re.search(r"(\d{1,3})", txt)
    if m3:
        return float(int(m3.group(1)))
    return 0.0


def _extract_stat_map(stats_list: list[dict[str, Any]] | None) -> dict[str, float]:
    out: dict[str, float] = {}
    for item in stats_list or []:
        name = item.get("name")
        val = _safe_float(item.get("displayValue") if item.get("displayValue") is not None else item.get("value"))
        if name and val is not None:
            out[name] = val
    return out


class EspnLiveSoccerClient:
    """
    Stateless zero-cache live client over ESPN's public Soccer JSON endpoints.
    Always hits the live API directly so standings, rosters, fixtures, and live scores
    stay continuously up to date with zero static match freezing.
    """

    PROVIDER_ID = "espn_live_api"
    SITE_BASE = "https://site.api.espn.com/apis/site/v2/sports/soccer"
    V2_BASE = "https://site.api.espn.com/apis/v2/sports/soccer"

    def __init__(self, timeout_s: float = 12.0) -> None:
        self.timeout_s = timeout_s
        self._headers = {"User-Agent": "Mozilla/5.0 (compatible; FootballCompanion/2.0)"}

    def _get_json(self, url: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        with httpx.Client(timeout=self.timeout_s, headers=self._headers, follow_redirects=True) as client:
            resp = client.get(url, params=params)
            if resp.status_code != 200:
                return {}
            return resp.json()

    @staticmethod
    def _slug(league_code: str) -> str:
        meta = LEAGUE_CATALOG.get(league_code)
        if not meta or not meta.get("espn_slug"):
            raise ValueError(f"Unsupported competition code: {league_code}")
        return str(meta["espn_slug"])

    @staticmethod
    def _season_label_from_year(year: int) -> str:
        return f"{year}/{str((year + 1) % 100).zfill(2)}"

    def fetch_league_overview(self, league_code: str) -> dict[str, Any]:
        """Live fetch: active season year, official team list, current standings, and today/upcoming fixtures."""
        slug = self._slug(league_code)
        with ThreadPoolExecutor(max_workers=4) as ex:
            f_teams = ex.submit(self._get_json, f"{self.SITE_BASE}/{slug}/teams")
            f_stand = ex.submit(self._get_json, f"{self.V2_BASE}/{slug}/standings")
            f_sb = ex.submit(self._get_json, f"{self.SITE_BASE}/{slug}/scoreboard")
            teams_json = f_teams.result()
            stand_json = f_stand.result()
            sb_json = f_sb.result()

        # Detect live active season year from API (falls back gracefully to current calendar logic)
        now_utc = datetime.now(timezone.utc)
        season_year = now_utc.year if now_utc.month >= 7 else now_utc.year - 1
        leagues_info = sb_json.get("leagues") or []
        if leagues_info and isinstance(leagues_info[0].get("season"), dict):
            sy = _safe_int(leagues_info[0]["season"].get("year"))
            if sy:
                season_year = sy
        season_label = self._season_label_from_year(season_year)

        # Official active-season clubs only (never mixes relegated teams!)
        team_id_map: dict[str, str] = {}
        raw_teams = (
            (teams_json.get("sports") or [{}])[0]
            .get("leagues", [{}])[0]
            .get("teams", [])
        )
        for entry in raw_teams:
            t = entry.get("team") or {}
            tid = str(t.get("id") or "")
            name = canonicalize_team_name(t.get("displayName") or t.get("name") or "")
            if tid and name:
                team_id_map[name] = tid

        # Standings table
        standings: list[TeamStandingRecord] = []
        children = stand_json.get("children") or []
        for child in children:
            entries = (child.get("standings") or {}).get("entries") or []
            for e in entries:
                t = e.get("team") or {}
                tname = canonicalize_team_name(t.get("displayName") or t.get("name") or "")
                tid = str(t.get("id") or team_id_map.get(tname, ""))
                if tid and tname:
                    team_id_map[tname] = tid
                sm = _extract_stat_map(e.get("stats"))
                standings.append(
                    TeamStandingRecord(
                        league_code=league_code,
                        season=season_label,
                        team=tname,
                        team_id=tid,
                        rank=int(sm.get("rank", len(standings) + 1)),
                        played=int(sm.get("gamesPlayed", 0)),
                        wins=int(sm.get("wins", 0)),
                        draws=int(sm.get("ties", 0)),
                        losses=int(sm.get("losses", 0)),
                        gf=int(sm.get("pointsFor", 0)),
                        ga=int(sm.get("pointsAgainst", 0)),
                        gd=int(sm.get("pointDifferential", 0)),
                        points=int(sm.get("points", 0)),
                    )
                )
        standings.sort(key=lambda s: (s.rank, -s.points, -s.gd))

        # Live + upcoming fixtures: grab scoreboard now + scan next 5 days concurrently
        upcoming: list[LiveFixtureItem] = []
        seen_ids: set[str] = set()
        raw_events = list(sb_json.get("events") or [])
        day_strs = [(now_utc + timedelta(days=d)).strftime("%Y%m%d") for d in range(1, 6)]
        with ThreadPoolExecutor(max_workers=5) as ex:
            day_res = list(
                ex.map(
                    lambda ds: self._get_json(f"{self.SITE_BASE}/{slug}/scoreboard", {"dates": ds}),
                    day_strs,
                )
            )
        for dr in day_res:
            raw_events.extend(dr.get("events") or [])

        for ev in raw_events:
            eid = str(ev.get("id") or "")
            if not eid or eid in seen_ids:
                continue
            seen_ids.add(eid)
            parsed = self._parse_fixture_item(ev, league_code)
            if parsed:
                upcoming.append(parsed)

        # Sort: live first, then soonest kickoff
        order_map = {"live": 0, "halftime": 0, "scheduled": 1, "finished": 2}
        upcoming.sort(key=lambda x: (order_map.get(x.status, 2), x.kickoff_utc))

        # If next 5 days had zero matches (e.g. international break), grab upcoming fixtures from first club
        if not upcoming and team_id_map:
            sample_tid = next(iter(team_id_map.values()))
            sch = self._get_json(f"{self.SITE_BASE}/{slug}/teams/{sample_tid}/schedule", {"fixture": "true"})
            for ev in (sch.get("events") or [])[:5]:
                parsed = self._parse_fixture_item(ev, league_code)
                if parsed:
                    upcoming.append(parsed)

        teams_sorted = sorted(team_id_map.keys())
        fetched_wib = datetime.now(WIB_TZ).strftime("%H:%M:%S WIB")
        return {
            "league_code": league_code,
            "league_name": LEAGUE_CATALOG[league_code]["name"],
            "supports_knockout": bool(LEAGUE_CATALOG[league_code].get("supports_knockout")),
            "season_year": season_year,
            "season_label": season_label,
            "teams": teams_sorted,
            "team_id_map": team_id_map,
            "standings": [s.model_dump() for s in standings],
            "upcoming_fixtures": [u.model_dump() for u in upcoming[:25]],
            "fetched_at_wib": fetched_wib,
            "provider": self.PROVIDER_ID,
        }

    def _parse_fixture_item(self, ev: dict[str, Any], league_code: str) -> LiveFixtureItem | None:
        comp = (ev.get("competitions") or [{}])[0]
        comps = comp.get("competitors") or []
        if len(comps) < 2:
            return None
        home_c = next((c for c in comps if c.get("homeAway") == "home"), comps[0])
        away_c = next((c for c in comps if c.get("homeAway") == "away"), comps[1])
        st_type = (comp.get("status") or ev.get("status") or {}).get("type") or {}
        raw_state = str(st_type.get("state") or "pre").lower()
        name_st = str(st_type.get("name") or "").upper()
        if raw_state == "in":
            status = "halftime" if "HALFTIME" in name_st else "live"
        elif raw_state == "post" or st_type.get("completed"):
            status = "finished"
        else:
            status = "scheduled"

        date_s = ev.get("date") or ""
        if not date_s:
            return None
        utc_iso, wib_iso = to_utc_and_wib(date_s)
        clock = str((comp.get("status") or {}).get("displayClock") or st_type.get("shortDetail") or "")
        return LiveFixtureItem(
            event_id=str(ev.get("id") or ""),
            league_code=league_code,
            kickoff_utc=utc_iso,
            kickoff_wib=wib_iso,
            home_team=canonicalize_team_name((home_c.get("team") or {}).get("displayName", "")),
            away_team=canonicalize_team_name((away_c.get("team") or {}).get("displayName", "")),
            home_team_id=str((home_c.get("team") or {}).get("id") or ""),
            away_team_id=str((away_c.get("team") or {}).get("id") or ""),
            status=status,
            display_clock=clock,
            home_goals=_safe_int(home_c.get("score")) if status != "scheduled" else None,
            away_goals=_safe_int(away_c.get("score")) if status != "scheduled" else None,
        )

    def fetch_season_matches(
        self,
        league_code: str,
        team_id_map: dict[str, str],
        season_year: int,
    ) -> list[MatchRecord]:
        """Concurrently fetch all finished 90m matches for a given season across all league clubs."""
        slug = self._slug(league_code)
        season_label = self._season_label_from_year(season_year)
        tids = list(set(team_id_map.values()))
        if not tids:
            return []

        def fetch_one(tid: str) -> list[dict[str, Any]]:
            data = self._get_json(f"{self.SITE_BASE}/{slug}/teams/{tid}/schedule", {"season": season_year})
            return data.get("events") or []

        with ThreadPoolExecutor(max_workers=10) as ex:
            results = list(ex.map(fetch_one, tids))

        seen: set[str] = set()
        records: list[MatchRecord] = []
        for ev_list in results:
            for ev in ev_list:
                eid = str(ev.get("id") or "")
                if not eid or eid in seen:
                    continue
                comp = (ev.get("competitions") or [{}])[0]
                st_type = (comp.get("status") or {}).get("type") or {}
                if not st_type.get("completed"):
                    continue
                comps = comp.get("competitors") or []
                if len(comps) < 2:
                    continue
                hc = next((c for c in comps if c.get("homeAway") == "home"), comps[0])
                ac = next((c for c in comps if c.get("homeAway") == "away"), comps[1])
                hg = _safe_int(hc.get("score"))
                ag = _safe_int(ac.get("score"))
                if hg is None or ag is None:
                    continue
                date_s = ev.get("date") or ""
                if not date_s:
                    continue
                seen.add(eid)
                utc_iso, wib_iso = to_utc_and_wib(date_s)
                pen_winner = None
                st_detail = str(st_type.get("shortDetail") or "").upper()
                if "PEN" in st_detail and hg == ag:
                    if hc.get("winner"):
                        pen_winner = "home"
                    elif ac.get("winner"):
                        pen_winner = "away"

                records.append(
                    MatchRecord(
                        match_id=f"espn_{eid}",
                        event_id=eid,
                        provider_id=self.PROVIDER_ID,
                        league_code=league_code,
                        season=season_label,
                        kickoff_utc=utc_iso,
                        kickoff_wib=wib_iso,
                        home_team=canonicalize_team_name((hc.get("team") or {}).get("displayName", "")),
                        away_team=canonicalize_team_name((ac.get("team") or {}).get("displayName", "")),
                        home_goals_90m=hg,
                        away_goals_90m=ag,
                        round_type="knockout" if league_code == "UCL" and pen_winner else "league",
                        penalties_winner=pen_winner,
                        status="finished",
                    )
                )

        valid, _ = validate_match_records(records)
        valid.sort(key=lambda m: m.kickoff_utc)
        return valid

    def enrich_recent_boxscores(
        self,
        league_code: str,
        matches: list[MatchRecord],
        teams: list[str],
        per_team_limit: int = 6,
    ) -> list[MatchRecord]:
        """Fetch live match boxscores (possession, shots, SOT, corners, fouls, cards) for recent matches."""
        slug = self._slug(league_code)
        target_eids: set[str] = set()
        for team in teams:
            recent = [m for m in matches if team in (m.home_team, m.away_team) and m.event_id][-per_team_limit:]
            for m in recent:
                target_eids.add(str(m.event_id))

        if not target_eids:
            return matches

        def fetch_box(eid: str) -> tuple[str, dict[str, Any]]:
            return eid, self._get_json(f"{self.SITE_BASE}/{slug}/summary", {"event": eid})

        with ThreadPoolExecutor(max_workers=8) as ex:
            summaries = dict(ex.map(fetch_box, sorted(target_eids)))

        enriched: list[MatchRecord] = []
        for m in matches:
            sm = summaries.get(str(m.event_id)) if m.event_id else None
            if not sm:
                enriched.append(m)
                continue
            b_teams = (sm.get("boxscore") or {}).get("teams") or []
            if len(b_teams) < 2:
                enriched.append(m)
                continue

            # Map stats by canonical team name so home/away order can never flip
            by_name: dict[str, dict[str, float]] = {}
            for bt in b_teams:
                nm = canonicalize_team_name((bt.get("team") or {}).get("displayName", ""))
                by_name[nm] = _extract_stat_map(bt.get("statistics"))
            hs = by_name.get(m.home_team, {})
            as_ = by_name.get(m.away_team, {})
            if not hs and not as_:
                hs = _extract_stat_map(b_teams[0].get("statistics"))
                as_ = _extract_stat_map(b_teams[1].get("statistics"))

            enriched.append(
                m.model_copy(
                    update={
                        "home_possession": hs.get("possessionPct"),
                        "away_possession": as_.get("possessionPct"),
                        "home_shots": int(hs["totalShots"]) if "totalShots" in hs else m.home_shots,
                        "away_shots": int(as_["totalShots"]) if "totalShots" in as_ else m.away_shots,
                        "home_sot": int(hs["shotsOnTarget"]) if "shotsOnTarget" in hs else m.home_sot,
                        "away_sot": int(as_["shotsOnTarget"]) if "shotsOnTarget" in as_ else m.away_sot,
                        "home_corners": int(hs["wonCorners"]) if "wonCorners" in hs else m.home_corners,
                        "away_corners": int(as_["wonCorners"]) if "wonCorners" in as_ else m.away_corners,
                        "home_fouls": int(hs["foulsCommitted"]) if "foulsCommitted" in hs else m.home_fouls,
                        "away_fouls": int(as_["foulsCommitted"]) if "foulsCommitted" in as_ else m.away_fouls,
                        "home_yellow": int(hs["yellowCards"]) if "yellowCards" in hs else m.home_yellow,
                        "away_yellow": int(as_["yellowCards"]) if "yellowCards" in as_ else m.away_yellow,
                        "home_red": int(hs["redCards"]) if "redCards" in hs else m.home_red,
                        "away_red": int(as_["redCards"]) if "redCards" in as_ else m.away_red,
                    }
                )
            )
        return enriched

    def fetch_squad_players(
        self,
        league_code: str,
        team_name: str,
        team_id: str,
        season_year: int,
        match_date_utc: str,
        include_prev_if_early: bool = False,
    ) -> list[PlayerStatRecord]:
        """Fetch live current-season squad stats & exact ages from ESPN roster endpoint."""
        slug = self._slug(league_code)
        season_label = self._season_label_from_year(season_year)
        ros = self._get_json(f"{self.SITE_BASE}/{slug}/teams/{team_id}/roster", {"season": season_year})
        players = self._parse_roster(ros.get("athletes") or [], team_name, match_date_utc, season_label)

        if include_prev_if_early:
            ros_prev = self._get_json(f"{self.SITE_BASE}/{slug}/teams/{team_id}/roster", {"season": season_year - 1})
            prev_players = self._parse_roster(
                ros_prev.get("athletes") or [],
                team_name,
                match_date_utc,
                self._season_label_from_year(season_year - 1),
            )
            prev_by_id = {p.player_id: p for p in prev_players}
            filled: list[PlayerStatRecord] = []
            for p in players:
                if p.appearances < 3 and p.player_id in prev_by_id:
                    filled.append(prev_by_id[p.player_id].model_copy(update={"season_label": f"Musim lalu ({self._season_label_from_year(season_year - 1)})"}))
                else:
                    filled.append(p)
            players = filled

        players.sort(key=lambda p: (p.starts, p.goals, p.assists, p.appearances), reverse=True)
        return players

    @staticmethod
    def _parse_roster(
        athletes: list[dict[str, Any]],
        team_name: str,
        match_date_utc: str,
        season_label: str,
    ) -> list[PlayerStatRecord]:
        out: list[PlayerStatRecord] = []
        for a in athletes:
            pid = str(a.get("id") or "")
            if not pid:
                continue
            dob = a.get("dateOfBirth")
            age_ex = exact_age_years(dob, match_date_utc)
            if age_ex is None and a.get("age") is not None:
                age_ex = float(a["age"])
            cats = ((a.get("statistics") or {}).get("splits") or {}).get("categories") or []
            smap: dict[str, float] = {}
            for cat in cats:
                for st in cat.get("stats") or []:
                    nm = st.get("name")
                    val = _safe_float(st.get("value") if st.get("value") is not None else st.get("displayValue"))
                    if nm and val is not None:
                        smap[nm] = val
            apps = int(smap.get("appearances", 0))
            sub_ins = int(smap.get("subIns", 0))
            starts = max(0, apps - sub_ins)
            pos_abbr = (a.get("position") or {}).get("abbreviation") or (a.get("position") or {}).get("name")
            out.append(
                PlayerStatRecord(
                    player_id=f"espn_{pid}",
                    provider_id=EspnLiveSoccerClient.PROVIDER_ID,
                    team=team_name,
                    name=a.get("displayName") or a.get("fullName") or "Unknown",
                    jersey=str(a.get("jersey")) if a.get("jersey") else None,
                    position=_normalize_position(pos_abbr),
                    birth_date=dob[:10] if isinstance(dob, str) and len(dob) >= 10 else None,
                    age_exact=age_ex,
                    season_label=season_label,
                    is_starter=starts >= max(1, apps // 2) if apps > 0 else False,
                    appearances=apps,
                    starts=starts,
                    sub_ins=sub_ins,
                    goals=int(smap.get("totalGoals", 0)),
                    assists=int(smap.get("goalAssists", 0)),
                    shots=int(smap.get("totalShots", 0)),
                    shots_on_target=int(smap.get("shotsOnTarget", 0)),
                    saves=int(smap.get("saves", 0)),
                    goals_conceded=int(smap.get("goalsConceded", 0)),
                    yellow_cards=int(smap.get("yellowCards", 0)),
                    red_cards=int(smap.get("redCards", 0)),
                )
            )
        return out

    def fetch_head_to_head_live(
        self,
        league_code: str,
        home_team: str,
        away_team: str,
        home_team_id: str,
        away_team_id: str,
        season_year: int,
        active_home_names: set[str],
        active_away_names: set[str],
        lookback_seasons: int = H2H_LOOKBACK_SEASONS,
    ) -> HeadToHeadSummary:
        """Fetch live 5-season Head-to-Head record + current-squad players who scored/assisted in H2H."""
        slug = self._slug(league_code)
        years = [season_year - off for off in range(lookback_seasons)]

        def fetch_yr(yr: int) -> list[dict[str, Any]]:
            data = self._get_json(f"{self.SITE_BASE}/{slug}/teams/{home_team_id}/schedule", {"season": yr})
            return data.get("events") or []

        with ThreadPoolExecutor(max_workers=min(5, len(years))) as ex:
            yr_lists = list(ex.map(fetch_yr, years))

        matched_events: list[dict[str, Any]] = []
        seen_eids: set[str] = set()
        for ev_list in yr_lists:
            for ev in ev_list:
                eid = str(ev.get("id") or "")
                if not eid or eid in seen_eids:
                    continue
                comp = (ev.get("competitions") or [{}])[0]
                if not ((comp.get("status") or {}).get("type") or {}).get("completed"):
                    continue
                comps = comp.get("competitors") or []
                ids = {str((c.get("team") or {}).get("id") or "") for c in comps}
                names = {canonicalize_team_name((c.get("team") or {}).get("displayName", "")) for c in comps}
                if (away_team_id and away_team_id in ids) or (away_team in names):
                    seen_eids.add(eid)
                    matched_events.append(ev)

        if not matched_events:
            return HeadToHeadSummary(has_met=False, lookback_seasons=lookback_seasons)

        matched_events.sort(key=lambda e: e.get("date", ""), reverse=True)
        # Pull detailed goal/assist participants for the most recent 6 meetings
        recent_ids = [str(e["id"]) for e in matched_events[:6]]
        with ThreadPoolExecutor(max_workers=6) as ex:
            summaries = dict(
                ex.map(
                    lambda eid: (eid, self._get_json(f"{self.SITE_BASE}/{slug}/summary", {"event": eid})),
                    recent_ids,
                )
            )

        home_wins = draws = away_wins = 0
        home_gf = away_gf = 0
        meetings: list[HeadToHeadMatch] = []
        player_contrib: dict[tuple[str, str], dict[str, Any]] = defaultdict(
            lambda: {"goals": 0, "assists": 0, "matches": set()}
        )

        h_low_map = {n.lower(): n for n in active_home_names}
        a_low_map = {n.lower(): n for n in active_away_names}

        for ev in matched_events:
            eid = str(ev["id"])
            comp = (ev.get("competitions") or [{}])[0]
            comps = comp.get("competitors") or []
            hc = next((c for c in comps if c.get("homeAway") == "home"), comps[0])
            ac = next((c for c in comps if c.get("homeAway") == "away"), comps[1])
            mh = canonicalize_team_name((hc.get("team") or {}).get("displayName", ""))
            ma = canonicalize_team_name((ac.get("team") or {}).get("displayName", ""))
            hg = _safe_int(hc.get("score")) or 0
            ag = _safe_int(ac.get("score")) or 0

            # Aggregate relative to the requested matchup's home_team vs away_team
            if mh == home_team:
                home_gf += hg
                away_gf += ag
                if hg > ag:
                    home_wins += 1
                    w_rel = "home"
                elif hg < ag:
                    away_wins += 1
                    w_rel = "away"
                else:
                    draws += 1
                    w_rel = "draw"
            else:
                home_gf += ag
                away_gf += hg
                if ag > hg:
                    home_wins += 1
                    w_rel = "home"
                elif ag < hg:
                    away_wins += 1
                    w_rel = "away"
                else:
                    draws += 1
                    w_rel = "draw"

            scorer_names: list[str] = []
            sm = summaries.get(eid)
            if sm:
                details = ((sm.get("header") or {}).get("competitions") or [{}])[0].get("details") or []
                for det in details:
                    is_goal = bool(det.get("scoringPlay")) or "goal" in str((det.get("type") or {}).get("text", "")).lower()
                    if not is_goal:
                        continue
                    parts = det.get("participants") or []
                    if not parts:
                        continue
                    g_name = str((parts[0].get("athlete") or {}).get("displayName") or "").strip()
                    clk = str((det.get("clock") or {}).get("displayValue") or "").strip()
                    if g_name:
                        scorer_names.append(f"{g_name} {clk}".strip())
                        gk = g_name.lower()
                        if gk in h_low_map:
                            entry = player_contrib[(h_low_map[gk], home_team)]
                            entry["goals"] += 1
                            entry["matches"].add(eid)
                        elif gk in a_low_map:
                            entry = player_contrib[(a_low_map[gk], away_team)]
                            entry["goals"] += 1
                            entry["matches"].add(eid)
                    if len(parts) >= 2:
                        as_name = str((parts[1].get("athlete") or {}).get("displayName") or "").strip()
                        ak = as_name.lower()
                        if ak in h_low_map:
                            entry = player_contrib[(h_low_map[ak], home_team)]
                            entry["assists"] += 1
                            entry["matches"].add(eid)
                        elif ak in a_low_map:
                            entry = player_contrib[(a_low_map[ak], away_team)]
                            entry["assists"] += 1
                            entry["matches"].add(eid)

            if len(meetings) < 8:
                comp_name = (
                    (ev.get("season") or {}).get("slug")
                    or LEAGUE_CATALOG.get(league_code, {}).get("name", league_code)
                )
                meetings.append(
                    HeadToHeadMatch(
                        event_id=eid,
                        date=str(ev.get("date") or "")[:10],
                        competition=str(comp_name).replace("-", " ").title(),
                        home_team=mh,
                        away_team=ma,
                        home_goals=hg,
                        away_goals=ag,
                        winner="home" if hg > ag else ("away" if ag > hg else "draw"),
                        scorers=scorer_names[:6],
                    )
                )

        active_h2h = sorted(
            [
                {
                    "name": nm,
                    "team": tm,
                    "goals": v["goals"],
                    "assists": v["assists"],
                    "matches": len(v["matches"]),
                }
                for (nm, tm), v in player_contrib.items()
            ],
            key=lambda x: (x["goals"] * 2 + x["assists"], x["matches"]),
            reverse=True,
        )[:10]

        return HeadToHeadSummary(
            has_met=True,
            lookback_seasons=lookback_seasons,
            total_matches=len(matched_events),
            home_wins=home_wins,
            draws=draws,
            away_wins=away_wins,
            home_goals_total=home_gf,
            away_goals_total=away_gf,
            recent_meetings=meetings,
            active_player_h2h=active_h2h,
        )

    def fetch_live_event_tick(self, league_code: str, event_id: str) -> dict[str, Any]:
        """Lightweight live call polled every 8s during an active match."""
        slug = self._slug(league_code)
        sm = self._get_json(f"{self.SITE_BASE}/{slug}/summary", {"event": event_id})
        if not sm:
            return {"status": "unavailable", "event_id": event_id}

        comp = ((sm.get("header") or {}).get("competitions") or [{}])[0]
        st_obj = comp.get("status") or {}
        st_type = st_obj.get("type") or {}
        raw_state = str(st_type.get("state") or "pre").lower()
        name_st = str(st_type.get("name") or "").upper()
        if raw_state == "in":
            status = "halftime" if "HALFTIME" in name_st else "live"
        elif raw_state == "post" or st_type.get("completed"):
            status = "finished"
        else:
            status = "scheduled"

        display_clock = str(st_obj.get("displayClock") or st_type.get("shortDetail") or "")
        minute = _parse_clock_minutes(display_clock, status)

        comps = comp.get("competitors") or []
        hc = next((c for c in comps if c.get("homeAway") == "home"), comps[0] if comps else {})
        ac = next((c for c in comps if c.get("homeAway") == "away"), comps[1] if len(comps) > 1 else {})
        hg = _safe_int(hc.get("score")) or 0
        ag = _safe_int(ac.get("score")) or 0

        # Live boxscore statistics
        b_teams = (sm.get("boxscore") or {}).get("teams") or []
        h_stats: dict[str, float] = {}
        a_stats: dict[str, float] = {}
        if len(b_teams) >= 2:
            h_name = canonicalize_team_name((hc.get("team") or {}).get("displayName", ""))
            for bt in b_teams:
                nm = canonicalize_team_name((bt.get("team") or {}).get("displayName", ""))
                st_map = _extract_stat_map(bt.get("statistics"))
                if nm == h_name:
                    h_stats = st_map
                else:
                    a_stats = st_map

        home_red = int(h_stats.get("redCards", 0))
        away_red = int(a_stats.get("redCards", 0))

        # Recent goals/red cards incidents
        incidents: list[dict[str, Any]] = []
        for det in comp.get("details") or []:
            is_goal = bool(det.get("scoringPlay"))
            is_red = bool(det.get("redCard"))
            if not (is_goal or is_red):
                continue
            tid = str((det.get("team") or {}).get("id") or "")
            side = "home" if tid == str((hc.get("team") or {}).get("id") or "") else "away"
            parts = det.get("participants") or []
            pname = str((parts[0].get("athlete") or {}).get("displayName") or "") if parts else ""
            incidents.append(
                {
                    "type": "goal" if is_goal else "red",
                    "side": side,
                    "player": pname,
                    "clock": str((det.get("clock") or {}).get("displayValue") or ""),
                }
            )

        return {
            "event_id": event_id,
            "status": status,
            "minute": minute,
            "display_clock": display_clock,
            "home_goals": hg,
            "away_goals": ag,
            "home_red": home_red,
            "away_red": away_red,
            "live_stats": {
                "possession_home": h_stats.get("possessionPct"),
                "possession_away": a_stats.get("possessionPct"),
                "shots_home": int(h_stats["totalShots"]) if "totalShots" in h_stats else None,
                "shots_away": int(a_stats["totalShots"]) if "totalShots" in a_stats else None,
                "sot_home": int(h_stats["shotsOnTarget"]) if "shotsOnTarget" in h_stats else None,
                "sot_away": int(a_stats["shotsOnTarget"]) if "shotsOnTarget" in a_stats else None,
                "corners_home": int(h_stats["wonCorners"]) if "wonCorners" in h_stats else None,
                "corners_away": int(a_stats["wonCorners"]) if "wonCorners" in a_stats else None,
            },
            "incidents": incidents[-12:],
            "fetched_at_wib": datetime.now(WIB_TZ).strftime("%H:%M:%S"),
        }


class OpenFootEnrichmentAdapter:
    """
    Optional enrichment adapter for OpenFoot API (https://openfootapi.com).
    Uses ~2-3 requests per match (never polled every 8s):
      - GET /v1/matches?competition={comp_id} -> find matching fixture ID
      - GET /v1/matches/{matchId}/lineups     -> confirmed formations & starting XI (Developer plan+)
      - GET /v1/matches/{matchId}/xg          -> official shot-level xG (Developer plan+)
    Gracefully reports 'skipped_no_key' or 'plan_upgrade_required' without breaking ESPN live flow.
    """

    PROVIDER_ID = "openfoot_api"
    BASE_URL = "https://openfootapi.com/v1"

    def __init__(self, api_key: str = OPENFOOT_API_KEY, timeout_s: float = 10.0) -> None:
        self.api_key = api_key.strip()
        self.timeout_s = timeout_s

    def fetch_match_enrichment(
        self,
        league_code: str,
        home_team: str,
        away_team: str,
    ) -> dict[str, Any]:
        if not self.api_key:
            return {"provider": self.PROVIDER_ID, "status": "skipped_no_key", "lineups": None, "xg": None}
        comp_id = (LEAGUE_CATALOG.get(league_code) or {}).get("openfoot_comp_id")
        if not comp_id:
            return {"provider": self.PROVIDER_ID, "status": "unsupported_league", "lineups": None, "xg": None}

        headers = {"Authorization": f"Bearer {self.api_key}"}
        try:
            with httpx.Client(timeout=self.timeout_s, headers=headers, follow_redirects=True) as client:
                # Try live & scheduled first (1 request each) so upcoming matches stay cheap on quota
                match_id = None
                for st in ("live", "scheduled", None):
                    params: dict[str, Any] = {"competition": comp_id, "limit": 100}
                    if st:
                        params["status"] = st
                    r = client.get(f"{self.BASE_URL}/matches", params=params)
                    if r.status_code != 200:
                        return self._error_payload(r)
                    body = r.json()
                    match_id = self._find_match_id(body.get("data") or [], home_team, away_team)
                    if match_id:
                        break
                    # Follow at most 1 cursor page when scanning general matches
                    if st is None:
                        nxt = ((body.get("meta") or {}).get("pagination") or {}).get("next_cursor")
                        if nxt:
                            r2 = client.get(f"{self.BASE_URL}/matches", params={**params, "cursor": nxt})
                            if r2.status_code == 200:
                                match_id = self._find_match_id(r2.json().get("data") or [], home_team, away_team)
                if not match_id:
                    return {"provider": self.PROVIDER_ID, "status": "match_not_found", "lineups": None, "xg": None}

                rl = client.get(f"{self.BASE_URL}/matches/{match_id}/lineups")
                rx = client.get(f"{self.BASE_URL}/matches/{match_id}/xg")

                if rl.status_code == 403 or rx.status_code == 403:
                    return {
                        "provider": self.PROVIDER_ID,
                        "status": "plan_upgrade_required",
                        "match_id": match_id,
                        "detail": "OpenFoot lineups & xG require Developer plan ($14/mo).",
                        "lineups": None,
                        "xg": None,
                    }

                lineups = rl.json().get("data") if rl.status_code == 200 else None
                xg_data = rx.json().get("data") if rx.status_code == 200 else None
                return {
                    "provider": self.PROVIDER_ID,
                    "status": "ok" if (lineups or xg_data) else "empty",
                    "match_id": match_id,
                    "lineups": self._normalize_lineups(lineups),
                    "xg": self._normalize_xg(xg_data),
                }
        except Exception as exc:
            return {
                "provider": self.PROVIDER_ID,
                "status": "error",
                "detail": str(exc)[:160],
                "lineups": None,
                "xg": None,
            }

    @staticmethod
    def _find_match_id(items: list[dict[str, Any]], home_team: str, away_team: str) -> str | None:
        h_target = canonicalize_team_name(home_team).lower()
        a_target = canonicalize_team_name(away_team).lower()
        candidates: list[dict[str, Any]] = []
        for it in items:
            ht = canonicalize_team_name((it.get("homeTeam") or {}).get("name", "")).lower()
            at = canonicalize_team_name((it.get("awayTeam") or {}).get("name", "")).lower()
            if ht == h_target and at == a_target:
                candidates.append(it)
        if not candidates:
            return None
        # Prefer live/scheduled fixture, else most recent kickoff
        live_or_sched = [c for c in candidates if c.get("status") in {"live", "scheduled", "in_play"}]
        picked = sorted(live_or_sched or candidates, key=lambda x: x.get("kickoffAt") or "", reverse=True)[0]
        return str(picked.get("id") or "") or None

    @staticmethod
    def _normalize_lineups(raw: Any) -> dict[str, Any] | None:
        if not isinstance(raw, dict):
            return None
        def side(obj: Any) -> dict[str, Any]:
            if not isinstance(obj, dict):
                return {"formation": None, "starters": []}
            starters = [
                {"name": p.get("name") or "", "position": p.get("position") or "", "shirt": p.get("shirtNumber") or p.get("number")}
                for p in (obj.get("starting") or obj.get("starters") or [])
                if isinstance(p, dict)
            ]
            return {"formation": obj.get("formation"), "starters": starters}
        return {"home": side(raw.get("home") or raw.get("homeTeam")), "away": side(raw.get("away") or raw.get("awayTeam"))}

    @staticmethod
    def _normalize_xg(raw: Any) -> dict[str, Any] | None:
        if not isinstance(raw, dict):
            return None
        home_xg = _safe_float(raw.get("homeXg") if raw.get("homeXg") is not None else (raw.get("home") or {}).get("xg"))
        away_xg = _safe_float(raw.get("awayXg") if raw.get("awayXg") is not None else (raw.get("away") or {}).get("xg"))
        shots = raw.get("shots") if isinstance(raw.get("shots"), list) else []
        return {"home_xg": home_xg, "away_xg": away_xg, "shots_count": len(shots)}

    def _error_payload(self, resp: httpx.Response) -> dict[str, Any]:
        return {
            "provider": self.PROVIDER_ID,
            "status": f"http_{resp.status_code}",
            "detail": resp.text[:160],
            "lineups": None,
            "xg": None,
        }


class LiveMatchDataService:
    """Orchestrates 100% live zero-cache API calls (ESPN backbone + optional OpenFoot lineups/xG)."""

    def __init__(self) -> None:
        self.espn = EspnLiveSoccerClient()
        self.openfoot = OpenFootEnrichmentAdapter()

    def fetch_league_live(self, league_code: str) -> dict[str, Any]:
        return self.espn.fetch_league_overview(league_code)

    def fetch_full_matchup_live(
        self,
        league_code: str,
        home_team: str,
        away_team: str,
        round_type: str | None = None,
        event_id: str | None = None,
    ) -> dict[str, Any]:
        overview = self.espn.fetch_league_overview(league_code)
        team_id_map: dict[str, str] = overview["team_id_map"]
        season_year: int = overview["season_year"]
        season_label: str = overview["season_label"]
        standings_list: list[dict[str, Any]] = overview["standings"]

        home_c = canonicalize_team_name(home_team)
        away_c = canonicalize_team_name(away_team)
        home_tid = team_id_map.get(home_c, "")
        away_tid = team_id_map.get(away_c, "")

        # 1. Always fetch ALL current-season matches live
        cur_matches = self.espn.fetch_season_matches(league_code, team_id_map, season_year)
        played_home = sum(1 for m in cur_matches if home_c in (m.home_team, m.away_team))
        played_away = sum(1 for m in cur_matches if away_c in (m.home_team, m.away_team))

        # Early-season rule (<6 matches played -> blend previous season; >=6 -> 100% pure current season)
        is_early = min(played_home, played_away) < EARLY_SEASON_MIN_TEAM_MATCHES
        season_mode = "early_season_blended" if is_early else "current_season_pure"
        model_matches = list(cur_matches)
        if is_early:
            prev_matches = self.espn.fetch_season_matches(league_code, team_id_map, season_year - 1)
            model_matches = prev_matches + cur_matches

        # 2. Enrich last 6 matches of BOTH teams with live boxscore stats (possession, shots, SOT, corners, cards)
        now_iso = datetime.now(timezone.utc).isoformat()
        with ThreadPoolExecutor(max_workers=4) as ex:
            f_box = ex.submit(self.espn.enrich_recent_boxscores, league_code, model_matches, [home_c, away_c], 6)
            f_hp = ex.submit(self.espn.fetch_squad_players, league_code, home_c, home_tid, season_year, now_iso, is_early) if home_tid else None
            f_ap = ex.submit(self.espn.fetch_squad_players, league_code, away_c, away_tid, season_year, now_iso, is_early) if away_tid else None
            model_matches = f_box.result()
            home_players = f_hp.result() if f_hp else []
            away_players = f_ap.result() if f_ap else []

        # 3. Live 5-season Head-to-Head + optional OpenFoot enrichment (~2-3 req/match if key set)
        h2h = HeadToHeadSummary(has_met=False, lookback_seasons=H2H_LOOKBACK_SEASONS)
        enrichment: dict[str, Any] = {"provider": self.openfoot.PROVIDER_ID, "status": "skipped_no_key", "lineups": None, "xg": None}
        with ThreadPoolExecutor(max_workers=2) as ex:
            f_h2h = (
                ex.submit(
                    self.espn.fetch_head_to_head_live,
                    league_code=league_code,
                    home_team=home_c,
                    away_team=away_c,
                    home_team_id=home_tid,
                    away_team_id=away_tid,
                    season_year=season_year,
                    active_home_names={p.name for p in home_players},
                    active_away_names={p.name for p in away_players},
                )
                if (home_tid and away_tid)
                else None
            )
            f_of = ex.submit(self.openfoot.fetch_match_enrichment, league_code, home_c, away_c)
            if f_h2h is not None:
                h2h = f_h2h.result()
            enrichment = f_of.result()

        # Auto-match live/upcoming event_id if not passed explicitly
        bound_event_id = event_id
        if not bound_event_id:
            for fx in overview["upcoming_fixtures"]:
                if fx["home_team"] == home_c and fx["away_team"] == away_c:
                    bound_event_id = fx["event_id"]
                    break

        st_by_team = {s["team"]: s for s in standings_list}
        eff_round = round_type if (round_type == "knockout" and overview["supports_knockout"]) else "league"

        return {
            "league_code": league_code,
            "league_name": overview["league_name"],
            "supports_knockout": overview["supports_knockout"],
            "round_type": eff_round,
            "season_year": season_year,
            "season_label": season_label,
            "season_mode": season_mode,
            "played_home_current": played_home,
            "played_away_current": played_away,
            "home_team": home_c,
            "away_team": away_c,
            "bound_event_id": bound_event_id,
            "standings": {"home": st_by_team.get(home_c), "away": st_by_team.get(away_c)},
            "matches": model_matches,
            "home_players": home_players,
            "away_players": away_players,
            "h2h": h2h,
            "enrichment": enrichment,
            "upcoming_fixtures": overview["upcoming_fixtures"],
            "fetched_at_wib": datetime.now(WIB_TZ).strftime("%H:%M:%S WIB"),
        }

    def fetch_live_tick(self, league_code: str, event_id: str) -> dict[str, Any]:
        return self.espn.fetch_live_event_tick(league_code, event_id)


class StatsBombOpenLoader:
    """Offline training loader for StatsBomb Open Data (xG, xPass, xT, and ActionPolicy models)."""

    PROVIDER_ID = "statsbomb_open"
    RAW_BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
    DEFAULT_COMP_SEASONS: list[tuple[int, int]] = [(43, 106), (55, 282), (55, 43)]

    def __init__(self, cache_dir: Path = DATA_DIR / "statsbomb") -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def fetch_matches_events(
        self,
        max_matches: int = 24,
        comp_seasons: list[tuple[int, int]] | None = None,
    ) -> tuple[list[CanonicalAction], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
        pairs = comp_seasons or self.DEFAULT_COMP_SEASONS
        match_ids: list[int] = []
        with httpx.Client(timeout=20.0, follow_redirects=True) as client:
            for comp_id, season_id in pairs:
                if len(match_ids) >= max_matches:
                    break
                m_cache = self.cache_dir / f"matches_{comp_id}_{season_id}.json"
                matches_json = self._get_json_cached(client, f"{self.RAW_BASE}/matches/{comp_id}/{season_id}.json", m_cache)
                if not isinstance(matches_json, list):
                    continue
                for m in matches_json:
                    mid = m.get("match_id")
                    if mid and mid not in match_ids:
                        match_ids.append(int(mid))
                        if len(match_ids) >= max_matches:
                            break
            actions: list[CanonicalAction] = []
            shots: list[dict[str, Any]] = []
            passes: list[dict[str, Any]] = []
            loaded_matches = 0
            for mid in match_ids:
                e_cache = self.cache_dir / f"events_{mid}.json"
                events = self._get_json_cached(client, f"{self.RAW_BASE}/events/{mid}.json", e_cache)
                if not isinstance(events, list):
                    continue
                f_cache = self.cache_dir / f"three_sixty_{mid}.json"
                three_sixty = self._get_json_cached(client, f"{self.RAW_BASE}/three-sixty/{mid}.json", f_cache)
                ff_by_id: dict[str, list[dict[str, Any]]] = {}
                if isinstance(three_sixty, list):
                    for item in three_sixty:
                        eid = item.get("event_uuid")
                        if eid and isinstance(item.get("freeze_frame"), list):
                            ff_by_id[eid] = item["freeze_frame"]
                ma, ms, mp = self._convert_match(str(mid), events, ff_by_id)
                actions.extend(ma)
                shots.extend(ms)
                passes.extend(mp)
                loaded_matches += 1
        return actions, shots, passes, {
            "provider": self.PROVIDER_ID,
            "status": "ok" if loaded_matches > 0 else "empty",
            "matches_loaded": loaded_matches,
            "actions": len(actions),
            "shots": len(shots),
            "passes": len(passes),
        }

    @staticmethod
    def _get_json_cached(client: httpx.Client, url: str, path: Path) -> Any:
        if path.exists():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                pass
        try:
            resp = client.get(url)
            if resp.status_code == 200:
                data = resp.json()
                path.write_text(json.dumps(data), encoding="utf-8")
                return data
        except Exception:
            return None
        return None

    def _convert_match(
        self,
        game_id: str,
        events: list[dict[str, Any]],
        ff_by_id: dict[str, list[dict[str, Any]]],
    ) -> tuple[list[CanonicalAction], list[dict[str, Any]], list[dict[str, Any]]]:
        actions: list[CanonicalAction] = []
        shots: list[dict[str, Any]] = []
        passes: list[dict[str, Any]] = []
        for ev in events:
            tname = (ev.get("type") or {}).get("name", "")
            loc = ev.get("location")
            if not loc or len(loc) < 2:
                continue
            sx, sy = to_spadl_coords(loc[0], loc[1], CoordinateSystem.STATSBOMB)
            period = int(ev.get("period") or 1)
            seconds = float(ev.get("minute") or 0) * 60.0 + float(ev.get("second") or 0)
            team = (ev.get("team") or {}).get("name", "")
            player = (ev.get("player") or {}).get("name", "Unknown")
            under_pressure = bool(ev.get("under_pressure", False))
            eid = ev.get("id")
            if tname == "Pass":
                p = ev.get("pass") or {}
                end_loc = p.get("end_location") or loc
                ex, ey = to_spadl_coords(end_loc[0], end_loc[1], CoordinateSystem.STATSBOMB)
                outcome = (p.get("outcome") or {}).get("name")
                success = outcome is None
                res = "offside" if outcome == "Pass Offside" else ("success" if success else "fail")
                bp_raw = ((p.get("body_part") or {}).get("name") or "").lower()
                bp = "head" if "head" in bp_raw else ("foot" if any(k in bp_raw for k in ("foot", "toe", "heel")) else "other")
                actions.append(
                    CanonicalAction(
                        game_id=game_id, period_id=period, seconds=seconds, team=team, player=player,
                        start_x=sx, start_y=sy, end_x=ex, end_y=ey,
                        action_type="cross" if p.get("cross") else "pass",
                        result=res, bodypart=bp, provider_id=self.PROVIDER_ID, original_event_id=eid, under_pressure=under_pressure,
                    )
                )
                ff_360 = ff_by_id.get(eid, [])
                defenders = [to_spadl_coords(f["location"][0], f["location"][1], CoordinateSystem.STATSBOMB) for f in ff_360 if not f.get("teammate", True) and f.get("location")]
                passes.append({"sx": sx, "sy": sy, "ex": ex, "ey": ey, "success": int(success), "under_pressure": int(under_pressure), "is_cross": int(bool(p.get("cross"))), "is_head": int(bp == "head"), "defenders": defenders, "has_ff": int(len(defenders) > 0)})
            elif tname == "Shot":
                s = ev.get("shot") or {}
                shot_type = (s.get("type") or {}).get("name", "Open Play")
                end_loc = s.get("end_location") or [120.0, 40.0]
                ex, ey = to_spadl_coords(end_loc[0], end_loc[1], CoordinateSystem.STATSBOMB)
                is_goal = (s.get("outcome") or {}).get("name", "") == "Goal"
                bp_raw = ((s.get("body_part") or {}).get("name") or "").lower()
                bp = "head" if "head" in bp_raw else "foot"
                sb_xg = _safe_float(s.get("statsbomb_xg"))
                actions.append(
                    CanonicalAction(
                        game_id=game_id, period_id=period, seconds=seconds, team=team, player=player,
                        start_x=sx, start_y=sy, end_x=ex, end_y=ey, action_type="shot",
                        result="success" if is_goal else "fail", bodypart=bp,
                        provider_id=self.PROVIDER_ID, original_event_id=eid, under_pressure=under_pressure, statsbomb_xg=sb_xg,
                    )
                )
                if shot_type == "Open Play":
                    ff = s.get("freeze_frame") or []
                    defenders, gk_pos = [], None
                    for f in ff:
                        if f.get("teammate", True) or not f.get("location"):
                            continue
                        fx, fy = to_spadl_coords(f["location"][0], f["location"][1], CoordinateSystem.STATSBOMB)
                        if (f.get("position") or {}).get("name") == "Goalkeeper":
                            gk_pos = (fx, fy)
                        else:
                            defenders.append((fx, fy))
                    shots.append({"sx": sx, "sy": sy, "is_goal": int(is_goal), "is_head": int(bp == "head"), "under_pressure": int(under_pressure), "one_on_one": int(bool(s.get("one_on_one", False))), "statsbomb_xg": sb_xg, "defenders": defenders, "gk_pos": gk_pos, "end_y": ey, "end_z": float(end_loc[2]) if len(end_loc) >= 3 else 1.0})
            elif tname == "Carry":
                c = ev.get("carry") or {}
                end_loc = c.get("end_location") or loc
                ex, ey = to_spadl_coords(end_loc[0], end_loc[1], CoordinateSystem.STATSBOMB)
                if ((ex - sx) ** 2 + (ey - sy) ** 2) ** 0.5 >= 1.5:
                    actions.append(
                        CanonicalAction(
                            game_id=game_id, period_id=period, seconds=seconds, team=team, player=player,
                            start_x=sx, start_y=sy, end_x=ex, end_y=ey, action_type="dribble",
                            result="success", bodypart="foot", provider_id=self.PROVIDER_ID, original_event_id=eid, under_pressure=under_pressure,
                        )
                    )
        return actions, shots, passes
