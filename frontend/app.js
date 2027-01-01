// 100% Live Sports Analytics Client — Zero static cache, H2H, Auto-Split Action Lines (Lean / Pass / Gap / Shoot)
(() => {
  const PITCH_L = 105.0;
  const PITCH_W = 68.0;
  const HOME_INK = "#1b4965";
  const AWAY_INK = "#b52b27";
  const DRAW_INK = "#8b8f97";
  const GAP_TEAL = "#0f766e";
  const GOLD = "#c9962b";

  const LANDMARK_LABELS = {
    pitch_tl: "Sudut Kiri-Atas Lapangan",
    pitch_bl: "Sudut Kiri-Bawah Lapangan",
    pitch_tr: "Sudut Kanan-Atas Lapangan",
    pitch_br: "Sudut Kanan-Bawah Lapangan",
    halfway_top: "Garis Tengah Atas",
    halfway_bottom: "Garis Tengah Bawah",
    center_spot: "Titik Tengah Lapangan",
    center_circle_top: "Ujung Atas Lingkaran Tengah",
    center_circle_bottom: "Ujung Bawah Lingkaran Tengah",
    left_pen_tl: "Penalti Kiri (Garis Gawang Atas)",
    left_pen_bl: "Penalti Kiri (Garis Gawang Bawah)",
    left_pen_tr: "Sudut Kanan-Atas Kotak Penalti Kiri",
    left_pen_br: "Sudut Kanan-Bawah Kotak Penalti Kiri",
    left_6yd_tr: "Sudut Kanan-Atas Kotak Kecil Kiri",
    left_6yd_br: "Sudut Kanan-Bawah Kotak Kecil Kiri",
    left_pen_spot: "Titik Penalti Kiri",
    right_pen_tl: "Sudut Kiri-Atas Kotak Penalti Kanan",
    right_pen_bl: "Sudut Kiri-Bawah Kotak Penalti Kanan",
    right_pen_tr: "Penalti Kanan (Garis Gawang Atas)",
    right_pen_br: "Penalti Kanan (Garis Gawang Bawah)",
    right_6yd_tl: "Sudut Kiri-Atas Kotak Kecil Kanan",
    right_6yd_bl: "Sudut Kiri-Bawah Kotak Kecil Kanan",
    right_pen_spot: "Titik Penalti Kanan",
  };

  let ws = null;
  let captureMode = "idle";
  let screenStream = null;
  let sendTimer = null;
  let previewRafId = null;
  let reconnectTimer = null;
  let inFlight = false;
  let lastFrameImg = new Image();
  let lastTelemetry = null;
  let currentView = "prematch";
  let activeReport = null;
  let currentOverview = null;
  let stageMode = "pitch";
  let activePlayerTab = "home";
  let selectedPlayerId = null;
  let clockRunning = false;
  let apiSyncEnabled = true;
  let httpPollTimer = null;
  let boundEventId = null;

  let landmarks = {};
  let selectedLandmarkKey = "left_pen_tr";
  let calibMode = false;
  let calibPoints = [];
  let ocrMode = false;
  let ocrDragStart = null;
  let ocrRoiNorm = null;

  const videoEl = document.getElementById("screenVideo");
  const videoCanvas = document.getElementById("videoCanvas");
  const vCtx = videoCanvas.getContext("2d");
  const calibCanvas = document.getElementById("calibPreviewCanvas");
  const cCtx = calibCanvas.getContext("2d");
  const refPitchCanvas = document.getElementById("refPitchCanvas");
  const rpCtx = refPitchCanvas.getContext("2d");
  const pitchCanvas = document.getElementById("pitchCanvas");
  const pCtx = pitchCanvas.getContext("2d");
  const offCanvas = document.createElement("canvas");
  const offCtx = offCanvas.getContext("2d");

  const el = (id) => document.getElementById(id);

  async function api(path, opts = {}) {
    const res = await fetch(path, { headers: { "Content-Type": "application/json" }, ...opts });
    if (!res.ok) {
      const txt = await res.text();
      throw new Error(txt || `HTTP ${res.status}`);
    }
    return res.json();
  }

  function shortCode(name) {
    if (!name || name === "—") return "—";
    const words = name.trim().split(/\s+/);
    return words.length === 1 ? words[0].slice(0, 3).toUpperCase() : words.map((w) => w[0]).join("").slice(0, 3).toUpperCase();
  }

  function formatClock(minFloat) {
    const m = Math.max(0, Number(minFloat) || 0);
    return `${String(Math.floor(m)).padStart(2, "0")}:${String(Math.floor((m % 1) * 60)).padStart(2, "0")}`;
  }

  function translatePhase(raw) {
    const low = (raw || "").toLowerCase();
    if (low.includes("kick-off") || low.includes("prior")) return "Awal Laga";
    if (low.includes("h1")) return "Babak Pertama";
    if (low.includes("h2")) return "Babak Kedua";
    if (low.includes("endgame")) return "Menit Akhir";
    return "Pra-Laga";
  }

  function translateCareerPhase(raw) {
    const low = (raw || "").toLowerCase();
    if (low.includes("rising")) return "Berkembang";
    if (low.includes("prime")) return "Usia Emas";
    return "Senior";
  }

  function translatePos(pos) {
    return { GK: "Kiper", CB: "Bek Tengah", FB: "Bek Sayap", MF: "Gelandang", W: "Sayap", FW: "Penyerang" }[pos] || pos || "—";
  }

  function translateForm(ch) {
    if (ch === "W") return { text: "M", cls: "fb-w", title: "Menang" };
    if (ch === "D") return { text: "S", cls: "fb-d", title: "Seri" };
    return { text: "K", cls: "fb-l", title: "Kalah" };
  }

  function impactLabel(d) {
    if (d >= 0.025) return { text: "Tinggi", cls: "imp-high" };
    if (d >= 0.004) return { text: "Sedang", cls: "imp-mid" };
    return { text: "Aman", cls: "imp-safe" };
  }

  // --- Initialization (auto-loads live Premier League data immediately) ---
  async function init() {
    try {
      const [h, l] = await Promise.all([api("/api/health"), api("/api/leagues")]);
      el("diagGpu").textContent = h.cuda_available ? h.gpu_name : "CPU";
      el("diagPose").textContent = h.pose_weights_exists ? "Siap" : "Fallback Gerak";
      el("diagCalib").textContent = "Belum dikalibrasi";
      el("diagSources").textContent = "ESPN Live API (aktif)";
      el("diagOpenfoot").textContent = h.api_sources?.openfoot_api === "key_configured" ? "Key terpasang" : "Opsional (belum diisi)";
      const wSel = el("weightsSelect");
      wSel.innerHTML = "";
      (h.weights_available || []).forEach((p) => wSel.add(new Option(p.split(/[\\/]/).pop(), p)));

      landmarks = h.landmarks || {};
      const lmSel = el("landmarkSelect");
      lmSel.innerHTML = "";
      Object.keys(landmarks).forEach((k) => lmSel.add(new Option(LANDMARK_LABELS[k] || k, k)));
      if (landmarks[selectedLandmarkKey]) lmSel.value = selectedLandmarkKey;

      const lgSel = el("leagueSelect");
      lgSel.innerHTML = "";
      (l.leagues || []).forEach((lg) => lgSel.add(new Option(lg.name, lg.code)));

      drawPitchBase(pCtx, pitchCanvas.width, pitchCanvas.height);
      drawRefPitch();
      updateLiveModeLayout();
      await loadLeagueLive(lgSel.value || "PL");
    } catch (err) {
      el("liveTimestamp").textContent = "Gagal koneksi API";
      console.error("Init error:", err);
    }
  }

  // --- 100% Live League Load & Auto-Preview Standings ---
  async function loadLeagueLive(leagueCode) {
    el("liveTimestamp").textContent = "Menarik live API…";
    el("fixtureSelect").innerHTML = `<option value="">— Memuat jadwal… —</option>`;
    try {
      const data = await api(`/api/leagues/${leagueCode}/teams`);
      currentOverview = data;
      el("mastheadLeague").textContent = (data.league_name || leagueCode).replace(/\s*\(.*\)\s*$/, "").toUpperCase();
      el("liveTimestamp").textContent = `Live API · ${data.fetched_at_wib}`;

      // Show Format box ONLY for competitions supporting knockout (Champions League)
      el("formatField").classList.toggle("hidden", !data.supports_knockout);
      if (!data.supports_knockout) el("roundTypeSelect").value = "league";

      // Populate active-season clubs only
      const hSel = el("homeSelect");
      const aSel = el("awaySelect");
      hSel.innerHTML = "";
      aSel.innerHTML = "";
      const teams = data.teams || [];
      teams.forEach((t, i) => {
        hSel.add(new Option(t, t, false, i === 0));
        aSel.add(new Option(t, t, false, i === 1));
      });

      // Populate Live & Upcoming fixtures picker
      const fSel = el("fixtureSelect");
      fSel.innerHTML = `<option value="">— Pilih jadwal atau atur manual —</option>`;
      (data.upcoming_fixtures || []).forEach((fx) => {
        const tag = fx.status === "live" || fx.status === "halftime" ? "[LIVE] " : "";
        const timePart = fx.status === "live" ? `${fx.display_clock} (${fx.home_goals}-${fx.away_goals})` : fx.kickoff_wib.slice(5, 16).replace("T", " ");
        const opt = new Option(`${tag}${fx.home_team} vs ${fx.away_team} · ${timePart}`, fx.event_id);
        opt.dataset.home = fx.home_team;
        opt.dataset.away = fx.away_team;
        fSel.add(opt);
      });

      // Auto-select the first upcoming/live fixture so both boxes show a real matchup immediately
      const firstFx = (data.upcoming_fixtures || [])[0];
      if (firstFx && teams.includes(firstFx.home_team) && teams.includes(firstFx.away_team)) {
        fSel.value = firstFx.event_id;
        hSel.value = firstFx.home_team;
        aSel.value = firstFx.away_team;
      }

      updateStandingsPreview();
    } catch (err) {
      el("liveTimestamp").textContent = "API sibuk";
      alert("Gagal memuat data live kompetisi: " + err.message);
    }
  }

  function updateStandingsPreview() {
    const h = el("homeSelect").value;
    const a = el("awaySelect").value;
    if (!currentOverview || !h || !a || h === a) {
      el("standingsPreview").classList.add("hidden");
      return;
    }
    const byTeam = {};
    (currentOverview.standings || []).forEach((s) => { byTeam[s.team] = s; });
    const sh = byTeam[h];
    const sa = byTeam[a];

    el("standingsPreview").classList.remove("hidden");
    el("spSeasonLabel").textContent = `Musim ${currentOverview.season_label}`;
    el("spHomeName").textContent = h;
    el("spAwayName").textContent = a;
    el("spHomeRank").textContent = sh ? `#${sh.rank}` : "—";
    el("spAwayRank").textContent = sa ? `#${sa.rank}` : "—";
    el("spHomeRecord").textContent = sh ? `${sh.points} poin · ${sh.played} main (${sh.wins}M-${sh.draws}S-${sh.losses}K) · ${sh.gf}:${sh.ga}` : "Belum ada catatan klasemen";
    el("spAwayRecord").textContent = sa ? `${sa.points} poin · ${sa.played} main (${sa.wins}M-${sa.draws}S-${sa.losses}K) · ${sa.gf}:${sa.ga}` : "Belum ada catatan klasemen";

    el("mastheadMatch").textContent = `${h} vs ${a}`;
    el("sbHomeName").textContent = shortCode(h);
    el("sbAwayName").textContent = shortCode(a);
  }

  function guardDifferentTeams(changedSide) {
    const hSel = el("homeSelect");
    const aSel = el("awaySelect");
    if (hSel.value === aSel.value && hSel.options.length > 1) {
      const target = changedSide === "home" ? aSel : hSel;
      const nextIdx = (target.selectedIndex + 1) % target.options.length;
      target.selectedIndex = nextIdx;
    }
    el("fixtureSelect").value = "";
    updateStandingsPreview();
  }

  el("leagueSelect").onchange = (e) => loadLeagueLive(e.target.value);
  el("btnRefreshLeague").onclick = () => loadLeagueLive(el("leagueSelect").value);
  el("homeSelect").onchange = () => guardDifferentTeams("home");
  el("awaySelect").onchange = () => guardDifferentTeams("away");
  el("btnSwapMatchTeams").onclick = () => {
    const hSel = el("homeSelect");
    const aSel = el("awaySelect");
    const tmp = hSel.value;
    hSel.value = aSel.value;
    aSel.value = tmp;
    el("fixtureSelect").value = "";
    updateStandingsPreview();
  };
  el("fixtureSelect").onchange = (e) => {
    const opt = e.target.selectedOptions[0];
    if (!opt || !opt.dataset.home) return;
    el("homeSelect").value = opt.dataset.home;
    el("awaySelect").value = opt.dataset.away;
    updateStandingsPreview();
  };

  // --- Full Live Analysis (season matches + boxscores + rosters + 5-season H2H) ---
  el("btnAnalyze").onclick = async () => {
    const league_code = el("leagueSelect").value;
    const home_team = el("homeSelect").value;
    const away_team = el("awaySelect").value;
    const round_type = el("roundTypeSelect").value;
    const event_id = el("fixtureSelect").value || null;
    if (!home_team || !away_team || home_team === away_team) {
      alert("Pilih dua tim yang berbeda terlebih dahulu.");
      return;
    }
    const btn = el("btnAnalyze");
    btn.disabled = true;
    btn.textContent = "Mengambil Live…";
    el("liveTimestamp").textContent = "Menarik performa & H2H…";
    try {
      const report = await api("/api/prematch/analyze", {
        method: "POST",
        body: JSON.stringify({ league_code, home_team, away_team, round_type, event_id }),
      });
      applyReport(report);
      el("liveTimestamp").textContent = `Live API · ${report.fetched_at_wib}`;
      startHttpLivePolling();
    } catch (err) {
      el("liveTimestamp").textContent = "Gagal tarik live";
      alert("Gagal analisis live: " + err.message);
    } finally {
      btn.disabled = false;
      btn.textContent = "Analisis Live";
    }
  };

  function applyReport(rep) {
    activeReport = rep;
    boundEventId = rep.bound_event_id || null;
    const h = rep.home_team;
    const a = rep.away_team;
    const dc = rep.dixon_coles;
    const th = rep.tactical_profiles?.home || {};
    const ta = rep.tactical_profiles?.away || {};
    const sh = rep.standings?.home;
    const sa = rep.standings?.away;

    el("mastheadLeague").textContent = (rep.league_name || rep.league_code).replace(/\s*\(.*\)\s*$/, "").toUpperCase();
    el("mastheadMatch").textContent = `${h} vs ${a}`;
    el("sbHomeName").textContent = shortCode(h);
    el("sbAwayName").textContent = shortCode(a);
    el("popHomeLabel").textContent = h;
    el("popAwayLabel").textContent = a;
    el("wpHomeLbl").textContent = h;
    el("wpAwayLbl").textContent = a;
    el("playersSeasonTitle").textContent = `Skuad & Performa Musim ${rep.season_label}`;
    el("btnApiSyncToggle").classList.toggle("hidden", !boundEventId);

    el("prematchEmpty").classList.add("hidden");
    el("prematchContent").classList.remove("hidden");
    updateLiveModeLayout();

    el("pmSeasonBadge").textContent =
      rep.season_mode === "early_season_blended"
        ? `Musim ${rep.season_label} (Awal Musim + Baseline Musim Lalu)`
        : `Murni Musim Berjalan ${rep.season_label} (${rep.played_home_current} & ${rep.played_away_current} laga)`;

    const adj = rep.h2h_adjustment || {};
    el("pmH2hWeightNote").textContent =
      adj.applied > 0
        ? `Termasuk penyesuaian ~10% dari rekor pertemuan 5 musim`
        : "Belum ada cukup riwayat pertemuan untuk penyesuaian";

    el("pmRankHome").textContent = sh ? `Kandang · Peringkat #${sh.rank} (${sh.points} poin)` : "Kandang";
    el("pmRankAway").textContent = sa ? `Tandang · Peringkat #${sa.rank} (${sa.points} poin)` : "Tandang";
    el("pmHeroHome").textContent = h;
    el("pmHeroAway").textContent = a;
    el("pmExpHome").textContent = dc.lambda_home.toFixed(1);
    el("pmExpAway").textContent = dc.mu_away.toFixed(1);

    const pH = dc.p_home * 100;
    const pD = dc.p_draw * 100;
    const pA = dc.p_away * 100;
    el("pmProbHome").textContent = `${pH.toFixed(0)}%`;
    el("pmProbDraw").textContent = `${pD.toFixed(0)}%`;
    el("pmProbAway").textContent = `${pA.toFixed(0)}%`;
    el("pmLblWinH").textContent = `${shortCode(h)} Menang`;
    el("pmLblWinA").textContent = `${shortCode(a)} Menang`;
    el("pmBarHome").style.width = `${pH}%`;
    el("pmBarDraw").style.width = `${pD}%`;
    el("pmBarAway").style.width = `${pA}%`;

    renderForm("pmFormHome", th.form || []);
    renderForm("pmFormAway", ta.form || []);

    el("pmTopScores").textContent = (dc.top_scores || []).slice(0, 3).map((s) => `${s.score.replace("-", "–")} (${(s.prob * 100).toFixed(0)}%)`).join("  ·  ");
    el("pmBtts").textContent = `${(dc.btts_yes * 100).toFixed(0)}%`;
    el("pmOver25").textContent = `${(dc.over_25 * 100).toFixed(0)}%`;
    const rH = th.rest_days != null ? `${Math.round(th.rest_days)} hari` : "—";
    const rA = ta.rest_days != null ? `${Math.round(ta.rest_days)} hari` : "—";
    el("pmRestSummary").textContent = `${rH} / ${rA}`;

    // Initialize live win probability section
    el("wpHome").textContent = `${pH.toFixed(0)}%`;
    el("wpDraw").textContent = `${pD.toFixed(0)}%`;
    el("wpAway").textContent = `${pA.toFixed(0)}%`;
    el("liveBarHome").style.width = `${pH}%`;
    el("liveBarDraw").style.width = `${pD}%`;
    el("liveBarAway").style.width = `${pA}%`;

    renderComparisonBars(rep.elo, sh, sa, th, ta);
    renderKeyPlayers(h, a, rep.key_players || {});
    renderH2H(h, a, rep.h2h || {});
    renderScoreMatrix(dc.matrix || [], h, a);
    renderEnrichment(h, a, rep.enrichment);
    el("pmMatrixNote").textContent = `Berdasarkan ${dc.matches_used} hasil laga waktu normal`;

    selectedPlayerId = null;
    renderPlayerList();
  }

  function renderEnrichment(homeName, awayName, enr) {
    const sec = el("confirmedLineupSection");
    if (!enr) { sec.classList.add("hidden"); return; }
    el("diagOpenfoot").textContent = enr.status;
    if (enr.status !== "ok" || (!enr.lineups && !enr.xg)) {
      sec.classList.add("hidden");
      return;
    }
    sec.classList.remove("hidden");
    el("confirmedXgNote").textContent =
      enr.xg && enr.xg.home_xg != null && enr.xg.away_xg != null
        ? `Peluang gol tercatat: ${Number(enr.xg.home_xg).toFixed(2)} – ${Number(enr.xg.away_xg).toFixed(2)}`
        : "Susunan pemain resmi";
    const paint = (teamName, sideObj) => {
      if (!sideObj || !(sideObj.starters || []).length) return `<div><div class="mini-kicker">${teamName}</div><p class="muted">Belum diumumkan.</p></div>`;
      const fm = sideObj.formation ? ` (${sideObj.formation})` : "";
      return `<div><div class="mini-kicker">${teamName}${fm}</div><ul class="kp-list">${sideObj.starters.map((p) => `<li><strong>${p.shirt ? `#${p.shirt} ` : ""}${p.name}</strong><span>${p.position || "—"}</span></li>`).join("")}</ul></div>`;
    };
    el("confirmedLineupGrid").innerHTML = paint(homeName, enr.lineups?.home) + paint(awayName, enr.lineups?.away);
  }

  function renderForm(id, arr) {
    el(id).innerHTML = arr.slice(-5).map((ch) => {
      const f = translateForm(ch);
      return `<span class="form-badge ${f.cls}" title="${f.title}">${f.text}</span>`;
    }).join("");
  }

  function renderComparisonBars(elo, sh, sa, th, ta) {
    const items = [];
    if (sh && sa) items.push({ label: "Poin Klasemen", h: sh.points, a: sa.points, dh: `${sh.points}`, da: `${sa.points}` });
    items.push({ label: "Indeks Kekuatan", h: Math.round(elo.home), a: Math.round(elo.away), dh: `${Math.round(elo.home)}`, da: `${Math.round(elo.away)}` });
    items.push({ label: "Gol / Laga", h: th.gf_per_game ?? 0, a: ta.gf_per_game ?? 0, dh: (th.gf_per_game ?? 0).toFixed(1), da: (ta.gf_per_game ?? 0).toFixed(1) });
    items.push({ label: "Kemasukan / Laga", h: th.ga_per_game ?? 0, a: ta.ga_per_game ?? 0, dh: (th.ga_per_game ?? 0).toFixed(1), da: (ta.ga_per_game ?? 0).toFixed(1) });
    if (th.possession_avg_pct != null && ta.possession_avg_pct != null) {
      items.push({ label: "Penguasaan Bola", h: th.possession_avg_pct, a: ta.possession_avg_pct, dh: `${th.possession_avg_pct}%`, da: `${ta.possession_avg_pct}%` });
    }
    if (th.shots_for_pg != null && ta.shots_for_pg != null) {
      items.push({ label: "Tembakan / Laga", h: th.shots_for_pg, a: ta.shots_for_pg, dh: `${th.shots_for_pg}`, da: `${ta.shots_for_pg}` });
    }
    if (th.sot_for_pg != null && ta.sot_for_pg != null) {
      items.push({ label: "Tepat Sasaran / Laga", h: th.sot_for_pg, a: ta.sot_for_pg, dh: `${th.sot_for_pg}`, da: `${ta.sot_for_pg}` });
    }
    el("comparisonBars").innerHTML = items.map((r) => {
      const tot = Math.max(0.01, Number(r.h) + Number(r.a));
      return `
        <div class="comp-row tabular">
          <div class="comp-top">
            <strong class="home-ink">${r.dh}</strong>
            <span class="comp-label">${r.label}</span>
            <strong class="away-ink text-right">${r.da}</strong>
          </div>
          <div class="comp-track">
            <div class="comp-left"><i style="width:${((Number(r.h) / tot) * 100).toFixed(1)}%"></i></div>
            <div class="comp-right"><i style="width:${((Number(r.a) / tot) * 100).toFixed(1)}%"></i></div>
          </div>
        </div>`;
    }).join("");
  }

  function renderKeyPlayers(homeName, awayName, kp) {
    el("kpHomeTitle").textContent = `Pemain Kunci · ${shortCode(homeName)}`;
    el("kpAwayTitle").textContent = `Pemain Kunci · ${shortCode(awayName)}`;
    const paint = (list) => (list && list.length)
      ? list.map((p) => `<li><strong>${p.name}</strong><span>${translatePos(p.position)} · ${p.summary}</span></li>`).join("")
      : `<li><span class="muted">Belum ada data kontribusi.</span></li>`;
    el("kpHomeList").innerHTML = paint(kp.home);
    el("kpAwayList").innerHTML = paint(kp.away);
  }

  function renderH2H(homeName, awayName, h2h) {
    const statusEl = el("h2hStatusNote");
    const box = el("h2hBody");
    if (!h2h || !h2h.has_met) {
      statusEl.textContent = "Belum pernah bertemu";
      box.innerHTML = `<p class="muted">Kedua tim belum pernah bertemu dalam ${h2h?.lookback_seasons || 5} musim terakhir di kompetisi ini.</p>`;
      return;
    }
    statusEl.textContent = `Sudah bertemu ${h2h.total_matches}×`;
    const tot = Math.max(1, h2h.total_matches);
    const wH = (h2h.home_wins / tot) * 100;
    const wD = (h2h.draws / tot) * 100;
    const wA = (h2h.away_wins / tot) * 100;

    const meetingsHtml = (h2h.recent_meetings || []).slice(0, 5).map((m) => `
      <li>
        <span class="h2h-date tabular">${m.date}</span>
        <div>
          <strong>${m.home_team} ${m.home_goals}–${m.away_goals} ${m.away_team}</strong>
          ${m.scorers?.length ? `<span class="h2h-scorers">${m.scorers.join(", ")}</span>` : ""}
        </div>
        <span class="meta-chip">${m.winner === "draw" ? "Seri" : m.winner === "home" ? shortCode(m.home_team) : shortCode(m.away_team)}</span>
      </li>`).join("");

    const playerChips = (h2h.active_player_h2h || []).length
      ? `<div class="h2h-players"><div class="mini-kicker">Pemain Aktif Pernah Mencetak Gol / Assist di H2H</div><div class="h2h-player-chips">${h2h.active_player_h2h.map((p) => `<span class="h2h-chip"><strong>${p.name}</strong> (${shortCode(p.team)}) · ${p.goals}G ${p.assists}A</span>`).join("")}</div></div>`
      : "";

    box.innerHTML = `
      <div class="h2h-record-nums tabular">
        <div><span class="stat-label">${shortCode(homeName)} Menang</span><strong class="home-ink">${h2h.home_wins}</strong></div>
        <div><span class="stat-label">Seri</span><strong>${h2h.draws}</strong></div>
        <div><span class="stat-label">${shortCode(awayName)} Menang</span><strong class="away-ink">${h2h.away_wins}</strong></div>
      </div>
      <div class="prop-bar"><span class="seg-home" style="width:${wH}%"></span><span class="seg-draw" style="width:${wD}%"></span><span class="seg-away" style="width:${wA}%"></span></div>
      <div class="h2h-goals-line tabular">Total gol pertemuan: <strong>${h2h.home_goals_total}</strong> (${shortCode(homeName)}) – <strong>${h2h.away_goals_total}</strong> (${shortCode(awayName)})</div>
      <ul class="h2h-meetings">${meetingsHtml}</ul>
      ${playerChips}
    `;
  }

  function renderScoreMatrix(mat, homeName, awayName) {
    const wrap = el("scoreMatrixWrap");
    if (!mat.length) { wrap.innerHTML = `<p class="muted">—</p>`; return; }
    const maxP = Math.max(...mat.flat(), 0.01);
    const hs = shortCode(homeName);
    const as = shortCode(awayName);
    let html = `<table class="score-matrix tabular"><thead><tr><th class="axis-home">${hs} \\ ${as}</th>`;
    for (let j = 0; j < mat[0].length; j++) html += `<th class="axis-away">${j}</th>`;
    html += `</tr></thead><tbody>`;
    for (let i = 0; i < mat.length; i++) {
      html += `<tr><th class="axis-home">${i}</th>`;
      for (let j = 0; j < mat[i].length; j++) {
        const p = mat[i][j];
        const k = Math.min(1, p / maxP);
        html += `<td style="background:rgba(27,73,101,${(0.04 + k * 0.78).toFixed(2)});color:${k > 0.55 ? "#fff" : "#121316"}">${(p * 100).toFixed(1)}%</td>`;
      }
      html += `</tr>`;
    }
    wrap.innerHTML = html + `</tbody></table>`;
  }

  // --- Navigation, Standalone Movement Mode & Stage Modes ---
  function teamDisplayName(side) {
    if (activeReport) return side === "home" ? activeReport.home_team : activeReport.away_team;
    return side === "home" ? "Tim Biru" : "Tim Merah";
  }

  function updateLiveModeLayout() {
    const hasMatch = Boolean(activeReport);
    const movementOnly = !hasMatch && (currentView === "live" || captureMode !== "idle");
    el("winProbSection").classList.toggle("hidden", !hasMatch);
    el("liveApiPossCell").classList.toggle("hidden", !hasMatch);
    el("liveApiShotsCell").classList.toggle("hidden", !hasMatch);
    el("realityStrip").classList.toggle("cols-2", !hasMatch);
    el("scoreboardWrap").classList.toggle("hidden", movementOnly);
    el("movementModePill").classList.toggle("hidden", !movementOnly);
    el("liveStageTitle").textContent = hasMatch ? "Analisis Lapangan & Video Langsung" : "Pemantauan Pergerakan & Garis Taktis";
    if (movementOnly) {
      el("mastheadLeague").textContent = "PEMANTAUAN LANGSUNG";
      el("mastheadMatch").textContent = "Mode Pergerakan Langsung";
    } else if (!hasMatch && currentOverview) {
      el("mastheadLeague").textContent = (currentOverview.league_name || currentOverview.league_code || "").replace(/\s*\(.*\)\s*$/, "").toUpperCase();
      const h = el("homeSelect").value, a = el("awaySelect").value;
      if (h && a && h !== a) el("mastheadMatch").textContent = `${h} vs ${a}`;
    }
  }

  function setShareButtonsState(active) {
    const btn = el("btnQuickShare");
    btn.classList.toggle("sharing", active);
    el("quickShareDot").classList.toggle("hidden", !active);
    el("quickShareText").textContent = active ? "Hentikan Share" : "Share Screen";
  }

  function switchView(v) {
    currentView = v;
    document.querySelectorAll(".view-tab").forEach((b) => b.classList.toggle("active", b.dataset.view === v));
    el("viewPrematch").classList.toggle("hidden", v !== "prematch");
    el("viewLive").classList.toggle("hidden", v !== "live");
    el("viewPlayers").classList.toggle("hidden", v !== "players");
    updateLiveModeLayout();
    if (v === "live") {
      if (lastTelemetry) drawPitchMinimap(lastTelemetry);
      else drawPitchBase(pCtx, pitchCanvas.width, pitchCanvas.height);
      if (captureMode !== "idle" && stageMode !== "pitch") drawOverlayOnCanvas(vCtx, videoCanvas, lastTelemetry);
    }
  }
  function setStageMode(mode) {
    stageMode = mode;
    document.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.stagemode === mode));
    el("stageFrames").className = `stage-frames mode-${mode}`;
  }
  document.querySelectorAll(".view-tab").forEach((b) => (b.onclick = () => switchView(b.dataset.view)));
  document.querySelectorAll(".seg-btn").forEach((b) => (b.onclick = () => setStageMode(b.dataset.stagemode)));
  el("btnMatchPicker").onclick = () => switchView("prematch");
  el("btnGoLive").onclick = () => switchView("live");

  // --- 8-Second Continuous Live API Polling (fallback when WS isn't open) ---
  function startHttpLivePolling() {
    if (httpPollTimer) clearInterval(httpPollTimer);
    if (!boundEventId) return;
    httpPollTimer = setInterval(async () => {
      if (!apiSyncEnabled || !boundEventId) return;
      if (ws && ws.readyState === WebSocket.OPEN) return; // WS loop handles 8s push
      try {
        const res = await api("/api/live/tick");
        if (res.active) applyLiveApiTick(res.tick, res.inplay);
      } catch (_) {}
    }, 8000);
  }

  function applyLiveApiTick(tick, inplay) {
    if (tick?.fetched_at_wib) el("liveTimestamp").textContent = `Live API · ${tick.fetched_at_wib}`;
    const ls = tick?.live_stats || {};
    if (ls.possession_home != null && ls.possession_away != null) {
      el("liveApiPoss").textContent = `${ls.possession_home}% – ${ls.possession_away}%`;
    }
    if (ls.shots_home != null && ls.shots_away != null) {
      el("liveApiShots").textContent = `${ls.shots_home}(${ls.sot_home ?? 0}) – ${ls.shots_away}(${ls.sot_away ?? 0})`;
    }
    if (inplay) updateWinProbability(inplay);
  }

  el("btnApiSyncToggle").onclick = async () => {
    apiSyncEnabled = !apiSyncEnabled;
    el("btnApiSyncToggle").classList.toggle("off", !apiSyncEnabled);
    el("apiSyncDot").className = `status-dot ${apiSyncEnabled ? "dot-live" : "dot-off"}`;
    await api("/api/match/state", { method: "POST", body: JSON.stringify({ action: "set_api_sync", api_sync_enabled: apiSyncEnabled }) });
  };

  // --- Drawer & Popover ---
  const openDrawer = () => {
    el("drawerBackdrop").classList.remove("hidden");
    el("cameraDrawer").classList.remove("hidden");
    drawRefPitch();
    if (captureMode !== "idle") drawOverlayOnCanvas(cCtx, calibCanvas, lastTelemetry);
  };
  const closeDrawer = () => { el("drawerBackdrop").classList.add("hidden"); el("cameraDrawer").classList.add("hidden"); };
  el("btnOpenDrawer").onclick = openDrawer;
  el("btnOpenDrawerFromVideo").onclick = openDrawer;
  el("btnCalibHint").onclick = () => { openDrawer(); if (captureMode !== "idle") startCalibMode(); };
  el("btnCloseDrawer").onclick = closeDrawer;
  el("drawerBackdrop").onclick = closeDrawer;

  const scoreBtn = el("btnScoreToggle");
  const popover = el("scorePopover");
  const togglePopover = (f) => {
    const show = f !== undefined ? f : popover.classList.contains("hidden");
    popover.classList.toggle("hidden", !show);
    scoreBtn.setAttribute("aria-expanded", show ? "true" : "false");
  };
  scoreBtn.onclick = (e) => { e.stopPropagation(); togglePopover(); };
  el("btnClosePopover").onclick = () => togglePopover(false);
  popover.onclick = (e) => e.stopPropagation();
  document.addEventListener("click", () => togglePopover(false));
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") { togglePopover(false); closeDrawer(); } });

  el("btnClockPlayPause").onclick = () => sendMatchAction({ action: clockRunning ? "pause" : "resume" });
  document.querySelectorAll("[data-match]").forEach((btn) => (btn.onclick = () => sendMatchAction({ action: btn.dataset.match })));
  el("btnMinMinus").onclick = () => sendMatchAction({ action: "set_minute", minute: Math.max(0, (lastTelemetry?.inplay?.minute ?? 0) - 1) });
  el("btnMinPlus").onclick = () => sendMatchAction({ action: "set_minute", minute: Math.min(125, (lastTelemetry?.inplay?.minute ?? 0) + 1) });
  el("delaySlider").oninput = (e) => {
    const v = Number(e.target.value);
    el("delayVal").textContent = `${v} dtk`;
    sendMatchAction({ action: "set_delay", display_delay_s: v });
  };
  async function sendMatchAction(body) {
    try {
      const res = await api("/api/match/state", { method: "POST", body: JSON.stringify(body) });
      clockRunning = Boolean(res.clock_running);
      el("clockIcon").textContent = clockRunning ? "❚❚" : "▶";
      el("btnClockPlayPause").classList.toggle("running", clockRunning);
      if (res.inplay) updateWinProbability(res.inplay);
    } catch (err) { console.error(err); }
  }
  el("weightsSelect").onchange = async (e) => api("/api/cv/weights", { method: "POST", body: JSON.stringify({ weights_path: e.target.value }) });
  el("btnSwapTeams").onclick = () => api("/api/cv/swap_teams", { method: "POST" });

  // --- WebSocket & Screen Capture (0ms Preview, Auto-Reconnect, Instant Share Screen) ---
  function getStreamCanvasSize() {
    const vw = videoEl.videoWidth || lastTelemetry?.frame_w || 960;
    const vh = videoEl.videoHeight || lastTelemetry?.frame_h || 540;
    const tw = Math.min(960, vw);
    return { tw, th: Math.max(1, Math.round(vh * (tw / vw))) };
  }

  function startPreviewLoop() {
    if (previewRafId !== null) return;
    const render = () => {
      if (captureMode !== "browser") { previewRafId = null; return; }
      if (currentView === "live" && stageMode !== "pitch") drawOverlayOnCanvas(vCtx, videoCanvas, lastTelemetry);
      if (!el("cameraDrawer").classList.contains("hidden")) drawOverlayOnCanvas(cCtx, calibCanvas, lastTelemetry);
      previewRafId = requestAnimationFrame(render);
    };
    previewRafId = requestAnimationFrame(render);
  }

  function scheduleWsReconnect() {
    if (reconnectTimer || captureMode !== "browser" || !screenStream) return;
    if (!screenStream.getVideoTracks().some((t) => t.readyState === "live")) return;
    el("liveCamLabel").textContent = "Menghubungkan ulang…";
    el("camStatusDot").className = "status-dot dot-warn";
    reconnectTimer = setTimeout(async () => {
      reconnectTimer = null;
      if (captureMode !== "browser" || !screenStream) return;
      try { await ensureWs(); el("liveCamLabel").textContent = "Aktif (Memproses…)"; }
      catch (_) { scheduleWsReconnect(); }
    }, 1500);
  }

  function ensureWs() {
    if (ws && ws.readyState === WebSocket.OPEN) return Promise.resolve(ws);
    if (ws && ws.readyState === WebSocket.CONNECTING) {
      return new Promise((resolve, reject) => {
        ws.addEventListener("open", () => resolve(ws), { once: true });
        ws.addEventListener("error", (e) => reject(e), { once: true });
      });
    }
    return new Promise((resolve, reject) => {
      const proto = location.protocol === "https:" ? "wss:" : "ws:";
      const sock = new WebSocket(`${proto}//${location.host}/ws/live`);
      ws = sock;
      sock.onopen = () => { inFlight = false; resolve(sock); };
      sock.onerror = (e) => reject(e);
      sock.onclose = () => {
        inFlight = false;
        if (ws !== sock) return;
        ws = null;
        if (captureMode === "browser" && screenStream && screenStream.getVideoTracks().some((t) => t.readyState === "live")) {
          scheduleWsReconnect();
        } else if (captureMode !== "idle") {
          stopCapture();
        }
      };
      sock.onmessage = (ev) => {
        const msg = JSON.parse(ev.data);
        if (msg.type === "telemetry") { inFlight = false; handleTelemetry(msg); }
        else if (msg.type === "live_api_tick") applyLiveApiTick(msg.tick, msg.inplay);
        else if (msg.type === "error") { inFlight = false; console.warn("WS frame error:", msg.detail); }
      };
    });
  }
  el("btnQuickShare").onclick = () => (captureMode === "idle" ? startBrowserShare() : stopCapture());
  el("btnQuickShareVideo").onclick = startBrowserShare;
  el("btnDirectShareEmpty").onclick = startBrowserShare;
  el("btnShareBrowser").onclick = startBrowserShare;
  el("btnShareMss").onclick = startMssCapture;
  el("btnSwitchMssBanner").onclick = () => { el("drmBanner").classList.add("hidden"); startMssCapture(); };
  el("btnDismissDrm").onclick = () => el("drmBanner").classList.add("hidden");
  el("btnStopCapture").onclick = stopCapture;

  async function startBrowserShare() {
    let stream;
    try {
      stream = await navigator.mediaDevices.getDisplayMedia({ video: { frameRate: { ideal: 15, max: 20 } }, audio: false });
    } catch (err) {
      alert("Berbagi layar dibatalkan: " + err.message);
      return;
    }
    stopCapture();
    screenStream = stream;
    videoEl.srcObject = screenStream;
    await videoEl.play();
    screenStream.getVideoTracks()[0].onended = stopCapture;

    captureMode = "browser";
    lastTelemetry = null;
    setShareButtonsState(true);
    el("videoEmpty").classList.add("hidden");
    el("calibPreviewEmpty").classList.add("hidden");
    el("camStatusDot").className = "status-dot dot-warn";
    el("liveCamLabel").textContent = "Menghubungkan…";
    setStageMode("split"); // Automatic Split view (Video with lines + 2D Pitch)
    switchView("live");

    // 0ms client-side preview onto both Video and Kamera & Kalibrasi canvases before WS responds
    startPreviewLoop();
    try {
      await ensureWs();
      el("liveCamLabel").textContent = "Aktif (Memproses…)";
    } catch (_) {
      scheduleWsReconnect();
    }

    sendTimer = setInterval(() => {
      if (captureMode !== "browser" || inFlight || !ws || ws.readyState !== WebSocket.OPEN) return;
      if (!videoEl.videoWidth || !videoEl.videoHeight) return;
      const { tw, th } = getStreamCanvasSize();
      if (offCanvas.width !== tw || offCanvas.height !== th) { offCanvas.width = tw; offCanvas.height = th; }
      offCtx.drawImage(videoEl, 0, 0, tw, th);
      inFlight = true;
      offCanvas.toBlob((blob) => {
        if (blob && ws && ws.readyState === WebSocket.OPEN) ws.send(blob);
        else inFlight = false;
      }, "image/jpeg", 0.72);
    }, 100);
  }

  async function startMssCapture() {
    stopCapture();
    try {
      await ensureWs();
      captureMode = "mss";
      lastTelemetry = null;
      setShareButtonsState(true);
      el("videoEmpty").classList.add("hidden");
      el("calibPreviewEmpty").classList.add("hidden");
      el("camStatusDot").className = "status-dot dot-warn";
      el("liveCamLabel").textContent = "Aktif (Memproses…)";
      ws.send(JSON.stringify({ type: "start_mss", monitor_index: 1 }));
      setStageMode("split");
      switchView("live");
    } catch (err) { alert("Gagal tangkap layar Windows: " + err.message); }
  }

  function stopCapture() {
    if (reconnectTimer) { clearTimeout(reconnectTimer); reconnectTimer = null; }
    if (previewRafId !== null) { cancelAnimationFrame(previewRafId); previewRafId = null; }
    if (sendTimer) { clearInterval(sendTimer); sendTimer = null; }
    if (screenStream) { screenStream.getTracks().forEach((t) => t.stop()); screenStream = null; }
    if (ws && ws.readyState === WebSocket.OPEN && captureMode === "mss") ws.send(JSON.stringify({ type: "stop_mss" }));
    captureMode = "idle";
    inFlight = false;
    setShareButtonsState(false);
    el("camStatusDot").className = "status-dot dot-off";
    el("liveCamLabel").textContent = "Belum Aktif";
    el("videoEmpty").classList.remove("hidden");
    el("calibPreviewEmpty").classList.remove("hidden");
    updateLiveModeLayout();
  }

  // --- Calibration & OCR ---
  function startCalibMode() { ocrMode = false; el("ocrControls").classList.add("hidden"); calibMode = true; calibPoints = []; el("calibControls").classList.remove("hidden"); updateCalibUi(); drawRefPitch(); }
  el("btnCalibrate").onclick = startCalibMode;
  el("btnCancelCalib").onclick = () => { calibMode = false; el("calibControls").classList.add("hidden"); };
  el("btnClearCalib").onclick = async () => { await api("/api/calibration/clear", { method: "POST" }); el("diagCalib").textContent = "Belum dikalibrasi"; };
  el("landmarkSelect").onchange = (e) => { selectedLandmarkKey = e.target.value; drawRefPitch(); };
  el("btnApplyCalib").onclick = async () => {
    if (calibPoints.length < 4) return;
    try {
      await api("/api/calibration/homography", { method: "POST", body: JSON.stringify({ image_points: calibPoints.map((p) => p.img), pitch_points: calibPoints.map((p) => p.pitch) }) });
      calibMode = false; el("calibControls").classList.add("hidden"); el("diagCalib").textContent = "Terkalibrasi";
    } catch (err) { alert("Kalibrasi gagal: " + err.message); }
  };
  el("btnSetOcr").onclick = () => { calibMode = false; el("calibControls").classList.add("hidden"); ocrMode = true; el("ocrControls").classList.remove("hidden"); };
  el("btnCancelOcr").onclick = () => { ocrMode = false; el("ocrControls").classList.add("hidden"); };
  el("btnClearOcr").onclick = async () => { ocrRoiNorm = null; await api("/api/calibration/scoreboard_roi", { method: "POST", body: JSON.stringify({ roi_norm: null }) }); el("ocrStatusText").textContent = "Nonaktif."; ocrMode = false; el("ocrControls").classList.add("hidden"); };

  function drawRefPitch() {
    const W = refPitchCanvas.width, H = refPitchCanvas.height;
    drawPitchBase(rpCtx, W, H);
    const toX = (mx) => (mx / PITCH_L) * W, toY = (my) => H - (my / PITCH_W) * H;
    Object.entries(landmarks).forEach(([k, [mx, my]]) => {
      const px = toX(mx), py = toY(my), done = calibPoints.findIndex((p) => p.key === k);
      rpCtx.beginPath(); rpCtx.arc(px, py, k === selectedLandmarkKey || done >= 0 ? 7 : 4.5, 0, Math.PI * 2);
      rpCtx.fillStyle = done >= 0 ? "#1f6e43" : k === selectedLandmarkKey ? GOLD : "#fff"; rpCtx.fill();
      rpCtx.lineWidth = 1.6; rpCtx.strokeStyle = "#121316"; rpCtx.stroke();
      if (done >= 0) { rpCtx.fillStyle = "#fff"; rpCtx.font = "bold 9px sans-serif"; rpCtx.textAlign = "center"; rpCtx.fillText(String(done + 1), px, py + 3); }
    });
    rpCtx.textAlign = "left";
  }
  refPitchCanvas.addEventListener("click", (ev) => {
    const r = refPitchCanvas.getBoundingClientRect();
    const cx = ((ev.clientX - r.left) / r.width) * refPitchCanvas.width, cy = ((ev.clientY - r.top) / r.height) * refPitchCanvas.height;
    let bestK = null, bestD = 9999;
    Object.entries(landmarks).forEach(([k, [mx, my]]) => {
      const d = Math.hypot((mx / PITCH_L) * refPitchCanvas.width - cx, refPitchCanvas.height - (my / PITCH_W) * refPitchCanvas.height - cy);
      if (d < bestD) { bestD = d; bestK = k; }
    });
    if (bestK && bestD <= 28) { selectedLandmarkKey = bestK; el("landmarkSelect").value = bestK; drawRefPitch(); }
  });
  function calibCoords(ev) {
    const r = calibCanvas.getBoundingClientRect();
    const nx = Math.max(0, Math.min(1, (ev.clientX - r.left) / r.width)), ny = Math.max(0, Math.min(1, (ev.clientY - r.top) / r.height));
    const sz = getStreamCanvasSize();
    const fw = lastTelemetry?.frame_w || sz.tw;
    const fh = lastTelemetry?.frame_h || sz.th;
    return { nx, ny, px: nx * fw, py: ny * fh };
  }
  calibCanvas.addEventListener("mousedown", (ev) => {
    const c = calibCoords(ev);
    if (calibMode) {
      const k = selectedLandmarkKey || el("landmarkSelect").value;
      if (!landmarks[k]) return;
      calibPoints.push({ img: [c.px, c.py], pitch: landmarks[k], key: k, label: LANDMARK_LABELS[k] || k });
      const sel = el("landmarkSelect");
      if (sel.selectedIndex < sel.options.length - 1) { sel.selectedIndex += 1; selectedLandmarkKey = sel.value; }
      updateCalibUi(); drawRefPitch(); drawOverlayOnCanvas(cCtx, calibCanvas, lastTelemetry);
    } else if (ocrMode) ocrDragStart = c;
  });
  calibCanvas.addEventListener("mouseup", async (ev) => {
    if (!ocrMode || !ocrDragStart) return;
    const c = calibCoords(ev);
    const x1 = Math.min(ocrDragStart.nx, c.nx), y1 = Math.min(ocrDragStart.ny, c.ny), x2 = Math.max(ocrDragStart.nx, c.nx), y2 = Math.max(ocrDragStart.ny, c.ny);
    ocrDragStart = null;
    if (x2 - x1 >= 0.02 && y2 - y1 >= 0.01) {
      ocrRoiNorm = [x1, y1, x2, y2];
      await api("/api/calibration/scoreboard_roi", { method: "POST", body: JSON.stringify({ roi_norm: ocrRoiNorm }) });
      el("ocrStatusText").textContent = "Area papan skor tersimpan.";
    }
  });
  function updateCalibUi() {
    el("calibStep").textContent = `${calibPoints.length}/4`;
    el("calibChips").innerHTML = calibPoints.map((p, i) => `<span class="calib-chip">${i + 1}. ${p.label}</span>`).join("");
    el("btnApplyCalib").disabled = calibPoints.length < 4;
  }

  // --- Telemetry + Tactical Broadcast Lines Renderer ---
  function handleTelemetry(t) {
    lastTelemetry = t;
    if (t.drm_black_detected) {
      el("drmBanner").classList.remove("hidden");
      el("camStatusDot").className = "status-dot dot-err";
      el("liveCamLabel").textContent = "Layar Hitam (DRM)";
      return;
    }
    el("diagFps").textContent = `${t.fps.toFixed(1)} FPS (${t.proc_ms.toFixed(0)} ms)`;
    el("diagCalib").textContent = t.camera?.calibrated ? "Terkalibrasi" : "Belum dikalibrasi";
    el("camStatusDot").className = `status-dot ${t.camera?.tactical_view ? "dot-live" : "dot-warn"}`;
    el("liveCamLabel").textContent = t.camera?.tactical_view ? (t.camera.calibrated ? "Aktif (Terkalibrasi)" : "Aktif (Belum Kalibrasi)") : "Jeda (Replay)";
    if (t.live_api) applyLiveApiTick(t.live_api, null);

    if (t.capture_mode === "mss" && t.preview_jpeg_b64) {
      lastFrameImg.onload = () => {
        if (currentView === "live" && stageMode !== "pitch") drawOverlayOnCanvas(vCtx, videoCanvas, lastTelemetry);
        if (!el("cameraDrawer").classList.contains("hidden")) drawOverlayOnCanvas(cCtx, calibCanvas, lastTelemetry);
      };
      lastFrameImg.src = "data:image/jpeg;base64," + t.preview_jpeg_b64;
    } else {
      if (currentView === "live" && stageMode !== "pitch") drawOverlayOnCanvas(vCtx, videoCanvas, t);
      if (!el("cameraDrawer").classList.contains("hidden")) drawOverlayOnCanvas(cCtx, calibCanvas, t);
    }
    drawPitchMinimap(t);
    updateWinProbability(t.inplay);
    el("liveBoxEntries").textContent = `${t.tactical?.box_entries?.home ?? 0} – ${t.tactical?.box_entries?.away ?? 0}`;
    updateActionAndGap(t.actions);
    updateGoalChance(t.actions, t.last_shot_alert);
    updateSpeedStamina(t.kinematics);
  }

  function drawLineWithBadge(ctx, x1, y1, x2, y2, color, label, dashed = false, width = 2.6) {
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    if (dashed) ctx.setLineDash([7, 5]);
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();
    ctx.setLineDash([]);
    // Arrowhead
    const ang = Math.atan2(y2 - y1, x2 - x1);
    const ah = 9;
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.moveTo(x2, y2);
    ctx.lineTo(x2 - ah * Math.cos(ang - 0.42), y2 - ah * Math.sin(ang - 0.42));
    ctx.lineTo(x2 - ah * Math.cos(ang + 0.42), y2 - ah * Math.sin(ang + 0.42));
    ctx.closePath();
    ctx.fill();
    if (label) {
      const mx = (x1 + x2) / 2, my = (y1 + y2) / 2;
      ctx.font = "bold 11px sans-serif";
      const tw = ctx.measureText(label).width + 10;
      ctx.fillStyle = color;
      ctx.fillRect(mx - tw / 2, my - 9, tw, 18);
      ctx.fillStyle = "#ffffff";
      ctx.textAlign = "center";
      ctx.fillText(label, mx, my + 4);
    }
    ctx.restore();
  }

  function drawOverlayOnCanvas(ctx, canvas, t) {
    const sz = getStreamCanvasSize();
    const fw = t?.frame_w || sz.tw;
    const fh = t?.frame_h || sz.th;
    if (canvas.width !== fw || canvas.height !== fh) { canvas.width = fw; canvas.height = fh; }
    if (captureMode === "browser" && videoEl.readyState >= 2) ctx.drawImage(videoEl, 0, 0, fw, fh);
    else if (captureMode === "mss" && lastFrameImg.complete && lastFrameImg.naturalWidth > 0) ctx.drawImage(lastFrameImg, 0, 0, fw, fh);

    if (t) {
      // 0. Player movement trails & directional velocity arrows (visible even without ball lock/calibration)
      (t.tracks || []).forEach((p) => {
        if (p.team === "ball") return;
        const isHome = p.team === "home" || p.team === "gk_home";
        const moveCol = p.team === "referee" ? GOLD : isHome ? "#38bdf8" : "#f87171";
        if (Array.isArray(p.trail_px) && p.trail_px.length >= 2) {
          ctx.save();
          ctx.strokeStyle = moveCol;
          ctx.globalAlpha = 0.55;
          ctx.lineWidth = 2;
          ctx.beginPath();
          p.trail_px.forEach(([tx, ty], i) => (i === 0 ? ctx.moveTo(tx, ty) : ctx.lineTo(tx, ty)));
          ctx.stroke();
          ctx.restore();
        }
        if (Array.isArray(p.move_to_px) && Array.isArray(p.bbox) && p.bbox.length === 4) {
          drawLineWithBadge(ctx, (p.bbox[0] + p.bbox[2]) / 2, p.bbox[3], p.move_to_px[0], p.move_to_px[1], moveCol, "", false, 2);
        }
      });

      const vl = t.actions?.visual_lines || {};
      // 1. Defensive Gap corridor polygon + dashed CELAH % arrow
      if (vl.gap?.img_def_a && vl.gap?.img_def_b && vl.gap?.img_pocket) {
        ctx.save();
        ctx.fillStyle = "rgba(15, 118, 110, 0.28)";
        ctx.strokeStyle = GAP_TEAL;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(vl.gap.img_from[0], vl.gap.img_from[1]);
        ctx.lineTo(vl.gap.img_def_a[0], vl.gap.img_def_a[1]);
        ctx.lineTo(vl.gap.img_pocket[0], vl.gap.img_pocket[1]);
        ctx.lineTo(vl.gap.img_def_b[0], vl.gap.img_def_b[1]);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
        ctx.restore();
        drawLineWithBadge(ctx, vl.gap.img_from[0], vl.gap.img_from[1], vl.gap.img_pocket[0], vl.gap.img_pocket[1], GAP_TEAL, `CELAH ${Math.round(vl.gap.entry_pct)}%`, true, 2.8);
      }

      // 2. Shooting cone + line TEMBAK % near goal
      if (vl.shoot?.img_from && vl.shoot?.img_post_top && vl.shoot?.img_post_bot) {
        ctx.save();
        ctx.fillStyle = "rgba(181, 43, 39, 0.18)";
        ctx.beginPath();
        ctx.moveTo(vl.shoot.img_from[0], vl.shoot.img_from[1]);
        ctx.lineTo(vl.shoot.img_post_top[0], vl.shoot.img_post_top[1]);
        ctx.lineTo(vl.shoot.img_post_bot[0], vl.shoot.img_post_bot[1]);
        ctx.closePath();
        ctx.fill();
        ctx.restore();
        drawLineWithBadge(ctx, vl.shoot.img_from[0], vl.shoot.img_from[1], vl.shoot.img_to[0], vl.shoot.img_to[1], AWAY_INK, `TEMBAK ${Math.round(vl.shoot.pct)}%`, false, 2.6);
      }

      // 3. Max 2 best Pass lines OPER %
      (vl.pass_top2 || []).forEach((opt) => {
        if (opt.img_from && opt.img_to) {
          drawLineWithBadge(ctx, opt.img_from[0], opt.img_from[1], opt.img_to[0], opt.img_to[1], HOME_INK, `OPER ${Math.round(opt.xpass_pct)}%`, false, 2.5);
        }
      });

      // 4. Player boxes + ball
      (t.tracks || []).forEach((p) => {
        if (!p.bbox || p.bbox.length < 4) return;
        const [x1, y1, x2, y2] = p.bbox;
        if (p.team === "ball") {
          ctx.save(); ctx.strokeStyle = "#f4c430"; ctx.lineWidth = 2.5;
          if (!p.is_detected) ctx.setLineDash([4, 3]);
          ctx.beginPath(); ctx.arc((x1 + x2) / 2, (y1 + y2) / 2, Math.max(7, (x2 - x1) / 2 + 3), 0, Math.PI * 2); ctx.stroke(); ctx.restore();
          return;
        }
        const isHome = p.team === "home" || p.team === "gk_home";
        ctx.strokeStyle = p.team === "referee" ? GOLD : isHome ? "#38bdf8" : "#f87171";
        ctx.lineWidth = p.track_id === t.actions?.carrier_track_id ? 3 : 1.6;
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      });

      // 5. Body-lean arrow on ball carrier
      if (vl.lean?.img_arrow_from && vl.lean?.img_arrow_to) {
        drawLineWithBadge(ctx, vl.lean.img_arrow_from[0], vl.lean.img_arrow_from[1], vl.lean.img_arrow_to[0], vl.lean.img_arrow_to[1], "#f4c430", "", false, 3.2);
      }
    }

    calibPoints.forEach((cp, idx) => {
      ctx.fillStyle = GOLD; ctx.beginPath(); ctx.arc(cp.img[0], cp.img[1], 7, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = "#121316"; ctx.lineWidth = 1.5; ctx.stroke();
      ctx.fillStyle = "#121316"; ctx.font = "bold 10px sans-serif"; ctx.textAlign = "center"; ctx.fillText(String(idx + 1), cp.img[0], cp.img[1] + 3.5);
    });
    ctx.textAlign = "left";
    if (ocrRoiNorm) {
      const [x1, y1, x2, y2] = ocrRoiNorm;
      ctx.strokeStyle = "#1f6e43"; ctx.lineWidth = 2.5; ctx.strokeRect(x1 * fw, y1 * fh, (x2 - x1) * fw, (y2 - y1) * fh);
    }
  }

  function drawPitchBase(ctx, W, H) {
    const toX = (mx) => (mx / PITCH_L) * W, toY = (my) => H - (my / PITCH_W) * H;
    ctx.fillStyle = "#eef2ea"; ctx.fillRect(0, 0, W, H);
    for (let i = 0; i < 12; i++) if (i % 2 === 0) { ctx.fillStyle = "#e5ece0"; ctx.fillRect((i * W) / 12, 0, W / 12, H); }
    ctx.fillStyle = "rgba(201,150,43,0.14)";
    ctx.fillRect(toX(70), toY(45.33), toX(87.5) - toX(70), toY(22.67) - toY(45.33));
    ctx.strokeStyle = "#495246"; ctx.lineWidth = 1.4; ctx.strokeRect(1, 1, W - 2, H - 2);
    ctx.beginPath(); ctx.moveTo(toX(52.5), 0); ctx.lineTo(toX(52.5), H); ctx.stroke();
    ctx.beginPath(); ctx.arc(toX(52.5), toY(34), (9.15 / PITCH_L) * W, 0, Math.PI * 2); ctx.stroke();
    ctx.fillStyle = "#495246"; [[11, 34], [52.5, 34], [94, 34]].forEach(([sx, sy]) => { ctx.beginPath(); ctx.arc(toX(sx), toY(sy), 2.5, 0, Math.PI * 2); ctx.fill(); });
    ctx.strokeRect(toX(0), toY(54.16), toX(16.5), toY(13.84) - toY(54.16));
    ctx.strokeRect(toX(88.5), toY(54.16), toX(105) - toX(88.5), toY(13.84) - toY(54.16));
    ctx.strokeRect(toX(0), toY(43.16), toX(5.5), toY(24.84) - toY(43.16));
    ctx.strokeRect(toX(99.5), toY(43.16), toX(105) - toX(99.5), toY(24.84) - toY(43.16));
  }

  function drawPitchMinimap(t) {
    const W = pitchCanvas.width, H = pitchCanvas.height;
    drawPitchBase(pCtx, W, H);
    const toX = (mx) => (mx / PITCH_L) * W, toY = (my) => H - (my / PITCH_W) * H;
    const grid = t.pitch_control?.grid;
    if (grid?.length) {
      const ny = grid.length, nx = grid[0].length, cw = W / nx, ch = H / ny;
      for (let iy = 0; iy < ny; iy++) {
        for (let ix = 0; ix < nx; ix++) {
          const pH = grid[iy][ix] / 100.0;
          pCtx.fillStyle = pH >= 0.5 ? `rgba(27,73,101,${(Math.abs(pH - 0.5) * 0.42).toFixed(2)})` : `rgba(181,43,39,${(Math.abs(pH - 0.5) * 0.42).toFixed(2)})`;
          pCtx.fillRect(ix * cw, H - (iy + 1) * ch, cw + 0.5, ch + 0.5);
        }
      }
      el("liveSpaceHome").textContent = `${Math.round(t.pitch_control.home_pct)}%`;
      el("liveSpaceAway").textContent = `${Math.round(t.pitch_control.away_pct)}%`;
    }

    const vl = t.actions?.visual_lines || {};
    if (vl.gap) {
      pCtx.save();
      pCtx.fillStyle = "rgba(15,118,110,0.22)";
      pCtx.beginPath();
      pCtx.moveTo(toX(vl.gap.from_xy[0]), toY(vl.gap.from_xy[1]));
      pCtx.lineTo(toX(vl.gap.defender_a_xy[0]), toY(vl.gap.defender_a_xy[1]));
      pCtx.lineTo(toX(vl.gap.pocket_xy[0]), toY(vl.gap.pocket_xy[1]));
      pCtx.lineTo(toX(vl.gap.defender_b_xy[0]), toY(vl.gap.defender_b_xy[1]));
      pCtx.closePath();
      pCtx.fill();
      pCtx.restore();
      drawLineWithBadge(pCtx, toX(vl.gap.from_xy[0]), toY(vl.gap.from_xy[1]), toX(vl.gap.pocket_xy[0]), toY(vl.gap.pocket_xy[1]), GAP_TEAL, `CELAH ${Math.round(vl.gap.entry_pct)}%`, true, 2.2);
    }
    if (vl.shoot) {
      drawLineWithBadge(pCtx, toX(vl.shoot.from_xy[0]), toY(vl.shoot.from_xy[1]), toX(vl.shoot.to_xy[0]), toY(vl.shoot.to_xy[1]), AWAY_INK, `TEMBAK ${Math.round(vl.shoot.pct)}%`, false, 2.2);
    }
    (vl.pass_top2 || []).forEach((opt) => {
      drawLineWithBadge(pCtx, toX(opt.from_xy[0]), toY(opt.from_xy[1]), toX(opt.to_xy[0]), toY(opt.to_xy[1]), HOME_INK, `OPER ${Math.round(opt.xpass_pct)}%`, false, 2.1);
    });
    if (vl.lean) {
      drawLineWithBadge(pCtx, toX(vl.lean.pitch_arrow_from[0]), toY(vl.lean.pitch_arrow_from[1]), toX(vl.lean.pitch_arrow_to[0]), toY(vl.lean.pitch_arrow_to[1]), "#121316", "", false, 2.6);
    }

    (t.tracks || []).forEach((p) => {
      const px = toX(p.x), py = toY(p.y);
      if (p.team === "ball") {
        pCtx.fillStyle = "#121316"; pCtx.strokeStyle = "#f4c430"; pCtx.lineWidth = 2.2;
        pCtx.beginPath(); pCtx.arc(px, py, 5.5, 0, Math.PI * 2); pCtx.fill(); pCtx.stroke(); return;
      }
      const isHome = p.team === "home" || p.team === "gk_home";
      pCtx.fillStyle = p.team === "referee" ? "#fff" : isHome ? HOME_INK : AWAY_INK;
      pCtx.strokeStyle = p.track_id === t.actions?.carrier_track_id ? "#f4c430" : "#121316";
      pCtx.lineWidth = p.track_id === t.actions?.carrier_track_id ? 2.8 : 1.5;
      pCtx.beginPath(); pCtx.arc(px, py, p.track_id === t.actions?.carrier_track_id ? 8 : 6.5, 0, Math.PI * 2); pCtx.fill(); pCtx.stroke();
    });
  }

  function updateWinProbability(ip) {
    if (!ip) return;
    el("sbClock").textContent = formatClock(ip.minute);
    el("sbHomeGoals").textContent = String(ip.home_goals);
    el("sbAwayGoals").textContent = String(ip.away_goals);
    const reds = [];
    for (let i = 0; i < (ip.home_red || 0); i++) reds.push(`<i class="red-pip"></i>`);
    for (let i = 0; i < (ip.away_red || 0); i++) reds.push(`<i class="red-pip"></i>`);
    el("sbRedBadges").innerHTML = reds.join("");

    const pH = ip.p_home * 100, pD = ip.p_draw * 100, pA = ip.p_away * 100;
    el("wpHome").textContent = `${pH.toFixed(0)}%`;
    el("wpDraw").textContent = `${pD.toFixed(0)}%`;
    el("wpAway").textContent = `${pA.toFixed(0)}%`;
    el("liveBarHome").style.width = `${pH}%`;
    el("liveBarDraw").style.width = `${pD}%`;
    el("liveBarAway").style.width = `${pA}%`;
    el("livePhaseLabel").textContent = translatePhase(ip.phase);

    const koEl = el("knockoutLine");
    if (ip.knockout_advance_home != null) { koEl.classList.remove("hidden"); koEl.textContent = `Peluang lolos ${activeReport?.home_team || "Kandang"}: ${(ip.knockout_advance_home * 100).toFixed(0)}%`; }
    else koEl.classList.add("hidden");

    const cv = el("ribbonCanvas"), ctx = cv.getContext("2d"), W = cv.width, H = cv.height;
    ctx.clearRect(0, 0, W, H); ctx.fillStyle = "#f5f4ef"; ctx.fillRect(0, 0, W, H);
    ctx.strokeStyle = "#dfddd4"; ctx.beginPath(); ctx.moveTo(0, H / 2); ctx.lineTo(W, H / 2); ctx.stroke();
    const hist = ip.history || [];
    if (hist.length < 2) return;
    [["p_home", HOME_INK], ["p_draw", DRAW_INK], ["p_away", AWAY_INK]].forEach(([k, col]) => {
      ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.beginPath();
      hist.forEach((pt, i) => { const x = 6 + (pt.minute / 95.0) * (W - 12), y = H - pt[k] * (H - 12) - 6; if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y); });
      ctx.stroke();
      const last = hist[hist.length - 1];
      ctx.fillStyle = col; ctx.beginPath(); ctx.arc(6 + (last.minute / 95.0) * (W - 12), H - last[k] * (H - 12) - 6, 3, 0, Math.PI * 2); ctx.fill();
    });
  }

  function updateActionAndGap(act) {
    if (!act?.active) {
      el("carrierLabel").textContent = act?.reason === "classifying_teams" ? "Mengenali warna tim…" : "Menunggu pemain";
      el("leanLabel").textContent = "—";
      el("gapPctLabel").textContent = "—";
      return;
    }
    const teamName = teamDisplayName(act.possessing_team);
    const srcTag = act.carrier_source === "movement_focus" ? " (Fokus Gerak)" : act.carrier_source === "carrier_lock" ? " (Kunci)" : "";
    el("carrierLabel").textContent = `#${act.carrier_track_id} · ${teamName}${srcTag}`;
    el("leanLabel").textContent = act.carrier_orientation?.lean_label || "—";
    el("gapPctLabel").textContent = act.best_gap ? `${Math.round(act.best_gap.entry_pct)}% (${act.best_gap.gap_width_m}m)` : "Tertutup";

    const pol = act.action_policy || {};
    el("pctPass").textContent = `${Math.round(pol.pass_pct ?? 0)}%`;
    el("pctShoot").textContent = `${Math.round(pol.shoot_pct ?? 0)}%`;
    el("pctDribble").textContent = `${Math.round(pol.dribble_pct ?? 0)}%`;
    el("barPass").style.width = `${pol.pass_pct ?? 0}%`;
    el("barShoot").style.width = `${pol.shoot_pct ?? 0}%`;
    el("barDribble").style.width = `${pol.dribble_pct ?? 0}%`;

    const opts = (act.pass_options_top3 || []).slice(0, 2);
    el("passOptionsBody").innerHTML = opts.length
      ? opts.map((o, idx) => { const imp = impactLabel(o.delta_cxt); return `<tr><td><strong>${idx + 1}</strong></td><td>#${o.track_id} · ${Math.round(o.distance_m)}m</td><td><strong>${Math.round(o.xpass_pct)}%</strong></td><td><span class="impact-tag ${imp.cls}">${imp.text}</span></td><td class="num">${o.packing}</td></tr>`; }).join("")
      : `<tr><td colspan="5" class="muted-cell">Tidak ada rekan dalam jangkauan operan.</td></tr>`;
  }

  function updateGoalChance(act, lastShot) {
    if (act?.shot_threat) {
      el("liveGoalPct").textContent = `${Math.round(Number(act.shot_threat.xg) * 100)}%`;
      el("shotOpenText").textContent = `Ruang tembak terbuka ${Math.round(act.shot_threat.free_goal_pct)}%`;
    }
    if (lastShot) {
      const tm = teamDisplayName(lastShot.team);
      el("lastShotSentence").textContent = `Tembakan terakhir ${tm} (${Math.round(lastShot.minute)}'): peluang awal ${Math.round(lastShot.xg * 100)}%, kualitas sepakan ${Math.round((lastShot.psxg ?? lastShot.xg) * 100)}%, kecepatan ${Math.round(lastShot.ball_speed_kmh)} km/jam.`;
    }
  }

  function updateSpeedStamina(k) {
    if (!k) return;
    el("staminaStatus").textContent = k.fatigue_flag ? "Tempo mulai menurun" : lastTelemetry?.camera?.calibrated ? "Tempo normal" : "Menunggu kalibrasi";
    const sa = el("speedAlertLine"), alerts = k.recent_alerts || [];
    if (alerts.length) { const last = alerts[alerts.length - 1]; sa.classList.remove("hidden"); sa.textContent = `Lari eksplosif: #${last.track_id} menembus ${last.speed_kmh} km/jam`; }
    else sa.classList.add("hidden");
    const rows = k.top_speeds || [];
    el("speedTableBody").innerHTML = rows.length
      ? rows.map((r) => `<tr><td>#${r.track_id}</td><td class="${r.team === "home" ? "home-ink" : "away-ink"}">${shortCode(teamDisplayName(r.team))}</td><td class="num">${r.speed_kmh} km/j</td><td class="num"><strong>${r.peak_kmh} km/j</strong></td><td class="num">${r.sprints}</td></tr>`).join("")
      : `<tr><td colspan="5" class="muted-cell">Kalibrasi 4 titik lapangan agar kecepatan akurat.</td></tr>`;
  }

  // --- View 3: Live Current-Season Squad ---
  document.querySelectorAll(".u-tab").forEach((b) => {
    b.onclick = () => {
      document.querySelectorAll(".u-tab").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      activePlayerTab = b.dataset.ptab;
      selectedPlayerId = null;
      renderPlayerList();
    };
  });

  function renderPlayerList() {
    const body = el("playerListBody");
    const players = activeReport?.players?.[activePlayerTab] || [];
    if (!players.length) {
      body.innerHTML = `<tr><td colspan="7" class="muted-cell">Klik <strong>Analisis Live</strong> di halaman Pra-Laga untuk memuat performa seluruh pemain musim ini.</td></tr>`;
      drawAgingChart(null);
      return;
    }
    body.innerHTML = players.map((p) => `
      <tr data-pid="${p.player_id}" class="${p.player_id === selectedPlayerId ? "active" : ""}">
        <td>${p.name}</td>
        <td>${translatePos(p.position)}</td>
        <td class="num">${p.age_exact ? p.age_exact.toFixed(1) : "—"}</td>
        <td class="num">${p.appearances} (${p.starts})</td>
        <td class="num"><strong>${p.goals}</strong></td>
        <td class="num">${p.assists}</td>
        <td class="num">${p.shots} (${p.shots_on_target})</td>
      </tr>`).join("");
    body.querySelectorAll("tr[data-pid]").forEach((row) => {
      row.onclick = () => {
        selectedPlayerId = row.dataset.pid;
        renderPlayerDetail(players.find((x) => x.player_id === selectedPlayerId));
        body.querySelectorAll("tr").forEach((r) => r.classList.toggle("active", r.dataset.pid === selectedPlayerId));
      };
    });
    if (!selectedPlayerId && players.length) {
      selectedPlayerId = players[0].player_id;
      renderPlayerDetail(players[0]);
      body.querySelector("tr[data-pid]")?.classList.add("active");
    }
  }

  function renderPlayerDetail(p) {
    if (!p) return;
    const ac = p.aging_curve || {};
    el("plProfileName").textContent = p.name;
    el("plProfilePos").textContent = `${translatePos(p.position)}${p.jersey ? ` · #${p.jersey}` : ""}`;
    el("plAge").textContent = p.age_exact ? `${p.age_exact.toFixed(1)} th` : "—";
    el("plPhase").textContent = translateCareerPhase(ac.phase);
    el("plGA").textContent = `${p.goals} gol · ${p.assists} assist`;
    el("plCards").textContent = `${p.yellow_cards} / ${p.red_cards}`;
    el("plProfileNote").textContent = `Musim ${p.season_label || activeReport?.season_label || "aktif"} · Usia puncak rata-rata posisi ${translatePos(p.position)} di sekitar ${ac.peak_age ?? 26} tahun.`;
    drawAgingChart(p);
  }

  function drawAgingChart(p) {
    const cv = el("agingCanvas"), ctx = cv.getContext("2d"), W = cv.width, H = cv.height;
    ctx.clearRect(0, 0, W, H); ctx.fillStyle = "#f5f4ef"; ctx.fillRect(0, 0, W, H);
    if (!p) return;
    const ac = p.aging_curve || {}, peak = ac.peak_age || 26;
    const slopeOld = p.position === "CB" || p.position === "GK" ? 0.14 : 0.22;
    const pts = [];
    for (let age = 18; age <= 36; age += 1) {
      const diff = age - peak;
      const mu = Math.max(72, Math.min(102, 101 - (diff < 0 ? 0.24 : slopeOld) * diff * diff));
      const hw = Math.min(14, 7 + Math.max(0, 22 - age) * 1.1 + Math.max(0, age - 28) * 1.2);
      pts.push({ x: ((age - 18) / 18) * (W - 36) + 18, yMu: H - ((mu - 60) / 55) * (H - 34) - 20, yLo: H - ((Math.max(60, mu - hw) - 60) / 55) * (H - 34) - 20, yHi: H - ((Math.min(115, mu + hw) - 60) / 55) * (H - 34) - 20 });
    }
    ctx.fillStyle = "rgba(27,73,101,0.14)";
    ctx.beginPath(); pts.forEach((q, i) => (i === 0 ? ctx.moveTo(q.x, q.yHi) : ctx.lineTo(q.x, q.yHi))); pts.slice().reverse().forEach((q) => ctx.lineTo(q.x, q.yLo)); ctx.closePath(); ctx.fill();
    ctx.strokeStyle = HOME_INK; ctx.lineWidth = 2.2; ctx.beginPath(); pts.forEach((q, i) => (i === 0 ? ctx.moveTo(q.x, q.yMu) : ctx.lineTo(q.x, q.yMu))); ctx.stroke();
    ctx.fillStyle = "#666a73"; ctx.font = "10px sans-serif";
    [18, 22, 26, 30, 34].forEach((a) => ctx.fillText(String(a), ((a - 18) / 18) * (W - 36) + 12, H - 5));
    if (p.age_exact) {
      const px = ((Math.max(18, Math.min(36, p.age_exact)) - 18) / 18) * (W - 36) + 18;
      const py = H - (((ac.index_mean || 95) - 60) / 55) * (H - 34) - 20;
      ctx.fillStyle = AWAY_INK; ctx.strokeStyle = "#fff"; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(px, py, 5.5, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
    }
  }

  init();
})();
