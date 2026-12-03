// IronHeart v4.2 — ISOLATED content script (HUD overlay, evaluation scheduler, auto-play + auto-join Elo grind)
// Supports both CardGames.io Hearts and PlayOK Hearts seamlessly.
(() => {
  if (window.__IRONHEART_HUD_LOADED__) return;
  window.__IRONHEART_HUD_LOADED__ = true;

  const DEFAULT_SETTINGS = {
    bot: "gm-ultra",      // gen7 | gm-fast | gm | gm-deep | gm-ultra
    engine: "wasm",       // wasm | native
    nativeUrl: "http://127.0.0.1:7878",
    autoPlay: false,
    autoDeal: false,      // On PlayOK: Auto-Join & Auto-Start new rated standard games!
    allowJack: false,     // On PlayOK: false = strictly standard Hearts (Max Elo)
    highlights: true,
    delayMs: 280,
    collapsed: false,
  };

  let settings = { ...DEFAULT_SETTINGS };
  let latestState = null;
  let latestEval = null;
  let lastEvalKey = "";
  let evalSeq = 0;
  let autoTimer = null;
  let retryTimer = null;
  let retryCount = 0;
  let nativeOnline = false;

  const isPlayOk = window.location.hostname.includes("playok.com");

  function loadSettings() {
    return new Promise((resolve) => {
      if (!chrome.storage || !chrome.storage.local) {
        resolve();
        return;
      }
      chrome.storage.local.get(["ironheart_settings"], (res) => {
        if (res && res.ironheart_settings) {
          settings = { ...DEFAULT_SETTINGS, ...res.ironheart_settings };
          // Automatically upgrade older default "gm" to "gm-ultra" unless user deliberately chose another tier
          if (!res.ironheart_settings.upgradedToUltraV42) {
            settings.bot = "gm-ultra";
            settings.upgradedToUltraV42 = true;
            saveSettings();
          }
        }
        resolve();
      });
    });
  }

  function saveSettings() {
    if (chrome.storage && chrome.storage.local) {
      chrome.storage.local.set({ ironheart_settings: settings });
    }
  }

  function clearAutoTimers() {
    if (autoTimer) {
      clearTimeout(autoTimer);
      autoTimer = null;
    }
    if (retryTimer) {
      clearTimeout(retryTimer);
      retryTimer = null;
    }
    retryCount = 0;
  }

  function formatCardHtml(code) {
    const r = code[0] === "T" ? "10" : code[0];
    const s = code[1];
    const sym = s === "S" ? "♠" : s === "H" ? "♥" : s === "D" ? "♦" : "♣";
    let cls = s === "H" || s === "D" ? "ih-suit-red" : "ih-suit-blk";
    if (code === "QS") cls = "ih-suit-qs";
    return `<span class="${cls}">${r}${sym}</span>`;
  }

  function sendToPage(type, extra = {}) {
    window.postMessage({ source: "IRONHEART_HUD", type, ...extra }, "*");
  }

  function syncAutoJoinToPage() {
    if (isPlayOk) {
      sendToPage("SET_AUTO_JOIN", {
        enabled: Boolean(settings.autoDeal),
        allowJack: Boolean(settings.allowJack),
      });
    }
  }

  // Optimal Shoot-the-Moon choice for PlayOK (-1 = -26 to self, +1 = +26 to opponents).
  // Exact decision comes from the Rust DP via background (IRONHEART_MOON_CHOICE,
  // `ironheart_eval_moon_choice`); the synchronous fallback below is the exact
  // terminal pairwise analysis plus a rank/r-distance heuristic, used only
  // until the WASM answer lands (and cached per score vector thereafter).
  const moonChoiceCache = new Map();
  const moonChoicePending = new Set();

  function pairwisePayoff(scoresArr) {
    return scoresArr.map((s, i) => {
      let acc = 0;
      scoresArr.forEach((o, j) => {
        if (i === j) return;
        if (s < o) acc += 1;
        else if (s === o) acc += 0.5;
      });
      return (50 / 3) * acc;
    });
  }

  function moonFallback(scores, target) {
    const me = scores[0] || 0;
    const opps = [scores[1] || 0, scores[2] || 0, scores[3] || 0];
    const minusScores = [me - 26, ...opps];
    const plusScores = [me, ...opps.map((s) => s + 26)];
    const minusTerm = Math.max(...minusScores) >= target;
    const plusTerm = Math.max(...plusScores) >= target;
    if (minusTerm || plusTerm) {
      const minusPay = minusTerm ? pairwisePayoff(minusScores)[0] : null;
      const plusPay = plusTerm ? pairwisePayoff(plusScores)[0] : null;
      // Exact terminal payoff of 50 (me strictly lowest: me < minOpp + 26) is
      // the global maximum, so it always wins.
      if (plusPay === 50) return 1;
      if (minusPay === 50) return -1;
      if (minusTerm && plusTerm) return plusPay >= minusPay ? 1 : -1;
      if (plusTerm) return plusPay >= 25 ? 1 : -1;
      return minusPay >= 25 ? -1 : 1;
    }
    // Neither branch ends the match. Both branches shift my relative gap by
    // the same 26; they differ only in r (distance to target): +26 brings the
    // match 26pt closer to ending, -26 pushes it 26pt further away. A leader
    // wants the match to end sooner (+26), a trailer wants more hands (-26).
    const minOpp = Math.min(...opps);
    if (me <= minOpp) return 1;
    return -1;
  }

  function queryMoonChoiceWasm(scores, target, objective) {
    const key = `${scores.join(",")}@${target}:${objective}`;
    if (moonChoiceCache.has(key) || moonChoicePending.has(key)) return;
    if (!chrome.runtime || !chrome.runtime.sendMessage) return;
    moonChoicePending.add(key);
    chrome.runtime.sendMessage(
      {
        type: "IRONHEART_MOON_CHOICE",
        engine: settings.engine,
        nativeUrl: settings.nativeUrl,
        payload: {
          match_scores: scores,
          target_score: target,
          objective,
          shooter: 0,
        },
      },
      (resp) => {
        moonChoicePending.delete(key);
        if (chrome.runtime.lastError) return;
        if (resp && resp.ok && (resp.choice === 1 || resp.choice === -1)) {
          moonChoiceCache.set(key, resp.choice);
          // Refresh the moon UI / autoplay with the exact choice if still relevant.
          if (latestState && latestState.phase === "moon_choice") {
            handleState(latestState);
          }
        }
      }
    );
  }

  function chooseOptimalMoonOption(scores, targetScore, objective) {
    const target = targetScore || 100;
    const obj = objective || "playok_pairwise";
    const key = `${scores.join(",")}@${target}:${obj}`;
    if (moonChoiceCache.has(key)) return moonChoiceCache.get(key);
    queryMoonChoiceWasm(scores, target, obj);
    return moonFallback(scores, target);
  }

  function pickLegalBestCard(ev, state) {
    if (!ev || !ev.best_card) return null;
    const legal = state && Array.isArray(state.legal_moves) && state.legal_moves.length > 0
      ? state.legal_moves
      : null;
    if (!legal || legal.includes(ev.best_card)) {
      return ev.best_card;
    }
    if (Array.isArray(ev.move_candidates)) {
      for (const m of ev.move_candidates) {
        if (legal.includes(m.card)) return m.card;
      }
    }
    return legal[0];
  }

  function buildHud() {
    const hud = document.createElement("div");
    hud.id = "ih-hud";
    if (settings.collapsed) hud.classList.add("ih-collapsed");

    const siteHint = isPlayOk
      ? "Toggle Auto-Play ON to auto-join standard rated tables & grind Elo."
      : "Toggle Auto-Play ON or click Deal on CardGames.io to begin.";

    hud.innerHTML = `
      <div class="ih-header" id="ih-drag-handle">
        <div class="ih-brand">
          <span class="ih-brand-icon">♠️</span>
          <span>IronHeart v4.2</span>
          <span class="ih-pill" id="ih-mode-pill">ADVISOR</span>
        </div>
        <button class="ih-min-btn" id="ih-min-btn" title="Minimize">−</button>
      </div>
      <div class="ih-body">
        <div class="ih-toggle-grid">
          <button class="ih-btn" id="ih-btn-auto">Auto-Play: OFF</button>
          <button class="ih-btn" id="ih-btn-deal">${isPlayOk ? "Auto-Join: OFF" : "Auto-Deal: OFF"}</button>
        </div>

        <div class="ih-row">
          <span class="ih-label">Strength</span>
          <select class="ih-select" id="ih-bot-select">
            <option value="gm-ultra">gm-ultra (240w · 7t DD · Max Elo)</option>
            <option value="gm-deep">gm-deep (112w · 7t Exact DD)</option>
            <option value="gm">gm (48w · 6t Exact DD)</option>
            <option value="gm-fast">gm-fast (20w · 5t Exact DD)</option>
            <option value="gen7">Gen 7 (Instant · 0-search)</option>
          </select>
        </div>

        <div class="ih-row">
          <span class="ih-label">Engine</span>
          <select class="ih-select" id="ih-engine-select">
            <option value="wasm">Built-in WASM (Zero setup)</option>
            <option value="native">Local Native (:7878)</option>
          </select>
        </div>

        <div class="ih-slider-row">
          <span class="ih-label">Delay</span>
          <input type="range" id="ih-delay-slider" min="80" max="1500" step="40" value="280" />
          <span class="ih-mono" id="ih-delay-val">280ms</span>
        </div>

        <div class="ih-status-box">
          <div class="ih-status-top">
            <span id="ih-phase-label">Waiting…</span>
            <span class="ih-mono" id="ih-timing-label"></span>
          </div>
          <div class="ih-cands" id="ih-cands">
            <div class="ih-label" style="font-size:11px;">${siteHint}</div>
          </div>
        </div>

        <button class="ih-btn ih-btn-primary" id="ih-btn-play-now" disabled>
          ${isPlayOk ? "Join Best Rated Table" : "Execute Best Move"}
        </button>

        <div class="ih-foot">
          <span id="ih-backend-status"><span class="ih-dot"></span>WASM Ready</span>
          <label style="display:flex;align-items:center;gap:4px;cursor:pointer;" title="${isPlayOk ? "Only join standard Hearts tables (skip J♦ -10 for max Elo)" : "Highlight recommended cards"}">
            ${
              isPlayOk
                ? `<input type="checkbox" id="ih-chk-jack" /> +J♦`
                : `<input type="checkbox" id="ih-chk-hl" checked /> Glow`
            }
          </label>
        </div>
      </div>
    `;

    document.body.appendChild(hud);

    // Drag support
    const handle = hud.querySelector("#ih-drag-handle");
    let dragging = false, startX = 0, startY = 0, origLeft = 0, origTop = 0;
    handle.addEventListener("mousedown", (e) => {
      if (e.target.id === "ih-min-btn") return;
      dragging = true;
      const rect = hud.getBoundingClientRect();
      startX = e.clientX;
      startY = e.clientY;
      origLeft = rect.left;
      origTop = rect.top;
      hud.style.right = "auto";
      hud.style.left = `${origLeft}px`;
      hud.style.top = `${origTop}px`;
    });
    window.addEventListener("mousemove", (e) => {
      if (!dragging) return;
      hud.style.left = `${Math.max(4, origLeft + e.clientX - startX)}px`;
      hud.style.top = `${Math.max(4, origTop + e.clientY - startY)}px`;
    });
    window.addEventListener("mouseup", () => {
      dragging = false;
    });

    // Wire controls
    const minBtn = hud.querySelector("#ih-min-btn");
    const autoBtn = hud.querySelector("#ih-btn-auto");
    const dealBtn = hud.querySelector("#ih-btn-deal");
    const botSel = hud.querySelector("#ih-bot-select");
    const engSel = hud.querySelector("#ih-engine-select");
    const delaySlider = hud.querySelector("#ih-delay-slider");
    const delayVal = hud.querySelector("#ih-delay-val");
    const playNowBtn = hud.querySelector("#ih-btn-play-now");
    const chkHl = hud.querySelector("#ih-chk-hl");
    const chkJack = hud.querySelector("#ih-chk-jack");

    function syncControlsUI() {
      minBtn.textContent = settings.collapsed ? "+" : "−";
      hud.classList.toggle("ih-collapsed", settings.collapsed);

      autoBtn.textContent = settings.autoPlay ? "Auto-Play: ON" : "Auto-Play: OFF";
      autoBtn.classList.toggle("ih-active-auto", settings.autoPlay);

      const dealPrefix = isPlayOk ? "Auto-Join" : "Auto-Deal";
      dealBtn.textContent = settings.autoDeal ? `${dealPrefix}: ON` : `${dealPrefix}: OFF`;
      dealBtn.classList.toggle("ih-active-on", settings.autoDeal);

      botSel.value = settings.bot;
      engSel.value = settings.engine;
      delaySlider.value = String(settings.delayMs);
      delayVal.textContent = `${settings.delayMs}ms`;
      if (chkHl) chkHl.checked = settings.highlights;
      if (chkJack) chkJack.checked = Boolean(settings.allowJack);

      const pill = hud.querySelector("#ih-mode-pill");
      if (settings.autoPlay && settings.autoDeal) {
        pill.textContent = isPlayOk ? "ELO GRIND" : "FULL AUTO";
        pill.className = "ih-pill ih-pill-auto";
      } else if (settings.autoPlay) {
        pill.textContent = "AUTO";
        pill.className = "ih-pill ih-pill-auto";
      } else if (latestEval && latestEval.is_endgame_dd) {
        pill.textContent = "EXACT DD";
        pill.className = "ih-pill ih-pill-dd";
      } else {
        pill.textContent = "ADVISOR";
        pill.className = "ih-pill";
      }
      updateBackendFooter();
    }

    minBtn.addEventListener("click", () => {
      settings.collapsed = !settings.collapsed;
      saveSettings();
      syncControlsUI();
    });

    autoBtn.addEventListener("click", () => {
      settings.autoPlay = !settings.autoPlay;
      if (settings.autoPlay && !settings.autoDeal) {
        settings.autoDeal = true;
      }
      saveSettings();
      syncControlsUI();
      syncAutoJoinToPage();
      if (settings.autoPlay) {
        maybeAutoAct();
      } else {
        clearAutoTimers();
      }
    });

    dealBtn.addEventListener("click", () => {
      settings.autoDeal = !settings.autoDeal;
      saveSettings();
      syncControlsUI();
      syncAutoJoinToPage();
      if (settings.autoDeal && latestState && (latestState.phase === "deal" || latestState.phase === "hand_over")) {
        maybeAutoAct();
      }
    });

    botSel.addEventListener("change", () => {
      settings.bot = botSel.value;
      saveSettings();
      lastEvalKey = "";
      if (latestState) handleState(latestState);
    });

    engSel.addEventListener("change", () => {
      settings.engine = engSel.value;
      saveSettings();
      pingNativeServer();
      lastEvalKey = "";
      if (latestState) handleState(latestState);
    });

    delaySlider.addEventListener("input", () => {
      settings.delayMs = parseInt(delaySlider.value, 10) || 280;
      delayVal.textContent = `${settings.delayMs}ms`;
      saveSettings();
    });

    if (chkHl) {
      chkHl.addEventListener("change", () => {
        settings.highlights = chkHl.checked;
        saveSettings();
        if (!settings.highlights) {
          sendToPage("CLEAR_HIGHLIGHTS");
        } else if (latestEval && latestEval.ok) {
          pushHighlights(latestEval);
        }
      });
    }

    if (chkJack) {
      chkJack.addEventListener("change", () => {
        settings.allowJack = chkJack.checked;
        saveSettings();
        syncAutoJoinToPage();
      });
    }

    playNowBtn.addEventListener("click", () => {
      executeRecommended();
    });

    hud._syncUI = syncControlsUI;
    syncControlsUI();
    return hud;
  }

  function updateBackendFooter() {
    const el = document.getElementById("ih-backend-status");
    if (!el) return;
    let extraTag = "";
    if (latestState && latestState.site === "playok") {
      const elo = latestState.my_rating ? `Elo ${latestState.my_rating}` : "";
      const pts = latestState.tableId ? ` · ${latestState.target_score || 100}pt` : "";
      const jw = latestState.jack_minus_10 ? " ⚠J♦" : "";
      extraTag = ` · ${elo}${pts}${jw}`;
    }
    if (settings.engine === "native") {
      if (nativeOnline) {
        el.innerHTML = `<span class="ih-dot"></span>Native${extraTag}`;
      } else {
        el.innerHTML = `<span class="ih-dot ih-dot-off"></span>WASM${extraTag}`;
      }
    } else {
      el.innerHTML = `<span class="ih-dot"></span>WASM${extraTag}`;
    }
  }

  function pingNativeServer() {
    if (!chrome.runtime || !chrome.runtime.sendMessage) return;
    chrome.runtime.sendMessage(
      { type: "IRONHEART_PING_NATIVE", nativeUrl: settings.nativeUrl },
      (res) => {
        if (chrome.runtime.lastError) return;
        nativeOnline = !!(res && res.online);
        updateBackendFooter();
      }
    );
  }

  function pushHighlights(ev) {
    if (!settings.highlights) {
      sendToPage("CLEAR_HIGHLIGHTS");
      return;
    }
    if (ev.mode === "pass" && ev.best_pass) {
      sendToPage("HIGHLIGHT", {
        payload: { showHighlights: true, mode: "pass", best_pass: ev.best_pass },
      });
    } else if (ev.mode === "play" && ev.move_candidates) {
      sendToPage("HIGHLIGHT", {
        payload: { showHighlights: true, mode: "play", candidates: ev.move_candidates },
      });
    }
  }

  function executeRecommended() {
    if (!latestState) return;
    if (latestState.phase === "lobby") {
      sendToPage("JOIN_NOW");
      return;
    }
    if (latestState.phase === "deal" || latestState.phase === "hand_over") {
      sendToPage("DEAL_OR_NEXT");
      return;
    }
    if (latestState.phase === "confirm_ok") {
      sendToPage("CONFIRM_OK");
      return;
    }
    if (latestState.phase === "moon_choice") {
      const opt = chooseOptimalMoonOption(latestState.match_scores, latestState.target_score, latestState.site === "playok" ? "playok_pairwise" : latestState.objective);
      sendToPage("MOON_CHOICE", { choice: opt });
      return;
    }
    if (!latestEval || !latestEval.ok) return;
    if (latestState.phase === "pass" && latestEval.mode === "pass" && latestEval.best_pass) {
      sendToPage("PASS_CARDS", { cards: latestEval.best_pass });
    } else if (latestState.phase === "play" && latestEval.mode === "play") {
      const card = pickLegalBestCard(latestEval, latestState);
      if (card) sendToPage("PLAY_CARD", { card });
    }
  }

  function scheduleAutoRetry(expectedPhase, expectedKey) {
    if (retryTimer) {
      clearTimeout(retryTimer);
      retryTimer = null;
    }
    if (retryCount >= 10) return;
    retryTimer = setTimeout(() => {
      retryTimer = null;
      if (!latestState) return;
      const stillSamePhase = latestState.phase === expectedPhase;
      const stillSameKey = expectedKey === null || lastEvalKey === expectedKey;
      if (!stillSamePhase || !stillSameKey) return;

      const wantDeal = settings.autoDeal && (expectedPhase === "deal" || expectedPhase === "hand_over");
      const wantPlay =
        settings.autoPlay &&
        (expectedPhase === "pass" ||
          expectedPhase === "play" ||
          expectedPhase === "confirm_ok" ||
          expectedPhase === "moon_choice");

      if (!wantDeal && !wantPlay) return;
      retryCount += 1;
      executeRecommended();
      scheduleAutoRetry(expectedPhase, expectedKey);
    }, 750);
  }

  function maybeAutoAct() {
    clearAutoTimers();
    if (!latestState) return;

    const phase = latestState.phase;

    if (settings.autoDeal && (phase === "deal" || phase === "hand_over")) {
      autoTimer = setTimeout(() => {
        autoTimer = null;
        if (!settings.autoDeal || !latestState || latestState.phase !== phase) return;
        sendToPage("DEAL_OR_NEXT");
        scheduleAutoRetry(phase, null);
      }, Math.max(400, settings.delayMs));
      return;
    }

    if (!settings.autoPlay) return;

    if (phase === "confirm_ok" || phase === "moon_choice") {
      const jitter = Math.floor(Math.random() * 100);
      autoTimer = setTimeout(() => {
        autoTimer = null;
        if (!settings.autoPlay || !latestState || latestState.phase !== phase) return;
        executeRecommended();
        scheduleAutoRetry(phase, null);
      }, Math.max(220, settings.delayMs) + jitter);
      return;
    }

    if (!latestEval || !latestEval.ok) return;
    if (
      (phase === "pass" && latestEval.mode === "pass") ||
      (phase === "play" && latestEval.mode === "play")
    ) {
      const keySnap = lastEvalKey;
      const jitter = Math.floor(Math.random() * 110);
      autoTimer = setTimeout(() => {
        autoTimer = null;
        if (!settings.autoPlay || !latestState || latestState.phase !== phase || lastEvalKey !== keySnap) {
          return;
        }
        executeRecommended();
        scheduleAutoRetry(phase, keySnap);
      }, settings.delayMs + jitter);
    }
  }

  function renderEval(ev) {
    const candsEl = document.getElementById("ih-cands");
    const phaseEl = document.getElementById("ih-phase-label");
    const timeEl = document.getElementById("ih-timing-label");
    const playBtn = document.getElementById("ih-btn-play-now");
    const hud = document.getElementById("ih-hud");
    if (!candsEl || !phaseEl || !timeEl || !playBtn) return;

    if (!ev.ok) {
      candsEl.innerHTML = `<div style="color:#f87171;font-size:11px;">${ev.error || "Eval error"}</div>`;
      playBtn.disabled = true;
      return;
    }

    const tag = ev.is_endgame_dd ? "Exact DD" : ev.bot;
    timeEl.textContent = `${tag} · ${ev.elapsed_ms ?? 0}ms (${ev.backend || "wasm"})`;

    if (ev.mode === "pass" && ev.pass_candidates) {
      phaseEl.textContent = `Pass 3 (${(latestState.pass_dir || "hold").toUpperCase()})`;
      candsEl.innerHTML = "";
      ev.pass_candidates.slice(0, 3).forEach((p, idx) => {
        const row = document.createElement("div");
        row.className = idx === 0 ? "ih-cand ih-cand-top" : "ih-cand";
        row.title = p.reason || "";
        row.innerHTML = `
          <span class="ih-cand-cards">${p.cards.map(formatCardHtml).join(" ")}</span>
          <span class="ih-cand-ev">EV ${p.score.toFixed(2)}</span>
        `;
        row.addEventListener("click", () => sendToPage("PASS_CARDS", { cards: p.cards }));
        candsEl.appendChild(row);
      });
      playBtn.textContent = `Pass ${ev.best_pass.join(" ")}`;
      playBtn.disabled = false;
    } else if (ev.mode === "play" && ev.move_candidates) {
      phaseEl.textContent = `Trick ${ev.tricks_played + 1}/13 · ${ev.hearts_broken ? "♥ Broken" : "♥ Safe"}`;
      candsEl.innerHTML = "";
      const legalSet =
        latestState && Array.isArray(latestState.legal_moves) && latestState.legal_moves.length > 0
          ? new Set(latestState.legal_moves)
          : null;
      const shown = legalSet
        ? ev.move_candidates.filter((m) => legalSet.has(m.card))
        : ev.move_candidates;
      const list = shown.length > 0 ? shown : ev.move_candidates;

      list.slice(0, 4).forEach((m, idx) => {
        const row = document.createElement("div");
        row.className = idx === 0 ? "ih-cand ih-cand-top" : "ih-cand";
        row.title = m.reason || "";
        row.innerHTML = `
          <span class="ih-cand-cards">${idx === 0 ? "★ " : ""}${formatCardHtml(m.card)}</span>
          <span class="ih-cand-ev">EV ${m.score.toFixed(2)}</span>
        `;
        row.addEventListener("click", () => sendToPage("PLAY_CARD", { card: m.card }));
        candsEl.appendChild(row);
      });
      const bestCard = pickLegalBestCard(ev, latestState) || ev.best_card;
      playBtn.textContent = `Play ${bestCard}`;
      playBtn.disabled = false;
    }

    if (hud && hud._syncUI) hud._syncUI();
  }

  // Live hand recorder: captures every public trick, pass, score, rating, and engine decision
  // (strictly fair public info) and flushes to background (chrome.storage.local + native /log).
  let activeHandLog = null;
  let lastLoggedHandId = "";
  let loggedHandsCount = 0;

  function makeHandId(state) {
    return `${state.site || "web"}:${state.tableId || "0"}:${state.handSerial || 0}`;
  }

  function flushActiveHandLog(reason, endScores, endRating) {
    if (!activeHandLog) return;
    if (activeHandLog.flushed) return;
    if (!activeHandLog.completed_tricks || activeHandLog.completed_tricks.length === 0) return;
    if (activeHandLog.id === lastLoggedHandId) return;

    activeHandLog.flushed = true;
    lastLoggedHandId = activeHandLog.id;
    activeHandLog.ts_end = Date.now();
    activeHandLog.flush_reason = reason;
    if (Array.isArray(endScores) && endScores.length === 4) {
      activeHandLog.end_match_scores = endScores.slice();
    }
    if (endRating) activeHandLog.end_rating = endRating;

    const record = { ...activeHandLog };
    delete record.flushed;
    if (chrome.runtime && chrome.runtime.sendMessage) {
      chrome.runtime.sendMessage(
        {
          type: "IRONHEART_LOG_HAND",
          nativeUrl: settings.nativeUrl,
          payload: record,
        },
        (res) => {
          if (!chrome.runtime.lastError && res && typeof res.localCount === "number") {
            loggedHandsCount = res.localCount;
          }
        }
      );
    }
  }

  function updateHandRecorder(state) {
    if (!state) return;
    const isTerminalPhase =
      state.phase === "lobby" ||
      state.phase === "waiting_table" ||
      state.phase === "deal" ||
      state.phase === "hand_over";

    if (isTerminalPhase) {
      if (activeHandLog && !activeHandLog.flushed) {
        if (Array.isArray(state.completed_tricks) && state.completed_tricks.length > activeHandLog.completed_tricks.length) {
          activeHandLog.completed_tricks = state.completed_tricks.slice();
        }
        flushActiveHandLog(state.phase, state.match_scores, state.my_rating);
      }
      if (state.phase === "lobby" || state.phase === "waiting_table") {
        activeHandLog = null;
      }
      return;
    }

    const hid = makeHandId(state);
    if (!activeHandLog || activeHandLog.id !== hid) {
      if (activeHandLog && !activeHandLog.flushed) {
        flushActiveHandLog("next_hand", state.match_scores, state.my_rating);
      }
      activeHandLog = {
        id: hid,
        site: state.site || (isPlayOk ? "playok" : "cardgames"),
        tableId: state.tableId || null,
        handSerial: state.handSerial || 0,
        ts_start: Date.now(),
        my_rating: state.my_rating || null,
        target_score: state.target_score || 100,
        objective: state.site === "playok" ? "playok_pairwise" : state.objective || "winner_take_all",
        allow_moon_minus_26: state.site === "playok" ? true : Boolean(state.allow_moon_minus_26),
        jack_minus_10: Boolean(state.jack_minus_10),
        pass_dir: state.pass_dir || "hold",
        start_match_scores: Array.isArray(state.match_scores) ? state.match_scores.slice() : [0, 0, 0, 0],
        initial_hand: Array.isArray(state.hand) && state.hand.length === 13 ? state.hand.slice() : [],
        post_pass_hand: [],
        passed_out: Array.isArray(state.passed_out) ? state.passed_out.slice() : [],
        received: Array.isArray(state.received) ? state.received.slice() : [],
        completed_tricks: Array.isArray(state.completed_tricks) ? state.completed_tricks.slice() : [],
        decisions: [],
        bot: settings.bot,
        engine: settings.engine,
        flushed: false,
      };
    }

    if (state.pass_dir && state.pass_dir !== "hold") activeHandLog.pass_dir = state.pass_dir;
    if (Array.isArray(state.passed_out) && state.passed_out.length > 0) {
      activeHandLog.passed_out = state.passed_out.slice();
    }
    if (Array.isArray(state.received) && state.received.length > 0) {
      activeHandLog.received = state.received.slice();
    }
    if (
      activeHandLog.post_pass_hand.length === 0 &&
      (state.phase === "play" || state.phase === "confirm_ok") &&
      Array.isArray(state.hand) &&
      state.hand.length === 13 &&
      (!state.completed_tricks || state.completed_tricks.length === 0)
    ) {
      activeHandLog.post_pass_hand = state.hand.slice();
    }
    if (Array.isArray(state.completed_tricks) && state.completed_tricks.length >= activeHandLog.completed_tricks.length) {
      activeHandLog.completed_tricks = state.completed_tricks.slice();
    }
    if (activeHandLog.completed_tricks.length >= 13) {
      flushActiveHandLog("13_tricks", state.match_scores, state.my_rating);
    }
  }

  function recordEvalDecision(payload, resp) {
    if (!activeHandLog || activeHandLog.flushed || !resp || !resp.ok) return;
    activeHandLog.decisions.push({
      ts: Date.now(),
      mode: payload.mode,
      trick_idx: (payload.completed_tricks || []).length,
      trick_len: payload.current_trick && Array.isArray(payload.current_trick.cards) ? payload.current_trick.cards.length : 0,
      bot: payload.bot,
      backend: resp.backend || settings.engine,
      best_card: resp.best_card || null,
      best_pass: resp.best_pass || null,
      top_ev: resp.move_candidates && resp.move_candidates[0] ? resp.move_candidates[0].score : (resp.pass_candidates && resp.pass_candidates[0] ? resp.pass_candidates[0].score : null),
      second_ev: resp.move_candidates && resp.move_candidates[1] ? resp.move_candidates[1].score : (resp.pass_candidates && resp.pass_candidates[1] ? resp.pass_candidates[1].score : null),
      is_dd: Boolean(resp.is_endgame_dd),
    });
  }

  function handleState(state) {
    latestState = state;
    updateHandRecorder(state);
    updateBackendFooter();

    const phaseEl = document.getElementById("ih-phase-label");
    const candsEl = document.getElementById("ih-cands");
    const playBtn = document.getElementById("ih-btn-play-now");
    const timeEl = document.getElementById("ih-timing-label");

    if (state.phase === "lobby" || state.phase === "waiting_table") {
      clearAutoTimers();
      latestEval = null;
      lastEvalKey = "";
      sendToPage("CLEAR_HIGHLIGHTS");
      if (phaseEl) {
        phaseEl.textContent =
          state.phase === "lobby"
            ? `PlayOK Lobby (${state.lobby_std_open || 0} open)`
            : `Table #${state.tableId || ""} · Waiting`;
      }
      if (timeEl && state.my_rating) {
        timeEl.textContent = `Elo ${state.my_rating}`;
      }
      if (candsEl) {
        const msg = state.auto_join_status
          ? state.auto_join_status
          : state.phase === "lobby"
          ? "Turn Auto-Join ON to auto-enter standard rated games."
          : "Seated! Waiting for players to fill table.";
        candsEl.innerHTML = `<div class="ih-label" style="font-size:11px;">${msg}</div>`;
      }
      if (playBtn) {
        if (state.phase === "lobby") {
          playBtn.textContent = "Join Best Rated Table";
          playBtn.disabled = false;
        } else {
          playBtn.textContent = "Waiting for Table";
          playBtn.disabled = true;
        }
      }
      return;
    }

    if (state.phase === "deal" || state.phase === "hand_over") {
      latestEval = null;
      lastEvalKey = "";
      sendToPage("CLEAR_HIGHLIGHTS");
      if (phaseEl) {
        phaseEl.textContent =
          state.phase === "deal"
            ? (state.site === "playok" ? "Ready to Start" : "Ready to Deal")
            : "Hand Complete";
      }
      if (candsEl) {
        candsEl.innerHTML = `<div class="ih-label" style="font-size:11px;">Scores: You ${state.match_scores[0]} · L ${state.match_scores[1]} · T ${state.match_scores[2]} · R ${state.match_scores[3]}</div>`;
      }
      if (playBtn) {
        playBtn.textContent =
          state.phase === "deal"
            ? (state.site === "playok" ? "Start Game" : "Deal Hand")
            : "Next Hand";
        playBtn.disabled = false;
      }
      maybeAutoAct();
      return;
    }

    if (state.phase === "confirm_ok") {
      latestEval = null;
      lastEvalKey = "";
      if (phaseEl) phaseEl.textContent = "Pass Complete";
      if (candsEl) {
        const rec = state.received && state.received.length > 0
          ? `Received: ${state.received.map(formatCardHtml).join(" ")}`
          : "Confirm received cards to begin play.";
        candsEl.innerHTML = `<div class="ih-label" style="font-size:11px;">${rec}</div>`;
      }
      if (playBtn) {
        playBtn.textContent = "Confirm OK";
        playBtn.disabled = false;
      }
      maybeAutoAct();
      return;
    }

    if (state.phase === "moon_choice") {
      latestEval = null;
      lastEvalKey = "";
      const opt = chooseOptimalMoonOption(state.match_scores, state.target_score, state.site === "playok" ? "playok_pairwise" : state.objective);
      if (phaseEl) phaseEl.textContent = "Shoot the Moon!";
      if (candsEl) {
        candsEl.innerHTML = "";
        [
          { val: 1, label: "+26 to Opponents" },
          { val: -1, label: "-26 from Your Score" },
        ].forEach((item) => {
          const row = document.createElement("div");
          row.className = item.val === opt ? "ih-cand ih-cand-top" : "ih-cand";
          row.innerHTML = `
            <span class="ih-cand-cards">${item.val === opt ? "★ " : ""}${item.label}</span>
            <span class="ih-cand-ev">${item.val === opt ? "BEST" : "ALT"}</span>
          `;
          row.addEventListener("click", () => sendToPage("MOON_CHOICE", { choice: item.val }));
          candsEl.appendChild(row);
        });
      }
      if (playBtn) {
        playBtn.textContent = opt === 1 ? "Choose +26 to Opponents" : "Choose -26 from Self";
        playBtn.disabled = false;
      }
      maybeAutoAct();
      return;
    }

    if (state.phase !== "pass" && state.phase !== "play") {
      clearAutoTimers();
      latestEval = null;
      lastEvalKey = "";
      sendToPage("CLEAR_HIGHLIGHTS");
      if (phaseEl) {
        phaseEl.textContent =
          state.phase === "waiting_pass"
            ? "Waiting for opponents to pass…"
            : `Opponents' turn (Trick ${state.completed_tricks.length + 1}/13)`;
      }
      if (playBtn) playBtn.disabled = true;
      return;
    }

    const evalKey = JSON.stringify({
      m: state.phase,
      hs: state.handSerial,
      b: settings.bot,
      e: settings.engine,
      h: state.hand,
      ct: state.completed_tricks.length,
      cur: state.current_trick,
      pd: state.pass_dir,
      po: state.passed_out,
      ts: state.target_score,
      ms: state.match_scores,
      obj: state.site === "playok" ? "playok_pairwise" : state.objective || "winner_take_all",
      moon: state.site === "playok" ? true : Boolean(state.allow_moon_minus_26),
    });
    if (evalKey === lastEvalKey) return;
    clearAutoTimers();
    lastEvalKey = evalKey;

    const mySeq = ++evalSeq;
    if (phaseEl) {
      phaseEl.textContent =
        state.phase === "pass"
          ? `Thinking pass (${settings.bot})…`
          : `Thinking play (${settings.bot})…`;
    }

    const payload = {
      bot: settings.bot,
      mode: state.phase,
      match_scores: state.match_scores,
      target_score: state.target_score || 100,
      objective: state.site === "playok" ? "playok_pairwise" : state.objective || "winner_take_all",
      allow_moon_minus_26: state.site === "playok" ? true : Boolean(state.allow_moon_minus_26),
      pass_dir: state.pass_dir || "hold",
      hand: state.hand,
      passed_out: state.passed_out || [],
      received: state.received || [],
      completed_tricks: state.completed_tricks || [],
      current_trick: state.current_trick || null,
    };

    chrome.runtime.sendMessage(
      {
        type: "IRONHEART_EVAL",
        engine: settings.engine,
        nativeUrl: settings.nativeUrl,
        payload,
      },
      (resp) => {
        if (chrome.runtime.lastError) return;
        if (mySeq !== evalSeq) return;
        if (!resp) return;
        latestEval = resp;
        if (resp.backend === "native") nativeOnline = true;
        else if (resp.native_fallback_reason) nativeOnline = false;
        renderEval(resp);
        if (resp.ok) {
          recordEvalDecision(payload, resp);
          pushHighlights(resp);
          maybeAutoAct();
        }
      }
    );
  }

  window.addEventListener("message", (ev) => {
    if (ev.source !== window || !ev.data || ev.data.source !== "IRONHEART_PAGE") return;
    if (ev.data.type === "STATE") {
      handleState(ev.data.payload);
    }
  });

  loadSettings().then(() => {
    buildHud();
    pingNativeServer();
    setInterval(pingNativeServer, 8000);
    syncAutoJoinToPage();
    sendToPage("FORCE_SYNC");
  });
})();
