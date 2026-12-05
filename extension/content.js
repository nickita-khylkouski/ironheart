// IronHeart v5.0 — ISOLATED content script (HUD overlay, evaluation scheduler, auto-play + auto-join Elo grind)
// Supports both CardGames.io Hearts and PlayOK Hearts seamlessly.
(() => {
  if (window.__IRONHEART_HUD_LOADED__) return;
  window.__IRONHEART_HUD_LOADED__ = true;

  const DEFAULT_SETTINGS = {
    bot: "gm-ultra",      // gen7 | gm-fast | gm | gm-deep | gm-ultra
    engine: "native",     // native (with silent WASM fallback) | wasm
    nativeUrl: "http://127.0.0.1:7878",
    autoPlay: false,
    autoDeal: false,      // On PlayOK: Auto-Join & Auto-Start new rated standard games!
    allowJack: false,     // On PlayOK: false = strictly standard Hearts (Max Elo)
    highlights: true,
    delayMs: 280,
    collapsed: false,
  };

  const EVAL_WATCHDOG_MS = 12000;
  const EVAL_MAX_RETRIES = 2;
  const EVAL_RETRY_BACKOFF_MS = 500;
  const TRICK13_FLUSH_TIMEOUT_MS = 6000;
  const MAX_DIRECT_STORED_HANDS = 20000;

  function normalizeTimeRemainingMs(val) {
    if (typeof val !== "number" || !Number.isFinite(val) || val < 0) return null;
    return Math.max(0, Math.round(val));
  }

  function computeEvalWatchdogMs(timeRemainingMs) {
    const rem = normalizeTimeRemainingMs(timeRemainingMs);
    if (rem === null || rem >= 45000) return EVAL_WATCHDOG_MS;
    if (rem >= 25000) return 7500;
    if (rem >= 12000) return 5000;
    return Math.max(2500, Math.min(4000, Math.floor(rem * 0.45)));
  }
  const RANK_VALUE = {
    "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8,
    "9": 9, "T": 10, "J": 11, "Q": 12, "K": 13, "A": 14,
  };

  let settings = { ...DEFAULT_SETTINGS };
  let latestState = null;
  let latestEval = null;
  let lastEvalKey = "";
  let evalSeq = 0;
  let autoTimer = null;
  let retryTimer = null;
  let retryCount = 0;
  let evalWatchdogTimer = null;
  let evalRetryTimer = null;
  let evalFailureKey = "";
  let evalFailureCount = 0;
  let nativeOnline = false;
  let nativeModels = null;
  let wasmModels = { belief: false, play: false, pass: false };
  let swWarning = "";
  let nativeLoggedHandsCount = null;

  const isPlayOk = window.location.hostname.includes("playok.com");

  function loadSettings() {
    return new Promise((resolve) => {
      if (!chrome.storage || !chrome.storage.local) {
        resolve();
        return;
      }
      chrome.storage.local.get(["ironheart_settings"], (res) => {
        if (chrome.runtime && chrome.runtime.lastError) {
          resolve();
          return;
        }
        if (res && res.ironheart_settings) {
          settings = { ...DEFAULT_SETTINGS, ...res.ironheart_settings };
          let dirty = false;
          // Automatically upgrade older default "gm" to "gm-ultra" unless user deliberately chose another tier
          if (!res.ironheart_settings.upgradedToUltraV42) {
            settings.bot = "gm-ultra";
            settings.upgradedToUltraV42 = true;
            dirty = true;
          }
          // Clean v5 upgrade path: switch legacy "wasm" users to "native" (with instant silent WASM fallback)
          if (!res.ironheart_settings.upgradedToV5Engine) {
            if (settings.engine === "wasm") {
              settings.engine = "native";
            }
            settings.upgradedToV5Engine = true;
            dirty = true;
          }
          if (dirty) saveSettings();
        }
        resolve();
      });
    });
  }

  function saveSettings() {
    if (chrome.storage && chrome.storage.local) {
      try {
        chrome.storage.local.set({ ironheart_settings: settings });
      } catch (_) {
        // ignore if extension context invalidated
      }
    }
  }

  function clearEvalTimers() {
    if (evalWatchdogTimer) {
      clearTimeout(evalWatchdogTimer);
      evalWatchdogTimer = null;
    }
    if (evalRetryTimer) {
      clearTimeout(evalRetryTimer);
      evalRetryTimer = null;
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
    const actionKey = ["PLAY_CARD", "PASS_CARDS", "MOON_CHOICE", "CONFIRM_OK", "DEAL_OR_NEXT"].includes(type)
      ? latestState?.actionKey : undefined;
    window.postMessage({ source: "IRONHEART_HUD", type, actionKey, ...extra }, "*");
  }

  function syncAutoJoinToPage() {
    if (isPlayOk) {
      sendToPage("SET_AUTO_JOIN", {
        enabled: Boolean(settings.autoDeal),
        allowJack: Boolean(settings.allowJack),
      });
    }
  }

  function pickSafeFallbackPlay(state) {
    const pool =
      state && Array.isArray(state.legal_moves) && state.legal_moves.length > 0
        ? state.legal_moves.slice()
        : state?.site === "playok" ? []
        : state && Array.isArray(state.hand) && state.hand.length > 0
        ? state.hand.slice()
        : [];
    if (pool.length === 0) return null;
    const penaltyTier = (c) => (c === "QS" ? 2 : c[1] === "H" ? 1 : 0);
    pool.sort((a, b) => {
      const pa = penaltyTier(a);
      const pb = penaltyTier(b);
      if (pa !== pb) return pa - pb;
      return (RANK_VALUE[a[0]] || 0) - (RANK_VALUE[b[0]] || 0);
    });
    return pool[0];
  }

  function pickSafeFallbackPass(state) {
    const pool = state && Array.isArray(state.hand) ? state.hand.slice() : [];
    if (pool.length < 3) return null;
    const passWeight = (c) => {
      const rv = RANK_VALUE[c[0]] || 0;
      if (c === "QS") return 100;
      if (c === "AS") return 99;
      if (c === "KS") return 98;
      return rv * 4 + (c[1] === "H" ? 2 : c[1] === "S" ? 1 : 0);
    };
    pool.sort((a, b) => passWeight(b) - passWeight(a));
    return pool.slice(0, 3);
  }

  // Optimal Shoot-the-Moon choice for PlayOK (-1 = -26 to self, +1 = +26 to opponents).
  // Exact decision comes from the Rust DP via background (IRONHEART_MOON_CHOICE,
  // `ironheart_eval_moon_choice`); the synchronous fallback below is the exact
  // terminal pairwise analysis plus a rank/r-distance heuristic, used only
  // until the WASM/native answer lands (and cached per score vector thereafter).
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

  function wtaPayoff(scoresArr) {
    const minScore = Math.min(...scoresArr);
    const winners = scoresArr.filter((s) => s === minScore).length;
    return scoresArr.map((s) => (s === minScore ? 100 / winners : 0));
  }

  function moonFallback(scores, target, objective = "winner_take_all") {
    const me = scores[0] || 0;
    const opps = [scores[1] || 0, scores[2] || 0, scores[3] || 0];
    const minusScores = [me - 26, ...opps];
    const plusScores = [me, ...opps.map((s) => s + 26)];
    const isPairwise = objective === "playok_pairwise";
    const terminal = (s) => Math.max(...s) >= target &&
      (isPlayOk || isPairwise || s.filter(v => v === Math.min(...s)).length === 1);
    const minusTerm = terminal(minusScores);
    const plusTerm = terminal(plusScores);
    const payFn = isPairwise ? pairwisePayoff : wtaPayoff;
    const maxPay = isPairwise ? 50 : 100;
    const neutralPay = 25;
    if (minusTerm || plusTerm) {
      const minusPay = minusTerm ? payFn(minusScores)[0] : null;
      const plusPay = plusTerm ? payFn(plusScores)[0] : null;
      // Exact terminal max payoff (solo 1st) always wins immediately.
      if (plusPay === maxPay) return 1;
      if (minusPay === maxPay) return -1;
      if (minusTerm && plusTerm) return plusPay >= minusPay ? 1 : -1;
      if (plusTerm) return plusPay >= neutralPay ? 1 : -1;
      return minusPay >= neutralPay ? -1 : 1;
    }
    // Neither branch ends the match. Both branches shift my relative gap by
    // the same 26; they differ only in distance to target: +26 brings the
    // match 26pt closer to ending, -26 pushes it 26pt further away. Compare
    // our POST-moon standing (`me - 26` vs `minOpp`): if we lead after the moon,
    // shorten the match (+26); if we still trail, extend it (-26).
    const minOpp = Math.min(...opps);
    if (me - 26 <= minOpp) return 1;
    return -1;
  }

  function queryMoonChoiceWasm(scores, target, objective) {
    const key = `${activeHandLog?.record_id}:${scores.join(",")}@${target}:${objective}`;
    if (moonChoiceCache.has(key) || moonChoicePending.has(key)) return;
    if (!chrome.runtime || !chrome.runtime.sendMessage) return;
    moonChoicePending.add(key);
    const requestId = crypto.randomUUID();
    activeHandLog?.request_ids.push(requestId);
    try {
      const moonPayload = {
        request_id: requestId,
        hand_record_id: activeHandLog?.record_id,
        match_scores: scores,
        target_score: target,
        objective,
        allow_moon_minus_26: isPlayOk || objective === "playok_pairwise",
        shooter: 0,
      };
      const moonClockMs = normalizeTimeRemainingMs(latestState?.my_time_remaining_ms);
      if (moonClockMs !== null) {
        moonPayload.time_remaining_ms = moonClockMs;
      }
      chrome.runtime.sendMessage(
        {
          type: "IRONHEART_MOON_CHOICE",
          engine: settings.engine,
          nativeUrl: settings.nativeUrl,
          payload: moonPayload,
        },
        (resp) => {
          moonChoicePending.delete(key);
          if (chrome.runtime.lastError) {
            swWarning = chrome.runtime.lastError.message || "SW error";
            updateBackendFooter();
            return;
          }
          const choiceVal =
            resp && resp.ok
              ? resp.choice === 1 || resp.choice === -1
                ? resp.choice
                : resp.moon_choice === 1 || resp.moon_choice === -1
                ? resp.moon_choice
                : null
              : null;
          if (choiceVal !== null) {
            moonChoiceCache.set(key, {
              choice: choiceVal,
              source: "dp",
              request_id: requestId,
              engine_build: resp.engine_build || null,
              backend: resp.backend || settings.engine,
              native_fallback_reason: resp.native_fallback_reason || null,
              minus_26_utility: resp.minus_26_utility || null,
              plus_26_utility: resp.plus_26_utility || null,
              best_utility: resp.best_utility || null,
              elapsed_ms: typeof resp.elapsed_ms === "number" ? resp.elapsed_ms : null,
            });
            // Refresh the moon UI / autoplay with the exact choice if still relevant.
            if (latestState?.phase === "moon_choice" && latestState.match_scores.join(",") === scores.join(",") && latestState.target_score === target) {
              handleState(latestState);
            }
          }
        }
      );
    } catch (err) {
      moonChoicePending.delete(key);
      swWarning = String(err && err.message ? err.message : err);
      updateBackendFooter();
    }
  }

  function getOptimalMoonDecision(scores, targetScore, objective) {
    const obj = objective || "winner_take_all";
    const target = targetScore || 75;
    const key = `${activeHandLog?.record_id}:${scores.join(",")}@${target}:${obj}`;
    if (moonChoiceCache.has(key)) {
      return moonChoiceCache.get(key);
    }
    queryMoonChoiceWasm(scores, target, obj);
    return {
      choice: moonFallback(scores, target, obj),
      source: "js_fallback",
      backend: "js",
      native_fallback_reason: null,
      minus_26_utility: null,
      plus_26_utility: null,
      best_utility: null,
      elapsed_ms: 0,
    };
  }

  function chooseOptimalMoonOption(scores, targetScore, objective) {
    return getOptimalMoonDecision(scores, targetScore, objective).choice;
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
          <span>IronHeart v5.0</span>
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
            <option value="native">Native (:7878) → WASM</option>
            <option value="wasm">Built-in WASM only</option>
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

        <div class="ih-telemetry" id="ih-telemetry-status">Logged: 0 hands | WASM | NN: off</div>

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
      engSel.value = settings.engine === "wasm" ? "wasm" : "native";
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
      clearEvalTimers();
      lastEvalKey = "";
      evalFailureKey = "";
      evalFailureCount = 0;
      if (latestState) handleState(latestState);
    });

    engSel.addEventListener("change", () => {
      settings.engine = engSel.value;
      saveSettings();
      pingNativeServer();
      clearEvalTimers();
      lastEvalKey = "";
      evalFailureKey = "";
      evalFailureCount = 0;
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

  function formatLoadedModelsTag(m) {
    if (!m || typeof m !== "object") return "off";
    const parts = [];
    if (m.belief) parts.push("B");
    if (m.play) parts.push("P");
    if (m.pass) parts.push("Pass");
    return parts.length > 0 ? parts.join("/") : "off";
  }

  function updateBackendFooter() {
    const el = document.getElementById("ih-backend-status");
    const telEl = document.getElementById("ih-telemetry-status");
    let extraTag = "";
    if (latestState && latestState.site === "playok") {
      const rm = latestState.room_name ? `${latestState.room_name}` : "";
      const elo = latestState.my_rating ? `Elo ${latestState.my_rating}` : "";
      const pts = latestState.tableId ? ` · ${latestState.target_score || 75}pt` : "";
      const jw = latestState.jack_minus_10 ? " ⚠J♦" : "";
      const wsTag = latestState.ws_connected === false ? " · WS OFF" : "";
      const tabTag = latestState.auto_join_paused ? " · ⏸Tab" : "";
      const rmPrefix = rm ? ` · ${rm}` : "";
      extraTag = `${rmPrefix}${elo ? ` · ${elo}` : ""}${pts}${jw}${wsTag}${tabTag}`;
    }
    const usingNative = settings.engine !== "wasm" && nativeOnline;
    if (el) {
      if (swWarning) {
        el.innerHTML = `<span class="ih-dot ih-dot-warn"></span>SW stale${extraTag}`;
      } else if (settings.engine !== "wasm") {
        if (nativeOnline) {
          el.innerHTML = `<span class="ih-dot"></span>Native${extraTag}`;
        } else {
          el.innerHTML = `<span class="ih-dot ih-dot-off"></span>WASM (fallback)${extraTag}`;
        }
      } else {
        el.innerHTML = `<span class="ih-dot"></span>WASM${extraTag}`;
      }
    }
    if (telEl) {
      const handWord = loggedHandsCount === 1 ? "hand" : "hands";
      if (swWarning) {
        telEl.className = "ih-telemetry ih-telemetry-warn";
        telEl.textContent = `⚠ SW stale — reload ext! | Logged: ${loggedHandsCount}`;
        telEl.title = swWarning;
      } else {
        const effBackend = usingNative ? "Native" : "WASM";
        const effModels = usingNative ? nativeModels || wasmModels : wasmModels;
        const nnTag = formatLoadedModelsTag(effModels);
        const srvSuffix =
          usingNative && typeof nativeLoggedHandsCount === "number"
            ? ` (srv:${nativeLoggedHandsCount})`
            : "";
        telEl.className = "ih-telemetry";
        telEl.textContent = `Logged: ${loggedHandsCount} ${handWord}${srvSuffix} | ${effBackend} | NN: ${nnTag}`;
        telEl.title = `Local buffer: ${loggedHandsCount} hands · Backend: ${effBackend} · Neural models: ${JSON.stringify(effModels)}`;
      }
    }
  }

  function pingNativeServer() {
    if (!chrome.runtime || !chrome.runtime.id || !chrome.runtime.sendMessage) return;
    try {
      chrome.runtime.sendMessage(
        { type: "IRONHEART_PING_NATIVE", nativeUrl: settings.nativeUrl },
        (res) => {
          try {
            if (!chrome.runtime || !chrome.runtime.id) return;
            if (chrome.runtime.lastError) {
              swWarning = chrome.runtime.lastError.message || "SW unavailable";
              updateBackendFooter();
              return;
            }
            swWarning = "";
            nativeOnline = !!(res && res.online);
            if (res && res.info) {
              if (res.info.models && typeof res.info.models === "object") {
                nativeModels = {
                  belief: Boolean(res.info.models.belief),
                  play: Boolean(res.info.models.play),
                  pass: Boolean(res.info.models.pass),
                };
              }
              if (typeof res.info.logged_hands === "number") {
                nativeLoggedHandsCount = res.info.logged_hands;
              }
            }
            updateBackendFooter();
          } catch (_) {
            // Extension context invalidated during reload
          }
        }
      );
    } catch (err) {
      swWarning = String(err && err.message ? err.message : err);
      updateBackendFooter();
    }
  }

  function queryLoadedModelsAndLogCount() {
    if (!chrome.runtime || !chrome.runtime.id || !chrome.runtime.sendMessage) return;
    try {
      chrome.runtime.sendMessage({ type: "IRONHEART_LOADED_MODELS" }, (res) => {
        try {
          if (!chrome.runtime || !chrome.runtime.id) return;
          if (chrome.runtime.lastError) {
            swWarning = chrome.runtime.lastError.message || "SW unavailable";
            updateBackendFooter();
            return;
          }
          if (res && res.ok) {
            wasmModels = {
              belief: Boolean(res.belief),
              play: Boolean(res.play),
              pass: Boolean(res.pass),
            };
            if (res.native && typeof res.native === "object") {
              nativeModels = {
                belief: Boolean(res.native.belief),
                play: Boolean(res.native.play),
                pass: Boolean(res.native.pass),
              };
            }
            updateBackendFooter();
          }
        } catch (_) {
          // Extension context invalidated during reload
        }
      });
    } catch (err) {
      swWarning = String(err && err.message ? err.message : err);
      updateBackendFooter();
    }

    try {
      chrome.runtime.sendMessage({ type: "IRONHEART_GET_LOGS", countOnly: true }, (res) => {
        try {
          if (!chrome.runtime || !chrome.runtime.id) return;
          if (chrome.runtime.lastError) {
            if (chrome.storage && chrome.storage.local) {
              try {
                chrome.storage.local.get(["ironheart_hand_log"], (st) => {
                  try {
                    if (!chrome.runtime || !chrome.runtime.id) return;
                    if (!chrome.runtime.lastError && st && Array.isArray(st.ironheart_hand_log)) {
                      loggedHandsCount = st.ironheart_hand_log.length;
                      updateBackendFooter();
                    }
                  } catch (_) {
                    // ignore invalidated context
                  }
                });
              } catch (_) {
                // ignore invalidated context
              }
            }
            return;
          }
          if (res && typeof res.count === "number") {
            loggedHandsCount = res.count;
            updateBackendFooter();
          }
        } catch (_) {
          // ignore invalidated context
        }
      });
    } catch (_) {
      // ignore
    }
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

  function markRequestedAction(mode, value) {
    if (!activeHandLog || activeHandLog.flushed || !Array.isArray(activeHandLog.decisions)) return;
    for (let i = activeHandLog.decisions.length - 1; i >= 0; i--) {
      const d = activeHandLog.decisions[i];
      if (d.mode === mode) {
        if (mode === "play") d.requested_card = value;
        else if (mode === "pass") d.requested_pass = Array.isArray(value) ? value.slice() : value;
        return;
      }
    }
  }

  function recordMoonChoiceTelemetry(state, decision, chosenVal) {
    if (!activeHandLog || activeHandLog.flushed) return;
    if (!Array.isArray(activeHandLog.moon_choices)) activeHandLog.moon_choices = [];
    const last = activeHandLog.moon_choices[activeHandLog.moon_choices.length - 1];
    // Avoid duplicate spam during auto-retry for the exact same decision
    if (
      last &&
      last.choice === chosenVal &&
      last.source === (decision ? decision.source : "manual") &&
      Date.now() - last.ts < 4000
    ) {
      return;
    }
    activeHandLog.moon_choices.push({
      request_id: decision?.request_id || null,
      engine_build: decision?.engine_build || null,
      ts: Date.now(),
      match_scores: Array.isArray(state.match_scores) ? state.match_scores.slice() : null,
      target_score: state.target_score || (state.site === "playok" ? 75 : 100),
      objective: state.site === "playok" ? "winner_take_all" : state.objective || "winner_take_all",
      choice: chosenVal,
      choice_name: chosenVal === 1 ? "plus_26" : "minus_26",
      source: decision ? decision.source : "manual",
      backend: decision ? decision.backend : "manual",
      native_fallback_reason: decision ? decision.native_fallback_reason : null,
      minus_26_utility: decision ? decision.minus_26_utility : null,
      plus_26_utility: decision ? decision.plus_26_utility : null,
      best_utility: decision ? decision.best_utility : null,
      elapsed_ms: decision ? decision.elapsed_ms : null,
    });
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
      const obj = latestState.site === "playok" ? "winner_take_all" : latestState.objective;
      const decision = getOptimalMoonDecision(latestState.match_scores, latestState.target_score, obj);
      recordMoonChoiceTelemetry(latestState, decision, decision.choice);
      sendToPage("MOON_CHOICE", { choice: decision.choice });
      return;
    }
    if (!latestEval || !latestEval.ok) return;
    if (latestState.phase === "pass" && latestEval.mode === "pass" && latestEval.best_pass) {
      markRequestedAction("pass", latestEval.best_pass);
      sendToPage("PASS_CARDS", { cards: latestEval.best_pass });
    } else if (latestState.phase === "play" && latestEval.mode === "play") {
      const card = pickLegalBestCard(latestEval, latestState);
      if (card) {
        markRequestedAction("play", card);
        sendToPage("PLAY_CARD", { card });
      }
    }
  }

  function scheduleAutoRetry(expectedPhase, expectedKey) {
    if (retryTimer) {
      clearTimeout(retryTimer);
      retryTimer = null;
    }
    if (retryCount >= 25) return;
    const remClockMs = normalizeTimeRemainingMs(latestState?.my_time_remaining_ms);
    const baseDelay = retryCount < 8 ? 750 : 1200;
    const delay = remClockMs !== null && remClockMs < 20000 ? Math.min(baseDelay, 450) : baseDelay;
    retryTimer = setTimeout(() => {
      retryTimer = null;
      if (!latestState) return;
      const stillSamePhase = latestState.phase === expectedPhase;
      const stillSameKey = expectedKey === null || lastEvalKey === expectedKey;
      if (!stillSamePhase || !stillSameKey) return;

      const blockPlayOkDeal =
        latestState.site === "playok" &&
        expectedPhase === "deal" &&
        (Boolean(latestState.auto_start_blocked) ||
          (Boolean(latestState.jack_minus_10) && !settings.allowJack));
      const wantDeal =
        settings.autoDeal &&
        !latestState.auto_join_paused &&
        !blockPlayOkDeal &&
        (expectedPhase === "deal" || expectedPhase === "hand_over");
      const wantPlay =
        settings.autoPlay &&
        (expectedPhase === "pass" ||
          expectedPhase === "play" ||
          expectedPhase === "confirm_ok" ||
          expectedPhase === "moon_choice");

      if (!wantDeal && !wantPlay) return;
      retryCount += 1;
      if (retryCount === 6 || retryCount === 14) {
        sendToPage("FORCE_SYNC");
      }
      executeRecommended();
      scheduleAutoRetry(expectedPhase, expectedKey);
    }, delay);
  }

  function maybeAutoAct() {
    clearAutoTimers();
    if (!latestState) return;

    const phase = latestState.phase;
    const remClockMs = normalizeTimeRemainingMs(latestState.my_time_remaining_ms);

    if (settings.autoDeal && (phase === "deal" || phase === "hand_over")) {
      const blockPlayOkDeal =
        latestState.site === "playok" &&
        phase === "deal" &&
        (Boolean(latestState.auto_start_blocked) ||
          (Boolean(latestState.jack_minus_10) && !settings.allowJack));
      if (latestState.auto_join_paused || blockPlayOkDeal) return;
      autoTimer = setTimeout(() => {
        autoTimer = null;
        const stillBlocked =
          latestState &&
          latestState.site === "playok" &&
          phase === "deal" &&
          (Boolean(latestState.auto_start_blocked) ||
            (Boolean(latestState.jack_minus_10) && !settings.allowJack));
        if (
          !settings.autoDeal ||
          !latestState ||
          latestState.phase !== phase ||
          latestState.auto_join_paused ||
          stillBlocked
        ) {
          return;
        }
        sendToPage("DEAL_OR_NEXT");
        scheduleAutoRetry(phase, null);
      }, Math.max(400, settings.delayMs));
      return;
    }

    if (!settings.autoPlay) return;

    if (phase === "confirm_ok" || phase === "moon_choice") {
      const jitter = remClockMs !== null && remClockMs < 20000 ? 0 : Math.floor(Math.random() * 100);
      const moonObj = latestState.site === "playok" ? "winner_take_all" : latestState.objective;
      const baseWait =
        phase === "moon_choice" &&
        getOptimalMoonDecision(latestState.match_scores, latestState.target_score, moonObj).source === "js_fallback"
          ? remClockMs !== null && remClockMs < 15000
            ? 350
            : 1200
          : remClockMs !== null && remClockMs < 20000
          ? 80
          : 220;
      const effDelay =
        remClockMs !== null && remClockMs < 20000 ? Math.min(settings.delayMs, 100) : settings.delayMs;
      autoTimer = setTimeout(() => {
        autoTimer = null;
        if (!settings.autoPlay || !latestState || latestState.phase !== phase) return;
        executeRecommended();
        scheduleAutoRetry(phase, null);
      }, Math.max(baseWait, effDelay) + jitter);
      return;
    }

    if (!latestEval || !latestEval.ok) return;
    if (
      (phase === "pass" && latestEval.mode === "pass") ||
      (phase === "play" && latestEval.mode === "play")
    ) {
      const keySnap = lastEvalKey;
      const playDelayMs =
        remClockMs !== null && remClockMs < 10000
          ? Math.min(settings.delayMs, 60)
          : remClockMs !== null && remClockMs < 20000
          ? Math.min(settings.delayMs, 120) + Math.floor(Math.random() * 40)
          : settings.delayMs + Math.floor(Math.random() * 110);
      autoTimer = setTimeout(() => {
        autoTimer = null;
        if (!settings.autoPlay || !latestState || latestState.phase !== phase || lastEvalKey !== keySnap) {
          return;
        }
        executeRecommended();
        scheduleAutoRetry(phase, keySnap);
      }, playDelayMs);
    }
  }

  function heartsStatus(state, ev) {
    const tricks = (state?.completed_tricks || []).concat(state?.current_trick || []);
    const broken = ev.hearts_broken || tricks.some(trick =>
      trick.cards.some(card => card.endsWith("H") || (state.site === "playok" && card === "QS"))
    );
    if (broken) return "♥ Broken";
    return state?.history_complete === false ? "♥ Unknown" : "♥ Safe";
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

    const tag = ev.fallback ? "FALLBACK" : ev.is_endgame_dd ? "Exact DD" : ev.bot;
    timeEl.textContent = `${tag} · ${ev.elapsed_ms ?? 0}ms (${ev.backend || "wasm"})`;

    if (ev.mode === "pass" && ev.pass_candidates) {
      const dirLabel = ev.pass_dir_fallback
        ? "UNKNOWN→AGNOSTIC"
        : (latestState.pass_dir || "hold").toUpperCase();
      phaseEl.textContent = `Pass 3 (${dirLabel})`;
      candsEl.innerHTML = "";
      ev.pass_candidates.slice(0, 3).forEach((p, idx) => {
        const row = document.createElement("div");
        row.className = idx === 0 ? "ih-cand ih-cand-top" : "ih-cand";
        row.title = p.reason || "";
        row.innerHTML = `
          <span class="ih-cand-cards">${p.cards.map(formatCardHtml).join(" ")}</span>
          <span class="ih-cand-ev">EV ${p.score.toFixed(2)}</span>
        `;
        row.addEventListener("click", () => {
          markRequestedAction("pass", p.cards);
          sendToPage("PASS_CARDS", { cards: p.cards });
        });
        candsEl.appendChild(row);
      });
      playBtn.textContent = `Pass ${ev.best_pass.join(" ")}`;
      playBtn.disabled = false;
    } else if (ev.mode === "play" && ev.move_candidates) {
      phaseEl.textContent = `Trick ${ev.tricks_played + 1}/13 · ${heartsStatus(latestState, ev)}`;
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
        row.addEventListener("click", () => {
          markRequestedAction("play", m.card);
          sendToPage("PLAY_CARD", { card: m.card });
        });
        candsEl.appendChild(row);
      });
      const bestCard = pickLegalBestCard(ev, latestState) || ev.best_card;
      playBtn.textContent = `Play ${bestCard}`;
      playBtn.disabled = false;
    }

    if (hud && hud._syncUI) hud._syncUI();
  }

  // Live hand recorder: captures every public trick, pass, score, rating, opponent metadata,
  // engine decisions, moon choices, errors, and bridge WS/recovery events (strictly fair public
  // info) and flushes to background (chrome.storage.local + native /log), with direct storage
  // fallback if the service worker is stale/unreachable.
  let activeHandLog = null;
  let lastLoggedHandId = "";
  let loggedHandsCount = 0;
  let trick13FlushTimer = null;
  const recentBridgeEvents = [];

  function clearTrick13FlushTimer() {
    if (trick13FlushTimer) {
      clearTimeout(trick13FlushTimer);
      trick13FlushTimer = null;
    }
  }

  function makeHandId(state) {
    return `${state.site || "web"}:${state.tableId || "0"}:${state.tableEpoch || 0}:${state.handSerial || 0}`;
  }

  function scoresChanged(startScores, curScores) {
    if (!Array.isArray(startScores) || !Array.isArray(curScores)) return false;
    if (startScores.length !== 4 || curScores.length !== 4) return false;
    for (let i = 0; i < 4; i++) {
      if (startScores[i] !== curScores[i]) return true;
    }
    return false;
  }

  function persistHandDirectToStorage(record) {
    if (!chrome.storage || !chrome.storage.local) return;
    try {
      chrome.storage.local.get(["ironheart_hand_log"], (res) => {
        if (chrome.runtime && chrome.runtime.lastError) return;
        const list = Array.isArray(res && res.ironheart_hand_log) ? res.ironheart_hand_log : [];
        list.push(record);
        if (list.length > MAX_DIRECT_STORED_HANDS) {
          list.splice(0, list.length - MAX_DIRECT_STORED_HANDS);
        }
        chrome.storage.local.set({ ironheart_hand_log: list }, () => {
          if (!chrome.runtime || !chrome.runtime.lastError) {
            loggedHandsCount = list.length;
            updateBackendFooter();
          }
        });
      });
    } catch (_) {
      // storage inaccessible (context invalidated)
    }
  }

  function recordBridgeEvent(evt) {
    if (!evt || typeof evt !== "object") return;
    if (activeHandLog && !activeHandLog.flushed) {
      if (!Array.isArray(activeHandLog.events)) activeHandLog.events = [];
      activeHandLog.events.push(evt);
    } else {
      recentBridgeEvents.push(evt);
      if (recentBridgeEvents.length > 30) {
        recentBridgeEvents.splice(0, recentBridgeEvents.length - 30);
      }
    }
  }

  function flushActiveHandLog(reason, endScores, endRating, gameOutcome, endTimeRemainingMs) {
    if (!activeHandLog) return;
    if (activeHandLog.flushed) return;
    const hasTricks = Array.isArray(activeHandLog.completed_tricks) && activeHandLog.completed_tricks.length > 0;
    const hasErrors = Array.isArray(activeHandLog.errors) && activeHandLog.errors.length > 0;
    const hasDecisions = Array.isArray(activeHandLog.decisions) && activeHandLog.decisions.length > 0;
    if (!hasTricks && !hasErrors && !hasDecisions && !activeHandLog.request_ids.length) return;
    if (activeHandLog.record_id === lastLoggedHandId) return;

    clearTrick13FlushTimer();
    activeHandLog.flushed = true;
    lastLoggedHandId = activeHandLog.record_id;
    activeHandLog.ts_end = Date.now();
    activeHandLog.flush_reason = reason;
    const pendingSettlement = activeHandLog.site === "playok" && activeHandLog.completed_tricks.length === 13 &&
      !scoresChanged(activeHandLog.start_match_scores, endScores);
    if (Array.isArray(endScores) && endScores.length === 4 && !pendingSettlement) {
      activeHandLog.end_match_scores = endScores.slice();
    }
    if (endRating) activeHandLog.end_rating = endRating;
    if (typeof gameOutcome === "number") activeHandLog.game_outcome = gameOutcome;
    const normEndClock = normalizeTimeRemainingMs(endTimeRemainingMs);
    if (normEndClock !== null) {
      activeHandLog.end_time_remaining_ms = normEndClock;
      activeHandLog.my_time_remaining_ms = normEndClock;
    } else if (typeof activeHandLog.my_time_remaining_ms === "number") {
      activeHandLog.end_time_remaining_ms = activeHandLog.my_time_remaining_ms;
    }

    const record = { ...activeHandLog };
    delete record.flushed;

    if (chrome.runtime && chrome.runtime.sendMessage) {
      try {
        chrome.runtime.sendMessage(
          {
            type: "IRONHEART_LOG_HAND",
            nativeUrl: settings.nativeUrl,
            payload: record,
          },
          (res) => {
            const lastErr = chrome.runtime && chrome.runtime.lastError;
            if (lastErr || !res || !res.ok) {
              swWarning =
                (lastErr && lastErr.message) ||
                (res && (res.localError || res.streamError)) ||
                "SW dropped hand log";
              persistHandDirectToStorage(record);
              updateBackendFooter();
              return;
            }
            swWarning = "";
            if (typeof res.localCount === "number") {
              loggedHandsCount = res.localCount;
            }
            if (typeof res.nativeLoggedHands === "number") {
              nativeLoggedHandsCount = res.nativeLoggedHands;
            }
            updateBackendFooter();
          }
        );
      } catch (err) {
        swWarning = String(err && err.message ? err.message : err);
        persistHandDirectToStorage(record);
        updateBackendFooter();
      }
    } else {
      persistHandDirectToStorage(record);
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
        const sameTable = state.site !== "playok" || (state.tableId === activeHandLog.tableId &&
          state.tableEpoch === activeHandLog.table_epoch);
        if (sameTable &&
          Array.isArray(state.completed_tricks) &&
          state.completed_tricks.length > activeHandLog.completed_tricks.length
        ) {
          activeHandLog.completed_tricks = state.completed_tricks.slice();
        }
        const delayedSettlement =
          state.site === "playok" &&
          sameTable &&
          state.phase === "hand_over" &&
          activeHandLog.completed_tricks.length === 13 &&
          !scoresChanged(activeHandLog.start_match_scores, state.match_scores);
        if (!delayedSettlement) {
          flushActiveHandLog(
            state.phase,
            sameTable ? state.match_scores : null,
            state.my_rating,
            sameTable ? state.game_outcome : undefined,
            sameTable ? state.my_time_remaining_ms : null
          );
        }
      }
      if (state.phase === "lobby" || state.phase === "waiting_table") {
        clearTrick13FlushTimer();
        activeHandLog = null;
      }
      return;
    }

    const hid = makeHandId(state);
    if (!activeHandLog || activeHandLog.id !== hid) {
      // op=88 can seat us before the deal and the score attributes arrive.
      if (state.phase !== "moon_choice" && !state.hand?.length &&
          !state.completed_tricks?.length && !state.current_trick) return;
      if (activeHandLog && !activeHandLog.flushed) {
        const sameTable = state.site !== "playok" || (state.tableId === activeHandLog.tableId &&
          state.tableEpoch === activeHandLog.table_epoch);
        flushActiveHandLog(
          "next_hand",
          sameTable ? state.match_scores : null,
          state.my_rating,
          sameTable ? state.game_outcome : undefined,
          sameTable ? state.my_time_remaining_ms : null
        );
      }
      clearTrick13FlushTimer();
      const startClockMs = normalizeTimeRemainingMs(state.my_time_remaining_ms);
      activeHandLog = {
        id: hid,
        record_id: crypto.randomUUID(),
        request_ids: [],
        site: state.site || (isPlayOk ? "playok" : "cardgames"),
        tableId: state.tableId || null,
        my_seat: state.mySeat ?? null,
        table_epoch: state.tableEpoch ?? null,
        handSerial: state.handSerial || 0,
        ts_start: Date.now(),
        my_username: state.my_username || null,
        my_rating: state.my_rating || null,
        room_name: state.room_name || null,
        room_count: typeof state.room_count === "number" ? state.room_count : null,
        opponents: Array.isArray(state.opponents) ? state.opponents.slice() : [],
        time_control_min: state.time_control_min || null,
        time_control_ms: normalizeTimeRemainingMs(state.time_control_ms),
        start_time_remaining_ms: startClockMs,
        my_time_remaining_ms: startClockMs,
        opp_min_time_remaining_ms: normalizeTimeRemainingMs(state.opp_min_time_remaining_ms),
        table_desc: state.table_desc || "",
        game_outcome: typeof state.game_outcome === "number" ? state.game_outcome : 8,
        target_score: state.target_score || (state.site === "playok" ? 75 : 100),
        objective: state.site === "playok" ? "winner_take_all" : state.objective || "winner_take_all",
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
        errors: [],
        moon_choices: [],
        events: recentBridgeEvents.splice(0, recentBridgeEvents.length),
        bot: settings.bot,
        engine: settings.engine,
        flushed: false,
      };
    }

    if (!activeHandLog.initial_hand.length && state.hand?.length === 13 &&
        !state.completed_tricks?.length) activeHandLog.initial_hand = state.hand.slice();
    if (state.pass_dir && state.pass_dir !== "hold") activeHandLog.pass_dir = state.pass_dir;
    if (Array.isArray(state.opponents) && state.opponents.length > 0) {
      activeHandLog.opponents = state.opponents.slice();
    }
    if (state.time_control_min) activeHandLog.time_control_min = state.time_control_min;
    const tcMs = normalizeTimeRemainingMs(state.time_control_ms);
    if (tcMs !== null) activeHandLog.time_control_ms = tcMs;
    const myClkMs = normalizeTimeRemainingMs(state.my_time_remaining_ms);
    if (myClkMs !== null) {
      if (activeHandLog.start_time_remaining_ms === null) {
        activeHandLog.start_time_remaining_ms = myClkMs;
      }
      activeHandLog.my_time_remaining_ms = myClkMs;
    }
    const oppClkMs = normalizeTimeRemainingMs(state.opp_min_time_remaining_ms);
    if (oppClkMs !== null) activeHandLog.opp_min_time_remaining_ms = oppClkMs;
    if (state.table_desc) activeHandLog.table_desc = state.table_desc;
    if (typeof state.game_outcome === "number") activeHandLog.game_outcome = state.game_outcome;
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
    if (
      Array.isArray(state.completed_tricks) &&
      state.completed_tricks.length >= activeHandLog.completed_tricks.length
    ) {
      activeHandLog.completed_tricks = state.completed_tricks.slice();
    }

    // Do NOT flush prematurely the instant Trick 13 lands — wait for PlayOK's
    // updated match_scores (including moon -26/+26 branch) or next_hand/hand_over,
    // On PlayOK an unchanged board can precede a delayed moon settlement.
    // The next deal, table close or pagehide also persists the current record.
    if (activeHandLog.completed_tricks.length >= 13 && !activeHandLog.flushed) {
      if (state.phase === "moon_choice") {
        // Moon choice dialog is open; defer flush until choice resolves and scores update.
        clearTrick13FlushTimer();
      } else if (scoresChanged(activeHandLog.start_match_scores, state.match_scores)) {
        flushActiveHandLog(
          "scores_updated",
          state.match_scores,
          state.my_rating,
          state.game_outcome,
          state.my_time_remaining_ms
        );
      } else if (state.site !== "playok" && !trick13FlushTimer) {
        const expectedHid = activeHandLog.id;
        trick13FlushTimer = setTimeout(() => {
          trick13FlushTimer = null;
          if (!activeHandLog || activeHandLog.flushed || activeHandLog.id !== expectedHid) return;
          const st = latestState || state;
          flushActiveHandLog(
            "13_tricks_timeout",
            st.match_scores,
            st.my_rating,
            st.game_outcome,
            st.my_time_remaining_ms
          );
        }, TRICK13_FLUSH_TIMEOUT_MS);
      }
    }
  }

  function recordEvalDecision(payload, resp, state) {
    if (!activeHandLog || activeHandLog.flushed || !resp) return;
    const moveCands = Array.isArray(resp.move_candidates)
      ? resp.move_candidates.slice(0, 5).map((m) => ({
          card: m.card,
          score: m.score,
          reason: m.reason || "",
        }))
      : null;
    const passCands = Array.isArray(resp.pass_candidates)
      ? resp.pass_candidates.slice(0, 5).map((p) => ({
          cards: Array.isArray(p.cards) ? p.cards.slice() : p.cards,
          score: p.score,
          reason: p.reason || "",
        }))
      : null;

    activeHandLog.decisions.push({
      request_id: payload.request_id,
      engine_build: resp.engine_build || null,
      ts: Date.now(),
      ok: Boolean(resp.ok),
      mode: payload.mode,
      trick_idx: (payload.completed_tricks || []).length,
      trick_len:
        payload.current_trick && Array.isArray(payload.current_trick.cards)
          ? payload.current_trick.cards.length
          : 0,
      bot: payload.bot,
      backend: resp.backend || settings.engine,
      native_fallback_reason: resp.native_fallback_reason || null,
      loaded_models: resp.loaded_models || (resp.backend === "native" ? nativeModels : wasmModels) || null,
      elapsed_ms: typeof resp.elapsed_ms === "number" ? resp.elapsed_ms : null,
      my_time_remaining_ms: normalizeTimeRemainingMs(payload.time_remaining_ms ?? state?.my_time_remaining_ms),
      opp_min_time_remaining_ms: normalizeTimeRemainingMs(state?.opp_min_time_remaining_ms),
      time_control_ms: normalizeTimeRemainingMs(state?.time_control_ms),
      pass_dir: payload.pass_dir || "hold",
      pass_dir_fallback: Boolean(resp.pass_dir_fallback),
      hand: Array.isArray(payload.hand) ? payload.hand.slice() : [],
      current_trick: payload.current_trick
        ? {
            leader: payload.current_trick.leader,
            cards: Array.isArray(payload.current_trick.cards)
              ? payload.current_trick.cards.slice()
              : [],
          }
        : null,
      site_legal_moves: Array.isArray(state?.legal_moves) ? state.legal_moves.slice() : null,
      legal_moves:
        Array.isArray(resp.legal_moves) && resp.legal_moves.length > 0
          ? resp.legal_moves.slice()
          : state && Array.isArray(state.legal_moves)
          ? state.legal_moves.slice()
          : [],
      best_card: resp.best_card || null,
      best_pass: resp.best_pass || null,
      requested_card: resp.requested_card || null,
      requested_pass: resp.requested_pass || null,
      move_candidates: moveCands,
      pass_candidates: passCands,
      top_ev:
        moveCands && moveCands[0]
          ? moveCands[0].score
          : passCands && passCands[0]
          ? passCands[0].score
          : null,
      second_ev:
        moveCands && moveCands[1]
          ? moveCands[1].score
          : passCands && passCands[1]
          ? passCands[1].score
          : null,
      is_dd: Boolean(resp.is_endgame_dd),
      fallback: Boolean(resp.fallback),
      error_kind: resp.error_kind || null,
      error: resp.error || null,
    });
  }

  function recordEvalError(errKind, errMsg, payload, state, elapsedMs, extra = {}) {
    if (!activeHandLog || activeHandLog.flushed) return;
    if (!Array.isArray(activeHandLog.errors)) activeHandLog.errors = [];
    activeHandLog.errors.push({
      ts: Date.now(),
      request_id: payload?.request_id || null,
      kind: errKind,
      error: errMsg,
      mode: payload ? payload.mode : state ? state.phase : null,
      trick_idx: payload && Array.isArray(payload.completed_tricks) ? payload.completed_tricks.length : null,
      pass_dir: payload ? payload.pass_dir : null,
      bot: payload ? payload.bot : settings.bot,
      engine: settings.engine,
      elapsed_ms: elapsedMs,
      my_time_remaining_ms: normalizeTimeRemainingMs(payload?.time_remaining_ms ?? state?.my_time_remaining_ms),
      ...extra,
    });
  }

  function handleEvalFailure(mySeq, evalKey, state, payload, errKind, errMsg, elapsedMs) {
    if (mySeq !== evalSeq) return;
    clearEvalTimers();

    if (errKind === "sw_error") {
      swWarning = errMsg || "Service worker error";
      updateBackendFooter();
    }

    if (evalFailureKey !== evalKey) {
      evalFailureKey = evalKey;
      evalFailureCount = 0;
    }
    evalFailureCount += 1;

    recordEvalError(errKind, errMsg, payload, state, elapsedMs, { attempt: evalFailureCount });
    recordEvalDecision(
      payload,
      {
        ok: false,
        backend: settings.engine,
        elapsed_ms: elapsedMs,
        error_kind: errKind,
        error: errMsg,
      },
      state
    );

    if (!(state.site === "playok" && settings.autoPlay) && evalFailureCount <= EVAL_MAX_RETRIES) {
      const backoffMs = EVAL_RETRY_BACKOFF_MS * evalFailureCount;
      renderEval({
        ok: false,
        error: `${errMsg} — retrying (${evalFailureCount}/${EVAL_MAX_RETRIES})…`,
      });
      evalRetryTimer = setTimeout(() => {
        evalRetryTimer = null;
        if (mySeq !== evalSeq || !latestState || latestState.phase !== state.phase) return;
        lastEvalKey = "";
        handleState(latestState);
      }, backoffMs);
      return;
    }

    // Retries exhausted: if Auto-Play is enabled, NEVER freeze/timeout on PlayOK —
    // execute a safe legal fallback immediately and log full error/fallback telemetry.
    if (settings.autoPlay && latestState && latestState.phase === state.phase) {
      if (state.phase === "play") {
        const fbCard = pickSafeFallbackPlay(latestState);
        if (fbCard) {
          const fbResp = {
            ok: true,
            mode: "play",
            bot: "fallback",
            backend: "fallback",
            best_card: fbCard,
            requested_card: fbCard,
            move_candidates: [
              { card: fbCard, score: 0, reason: `Emergency legal fallback (${errKind}: ${errMsg})` },
            ],
            tricks_played: (latestState.completed_tricks || []).length,
            hearts_broken: false,
            is_endgame_dd: false,
            legal_moves: latestState.legal_moves || [],
            elapsed_ms: elapsedMs,
            fallback: true,
            error_kind: errKind,
            error: errMsg,
          };
          latestEval = fbResp;
          recordEvalError("fallback_play", `Requested legal fallback ${fbCard} after ${errKind}: ${errMsg}`, payload, latestState, elapsedMs, {
            requested_card: fbCard,
          });
          recordEvalDecision(payload, fbResp, latestState);
          renderEval(fbResp);
          sendToPage("PLAY_CARD", { card: fbCard });
          scheduleAutoRetry("play", evalKey);
          return;
        }
      } else if (state.phase === "pass") {
        const fbPass = pickSafeFallbackPass(latestState);
        if (fbPass) {
          const fbResp = {
            ok: true,
            mode: "pass",
            bot: "fallback",
            backend: "fallback",
            best_pass: fbPass,
            requested_pass: fbPass,
            pass_candidates: [
              { cards: fbPass, score: 0, reason: `Emergency high-card pass fallback (${errKind}: ${errMsg})` },
            ],
            elapsed_ms: elapsedMs,
            fallback: true,
            error_kind: errKind,
            error: errMsg,
          };
          latestEval = fbResp;
          recordEvalError("fallback_pass", `Requested fallback pass ${fbPass.join(" ")} after ${errKind}: ${errMsg}`, payload, latestState, elapsedMs, {
            requested_pass: fbPass,
          });
          recordEvalDecision(payload, fbResp, latestState);
          renderEval(fbResp);
          sendToPage("PASS_CARDS", { cards: fbPass });
          scheduleAutoRetry("pass", evalKey);
          return;
        }
      }
    }

    renderEval({ ok: false, error: `${errMsg} (retries exhausted)` });
  }

  function handleState(state) {
    if (state.phase !== "pass" && state.phase !== "play") ++evalSeq;
    const sameScheduledAction = state.actionKey && latestState?.actionKey === state.actionKey && (autoTimer || retryTimer);
    latestState = state;
    updateHandRecorder(state);
    updateBackendFooter();

    const phaseEl = document.getElementById("ih-phase-label");
    const candsEl = document.getElementById("ih-cands");
    const playBtn = document.getElementById("ih-btn-play-now");
    const timeEl = document.getElementById("ih-timing-label");

    if (state.phase === "lobby" || state.phase === "waiting_table") {
      clearAutoTimers();
      clearEvalTimers();
      latestEval = null;
      lastEvalKey = "";
      evalFailureKey = "";
      evalFailureCount = 0;
      sendToPage("CLEAR_HIGHLIGHTS");
      if (phaseEl) {
        const roomLabel = state.room_name
          ? `${state.room_name}${state.room_count ? ` (${state.room_count})` : ""}`
          : "PlayOK Lobby";
        phaseEl.textContent =
          state.phase === "lobby"
            ? `${roomLabel} · ${state.lobby_std_open || 0} open`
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
      clearEvalTimers();
      latestEval = null;
      lastEvalKey = "";
      evalFailureKey = "";
      evalFailureCount = 0;
      sendToPage("CLEAR_HIGHLIGHTS");
      if (phaseEl) {
        phaseEl.textContent =
          state.phase === "deal"
            ? (state.site === "playok" ? "Ready to Start" : "Ready to Deal")
            : "Hand Complete";
      }
      if (candsEl) {
        const scoreLine = `Scores: You ${state.match_scores[0]} · L ${state.match_scores[1]} · T ${state.match_scores[2]} · R ${state.match_scores[3]}`;
        candsEl.innerHTML = "";
        if (state.auto_join_paused && state.auto_join_status) {
          const pauseDiv = document.createElement("div");
          pauseDiv.className = "ih-label";
          pauseDiv.style.fontSize = "11px";
          pauseDiv.textContent = state.auto_join_status;
          candsEl.appendChild(pauseDiv);
        }
        const scoreDiv = document.createElement("div");
        scoreDiv.className = "ih-label";
        scoreDiv.style.fontSize = "11px";
        scoreDiv.textContent = scoreLine;
        candsEl.appendChild(scoreDiv);
      }
      if (playBtn) {
        playBtn.textContent =
          state.phase === "deal"
            ? (state.site === "playok" ? "Start Game" : "Deal Hand")
            : "Next Hand";
        playBtn.disabled = false;
      }
      if (!sameScheduledAction) maybeAutoAct();
      return;
    }

    if (state.phase === "confirm_ok") {
      clearEvalTimers();
      latestEval = null;
      lastEvalKey = "";
      evalFailureKey = "";
      evalFailureCount = 0;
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
      if (!sameScheduledAction) maybeAutoAct();
      return;
    }

    if (state.phase === "moon_choice") {
      clearEvalTimers();
      latestEval = null;
      lastEvalKey = "";
      evalFailureKey = "";
      evalFailureCount = 0;
      const obj = state.site === "playok" ? "winner_take_all" : state.objective;
      const decision = getOptimalMoonDecision(state.match_scores, state.target_score, obj);
      const opt = decision.choice;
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
          row.addEventListener("click", () => {
            recordMoonChoiceTelemetry(state, decision, item.val);
            sendToPage("MOON_CHOICE", { choice: item.val });
          });
          candsEl.appendChild(row);
        });
      }
      if (playBtn) {
        playBtn.textContent = opt === 1 ? "Choose +26 to Opponents" : "Choose -26 from Self";
        playBtn.disabled = false;
      }
      if (!sameScheduledAction) maybeAutoAct();
      return;
    }

    if (state.phase !== "pass" && state.phase !== "play") {
      clearAutoTimers();
      clearEvalTimers();
      latestEval = null;
      lastEvalKey = "";
      evalFailureKey = "";
      evalFailureCount = 0;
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
      hid: makeHandId(state),
      seat: state.mySeat,
      legal: state.legal_moves,
      history: state.history_complete,
      received: state.received,
      b: settings.bot,
      e: settings.engine,
      h: state.hand,
      ct: state.completed_tricks,
      cur: state.current_trick,
      pd: state.pass_dir,
      po: state.passed_out,
      ts: state.target_score,
      ms: state.match_scores,
      obj: state.site === "playok" ? "winner_take_all" : state.objective || "winner_take_all",
      moon: state.site === "playok" ? true : Boolean(state.allow_moon_minus_26),
    });
    if (evalKey === lastEvalKey) return;
    clearAutoTimers();
    clearEvalTimers();
    lastEvalKey = evalKey;
    latestEval = null;
    if (playBtn) playBtn.disabled = true;
    if (candsEl) candsEl.textContent = "";

    const mySeq = ++evalSeq;
    const evalStartedAt = Date.now();
    if (phaseEl) {
      phaseEl.textContent =
        state.phase === "pass"
          ? `Thinking pass (${settings.bot})…`
          : `Thinking play (${settings.bot})…`;
    }

    const myClockMs = normalizeTimeRemainingMs(state.my_time_remaining_ms);
    const payload = {
      request_id: crypto.randomUUID(),
      hand_record_id: activeHandLog?.record_id,
      bot: settings.bot,
      mode: state.phase,
      match_scores: state.match_scores,
      target_score: state.target_score || (state.site === "playok" ? 75 : 100),
      objective: state.site === "playok" ? "winner_take_all" : state.objective || "winner_take_all",
      allow_moon_minus_26: state.site === "playok" ? true : Boolean(state.allow_moon_minus_26),
      pass_dir: state.pass_dir || "hold",
      hand: state.hand,
      passed_out: state.passed_out || [],
      received: state.received || [],
      completed_tricks: state.completed_tricks || [],
      current_trick: state.current_trick || null,
    };
    if (myClockMs !== null) {
      payload.time_remaining_ms = myClockMs;
    }

    if (state.phase === "play" && state.history_complete === false) {
      const card = pickSafeFallbackPlay(state);
      if (!card) return;
      latestEval = {
        ok: true, mode: "play", backend: "bridge", bot: "fallback", fallback: true,
        best_card: card, move_candidates: [{ card, score: 0, reason: "Incomplete public trick history" }],
        legal_moves: state.legal_moves, tricks_played: 13 - state.hand.length,
        error_kind: "incomplete_history",
      };
      recordEvalDecision(payload, latestEval, state);
      renderEval(latestEval);
      maybeAutoAct();
      return;
    }

    activeHandLog?.request_ids.push(payload.request_id);
    let evalSettled = false;
    const watchdogMs = computeEvalWatchdogMs(myClockMs);
    evalWatchdogTimer = setTimeout(() => {
      if (evalSettled || mySeq !== evalSeq) return;
      evalSettled = true;
      handleEvalFailure(
        mySeq,
        evalKey,
        state,
        payload,
        "timeout",
        `Eval watchdog timed out after ${watchdogMs}ms`,
        Date.now() - evalStartedAt
      );
    }, watchdogMs);

    try {
      chrome.runtime.sendMessage(
        {
          type: "IRONHEART_EVAL",
          engine: settings.engine,
          nativeUrl: settings.nativeUrl,
          payload,
        },
        (resp) => {
          if (evalSettled || mySeq !== evalSeq) return;
          evalSettled = true;
          clearEvalTimers();
          if (chrome.runtime.lastError) {
            handleEvalFailure(
              mySeq,
              evalKey,
              state,
              payload,
              "sw_error",
              chrome.runtime.lastError.message || "Service worker error",
              Date.now() - evalStartedAt
            );
            return;
          }
          if (!resp || !resp.ok) {
            handleEvalFailure(
              mySeq,
              evalKey,
              state,
              payload,
              "eval_error",
              (resp && resp.error) || "Empty eval response",
              (resp && typeof resp.elapsed_ms === "number" ? resp.elapsed_ms : Date.now() - evalStartedAt)
            );
            return;
          }

          swWarning = "";
          evalFailureKey = "";
          evalFailureCount = 0;
          latestEval = resp;
          if (resp.backend === "native") {
            nativeOnline = true;
            if (resp.loaded_models) nativeModels = resp.loaded_models;
          } else {
            if (resp.native_fallback_reason) nativeOnline = false;
            if (resp.loaded_models) wasmModels = resp.loaded_models;
          }
          renderEval(resp);
          recordEvalDecision(payload, resp, state);
          pushHighlights(resp);
          maybeAutoAct();
        }
      );
    } catch (err) {
      if (!evalSettled) {
        evalSettled = true;
        clearEvalTimers();
        handleEvalFailure(
          mySeq,
          evalKey,
          state,
          payload,
          "sw_error",
          String(err && err.message ? err.message : err),
          Date.now() - evalStartedAt
        );
      }
    }
  }

  window.addEventListener("message", (ev) => {
    if (ev.source !== window || !ev.data || ev.data.source !== "IRONHEART_PAGE") return;
    if (ev.data.type === "STATE") {
      handleState(ev.data.payload);
    } else if (ev.data.type === "EVENT") {
      recordBridgeEvent(ev.data.payload);
    }
  });

  window.addEventListener("pagehide", () => {
    if (activeHandLog && !activeHandLog.flushed) {
      const st = latestState || {};
      flushActiveHandLog("page_unload", st.match_scores, st.my_rating, st.game_outcome, st.my_time_remaining_ms);
    }
  });

  loadSettings().then(() => {
    buildHud();
    pingNativeServer();
    queryLoadedModelsAndLogCount();
    setInterval(pingNativeServer, 8000);
    syncAutoJoinToPage();
    sendToPage("FORCE_SYNC");
  });
})();
