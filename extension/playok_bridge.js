// IronHeart v5.0 — MAIN-world PlayOK Hearts WebSocket bridge (runs at document_start).
// Strictly observes ONLY server-sent public / human-visible packets (PlayOK never sends opponents' hidden cards).
// Includes Multi-Room/Multi-Server Auto-Hopper (op=32 / /join), Live Opponent Rating & Guest Detection (op=24/25/27/30/31/33),
// WTA K=32 Elo/hr Max-Elo Auto-Join, Auto-Create Standard Rated 100pt Table, Auto-Start, and Anti-Freeze Watchdogs.
(() => {
  if (window.__IRONHEART_PLAYOK_BRIDGE_LOADED__) return;
  window.__IRONHEART_PLAYOK_BRIDGE_LOADED__ = true;

  // Verified against PlayOK su.png + rb.png/rr.png + f.yf:
  // suitIdx = cardRaw % 4: 0=Hearts(H), 1=Diamonds(D), 2=Clubs(C), 3=Spades(S)
  // rankIdx = Math.floor(cardRaw / 8) % 16: 2..14 => 2..A
  const PLAYOK_SUITS = ["H", "D", "C", "S"];
  const PLAYOK_RANKS = [
    null, null, "2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A", null,
  ];
  const RANK_VALUE = {
    "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8,
    "9": 9, "T": 10, "J": 11, "Q": 12, "K": 13, "A": 14,
  };
  // PlayOK fallback rating-gate table thresholds (ttype 3..9); dynamically overridden by server set_rank
  const TTYPE_MIN_RATING = [0, 99999, 99999, 1200, 1350, 1500, 1650, 1800, 1950, 2100];

  function decodePlayOkCard(rawOrFull) {
    const r = ((rawOrFull % 128) + 128) % 128;
    const rankIdx = Math.floor(r / 8) % 16;
    const suitIdx = r % 4;
    const rankChar = PLAYOK_RANKS[rankIdx];
    const suitChar = PLAYOK_SUITS[suitIdx];
    if (!rankChar || !suitChar) return null;
    return rankChar + suitChar;
  }

  function resolveTrickWinner(leader, cards) {
    const leadSuit = cards[0][1];
    let bestIdx = 0;
    let bestVal = RANK_VALUE[cards[0][0]];
    for (let i = 1; i < 4; i++) {
      if (cards[i][1] === leadSuit && RANK_VALUE[cards[i][0]] > bestVal) {
        bestVal = RANK_VALUE[cards[i][0]];
        bestIdx = i;
      }
    }
    return (leader + bestIdx) & 3;
  }

  // Evaluate PlayOK's W legal-move rule structure (mirrors hr.js Kc/Nc) for single-card play
  function parseWRules(W, mySeat) {
    let reqCount = 0;
    let unrestrictedPass = false;
    const singleRules = [];
    let c = 0;
    while (c + 1 < W.length) {
      const seat = W[c];
      const numRules = W[c + 1];
      c += 2;
      for (let h = 0; h < numRules; h++) {
        if (c + 1 >= W.length) break;
        const header = W[c];
        const ruleLen = W[c + 1];
        const count = header % 128;
        const ruleType = Math.floor(header / 128);
        const data = W.slice(c + 2, c + 2 + ruleLen);
        if (seat === mySeat || seat === -1) {
          if (count === 3 && ruleType === 0 && ruleLen === 0) unrestrictedPass = true;
          if (reqCount === 0) reqCount = count;
          if (count === 1) {
            singleRules.push({ ruleType, data });
          }
        }
        if (ruleLen < 0) return { reqCount: 0, singleRules: [] };
        c += 2 + ruleLen;
      }
    }
    return { reqCount, singleRules, unrestrictedPass };
  }

  function cardMatchesSingleRule(cardRaw, rule) {
    const r = cardRaw % 128;
    const rankIdx = Math.floor(r / 8) % 16;
    const suitIdx = r % 4;
    const { ruleType, data } = rule;
    if (ruleType === 0) return true;
    if (ruleType === 1) return data.includes(suitIdx);
    if (ruleType === 2) return data.includes(rankIdx);
    if (ruleType === 3) {
      return data.some((d) => Math.floor(d / 8) % 16 === rankIdx && d % 4 === suitIdx);
    }
    if (ruleType === 4) {
      return !data.some((d) => Math.floor(d / 8) % 16 === rankIdx && d % 4 === suitIdx);
    }
    return false;
  }

  function computeLegalCodesFromW(handRaw, W, mySeat) {
    const { reqCount, singleRules, unrestrictedPass } = parseWRules(W, mySeat);
    if (reqCount !== 1) return { reqCount, unrestrictedPass, legalCodes: [] };
    const legalCodes = [];
    for (const raw of handRaw) {
      const clean = raw & -5;
      const code = decodePlayOkCard(clean);
      if (!code) continue;
      if (singleRules.length === 0 || singleRules.some((rule) => cardMatchesSingleRule(clean, rule))) {
        legalCodes.push(code);
      }
    }
    return { reqCount, legalCodes };
  }

  // Lobby + player + table + multi-room state
  const tables = new Map();
  const lobbyTables = new Map(); // tableId -> LobbyTable
  const playerRatings = new Map(); // username -> numeric rating (registered rated players only)
  const playerMeta = new Map(); // username -> { flags, isGuest, tableNum, rating }
  const roomPlayers = new Set(); // usernames currently in this room
  const blockedTables = new Map(); // tableId -> unblockTimestampMs
  const roomHistory = new Map(); // roomName -> { lastVisitedAt, cooldownUntil, observedOpenTables, observedRatedPlayers, observedAvgElo, emptyStrikes }

  const ROOM_HISTORY_STORAGE_KEY = "ironheart_playok_room_history_v1";
  const LANDING_AUTOSTART_KEY = "ironheart_playok_landing_autostart_v1";
  const TAB_LEASE_STORAGE_KEY = "ironheart.playok.tab-lease.v1";
  const TAB_LEASE_CHANNEL_NAME = "ironheart.playok.tab-lease.v1";
  const TAB_LEASE_TTL_MS = 11000;
  const TAB_LEASE_HEARTBEAT_MS = 3000;
  const TAB_ID = (() => {
    try {
      if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
        return crypto.randomUUID();
      }
    } catch (_) {}
    return `tab-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
  })();

  let activeTableId = null;
  let currentOpenTableId = null;
  let activeWs = null;
  let wsConnectedEver = false;
  let wsDisconnectedAt = 0;
  let lastRecoveryAt = 0;
  const bridgeLoadedAt = Date.now();
  let myUsername = "";
  let myRating = 1200;
  let lastSig = "";
  let autoJoinConfig = { enabled: false, allowJack: false };
  let autoJoinStatus = "";
  let autoJoinPausedByTab = "";
  let lastJoinActionAt = 0;
  let createdByUsTableId = null;
  let pendingCreateTableAt = 0;
  const peerTabLeases = new Map(); // tabId -> { tabId, username, mode, tableId, updatedAt, expiresAt }
  let lastLeaseWriteAt = 0;
  let lastWrittenLeaseSig = "";
  let tabLeaseChannel = null;

  function leasePriority(mode) {
    if (mode === "active_game") return 3;
    if (mode === "seated") return 2;
    if (mode === "auto_join") return 1;
    return 0;
  }

  function isSameAccountLease(lease) {
    if (!lease || !lease.tabId || lease.tabId === TAB_ID) return false;
    if (lease.username && myUsername && lease.username !== myUsername) return false;
    return true;
  }

  function isLeaseFresh(lease, now = Date.now()) {
    if (!lease || typeof lease !== "object" || !lease.tabId || !lease.mode) return false;
    const updatedAt = Number(lease.updatedAt) || 0;
    if (now - updatedAt > TAB_LEASE_TTL_MS) return false;
    if (typeof lease.expiresAt === "number" && now >= lease.expiresAt) return false;
    return true;
  }

  function readStoredTabLease() {
    try {
      const ls = window.localStorage;
      if (!ls || typeof ls.getItem !== "function") return null;
      const raw = ls.getItem(TAB_LEASE_STORAGE_KEY);
      if (!raw) return null;
      const parsed = JSON.parse(raw);
      return parsed && typeof parsed === "object" ? parsed : null;
    } catch (_) {
      return null;
    }
  }

  function writeStoredTabLease(lease) {
    try {
      const ls = window.localStorage;
      if (!ls || typeof ls.setItem !== "function") return false;
      ls.setItem(TAB_LEASE_STORAGE_KEY, JSON.stringify(lease));
      return true;
    } catch (_) {
      return false;
    }
  }

  function removeOwnStoredTabLease() {
    try {
      const ls = window.localStorage;
      if (!ls || typeof ls.getItem !== "function" || typeof ls.removeItem !== "function") return;
      const cur = readStoredTabLease();
      if (cur && cur.tabId === TAB_ID) {
        ls.removeItem(TAB_LEASE_STORAGE_KEY);
      }
    } catch (_) {}
  }

  function postTabLeaseMessage(msg) {
    try {
      if (tabLeaseChannel) tabLeaseChannel.postMessage(msg);
    } catch (_) {}
  }

  function releaseTabLease() {
    removeOwnStoredTabLease();
    if (lastWrittenLeaseSig) {
      lastWrittenLeaseSig = "";
      lastLeaseWriteAt = 0;
      postTabLeaseMessage({ type: "release", tabId: TAB_ID });
    }
  }

  function formatTabPauseReason(lease) {
    if (!lease) return "Paused: active in another tab";
    if (lease.mode === "active_game") {
      return lease.tableId
        ? `Paused: playing #${lease.tableId} in another tab`
        : "Paused: active game in another tab";
    }
    if (lease.mode === "seated") {
      return lease.tableId
        ? `Paused: seated #${lease.tableId} in another tab`
        : "Paused: seated in another tab";
    }
    return "Paused: Auto-Join active in another tab";
  }

  function initTabLeaseChannel() {
    const onPeerLeaseEvent = () => {
      const wasPaused = Boolean(autoJoinPausedByTab);
      const st = syncTabLease();
      if (autoJoinConfig.enabled) {
        if (st.paused) autoJoinStatus = st.reason;
        else if (wasPaused) autoJoinStatus = "Resuming Auto-Join…";
      }
      publishState(false);
    };
    try {
      if (typeof BroadcastChannel === "function") {
        tabLeaseChannel = new BroadcastChannel(TAB_LEASE_CHANNEL_NAME);
        tabLeaseChannel.onmessage = (ev) => {
          const msg = ev && ev.data;
          if (!msg || msg.tabId === TAB_ID) return;
          if (msg.type === "claim" && msg.lease && isLeaseFresh(msg.lease)) {
            peerTabLeases.set(msg.tabId, { ...msg.lease, _fromStorage: false });
            onPeerLeaseEvent();
          } else if (msg.type === "release" && msg.tabId) {
            peerTabLeases.delete(msg.tabId);
            onPeerLeaseEvent();
          }
        };
      }
    } catch (_) {
      tabLeaseChannel = null;
    }
    try {
      if (typeof window.addEventListener === "function") {
        window.addEventListener("storage", (ev) => {
          if (!ev || ev.key !== TAB_LEASE_STORAGE_KEY) return;
          if (!ev.newValue) {
            if (ev.oldValue) {
              try {
                const prev = JSON.parse(ev.oldValue);
                if (prev && prev.tabId && prev.tabId !== TAB_ID) {
                  peerTabLeases.delete(prev.tabId);
                }
              } catch (_) {}
            }
            onPeerLeaseEvent();
            return;
          }
          try {
            const next = JSON.parse(ev.newValue);
            if (next && next.tabId && next.tabId !== TAB_ID && isLeaseFresh(next)) {
              peerTabLeases.set(next.tabId, { ...next, _fromStorage: true });
              onPeerLeaseEvent();
            }
          } catch (_) {}
        });
        window.addEventListener("beforeunload", releaseTabLease);
        window.addEventListener("pagehide", releaseTabLease);
      }
    } catch (_) {}
  }

  initTabLeaseChannel();

  // PlayOK dynamic server config (from op=30/31)
  let playerColsMask = 0; // hr.js this.Wc (Re=1 tableNum, Ed=2 stat2, U=4 rating)
  let rankThresholds = null; // hr.js this.ta (from set_rank)
  let tableGameTimes = null; // hr.js this.oe (from set_tab_gt, e.g. [5, 7, 10, 15])
  let inTournamentMode = false; // hr.js this.Jb

  // Multi-room / multi-server state (from op=32 mc + /join <room>)
  let roomsList = []; // [{ name, count, raw, isTournament, isCurrent }]
  let currentRoomName = "";
  let currentRoomCount = 0;
  let roomEnteredAt = Date.now();
  let lastRoomSwitchAt = 0;
  let sawLobbySnapshotInRoom = false;
  let sawPlayersSnapshotInRoom = false;
  let awaitingPlayersSnapshot = false;
  let lobbyIdleSince = 0;

  const PASS_CYCLE = ["left", "right", "across", "hold"];

  function loadRoomHistory() {
    try {
      const raw = window.sessionStorage && window.sessionStorage.getItem(ROOM_HISTORY_STORAGE_KEY);
      if (!raw) return;
      const obj = JSON.parse(raw);
      if (!obj || typeof obj !== "object") return;
      const now = Date.now();
      for (const [k, v] of Object.entries(obj)) {
        if (!v || typeof v !== "object") continue;
        if (now - (v.lastVisitedAt || 0) > 3600000) continue;
        roomHistory.set(k, {
          lastVisitedAt: Number(v.lastVisitedAt) || 0,
          cooldownUntil: Number(v.cooldownUntil) || 0,
          observedOpenTables: Number(v.observedOpenTables) || 0,
          observedRatedPlayers: Number(v.observedRatedPlayers) || 0,
          observedGuestPlayers: Number(v.observedGuestPlayers) || 0,
          observedAvgElo: Number(v.observedAvgElo) || 1200,
          emptyStrikes: Number(v.emptyStrikes) || 0,
        });
      }
    } catch (_) {
      // ignore storage errors
    }
  }

  function saveRoomHistory() {
    try {
      if (!window.sessionStorage) return;
      const obj = {};
      for (const [k, v] of roomHistory.entries()) {
        obj[k] = v;
      }
      window.sessionStorage.setItem(ROOM_HISTORY_STORAGE_KEY, JSON.stringify(obj));
    } catch (_) {
      // ignore storage errors
    }
  }

  loadRoomHistory();

  function getRoomHist(roomName) {
    if (!roomName) return null;
    let h = roomHistory.get(roomName);
    if (!h) {
      h = {
        lastVisitedAt: 0,
        cooldownUntil: 0,
        observedOpenTables: 0,
        observedRatedPlayers: 0,
        observedGuestPlayers: 0,
        observedAvgElo: 1200,
        emptyStrikes: 0,
      };
      roomHistory.set(roomName, h);
    }
    return h;
  }

  const recentTurnEvents = [];
  function emitBridgeEvent(event, detail = {}) {
    const payload = { ts: Date.now(), event, ...detail };
    recentTurnEvents.push(payload);
    if (recentTurnEvents.length > 64) recentTurnEvents.shift();
    // Preserve the last unfinished turn even when the hand recorder cannot flush.
    try {
      window.sessionStorage.setItem("ironheart.playok.turn-trace.v1", JSON.stringify(recentTurnEvents));
    } catch {}
    try {
      window.postMessage(
        {
          source: "IRONHEART_PAGE",
          type: "EVENT",
          payload,
        },
        "*"
      );
    } catch (_) {
      // ignore in non-browser env
    }
  }

  function readMyRatingFromDom() {
    try {
      const el = document.querySelector(".snum");
      if (el) {
        const v = parseInt((el.textContent || "").replace(/[^\d]/g, ""), 10);
        if (!Number.isNaN(v) && v >= 500 && v <= 3500) {
          myRating = v;
        }
      }
    } catch (_) {
      // ignore in non-DOM test env
    }
    if (myUsername && playerRatings.has(myUsername)) {
      const r = playerRatings.get(myUsername);
      if (r >= 500 && r <= 3500) myRating = r;
    }
    return myRating;
  }

  function parseClockTextToMs(raw) {
    if (typeof raw !== "string") return null;
    const text = raw.trim();
    if (!text) return null;
    const match = text.match(/(?:^|[\s|•·])(?:(\d{1,2}):)?(\d{1,3}):(\d{2})(?:\.(\d))?(?=$|[\s|•·])/);
    if (!match) return null;
    const hasHours = match[1] !== undefined;
    const hours = hasHours ? parseInt(match[1], 10) : 0;
    const minutes = parseInt(match[2], 10);
    const seconds = parseInt(match[3], 10);
    const tenths = match[4] !== undefined ? parseInt(match[4], 10) : 0;
    if (
      Number.isNaN(hours) ||
      Number.isNaN(minutes) ||
      Number.isNaN(seconds) ||
      Number.isNaN(tenths) ||
      seconds < 0 ||
      seconds > 59 ||
      (hasHours && (minutes < 0 || minutes > 59))
    ) {
      return null;
    }
    const ms = ((hours * 3600 + minutes * 60 + seconds) * 1000) + tenths * 100;
    return Number.isFinite(ms) && ms >= 0 ? Math.round(ms) : null;
  }

  function minRatingForTtype(ttype) {
    if (ttype === 0) return 0;
    if (ttype === 1 || ttype === 2) return 99999;
    if (Array.isArray(rankThresholds) && rankThresholds.length >= 2 && ttype >= 3) {
      const b = 1 + Math.floor((ttype - 3) / 2);
      const ta = (idx) => (idx >= 0 && idx < rankThresholds.length ? 1 + rankThresholds[idx] : 99999);
      if ((ttype - 3) % 2 === 0) return ta(b);
      const lo = ta(b);
      const hi = ta(b + 1);
      if (lo < 99999 && hi < 99999) return (lo + hi) >> 1;
      return 99999;
    }
    return TTYPE_MIN_RATING[ttype] || 99999;
  }

  function applyServerConfig(key, val) {
    if (!key) return;
    if (key === "set_cols") {
      const m = parseInt(val, 10);
      if (!Number.isNaN(m) && m >= 0) playerColsMask = m;
    } else if (key === "set_rank") {
      const parts = String(val || "")
        .trim()
        .split(/\s+/)
        .filter((_, idx) => idx % 2 === 0)
        .map((x) => parseInt(x, 10))
        .filter((n) => !Number.isNaN(n));
      if (parts.length >= 2) rankThresholds = parts;
    } else if (key === "set_tab_gt") {
      const times = String(val || "")
        .trim()
        .split(/\s+/)
        .map((x) => parseInt(x, 10))
        .filter((n) => !Number.isNaN(n) && n > 0);
      if (times.length > 0) tableGameTimes = times;
    } else if (key === "set_tournaments") {
      inTournamentMode = parseInt(val, 10) !== 0;
    }
  }

  function pickFastHostGameTime() {
    if (Array.isArray(tableGameTimes) && tableGameTimes.length > 0) {
      if (tableGameTimes.includes(7)) return 7;
      const fast = tableGameTimes.filter((m) => m >= 5).sort((a, b) => a - b);
      if (fast.length > 0) return fast[0];
      return tableGameTimes[0];
    }
    return 7;
  }

  // Mirrors hr.js Zb/Yb: d[0]=flags (bit 2=uc=guest "X"), then cols in bit order Re(1), Ed(2), U(4)=rating
  function parsePlayerStats(arr, startIdx, len) {
    if (len < 1 || startIdx + len > arr.length) return null;
    let idx = startIdx;
    const flags = arr[idx++];
    const isGuest = (flags & 2) !== 0;
    let tableNum = 0;
    let stat2 = 0;
    let rating = 0;
    const mask = playerColsMask;
    if (mask > 0) {
      if ((mask & 1) !== 0 && idx < startIdx + len) tableNum = arr[idx++];
      if ((mask & 2) !== 0 && idx < startIdx + len) stat2 = arr[idx++];
      if ((mask & 4) !== 0 && idx < startIdx + len) rating = arr[idx++];
    } else if (len >= 2) {
      // Fallback before set_cols arrives: U(4) rating is always the last field in PlayOK's column order
      const lastVal = arr[startIdx + len - 1];
      if (lastVal >= 500 && lastVal <= 3500) {
        rating = lastVal;
      } else if (len >= 3 && arr[startIdx + 1] >= 500 && arr[startIdx + 1] <= 3500) {
        rating = arr[startIdx + 1];
      }
    }
    return { flags, isGuest, tableNum, stat2, rating };
  }

  function recordPlayerInfo(uname, info) {
    if (!uname || !info) return;
    roomPlayers.add(uname);
    playerMeta.set(uname, info);
    if (!info.isGuest && info.rating >= 500 && info.rating <= 3500) {
      playerRatings.set(uname, info.rating);
      if (uname === myUsername) myRating = info.rating;
    } else if (info.isGuest) {
      playerRatings.delete(uname);
    }
  }

  function countRoomRatedAtLeast(minRating) {
    let count = 0;
    for (const uname of roomPlayers) {
      if (uname === myUsername) continue;
      const meta = playerMeta.get(uname);
      if (meta && meta.isGuest) continue;
      if (playerRatings.has(uname) && playerRatings.get(uname) >= minRating) {
        count++;
      }
    }
    return count;
  }

  function countIdleRoomRatedAtLeast(minRating) {
    let count = 0;
    for (const uname of roomPlayers) {
      if (uname === myUsername) continue;
      const meta = playerMeta.get(uname);
      if (meta && meta.isGuest) continue;
      if (meta && meta.tableNum > 0) continue;
      if (playerRatings.has(uname) && playerRatings.get(uname) >= minRating) {
        count++;
      }
    }
    return count;
  }

  function avgRoomRatedAtLeast(minRating) {
    let sum = 0;
    let count = 0;
    for (const uname of roomPlayers) {
      if (uname === myUsername) continue;
      const meta = playerMeta.get(uname);
      if (meta && meta.isGuest) continue;
      if (playerRatings.has(uname)) {
        const r = playerRatings.get(uname);
        if (r >= minRating) {
          sum += r;
          count++;
        }
      }
    }
    return count > 0 ? Math.round(sum / count) : null;
  }

  function roomPrefers75PtStandard() {
    let stdTotal = 0;
    let std75 = 0;
    let hiTotal = 0;
    let hi75 = 0;
    for (const lt of lobbyTables.values()) {
      if (!lt || lt.isUnrated || lt.isJackMinus10) continue;
      if (lt.filledCount <= 0) continue;
      stdTotal++;
      if (lt.targetScore === 75) std75++;
      const stats = computeTableLiveStats(lt);
      if (stats.avgRating !== null && stats.avgRating >= 1750) {
        hiTotal++;
        if (lt.targetScore === 75) hi75++;
      }
    }
    if (hiTotal >= 3 && hi75 / hiTotal >= 0.65) return true;
    if (stdTotal >= 4 && std75 / stdTotal >= 0.65) return true;
    return false;
  }

  function getCurrentRoomQuality() {
    let ratedCount = 0;
    let guestCount = 0;
    let ratingSum = 0;
    let strongCount = 0;
    const myR = readMyRatingFromDom();
    for (const uname of roomPlayers) {
      if (uname === myUsername) continue;
      const meta = playerMeta.get(uname);
      if ((meta && meta.isGuest === true) || /^guest/i.test(uname)) {
        guestCount++;
      } else if (playerRatings.has(uname)) {
        const r = playerRatings.get(uname);
        ratedCount++;
        ratingSum += r;
        if (r >= Math.max(1200, myR - 50)) strongCount++;
      }
    }
    if (roomPlayers.size > 0) {
      currentRoomCount = Math.max(currentRoomCount, roomPlayers.size);
      if (currentRoomName) {
        const curEntry = roomsList.find((r) => r.name === currentRoomName);
        if (curEntry && roomPlayers.size > curEntry.count) {
          curEntry.count = roomPlayers.size;
        }
      }
    }
    const avgRatedElo = ratedCount > 0 ? Math.round(ratingSum / ratedCount) : null;
    const openStd = countOpenStandardRatedTables();
    if (currentRoomName) {
      const h = getRoomHist(currentRoomName);
      if (h) {
        const prevOpen = h.observedOpenTables;
        const prevRated = h.observedRatedPlayers;
        const prevGuests = h.observedGuestPlayers;
        const prevAvg = h.observedAvgElo;
        h.lastVisitedAt = Date.now();
        h.observedOpenTables = openStd;
        h.observedRatedPlayers = ratedCount;
        h.observedGuestPlayers = guestCount;
        if (ratedCount > 0 && avgRatedElo !== null) h.observedAvgElo = avgRatedElo;
        if (
          prevOpen !== h.observedOpenTables ||
          prevRated !== h.observedRatedPlayers ||
          prevGuests !== h.observedGuestPlayers ||
          prevAvg !== h.observedAvgElo
        ) {
          saveRoomHistory();
        }
      }
    }
    return { ratedCount, guestCount, avgRatedElo, strongCount, openStd };
  }

  function parseRoomsListFromLines(lines, activeIdx) {
    const parsed = [];
    for (let i = 0; i < lines.length; i++) {
      const raw = String(lines[i] || "").trim();
      if (!raw || raw === "-") continue;
      // Mirrors hr.js: `/join ` + option.text.split(" ")[0]
      const firstToken = raw.split(/\s+/)[0] || "";
      const name = firstToken.replace(/\(.*$/, "").trim();
      if (!name || name === "-") continue;
      const countMatch = raw.match(/\((\d+)\+?\)/);
      const isFullMarker = /\((?:full|max)\)|\bfull\b|\bmax\b/i.test(raw);
      const isCurrent = i === activeIdx;
      const matchesCurrent = isCurrent || (Boolean(currentRoomName) && name === currentRoomName);
      let count = countMatch ? parseInt(countMatch[1], 10) : 0;
      if (count === 0) {
        if (isFullMarker) {
          count = Math.max(180, matchesCurrent ? roomPlayers.size : 0);
        } else if (matchesCurrent) {
          count = roomPlayers.size;
        }
      } else if (matchesCurrent) {
        count = Math.max(count, roomPlayers.size);
      }
      // PlayOK normal Hearts rooms include city names ("amsterdam") AND numbered lobby rooms ("#100...", "#200...").
      // Skip "-", explicit tournament labels, and 4+ digit tournament IDs ("#99999").
      const isTournament =
        name === "-" || /\btourn/i.test(raw) || /^#t\d/i.test(name) || /^#\d{4,}$/.test(name);
      parsed.push({ name, count, raw, isTournament, isCurrent });
      if (isCurrent) {
        if (currentRoomName !== name) {
          currentRoomName = name;
          roomEnteredAt = Date.now();
          lobbyIdleSince = 0;
        }
        currentRoomCount = Math.max(count, roomPlayers.size);
        const h = getRoomHist(name);
        if (h) h.lastVisitedAt = Date.now();
      }
    }
    if (parsed.length > 0) {
      roomsList = parsed;
      saveRoomHistory();
    }
  }

  function syncRoomsFromDomFallback() {
    if (roomsList.length > 0) return;
    try {
      const sel = document.querySelector("select.selcsl");
      if (!sel || !sel.options || sel.options.length === 0) return;
      const lines = Array.from(sel.options).map((o) => o.textContent || "");
      parseRoomsListFromLines(lines, sel.selectedIndex);
    } catch (_) {
      // ignore in non-DOM env
    }
  }

  function computePlayersLiveStats(players, seats = null) {
    let ratedCount = 0;
    let guestCount = 0;
    let unknownCount = 0;
    let ratingSum = 0;
    let maxRating = 0;
    let minRating = 9999;
    const list = Array.isArray(players) ? players : [];
    for (let i = 0; i < 4 && i < list.length; i++) {
      if (seats && seats[i] !== 1 && seats[i] !== 2) continue;
      const pName = list[i];
      if (!pName || pName === myUsername) continue;
      const meta = playerMeta.get(pName);
      if ((meta && meta.isGuest === true) || /^guest/i.test(pName)) {
        guestCount++;
      } else if (playerRatings.has(pName)) {
        const r = playerRatings.get(pName);
        ratedCount++;
        ratingSum += r;
        if (r > maxRating) maxRating = r;
        if (r < minRating) minRating = r;
      } else {
        unknownCount++;
      }
    }
    return {
      ratedCount,
      guestCount,
      unknownCount,
      avgRating: ratedCount > 0 ? Math.round(ratingSum / ratedCount) : null,
      maxRating: ratedCount > 0 ? maxRating : null,
      minRating: ratedCount > 0 ? minRating : null,
    };
  }

  function computeTableLiveStats(lt) {
    if (!lt) {
      return {
        ratedCount: 0,
        guestCount: 0,
        unknownCount: 0,
        avgRating: null,
        maxRating: null,
        minRating: null,
      };
    }
    return computePlayersLiveStats(lt.players, lt.seats);
  }

  function parseLobbyTableEntry(zArr, sArr) {
    if (!Array.isArray(zArr) || zArr.length < 3 || !Array.isArray(sArr) || sArr.length < 1) {
      return null;
    }
    const tableId = zArr[1];
    const rawFlags = zArr[2];
    const ttype = ((rawFlags % 16) + 16) % 16;
    const desc = String(sArr[0] || "");
    const seats = [];
    const players = [];
    for (let i = 3; i < zArr.length && seats.length < 4; i++) {
      seats.push(zArr[i]);
      const rawName = sArr[1 + (i - 3)] || "";
      const slash = rawName.indexOf("/");
      players.push(slash >= 0 ? rawName.substring(0, slash) : rawName);
    }
    while (seats.length < 4) {
      seats.push(3);
      players.push("");
    }
    const openSeats = [];
    let filledCount = 0;
    for (let i = 0; i < 4; i++) {
      if (seats[i] === 0) {
        openSeats.push(i);
      } else if (seats[i] === 1 || seats[i] === 2) {
        filledCount++;
      }
    }
    // In PlayOK hr.js, unrated tables always include "(x)" in desc (and gtype=0 in op=89)
    const isUnrated = desc.includes("(x)");
    const isJackMinus10 = /(?:^|,\s*)J(?:\b|$)/.test(desc);
    let targetScore = 100;
    const tm = desc.match(/(?:^|,\s*)(75|100|150)(?:\b|$)/);
    if (tm) targetScore = parseInt(tm[1], 10);
    let timeMin = 10;
    const mm = desc.match(/(\d+)\s*m\b/i);
    if (mm) timeMin = parseInt(mm[1], 10);

    const entry = {
      tableId,
      rawFlags,
      ttype,
      desc,
      seats,
      players,
      openSeats,
      filledCount,
      isUnrated,
      isJackMinus10,
      targetScore,
      targetKnown: Boolean(tm),
      timeMin,
      avgRating: null,
    };
    const stats = computeTableLiveStats(entry);
    entry.avgRating = stats.avgRating;
    return entry;
  }

  function upsertLobbyTable(zArr, sArr) {
    const entry = parseLobbyTableEntry(zArr, sArr);
    if (!entry) return null;
    lobbyTables.set(entry.tableId, entry);
    // Also mirror unrated/J/target/players/time metadata onto TableState if open
    const t = tables.get(entry.tableId);
    if (t) {
      const inGame = (t.ja & 1) !== 0;
      t.isUnrated = inGame ? (entry.isUnrated || t.isUnrated) : entry.isUnrated;
      t.jackMinus10 = inGame ? (entry.isJackMinus10 || t.jackMinus10) : entry.isJackMinus10;
      if (entry.targetKnown) {
        t.targetKnown = true;
        t.targetScore = entry.targetScore;
      }
      t.lobbyFilled = entry.filledCount;
      t.lobbyOpenSeats = entry.openSeats.slice();
      t.players = entry.players.slice();
      t.timeMin = entry.timeMin;
      t.tableDesc = entry.desc;
    }
    return entry;
  }

  // Only public tricks and this seat's rack are saved. A fresh server prompt,
  // board, and reconstructed post-pass rack must agree before reuse.
  const HAND_KEY = "ironheart.playok.active-hand.v1";
  let cachedHand = null;
  try { cachedHand = JSON.parse(window.sessionStorage.getItem(HAND_KEY)); } catch {}

  function storeHand(value) {
    cachedHand = value;
    try {
      if (value) window.sessionStorage.setItem(HAND_KEY, JSON.stringify(value));
      else window.sessionStorage.removeItem(HAND_KEY);
    } catch {} // Socket reconnect still works with the in-memory copy.
  }

  function forgetHand(t) {
    if (cachedHand?.tableId === t.tableId) storeHand(null);
    t.recovery = null;
  }

  function sameRack(a, b) {
    return a.length === b.length && new Set(a).size === a.length && a.every(c => b.includes(c));
  }

  function publicPrefix(t) {
    if (t.historyLost) return null;
    const seen = new Map();
    let leader = null;
    const own = [];
    let broken = false;
    function add(seat, card) {
      if (!/^[2-9TJQKA][CDHS]$/.test(card) || seen.has(card) || (!seen.size && card !== "2C")) return false;
      seen.set(card, seat);
      if (seat === 0) own.push(card);
      if (card[1] === "H" || card === "QS") broken = true;
      return true;
    }
    for (const tr of t.completedTricks) {
      if (!Number.isInteger(tr.leader) || tr.leader < 0 || tr.leader > 3 ||
          (leader !== null && tr.leader !== leader) || tr.cards.length !== 4 ||
          !tr.cards.every((c, i) => add((tr.leader + i) & 3, c))) return null;
      leader = resolveTrickWinner(tr.leader, tr.cards);
    }
    if (leader !== null && leader !== t.expectedLeader) return null;
    for (let i = 0; i < t.currentTrickMap.size; i++) {
      const seat = (t.expectedLeader + i) & 3;
      if (t.expectedLeader === null || !add(seat, t.currentTrickMap.get(seat))) return null;
    }
    if (t.currentTrickMap.size > 3 || t.myHandCodes.some(c => seen.has(c))) return null;
    const rack = own.concat(t.myHandCodes);
    if (rack.length !== 13 || new Set(rack).size !== 13) return null;
    return { seen, rack, broken };
  }

  function prefixLegal(t, broken) {
    const hand = t.myHandCodes;
    if (t.currentTrickMap.size) {
      const suit = t.currentTrickMap.get(t.expectedLeader)[1];
      const follow = hand.filter(c => c[1] === suit);
      if (follow.length) return follow;
      if (!t.completedTricks.length) {
        const safe = hand.filter(c => c !== "QS" && c[1] !== "H");
        if (safe.length) return safe;
      }
    } else {
      if (!t.completedTricks.length) return hand.includes("2C") ? ["2C"] : [];
      if (!broken) {
        const nonHearts = hand.filter(c => c[1] !== "H");
        if (nonHearts.length && hand.some(c => c[1] !== "H" && c !== "QS")) return nonHearts;
      }
    }
    return hand;
  }

  function checkpointHand(t) {
    if (t.recovery || t.mySeat < 0 || !(t.ja & 1) || t.gameOutcome !== 8 ||
        !t.targetKnown || t.scoreMask !== 15 || !t.myHandCodes.length || t.fb === 1) return;
    const prompt = t.fb === 0 ? parseWRules(t.W, t.mySeat).reqCount : 0;
    const passing = !t.seenPlayedCodes.size && prompt === 3 && t.prePassHand?.length === 13 &&
      !t.passedOut.length && [10,13].includes(t.myHandCodes.length) &&
      t.myHandCodes.every(c => t.prePassHand.includes(c));
    if (!passing && !t.seenPlayedCodes.size && prompt !== 1) return;
    const prefix = passing ? null : publicPrefix(t);
    if (!passing && !prefix) return;
    t.startScores ??= t.scores.slice();
    if (!t.startScores.every((s, i) => s === t.scores[i])) {
      forgetHand(t);
      return;
    }
    storeHand({
      savedAt: Date.now(), tableId: t.tableId, tableEpoch: t.epoch, handSerial: t.handSerial, mySeat: t.mySeat,
      username: myUsername, room: currentRoomName, targetScore: t.targetScore, startScores: t.startScores,
      prePassRack: passing ? t.prePassHand : null,
      keptRack: passing && t.myHandCodes.length === 10 ? t.myHandCodes.slice() : null,
      postPassRack: prefix?.rack, passDir: t.passDir, passedOut: t.passedOut.slice(), received: t.received.slice(),
      completedTricks: t.completedTricks.slice(), currentTrick: [...t.currentTrickMap], leader: t.expectedLeader,
    });
  }

  function recoverHand(t) {
    const saved = t.recovery;
    if (saved && Date.now() - saved.savedAt > 20 * 60_000) { forgetHand(t); return; }
    if (!saved || !(t.ja & 1) || !t.myHandCodes.length || !t.targetKnown || t.scoreMask !== 15 ||
        t.activeSeat !== t.mySeat || t.fb !== 0 || t.gameOutcome !== 8) return;
    const {reqCount, legalCodes} = computeLegalCodesFromW(t.myHandRaw, t.W, t.mySeat);
    if (!reqCount) return;
    if ((saved.room && !currentRoomName) || (saved.username && !myUsername)) return;
    forgetHand(t);
    if (reqCount !== 1 || !legalCodes.length || saved.mySeat !== t.mySeat ||
        saved.targetScore !== t.targetScore || saved.username !== myUsername || saved.room !== currentRoomName ||
        !Array.isArray(saved.startScores) || saved.startScores.length !== 4 ||
        !saved.startScores.every((s, i) => s === t.scores[i]) || !PASS_CYCLE.includes(saved.passDir)) return;
    // Work on a detached prefix. Discard a partial trick if even one intervening
    // card is missing or the server assigns a previously seen card to a new seat.
    try {
      const copy = {...t, historyLost: false, expectedLeader: saved.leader,
        completedTricks: saved.completedTricks.slice(), currentTrickMap: new Map(saved.currentTrick)};
      const owners = new Map();
      for (const tr of copy.completedTricks) tr.cards.forEach((c,i) => owners.set(c, (tr.leader+i)&3));
      for (const [s,c] of copy.currentTrickMap) owners.set(c,s);
      copy.seenPlayedCodes = new Set(owners.keys());
      const lastTrick = copy.completedTricks.at(-1)?.cards || [];
      const anchors = new Set([...lastTrick, ...copy.currentTrickMap.values()]);
      const witnessed = new Set();
      for (const frame of t.recoveryFrames) {
        for (const {seat, code} of decodeObCards(t, frame)) {
          if (owners.has(code) && owners.get(code) !== seat) return;
          if (anchors.has(code)) witnessed.add(code);
          owners.set(code, seat);
        }
        ingestTableTrickCards(copy, frame);
      }
      if (t.myHandCodes.length < 5 && witnessed.size < 2) return;
      const prefix = publicPrefix(copy);
      if (!prefix ||
          ((copy.expectedLeader + copy.currentTrickMap.size) & 3) !== 0 ||
          !sameRack(prefixLegal(copy, prefix.broken), legalCodes)) return;
      let {passedOut, received} = saved;
      if (saved.prePassRack) {
        passedOut = saved.prePassRack.filter(c => !prefix.rack.includes(c));
        received = prefix.rack.filter(c => !saved.prePassRack.includes(c));
        if (passedOut.length !== 3 || received.length !== 3 ||
            (saved.keptRack && !saved.keptRack.every(c => prefix.rack.includes(c)))) return;
      } else if (!sameRack(prefix.rack, saved.postPassRack)) return;
      if (![0,3].includes(passedOut.length) || received.length !== passedOut.length ||
          passedOut.some(c => prefix.rack.includes(c)) || !received.every(c => prefix.rack.includes(c))) return;

      Object.assign(t, {epoch: saved.tableEpoch, handSerial: saved.handSerial,
        completedTricks: copy.completedTricks, currentTrickMap: copy.currentTrickMap,
        expectedLeader: copy.expectedLeader, seenPlayedCodes: copy.seenPlayedCodes, historyLost: false,
        passDir: saved.passDir, passedOut, received, startScores: saved.startScores,
        lastPassDir: saved.passDir, lastPassHandSerial: saved.handSerial});
    } catch {} // A damaged or obsolete entry cannot replace current observations.
  }

  function getOrCreateTable(tableId) {
    let t = tables.get(tableId);
    if (!t) {
      const lt = lobbyTables.get(tableId);
      const now = Date.now();
      t = {
        tableId,
        Ka: 0,
        ja: 0,
        mySeat: -1,
        activeSeat: -1,
        gameOutcome: 8,
        targetScore: lt ? lt.targetScore : 75,
        jackMinus10: lt ? lt.isJackMinus10 : false,
        isUnrated: lt ? lt.isUnrated : false,
        lobbyFilled: lt ? lt.filledCount : 0,
        lobbyOpenSeats: lt ? lt.openSeats.slice() : [],
        players: lt ? lt.players.slice() : ["", "", "", ""],
        timeMin: lt ? lt.timeMin : null,
        tableDesc: lt ? lt.desc : "",
        scores: [0, 0, 0, 0],
        clocksMs: [null, null, null, null],
        clockMask: 0,
        clockRunningSeat: -1,
        clockUpdatedAt: 0,
        domClockMs: null,
        domClockAt: 0,
        domClockText: "",
        handSerial: 0,
        scoreMask: 0,
        targetKnown: Boolean(lt?.targetKnown),
        recovery: cachedHand?.tableId === tableId ? cachedHand : null,
        recoveryFrames: [],
        historyLost: false,
        passDir: "hold",
        lastPassDir: null,
        lastPassHandSerial: 0,
        unknownPassLoggedSerial: -1,
        prePassHand: null,
        passedOut: [],
        received: [],
        myHandRaw: [],
        myHandCodes: [],
        prevHandLen: 0,
        completedTricks: [],
        currentTrickMap: new Map(), // relSeat -> cardCode
        expectedLeader: null, // relSeat (0..3)
        seenPlayedCodes: new Set(),
        fb: -1, // 0=play/pass, 1=moon -26/+26, 2=confirm OK, -1=none
        pc: 0,
        W: [],
        turnStartMs: now,
        promptEpoch: 0,
        submittedAction: null,
        sentActionKeys: new Set(),
        busyUntil: 0,
        epoch: now,
        joinedAt: now,
        lastActivityAt: now,
        wasInGame: false,
        matchEndedAt: 0,
        startClickedAt: 0,
        leaveAttemptedAt: 0,
        lastHand13At: 0,
        optionsConfigured: false,
        hostTtype: 0,
        hostGateRelaxed: false,
        hostGateRelaxedAt: 0,
        hostSwitchedTo75: false,
      };
      tables.set(tableId, t);
    }
    return t;
  }

  function resetTableClocks(t) {
    if (!t) return;
    t.clocksMs = [null, null, null, null];
    t.clockMask = 0;
    t.clockRunningSeat = -1;
    t.clockUpdatedAt = 0;
    t.domClockMs = null;
    t.domClockAt = 0;
    t.domClockText = "";
  }

  function resetHandState(t) {
    t.handSerial += 1;
    t.startScores = null;
    t.historyLost = false;
    t.fb = -1;
    t.W = [];
    t.pc = 0;
    t.busyUntil = 0;
    t.promptEpoch = 0;
    t.submittedAction = null;
    t.sentActionKeys.clear();
    t.passDir = "hold";
    t.prePassHand = null;
    t.passedOut = [];
    t.received = [];
    t.completedTricks = [];
    t.currentTrickMap = new Map();
    t.expectedLeader = null;
    t.seenPlayedCodes = new Set();
  }

  function toRelSeat(t, absSeat) {
    if (t.mySeat < 0 || absSeat < 0) return absSeat;
    return (absSeat - t.mySeat + 4) % 4;
  }

  function inferPassDirFromPc(t) {
    if (t.mySeat < 0 || t.pc < 2 || t.pc > 5) return null;
    const targetAbs = t.pc - 2;
    const delta = (targetAbs - t.mySeat + 4) % 4;
    // delta 0 (self) is not a real pass direction.
    if (delta === 1) return "left";
    if (delta === 2) return "across";
    if (delta === 3) return "right";
    return null;
  }

  function resolvePassDirForPassPhase(t, emitUnknownEvent = true) {
    const fromPc = inferPassDirFromPc(t);
    if (fromPc) {
      t.passDir = fromPc;
      t.lastPassDir = fromPc;
      t.lastPassHandSerial = t.handSerial;
      return fromPc;
    }
    if (t.passDir === "left" || t.passDir === "right" || t.passDir === "across") {
      return t.passDir;
    }
    // If we observed an explicit pass direction earlier in this same match,
    // advance along PlayOK's standard Left -> Right -> Across -> Hold cycle.
    if (t.lastPassDir && t.handSerial > t.lastPassHandSerial) {
      const baseIdx = PASS_CYCLE.indexOf(t.lastPassDir);
      if (baseIdx >= 0) {
        const candidate = PASS_CYCLE[(baseIdx + (t.handSerial - t.lastPassHandSerial)) % 4];
        if (candidate !== "hold") {
          t.passDir = candidate;
          t.lastPassDir = candidate;
          t.lastPassHandSerial = t.handSerial;
          emitBridgeEvent("pass_dir_inferred_cycle", {
            tableId: t.tableId,
            handSerial: t.handSerial,
            inferred: candidate,
            pc: t.pc,
          });
          return candidate;
        }
      }
    }
    // Still unknown: keep "hold" so play mode never locks wrong pass clues,
    // and let the Rust API handle pass mode with a direction-agnostic pass.
    t.passDir = "hold";
    if (emitUnknownEvent && t.unknownPassLoggedSerial !== t.handSerial) {
      t.unknownPassLoggedSerial = t.handSerial;
      emitBridgeEvent("pass_dir_unknown", {
        tableId: t.tableId,
        handSerial: t.handSerial,
        mySeat: t.mySeat,
        pc: t.pc,
        lastPassDir: t.lastPassDir,
      });
    }
    return "hold";
  }

  function decodeObCards(t, obArr) {
    if (!Array.isArray(obArr) || obArr.length === 0 || t.mySeat < 0) return [];
    const decoded = [];
    for (const val of obArr) {
      const absSeat = Math.floor(val / 128);
      const raw = val % 128;
      const code = decodePlayOkCard(raw);
      if (code && absSeat >= 0 && absSeat < 4) {
        decoded.push({ seat: toRelSeat(t, absSeat), code });
      }
    }
    return decoded;
  }

  function ingestTableTrickCards(t, obArr) {
    const decoded = decodeObCards(t, obArr);
    if (decoded.length === 0) return;

    const newlyPlayed = decoded.filter((x) => !t.seenPlayedCodes.has(x.code));
    if (newlyPlayed.length === 0) return;

    if (t.expectedLeader === null) {
      const twoC = newlyPlayed.find((x) => x.code === "2C") || decoded.find((x) => x.code === "2C");
      if (twoC) {
        t.expectedLeader = twoC.seat;
      } else if (decoded.length === 1) {
        t.expectedLeader = decoded[0].seat;
      } else {
        // Mid-trick reconnect with >1 table cards and unknown leader: record cards as seen
        // rather than guessing leader from array order (which can fabricate false voids).
        t.historyLost = true;
        for (const x of newlyPlayed) {
          t.seenPlayedCodes.add(x.code);
        }
        return;
      }
    }

    let pending = newlyPlayed.slice();
    let safety = 0;
    while (pending.length > 0 && safety < 12) {
      safety++;
      const leader = t.expectedLeader !== null ? t.expectedLeader : pending[0].seat;
      if (t.expectedLeader === null) t.expectedLeader = leader;

      const expectedSeat = (leader + t.currentTrickMap.size) & 3;
      const idx = pending.findIndex((x) => x.seat === expectedSeat);
      const item = idx >= 0 ? pending.splice(idx, 1)[0] : pending.shift();

      if (t.seenPlayedCodes.has(item.code)) continue;
      if (t.currentTrickMap.has(item.seat)) {
        // Two different cards from one player before four seats were seen.
        // The missing trick cannot be reconstructed from this feed.
        t.historyLost = true;
        t.currentTrickMap.clear();
        t.expectedLeader = null;
        return;
      }
      t.seenPlayedCodes.add(item.code);
      t.currentTrickMap.set(item.seat, item.code);

      if (t.currentTrickMap.size === 4) {
        const trickCards = [];
        let complete = true;
        for (let i = 0; i < 4; i++) {
          const s = (leader + i) & 3;
          const c = t.currentTrickMap.get(s);
          if (!c) {
            complete = false;
            break;
          }
          trickCards.push(c);
        }
        if (complete) {
          t.completedTricks.push({ leader, cards: trickCards });
          t.expectedLeader = resolveTrickWinner(leader, trickCards);
        }
        t.currentTrickMap.clear();
      }
    }
  }

  function clearRoomTables() {
    tables.clear();
    lobbyTables.clear();
    roomPlayers.clear();
    blockedTables.clear();
    recentLeaveAttempts.clear();
    currentOpenTableId = null;
    activeTableId = null;
    createdByUsTableId = null;
    pendingCreateTableAt = 0;
    sawLobbySnapshotInRoom = false;
    sawPlayersSnapshotInRoom = false;
    awaitingPlayersSnapshot = true;
    roomEnteredAt = Date.now();
    lobbyIdleSince = 0;
  }

  function findPlayOkTableCloseButton(allowGenericFallback = true) {
    try {
      const navBtns = Array.from(document.querySelectorAll(".ttlnav button"));
      const navClose = navBtns.find(
        (b) => b.textContent && b.textContent.trim() === "X" && b.offsetParent !== null
      );
      if (navClose) return navClose;
      if (!allowGenericFallback) return null;
      return (
        Array.from(document.querySelectorAll("button")).find(
          (b) => b.textContent && b.textContent.trim() === "X" && b.offsetParent !== null
        ) || null
      );
    } catch (_) {
      return null;
    }
  }

  function finalizeLocalTableClose(tid, closeStaleUi = false) {
    if (tid == null) return;
    recentLeaveAttempts.delete(tid);
    if (createdByUsTableId === tid) createdByUsTableId = null;
    if (currentOpenTableId === tid) currentOpenTableId = null;
    if (activeTableId === tid) activeTableId = null;
    if (cachedHand?.tableId === tid) storeHand(null);
    tables.delete(tid);
    if (closeStaleUi) {
      try {
        if ((window.location && window.location.hash) === `#${tid}`) {
          const btn = findPlayOkTableCloseButton(false);
          if (btn) btn.click();
        }
      } catch (_) {}
    }
    syncTabLease();
    publishState(false);
  }

  function handlePacket(pkt) {
    if (!pkt || !Array.isArray(pkt.i) || pkt.i.length < 1) return;
    const b = pkt.i;
    const s = Array.isArray(pkt.s) ? pkt.s : [];
    const op = b[0];

    // 18 (La): our login username
    if (op === 18 && s.length >= 1) {
      myUsername = String(s[0] || "");
      return;
    }

    // 31 (Ha): server global configuration (set_cols, set_rank, set_tournaments, ...)
    if (op === 31 && s.length >= 2) {
      for (let i = 0; i + 1 < s.length; i += 2) {
        applyServerConfig(s[i], s[i + 1]);
      }
      if (!sawPlayersSnapshotInRoom) awaitingPlayersSnapshot = true;
      return;
    }

    // 30 (kc): entered/switched room — reset lobby tables & room players, apply room config
    if (op === 30) {
      clearRoomTables();
      for (let i = 0; i + 1 < s.length; i += 2) {
        applyServerConfig(s[i], s[i + 1]);
      }
      publishState(false);
      return;
    }

    // 32 (mc): rooms list [32, currentRoomIdx], s = ["amsterdam (42)\nberlin (18)\n..."]
    if (op === 32 && b.length >= 2 && s.length >= 1) {
      const lines = String(s[0] || "").split("\n");
      if (inTournamentMode) lines.unshift("-");
      parseRoomsListFromLines(lines, b[1]);
      publishState(false);
      return;
    }

    // 33 (qc): our live rating (urank) [33, rating]
    if (op === 33 && b.length >= 2) {
      if (b[1] >= 500 && b[1] <= 3500) {
        myRating = b[1];
        if (myUsername) playerRatings.set(myUsername, myRating);
      }
      publishState(false);
      return;
    }

    // 24 (Wb): player left current room
    if (op === 24 && s.length >= 1) {
      const uname = String(s[0] || "");
      if (uname) roomPlayers.delete(uname);
      return;
    }

    // 25 (Xb): single player update [25, flags, ...cols], s = [username]
    if (op === 25 && b.length >= 2 && s.length >= 1) {
      const uname = String(s[0] || "");
      const info = parsePlayerStats(b, 1, b.length - 1);
      recordPlayerInfo(uname, info);
      return;
    }

    // 27 (ac): bulk player list [27, intStride, strExtra, ...ints], s = [name, ...]
    if (op === 27 && b.length >= 3) {
      roomPlayers.clear();
      sawPlayersSnapshotInRoom = true;
      awaitingPlayersSnapshot = false;
      const d = b[1];
      const e = b[2];
      let g = 3;
      let h = 0;
      while (d > 0 && g + d <= b.length && h + 1 + e <= s.length) {
        const uname = String(s[h] || "");
        const info = parsePlayerStats(b, g, d);
        recordPlayerInfo(uname, info);
        g += d;
        h += 1 + e;
      }
      getCurrentRoomQuality();
      return;
    }

    // 71 (Mb): initial bulk lobby table list
    if (op === 71 && b.length >= 3) {
      lobbyTables.clear();
      sawLobbySnapshotInRoom = true;
      const d = b[1];
      let e = 3;
      let g = 0;
      let h = d;
      let k = b[2];
      while (e < b.length) {
        if (d === -1) {
          h = b[e];
          e++;
          k = 1 + (h - 2);
        }
        if (h <= 0 || e + h > b.length || g + k > s.length) break;
        const zSlice = b.slice(e - 1, e - 1 + h + 1);
        const sSlice = s.slice(g, g + k);
        upsertLobbyTable(zSlice, sSlice);
        g += k;
        e += h;
      }
      getCurrentRoomQuality();
      publishState(false);
      return;
    }

    // 70 (Nb): single lobby table add/update (do NOT mark sawLobbySnapshotInRoom before op=71/op=27!)
    if (op === 70 && b.length >= 3 && s.length >= 1) {
      const entry = upsertLobbyTable(b, s);
      if (entry && myUsername) {
        const t = tables.get(entry.tableId);
        if (
          t &&
          t.leaveAttemptedAt > 0 &&
          (t.ja & 1) === 0 &&
          !entry.players.includes(myUsername)
        ) {
          finalizeLocalTableClose(entry.tableId, true);
          return;
        }
      }
      publishState(false);
      return;
    }

    // 72 (Rb): lobby table removed
    if (op === 72 && b.length >= 2) {
      const tid = b[1];
      lobbyTables.delete(tid);
      const t = tables.get(tid);
      if (t && t.leaveAttemptedAt > 0 && (t.ja & 1) === 0) {
        finalizeLocalTableClose(tid, true);
        return;
      }
      publishState(false);
      return;
    }

    // 73 (Kb): table opened by server for us
    if (op === 73 && b.length >= 2) {
      const tid = b[1];
      const now = Date.now();
      // BUG 1 FIX: Clear any stale leave-attempt timestamp for reused PlayOK table IDs!
      recentLeaveAttempts.delete(tid);
      // BUG 2 FIX: Bind createdByUsTableId immediately without 600ms race condition!
      if (pendingCreateTableAt > 0 && now - pendingCreateTableAt < 10000) {
        createdByUsTableId = tid;
        pendingCreateTableAt = 0;
      }
      currentOpenTableId = tid;
      activeTableId = tid;
      lobbyIdleSince = 0;
      if (b.length >= 3 && s.length >= 1) {
        upsertLobbyTable(b, s);
      }
      getOrCreateTable(tid);
      syncTabLease();
      publishState(false);
      return;
    }

    // 74 (Lb): table closed by server
    if (op === 74 && b.length >= 2) {
      finalizeLocalTableClose(b[1]);
      return;
    }

    if (op === 88) {
      // [88, tableId, Ka, ja, mySeat]
      if (b.length < 5) return;
      const tableId = b[1];
      const t = getOrCreateTable(tableId);
      t.lastActivityAt = Date.now();
      const prevSeat = t.mySeat;
      const prevInGame = (t.ja & 1) !== 0;
      t.Ka = b[2];
      t.ja = b[3];
      t.mySeat = b[4];
      const nowInGame = (t.ja & 1) !== 0;

      if (nowInGame) {
        // BUG 1 FIX: Never let a stale leave attempt reload us during or right after a real game!
        recentLeaveAttempts.delete(tableId);
        if (!prevInGame) {
          if (t.wasInGame) {
            const alreadyDealtFresh =
              t.matchEndedAt > 0 &&
              t.lastHand13At >= t.matchEndedAt &&
              t.myHandCodes.length === 13 &&
              t.completedTricks.length === 0 &&
              t.seenPlayedCodes.size === 0;
            if (alreadyDealtFresh) {
              t.gameOutcome = 8;
              t.joinedAt = Date.now();
              t.epoch = t.joinedAt;
            } else {
              forgetHand(t);
              t.scoreMask = 0;
              resetHandState(t);
              resetTableClocks(t);
              t.prevHandLen = 0;
              t.myHandRaw = [];
              t.myHandCodes = [];
              t.scores = [0, 0, 0, 0];
              t.gameOutcome = 8;
              t.activeSeat = -1;
              t.joinedAt = Date.now();
              t.epoch = t.joinedAt;
            }
          }
          if (!(t.matchEndedAt > 0 && t.lastHand13At >= t.matchEndedAt && t.myHandCodes.length === 13 && t.completedTricks.length === 0)) {
            t.lastPassDir = null;
            t.lastPassHandSerial = 0;
            t.unknownPassLoggedSerial = -1;
          }
          // Reset empty-room strikes for this room since a real game started here!
          if (currentRoomName) {
            const h = getRoomHist(currentRoomName);
            if (h) {
              h.emptyStrikes = 0;
              h.cooldownUntil = 0;
              saveRoomHistory();
            }
          }
          t.matchEndedAt = 0;
          t.startClickedAt = 0;
          t.leaveAttemptedAt = 0;
        } else {
          if (t.gameOutcome === 8) t.matchEndedAt = 0;
          if ((t.ja & 8) === 0 && (t.Ka & 8) === 0) t.startClickedAt = 0;
        }
        t.wasInGame = true;
      } else if (prevInGame && !nowInGame) {
        forgetHand(t);
        // Match just ended! Clear previous match's pass cycle and Hand-13 marker.
        t.clockRunningSeat = -1;
        t.matchEndedAt = Date.now();
        t.joinedAt = t.matchEndedAt;
        t.startClickedAt = 0;
        t.lastHand13At = 0;
        t.lastPassDir = null;
        t.lastPassHandSerial = 0;
        t.unknownPassLoggedSerial = -1;
      } else if (!nowInGame && (t.ja & 8) === 0 && (t.Ka & 8) === 0) {
        t.startClickedAt = 0;
      }

      if (t.mySeat >= 0) {
        activeTableId = tableId;
        currentOpenTableId = tableId;
      } else if (t.leaveAttemptedAt > 0 && !nowInGame) {
        forgetHand(t);
        finalizeLocalTableClose(tableId, true);
        return;
      } else if (activeTableId === tableId && prevSeat >= 0) {
        forgetHand(t);
        resetHandState(t);
        resetTableClocks(t);
        t.myHandRaw = [];
        t.myHandCodes = [];
        t.lastHand13At = 0;
      }
      if (prevSeat !== t.mySeat && t.mySeat >= 0) {
        if (prevSeat >= 0) forgetHand(t);
        resetHandState(t);
        resetTableClocks(t);
        t.prevHandLen = 0;
        t.myHandRaw = [];
        t.myHandCodes = [];
        t.activeSeat = -1;
        t.lastHand13At = 0;
        t.lastPassDir = null;
        t.lastPassHandSerial = 0;
        t.unknownPassLoggedSerial = -1;
        t.joinedAt = Date.now();
      }

      // If we are host of a newly auto-created table and not in game, enforce standard rated 75pt!
      const isHost = (t.Ka & 1) !== 0;
      if (
        autoJoinConfig.enabled &&
        isHost &&
        !nowInGame &&
        createdByUsTableId === tableId &&
        !t.optionsConfigured
      ) {
        t.optionsConfigured = true;
        configureHostTableForMaxElo(t);
      }

      syncTabLease();
      publishState(false);
      return;
    }

    if (op === 89) {
      // Table options: [89, tableId, ...vals], s = [...keys]
      const tableId = b[1];
      const t = getOrCreateTable(tableId);
      t.lastActivityAt = Date.now();
      for (let d = 0; d < b.length - 2 && d < s.length; d++) {
        const key = s[d];
        const val = parseInt(b[d + 2], 10);
        if (key === "nop" && val > 0) {
          t.targetScore = val;
          t.targetKnown = true;
        } else if (key === "jr") {
          t.jackMinus10 = val !== 0;
        } else if (key === "gtype") {
          t.isUnrated = val === 0;
        } else if (key === "ttype") {
          t.hostTtype = val;
        } else if (key === "tg" && val > 0) {
          t.timeMin = val;
        }
      }
      // If we are host and autoJoin is ON, make sure jr=0 and rated (gtype=1)
      const isHost = (t.Ka & 1) !== 0;
      const inGame = (t.ja & 1) !== 0;
      if (autoJoinConfig.enabled && isHost && !inGame) {
        if (t.jackMinus10 && !autoJoinConfig.allowJack) {
          sendWsOption(tableId, "jr", 0);
        }
        if (t.isUnrated) {
          sendWsOption(tableId, "gtype", 1);
        }
      }
      publishState(false);
      return;
    }

    if (op === 90) {
      if (b.length < 4 || b.length < b[2] + 4) return;
      const tableId = b[1];
      const t = getOrCreateTable(tableId);
      t.lastActivityAt = Date.now();
      if (t.mySeat >= 0) activeTableId = tableId;

      // Collect all TLV fields first so Trick 13 cards (`tag === 11`) belonging to
      // the previous hand are processed BEFORE `resetHandState(t)` runs for a new
      // 13-card deal (`tag === 13`), preventing Trick 13 from leaking into Trick 1.
      const end = 3 + b[2];
      let idx = 5;
      let obCards = null;
      let myHandUpdate = null;
      const tag14Events = [];
      const timingFields = [];

      while (idx < end) {
        const tag = b[idx];
        if (tag === 1 || tag === 2) {
          const step = tag === 2 ? 4 : 3;
          if (idx + step > end) break;
          timingFields.push(b.slice(idx, idx + step));
          idx += step;
        } else if (tag === 3 || tag === 5) {
          if (idx + 2 > end) break;
          timingFields.push(b.slice(idx, idx + 2));
          idx += 2;
        } else if (tag === 10) {
          if (idx + 3 > end) break;
          timingFields.push(b.slice(idx, idx + 3));
          idx += 3;
        } else if (tag === 11) {
          if (idx + 2 > end) break;
          const cnt = b[idx + 1];
          if (cnt < 0 || idx + 2 + cnt > end) return;
          obCards = b.slice(idx + 2, idx + 2 + cnt);
          idx += 2 + cnt;
        } else if (tag === 12 || tag === 15) {
          if (idx + 2 > end) break;
          const cnt = b[idx + 1];
          if (cnt < 0 || idx + 2 + cnt > end) return;
          idx += 2 + cnt;
        } else if (tag === 13) {
          if (idx + 4 > end) break;
          const seat = b[idx + 1];
          const visCnt = b[idx + 3];
          if (visCnt < 0 || idx + 4 + visCnt > end) return;
          if (seat === t.mySeat && t.mySeat >= 0) {
            const rawCards = b.slice(idx + 4, idx + 4 + visCnt);
            const codes = [];
            for (const raw of rawCards) {
              const c = decodePlayOkCard(raw);
              if (c) codes.push(c);
            }
            myHandUpdate = { rawCards, codes };
          }
          idx += 4 + visCnt;
        } else if (tag === 14) {
          if (idx + 2 > end) break;
          const subType = b[idx + 1];
          if (subType === 0) {
            if (idx + 5 > end) break;
            const totalLen = b[idx + 4];
            if (totalLen < 2 || idx + 4 + totalLen > end) return;
            const pc = b[idx + 2];
            const wStart = idx + 6;
            let e = wStart;
            const numSeats = b[idx + 5];
            for (let g = 0; g < numSeats; g++) {
              if (e + 1 >= end) break;
              const hCount = b[e + 1];
              e += 2;
              for (let k = 0; k < hCount; k++) {
                if (e + 1 >= end) break;
                e += 2 + b[e + 1];
              }
            }
            tag14Events.push({ subType: 0, pc, W: b.slice(wStart, e) });
            idx += 4 + totalLen;
          } else if (subType === 1) {
            if (idx + 4 > end) break;
            tag14Events.push({ subType: 1, pc: 0, W: [] });
            idx += 4;
          } else if (subType === 2) {
            if (idx + 4 > end) break;
            tag14Events.push({ subType: 2, pc: b[idx + 2], W: [] });
            idx += 4;
          } else if (subType === 1978) {
            tag14Events.push({ subType: 1978, pc: 0, W: [] });
            idx += 2;
          } else {
            break;
          }
        } else {
          break;
        }
      }

      // When we pass 3 cards, PlayOK first sends a 10-card hand (`prevHandLen = 10`) and
      // then sends the 13-card post-pass hand once all 4 players have passed. Additionally,
      // when an opponent leads 2♣ on Trick 1 before our turn (`seenPlayedCodes.size` = 1..3),
      // PlayOK often re-broadcasts our identical 13-card hand with our Trick-1 turn prompt.
      // Never treat either a post-pass 13-card hand or a Trick-1 identical 13-card re-broadcast
      // as a new deal (doing so wipes pass_dir, passed_out, and received!).
      // Ignore a replayed pre-play rack after our card has left it. The full
      // old rack is identifiable from the cards we still hold and our plays.
      if (myHandUpdate && t.myHandCodes.length > 0 && myHandUpdate.codes.length > t.myHandCodes.length &&
          t.seenPlayedCodes.size && t.completedTricks.length < 13) {
        const ourPlayed = t.completedTricks.map(tr => tr.cards[(4 - tr.leader) % 4]);
        if (t.currentTrickMap.has(0)) ourPlayed.push(t.currentTrickMap.get(0));
        const known = new Set([...t.myHandCodes, ...ourPlayed]);
        if (myHandUpdate.codes.every(c => known.has(c)) && t.myHandCodes.every(c => myHandUpdate.codes.includes(c))) return;
      }
      // Once the intermediate ten or confirmed exchange has arrived, earlier
      // pass-phase frames can no longer describe the current rack.
      if (myHandUpdate && t.prePassHand && !t.completedTricks.length) {
        const codes = myHandUpdate.codes;
        const oldPrePass = codes.length === 13 && codes.every(c => t.prePassHand.includes(c));
        if (oldPrePass && (t.prevHandLen === 10 || t.passedOut.length === 3)) return;
        if (t.passedOut.length === 3 && codes.length === 10 &&
            codes.every(c => t.prePassHand.includes(c) && !t.passedOut.includes(c))) return;
      }

      const numAttrs = b[3 + b[2]];
      if (t.mySeat >= 0 && (timingFields.length || numAttrs > 0)) {
        emitBridgeEvent("table_fields", { tableId, activeSeat: b[3], fields: timingFields,
          attributes: b.slice(3 + b[2]) });
      }
      const attrClocksSec = [null, null, null, null];
      let sawAttrClock = false;
      if (numAttrs > 0) {
        const attrIdsStart = b[2] + 4;
        let rowStart = attrIdsStart + numAttrs;
        let seatIdx = 0;
        while (b.length >= rowStart + numAttrs && seatIdx < 4) {
          for (let d = 0; d < numAttrs; d++) {
            const attrId = b[attrIdsStart + d];
            const val = b[rowStart + d];
            if (attrId === 1) {
              t.scores[seatIdx] = val;
              t.scoreMask |= 1 << seatIdx;
            } else if (attrId === 2 && Number.isFinite(val) && val >= 0) {
              attrClocksSec[seatIdx] = val;
              sawAttrClock = true;
            }
          }
          rowStart += numAttrs;
          seatIdx++;
        }
      }

      if (b[2] > 0 && t.activeSeat !== b[3]) {
        if (t.submittedAction) t.submittedAction.turnEnded = true;
        t.promptEpoch++;
        t.sentActionKeys.clear();
        t.activeSeat = b[3];
        t.fb = -1;
        t.W = [];
      }
      if (b[2] > 1) {
        t.gameOutcome = b[4];
        if (t.gameOutcome !== 8) {
          t.clockRunningSeat = -1;
          if (t.matchEndedAt === 0 && t.wasInGame) {
            t.matchEndedAt = Date.now();
          }
          t.lastPassDir = null;
          t.lastPassHandSerial = 0;
          t.unknownPassLoggedSerial = -1;
        }
      }

      // Ingest PlayOK WebSocket clocks:
      // - attrId === 2 carries each seat's remaining match clock in whole seconds.
      // - tag === 1 ([1, ticks, -1]) carries the active seat's match clock in 200ms ticks
      //   (ignore non--1 kinds: -3 is pre-game auto-start countdown, 2 is 50s disconnect timer).
      // - tag === 10 ([10, seat, -1]) identifies which seat's clock is actively running (-1 = paused).
      {
        const clockNow = Date.now();
        let tag1ClockTicks = null;
        let tag10ClockSeat = undefined;
        for (const f of timingFields) {
          if (f[0] === 1 && f.length >= 3 && f[2] === -1 && Number.isFinite(f[1]) && f[1] >= 0) {
            tag1ClockTicks = f[1];
          } else if (f[0] === 10 && f.length >= 2) {
            tag10ClockSeat = f[1];
          }
        }
        const activeInFrame = b[2] > 0 ? b[3] : t.activeSeat;
        const inLiveGame = (t.ja & 1) !== 0 && t.gameOutcome === 8;
        const allAttrZero = sawAttrClock && attrClocksSec.every((v) => v === null || v === 0);
        const acceptAttrClocks = sawAttrClock && !(allAttrZero && (activeInFrame < 0 || !inLiveGame));
        const nextRunningSeat =
          !inLiveGame
            ? -1
            : tag10ClockSeat !== undefined
              ? (tag10ClockSeat >= 0 && tag10ClockSeat < 4 ? tag10ClockSeat : -1)
              : tag1ClockTicks !== null && activeInFrame >= 0 && activeInFrame < 4
                ? activeInFrame
                : t.clockRunningSeat;

        // If a running clock is stopping or switching without a fresh attr/tag1 update for it,
        // freeze its locally elapsed value before changing clockRunningSeat.
        if (
          t.clockRunningSeat >= 0 &&
          t.clockRunningSeat < 4 &&
          t.clockRunningSeat !== nextRunningSeat &&
          typeof t.clocksMs[t.clockRunningSeat] === "number" &&
          t.clockUpdatedAt > 0
        ) {
          const elapsed = Math.max(0, clockNow - t.clockUpdatedAt);
          t.clocksMs[t.clockRunningSeat] = Math.max(0, Math.round(t.clocksMs[t.clockRunningSeat] - elapsed));
        }

        let updatedAnyClock = false;
        if (acceptAttrClocks) {
          for (let sIdx = 0; sIdx < 4; sIdx++) {
            const sec = attrClocksSec[sIdx];
            if (sec === null) continue;
            const prevMs = t.clocksMs[sIdx];
            const secMs = sec * 1000;
            // Keep sub-second precision for an idle seat when its rounded second hasn't changed.
            if (
              typeof prevMs === "number" &&
              sIdx !== t.clockRunningSeat &&
              sIdx !== nextRunningSeat &&
              Math.round(prevMs / 1000) === sec
            ) {
              t.clockMask |= 1 << sIdx;
            } else {
              t.clocksMs[sIdx] = secMs;
              t.clockMask |= 1 << sIdx;
            }
            updatedAnyClock = true;
          }
        }
        if (tag1ClockTicks !== null) {
          const tickSeat =
            tag10ClockSeat !== undefined && tag10ClockSeat >= 0 && tag10ClockSeat < 4
              ? tag10ClockSeat
              : activeInFrame >= 0 && activeInFrame < 4
                ? activeInFrame
                : -1;
          if (tickSeat >= 0) {
            t.clocksMs[tickSeat] = Math.max(0, Math.round(tag1ClockTicks * 200));
            t.clockMask |= 1 << tickSeat;
            updatedAnyClock = true;
          }
        }
        if (updatedAnyClock || tag10ClockSeat !== undefined || !inLiveGame) {
          t.clockRunningSeat = nextRunningSeat;
          t.clockUpdatedAt = clockNow;
        }
      }

      const isSameHand13 =
        myHandUpdate !== null &&
        myHandUpdate.codes.length === 13 &&
        t.completedTricks.length === 0 &&
        t.myHandCodes.length === 13 &&
        myHandUpdate.codes.every((c) => t.myHandCodes.includes(c));

      const isPostPassHand =
        myHandUpdate !== null &&
        myHandUpdate.codes.length === 13 &&
        t.completedTricks.length === 0 &&
        t.seenPlayedCodes.size <= 3 &&
        !myHandUpdate.codes.some((c) => t.seenPlayedCodes.has(c)) &&
        ((t.prePassHand &&
          t.prePassHand.length === 13 &&
          myHandUpdate.codes.filter((c) => t.prePassHand.includes(c)).length === 10) ||
          (t.prevHandLen === 10 &&
            t.myHandCodes.length === 10 &&
            t.myHandCodes.every((c) => myHandUpdate.codes.includes(c))));

      const isNewDeal =
        myHandUpdate !== null &&
        myHandUpdate.codes.length === 13 &&
        !isPostPassHand &&
        !isSameHand13 &&
        (t.completedTricks.length > 0 ||
          t.seenPlayedCodes.size > 0 ||
          (t.prevHandLen > 0 && t.prevHandLen < 13));

      if (obCards && t.submittedAction?.packet[3] === 0 && t.submittedAction.packet.length === 6 &&
          obCards.some(raw => (raw & -5) === t.submittedAction.packet[4])) {
        if (!t.submittedAction.observed) emitBridgeEvent("submitted_card_seen", { actionKey: t.submittedAction.actionKey });
        t.submittedAction.observed = true;
      }
      if (isNewDeal) {
        forgetHand(t);
        if (obCards && obCards.length > 0) {
          const decodedOb = decodeObCards(t, obCards);
          const obHas2C = decodedOb.some((x) => x.code === "2C");
          const newHandHas2C = myHandUpdate.codes.includes("2C");
          const hasUnseenPrevTrick =
            decodedOb.length > 0 &&
            !obHas2C &&
            t.completedTricks.length < 13 &&
            decodedOb.some((x) => !t.seenPlayedCodes.has(x.code));

          if (hasUnseenPrevTrick) {
            // Final trick (e.g. Trick 13) of the previous hand arrived alongside the new deal.
            // Ingest it into the previous hand and publish a snapshot with updated scores
            // BEFORE resetting for the new hand.
            ingestTableTrickCards(t, obCards);
            const savedFb = t.fb;
            t.fb = -1;
            publishState(true);
            t.fb = savedFb;
            obCards = null;
          } else if (!(obHas2C && !newHandHas2C)) {
            // Stale table cards from the finished previous hand — do NOT inject into the new hand.
            obCards = null;
          }
        }
        resetHandState(t);
      }

      let sawHand13 = false;
      if (myHandUpdate !== null) {
        if (myHandUpdate.codes.length < t.myHandCodes.length && t.submittedAction?.packet.length === 6) {
          if (!t.submittedAction.turnEnded && !t.submittedAction.freshPromptAfterEcho) {
            t.fb = -1;
            t.W = [];
          }
          t.submittedAction = null;
        }
        t.prevHandLen = myHandUpdate.codes.length;
        t.myHandRaw = myHandUpdate.rawCards;
        t.myHandCodes = myHandUpdate.codes;
        if (myHandUpdate.codes.length === 13) t.lastHand13At = Date.now();
        sawHand13 = true;
      }

      for (const ev14 of tag14Events) {
        emitBridgeEvent("turn_prompt", { tableId, epoch: t.epoch, handSerial: t.handSerial,
          mySeat: t.mySeat, activeSeat: t.activeSeat, subtype: ev14.subType, rules: ev14.W });
        t.pc = 0;
        if (ev14.subType === 0) {
          // A next-turn prompt can precede the rack update, even when the leader stays the same.
          if (t.submittedAction?.observed) t.submittedAction.freshPromptAfterEcho = true;
          t.fb = 0;
          t.pc = ev14.pc;
          t.W = ev14.W;
          t.turnStartMs = Date.now();
          t.busyUntil = 0; // Fresh action prompt from server — never drop command!
          if (t.mySeat >= 0 && t.completedTricks.length === 0) {
            const { reqCount } = parseWRules(t.W, t.mySeat);
            if (reqCount === 3) {
              forgetHand(t);
              const inferred = inferPassDirFromPc(t);
              if (inferred) {
                t.passDir = inferred;
                t.lastPassDir = inferred;
                t.lastPassHandSerial = t.handSerial;
              }
              if (!t.prePassHand && t.myHandCodes.length === 13) {
                t.prePassHand = t.myHandCodes.slice();
              }
            }
          }
        } else if (ev14.subType === 1) {
          t.fb = 1;
          t.W = [];
          t.turnStartMs = Date.now();
          t.busyUntil = 0;
        } else if (ev14.subType === 2) {
          t.fb = 2;
          t.pc = ev14.pc;
          t.W = [];
          t.turnStartMs = Date.now();
          t.busyUntil = 0;
        } else if (ev14.subType === 1978) {
          t.promptEpoch++;
          t.sentActionKeys.clear();
          if (t.submittedAction) t.submittedAction.turnEnded = true;
          t.fb = -1;
          t.W = [];
        }
      }

      if (obCards && obCards.length > 0) {
        if (t.recovery) {
          if (t.recoveryFrames.length < 52) t.recoveryFrames.push(obCards);
          else forgetHand(t);
        }
        ingestTableTrickCards(t, obCards);
      }

      if (
        sawHand13 &&
        t.prePassHand &&
        t.passedOut.length === 0 &&
        t.myHandCodes.length === 13 &&
        t.completedTricks.length === 0
      ) {
        const preSet = new Set(t.prePassHand);
        const postSet = new Set(t.myHandCodes);
        const out = t.prePassHand.filter((c) => !postSet.has(c));
        const inc = t.myHandCodes.filter((c) => !preSet.has(c));
        if (out.length === 3 && inc.length === 3) {
          t.passedOut = out;
          t.received = inc;
        }
      }

      if (t.gameOutcome !== 8 || t.completedTricks.length === 13) forgetHand(t);
      else {
        recoverHand(t);
        checkpointHand(t);
      }

      publishState(false);
    }
  }

  function sendWsPacket(ints, strs = null) {
    if (!activeWs || activeWs.readyState !== WebSocket.OPEN) return false;
    try {
      let msg = '{"i":[' + ints.join(",") + "]";
      if (Array.isArray(strs) && strs.length > 0) {
        const esc = strs.map((v) => '"' + String(v).replace(/\\/g, "\\\\").replace(/"/g, '\\"') + '"');
        msg += ',"s":[' + esc.join(",") + "]";
      }
      msg += "}";
      activeWs.send(msg);
      return true;
    } catch (_) {
      return false;
    }
  }

  function sendWsInts(ints) {
    return sendWsPacket(ints, null);
  }

  function sendWsOption(tableId, key, val) {
    return sendWsPacket([82, tableId, val], [key]);
  }

  function getNumberedRoomTier(roomName) {
    const m = String(roomName || "").match(/^#(\d{3})(?!\d)/);
    return m ? parseInt(m[1], 10) : null;
  }

  function isTopRoom100(roomName) {
    return getNumberedRoomTier(roomName) === 100;
  }

  function isLowerNumberedRoom(roomName) {
    const tier = getNumberedRoomTier(roomName);
    return tier !== null && tier >= 200;
  }

  // PlayOK 4-player Winner-Take-All (WTA) K=32 star-graph expected Elo model.
  // Each entry in oppSeats is { rating, ratedProb } (ratedProb=1 for rated, 0 for guest, roomRatedFrac for projected open).
  function estimateWtaMatchEloEv(myRatingVal, oppSeats, targetScore = 100) {
    // Empirical Plackett-Luce win probs (beta=750) calibrated to PlayOK K=32 WTA equilibrium.
    // Maintaining consistent +285 (100pt) / +225 (75pt) margins above myRatingVal keeps real
    // 1800-2150+ tables accurately positive EV at 2000+ Elo while keeping <=1750/low-anchor traps negative EV.
    const trueStrength =
      targetScore >= 100 ? Math.max(myRatingVal + 285, 2000) : Math.max(myRatingVal + 225, 1920);
    const w0 = Math.pow(10, trueStrength / 750);
    const seatsList = Array.isArray(oppSeats) ? oppSeats : [];
    const weights = new Array(seatsList.length);
    let Z = w0;
    for (let i = 0; i < seatsList.length; i++) {
      const ri = seatsList[i] && typeof seatsList[i].rating === "number" ? seatsList[i].rating : 1200;
      const wi = Math.pow(10, ri / 750);
      weights[i] = wi;
      Z += wi;
    }
    const p0 = w0 / Z;
    let winGain = 0;
    let expLoss = 0;
    for (let i = 0; i < seatsList.length; i++) {
      const ratedProb = seatsList[i] && typeof seatsList[i].ratedProb === "number" ? seatsList[i].ratedProb : 0;
      if (ratedProb <= 0) continue; // Guests contribute 0 to PlayOK Elo
      const ri = typeof seatsList[i].rating === "number" ? seatsList[i].rating : 1200;
      const Ei = 1 / (1 + Math.pow(10, (ri - myRatingVal) / 400));
      const pi = weights[i] / Z;
      winGain += ratedProb * 32 * (1 - Ei);
      expLoss += ratedProb * 32 * pi * Ei;
    }
    return p0 * winGain - expLoss;
  }

  function estimateTableEloPerHour(lt, rating, alreadySeated = false) {
    const live = computeTableLiveStats(lt);
    const curHist = currentRoomName ? roomHistory.get(currentRoomName) : null;
    const roomAvg =
      curHist && curHist.observedRatedPlayers > 0 && curHist.observedAvgElo
        ? curHist.observedAvgElo
        : Math.max(1250, rating - 40);
    const totalObsPlayers = curHist
      ? (curHist.observedRatedPlayers || 0) + (curHist.observedGuestPlayers || 0)
      : 0;
    const roomRatedFrac =
      totalObsPlayers > 0 ? curHist.observedRatedPlayers / totalObsPlayers : 0.85;

    const players = Array.isArray(lt.players) ? lt.players : [];
    const seats = Array.isArray(lt.seats) ? lt.seats : null;
    const isAlreadySeated =
      Boolean(alreadySeated) || (Boolean(myUsername) && players.includes(myUsername));

    const gateMin = lt.ttype >= 3 ? minRatingForTtype(lt.ttype) : 0;
    let projectedOppR;
    if (gateMin >= 1000 && gateMin < 99999) {
      const gatePoolAvg = avgRoomRatedAtLeast(gateMin);
      projectedOppR = Math.max(
        gateMin + 60,
        gatePoolAvg !== null ? gatePoolAvg : roomAvg
      );
    } else if (live.ratedCount >= 2 && live.avgRating !== null && live.avgRating > roomAvg) {
      // Two+ strong players have already self-selected into this open table (only 1 seat left after us,
      // and Case 2c guards against low-Elo sneak-ins), so the last filler trends toward the table's level.
      const baseFill = Math.min(roomAvg, rating - 40);
      projectedOppR = Math.round(live.avgRating * 0.65 + baseFill * 0.35);
    } else {
      projectedOppR = Math.min(roomAvg, rating - 40);
    }
    const fillerRatedProb = lt.ttype >= 3 ? 1.0 : roomRatedFrac;

    const oppSeats = [];
    for (let i = 0; i < players.length && oppSeats.length < 3; i++) {
      if (seats && seats[i] !== 1 && seats[i] !== 2) continue;
      const pName = players[i];
      if (!pName || pName === myUsername) continue;
      const meta = playerMeta.get(pName);
      if ((meta && meta.isGuest === true) || /^guest/i.test(pName)) {
        oppSeats.push({ rating: 1200, ratedProb: 0 });
      } else if (playerRatings.has(pName)) {
        oppSeats.push({ rating: playerRatings.get(pName), ratedProb: 1.0 });
      } else {
        oppSeats.push({ rating: projectedOppR, ratedProb: fillerRatedProb });
      }
    }

    // Open seats remaining after we occupy 1 seat (or 0 additional seats if already seated)
    const openAfterUs = isAlreadySeated
      ? Math.max(0, 4 - lt.filledCount)
      : Math.max(0, 3 - lt.filledCount);
    while (oppSeats.length < 3) {
      oppSeats.push({ rating: projectedOppR, ratedProb: fillerRatedProb });
    }

    const targetScore = lt.targetScore || 100;
    const expectedMatchElo = estimateWtaMatchEloEv(rating, oppSeats, targetScore);

    // Empirical wall-clock durations (+ 1.1m match turnover + fill wait)
    const baseGameMin =
      targetScore <= 75 ? 11.5 : targetScore <= 100 ? 14.2 : 20.0;
    const timeMin = lt.timeMin || 10;
    const clockFactor =
      timeMin <= 7 ? 0.95 : timeMin <= 10 ? 1.1 : 1.25;
    const busyScale = currentRoomCount >= 25 ? 0.85 : currentRoomCount >= 12 ? 1.0 : 1.25;
    const baseWaitMin =
      openAfterUs === 0 ? 0.35 : openAfterUs === 1 ? 1.35 : 2.6;
    const turnoverMin = 1.1;
    const totalMin = baseGameMin * clockFactor + turnoverMin + baseWaitMin * busyScale;
    return {
      eloPerHour: (expectedMatchElo / Math.max(1, totalMin)) * 60,
      expectedMatchElo,
      totalMin,
      openAfterUs,
      live,
    };
  }

  function configureHostTableForMaxElo(t) {
    if (!t) return;
    // Standard Hearts (jr=0), Rated (gtype=1), fast 7m clock (tg=7).
    // Default 100pt for max-Elo/match, or 75pt immediately when the live room's active
    // Standard tables are predominantly 75pt (e.g. Amsterdam 1800+ meta) so tables actually fill.
    if (!autoJoinConfig.allowJack) {
      sendWsOption(t.tableId, "jr", 0);
    }
    sendWsOption(t.tableId, "gtype", 1);
    const prefer75 = roomPrefers75PtStandard();
    const hostNop = prefer75 ? 75 : 100;
    t.targetScore = hostNop;
    t.hostSwitchedTo75 = prefer75;
    sendWsOption(t.tableId, "nop", hostNop);
    const fastTg = pickFastHostGameTime();
    t.timeMin = fastTg;
    sendWsOption(t.tableId, "tg", fastTg);
    const rating = readMyRatingFromDom();
    getCurrentRoomQuality();
    // Dynamically unlock PlayOK rating gates (ttype 3..9) based on IDLE eligible players in the room
    // (players already locked in active 4/4 tables cannot join our new table).
    // Require a deep idle pool (>= 12) for 1950+/2100+ (ttype >= 8) so we don't starve at 1/4.
    let targetTtype = 0;
    for (let tt = 9; tt >= 3; tt--) {
      const minR = minRatingForTtype(tt);
      const minIdlePool = tt >= 8 ? 12 : tt >= 5 ? 4 : 5;
      if (minR < 99999 && rating >= minR && countIdleRoomRatedAtLeast(minR) >= minIdlePool) {
        targetTtype = tt;
        break;
      }
    }
    t.hostTtype = targetTtype;
    t.hostGateRelaxed = false;
    t.hostGateRelaxedAt = 0;
    sendWsOption(t.tableId, "ttype", targetTtype);
  }

  function passesEloFloorForTable(lt, rating, { isSeated = false, idleMs = 0 } = {}) {
    if (!lt) return false;
    const live = computeTableLiveStats(lt);
    const isNumberedRoom = /^#\d/.test(currentRoomName || "");
    const nonTournRooms = roomsList.filter((r) => !r.isTournament).length;
    const roomHasRated = countRoomRatedAtLeast(500) > 0;
    // Only allow a guest-only fallback in a synthetic 1-room environment with zero rated players below 1400 Elo
    const allowSoloGuestFallback =
      !isNumberedRoom && nonTournRooms <= 1 && !roomHasRated && rating < 1400;

    // 1. Reject tables with guests once myRating >= 1250
    if (rating >= 1250 && live.guestCount > 0 && !allowSoloGuestFallback) {
      return false;
    }

    // 2. Hard opponent-Elo floor at 1400+ (calibrated so 2000+ fills real 1800+ games while rejecting <1780 traps)
    if (rating >= 1400 && live.ratedCount > 0) {
      let avgFloor;
      let minFloor;
      if (rating >= 2000) {
        avgFloor = isSeated || idleMs > 25000 ? rating - 240 : rating - 190;
        minFloor = Math.min(rating - 250, rating <= 2100 ? 1795 : rating - 280);
      } else if (rating >= 1650) {
        avgFloor = rating - 110;
        minFloor = rating - 220;
      } else {
        avgFloor = rating - 75;
        minFloor = rating - 180;
      }
      if (live.minRating !== null && live.minRating < minFloor) return false;
      // When seated on a rating-gated table (e.g. our own 1800+ hosted table) with open seats remaining,
      // don't flee the moment one 1805 player sits in seat 2 before seats 3 & 4 arrive;
      // minFloor + projected eloPerHour still protect the table, and full 3-opp avg is checked at 4/4!
      const isPartialSeatedGated =
        isSeated && lt.ttype >= 6 && live.ratedCount < 3 && (lt.filledCount || 0) < 4;
      if (!isPartialSeatedGated && live.avgRating !== null && live.avgRating < avgFloor) {
        return false;
      }
    }

    // 3. Hard positive Elo/hour floor:
    // - Below 1850 Elo: 8/hr normally, 5/hr when idle >45s or already seated.
    // - 1850-1999 Elo: 6/hr normally, 3/hr when idle >30s or already seated.
    // - 2000+ Elo: 4/hr normally, 1.5/hr when idle >25s or already seated
    //   (keeps strictly positive EV while allowing strong 1800-2150+ 75pt tables without stalling).
    if (!allowSoloGuestFallback) {
      let minEloPerHour;
      if (rating >= 2000) {
        minEloPerHour = isSeated || idleMs > 25000 ? 1.5 : 4;
      } else if (rating >= 1850) {
        minEloPerHour = isSeated || idleMs > 30000 ? 3 : 6;
      } else {
        minEloPerHour = isSeated || idleMs > 45000 ? 5 : 8;
      }
      const est = estimateTableEloPerHour(lt, rating, isSeated);
      if (est.eloPerHour < minEloPerHour) return false;
    }

    return true;
  }

  function passesSeatedEloGate(t, rating) {
    if (!t) return false;
    if (t.isUnrated) return false;
    if (t.jackMinus10 && !autoJoinConfig.allowJack) return false;
    const lt = lobbyTables.get(t.tableId);
    const isSeated = t.mySeat >= 0;
    const live = lt ? computeTableLiveStats(lt) : computePlayersLiveStats(t.players, null);
    if (!lt && live.ratedCount === 0 && live.guestCount === 0) {
      return true; // No lobby/player roster observed yet
    }
    const effectiveLt = lt || {
      tableId: t.tableId,
      ttype: t.hostTtype || 0,
      players: Array.isArray(t.players) ? t.players : ["", "", "", ""],
      seats: null,
      filledCount: Math.max(1, (Array.isArray(t.players) ? t.players : []).filter(Boolean).length),
      targetScore: t.targetScore || 100,
      timeMin: t.timeMin || 10,
      isUnrated: t.isUnrated,
      isJackMinus10: t.jackMinus10,
    };
    const idleMs = lobbyIdleSince > 0 ? Math.max(0, Date.now() - lobbyIdleSince) : 0;
    return passesEloFloorForTable(effectiveLt, rating, { isSeated, idleMs });
  }

  function shouldBlockAutoStart(t, rating) {
    if (!t || (t.ja & 1) !== 0) return false;
    if (t.leaveAttemptedAt > 0) return true;
    if (t.isUnrated) return true;
    if (t.jackMinus10 && !autoJoinConfig.allowJack) return true;
    if (t.matchEndedAt > 0 && shouldSkipPostMatchRematch(t, rating)) return true;
    if (!passesSeatedEloGate(t, rating)) return true;
    return false;
  }

  function isTableEligible(lt, allowJack, rating) {
    if (!lt) return false;
    const now = Date.now();
    const blockedUntil = blockedTables.get(lt.tableId) || 0;
    if (blockedUntil > now) return false;
    if (lt.isUnrated) return false; // NEVER play unrated for Elo grind!
    if (lt.isJackMinus10 && !allowJack) return false; // Standard Hearts only by default!
    if (lt.openSeats.length === 0) return false;
    // ttype: 0=public, 3..9=rating-gated, 1/2=private
    if (lt.ttype === 1 || lt.ttype === 2) return false;
    if (lt.ttype >= 3) {
      const minR = minRatingForTtype(lt.ttype);
      if (rating < minR) return false;
    }
    const idleMs = lobbyIdleSince > 0 ? Math.max(0, now - lobbyIdleSince) : 0;
    if (!passesEloFloorForTable(lt, rating, { isSeated: false, idleMs })) {
      return false;
    }
    return true;
  }

  function scoreLobbyTableForMaxElo(lt, rating, alreadySeated = false) {
    const est = estimateTableEloPerHour(lt, rating, alreadySeated);
    const live = est.live;
    lt.avgRating = live.avgRating;
    lt.estEloPerHour = Math.round(est.eloPerHour);
    // Primary objective: Expected Elo / Hour (scaled into legacy ~0..3000 score range)
    let score = est.eloPerHour * 14;
    // Heavily penalize all-guest tables so any rated table decisively outscores them
    if (live.ratedCount === 0 && live.guestCount > 0) {
      score -= 1500;
    }
    // Protect Elo against severe low-Elo anchors (e.g. 900-rated players at <1400 Elo)
    if (live.ratedCount > 0 && live.minRating !== null) {
      if (live.minRating < rating - 220) score -= 200;
      if (live.minRating < rating - 320) score -= 200;
    }
    // Rating-gated tables protect open seats from low-Elo/guest sneak-ins; once a table is
    // 3/4 (openAfterUs === 0), all 3 opponents are already known so keep only a small reliability bonus
    // instead of letting a gated lower-EV 75pt table outweigh a stronger ungated 100pt table.
    if (lt.ttype >= 3) {
      score += est.openAfterUs === 0 ? 45 : 140 + (lt.ttype - 3) * 40;
    }
    // At 1850+ Elo, give competitive positive-EV 100pt tables a modest preference tie-breaker
    // (~2.8 Elo/hr equivalent) without blocking clearly stronger 75pt tables.
    if (rating >= 1850 && lt.targetScore === 100 && est.eloPerHour > 0) {
      score += 40;
    }
    // Preference for pure standard Hearts even if allowJack is enabled
    if (!lt.isJackMinus10) score += 300;
    return Math.round(score);
  }

  function shouldSkipPostMatchRematch(t, rating) {
    if (!t || !(t.matchEndedAt > 0)) return false;
    const ltSelf = lobbyTables.get(t.tableId);
    const live = ltSelf ? computeTableLiveStats(ltSelf) : computePlayersLiveStats(t.players, null);
    const better = findBestJoinableTable(autoJoinConfig.allowJack, 1, t.tableId);
    const betterStats = better ? computeTableLiveStats(better) : null;
    const hasRatedAlternative = Boolean(better && betterStats && betterStats.ratedCount > 0);
    const roomHasRatedPool = currentRoomCount >= 4 || countRoomRatedAtLeast(Math.max(1000, rating - 150)) >= 3;
    const strongerRoom = findStrongerAlternateRoom(rating, Date.now());

    // Hard seated Elo / guest / EV gate
    if (!passesSeatedEloGate(t, rating)) {
      return true;
    }
    // Never blindly rematch an all-guest or guest-contaminated table when rated alternatives exist
    if (live.guestCount > 0 && (hasRatedAlternative || roomHasRatedPool || live.ratedCount === 0 || strongerRoom)) {
      return true;
    }
    // Never blindly rematch a low-Elo table or severe low-Elo anchor when better tables or stronger rooms exist
    if (live.ratedCount > 0) {
      const hasOpenUpgrade = hasRatedAlternative || Boolean(strongerRoom);
      const lowAvg =
        live.avgRating !== null &&
        (rating >= 2000
          ? (hasOpenUpgrade ? live.avgRating < rating - 120 : live.avgRating < rating - 220)
          : rating >= 1850
            ? (hasOpenUpgrade ? live.avgRating < rating - 80 : live.avgRating < rating - 105)
            : live.avgRating < rating - 80);
      const minCut = rating >= 2000 ? Math.min(rating - 250, rating <= 2100 ? 1795 : rating - 280) : rating - 240;
      const lowMin = live.minRating !== null && live.minRating < minCut;
      if ((lowAvg || lowMin) && (hasOpenUpgrade || roomHasRatedPool)) {
        return true;
      }
    }
    // At 1350+, leave #200.../#300... post-match if #100... is available
    if (rating >= 1350 && isLowerNumberedRoom(currentRoomName) && strongerRoom) {
      return true;
    }
    // If a clearly higher Elo/hr table is already open in the lobby, hop instead of rematching
    if (ltSelf && better) {
      const selfScore = scoreLobbyTableForMaxElo(ltSelf, rating, true);
      const betterScore = scoreLobbyTableForMaxElo(better, rating, false);
      if (betterScore >= selfScore + 250) {
        return true;
      }
    }
    return false;
  }

  function findBestJoinableTable(allowJack, minFilled = 1, excludeTableId = null) {
    const rating = readMyRatingFromDom();
    let best = null;
    let bestScore = -Infinity;
    for (const lt of lobbyTables.values()) {
      if (lt.tableId === excludeTableId) continue;
      if (lt.filledCount < minFilled) continue;
      if (!isTableEligible(lt, allowJack, rating)) continue;
      const sc = scoreLobbyTableForMaxElo(lt, rating, false);
      if (sc > bestScore) {
        bestScore = sc;
        best = lt;
      }
    }
    return best;
  }

  function countOpenStandardRatedTables() {
    const rating = readMyRatingFromDom();
    let cnt = 0;
    for (const lt of lobbyTables.values()) {
      if (lt.filledCount >= 1 && isTableEligible(lt, autoJoinConfig.allowJack, rating)) {
        cnt++;
      }
    }
    return cnt;
  }

  function findRoom100Candidate(now = Date.now()) {
    syncRoomsFromDomFallback();
    for (const r of roomsList) {
      if (r.isTournament || !r.name || r.name === currentRoomName) continue;
      if (!isTopRoom100(r.name)) continue;
      if (r.count < 4) continue;
      const hist = roomHistory.get(r.name);
      if (hist && hist.cooldownUntil > now) continue;
      return r;
    }
    return null;
  }

  function canEvictFromRoom100(candidateRoom, curAvg, myR, now) {
    if (!candidateRoom || candidateRoom.isTournament || !candidateRoom.name) return false;
    const hist = roomHistory.get(candidateRoom.name);
    if (!hist || hist.cooldownUntil > now) return false;
    const isFresh =
      now - hist.lastVisitedAt < 1800000 &&
      hist.observedRatedPlayers >= 15 &&
      Boolean(hist.observedAvgElo);
    if (!isFresh) return false;
    const minReqAvg = Math.max((curAvg !== null ? curAvg : myR) + 80, myR - 20);
    return hist.observedAvgElo >= minReqAvg;
  }

  function scoreRoomCandidate(room, myR, now) {
    if (!room || room.isTournament || !room.name || room.name === currentRoomName) return -Infinity;
    const hist = roomHistory.get(room.name);
    if (hist && hist.cooldownUntil > now) return -Infinity;
    // Cap headcount saturation so crowded low-Elo rooms do not drown out stronger rooms
    let score = Math.min(room.count, 50) * 8 + Math.max(0, room.count - 50) * 1.5;
    if (room.count >= 25) score += 120;
    else if (room.count >= 12) score += 80;
    else if (room.count < 4) score -= 260;

    // Strong tier prior for #100... when myRating >= 1350 (highest-Elo PlayOK Hearts room)
    if (myR >= 1350) {
      const tier = getNumberedRoomTier(room.name);
      if (tier === 100) score += 500;
      else if (tier === 200) score -= 120;
      else if (tier !== null && tier >= 300) score -= 200;
    }

    if (hist && now - hist.lastVisitedAt < 1800000) {
      if (hist.observedRatedPlayers > 0 && hist.observedAvgElo) {
        const totalObs = hist.observedRatedPlayers + (hist.observedGuestPlayers || 0);
        const frac = totalObs > 0 ? hist.observedRatedPlayers / totalObs : 0.85;
        const roomEloEv = estimateWtaMatchEloEv(
          myR,
          [
            { rating: hist.observedAvgElo, ratedProb: frac },
            { rating: hist.observedAvgElo, ratedProb: frac },
            { rating: hist.observedAvgElo, ratedProb: frac },
          ],
          100
        );
        score += Math.max(
          -450,
          Math.min(
            900,
            roomEloEv * 22 + (hist.observedAvgElo - myR) * 1.6 + Math.min(20, hist.observedRatedPlayers) * 4
          )
        );
      }
      score += Math.min(120, hist.observedOpenTables * 40);
      score -= hist.emptyStrikes * 90;
    } else if (room.count >= 14 && !(myR >= 1350 && isTopRoom100(currentRoomName))) {
      // Proactive exploration bonus for active rooms we haven't scouted in the last 30 min
      score += 220;
    }
    return score;
  }

  function findStrongerAlternateRoom(myR, now = Date.now()) {
    syncRoomsFromDomFallback();
    if (roomsList.length < 2) return null;
    const curHist = currentRoomName ? roomHistory.get(currentRoomName) : null;
    const curAvg =
      curHist && curHist.observedRatedPlayers > 0 && curHist.observedAvgElo
        ? curHist.observedAvgElo
        : null;

    // Lock into #100...: NEVER evict to an unscouted room or #200.../#300... unless freshly proven much stronger!
    if (isTopRoom100(currentRoomName)) {
      let bestProven = null;
      let bestProvenScore = -Infinity;
      for (const r of roomsList) {
        if (r.isTournament || !r.name || r.name === currentRoomName) continue;
        if (r.count < 12) continue;
        if (!canEvictFromRoom100(r, curAvg, myR, now)) continue;
        const sc = scoreRoomCandidate(r, myR, now);
        if (sc > bestProvenScore) {
          bestProvenScore = sc;
          bestProven = r;
        }
      }
      return bestProven;
    }

    // At 1350+ in #200.../#300..., proactively promote straight to #100...!
    if (myR >= 1350 && isLowerNumberedRoom(currentRoomName)) {
      const room100 = findRoom100Candidate(now);
      if (room100) return room100;
    }

    let bestKnown = null;
    let bestKnownScore = -Infinity;
    let bestScout = null;
    let bestScoutScore = -Infinity;

    for (const r of roomsList) {
      if (r.isTournament || !r.name || r.name === currentRoomName) continue;
      if (r.count < 12) continue;
      const hist = roomHistory.get(r.name);
      if (hist && hist.cooldownUntil > now) continue;
      const isFresh = Boolean(hist && now - hist.lastVisitedAt < 1800000 && hist.observedRatedPlayers >= 3);
      if (isFresh && hist.observedAvgElo) {
        const clearlyStrongerThanCur = curAvg === null || hist.observedAvgElo >= curAvg + 100;
        const nearOrAboveUs = hist.observedAvgElo >= myR - 20;
        if (clearlyStrongerThanCur && nearOrAboveUs) {
          const sc = scoreRoomCandidate(r, myR, now);
          if (sc > bestKnownScore) {
            bestKnownScore = sc;
            bestKnown = r;
          }
        }
      } else if (!isFresh && r.count >= 15) {
        const sc = scoreRoomCandidate(r, myR, now);
        if (sc > bestScoutScore) {
          bestScoutScore = sc;
          bestScout = r;
        }
      }
    }
    return bestKnown || bestScout;
  }

  function findBestAlternateRoom(minPlayers = 4) {
    syncRoomsFromDomFallback();
    if (roomsList.length < 2) return null;
    const now = Date.now();
    const myR = readMyRatingFromDom();
    const lockedInRoom100 =
      myR >= 1350 &&
      isTopRoom100(currentRoomName) &&
      Math.max(currentRoomCount, roomPlayers.size) >= 8;
    const curHist = currentRoomName ? roomHistory.get(currentRoomName) : null;
    const curAvg =
      curHist && curHist.observedRatedPlayers > 0 && curHist.observedAvgElo
        ? curHist.observedAvgElo
        : null;

    let best = null;
    let bestScore = -Infinity;
    for (const r of roomsList) {
      if (r.isTournament || r.name === currentRoomName) continue;
      if (r.count < minPlayers) continue;
      if (lockedInRoom100 && !canEvictFromRoom100(r, curAvg, myR, now)) continue;
      const sc = scoreRoomCandidate(r, myR, now);
      if (sc > bestScore) {
        bestScore = sc;
        best = r;
      }
    }
    return best;
  }

  function switchToRoom(targetRoom, reason, putCurrentOnCooldownMs = 150000) {
    if (!targetRoom || !targetRoom.name || targetRoom.name === currentRoomName) return false;
    const now = Date.now();
    if (now - lastRoomSwitchAt < 18000) return false;
    if (currentRoomName && putCurrentOnCooldownMs > 0) {
      const h = getRoomHist(currentRoomName);
      if (h) {
        h.cooldownUntil = now + putCurrentOnCooldownMs;
        h.emptyStrikes = (h.emptyStrikes || 0) + 1;
        saveRoomHistory();
      }
    }
    const prevRoom = currentRoomName;
    lastRoomSwitchAt = now;
    lastJoinActionAt = now;
    lobbyIdleSince = 0;
    autoJoinStatus = `Switching room ${prevRoom || "?"} → ${targetRoom.name} (${targetRoom.count})`;
    emitBridgeEvent("room_switch", {
      from: prevRoom,
      to: targetRoom.name,
      toCount: targetRoom.count,
      fromCount: currentRoomCount,
      reason,
    });
    // PlayOK native room-switch command (mirrors hr.js e.na("/join " + roomName) -> op=20)
    const sent = sendWsPacket([20], ["/join " + targetRoom.name]);
    if (sent) {
      currentRoomName = targetRoom.name;
      currentRoomCount = targetRoom.count;
      roomEnteredAt = now;
      sawLobbySnapshotInRoom = false;
      sawPlayersSnapshotInRoom = false;
      awaitingPlayersSnapshot = true;
    }
    publishState(true);
    return sent;
  }

  const recentLeaveAttempts = new Map(); // tableId -> firstLeaveAttemptTs

  function primePlayOkHeartsClientCookie() {
    try {
      document.cookie = "kbexp=0;path=/;";
      document.cookie = "kbeta=hr;path=/;";
    } catch (_) {
      // ignore in non-browser env
    }
    try {
      window.name = "hr";
    } catch (_) {
      // ignore
    }
  }

  function reloadIntoPlayOkHeartsClient() {
    primePlayOkHeartsClientCookie();
    const cleanUrl = `${window.location.origin}${window.location.pathname}${window.location.search || ""}`;
    if (window.location.hash && window.history && typeof window.history.replaceState === "function") {
      try {
        window.history.replaceState(null, "", cleanUrl);
      } catch (_) {
        // ignore
      }
    }
    window.location.reload();
  }

  function findLoggedInStartTrigger() {
    if (typeof document === "undefined" || typeof document.querySelectorAll !== "function") return null;
    // PlayOK's logged-in Hearts landing screen has a visible start control calling gstart('hr', ...)
    // WITHOUT setting kguest=1 (the logged-out page only exposes "log in" + "guest" with kguest=1).
    const nodes = document.querySelectorAll("button, a, input[type='button'], input[type='submit']");
    for (const el of nodes) {
      const oc = (el && typeof el.getAttribute === "function" && el.getAttribute("onclick")) || "";
      if (/gstart\s*\(\s*['"]hr['"]/i.test(oc) && !/kguest/i.test(oc)) {
        if (el.offsetParent !== null) return el;
      }
    }
    return null;
  }

  function recoverToLobby(reason, detail = {}) {
    const now = Date.now();
    if (now - lastRecoveryAt < 30000) return;
    lastRecoveryAt = now;
    autoJoinStatus = `Recovering (${reason})…`;
    emitBridgeEvent("watchdog_recovery", { reason, ...detail });
    publishState(true);
    setTimeout(() => {
      if (!autoJoinConfig.enabled) return;
      if (
        reason === "ws_disconnected" &&
        activeWs?.readyState === WebSocket.OPEN &&
        !findVisibleConnectButton()
      ) {
        return;
      }
      const cur = selectActiveTable();
      // Guard against interrupting a live game. Only override for `ws_disconnected` once the
      // WebSocket has been continuously dead for >= 180s (past PlayOK's reconnect window),
      // so brief 60s drops never reload prematurely while permanent drops never deadlock forever.
      const wsDeadMs = wsDisconnectedAt ? Date.now() - wsDisconnectedAt : 0;
      if (
        !(reason === "ws_disconnected" && wsDeadMs >= 180000) &&
        cur &&
        cur.mySeat >= 0 &&
        (cur.ja & 1) !== 0 &&
        cur.gameOutcome === 8
      ) {
        return;
      }
      try {
        // PlayOK serves BOTH the main landing screen and the live Hearts game client at /en/hearts/.
        // Priming the one-shot kbeta=hr cookie (matching PlayOK's gstart('hr', 0)) + stripping #hash
        // via replaceState ensures reload() re-enters the live Hearts lobby instead of dumping back
        // to the main "Start Hearts" landing screen or stalling on a hash-only navigation.
        reloadIntoPlayOkHeartsClient();
      } catch (_) {
        // ignore in non-browser env
      }
    }, 450);
  }

  function leaveTable(tableId, cooldownMs = 35000, retryUiClose = false) {
    if (!tableId) return;
    const t = tables.get(tableId);
    // Never leave an active live match we are seated in; only allow spectator exits,
    // post-game exits, non-game exits, or stuck terminal exits.
    if (t && t.mySeat >= 0 && (t.ja & 1) !== 0 && t.gameOutcome === 8) return;
    const now = Date.now();
    if (!recentLeaveAttempts.has(tableId)) {
      recentLeaveAttempts.set(tableId, now);
    }
    blockedTables.set(tableId, now + cooldownMs);
    if (t) t.leaveAttemptedAt = now;
    // Keep table entry until server confirms close via op=74 so an in-flight rematch start
    // never drops mySeat or ignores Hand 1's rack/prompt.
    sendWsInts([73, tableId]);
    // Only click PlayOK's close-table button ("X") on retry if server [74] didn't close the UI,
    // so an in-flight rematch never has its table panel closed out from under it.
    if (retryUiClose) {
      const closeBtn = findPlayOkTableCloseButton(true);
      if (closeBtn) {
        try {
          closeBtn.click();
        } catch (_) {
          // ignore
        }
      }
    }
  }

  function syncTabLease(now = Date.now(), forceWrite = false) {
    for (const [tid, lease] of peerTabLeases.entries()) {
      if (!isLeaseFresh(lease, now) || lease._fromStorage) {
        peerTabLeases.delete(tid);
      }
    }

    const stored = readStoredTabLease();
    if (stored && isLeaseFresh(stored, now) && isSameAccountLease(stored)) {
      const existing = peerTabLeases.get(stored.tabId);
      if (!existing || (stored.updatedAt || 0) >= (existing.updatedAt || 0)) {
        peerTabLeases.set(stored.tabId, { ...stored, _fromStorage: !existing });
      }
    }

    const t = selectActiveTable();
    let desiredMode = null;
    let desiredTableId = null;
    if (t && t.mySeat >= 0 && (t.ja & 1) !== 0) {
      desiredMode = "active_game";
      desiredTableId = t.tableId;
    } else if (t && t.mySeat >= 0) {
      desiredMode = "seated";
      desiredTableId = t.tableId;
    } else if (autoJoinConfig.enabled) {
      desiredMode = "auto_join";
      desiredTableId = t ? t.tableId : null;
    }

    let blockingPeer = null;
    const desiredPrio = leasePriority(desiredMode);
    for (const lease of peerTabLeases.values()) {
      if (!isLeaseFresh(lease, now) || !isSameAccountLease(lease)) continue;
      const peerPrio = leasePriority(lease.mode);
      if (desiredMode === "active_game") {
        continue;
      }
      if (desiredMode === "seated") {
        if (peerPrio > desiredPrio) {
          if (!blockingPeer || peerPrio > leasePriority(blockingPeer.mode)) {
            blockingPeer = lease;
          }
        } else if (peerPrio === desiredPrio) {
          const storedWins = stored && isLeaseFresh(stored, now) && stored.tabId === lease.tabId;
          const idWins = !stored && lease.tabId < TAB_ID;
          if ((storedWins || idWins) && (!blockingPeer || peerPrio > leasePriority(blockingPeer.mode))) {
            blockingPeer = lease;
          }
        }
      } else if (desiredMode === "auto_join") {
        if (peerPrio > 1) {
          if (!blockingPeer || peerPrio > leasePriority(blockingPeer.mode)) {
            blockingPeer = lease;
          }
        } else if (peerPrio === 1) {
          if (stored && isLeaseFresh(stored, now)) {
            if (isSameAccountLease(stored) && (!blockingPeer || leasePriority(blockingPeer.mode) < 1)) {
              blockingPeer = stored;
            }
          } else if (lease.tabId < TAB_ID && (!blockingPeer || leasePriority(blockingPeer.mode) < 1)) {
            blockingPeer = lease;
          }
        }
      }
    }

    if (!desiredMode) {
      releaseTabLease();
      autoJoinPausedByTab = "";
      return { paused: false, reason: "", blockingPeer: null };
    }

    if (blockingPeer) {
      if (desiredMode === "auto_join") {
        releaseTabLease();
      }
      autoJoinPausedByTab = formatTabPauseReason(blockingPeer);
      return { paused: true, reason: autoJoinPausedByTab, blockingPeer };
    }

    autoJoinPausedByTab = "";
    const sig = `${desiredMode}:${desiredTableId || ""}:${myUsername || ""}`;
    const storedIsOursOrStaleOrLower =
      !stored ||
      !isLeaseFresh(stored, now) ||
      stored.tabId === TAB_ID ||
      !isSameAccountLease(stored) ||
      leasePriority(desiredMode) > leasePriority(stored.mode);
    const needHeartbeat =
      forceWrite ||
      sig !== lastWrittenLeaseSig ||
      now - lastLeaseWriteAt >= TAB_LEASE_HEARTBEAT_MS ||
      storedIsOursOrStaleOrLower;

    if (needHeartbeat && storedIsOursOrStaleOrLower) {
      const lease = {
        tabId: TAB_ID,
        username: myUsername || "",
        mode: desiredMode,
        tableId: desiredTableId,
        updatedAt: now,
        expiresAt: now + TAB_LEASE_TTL_MS,
      };
      writeStoredTabLease(lease);
      const afterWrite = readStoredTabLease();
      if (
        desiredMode === "auto_join" &&
        afterWrite &&
        isLeaseFresh(afterWrite, now) &&
        isSameAccountLease(afterWrite)
      ) {
        peerTabLeases.set(afterWrite.tabId, { ...afterWrite, _fromStorage: true });
        autoJoinPausedByTab = formatTabPauseReason(afterWrite);
        return { paused: true, reason: autoJoinPausedByTab, blockingPeer: afterWrite };
      }
      lastWrittenLeaseSig = sig;
      lastLeaseWriteAt = now;
      postTabLeaseMessage({ type: "claim", tabId: TAB_ID, lease });
    }

    return { paused: false, reason: "", blockingPeer: null };
  }

  function findVisibleConnectButton() {
    try {
      return (
        Array.from(document.querySelectorAll("button")).find(
          (b) =>
            b.offsetParent !== null &&
            !b.disabled &&
            b.textContent &&
            b.textContent.trim().toUpperCase() === "CONNECT"
        ) || null
      );
    } catch (_) {
      return null;
    }
  }

  function autoJoinTick() {
    const now = Date.now();
    const leaseState = syncTabLease(now);

    if (!autoJoinConfig.enabled) {
      autoJoinStatus = "";
      return;
    }

    // Watchdog 0a: PlayOK is actively showing a visible "CONNECT" reconnect button on screen.
    // Handle this unconditionally (even if !wsConnectedEver after a failed reload handshake, or
    // if activeWs is stuck in a zombie OPEN/CONNECTING state while PlayOK's UI dropped the session).
    const visibleConnectBtn = !leaseState.paused ? findVisibleConnectButton() : null;
    if (visibleConnectBtn) {
      if (!wsDisconnectedAt) wsDisconnectedAt = now;
      const downSec = Math.round((now - wsDisconnectedAt) / 1000);
      let clickedConnect = false;
      if (now - lastJoinActionAt >= 10000) {
        try {
          lastJoinActionAt = now;
          visibleConnectBtn.click();
          clickedConnect = true;
          autoJoinStatus = `Disconnected (${downSec}s) → clicking CONNECT…`;
          emitBridgeEvent("watchdog_click_connect", {
            disconnectedMs: now - wsDisconnectedAt,
            tableId: activeTableId,
            wsConnectedEver,
          });
          publishState(true);
        } catch (_) {
          // ignore in non-browser env
        }
      }
      if (!clickedConnect) {
        autoJoinStatus = `Disconnected (${downSec}s) — CONNECT visible…`;
      }
      if (now - wsDisconnectedAt > 45000) {
        recoverToLobby("ws_disconnected", {
          disconnectedMs: now - wsDisconnectedAt,
          tableId: activeTableId,
          connectVisible: true,
        });
      } else if (!clickedConnect) {
        publishState(false);
      }
      return;
    }

    // Watchdog 0b: WebSocket closed / dropped unexpectedly (e.g. post-abandonment kick or network drop),
    // OR we landed on the logged-in PlayOK Hearts main screen (no WebSocket opened yet).
    if (!activeWs || activeWs.readyState !== WebSocket.OPEN) {
      if (wsConnectedEver) {
        if (leaseState.paused) {
          autoJoinStatus = leaseState.reason;
          publishState(false);
          return;
        }
        if (!wsDisconnectedAt) wsDisconnectedAt = now;
        const downSec = Math.round((now - wsDisconnectedAt) / 1000);
        autoJoinStatus = `WS disconnected (${downSec}s) — waiting…`;
        if (now - wsDisconnectedAt > 45000) {
          recoverToLobby("ws_disconnected", {
            disconnectedMs: now - wsDisconnectedAt,
            tableId: activeTableId,
          });
        } else {
          publishState(false);
        }
      } else {
        if (leaseState.paused) {
          autoJoinStatus = leaseState.reason;
          publishState(false);
          return;
        }
        const startTrigger = findLoggedInStartTrigger();
        if (startTrigger) {
          const pageAgeMs = now - bridgeLoadedAt;
          let lastAutoStartAt = 0;
          try {
            lastAutoStartAt =
              Number(window.sessionStorage && window.sessionStorage.getItem(LANDING_AUTOSTART_KEY)) || 0;
          } catch (_) {
            lastAutoStartAt = 0;
          }
          if (pageAgeMs >= 2200 && now - lastAutoStartAt >= 20000) {
            try {
              if (window.sessionStorage) {
                window.sessionStorage.setItem(LANDING_AUTOSTART_KEY, String(now));
              }
            } catch (_) {}
            autoJoinStatus = "On PlayOK main screen → entering Hearts lobby…";
            emitBridgeEvent("landing_autostart", { pageAgeMs });
            publishState(true);
            try {
              reloadIntoPlayOkHeartsClient();
            } catch (_) {
              // ignore in non-browser env
            }
          } else {
            autoJoinStatus = "On PlayOK main screen — entering Hearts…";
            publishState(false);
          }
        }
      }
      return;
    }

    const t = selectActiveTable();
    const rating = readMyRatingFromDom();
    const roomTag = currentRoomName ? `${currentRoomName} · ` : "";

    // Case 1: Active game in progress — NEVER disturb unless table is truly dead/post-abandonment stuck!
    if (t && t.mySeat >= 0 && (t.ja & 1) !== 0) {
      // Watchdog 1a: Terminal gameOutcome reported (e.g. abandonment/finish) but table stayed stuck > 45s
      if (t.gameOutcome !== 8 && t.matchEndedAt > 0 && now - t.matchEndedAt > 45000) {
        const firstLeaveAt = recentLeaveAttempts.get(t.tableId) || 0;
        if (firstLeaveAt > 0 && now - firstLeaveAt > 30000) {
          recoverToLobby("post_match_stuck", {
            tableId: t.tableId,
            gameOutcome: t.gameOutcome,
            stuckMs: now - t.matchEndedAt,
          });
          return;
        }
        if (now - lastJoinActionAt < 1800) return;
        if (t.leaveAttemptedAt > 0) {
          if (now - t.leaveAttemptedAt >= 4000) {
            lastJoinActionAt = now;
            leaveTable(t.tableId, 45000, true);
            publishState(false);
          }
          return;
        }
        autoJoinStatus = `Post-match stuck #${t.tableId} → recovering`;
        lastJoinActionAt = now;
        emitBridgeEvent("watchdog_recovery", {
          reason: "post_match_stuck_in_game",
          tableId: t.tableId,
          gameOutcome: t.gameOutcome,
          stuckMs: now - t.matchEndedAt,
        });
        leaveTable(t.tableId, 45000);
        publishState(true);
        return;
      }
      // Silence alone cannot distinguish a frozen table from a player using their clock.
      autoJoinStatus = `${roomTag}Playing #${t.tableId} (Elo ${rating})`;
      return;
    }

    // Multi-tab guard: pause Auto-Join while another tab holds an active-game, seated, or leader lease
    // (still allow in-flight leaveTable retries below to complete cleanly).
    if (leaseState.paused && !(t && t.leaveAttemptedAt > 0)) {
      autoJoinStatus = leaseState.reason;
      publishState(false);
      return;
    }

    if (now - lastJoinActionAt < 1800) return;
    if (pendingCreateTableAt && now - pendingCreateTableAt < 10000) return;
    pendingCreateTableAt = 0;

    // Case 2: Currently seated at a table waiting (pre-game or post-game)
    if (t && t.mySeat >= 0) {
      const isHost = (t.Ka & 1) !== 0;
      const isSeated = (t.Ka & 4) !== 0;
      const canClickStart =
        isSeated && (t.ja & 8) !== 0 && (t.Ka & 8) === 0 && (t.ja & 16) === 0;
      const alreadyClickedStart = isSeated && (t.Ka & 8) !== 0;

      // Watchdog 2: If a previous leaveTable attempt failed to close this table after 30s, hard-recover to lobby
      const firstLeaveAt = recentLeaveAttempts.get(t.tableId) || 0;
      if (firstLeaveAt > 0 && now - firstLeaveAt > 30000) {
        recoverToLobby("leave_table_stuck", {
          tableId: t.tableId,
          stuckMs: now - firstLeaveAt,
        });
        return;
      }

      // If we already asked the server to close this table, wait briefly for op=74/72/70/88
      // (protecting against in-flight rematch starts) and click PlayOK's close-table X at 4s.
      // PlayOK does not always echo op=74 on client-initiated [73, tid]; once the UI is closed
      // or the lobby confirms we are no longer seated after 7.5s, finalize close locally.
      if (t.leaveAttemptedAt > 0) {
        const ltAfterLeave = lobbyTables.get(t.tableId);
        const uiAlreadyClosed =
          !findPlayOkTableCloseButton(false) &&
          (window.location?.hash || "") !== `#${t.tableId}`;
        const lobbyConfirmsGone =
          !ltAfterLeave || (Boolean(myUsername) && !ltAfterLeave.players.includes(myUsername));
        if (firstLeaveAt > 0 && now - firstLeaveAt >= 7500 && (uiAlreadyClosed || lobbyConfirmsGone)) {
          finalizeLocalTableClose(t.tableId, false);
          return;
        }
        if (now - t.leaveAttemptedAt >= 4000) {
          lastJoinActionAt = now;
          leaveTable(t.tableId, 30000, true);
          publishState(false);
        }
        return;
      }

      // Watchdog 2b: Match ended > 45s ago and we're still trapped at the table -> hard-recover to lobby
      if (t.matchEndedAt > 0 && now - t.matchEndedAt > 45000) {
        recoverToLobby("post_match_stuck", {
          tableId: t.tableId,
          gameOutcome: t.gameOutcome,
          stuckMs: now - t.matchEndedAt,
        });
        return;
      }

      // 2a. Wrong rules? Leave (or fix if host)
      if (t.isUnrated || (t.jackMinus10 && !autoJoinConfig.allowJack)) {
        if (isHost) {
          if (t.jackMinus10 && !autoJoinConfig.allowJack) sendWsOption(t.tableId, "jr", 0);
          if (t.isUnrated) sendWsOption(t.tableId, "gtype", 1);
          lastJoinActionAt = now;
          autoJoinStatus = `Fixed #${t.tableId} → Standard Rated`;
          publishState(false);
          return;
        }
        autoJoinStatus = `Leaving non-std #${t.tableId}…`;
        lastJoinActionAt = now;
        leaveTable(t.tableId, 60000);
        publishState(false);
        return;
      }

      // 2b. Post-match rematch timeout: leave after 12s ONLY if we have NOT committed to Start
      // (once we click Start, let 2d give the table 15s from startClickedAt so we never race a live start).
      const recentlyClickedStart = t.startClickedAt > 0 && now - t.startClickedAt < 3000;
      if (t.matchEndedAt > 0 && !alreadyClickedStart && !recentlyClickedStart && now - t.matchEndedAt > 12000) {
        autoJoinStatus = `Rematch stalled #${t.tableId} → next table`;
        lastJoinActionAt = now;
        leaveTable(t.tableId, 30000);
        publishState(false);
        return;
      }

      // 2b-bis. Post-match rematch EV gate: don't blindly rematch low-Elo anchors or guests
      if (
        t.matchEndedAt > 0 &&
        !alreadyClickedStart &&
        !recentlyClickedStart &&
        !t.startClickedAt &&
        shouldSkipPostMatchRematch(t, rating)
      ) {
        autoJoinStatus = `Skipping low-EV rematch #${t.tableId} → seeking stronger table`;
        lastJoinActionAt = now;
        leaveTable(t.tableId, 45000);
        publishState(false);
        return;
      }

      // 2c. All 4 seats ready -> verify Elo/EV/guest gate BEFORE clicking Start!
      if (canClickStart && !t.startClickedAt) {
        if (!passesSeatedEloGate(t, rating)) {
          autoJoinStatus = `Aborting low-EV start #${t.tableId} → leaving`;
          lastJoinActionAt = now;
          emitBridgeEvent("auto_start_blocked", {
            tableId: t.tableId,
            isRematch: t.matchEndedAt > 0,
            rating,
          });
          leaveTable(t.tableId, 45000);
          publishState(true);
          return;
        }
        t.startClickedAt = now;
        lastJoinActionAt = now;
        autoJoinStatus = `Starting #${t.tableId}…`;
        emitBridgeEvent("ready_send", { tableId: t.tableId, sent: sendWsInts([85, t.tableId]) });
        publishState(false);
        return;
      }

      // 2c-bis. Pre-game seated guard: if a guest or low-Elo player snuck in while waiting, leave immediately!
      if (!alreadyClickedStart && !recentlyClickedStart && !t.startClickedAt && !t.matchEndedAt) {
        const ltCur = lobbyTables.get(t.tableId);
        const curLive = ltCur ? computeTableLiveStats(ltCur) : computePlayersLiveStats(t.players, null);
        if ((curLive.ratedCount > 0 || curLive.guestCount > 0) && !passesSeatedEloGate(t, rating)) {
          autoJoinStatus = `Leaving low-EV table #${t.tableId}…`;
          lastJoinActionAt = now;
          leaveTable(t.tableId, 45000);
          publishState(true);
          return;
        }
      }

      // 2d. Clicked start, waiting on others > 15s -> leave & find fresh game!
      if ((alreadyClickedStart || (t.ja & 8) !== 0) && t.startClickedAt > 0 && now - t.startClickedAt > 15000) {
        autoJoinStatus = `Start stalled #${t.tableId} → next table`;
        lastJoinActionAt = now;
        leaveTable(t.tableId, 30000);
        publishState(false);
        return;
      }

      // 2e. Waiting for seats to fill: hop ONLY if a clearly higher-EV table (+250 score) opened in lobby!
      const ltSelf = lobbyTables.get(t.tableId);
      const myFilled = ltSelf ? ltSelf.filledCount : 1;
      const waitedMs = now - (t.joinedAt || now);
      if (waitedMs > 6000 && myFilled < 4 && !alreadyClickedStart && !recentlyClickedStart) {
        const better = findBestJoinableTable(autoJoinConfig.allowJack, 1, t.tableId);
        if (better) {
          const selfScore = ltSelf ? scoreLobbyTableForMaxElo(ltSelf, rating, true) : myFilled * 500;
          const betterScore = scoreLobbyTableForMaxElo(better, rating, false);
          if (betterScore >= selfScore + 250) {
            autoJoinStatus = `Hopping #${t.tableId} (${myFilled}/4) → #${better.tableId} (${better.filledCount}/4)`;
            lastJoinActionAt = now;
            leaveTable(t.tableId, 25000);
            // Let the next lobby tick choose from current seats and room state.
            publishState(false);
            return;
          }
        }
      }

      // 2e-bis. Host waiting relaxation:
      // - At 1850+ Elo: if a 100pt hosted table stays 1/4 after 20s, switch target to 75pt so it matches
      //   Amsterdam's dominant 75pt Standard pool.
      // - At 1350+ Elo: after 40s still 1/4, step down ONE rating tier down to minStepTtype
      //   (4=1350+ at 1350-1849, 6=1650+ at 1850-1999, 7=1800+ at 2000+);
      //   NEVER drop straight to public ttype=0! After timeout at minStepTtype, leave and re-check lobby.
      // - Below 1350 Elo: after 30s still 1/4, relax gate to public (ttype=0).
      const minStepTtype = rating >= 2000 ? 7 : rating >= 1850 ? 6 : 4;
      const atFloorTimeoutMs =
        lobbyTables.size >= 4 ? 75000 : (t.hostGateRelaxedAt > 0 ? 35000 : 40000);
      if (
        isHost &&
        myFilled <= 1 &&
        rating >= 1850 &&
        t.targetScore === 100 &&
        !t.hostSwitchedTo75 &&
        waitedMs > 20000
      ) {
        t.hostSwitchedTo75 = true;
        t.targetScore = 75;
        lastJoinActionAt = now;
        sendWsOption(t.tableId, "nop", 75);
        autoJoinStatus = `Switched #${t.tableId} → 75pt (faster fill)`;
        publishState(false);
        return;
      }
      if (isHost && myFilled <= 1 && t.hostTtype >= 3) {
        if (rating >= 1350) {
          const sinceStepMs = t.hostGateRelaxedAt > 0 ? now - t.hostGateRelaxedAt : waitedMs;
          if (t.hostTtype > minStepTtype && sinceStepMs > 40000) {
            const nextTtype = Math.max(minStepTtype, t.hostTtype - 1);
            t.hostTtype = nextTtype;
            t.hostGateRelaxed = true;
            t.hostGateRelaxedAt = now;
            lastJoinActionAt = now;
            sendWsOption(t.tableId, "ttype", nextTtype);
            autoJoinStatus = `Stepped #${t.tableId} gate → ttype ${nextTtype} (${minRatingForTtype(nextTtype)}+)`;
            publishState(false);
            return;
          }
          if (t.hostTtype <= minStepTtype && sinceStepMs > atFloorTimeoutMs) {
            autoJoinStatus = `Leaving unfilled gated #${t.tableId} → re-checking lobby`;
            lastJoinActionAt = now;
            leaveTable(t.tableId, 30000);
            publishState(false);
            return;
          }
        } else if (waitedMs > 30000 && !t.hostGateRelaxed) {
          t.hostGateRelaxed = true;
          t.hostGateRelaxedAt = now;
          t.hostTtype = 0;
          lastJoinActionAt = now;
          sendWsOption(t.tableId, "ttype", 0);
          autoJoinStatus = `Relaxed #${t.tableId} gate → public`;
          publishState(false);
          return;
        }
      }

      // 2f. Alone at table > 40s -> check lobby OR switch to a better/busier server room!
      const roomHopThresholdMs = currentRoomCount < 10 ? 38000 : 55000;
      if (myFilled <= 1 && waitedMs > 38000) {
        const anyTable = findBestJoinableTable(autoJoinConfig.allowJack, 1, t.tableId);
        if (anyTable) {
          autoJoinStatus = `Leaving empty #${t.tableId} → #${anyTable.tableId}`;
          lastJoinActionAt = now;
          leaveTable(t.tableId, 30000);
          // The next lobby tick rechecks eligibility and whether a game started.
          publishState(false);
          return;
        }
        const hostSteppingLadderActive =
          isHost &&
          rating >= 1350 &&
          t.hostTtype >= minStepTtype &&
          (!t.hostGateRelaxedAt || now - t.hostGateRelaxedAt <= atFloorTimeoutMs);
        if (!hostSteppingLadderActive && waitedMs > roomHopThresholdMs && now - lastRoomSwitchAt >= 18000) {
          const altRoom = findBestAlternateRoom(4);
          if (altRoom) {
            const leavingTid = t.tableId;
            leaveTable(leavingTid, 30000);
            setTimeout(() => {
              const cur = selectActiveTable();
              if (!autoJoinConfig.enabled || (cur && (cur.ja & 1))) return;
              if (cur && cur.tableId !== leavingTid) return;
              switchToRoom(altRoom, "empty_table_room_hop", 150000);
            }, 350);
            lastJoinActionAt = now;
            return;
          }
        }
        if (waitedMs > 120000) {
          autoJoinStatus = `Ghost table #${t.tableId} → returning to lobby`;
          lastJoinActionAt = now;
          emitBridgeEvent("watchdog_recovery", {
            reason: "ghost_table_timeout",
            tableId: t.tableId,
            waitedMs,
          });
          leaveTable(t.tableId, 45000);
          publishState(true);
          return;
        }
      }

      autoJoinStatus = `${roomTag}Seated #${t.tableId} (${myFilled}/4) · Elo ${rating}`;
      return;
    }

    // Case 3: Spectating an open table (mySeat === -1)
    if (t && t.mySeat === -1) {
      const firstLeaveAt = recentLeaveAttempts.get(t.tableId) || 0;
      if (firstLeaveAt > 0 && now - firstLeaveAt > 30000) {
        recoverToLobby("leave_table_stuck", {
          tableId: t.tableId,
          stuckMs: now - firstLeaveAt,
        });
        return;
      }
      if (t.leaveAttemptedAt > 0) {
        const uiAlreadyClosed =
          !findPlayOkTableCloseButton(false) &&
          (window.location?.hash || "") !== `#${t.tableId}`;
        if (firstLeaveAt > 0 && now - firstLeaveAt >= 7500 && uiAlreadyClosed) {
          finalizeLocalTableClose(t.tableId, false);
          return;
        }
        if (now - t.leaveAttemptedAt >= 4000) {
          lastJoinActionAt = now;
          leaveTable(t.tableId, 35000, true);
          publishState(false);
        }
        return;
      }
      const lt = lobbyTables.get(t.tableId);
      if (
        lt &&
        isTableEligible(lt, autoJoinConfig.allowJack, rating) &&
        lt.openSeats.length > 0 &&
        passesSeatedEloGate(t, rating)
      ) {
        lastJoinActionAt = now;
        autoJoinStatus = `Sitting at #${t.tableId}…`;
        sendWsInts([83, t.tableId, lt.openSeats[0]]);
        publishState(false);
        return;
      }
      // Spectating full, wrong-rule, or low-EV/guest table -> close it so we can join a real game
      lastJoinActionAt = now;
      autoJoinStatus = `Leaving #${t.tableId}…`;
      leaveTable(t.tableId, 35000);
      publishState(false);
      return;
    }

    // Case 4: In lobby (no open table)
    if (!lobbyIdleSince) lobbyIdleSince = now;
    const timeInRoomMs = now - roomEnteredAt;
    if (currentRoomName && roomPlayers.size > 0) {
      getCurrentRoomQuality();
    }

    // 4-pre. At 1350+ Elo, if we are in a lower numbered room (#200..., #300...),
    // proactively hop to #100... instead of sitting at lower-room tables!
    if (rating >= 1350 && isLowerNumberedRoom(currentRoomName) && now - lastRoomSwitchAt >= 18000) {
      const room100 = findRoom100Candidate(now);
      if (room100 && switchToRoom(room100, "promote_to_room_100", 120000)) {
        return;
      }
    }

    // Wait for op=27 player ratings snapshot (or 4s timeout) in a fresh room before joining tables
    const playersReady =
      !awaitingPlayersSnapshot || sawPlayersSnapshotInRoom || timeInRoomMs >= 4000;
    if (!playersReady) {
      autoJoinStatus = `${roomTag}Scanning players…`;
      publishState(false);
      return;
    }

    // 4a. Check if there is a great joinable table right here!
    const best = findBestJoinableTable(autoJoinConfig.allowJack, 1, null);
    if (best) {
      const bestStats = computeTableLiveStats(best);
      const canConsiderRoomHop =
        (sawLobbySnapshotInRoom || timeInRoomMs >= 3500) &&
        now - lastRoomSwitchAt >= 18000;
      // If only an all-guest table is open here while a stronger/busier room exists, hop to seek rated opponents!
      const onlyAllGuestTable =
        bestStats.ratedCount === 0 &&
        bestStats.guestCount > 0 &&
        canConsiderRoomHop;
      if (onlyAllGuestTable) {
        const altRoom = findBestAlternateRoom(Math.max(8, currentRoomCount));
        if (altRoom) {
          switchToRoom(altRoom, "seek_rated_opponents", 120000);
          return;
        }
      }
      // Proactive high-Elo room hunt: if the best table here is significantly below our rating
      // (or diluted by guests) while a known stronger room exists, move up!
      // (Never bypass hard Elo/EV floors during the 18s post-switch window — isTableEligible already enforces them.)
      const bestIsLowEloForUs =
        (bestStats.ratedCount > 0 && bestStats.avgRating !== null && bestStats.avgRating < rating - 80) ||
        bestStats.guestCount > 0;
      if (bestIsLowEloForUs) {
        const strongerRoom = findStrongerAlternateRoom(rating, now);
        if (strongerRoom) {
          if (canConsiderRoomHop) {
            switchToRoom(strongerRoom, "hunt_higher_elo_room", 120000);
          } else {
            autoJoinStatus = `${roomTag}Skipping low-Elo #${best.tableId} → waiting to hop to ${strongerRoom.name}`;
            publishState(false);
          }
          return;
        }
      }

      lastJoinActionAt = now;
      createdByUsTableId = null;
      pendingCreateTableAt = 0;
      lobbyIdleSince = 0;
      const oppTag =
        bestStats.ratedCount > 0 && bestStats.avgRating !== null
          ? `avg ${bestStats.avgRating}`
          : bestStats.guestCount > 0
            ? `${bestStats.guestCount}g`
            : "open";
      const ephTag = typeof best.estEloPerHour === "number" ? ` · ~${best.estEloPerHour >= 0 ? "+" : ""}${best.estEloPerHour}/h` : "";
      autoJoinStatus = `${roomTag}Joining #${best.tableId} (${best.filledCount}/4 · ${oppTag}${ephTag})`;
      sendWsInts([72, best.tableId, 1]);
      publishState(false);
      return;
    }

    // 4b. No open standard rated table here -> check if a busier/better PlayOK Hearts room exists BEFORE creating a table!
    if ((sawLobbySnapshotInRoom || timeInRoomMs >= 4000) && now - lastRoomSwitchAt >= 18000) {
      const altRoom = findBestAlternateRoom(4);
      const roomIsTinyOrEmpty = currentRoomCount < 6 || lobbyTables.size === 0;
      const altIsMuchBusier =
        altRoom && altRoom.count >= Math.max(10, Math.round(currentRoomCount * 1.6));
      const idleTooLong = now - lobbyIdleSince >= 18000;
      if (altRoom && (roomIsTinyOrEmpty || altIsMuchBusier || idleTooLong)) {
        if (switchToRoom(altRoom, roomIsTinyOrEmpty ? "empty_or_tiny_room" : "busier_room", 150000)) {
          return;
        }
      }
    }

    // 4c. Already in the best available room (or only 1 room exists) -> create our own standard rated table!
    if (sawLobbySnapshotInRoom || timeInRoomMs >= 6000) {
      lastJoinActionAt = now;
      pendingCreateTableAt = now;
      createdByUsTableId = null;
      lobbyIdleSince = 0;
      const createPts = roomPrefers75PtStandard() ? 75 : 100;
      autoJoinStatus = `${roomTag}Creating standard rated ${createPts}pt table…`;
      sendWsInts([71]);
      publishState(false);
    } else {
      autoJoinStatus = `${roomTag}Scanning lobby…`;
    }
  }

  function selectActiveTable() {
    for (const table of tables.values()) {
      if (table.mySeat >= 0 && (table.ja & 1)) return table;
    }
    const hashMatch = (window.location.hash || "").match(/^#(\d+)/);
    if (hashMatch) {
      const hid = parseInt(hashMatch[1], 10);
      const ht = tables.get(hid);
      if (ht) return ht;
    }
    if (activeTableId !== null && tables.has(activeTableId)) {
      return tables.get(activeTableId);
    }
    if (currentOpenTableId !== null && tables.has(currentOpenTableId)) {
      return tables.get(currentOpenTableId);
    }
    for (const t of tables.values()) {
      if (t.mySeat >= 0) return t;
    }
    return null;
  }

  function isHiddenOrHudElement(el) {
    if (!el || typeof el !== "object") return true;
    const tag = String(el.tagName || "").toUpperCase();
    if (tag === "SCRIPT" || tag === "STYLE" || tag === "NOSCRIPT") return true;
    if (el.id === "ih-hud") return true;
    if (typeof el.closest === "function" && el.closest("#ih-hud")) return true;
    if (el.hidden) return true;
    if (el.style && (el.style.display === "none" || el.style.visibility === "hidden")) return true;
    return false;
  }

  function textMatchesPlayerName(lowerLine, lowerName) {
    if (!lowerName || lowerName.length < 2) return false;
    const idx = lowerLine.indexOf(lowerName);
    if (idx === -1) return false;
    const before = idx > 0 ? lowerLine[idx - 1] : " ";
    const after = idx + lowerName.length < lowerLine.length ? lowerLine[idx + lowerName.length] : " ";
    const isWordChar = (ch) => /[a-z0-9_]/.test(ch);
    return !isWordChar(before) && !isWordChar(after);
  }

  function readClocksFromDom(t, seatNames) {
    const out = { myMs: null, myText: "", oppMinMs: null };
    if (typeof document === "undefined" || typeof document.querySelectorAll !== "function") {
      return out;
    }
    const myName = String((seatNames && seatNames[t.mySeat]) || myUsername || "").trim().toLowerCase();
    const mySeatTag = t.mySeat >= 0 ? `#${t.mySeat + 1}` : "";
    const oppNames = [];
    const oppSeatTags = [];
    for (let rel = 1; rel <= 3; rel++) {
      const abs = (t.mySeat + rel) & 3;
      const name = String((seatNames && seatNames[abs]) || "").trim().toLowerCase();
      if (name) oppNames.push(name);
      oppSeatTags.push(`#${abs + 1}`);
    }
    const selectors = [
      "[class*='clock']",
      "[class*='time']",
      "[id*='clock']",
      "[id*='time']",
      "[data-seat]",
      "tr",
      "li",
      "td",
      "span",
      "div",
    ];
    let nodes = [];
    try {
      nodes = Array.from(document.querySelectorAll(selectors.join(", ")));
    } catch (_) {
      return out;
    }
    const seen = new Set();
    let bestUnlabeledMyClock = null;
    for (const el of nodes) {
      if (!el || seen.has(el) || isHiddenOrHudElement(el)) continue;
      seen.add(el);
      const rawText = typeof el.textContent === "string" ? el.textContent : "";
      if (!rawText || rawText.length > 240 || !rawText.includes(":")) continue;
      const lines = rawText.split(/\r?\n/);
      const parentText =
        el.parentElement && typeof el.parentElement.textContent === "string" && el.parentElement.textContent.length <= 200
          ? el.parentElement.textContent.toLowerCase()
          : "";
      const attrSeatRaw = typeof el.getAttribute === "function" ? el.getAttribute("data-seat") : null;
      const attrSeat = attrSeatRaw !== null && attrSeatRaw !== "" ? parseInt(attrSeatRaw, 10) : NaN;
      for (const rawLine of lines) {
        const line = rawLine.trim();
        if (!line || line.length > 140 || !line.includes(":")) continue;
        const ms = parseClockTextToMs(line);
        if (ms === null) continue;
        const lowerLine = line.toLowerCase();
        const combined = parentText ? `${lowerLine} ${parentText}` : lowerLine;
        const matchesMe =
          (!Number.isNaN(attrSeat) && attrSeat === t.mySeat) ||
          (myName && textMatchesPlayerName(lowerLine, myName)) ||
          (mySeatTag && lowerLine.includes(mySeatTag)) ||
          (myName && line.length <= 16 && textMatchesPlayerName(combined, myName));
        if (matchesMe) {
          if (out.myMs === null || line.length < out.myText.length || out.myText === "") {
            out.myMs = ms;
            out.myText = line;
          }
          continue;
        }
        const matchesOpp =
          (!Number.isNaN(attrSeat) && attrSeat >= 0 && attrSeat < 4 && attrSeat !== t.mySeat) ||
          oppNames.some((n) => textMatchesPlayerName(lowerLine, n) || (line.length <= 16 && textMatchesPlayerName(combined, n))) ||
          oppSeatTags.some((tag) => lowerLine.includes(tag));
        if (matchesOpp) {
          if (out.oppMinMs === null || ms < out.oppMinMs) {
            out.oppMinMs = ms;
          }
          continue;
        }
        const clsOrId = `${el.className || ""} ${el.id || ""}`.toLowerCase();
        if (
          bestUnlabeledMyClock === null &&
          line.length <= 16 &&
          (clsOrId.includes("my") || clsOrId.includes("self") || clsOrId.includes("south")) &&
          (clsOrId.includes("clock") || clsOrId.includes("time"))
        ) {
          bestUnlabeledMyClock = { ms, text: line };
        }
      }
    }
    if (out.myMs === null && bestUnlabeledMyClock) {
      out.myMs = bestUnlabeledMyClock.ms;
      out.myText = bestUnlabeledMyClock.text;
    }
    return out;
  }

  function computeLiveClocks(t, seatNames, isMyTurn) {
    const now = Date.now();
    const ltMeta = lobbyTables.get(t.tableId);
    const timeMin = (ltMeta && ltMeta.timeMin) || t.timeMin || null;
    const timeControlMs =
      typeof timeMin === "number" && Number.isFinite(timeMin) && timeMin > 0
        ? Math.round(timeMin * 60000)
        : null;
    const inLiveGame = (t.ja & 1) !== 0 && t.gameOutcome === 8;

    const seatMs = [null, null, null, null];
    for (let s = 0; s < 4; s++) {
      const base = t.clocksMs ? t.clocksMs[s] : null;
      if (typeof base !== "number" || !Number.isFinite(base) || base < 0) continue;
      if (inLiveGame && t.clockRunningSeat === s && t.clockUpdatedAt > 0) {
        const elapsed = Math.max(0, now - t.clockUpdatedAt);
        seatMs[s] = Math.max(0, Math.round(base - elapsed));
      } else {
        seatMs[s] = Math.max(0, Math.round(base));
      }
    }

    let myMs = t.mySeat >= 0 && t.mySeat < 4 ? seatMs[t.mySeat] : null;
    let oppMinMs = null;
    if (t.mySeat >= 0 && t.mySeat < 4) {
      for (let rel = 1; rel <= 3; rel++) {
        const val = seatMs[(t.mySeat + rel) & 3];
        if (typeof val === "number" && Number.isFinite(val)) {
          oppMinMs = oppMinMs === null ? val : Math.min(oppMinMs, val);
        }
      }
    }

    // Fall back to DOM clock scraping only when WS clock data is missing.
    if (myMs === null || oppMinMs === null) {
      const dom = readClocksFromDom(t, seatNames);
      if (myMs === null && dom.myMs !== null) {
        if (t.domClockMs !== dom.myMs || t.domClockText !== dom.myText) {
          t.domClockMs = dom.myMs;
          t.domClockAt = now;
          t.domClockText = dom.myText || "";
        }
        if (inLiveGame && isMyTurn && t.domClockAt > 0) {
          const elapsed = Math.max(0, now - t.domClockAt);
          myMs = Math.max(0, Math.round(t.domClockMs - elapsed));
        } else {
          myMs = Math.max(0, Math.round(t.domClockMs));
        }
      }
      if (oppMinMs === null && dom.oppMinMs !== null) {
        oppMinMs = Math.max(0, Math.round(dom.oppMinMs));
      }
    }

    return {
      my_time_remaining_ms: myMs,
      opp_min_time_remaining_ms: oppMinMs,
      time_control_ms: timeControlMs,
    };
  }

  function snapshotState() {
    const rating = readMyRatingFromDom();
    const openStdCount = countOpenStandardRatedTables();
    const wsConnected = Boolean(activeWs && activeWs.readyState === WebSocket.OPEN);
    const t = selectActiveTable();
    if (t?.recovery && wsConnected) {
      recoverHand(t);
      checkpointHand(t);
    }
    if (!t || t.mySeat < 0) {
      return {
        site: "playok",
        phase: "lobby",
        handSerial: 0,
        pass_dir: "hold",
        objective: "winner_take_all",
        allow_moon_minus_26: true,
        match_scores: [0, 0, 0, 0],
        target_score: 75,
        jack_minus_10: false,
        my_username: myUsername || "",
        my_rating: rating,
        room_name: currentRoomName || "",
        room_count: currentRoomCount || 0,
        rooms_available: roomsList.filter((r) => !r.isTournament).length,
        opponents: [],
        time_control_min: null,
        time_control_ms: null,
        my_time_remaining_ms: null,
        opp_min_time_remaining_ms: null,
        table_desc: "",
        game_outcome: 8,
        ws_connected: wsConnected,
        lobby_std_open: openStdCount,
        auto_join_status: autoJoinStatus,
        auto_join_paused: Boolean(autoJoinPausedByTab),
        hand: [],
        legal_moves: [],
        passed_out: [],
        received: [],
        completed_tricks: [],
        current_trick: null,
      };
    }

    const inGame = (t.ja & 1) !== 0;
    const isSeated = (t.Ka & 4) !== 0;
    const isMyTurn =
      wsConnected && inGame &&
      (t.ja & 4) === 0 &&
      (t.ja & 8) === 0 &&
      t.activeSeat === t.mySeat &&
      t.activeSeat !== -1;

    const canClickStart =
      isSeated && (t.ja & 8) !== 0 && (t.Ka & 8) === 0 && (t.ja & 16) === 0;



    let phase = "waiting";
    let legalMoves = [];
    const autoStartBlocked = !inGame && autoJoinConfig.enabled && shouldBlockAutoStart(t, rating);

    if (!inGame) {
      phase = canClickStart && !autoStartBlocked ? "deal" : "waiting_table";
    } else if (canClickStart) {
      phase = "hand_over";
    } else if (isMyTurn) {
      if (t.fb === 1) {
        phase = "moon_choice";
      } else if (t.fb === 2) {
        phase = "confirm_ok";
      } else if (t.fb === 0) {
        const { reqCount, legalCodes, unrestrictedPass } = computeLegalCodesFromW(t.myHandRaw, t.W, t.mySeat);
        if (reqCount === 3 && unrestrictedPass && t.myHandCodes.length === 13) {
          phase = "pass";
          resolvePassDirForPassPhase(t, true);
          if (!t.prePassHand) {
            t.prePassHand = t.myHandCodes.slice();
          }
        } else if (reqCount === 1 && legalCodes.length > 0 && !t.submittedAction?.observed) {
          phase = "play";
          legalMoves = legalCodes;
          if (
            t.prePassHand &&
            t.passedOut.length === 0 &&
            t.completedTricks.length === 0 &&
            t.myHandCodes.length === 13
          ) {
            const preSet = new Set(t.prePassHand);
            const postSet = new Set(t.myHandCodes);
            const out = t.prePassHand.filter((c) => !postSet.has(c));
            const inc = t.myHandCodes.filter((c) => !preSet.has(c));
            if (out.length === 3 && inc.length === 3) {
              t.passedOut = out;
              t.received = inc;
            }
          }
        }
      }
    }

    const matchScores = [
      t.scores[t.mySeat] || 0,
      t.scores[(t.mySeat + 1) & 3] || 0,
      t.scores[(t.mySeat + 2) & 3] || 0,
      t.scores[(t.mySeat + 3) & 3] || 0,
    ];

    const ltMeta = lobbyTables.get(t.tableId);
    const seatNames = (ltMeta && ltMeta.players) || t.players || ["", "", "", ""];
    const clocks = computeLiveClocks(t, seatNames, isMyTurn);
    const opponents = [];
    for (let rel = 1; rel <= 3; rel++) {
      const abs = (t.mySeat + rel) & 3;
      const uname = seatNames[abs] || "";
      const meta = uname ? playerMeta.get(uname) : null;
      opponents.push({
        seat: rel,
        username: uname,
        rating: uname && playerRatings.has(uname) ? playerRatings.get(uname) : null,
        is_guest: meta ? Boolean(meta.isGuest) : /^guest/i.test(uname),
      });
    }

    let currentTrick = null;
    if (t.currentTrickMap.size > 0 && t.expectedLeader !== null) {
      const cards = [];
      for (let i = 0; i < t.currentTrickMap.size; i++) {
        const s = (t.expectedLeader + i) & 3;
        const c = t.currentTrickMap.get(s);
        if (c) cards.push(c);
      }
      if (cards.length === t.currentTrickMap.size && cards.length < 4) {
        currentTrick = { leader: t.expectedLeader, cards };
      }
    }

    const firstCard = t.completedTricks[0]?.cards[0] ?? currentTrick?.cards[0];
    const ourTurnInHistory = t.currentTrickMap.size > 0
      ? currentTrick !== null && ((currentTrick.leader + currentTrick.cards.length) & 3) === 0
      : t.expectedLeader === 0 || (t.expectedLeader === null && t.myHandCodes.includes("2C"));

    return {
      site: "playok",
      tableId: t.tableId,
      tableEpoch: t.epoch,
      actionKey: JSON.stringify([t.tableId, t.epoch, t.handSerial, t.mySeat, t.promptEpoch, phase, t.myHandCodes, t.completedTricks.length, currentTrick, legalMoves, matchScores]),
      history_complete: !t.recovery && !t.historyLost && t.myHandCodes.length + t.completedTricks.length === 13 &&
        (!firstCard || firstCard === "2C") && ourTurnInHistory,
      mySeat: t.mySeat,
      phase,
      handSerial: t.handSerial,
      pass_dir: t.passDir,
      objective: "winner_take_all",
      allow_moon_minus_26: true,
      match_scores: matchScores,
      target_score: t.targetScore || 75,
      jack_minus_10: Boolean(t.jackMinus10),
      my_username: myUsername || "",
      my_rating: rating,
      room_name: currentRoomName || "",
      room_count: currentRoomCount || 0,
      rooms_available: roomsList.filter((r) => !r.isTournament).length,
      opponents,
      time_control_min: (ltMeta && ltMeta.timeMin) || t.timeMin || null,
      time_control_ms: clocks.time_control_ms,
      my_time_remaining_ms: clocks.my_time_remaining_ms,
      opp_min_time_remaining_ms: clocks.opp_min_time_remaining_ms,
      table_desc: (ltMeta && ltMeta.desc) || t.tableDesc || "",
      game_outcome: t.gameOutcome,
      ws_connected: wsConnected,
      lobby_std_open: openStdCount,
      auto_join_status: autoJoinStatus,
      auto_join_paused: Boolean(autoJoinPausedByTab),
      auto_start_blocked: Boolean(autoStartBlocked),
      hand: t.myHandCodes.slice(),
      legal_moves: legalMoves,
      passed_out: t.passedOut.slice(),
      received: t.received.slice(),
      completed_tricks: t.completedTricks.slice(),
      current_trick: currentTrick,
    };
  }

  function elapsedTenths(t) {
    const dt = Math.floor((Date.now() - (t.turnStartMs || Date.now())) / 100);
    return Math.max(2, Math.min(250, dt));
  }

  function submitAction(t, snap, packet) {
    // Suppress duplicate frames within a turn; explicit turn ends retire its keys.
    const key = JSON.stringify([t.epoch, t.handSerial, t.mySeat, t.promptEpoch, snap.phase,
      ["play", "confirm_ok"].includes(snap.phase) ? t.myHandCodes.length : null]);
    if (t.sentActionKeys.has(key)) return;
    const sent = sendWsInts(packet);
    if (sent) {
      t.sentActionKeys.add(key);
      t.submittedAction = { actionKey: snap.actionKey, packet };
    }
    emitBridgeEvent("action_send", { actionKey: snap.actionKey, sent, packet });
  }

  function executePlay(cardCode) {
    const t = selectActiveTable();
    if (!t || t.mySeat < 0) return;
    const snap = snapshotState();
    if (snap.phase !== "play") return;

    let targetCode = cardCode;
    if (snap.legal_moves.length > 0 && !snap.legal_moves.includes(targetCode)) {
      emitBridgeEvent("illegal_play_fallback", {
        tableId: t.tableId,
        handSerial: t.handSerial,
        requested: cardCode,
        fallback: snap.legal_moves[0],
        legal_moves: snap.legal_moves.slice(),
      });
      targetCode = snap.legal_moves[0];
    }

    let rawFound = null;
    for (const raw of t.myHandRaw) {
      const clean = raw & -5;
      if (decodePlayOkCard(clean) === targetCode) {
        rawFound = clean;
        break;
      }
    }
    if (rawFound === null) return;

    t.busyUntil = Date.now() + 250;
    const wireVal = rawFound + 128 * t.mySeat;
    submitAction(t, snap, [92, t.tableId, 8, 0, wireVal, elapsedTenths(t)]);
  }

  function executePass(cards) {
    const t = selectActiveTable();
    if (!t || t.mySeat < 0 || !Array.isArray(cards) || cards.length !== 3) return;
    const snap = snapshotState();
    if (snap.phase !== "pass") return;

    const wireVals = [];
    const usedIdx = new Set();
    for (const code of cards) {
      for (let i = 0; i < t.myHandRaw.length; i++) {
        if (usedIdx.has(i)) continue;
        const clean = t.myHandRaw[i] & -5;
        if (decodePlayOkCard(clean) === code) {
          usedIdx.add(i);
          wireVals.push(clean + 128 * t.mySeat);
          break;
        }
      }
    }
    if (wireVals.length !== 3) return;

    t.busyUntil = Date.now() + 350;
    submitAction(t, snap, [92, t.tableId, 8, 0, wireVals[0], wireVals[1], wireVals[2], elapsedTenths(t)]);
  }

  function executeConfirmOk() {
    const t = selectActiveTable();
    if (!t || t.mySeat < 0) return;
    const snap = snapshotState();
    if (snap.phase !== "confirm_ok") return;
    t.busyUntil = Date.now() + 250;
    submitAction(t, snap, [92, t.tableId, 8, 2, elapsedTenths(t)]);
  }

  function executeMoonChoice(choice) {
    const t = selectActiveTable();
    if (!t || t.mySeat < 0) return;
    const snap = snapshotState();
    if (snap.phase !== "moon_choice") return;
    if (choice !== -1 && choice !== 1) return;
    const val = choice;
    t.busyUntil = Date.now() + 300;
    submitAction(t, snap, [92, t.tableId, 8, 1, val, elapsedTenths(t)]);
  }

  function executeDealOrNext() {
    const t = selectActiveTable();
    if (!t || t.mySeat < 0 || Date.now() < t.busyUntil) return;
    const inGame = (t.ja & 1) !== 0;
    if (!inGame && autoJoinConfig.enabled) {
      const rating = readMyRatingFromDom();
      if (shouldBlockAutoStart(t, rating)) {
        const now = Date.now();
        lastJoinActionAt = now;
        autoJoinStatus =
          t.matchEndedAt > 0
            ? `Blocked low-EV rematch #${t.tableId} → leaving`
            : `Blocked low-EV start #${t.tableId} → leaving`;
        emitBridgeEvent("auto_start_blocked", {
          tableId: t.tableId,
          isRematch: t.matchEndedAt > 0,
          rating,
        });
        if (!t.leaveAttemptedAt) {
          leaveTable(t.tableId, 45000);
        }
        publishState(true);
        return;
      }
    }
    const snap = snapshotState();
    if (snap.phase !== "deal" && snap.phase !== "hand_over") return;
    t.busyUntil = Date.now() + 400;
    if (!t.startClickedAt) t.startClickedAt = Date.now();
    emitBridgeEvent("ready_send", { tableId: t.tableId, sent: sendWsInts([85, t.tableId]) });
  }

  function publishState(force = false) {
    const snap = snapshotState();
    const sig = JSON.stringify({
      tid: snap.tableId,
      seat: snap.mySeat,
      actionKey: snap.actionKey,
      epoch: snap.tableEpoch,
      history: snap.history_complete,
      p: snap.phase,
      hs: snap.handSerial,
      h: snap.hand,
      lm: snap.legal_moves,
      ct: snap.completed_tricks.length,
      cur: snap.current_trick,
      pd: snap.pass_dir,
      obj: snap.objective,
      moon: snap.allow_moon_minus_26,
      sc: snap.match_scores,
      ts: snap.target_score,
      jr: snap.jack_minus_10,
      mr: snap.my_rating,
      rm: snap.room_name,
      rc: snap.room_count,
      go: snap.game_outcome,
      ws: snap.ws_connected,
      lo: snap.lobby_std_open,
      aj: snap.auto_join_status,
      ajp: snap.auto_join_paused,
      clk: typeof snap.my_time_remaining_ms === "number" ? Math.ceil(snap.my_time_remaining_ms / 1000) : null,
    });
    if (force || sig !== lastSig) {
      lastSig = sig;
      window.postMessage(
        { source: "IRONHEART_PAGE", type: "STATE", payload: snap },
        "*"
      );
    }
  }

  // Intercept WebSocket before hr.js creates its connection
  const NativeWebSocket = window.WebSocket;
  function PatchedWebSocket(url, protocols) {
    const ws =
      protocols !== undefined
        ? new NativeWebSocket(url, protocols)
        : new NativeWebSocket(url);

    const urlStr = String(url || "");
    if (urlStr.includes("/ws/") || urlStr.includes("playok") || urlStr.includes("kurnik")) {
      ws.addEventListener("open", () => {
        if (wsConnectedEver) {
          clearRoomTables();
          currentRoomName = "";
          currentRoomCount = 0;
          roomsList = [];
          playerMeta.clear();
          playerRatings.clear();
        }
        activeWs = ws;
        const wasDisconnected = wsDisconnectedAt > 0;
        const downMs = wasDisconnected ? Date.now() - wsDisconnectedAt : 0;
        wsConnectedEver = true;
        wsDisconnectedAt = 0;
        try {
          if (window.sessionStorage) window.sessionStorage.removeItem(LANDING_AUTOSTART_KEY);
        } catch (_) {}
        if (wasDisconnected) {
          emitBridgeEvent("ws_reconnected", { downMs, tableId: activeTableId });
        }
        syncTabLease();
        publishState(true);
      });
      ws.addEventListener("close", (ev) => {
        if (activeWs === ws) {
          activeWs = null;
          if (!wsDisconnectedAt) wsDisconnectedAt = Date.now();
          emitBridgeEvent("ws_disconnected", {
            code: ev && typeof ev.code === "number" ? ev.code : null,
            reason: ev && ev.reason ? String(ev.reason) : "",
            tableId: activeTableId,
          });
          publishState(true);
        }
      });
      ws.addEventListener("error", () => {
        if (activeWs === ws && ws.readyState !== WebSocket.OPEN && !wsDisconnectedAt) {
          wsDisconnectedAt = Date.now();
        }
        emitBridgeEvent("ws_error", { tableId: activeTableId });
      });
      ws.addEventListener("message", (ev) => {
        if (ws !== activeWs || typeof ev.data !== "string") return;
        wsConnectedEver = true;
        wsDisconnectedAt = 0;
        const lines = ev.data.split("\n");
        for (const line of lines) {
          const trimmed = line.trim();
          if (!trimmed || trimmed[0] !== "{") continue;
          try {
            const obj = JSON.parse(trimmed);
            handlePacket(obj);
          } catch (_) {
            // ignore non-JSON frames
          }
        }
      });
    }
    return ws;
  }
  PatchedWebSocket.prototype = NativeWebSocket.prototype;
  PatchedWebSocket.CONNECTING = NativeWebSocket.CONNECTING;
  PatchedWebSocket.OPEN = NativeWebSocket.OPEN;
  PatchedWebSocket.CLOSING = NativeWebSocket.CLOSING;
  PatchedWebSocket.CLOSED = NativeWebSocket.CLOSED;
  window.WebSocket = PatchedWebSocket;

  // Listen for HUD commands
  window.addEventListener("message", (ev) => {
    if (ev.source !== window || !ev.data || ev.data.source !== "IRONHEART_HUD") return;
    const msg = ev.data;
    if (msg.actionKey !== undefined && msg.actionKey !== snapshotState().actionKey) return;
    if (msg.type === "PLAY_CARD") {
      executePlay(msg.card);
    } else if (msg.type === "PASS_CARDS") {
      executePass(msg.cards);
    } else if (msg.type === "CONFIRM_OK") {
      executeConfirmOk();
    } else if (msg.type === "MOON_CHOICE") {
      executeMoonChoice(msg.choice);
    } else if (msg.type === "DEAL_OR_NEXT") {
      executeDealOrNext();
    } else if (msg.type === "SET_AUTO_JOIN") {
      autoJoinConfig.enabled = Boolean(msg.enabled);
      autoJoinConfig.allowJack = Boolean(msg.allowJack);
      if (autoJoinConfig.enabled) {
        lastJoinActionAt = 0;
        autoJoinTick();
      } else {
        autoJoinStatus = "";
        autoJoinPausedByTab = "";
        syncTabLease();
      }
      publishState(true);
    } else if (msg.type === "JOIN_NOW") {
      lastJoinActionAt = 0;
      const prev = autoJoinConfig.enabled;
      autoJoinConfig.enabled = true;
      autoJoinTick();
      autoJoinConfig.enabled = prev;
      if (!prev && !selectActiveTable()) releaseTabLease();
      publishState(true);
    } else if (msg.type === "FORCE_SYNC") {
      publishState(true);
    }
  });

  window.addEventListener("hashchange", () => publishState(true));
  window.addEventListener("online", () => {
    emitBridgeEvent("network_online", { tableId: activeTableId });
    if (autoJoinConfig.enabled) {
      lastJoinActionAt = 0;
      autoJoinTick();
    }
  });
  window.__IRONHEART_PLAYOK_HELPERS__ = Object.freeze({
    parseClockTextToMs,
    minRatingForTtype,
    estimateWtaMatchEloEv,
  });

  setInterval(() => publishState(false), 350);
  setInterval(() => autoJoinTick(), 2200);
})();
