// IronHeart v4.2 — MAIN-world PlayOK Hearts WebSocket bridge (runs at document_start).
// Strictly observes ONLY server-sent public / human-visible packets (PlayOK never sends opponents' hidden cards).
// Includes full Max-Elo Auto-Join, Auto-Create Standard Rated Table, Auto-Start, and Rematch/Stall Escape.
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
  // PlayOK rating-gate table thresholds (ttype 3..9)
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
          if (reqCount === 0) reqCount = count;
          if (count === 1) {
            singleRules.push({ ruleType, data });
          }
        }
        c += 2 + ruleLen;
      }
    }
    return { reqCount, singleRules };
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
    return true;
  }

  function computeLegalCodesFromW(handRaw, W, mySeat) {
    const { reqCount, singleRules } = parseWRules(W, mySeat);
    if (reqCount !== 1) return { reqCount, legalCodes: [] };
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

  // Lobby + player + table state
  const tables = new Map();
  const lobbyTables = new Map(); // tableId -> LobbyTable
  const playerRatings = new Map(); // username -> rating
  const blockedTables = new Map(); // tableId -> unblockTimestampMs

  let activeTableId = null;
  let currentOpenTableId = null;
  let activeWs = null;
  let wsConnectedEver = false;
  let wsDisconnectedAt = 0;
  let lastRecoveryAt = 0;
  let myUsername = "";
  let myRating = 1200;
  let lastSig = "";
  let autoJoinConfig = { enabled: false, allowJack: false };
  let autoJoinStatus = "";
  let lastJoinActionAt = 0;
  let createdByUsTableId = null;

  const PASS_CYCLE = ["left", "right", "across", "hold"];

  function emitBridgeEvent(event, detail = {}) {
    try {
      window.postMessage(
        {
          source: "IRONHEART_PAGE",
          type: "EVENT",
          payload: { ts: Date.now(), event, ...detail },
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

  function parseLobbyTableEntry(zArr, sArr) {
    if (!Array.isArray(zArr) || zArr.length < 3 || !Array.isArray(sArr) || sArr.length < 1) {
      return null;
    }
    const tableId = zArr[1];
    const rawFlags = zArr[2];
    const ttype = ((rawFlags % 16) + 16) % 16;
    const gtypeMode = Math.floor(rawFlags / 16) % 3;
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
    let ratingSum = 0;
    let ratingCnt = 0;
    for (let i = 0; i < 4; i++) {
      if (seats[i] === 0) {
        openSeats.push(i);
      } else if (seats[i] === 1 || seats[i] === 2) {
        filledCount++;
        const pName = players[i];
        if (pName && playerRatings.has(pName)) {
          ratingSum += playerRatings.get(pName);
          ratingCnt++;
        }
      }
    }
    const isUnrated = gtypeMode === 1 || desc.includes("(x)");
    const isJackMinus10 = /(?:^|,\s*)J(?:\b|$)/.test(desc);
    let targetScore = 100;
    const tm = desc.match(/(?:^|,\s*)(75|100|150)(?:\b|$)/);
    if (tm) targetScore = parseInt(tm[1], 10);
    let timeMin = 10;
    const mm = desc.match(/(\d+)\s*m\b/i);
    if (mm) timeMin = parseInt(mm[1], 10);

    return {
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
      timeMin,
      avgRating: ratingCnt > 0 ? Math.round(ratingSum / ratingCnt) : 1200,
    };
  }

  function upsertLobbyTable(zArr, sArr) {
    const entry = parseLobbyTableEntry(zArr, sArr);
    if (!entry) return null;
    lobbyTables.set(entry.tableId, entry);
    // Also mirror unrated/J/target/players/time metadata onto TableState if open
    const t = tables.get(entry.tableId);
    if (t) {
      t.isUnrated = entry.isUnrated;
      t.lobbyFilled = entry.filledCount;
      t.lobbyOpenSeats = entry.openSeats.slice();
      t.players = entry.players.slice();
      t.timeMin = entry.timeMin;
      t.tableDesc = entry.desc;
    }
    return entry;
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
        targetScore: lt ? lt.targetScore : 100,
        jackMinus10: lt ? lt.isJackMinus10 : false,
        isUnrated: lt ? lt.isUnrated : false,
        lobbyFilled: lt ? lt.filledCount : 0,
        lobbyOpenSeats: lt ? lt.openSeats.slice() : [],
        players: lt ? lt.players.slice() : ["", "", "", ""],
        timeMin: lt ? lt.timeMin : null,
        tableDesc: lt ? lt.desc : "",
        scores: [0, 0, 0, 0],
        handSerial: 0,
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
        trickSweepUntil: 0,
        busyUntil: 0,
        joinedAt: now,
        lastActivityAt: now,
        wasInGame: false,
        matchEndedAt: 0,
        startClickedAt: 0,
        leaveAttemptedAt: 0,
        optionsConfigured: false,
      };
      tables.set(tableId, t);
    }
    return t;
  }

  function resetHandState(t) {
    t.handSerial += 1;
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
      } else {
        t.expectedLeader = decoded[0].seat;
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

    // 25 (Xb): single player rating update [25, flags, ...stats], s = [username]
    if (op === 25 && b.length >= 3 && s.length >= 1) {
      const uname = String(s[0] || "");
      const maybeRating = b[2];
      if (uname && maybeRating >= 500 && maybeRating <= 3500) {
        playerRatings.set(uname, maybeRating);
        if (uname === myUsername) myRating = maybeRating;
      }
      return;
    }

    // 27 (ac): bulk player list [27, intStride, strExtra, ...ints], s = [name, ...]
    if (op === 27 && b.length >= 3) {
      const d = b[1];
      const e = b[2];
      let g = 3;
      let h = 0;
      while (d > 0 && g + d <= b.length && h + 1 + e <= s.length) {
        const uname = String(s[h] || "");
        if (uname && d >= 2) {
          // rating is typically second int when rating col is enabled
          const rVal = b[g + 1];
          if (rVal >= 500 && rVal <= 3500) {
            playerRatings.set(uname, rVal);
            if (uname === myUsername) myRating = rVal;
          }
        }
        g += d;
        h += 1 + e;
      }
      return;
    }

    // 71 (Mb): initial bulk lobby table list
    if (op === 71 && b.length >= 3) {
      lobbyTables.clear();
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
      publishState(false);
      return;
    }

    // 70 (Nb): single lobby table add/update
    if (op === 70 && b.length >= 3 && s.length >= 1) {
      upsertLobbyTable(b, s);
      publishState(false);
      return;
    }

    // 72 (Rb): lobby table removed
    if (op === 72 && b.length >= 2) {
      lobbyTables.delete(b[1]);
      publishState(false);
      return;
    }

    // 73 (Kb): table opened by server for us
    if (op === 73 && b.length >= 2) {
      const tid = b[1];
      currentOpenTableId = tid;
      activeTableId = tid;
      if (b.length >= 3 && s.length >= 1) {
        upsertLobbyTable(b, s);
      }
      const t = getOrCreateTable(tid);
      t.joinedAt = Date.now();
      t.startClickedAt = 0;
      publishState(false);
      return;
    }

    // 74 (Lb): table closed by server
    if (op === 74 && b.length >= 2) {
      const tid = b[1];
      if (currentOpenTableId === tid) currentOpenTableId = null;
      if (activeTableId === tid) activeTableId = null;
      tables.delete(tid);
      publishState(false);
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
        if (!prevInGame) {
          t.lastPassDir = null;
          t.lastPassHandSerial = 0;
          t.unknownPassLoggedSerial = -1;
        }
        t.wasInGame = true;
        t.matchEndedAt = 0;
        t.startClickedAt = 0;
        t.leaveAttemptedAt = 0;
      } else if (prevInGame && !nowInGame) {
        // Match just ended!
        t.matchEndedAt = Date.now();
        t.startClickedAt = 0;
      }

      if (t.mySeat >= 0) {
        activeTableId = tableId;
        currentOpenTableId = tableId;
      } else if (activeTableId === tableId && prevSeat >= 0) {
        resetHandState(t);
        t.myHandRaw = [];
        t.myHandCodes = [];
      }
      if (prevSeat !== t.mySeat && t.mySeat >= 0) {
        resetHandState(t);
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
        } else if (key === "jr") {
          t.jackMinus10 = val !== 0;
        } else if (key === "gtype") {
          t.isUnrated = val === 0;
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

      const numAttrs = b[3 + b[2]];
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
            }
          }
          rowStart += numAttrs;
          seatIdx++;
        }
      }

      if (b[2] > 0) t.activeSeat = b[3];
      if (b[2] > 1) {
        t.gameOutcome = b[4];
        if (t.gameOutcome !== 8 && t.matchEndedAt === 0 && t.wasInGame) {
          t.matchEndedAt = Date.now();
        }
      }

      // Collect all TLV fields first so Trick 13 cards (`tag === 11`) belonging to
      // the previous hand are processed BEFORE `resetHandState(t)` runs for a new
      // 13-card deal (`tag === 13`), preventing Trick 13 from leaking into Trick 1.
      const end = 3 + b[2];
      let idx = 5;
      let obCards = null;
      let myHandUpdate = null;
      const tag14Events = [];

      while (idx < end) {
        const tag = b[idx];
        if (tag === 1 || tag === 2) {
          const step = tag === 2 ? 4 : 3;
          if (idx + step > end) break;
          idx += step;
        } else if (tag === 3 || tag === 5) {
          if (idx + 2 > end) break;
          idx += 2;
        } else if (tag === 10) {
          if (idx + 3 > end) break;
          idx += 3;
        } else if (tag === 11) {
          if (idx + 2 > end) break;
          const cnt = b[idx + 1];
          if (idx + 2 + cnt > end) break;
          obCards = b.slice(idx + 2, idx + 2 + cnt);
          idx += 2 + cnt;
        } else if (tag === 12 || tag === 15) {
          if (idx + 2 > end) break;
          const cnt = b[idx + 1];
          if (idx + 2 + cnt > end) break;
          idx += 2 + cnt;
        } else if (tag === 13) {
          if (idx + 4 > end) break;
          const seat = b[idx + 1];
          const visCnt = b[idx + 3];
          if (idx + 4 + visCnt > end) break;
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
            if (idx + 4 + totalLen > end) break;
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

      const isNewDeal =
        myHandUpdate !== null &&
        myHandUpdate.codes.length === 13 &&
        (t.completedTricks.length > 0 ||
          t.seenPlayedCodes.size > 0 ||
          (t.prevHandLen > 0 && t.prevHandLen < 13));

      if (isNewDeal) {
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
        t.prevHandLen = myHandUpdate.codes.length;
        t.myHandRaw = myHandUpdate.rawCards;
        t.myHandCodes = myHandUpdate.codes;
        sawHand13 = true;
      }

      for (const ev14 of tag14Events) {
        t.pc = 0;
        if (ev14.subType === 0) {
          t.fb = 0;
          t.pc = ev14.pc;
          t.W = ev14.W;
          t.turnStartMs = Date.now();
          if (t.mySeat >= 0 && t.completedTricks.length === 0) {
            const { reqCount } = parseWRules(t.W, t.mySeat);
            if (reqCount === 3) {
              const inferred = inferPassDirFromPc(t);
              if (inferred) {
                t.passDir = inferred;
                t.lastPassDir = inferred;
                t.lastPassHandSerial = t.handSerial;
              }
            }
          }
        } else if (ev14.subType === 1) {
          t.fb = 1;
          t.W = [];
          t.turnStartMs = Date.now();
        } else if (ev14.subType === 2) {
          t.fb = 2;
          t.pc = ev14.pc;
          t.W = [];
          t.turnStartMs = Date.now();
        } else if (ev14.subType === 1978) {
          t.fb = -1;
          t.W = [];
          t.trickSweepUntil = Date.now() + 650;
        }
      }

      if (obCards && obCards.length > 0) {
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

      if (t.trickSweepUntil > Date.now()) {
        const wait = t.trickSweepUntil - Date.now() + 40;
        setTimeout(() => publishState(false), wait);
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

  function configureHostTableForMaxElo(t) {
    if (!t) return;
    // Standard Hearts (jr=0), Rated (gtype=1), 75pt fast Elo grind (nop=75)
    if (!autoJoinConfig.allowJack) {
      sendWsOption(t.tableId, "jr", 0);
    }
    sendWsOption(t.tableId, "gtype", 1);
    sendWsOption(t.tableId, "nop", 75);
    const rating = readMyRatingFromDom();
    // Keep public below 1400 for fast fills; 1200+ once >=1400 to avoid weak Elo drag
    const targetTtype = rating >= 1550 ? 4 : rating >= 1380 ? 3 : 0;
    sendWsOption(t.tableId, "ttype", targetTtype);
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
    if (lt.ttype >= 3 && lt.ttype <= 9) {
      const minR = TTYPE_MIN_RATING[lt.ttype] || 99999;
      if (rating < minR) return false;
    }
    return true;
  }

  function scoreLobbyTableForMaxElo(lt, rating) {
    let score = 0;
    // Strongly prefer 3/4 tables (instant start!) > 2/4 > 1/4
    score += lt.filledCount * 1000;
    // Prefer higher-rated opponents (higher Elo gain per win!)
    score += Math.min(600, Math.max(-200, (lt.avgRating - rating) * 0.8 + 200));
    if (lt.ttype >= 3) score += 220 + (lt.ttype - 3) * 60;
    // Prefer 75pt / 100pt over slow 150pt
    if (lt.targetScore === 75) score += 160;
    else if (lt.targetScore === 100) score += 120;
    // Prefer 7m / 10m over 15m / 30m
    if (lt.timeMin <= 7) score += 60;
    else if (lt.timeMin <= 10) score += 40;
    // Slight preference for pure standard Hearts even if allowJack is enabled
    if (!lt.isJackMinus10) score += 300;
    return score;
  }

  function findBestJoinableTable(allowJack, minFilled = 1, excludeTableId = null) {
    const rating = readMyRatingFromDom();
    let best = null;
    let bestScore = -Infinity;
    for (const lt of lobbyTables.values()) {
      if (lt.tableId === excludeTableId) continue;
      if (lt.filledCount < minFilled) continue;
      if (!isTableEligible(lt, allowJack, rating)) continue;
      const sc = scoreLobbyTableForMaxElo(lt, rating);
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

  const recentLeaveAttempts = new Map(); // tableId -> firstLeaveAttemptTs

  function recoverToLobby(reason, detail = {}) {
    const now = Date.now();
    if (now - lastRecoveryAt < 30000) return;
    lastRecoveryAt = now;
    autoJoinStatus = `Recovering (${reason})…`;
    emitBridgeEvent("watchdog_recovery", { reason, ...detail });
    publishState(true);
    setTimeout(() => {
      try {
        const cleanUrl = `${window.location.origin}${window.location.pathname}`;
        if (window.location.hash) {
          window.location.href = cleanUrl;
        } else {
          window.location.reload();
        }
      } catch (_) {
        // ignore in non-browser env
      }
    }, 450);
  }

  function leaveTable(tableId, cooldownMs = 35000) {
    if (!tableId) return;
    const now = Date.now();
    if (!recentLeaveAttempts.has(tableId)) {
      recentLeaveAttempts.set(tableId, now);
    }
    blockedTables.set(tableId, now + cooldownMs);
    sendWsInts([73, tableId]);
    if (currentOpenTableId === tableId) currentOpenTableId = null;
    if (activeTableId === tableId) activeTableId = null;
    tables.delete(tableId);
    // Also click PlayOK's close-table button ("X") if currently visible so UI returns cleanly to lobby
    try {
      const closeBtn = Array.from(document.querySelectorAll("button")).find(
        (b) => b.textContent && b.textContent.trim() === "X" && b.offsetParent !== null
      );
      if (closeBtn) closeBtn.click();
    } catch (_) {
      // ignore
    }
  }

  function autoJoinTick() {
    if (!autoJoinConfig.enabled) {
      autoJoinStatus = "";
      return;
    }

    const now = Date.now();

    // Watchdog 0: WebSocket closed / dropped unexpectedly (e.g. post-abandonment kick or network drop)
    if (!activeWs || activeWs.readyState !== WebSocket.OPEN) {
      if (wsConnectedEver) {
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
      }
      return;
    }

    if (now - lastJoinActionAt < 1800) return;

    const t = selectActiveTable();
    const rating = readMyRatingFromDom();

    // Case 1: Active game in progress — NEVER disturb unless table is truly dead/post-abandonment stuck!
    if (t && t.mySeat >= 0 && (t.ja & 1) !== 0) {
      // Watchdog 1a: Terminal gameOutcome reported (e.g. abandonment/finish) but table stayed stuck > 45s
      if (t.gameOutcome !== 8 && t.matchEndedAt > 0 && now - t.matchEndedAt > 45000) {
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
      // Watchdog 1b: Completely silent/frozen table in-game for > 180s (beyond PlayOK turn timeout)
      const silentMs = now - (t.lastActivityAt || t.joinedAt || now);
      if (silentMs > 180000) {
        autoJoinStatus = `Frozen table #${t.tableId} (${Math.round(silentMs / 1000)}s) → recovering`;
        lastJoinActionAt = now;
        emitBridgeEvent("watchdog_recovery", {
          reason: "frozen_table_in_game",
          tableId: t.tableId,
          silentMs,
        });
        leaveTable(t.tableId, 45000);
        publishState(true);
        return;
      }
      autoJoinStatus = `Playing #${t.tableId} (Elo ${rating})`;
      return;
    }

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

      // 2b. All 4 seats ready -> click Start!
      if (canClickStart) {
        t.startClickedAt = now;
        lastJoinActionAt = now;
        autoJoinStatus = `Starting #${t.tableId}…`;
        sendWsInts([85, t.tableId]);
        publishState(false);
        return;
      }

      // 2c. Post-match rematch timeout: if match ended and others didn't restart within 12s -> leave & find fresh game!
      if (t.matchEndedAt > 0 && now - t.matchEndedAt > 12000) {
        autoJoinStatus = `Rematch stalled #${t.tableId} → next table`;
        lastJoinActionAt = now;
        leaveTable(t.tableId, 30000);
        publishState(false);
        return;
      }

      // 2d. Clicked start, waiting on others > 15s -> leave & find fresh game!
      if (alreadyClickedStart && t.startClickedAt > 0 && now - t.startClickedAt > 15000) {
        autoJoinStatus = `Start stalled #${t.tableId} → next table`;
        lastJoinActionAt = now;
        leaveTable(t.tableId, 30000);
        publishState(false);
        return;
      }

      // 2e. Waiting for seats to fill: if a BETTER table (more players!) opened in lobby, hop to it!
      const ltSelf = lobbyTables.get(t.tableId);
      const myFilled = ltSelf ? ltSelf.filledCount : 1;
      const waitedMs = now - (t.joinedAt || now);
      if (waitedMs > 6000 && myFilled < 4) {
        const better = findBestJoinableTable(autoJoinConfig.allowJack, myFilled + 1, t.tableId);
        if (better) {
          autoJoinStatus = `Hopping #${t.tableId} (${myFilled}/4) → #${better.tableId} (${better.filledCount}/4)`;
          lastJoinActionAt = now;
          leaveTable(t.tableId, 25000);
          setTimeout(() => {
            sendWsInts([72, better.tableId, 1]);
          }, 500);
          publishState(false);
          return;
        }
      }

      // 2f. Alone at table > 45s -> refresh / check lobby (or leave ghost table after 120s)
      if (myFilled <= 1 && waitedMs > 45000) {
        const anyTable = findBestJoinableTable(autoJoinConfig.allowJack, 1, t.tableId);
        if (anyTable) {
          autoJoinStatus = `Leaving empty #${t.tableId} → #${anyTable.tableId}`;
          lastJoinActionAt = now;
          leaveTable(t.tableId, 30000);
          setTimeout(() => {
            sendWsInts([72, anyTable.tableId, 1]);
          }, 500);
          publishState(false);
          return;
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

      autoJoinStatus = `Seated #${t.tableId} (${myFilled}/4) · Elo ${rating}`;
      return;
    }

    // Case 3: Spectating an open table (mySeat === -1)
    if (t && t.mySeat === -1) {
      const lt = lobbyTables.get(t.tableId);
      if (lt && isTableEligible(lt, autoJoinConfig.allowJack, rating) && lt.openSeats.length > 0) {
        lastJoinActionAt = now;
        autoJoinStatus = `Sitting at #${t.tableId}…`;
        sendWsInts([83, t.tableId, lt.openSeats[0]]);
        publishState(false);
        return;
      }
      // Spectating full or wrong-rule table -> close it so we can join a real game
      lastJoinActionAt = now;
      autoJoinStatus = `Leaving #${t.tableId}…`;
      leaveTable(t.tableId, 35000);
      publishState(false);
      return;
    }

    // Case 4: In lobby (no open table) -> join best standard rated table, or create one!
    const best = findBestJoinableTable(autoJoinConfig.allowJack, 1, null);
    if (best) {
      lastJoinActionAt = now;
      createdByUsTableId = null;
      autoJoinStatus = `Joining #${best.tableId} (${best.filledCount}/4 · ${best.desc})`;
      sendWsInts([72, best.tableId, 1]);
      publishState(false);
      return;
    }

    // No open standard rated table with players -> create our own public standard rated table!
    if (lobbyTables.size > 0) {
      lastJoinActionAt = now;
      autoJoinStatus = `Creating standard rated table…`;
      sendWsInts([71]);
      // Mark next opened table as ours so host config runs
      setTimeout(() => {
        if (currentOpenTableId !== null) createdByUsTableId = currentOpenTableId;
      }, 600);
      publishState(false);
    }
  }

  function selectActiveTable() {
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

  function snapshotState() {
    const rating = readMyRatingFromDom();
    const openStdCount = countOpenStandardRatedTables();
    const wsConnected = Boolean(activeWs && activeWs.readyState === WebSocket.OPEN);
    const t = selectActiveTable();
    if (!t || t.mySeat < 0) {
      return {
        site: "playok",
        phase: "lobby",
        handSerial: 0,
        pass_dir: "hold",
        objective: "playok_pairwise",
        allow_moon_minus_26: true,
        match_scores: [0, 0, 0, 0],
        target_score: 100,
        jack_minus_10: false,
        my_username: myUsername || "",
        my_rating: rating,
        opponents: [],
        time_control_min: null,
        table_desc: "",
        game_outcome: 8,
        ws_connected: wsConnected,
        lobby_std_open: openStdCount,
        auto_join_status: autoJoinStatus,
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
      inGame &&
      (t.ja & 4) === 0 &&
      (t.ja & 8) === 0 &&
      t.activeSeat === t.mySeat &&
      t.activeSeat !== -1;

    const canClickStart =
      isSeated && (t.ja & 8) !== 0 && (t.Ka & 8) === 0 && (t.ja & 16) === 0;

    const now = Date.now();
    const sweeping = now < t.trickSweepUntil;

    let phase = "waiting";
    let legalMoves = [];

    if (!inGame) {
      phase = canClickStart ? "deal" : "waiting_table";
    } else if (canClickStart) {
      phase = "hand_over";
    } else if (isMyTurn && !sweeping) {
      if (t.fb === 1) {
        phase = "moon_choice";
      } else if (t.fb === 2) {
        phase = "confirm_ok";
      } else if (t.fb === 0) {
        const { reqCount, legalCodes } = computeLegalCodesFromW(t.myHandRaw, t.W, t.mySeat);
        if (reqCount === 3 && t.myHandCodes.length === 13) {
          phase = "pass";
          resolvePassDirForPassPhase(t, true);
          if (!t.prePassHand) {
            t.prePassHand = t.myHandCodes.slice();
          }
        } else if (reqCount === 1 && t.myHandCodes.length > 0) {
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
    const opponents = [];
    for (let rel = 1; rel <= 3; rel++) {
      const abs = (t.mySeat + rel) & 3;
      const uname = seatNames[abs] || "";
      opponents.push({
        seat: rel,
        username: uname,
        rating: uname && playerRatings.has(uname) ? playerRatings.get(uname) : null,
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
      if (cards.length > 0 && cards.length < 4) {
        currentTrick = { leader: t.expectedLeader, cards };
      }
    }

    return {
      site: "playok",
      tableId: t.tableId,
      mySeat: t.mySeat,
      phase,
      handSerial: t.handSerial,
      pass_dir: t.passDir,
      objective: "playok_pairwise",
      allow_moon_minus_26: true,
      match_scores: matchScores,
      target_score: t.targetScore || 100,
      jack_minus_10: Boolean(t.jackMinus10),
      my_username: myUsername || "",
      my_rating: rating,
      opponents,
      time_control_min: (ltMeta && ltMeta.timeMin) || t.timeMin || null,
      table_desc: (ltMeta && ltMeta.desc) || t.tableDesc || "",
      game_outcome: t.gameOutcome,
      ws_connected: wsConnected,
      lobby_std_open: openStdCount,
      auto_join_status: autoJoinStatus,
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

  function executePlay(cardCode) {
    const t = selectActiveTable();
    if (!t || t.mySeat < 0 || Date.now() < t.busyUntil) return;
    const snap = snapshotState();
    if (snap.phase !== "play") return;

    let targetCode = cardCode;
    if (snap.legal_moves.length > 0 && !snap.legal_moves.includes(targetCode)) {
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
    sendWsInts([92, t.tableId, 8, 0, wireVal, elapsedTenths(t)]);
  }

  function executePass(cards) {
    const t = selectActiveTable();
    if (!t || t.mySeat < 0 || !Array.isArray(cards) || cards.length !== 3) return;
    if (Date.now() < t.busyUntil) return;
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
    sendWsInts([92, t.tableId, 8, 0, wireVals[0], wireVals[1], wireVals[2], elapsedTenths(t)]);
  }

  function executeConfirmOk() {
    const t = selectActiveTable();
    if (!t || t.mySeat < 0 || Date.now() < t.busyUntil) return;
    const snap = snapshotState();
    if (snap.phase !== "confirm_ok") return;
    t.busyUntil = Date.now() + 250;
    sendWsInts([92, t.tableId, 8, 2, elapsedTenths(t)]);
  }

  function executeMoonChoice(choice) {
    const t = selectActiveTable();
    if (!t || t.mySeat < 0 || Date.now() < t.busyUntil) return;
    const snap = snapshotState();
    if (snap.phase !== "moon_choice") return;
    const val = choice === -1 ? -1 : 1;
    t.busyUntil = Date.now() + 300;
    sendWsInts([92, t.tableId, 8, 1, val, elapsedTenths(t)]);
  }

  function executeDealOrNext() {
    const t = selectActiveTable();
    if (!t || t.mySeat < 0 || Date.now() < t.busyUntil) return;
    const snap = snapshotState();
    if (snap.phase !== "deal" && snap.phase !== "hand_over") return;
    t.busyUntil = Date.now() + 400;
    t.startClickedAt = Date.now();
    sendWsInts([85, t.tableId]);
  }

  function publishState(force = false) {
    const snap = snapshotState();
    const sig = JSON.stringify({
      tid: snap.tableId,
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
      go: snap.game_outcome,
      ws: snap.ws_connected,
      lo: snap.lobby_std_open,
      aj: snap.auto_join_status,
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
        activeWs = ws;
        const wasDisconnected = wsDisconnectedAt > 0;
        const downMs = wasDisconnected ? Date.now() - wsDisconnectedAt : 0;
        wsConnectedEver = true;
        wsDisconnectedAt = 0;
        if (wasDisconnected) {
          emitBridgeEvent("ws_reconnected", { downMs, tableId: activeTableId });
          publishState(true);
        }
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
        emitBridgeEvent("ws_error", { tableId: activeTableId });
      });
      ws.addEventListener("message", (ev) => {
        if (typeof ev.data !== "string") return;
        activeWs = ws;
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
      }
      publishState(true);
    } else if (msg.type === "JOIN_NOW") {
      lastJoinActionAt = 0;
      const prev = autoJoinConfig.enabled;
      autoJoinConfig.enabled = true;
      autoJoinTick();
      autoJoinConfig.enabled = prev;
      publishState(true);
    } else if (msg.type === "FORCE_SYNC") {
      publishState(true);
    }
  });

  window.addEventListener("hashchange", () => publishState(true));
  setInterval(() => publishState(false), 350);
  setInterval(() => autoJoinTick(), 2200);
})();
