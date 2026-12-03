// IronHeart v4.1 — MAIN-world PlayOK Hearts WebSocket bridge (runs at document_start).
// Strictly observes ONLY server-sent public / human-visible packets (PlayOK never sends opponents' hidden cards).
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
      const clean = raw & -5; // strip local selection bit 4
      const code = decodePlayOkCard(clean);
      if (!code) continue;
      if (singleRules.length === 0 || singleRules.some((rule) => cardMatchesSingleRule(clean, rule))) {
        legalCodes.push(code);
      }
    }
    return { reqCount, legalCodes };
  }

  // Per-table state map (PlayOK allows multiple table tabs over one WebSocket)
  const tables = new Map();
  let activeTableId = null;
  let activeWs = null;
  let lastSig = "";

  function getOrCreateTable(tableId) {
    let t = tables.get(tableId);
    if (!t) {
      t = {
        tableId,
        Ka: 0,
        ja: 0,
        mySeat: -1,
        activeSeat: -1,
        gameOutcome: 8,
        targetScore: 100,
        jackMinus10: false,
        scores: [0, 0, 0, 0],
        handSerial: 0,
        passDir: "hold",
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
        turnStartMs: Date.now(),
        trickSweepUntil: 0,
        busyUntil: 0,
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

  function ingestTableTrickCards(t, obArr) {
    if (!Array.isArray(obArr) || obArr.length === 0 || t.mySeat < 0) return;

    const decoded = [];
    for (const val of obArr) {
      const absSeat = Math.floor(val / 128);
      const raw = val % 128;
      const code = decodePlayOkCard(raw);
      if (code && absSeat >= 0 && absSeat < 4) {
        decoded.push({ seat: toRelSeat(t, absSeat), code });
      }
    }
    if (decoded.length === 0) return;

    const newlyPlayed = decoded.filter((x) => !t.seenPlayedCodes.has(x.code));
    if (newlyPlayed.length === 0) return;

    // Derive trick leader on trick 0 via 2C or first observed card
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
    if (!pkt || !Array.isArray(pkt.i) || pkt.i.length < 2) return;
    const b = pkt.i;
    const s = Array.isArray(pkt.s) ? pkt.s : [];
    const op = b[0];

    if (op === 88) {
      // [88, tableId, Ka, ja, mySeat]
      if (b.length < 5) return;
      const tableId = b[1];
      const t = getOrCreateTable(tableId);
      const prevSeat = t.mySeat;
      t.Ka = b[2];
      t.ja = b[3];
      t.mySeat = b[4];
      if (t.mySeat >= 0) {
        activeTableId = tableId;
      } else if (activeTableId === tableId && prevSeat >= 0) {
        // Stood up from table
        resetHandState(t);
        t.myHandRaw = [];
        t.myHandCodes = [];
      }
      if (prevSeat !== t.mySeat && t.mySeat >= 0) {
        resetHandState(t);
      }
      publishState(false);
      return;
    }

    if (op === 89) {
      // Table options: [89, tableId, ...vals], s = [...keys]
      const tableId = b[1];
      const t = getOrCreateTable(tableId);
      for (let d = 0; d < b.length - 2 && d < s.length; d++) {
        const key = s[d];
        const val = parseInt(b[d + 2], 10);
        if (key === "nop" && val > 0) {
          t.targetScore = val;
        } else if (key === "jr") {
          t.jackMinus10 = val !== 0;
        }
      }
      publishState(false);
      return;
    }

    if (op === 90) {
      // Main game state update
      if (b.length < 4 || b.length < b[2] + 4) return;
      const tableId = b[1];
      const t = getOrCreateTable(tableId);
      if (t.mySeat >= 0) activeTableId = tableId;

      // 1. Parse player attributes (scores: attrId === 1)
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
      if (b[2] > 1) t.gameOutcome = b[4];

      // 2. Parse sub-packets from index 5 to end = 3 + b[2]
      const end = 3 + b[2];
      let idx = 5;
      let obCards = null;
      let sawHand13 = false;
      let sawAction14 = false;

      while (idx < end) {
        const tag = b[idx];
        if (tag === 1 || tag === 2) {
          const step = tag === 2 ? 4 : 3;
          if (idx + step > end) break;
          idx += step;
        } else if (tag === 3) {
          if (idx + 2 > end) break;
          idx += 2;
        } else if (tag === 5) {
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
        } else if (tag === 12) {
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
            // Detect fresh deal: hand returned to 13 after tricks were played or hand size jumped up
            if (
              codes.length === 13 &&
              (t.completedTricks.length > 0 ||
                t.seenPlayedCodes.size > 0 ||
                (t.prevHandLen > 0 && t.prevHandLen < 13))
            ) {
              resetHandState(t);
            }
            t.prevHandLen = codes.length;
            t.myHandRaw = rawCards;
            t.myHandCodes = codes;
            sawHand13 = true;
          }
          idx += 4 + visCnt;
        } else if (tag === 15) {
          if (idx + 2 > end) break;
          const cnt = b[idx + 1];
          if (idx + 2 + cnt > end) break;
          idx += 2 + cnt;
        } else if (tag === 14) {
          if (idx + 2 > end) break;
          const subType = b[idx + 1];
          sawAction14 = true;
          t.pc = 0;
          if (subType === 0) {
            if (idx + 5 > end) break;
            const totalLen = b[idx + 4];
            if (idx + 4 + totalLen > end) break;
            t.fb = 0;
            t.pc = b[idx + 2];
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
            t.W = b.slice(wStart, e);
            t.turnStartMs = Date.now();
            idx += 4 + totalLen;
          } else if (subType === 1) {
            if (idx + 4 > end) break;
            t.fb = 1;
            t.W = [];
            t.turnStartMs = Date.now();
            idx += 4;
          } else if (subType === 2) {
            if (idx + 4 > end) break;
            t.fb = 2;
            t.pc = b[idx + 2];
            t.W = [];
            t.turnStartMs = Date.now();
            idx += 4;
          } else if (subType === 1978) {
            t.fb = -1;
            t.W = [];
            t.trickSweepUntil = Date.now() + 650;
            idx += 2;
          } else {
            break;
          }
        } else {
          // Unknown sub-opcode: stop safely
          break;
        }
      }

      // 3. Process table trick cards (if any arrived in this packet)
      if (obCards && obCards.length > 0) {
        ingestTableTrickCards(t, obCards);
      }

      // 4. If we just finished passing and received our post-pass 13-card hand,
      // capture exact passedOut & received before Trick 1 plays.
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

      // Schedule a follow-up publish after trick sweep animation finishes
      if (t.trickSweepUntil > Date.now()) {
        const wait = t.trickSweepUntil - Date.now() + 40;
        setTimeout(() => publishState(false), wait);
      }

      if (sawAction14 || sawHand13 || obCards) {
        publishState(false);
      } else {
        publishState(false);
      }
    }
  }

  function selectActiveTable() {
    // Prefer table matching URL hash (#123) if we are seated there
    const hashMatch = (window.location.hash || "").match(/^#(\d+)/);
    if (hashMatch) {
      const hid = parseInt(hashMatch[1], 10);
      const ht = tables.get(hid);
      if (ht) return ht;
    }
    if (activeTableId !== null && tables.has(activeTableId)) {
      return tables.get(activeTableId);
    }
    for (const t of tables.values()) {
      if (t.mySeat >= 0) return t;
    }
    return null;
  }

  function snapshotState() {
    const t = selectActiveTable();
    if (!t || t.mySeat < 0) {
      return {
        site: "playok",
        phase: "lobby",
        handSerial: 0,
        pass_dir: "hold",
        match_scores: [0, 0, 0, 0],
        target_score: 100,
        jack_minus_10: false,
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
    // PlayOK exact He(a) active-turn condition:
    const isMyTurn =
      inGame &&
      (t.ja & 4) === 0 &&
      (t.ja & 8) === 0 &&
      t.activeSeat === t.mySeat &&
      t.activeSeat !== -1;

    // PlayOK exact Start button condition (a.qd):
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
          // pc = 2..5 encodes target player #(pc-1), i.e., absSeat = pc - 2
          if (t.pc >= 2 && t.pc <= 5) {
            const targetAbs = t.pc - 2;
            const delta = (targetAbs - t.mySeat + 4) % 4;
            t.passDir = delta === 1 ? "left" : delta === 2 ? "across" : delta === 3 ? "right" : "left";
          } else if (t.passDir === "hold") {
            t.passDir = "left";
          }
          if (!t.prePassHand) {
            t.prePassHand = t.myHandCodes.slice();
          }
        } else if (reqCount === 1 && t.myHandCodes.length > 0) {
          phase = "play";
          legalMoves = legalCodes;
          // Capture passed_out / received if we just started trick 0 after passing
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

    // Build relative match_scores [me, left, top, right]
    const matchScores = [
      t.scores[t.mySeat] || 0,
      t.scores[(t.mySeat + 1) & 3] || 0,
      t.scores[(t.mySeat + 2) & 3] || 0,
      t.scores[(t.mySeat + 3) & 3] || 0,
    ];

    // Build ordered current trick (relative seats)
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
      match_scores: matchScores,
      target_score: t.targetScore || 100,
      jack_minus_10: Boolean(t.jackMinus10),
      hand: t.myHandCodes.slice(),
      legal_moves: legalMoves,
      passed_out: t.passedOut.slice(),
      received: t.received.slice(),
      completed_tricks: t.completedTricks.slice(),
      current_trick: currentTrick,
    };
  }

  function sendWsInts(ints) {
    if (!activeWs || activeWs.readyState !== WebSocket.OPEN) return false;
    try {
      activeWs.send('{"i":[' + ints.join(",") + "]}");
      return true;
    } catch (_) {
      return false;
    }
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

    // Validate against PlayOK W legal list if present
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
    // PlayOK: -1 => -26 to self, +1 => +26 to opponents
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
      sc: snap.match_scores,
      ts: snap.target_score,
      jr: snap.jack_minus_10,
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
      ws.addEventListener("close", () => {
        if (activeWs === ws) activeWs = null;
      });
      ws.addEventListener("message", (ev) => {
        if (typeof ev.data !== "string") return;
        activeWs = ws;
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
    } else if (msg.type === "FORCE_SYNC") {
      publishState(true);
    }
  });

  window.addEventListener("hashchange", () => publishState(true));
  setInterval(() => publishState(false), 350);
})();
