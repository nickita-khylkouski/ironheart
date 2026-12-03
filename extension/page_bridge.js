// IronHeart v4.1 — MAIN-world CardGames.io Hearts DOM bridge.
// Strictly observes ONLY public / human-visible information (never reads opponents' hidden hands).
(() => {
  if (window.__IRONHEART_BRIDGE_LOADED__) return;
  window.__IRONHEART_BRIDGE_LOADED__ = true;

  const SEAT_ID_TO_IDX = {
    "bottom-player": 0,
    "left-player": 1,
    "top-player": 2,
    "right-player": 3,
  };

  const RANK_VALUE = {
    "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8,
    "9": 9, "T": 10, "J": 11, "Q": 12, "K": 13, "A": 14,
  };

  function rankNumToChar(n) {
    if (n === 1 || n === 14) return "A";
    if (n === 13) return "K";
    if (n === 12) return "Q";
    if (n === 11) return "J";
    if (n === 10) return "T";
    if (n >= 2 && n <= 9) return String(n);
    return null;
  }

  function cardCodeFromElement(el) {
    if (el && el.card && el.card.suit && el.card.rank != null) {
      const s = String(el.card.suit).toUpperCase();
      const r = rankNumToChar(Number(el.card.rank));
      if (r && (s === "C" || s === "D" || s === "S" || s === "H")) {
        return r + s;
      }
    }
    const cls = el && el.className ? String(el.className) : "";
    const m = cls.match(/(?:^|\s)([cdsh])(\d{1,2})(?:\s|$)/i);
    if (m) {
      const s = m[1].toUpperCase();
      const r = rankNumToChar(parseInt(m[2], 10));
      if (r) return r + s;
    }
    return null;
  }

  function seatFromPlayedBy(cardObj) {
    if (!cardObj || !cardObj.playedBy) return null;
    const pb = cardObj.playedBy;
    if (pb.id && Object.prototype.hasOwnProperty.call(SEAT_ID_TO_IDX, pb.id)) {
      return SEAT_ID_TO_IDX[pb.id];
    }
    const pos = pb.position ? String(pb.position).toLowerCase() : "";
    if (pos === "bottom") return 0;
    if (pos === "left") return 1;
    if (pos === "top") return 2;
    if (pos === "right") return 3;
    return null;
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

  function isVisible(el) {
    if (!el) return false;
    const st = window.getComputedStyle(el);
    if (st.display === "none" || st.visibility === "hidden" || parseFloat(st.opacity) === 0) {
      return false;
    }
    const rect = el.getBoundingClientRect();
    return rect.width > 0 && rect.height > 0;
  }

  function readMatchScores() {
    const ids = [
      "bottom-inline-score",
      "left-inline-score",
      "top-inline-score",
      "right-inline-score",
    ];
    const scores = [0, 0, 0, 0];
    let foundAny = false;
    for (let i = 0; i < 4; i++) {
      const el = document.getElementById(ids[i]);
      if (el) {
        const val = parseInt((el.textContent || "").trim(), 10);
        if (!Number.isNaN(val)) {
          scores[i] = val;
          foundAny = true;
        }
      }
    }
    if (foundAny) return scores;

    const rows = document.querySelectorAll("#scorecard tbody tr, #scorecard tr");
    if (rows.length > 0) {
      const last = rows[rows.length - 1];
      const cells = last.querySelectorAll("td");
      if (cells.length >= 5) {
        for (let i = 0; i < 4; i++) {
          const val = parseInt((cells[i + 1].textContent || "").trim(), 10);
          if (!Number.isNaN(val)) scores[i] = val;
        }
      }
    }
    return scores;
  }

  function readPassDirFromDom() {
    const btn = document.getElementById("passCards");
    if (!btn) return null;
    if (btn.classList.contains("left")) return "left";
    if (btn.classList.contains("right")) return "right";
    if (btn.classList.contains("across")) return "across";
    return null;
  }

  // Per-hand public event tracker (strictly observes face-up played cards & bottom hand)
  const tracker = {
    handSerial: 0,
    passDir: "hold",
    prePassHand: null,
    passedOut: [],
    received: [],
    completedTricks: [],
    currentTrickMap: new Map(), // seat -> cardCode
    expectedLeader: null,
    seenPlayedCodes: new Set(),
    lastKnownDeckEl: null,
    // Strictly our own bottom-player reference (only read .canPlay boolean to avoid stale card.playable)
    myPlayerObj: null,
    busyAction: false,
  };

  function resetHandTracker() {
    tracker.handSerial += 1;
    tracker.passDir = "hold";
    tracker.prePassHand = null;
    tracker.passedOut = [];
    tracker.received = [];
    tracker.completedTricks = [];
    tracker.currentTrickMap = new Map();
    tracker.expectedLeader = null;
    tracker.seenPlayedCodes = new Set();
    tracker.myPlayerObj = null;
  }

  function ingestPublicPlayedCards(cardEls) {
    const nowPlayed = [];
    for (const el of cardEls) {
      if (el.card && el.card.playedBy) {
        const code = cardCodeFromElement(el);
        const seat = seatFromPlayedBy(el.card);
        if (code && seat !== null) {
          nowPlayed.push({ code, seat });
          if (seat === 0 && !tracker.myPlayerObj) {
            tracker.myPlayerObj = el.card.playedBy;
          }
        }
      }
    }

    if (nowPlayed.length < tracker.seenPlayedCodes.size) {
      resetHandTracker();
    }

    const newlyPlayed = [];
    for (const item of nowPlayed) {
      if (!tracker.seenPlayedCodes.has(item.code)) {
        newlyPlayed.push(item);
      }
    }
    if (newlyPlayed.length === 0) return;

    // On trick 0, whoever played 2C is guaranteed to be leader.
    if (tracker.expectedLeader === null) {
      const twoClubs = newlyPlayed.find((x) => x.code === "2C") || nowPlayed.find((x) => x.code === "2C");
      if (twoClubs) {
        tracker.expectedLeader = twoClubs.seat;
      } else if (newlyPlayed.length === 1) {
        tracker.expectedLeader = newlyPlayed[0].seat;
      }
    }

    // Consume cards in exact clockwise trick order (handles rapid veryFast opponent plays cleanly).
    let pending = newlyPlayed.slice();
    let safety = 0;
    while (pending.length > 0 && safety < 24) {
      safety++;
      const leader = tracker.expectedLeader !== null ? tracker.expectedLeader : pending[0].seat;
      if (tracker.expectedLeader === null) tracker.expectedLeader = leader;

      const nextOffset = tracker.currentTrickMap.size;
      const expectedSeat = (leader + nextOffset) & 3;
      const matchIdx = pending.findIndex((x) => x.seat === expectedSeat);

      if (matchIdx === -1) {
        const item = pending.shift();
        tracker.seenPlayedCodes.add(item.code);
        tracker.currentTrickMap.set(item.seat, item.code);
      } else {
        const [item] = pending.splice(matchIdx, 1);
        tracker.seenPlayedCodes.add(item.code);
        tracker.currentTrickMap.set(item.seat, item.code);
      }

      if (tracker.currentTrickMap.size === 4) {
        const trickCards = [];
        let complete = true;
        for (let i = 0; i < 4; i++) {
          const s = (leader + i) & 3;
          const c = tracker.currentTrickMap.get(s);
          if (!c) {
            complete = false;
            break;
          }
          trickCards.push(c);
        }
        if (complete) {
          tracker.completedTricks.push({ leader, cards: trickCards });
          tracker.expectedLeader = resolveTrickWinner(leader, trickCards);
        }
        tracker.currentTrickMap.clear();
      }
    }
  }

  function findDealButton() {
    const direct = document.getElementById("deal");
    if (direct && isVisible(direct)) return direct;
    const inner = document.querySelector("#deal button");
    if (inner && isVisible(inner)) return inner;
    return null;
  }

  function findNextHandButton() {
    const nextBtn = document.getElementById("start-new-game");
    if (
      nextBtn &&
      isVisible(nextBtn) &&
      !nextBtn.disabled &&
      nextBtn.getAttribute("disabled") !== "disabled"
    ) {
      return nextBtn;
    }
    return null;
  }

  function snapshotState() {
    const cardEls = Array.from(document.querySelectorAll("#play-page .card"));

    // Detect brand new table (no cards at all)
    if (cardEls.length === 0) {
      if (tracker.seenPlayedCodes.size > 0 || tracker.prePassHand !== null) {
        resetHandTracker();
      }
    }

    // Detect fresh deal when first card element identity changed and old deck was removed
    const firstEl = cardEls[0] || null;
    if (firstEl && tracker.lastKnownDeckEl && firstEl !== tracker.lastKnownDeckEl) {
      if (!document.contains(tracker.lastKnownDeckEl)) {
        resetHandTracker();
      }
    }
    if (firstEl) tracker.lastKnownDeckEl = firstEl;

    // 1. Collect strictly our own visible bottom hand cards
    const myHand = [];
    const playableCodes = [];
    const selectedCodes = [];
    const myCardElements = new Map();

    for (const el of cardEls) {
      const isPlayed = !!(el.card && el.card.playedBy);
      const isTrick = el.classList.contains("trick-card");
      const isBottomUp = el.classList.contains("up") && el.classList.contains("bottom");
      if (isBottomUp && !isPlayed && !isTrick) {
        const code = cardCodeFromElement(el);
        if (code) {
          myHand.push(code);
          myCardElements.set(code, el);
          if (el.card && el.card.playable) playableCodes.push(code);
          if (el.card && el.card.selected) selectedCodes.push(code);
        }
      }
    }

    // 2. Ingest publicly played face-up cards
    ingestPublicPlayedCards(cardEls);

    // 3. Determine UI phase with exact turn-slot verification
    // NOTE: CardGames.io never resets el.card.playable=false after you play a card,
    // so we MUST combine mathematical turn-slot math with bottomPlayer.canPlay!
    const passBtn = document.getElementById("passCards");
    const passBtnVisible = passBtn && isVisible(passBtn);
    const passAlreadySubmitted =
      passBtnVisible && Math.abs(parseFloat(window.getComputedStyle(passBtn).opacity) - 0.5) < 0.08;
    const domPassDir = readPassDirFromDom();

    const dealBtn = findDealButton();
    const nextHandBtn = findNextHandButton();

    const T = tracker.completedTricks.length;
    const L = tracker.currentTrickMap.size;

    const isMathMyTurn =
      myHand.length > 0 &&
      myHand.length === 13 - T &&
      !tracker.currentTrickMap.has(0) &&
      (T === 0 && L === 0
        ? myHand.includes("2C")
        : tracker.expectedLeader !== null && ((tracker.expectedLeader + L) & 3) === 0);

    // Before our first play of the hand, CardGames.io starts every card with playable=false
    // and flips playable=true ONLY when bottomPlayer.canPlay becomes true.
    // After our first play, tracker.myPlayerObj is our own bottom-player object whose .canPlay
    // is the exact authoritative UI gate.
    const isUiReadyToPlay = tracker.myPlayerObj
      ? Boolean(tracker.myPlayerObj.canPlay)
      : playableCodes.length > 0;

    let phase = "waiting";
    if (dealBtn) {
      phase = "deal";
    } else if (nextHandBtn) {
      phase = "hand_over";
    } else if (passBtnVisible && !passAlreadySubmitted && myHand.length === 13 && domPassDir) {
      phase = "pass";
      tracker.passDir = domPassDir;
      if (!tracker.prePassHand) {
        tracker.prePassHand = myHand.slice();
      }
    } else if (passBtnVisible && passAlreadySubmitted) {
      phase = "waiting_pass";
    } else if (isMathMyTurn && isUiReadyToPlay) {
      phase = "play";
      // Capture exact passed_out / received once play starts after a pass hand
      if (
        tracker.prePassHand &&
        tracker.passedOut.length === 0 &&
        T === 0 &&
        L <= 3 &&
        myHand.length === 13
      ) {
        const preSet = new Set(tracker.prePassHand);
        const postSet = new Set(myHand);
        const out = tracker.prePassHand.filter((c) => !postSet.has(c));
        const inc = myHand.filter((c) => !preSet.has(c));
        if (out.length === 3 && inc.length === 3) {
          tracker.passedOut = out;
          tracker.received = inc;
        }
      }
    }

    // Build ordered current trick array
    let currentTrick = null;
    if (L > 0 && tracker.expectedLeader !== null) {
      const cards = [];
      for (let i = 0; i < L; i++) {
        const s = (tracker.expectedLeader + i) & 3;
        const c = tracker.currentTrickMap.get(s);
        if (c) cards.push(c);
      }
      if (cards.length > 0 && cards.length < 4) {
        currentTrick = { leader: tracker.expectedLeader, cards };
      }
    }

    const matchScores = readMatchScores();

    return {
      site: "cardgames",
      phase,
      handSerial: tracker.handSerial,
      pass_dir: tracker.passDir,
      match_scores: matchScores,
      target_score: 100,
      hand: myHand,
      playable: isUiReadyToPlay ? playableCodes : [],
      legal_moves: isUiReadyToPlay ? playableCodes : [],
      selected: selectedCodes,
      passed_out: tracker.passedOut,
      received: tracker.received,
      completed_tricks: tracker.completedTricks,
      current_trick: currentTrick,
      _elements: myCardElements,
    };
  }

  function clickElement(el) {
    if (!el) return false;
    const rect = el.getBoundingClientRect();
    const cx = rect.left + rect.width / 2;
    const cy = rect.top + rect.height / 2;
    const opts = {
      bubbles: true,
      cancelable: true,
      view: window,
      button: 0,
      buttons: 1,
      which: 1,
      clientX: cx,
      clientY: cy,
    };
    el.dispatchEvent(new MouseEvent("mousedown", opts));
    el.dispatchEvent(new MouseEvent("mouseup", opts));
    el.dispatchEvent(new MouseEvent("click", opts));
    return true;
  }

  function clearHighlights() {
    document.querySelectorAll(".ih-card-best, .ih-card-alt, .ih-card-pass").forEach((el) => {
      el.classList.remove("ih-card-best", "ih-card-alt", "ih-card-pass");
    });
    document.querySelectorAll(".ih-card-tag").forEach((el) => el.remove());
  }

  function applyHighlights(cmd) {
    clearHighlights();
    if (!cmd || !cmd.showHighlights) return;
    const snap = snapshotState();
    const els = snap._elements;

    if (cmd.mode === "pass" && Array.isArray(cmd.best_pass)) {
      for (const code of cmd.best_pass) {
        const el = els.get(code);
        if (!el) continue;
        el.classList.add("ih-card-pass");
        const tag = document.createElement("div");
        tag.className = "ih-card-tag ih-tag-pass";
        tag.textContent = "PASS";
        el.appendChild(tag);
      }
    } else if (cmd.mode === "play" && Array.isArray(cmd.candidates)) {
      cmd.candidates.slice(0, 3).forEach((cand, idx) => {
        const el = els.get(cand.card);
        if (!el) return;
        el.classList.add(idx === 0 ? "ih-card-best" : "ih-card-alt");
        const tag = document.createElement("div");
        tag.className = idx === 0 ? "ih-card-tag ih-tag-best" : "ih-card-tag ih-tag-alt";
        tag.textContent = idx === 0 ? "★ #1" : `#${idx + 1}`;
        el.appendChild(tag);
      });
    }
  }

  function sleep(ms) {
    return new Promise((r) => setTimeout(r, ms));
  }

  async function executePlay(cardCode) {
    if (tracker.busyAction) return;
    tracker.busyAction = true;
    try {
      const snap = snapshotState();
      if (snap.phase !== "play") return;
      const el = snap._elements.get(cardCode);
      if (el && snap.legal_moves.includes(cardCode)) {
        clickElement(el);
      }
    } finally {
      setTimeout(() => {
        tracker.busyAction = false;
        publishState(false);
      }, 150);
    }
  }

  async function executePass(cards) {
    if (tracker.busyAction || !Array.isArray(cards) || cards.length !== 3) return;
    tracker.busyAction = true;
    try {
      const targetSet = new Set(cards);
      let snap = snapshotState();
      if (snap.phase !== "pass" || targetSet.size !== 3 || cards.some(c => !snap._elements.has(c))) return;
      const handSerial = snap.handSerial;

      // Unselect any card currently selected that is NOT in our target 3
      for (const sel of snap.selected) {
        if (!targetSet.has(sel)) {
          const el = snap._elements.get(sel);
          if (el) {
            clickElement(el);
            await sleep(90);
          }
        }
      }

      // Select our target 3 cards
      snap = snapshotState();
      if (snap.phase !== "pass" || snap.handSerial !== handSerial) return;
      const already = new Set(snap.selected);
      for (const code of cards) {
        if (!already.has(code)) {
          const el = snap._elements.get(code);
          if (el) {
            clickElement(el);
            await sleep(110);
          }
        }
      }

      await sleep(150);
      snap = snapshotState();
      if (snap.phase === "pass" && snap.handSerial === handSerial && snap.selected.length === 3 && snap.selected.every(c => targetSet.has(c))) {
        const passBtn = document.getElementById("passCards");
        if (passBtn && isVisible(passBtn)) {
          clickElement(passBtn);
        }
      }
    } finally {
      setTimeout(() => {
        tracker.busyAction = false;
        publishState(false);
      }, 280);
    }
  }

  function executeDealOrNext() {
    if (tracker.busyAction) return;
    tracker.busyAction = true;
    try {
      const dealBtn = findDealButton();
      if (dealBtn) {
        clickElement(dealBtn);
        return;
      }
      const nextBtn = findNextHandButton();
      if (nextBtn) {
        clickElement(nextBtn);
      }
    } finally {
      setTimeout(() => {
        tracker.busyAction = false;
        publishState(false);
      }, 300);
    }
  }

  window.addEventListener("message", (ev) => {
    if (ev.source !== window || !ev.data || ev.data.source !== "IRONHEART_HUD") return;
    const msg = ev.data;
    if (msg.type === "HIGHLIGHT") {
      applyHighlights(msg.payload);
    } else if (msg.type === "CLEAR_HIGHLIGHTS") {
      clearHighlights();
    } else if (msg.type === "PLAY_CARD") {
      executePlay(msg.card);
    } else if (msg.type === "PASS_CARDS") {
      executePass(msg.cards);
    } else if (msg.type === "DEAL_OR_NEXT") {
      executeDealOrNext();
    } else if (msg.type === "FORCE_SYNC") {
      publishState(true);
    }
  });

  let lastSig = "";
  function publishState(force = false) {
    const snap = snapshotState();
    const { _elements, ...publicSnap } = snap;
    const sig = JSON.stringify({
      p: publicSnap.phase,
      hs: publicSnap.handSerial,
      h: publicSnap.hand,
      ct: publicSnap.completed_tricks.length,
      legal: publicSnap.legal_moves,
      cur: publicSnap.current_trick,
      pd: publicSnap.pass_dir,
      sc: publicSnap.match_scores,
    });
    if (force || sig !== lastSig) {
      lastSig = sig;
      window.postMessage(
        { source: "IRONHEART_PAGE", type: "STATE", payload: publicSnap },
        "*"
      );
    }
  }

  const playPage = document.getElementById("play-page") || document.body;
  const obs = new MutationObserver(() => publishState(false));
  obs.observe(playPage, {
    childList: true,
    subtree: true,
    attributes: true,
    attributeFilter: ["class", "style", "disabled"],
  });
  setInterval(() => publishState(false), 120);
  setTimeout(() => publishState(true), 250);
})();
