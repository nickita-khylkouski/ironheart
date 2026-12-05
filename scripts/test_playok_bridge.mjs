#!/usr/bin/env node
// Automated end-to-end simulation test suite for extension/playok_bridge.js
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";

const bridgePath = path.resolve("extension/playok_bridge.js");
const bridgeSrc = fs.readFileSync(bridgePath, "utf8");

function createHarness(storageMap = new Map(), opts = {}) {
  const clock = opts.clock || { now: 1_700_000_000_000 };
  let nextTimerId = 1;
  const timers = new Map();
  const sentPackets = [];
  const postedStates = [];
  const postedEvents = [];
  const windowListeners = new Map();
  let reloadCount = 0;
  let hrefAssigned = null;

  class FakeWebSocket {
    static CONNECTING = 0;
    static OPEN = 1;
    static CLOSING = 2;
    static CLOSED = 3;

    constructor(url) {
      this.url = url;
      this.readyState = FakeWebSocket.OPEN;
      this._listeners = new Map();
      FakeWebSocket.lastInstance = this;
    }

    addEventListener(type, fn) {
      if (!this._listeners.has(type)) this._listeners.set(type, []);
      this._listeners.get(type).push(fn);
    }

    emit(type, ev) {
      for (const fn of this._listeners.get(type) || []) fn(ev);
    }

    send(data) {
      sentPackets.push(JSON.parse(data));
    }
  }

  class FakeBroadcastChannel {
    constructor(name) {
      this.name = name;
      this.onmessage = null;
      if (opts.bcPeers) opts.bcPeers.add(this);
    }
    postMessage(data) {
      if (!opts.bcPeers) return;
      for (const peer of opts.bcPeers) {
        if (peer !== this && peer.name === this.name && typeof peer.onmessage === "function") {
          peer.onmessage({ data });
        }
      }
    }
    close() {
      if (opts.bcPeers) opts.bcPeers.delete(this);
    }
  }

  const fakeDate = function (...args) {
    if (args.length === 0) return new Date(clock.now);
    return new Date(...args);
  };
  fakeDate.now = () => clock.now;
  fakeDate.UTC = Date.UTC;
  fakeDate.parse = Date.parse;
  fakeDate.prototype = Date.prototype;

  const schedule = (fn, delay, recurring) => {
    const id = nextTimerId++;
    timers.set(id, { id, fn, at: clock.now + Math.max(0, Number(delay) || 0), delay: Math.max(1, Number(delay) || 1), recurring });
    return id;
  };
  const cancel = (id) => timers.delete(id);

  const cookiesSet = [];
  const replaceStateCalls = [];
  const locationObj = {
    origin: "https://www.playok.com",
    pathname: "/en/hearts/",
    search: opts.search || "",
    hash: opts.hash || "",
    reload() {
      reloadCount++;
    },
  };
  Object.defineProperty(locationObj, "href", {
    get: () => `${locationObj.origin}${locationObj.pathname}${locationObj.search}${locationObj.hash}`,
    set: (v) => {
      hrefAssigned = v;
    },
  });

  const windowObj = {
    WebSocket: FakeWebSocket,
    location: locationObj,
    history: {
      replaceState(_st, _title, url) {
        replaceStateCalls.push(url);
        const hashIdx = String(url).indexOf("#");
        locationObj.hash = hashIdx >= 0 ? String(url).slice(hashIdx) : "";
      },
    },
    name: "",
    sessionStorage: {
      getItem: (k) => (storageMap.has(k) ? storageMap.get(k) : null),
      setItem: (k, v) => storageMap.set(k, String(v)),
      removeItem: (k) => storageMap.delete(k),
    },
    addEventListener(type, fn) {
      if (!windowListeners.has(type)) windowListeners.set(type, []);
      windowListeners.get(type).push(fn);
    },
    postMessage(msg) {
      if (msg && msg.source === "IRONHEART_PAGE") {
        if (msg.type === "STATE") postedStates.push(msg.payload);
        else if (msg.type === "EVENT") postedEvents.push(msg.payload);
      }
    },
  };
  if (opts.localStorageMap) {
    windowObj.localStorage = {
      getItem: (k) => (opts.localStorageMap.has(k) ? opts.localStorageMap.get(k) : null),
      setItem: (k, v) => opts.localStorageMap.set(k, String(v)),
      removeItem: (k) => opts.localStorageMap.delete(k),
    };
  }

  const documentObj = {
    querySelector: () => null,
    querySelectorAll: (sel) => {
      if (sel === "button" && Array.isArray(opts.buttons)) return opts.buttons;
      if (Array.isArray(opts.domNodes)) return opts.domNodes;
      return [];
    },
  };
  Object.defineProperty(documentObj, "cookie", {
    get: () => cookiesSet.join("; "),
    set: (v) => {
      cookiesSet.push(String(v));
    },
  });

  const sandbox = {
    window: windowObj,
    document: documentObj,
    WebSocket: FakeWebSocket,
    Date: fakeDate,
    setTimeout: (fn, ms) => schedule(fn, ms, false),
    clearTimeout: cancel,
    setInterval: (fn, ms) => schedule(fn, ms, true),
    clearInterval: cancel,
    console,
    Math,
    JSON,
    Map,
    Set,
    Array,
    Object,
    String,
    Number,
    Boolean,
    RegExp,
    parseInt,
    parseFloat,
    isNaN,
  };
  if (opts.bcPeers) {
    sandbox.BroadcastChannel = FakeBroadcastChannel;
  }

  vm.runInNewContext(bridgeSrc, sandbox, { filename: "playok_bridge.js" });

  // Simulate hr.js opening a PlayOK WebSocket (unless testing landing page with no WS yet)
  let ws = null;
  if (!opts.skipWsOpen) {
    ws = new sandbox.window.WebSocket("wss://p.playok.com:443/ws/");
    ws.emit("open", {});
  }

  function serverSend(pkt) {
    ws.emit("message", { data: JSON.stringify(pkt) + "\n" });
  }

  function hudSend(msg) {
    for (const fn of windowListeners.get("message") || []) {
      fn({ source: windowObj, data: { source: "IRONHEART_HUD", ...msg } });
    }
  }

  function emitWindow(type, ev = {}) {
    for (const fn of windowListeners.get(type) || []) fn(ev);
  }

  function runTimersUntil(target) {
    while (true) {
      let next = null;
      for (const t of timers.values()) {
        if (t.at <= target && (!next || t.at < next.at)) {
          next = t;
        }
      }
      if (!next) break;
      clock.now = next.at;
      if (next.recurring) {
        next.at = clock.now + next.delay;
      } else {
        timers.delete(next.id);
      }
      next.fn();
    }
    clock.now = target;
  }

  function advance(ms) {
    runTimersUntil(clock.now + ms);
  }

  function clearSent() {
    sentPackets.length = 0;
  }

  return {
    socket: ws,
    reconnect() {
      const next = new windowObj.WebSocket(ws.url);
      next.emit("open", {});
      return pkt => next.emit("message", { data: JSON.stringify(pkt) });
    },
    serverSend,
    hudSend,
    emitWindow,
    runTimersUntil,
    advance,
    clearSent,
    sentPackets,
    postedStates,
    postedEvents,
    cookiesSet,
    replaceStateCalls,
    get windowName() {
      return windowObj.name;
    },
    get helpers() {
      return windowObj.__IRONHEART_PLAYOK_HELPERS__;
    },
    get reloadCount() {
      return reloadCount;
    },
    get hrefAssigned() {
      return hrefAssigned;
    },
    get latestState() {
      return postedStates[postedStates.length - 1] || null;
    },
  };
}

function encodeCardRaw(rankIdx, suitIdx) {
  return rankIdx * 8 + suitIdx;
}

// =========================================================================
// TEST 1: Exact PlayOK rating & guest parsing (op=31 set_cols/set_rank, op=33 urank, op=27 ac, op=25 Xb)
// =========================================================================
{
  const h = createHarness();
  h.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
  h.serverSend({
    i: [31],
    s: ["set_cols", "5", "set_rank", "999 0 1199 1 1499 2 1799 3 2099 4"],
  });
  h.serverSend({ i: [33, 1420] });
  h.serverSend({ i: [32, 0], s: ["amsterdam (45)\nberlin (18)"] });

  // Bulk player list (op=27): stride d=3 (flags, tableNum, rating), strExtra e=0
  // Note: tableNum=106 is in col 1 (Re=1), actual rating is in col 2 (U=4)!
  h.serverSend({
    i: [
      27, 3, 0,
      0, 106, 1580,  // rated strong player alice
      0, 106, 1510,  // rated strong player bob
      0, 106, 1620,  // rated strong player carol
      2, 107, 1200,  // guest (uc=2!) g1111g
      2, 107, 1200,  // guest g2222g
      2, 107, 1200,  // guest g3333g
      0, 0, 1420,    // nickitak
    ],
    s: ["alice", "bob", "carol", "g1111g", "g2222g", "g3333g", "nickitak"],
  });

  // Two 3/4 standard rated 75pt tables: #107 has 3 guests, #106 has 3 strong rated players
  h.serverSend({
    i: [70, 107, 0, 1, 1, 1, 0],
    s: ["75, 7m", "g1111g", "g2222g", "g3333g", ""],
  });
  h.serverSend({
    i: [70, 106, 0, 1, 1, 1, 0],
    s: ["75, 7m", "alice", "bob", "carol", ""],
  });
  // Unrated table (x) and Jack-10 table (J) and 1500+ gated table (ttype=5, ineligible at 1420)
  h.serverSend({
    i: [70, 108, 0, 1, 1, 1, 0],
    s: ["75, 7m, (x)", "alice", "bob", "carol", ""],
  });
  h.serverSend({
    i: [70, 109, 0, 1, 1, 1, 0],
    s: ["75, J, 7m", "alice", "bob", "carol", ""],
  });
  h.serverSend({
    i: [70, 110, 5, 1, 1, 1, 0],
    s: ["75, 7m", "alice", "bob", "carol", ""],
  });

  h.hudSend({ type: "SET_AUTO_JOIN", enabled: true, allowJack: false });
  assert.equal(h.latestState.my_rating, 1420, "op=33 urank should set my_rating");
  assert.equal(h.latestState.room_name, "amsterdam", "op=32 should set current room_name");
  assert.equal(h.latestState.room_count, 45, "op=32 should set current room_count");
  assert.equal(h.latestState.lobby_std_open, 1, "only #106 should be eligible at 1420 (#107 has guests)");

  const joinPkt = h.sentPackets.find((p) => p.i[0] === 72);
  assert.ok(joinPkt, "should send join table packet [72, tid, 1]");
  assert.equal(joinPkt.i[1], 106, "must pick strong rated table #106 over 3-guest table #107");

  // Sit at #106 and verify opponents array carries real ratings (not null/1200!)
  h.serverSend({ i: [73, 106], s: [] });
  h.serverSend({ i: [88, 106, 4, 1, 3] }); // seated seat 3, in game
  const st = h.latestState;
  assert.deepEqual(
    JSON.parse(JSON.stringify(st.opponents.map((o) => ({ u: o.username, r: o.rating, g: o.is_guest })))),
    [
      { u: "alice", r: 1580, g: false },
      { u: "bob", r: 1510, g: false },
      { u: "carol", r: 1620, g: false },
    ],
    "opponents should have exact parsed ratings from col U(4)"
  );
  console.log("PASS Test 1: Exact rating/guest parsing & good-opponent table selection");
}

// =========================================================================
// TEST 2: Multi-Room Auto-Hopper from empty/tiny room to Amsterdam
// =========================================================================
{
  const h = createHarness();
  h.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
  h.serverSend({ i: [31], s: ["set_cols", "5"] });
  h.serverSend({ i: [33, 1134] });
  // Land in tiny room boston (2) while amsterdam (48) and berlin (19) exist
  h.serverSend({
    i: [32, 1],
    s: ["amsterdam (48)\nboston (2)\nberlin (19)\n#99999 (80)"],
  });
  h.serverSend({ i: [71, -1, 0], s: [] }); // 0 tables in boston!

  h.hudSend({ type: "SET_AUTO_JOIN", enabled: true, allowJack: false });
  h.advance(6000);

  const joinRoomPkt = h.sentPackets.find((p) => p.i[0] === 20 && p.s && p.s[0].startsWith("/join "));
  assert.ok(joinRoomPkt, "should send op=20 /join <room> to leave tiny empty room");
  assert.equal(
    joinRoomPkt.s[0],
    "/join amsterdam",
    "must pick busiest non-tournament room amsterdam (ignoring tournament #99999)"
  );
  console.log("PASS Test 2: Multi-room auto-hopper switches empty room -> amsterdam (skips tournaments)");
}

// =========================================================================
// TEST 3: Multi-Room Auto-Hopper escapes empty created table after timeout
// =========================================================================
{
  const h = createHarness();
  h.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
  h.serverSend({ i: [31], s: ["set_cols", "5"] });
  h.serverSend({ i: [33, 1300] });
  h.serverSend({ i: [32, 0], s: ["berlin (8)\namsterdam (34)"] });
  h.serverSend({
    i: [27, 3, 0, 0, 0, 1300, 0, 0, 1350, 0, 0, 1400, 0, 0, 1450, 0, 0, 1500, 0, 0, 1550, 0, 0, 1600],
    s: ["nickitak", "p1", "p2", "p3", "p4", "p5", "p6"],
  });
  // Already seated alone at table #50 as host
  h.serverSend({ i: [70, 50, 3, 1, 0, 0, 0], s: ["75, 7m", "nickitak", "", "", ""] });
  h.serverSend({ i: [73, 50] });
  h.serverSend({ i: [88, 50, 5, 4, 0] }); // host + seated, waiting
  h.serverSend({ i: [89, 50, 3], s: ["ttype"] });

  h.hudSend({ type: "SET_AUTO_JOIN", enabled: true, allowJack: false });

  // At 32s alone with gated table (ttype=3), should relax gate to public (ttype=0)
  h.advance(33000);
  const relaxPkt = h.sentPackets.find((p) => p.i[0] === 82 && p.s && p.s[0] === "ttype" && p.i[2] === 0);
  assert.ok(relaxPkt, "host should relax rating gate ttype=3 -> 0 after 30s alone");

  // At 42s alone in small room (<10 players), should leave #50 and /join amsterdam!
  h.clearSent();
  h.advance(10000);
  const leavePkt = h.sentPackets.find((p) => p.i[0] === 73 && p.i[1] === 50);
  const hopPkt = h.sentPackets.find((p) => p.i[0] === 20 && p.s && p.s[0] === "/join amsterdam");
  assert.ok(leavePkt, "should leave empty table #50");
  assert.ok(hopPkt, "should hop to /join amsterdam after empty table timeout");
  console.log("PASS Test 3: Host relaxes rating gate at 30s, then hops empty room -> amsterdam");
}

// =========================================================================
// TEST 4: BUG 1 FIX — Rejoining a reused table ID NEVER triggers leave_table_stuck reload!
// =========================================================================
{
  const h = createHarness();
  h.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
  h.serverSend({ i: [32, 0], s: ["amsterdam (40)"] });
  h.hudSend({ type: "SET_AUTO_JOIN", enabled: true, allowJack: false });

  // Sit at table #42, then rematch stalls so bot calls leaveTable(42)
  h.serverSend({ i: [70, 42, 0, 1, 1, 1, 1], s: ["75, 7m", "nickitak", "a", "b", "c"] });
  h.serverSend({ i: [73, 42] });
  h.serverSend({ i: [88, 42, 4, 1, 0] }); // in-game
  h.advance(5000);
  h.serverSend({ i: [88, 42, 4, 8, 0] }); // match ended!
  h.advance(14000); // rematch stalled -> bot sends [73, 42] (sets recentLeaveAttempts)
  assert.ok(h.sentPackets.some((p) => p.i[0] === 73 && p.i[1] === 42), "should leave stalled table #42");

  // Server closes #42 cleanly (op=74)
  h.serverSend({ i: [74, 42] });
  h.advance(45000); // wait 45s (> 30s leave watchdog threshold)

  // Now PlayOK reuses table ID #42! Bot sits down at #42 again
  h.serverSend({ i: [70, 42, 0, 1, 1, 0, 0], s: ["75, 7m", "nickitak", "x", "", ""] });
  h.serverSend({ i: [73, 42] });
  h.serverSend({ i: [88, 42, 4, 4, 0] });
  h.advance(15000);

  assert.equal(h.reloadCount, 0, "MUST NOT reload page on reused table ID #42");
  assert.equal(h.hrefAssigned, null, "MUST NOT navigate away on reused table ID #42");
  assert.equal(
    h.postedEvents.filter((e) => e.event === "watchdog_recovery" && e.reason === "leave_table_stuck").length,
    0,
    "MUST NOT emit leave_table_stuck on cleanly-closed reused table ID"
  );
  console.log("PASS Test 4: BUG 1 fix verified — reused table IDs never trigger spurious page reloads");
}

// =========================================================================
// TEST 5: BUG 2 FIX — Host table auto-config runs even when op=73/88 arrive in 20ms!
// =========================================================================
{
  const h = createHarness();
  h.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
  h.serverSend({ i: [31], s: ["set_cols", "5"] });
  h.serverSend({ i: [33, 1134] });
  h.serverSend({ i: [32, 0], s: ["amsterdam (30)"] });
  h.serverSend({ i: [71, -1, 0], s: [] }); // 0 open tables -> bot creates table!
  h.hudSend({ type: "SET_AUTO_JOIN", enabled: true, allowJack: false });

  h.advance(5000);
  assert.equal(h.sentPackets.filter(p => p.i.length === 1 && p.i[0] === 71).length, 1);
  assert.ok(h.sentPackets.some((p) => p.i.length === 1 && p.i[0] === 71), "should send [71] create table");

  h.clearSent();
  // Server responds FAST (20ms later — before old 600ms timeout bug!)
  h.advance(20);
  h.serverSend({ i: [73, 200] });
  h.serverSend({ i: [88, 200, 5, 4, 0] }); // host + seated

  const opts = new Map(
    h.sentPackets.filter((p) => p.i[0] === 82 && p.i[1] === 200).map((p) => [p.s[0], p.i[2]])
  );
  assert.equal(opts.get("jr"), 0, "host config must set jr=0");
  assert.equal(opts.get("gtype"), 1, "host config must set gtype=1 (rated)");
  assert.equal(opts.get("nop"), 100, "host config must set nop=100");
  assert.equal(opts.get("ttype"), 0, "at Elo 1134, host config must keep ttype=0 (public)");
  console.log("PASS Test 5: BUG 2 fix verified — fast op=73/88 immediately configures host table");
}

// =========================================================================
// TEST 6: BUG 6 FIX — busyUntil cleared on fresh tag=14 prompt (no dropped lead after CONFIRM_OK)
// =========================================================================
{
  const h = createHarness();
  h.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
  h.serverSend({ i: [73, 15] });
  h.serverSend({ i: [88, 15, 4, 1, 0] }); // seat 0, in-game

  const twoC = encodeCardRaw(2, 2); // 2C (rank 2, suit 2=C)
  const threeC = encodeCardRaw(3, 2); // 3C
  // Send confirm_ok prompt (tag 14 subtype 2)
  h.serverSend({
    i: [90, 15, 6, 0, 8, 14, 2, 0, 0, 0], // b[2]=6 -> end=9, activeSeat=0, outcome=8, tag14 sub2 len4, numAttrs=0
  });
  assert.equal(h.latestState.phase, "confirm_ok");
  h.hudSend({ type: "CONFIRM_OK" });
  assert.ok(h.sentPackets.some((p) => p.i[0] === 92 && p.i[3] === 2), "should send confirm_ok");

  // Only 50ms later (inside old 250ms busyUntil window!), server sends Trick 1 lead prompt with 2C
  h.clearSent();
  h.advance(50);
  // TLV: tag 13 (seat 0, unk 0, cnt 2, twoC, threeC) + tag 14 (sub 0, pc 0, unk 0, totalLen 6, numSeats 1, seat 0, numRules 1, header 1, ruleLen 0)
  const tlv = [13, 0, 0, 2, twoC, threeC, 14, 0, 0, 0, 6, 1, 0, 1, 1, 0];
  h.serverSend({
    i: [90, 15, 2 + tlv.length, 0, 8, ...tlv, 0],
  });
  assert.equal(h.latestState.phase, "play");
  h.hudSend({ type: "PLAY_CARD", card: "2C" });

  const playPkt = h.sentPackets.find((p) => p.i[0] === 92 && p.i[3] === 0);
  assert.ok(playPkt, "MUST immediately send PLAY_CARD 2C without being blocked by prior confirm_ok busyUntil");
  assert.equal(playPkt.i[4], twoC, "wireVal for seat 0 2C must match");
  console.log("PASS Test 6: BUG 6 fix verified — fresh tag=14 prompt clears busyUntil cleanly");
}

// =========================================================================
// TEST 7: Active game protection — NEVER switch rooms while in-game!
// =========================================================================
{
  const h = createHarness();
  h.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
  h.serverSend({ i: [32, 1], s: ["amsterdam (80)\nboston (4)"] });
  h.serverSend({ i: [70, 99, 0, 1, 1, 1, 1], s: ["75, 7m", "nickitak", "a", "b", "c"] });
  h.serverSend({ i: [73, 99] });
  h.serverSend({ i: [88, 99, 4, 1, 0] }); // IN GAME!
  h.hudSend({ type: "SET_AUTO_JOIN", enabled: true, allowJack: false });

  h.clearSent();
  h.advance(60000);
  assert.equal(
    h.sentPackets.filter((p) => p.i[0] === 20).length,
    0,
    "MUST NEVER switch rooms while actively playing a game!"
  );
  console.log("PASS Test 7: Active-game protection verified — zero room switches mid-game");
}

// =========================================================================
// TEST 8: Post-pass 13 -> 10 -> 13 hand update MUST NOT resetHandState or wipe pass info!
// =========================================================================
{
  const h = createHarness();
  h.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
  h.serverSend({ i: [73, 137] });
  h.serverSend({ i: [88, 137, 4, 1, 0] }); // seat 0, in-game

  // Suit encoding in PlayOK: 0=H, 1=D, 2=C, 3=S; rank 2..14
  const pre13 = [
    encodeCardRaw(13, 0), // KH
    encodeCardRaw(12, 0), // QH
    encodeCardRaw(9, 0),  // 9H
    encodeCardRaw(7, 0),  // 7H
    encodeCardRaw(13, 2), // KC
    encodeCardRaw(11, 2), // JC
    encodeCardRaw(10, 2), // TC
    encodeCardRaw(5, 2),  // 5C
    encodeCardRaw(2, 2),  // 2C
    encodeCardRaw(13, 1), // KD
    encodeCardRaw(13, 3), // KS
    encodeCardRaw(11, 3), // JS
    encodeCardRaw(9, 3),  // 9S
  ];
  // Pass prompt: tag 14 sub 0, pc=3 (targetAbs=1 -> delta=1 -> "left"), reqCount=3 (header=3)
  const tlvPass = [13, 0, 0, 13, ...pre13, 14, 0, 3, 0, 6, 1, 0, 1, 3, 0];
  h.serverSend({ i: [90, 137, 2 + tlvPass.length, 0, 8, ...tlvPass, 0] });
  assert.equal(h.latestState.phase, "pass");
  assert.equal(h.latestState.pass_dir, "left");
  const serialBeforePass = h.latestState.handSerial;

  // Step 2: We pass 5C, 7H, 9H -> PlayOK sends our remaining 10 cards (prevHandLen becomes 10!)
  const rem10 = pre13.filter(
    (x) => x !== encodeCardRaw(5, 2) && x !== encodeCardRaw(7, 0) && x !== encodeCardRaw(9, 0)
  );
  assert.equal(rem10.length, 10);
  const tlv10 = [13, 0, 0, 10, ...rem10];
  h.serverSend({ i: [90, 137, 2 + tlv10.length, 0, 8, ...tlv10, 0] });
  assert.equal(h.latestState.hand.length, 10);

  // Step 3: All 4 players finish passing -> PlayOK sends post-pass 13 cards (+ AC, AD, QS) & play prompt
  const post13 = [...rem10, encodeCardRaw(14, 2), encodeCardRaw(14, 1), encodeCardRaw(12, 3)];
  h.serverSend(frame(137, tlvPass));
  h.advance(400);
  assert.equal(h.latestState.hand.length, 10, "replayed pass prompt cannot undo the 10-card acknowledgement");
  const tlvPlay = [13, 0, 0, 13, ...post13, 14, 0, 0, 0, 6, 1, 0, 1, 1, 0];
  h.serverSend({ i: [90, 137, 2 + tlvPlay.length, 0, 8, ...tlvPlay, 0] });

  h.serverSend(frame(137, tlv10));
  h.advance(400);
  assert.equal(h.latestState.phase, "play");
  assert.equal(
    h.latestState.handSerial,
    serialBeforePass,
    "Post-pass 10->13 hand update MUST keep the same handSerial (no resetHandState!)"
  );
  assert.equal(
    h.latestState.pass_dir,
    "left",
    "Post-pass 10->13 hand update MUST preserve pass_dir='left' (not wipe to 'hold'!)"
  );
  assert.deepEqual(
    Array.from(h.latestState.passed_out).sort(),
    ["5C", "7H", "9H"].sort(),
    "passed_out must contain exact 3 passed cards"
  );
  assert.deepEqual(
    Array.from(h.latestState.received).sort(),
    ["AC", "AD", "QS"].sort(),
    "received must contain exact 3 received cards"
  );
  console.log("PASS Test 8: Post-pass 13->10->13 transition preserves handSerial, pass_dir, passed_out, and received");
}

// =========================================================================
// TEST 9: Opponent leads 2C on Trick 1 + PlayOK re-broadcasts identical 13-card hand
//         MUST NOT fire isNewDeal or wipe pass_dir / passed_out / received!
// =========================================================================
{
  const h = createHarness();
  h.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
  h.serverSend({ i: [73, 203] });
  h.serverSend({ i: [88, 203, 4, 1, 0] }); // seat 0, in-game

  const pre13 = [
    encodeCardRaw(13, 0), // KH
    encodeCardRaw(12, 0), // QH
    encodeCardRaw(9, 0),  // 9H
    encodeCardRaw(7, 0),  // 7H
    encodeCardRaw(13, 2), // KC
    encodeCardRaw(11, 2), // JC
    encodeCardRaw(10, 2), // TC
    encodeCardRaw(8, 2),  // 8C
    encodeCardRaw(5, 2),  // 5C
    encodeCardRaw(13, 1), // KD
    encodeCardRaw(13, 3), // KS
    encodeCardRaw(11, 3), // JS
    encodeCardRaw(9, 3),  // 9S
  ];
  // Pass prompt: pc=4 -> targetAbs=2 -> delta=2 -> "across"
  const tlvPass = [13, 0, 0, 13, ...pre13, 14, 0, 4, 0, 6, 1, 0, 1, 3, 0];
  h.serverSend({ i: [90, 203, 2 + tlvPass.length, 0, 8, ...tlvPass, 0] });
  assert.equal(h.latestState.pass_dir, "across");
  const serial0 = h.latestState.handSerial;

  // Step 2: 10-card intermediate hand after passing 8C, KC, KD
  const rem10 = pre13.filter(
    (x) => x !== encodeCardRaw(8, 2) && x !== encodeCardRaw(13, 2) && x !== encodeCardRaw(13, 1)
  );
  const tlv10 = [13, 0, 0, 10, ...rem10];
  h.serverSend({ i: [90, 203, 2 + tlv10.length, 0, 8, ...tlv10, 0] });

  // Step 3: Post-pass 13 cards arrive with confirm_ok (tag 14 sub 2)
  const post13 = [...rem10, encodeCardRaw(14, 2), encodeCardRaw(14, 1), encodeCardRaw(12, 3)];
  const tlvConfirm = [13, 0, 0, 13, ...post13, 14, 2, 0, 0];
  h.serverSend({ i: [90, 203, 2 + tlvConfirm.length, 0, 8, ...tlvConfirm, 0] });
  assert.equal(h.latestState.pass_dir, "across");
  assert.equal(h.latestState.handSerial, serial0);

  // Step 4: Seat 2 leads 2C (tag 11: absSeat*128 + raw) -> seenPlayedCodes.size becomes 1!
  const card2CSeat2 = 2 * 128 + encodeCardRaw(2, 2);
  const card4CSeat3 = 3 * 128 + encodeCardRaw(4, 2);
  const tlvOppLead = [11, 2, card2CSeat2, card4CSeat3];
  h.serverSend({ i: [90, 203, 2 + tlvOppLead.length, 0, 8, ...tlvOppLead, 0] });

  // Step 5: Now our turn on Trick 1: PlayOK re-broadcasts our IDENTICAL 13-card hand + play prompt!
  const tlvMyTurn = [13, 0, 0, 13, ...post13, 14, 0, 0, 0, 6, 1, 0, 1, 1, 0];
  h.serverSend({ i: [90, 203, 2 + tlvMyTurn.length, 0, 8, ...tlvMyTurn, 0] });

  assert.equal(h.latestState.phase, "play");
  assert.equal(
    h.latestState.handSerial,
    serial0,
    "Trick-1 identical 13-card re-broadcast MUST NOT increment handSerial!"
  );
  assert.equal(
    h.latestState.pass_dir,
    "across",
    "Trick-1 identical 13-card re-broadcast MUST preserve pass_dir='across'!"
  );
  assert.deepEqual(
    Array.from(h.latestState.passed_out).sort(),
    ["8C", "KC", "KD"].sort(),
    "passed_out MUST survive opponent 2C lead + 13-card re-broadcast!"
  );
  assert.deepEqual(
    Array.from(h.latestState.received).sort(),
    ["AC", "AD", "QS"].sort(),
    "received MUST survive opponent 2C lead + 13-card re-broadcast!"
  );
  assert.deepEqual(
    JSON.parse(JSON.stringify(h.latestState.current_trick)),
    { leader: 2, cards: ["2C", "4C"] },
    "current_trick MUST remain intact!"
  );
  console.log("PASS Test 9: Trick-1 opponent 2C lead + 13-card re-broadcast preserves pass_dir, passed_out, received, and current_trick");
}





// Replay a single seat's tag 90 stream with an authoritative rule/prompt.
const turn = [14, 0, 0, 0, 6, 1, 0, 1, 1, 0];
const rack = cards => [13, 0, 0, cards.length, ...cards];
function frame(tid, tlv, active = 0) {
  return { i: [90, tid, tlv.length + 2, active, 8, ...tlv, 0] };
}
function seat(send, tid) {
  send({ i: [73, tid] });
  send({ i: [88, tid, 4, 1, 0] });
}

{
  const h = createHarness();
  seat(h.serverSend, 42);
  const clubs = Array.from({ length: 13 }, (_, i) => encodeCardRaw(i + 2, 2));
  const first = frame(42, [...rack(clubs), ...turn]);
  h.serverSend(first);
  const epoch = h.latestState.tableEpoch;
  const serial = h.latestState.handSerial;
  assert.equal(h.latestState.history_complete, true);
  h.advance(1000);
  h.serverSend({ i: [73, 42] });
  h.serverSend(frame(42, [...rack(clubs.slice(1)), 11, 1, clubs[0]], 1));
  h.serverSend(first);
  h.advance(400);
  assert.equal(h.latestState.hand.length, 12);
  assert.equal(h.latestState.handSerial, serial);
  assert.equal(h.latestState.tableEpoch, epoch);
  assert.equal(h.latestState.phase, "waiting");
  h.socket.emit("close", {});
  const sendNew = h.reconnect();
  h.serverSend(first);
  assert.equal(h.latestState.phase, "lobby");
  seat(sendNew, 43);
  sendNew(frame(43, [...rack(clubs.slice(4)), ...turn]));
  assert.equal(h.latestState.history_complete, false);
  assert.deepEqual(Array.from(h.latestState.passed_out), []);
  console.log("PASS Test 10: stale rack, duplicate table-open and superseded WS cannot resurrect an old decision");
}

{
  const h = createHarness();
  seat(h.serverSend, 21);
  h.serverSend(frame(21, [14, 1, 0, 0]));
  const key = h.latestState.actionKey;
  h.hudSend({ type: "MOON_CHOICE", choice: 0, actionKey: key });
  assert.equal(h.sentPackets.length, 0);
  h.hudSend({ type: "MOON_CHOICE", choice: -1, actionKey: key });
  assert.deepEqual(h.sentPackets.at(-1).i.slice(0, 5), [92, 21, 8, 1, -1]);
  h.serverSend({ i: [74, 21] });
  seat(h.serverSend, 23);
  h.serverSend(frame(23, [14, 1, 0, 0]));
  h.hudSend({ type: "MOON_CHOICE", choice: 1, actionKey: key });
  assert.equal(h.sentPackets.length, 1);
  h.hudSend({ type: "MOON_CHOICE", choice: 1, actionKey: h.latestState.actionKey });
  assert.deepEqual(h.sentPackets.at(-1).i.slice(0, 5), [92, 23, 8, 1, 1]);
  console.log("PASS Test 11: moon choices preserve sign and reject stale-table and invalid commands");
}

{
  const h = createHarness();
  seat(h.serverSend, 22);
  h.hudSend({ type: "SET_AUTO_JOIN", enabled: true });
  h.advance(181000);
  assert.equal(h.sentPackets.some(p => p.i[0] === 73), false);
  assert.equal(h.reloadCount, 0);
  console.log("PASS Test 12: a silent seated game stays open beyond three minutes");
}

{
  const h = createHarness();
  seat(h.serverSend, 25);
  const heartsOnly = [14, 0, 0, 0, 7, 1, 0, 1, 129, 1, 0];
  const q = encodeCardRaw(12, 3);
  const publicCards = [q, 128 + encodeCardRaw(2, 3), 256 + encodeCardRaw(7, 3), 384 + encodeCardRaw(4, 3)];
  h.serverSend(frame(25, [11, 1, q], 1));
  h.serverSend(frame(25, [11, 4, ...publicCards, ...rack([encodeCardRaw(5, 0), encodeCardRaw(4, 2)]), ...heartsOnly]));
  h.serverSend(frame(25, [11, 4, ...publicCards]));
  assert.equal(h.latestState.completed_tricks.length, 1);
  assert.deepEqual(Array.from(h.latestState.legal_moves), ["5H"]);
  h.hudSend({ type: "PLAY_CARD", card: "5H", actionKey: h.latestState.actionKey });
  assert.equal(h.sentPackets.at(-1).i[4], encodeCardRaw(5, 0));
  const unknownRule = [14, 0, 0, 0, 6, 1, 0, 1, 897, 0];
  h.serverSend(frame(25, unknownRule));
  assert.equal(h.latestState.phase, "waiting");
  console.log("PASS Test 13: repeated queen trick counted once, server heart lead honored, unknown rule withheld");
}

// Run the real content listener. Hold the initial settings callback so the
// headless harness can exercise transitions without creating the HUD DOM.
function contentHarness() {
  const calls = [], posted = [], timers = new Map(), listeners = {};
  let timerId = 0;
  const window = {
    location: { hostname: "www.playok.com" },
    addEventListener(type, fn) { listeners[type] = fn; },
    postMessage(msg) { posted.push(msg); },
  };
  const chrome = {
    storage: { local: { get() {} } },
    runtime: { id: "test", sendMessage(msg, respond) { calls.push({ msg, respond }); } },
  };
  vm.runInNewContext(fs.readFileSync("extension/content.js", "utf8"), {
    window, chrome, crypto: globalThis.crypto, console, document: { getElementById: () => null },
    setTimeout(fn, ms) { timers.set(++timerId, { fn, ms }); return timerId; },
    clearTimeout(id) { timers.delete(id); },
  });
  return {
    calls, posted, timers,
    state(st) { listeners.message({ source: window, data: { source: "IRONHEART_PAGE", type: "STATE", payload: st } }); },
  };
}
const playState = {
  site: "playok", tableId: 1, tableEpoch: 7, handSerial: 1, phase: "play",
  hand: ["2C", "3C"], legal_moves: ["2C", "3C"], completed_tricks: [], current_trick: null,
  match_scores: [0, 0, 0, 0], target_score: 75, pass_dir: "hold", received: [], passed_out: [],
};
{
  const h = contentHarness();
  h.state(playState);
  const a = h.calls.at(-1);
  h.state({ ...playState, legal_moves: ["3C"] });
  const b = h.calls.at(-1);
  assert.notEqual(a, b);
  a.respond({ ok: false, error: "late" });
  assert.equal([...h.timers.values()].filter(t => t.ms === 12000).length, 1);
  h.state({ ...playState, phase: "waiting" });
  b.respond({ ok: true, mode: "play", best_card: "3C", move_candidates: [] });
  assert.equal(h.posted.some(m => m.type === "HIGHLIGHT"), false);
  h.state({ ...playState, history_complete: false });
  assert.equal(h.calls.filter(c => c.msg.type === "IRONHEART_EVAL").length, 2);
  h.state({ ...playState, phase: "lobby", tableId: undefined, match_scores: [0, 0, 0, 0] });
  const log = h.calls.find(c => c.msg.type === "IRONHEART_LOG_HAND").msg.payload;
  assert.equal(log.end_match_scores, undefined);
  assert.equal(log.decisions.at(-1).error_kind, "incomplete_history");
  assert.equal(log.decisions.at(-1).best_card, "2C");
  console.log("PASS Test 14: late replies preserve the next watchdog, reconnect uses legal cards, lobby scores stay out of logs");
}

{
  // Exercise both engine routes in the service worker with real bundled WASM
  // and an HTTP-200 native response that rejected the request.
  let listener;
  const sandbox = {
    chrome: { runtime: { getURL: p => p, onMessage: { addListener(fn) { listener = fn; } } } },
    crypto: globalThis.crypto, WebAssembly, TextEncoder, TextDecoder, AbortController, clearTimeout, performance,
    setTimeout(fn, ms) { return setTimeout(fn, ms === 6000 ? 5 : ms); },
    console: { ...console, info() {}, log() {} },
    async fetch(url, options) {
      if (url === "http://mock-timeout/eval") return new Promise((_, reject) =>
        options.signal.addEventListener("abort", () => reject(new Error("test native timeout")), { once: true })
      );
      if (url.endsWith("/eval")) return { ok: true, json: async () => ({ ok: false, error: "native rejected" }) };
      const bytes = fs.readFileSync(path.join("extension", url));
      return { ok: true, arrayBuffer: async () => bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) };
    },
  };
  vm.runInNewContext(fs.readFileSync("extension/background.js", "utf8"), sandbox);
  const send = msg => new Promise(resolve => listener(msg, {}, resolve));
  const result = await send({ type: "IRONHEART_EVAL", engine: "native", payload: {
    ...playState, mode: "play", bot: "gm-fast", hand: ["2C","3C","4C","5C","6C","7C","8C","9C","TC","JC","QC","KC","AC"],
    objective: "winner_take_all",
  } });
  assert.equal(result.ok, true);
  assert.equal(result.backend, "wasm");
  assert.equal(result.best_card, "2C");
  assert.equal(result.native_fallback_reason, "native rejected");
  for (const [scores, expected] of [[[10, 60, 55, 52], 1], [[65, 0, 60, 50], -1]]) {
    const r = await send({ type: "IRONHEART_MOON_CHOICE", engine: "native", payload: {
      match_scores: scores, target_score: 75, objective: "winner_take_all", shooter: 0,
    } });
    assert.equal(r.ok, true);
    assert.equal(r.choice, expected);
  }
  const b9 = await send({type:"IRONHEART_MOON_CHOICE", engine:"wasm", payload:{
    match_scores:[43,34,17,62], target_score:75, objective:"playok75_wta", shooter:0,
  }});
  assert.deepEqual(Array.from(b9.plus_26_utility), [50,0,50,0]);
  assert.match(b9.engine_build, /^wasm-sha256-[0-9a-f]{64}$/);
  const timedOut = await send({ type: "IRONHEART_MOON_CHOICE", engine: "native", nativeUrl: "http://mock-timeout",
    payload: { match_scores: [10, 60, 55, 52], target_score: 75, objective: "winner_take_all" } });
  assert.equal(timedOut.choice, 1);
  assert.equal(timedOut.native_fallback_reason, "test native timeout");
  console.log("PASS Test 15: native rejection and timeout fall back to bundled WASM for play and moon choices");
}
{
  const h = contentHarness();
  const tricks = Array.from({ length: 13 }, (_, i) => ({ leader: 0, cards: Array.from("CDHS", suit => "23456789TJQKA"[i] + suit) }));
  const final = { ...playState, phase: "waiting", hand: [], completed_tricks: tricks };
  h.state(playState);
  h.state(final);
  assert.equal(h.calls.some(c => c.msg.type === "IRONHEART_LOG_HAND"), false);
  assert.equal([...h.timers.values()].some(t => t.ms === 6000), false);
  h.state({ ...final, match_scores: [-26, 0, 0, 0] });
  const logs = h.calls.filter(c => c.msg.type === "IRONHEART_LOG_HAND");
  assert.equal(logs.length, 1);
  assert.deepEqual(Array.from(logs[0].msg.payload.end_match_scores), [-26, 0, 0, 0]);
  console.log("PASS Test 16: delayed moon settlement is recorded once with the actual score");
}

{
  const h = createHarness();
  seat(h.serverSend, 14);
  h.serverSend(frame(14, [14, 1, 0, 0]));
  const previous = h.latestState.actionKey;
  h.serverSend({ i: [88, 14, 4, 8, 0] });
  h.serverSend({ i: [88, 14, 4, 1, 0] });
  const allClubs = Array.from({ length: 13 }, (_, i) => encodeCardRaw(i + 2, 2));
  h.serverSend(frame(14, rack(allClubs)));
  assert.equal(h.latestState.phase, "waiting");
  h.hudSend({ type: "MOON_CHOICE", choice: -1, actionKey: previous });
  assert.equal(h.sentPackets.length, 0);
  h.serverSend(frame(14, turn));
  assert.equal(h.latestState.phase, "play");
  assert.equal(h.latestState.pass_dir, "hold");
  assert.equal(h.latestState.history_complete, true);
  console.log("PASS Test 17: same-table rematch with hold deal starts without stale moon prompt or pass clues");
}
{
  const listeners = new Map();
  const posted = [], clicks = [], timers = [];
  const rect = () => ({ left: 0, top: 0, width: 10, height: 10 });
  const cards = Array.from({ length: 13 }, (_, i) => ({
    card: { suit: "c", rank: i + 2, playable: i === 0 },
    classList: { contains: c => c === "up" || c === "bottom" },
    getBoundingClientRect: rect,
    dispatchEvent(e) { if (e.type === "click") clicks.push(i); },
  }));
  let showPass = false;
  const passBtn = {
    classList: { contains: c => c === "left" }, getBoundingClientRect: rect,
    dispatchEvent(e) { if (e.type === "click") clicks.push("pass"); },
  };
  const window = {
    addEventListener: (type, fn) => listeners.set(type, fn),
    postMessage: msg => posted.push(msg.payload),
    getComputedStyle: () => ({ opacity: "1" }),
  };
  const document = {
    getElementById: id => id === "passCards" && showPass ? passBtn : null,
    querySelector: () => null,
    querySelectorAll: selector => selector === "#play-page .card" ? cards : [],
    contains: el => cards.includes(el),
  };
  const hud = msg => listeners.get("message")({ source: window, data: { source: "IRONHEART_HUD", ...msg } });
  vm.runInNewContext(fs.readFileSync("extension/page_bridge.js", "utf8"), {
    window, document, MutationObserver: class { observe() {} },
    MouseEvent: class { constructor(type) { this.type = type; } },
    setInterval() {}, setTimeout(fn) { timers.push(fn); },
  });
  hud({ type: "FORCE_SYNC" });
  assert.deepEqual(Array.from(posted.at(-1).legal_moves), ["2C"]);
  hud({ type: "PLAY_CARD", card: "AC" });
  assert.deepEqual(clicks, []);
  while (timers.length) timers.shift()();
  hud({ type: "PLAY_CARD", card: "2C" });
  assert.deepEqual(clicks, [0]);
  while (timers.length) timers.shift()();
  showPass = true;
  // Ignore each requested selection and leave a different triple selected.
  cards.slice(5, 8).forEach(el => { el.card.selected = true; });
  hud({ type: "PASS_CARDS", cards: ["2C", "3C", "4C"] });
  for (let i = 0; i < 20; i++) {
    while (timers.length) timers.shift()();
    await new Promise(resolve => setImmediate(resolve));
  }
  assert.equal(clicks.includes("pass"), false);
  console.log("PASS Test 18: shared CardGames HUD uses UI legality and never submits a different selected triple");
}
{
  const shared = new Map();
  const h = createHarness(shared);
  const tid = 32;
  const scoreRow = [1, 1, 34, 27, 40, 56]; // four absolute seat scores
  const prompt = [14, 0, 0, 0, 7, 1, 0, 1, 129, 1, 1]; // follow diamonds
  function identify(send, target = 75) {
    seat(send, tid);
    send({i:[89, tid, target], s:["nop"]});
  }
  function withScores(tlv, scores = scoreRow, active = 0) {
    return {i:[90, tid, tlv.length + 2, active, 8, ...tlv, ...scores]};
  }
  const raw = encodeCardRaw;
  const before = [raw(2,2), ...Array.from({length:12}, (_,i) => raw(i+2,1))];
  const received = [raw(8,0), raw(9,0), raw(10,0)];
  const post = before.slice(0,10).concat(received);
  const later = post.slice(1);
  identify(h.serverSend);
  h.serverSend(withScores([...rack(before), 14,0,4,0,6,1,0,1,3,0])); // across
  h.serverSend(withScores(rack(before.slice(0,10))));
  const passed = createHarness(new Map(shared));
  identify(passed.serverSend);
  const onlyTwoClubs = [14,0,0,0,7,1,0,1,385,1,raw(2,2)];
  passed.serverSend(withScores([...rack(post), ...onlyTwoClubs]));
  assert.equal(passed.latestState.pass_dir, "across");
  assert.deepEqual(Array.from(passed.latestState.received), ["8H","9H","TH"]);
  h.serverSend(withScores([...rack(post), ...turn]));
  const first = [raw(2,2), 128+raw(3,2), 256+raw(4,2), 384+raw(5,2)];
  h.serverSend(withScores([...rack(later), 11,4,...first], scoreRow, 3));
  const lead = 384+raw(14,1);
  h.serverSend(withScores([11,1,lead,...prompt]));
  const original = h.latestState;
  assert.equal(original.history_complete, true);
  assert.equal(original.pass_dir, "across");
  assert.equal(original.passed_out.length, 3);
  const snapshot = new Map(shared);
  assert.ok(snapshot.has("ironheart.playok.active-hand.v1"));
  function assertRestored(st) {
    assert.equal(st.history_complete, true);
    for (const key of ["tableEpoch","handSerial","pass_dir","received","passed_out","completed_tricks","current_trick","legal_moves"]) {
      assert.deepEqual(JSON.parse(JSON.stringify(st[key])), JSON.parse(JSON.stringify(original[key])), key);
    }
  }
  // Reconnect after an already recorded lead, including the repeated public card.
  h.socket.emit("close", {});
  h.advance(2000);
  const newSocket = h.reconnect();
  identify(newSocket);
  newSocket(withScores([...rack(later), 11,1,lead,...prompt]));
  assertRestored(h.latestState);
  // A new page can receive the score, option and turn in separate frames.
  const reload = createHarness(new Map(snapshot));
  reload.advance(7000);
  seat(reload.serverSend, tid);
  reload.serverSend(frame(tid, [...rack(later),11,1,lead,...prompt]));
  assert.equal(reload.latestState.history_complete, false);
  reload.serverSend(withScores([]));
  reload.serverSend({i:[89, tid, 75],s:["nop"]});
  assertRestored(reload.latestState);
  // Storage can be disabled. The socket can still recover from this page's memory.
  const denied = {has() { throw new Error("storage disabled"); }, set() { throw new Error("storage disabled"); }};
  const memory = createHarness(denied);
  identify(memory.serverSend);
  memory.serverSend(withScores([...rack(before), 14,0,4,0,6,1,0,1,3,0]));
  memory.serverSend(withScores([...rack(post), ...turn]));
  memory.serverSend(withScores([...rack(later),11,4,...first], scoreRow, 3));
  memory.serverSend(withScores([11,1,lead,...prompt]));
  memory.socket.emit("close", {});
  const reconnect = memory.reconnect();
  identify(reconnect);
  reconnect(withScores([...rack(later),11,1,lead,...prompt]));
  assertRestored(memory.latestState);
  // A different board, target, deal, contradictory suit mask or owner fails closed.
  for (const [cards, scores, target, mask, publicLead] of [
    [later, [1,1,35,27,40,56],75,prompt,lead],
    [later, scoreRow,100,prompt,lead],
    [[raw(14,3),...later.slice(1)],scoreRow,75,prompt,lead],
    [later,scoreRow,75,turn,lead],
    [later,scoreRow,75,prompt,lead-128],
  ]) {
    const other = createHarness(new Map(snapshot));
    identify(other.serverSend, target);
    other.serverSend(withScores([...rack(cards),11,1,publicLead,...mask], scores));
    assert.equal(other.latestState.history_complete, false);
    assert.equal(other.latestState.passed_out.length, 0);
    assert.equal(other.latestState.completed_tricks.length, 0);
  }
  console.log("PASS Test 19: duplicate frames, refreshed seat/board/target and site mask verify cached history and across pass");
}
{
  const h = contentHarness();
  h.state(playState);
  const first = h.calls.at(-1);
  h.state({...playState, legal_moves:["3C"]});
  const second = h.calls.at(-1);
  second.respond({ok:true, mode:"play", best_card:"3C", backend:"native", engine_build:"native-test", move_candidates:[]});
  h.state({...playState, phase:"lobby"});
  const hand = h.calls.find(c => c.msg.type === "IRONHEART_LOG_HAND").msg.payload;
  assert.notEqual(first.msg.payload.request_id, second.msg.payload.request_id);
  assert.deepEqual(Array.from(hand.request_ids), [first.msg.payload.request_id, second.msg.payload.request_id]);
  assert.equal(hand.record_id, first.msg.payload.hand_record_id);
  assert.equal(hand.decisions[0].request_id, second.msg.payload.request_id);
  assert.equal(hand.decisions[0].engine_build, "native-test");
  console.log("PASS Test 20: superseded and completed evals join to the exact hand record");
}
{
  const h = createHarness();
  seat(h.serverSend, 42);
  const prompt = frame(42, [...rack([encodeCardRaw(2,2), encodeCardRaw(3,2)]), ...turn]);
  h.serverSend(frame(42, [14,1978]));
  h.serverSend(prompt);
  assert.equal(h.latestState.phase, "play", "a fresh legal prompt supersedes the trick sweep");
  const command = {type:"PLAY_CARD", card:"2C", actionKey:h.latestState.actionKey};
  h.hudSend(command);
  h.advance(1500);
  h.serverSend(prompt);
  h.hudSend(command);
  assert.equal(h.sentPackets.filter(p => p.i[0] === 92).length, 1, "echo without state advance cannot authorize a second card");
  h.serverSend(frame(42, [], 1));
  h.serverSend(frame(42, [], 0));
  assert.equal(h.latestState.phase, "waiting", "return of active seat alone cannot reuse prior rules");
}
{
  const h = createHarness();
  seat(h.serverSend, 47);
  const two = encodeCardRaw(2,2), three = encodeCardRaw(3,2);
  h.serverSend(frame(47, [...rack([two,three]), ...turn]));
  h.hudSend({type:"PLAY_CARD", card:"2C", actionKey:h.latestState.actionKey});
  assert.equal(h.postedEvents.filter(e => e.event === "submitted_card_seen").length, 0);
  h.serverSend(frame(47, [11,1,two], 1));
  assert.equal(h.postedEvents.filter(e => e.event === "submitted_card_seen").length, 1);
  h.serverSend(frame(47, turn));
  h.serverSend(frame(47, rack([three])));
  assert.equal(h.latestState.phase, "play", "next turn prompt may precede the smaller rack");
  h.hudSend({type:"PLAY_CARD", card:"3C", actionKey:h.latestState.actionKey});
  assert.equal(h.sentPackets.at(-1).i[4], three);
  h.hudSend({type:"SET_AUTO_JOIN", enabled:true});
  h.socket.emit("close", {});
  h.advance(60000);
  assert.equal(h.reloadCount, 0);
  assert.equal(h.hrefAssigned, null);
}
{
  const h = createHarness();
  seat(h.serverSend, 48);
  const two = encodeCardRaw(2,2), three = encodeCardRaw(3,2);
  h.serverSend(frame(48, [...rack([two,three]), ...turn]));
  h.hudSend({type:"PLAY_CARD", card:"2C", actionKey:h.latestState.actionKey});
  h.serverSend(frame(48, [11,1,two]));
  h.serverSend(frame(48, turn));
  h.serverSend(frame(48, rack([three])));
  assert.equal(h.latestState.phase, "play", "same-seat fresh prompt survives delayed rack");
  h.hudSend({type:"PLAY_CARD", card:"3C", actionKey:h.latestState.actionKey});
  assert.equal(h.sentPackets.filter(p => p.i[0] === 92).length, 2);
}
{
  for (const [subtype, command] of [[2,{type:"CONFIRM_OK"}],[1,{type:"MOON_CHOICE",choice:-1}]]) {
    const h = createHarness();
    seat(h.serverSend, 49);
    const prompt = frame(49, [14,subtype,0,0]);
    h.serverSend(prompt);
    const oldKey = h.latestState.actionKey;
    h.hudSend({...command, actionKey:oldKey});
    h.serverSend(prompt);
    h.hudSend({...command, actionKey:h.latestState.actionKey});
    assert.equal(h.sentPackets.filter(p => p.i[0] === 92).length, 1, "duplicate prompt remains suppressed");
    h.serverSend(frame(49, [14,1978]));
    h.serverSend(prompt);
    assert.notEqual(h.latestState.actionKey, oldKey, "new turn has a new command identity");
    h.hudSend({...command, actionKey:oldKey});
    assert.equal(h.sentPackets.filter(p => p.i[0] === 92).length, 1, "old-turn command is stale");
    h.hudSend({...command, actionKey:h.latestState.actionKey});
    assert.equal(h.sentPackets.filter(p => p.i[0] === 92).length, 2, "distinct turn can submit");
  }
}
{
  // Test 25: Post-match Start clicked at t=10s (Ka|=8) must NOT be ambushed by 12s rematch timeout (2b).
  const h = createHarness();
  h.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
  h.serverSend({ i: [32, 0], s: ["dublin (40)"] });
  h.hudSend({ type: "SET_AUTO_JOIN", enabled: true, allowJack: false });
  h.serverSend({ i: [73, 214] });
  h.serverSend({ i: [88, 214, 4, 1, 0] }); // in-game
  h.advance(5000);
  h.serverSend({ i: [88, 214, 4, 4, 0] }); // match ended, waiting for 4th player (ja&8 === 0)
  h.advance(9500); // 9.5s after match end -> 4th player sits down, canClickStart turns on!
  h.clearSent();
  h.serverSend({ i: [88, 214, 4, 8, 0] }); // all 4 seated, canClickStart = true
  h.advance(2500); // autoJoinTick clicks Start ([85, 214])
  assert.ok(h.sentPackets.some(p => p.i[0] === 85 && p.i[1] === 214), "must click Start when table refills");
  h.serverSend({ i: [88, 214, 12, 8, 0] }); // server acknowledges Ka|=8 (alreadyClickedStart)
  h.clearSent();
  h.advance(5000); // now 17s after matchEndedAt (>12s), only 5s after startClickedAt (<15s)
  assert.equal(h.sentPackets.some(p => p.i[0] === 73 && p.i[1] === 214), false, "must NOT leave at 12s after clicking Start");
  console.log("PASS Test 25: post-match Start click is not ambushed by 12s rematch timeout");
}
{
  // Test 26: If a rematch starts in-flight AFTER leaveTable sent [73, tid] (before op=74),
  // table state & mySeat remain intact so Hand 1 pass prompt still fires (no silent 2-min boot!).
  const h = createHarness();
  h.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
  h.serverSend({ i: [32, 0], s: ["dublin (40)"] });
  h.serverSend({ i: [70, 209, 0, 1, 1, 1, 0], s: ["75, 7m", "a", "b", "c", ""] });
  h.hudSend({ type: "SET_AUTO_JOIN", enabled: true, allowJack: false });
  h.serverSend({ i: [73, 214] });
  h.serverSend({ i: [88, 214, 4, 1, 0] }); // in-game match 1
  h.advance(5000);
  h.serverSend({ i: [88, 214, 4, 4, 0] }); // match 1 ended
  h.advance(14000); // 2b fires leaveTable(214) -> sends [73, 214], NO [74, 214] yet!
  assert.ok(h.sentPackets.some(p => p.i[0] === 73 && p.i[1] === 214), "sent leave [73, 214]");
  h.clearSent();
  // While waiting for [74, 214], must NOT try to join another lobby table (#209)!
  h.advance(2500);
  assert.equal(h.sentPackets.some(p => p.i[0] === 72), false, "must not join another table before op=74 confirms leave");
  // Server starts rematch in-flight on #214 instead of closing it!
  const hand13 = Array.from({ length: 13 }, (_, i) => encodeCardRaw(i + 2, 2));
  const passPrompt = [14, 0, 1, 0, 6, 1, 0, 1, 3, 0]; // unrestricted 3-card left pass
  h.serverSend({ i: [88, 214, 4, 1, 0] }); // nowInGame!
  h.serverSend(frame(214, [...rack(hand13), ...passPrompt], 0));
  assert.equal(h.latestState.tableId, 214, "must remain bound to #214");
  assert.equal(h.latestState.mySeat, 0, "mySeat must remain intact");
  assert.equal(h.latestState.phase, "pass", "must publish pass phase on Hand 1");
  assert.equal(h.latestState.hand.length, 13, "must retain full 13-card rack");
  h.hudSend({ type: "PASS_CARDS", cards: ["2C", "3C", "4C"], actionKey: h.latestState.actionKey });
  assert.ok(h.sentPackets.some(p => p.i[0] === 92 && p.i[1] === 214), "must submit Hand 1 pass");
  console.log("PASS Test 26: in-flight rematch after leaveTable keeps mySeat and submits Hand 1 pass");
}
{
  // Test 27: Rematch op=90 (Hand 1 deal + pass prompt) arriving BEFORE op=88 (ja: 0->1)
  // must NOT be wiped by op=88's rematch reset.
  const h = createHarness();
  seat(h.serverSend, 212);
  h.serverSend({ i: [88, 212, 4, 4, 0] }); // match 1 ended (matchEndedAt set)
  h.advance(1000);
  const hand13 = Array.from({ length: 13 }, (_, i) => encodeCardRaw(i + 2, 1));
  const passPrompt = [14, 0, 1, 0, 6, 1, 0, 1, 3, 0];
  h.serverSend(frame(212, [...rack(hand13), ...passPrompt], 0)); // op=90 arrives first!
  h.serverSend({ i: [88, 212, 4, 1, 0] }); // op=88 arrives second!
  assert.equal(h.latestState.phase, "pass", "op=88 must not wipe freshly dealt Hand 1 pass prompt");
  assert.equal(h.latestState.hand.length, 13, "op=88 must not wipe freshly dealt 13-card rack");
  console.log("PASS Test 27: rematch op=90 arriving before op=88 preserves Hand 1 rack and prompt");
}
{
  // Test 28: Multi-tab Auto-Join guard — active game in Tab A (even with Auto-Join OFF) pauses Tab B;
  // leader lock prevents simultaneous lobby joins; closing table or pagehide releases lock cleanly.
  const sharedLs = new Map();
  const bcPeers = new Set();
  const clock = { now: 1_700_000_000_000 };
  const advanceTabs = (tabs, totalMs, stepMs = 500) => {
    const end = clock.now + totalMs;
    while (clock.now < end) {
      const target = Math.min(end, clock.now + stepMs);
      for (const tab of tabs) tab.runTimersUntil(target);
    }
  };

  const tabA = createHarness(new Map(), { localStorageMap: sharedLs, bcPeers, clock });
  const tabB = createHarness(new Map(), { localStorageMap: sharedLs, bcPeers, clock });

  for (const tab of [tabA, tabB]) {
    tab.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
    tab.serverSend({ i: [32, 0], s: ["amsterdam (40)"] });
    tab.serverSend({ i: [70, 224, 0, 1, 1, 1, 0], s: ["75, 7m", "a", "b", "c", ""] });
  }

  // Tab A enters active game #201 with Auto-Join OFF
  tabA.serverSend({ i: [73, 201] });
  tabA.serverSend({ i: [88, 201, 4, 1, 0] });

  // Tab B turns Auto-Join ON in lobby: must pause and NOT join #224
  tabB.hudSend({ type: "SET_AUTO_JOIN", enabled: true, allowJack: false });
  assert.equal(tabB.latestState.auto_join_paused, true, "Tab B must pause while Tab A is playing #201");
  assert.match(tabB.latestState.auto_join_status, /201/, "pause status must identify active table #201");
  advanceTabs([tabA, tabB], 8000);
  assert.equal(tabB.sentPackets.some(p => p.i[0] === 72 || p.i[0] === 71 || p.i[0] === 20), false, "paused Tab B must not join/create/switch");

  // Tab A closes #201 (op=74): Tab B resumes Auto-Join and joins #224!
  tabA.serverSend({ i: [74, 201] });
  advanceTabs([tabA, tabB], 2500);
  assert.equal(tabB.latestState.auto_join_paused, false, "Tab B must resume after Tab A closes #201");
  assert.ok(tabB.sentPackets.some(p => p.i[0] === 72 && p.i[1] === 224), "Tab B must join #224 once Tab A releases");

  // Tab C opens in lobby while Tab B holds leader lock -> Tab C pauses until Tab B unloads (pagehide)
  const tabC = createHarness(new Map(), { localStorageMap: sharedLs, bcPeers, clock });
  tabC.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
  tabC.serverSend({ i: [32, 0], s: ["amsterdam (40)"] });
  tabC.serverSend({ i: [70, 225, 0, 1, 1, 1, 0], s: ["75, 7m", "d", "e", "f", ""] });
  tabC.hudSend({ type: "SET_AUTO_JOIN", enabled: true, allowJack: false });
  assert.equal(tabC.latestState.auto_join_paused, true, "Tab C must pause while Tab B holds leader lease");
  assert.equal(tabC.sentPackets.some(p => p.i[0] === 72), false);

  tabB.emitWindow("pagehide");
  advanceTabs([tabC], 2500);
  assert.equal(tabC.latestState.auto_join_paused, false, "Tab C must resume immediately after Tab B pagehide");
  assert.ok(tabC.sentPackets.some(p => p.i[0] === 72 && p.i[1] === 225), "Tab C must join #225 after Tab B unloads");
  console.log("PASS Test 28: multi-tab Auto-Join guard pauses on active game/leader lock and releases on op=74/pagehide");
}
{
  // Test 29: Multi-tab lease TTL expiration (11s) prevents deadlock if a tab crashes without pagehide.
  const sharedLs = new Map();
  const clock = { now: 1_700_000_000_000 };
  const tabA = createHarness(new Map(), { localStorageMap: sharedLs, clock });
  const tabB = createHarness(new Map(), { localStorageMap: sharedLs, clock });

  tabA.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
  tabA.serverSend({ i: [73, 201] });
  tabA.serverSend({ i: [88, 201, 4, 1, 0] }); // writes active_game lease at t=0

  tabB.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
  tabB.serverSend({ i: [32, 0], s: ["amsterdam (40)"] });
  tabB.serverSend({ i: [70, 224, 0, 1, 1, 1, 0], s: ["75, 7m", "a", "b", "c", ""] });
  tabB.hudSend({ type: "SET_AUTO_JOIN", enabled: true, allowJack: false });
  assert.equal(tabB.latestState.auto_join_paused, true);

  // Advance Tab B ONLY (Tab A crashed and stops refreshing heartbeat)
  tabB.advance(8000);
  assert.equal(tabB.latestState.auto_join_paused, true, "lease remains valid under 11s TTL");
  assert.equal(tabB.sentPackets.some(p => p.i[0] === 72), false);

  tabB.advance(4500); // > 11s TTL elapsed
  assert.equal(tabB.latestState.auto_join_paused, false, "stale lease expires cleanly after 11s TTL");
  assert.ok(tabB.sentPackets.some(p => p.i[0] === 72 && p.i[1] === 224), "Tab B resumes and joins #224");
  console.log("PASS Test 29: crashed tab lease expires cleanly after TTL without deadlocking Auto-Join");
}
{
  // Test 30: Seated waiting Tab B must NOT click Start [85] (and content.js must NOT auto-DEAL_OR_NEXT)
  // while Tab A is in an active game.
  const sharedLs = new Map();
  const bcPeers = new Set();
  const clock = { now: 1_700_000_000_000 };
  const tabA = createHarness(new Map(), { localStorageMap: sharedLs, bcPeers, clock });
  const tabB = createHarness(new Map(), { localStorageMap: sharedLs, bcPeers, clock });

  tabA.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
  tabA.serverSend({ i: [73, 201] });
  tabA.serverSend({ i: [88, 201, 4, 1, 0] });

  tabB.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
  tabB.serverSend({ i: [73, 224] });
  tabB.serverSend({ i: [88, 224, 4, 8, 0] }); // seated 4/4 waiting, canClickStart = true
  tabB.hudSend({ type: "SET_AUTO_JOIN", enabled: true, allowJack: false });
  tabB.advance(5000);
  assert.equal(tabB.latestState.auto_join_paused, true);
  assert.equal(tabB.sentPackets.some(p => p.i[0] === 85), false, "paused Tab B must not click Start [85]");

  const ch = contentHarness();
  ch.state({ ...playState, phase: "deal", auto_join_paused: true, auto_join_status: "Paused: playing #201 in another tab" });
  assert.equal(ch.posted.some(m => m.type === "DEAL_OR_NEXT"), false);
  // Also test content.js when autoDeal: true is loaded from storage: auto_join_paused must suppress DEAL_OR_NEXT!
  {
    const posted2 = [], timers2 = new Map(), listeners2 = {};
    let tid2 = 0;
    const win2 = {
      location: { hostname: "www.playok.com" },
      addEventListener(type, fn) { listeners2[type] = fn; },
      postMessage(msg) { posted2.push(msg); },
    };
    const chrome2 = {
      storage: { local: { get(_keys, cb) { cb({ ironheart_settings: { autoDeal: true, autoPlay: true, upgradedToUltraV42: true, upgradedToV5Engine: true } }); }, set() {} } },
      runtime: { id: "test", sendMessage() {} },
    };
    const fakeEl = () => ({ style: {}, classList: { add() {}, toggle() {} }, addEventListener() {}, appendChild() {} });
    vm.runInNewContext(fs.readFileSync("extension/content.js", "utf8"), {
      window: win2, chrome: chrome2, crypto: globalThis.crypto, console,
      document: {
        getElementById: () => null,
        createElement: () => ({ ...fakeEl(), querySelector: fakeEl }),
        body: { appendChild() {} },
      },
      setTimeout(fn, ms) { timers2.set(++tid2, { fn, ms }); return tid2; },
      clearTimeout(id) { timers2.delete(id); },
      setInterval() { return 1; },
    });
    await new Promise(r => setImmediate(r));
    posted2.length = 0;
    listeners2.message({ source: win2, data: { source: "IRONHEART_PAGE", type: "STATE", payload: { ...playState, phase: "deal", auto_join_paused: true, auto_join_status: "Paused: playing #201 in another tab" } } });
    for (const t of timers2.values()) t.fn();
    assert.equal(posted2.some(m => m.type === "DEAL_OR_NEXT"), false, "content.js must NOT auto-DEAL_OR_NEXT when auto_join_paused is true");
  }
  console.log("PASS Test 30: seated second tab pauses Start [85] while another tab is in an active game");
}
{
  // Test 31: Spectator Case 3 leaves an already-in-game table (mySeat=-1, ja&1=1, gameOutcome=8)
  // and passes retryUiClose=true on the 4s retry to click the close "X" button.
  let closeClicks = 0;
  const fakeCloseBtn = { textContent: "X", offsetParent: {}, click() { closeClicks++; } };
  const h = createHarness(new Map(), { buttons: [fakeCloseBtn] });
  h.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
  h.serverSend({ i: [32, 0], s: ["amsterdam (40)"] });
  h.serverSend({ i: [73, 150] });
  h.serverSend({ i: [88, 150, 0, 1, -1] }); // spectating live game (ja=1, mySeat=-1, gameOutcome=8)
  h.hudSend({ type: "SET_AUTO_JOIN", enabled: true, allowJack: false });

  assert.ok(h.sentPackets.some(p => p.i[0] === 73 && p.i[1] === 150), "spectator must send [73, 150] even when ja&1=1");
  assert.equal(closeClicks, 0, "initial leave must not click X");
  h.clearSent();
  h.advance(4500);
  assert.ok(h.sentPackets.some(p => p.i[0] === 73 && p.i[1] === 150), "4s retry must re-send [73, 150]");
  assert.equal(closeClicks, 1, "Case 3 4s retry must pass retryUiClose=true and click X");
  console.log("PASS Test 31: spectator leaves live-game table and clicks X on 4s retry");
}
{
  // Test 32: Watchdog 1a (ja&1!==0, gameOutcome!==8, >45s post-match) retries with retryUiClose=true without spamming watchdog_recovery,
  // and recovers via page reload if still stuck >30s after first leave.
  let closeClicks = 0;
  const fakeCloseBtn = { textContent: "X", offsetParent: {}, click() { closeClicks++; } };
  const h = createHarness(new Map(), { buttons: [fakeCloseBtn] });
  h.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
  h.serverSend({ i: [73, 180] });
  h.serverSend({ i: [88, 180, 4, 1, 0] });
  h.hudSend({ type: "SET_AUTO_JOIN", enabled: true, allowJack: false });
  // Match ends with terminal outcome=0 in op=90 while ja&1 remains 1
  h.serverSend({ i: [90, 180, 2, 0, 0, 0] });
  // Even if an op=88 with ja=1 arrives, matchEndedAt must NOT be wiped when gameOutcome !== 8
  h.serverSend({ i: [88, 180, 4, 1, 0] });

  h.advance(46500);
  assert.equal(h.sentPackets.filter(p => p.i[0] === 73 && p.i[1] === 180).length, 1, "Watchdog 1a sends initial [73, 180]");
  assert.equal(closeClicks, 0);
  assert.equal(h.postedEvents.filter(e => e.event === "watchdog_recovery" && e.reason === "post_match_stuck_in_game").length, 1);

  h.advance(4500);
  assert.equal(closeClicks, 1, "Watchdog 1a 4s retry passes retryUiClose=true");
  assert.equal(h.postedEvents.filter(e => e.event === "watchdog_recovery" && e.reason === "post_match_stuck_in_game").length, 1, "must not spam watchdog_recovery");

  h.advance(27000); // >30s since first leave -> recoverToLobby reloads even though ja&1=1 (gameOutcome!==8)
  assert.equal(h.reloadCount, 1, "recoverToLobby must reload stuck terminal post-match table");
  console.log("PASS Test 32: Watchdog 1a preserves matchEndedAt, retries with X at 4s, and hard-recovers at 30s");
}
{
  // Test 33: Match 1 pass direction ('left') must NOT leak into Match 2 Hand 1 when Match 2 op=90 arrives before op=88.
  const h = createHarness();
  seat(h.serverSend, 215);
  const hand13a = Array.from({ length: 13 }, (_, i) => encodeCardRaw(i + 2, 2));
  // Match 1 Hand 1: left pass (pc=3)
  h.serverSend(frame(215, [...rack(hand13a), 14, 0, 3, 0, 6, 1, 0, 1, 3, 0], 0));
  assert.equal(h.latestState.pass_dir, "left");
  // Simulate 1 trick played so isNewDeal triggers on next deal
  h.serverSend(frame(215, [11, 4, hand13a[0], 128 + encodeCardRaw(3, 1), 256 + encodeCardRaw(4, 1), 384 + encodeCardRaw(5, 1)]));
  assert.equal(h.latestState.completed_tricks.length, 1);
  // Match 1 ends
  h.serverSend({ i: [88, 215, 4, 4, 0] });
  h.advance(1000);
  // Match 2 Hand 1 op=90 arrives BEFORE op=88, with pc=0 (missing pass dir)
  const hand13b = Array.from({ length: 13 }, (_, i) => encodeCardRaw(i + 2, 1));
  h.serverSend(frame(215, [...rack(hand13b), 14, 0, 0, 0, 6, 1, 0, 1, 3, 0], 0));
  h.serverSend({ i: [88, 215, 4, 1, 0] });
  assert.equal(h.latestState.phase, "pass");
  assert.equal(h.latestState.pass_dir, "hold", "Match 2 Hand 1 must NOT infer 'right' from Match 1's cleared pass cycle");
  console.log("PASS Test 33: Match 1 pass cycle cleared on match end so Match 2 op=90 never leaks stale pass_dir");
}
{
  // Test 34: Leading QS before hearts are broken must be treated as legal by prefixLegal
  // (matches src/core/rules.rs:96-101 where non_hearts includes QS when non-penalty cards exist).
  // PlayOK suits: 0=H, 1=D, 2=C, 3=S; ranks 2..14.
  const shared = new Map();
  const h = createHarness(shared);
  const tid = 216;
  const scoreRow = [1, 1, 10, 20, 30, 40];
  function identify(send) {
    seat(send, tid);
    send({ i: [89, tid, 75], s: ["nop"] });
  }
  function withScores(tlv, active = 0) {
    return { i: [90, tid, tlv.length + 2, active, 8, ...tlv, ...scoreRow] };
  }
  const raw = encodeCardRaw;
  const c2 = raw(2, 2); // 2C
  const qs = raw(12, 3); // QS
  const h2 = raw(2, 0); // 2H
  const rest = [
    raw(3, 2), raw(4, 2), raw(5, 2), raw(6, 2), raw(7, 2),
    raw(8, 2), raw(9, 2), raw(10, 2), raw(11, 2), raw(12, 2),
  ];
  const full13 = [c2, qs, h2, ...rest];
  const later12 = [qs, h2, ...rest];
  // Rule type 1 (header = 1*128 + 1 = 129): allow suits [1=D, 2=C, 3=S] (exclude 0=Hearts) -> QS & clubs legal, 2H not!
  const leadNoHearts = [14, 0, 0, 0, 7, 1, 0, 1, 129, 3, 1, 2, 3];
  identify(h.serverSend);
  h.serverSend(withScores([...rack(full13), ...turn]));
  // Trick 0: seat 0 leads 2C, others play off-suit diamonds (no points) -> seat 0 wins trick 0, hearts NOT broken!
  const first = [c2, 128 + raw(3, 1), 256 + raw(4, 1), 384 + raw(5, 1)];
  h.serverSend(withScores([...rack(later12), 11, 4, ...first, ...leadNoHearts], 0));
  assert.equal(h.latestState.history_complete, true);
  assert.ok(h.latestState.legal_moves.includes("QS"), "server leadNoHearts mask must include QS");
  assert.ok(!h.latestState.legal_moves.includes("2H"), "server leadNoHearts mask must exclude 2H");
  // Reconnect on fresh harness sharing sessionStorage -> restoreHand checks sameRack(prefixLegal(copy, false), legalCodes)
  const hRec = createHarness(new Map(shared));
  identify(hRec.serverSend);
  hRec.serverSend(withScores([...rack(later12), ...leadNoHearts], 0));
  assert.equal(
    hRec.latestState.history_complete,
    true,
    "prefixLegal must allow leading QS before hearts are broken so reconnect restores full history",
  );
  console.log("PASS Test 34: Leading QS before hearts are broken is legal in prefixLegal (matches rules.rs)");
}
{
  // Test 35: recoverToLobby() primes kbeta=hr + kbexp=0 cookies, strips #tableId via replaceState,
  // and calls location.reload() (so PlayOK re-enters the live Hearts client instead of kicking back
  // to the main "Start Hearts" landing screen or hanging on a no-op hash navigation).
  const h = createHarness(new Map(), { hash: "#118" });
  h.hudSend({ type: "SET_AUTO_JOIN", enabled: true, allowJack: false });
  h.socket.readyState = 3; // CLOSED
  h.socket.emit("close", { code: 1006, reason: "network" });
  h.advance(49000); // >45s WS disconnect -> triggers recoverToLobby() + 450ms timer
  assert.equal(h.reloadCount, 1, "recoverToLobby must call location.reload() even when #hash was set");
  assert.ok(h.cookiesSet.includes("kbexp=0;path=/;"), "must prime kbexp=0 cookie before reload");
  assert.ok(h.cookiesSet.includes("kbeta=hr;path=/;"), "must prime kbeta=hr cookie before reload");
  assert.equal(h.windowName, "hr", "must set window.name='hr'");
  assert.deepEqual(h.replaceStateCalls, ["https://www.playok.com/en/hearts/"], "must strip #hash via replaceState");
  console.log("PASS Test 35: recoverToLobby primes kbeta=hr, strips #hash via replaceState, and reloads cleanly");
}
{
  // Test 36: Logged-in PlayOK main landing screen auto-enters Hearts client when Auto-Join is ON,
  // with a 20s anti-loop cooldown in sessionStorage.
  const startBtn = {
    offsetParent: {},
    getAttribute: (name) => (name === "onclick" ? "gstart('hr',0); return false;" : null),
  };
  const shared = new Map();
  const h = createHarness(shared, { skipWsOpen: true, domNodes: [startBtn] });
  h.hudSend({ type: "SET_AUTO_JOIN", enabled: true, allowJack: false });
  h.advance(5000);
  assert.equal(h.reloadCount, 1, "logged-in landing screen must auto-enter Hearts lobby via reload");
  assert.ok(h.cookiesSet.includes("kbeta=hr;path=/;"), "landing auto-enter must set kbeta=hr cookie");
  assert.ok(h.postedEvents.some((e) => e.event === "landing_autostart"), "must emit landing_autostart event");
  // Within 20s cooldown, must NOT reload again
  h.advance(10000);
  assert.equal(h.reloadCount, 1, "20s anti-loop cooldown must prevent rapid reload loops");
  console.log("PASS Test 36: Logged-in PlayOK landing screen auto-enters Hearts lobby with anti-loop cooldown");
}
{
  // Test 37: Logged-out PlayOK main landing screen (only guest kguest=1 button) NEVER auto-enters or reloads!
  const guestBtn = {
    offsetParent: {},
    getAttribute: (name) => (name === "onclick" ? "document.cookie='kguest=1;path=/'; gstart('hr',0); return false;" : null),
  };
  const h = createHarness(new Map(), { skipWsOpen: true, domNodes: [guestBtn] });
  h.hudSend({ type: "SET_AUTO_JOIN", enabled: true, allowJack: false });
  h.advance(30000);
  assert.equal(h.reloadCount, 0, "logged-out landing screen must NEVER auto-click guest or reload");
  console.log("PASS Test 37: Logged-out landing screen (kguest=1) never auto-reloads");
}
{
  // Test 38: Fix #1 — Post-match rematch EV gate leaves low-Elo anchors & guests instead of blindly clicking Start,
  // while still clicking Start to rematch strong rated tables.
  // Case A: Low-Elo anchor (exact L352->L361 scenario: rating=1220 vs [905, 1266, 1172])
  const hA = createHarness();
  hA.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
  hA.serverSend({ i: [31], s: ["set_cols", "5"] });
  hA.serverSend({ i: [33, 1220] });
  hA.serverSend({ i: [32, 0], s: ["#200... (20)"] });
  hA.serverSend({
    i: [27, 3, 0, 0, 202, 1220, 0, 202, 905, 0, 202, 1266, 0, 202, 1172, 0, 0, 1450],
    s: ["nickitak", "anchor905", "p1266", "p1172", "shark1450"],
  });
  hA.serverSend({ i: [70, 202, 0, 1, 1, 1, 1], s: ["100, 10m", "nickitak", "anchor905", "p1266", "p1172"] });
  hA.serverSend({ i: [73, 202] });
  hA.serverSend({ i: [88, 202, 4, 1, 0] }); // in-game
  hA.hudSend({ type: "SET_AUTO_JOIN", enabled: true, allowJack: false });
  hA.advance(3000);
  hA.clearSent();
  hA.serverSend({ i: [88, 202, 4, 8, 0] }); // match ended, all 4 seated (canClickStart = true)
  hA.advance(2500);
  assert.equal(hA.sentPackets.some(p => p.i[0] === 85 && p.i[1] === 202), false, "must NOT rematch low-Elo anchor table #202");
  assert.ok(hA.sentPackets.some(p => p.i[0] === 73 && p.i[1] === 202), "must leave low-Elo anchor table #202 post-match");

  // Case B: Strong rated table ([1520, 1480, 1610] vs rating=1220) -> MUST rematch (click Start [85])
  const hB = createHarness();
  hB.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
  hB.serverSend({ i: [31], s: ["set_cols", "5"] });
  hB.serverSend({ i: [33, 1220] });
  hB.serverSend({ i: [32, 0], s: ["#100... (30)"] });
  hB.serverSend({
    i: [27, 3, 0, 0, 203, 1220, 0, 203, 1520, 0, 203, 1480, 0, 203, 1610],
    s: ["nickitak", "s1", "s2", "s3"],
  });
  hB.serverSend({ i: [70, 203, 0, 1, 1, 1, 1], s: ["75, 7m", "nickitak", "s1", "s2", "s3"] });
  hB.serverSend({ i: [73, 203] });
  hB.serverSend({ i: [88, 203, 4, 1, 0] });
  hB.hudSend({ type: "SET_AUTO_JOIN", enabled: true, allowJack: false });
  hB.advance(3000);
  hB.clearSent();
  hB.serverSend({ i: [88, 203, 4, 8, 0] }); // match ended, canClickStart = true
  hB.advance(2500);
  assert.ok(hB.sentPackets.some(p => p.i[0] === 85 && p.i[1] === 203), "must click Start [85] to rematch strong table #203");
  assert.equal(hB.sentPackets.some(p => p.i[0] === 73 && p.i[1] === 203), false, "must NOT leave strong table #203");

  // Case C: Guest-contaminated table post-match -> MUST leave instead of rematching
  const hC = createHarness();
  hC.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
  hC.serverSend({ i: [31], s: ["set_cols", "5"] });
  hC.serverSend({ i: [33, 1220] });
  hC.serverSend({ i: [32, 0], s: ["#100... (20)"] });
  hC.serverSend({
    i: [27, 3, 0, 0, 204, 1220, 2, 204, 1200, 0, 204, 1300, 0, 204, 1350],
    s: ["nickitak", "g9999g", "r1", "r2"],
  });
  hC.serverSend({ i: [70, 204, 0, 1, 1, 1, 1], s: ["75, 7m", "nickitak", "g9999g", "r1", "r2"] });
  hC.serverSend({ i: [73, 204] });
  hC.serverSend({ i: [88, 204, 4, 1, 0] });
  hC.hudSend({ type: "SET_AUTO_JOIN", enabled: true, allowJack: false });
  hC.advance(3000);
  hC.clearSent();
  hC.serverSend({ i: [88, 204, 4, 8, 0] });
  hC.advance(2500);
  assert.equal(hC.sentPackets.some(p => p.i[0] === 85 && p.i[1] === 204), false, "must NOT rematch guest table #204");
  assert.ok(hC.sentPackets.some(p => p.i[0] === 73 && p.i[1] === 204), "must leave guest table #204 post-match");
  console.log("PASS Test 38: Post-match rematch gate skips low-Elo anchor & guest tables while rematching strong tables");
}
{
  // Test 39: Fix #2 — Rebalanced scoreLobbyTableForMaxElo prefers 2/4 strong rated tables over 3/4 weak/guest tables,
  // and prefers 1/4 rated tables over 3/4 all-guest tables.
  const h1 = createHarness();
  h1.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
  h1.serverSend({ i: [31], s: ["set_cols", "5"] });
  h1.serverSend({ i: [33, 1220] });
  h1.serverSend({ i: [32, 0], s: ["#100... (60)"] });
  h1.serverSend({
    i: [
      27, 3, 0,
      0, 301, 1650,
      0, 301, 1720,
      0, 302, 905,
      0, 302, 1150,
      0, 302, 1180,
      2, 303, 1200,
      2, 303, 1200,
      2, 303, 1200,
    ],
    s: ["shark1", "shark2", "low905", "low1150", "low1180", "g1111g", "g2222g", "g3333g"],
  });
  h1.serverSend({ i: [70, 302, 0, 1, 1, 1, 0], s: ["75, 7m", "low905", "low1150", "low1180", ""] });
  h1.serverSend({ i: [70, 303, 0, 1, 1, 1, 0], s: ["75, 7m", "g1111g", "g2222g", "g3333g", ""] });
  h1.serverSend({ i: [70, 301, 0, 1, 1, 0, 0], s: ["75, 7m", "shark1", "shark2", "", ""] });
  h1.hudSend({ type: "SET_AUTO_JOIN", enabled: true, allowJack: false });
  const join1 = h1.sentPackets.find(p => p.i[0] === 72);
  assert.ok(join1, "must join a table");
  assert.equal(join1.i[1], 301, "2/4 strong 1685-avg table #301 must beat 3/4 905-anchor #302 and 3/4 all-guest #303");

  // Also verify 1/4 rated table beats 3/4 all-guest table
  const h2 = createHarness();
  h2.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
  h2.serverSend({ i: [31], s: ["set_cols", "5"] });
  h2.serverSend({ i: [33, 1220] });
  h2.serverSend({ i: [32, 0], s: ["#100... (40)"] });
  h2.serverSend({
    i: [27, 3, 0, 0, 304, 1250, 2, 305, 1200, 2, 305, 1200, 2, 305, 1200],
    s: ["rated1", "g4444g", "g5555g", "g6666g"],
  });
  h2.serverSend({ i: [70, 305, 0, 1, 1, 1, 0], s: ["75, 7m", "g4444g", "g5555g", "g6666g", ""] });
  h2.serverSend({ i: [70, 304, 0, 1, 0, 0, 0], s: ["75, 7m", "rated1", "", "", ""] });
  h2.hudSend({ type: "SET_AUTO_JOIN", enabled: true, allowJack: false });
  const join2 = h2.sentPackets.find(p => p.i[0] === 72);
  assert.ok(join2);
  assert.equal(join2.i[1], 304, "1/4 rated table #304 must beat 3/4 all-guest table #305");
  console.log("PASS Test 39: Rebalanced table scoring beats 3/4 low-Elo anchors & guests with strong rated tables");
}
{
  // Test 40: Fix #3 — Host ttype gating counts players actually meeting minRatingForTtype(targetTtype)
  // and always sets fast 7m game clock (tg=7, honoring set_tab_gt).
  // Case A: Rating=1550, but all 10 other players in room are 1050-1180 -> MUST keep ttype=0 (public), tg=7!
  const hLowRoom = createHarness();
  hLowRoom.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
  hLowRoom.serverSend({
    i: [31],
    s: ["set_cols", "5", "set_rank", "999 0 1199 1 1499 2 1799 3", "set_tab_gt", "5 7 10 15"],
  });
  hLowRoom.serverSend({ i: [33, 1550] });
  hLowRoom.serverSend({ i: [32, 0], s: ["amsterdam (20)"] });
  hLowRoom.serverSend({
    i: [
      27, 3, 0,
      0, 0, 1550,
      0, 0, 1050, 0, 0, 1080, 0, 0, 1100, 0, 0, 1120, 0, 0, 1140,
      0, 0, 1150, 0, 0, 1160, 0, 0, 1170, 0, 0, 1180, 0, 0, 1190,
    ],
    s: ["nickitak", "l1", "l2", "l3", "l4", "l5", "l6", "l7", "l8", "l9", "l10"],
  });
  hLowRoom.serverSend({ i: [71, -1, 0], s: [] });
  hLowRoom.hudSend({ type: "SET_AUTO_JOIN", enabled: true, allowJack: false });
  hLowRoom.advance(3000);
  hLowRoom.clearSent();
  hLowRoom.serverSend({ i: [73, 410] });
  hLowRoom.serverSend({ i: [88, 410, 5, 4, 0] }); // host + seated
  const optsLow = new Map(hLowRoom.sentPackets.filter(p => p.i[0] === 82 && p.i[1] === 410).map(p => [p.s[0], p.i[2]]));
  assert.equal(optsLow.get("ttype"), 0, "must NOT gate ttype>0 when 0 players in room meet 1200+ gate");
  assert.equal(optsLow.get("tg"), 7, "host config must set fast 7m clock (tg=7)");
  assert.equal(optsLow.get("nop"), 100, "host config must set nop=100");

  // Case B: Rating=1550 with 6 players >= 1500 in room -> MUST gate ttype=5 and set tg=7!
  const hHighRoom = createHarness();
  hHighRoom.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
  hHighRoom.serverSend({
    i: [31],
    s: ["set_cols", "5", "set_rank", "999 0 1199 1 1499 2 1799 3", "set_tab_gt", "5 7 10 15"],
  });
  hHighRoom.serverSend({ i: [33, 1550] });
  hHighRoom.serverSend({ i: [32, 0], s: ["#100... (40)"] });
  hHighRoom.serverSend({
    i: [
      27, 3, 0,
      0, 0, 1550,
      0, 0, 1520, 0, 0, 1580, 0, 0, 1610, 0, 0, 1650, 0, 0, 1700, 0, 0, 1750,
    ],
    s: ["nickitak", "h1", "h2", "h3", "h4", "h5", "h6"],
  });
  hHighRoom.serverSend({ i: [71, -1, 0], s: [] });
  hHighRoom.hudSend({ type: "SET_AUTO_JOIN", enabled: true, allowJack: false });
  hHighRoom.advance(3000);
  hHighRoom.clearSent();
  hHighRoom.serverSend({ i: [73, 411] });
  hHighRoom.serverSend({ i: [88, 411, 5, 4, 0] });
  const optsHigh = new Map(hHighRoom.sentPackets.filter(p => p.i[0] === 82 && p.i[1] === 411).map(p => [p.s[0], p.i[2]]));
  assert.equal(optsHigh.get("ttype"), 5, "must gate ttype=5 when >=6 players in room meet 1500+ gate");
  assert.equal(optsHigh.get("tg"), 7, "host config must set tg=7");
  console.log("PASS Test 40: Host ttype gate counts eligible-Elo players only and sets fast 7m clock (tg=7)");
}
{
  // Test 41: Fix #4 — EV-gated table hopping (Case 2e) refuses to hop from a strong 2/4 table to a weak 3/4 table,
  // but DOES hop when a clearly higher-EV table (+250 score) opens.
  const h = createHarness();
  h.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
  h.serverSend({ i: [31], s: ["set_cols", "5"] });
  h.serverSend({ i: [33, 1250] });
  h.serverSend({ i: [32, 0], s: ["#100... (40)"] });
  h.serverSend({
    i: [
      27, 3, 0,
      0, 401, 1250,
      0, 401, 1650,
      0, 402, 910, 0, 402, 1020, 0, 402, 1050,
      0, 403, 1680, 0, 403, 1720, 0, 403, 1750,
    ],
    s: ["nickitak", "pro1", "w1", "w2", "w3", "p1", "p2", "p3"],
  });
  h.serverSend({ i: [70, 401, 0, 1, 1, 0, 0], s: ["75, 7m", "nickitak", "pro1", "", ""] });
  h.serverSend({ i: [73, 401] });
  h.serverSend({ i: [88, 401, 4, 4, 0] }); // seated waiting at #401 (2/4 with 1650 pro)
  h.hudSend({ type: "SET_AUTO_JOIN", enabled: true, allowJack: false });

  // Weak 3/4 150pt 15m anchor table opens after 7s -> MUST NOT hop!
  h.serverSend({ i: [70, 402, 0, 1, 1, 1, 0], s: ["150, 15m", "w1", "w2", "w3", ""] });
  h.clearSent();
  h.advance(9000);
  assert.equal(h.sentPackets.some(p => p.i[0] === 73 && p.i[1] === 401), false, "must NOT hop from strong 2/4 #401 to weak 3/4 #402");

  // Strong 3/4 75pt 7m table #403 opens -> EV delta >= +250 -> MUST hop!
  h.serverSend({ i: [70, 403, 0, 1, 1, 1, 0], s: ["75, 7m", "p1", "p2", "p3", ""] });
  h.advance(2500);
  assert.ok(h.sentPackets.some(p => p.i[0] === 73 && p.i[1] === 401), "must hop from 2/4 #401 to higher-EV 3/4 #403");
  console.log("PASS Test 41: Case 2e EV-gated hopping rejects weak 3/4 traps and hops to higher-EV tables");
}
{
  // Test 42: Fix #5 — Room quality Elo persists to sessionStorage and scoreRoomCandidate prefers
  // a strong 30-player room (avgElo=1780) over a crowded 85-player low-Elo room (avgElo=1080).
  const shared = new Map();
  // Visit #100... and observe 1780 avg Elo
  const h1 = createHarness(shared);
  h1.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
  h1.serverSend({ i: [31], s: ["set_cols", "5"] });
  h1.serverSend({ i: [33, 1250] });
  h1.serverSend({ i: [32, 0], s: ["#100... (30)\namsterdam (85)\nboston (2)"] });
  h1.serverSend({
    i: [27, 3, 0, 0, 0, 1250, 0, 0, 1750, 0, 0, 1800, 0, 0, 1790],
    s: ["nickitak", "e1", "e2", "e3"],
  });
  h1.hudSend({ type: "SET_AUTO_JOIN", enabled: true, allowJack: false });

  // Visit amsterdam and observe 1080 avg Elo
  const h2 = createHarness(shared);
  h2.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
  h2.serverSend({ i: [31], s: ["set_cols", "5"] });
  h2.serverSend({ i: [33, 1250] });
  h2.serverSend({ i: [32, 1], s: ["#100... (30)\namsterdam (85)\nboston (2)"] });
  h2.serverSend({
    i: [27, 3, 0, 0, 0, 1250, 0, 0, 1050, 0, 0, 1090, 0, 0, 1100],
    s: ["nickitak", "a1", "a2", "a3"],
  });
  h2.hudSend({ type: "SET_AUTO_JOIN", enabled: true, allowJack: false });

  // Verify room history was persisted to sessionStorage!
  const savedRaw = shared.get("ironheart_playok_room_history_v1");
  assert.ok(savedRaw, "getCurrentRoomQuality must persist room history to sessionStorage");
  const savedHist = JSON.parse(savedRaw);
  assert.equal(savedHist["#100..."].observedAvgElo, 1780, "#100... observedAvgElo must be persisted");
  assert.equal(savedHist["amsterdam"].observedAvgElo, 1080, "amsterdam observedAvgElo must be persisted");

  // Reload into tiny empty boston (2) -> must pick /join #100... over crowded low-Elo amsterdam (85)!
  const h3 = createHarness(shared);
  h3.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
  h3.serverSend({ i: [31], s: ["set_cols", "5"] });
  h3.serverSend({ i: [33, 1250] });
  h3.serverSend({ i: [32, 2], s: ["#100... (30)\namsterdam (85)\nboston (2)"] });
  h3.serverSend({ i: [71, -1, 0], s: [] });
  h3.hudSend({ type: "SET_AUTO_JOIN", enabled: true, allowJack: false });
  h3.advance(5000);
  const hopPkt = h3.sentPackets.find(p => p.i[0] === 20 && p.s && p.s[0].startsWith("/join "));
  assert.ok(hopPkt, "must switch out of empty boston");
  assert.equal(hopPkt.s[0], "/join #100...", "strong 1780-avg room #100... (30) must beat crowded 1080-avg amsterdam (85)");
  console.log("PASS Test 42: Persisted room Elo history picks high-Elo room over crowded low-Elo room");
}
{
  // Test 43: Fix #6 — Pre-game isUnrated clears cleanly when host toggles unrated -> rated (no one-way latch),
  // and all-guest table never displays fake "avg 1200".
  const h = createHarness();
  h.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
  h.serverSend({ i: [31], s: ["set_cols", "5"] });
  h.serverSend({ i: [33, 1300] });
  h.serverSend({ i: [32, 0], s: ["#100... (20)"] });
  h.serverSend({ i: [27, 3, 0, 0, 501, 1400, 2, 502, 1200], s: ["host1", "g7777g"] });

  // Sit at #501 while it is initially unrated "(x)", before Auto-Join runs
  h.serverSend({ i: [70, 501, 0, 1, 1, 0, 0], s: ["75, 7m, (x)", "host1", "nickitak", "", ""] });
  h.serverSend({ i: [73, 501] });
  h.serverSend({ i: [88, 501, 4, 4, 0] }); // seated waiting (not host)
  // Host switches #501 from unrated "(x)" -> rated via lobby update op=70!
  h.serverSend({ i: [70, 501, 0, 1, 1, 0, 0], s: ["75, 7m", "host1", "nickitak", "", ""] });
  h.hudSend({ type: "SET_AUTO_JOIN", enabled: true, allowJack: false });
  h.advance(3000);
  assert.equal(h.sentPackets.some(p => p.i[0] === 73 && p.i[1] === 501), false, "pre-game isUnrated must clear cleanly so bot does not falsely leave #501");

  // Also verify single all-guest table in solo room shows "1g" (never fake "avg 1200")
  const hG = createHarness();
  hG.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
  hG.serverSend({ i: [31], s: ["set_cols", "5"] });
  hG.serverSend({ i: [33, 1300] });
  hG.serverSend({ i: [32, 0], s: ["solo (10)"] });
  hG.serverSend({ i: [27, 3, 0, 2, 502, 1200], s: ["g7777g"] });
  hG.serverSend({ i: [70, 502, 0, 1, 0, 0, 0], s: ["75, 7m", "g7777g", "", "", ""] });
  hG.hudSend({ type: "SET_AUTO_JOIN", enabled: true, allowJack: false });
  assert.match(hG.latestState.auto_join_status, /1g/, "all-guest table must report guest count (1g), not fake avg 1200");
  assert.equal(/avg 1200/.test(hG.latestState.auto_join_status), false, "must never display fake avg 1200 for all-guest table");
  console.log("PASS Test 43: Pre-game isUnrated clears cleanly and all-guest stats never fabricate avg 1200");
}
{
  // Test 44: Expected Elo/Hour table scoring — at 1520 Elo, a 2/4 strong 1680-avg 75pt/7m table
  // must decisively beat a 3/4 weak 1340-avg 75pt/7m table, and fast 75pt/7m must beat slow 150pt/15m.
  const h = createHarness();
  h.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
  h.serverSend({ i: [31], s: ["set_cols", "5"] });
  h.serverSend({ i: [33, 1520] });
  h.serverSend({ i: [32, 0], s: ["#100... (40)"] });
  h.serverSend({
    i: [27, 3, 0, 0, 601, 1340, 0, 601, 1330, 0, 601, 1350, 0, 602, 1680, 0, 602, 1690, 0, 603, 1560, 0, 603, 1560, 0, 603, 1560],
    s: ["low1", "low2", "low3", "hi1", "hi2", "slow1", "slow2", "slow3"],
  });
  h.serverSend({ i: [70, 601, 0, 1, 1, 1, 0], s: ["75, 7m", "low1", "low2", "low3", ""] });
  h.serverSend({ i: [70, 602, 0, 1, 1, 0, 0], s: ["75, 7m", "hi1", "hi2", "", ""] });
  h.serverSend({ i: [70, 603, 0, 1, 1, 1, 0], s: ["150, 15m", "slow1", "slow2", "slow3", ""] });
  h.hudSend({ type: "SET_AUTO_JOIN", enabled: true, allowJack: false });
  const joinPkt = h.sentPackets.find((p) => p.i[0] === 72);
  assert.ok(joinPkt, "must pick a table");
  assert.equal(joinPkt.i[1], 602, "2/4 1685-avg 75pt/7m (#602) must beat 3/4 1340-avg (#601) and slow 150pt/15m (#603) on Elo/hour");
  console.log("PASS Test 44: Expected Elo/Hour picks 2/4 strong 75pt/7m over 3/4 weak and slow 150pt/15m tables");
}
{
  // Test 45: Dynamic host ttype 6..9 unlocking — at 1850 Elo with >=6 players >=1800 in room,
  // configureHostTableForMaxElo unlocks ttype=7 (1800+) instead of capping at ttype=5!
  const h = createHarness();
  h.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
  h.serverSend({ i: [31], s: ["set_cols", "5"] });
  h.serverSend({ i: [33, 1850] });
  h.serverSend({ i: [32, 0], s: ["#100... (30)"] });
  h.serverSend({
    i: [27, 3, 0, 0, 0, 1820, 0, 0, 1850, 0, 0, 1900, 0, 0, 1810, 0, 0, 1880, 0, 0, 1940],
    s: ["gm1", "gm2", "gm3", "gm4", "gm5", "gm6"],
  });
  h.serverSend({ i: [71, -1, 0], s: [] });
  h.hudSend({ type: "SET_AUTO_JOIN", enabled: true, allowJack: false });
  h.advance(3000);
  h.clearSent();
  h.serverSend({ i: [73, 701] });
  h.serverSend({ i: [88, 701, 5, 4, 0] }); // host + seated waiting
  const ttypePkt = h.sentPackets.find((p) => p.i[0] === 82 && p.i[1] === 701 && p.s && p.s[0] === "ttype");
  assert.ok(ttypePkt, "host must send ttype option");
  assert.equal(ttypePkt.i[2], 7, "at 1850 Elo with 6 players >=1800, host must unlock ttype=7 (1800+)");
  console.log("PASS Test 45: Dynamic host rating gate unlocks ttype=7 (1800+) above 1800 Elo");
}
{
  // Test 46: Proactive high-Elo room hunt — when in a weak room where only a 1310-avg table is open
  // and a known strong room (#100..., avg 1820) exists, proactively hop to #100... instead of joining the weak table!
  const shared = new Map();
  const h1 = createHarness(shared);
  h1.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
  h1.serverSend({ i: [31], s: ["set_cols", "5"] });
  h1.serverSend({ i: [33, 1550] });
  h1.serverSend({ i: [32, 0], s: ["#100... (32)\n#300... (28)"] });
  h1.serverSend({
    i: [27, 3, 0, 0, 0, 1810, 0, 0, 1840, 0, 0, 1800, 0, 0, 1830],
    s: ["g1", "g2", "g3", "g4"],
  });
  h1.hudSend({ type: "SET_AUTO_JOIN", enabled: true, allowJack: false });
  h1.advance(1000);

  // Now start in #300... where only a weak 1310-avg table is open
  const h2 = createHarness(shared);
  h2.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
  h2.serverSend({ i: [31], s: ["set_cols", "5"] });
  h2.serverSend({ i: [33, 1550] });
  h2.serverSend({ i: [32, 1], s: ["#100... (32)\n#300... (28)"] });
  h2.serverSend({
    i: [27, 3, 0, 0, 801, 1300, 0, 801, 1320, 0, 801, 1310],
    s: ["w1", "w2", "w3"],
  });
  h2.serverSend({ i: [70, 801, 0, 1, 1, 1, 0], s: ["75, 7m", "w1", "w2", "w3", ""] });
  h2.serverSend({ i: [71, -1, 0], s: [] });
  h2.hudSend({ type: "SET_AUTO_JOIN", enabled: true, allowJack: false });
  h2.advance(4000);
  const hopPkt = h2.sentPackets.find((p) => p.i[0] === 20 && p.s && p.s[0] === "/join #100...");
  assert.ok(hopPkt, "must proactively hop from weak #300... (1310-avg table) to known strong room #100... (1820-avg)");
  assert.equal(h2.sentPackets.some((p) => p.i[0] === 72 && p.i[1] === 801), false, "must NOT sit at weak #801 before hopping to #100...");
  console.log("PASS Test 46: Proactive high-Elo room hunt leaves weak table for known stronger room #100...");
}
{
  // Test 47: Mid-game WebSocket disconnect must auto-click visible CONNECT button immediately,
  // hold 60s without reloading, and break deadlock via reload after 180s dead WS.
  let connectClicks = 0;
  const connectBtn = {
    textContent: "CONNECT",
    offsetParent: {},
    click() {
      connectClicks++;
    },
  };
  const h = createHarness(null, { buttons: [connectBtn] });
  h.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
  h.serverSend({ i: [73, 233] });
  h.serverSend({ i: [88, 233, 5, 1, 0] }); // seated in active game (ja=1, gameOutcome=8)
  h.hudSend({ type: "SET_AUTO_JOIN", enabled: true, allowJack: false });
  h.advance(1000);
  // Simulate mid-game WS drop while table still has (ja & 1) !== 0 && gameOutcome === 8
  h.socket.readyState = 3;
  h.socket.emit("close", {});
  h.advance(12000);
  assert.ok(connectClicks >= 1, `expected CONNECT button to be auto-clicked, got ${connectClicks}`);
  // At 60s, must NOT hard-reload yet (gives PlayOK / CONNECT time to reconnect in-place)
  h.advance(48000);
  assert.equal(h.reloadCount, 0, "must not hard-reload mid-game before 180s");
  // Once WS has stayed permanently dead >= 180s, recoverToLobby('ws_disconnected') must break deadlock
  h.advance(160000);
  assert.ok(h.reloadCount >= 1, `expected recoverToLobby('ws_disconnected') to reload after 180s dead WS, got reloadCount=${h.reloadCount}`);
  console.log("PASS Test 47: Mid-game WS disconnect auto-clicks CONNECT, holds 60s, and breaks deadlock after 180s");
}
{
  // Test 48: Visible CONNECT button must be auto-clicked & recovered even if !wsConnectedEver
  // (failed initial handshake after reload) OR activeWs is a stale zombie OPEN socket.
  let clicksInit = 0;
  const btnInit = {
    textContent: "CONNECT",
    offsetParent: {},
    click() {
      clicksInit++;
    },
  };
  const hInit = createHarness(null, { connectSocket: false, buttons: [btnInit] });
  hInit.hudSend({ type: "SET_AUTO_JOIN", enabled: true, allowJack: false });
  hInit.advance(12000);
  assert.ok(clicksInit >= 1, `expected CONNECT click even when !wsConnectedEver, got ${clicksInit}`);
  hInit.advance(50000);
  assert.ok(hInit.reloadCount >= 1, `expected reload recovery if initial CONNECT persists >45s, got ${hInit.reloadCount}`);

  let clicksZombie = 0;
  const btnZombie = {
    textContent: "CONNECT",
    offsetParent: {},
    click() {
      clicksZombie++;
    },
  };
  const hZombie = createHarness(null, { buttons: [btnZombie] });
  // Socket still reports readyState === 1 (OPEN), yet PlayOK UI is showing CONNECT!
  hZombie.hudSend({ type: "SET_AUTO_JOIN", enabled: true, allowJack: false });
  hZombie.advance(12000);
  assert.ok(clicksZombie >= 1, `expected CONNECT click even on zombie OPEN socket, got ${clicksZombie}`);
  console.log("PASS Test 48: Unconditional CONNECT watchdog handles failed initial handshake and zombie OPEN sockets");
}
{
  // Test 49: Upgrade 1 — Exact PlayOK WTA K=32 EV model prefers 100pt over 75pt at equal Elo/clock,
  // persists observedGuestPlayers for real roomRatedFrac, and uses alreadySeated when scoring own table.
  const shared = new Map();
  const h = createHarness(shared);
  h.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
  h.serverSend({ i: [31], s: ["set_cols", "5"] });
  h.serverSend({ i: [33, 1520] });
  h.serverSend({ i: [32, 0], s: ["#100... (60)"] });
  h.serverSend({
    i: [
      27, 3, 0,
      0, 0, 1520,
      0, 901, 1550, 0, 901, 1550, 0, 901, 1550,
      0, 902, 1550, 0, 902, 1550, 0, 902, 1550,
      2, 0, 1200, 2, 0, 1200, 2, 0, 1200,
    ],
    s: ["nickitak", "a1", "a2", "a3", "b1", "b2", "b3", "g1", "g2", "g3"],
  });
  // Verify observedGuestPlayers persisted to room history (3 guests out of 9 non-self players)
  const savedHist = JSON.parse(shared.get("ironheart_playok_room_history_v1"));
  assert.equal(savedHist["#100..."].observedRatedPlayers, 6, "room history must persist 6 rated players");
  assert.equal(savedHist["#100..."].observedGuestPlayers, 3, "room history must persist 3 observedGuestPlayers");

  // Identical 3/4 1550-avg 7m tables: #901 is 75pt, #902 is 100pt -> WTA K=32 must pick 100pt #902!
  h.serverSend({ i: [70, 901, 0, 1, 1, 1, 0], s: ["75, 7m", "a1", "a2", "a3", ""] });
  h.serverSend({ i: [70, 902, 0, 1, 1, 1, 0], s: ["100, 7m", "b1", "b2", "b3", ""] });
  h.hudSend({ type: "SET_AUTO_JOIN", enabled: true, allowJack: false });
  const joinPkt = h.sentPackets.find((p) => p.i[0] === 72);
  assert.ok(joinPkt, "must join one of the strong tables");
  assert.equal(joinPkt.i[1], 902, "WTA K=32 EV model must prefer 100pt/7m (#902) over identical 75pt/7m (#901)");

  // Also verify alreadySeated open-seat accounting in Case 2e:
  // Seated 2/4 at #903 with 1 opponent (1520) -> 2 seats still open; 3/4 100pt/7m #904 (1680-avg) must trigger hop!
  const h2 = createHarness();
  h2.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
  h2.serverSend({ i: [31], s: ["set_cols", "5"] });
  h2.serverSend({ i: [33, 1500] });
  h2.serverSend({ i: [32, 0], s: ["#100... (60)"] });
  h2.serverSend({
    i: [
      27, 3, 0,
      0, 903, 1500, 0, 903, 1520,
      0, 904, 1670, 0, 904, 1680, 0, 904, 1690,
    ],
    s: ["nickitak", "mate1", "s1", "s2", "s3"],
  });
  h2.serverSend({ i: [70, 903, 0, 1, 1, 0, 0], s: ["75, 7m", "nickitak", "mate1", "", ""] });
  h2.serverSend({ i: [73, 903] });
  h2.serverSend({ i: [88, 903, 4, 4, 0] });
  h2.hudSend({ type: "SET_AUTO_JOIN", enabled: true, allowJack: false });
  h2.serverSend({ i: [70, 904, 0, 1, 1, 1, 0], s: ["100, 7m", "s1", "s2", "s3", ""] });
  h2.clearSent();
  h2.advance(8000);
  assert.ok(h2.sentPackets.some((p) => p.i[0] === 73 && p.i[1] === 903), "must hop from 2/4 75pt #903 to 3/4 100pt 1680-avg #904");
  console.log("PASS Test 49: WTA K=32 EV prefers 100pt over 75pt, persists observedGuestPlayers, and fixes alreadySeated open seats");
}
{
  // Test 50: Upgrade 2 — Hard Elo/EV/Guest Floor rejects #218 (1174-avg) at 1502 Elo (even right after room switch),
  // rejects guests at 1250+, relaxes appropriately at 1650+, and blocks low-Elo/guest sneak-ins in Case 2c & Case 3.
  const h = createHarness();
  h.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
  h.serverSend({ i: [31], s: ["set_cols", "5"] });
  h.serverSend({ i: [33, 1502] });
  h.serverSend({ i: [32, 0], s: ["#100... (120)\n#200... (90)"] });
  h.serverSend({
    i: [
      27, 3, 0,
      0, 0, 1502,
      0, 218, 1150, 0, 218, 1180, 0, 218, 1192,
      0, 219, 1600, 0, 219, 1620, 2, 219, 1200,
    ],
    s: ["nickitak", "w1", "w2", "w3", "hi1", "hi2", "g1"],
  });
  h.serverSend({ i: [70, 218, 0, 1, 1, 1, 0], s: ["75, 7m", "w1", "w2", "w3", ""] });
  h.serverSend({ i: [70, 219, 0, 1, 1, 1, 0], s: ["100, 7m", "hi1", "hi2", "g1", ""] });
  h.hudSend({ type: "SET_AUTO_JOIN", enabled: true, allowJack: false });
  h.advance(3000);
  assert.equal(h.latestState.lobby_std_open, 0, "both #218 (1174-avg) and #219 (guest) must be ineligible at 1502 Elo");
  assert.equal(h.sentPackets.some((p) => p.i[0] === 72), false, "must NEVER join #218 or guest table #219 at 1502 Elo");

  // 1650+ relaxed floor: at 1680 Elo, #221 [1480, 1680, 1690] (avg 1617, min 1480 = -200) passes relaxed
  // floor (-110 avg / -220 min) & >=8 Elo/hr, while #220 [1450, 1710, 1710] (min 1450 = -230) fails
  const h1680 = createHarness();
  h1680.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
  h1680.serverSend({ i: [31], s: ["set_cols", "5"] });
  h1680.serverSend({ i: [33, 1680] });
  h1680.serverSend({ i: [32, 0], s: ["#100... (120)"] });
  h1680.serverSend({
    i: [
      27, 3, 0,
      0, 0, 1680,
      0, 220, 1450, 0, 220, 1710, 0, 220, 1710,
      0, 221, 1480, 0, 221, 1680, 0, 221, 1690,
    ],
    s: ["nickitak", "m1", "m2", "m3", "r1", "r2", "r3"],
  });
  h1680.serverSend({ i: [70, 220, 0, 1, 1, 1, 0], s: ["100, 7m", "m1", "m2", "m3", ""] });
  h1680.serverSend({ i: [70, 221, 0, 1, 1, 1, 0], s: ["100, 7m", "r1", "r2", "r3", ""] });
  h1680.hudSend({ type: "SET_AUTO_JOIN", enabled: true, allowJack: false });
  assert.equal(h1680.latestState.lobby_std_open, 1, "at 1680 Elo, #221 (min 1480 = -200) passes relaxed floor while #220 (min 1450 = -230) fails");
  assert.equal(h1680.sentPackets.find((p) => p.i[0] === 72)?.i[1], 221);

  // Case 2c pre-game gate: low-Elo player sneaks into seat 3 before Start -> abort [85] and leave [73]!
  const h2c = createHarness();
  h2c.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
  h2c.serverSend({ i: [31], s: ["set_cols", "5"] });
  h2c.serverSend({ i: [33, 1502] });
  h2c.serverSend({ i: [32, 0], s: ["#100... (120)"] });
  h2c.serverSend({
    i: [27, 3, 0, 0, 222, 1502, 0, 222, 1550, 0, 222, 1540, 0, 222, 1120],
    s: ["nickitak", "ok1", "ok2", "sneak1120"],
  });
  h2c.serverSend({ i: [70, 222, 0, 1, 1, 1, 1], s: ["100, 7m", "nickitak", "ok1", "ok2", "sneak1120"] });
  h2c.serverSend({ i: [73, 222] });
  h2c.serverSend({ i: [88, 222, 4, 8, 0] }); // 4/4 canClickStart = true
  h2c.hudSend({ type: "SET_AUTO_JOIN", enabled: true, allowJack: false });
  h2c.advance(2500);
  assert.equal(h2c.sentPackets.some((p) => p.i[0] === 85 && p.i[1] === 222), false, "Case 2c must NOT send Start [85] when 1120 player snuck in");
  assert.ok(h2c.sentPackets.some((p) => p.i[0] === 73 && p.i[1] === 222), "Case 2c must immediately leave [73] when 1120 player snuck in");

  // Case 3 spectator sit-down gate: guest snuck in before sit -> leave [73], never send [83]!
  const h3 = createHarness();
  h3.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
  h3.serverSend({ i: [31], s: ["set_cols", "5"] });
  h3.serverSend({ i: [33, 1502] });
  h3.serverSend({ i: [32, 0], s: ["#100... (120)"] });
  h3.serverSend({
    i: [27, 3, 0, 0, 0, 1502, 0, 223, 1550, 2, 223, 1200],
    s: ["nickitak", "ok1", "g999"],
  });
  h3.serverSend({ i: [70, 223, 0, 1, 1, 0, 0], s: ["100, 7m", "ok1", "g999", "", ""] });
  h3.serverSend({ i: [73, 223] });
  h3.serverSend({ i: [88, 223, 0, 4, -1] }); // spectating open table with guest
  h3.hudSend({ type: "SET_AUTO_JOIN", enabled: true, allowJack: false });
  h3.advance(2500);
  assert.equal(h3.sentPackets.some((p) => p.i[0] === 83 && p.i[1] === 223), false, "Case 3 must NOT sit [83] when guest is at table");
  assert.ok(h3.sentPackets.some((p) => p.i[0] === 73 && p.i[1] === 223), "Case 3 must leave [73] when guest is at table");
  console.log("PASS Test 50: Hard Elo/EV/guest floors reject #218 1174-avg, guests at 1250+, and sneak-ins in Cases 2c & 3");
}
{
  // Test 51: Upgrade 3 — Close 400ms content.js rematch bypass race:
  // snapshotState emits phase='waiting_table' (not 'deal') when pre-game/rematch gate fails,
  // executeDealOrNext aborts [85] and calls leaveTable [73], and content.js blocks DEAL_OR_NEXT when auto_start_blocked=true.
  const h = createHarness();
  h.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
  h.serverSend({ i: [31], s: ["set_cols", "5"] });
  h.serverSend({ i: [33, 1502] });
  h.serverSend({ i: [32, 0], s: ["#100... (120)"] });
  h.serverSend({
    i: [27, 3, 0, 0, 218, 1502, 0, 218, 1150, 0, 218, 1180, 0, 218, 1192],
    s: ["nickitak", "w1", "w2", "w3"],
  });
  h.serverSend({ i: [70, 218, 0, 1, 1, 1, 1], s: ["75, 7m", "nickitak", "w1", "w2", "w3"] });
  h.serverSend({ i: [73, 218] });
  h.serverSend({ i: [88, 218, 4, 1, 0] }); // active game
  h.hudSend({ type: "SET_AUTO_JOIN", enabled: true, allowJack: false });
  h.advance(1000);
  h.clearSent();

  // Match ends -> canClickStart turns on immediately (ja=8, Ka=4)
  h.serverSend({ i: [88, 218, 4, 8, 0] });
  assert.equal(h.latestState.phase, "waiting_table", "snapshotState must emit waiting_table (NOT deal) for blocked rematch");
  assert.equal(h.latestState.auto_start_blocked, true, "snapshotState must flag auto_start_blocked=true");

  // Simulate racing 400ms DEAL_OR_NEXT arriving BEFORE 2200ms autoJoinTick!
  h.advance(400);
  h.hudSend({ type: "DEAL_OR_NEXT" });
  assert.equal(h.sentPackets.some((p) => p.i[0] === 85 && p.i[1] === 218), false, "executeDealOrNext must NEVER send Start [85] on blocked rematch");
  assert.ok(h.sentPackets.some((p) => p.i[0] === 73 && p.i[1] === 218), "executeDealOrNext must immediately call leaveTable [73, 218]");
  assert.ok(h.postedEvents.some((e) => e.event === "auto_start_blocked" && e.tableId === 218), "must emit auto_start_blocked event");

  // Also test content.js directly with autoDeal=true: auto_start_blocked=true must suppress DEAL_OR_NEXT!
  {
    const posted = [], timers = new Map(), listeners = {};
    let tid = 0;
    const win = {
      location: { hostname: "www.playok.com" },
      addEventListener(type, fn) { listeners[type] = fn; },
      postMessage(msg) { posted.push(msg); },
    };
    const chrome = {
      storage: {
        local: {
          get(_keys, cb) {
            cb({ ironheart_settings: { autoDeal: true, autoPlay: true, allowJack: false, upgradedToUltraV42: true, upgradedToV5Engine: true } });
          },
          set() {},
        },
      },
      runtime: { id: "test", sendMessage() {} },
    };
    const fakeEl = () => ({ style: {}, classList: { add() {}, toggle() {} }, addEventListener() {}, appendChild() {} });
    vm.runInNewContext(fs.readFileSync("extension/content.js", "utf8"), {
      window: win, chrome, crypto: globalThis.crypto, console,
      document: {
        getElementById: () => null,
        createElement: () => ({ ...fakeEl(), querySelector: fakeEl }),
        body: { appendChild() {} },
      },
      setTimeout(fn, ms) { timers.set(++tid, { fn, ms }); return tid; },
      clearTimeout(id) { timers.delete(id); },
      setInterval() { return 1; },
    });
    await new Promise((r) => setImmediate(r));
    posted.length = 0;
    listeners.message({
      source: win,
      data: {
        source: "IRONHEART_PAGE",
        type: "STATE",
        payload: { ...playState, phase: "deal", auto_start_blocked: true },
      },
    });
    for (const t of timers.values()) t.fn();
    assert.equal(posted.some((m) => m.type === "DEAL_OR_NEXT"), false, "content.js must NOT auto-DEAL_OR_NEXT when auto_start_blocked=true");
  }
  console.log("PASS Test 51: 400ms DEAL_OR_NEXT rematch race blocked in snapshotState, executeDealOrNext, and content.js");
}
{
  // Test 52: Upgrade 4 — #100... lock-in, full-room room_count fix, op=27 player-snapshot wait,
  // and proactive #200.../#300... -> #100... promotion.
  // Part A: Full-room count parsing ("#100... (180) [full]" & "#200... (full)") never produces 0,
  // and op=70 before op=27 in a fresh room waits for op=27 instead of blindly joining!
  const hA = createHarness();
  hA.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
  hA.serverSend({ i: [31], s: ["set_cols", "5"] });
  hA.serverSend({ i: [30], s: [] }); // fresh room entry -> awaits op=27
  hA.serverSend({ i: [33, 1520] });
  hA.serverSend({ i: [32, 0], s: ["#100... (180) [full]\n#200... (full)\n#300... (95)"] });
  assert.equal(hA.latestState.room_count, 180, "full/marked #100... room_count must parse as 180, not 0");

  // Single op=70 arrives BEFORE op=27 -> must NOT join yet!
  hA.serverSend({ i: [70, 910, 0, 1, 1, 1, 0], s: ["100, 7m", "p1", "p2", "p3", ""] });
  hA.hudSend({ type: "SET_AUTO_JOIN", enabled: true, allowJack: false });
  hA.advance(2500);
  assert.equal(hA.sentPackets.some((p) => p.i[0] === 72), false, "must wait for op=27 (or 4s) before joining in fresh room");

  // op=27 arrives showing p1/p2/p3 are strong 1580-avg -> now joins #910 immediately!
  hA.serverSend({
    i: [27, 3, 0, 0, 0, 1520, 0, 910, 1570, 0, 910, 1580, 0, 910, 1590],
    s: ["nickitak", "p1", "p2", "p3"],
  });
  hA.advance(2500);
  assert.equal(hA.sentPackets.find((p) => p.i[0] === 72)?.i[1], 910, "joins #910 cleanly once op=27 ratings arrive");

  // Part B: Lock into #100... — with 0 open tables and busy #200... (180) / unscouted amsterdam (160),
  // NEVER evict out of #100...; instead stay and create our own 100pt table!
  const hB = createHarness();
  hB.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
  hB.serverSend({ i: [31], s: ["set_cols", "5"] });
  hB.serverSend({ i: [30], s: [] });
  hB.serverSend({ i: [33, 1520] });
  hB.serverSend({ i: [32, 0], s: ["#100... (full)\n#200... (180)\namsterdam (160)"] });
  hB.serverSend({
    i: [
      27, 3, 0,
      0, 0, 1520, 0, 0, 1550, 0, 0, 1580, 0, 0, 1600, 0, 0, 1620,
      0, 0, 1510, 0, 0, 1530, 0, 0, 1560, 0, 0, 1590,
    ],
    s: ["nickitak", "r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8"],
  });
  hB.serverSend({ i: [71, -1, 0], s: [] }); // 0 open tables
  hB.hudSend({ type: "SET_AUTO_JOIN", enabled: true, allowJack: false });
  hB.advance(25000);
  assert.equal(hB.sentPackets.some((p) => p.i[0] === 20), false, "MUST NEVER evict from #100... to unscouted room or #200...");
  assert.ok(hB.sentPackets.some((p) => p.i.length === 1 && p.i[0] === 71), "stays in #100... and creates own table [71]");

  // Part C: At 1500 Elo landing in #200... (140) with #100... (180) [full] available -> proactively hops to #100...!
  const hC = createHarness();
  hC.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
  hC.serverSend({ i: [31], s: ["set_cols", "5"] });
  hC.serverSend({ i: [30], s: [] });
  hC.serverSend({ i: [33, 1500] });
  hC.serverSend({ i: [32, 1], s: ["#100... (180) [full]\n#200... (140)"] });
  hC.serverSend({
    i: [27, 3, 0, 0, 0, 1500, 0, 920, 1520, 0, 920, 1530, 0, 920, 1510],
    s: ["nickitak", "x1", "x2", "x3"],
  });
  hC.serverSend({ i: [70, 920, 0, 1, 1, 1, 0], s: ["100, 7m", "x1", "x2", "x3", ""] });
  hC.hudSend({ type: "SET_AUTO_JOIN", enabled: true, allowJack: false });
  hC.advance(2500);
  const promoPkt = hC.sentPackets.find((p) => p.i[0] === 20 && p.s && p.s[0] === "/join #100...");
  assert.ok(promoPkt, "at 1500 Elo in #200..., must proactively hop /join #100...");
  assert.equal(hC.sentPackets.some((p) => p.i[0] === 72 && p.i[1] === 920), false, "must NOT sit in #200... before hopping to #100...");
  console.log("PASS Test 52: #100... lock-in, full-room room_count=180, op=27 wait gate, and #200...->#100... promotion");
}
{
  // Test 53: Upgrade 5 — Host creates 100pt/7m with minPool=4 for ttype=5/6,
  // and 2e-bis steps down ONE tier every 40s (6->5->4), NEVER drops to ttype=0 at 1350+, then leaves after +35s at ttype=4.
  const h = createHarness();
  h.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
  h.serverSend({
    i: [31],
    s: ["set_cols", "5", "set_rank", "999 0 1199 1 1499 2 1799 3", "set_tab_gt", "5 7 10 15"],
  });
  h.serverSend({ i: [33, 1680] });
  h.serverSend({ i: [32, 0], s: ["#100... (120)"] });
  // Exactly 4 players >= 1650 (previously required 6 -> would have missed ttype=6!)
  h.serverSend({
    i: [
      27, 3, 0,
      0, 0, 1680,
      0, 0, 1660, 0, 0, 1700, 0, 0, 1720, 0, 0, 1750,
    ],
    s: ["nickitak", "p1", "p2", "p3", "p4"],
  });
  h.serverSend({ i: [71, -1, 0], s: [] });
  h.hudSend({ type: "SET_AUTO_JOIN", enabled: true, allowJack: false });
  h.advance(3000);
  h.clearSent();
  h.serverSend({ i: [73, 930] });
  h.serverSend({ i: [70, 930, 6, 1, 0, 0, 0], s: ["100, 7m", "nickitak", "", "", ""] });
  h.serverSend({ i: [88, 930, 5, 4, 0] }); // host + seated alone

  const initOpts = new Map(h.sentPackets.filter((p) => p.i[0] === 82 && p.i[1] === 930).map((p) => [p.s[0], p.i[2]]));
  assert.equal(initOpts.get("nop"), 100, "host must set nop=100");
  assert.equal(initOpts.get("tg"), 7, "host must set tg=7");
  assert.equal(initOpts.get("gtype"), 1, "host must set gtype=1 (rated)");
  assert.equal(initOpts.get("jr"), 0, "host must set jr=0 (standard)");
  assert.equal(initOpts.get("ttype"), 6, "minPool=4 must unlock ttype=6 (1650+) with 4 eligible players");

  // After 42s still 1/4 -> step down 6 -> 5 (NOT 0!)
  h.clearSent();
  h.advance(42000);
  const step1 = h.sentPackets.find((p) => p.i[0] === 82 && p.s && p.s[0] === "ttype");
  assert.ok(step1, "must step down ttype after 40s at 1/4");
  assert.equal(step1.i[2], 5, "first step-down must be 6 -> 5, NOT public 0");
  assert.equal(h.sentPackets.some((p) => p.i[0] === 82 && p.s?.[0] === "ttype" && p.i[2] === 0), false);

  // After another 42s still 1/4 -> step down 5 -> 4 (NOT 0!)
  h.clearSent();
  h.advance(42000);
  const step2 = h.sentPackets.find((p) => p.i[0] === 82 && p.s && p.s[0] === "ttype");
  assert.ok(step2, "must step down ttype 5 -> 4 after another 40s at 1/4");
  assert.equal(step2.i[2], 4, "second step-down must be 5 -> 4, NOT public 0");
  assert.equal(h.sentPackets.some((p) => p.i[0] === 82 && p.s?.[0] === "ttype" && p.i[2] === 0), false);

  // After another 37s at ttype=4 still 1/4 -> leave table [73, 930] and NEVER drop to ttype=0!
  h.clearSent();
  h.advance(37000);
  assert.equal(h.sentPackets.some((p) => p.i[0] === 82 && p.s?.[0] === "ttype" && p.i[2] === 0), false, "MUST NEVER drop to public ttype=0 at 1350+ Elo");
  assert.ok(h.sentPackets.some((p) => p.i[0] === 73 && p.i[1] === 930), "must leave unfilled ttype=4 table after 35s to re-check lobby");
  console.log("PASS Test 53: Host 100pt/7m, minPool=4 for ttype=6, and 6->5->4->leave ladder (never ttype=0)");
}
{
  // Test 54: Upgrade 6 — Rated Google-OAuth accounts like 'gpt878g' (1512) are NOT falsely flagged as guests,
  // unknown accounts without flags&2 are not flagged as guests, while flags&2 and /^guest/i ARE flagged as guests.
  const h = createHarness();
  h.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
  h.serverSend({ i: [31], s: ["set_cols", "5"] });
  h.serverSend({ i: [33, 1500] });
  h.serverSend({ i: [32, 0], s: ["#100... (100)"] });
  h.serverSend({
    i: [
      27, 3, 0,
      0, 0, 1500,
      0, 950, 1512, // Google-OAuth rated player gpt878g (flags=0!)
      0, 950, 1580,
      0, 950, 1540,
      0, 951, 1560, // table #951 also has guest4242 (no op=27 meta, matches /^guest/i)
      0, 951, 1570,
    ],
    s: ["nickitak", "gpt878g", "alice", "bob", "c1", "c2"],
  });
  h.serverSend({ i: [70, 950, 0, 1, 1, 1, 0], s: ["100, 7m", "gpt878g", "alice", "bob", ""] });
  h.serverSend({ i: [70, 951, 0, 1, 1, 1, 0], s: ["100, 7m", "c1", "c2", "guest4242", ""] });
  h.hudSend({ type: "SET_AUTO_JOIN", enabled: true, allowJack: false });

  assert.equal(h.latestState.lobby_std_open, 1, "only #950 (with gpt878g) must be eligible; #951 (guest4242) must be rejected");
  assert.equal(h.sentPackets.find((p) => p.i[0] === 72)?.i[1], 950, "must join #950 with rated Google-OAuth player gpt878g");

  // Sit at #950 and verify opponents metadata for gpt878g
  h.serverSend({ i: [73, 950] });
  h.serverSend({ i: [88, 950, 4, 1, 3] });
  const gptOpp = h.latestState.opponents.find((o) => o.username === "gpt878g");
  assert.ok(gptOpp, "gpt878g must appear in opponents");
  assert.equal(gptOpp.is_guest, false, "gpt878g must NOT be flagged is_guest=true");
  assert.equal(gptOpp.rating, 1512, "gpt878g must retain rating 1512");

  // Also test gpt878g when NOT yet in op=27 (unknown, not flagged guest!) after 4s timeout
  const hUnk = createHarness();
  hUnk.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
  hUnk.serverSend({ i: [31], s: ["set_cols", "5"] });
  hUnk.serverSend({ i: [33, 1500] });
  hUnk.serverSend({ i: [32, 0], s: ["#100... (100)"] });
  hUnk.serverSend({
    i: [27, 3, 0, 0, 0, 1500, 0, 952, 1600, 0, 952, 1610],
    s: ["nickitak", "r1", "r2"],
  });
  hUnk.serverSend({ i: [70, 952, 0, 1, 1, 1, 0], s: ["100, 7m", "r1", "r2", "gpt878g", ""] });
  hUnk.hudSend({ type: "SET_AUTO_JOIN", enabled: true, allowJack: false });
  assert.equal(hUnk.latestState.lobby_std_open, 1, "unknown gpt878g (without flags&2) must NOT be falsely rejected as guest");
  assert.equal(hUnk.sentPackets.find((p) => p.i[0] === 72)?.i[1], 952, "must join #952 instead of falsely rejecting gpt878g");
  console.log("PASS Test 54: Google-OAuth gpt878g is not falsely flagged as guest; /^guest/i and flags&2 are rejected");
}
{
  // Test 55: Clock text parsing (`parseClockTextToMs`) edge cases.
  const h = createHarness();
  const { parseClockTextToMs } = h.helpers;
  assert.equal(parseClockTextToMs("5:54"), 354000);
  assert.equal(parseClockTextToMs("0:09"), 9000);
  assert.equal(parseClockTextToMs("10:00"), 600000);
  assert.equal(parseClockTextToMs("1:02:03"), 3723000);
  assert.equal(parseClockTextToMs("0:04.5"), 4500);
  assert.equal(parseClockTextToMs("#1 nickitak 72 5:54"), 354000);
  assert.equal(parseClockTextToMs("#2 bob 12 0:00"), 0);
  assert.equal(parseClockTextToMs(""), null);
  assert.equal(parseClockTextToMs("   "), null);
  assert.equal(parseClockTextToMs(null), null);
  assert.equal(parseClockTextToMs(undefined), null);
  assert.equal(parseClockTextToMs(12345), null);
  assert.equal(parseClockTextToMs("-1:00"), null);
  assert.equal(parseClockTextToMs("1:60"), null);
  assert.equal(parseClockTextToMs("1:65:00"), null);
  assert.equal(parseClockTextToMs("5:5"), null);
  assert.equal(parseClockTextToMs("12:99"), null);
  assert.equal(parseClockTextToMs("no clock here"), null);
  console.log("PASS Test 55: parseClockTextToMs parses MM:SS, H:MM:SS, tenths, and player lines while rejecting invalid inputs");
}
{
  // Test 56: End-to-end live clock extraction in playok_bridge.js:
  // WS attrId=2 + tag=1 (200ms ticks, kind=-1 only) + tag=10 running seat,
  // filtering out pre-game/disconnect timers, smooth local elapsed interpolation + clamping >= 0,
  // actionKey invariance across clock ticks, and DOM clock fallback when WS clock is absent.
  const h = createHarness();
  h.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
  h.serverSend({ i: [70, 500, 0, 1, 1, 1, 1], s: ["100, 7m", "alice", "nickitak", "bob", "carol"] });
  h.serverSend({ i: [73, 500] });
  // Pre-game seated (ja=0, seat=1)
  h.serverSend({ i: [88, 500, 4, 0, 1] });
  // Pre-game all-zero clock attributes & 10s auto-start timer [1, 50, -3] MUST be ignored
  h.serverSend({ i: [90, 500, 2, -1, 8, 2, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0] });
  h.serverSend({ i: [90, 500, 7, -1, 8, 1, 50, -3, 0, 0, 0] });
  assert.equal(h.latestState.my_time_remaining_ms, null, "pre-game all-zero attrs and kind=-3 timer must be ignored");
  assert.equal(h.latestState.time_control_ms, 420000, "7m table must report time_control_ms=420000");

  // Live game starts (ja=1, seat=1)
  h.serverSend({ i: [88, 500, 4, 1, 1] });
  // Deal 13 cards to seat 1 (mySeat=1 -> raw card values + 128) and open pass/play prompt so actionKey is active
  // op=90: b[2]=10 -> [activeSeat=1, gameOutcome=8, tag=1, ticks=1770, kind=-1, tag=10, seat=1, -1, tag=14(skipped)]
  // Wait: send clean timing TLVs: tag=1 (3 ints: [1, 1770, -1]) + tag=10 (3 ints: [10, 1, -1]) => body len = 2 + 6 = 8
  // Trailing attrs: numAttrs=2, attrIds=[1, 2], 4 rows of (score, clockSec):
  // seat 0: (0, 420), seat 1: (0, 354), seat 2: (0, 290), seat 3: (0, 405)
  h.serverSend({
    i: [
      90, 500, 8, 1, 8,
      1, 1770, -1,
      10, 1, -1,
      2, 1, 2,
      0, 420,
      0, 354,
      0, 290,
      0, 405,
    ],
  });
  assert.equal(h.latestState.my_time_remaining_ms, 354000, "tag=1 [1,1770,-1] sets seat 1 clock to 354000ms");
  assert.equal(h.latestState.opp_min_time_remaining_ms, 290000, "opp_min_time_remaining_ms picks min opponent clock (290s)");
  const keyBeforeTick = h.latestState.actionKey;

  // Advance 1400ms -> running seat 1 clock smoothly counts down locally while idle opponents stay fixed
  h.advance(1400);
  assert.ok(
    h.latestState.my_time_remaining_ms <= 353000 && h.latestState.my_time_remaining_ms >= 352200,
    `expected ~352600ms after 1.4s elapsed, got ${h.latestState.my_time_remaining_ms}`
  );
  assert.equal(h.latestState.opp_min_time_remaining_ms, 290000, "paused opponent clock must not tick down");
  assert.equal(h.latestState.actionKey, keyBeforeTick, "actionKey must remain stable across clock ticks");

  // 50s disconnect timer [1, 250, 2] MUST NOT overwrite match clock!
  h.serverSend({ i: [90, 500, 5, 1, 8, 1, 250, 2, 0] });
  assert.ok(
    h.latestState.my_time_remaining_ms > 300000,
    `disconnect timer kind=2 must not overwrite match clock (got ${h.latestState.my_time_remaining_ms})`
  );

  // Pause clock via [10, -1, -1] -> clock freezes
  h.serverSend({ i: [90, 500, 5, 1, 8, 10, -1, -1, 0] });
  const frozenMs = h.latestState.my_time_remaining_ms;
  h.advance(4000);
  assert.equal(h.latestState.my_time_remaining_ms, frozenMs, "paused clock must freeze cleanly");

  // Near-zero countdown clamps to 0 (never negative)
  h.serverSend({ i: [90, 500, 8, 1, 8, 1, 5, -1, 10, 1, -1, 0] });
  assert.equal(h.latestState.my_time_remaining_ms, 1000);
  h.advance(2500);
  assert.equal(h.latestState.my_time_remaining_ms, 0, "elapsed clock must clamp cleanly to 0");

  // Part B: DOM clock fallback when WS carries no clock frames (and ignores #ih-hud)
  const domNodes = [
    { tagName: "DIV", id: "ih-hud", textContent: "nickitak 0:01" },
    { tagName: "TR", textContent: "#1 alice 18 4:10" },
    { tagName: "TR", textContent: "#2 nickitak 0 2:35" },
    { tagName: "TR", textContent: "#3 bob 12 3:05" },
    { tagName: "TR", textContent: "#4 carol 7 5:00" },
  ];
  const hDom = createHarness(new Map(), { domNodes });
  hDom.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
  hDom.serverSend({ i: [70, 501, 0, 1, 1, 1, 1], s: ["75, 5m", "alice", "nickitak", "bob", "carol"] });
  hDom.serverSend({ i: [73, 501] });
  hDom.serverSend({ i: [88, 501, 4, 1, 1] });
  // Make it our turn (activeSeat=1, gameOutcome=8) with NO clock attrs/tags
  hDom.serverSend({ i: [90, 501, 2, 1, 8, 0] });
  assert.equal(hDom.latestState.time_control_ms, 300000);
  assert.equal(hDom.latestState.my_time_remaining_ms, 155000, "DOM fallback must parse nickitak 2:35 (ignoring #ih-hud 0:01)");
  assert.equal(hDom.latestState.opp_min_time_remaining_ms, 185000, "DOM fallback must compute min opponent clock 3:05");
  hDom.advance(1100);
  assert.ok(
    hDom.latestState.my_time_remaining_ms <= 154200 && hDom.latestState.my_time_remaining_ms >= 153400,
    `DOM fallback must smoothly interpolate elapsed time on our turn (got ${hDom.latestState.my_time_remaining_ms})`
  );
  console.log("PASS Test 56: WS+DOM live clock extraction, timer filtering, smooth interpolation, zero clamp, and actionKey stability");
}
{
  // Test 57: content.js + background.js time_remaining_ms forwarding (pass & play),
  // dynamic timeout scaling, low-clock auto-play delay cap, and hand/decision clock telemetry.
  // Part A: content.js
  const posted = [], calls = [], timers = new Map(), listeners = {};
  let tid = 0;
  const win = {
    location: { hostname: "www.playok.com" },
    addEventListener(type, fn) { listeners[type] = fn; },
    postMessage(msg) { posted.push(msg); },
  };
  const chrome = {
    storage: {
      local: {
        get(_keys, cb) {
          cb({
            ironheart_settings: {
              autoDeal: true,
              autoPlay: true,
              delayMs: 320,
              bot: "gm-ultra",
              engine: "native",
              upgradedToUltraV42: true,
              upgradedToV5Engine: true,
            },
          });
        },
        set() {},
      },
    },
    runtime: {
      id: "test",
      sendMessage(msg, respond) { calls.push({ msg, respond }); },
    },
  };
  const fakeEl = () => ({ style: {}, classList: { add() {}, toggle() {} }, addEventListener() {}, appendChild() {} });
  vm.runInNewContext(fs.readFileSync("extension/content.js", "utf8"), {
    window: win, chrome, crypto: globalThis.crypto, console,
    document: {
      getElementById: () => null,
      createElement: () => ({ ...fakeEl(), querySelector: fakeEl }),
      body: { appendChild() {} },
    },
    setTimeout(fn, ms) { timers.set(++tid, { fn, ms }); return tid; },
    clearTimeout(id) { timers.delete(id); },
    setInterval() { return 1; },
  });
  await new Promise((r) => setImmediate(r));
  const sendState = (st) => listeners.message({ source: win, data: { source: "IRONHEART_PAGE", type: "STATE", payload: st } });

  // 1. Pass phase with healthy clock (354s) -> forwards time_remaining_ms, watchdog = 12000ms
  const passState = {
    ...playState,
    tableId: 77,
    tableEpoch: 11,
    handSerial: 1,
    phase: "pass",
    pass_dir: "left",
    hand: ["2C","3C","4C","5C","6C","7C","8C","9C","TC","JC","QC","KC","AC"],
    legal_moves: [],
    my_time_remaining_ms: 354000,
    opp_min_time_remaining_ms: 290000,
    time_control_ms: 420000,
  };
  sendState(passState);
  const evals1 = calls.filter((c) => c.msg.type === "IRONHEART_EVAL");
  assert.equal(evals1.length, 1);
  assert.equal(evals1[0].msg.payload.mode, "pass");
  assert.equal(evals1[0].msg.payload.time_remaining_ms, 354000, "pass /eval must forward time_remaining_ms");
  assert.ok([...timers.values()].some((t) => t.ms === 12000), "healthy clock must keep 12000ms watchdog");

  // Clock tick on identical pass state must NOT re-trigger /eval
  sendState({ ...passState, my_time_remaining_ms: 353000 });
  assert.equal(calls.filter((c) => c.msg.type === "IRONHEART_EVAL").length, 1, "clock tick must not re-trigger /eval");

  // Respond to pass eval
  evals1[0].respond({
    ok: true, mode: "pass", backend: "native", best_pass: ["AC", "KC", "QC"],
    pass_candidates: [{ cards: ["AC", "KC", "QC"], score: -1.2 }], elapsed_ms: 85,
  });

  // 2. Play phase with moderate clock (28s) -> forwards 28000, watchdog scales to 7500ms
  const playModerate = {
    ...passState,
    phase: "play",
    legal_moves: ["2C"],
    my_time_remaining_ms: 28000,
  };
  sendState(playModerate);
  const eval2 = calls.filter((c) => c.msg.type === "IRONHEART_EVAL").at(-1);
  assert.equal(eval2.msg.payload.mode, "play");
  assert.equal(eval2.msg.payload.time_remaining_ms, 28000, "play /eval must forward time_remaining_ms");
  assert.ok([...timers.values()].some((t) => t.ms === 7500), "28s clock must scale watchdog to 7500ms");
  eval2.respond({
    ok: true, mode: "play", backend: "native", best_card: "2C",
    move_candidates: [{ card: "2C", score: 0.0 }], tricks_played: 0, elapsed_ms: 40,
  });

  // 3. Play phase with critical clock (8s) -> forwards 8000, watchdog scales to 3600ms, play delay capped <= 60ms
  timers.clear();
  const playLow = {
    ...playModerate,
    hand: ["3C","4C","5C","6C","7C","8C","9C","TC","JC","QC","KC","AC"],
    legal_moves: ["3C", "4C"],
    completed_tricks: [{ leader: 0, cards: ["2C", "2D", "2H", "2S"] }],
    my_time_remaining_ms: 8000,
  };
  sendState(playLow);
  const eval3 = calls.filter((c) => c.msg.type === "IRONHEART_EVAL").at(-1);
  assert.equal(eval3.msg.payload.time_remaining_ms, 8000);
  assert.ok([...timers.values()].some((t) => t.ms === 3600), "8s clock must scale watchdog to 3600ms");
  timers.clear();
  eval3.respond({
    ok: true, mode: "play", backend: "native", best_card: "3C",
    move_candidates: [{ card: "3C", score: 0.1 }], tricks_played: 1, elapsed_ms: 25,
  });
  assert.ok([...timers.values()].some((t) => t.ms <= 60), "under 10s clock, auto-play delay must be capped <= 60ms");

  // 4. Invalid/missing clock -> time_remaining_ms omitted cleanly, watchdog = 12000ms
  timers.clear();
  sendState({
    ...playLow,
    hand: ["4C","5C","6C","7C","8C","9C","TC","JC","QC","KC","AC"],
    legal_moves: ["4C"],
    completed_tricks: [
      { leader: 0, cards: ["2C", "2D", "2H", "2S"] },
      { leader: 0, cards: ["3C", "3D", "3H", "3S"] },
    ],
    my_time_remaining_ms: -5,
  });
  const eval4 = calls.filter((c) => c.msg.type === "IRONHEART_EVAL").at(-1);
  assert.equal("time_remaining_ms" in eval4.msg.payload, false, "negative/invalid clock must omit time_remaining_ms");
  assert.ok([...timers.values()].some((t) => t.ms === 12000), "missing/invalid clock must use 12000ms watchdog");

  // 5. Flush hand and verify clock telemetry on hand record & decisions
  sendState({ ...playLow, phase: "hand_over", my_time_remaining_ms: 7200, match_scores: [4, 0, 0, 22] });
  const handLog = calls.find((c) => c.msg.type === "IRONHEART_LOG_HAND")?.msg?.payload;
  assert.ok(handLog, "hand log must be emitted on hand_over");
  assert.equal(handLog.time_control_ms, 420000);
  assert.equal(handLog.start_time_remaining_ms, 354000);
  assert.equal(handLog.end_time_remaining_ms, 7200);
  assert.equal(handLog.decisions[0].my_time_remaining_ms, 354000);
  assert.equal(handLog.decisions[1].my_time_remaining_ms, 28000);
  assert.equal(handLog.decisions[2].my_time_remaining_ms, 8000);

  // Part B: background.js dynamic native HTTP timeout scaling
  let bgListener;
  const recordedTimeouts = [];
  const bgSandbox = {
    chrome: { runtime: { getURL: (p) => p, onMessage: { addListener(fn) { bgListener = fn; } } } },
    crypto: globalThis.crypto, WebAssembly, TextEncoder, TextDecoder, AbortController, clearTimeout, performance,
    setTimeout(fn, ms) { recordedTimeouts.push(ms); return setTimeout(fn, ms); },
    console: { ...console, info() {}, log() {} },
    async fetch(url, options) {
      if (url.endsWith("/eval")) {
        const body = JSON.parse(options.body);
        return { ok: true, json: async () => ({ ok: true, mode: body.mode || "play", best_card: "2C", echoed_time: body.time_remaining_ms ?? null }) };
      }
      const bytes = fs.readFileSync(path.join("extension", url));
      return { ok: true, arrayBuffer: async () => bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) };
    },
  };
  vm.runInNewContext(fs.readFileSync("extension/background.js", "utf8"), bgSandbox);
  const bgSend = (msg) => new Promise((resolve) => bgListener(msg, {}, resolve));
  const cases = [
    [undefined, 6000],
    [120000, 6000],
    [30000, 4000],
    [15000, 2500],
    [8000, 1760],
    [2000, 1200],
  ];
  for (const [clockMs, expectedTimeout] of cases) {
    recordedTimeouts.length = 0;
    const payload = { ...playState, mode: "play", bot: "gm-ultra" };
    if (clockMs !== undefined) payload.time_remaining_ms = clockMs;
    const res = await bgSend({ type: "IRONHEART_EVAL", engine: "native", payload });
    assert.equal(res.ok, true);
    assert.equal(res.echoed_time, clockMs ?? null);
    assert.equal(recordedTimeouts[0], expectedTimeout, `clock=${clockMs}ms must set native timeout=${expectedTimeout}ms`);
  }
  console.log("PASS Test 57: content.js + background.js clock forwarding, dynamic timeouts, low-clock delay cap, and hand telemetry");
}
{
  // Test 58: 2000-2200 Elo Lobby & 100pt Polish.
  // Part A: Direct WTA K=32 EV math at 2050-2200 Elo and short set_rank minRatingForTtype safety.
  const hMath = createHarness();
  const { estimateWtaMatchEloEv, minRatingForTtype } = hMath.helpers;
  const opps2050 = [
    { rating: 2050, ratedProb: 1 },
    { rating: 2050, ratedProb: 1 },
    { rating: 2050, ratedProb: 1 },
  ];
  const ev100 = estimateWtaMatchEloEv(2050, opps2050, 100);
  const ev75 = estimateWtaMatchEloEv(2050, opps2050, 75);
  assert.ok(ev100 > ev75 && ev75 > 0, `at 2050 vs 2050s, 100pt EV (${ev100.toFixed(2)}) must exceed 75pt EV (${ev75.toFixed(2)}) > 0`);
  const opps2150 = [
    { rating: 2150, ratedProb: 1 },
    { rating: 2150, ratedProb: 1 },
    { rating: 2150, ratedProb: 1 },
  ];
  assert.ok(estimateWtaMatchEloEv(2200, opps2150, 100) > 0, "2200 Elo vs 2150 field must still have positive WTA EV");
  // Short set_rank with only 4 brackets -> out-of-range odd ttype=9 must return 99999 (not lo!)
  hMath.serverSend({ i: [31], s: ["set_rank", "999 0 1199 1 1499 2 1799 3"] });
  assert.equal(minRatingForTtype(7), 1800);
  assert.equal(minRatingForTtype(8), 99999);
  assert.equal(minRatingForTtype(9), 99999, "out-of-range odd ttype must return 99999, never duplicate lo");

  // Part B: At 2050 Elo, a stronger ungated 3/4 100pt table (avg 2060) beats a gated 3/4 75pt table (avg 2010),
  // AND when only a strong 75pt (1980 avg) table is open, we join it cleanly without stalling!
  const hPick = createHarness();
  hPick.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
  hPick.serverSend({ i: [31], s: ["set_cols", "5", "set_rank", "999 0 1199 1 1499 2 1799 3"] });
  hPick.serverSend({ i: [33, 2050] });
  hPick.serverSend({ i: [32, 0], s: ["#100... (140)"] });
  hPick.serverSend({
    i: [
      27, 3, 0,
      0, 0, 2050,
      0, 960, 2050, 0, 960, 2060, 0, 960, 2070, // #960: 3/4 100pt ungated (avg 2060)
      0, 961, 2000, 0, 961, 2010, 0, 961, 2020, // #961: 3/4 75pt gated ttype=7 (avg 2010)
      0, 962, 1850, 0, 962, 1840, 0, 962, 1860, // #962: weak 1850 avg -> must be rejected!
    ],
    s: ["nickitak", "a1", "a2", "a3", "b1", "b2", "b3", "c1", "c2", "c3"],
  });
  hPick.serverSend({ i: [70, 960, 0, 1, 1, 1, 0], s: ["100, 7m", "a1", "a2", "a3", ""] });
  hPick.serverSend({ i: [70, 961, 7, 1, 1, 1, 0], s: ["75, 7m", "b1", "b2", "b3", ""] });
  hPick.serverSend({ i: [70, 962, 7, 1, 1, 1, 0], s: ["100, 7m", "c1", "c2", "c3", ""] });
  hPick.hudSend({ type: "SET_AUTO_JOIN", enabled: true, allowJack: false });
  assert.equal(hPick.latestState.lobby_std_open, 2, "must reject 1850-avg #962 while keeping #960 and #961 eligible");
  assert.equal(hPick.sentPackets.find((p) => p.i[0] === 72)?.i[1], 960, "must prefer stronger ungated 3/4 100pt #960 over gated 75pt #961");

  // Only strong 75pt (1980 avg) open at 2050 Elo -> joins promptly instead of stalling
  const h75 = createHarness();
  h75.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
  h75.serverSend({ i: [31], s: ["set_cols", "5", "set_rank", "999 0 1199 1 1499 2 1799 3"] });
  h75.serverSend({ i: [33, 2050] });
  h75.serverSend({ i: [32, 0], s: ["#100... (140)"] });
  h75.serverSend({
    i: [
      27, 3, 0,
      0, 0, 2050,
      0, 963, 1970, 0, 963, 1980, 0, 963, 1990,
    ],
    s: ["nickitak", "d1", "d2", "d3"],
  });
  h75.serverSend({ i: [70, 963, 7, 1, 1, 1, 0], s: ["75, 7m", "d1", "d2", "d3", ""] });
  h75.hudSend({ type: "SET_AUTO_JOIN", enabled: true, allowJack: false });
  assert.equal(h75.sentPackets.find((p) => p.i[0] === 72)?.i[1], 963, "at 2050 Elo must join strong 1980-avg 75pt #963 instead of stalling");

  // Part C: Seated stability after >25s idle wait — joining a borderline positive-EV 2050 table after idle
  // must NOT oscillate join -> instant leave!
  const hStable = createHarness();
  hStable.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
  hStable.serverSend({ i: [31], s: ["set_cols", "5", "set_rank", "999 0 1199 1 1499 2 1799 3"] });
  hStable.serverSend({ i: [33, 2050] });
  hStable.serverSend({ i: [32, 0], s: ["#100... (140)"] });
  hStable.serverSend({
    i: [
      27, 3, 0,
      0, 0, 2050,
      0, 964, 1950, 0, 964, 1960, 0, 964, 1970,
    ],
    s: ["nickitak", "e1", "e2", "e3"],
  });
  // Long 15m 75pt table with 1960 avg: positive EV (~2-3/hr), below 4/hr fresh floor but above 1.5/hr relaxed floor!
  hStable.serverSend({ i: [70, 964, 7, 1, 1, 1, 0], s: ["75, 15m", "e1", "e2", "e3", ""] });
  hStable.hudSend({ type: "SET_AUTO_JOIN", enabled: true, allowJack: false });
  // Simulate being seated at #964 directly -> passesSeatedEloGate must keep us seated (no instant leave [73, 964])!
  hStable.clearSent();
  hStable.serverSend({ i: [73, 964] });
  hStable.serverSend({ i: [88, 964, 4, 8, 3] }); // seated, ready to start
  hStable.advance(5000);
  assert.equal(hStable.sentPackets.some((p) => p.i[0] === 73 && p.i[1] === 964), false, "seated positive-EV 2000+ table must not trigger join->instant-leave oscillation");

  // Part D: 2050 Elo host ladder unlocks ttype=7 (1800+) with minPool=4 and stops at ttype=7 (leaves after floor timeout, never steps to ttype=6/5/4/0).
  const hHost = createHarness();
  hHost.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
  hHost.serverSend({ i: [31], s: ["set_cols", "5", "set_rank", "999 0 1199 1 1499 2 1799 3", "set_tab_gt", "5 7 10 15"] });
  hHost.serverSend({ i: [33, 2050] });
  hHost.serverSend({ i: [32, 0], s: ["#100... (140)"] });
  hHost.serverSend({
    i: [
      27, 3, 0,
      0, 0, 2050,
      0, 0, 1850, 0, 0, 1920, 0, 0, 2010, 0, 0, 2100,
    ],
    s: ["nickitak", "h1", "h2", "h3", "h4"],
  });
  hHost.serverSend({ i: [71, -1, 0], s: [] });
  hHost.hudSend({ type: "SET_AUTO_JOIN", enabled: true, allowJack: false });
  hHost.advance(3000);
  hHost.clearSent();
  hHost.serverSend({ i: [73, 965] });
  hHost.serverSend({ i: [70, 965, 7, 1, 0, 0, 0], s: ["100, 7m", "nickitak", "", "", ""] });
  hHost.serverSend({ i: [88, 965, 5, 4, 0] });
  const hostOpts = new Map(hHost.sentPackets.filter((p) => p.i[0] === 82 && p.i[1] === 965).map((p) => [p.s[0], p.i[2]]));
  assert.equal(hostOpts.get("nop"), 100);
  assert.equal(hostOpts.get("ttype"), 7, "2050 Elo host with 4 eligible 1800+ players must set ttype=7");
  hHost.clearSent();
  hHost.advance(42000);
  assert.equal(hHost.sentPackets.some((p) => p.i[0] === 82 && p.s?.[0] === "ttype"), false, "2000+ host must NEVER step down below ttype=7 (1800+)");
  assert.ok(hHost.sentPackets.some((p) => p.i[0] === 73 && p.i[1] === 965), "2000+ host must leave unfilled ttype=7 table after 40s to re-check lobby");
  console.log("PASS Test 58: 2000-2200 Elo EV math, 100pt vs 75pt selection, seated stability, and 1800+ host floor");
}
{
  // Test 59: Live Amsterdam lobby & leaveTable fixes:
  // A) Client-initiated leaveTable finalizes on op=72 / op=70 without op=74 and never triggers 30s leave_table_stuck reload.
  // B) 2042 Elo joins real Amsterdam 75pt 1800+ tables (3/4 1846/1911/1827 & 2/4 2066/1827) while rejecting 1706/1708 traps.
  // C) Host counts IDLE eligible players (picks ttype=7 over dead ttype=8 when <12 idle 1950+), adopts 75pt in >=65% 75pt rooms,
  //    and stays seated when an 1815 player sits in seat 2 of its 1800+ table.

  // Part A1: op=72 table removal after client [73, tid] finalizes cleanly with zero reload
  const hLeave = createHarness();
  hLeave.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
  hLeave.serverSend({ i: [31], s: ["set_cols", "5", "set_rank", "999 0 1199 1 1499 2 1799 3", "set_tab_gt", "5 7 10 15"] });
  hLeave.serverSend({ i: [33, 2042] });
  hLeave.serverSend({ i: [32, 0], s: ["#100... (140)"] });
  hLeave.serverSend({
    i: [
      27, 3, 0,
      0, 0, 2042,
      0, 0, 1850, 0, 0, 1910, 0, 0, 1980, 0, 0, 2060,
    ],
    s: ["nickitak", "p1", "p2", "p3", "p4"],
  });
  hLeave.serverSend({ i: [71, -1, 0], s: [] });
  hLeave.hudSend({ type: "SET_AUTO_JOIN", enabled: true, allowJack: false });
  hLeave.serverSend({ i: [73, 970] });
  hLeave.serverSend({ i: [70, 970, 7, 1, 0, 0, 0], s: ["100, 7m", "nickitak", "", "", ""] });
  hLeave.serverSend({ i: [88, 970, 5, 4, 0] });
  hLeave.clearSent();
  hLeave.advance(42000);
  assert.ok(hLeave.sentPackets.some((p) => p.i[0] === 73 && p.i[1] === 970), "host must send [73, 970] on timeout");
  // PlayOK server does NOT echo op=74 for client-initiated leave; it removes empty table via op=72!
  hLeave.serverSend({ i: [72, 970] });
  hLeave.advance(35000);
  assert.equal(hLeave.reloadCount, 0, "op=72 after client [73] must finalize cleanly with ZERO leave_table_stuck reloads");
  assert.equal(
    hLeave.postedEvents.some((e) => e.event === "watchdog_recovery" && e.reason === "leave_table_stuck"),
    false,
    "must never fire leave_table_stuck after op=72"
  );

  // Part A2: op=70 removing nickitak from a multi-player table after client [73, tid] finalizes cleanly with zero reload
  const hLeaveMulti = createHarness();
  hLeaveMulti.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
  hLeaveMulti.serverSend({ i: [31], s: ["set_cols", "5", "set_rank", "999 0 1199 1 1499 2 1799 3"] });
  hLeaveMulti.serverSend({ i: [33, 2042] });
  hLeaveMulti.serverSend({ i: [32, 0], s: ["#100... (140)"] });
  hLeaveMulti.serverSend({
    i: [27, 3, 0, 0, 972, 2042, 0, 972, 1650],
    s: ["nickitak", "low1"],
  });
  hLeaveMulti.serverSend({ i: [70, 972, 0, 1, 1, 0, 0], s: ["75, 7m", "nickitak", "low1", "", ""] });
  hLeaveMulti.serverSend({ i: [73, 972] });
  hLeaveMulti.serverSend({ i: [88, 972, 4, 4, 0] });
  hLeaveMulti.hudSend({ type: "SET_AUTO_JOIN", enabled: true, allowJack: false });
  assert.ok(hLeaveMulti.sentPackets.some((p) => p.i[0] === 73 && p.i[1] === 972), "must leave low-Elo #972");
  // Server updates #972 via op=70 without nickitak (and no op=74!)
  hLeaveMulti.serverSend({ i: [70, 972, 0, 0, 1, 0, 0], s: ["75, 7m", "", "low1", "", ""] });
  hLeaveMulti.advance(35000);
  assert.equal(hLeaveMulti.reloadCount, 0, "op=70 removing us after [73] must finalize cleanly with ZERO reload");

  // Part B: 2042 Elo in Amsterdam (~1575 avg room) joins real 75pt 1846/1911/1827 (3/4) and 2066/1827 (2/4), rejects 1706/1708
  const hLive = createHarness();
  hLive.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
  hLive.serverSend({ i: [31], s: ["set_cols", "5", "set_rank", "999 0 1199 1 1499 2 1799 3"] });
  hLive.serverSend({ i: [33, 2042] });
  hLive.serverSend({ i: [32, 0], s: ["#100... (268)"] });
  hLive.serverSend({
    i: [
      27, 3, 0,
      0, 0, 2042,
      0, 114, 1706, 0, 114, 1708,
      0, 130, 1846, 0, 130, 1911, 0, 130, 1827,
      0, 0, 1420, 0, 0, 1480, 0, 0, 1510, 0, 0, 1550, 0, 0, 1490,
    ],
    s: ["nickitak", "lowA", "lowB", "m1", "m2", "m3", "r1", "r2", "r3", "r4", "r5"],
  });
  hLive.serverSend({ i: [70, 114, 0, 1, 1, 0, 0], s: ["75, 7m", "lowA", "lowB", "", ""] });
  hLive.serverSend({ i: [70, 130, 0, 1, 1, 1, 0], s: ["75, 7m", "m1", "m2", "m3", ""] });
  hLive.hudSend({ type: "SET_AUTO_JOIN", enabled: true, allowJack: false });
  assert.equal(hLive.latestState.lobby_std_open, 1, "must accept real 3/4 1846/1911/1827 #130 and reject 1706/1708 #114");
  assert.equal(hLive.sentPackets.find((p) => p.i[0] === 72)?.i[1], 130, "must join #130 (1846/1911/1827 75pt 7m)");

  const hLive2 = createHarness();
  hLive2.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
  hLive2.serverSend({ i: [31], s: ["set_cols", "5", "set_rank", "999 0 1199 1 1499 2 1799 3"] });
  hLive2.serverSend({ i: [33, 2042] });
  hLive2.serverSend({ i: [32, 0], s: ["#100... (268)"] });
  hLive2.serverSend({
    i: [
      27, 3, 0,
      0, 0, 2042,
      0, 130, 2066, 0, 130, 1827,
      0, 0, 1420, 0, 0, 1480, 0, 0, 1510, 0, 0, 1550, 0, 0, 1490,
    ],
    s: ["nickitak", "g1", "g2", "r1", "r2", "r3", "r4", "r5"],
  });
  hLive2.serverSend({ i: [70, 130, 0, 1, 1, 0, 0], s: ["75, 7m", "g1", "g2", "", ""] });
  hLive2.hudSend({ type: "SET_AUTO_JOIN", enabled: true, allowJack: false });
  assert.equal(hLive2.sentPackets.find((p) => p.i[0] === 72)?.i[1], 130, "must join 2/4 2066/1827 #130 instead of projecting 1575 roomAvg");

  // Part C: Amsterdam host meta — 20 busy 1950+ players + only 8 idle 1950+ + 13 idle 1800+, 5/6 active std tables are 75pt
  // -> host MUST pick ttype=7 (1800+) & nop=75, AND MUST NOT flee when an 1815 player sits in seat 2!
  const hMeta = createHarness();
  hMeta.serverSend({ i: [18, 1], s: ["nickitak", "en"] });
  hMeta.serverSend({ i: [31], s: ["set_cols", "5", "set_rank", "999 0 1199 1 1499 2 1799 3", "set_tab_gt", "5 7 10 15"] });
  hMeta.serverSend({ i: [33, 2042] });
  hMeta.serverSend({ i: [32, 0], s: ["#100... (268)"] });
  const op27i = [27, 3, 0, 0, 0, 2042];
  const op27s = ["nickitak"];
  hMeta.serverSend({ i: [71, -1, 0], s: [] });
  // 20 busy 2000+ players at 5 full 75pt tables (#101..#105) + 4 busy at 1 full 100pt table (#106)
  for (let t = 0; t < 6; t++) {
    const tid = 101 + t;
    const names = [];
    for (let s = 0; s < 4; s++) {
      const nm = `busy_${tid}_${s}`;
      op27i.push(0, tid, 1980 + s * 20);
      op27s.push(nm);
      names.push(nm);
    }
    const pts = t < 5 ? "75, 7m" : "100, 7m";
    hMeta.serverSend({ i: [70, tid, 0, 1, 1, 1, 1], s: [pts, ...names] });
  }
  // 8 idle 1950+ players + 5 idle 1800-1949 players (total 13 idle 1800+, only 8 idle 1950+ < 12)
  for (let k = 0; k < 8; k++) {
    op27i.push(0, 0, 1960 + k * 15);
    op27s.push(`idleHi${k}`);
  }
  for (let k = 0; k < 5; k++) {
    op27i.push(0, 0, 1815 + k * 25);
    op27s.push(`idleMid${k}`);
  }
  hMeta.serverSend({ i: op27i, s: op27s });
  hMeta.hudSend({ type: "SET_AUTO_JOIN", enabled: true, allowJack: false });
  hMeta.advance(3000);
  hMeta.clearSent();
  hMeta.serverSend({ i: [73, 199] });
  hMeta.serverSend({ i: [70, 199, 0, 1, 0, 0, 0], s: ["100, 10m", "nickitak", "", "", ""] });
  hMeta.serverSend({ i: [88, 199, 5, 4, 0] });
  const metaOpts = new Map(hMeta.sentPackets.filter((p) => p.i[0] === 82 && p.i[1] === 199).map((p) => [p.s[0], p.i[2]]));
  assert.equal(metaOpts.get("ttype"), 7, "with 24 busy + only 8 idle 1950+, host must pick ttype=7 (1800+), not dead ttype=8 (1950+)");
  assert.equal(metaOpts.get("nop"), 75, "in >=65% 75pt room, host must immediately choose 75pt");
  // Now 1815 player sits in seat 2 of our 1800+ gated table -> MUST STAY SEATED!
  hMeta.clearSent();
  hMeta.serverSend({ i: [70, 199, 7, 1, 1, 0, 0], s: ["75, 7m", "nickitak", "idleMid0", "", ""] });
  hMeta.advance(5000);
  assert.equal(
    hMeta.sentPackets.some((p) => p.i[0] === 73 && p.i[1] === 199),
    false,
    "host at 1800+ gated table must NOT flee when first 1815 opponent sits in seat 2"
  );
  console.log("PASS Test 59: Live Amsterdam leaveTable op=72/op=70 close, 2042 75pt joins, and idle-pool 1800+/75pt hosting");
}
console.log("All 59 PlayOK simulation tests passed");
