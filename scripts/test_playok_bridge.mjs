#!/usr/bin/env node
// Automated end-to-end simulation test suite for extension/playok_bridge.js
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";

const bridgePath = path.resolve("extension/playok_bridge.js");
const bridgeSrc = fs.readFileSync(bridgePath, "utf8");

function createHarness() {
  let now = 1_700_000_000_000;
  let nextTimerId = 1;
  const timers = new Map();
  const sentPackets = [];
  const postedStates = [];
  const postedEvents = [];
  const windowListeners = new Map();
  const storageMap = new Map();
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

  const fakeDate = function (...args) {
    if (args.length === 0) return new Date(now);
    return new Date(...args);
  };
  fakeDate.now = () => now;
  fakeDate.UTC = Date.UTC;
  fakeDate.parse = Date.parse;
  fakeDate.prototype = Date.prototype;

  const schedule = (fn, delay, recurring) => {
    const id = nextTimerId++;
    timers.set(id, { id, fn, at: now + Math.max(0, Number(delay) || 0), delay: Math.max(1, Number(delay) || 1), recurring });
    return id;
  };
  const cancel = (id) => timers.delete(id);

  const locationObj = {
    origin: "https://www.playok.com",
    pathname: "/en/hearts/",
    hash: "",
    reload() {
      reloadCount++;
    },
  };
  Object.defineProperty(locationObj, "href", {
    get: () => `${locationObj.origin}${locationObj.pathname}${locationObj.hash}`,
    set: (v) => {
      hrefAssigned = v;
    },
  });

  const windowObj = {
    WebSocket: FakeWebSocket,
    location: locationObj,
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

  const documentObj = {
    querySelector: () => null,
    querySelectorAll: () => [],
  };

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

  vm.runInNewContext(bridgeSrc, sandbox, { filename: "playok_bridge.js" });

  // Simulate hr.js opening a PlayOK WebSocket
  const ws = new sandbox.window.WebSocket("wss://p.playok.com:443/ws/");
  ws.emit("open", {});

  function serverSend(pkt) {
    ws.emit("message", { data: JSON.stringify(pkt) + "\n" });
  }

  function hudSend(msg) {
    for (const fn of windowListeners.get("message") || []) {
      fn({ source: windowObj, data: { source: "IRONHEART_HUD", ...msg } });
    }
  }

  function advance(ms) {
    const target = now + ms;
    while (true) {
      let next = null;
      for (const t of timers.values()) {
        if (t.at <= target && (!next || t.at < next.at)) {
          next = t;
        }
      }
      if (!next) break;
      now = next.at;
      if (next.recurring) {
        next.at = now + next.delay;
      } else {
        timers.delete(next.id);
      }
      next.fn();
    }
    now = target;
  }

  function clearSent() {
    sentPackets.length = 0;
  }

  return {
    serverSend,
    hudSend,
    advance,
    clearSent,
    sentPackets,
    postedStates,
    postedEvents,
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
  assert.equal(h.latestState.lobby_std_open, 2, "only #106 and #107 should be eligible at 1420");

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

  h.advance(3000);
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
  assert.equal(opts.get("nop"), 75, "host config must set nop=75");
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
  const tlvPlay = [13, 0, 0, 13, ...post13, 14, 0, 0, 0, 6, 1, 0, 1, 1, 0];
  h.serverSend({ i: [90, 137, 2 + tlvPlay.length, 0, 8, ...tlvPlay, 0] });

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

console.log("\nALL 9 PLAYOK BRIDGE SIMULATION TESTS PASSED!");


