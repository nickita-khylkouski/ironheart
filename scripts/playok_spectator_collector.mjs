#!/usr/bin/env node
/**
 * IronHeart Passive PlayOK Hearts Spectator Collector (Read-Only, Anonymous Guest)
 *
 * Connects to PlayOK Hearts as a fresh anonymous guest (ZERO cookies / ZERO login /
 * NEVER touches `nickitak`), passively spectates live rated standard Hearts tables
 * using PlayOK's read-only spectator command (`op=72`), reconstructs complete 13-trick
 * 52-card human hands with full PlayOK rule verification (`qs_breaks_hearts=true`),
 * and appends verified hands to `ml/data/playok_spectated_hands.jsonl`.
 *
 * SAFETY GUARANTEES:
 *   - Strict outgoing opcode allowlist: ONLY [1736 (guest login), 2 (pong),
 *     undefined/empty (30s keepalive), 20 (/join room), 72 (spectate table), 73 (close table)].
 *   - NEVER sits down, plays, passes, creates tables, chats, or interferes with any player.
 *   - NEVER reads Chrome cookies, CDP, or `nickitak`'s session.
 *   - Super lightweight: uses PlayOK's native HTTPS long-poll (`hr.js` ef/nf/lf transport),
 *     consuming <0.5% CPU and modest polite bandwidth.
 *
 * Usage:
 *   node scripts/playok_spectator_collector.mjs --workers 3 --duration-sec 90
 *   node scripts/playok_spectator_collector.mjs --workers 4 --out ml/data/playok_spectated_hands.jsonl
 */

import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "..");

// ---------------------------------------------------------------------------
// PlayOK Card & Rule Primitives (exact match to extension/playok_bridge.js & ml/playok_wild_eval.py)
// ---------------------------------------------------------------------------

const PLAYOK_SUITS = ["H", "D", "C", "S"];
const PLAYOK_RANKS = [
  null, null, "2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A", null,
];
const RANK_VALUE = {
  "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8,
  "9": 9, "T": 10, "J": 11, "Q": 12, "K": 13, "A": 14,
};
// Match ml/playok_wild_eval.py card indexing (C=0, D=1, S=2, H=3; 2..A => 0..12)
const EVAL_SUIT_TO_INT = { C: 0, D: 1, S: 2, H: 3 };
const EVAL_RANK_TO_INT = {
  "2": 0, "3": 1, "4": 2, "5": 3, "6": 4, "7": 5, "8": 6,
  "9": 7, "T": 8, "J": 9, "Q": 10, "K": 11, "A": 12,
};
const PASS_CYCLE = ["left", "right", "across", "hold"];
const USER_AGENT =
  "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36";

// Strict read-only outgoing opcode allowlist — mathematically prevents sitting/playing/chatting.
const ALLOWED_OUTGOING_OPS = new Set([undefined, 2, 20, 72, 73, 1736]);

function decodePlayOkCard(rawOrFull) {
  const r = ((rawOrFull % 128) + 128) % 128;
  const rankIdx = Math.floor(r / 8) % 16;
  const suitIdx = r % 4;
  const rankChar = PLAYOK_RANKS[rankIdx];
  const suitChar = PLAYOK_SUITS[suitIdx];
  if (!rankChar || !suitChar) return null;
  return rankChar + suitChar;
}

function cardCodeToEvalInt(code) {
  if (typeof code !== "string" || code.length !== 2) return -1;
  const r = EVAL_RANK_TO_INT[code[0]];
  const s = EVAL_SUIT_TO_INT[code[1]];
  if (r === undefined || s === undefined) return -1;
  return s * 13 + r;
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

function decodeTableCards(arr) {
  if (!Array.isArray(arr) || arr.length === 0) return [];
  const out = [];
  for (const val of arr) {
    const absSeat = Math.floor(val / 128);
    const raw = val % 128;
    const code = decodePlayOkCard(raw);
    if (code && absSeat >= 0 && absSeat < 4) {
      out.push({ seat: absSeat, code });
    }
  }
  return out;
}

/**
 * Validate a reconstructed 13-trick PlayOK Hearts hand (`qs_breaks_hearts=true`).
 * Returns verified payload fields or `{ ok: false, reason }`.
 */
function validateReconstructedHand(completedTricks) {
  if (!Array.isArray(completedTricks) || completedTricks.length !== 13) {
    return { ok: false, reason: "incomplete_tricks" };
  }
  const seatHands = [new Set(), new Set(), new Set(), new Set()];
  const playCardsInt = [];
  const playActors = [];
  const finalHearts = [0, 0, 0, 0];
  const finalRawPoints = [0, 0, 0, 0];
  let finalQueenCaptor = -1;
  let prevWinner = null;

  for (let ti = 0; ti < 13; ti++) {
    const tr = completedTricks[ti];
    if (!tr || !Number.isInteger(tr.leader) || tr.leader < 0 || tr.leader > 3) {
      return { ok: false, reason: "bad_leader" };
    }
    if (!Array.isArray(tr.cards) || tr.cards.length !== 4) {
      return { ok: false, reason: "bad_trick_len" };
    }
    if (ti === 0) {
      if (tr.cards[0] !== "2C") return { ok: false, reason: "t0_not_2c" };
    } else if (tr.leader !== prevWinner) {
      return { ok: false, reason: "leader_mismatch" };
    }

    let tHearts = 0;
    let tHasQs = false;
    for (let pos = 0; pos < 4; pos++) {
      const code = tr.cards[pos];
      const ci = cardCodeToEvalInt(code);
      if (ci < 0) return { ok: false, reason: "bad_card" };
      const actor = (tr.leader + pos) & 3;
      seatHands[actor].add(code);
      playCardsInt.push(ci);
      playActors.push(actor);
      if (code[1] === "H") tHearts++;
      if (code === "QS") tHasQs = true;
    }
    const winner = resolveTrickWinner(tr.leader, tr.cards);
    finalHearts[winner] += tHearts;
    finalRawPoints[winner] += tHearts + (tHasQs ? 13 : 0);
    if (tHasQs) finalQueenCaptor = winner;
    prevWinner = winner;
  }

  if (new Set(playCardsInt).size !== 52) {
    return { ok: false, reason: "not_52_unique" };
  }
  for (let s = 0; s < 4; s++) {
    if (seatHands[s].size !== 13) return { ok: false, reason: "seat_hand_not_13" };
  }
  if (finalQueenCaptor < 0) return { ok: false, reason: "missing_qs" };

  // Replay all 52 plays under exact PlayOK Hearts legality (qs_breaks_hearts = true)
  const remHands = seatHands.map((st) => new Set(st));
  let heartsBroken = false;
  for (let ply = 0; ply < 52; ply++) {
    const ti = Math.floor(ply / 4);
    const pos = ply % 4;
    const tr = completedTricks[ti];
    const code = tr.cards[pos];
    const actor = playActors[ply];
    const h = remHands[actor];
    if (!h.has(code)) return { ok: false, reason: "card_not_in_hand" };

    let legal;
    if (pos === 0) {
      if (ti === 0) {
        legal = new Set(["2C"]);
      } else if (heartsBroken) {
        legal = h;
      } else {
        const nonHearts = [...h].filter((c) => c[1] !== "H");
        if (nonHearts.length === 0 || (nonHearts.length === 1 && nonHearts[0] === "QS")) {
          legal = h;
        } else {
          legal = new Set(nonHearts);
        }
      }
    } else {
      const leadSuit = tr.cards[0][1];
      const follow = [...h].filter((c) => c[1] === leadSuit);
      if (follow.length > 0) {
        legal = new Set(follow);
      } else if (ti === 0) {
        const nonPen = [...h].filter((c) => c[1] !== "H" && c !== "QS");
        legal = nonPen.length > 0 ? new Set(nonPen) : h;
      } else {
        legal = h;
      }
    }

    if (!legal.has(code)) {
      return { ok: false, reason: `illegal_play_ply_${ply}_${code}` };
    }
    h.delete(code);
    if (code[1] === "H" || code === "QS") heartsBroken = true;
  }

  const handUid = crypto
    .createHash("sha1")
    .update(Buffer.from(playCardsInt))
    .digest("hex")
    .slice(0, 16);

  const postPassHands = seatHands.map((st) =>
    [...st].sort((a, b) => cardCodeToEvalInt(a) - cardCodeToEvalInt(b))
  );

  return {
    ok: true,
    handUid,
    postPassHands,
    finalHearts,
    finalQueenCaptor,
    finalRawPoints,
  };
}

// ---------------------------------------------------------------------------
// Deterministic Zero-Overlap Table Partitioning & Elo-Tiered Ranking
// ---------------------------------------------------------------------------

export function tablePrimarySlot(tableId, partitionTotal) {
  const n = Math.max(1, partitionTotal | 0);
  return ((tableId % n) + n) % n;
}

export function getEloTier(avgRating, minElo = 0) {
  const highFloor = Math.max(1700, minElo || 0);
  if (avgRating >= highFloor) return 3; // Premier GM tier (>=1700 or >=minElo)
  if (minElo > 0 && avgRating >= minElo) return 2; // Configured minElo band (e.g. 1650-1699)
  if (avgRating >= 1550) return 1; // Secondary strong-rated fallback (1550-1649)
  return 0; // Low-Elo rated fallback (<1550)
}

export function computeTableScore(lt, st) {
  // Quantize avgRating to 25-pt bands so tiny live rating ticks across IPs never flip bucket rankings.
  const qElo = Math.floor((st.avgRating || 1200) / 25) * 25;
  let score = 0;
  score += lt.isUnrated ? -1000 : 1000;
  score += st.ratedCount * 150 - st.guestCount * 60;
  score += Math.min(1200, Math.max(-400, (qElo - 1100) * 0.8));
  if (lt.ttype >= 3) score += 200; // rating-gated = strong humans!
  if (lt.timeMin <= 7) score += 160; // faster time control = more hands/hr!
  else if (lt.timeMin <= 10) score += 90;
  else if (lt.timeMin >= 15) score -= 50;
  if (lt.targetScore === 75) score += 40;
  // Strong preference to avoid watching nickitak's table (already logged by live bot!)
  if (Array.isArray(lt.players) && lt.players.includes("nickitak")) score -= 500;
  return score;
}

function compareCandidates(a, b) {
  return (b.eloTier - a.eloTier) || (b.score - a.score) || (a.tableId - b.tableId);
}

/**
 * Deterministic zero-overlap assignment of lobby tables across `partitionTotal` independent workers.
 *
 * Every worker seeing the same lobby computes the exact same bijection:
 *   - Pass 0 (if minElo > 0): eligible tables with avgRating >= minElo (preferring >=1700 first).
 *   - Pass 1 (if minElo > 1550): remaining tables with avgRating >= 1550.
 *   - Pass 2: remaining rated tables (only if fewer than `partitionTotal` strong tables exist).
 * Within each pass:
 *   - Phase 1 (Primary): slot `s` claims the #1 table in bucket `tableId % N === s`.
 *     Consecutive table IDs (#101..#107) map 1-to-1 to slots 0..6 with mathematical zero collision.
 *   - Phase 2 (Surplus fallback): any unassigned slot `s` scans neighbor buckets
 *     `(tableId + d) % N === s` for `d = 1..N-1` and claims the best UNCLAIMED surplus table.
 * If `mySlot`'s canonical table is locally blocked, `mySlot` picks the best remaining table NOT
 * canonically assigned to any other slot so local cooldowns still preserve zero overlap.
 */
export function assignPartitionTables(candidates, partitionTotal, slot, minElo = 0, blockedIds = null) {
  const n = Math.max(1, partitionTotal | 0);
  const mySlot = (((slot || 0) % n) + n) % n;
  const blocked = blockedIds instanceof Set ? blockedIds : null;

  if (!Array.isArray(candidates) || candidates.length === 0) {
    return { assignment: null, allAssignments: new Array(n).fill(null) };
  }

  // Legacy single-partition mode (partitionTotal <= 1)
  if (n <= 1) {
    const usable = blocked ? candidates.filter((c) => !blocked.has(c.tableId)) : candidates.slice();
    if (usable.length === 0) return { assignment: null, allAssignments: [null] };
    const preferred = minElo > 0 ? usable.filter((c) => c.avgRating >= minElo) : usable;
    const pool = preferred.length > 0 ? preferred : usable.filter((c) => c.avgRating >= 1550);
    const finalPool = pool.length > 0 ? pool : usable;
    finalPool.sort(compareCandidates);
    const idx = Math.max(0, slot || 0) % finalPool.length;
    const pick = { cand: finalPool[idx], mode: "rank", offset: 0, passTier: finalPool[idx].eloTier };
    return { assignment: pick, allAssignments: [pick] };
  }

  const assigned = new Array(n).fill(null);
  const usedIds = new Set();

  const passes = [];
  if (minElo > 0) {
    passes.push({ name: "minElo", pred: (c) => c.avgRating >= minElo });
  }
  if (minElo > 1550) {
    passes.push({ name: "elo1550", pred: (c) => c.avgRating >= 1550 });
  }
  passes.push({ name: "anyRated", pred: () => true });

  for (let passIdx = 0; passIdx < passes.length; passIdx++) {
    if (assigned.every((x) => x !== null)) break;
    const { pred } = passes[passIdx];
    const buckets = Array.from({ length: n }, () => []);
    for (const c of candidates) {
      if (usedIds.has(c.tableId)) continue;
      if (!pred(c)) continue;
      buckets[tablePrimarySlot(c.tableId, n)].push(c);
    }
    for (let b = 0; b < n; b++) {
      if (buckets[b].length > 1) buckets[b].sort(compareCandidates);
    }

    // Phase 1: Primary bucket ownership (tableId % N === slot)
    for (let s = 0; s < n; s++) {
      if (assigned[s] !== null) continue;
      if (buckets[s].length > 0) {
        const cand = buckets[s].shift();
        assigned[s] = { cand, mode: "primary", offset: 0, passIdx };
        usedIds.add(cand.tableId);
      }
    }

    // Phase 2: Surplus-only fallback to neighbor buckets (tableId + d) % N === slot
    for (let d = 1; d < n; d++) {
      for (let s = 0; s < n; s++) {
        if (assigned[s] !== null) continue;
        const src = (((s - d) % n) + n) % n;
        if (buckets[src].length > 0) {
          const cand = buckets[src].shift();
          assigned[s] = { cand, mode: "fallback", offset: d, passIdx };
          usedIds.add(cand.tableId);
        }
      }
    }
  }

  let myPick = assigned[mySlot];

  // If my canonical pick is locally blocked (e.g. stalled/unreachable), pick the best table
  // NOT assigned to any other slot (preferring my primary bucket, then nearest fallback offset).
  if (myPick && blocked && blocked.has(myPick.cand.tableId)) {
    const otherUsed = new Set();
    for (let s = 0; s < n; s++) {
      if (s !== mySlot && assigned[s]) otherUsed.add(assigned[s].cand.tableId);
    }
    const free = candidates
      .filter((c) => !blocked.has(c.tableId) && !otherUsed.has(c.tableId))
      .sort(compareCandidates);
    myPick = null;
    for (let d = 0; d < n && !myPick; d++) {
      const src = (((mySlot - d) % n) + n) % n;
      const match = free.find((c) => tablePrimarySlot(c.tableId, n) === src);
      if (match) {
        myPick = { cand: match, mode: d === 0 ? "primary" : "fallback", offset: d, passIdx: 0 };
      }
    }
  }

  // Last resort ONLY when fewer than `partitionTotal` active eligible tables exist in the entire room
  if (!myPick) {
    const usable = blocked ? candidates.filter((c) => !blocked.has(c.tableId)) : candidates.slice();
    if (usable.length > 0) {
      usable.sort(compareCandidates);
      myPick = { cand: usable[mySlot % usable.length], mode: "overflow", offset: n, passIdx: passes.length };
    }
  }

  return { assignment: myPick, allAssignments: assigned };
}

// ---------------------------------------------------------------------------
// CLI Parsing
// ---------------------------------------------------------------------------

function parseArgs(argv) {
  const opts = {
    workers: 1,
    durationSec: 0, // 0 = run until SIGINT/SIGTERM
    maxHands: 0, // 0 = unlimited
    outPath: path.join(REPO_ROOT, "ml", "data", "playok_spectated_hands.jsonl"),
    ratedOnly: true,
    allowJack: false,
    minElo: 0,
    preferredRoom: "",
    slot: 0,
    partitionTotal: 1,
    quiet: false,
    debug: false,
    statusIntervalSec: 15,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--workers" && argv[i + 1]) opts.workers = Math.max(1, Math.min(6, parseInt(argv[++i], 10) || 1));
    else if (a === "--duration-sec" && argv[i + 1]) opts.durationSec = Math.max(0, parseInt(argv[++i], 10) || 0);
    else if (a === "--max-hands" && argv[i + 1]) opts.maxHands = Math.max(0, parseInt(argv[++i], 10) || 0);
    else if (a === "--out" && argv[i + 1]) opts.outPath = path.resolve(argv[++i]);
    else if (a === "--include-unrated") opts.ratedOnly = false;
    else if (a === "--allow-jack") opts.allowJack = true;
    else if (a === "--min-elo" && argv[i + 1]) opts.minElo = parseInt(argv[++i], 10) || 0;
    else if (a === "--room" && argv[i + 1]) opts.preferredRoom = argv[++i];
    else if (a === "--slot" && argv[i + 1]) opts.slot = Math.max(0, parseInt(argv[++i], 10) || 0);
    else if (a === "--partition-total" && argv[i + 1]) {
      opts.partitionTotal = Math.max(1, parseInt(argv[++i], 10) || 1);
    }
    else if (a === "--status-interval" && argv[i + 1]) opts.statusIntervalSec = Math.max(5, parseInt(argv[++i], 10) || 15);
    else if (a === "--quiet") opts.quiet = true;
    else if (a === "--debug") opts.debug = true;
    else if (a === "--help" || a === "-h") {
      console.log(`Usage: node scripts/playok_spectator_collector.mjs [options]
  --workers N           Number of polite anonymous guest sessions (default: 1; PlayOK limits 1 guest/IP)
  --duration-sec S      Stop cleanly after S seconds (0 = run continuously, default: 0)
  --max-hands N         Stop cleanly after capturing N new hands in this session (0 = unlimited)
  --out PATH            Output JSONL path (default: ml/data/playok_spectated_hands.jsonl)
  --include-unrated     Also spectate unrated tables (default: rated tables only)
  --allow-jack          Also spectate Jack-of-Diamonds (-10) tables (default: standard Hearts only)
  --min-elo N           Preferred minimum mean table Elo (default: 0; prefers >=1700, falls back cleanly)
  --room NAME           Preferred PlayOK room name (e.g. "#100...", "amsterdam", "#200...")
  --slot K              Worker slot index (0..N-1) for zero-overlap multi-IP fleets
  --partition-total N   Total fleet partitions for deterministic tableId % N partitioning (default: 1)
  --status-interval S   Seconds between status log lines (default: 15)
  --quiet               Reduce per-hand verbose logging
  --debug               Log live trick-by-trick debug trace`);
      process.exit(0);
    }
  }
  return opts;
}

// ---------------------------------------------------------------------------
// Shared Coordinator State (Dedup, Output Writer, Table Claiming)
// ---------------------------------------------------------------------------

class CollectorCoordinator {
  constructor(opts) {
    this.opts = opts;
    this.startedAt = Date.now();
    this.stopping = false;
    this.claimedTables = new Map(); // `${room}:${tableId}` -> workerId
    this.seenHandUids = new Set();
    this.stats = {
      handsCapturedSession: 0,
      handsDuplicateSkipped: 0,
      handsValidationFailed: 0,
      handsPreexisting: 0,
      failReasons: {},
      tablesOpened: 0,
      roomsSeen: new Set(),
      uniquePlayers: new Set(),
      eloSum: 0,
      eloCount: 0,
      passDirCounts: { left: 0, right: 0, across: 0, hold: 0 },
    };

    fs.mkdirSync(path.dirname(opts.outPath), { recursive: true });
    if (fs.existsSync(opts.outPath)) {
      const content = fs.readFileSync(opts.outPath, "utf8");
      for (const line of content.split("\n")) {
        const trimmed = line.trim();
        if (!trimmed) continue;
        try {
          const obj = JSON.parse(trimmed);
          if (obj && obj.hand_uid) {
            this.seenHandUids.add(obj.hand_uid);
            this.stats.handsPreexisting++;
          }
        } catch {
          // ignore malformed line
        }
      }
    }
  }

  claimKey(room, tableId) {
    return `${room || "default"}:${tableId}`;
  }

  tryClaimTable(workerId, room, tableId) {
    const key = this.claimKey(room, tableId);
    const holder = this.claimedTables.get(key);
    if (holder !== undefined && holder !== workerId) return false;
    this.claimedTables.set(key, workerId);
    return true;
  }

  releaseWorkerClaims(workerId) {
    for (const [k, v] of this.claimedTables.entries()) {
      if (v === workerId) this.claimedTables.delete(k);
    }
  }

  isClaimedByOther(workerId, room, tableId) {
    const holder = this.claimedTables.get(this.claimKey(room, tableId));
    return holder !== undefined && holder !== workerId;
  }

  recordHand(record) {
    if (this.seenHandUids.has(record.hand_uid)) {
      this.stats.handsDuplicateSkipped++;
      return false;
    }
    this.seenHandUids.add(record.hand_uid);
    fs.appendFileSync(this.opts.outPath, JSON.stringify(record) + "\n", "utf8");
    this.stats.handsCapturedSession++;
    if (record.pass_dir && this.stats.passDirCounts[record.pass_dir] !== undefined) {
      this.stats.passDirCounts[record.pass_dir]++;
    }
    for (const p of record.players || []) {
      if (p.username) this.stats.uniquePlayers.add(p.username);
      if (typeof p.rating === "number" && p.rating >= 500 && p.rating <= 3500) {
        this.stats.eloSum += p.rating;
        this.stats.eloCount++;
      }
    }
    if (!this.opts.quiet) {
      const elos = (record.players || []).map((p) => (p.rating ? String(p.rating) : p.is_guest ? "G" : "?")).join("/");
      const names = (record.players || []).map((p) => p.username || "?").join(",");
      console.log(
        `[HAND #${this.stats.handsCapturedSession}] uid=${record.hand_uid} room=${record.room_name} ` +
          `tbl=#${record.tableId} (${record.table_desc}) dir=${record.pass_dir}` +
          `${record.pass_dir_verified_by_counts ? "✓" : "~"} ` +
          `pts=${record.final_raw_points.join("/")} elo=[${elos}] players=[${names}]`
      );
    }
    if (this.opts.maxHands > 0 && this.stats.handsCapturedSession >= this.opts.maxHands && this.onMaxHands) {
      this.onMaxHands();
    }
    return true;
  }

  recordValidationFailure(reason) {
    this.stats.handsValidationFailed++;
    this.stats.failReasons[reason] = (this.stats.failReasons[reason] || 0) + 1;
  }

  printSummary(prefix = "STATUS") {
    const elapsedSec = Math.max(1, (Date.now() - this.startedAt) / 1000);
    const ratePerHr = (this.stats.handsCapturedSession / elapsedSec) * 3600;
    const avgElo = this.stats.eloCount > 0 ? Math.round(this.stats.eloSum / this.stats.eloCount) : 0;
    const tables = [...this.claimedTables.keys()].join(",") || "-";
    console.log(
      `[${prefix}] elapsed=${elapsedSec.toFixed(0)}s | captured=${this.stats.handsCapturedSession} ` +
        `(${ratePerHr.toFixed(1)} hands/hr) | dup=${this.stats.handsDuplicateSkipped} | ` +
        `fail=${this.stats.handsValidationFailed} | players=${this.stats.uniquePlayers.size} | ` +
        `avgElo=${avgElo || "-"} | dirs=${JSON.stringify(this.stats.passDirCounts)} | ` +
        `activeTables=${this.claimedTables.size} [${tables}]`
    );
  }
}

// ---------------------------------------------------------------------------
// Single Anonymous Guest Passive Spectator Worker
// ---------------------------------------------------------------------------

class SpectatorWorker {
  constructor(workerId, coord) {
    this.id = workerId;
    this.coord = coord;
    this.opts = coord.opts;

    this.sid = null;
    this.guestName = "";
    this.connected = false;
    this.stopped = false;
    this.abortCtrl = null;
    this.keepaliveTimer = null;
    this.watchdogTimer = null;

    // Room & lobby state
    this.playerColsMask = 0;
    this.inTournamentMode = false;
    this.roomsList = [];
    this.currentRoomName = "";
    this.roomJoinedAt = 0;
    this.receivedRoomPlayers = false;
    this.roomPlayers = new Set();
    this.playerRatings = new Map();
    this.playerMeta = new Map();
    this.lobbyTables = new Map();
    this.blockedTables = new Map(); // tableId -> unblockMs

    // Active spectated table state (1 table per PlayOK session due to set_tab_mt=0)
    this.openTable = null;
    this.lastTableSwitchAt = 0;
    this.lastRoomSwitchAt = 0;
    this.lastReclaimCheckAt = 0;
    this.pendingOpenTableId = null;
    this.pendingOpenAt = 0;
    this.pendingOpenMeta = null;
  }

  log(msg) {
    if (!this.opts.quiet) {
      console.log(`[W${this.id}${this.guestName ? ":" + this.guestName : ""}] ${msg}`);
    }
  }

  async sendPkt(ints, strs = null) {
    if (!this.sid || this.stopped) return false;
    const op = Array.isArray(ints) && ints.length > 0 ? ints[0] : undefined;
    if (!ALLOWED_OUTGOING_OPS.has(op)) {
      throw new Error(`SAFETY VIOLATION: blocked outgoing opcode ${op}`);
    }
    const payload = strs && strs.length > 0 ? { i: ints, s: strs } : { i: ints };
    const body = JSON.stringify(payload);
    const res = await fetch(`https://x.playok.com/w/${this.sid}`, {
      method: "POST",
      body,
      headers: {
        Origin: "https://www.playok.com",
        "User-Agent": USER_AGENT,
      },
      signal: this.abortCtrl ? this.abortCtrl.signal : undefined,
    });
    return res.ok;
  }

  async bootstrapGuestSession() {
    // 1. Fresh anonymous Hearts landing fetch (ZERO account cookies!)
    const pageRes = await fetch("https://www.playok.com/en/hearts/", {
      headers: {
        Cookie: "kguest=1; kbeta=hr",
        "User-Agent": USER_AGENT,
      },
      signal: this.abortCtrl ? this.abortCtrl.signal : undefined,
    });
    if (!pageRes.ok) {
      throw new Error(`Bootstrap HTTP ${pageRes.status}`);
    }
    const html = await pageRes.text();
    const ap = (html.match(/window\.ap\s*=\s*(\d+)/) || [])[1] || "";
    const ge = (html.match(/window\.ge\s*=\s*(\d+)/) || [])[1] || "";

    // 2. Open PlayOK native HTTPS long-poll session (`hr.js` ef())
    const r0 = await fetch("https://x.playok.com/r/0", {
      method: "POST",
      body: "1",
      headers: {
        Origin: "https://www.playok.com",
        "User-Agent": USER_AGENT,
      },
      signal: this.abortCtrl ? this.abortCtrl.signal : undefined,
    });
    if (!r0.ok) {
      throw new Error(`Session init HTTP ${r0.status}`);
    }
    const sid = (await r0.text()).trim();
    if (!sid || sid.length < 6) {
      throw new Error(`Invalid PlayOK session id: ${sid}`);
    }
    this.sid = sid;

    // 3. Send anonymous guest login packet (`op=1736`, token = "+" + "|ap|ge")
    const token = "+" + (ap ? "|" + ap : "") + (ge ? "|" + ge : "");
    const ok = await this.sendPkt(
      [1736],
      [
        token,
        "en",
        "b",
        this.opts.preferredRoom || "",
        USER_AGENT,
        `/${Date.now()}/3`,
        "w",
        "1440x900 1",
        "ref:https://www.playok.com/en/hearts/",
        "ver:263",
      ]
    );
    if (!ok) throw new Error("Guest login POST failed");
    this.connected = true;
  }

  resetRoomState() {
    this.flushPendingHandIfReady(true);
    this.coord.releaseWorkerClaims(this.id);
    this.lobbyTables.clear();
    this.roomPlayers.clear();
    this.blockedTables.clear();
    this.openTable = null;
    this.pendingOpenTableId = null;
    this.pendingOpenMeta = null;
    this.roomJoinedAt = Date.now();
    this.receivedRoomPlayers = false;
  }

  parsePlayerStats(arr, startIdx, len) {
    if (len < 1 || startIdx + len > arr.length) return null;
    let idx = startIdx;
    const flags = arr[idx++];
    const isGuest = (flags & 2) !== 0;
    let tableNum = 0;
    let stat2 = 0;
    let rating = 0;
    const mask = this.playerColsMask;
    if (mask > 0) {
      if ((mask & 1) !== 0 && idx < startIdx + len) tableNum = arr[idx++];
      if ((mask & 2) !== 0 && idx < startIdx + len) stat2 = arr[idx++];
      if ((mask & 4) !== 0 && idx < startIdx + len) rating = arr[idx++];
    } else if (len >= 2) {
      const lastVal = arr[startIdx + len - 1];
      if (lastVal >= 500 && lastVal <= 3500) rating = lastVal;
    }
    return { flags, isGuest, tableNum, stat2, rating };
  }

  recordPlayerInfo(uname, info) {
    if (!uname || !info) return;
    this.roomPlayers.add(uname);
    this.playerMeta.set(uname, info);
    if (!info.isGuest && info.rating >= 500 && info.rating <= 3500) {
      this.playerRatings.set(uname, info.rating);
    } else if (info.isGuest) {
      this.playerRatings.delete(uname);
    }
  }

  parseLobbyTableEntry(zArr, sArr) {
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
    let filledCount = 0;
    for (let i = 0; i < 4; i++) {
      if (seats[i] === 1 || seats[i] === 2) filledCount++;
    }
    const isUnrated = desc.includes("(x)");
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
      filledCount,
      isUnrated,
      isJackMinus10,
      targetScore,
      targetKnown: Boolean(tm),
      timeMin,
    };
  }

  upsertLobbyTable(zArr, sArr) {
    const entry = this.parseLobbyTableEntry(zArr, sArr);
    if (!entry) return null;
    this.lobbyTables.set(entry.tableId, entry);
    if (this.openTable && this.openTable.tableId === entry.tableId) {
      this.openTable.players = entry.players.slice();
      this.openTable.tableDesc = entry.desc;
      this.openTable.filledCount = entry.filledCount;
      if (entry.targetKnown) this.openTable.targetScore = entry.targetScore;
      this.openTable.isUnrated = entry.isUnrated || this.openTable.isUnrated;
      this.openTable.jackMinus10 = entry.isJackMinus10 || this.openTable.jackMinus10;
    }
    return entry;
  }

  getTableEloStats(players) {
    let ratedCount = 0;
    let guestCount = 0;
    let sum = 0;
    for (const p of players) {
      if (!p) continue;
      const meta = this.playerMeta.get(p);
      if (meta && meta.isGuest) {
        guestCount++;
      } else if (this.playerRatings.has(p)) {
        ratedCount++;
        sum += this.playerRatings.get(p);
      } else if (/[0-9]{3,}g$/i.test(p)) {
        guestCount++;
      }
    }
    return {
      ratedCount,
      guestCount,
      avgRating: ratedCount > 0 ? Math.round(sum / ratedCount) : 1200,
    };
  }

  buildPlayersArray(names) {
    return [0, 1, 2, 3].map((seat) => {
      const uname = names[seat] || "";
      const meta = this.playerMeta.get(uname);
      const rating = this.playerRatings.has(uname) ? this.playerRatings.get(uname) : null;
      const isGuest = meta ? Boolean(meta.isGuest) : /[0-9]{3,}g$/i.test(uname) && rating === null;
      return {
        seat,
        username: uname,
        rating,
        is_guest: isGuest,
      };
    });
  }

  createOpenTableState(tableId) {
    const lt = this.lobbyTables.get(tableId);
    const now = Date.now();
    return {
      tableId,
      roomName: this.currentRoomName,
      openedAt: now,
      matchEpoch: now,
      lastActivityAt: now,
      lastCardEventAt: now,
      inGame: false,
      wasInGame: false,
      gameOutcome: 8,
      ttype: lt ? lt.ttype : 0,
      isUnrated: lt ? lt.isUnrated : false,
      jackMinus10: lt ? lt.isJackMinus10 : false,
      targetScore: lt ? lt.targetScore : 75,
      timeMin: lt ? lt.timeMin : 10,
      tableDesc: lt ? lt.desc : "",
      filledCount: lt ? lt.filledCount : 4,
      players: lt ? lt.players.slice() : ["", "", "", ""],
      scores: [0, 0, 0, 0],
      scoreMask: 0,
      handCounts: [0, 0, 0, 0],
      // Exact scorecard tracking from op=91 / op=92
      scoreHistoryKnown: false,
      completedHandsInMatch: 0,
      // Pre-hand pass detection (tag=13 counts dipping to 10 before 2C is led)
      preHandSawPass: false,
      // Current hand reconstruction
      activeHand: null,
      pendingFlushHand: null,
      pendingFlushAt: 0,
      assignmentMode: this.pendingOpenMeta ? this.pendingOpenMeta.mode : "primary",
      assignmentOffset: this.pendingOpenMeta ? this.pendingOpenMeta.offset : 0,
    };
  }

  startNewActiveHand(t, now) {
    // Flush any previous 13-trick hand before overwriting
    this.flushPendingHandIfReady(true);

    const handIdx = t.scoreHistoryKnown ? t.completedHandsInMatch : null;
    const cycleDir = handIdx !== null ? PASS_CYCLE[handIdx % 4] : null;
    let passDir = cycleDir;
    let verifiedByCounts = false;

    if (cycleDir === "hold") {
      verifiedByCounts = !t.preHandSawPass;
    } else if (cycleDir !== null) {
      verifiedByCounts = t.preHandSawPass;
    } else {
      // Fallback if op=91 wasn't received yet
      passDir = t.preHandSawPass ? "left" : "hold";
      verifiedByCounts = false;
    }

    t.activeHand = {
      startedCleanly: true,
      handIndexInMatch: handIdx,
      passDir,
      passDirVerifiedByCounts: verifiedByCounts,
      sawPassPhase: t.preHandSawPass,
      startScores: t.scores.slice(),
      endScores: null,
      handScoreDelta: null,
      players: this.buildPlayersArray(t.players),
      startTs: now,
      endTs: null,
      completedTricks: [],
      completedCardSet: new Set(),
      currentTrickMap: new Map(), // absSeat -> code
      seenCards: new Set(),
      expectedLeader: null,
      broken: false,
      flushed: false,
    };
    t.preHandSawPass = false;
    if (this.opts.debug) {
      this.log(
        `[DBG] NEW HAND #${handIdx ?? "?"} dir=${passDir} verified=${verifiedByCounts} scores=${t.scores.join("/")}`
      );
    }
  }

  tryCommitTrickFromDc(t, dcDecoded, now) {
    if (!dcDecoded || dcDecoded.length !== 4) return;
    const codes = dcDecoded.map((x) => x.code);
    const leader = dcDecoded[0].seat;
    // Verify clockwise seat order
    for (let i = 0; i < 4; i++) {
      if (dcDecoded[i].seat !== ((leader + i) & 3)) return;
    }
    if (new Set(codes).size !== 4) return;

    // If this completed trick is Trick 1 (starts with 2C) and we don't have it yet, start a new hand!
    if (
      codes[0] === "2C" &&
      (!t.activeHand || t.activeHand.broken || !t.activeHand.seenCards.has("2C"))
    ) {
      this.startNewActiveHand(t, now);
    }

    const h = t.activeHand;
    if (!h || h.broken || h.completedTricks.length >= 13) return;

    // Already committed this exact trick?
    if (codes.every((c) => h.completedCardSet.has(c))) return;
    // Partial overlap with already-committed tricks => corrupted/mid-join state
    if (codes.some((c) => h.completedCardSet.has(c))) return;

    // Verify leader consistency
    if (h.completedTricks.length === 0) {
      if (codes[0] !== "2C") return; // Joined mid-hand; ignore until next 2C!
    } else if (h.expectedLeader !== null && leader !== h.expectedLeader) {
      h.broken = true;
      if (this.opts.debug) {
        this.log(`[DBG] dc leader mismatch got=${leader} exp=${h.expectedLeader} cards=${codes.join(",")}`);
      }
      return;
    }

    // Commit this trick!
    h.completedTricks.push({ leader, cards: codes });
    for (const c of codes) {
      h.completedCardSet.add(c);
      h.seenCards.add(c);
    }
    // Remove committed cards from currentTrickMap if they were buffered there
    for (const [seat, c] of [...h.currentTrickMap.entries()]) {
      if (h.completedCardSet.has(c)) h.currentTrickMap.delete(seat);
    }
    h.expectedLeader = resolveTrickWinner(leader, codes);
    t.lastCardEventAt = now;

    if (this.opts.debug) {
      this.log(`[DBG] dc commit T${h.completedTricks.length}: L${leader} ${codes.join(" ")} -> next L${h.expectedLeader}`);
    }

    if (h.completedTricks.length === 13) {
      h.endTs = now;
      h.endScores = t.scores.slice();
      t.pendingFlushHand = h;
      t.pendingFlushAt = now;
      t.activeHand = null;
    }
  }

  tryIngestObCards(t, obDecoded, now) {
    if (!obDecoded || obDecoded.length === 0) return;

    // Check if 2C just appeared as the start of a brand-new hand
    const twoC = obDecoded.find((x) => x.code === "2C");
    if (
      twoC &&
      (!t.activeHand || t.activeHand.broken || !t.activeHand.seenCards.has("2C"))
    ) {
      this.startNewActiveHand(t, now);
    }

    const h = t.activeHand;
    if (!h || h.broken || h.completedTricks.length >= 13) return;

    const newlyPlayed = obDecoded.filter((x) => !h.seenCards.has(x.code));
    if (newlyPlayed.length === 0) return;

    if (h.expectedLeader === null) {
      if (h.completedTricks.length === 0) {
        const tc = newlyPlayed.find((x) => x.code === "2C") || obDecoded.find((x) => x.code === "2C");
        if (!tc) return; // Mid-hand join: wait for next hand's 2C
        h.expectedLeader = tc.seat;
      } else {
        h.broken = true;
        return;
      }
    }

    const pending = newlyPlayed.slice();
    let safety = 0;
    while (pending.length > 0 && safety < 12) {
      safety++;
      const leader = h.expectedLeader;
      const expectedSeat = (leader + h.currentTrickMap.size) & 3;
      const idx = pending.findIndex((x) => x.seat === expectedSeat);
      const item = idx >= 0 ? pending.splice(idx, 1)[0] : pending.shift();

      if (h.seenCards.has(item.code)) continue;
      if (h.currentTrickMap.has(item.seat)) {
        h.broken = true;
        return;
      }
      h.seenCards.add(item.code);
      h.currentTrickMap.set(item.seat, item.code);
      t.lastCardEventAt = now;

      if (h.currentTrickMap.size === 4) {
        const cards = [];
        let ok = true;
        for (let i = 0; i < 4; i++) {
          const s = (leader + i) & 3;
          const c = h.currentTrickMap.get(s);
          if (!c) {
            ok = false;
            break;
          }
          cards.push(c);
        }
        if (ok) {
          h.completedTricks.push({ leader, cards });
          for (const c of cards) h.completedCardSet.add(c);
          h.expectedLeader = resolveTrickWinner(leader, cards);
          if (this.opts.debug) {
            this.log(`[DBG] ob commit T${h.completedTricks.length}: L${leader} ${cards.join(" ")} -> next L${h.expectedLeader}`);
          }
        }
        h.currentTrickMap.clear();

        if (h.completedTricks.length === 13) {
          h.endTs = now;
          h.endScores = t.scores.slice();
          t.pendingFlushHand = h;
          t.pendingFlushAt = now;
          t.activeHand = null;
          return;
        }
      }
    }
  }

  flushPendingHandIfReady(force = false) {
    const t = this.openTable;
    if (!t || !t.pendingFlushHand || t.pendingFlushHand.flushed) return false;
    const h = t.pendingFlushHand;
    const now = Date.now();
    // Wait up to 2.5s for op=92 score delta unless forced
    if (!force && !h.handScoreDelta && now - t.pendingFlushAt < 2500) return false;

    h.flushed = true;
    t.pendingFlushHand = null;

    // Filter out Jack-10 or unrated if configured
    if (t.jackMinus10 && !this.opts.allowJack) return true;
    if (t.isUnrated && this.opts.ratedOnly) return true;

    // Refresh player ratings in case op=25 arrived mid-hand
    const refreshedPlayers = this.buildPlayersArray(h.players.map((p) => p.username));

    const val = validateReconstructedHand(h.completedTricks);
    if (!val.ok) {
      this.coord.recordValidationFailure(val.reason);
      this.log(`Dropped table #${t.tableId} hand: ${val.reason}`);
      return true;
    }

    const computedEndScores =
      Array.isArray(h.handScoreDelta) && h.handScoreDelta.length === 4 && Array.isArray(h.startScores) && h.startScores.length === 4
        ? h.startScores.map((v, i) => v + h.handScoreDelta[i])
        : h.endScores || t.scores.slice();

    const record = {
      schema: "playok_spectated_v1",
      source: "playok_spectator",
      id: `playok_spec:${t.roomName}:${t.tableId}:${t.matchEpoch}:${h.handIndexInMatch ?? "x"}`,
      hand_uid: val.handUid,
      site: "playok",
      room_name: t.roomName,
      tableId: t.tableId,
      table_desc: t.tableDesc,
      ttype: t.ttype,
      time_control_min: t.timeMin,
      target_score: t.targetScore,
      is_rated: !t.isUnrated,
      jack_minus_10: t.jackMinus10,
      objective: "winner_take_all",
      allow_moon_minus_26: true,
      ts_start: h.startTs,
      ts_end: h.endTs || now,
      duration_sec: Math.round(((h.endTs || now) - h.startTs) / 100) / 10,
      hand_index_in_match: h.handIndexInMatch,
      pass_dir: h.passDir || "hold",
      pass_dir_verified_by_counts: h.passDirVerifiedByCounts,
      saw_pass_phase: h.sawPassPhase,
      start_match_scores: h.startScores,
      end_match_scores: computedEndScores,
      hand_score_delta: h.handScoreDelta,
      players: refreshedPlayers,
      post_pass_hands: val.postPassHands,
      completed_tricks: h.completedTricks,
      final_hearts: val.finalHearts,
      final_queen_captor: val.finalQueenCaptor,
      final_raw_points: val.finalRawPoints,
    };

    this.coord.recordHand(record);
    return true;
  }

  handlePacket(pkt) {
    if (!pkt || !Array.isArray(pkt.i) || pkt.i.length < 1) return;
    const b = pkt.i;
    const s = Array.isArray(pkt.s) ? pkt.s : [];
    const op = b[0];
    const now = Date.now();

    if (op === 1) {
      // Server ping -> pong
      this.sendPkt([2]).catch(() => {});
      return;
    }

    if (op === 18 && s.length >= 1) {
      this.guestName = String(s[0] || "");
      this.log(`Logged in passively as guest ${this.guestName}`);
      return;
    }

    if (op === 31 && s.length >= 2) {
      for (let i = 0; i + 1 < s.length; i += 2) {
        if (s[i] === "set_cols") this.playerColsMask = parseInt(s[i + 1], 10) || 0;
        else if (s[i] === "set_tournaments") this.inTournamentMode = parseInt(s[i + 1], 10) !== 0;
      }
      return;
    }

    if (op === 30) {
      this.resetRoomState();
      for (let i = 0; i + 1 < s.length; i += 2) {
        if (s[i] === "set_cols") this.playerColsMask = parseInt(s[i + 1], 10) || 0;
        else if (s[i] === "set_tournaments") this.inTournamentMode = parseInt(s[i + 1], 10) !== 0;
      }
      return;
    }

    if (op === 32 && b.length >= 2 && s.length >= 1) {
      const lines = String(s[0] || "").split("\n");
      if (this.inTournamentMode) lines.unshift("-");
      const parsed = [];
      for (let i = 0; i < lines.length; i++) {
        const raw = String(lines[i] || "").trim();
        if (!raw || raw === "-") continue;
        const name = (raw.split(/\s+/)[0] || "").replace(/\(.*$/, "").trim();
        if (!name || name === "-") continue;
        const m = raw.match(/\((\d+)\)\s*$/);
        const count = m ? parseInt(m[1], 10) : 0;
        const isTournament = /\btourn/i.test(raw) || /^#t\d/i.test(name) || /^#\d{4,}$/.test(name);
        const isCurrent = i === b[1];
        parsed.push({ name, count, raw, isTournament, isCurrent });
        if (isCurrent) {
          this.currentRoomName = name;
          this.coord.stats.roomsSeen.add(name);
        }
      }
      if (parsed.length > 0) this.roomsList = parsed;
      if (this.opts.preferredRoom) {
        const want = this.opts.preferredRoom.trim().toLowerCase();
        if (this.currentRoomName.toLowerCase() !== want) {
          const target = this.roomsList.find(
            (r) => !r.isTournament && r.name.toLowerCase() === want
          );
          if (target && now - this.lastRoomSwitchAt > 5000) {
            this.lastRoomSwitchAt = now;
            this.log(`Switching from ${this.currentRoomName || "?"} -> preferred room ${target.name} (${target.count})`);
            this.sendPkt([20], ["/join " + target.name]).catch(() => {});
          }
        }
      }
      return;
    }

    if (op === 24 && s.length >= 1) {
      this.roomPlayers.delete(String(s[0] || ""));
      return;
    }

    if (op === 25 && b.length >= 2 && s.length >= 1) {
      const info = this.parsePlayerStats(b, 1, b.length - 1);
      this.recordPlayerInfo(String(s[0] || ""), info);
      return;
    }

    if (op === 27 && b.length >= 3) {
      this.roomPlayers.clear();
      const d = b[1];
      const e = b[2];
      let g = 3;
      let h = 0;
      while (d > 0 && g + d <= b.length && h + 1 + e <= s.length) {
        const uname = String(s[h] || "");
        const info = this.parsePlayerStats(b, g, d);
        this.recordPlayerInfo(uname, info);
        g += d;
        h += 1 + e;
      }
      this.receivedRoomPlayers = true;
      if (!this.openTable && this.lobbyTables.size > 0) {
        this.maybePickTable();
      }
      return;
    }

    if (op === 71 && b.length >= 3) {
      this.lobbyTables.clear();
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
        this.upsertLobbyTable(zSlice, sSlice);
        g += k;
        e += h;
      }
      this.maybePickTable();
      return;
    }

    if (op === 70 && b.length >= 3 && s.length >= 1) {
      this.upsertLobbyTable(b, s);
      if (!this.openTable) this.maybePickTable();
      return;
    }

    if (op === 72 && b.length >= 2) {
      this.lobbyTables.delete(b[1]);
      return;
    }

    // 73: Server opened table for us to spectate
    if (op === 73 && b.length >= 2) {
      const tid = b[1];
      this.flushPendingHandIfReady(true);
      if (b.length >= 3 && s.length >= 1) this.upsertLobbyTable(b, s);
      this.openTable = this.createOpenTableState(tid);
      this.pendingOpenTableId = null;
      this.pendingOpenMeta = null;
      this.coord.stats.tablesOpened++;
      const st = this.getTableEloStats(this.openTable.players);
      const partInfo =
        this.opts.partitionTotal > 1
          ? ` slot=${this.opts.slot % this.opts.partitionTotal}/${this.opts.partitionTotal} ` +
            `bkt=${tablePrimarySlot(tid, this.opts.partitionTotal)} lane=${this.openTable.assignmentMode}` +
            (this.openTable.assignmentOffset > 0 ? `+${this.openTable.assignmentOffset}` : "")
          : "";
      this.log(
        `Spectating #${tid} [${this.openTable.roomName || this.currentRoomName || "?"}]${partInfo} (${this.openTable.tableDesc}, avgElo=${st.avgRating}, ` +
          `rated=${st.ratedCount}/4) [${this.openTable.players.join(", ")}]`
      );
      return;
    }

    // 74: Server closed table
    if (op === 74 && b.length >= 2) {
      const tid = b[1];
      if (this.opts.debug) this.log(`[DBG] op74 closed #${tid}`);
      if (this.openTable && this.openTable.tableId === tid) {
        this.flushPendingHandIfReady(true);
        this.openTable = null;
        this.coord.releaseWorkerClaims(this.id);
      }
      return;
    }

    // 88: Table state [88, tableId, Ka, ja, mySeat]
    if (op === 88 && b.length >= 5) {
      const tid = b[1];
      if (!this.openTable || this.openTable.tableId !== tid) return;
      const t = this.openTable;
      t.lastActivityAt = now;
      const prevInGame = t.inGame;
      t.inGame = (b[3] & 1) !== 0;
      if (this.opts.debug) {
        this.log(`[DBG] op88 #${tid} Ka=${b[2]} ja=${b[3]} inGame=${t.inGame} (prev=${prevInGame})`);
      }
      if (t.inGame && !prevInGame) {
        // Brand-new match started!
        this.flushPendingHandIfReady(true);
        t.matchEpoch = now;
        t.scores = [0, 0, 0, 0];
        t.scoreMask = 0;
        t.scoreHistoryKnown = true;
        t.completedHandsInMatch = 0;
        t.preHandSawPass = false;
        t.activeHand = null;
        t.wasInGame = true;
      } else if (!t.inGame && prevInGame) {
        this.flushPendingHandIfReady(true);
      }
      return;
    }

    // 89: Table options
    if (op === 89 && b.length >= 2) {
      const tid = b[1];
      if (!this.openTable || this.openTable.tableId !== tid) return;
      const t = this.openTable;
      t.lastActivityAt = now;
      for (let d = 0; d < b.length - 2 && d < s.length; d++) {
        const key = s[d];
        const val = parseInt(b[d + 2], 10);
        if (key === "nop" && val > 0) t.targetScore = val;
        else if (key === "jr") t.jackMinus10 = val !== 0;
        else if (key === "gtype") t.isUnrated = val === 0;
        else if (key === "ttype") t.ttype = val;
        else if (key === "tg" && val > 0) t.timeMin = val;
      }
      if ((t.jackMinus10 && !this.opts.allowJack) || (t.isUnrated && this.opts.ratedOnly)) {
        this.leaveCurrentTable("rule_mismatch", 120000);
      }
      return;
    }

    // 91: Full scorecard history for current match (also sent at end of every hand!)
    if (op === 91 && b.length >= 2) {
      const tid = b[1];
      if (!this.openTable || this.openTable.tableId !== tid) return;
      const t = this.openTable;
      const vals = b.slice(2);
      const prevCount = t.completedHandsInMatch;
      t.scoreHistoryKnown = true;
      t.completedHandsInMatch = Math.floor(vals.length / 4);
      if (this.opts.debug) {
        this.log(`[DBG] op91 #${tid} completedHandsInMatch=${t.completedHandsInMatch} (prev=${prevCount})`);
      }
      if (t.pendingFlushHand && !t.pendingFlushHand.flushed && vals.length >= 4) {
        t.pendingFlushHand.handScoreDelta = vals.slice(vals.length - 4);
        t.pendingFlushHand.endScores = t.scores.slice();
        if (this.flushPendingHandIfReady(true)) {
          this.maybeOptimizeTableBetweenHands("hand_finished");
        }
      }
      return;
    }

    // 92: Appended scorecard row for just-completed hand!
    if (op === 92 && b.length >= 2) {
      const tid = b[1];
      if (!this.openTable || this.openTable.tableId !== tid) return;
      const t = this.openTable;
      const vals = b.slice(2);
      if (this.opts.debug) {
        this.log(`[DBG] op92 #${tid} vals=[${vals.join(",")}] pending=${Boolean(t.pendingFlushHand)} activeTricks=${t.activeHand ? t.activeHand.completedTricks.length : -1}`);
      }
      const addedHands = Math.floor(vals.length / 4);
      if (addedHands > 0) {
        if (!t.scoreHistoryKnown) {
          t.scoreHistoryKnown = true;
          t.completedHandsInMatch = addedHands;
        } else {
          t.completedHandsInMatch += addedHands;
        }
        if (t.pendingFlushHand && !t.pendingFlushHand.flushed && vals.length >= 4) {
          t.pendingFlushHand.handScoreDelta = vals.slice(vals.length - 4);
          t.pendingFlushHand.endScores = t.scores.slice();
          if (this.flushPendingHandIfReady(true)) {
            this.maybeOptimizeTableBetweenHands("hand_finished");
          }
        }
      }
      return;
    }

    // 90: Live table state update (TLV tags 11=current trick, 15=previous trick, 13=seat card counts, attrs=scores)
    if (op === 90 && b.length >= 4 && b.length >= b[2] + 4) {
      const tid = b[1];
      if (!this.openTable || this.openTable.tableId !== tid) return;
      const t = this.openTable;
      t.lastActivityAt = now;

      const end = 3 + b[2];
      let idx = 5;
      let obRaw = null;
      let dcRaw = null;
      const seatCountsUpdate = new Map();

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
          if (cnt < 0 || idx + 2 + cnt > end) return;
          obRaw = b.slice(idx + 2, idx + 2 + cnt);
          idx += 2 + cnt;
        } else if (tag === 15) {
          if (idx + 2 > end) break;
          const cnt = b[idx + 1];
          if (cnt < 0 || idx + 2 + cnt > end) return;
          dcRaw = b.slice(idx + 2, idx + 2 + cnt);
          idx += 2 + cnt;
        } else if (tag === 12) {
          if (idx + 2 > end) break;
          const cnt = b[idx + 1];
          if (cnt < 0 || idx + 2 + cnt > end) return;
          idx += 2 + cnt;
        } else if (tag === 13) {
          if (idx + 4 > end) break;
          const seat = b[idx + 1];
          const totalCnt = b[idx + 2];
          const visCnt = b[idx + 3];
          if (visCnt < 0 || idx + 4 + visCnt > end) return;
          if (seat >= 0 && seat < 4) seatCountsUpdate.set(seat, totalCnt);
          idx += 4 + visCnt;
        } else if (tag === 14) {
          if (idx + 2 > end) break;
          const subType = b[idx + 1];
          if (subType === 0) {
            if (idx + 5 > end) break;
            const totalLen = b[idx + 4];
            if (totalLen < 2 || idx + 4 + totalLen > end) return;
            idx += 4 + totalLen;
          } else if (subType === 1 || subType === 2) {
            if (idx + 4 > end) break;
            idx += 4;
          } else if (subType === 1978) {
            idx += 2;
          } else {
            break;
          }
        } else {
          break;
        }
      }

      // Parse cumulative scores (attrId === 1)
      const numAttrs = b[3 + b[2]];
      if (numAttrs > 0) {
        const attrIdsStart = b[2] + 4;
        let rowStart = attrIdsStart + numAttrs;
        let seatIdx = 0;
        while (b.length >= rowStart + numAttrs && seatIdx < 4) {
          for (let d = 0; d < numAttrs; d++) {
            if (b[attrIdsStart + d] === 1) {
              t.scores[seatIdx] = b[rowStart + d];
              t.scoreMask |= 1 << seatIdx;
            }
          }
          rowStart += numAttrs;
          seatIdx++;
        }
      }

      if (b[2] > 1) {
        t.gameOutcome = b[4];
      }

      for (const [seat, cnt] of seatCountsUpdate.entries()) {
        t.handCounts[seat] = cnt;
      }

      const boardSig = `${(obRaw || []).join(",")}|${(dcRaw || []).join(",")}|${t.handCounts.join(",")}`;
      if (boardSig !== t.lastBoardSig) {
        t.lastBoardSig = boardSig;
        t.lastCardEventAt = now;
        if (this.opts.debug) {
          const obStr = decodeTableCards(obRaw || []).map((x) => `${x.seat}:${x.code}`).join(",");
          const dcStr = decodeTableCards(dcRaw || []).map((x) => `${x.seat}:${x.code}`).join(",");
          this.log(
            `[DBG] op90 #${tid} inGame=${t.inGame} out=${t.gameOutcome} cnt=[${t.handCounts.join(",")}] ob=[${obStr}] dc=[${dcStr}]`
          );
        }
      }

      // Detect pass phase BEFORE Trick 1: seat handCount === 10 while table is empty
      const obEmpty = !obRaw || obRaw.length === 0;
      const inPrePlay =
        !t.activeHand || t.activeHand.completedTricks.length === 13 || t.activeHand.broken;
      if (inPrePlay && obEmpty) {
        const any10 = t.handCounts.some((c) => c === 10);
        const all10or13 = t.handCounts.every((c) => c === 10 || c === 13);
        if (any10 && all10or13) {
          t.preHandSawPass = true;
        }
      }

      // 1. Process previous completed trick (tag=15) FIRST so Trick 13 finishes before next hand!
      if (dcRaw && dcRaw.length === 4) {
        const dcDecoded = decodeTableCards(dcRaw);
        if (dcDecoded.length === 4) {
          this.tryCommitTrickFromDc(t, dcDecoded, now);
        }
      }

      // 2. Process current trick cards (tag=11)
      if (obRaw && obRaw.length > 0) {
        const obDecoded = decodeTableCards(obRaw);
        if (obDecoded.length > 0) {
          this.tryIngestObCards(t, obDecoded, now);
        }
      }

      // If gameOutcome != 8 (match ended), flush pending 13-trick hand
      if (t.gameOutcome !== 8) {
        this.flushPendingHandIfReady(true);
      }
    }
  }

  isMidHand(t = this.openTable) {
    if (!t) return false;
    if (t.pendingFlushHand && !t.pendingFlushHand.flushed) return true;
    if (t.activeHand && !t.activeHand.broken) return true;
    return false;
  }

  buildEligibleCandidates() {
    const now = Date.now();
    const candidates = [];
    const blockedIds = new Set();
    for (const lt of this.lobbyTables.values()) {
      if (lt.filledCount < 4) continue;
      if (lt.ttype === 1 || lt.ttype === 2) continue; // private tables
      if (this.opts.ratedOnly && lt.isUnrated) continue;
      if (!this.opts.allowJack && lt.isJackMinus10) continue;
      if (this.coord.isClaimedByOther(this.id, this.currentRoomName, lt.tableId)) continue;

      const blockedUntil = this.blockedTables.get(lt.tableId) || 0;
      if (blockedUntil > now) blockedIds.add(lt.tableId);

      const st = this.getTableEloStats(lt.players);
      const eloTier = getEloTier(st.avgRating, this.opts.minElo);
      const score = computeTableScore(lt, st);
      candidates.push({
        lt,
        tableId: lt.tableId,
        avgRating: st.avgRating,
        ratedCount: st.ratedCount,
        eloTier,
        score,
      });
    }
    return { candidates, blockedIds };
  }

  selectBestTableCandidate({ ignoreBlocked = false } = {}) {
    const { candidates, blockedIds } = this.buildEligibleCandidates();
    if (candidates.length === 0) return null;
    const { assignment } = assignPartitionTables(
      candidates,
      this.opts.partitionTotal || 1,
      this.opts.slot || 0,
      this.opts.minElo || 0,
      ignoreBlocked ? null : blockedIds
    );
    if (!assignment || !assignment.cand) return null;
    return {
      lt: assignment.cand.lt,
      tableId: assignment.cand.tableId,
      avgRating: assignment.cand.avgRating,
      eloTier: assignment.cand.eloTier,
      mode: assignment.mode,
      offset: assignment.offset,
    };
  }

  maybePickTable() {
    if (this.stopped || !this.connected) return;
    if (this.openTable || this.pendingOpenTableId !== null) return;
    const now = Date.now();
    if (now - this.lastTableSwitchAt < 3000) return;

    if (this.opts.preferredRoom) {
      const want = this.opts.preferredRoom.trim().toLowerCase();
      if (!this.currentRoomName || this.currentRoomName.toLowerCase() !== want) {
        const target = this.roomsList.find(
          (r) => !r.isTournament && r.name.toLowerCase() === want
        );
        if (target && now - this.lastRoomSwitchAt > 5000) {
          this.lastRoomSwitchAt = now;
          this.log(`Joining preferred room ${target.name} (${target.count}) before picking table`);
          this.sendPkt([20], ["/join " + target.name]).catch(() => {});
        }
        return;
      }
    }

    // Wait briefly after joining a room for op=27 player ratings so all fleet workers see identical Elos
    if (!this.receivedRoomPlayers && this.roomJoinedAt > 0 && now - this.roomJoinedAt < 2500) {
      return;
    }

    const pick = this.selectBestTableCandidate();
    if (pick && pick.lt) {
      if (this.coord.tryClaimTable(this.id, this.currentRoomName, pick.lt.tableId)) {
        this.lastTableSwitchAt = now;
        this.pendingOpenTableId = pick.lt.tableId;
        this.pendingOpenAt = now;
        this.pendingOpenMeta = { mode: pick.mode, offset: pick.offset };
        this.sendPkt([72, pick.lt.tableId]).catch(() => {});
      }
      return;
    }

    // If explicitly pinned to a preferred room (e.g. --room "#100..."), stay put and wait for tables
    if (this.opts.preferredRoom) return;

    // No unclaimed active table in current room -> politely try busiest alternate room
    if (now - this.lastRoomSwitchAt > 30000 && this.roomsList.length >= 2) {
      const alt = this.roomsList
        .filter((r) => !r.isTournament && r.name !== this.currentRoomName && r.count >= 8)
        .sort((a, b) => b.count - a.count)[0];
      if (alt) {
        this.lastRoomSwitchAt = now;
        this.log(`No unclaimed active tables in ${this.currentRoomName}; joining ${alt.name} (${alt.count})`);
        this.sendPkt([20], ["/join " + alt.name]).catch(() => {});
      }
    }
  }

  /**
   * Between-hands (NEVER mid-hand!) zero-overlap lane reclaim & Elo upgrade check:
   *   1. If currently on a fallback/overflow table (not our primary `tableId % N === slot` lane):
   *      - Reclaim our exclusive primary bucket as soon as an eligible table is open there.
   *      - Or yield immediately if our fallback table is no longer assigned to our slot (prevents drift overlap).
   *   2. If currently on our primary bucket but avgElo is low (<1500, or <minElo) and a >=1750 table
   *      is open in our primary bucket, upgrade cleanly between hands.
   */
  maybeOptimizeTableBetweenHands(trigger = "watchdog") {
    if (this.stopped || !this.connected || !this.openTable) return false;
    const n = this.opts.partitionTotal || 1;
    if (n <= 1) return false;

    const t = this.openTable;
    if (this.isMidHand(t)) return false; // ZERO mid-hand drop guarantee!

    const now = Date.now();
    if (now - t.openedAt < 10000) return false;
    const minIntervalMs =
      trigger === "hand_finished"
        ? 5000
        : t.assignmentMode === "overflow"
          ? 15000
          : 60000;
    if (now - this.lastReclaimCheckAt < minIntervalMs) return false;
    this.lastReclaimCheckAt = now;

    const ideal = this.selectBestTableCandidate({ ignoreBlocked: false });
    if (!ideal || !ideal.lt) return false;

    const mySlot = (((this.opts.slot || 0) % n) + n) % n;
    const curIsPrimary = tablePrimarySlot(t.tableId, n) === mySlot;

    if (ideal.tableId === t.tableId) {
      // Refresh our stored mode/offset in case our table became primary or changed fallback offset
      t.assignmentMode = ideal.mode;
      t.assignmentOffset = ideal.offset;
      return false;
    }

    const curStats = this.getTableEloStats(t.players);

    if (!curIsPrimary) {
      if (ideal.mode === "primary") {
        this.leaveCurrentTable(
          `reclaim_primary_#${ideal.tableId}_elo${ideal.avgRating}`,
          10000
        );
        this.maybePickTable();
        return true;
      }
      // Yield fallback/overflow table if canonical assignment moved us to a distinct non-overlapping table
      if (ideal.mode === "fallback" || t.assignmentMode === "overflow") {
        this.leaveCurrentTable(
          `yield_${t.assignmentMode}_to_#${ideal.tableId}_${ideal.mode}+${ideal.offset}`,
          15000
        );
        this.maybePickTable();
        return true;
      }
      return false;
    }

    // Currently in our primary bucket: only upgrade if current table is low-Elo and primary bucket has >=1750
    const upgradeTarget = Math.max(1750, this.opts.minElo || 0);
    const curIsLowElo = curStats.avgRating < 1500 || (this.opts.minElo > 0 && curStats.avgRating < this.opts.minElo);
    if (curIsLowElo && ideal.mode === "primary" && ideal.avgRating >= upgradeTarget) {
      this.leaveCurrentTable(
        `upgrade_elo_${curStats.avgRating}_to_#${ideal.tableId}_elo${ideal.avgRating}`,
        30000
      );
      this.maybePickTable();
      return true;
    }

    return false;
  }

  leaveCurrentTable(reason, cooldownMs = 45000) {
    if (!this.openTable) return;
    const tid = this.openTable.tableId;
    this.flushPendingHandIfReady(true);
    this.blockedTables.set(tid, Date.now() + cooldownMs);
    this.log(`Leaving #${tid} (${reason})`);
    this.openTable = null;
    this.coord.releaseWorkerClaims(this.id);
    this.sendPkt([73, tid]).catch(() => {});
  }

  watchdogTick() {
    if (this.stopped || !this.connected) return;
    const now = Date.now();
    const flushed = this.flushPendingHandIfReady(false);
    if (flushed && this.openTable) {
      if (this.maybeOptimizeTableBetweenHands("hand_finished")) return;
    }

    if (this.pendingOpenTableId !== null && now - this.pendingOpenAt > 10000) {
      this.blockedTables.set(this.pendingOpenTableId, now + 30000);
      this.coord.releaseWorkerClaims(this.id);
      this.pendingOpenTableId = null;
      this.pendingOpenMeta = null;
    }

    if (this.openTable) {
      const t = this.openTable;
      const idleMs = now - t.lastActivityAt;
      const noCardMs = now - t.lastCardEventAt;
      const openAgeMs = now - t.openedAt;

      if (!t.inGame && openAgeMs > 20000 && idleMs > 18000) {
        this.leaveCurrentTable("not_in_game", 45000);
      } else if (t.filledCount < 4 && openAgeMs > 15000) {
        this.leaveCurrentTable("underfilled", 45000);
      } else if (noCardMs > 75000) {
        this.leaveCurrentTable("stalled_75s", 60000);
      } else if (!this.isMidHand(t)) {
        this.maybeOptimizeTableBetweenHands("watchdog");
      }
    } else {
      this.maybePickTable();
    }
  }

  async run() {
    let backoffMs = 2000;
    while (!this.stopped && !this.coord.stopping) {
      this.abortCtrl = new AbortController();
      try {
        await this.bootstrapGuestSession();
        backoffMs = 2000;

        this.keepaliveTimer = setInterval(() => {
          this.sendPkt([]).catch(() => {});
        }, 28000);
        this.watchdogTimer = setInterval(() => {
          this.watchdogTick();
        }, 4000);

        let consecutivePollErrors = 0;
        while (!this.stopped && !this.coord.stopping) {
          const rr = await fetch(`https://x.playok.com/r/${this.sid}`, {
            method: "POST",
            headers: {
              Origin: "https://www.playok.com",
              "User-Agent": USER_AGENT,
            },
            signal: this.abortCtrl.signal,
          });
          if (!rr.ok) {
            consecutivePollErrors++;
            if (consecutivePollErrors >= 3) {
              throw new Error(`Poll HTTP ${rr.status} x${consecutivePollErrors}`);
            }
            await sleep(500);
            continue;
          }
          consecutivePollErrors = 0;
          const txt = await rr.text();
          if (txt && txt.length > 0) {
            const lines = txt.split("\n");
            for (const line of lines) {
              if (!line) continue;
              let pkt;
              try {
                pkt = JSON.parse(line);
              } catch {
                continue;
              }
              this.handlePacket(pkt);
            }
          }
          await sleep(40);
        }
      } catch (err) {
        if (!this.stopped && !this.coord.stopping) {
          this.log(`Connection reset (${err.message || err}); reconnecting in ${backoffMs}ms`);
          this.cleanupTimers();
          this.resetRoomState();
          this.connected = false;
          this.sid = null;
          await sleep(backoffMs);
          backoffMs = Math.min(30000, backoffMs * 2);
        }
      } finally {
        this.cleanupTimers();
      }
    }
    await this.gracefulClose();
  }

  cleanupTimers() {
    if (this.keepaliveTimer) {
      clearInterval(this.keepaliveTimer);
      this.keepaliveTimer = null;
    }
    if (this.watchdogTimer) {
      clearInterval(this.watchdogTimer);
      this.watchdogTimer = null;
    }
  }

  async gracefulClose() {
    this.flushPendingHandIfReady(true);
    this.cleanupTimers();
    if (this.openTable && this.sid) {
      const tid = this.openTable.tableId;
      this.openTable = null;
      try {
        await fetch(`https://x.playok.com/w/${this.sid}`, {
          method: "POST",
          body: JSON.stringify({ i: [73, tid] }),
          headers: { Origin: "https://www.playok.com", "User-Agent": USER_AGENT },
        });
      } catch {
        // ignore close errors
      }
    }
    this.coord.releaseWorkerClaims(this.id);
    this.connected = false;
  }

  stop() {
    this.stopped = true;
    this.cleanupTimers();
    if (this.abortCtrl) {
      try {
        this.abortCtrl.abort();
      } catch {
        // ignore
      }
    }
  }
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

// ---------------------------------------------------------------------------
// Main Entrypoint
// ---------------------------------------------------------------------------

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  const coord = new CollectorCoordinator(opts);

  console.log(
    `[START] PlayOK Passive Spectator Collector | workers=${opts.workers} | ` +
      `room=${opts.preferredRoom || "auto"} | slot=${opts.slot}/${opts.partitionTotal} | ` +
      `minElo=${opts.minElo} | duration=${opts.durationSec ? opts.durationSec + "s" : "continuous"} | ` +
      `ratedOnly=${opts.ratedOnly} | allowJack=${opts.allowJack} | ` +
      `out=${opts.outPath} (preexisting=${coord.stats.handsPreexisting})`
  );

  const workers = [];
  for (let i = 0; i < opts.workers; i++) {
    workers.push(new SpectatorWorker(i + 1, coord));
  }

  const statusTimer = setInterval(() => {
    coord.printSummary("STATUS");
  }, opts.statusIntervalSec * 1000);

  let stopTimer = null;
  const shutdown = (sig) => {
    if (coord.stopping) return;
    coord.stopping = true;
    clearInterval(statusTimer);
    if (stopTimer) clearTimeout(stopTimer);
    console.log(`[STOP] Shutting down cleanly (${sig})...`);
    for (const w of workers) w.stop();
  };
  coord.onMaxHands = () => shutdown(`max-hands=${opts.maxHands}`);

  process.on("SIGINT", () => shutdown("SIGINT"));
  process.on("SIGTERM", () => shutdown("SIGTERM"));

  if (opts.durationSec > 0) {
    stopTimer = setTimeout(() => shutdown(`duration=${opts.durationSec}s`), opts.durationSec * 1000);
  }

  // Politely stagger worker logins by 1.2s each
  const runs = workers.map(async (w, idx) => {
    if (idx > 0) await sleep(idx * 1200);
    if (!coord.stopping) await w.run();
  });

  await Promise.allSettled(runs);
  clearInterval(statusTimer);
  coord.printSummary("FINAL");
}

const isDirectRun =
  process.argv[1] && path.resolve(process.argv[1]) === path.resolve(fileURLToPath(import.meta.url));

if (isDirectRun) {
  main().catch((err) => {
    console.error("[FATAL]", err);
    process.exit(1);
  });
}
