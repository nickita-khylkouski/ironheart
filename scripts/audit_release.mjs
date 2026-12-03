import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";
import {createHash} from "node:crypto";

const root = new URL("../", import.meta.url);
const read = path => readFile(new URL(path, root));
const {instance} = await WebAssembly.instantiate(await read("extension/wasm/ironheart.wasm"), {});
const wasm = instance.exports;
function call(name, payload) {
  const ptr = wasm.ironheart_alloc(payload.length);
  try {
    new Uint8Array(wasm.memory.buffer, ptr, payload.length).set(payload);
    wasm[name](ptr, payload.length);
    const result = Buffer.from(wasm.memory.buffer, wasm.ironheart_result_ptr(), wasm.ironheart_result_len());
    const response = JSON.parse(result);
    assert.equal(response.ok, true, JSON.stringify(response));
    return response;
  } finally {
    wasm.ironheart_free(ptr, payload.length);
  }
}

for (const kind of ["belief", "pass", "play"]) {
  const path = `models/${kind}.ihbn`;
  const source = await read(path);
  const bundled = await read("extension/" + path);
  assert.ok(bundled.equals(source), path + " differs from production");
  call("load_" + kind + "_model", bundled);
  console.log(kind, createHash("sha256").update(bundled).digest("hex"));
}
const evaluate = request => call("ironheart_eval", Buffer.from(JSON.stringify({
  bot: "gm-fast", objective: "winner_take_all", target_score: 75,
  allow_moon_minus_26: true, qs_breaks_hearts: true, ...request
})));
const hand = ["QH","2H","5C","4C","9D","7D","JS","5S","3S","8H","3H","TC"];
const play = evaluate({mode:"play", hand, completed_tricks:[{leader:1,cards:["2C","KC","QS","AC"]}]});
assert.deepEqual(play.loaded_models, {belief:true, play:true, pass:true});
assert.equal(play.hearts_broken, true);
assert.ok(play.legal_moves.length > 1 && play.legal_moves.includes(play.best_card));
const full = [...hand,"AC"];
const pass = evaluate({mode:"pass", hand:full, pass_dir:"left"});
assert.equal(new Set(pass.best_pass).size, 3);
assert.ok(pass.best_pass.every(card => full.includes(card)));
for (const minus of [true, false]) {
  const moon = evaluate({mode:"moon", match_scores:[60,0,30,59], allow_moon_minus_26:minus});
  assert.equal(moon.moon_choice, minus ? -1 : 1);
}
const tied = evaluate({mode:"moon", shooter:0, match_scores:[26,0,10,49]});
assert.deepEqual(tied.plus_26_utility, [50,50,0,0]);
if (process.argv.includes("--check-heart-lead")) {
  const heartsAndQueen = [..."23456789TJQ"].map(rank => rank + "H").concat("QS");
  const lead = evaluate({mode:"play", hand:heartsAndQueen,
    completed_tricks:[{leader:1, cards:["2C","4C","5C","AC"]}]});
  assert.equal(lead.hearts_broken, false);
  assert.deepEqual(new Set(lead.legal_moves), new Set(heartsAndQueen));
}
