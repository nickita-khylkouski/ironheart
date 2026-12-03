// IronHeart v4 MV3 Service Worker — hosts embedded Rust WASM engine + optional native bridge.

let wasmInstancePromise = null;
const textEncoder = new TextEncoder();
const textDecoder = new TextDecoder("utf-8");

// Optional neural `.ihbn` models, bundled under extension/models/.
// Drop trained files there (exact names) and they are hot-loaded into the
// WASM engine at startup; when absent the engine runs heuristic/PIMC only.
const NEURAL_MODELS = [
  { kind: "belief", path: "models/belief.ihbn" },
  { kind: "play", path: "models/play.ihbn" },
  { kind: "pass", path: "models/pass.ihbn" },
];

// Read the module's shared result buffer (fresh view: linear memory may
// have grown since any earlier view was created).
function readWasmResult(exports) {
  const outLen = exports.ironheart_result_len();
  const outPtr = exports.ironheart_result_ptr();
  const memOut = new Uint8Array(exports.memory.buffer, outPtr, outLen);
  return JSON.parse(textDecoder.decode(memOut));
}

// Call one of the Rust neural loaders with raw `.ihbn` bytes.
function callNeuralLoader(exports, loaderName, bytes) {
  const loader = exports[loaderName];
  if (typeof loader !== "function") return { ok: false, error: `missing export ${loaderName}` };
  const buf = new Uint8Array(bytes);
  const inPtr = exports.ironheart_alloc(buf.length);
  try {
    new Uint8Array(exports.memory.buffer, inPtr, buf.length).set(buf);
    loader(inPtr, buf.length);
    return readWasmResult(exports);
  } finally {
    exports.ironheart_free(inPtr, buf.length);
  }
}

// Fetch each optional neural model and hot-load it into the WASM engine.
// Missing files (404) and invalid models are logged and skipped — neural
// loading must never break engine startup.
async function loadNeuralModels(exports) {
  const loaded = { belief: false, play: false, pass: false };
  const loaderFor = (kind) =>
    typeof exports[`load_${kind}_model`] === "function"
      ? `load_${kind}_model`
      : `ironheart_load_${kind}_model`;
  if (typeof exports[loaderFor("belief")] !== "function") {
    console.info("[IronHeart] WASM build has no neural loaders; running heuristic/PIMC only.");
    return loaded;
  }
  for (const { kind, path } of NEURAL_MODELS) {
    try {
      const resp = await fetch(chrome.runtime.getURL(path));
      if (!resp.ok) continue; // No bundled model yet — perfectly fine.
      const bytes = await resp.arrayBuffer();
      if (!bytes || bytes.byteLength === 0) continue;
      const res = callNeuralLoader(exports, loaderFor(kind), bytes);
      if (res && res.ok) {
        loaded[kind] = true;
        console.log(`[IronHeart] Loaded neural ${kind} model (${bytes.byteLength} bytes) from ${path}`);
      } else {
        console.warn(
          `[IronHeart] Rejected neural ${kind} model from ${path}: ${res && res.error ? res.error : "unknown error"} (running without it)`,
        );
      }
    } catch (err) {
      console.warn(`[IronHeart] Could not load neural ${kind} model from ${path}: ${err && err.message ? err.message : err}`);
    }
  }
  const anyLoaded = loaded.belief || loaded.play || loaded.pass;
  if (anyLoaded) {
    try {
      const statusFn = exports.ironheart_loaded_models_json || exports.loaded_models_json;
      if (typeof statusFn === "function") {
        statusFn();
        console.log(`[IronHeart] Neural models active: ${JSON.stringify(readWasmResult(exports))}`);
      }
    } catch {
      /* Status reporting is best-effort only. */
    }
  } else {
    console.info("[IronHeart] No neural .ihbn models bundled; running heuristic/PIMC only.");
  }
  return loaded;
}

async function getWasm() {
  if (!wasmInstancePromise) {
    wasmInstancePromise = (async () => {
      const url = chrome.runtime.getURL("wasm/ironheart.wasm");
      const resp = await fetch(url);
      if (!resp.ok) {
        throw new Error(`Failed to fetch ironheart.wasm (${resp.status})`);
      }
      const bytes = await resp.arrayBuffer();
      const { instance } = await WebAssembly.instantiate(bytes, {});
      await loadNeuralModels(instance.exports).catch((err) =>
        console.warn(`[IronHeart] Neural model loading failed: ${err && err.message ? err.message : err}`),
      );
      return instance.exports;
    })().catch((err) => {
      wasmInstancePromise = null;
      throw err;
    });
  }
  return wasmInstancePromise;
}

async function evalViaWasm(payload) {
  const t0 = performance.now();
  const exports = await getWasm();
  const jsonStr = JSON.stringify(payload);
  const encoded = textEncoder.encode(jsonStr);

  const inPtr = exports.ironheart_alloc(encoded.length);
  try {
    const memIn = new Uint8Array(exports.memory.buffer, inPtr, encoded.length);
    memIn.set(encoded);

    const outLen = exports.ironheart_eval(inPtr, encoded.length);
    const outPtr = exports.ironheart_result_ptr();
    const memOut = new Uint8Array(exports.memory.buffer, outPtr, outLen);
    const outStr = textDecoder.decode(memOut);
    const parsed = JSON.parse(outStr);
    parsed.elapsed_ms = Math.round(performance.now() - t0);
    parsed.backend = "wasm";
    return parsed;
  } finally {
    exports.ironheart_free(inPtr, encoded.length);
  }
}

async function evalMoonViaWasm(payload) {
  const t0 = performance.now();
  const exports = await getWasm();
  const jsonStr = JSON.stringify(payload);
  const encoded = textEncoder.encode(jsonStr);
  const inPtr = exports.ironheart_alloc(encoded.length);
  try {
    const memIn = new Uint8Array(exports.memory.buffer, inPtr, encoded.length);
    memIn.set(encoded);
    // Prefer the dedicated moon-choice export; fall back to the generic eval
    // entry point with mode="moon_choice" on older WASM builds.
    const outLen =
      typeof exports.ironheart_eval_moon_choice === "function"
        ? exports.ironheart_eval_moon_choice(inPtr, encoded.length)
        : exports.ironheart_eval(inPtr, encoded.length);
    const outPtr = exports.ironheart_result_ptr();
    const memOut = new Uint8Array(exports.memory.buffer, outPtr, outLen);
    const outStr = textDecoder.decode(memOut);
    const parsed = JSON.parse(outStr);
    parsed.elapsed_ms = Math.round(performance.now() - t0);
    parsed.backend = "wasm";
    return parsed;
  } finally {
    exports.ironheart_free(inPtr, encoded.length);
  }
}

let nativeDeadUntil = 0;

async function evalViaNative(nativeUrl, payload) {
  if (Date.now() < nativeDeadUntil) {
    throw new Error("Native server circuit-breaker open (retrying shortly)");
  }
  const t0 = performance.now();
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 2500);
  try {
    const base = (nativeUrl || "http://127.0.0.1:7878").replace(/\/+$/, "");
    const resp = await fetch(`${base}/eval`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: ctrl.signal,
    });
    if (!resp.ok) {
      throw new Error(`Native server HTTP ${resp.status}`);
    }
    const parsed = await resp.json();
    parsed.elapsed_ms = Math.round(performance.now() - t0);
    parsed.backend = "native";
    nativeDeadUntil = 0;
    return parsed;
  } catch (err) {
    nativeDeadUntil = Date.now() + 15000;
    throw err;
  } finally {
    clearTimeout(timer);
  }
}

async function pingNative(nativeUrl) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 1200);
  try {
    const base = (nativeUrl || "http://127.0.0.1:7878").replace(/\/+$/, "");
    const resp = await fetch(`${base}/health`, { signal: ctrl.signal });
    if (!resp.ok) return { online: false };
    const data = await resp.json();
    if (data && data.ok) nativeDeadUntil = 0;
    return { online: !!data.ok, info: data };
  } catch {
    return { online: false };
  } finally {
    clearTimeout(timer);
  }
}

const MAX_STORED_HANDS = 2000;

async function persistHandLocally(handRecord) {
  if (!chrome.storage || !chrome.storage.local) return 0;
  return new Promise((resolve) => {
    chrome.storage.local.get(["ironheart_hand_log"], (res) => {
      const list = Array.isArray(res && res.ironheart_hand_log) ? res.ironheart_hand_log : [];
      list.push(handRecord);
      if (list.length > MAX_STORED_HANDS) {
        list.splice(0, list.length - MAX_STORED_HANDS);
      }
      chrome.storage.local.set({ ironheart_hand_log: list }, () => resolve(list.length));
    });
  });
}

async function logHandToNative(nativeUrl, handRecord) {
  const localCount = await persistHandLocally(handRecord).catch(() => 0);
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 1500);
  try {
    const base = (nativeUrl || "http://127.0.0.1:7878").replace(/\/+$/, "");
    const resp = await fetch(`${base}/log`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(handRecord),
      signal: ctrl.signal,
    });
    return { ok: true, streamed: resp.ok, localCount };
  } catch {
    return { ok: true, streamed: false, localCount };
  } finally {
    clearTimeout(timer);
  }
}

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (!msg || !msg.type) return false;

  if (msg.type === "IRONHEART_LOADED_MODELS") {
    (async () => {
      try {
        const exports = await getWasm();
        const statusFn = exports.ironheart_loaded_models_json || exports.loaded_models_json;
        if (typeof statusFn !== "function") {
          sendResponse({ ok: true, belief: false, play: false, pass: false });
          return;
        }
        statusFn();
        sendResponse({ ok: true, ...readWasmResult(exports) });
      } catch (err) {
        sendResponse({ ok: false, error: String(err && err.message ? err.message : err) });
      }
    })();
    return true;
  }

  if (msg.type === "IRONHEART_PING_NATIVE") {
    pingNative(msg.nativeUrl).then(sendResponse);
    return true;
  }

  if (msg.type === "IRONHEART_MOON_CHOICE") {
    (async () => {
      try {
        if (msg.engine === "native") {
          try {
            const res = await evalViaNative(msg.nativeUrl, {
              mode: "moon_choice",
              ...msg.payload,
            });
            sendResponse(res);
            return;
          } catch (nativeErr) {
            const fallback = await evalMoonViaWasm(msg.payload);
            fallback.native_fallback_reason = String(nativeErr.message || nativeErr);
            sendResponse(fallback);
            return;
          }
        }
        const res = await evalMoonViaWasm(msg.payload);
        sendResponse(res);
      } catch (err) {
        sendResponse({
          ok: false,
          error: String(err && err.message ? err.message : err),
          backend: msg.engine || "wasm",
        });
      }
    })();
    return true;
  }

  if (msg.type === "IRONHEART_LOG_HAND") {
    logHandToNative(msg.nativeUrl, msg.payload).then(sendResponse);
    return true;
  }

  if (msg.type === "IRONHEART_GET_LOGS") {
    chrome.storage.local.get(["ironheart_hand_log"], (res) => {
      const list = Array.isArray(res && res.ironheart_hand_log) ? res.ironheart_hand_log : [];
      sendResponse({ ok: true, count: list.length, hands: list });
    });
    return true;
  }

  if (msg.type === "IRONHEART_EVAL") {
    (async () => {
      try {
        if (msg.engine === "native") {
          try {
            const res = await evalViaNative(msg.nativeUrl, msg.payload);
            sendResponse(res);
            return;
          } catch (nativeErr) {
            const fallback = await evalViaWasm(msg.payload);
            fallback.native_fallback_reason = String(nativeErr.message || nativeErr);
            sendResponse(fallback);
            return;
          }
        }
        const res = await evalViaWasm(msg.payload);
        sendResponse(res);
      } catch (err) {
        sendResponse({
          ok: false,
          error: String(err && err.message ? err.message : err),
          backend: msg.engine || "wasm",
        });
      }
    })();
    return true;
  }

  return false;
});
