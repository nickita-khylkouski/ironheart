// IronHeart v4 MV3 Service Worker — hosts embedded Rust WASM engine + optional native bridge.

let wasmBuild = null;
let wasmInstancePromise = null;
let wasmLoadedModels = { belief: false, play: false, pass: false };
let nativeLoadedModels = null;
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
    wasmLoadedModels = { ...loaded };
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
  wasmLoadedModels = { ...loaded };
  const anyLoaded = loaded.belief || loaded.play || loaded.pass;
  if (anyLoaded) {
    try {
      const statusFn = exports.ironheart_loaded_models_json || exports.loaded_models_json;
      if (typeof statusFn === "function") {
        statusFn();
        const reported = readWasmResult(exports);
        wasmLoadedModels = {
          belief: Boolean(reported.belief),
          play: Boolean(reported.play),
          pass: Boolean(reported.pass),
        };
        console.log(`[IronHeart] Neural models active: ${JSON.stringify(wasmLoadedModels)}`);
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
      const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
      wasmBuild = "wasm-sha256-" + Array.from(digest, b => b.toString(16).padStart(2, "0")).join("");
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
    parsed.engine_build = wasmBuild;
    if (!parsed.loaded_models) {
      parsed.loaded_models = { ...wasmLoadedModels };
    }
    return parsed;
  } finally {
    exports.ironheart_free(inPtr, encoded.length);
  }
}

async function evalMoonViaWasm(payload) {
  const t0 = performance.now();
  const exports = await getWasm();
  const jsonStr = JSON.stringify({ ...payload, mode: "moon_choice", hand: [] });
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
    parsed.engine_build = wasmBuild;
    return parsed;
  } finally {
    exports.ironheart_free(inPtr, encoded.length);
  }
}

let nativeDeadUntil = 0;

function prefersNativeEngine(engine) {
  return engine === "native" || engine === "auto" || !engine;
}

function computeNativeTimeoutMs(payload) {
  const raw = payload && payload.time_remaining_ms;
  if (typeof raw !== "number" || !Number.isFinite(raw) || raw < 0) {
    return 6000;
  }
  if (raw >= 45000) return 6000;
  if (raw >= 25000) return 4000;
  if (raw >= 12000) return 2500;
  return Math.max(1200, Math.min(2000, Math.floor(raw * 0.22)));
}

async function evalViaNative(nativeUrl, payload) {
  if (Date.now() < nativeDeadUntil) {
    throw new Error("Native server circuit-breaker open (retrying shortly)");
  }
  const t0 = performance.now();
  const ctrl = new AbortController();
  const timeoutMs = computeNativeTimeoutMs(payload);
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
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
    if (parsed.loaded_models && typeof parsed.loaded_models === "object") {
      nativeLoadedModels = {
        belief: Boolean(parsed.loaded_models.belief),
        play: Boolean(parsed.loaded_models.play),
        pass: Boolean(parsed.loaded_models.pass),
      };
    } else if (nativeLoadedModels) {
      parsed.loaded_models = { ...nativeLoadedModels };
    }
    nativeDeadUntil = 0;
    return parsed;
  } catch (err) {
    nativeDeadUntil = Date.now() + 10000;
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
    if (data && data.ok) {
      nativeDeadUntil = 0;
      if (data.models && typeof data.models === "object") {
        nativeLoadedModels = {
          belief: Boolean(data.models.belief),
          play: Boolean(data.models.play),
          pass: Boolean(data.models.pass),
        };
      }
    }
    return { online: !!data.ok, info: data };
  } catch {
    return { online: false };
  } finally {
    clearTimeout(timer);
  }
}

const MAX_STORED_HANDS = 20000;

async function persistHandLocally(handRecord) {
  if (!chrome.storage || !chrome.storage.local) {
    return { ok: false, count: 0, error: "chrome.storage.local unavailable" };
  }
  return new Promise((resolve) => {
    chrome.storage.local.get(["ironheart_hand_log"], (res) => {
      if (chrome.runtime && chrome.runtime.lastError) {
        resolve({
          ok: false,
          count: 0,
          error: chrome.runtime.lastError.message || "storage.get failed",
        });
        return;
      }
      const list = Array.isArray(res && res.ironheart_hand_log) ? res.ironheart_hand_log : [];
      list.push(handRecord);
      if (list.length > MAX_STORED_HANDS) {
        list.splice(0, list.length - MAX_STORED_HANDS);
      }
      chrome.storage.local.set({ ironheart_hand_log: list }, () => {
        if (chrome.runtime && chrome.runtime.lastError) {
          resolve({
            ok: false,
            count: list.length - 1,
            error: chrome.runtime.lastError.message || "storage.set failed",
          });
          return;
        }
        resolve({ ok: true, count: list.length });
      });
    });
  });
}

async function logHandToNative(nativeUrl, handRecord) {
  const localRes = await persistHandLocally(handRecord).catch((err) => ({
    ok: false,
    count: 0,
    error: String(err && err.message ? err.message : err),
  }));
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 2000);
  try {
    const base = (nativeUrl || "http://127.0.0.1:7878").replace(/\/+$/, "");
    const resp = await fetch(`${base}/log`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(handRecord),
      signal: ctrl.signal,
    });
    let nativeLoggedHands = null;
    if (resp.ok) {
      try {
        const body = await resp.json();
        if (body && typeof body.logged_hands === "number") {
          nativeLoggedHands = body.logged_hands;
        }
      } catch {
        /* ignore non-JSON body */
      }
    }
    return {
      ok: localRes.ok || resp.ok,
      streamed: resp.ok,
      streamStatus: resp.status,
      localCount: localRes.count,
      localError: localRes.error || null,
      nativeLoggedHands,
    };
  } catch (err) {
    return {
      ok: localRes.ok,
      streamed: false,
      streamError: String(err && err.message ? err.message : err),
      localCount: localRes.count,
      localError: localRes.error || null,
    };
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
        let wasmStatus = { ...wasmLoadedModels };
        if (typeof statusFn === "function") {
          statusFn();
          const r = readWasmResult(exports);
          wasmStatus = {
            belief: Boolean(r.belief),
            play: Boolean(r.play),
            pass: Boolean(r.pass),
          };
          wasmLoadedModels = { ...wasmStatus };
        }
        sendResponse({
          ok: true,
          ...wasmStatus,
          wasm: wasmStatus,
          native: nativeLoadedModels,
        });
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
        if (prefersNativeEngine(msg.engine)) {
          try {
            const res = await evalViaNative(msg.nativeUrl, {
              mode: "moon_choice",
              ...msg.payload,
            });
            if (!res || !res.ok) {
              throw new Error((res && res.error) || "Native moon_choice returned ok:false");
            }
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
      if (chrome.runtime && chrome.runtime.lastError) {
        sendResponse({
          ok: false,
          count: 0,
          hands: [],
          error: chrome.runtime.lastError.message,
        });
        return;
      }
      const list = Array.isArray(res && res.ironheart_hand_log) ? res.ironheart_hand_log : [];
      sendResponse(msg.countOnly ? { ok: true, count: list.length } : { ok: true, count: list.length, hands: list });
    });
    return true;
  }

  if (msg.type === "IRONHEART_EVAL") {
    (async () => {
      try {
        if (prefersNativeEngine(msg.engine)) {
          try {
            const res = await evalViaNative(msg.nativeUrl, msg.payload);
            if (!res?.ok) throw new Error(res?.error || "Native eval returned ok:false");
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
