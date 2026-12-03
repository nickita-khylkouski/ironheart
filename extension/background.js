// IronHeart v4 MV3 Service Worker — hosts embedded Rust WASM engine + optional native bridge.

let wasmInstancePromise = null;
const textEncoder = new TextEncoder();
const textDecoder = new TextDecoder("utf-8");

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
