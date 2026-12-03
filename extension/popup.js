// IronHeart popup — Live Hand Log export UI.
// Queries the background service worker (IRONHEART_GET_LOGS), which serves
// chrome.storage.local["ironheart_hand_log"] — the same buffer the content
// script fills via IRONHEART_LOG_HAND (see background.js / content.js).
(() => {
  "use strict";

  const els = {};
  let cachedHands = [];

  function $(id) {
    return document.getElementById(id);
  }

  function setStatus(msg, isError) {
    if (!els.status) return;
    els.status.textContent = msg;
    els.status.style.color = isError ? "#f87171" : "#9ca3af";
  }

  function renderCount(count) {
    if (els.count) {
      els.count.textContent =
        count === 1 ? "1 hand logged" : `${count} hands logged`;
    }
    if (els.download) els.download.disabled = count === 0;
    if (els.clear) els.clear.disabled = count === 0;
  }

  function applyLoadedHands(hands, count, note) {
    const safeHands = Array.isArray(hands) ? hands : [];
    const safeCount = typeof count === "number" ? count : safeHands.length;
    cachedHands = safeHands;
    renderCount(safeCount);
    setStatus(
      safeCount === 0
        ? "No hands logged yet — play a hand on PlayOK / CardGames.io."
        : note || "Stored locally in Chrome. Download to feed ml/analyze_live.py.",
      false
    );
  }

  function readDirectFromStorage(swErrMsg) {
    if (!chrome.storage || !chrome.storage.local) {
      setStatus(`Could not read logs: ${swErrMsg}`, true);
      renderCount(0);
      return;
    }
    chrome.storage.local.get(["ironheart_hand_log"], (items) => {
      if (chrome.runtime && chrome.runtime.lastError) {
        setStatus(
          `Could not read logs: ${chrome.runtime.lastError.message}`,
          true
        );
        renderCount(0);
        return;
      }
      const hands =
        items && Array.isArray(items.ironheart_hand_log)
          ? items.ironheart_hand_log
          : [];
      applyLoadedHands(
        hands,
        hands.length,
        "Loaded directly from Chrome storage (service worker fallback)."
      );
    });
  }

  function refreshLogs() {
    setStatus("Loading…", false);
    if (!chrome.runtime || !chrome.runtime.sendMessage) {
      readDirectFromStorage("Extension runtime unavailable.");
      return;
    }
    chrome.runtime.sendMessage({ type: "IRONHEART_GET_LOGS" }, (res) => {
      if (chrome.runtime.lastError || !res) {
        const msg = chrome.runtime.lastError
          ? chrome.runtime.lastError.message
          : "Empty response from service worker";
        readDirectFromStorage(msg);
        return;
      }
      applyLoadedHands(res.hands, res.count);
    });
  }

  function downloadJsonl() {
    if (!cachedHands.length) {
      setStatus("Nothing to download — the local buffer is empty.", true);
      return;
    }
    const lines = cachedHands.map((h) => JSON.stringify(h)).join("\n") + "\n";
    const blob = new Blob([lines], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "ironheart_live_hands.jsonl";
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    setStatus(
      `Downloaded ${cachedHands.length} hand(s) as ironheart_live_hands.jsonl`,
      false
    );
  }

  function clearBuffer() {
    if (!cachedHands.length) return;
    if (!window.confirm("Clear all locally stored hand logs?")) return;
    if (!chrome.storage || !chrome.storage.local) {
      setStatus("chrome.storage is unavailable.", true);
      return;
    }
    // background.js has no clear handler; the popup owns this storage key.
    chrome.storage.local.remove(["ironheart_hand_log"], () => {
      if (chrome.runtime && chrome.runtime.lastError) {
        setStatus(
          `Clear failed: ${chrome.runtime.lastError.message}`,
          true
        );
        return;
      }
      cachedHands = [];
      renderCount(0);
      setStatus("Local buffer cleared.", false);
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    els.count = $("ih-log-count");
    els.status = $("ih-log-status");
    els.download = $("ih-log-download");
    els.clear = $("ih-log-clear");
    els.refresh = $("ih-log-refresh");
    if (els.download) els.download.addEventListener("click", downloadJsonl);
    if (els.clear) els.clear.addEventListener("click", clearBuffer);
    if (els.refresh) els.refresh.addEventListener("click", refreshLogs);
    refreshLogs();
  });
})();
