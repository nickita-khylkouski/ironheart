# IronHeart v4 Chrome Extension (`cardgames.io/hearts`)

Run the full **IronHeart v4** Rust Grandmaster Hearts engine (`Gen 7 Champion` + 4D Markov DP utility + Posterior Bitboard MH-PIMC + Exact 5–7 Trick Double-Dummy $\text{Max}^n$ solver) directly inside Chrome on **[cardgames.io/hearts](https://cardgames.io/hearts/)** — **zero external program required**.

The entire Rust engine compiles to a single **483 KB WebAssembly binary** (`wasm/ironheart.wasm`) that runs inside the Manifest V3 service worker in **~1–10 ms per move**.

## Features

- **Zero Setup (Built-in WASM)**: Load the unpacked folder in Chrome and open `https://cardgames.io/hearts/` — no local daemon or Python/Node server needed.
- **Advisor Mode + Auto-Play Mode**:
  - **Advisor Mode** highlights the best pass (`PASS` amber glow) or top-3 legal plays (`★ #1` emerald glow, `#2`/`#3` blue glow) directly on the cards, with match-equity EV rankings in a draggable HUD.
  - **Auto-Play Mode** automatically clicks cards, submits 3-card passes, and (optionally) deals the next hand with a configurable human-like delay (`80–1500 ms`).
- **Strictly Fair Observation (Zero Cheating)**: `page_bridge.js` reads **only** human-visible public information (your own face-up cards, pass direction, match scores, and cards already played face-up onto the table). It never inspects opponents' hidden hands.
- **All 4 Strength Tiers**: `Gen 7` (instant), `gm-fast` (20w / 5t DD), `gm` (48w / 6t DD), and `gm-deep` (112w / 7t Exact DD).
- **Optional Local Native Server (`ironheart serve`)**: If you want multi-core Rayon acceleration for `gm-deep`, run `./target/release/ironheart serve` and switch **Engine → Local Native (:7878)** in the HUD (falls back to WASM automatically if offline).

## Install in Chrome (30 seconds)

1. Open Chrome and navigate to `chrome://extensions/`.
2. Enable **Developer mode** (toggle in the top-right corner).
3. Click **Load unpacked** and select this [`extension/`](./) directory.
4. Go to **[https://cardgames.io/hearts/](https://cardgames.io/hearts/)** — the **IronHeart v4** HUD appears in the top-right corner!

## Rebuilding `ironheart.wasm` After Rust Changes

```bash
rustup target add wasm32-unknown-unknown
./scripts/build_wasm.sh
```
