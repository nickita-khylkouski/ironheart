# IronHeart v4.1 Chrome Extension (`CardGames.io` + `PlayOK`)

Run the full **IronHeart v4** Rust Grandmaster Hearts engine (`Gen 7 Champion` + 4D Markov DP utility + Posterior Bitboard MH-PIMC + Exact 5–7 Trick Double-Dummy $\text{Max}^n$ solver) directly inside Chrome on:
- **[CardGames.io Hearts](https://cardgames.io/hearts/)**
- **[PlayOK Hearts](https://www.playok.com/en/hearts/)**

**Zero external program required** — the entire Rust engine compiles to a single **483 KB WebAssembly binary** (`wasm/ironheart.wasm`) that runs inside the Manifest V3 service worker in **~1–10 ms per move**.

## Features

- **Zero Setup (Built-in WASM)**: Load the unpacked folder in Chrome and open either CardGames.io Hearts or PlayOK Hearts — no local daemon required.
- **Full 1-Click Auto-Play + Advisor Mode**:
  - **CardGames.io Hearts**: Highlights best passes and top-3 plays directly on cards; **Auto-Play** handles dealing, 3-card passing, every trick (1–13), and clicking *Play another hand / Play another game* nonstop with retry protection.
  - **PlayOK Hearts**: Observes PlayOK's server-sent WebSocket frames (`playok_bridge.js` at `document_start`) to support full **Advisor** and **Auto-Play** across 75 / 100 / 150-point tables — including 3-card passes, post-pass OK confirmation, card plays, optimal Shoot-the-Moon (`-26` vs `+26`) selection, and *Start* button automation. (Tables with `J♦ -10` enabled display a `⚠J♦` indicator in the HUD footer.)
- **Strictly Fair Observation (Zero Cheating)**: Both bridges observe **only** human-visible / server-sent public information (your own hand, pass direction, match scores, and cards played face-up onto the table). Neither ever reads hidden opponent cards.
- **All 4 Strength Tiers**: `Gen 7` (instant), `gm-fast` (20w / 5t DD), `gm` (48w / 6t DD), and `gm-deep` (112w / 7t Exact DD).
- **Optional Local Native Server (`ironheart serve`)**: Run `./target/release/ironheart serve` for multi-core Rayon acceleration on `gm-deep`, then switch **Engine → Local Native (:7878)** in the HUD (falls back to WASM automatically if offline).

## Install / Update in Chrome (30 seconds)

1. Open Chrome and navigate to `chrome://extensions/`.
2. Enable **Developer mode** (toggle in the top-right corner).
3. Click **Load unpacked** and select this [`extension/`](./) directory (or click the **Reload ↻** icon on the existing IronHeart v4 card if already installed).
4. Open **[https://cardgames.io/hearts/](https://cardgames.io/hearts/)** or **[https://www.playok.com/en/hearts/](https://www.playok.com/en/hearts/)** (refresh the tab after reloading the extension so `playok_bridge.js` attaches before the WebSocket connects).

## Rebuilding `ironheart.wasm` After Rust Changes

```bash
rustup target add wasm32-unknown-unknown
./scripts/build_wasm.sh
```
