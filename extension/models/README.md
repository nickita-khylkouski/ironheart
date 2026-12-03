# Optional neural models (`.ihbn`)

Drop trained IronHeart neural models here with exactly these names:

- `belief.ihbn` — neural belief model (`IhbnModel`, kind = belief)
- `play.ihbn` — play policy/value model (`PlayPolicyValueNet`)
- `pass.ihbn` — pass ranker model (`PassRankerNet`)

On startup `background.js` fetches each file via
`chrome.runtime.getURL("models/<name>.ihbn")` and hot-loads it into the
WASM engine (`load_belief_model` / `load_play_model` / `load_pass_model`).
Files that are missing (404) are silently skipped, and invalid files are
logged and ignored, so the extension works identically with no models
bundled. Loaded models are logged to the service-worker console and can be
queried with an `IRONHEART_LOADED_MODELS` message.

The native local server (`run_local_server`) reads the same-named files
from `models/` in its working directory, or from the
`IRONHEART_BELIEF_MODEL` / `IRONHEART_PLAY_MODEL` / `IRONHEART_PASS_MODEL`
env vars, and reports them in `GET /health` under `"models"`.
