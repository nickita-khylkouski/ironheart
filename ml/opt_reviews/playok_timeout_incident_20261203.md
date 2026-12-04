# PlayOK timeout, December 3

**The kick remains unexplained.** The parent's laptop snapshot ends with a successful native recommendation of 8C at 16:25:18.990 Pacific. Table 214, hand 8 ended at 16:25:21.617 with scores 45, 41, 28, 94. My read-only check of that final hand found empty event and error lists. There is no trace of the reported missed turn. The native log records an evaluation and the historical HUD execution field records a requested action. Neither establishes what the server accepted. The next match, an unfinished hand and the ready transition remain possible gaps.

## Reproduced in the local extension

On 1b68c7c, feeding tag 14 subtype 1978 immediately followed by a legal local-seat prompt left the published phase at `waiting`. The deterministic regression failed before the patch. The sweep set a 650 ms gate, with publication scheduled 40 ms after expiry. The gate could delay evaluation even though the site had supplied fresh rules. The elapsed delay in the affected Chrome tab is unknown.

The bridge now retires the old rules on sweep or active-seat change and publishes a valid new prompt immediately. An unchanged rack and repeated prompt formerly cleared the short busy interval and permitted another opcode 92. The bridge now remembers successful local sends per table epoch, seat, hand, explicit turn occurrence, action and (for play) rack size. A matching public card is recorded separately. The memory applies to the current bridge/table lifetime. A page restart or reconnect during an unacknowledged send still requires live protocol verification.

## Transport and timing

The bridge consumes opcode 90, tag 13 racks, tag 11 public cards and tag 14 action rules. Snapshot publication checks the socket, game flags, active seat and local rules. The HUD keys evaluation by hand, legality, history, seat and settings. Superseded evaluations lose their sequence, including callbacks arriving after a phase change. The page checks the action key again before encoding an opcode 92. Pass requires a full rack and an unrestricted three-card prompt. Moon requires an explicit choice prompt. Ready uses opcode 85 and the table ready flags.

Native fetch has a six-second abort. Background then tries bundled WASM. The HUD watchdog remains twelve seconds per evaluation. In PlayOK autoplay, exhausting that evaluation now selects the legal fallback without two further evaluation attempts. Equivalent ready, confirm and moon snapshots preserve the existing scheduled action. Timers can still run late in a suspended tab. A verified per-seat deadline was unavailable, so no wall-clock guarantee or seven-minute clock estimate follows from this patch.

The last 64 bridge events are available in the PlayOK tab's session storage under `ironheart.playok.turn-trace.v1`. Events include raw protocol fields and seat attributes, prompt rules, socket sends, matching public card observations and disconnects. Raw clock units and seat attribution need comparison with the site's displayed clock. A successful local send establishes WebSocket acceptance by the browser. A matching seat/card in tag 11 is stronger evidence of execution. There is no invented acknowledgement for pass, ready or moon.

## Verification and handoff

Changed extension/playok_bridge.js, extension/content.js and scripts/test_playok_bridge.mjs. Ran `node scripts/test_playok_bridge.mjs` and `git diff --check`. All twenty original scenarios and four new scenarios passed. Independent Astra review reproduced two gaps in the first patch despite its 22 passing scenarios: a same-seat delayed rack could erase a prompt, and a second confirm/moon turn could inherit the first turn's send suppression. Parent corrections preserve a prompt received after the matching public echo and scope send suppression plus command identity to explicit turn boundaries. The added regressions failed before these corrections and now pass; the repeated-turn test also rejects old command identities. The new cases exercise a sweep immediately followed by a prompt, an identical prompt without acknowledgement, active-seat changes without fresh rules, a public card echo, a split next-prompt/rack update and a disconnected active match with autojoin enabled.

The laptop extension has not been deployed or reloaded. After idle deployment, verify a complete match-to-ready transition in the existing Chrome profile and correlate the next prompt, HUD request, socket send, public card and clock. The latest stored hand cannot distinguish a missed turn from failure to start another match.
