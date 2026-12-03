"""Generate the shared golden parity fixture (spec §6 builder handoff).

Scenario (absolute, POV seat 0 base): partial trick, known outbound card,
public void, signed negative scores, Q♠ capture — rotated through all 4 seats.
Writes `tests/fixtures/v5_belief_golden.json` and the deterministic tiny
`.ihbn` belief weight file `tests/fixtures/v5_belief_golden.ihbn`, including
exact Python integer-reference accumulators / activations / logits.
"""
from __future__ import annotations

import json
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import obs as obs_mod  # noqa: E402
import ihbn as ihbn_mod  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RULES = obs_mod.RulesId.PlayOk75Pairwise

# Base scenario (relative == absolute for POV seat 0).
PLAYED = [0, 16, 7, 36, 25, 24, 23, 22, 1, 2]  # 2C 5D 9C QS | AD KD QD JD | 3C 4C
HAND = [3, 4, 6, 13, 14, 17, 19, 21, 26, 27, 39]
OUT = [38, 51, 50]  # AS AH KH -> recipient rel 1 (pass left)
INB = [0, 23, 39]   # received from rel 3: 2C, QD, 2H
SCORES_REL = [-26, 40, 52, 60]


def make_record(pov_abs: int, rotation: int) -> bytes:
    rec = bytearray(128)
    struct.pack_into("<Q", rec, 0, 424242)
    struct.pack_into("<I", rec, 8, 7)
    rec[12] = 1  # play
    rec[13] = pov_abs
    rec[14] = 0  # left
    rec[15] = 1 | 2 | (rotation << 2)
    struct.pack_into("<4h", rec, 16, *SCORES_REL)
    struct.pack_into("<H", rec, 24, 75)
    rec[26] = 0  # opening leader rel 0
    rec[27] = len(PLAYED)
    # voids replayed: rel1 void clubs (5D off 2C), rel3 void clubs (QS off 2C)
    voids = [0, 1, 0, 1]
    for r in range(4):
        rec[28 + r] = voids[r]
    rec[32] = 0b1000  # rel3 penalty-only on trick 0 (QS)
    struct.pack_into("<Q", rec, 40, sum(1 << c for c in HAND))
    struct.pack_into("<Q", rec, 48, sum(1 << c for c in OUT))
    struct.pack_into("<Q", rec, 56, sum(1 << c for c in INB))
    for i in range(52):
        rec[64 + i] = PLAYED[i] if i < len(PLAYED) else 255
    return bytes(rec)


def make_weights() -> bytes:
    rng = np.random.default_rng(20261203)
    descriptors = []
    # embedding bag [14272, 64] per-column quantized
    W = (rng.standard_normal((obs_mod.PLAY_BAG_ROWS, 64), dtype=np.float32) * np.float32(0.05)).astype(np.float32)
    q, s = ihbn_mod.quantize_weights(W, per="col")
    descriptors.append({"op": ihbn_mod.OP_EMBED_BAG, "q": q, "scales": s,
                        "biases": (rng.standard_normal(64) * 0.02).astype(np.float32)})
    for out_sz, in_sz in ((192, 64), (128, 192), (156, 128)):
        W = (rng.standard_normal((out_sz, in_sz), dtype=np.float32)
             * np.float32(0.08)).astype(np.float32)
        q, s = ihbn_mod.quantize_weights(W, per="row")
        descriptors.append({"op": ihbn_mod.OP_AFFINE, "q": q, "scales": s,
                            "biases": (rng.standard_normal(out_sz) * 0.02).astype(np.float32)})
    return ihbn_mod.write_ihbn(ihbn_mod.MODEL_KIND_BELIEF, int(RULES), descriptors)


def main():
    weights = make_weights()
    model = ihbn_mod.read_ihbn(weights)
    rotations = []
    base_obs = None
    for rot in range(4):
        rec = make_record(pov_abs=rot, rotation=rot)
        o = obs_mod.from_record_128(rec, RULES)
        # round-trip through the encoder must be exact
        rec2 = obs_mod.encode_record_128(o, 424242, 7, rot, rot)
        assert rec2 == rec, f"record round-trip mismatch at rotation {rot}"
        if base_obs is None:
            base_obs = o
        else:
            # Absolute rotation of the same deal: relative canonical is invariant.
            assert o == base_obs, "relative canonical must be rotation invariant"
        rotations.append({
            "pov_seat_abs": rot,
            "rotation": rot,
            "record_hex": rec.hex(),
            "canonical": o.to_dict(),
        })
    o = base_obs
    indices_play = obs_mod.sparse_indices_play(o)
    indices_pass = obs_mod.sparse_indices_pass(o)
    fwd = ihbn_mod.belief_forward(model, indices_play)
    fixture = {
        "description": ("V5 shared golden fixture: partial trick (2 cards into trick 2), "
                        "known outbound triple, public club voids (rel1/rel3), signed "
                        "negative scores, Q♠ capture on trick 0 by rel2, all 4 seat "
                        "rotations (relative canonical invariant under absolute rotation)."),
        "schema": obs_mod.OBS_SCHEMA,
        "rules_id": int(RULES),
        "weights_file": "v5_belief_golden.ihbn",
        "record_hex": rotations[0]["record_hex"],
        "canonical": o.to_dict(),
        "sparse_indices_play": indices_play,
        "sparse_indices_pass": indices_pass,
        "bag_rows": {"play": obs_mod.PLAY_BAG_ROWS, "belief": obs_mod.BELIEF_BAG_ROWS,
                     "pass": obs_mod.PASS_BAG_ROWS, "global_table_rows": obs_mod.GLOBAL_TABLE_ROWS},
        "rotations": rotations,
        "intermediates": fwd,
    }
    out_dir = os.path.join(ROOT, "tests", "fixtures")
    os.makedirs(out_dir, exist_ok=True)
    ihbn_mod.export_golden_fixture(
        fixture, weights,
        os.path.join(out_dir, "v5_belief_golden.json"),
        os.path.join(out_dir, "v5_belief_golden.ihbn"),
    )
    print(f"wrote golden fixture: {len(indices_play)} play indices, "
          f"{len(fwd['logits'])} logits, weights {len(weights)} bytes")


if __name__ == "__main__":
    main()
