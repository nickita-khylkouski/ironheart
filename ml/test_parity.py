"""Python parity / unit tests + MPS trainer smoke test.

Run with the project venv:
  /Users/nickita/projects/t3-personal/outputs/ironheart/ml/.venv/bin/python ml/test_parity.py
"""
import json
import math
import os
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import obs as obs_mod  # noqa: E402
import ihbn as ihbn_mod  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIX = os.path.join(ROOT, "tests", "fixtures")


class TestObsParity(unittest.TestCase):
    def test_constants_and_rules(self):
        self.assertEqual(obs_mod.OBS_SCHEMA, 0x0005_0001)
        self.assertEqual(obs_mod.PLAY_BAG_ROWS, 14272)
        self.assertEqual(obs_mod.PASS_BAG_ROWS, 2936)
        self.assertEqual(obs_mod.GLOBAL_TABLE_ROWS, 2884)
        self.assertEqual(obs_mod.RulesId.CardGamesIo100.target_score, 100)
        self.assertEqual(obs_mod.RulesId.PlayOk75Pairwise.target_score, 75)
        self.assertTrue(obs_mod.RulesId.PlayOk75Pairwise.allow_moon_minus_26)
        self.assertIsNone(obs_mod.RulesId.from_u32(9))

    def test_golden_fixture_fields_and_indices(self):
        fx = json.load(open(os.path.join(FIX, "v5_belief_golden.json")))
        rec = bytes.fromhex(fx["record_hex"])
        o = obs_mod.from_record_128(rec, obs_mod.RulesId.PlayOk75Pairwise)
        self.assertEqual(o.to_dict(), fx["canonical"])
        self.assertEqual(obs_mod.sparse_indices_play(o), fx["sparse_indices_play"])
        self.assertEqual(obs_mod.sparse_indices_pass(o), fx["sparse_indices_pass"])
        # record round-trip
        rec2 = obs_mod.encode_record_128(o, 424242, 7, 0, 0)
        self.assertEqual(rec2, rec)
        # rotations invariant
        for rot in fx["rotations"]:
            ro = obs_mod.from_record_128(bytes.fromhex(rot["record_hex"]),
                                         obs_mod.RulesId.PlayOk75Pairwise)
            self.assertEqual(ro, o)

    def test_pass_hand(self):
        o = obs_mod.from_pass_hand(2, [0, 13, 26, 39, 1, 14, 27, 40, 2, 15, 28, 41, 3],
                                   1, [-5, 10, 20, 30], 75,
                                   obs_mod.RulesId.PlayOk75Pairwise)
        self.assertEqual(o.globals[42], 0)
        self.assertEqual(o.globals[44], 4)
        self.assertEqual(len(obs_mod.sparse_indices_play(o)), 13 + 54)


class TestIhbnParity(unittest.TestCase):
    def test_crc_vector(self):
        import binascii
        self.assertEqual(binascii.crc32(b"123456789") & 0xFFFFFFFF, 0xCBF43926)

    def test_round_ties_even(self):
        import numpy as np
        self.assertEqual(float(ihbn_mod.round_ties_even(2.5)), 2.0)
        self.assertEqual(float(ihbn_mod.round_ties_even(3.5)), 4.0)
        self.assertEqual(float(ihbn_mod.round_ties_even(-2.5)), -2.0)

    def test_golden_logits(self):
        fx = json.load(open(os.path.join(FIX, "v5_belief_golden.json")))
        data = open(os.path.join(FIX, fx["weights_file"]), "rb").read()
        model = ihbn_mod.read_ihbn(data)
        fwd = ihbn_mod.belief_forward(model, fx["sparse_indices_play"])
        self.assertEqual(fwd["bag_accum"], fx["intermediates"]["bag_accum"])
        max_diff = max(abs(a - b) for a, b in zip(fwd["logits"], fx["intermediates"]["logits"]))
        self.assertLessEqual(max_diff, 1e-6)

    def test_corruption_rejected(self):
        data = bytearray(open(os.path.join(FIX, "v5_belief_golden.ihbn"), "rb").read())
        with self.assertRaises(ValueError):
            ihbn_mod.read_ihbn(bytes(data[:-16]))
        bad = bytearray(data)
        bad[-8] ^= 0xFF
        with self.assertRaises(ValueError):
            ihbn_mod.read_ihbn(bytes(bad))
        bad2 = bytearray(data)
        bad2[8] = 0xFF  # schema
        with self.assertRaises(ValueError):
            ihbn_mod.read_ihbn(bytes(bad2))


class TestTrainer(unittest.TestCase):
    def test_constrained_nll_matches_enumeration(self):
        import torch
        from train_belief import constrained_nll, HoistedMasks, exact_marginals
        torch.manual_seed(0)
        caps = (2, 1, 1)
        logits = torch.randn(3, 4, 3)
        allowed = torch.ones(3, 4, 3, dtype=torch.bool)
        allowed[:, :, 2] = False  # force owners into 0/1 (caps sum to 4, c2=1 unused -> infeasible-ish)
        # use all-allowed instead for a finite enumeration check
        allowed = torch.ones(3, 4, 3, dtype=torch.bool)
        owner = torch.tensor([[0, 0, 1, 2], [0, 1, 2, 1], [2, 2, 0, 1]])
        hoisted = HoistedMasks(caps, torch.device("cpu"))
        loss = constrained_nll(logits, allowed, owner, hoisted)
        # brute force per batch element
        import itertools
        total = 0.0
        for b in range(3):
            worlds = []
            for assign in itertools.product(range(3), repeat=4):
                if [assign.count(j) for j in range(3)] != list(caps):
                    continue
                s = sum(float(logits[b, t, assign[t]]) for t in range(4))
                worlds.append((s, assign))
            m = max(s for s, _ in worlds)
            logz = m + math.log(sum(math.exp(s - m) for s, _ in worlds))
            truth = sum(float(logits[b, t, int(owner[b, t])]) for t in range(4))
            total += logz - truth
        self.assertAlmostEqual(float(loss), total / 3, places=5)
        marg = exact_marginals(logits, allowed, caps)
        self.assertEqual(marg.shape, (3, 4, 3))
        row_sums = marg.sum(dim=-1)
        self.assertTrue(bool((row_sums - 1).abs().max() < 1e-4))

    def test_synthetic_shard_and_one_batch_smoke(self):
        import torch
        from train_belief import synthetic_shard, load_examples, BeliefNet, batch_tensors, \
            HoistedMasks, constrained_nll
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "synth.bin")
            synthetic_shard(p, n_records=16)
            examples = load_examples([p], obs_mod.RulesId.PlayOk75Pairwise)
            self.assertGreater(len(examples), 0)
            for e in examples:
                self.assertEqual(len(e["free"]), sum(e["caps"]))
            device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
            model = BeliefNet().to(device)
            exs = [e for e in examples if len(e["free"]) > 0][:2]
            # group one bucket
            caps = exs[0]["caps"]
            exs = [e for e in exs if e["caps"] == caps]
            indices, allowed, owner = batch_tensors(exs, device)
            logits = model(indices, device).reshape(len(exs), 52, 3)
            fl = torch.stack([logits[b, e["free"]] for b, e in enumerate(exs)])
            loss = constrained_nll(fl, allowed, owner, HoistedMasks(caps, device))
            loss.backward()
            self.assertTrue(math.isfinite(float(loss)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
