import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

import dataset
import obs
import train_nnue as train


class StructuralShards(unittest.TestCase):
    def test_real_shards(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "play.bin"
            for rules, override in [(3, False), (2, False), (2, True)]:
                playok = rules == 3 or override
                hand = sum(1 << c for c in [*range(13, 24), 39])
                mask = hand if playok else hand ^ (1 << 39)
                record = train.make_record(None, 7, 1, 0, 3, [0]*4, 75, 1, hand,
                                           0, 0, [0, 1, 36, 12], [0, 0, 0, 1], 8, 0)
                record += struct.pack("<QH", mask, 1) + bytes(214)
                train.write_ihds(path, 3, [record], rules)
                self.assertEqual(dataset.validate_directory(tmp, override)["records"], 1)
                scalar = train.decode_record(record, 3, 352, rules, override)
                batch = obs.decode_batch(np.frombuffer(record, np.uint8)[None, :], rules, override)
                np.testing.assert_array_equal(batch["cards"][0], scalar.cards)
                self.assertEqual(bool(scalar.cards[39, 5]), playok)
                with self.assertRaisesRegex(ValueError, "output rules"):
                    train.load_columnar([tmp], expected_rules=1)
            train.write_ihds(path, 3, [record], 99)
            with self.assertRaises(dataset.ShardError):
                dataset.load_shard(path)
            with self.assertRaises(ValueError):
                train.load_columnar([tmp])
            train.write_ihds(path, 3, [record], 3)
            data = bytearray(path.read_bytes())
            data[-1] ^= 1
            path.write_bytes(data)
            with self.assertRaisesRegex(dataset.ShardError, "CRC"):
                dataset.load_shard(path)

    def test_training_readers_reject_unknown_schema_with_valid_payload_crc(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "play.bin"
            record = train.make_record(None, 7, 1, 0, 3, [0]*4, 75, 0,
                sum(1 << c for c in range(13)), 0, 0, [], [0]*4, 0, 0)
            record += struct.pack("<QH", 1, 1) + bytes(214)
            train.write_ihds(path, 3, [record], 3)
            raw = bytearray(path.read_bytes())
            fields = list(train.IHDS_HDR.unpack_from(raw))
            fields[4] = obs.OBS_SCHEMA + 1
            train.IHDS_HDR.pack_into(raw, 0, *fields)  # payload and its CRC stay unchanged
            path.write_bytes(raw)
            with self.assertRaises(dataset.ShardError): dataset.load_shard(path)
            with self.assertRaisesRegex(ValueError,"header"): train.read_shards([str(path)])
            with self.assertRaisesRegex(ValueError,"header"): train.load_columnar([str(path)])

    def test_retained_queen_in_opponent_support(self):
        # Rightmost club wins the first trick. Relative seat 1 then leads a heart.
        history = [0, 1, 2, 12, 39]
        hand = sum(1 << c for c in range(13, 25))
        with tempfile.TemporaryDirectory() as tmp:
            for rules, void, flags in [(3, 3, 2), (2, 7, 0)]:
                record = train.make_record(None, 9, 1, 0, 3, [0]*4, 75, 2, hand,
                                           0, 0, history, [0, void, 0, 0], flags, 0)
                record += bytes(8)
                train.write_ihds(Path(tmp) / "value.bin", 2, [record], rules)
                dataset.validate_directory(tmp)
                scalar = train.decode_record(record, 2, 136, rules)
                batch = obs.decode_batch(np.frombuffer(record, np.uint8)[None, :], rules)
                np.testing.assert_array_equal(batch["cards"][0], scalar.cards)
                np.testing.assert_array_equal(batch["globals"][0], scalar.globals)
                self.assertEqual(bool(scalar.cards[36, 6] & 1), rules == 3)
                self.assertFalse(scalar.cards[35, 6] & 1)

    def test_unbroken_heart_lead(self):
        history = [0, 1, 2, 12, 39]
        voids, penalty, *_ = obs._replay_played(history, 1, True)
        self.assertEqual(voids[0], 3)
        self.assertTrue(penalty[0])
        hand = (1 << 36) | (1 << 39)
        self.assertEqual(obs._legal_mask(hand, 1, [], False, True, True), hand)
        self.assertEqual(obs._legal_mask(hand, 1, [], False, True), 1 << 36)


if __name__ == "__main__":
    unittest.main()
