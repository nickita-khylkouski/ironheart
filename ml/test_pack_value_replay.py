"""Checks that replay packing preserves inference inputs and whole-family splits."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from obs import CanonicalObs, GLOBAL_BASE, GLOBAL_OFFSETS, PLAY_BAG_ROWS, sparse_indices_play
from pack_value_replay import pack, split_for


class ReplayPackingTest(unittest.TestCase):
    def test_groups_stay_disjoint_and_sparse_globals_keep_fixed_slots(self):
        # A valid-shaped row with fewer than 52 card contributions exposes the
        # difference between trailing padding and fixed-card-slot padding.
        obs = CanonicalObs()
        obs.cards[0][0] = 1
        obs.cards[0][5] = 1
        obs.cards[1][6] = 3
        obs.globals[50] = 2
        row = dict(family=0, root='root', branch=255, bucket='control', actor=0,
                   obs=obs.flat(), ctx_h=[0]*4, ctx_th=0, ctx_cw=[True]*4,
                   ctx_qc=-1, ctx_qb=False, target_hearts=[4,3,3,3], target_queen=0,
                   target_u=[.25]*4, class_mask=[True]*5, component_mask=[True]*144,
                   component_u=[[.25]*4]*144, moon_u=[[.25]*4]*4,
                   reference_u=[.25]*4, scores=[0]*4, target_score=75)
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            models = base/'models'; models.mkdir()
            for model in ('play','pass','belief'):
                (models/f'{model}.ihbn').write_bytes(model.encode())
            src = base/'rows.jsonl'
            with src.open('w') as out:
                for family in range(40):
                    for branch in (1,2):
                        out.write(json.dumps({**row,'family':family,'branch':branch})+'\n')
            result = pack(src,base/'packed',models,73,{})
            seen = set()
            expected = sorted(sparse_indices_play(obs))
            for name,spec in result['splits'].items():
                self.assertFalse(seen & set(spec['families']))
                seen.update(spec['families'])
                with np.load(base/'packed'/spec['path']) as arrays:
                    self.assertEqual(arrays['sparse'][0,102],GLOBAL_BASE+GLOBAL_OFFSETS[50]+2)
                    d = arrays['dense'][0]
                    active_dense = np.flatnonzero(d).tolist()
                    active_sparse = arrays['sparse'][0][arrays['sparse'][0]!=PLAY_BAG_ROWS].tolist()
                    self.assertEqual(sorted(active_dense+active_sparse),expected)
                    for family in spec['families']:
                        self.assertEqual(split_for(family,73),name)
                        self.assertEqual((arrays['family']==family).sum(),2)


if __name__ == '__main__':
    unittest.main()
