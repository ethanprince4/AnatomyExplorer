"""Neighbour sampling, batch boundaries, encounter order and precise distances."""
from types import SimpleNamespace
import unittest

import numpy as np

from app.relations import RelationsIndex


class RelationPathTests(unittest.TestCase):
    def test_virtual_concatenation_keeps_rng_order_and_duplicate_members(self):
        index = RelationsIndex(None)
        index.points = np.arange(4500 * 3, dtype=np.float32).reshape(-1, 3)
        index.offsets = np.array([0, 1000, 2500, 3500, 4500], dtype=np.uint64)
        for ids in ([1], [1, 1], [3, 0, 1], [2, 1, 0, 1]):
            with self.subTest(ids=ids):
                expected = np.concatenate([index.points[index.offsets[i]:index.offsets[i + 1]] for i in ids])
                if len(expected) > 3000:
                    expected = expected[np.random.default_rng(1).choice(len(expected), 3000, replace=False)]
                np.testing.assert_array_equal(index._selection_points(ids), expected)

    def test_neighbour_ties_and_same_base_across_batches(self):
        names = ["Selection", "First", "Tie", "First", "Near", "Empty", "Role", "Attachment", "Far"]
        ds = SimpleNamespace(n=len(names), bbox_min=np.zeros((len(names), 3)), bbox_max=np.zeros((len(names), 3)),
                             structures=[dict(base=name, system="skeletal") for name in names])
        ds.structures[6]["role"] = "extra"
        ds.structures[7]["system"] = "attachments"
        ds.bbox_min[8] = ds.bbox_max[8] = [1, 0, 0]
        index = RelationsIndex(ds)
        self.assertIsNone(index.neighbours([0]))
        lengths = [1, 3000, 3001, 1, 2, 0, 1, 1, 1]
        index.offsets = np.cumsum([0] + lengths)
        index.points = np.zeros((sum(lengths), 3), dtype=np.float32)
        index.points[:, 0] = np.repeat([1000, 1000.5, 1000.25, 1000.25, 1000.125, 0, 1000, 1000, 1000], lengths)
        index.points[index.offsets[4] + 1, 0] = np.nextafter(np.float32(1000), np.float32(1001))
        expected = [("Near", [4], 2 ** -14, "skeletal"), ("First", [1, 3], .25, "skeletal"),
                    ("Tie", [2], .25, "skeletal")]
        self.assertEqual(index.neighbours([5]), [])
        self.assertEqual(index.neighbours([0, 5], margin=0), expected)
        self.assertEqual(index.neighbours([0], limit=2), expected[:2])
        self.assertEqual(index.neighbours([0], limit=1, margin=1), [("Far", [8], 0., "skeletal")])


if __name__ == "__main__":
    unittest.main()
