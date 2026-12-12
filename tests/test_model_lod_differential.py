"""Exact LOD parity against an independent, full-source clustering oracle."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from app.load_control import LoadCancelled, LoadToken
from app.viewer import lod


def irregular(seed=123):
    rng = np.random.default_rng(seed)
    n = 39
    x, y = np.meshgrid(np.arange(n), np.arange(n))
    z = np.sin(x / 4) + np.cos(y / 5)
    pos = np.stack([x, y, z], -1).reshape(-1, 3) + rng.normal(0, .16, (n * n, 3))
    a = (x + y * n)[:-1, :-1].ravel()
    t = np.vstack([np.column_stack([a, a + n, a + 1]), np.column_stack([a + 1, a + n, a + n + 1])])
    t = np.vstack([t, t[:170, [1, 2, 0]], t[:110, ::-1], t[:30, [0, 0, 1]]])
    rng.shuffle(t)
    return pos.astype(np.float32), t.astype(np.uint32)


def skipped_level():
    # The extra vertex at x=1 is unreferenced, but becomes the representative
    # of x=0. Pairs separated by two cells merge only on the third grid.
    pos = [[1, 0, 0], [0, 0, 0], [.5, 0, 0]]
    faces = [[1, 2, 0]] * 2100  # set the median edge to .5, then collapse
    for row in range(64):
        for x in (0, 2):
            i = len(pos)
            pos.extend([[x, row * 16, 0], [x + 8, row * 16, 0], [x, row * 16, 8]])
            faces.extend([[i, i + 1, i + 2], [i + 1, i + 2, i], [i + 2, i + 1, i]])
    return np.array(pos, np.float32), np.array(faces, np.uint32)


def reference(pos, t, base):
    """Revisit all vertices and all original faces at every level, as in the release."""
    cell = 2 * float(np.median(np.linalg.norm(pos[t[:, 0]] - pos[t[:, 1]], axis=1)))
    grid = np.floor((pos - pos.min(0)) / cell).astype(np.int64)
    cells, levels = [], []
    count = len(t)
    for k in range(lod.LEVELS):
        first = {}
        reps = [first.setdefault(tuple(q), i + base) for i, q in enumerate(grid >> k)]
        seen, indices = set(), []
        for face in t:
            a, b, c = (reps[i] for i in face)
            key = min((a, b, c), (b, c, a), (c, a, b))
            if len({a, b, c}) == 3 and key not in seen:
                seen.add(key)
                indices.extend((a, b, c))
        if lod.MIN_KEEP <= len(seen) < lod.MIN_GAIN * count:
            count = len(seen)
            levels.append(np.asarray(indices, np.uint32))
            cells.append(cell * (1 << k))
        elif levels:
            levels.append(levels[-1])
            cells.append(cells[-1])
        else:
            return None
    return np.asarray(cells), levels


def multipart():
    vertices, indices, parts = [], [], []
    start = base = 0
    for pid in [13, 2, 31, 8, 5]:
        p, t = irregular(pid)
        parts.append(SimpleNamespace(id=pid, first=start, count=t.size, vertex_base=base,
                                     vertex_count=len(p), look=SimpleNamespace(texture=1 if pid == 2 else None)))
        vertices.append(p)
        indices.append(t.ravel() + base)
        start += t.size
        base += len(p)
    return SimpleNamespace(parts=parts, vertices=np.vstack(vertices), indices=np.concatenate(indices),
                           bounds_min=np.zeros(3), bounds_max=np.full(3, 5000.),
                           anim_vertices=None, part_matrix=lambda p: np.eye(4))


class ExactLodTests(unittest.TestCase):
    def exact(self, result, expected):
        cells, levels = expected
        np.testing.assert_array_equal(result.cells, cells, strict=True)
        self.assertEqual(len(result.indices), len(levels))
        for i, (got, want) in enumerate(zip(result.indices, levels)):
            np.testing.assert_array_equal(got, want, strict=True)
            if i and cells[i] == cells[i - 1]:
                self.assertIs(got, result.indices[i - 1])

    def test_irregular_winding_repeated_levels_and_unused_representatives(self):
        with patch.object(lod, "_BLOCK", 83):
            for pos, faces in [irregular(), irregular(61), skipped_level()]:
                for dtype in [np.int64, np.uint32]:
                    points = np.pad(pos, ((17, 0), (0, 0)))
                    result = lod.part_levels(points, faces.astype(dtype) + 17, 17, len(pos))
                    self.exact(result, reference(pos, faces, 17))
            self.assertEqual(result.cells.tolist(), [1, 1, 4, 4])
            self.assertEqual(result.indices[2][0], 17)
            self.assertEqual(result.indices[0].size // 3, 256)  # both windings, no cyclic copies

    def test_no_simplification_for_bad_range_degenerate_or_overwide_grid(self):
        p, t = skipped_level()
        self.assertIsNone(lod.part_levels(p, t, 1, len(p) - 1))
        self.assertIsNone(lod.part_levels(p, t, 0, len(p), max_cell=.99))
        self.assertIsNone(lod.part_levels(p, np.zeros_like(t), 0, len(p)))
        p[-1, 0] = 1 << 21
        self.assertIsNone(lod.part_levels(p, t, 0, len(p)))

    def test_serial_and_parallel_keep_source_order_and_exact_indices(self):
        model = multipart()
        for workers in [1, 3]:
            with patch.object(lod, "WORKERS", workers):
                levels = lod.build(model)
            self.assertEqual(list(levels), [13, 31, 8, 5])
            for part in model.parts:
                if part.id in levels:
                    self.exact(levels[part.id], reference(*irregular(part.id), part.vertex_base))
        model.anim_vertices = np.empty(0)
        self.assertEqual(lod.build(model), {})

    def test_cancel_inside_part_and_during_pool_collection(self):
        p, t = irregular()
        calls = []

        def stop():
            calls.append(True)
            if len(calls) == 3:
                raise LoadCancelled()

        with patch.object(lod, "_BLOCK", 7), self.assertRaises(LoadCancelled):
            lod.part_levels(p, t, 0, len(p), check=stop)
        model = multipart()
        token = LoadToken()
        wait = lod.wait

        def cancel_at_return(*args, **kwargs):
            done, pending = wait(*args, **kwargs)
            if not pending:
                token.cancel()
            return done, pending

        with patch.object(lod, "WORKERS", 4), patch.object(lod, "wait", cancel_at_return):
            with self.assertRaises(LoadCancelled):
                lod.build(model, token.check)


if __name__ == "__main__":
    unittest.main()
