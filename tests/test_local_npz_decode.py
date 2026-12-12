"""Small, isolated CPU fixtures for local NPZ decoding and transfer to the viewer."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import current_thread
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

import numpy as np

from app.load_control import LoadCancelled, LoadToken
from app.variants import local_runtime as runtime


def original_normals(p, faces, raw):
    """Reference arithmetic and accumulation order from the original decoder."""
    tri = p[faces].astype(np.float64)
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    corners = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2]])
    n = np.zeros_like(p, dtype=np.float64)
    for axis in range(3):
        n[:, axis] = np.bincount(corners, weights=np.tile(cross[:, axis], 3), minlength=len(p))
    length = np.linalg.norm(n, axis=1)
    good = length > 0
    n[good] /= length[good, None]
    n[~good] = [0, 0, 1]
    generated = n.astype(np.float32)
    if raw is None:
        return generated
    normals = raw.astype(np.float32)
    if raw.dtype.kind in "iu":
        normals /= 127.0
    length = np.linalg.norm(normals, axis=1)
    good = length > 1e-20
    normals[good] /= length[good, None]
    normals[~good] = generated[~good]
    return normals


class DecodeTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "model.npz"
        self.enterContext(patch.dict(os.environ, {"ANATOMY_PREPARED_CACHE": "off"}))
        self.p = np.array([[0, 0, -0.], [1, 0, 0], [0, 1, 0]], np.float32)
        self.n = np.tile(np.array([0, 0, 1], np.float32), (3, 1))
        self.delta = np.array([0, 1, 1], np.int32)

    def write(self, parts, compressed=True, **overrides):
        metadata = {"parts": parts, "custom": ["x", 42]}
        arrays = {"meta": np.frombuffer(json.dumps(metadata).encode(), np.uint8)}
        for i in range(len(parts)):
            arrays.update({f"p{i}": self.p, f"n{i}": self.n, f"i{i}": self.delta})
        arrays.update(overrides)
        (np.savez_compressed if compressed else np.savez)(self.path, **arrays)
        return metadata

    def entry(self, static=True, name="decode_fixture", **companions):
        descriptor = SimpleNamespace(primary=SimpleNamespace(path=self.path), root=self.root,
                                     companions=companions, record={"static_recipe": static})
        return SimpleNamespace(id=name, variant="post", name=name, descriptor=descriptor)

    def exact(self, actual, expected):
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.dtype, expected.dtype)
        self.assertEqual(actual.tobytes(), expected.tobytes())

    def force_workers(self):
        self.enterContext(patch.object(runtime, "_PARALLEL_BYTES", 0))
        self.enterContext(patch.object(runtime.os, "cpu_count", return_value=4))

    def test_exact_arrays_metadata_and_warnings_across_chunks_and_workers(self):
        self.force_workers()
        self.enterContext(patch.object(runtime, "_BLOCK", 11))
        rng = np.random.default_rng(903)
        count = 141
        raw = rng.integers(0, 65536, (count, 3), np.uint16)
        lo, span = rng.normal(size=(2, 3))
        quantized = (raw.astype(np.float64) / 65535.0 * span + lo).astype(np.float32)
        p = np.asfortranarray(rng.normal(size=(count, 3)), np.float32)
        idx = rng.integers(0, count - 1, (219, 3), np.int32)
        delta = np.diff(idx.ravel(), prepend=0).astype(np.int32)
        n = np.asfortranarray(rng.normal(size=(count, 3)), np.float32)
        n[:3] = [[-0., 0., -1.], [0., 0., 0.], [1e-22, -1e-23, 1e-24]]
        signed = rng.integers(-127, 128, (count, 3), np.int8)
        signed[-1] = 0
        rgba = rng.integers(0, 65536, (count, 4), np.uint16)
        rgb = rgba[:, :3].astype(np.float32) / 65535
        for compressed in (False, True):
            with self.subTest(compressed=compressed):
                metadata = self.write([{"name": "A", "data": [1]}, {}, {"name": "C"}], compressed,
                                      p0=raw, b0=np.stack([lo, span]), i0=delta, n0=signed, c0=rgba,
                                      p1=p, n1=n, i1=np.asfortranarray(idx), c1=np.full_like(p, np.nan),
                                      p2=p, i2=delta.astype(">i4"), n2=np.empty((0, 3)))
                warnings = []
                meta, rows = runtime.decode_local_npz(self.path, LoadToken(), warnings)
                self.assertEqual(meta, metadata)
                self.assertEqual([r[0]["name"] for r in rows], ["A", "Part 2", "C"])
                rows[0][0]["data"].append(2)
                self.assertEqual(meta, metadata)
                self.assertEqual(warnings, ["A: zero normals repaired", "Part 2: zero normals repaired",
                                            "Part 2: incompatible vertex colors omitted; material color retained",
                                            "C: missing or incompatible normals regenerated"])
                for row, points, normals in zip(rows, [quantized, p, p], [signed, n, None]):
                    self.exact(row[1], points)
                    self.exact(row[2], original_normals(points, idx, normals))
                    self.exact(row[3], idx.astype(np.int64))
                self.exact(rows[0][4], rgb)
                self.assertTrue(rows[0][4].flags.c_contiguous)
                self.assertIsNone(rows[1][4])
                self.assertIsNone(rows[2][4])
                _, private = runtime.decode_local_npz(self.path, _compact=True)
                for full, compact in zip(rows, private):
                    self.exact(compact[3], idx)
                    for k in (1, 2):
                        self.exact(compact[k], full[k])
                    self.assertFalse(np.shares_memory(full[3], compact[3]))

    def test_compact_index_bounds_and_wide_fallback(self):
        for bad in [np.array([-1, 1, 2], np.int32), np.array([2, 2**31 - 1, 2], np.int32),
                    np.array([0, 2**32 + 1, 1], np.int64), np.array([[0, 1, 2**32 + 2]], np.uint64),
                    np.array([0, 1, 2**32 - 1], np.uint32)]:
            with self.subTest(bad=bad):
                self.write([{}], i0=bad)
                with self.assertRaisesRegex(ValueError, "missing vertex"):
                    runtime.decode_local_npz(self.path, _compact=True)
        self.write([{}], i0=self.delta.astype(np.int64))
        _, rows = runtime.decode_local_npz(self.path, _compact=True)
        self.exact(rows[0][3], np.array([[0, 1, 2]], np.int64))

    def test_parallel_cancel_closes_archive_and_reopens_without_partial_rows(self):
        self.force_workers()
        self.write([{}] * 4)
        token = LoadToken()
        seen = []
        positions = runtime._positions

        def cancel(*args):
            result = positions(*args)
            seen.append(current_thread())
            token.cancel()
            return result

        with patch.object(runtime, "_positions", cancel), self.assertRaises(LoadCancelled):
            runtime.decode_local_npz(self.path, token)
        self.assertTrue(seen)
        self.assertTrue(all(not t.is_alive() for t in seen))
        self.write([{}, {}], p1=np.array([object()], dtype=object))
        with self.assertRaisesRegex(ValueError, "Object arrays"):
            runtime.decode_local_npz(self.path, LoadToken())
        self.write([{}, {}])
        self.assertEqual(len(runtime.decode_local_npz(self.path, LoadToken())[1]), 2)

    def test_public_arrays_and_hook_meshes_stay_reusable(self):
        self.write([{"name": "A"}], c0=self.n)
        _, rows = runtime.decode_local_npz(self.path)
        retained = []

        def keep(_descriptor, micro, _controls, parts):
            retained.append((parts[0].mesh, micro.viewer_vertex_colors))

        with patch("app.variants.anatomy_runtime_adapters.runtime._prepare_hooks", keep):
            model = runtime.prepare_local_model(self.entry(static=False))
        mesh, colors = retained[0]
        self.assertFalse(getattr(mesh, "_release_after_pack", False))
        for _ in range(2):
            for actual, expected in zip(mesh.arrays(), rows[0][1:4]):
                self.exact(actual, expected)
            self.exact(colors("A", self.p), self.n)
        model.vertices[0, 0] = 9
        self.exact(mesh.arrays()[0], self.p)

    def test_transfer_is_private_and_retry_after_interrupted_pack_starts_fresh(self):
        from app.viewer.model import ViewerModel
        self.write([{"name": "same"}, {"name": "same"}], p1=self.p + 4, c0=self.p, c1=self.n)
        entry = self.entry()
        add = ViewerModel._add_part
        previous = []

        def interrupt(viewer, part, pos, nrm, idx, *args, **kwargs):
            if previous:
                self.assertTrue(all(ref() is None for ref in previous))
                raise LoadCancelled()
            self.assertEqual(idx.dtype, np.int32)
            previous.extend(weakref.ref(array) for array in (pos, nrm, idx))
            return add(viewer, part, pos, nrm, idx, *args, **kwargs)

        with patch.object(ViewerModel, "_add_part", interrupt), self.assertRaises(LoadCancelled):
            runtime.prepare_local_model(entry)
        self.assertTrue(all(ref() is None for ref in previous))
        model = runtime.prepare_local_model(entry)
        self.exact(model.vertices[:, :3], np.vstack([self.p, self.p + 4]))
        self.exact(model.vertices[:, 13:16], np.vstack([self.n, self.n]))
        self.exact(model.indices, np.arange(6, dtype=np.uint32))
        self.assertEqual(len(model.source.part_metadata), 2)

    def test_bad_cache_is_dropped_only_after_successful_fresh_decode(self):
        from app.viewer import prepared_cache
        self.write([{"name": "A"}])
        stale = SimpleNamespace(manifest=[], decode_warnings=[])
        with (patch.object(prepared_cache, "make_key", return_value="private-key"),
              patch.object(prepared_cache, "lookup", return_value=stale),
              patch.object(prepared_cache, "may_replace", return_value=True),
              patch.object(prepared_cache, "drop_unfit") as drop):
            entry = self.entry()
            with patch.object(runtime, "decode_local_npz", side_effect=LoadCancelled()), self.assertRaises(LoadCancelled):
                runtime.prepare_local_model(entry)
            drop.assert_not_called()
            result = runtime.prepare_local_model(entry)
            drop.assert_called_once_with("private-key")
            self.exact(result.vertices[:, :3], self.p)
            self.exact(result.indices, np.arange(3, dtype=np.uint32))

    def test_tiny_cache_hit_uses_stubs_and_replays_warnings_and_color(self):
        from app.viewer import prepared_cache
        self.write([{"name": "A"}], n0=np.zeros_like(self.n), c0=self.n)
        cache = self.root / "cache"
        with patch.dict(os.environ, {"ANATOMY_PREPARED_CACHE": str(cache)}):
            first = runtime.prepare_local_model(self.entry())
            first.lod = {}
            with patch.object(prepared_cache, "disk_allows", return_value=True):
                self.assertTrue(prepared_cache._save(first, first._prepared_plan))
            with patch.object(runtime, "decode_local_npz", side_effect=AssertionError("cache missed")):
                hit = runtime.prepare_local_model(self.entry())
            self.assertIsInstance(hit.vertices, np.memmap)
            self.exact(hit.vertices, first.vertices)
            self.exact(hit.indices, first.indices)
            self.assertEqual(hit.runtime_warnings, first.runtime_warnings)
            self.assertEqual(hit.source.part_metadata, first.source.part_metadata)
            self.assertTrue(hit.parts[0].look.use_vcol)
            del hit

    def test_animation_uses_vertex_counts_without_consuming_geometry(self):
        self.write([{"name": "A"}])
        morph = np.arange(18, dtype=np.float32).reshape(3, 2, 3)
        phase = np.array([0, .5, 1], np.float32)
        np.savez(self.root / "anim.npz", m0=morph, f0=phase)
        model = runtime.prepare_local_model(self.entry(name="pancreas", animation="anim.npz"))
        self.exact(model.anim_vertices["m"][:, :2, :3], morph.astype(np.float16))
        self.exact(model.anim_vertices["phase"], phase)
        self.exact(model.vertices[:, :3], self.p)


if __name__ == "__main__":
    unittest.main()
