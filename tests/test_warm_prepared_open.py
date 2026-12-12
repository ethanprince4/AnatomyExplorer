"""Warm NPZ opens should only pay for the readers and bytes they actually use."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from app.load_control import LoadCancelled
from app.viewer import lod, prepared_cache as cache
from app.viewer.model import ViewerModel


class WarmImports(unittest.TestCase):
    def test_native_viewer_does_not_load_glb_reader(self):
        # Run in a clean interpreter regardless of test collection/import order.
        code = """
import sys
sys.path.insert(0, sys.argv[1])
from app.viewer import prepared_cache
assert 'app.viewer.model' not in sys.modules
from app.viewer.procedural import ProceduralModel
from app.viewer.model import Model, ViewerModel
assert 'app.viewer.gltf_loader' not in sys.modules
assert 'app.gltf_data' not in sys.modules
try:
    ViewerModel()._finish([], [])
except Exception as exc:
    from app.gltf_data import GltfError
    assert isinstance(exc, GltfError)
else:
    raise AssertionError('empty model accepted')
"""
        subprocess.run([sys.executable, "-I", "-B", "-c", code, str(Path(__file__).resolve().parents[1])],
                       check=True, timeout=30)

    def test_weight_animation_still_samples_channels(self):
        view = ViewerModel()
        ch = SimpleNamespace(path="weights", node=3, times=np.array([0., 1.]),
                             values=np.array([[.25], [.75]]), interpolation="LINEAR")
        view.clip = SimpleNamespace(channels=[ch])
        self.assertEqual(view.evaluate(.5), .5)
        self.assertEqual(view.node_weights, {3: .5})

    def test_stand_ins_are_read_only_zero_views_including_empty_meshes(self):
        rows = cache.stub_rows({"parts": [{}, {}]}, [(9, 4, True), (0, 0, False)])
        for (_, pos, normal, faces, colors), nv, nf in zip(rows, (9, 0), (4, 0)):
            a, b, c = cache.StubMesh(nv, nf).arrays()
            self.assertIsNot(a, b)
            for arr in (a, b, c, pos, normal, faces, colors):
                if arr is None:
                    continue
                triangle = arr is c or arr is faces
                self.assertEqual(arr.dtype, np.int64 if triangle else np.float32)
                self.assertEqual(arr.shape, (nf if triangle else nv, 3))
                self.assertFalse(arr.flags.writeable)
                self.assertEqual(arr.strides, (0, 0))
                self.assertFalse(arr.any())
        self.assertIsNone(rows[1][-1])
        with self.assertRaises(cache.PreparedMismatch):
            cache.stub_rows({"parts": [{}]}, [(True, 1, False)])


class PreparedOpen(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, ANATOMY_PREPARED_CACHE=str(root)))
        self.enterContext(patch.object(cache, "disk_allows", return_value=True))
        self.key = "7" * 40
        self.folder = root / self.key
        self.meta = self.folder / "meta.json"
        indices = np.arange(6, dtype=np.uint32)
        parts = [SimpleNamespace(id=i+1, name=str(i)) for i in range(2)]
        geo = [(i, 3, i, 3, [0]*3, [1]*3, [.5]*3, 1.) for i in (0, 3)]
        level = indices[:3]
        levels = {1: lod.PartLod(np.ones(lod.LEVELS), [level]*lod.LEVELS)}
        model = SimpleNamespace(vertices=np.zeros((6, cache.VERTEX_FLOATS), np.float32), indices=indices,
                                parts=parts, _geom_log=geo, _finish_bounds=([0]*3, [1]*3), lod=levels)
        self.assertTrue(cache._save(model, dict(key=self.key, source={}, decode=[], warnings=[])))
        self.original = self.meta.read_text()
        os.utime(self.meta, (1000, 1000))

    def test_valid_payloads_and_shared_ranges_remain_read_only(self):
        hit = cache.lookup(self.key, touch=False)
        with cache.using(hit):
            self.assertEqual(self.meta.stat().st_mtime, 1000)
            levels = hit.lod[1].indices
            self.assertTrue(all(arr is levels[0] for arr in levels))
            for arr in (hit.vertices, hit.indices, *levels):
                self.assertIsInstance(arr, np.memmap)
                self.assertFalse(arr.flags.writeable)
        self.assertGreater(self.meta.stat().st_mtime, 1000)

    def test_matching_file_digest_does_not_authorize_trailing_or_invalid_data(self):
        for name in ("vertices.npy", "indices.npy", "lod.npy"):
            path = self.folder / name
            original = path.read_bytes()
            for bad in (original + b"junk", original[:-1], b"bad header"):
                with self.subTest(name=name, size=len(bad)):
                    path.write_bytes(bad)
                    cache.write_meta(self.folder, json.loads(self.original))
                    self.assertIsNone(cache.lookup(self.key))
            path.write_bytes(original)
        np.save(self.folder / "vertices.npy", np.zeros((6, cache.VERTEX_FLOATS), dtype=object))
        cache.write_meta(self.folder, json.loads(self.original))
        self.assertIsNone(cache.lookup(self.key))

    def test_reject_invalid_last_box_and_lod_even_with_matching_layout_digest(self):
        for field, value in [("max", [0, -1, 0]), ("centre", [0, float("inf"), 0]), ("min", [0, 1]),
                             ("radius", True), ("cells", [1, 1, 2, 1]), ("cells", [0, 1, 1, 1]),
                             ("cells", [1, 1, 1, float("nan")])]:
            with self.subTest(field=field, value=value):
                meta = json.loads(self.original)
                meta["lod" if field == "cells" else "parts"][-1][field] = value
                meta["layout_digest"] = cache._layout_digest(meta)
                self.meta.write_text(json.dumps(meta))
                self.assertIsNone(cache.lookup(self.key))

    def test_wrong_npy_dtype_layout_or_shape_misses_even_with_new_file_digests(self):
        path = self.folder / "vertices.npy"
        v = np.zeros((6, cache.VERTEX_FLOATS), np.float32)
        for wrong in (v.view(np.uint32), np.asfortranarray(v), v.reshape(-1)):
            with self.subTest(dtype=wrong.dtype, shape=wrong.shape, strides=wrong.strides):
                np.save(path, wrong, allow_pickle=False)
                cache.write_meta(self.folder, json.loads(self.original))
                self.assertIsNone(cache.lookup(self.key))

    def test_sampled_file_stamps_are_mandatory_and_exact(self):
        # Include exactly the files above the digest threshold, even on a tiny fixture.
        with (patch.object(cache, "DIGEST_BLOCK", 1), patch.object(cache, "DIGEST_SAMPLES", 1),
              patch.object(cache, "DIGEST_TAIL", (self.folder / "indices.npy").stat().st_size - 1)):
            meta = json.loads(self.original)
            stamps = cache._sampled_mtimes(self.folder, meta["files"])
            self.assertEqual(set(stamps), {"vertices.npy"})
            meta["sampled_mtimes"] = stamps
            meta["layout_digest"] = cache._layout_digest(meta)
            cache.write_meta(self.folder, meta)
            self.assertIsNotNone(cache.lookup(self.key))
            for wrong in ({}, None, {**stamps, "indices.npy": 0}, {"vertices.npy": 0}):
                with self.subTest(wrong=wrong):
                    meta["sampled_mtimes"] = wrong
                    meta["layout_digest"] = cache._layout_digest(meta)
                    self.meta.write_text(json.dumps(meta))
                    self.assertIsNone(cache.lookup(self.key))

    def test_cancel_during_lod_validation_propagates_without_marking_entry(self):
        with patch.object(cache, "checkpoint", side_effect=[None, None, LoadCancelled]):
            with self.assertRaises(LoadCancelled):
                cache.lookup(self.key)
        self.assertEqual(self.meta.stat().st_mtime, 1000)
        self.assertIsNotNone(cache.lookup(self.key))
