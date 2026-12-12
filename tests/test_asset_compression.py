"""Round-trip, fidelity, backward-compatibility, and bounds tests for LH v1 compressed assets."""
from __future__ import annotations

import json
import os
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from app import gltf_data as gd
from app.data import Dataset
from app.findings import VDTYPE
from app.gltf import Gltf
from app.load_control import LoadCancelled, LoadToken, load_scope
from app.variants import local_runtime as runtime
from app.viewer import gltf_loader as gl
from app.viewer.model import Model
from tools.perf.compress_assets import (
    compress_atlas,
    compress_glb,
    compress_npz,
    verify_atlas,
    verify_glb,
    verify_npz,
)


def _chunk(tag: bytes, blob: bytes) -> bytes:
    body = blob + (b" " if tag == b"JSON" else b"\0") * (-len(blob) % 4)
    return struct.pack("<I4s", len(body), tag) + body


def _write_glb(path: Path, doc: dict, binary: bytes) -> Path:
    chunks = _chunk(b"JSON", json.dumps(doc).encode("utf-8")) + _chunk(b"BIN\0", binary)
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 12 + len(chunks)) + chunks)
    return path


class CodecPrimitiveTests(unittest.TestCase):
    def test_u32_deltas_all_widths_and_multitile(self):
        rng = np.random.default_rng(42)
        for label, arr in (
            ("empty", np.empty(0, dtype=np.int32)),
            ("1byte", np.cumsum(rng.integers(-50, 51, 500, dtype=np.int32), dtype=np.int32) + 10000),
            ("2byte", rng.integers(0, 20000, 1000, dtype=np.int32)),
            ("3byte", rng.integers(0, 4_000_000, 1000, dtype=np.int32)),
            ("4byte", rng.integers(0, 1_000_000_000, 500, dtype=np.int32)),
            ("multitile", rng.integers(0, 100_000, 140_000, dtype=np.int32)),
        ):
            with self.subTest(label=label):
                nb, raw = gd.encode_u32_deltas(arr)
                out = np.empty_like(arr)
                gd.decode_u32_deltas_into(raw, len(arr), nb, out)
                np.testing.assert_array_equal(out, arr)

    def test_u16_cols_wraparound_and_bit_widths(self):
        rng = np.random.default_rng(7)
        for bits in (14, 15, 16):
            maxv = (1 << bits) - 1
            arr = rng.integers(0, maxv + 1, (70_000, 3), dtype=np.uint16)
            arr[0] = [0, maxv, maxv // 2]
            arr[1] = [maxv, 0, maxv]
            arr[2] = [0, maxv, 0]
            raw = gd.encode_u16_cols(arr, bits=bits)
            out = np.empty_like(arr)
            gd.decode_u16_cols_into(raw, len(arr), 3, bits, out)
            np.testing.assert_array_equal(out, arr)

    def test_pos_quant_accuracy_and_flat_axis(self):
        rng = np.random.default_rng(13)
        pos = rng.uniform(-5.0, 12.0, (70_000, 3)).astype(np.float32)
        pos[:, 1] = 3.25  # completely flat axis (span == 0)
        raw, lo, span = gd.encode_pos_quant(pos, bits=16)
        out = np.empty_like(pos)
        gd.decode_pos_quant_into(raw, len(pos), lo, span, 16, out)
        np.testing.assert_array_equal(out[:, 1], 3.25)
        diag = float(np.linalg.norm(span))
        rel = float(np.linalg.norm(pos - out, axis=1).max()) / diag
        self.assertLess(rel, 2e-5)

    def test_oct_normals_all_octants_and_zero_sentinel(self):
        rng = np.random.default_rng(99)
        nrm = rng.normal(size=(70_000, 3)).astype(np.float32)
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        # Include exact axis poles and zero normals
        nrm[:6] = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], np.float32)
        nrm[6:9] = 0.0
        for bits, max_deg in ((8, 1.0), (10, 0.25), (12, 0.07)):
            with self.subTest(bits=bits):
                raw = gd.encode_oct_normals(nrm, bits=bits)
                out = np.empty_like(nrm)
                gd.decode_oct_normals_into(raw, len(nrm), bits, out)
                np.testing.assert_array_equal(out[6:9], 0.0)
                valid = np.ones(len(nrm), dtype=bool)
                valid[6:9] = False
                dots = np.clip(np.sum(nrm[valid] * out[valid], axis=1), -1.0, 1.0)
                deg = np.degrees(np.arccos(dots))
                self.assertLess(float(deg.max()), max_deg)

    def test_color_codecs_srgb8_and_u16(self):
        rng = np.random.default_rng(21)
        col4 = rng.uniform(0.0, 1.0, (5000, 4)).astype(np.float32)
        raw8 = gd.encode_srgb8_colors(col4)
        out8 = np.empty_like(col4)
        gd.decode_srgb8_colors_into(raw8, len(col4), 4, out8)
        srgb0 = np.where(col4[:, :3] <= 0.0031308, col4[:, :3] * 12.92, 1.055 * np.power(col4[:, :3], 1 / 2.4) - 0.055)
        srgb1 = np.where(out8[:, :3] <= 0.0031308, out8[:, :3] * 12.92, 1.055 * np.power(out8[:, :3], 1 / 2.4) - 0.055)
        self.assertLess(float(np.abs(srgb0 - srgb1).max() * 255.0), 0.55)
        self.assertLess(float(np.abs(col4[:, 3] - out8[:, 3]).max() * 255.0), 0.55)

        raw16 = gd.encode_u16_colors(col4[:, :3])
        out16 = np.empty((len(col4), 3), dtype=np.float32)
        gd.decode_u16_colors_into(raw16, len(col4), 3, out16)
        self.assertLess(float(np.abs(col4[:, :3] - out16).max()), 1e-4)


class CompressedNpzTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.enterContext(patch.dict(os.environ, {"ANATOMY_PREPARED_CACHE": "off"}))

    def _make_legacy_npz(self, path: Path, *, with_zero_normal: bool = False):
        rng = np.random.default_rng(101)
        v0 = rng.uniform(-2.0, 5.0, (400, 3)).astype(np.float32)
        n0 = rng.normal(size=(400, 3)).astype(np.float32)
        n0 /= np.linalg.norm(n0, axis=1, keepdims=True)
        if with_zero_normal:
            n0[5] = 0.0
        f0 = rng.integers(0, 400, (600, 3), dtype=np.int32)
        i0 = np.diff(f0.ravel(), prepend=0).astype(np.int32)
        c0 = rng.uniform(0.0, 1.0, (400, 3)).astype(np.float32)

        v1 = rng.uniform(10.0, 12.0, (120, 3)).astype(np.float32)
        n1 = rng.normal(size=(120, 3)).astype(np.float32)
        n1 /= np.linalg.norm(n1, axis=1, keepdims=True)
        f1 = rng.integers(0, 120, (200, 3), dtype=np.int32)
        i1 = np.diff(f1.ravel(), prepend=0).astype(np.int32)

        meta = {
            "parts": [
                {"name": "Wall", "group": "Tissue", "color": "#cc8888", "description": "Test wall"},
                {"name": "Core", "group": "Core", "color": "#4477aa"},
            ],
            "metres_per_unit": 0.001,
        }
        np.savez_compressed(
            path,
            meta=np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8),
            p0=v0, n0=n0, i0=i0, c0=c0,
            p1=v1, n1=n1, i1=i1,
        )
        return meta

    def test_presets_roundtrip_and_safety_guard(self):
        src = self.root / "legacy.npz"
        self._make_legacy_npz(src)
        with self.assertRaisesRegex(ValueError, "overwrite"):
            compress_npz(src, src)
        for preset in ("high", "max", "lossless"):
            with self.subTest(preset=preset):
                dst = self.root / f"out_{preset}.npz"
                info = compress_npz(src, dst, preset=preset)
                self.assertEqual(info["parts"], 2)
                rep = verify_npz(src, dst, repeats=1)
                self.assertTrue(rep["indices_exact"])
                if preset == "lossless":
                    self.assertEqual(rep["pos_max_abs"], 0.0)
                    self.assertEqual(rep["nrm_max_deg"], 0.0)
                else:
                    self.assertLess(rep["pos_max_rel_aabb"], 5e-5)
                    self.assertLess(rep["nrm_max_deg"], 1.0)
                # Public decode returns int64 faces; _compact=True returns int32 faces
                _, pub = runtime.decode_local_npz(dst, _compact=False)
                _, cmp = runtime.decode_local_npz(dst, _compact=True)
                self.assertEqual(pub[0][3].dtype, np.int64)
                self.assertEqual(cmp[0][3].dtype, np.int32)

    def test_v2_presets_keep_every_triangle_through_the_loader(self):
        """v2 / v2_small (LHP2): mesh, ref-part and instanced parts decode to the source triangles (matched by
        position, independent of the encoder's own self-check) within the error budget."""
        from scipy.spatial import cKDTree

        rng = np.random.default_rng(7)

        def rot(seed):
            q, r = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
            q = q * np.sign(np.diag(r))
            return (q if np.linalg.det(q) > 0 else -q).astype(np.float32)

        def unit(n):
            return (n / np.linalg.norm(n, axis=1, keepdims=True)).astype(np.float32)

        wall_v = rng.uniform(-2.0, 5.0, (400, 3)).astype(np.float32)
        wall_f = rng.integers(0, 400, (600, 3))
        wall_f[:3] = wall_f[3:6]                                  # exact duplicates are dropped
        wall_f[6, 1] = wall_f[6, 0]                               # so is a repeated-vertex triangle
        core_v = rng.uniform(10.0, 12.0, (120, 3)).astype(np.float32)
        core_n = unit(rng.normal(size=(120, 3)))
        core_f = rng.integers(0, 120, (200, 3))
        core_f = core_f[(core_f[:, 0] != core_f[:, 1]) & (core_f[:, 1] != core_f[:, 2]) & (core_f[:, 0] != core_f[:, 2])]
        g = np.arange(10)
        gi, gj = (a.ravel().astype(np.float32) for a in np.meshgrid(g, g, indexing="ij"))
        tmpl = np.stack([0.1 * gi, 0.1 * gj, 0.05 * np.sin(gi) * np.cos(gj)], axis=1)
        quad = (np.arange(9)[:, None] * 10 + np.arange(9)).ravel()
        tmpl_f = np.concatenate([np.stack([quad, quad + 10, quad + 1], 1), np.stack([quad + 1, quad + 10, quad + 11], 1)])
        tmpl_n = np.zeros_like(tmpl)
        fn = np.cross(tmpl[tmpl_f[:, 1]] - tmpl[tmpl_f[:, 0]], tmpl[tmpl_f[:, 2]] - tmpl[tmpl_f[:, 0]])
        for c in range(3):
            np.add.at(tmpl_n, tmpl_f[:, c], fn)
        tmpl_n = unit(tmpl_n)
        stud_v, stud_n, stud_f = [], [], []
        for k in range(8):
            r = rot(100 + k)
            stud_v.append(tmpl @ r + np.float32(3.0 * k))
            stud_n.append(tmpl_n @ r)
            stud_f.append(tmpl_f + 100 * k)
        r = rot(5)
        parts = {
            "Wall": (wall_v, unit(rng.normal(size=(400, 3))), wall_f, rng.uniform(0.0, 1.0, (400, 3)).astype(np.float32)),
            "Core": (core_v, core_n, core_f, None),
            "CoreCopy": (core_v @ r + np.float32(4.0), core_n @ r, core_f, None),
            "Studs": (np.concatenate(stud_v), unit(np.concatenate(stud_n)), np.concatenate(stud_f), None),
        }
        arrays = {"meta": np.frombuffer(json.dumps({"parts": [{"name": n, "group": "G", "color": "#888888"}
                                                             for n in parts]}).encode("utf-8"), dtype=np.uint8)}
        for i, (v, n, f, c) in enumerate(parts.values()):
            arrays.update({f"p{i}": v, f"n{i}": n, f"i{i}": np.diff(f.ravel(), prepend=0).astype(np.int32)})
            if c is not None:
                arrays[f"c{i}"] = c
        src = self.root / "parts.npz"
        np.savez_compressed(src, **arrays)

        def canon(f):
            f = np.take_along_axis(f, (np.argmin(f, axis=1)[:, None] + np.arange(3)) % 3, axis=1)
            return np.unique(f, axis=0)

        for preset in ("v2", "v2_small"):
            with self.subTest(preset=preset):
                dst = self.root / f"parts_{preset}.npz"
                info = compress_npz(src, dst, preset=preset)
                self.assertEqual(info["modes"], {"mesh": 2, "ref": 1, "instanced": 1})
                self.assertLess(info["new_bytes"], src.stat().st_size)
                _, rows = runtime.decode_local_npz(dst, _compact=False)
                self.assertEqual([r[0]["name"] for r in rows], list(parts))
                for (name, (v0, n0, f0, c0)), (_, v, n, f, c) in zip(parts.items(), rows):
                    diag = float(np.linalg.norm(v0.max(axis=0) - v0.min(axis=0)))
                    dist, src_id = cKDTree(v0).query(v)
                    self.assertLess(dist.max(), 5.5e-5 * diag, name)
                    self.assertEqual(len(np.unique(src_id)), len(v), name)
                    keep = (f0[:, 0] != f0[:, 1]) & (f0[:, 1] != f0[:, 2]) & (f0[:, 0] != f0[:, 2])
                    np.testing.assert_array_equal(canon(src_id[f]), canon(f0[keep]), err_msg=name)
                    self.assertEqual(len(f), len(canon(f0[keep])), name)
                    cos = np.clip((n * n0[src_id]).sum(axis=1), -1.0, 1.0)
                    self.assertLess(float(np.degrees(np.arccos(cos)).max()), 4.0, name)
                    if c0 is None:
                        self.assertIsNone(c)
                    else:
                        np.testing.assert_allclose(c[:, :3], c0[src_id], atol=0.01, err_msg=name)

    def test_prepare_local_model_with_compressed_npz_colors_and_cache(self):
        src = self.root / "model.npz"
        dst = self.root / "model_z.npz"
        self._make_legacy_npz(src)
        compress_npz(src, dst, preset="high")

        # Also test compressed LHC1 color companion
        col_src = self.root / "colors.npz"
        col_dst = self.root / "colors_z.npz"
        rng = np.random.default_rng(55)
        np.savez_compressed(col_src, Core=rng.uniform(0.0, 1.0, (120, 3)).astype(np.float32))
        compress_npz(col_src, col_dst, preset="high")
        col_rep = verify_npz(col_src, col_dst, repeats=1)
        self.assertLess(col_rep["color_max_srgb255_err"], 0.55)

        cache_dir = self.root / "cache"
        with patch.dict(os.environ, {"ANATOMY_PREPARED_CACHE": str(cache_dir)}):
            from app.viewer import prepared_cache
            desc = SimpleNamespace(
                primary=SimpleNamespace(path=dst),
                root=self.root,
                companions={
                    "colors": str(col_dst),
                    "color_contract": {"parts": [{"name": "Core", "array_key": "Core"}]},
                },
                record={"static_recipe": True},
            )
            entry = SimpleNamespace(id="comp_fixture", variant="post", name="Fixture", descriptor=desc)
            model = runtime.prepare_local_model(entry)
            self.assertEqual(len(model.parts), 2)
            self.assertTrue(model.parts[0].look.use_vcol)
            self.assertTrue(model.parts[1].look.use_vcol)
            model.lod = {}
            with patch.object(prepared_cache, "disk_allows", return_value=True):
                self.assertTrue(prepared_cache._save(model, model._prepared_plan))
            with patch.object(runtime, "decode_local_npz", side_effect=AssertionError("cache missed")):
                hit = runtime.prepare_local_model(entry)
            np.testing.assert_array_equal(hit.vertices, model.vertices)
            np.testing.assert_array_equal(hit.indices, model.indices)
            del hit

    def test_compressed_npz_cancellation_and_corruption(self):
        src = self.root / "legacy.npz"
        dst = self.root / "comp.npz"
        self._make_legacy_npz(src, with_zero_normal=True)
        compress_npz(src, dst, preset="high")

        token = LoadToken()
        token.cancel()
        with self.assertRaises(LoadCancelled):
            runtime.decode_local_npz(dst, token=token)

        # Corrupt z0 header
        with np.load(dst, allow_pickle=False) as arc:
            arrays = {k: arc[k].copy() for k in arc.files}
        arrays["z0"][:4] = np.frombuffer(b"XXXX", dtype=np.uint8)
        bad = self.root / "bad.npz"
        with bad.open("wb") as fh:
            np.savez(fh, **arrays)
        with self.assertRaisesRegex(ValueError, "magic"):
            runtime.decode_local_npz(bad)


class CompressedGlbTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def _make_rich_glb(self, path: Path) -> Path:
        rng = np.random.default_rng(77)
        pos0 = rng.uniform(-3.0, 4.0, (200, 3)).astype("<f4")
        nrm0 = rng.normal(size=(200, 3)).astype("<f4")
        nrm0 /= np.linalg.norm(nrm0, axis=1, keepdims=True)
        uv0 = rng.uniform(0.0, 1.0, (200, 2)).astype("<f4")
        col0 = rng.uniform(0.0, 1.0, (200, 4)).astype("<f4")
        idx0 = rng.integers(0, 200, 300, dtype="<u2")
        # Add an unreferenced dead buffer view (waste) + an embedded fake PNG + animation + morph target!
        dead = b"\xAA" * 4096
        png = b"\x89PNG\r\n\x1a\nFAKEIMAGE"
        times = np.array([0.0, 1.0], dtype="<f4")
        trans = np.array([[0, 0, 0], [1, 2, 3]], dtype="<f4")
        morph_pos = rng.uniform(-0.1, 0.1, (200, 3)).astype("<f4")

        blobs = [pos0.tobytes(), nrm0.tobytes(), uv0.tobytes(), col0.tobytes(),
                 idx0.tobytes(), dead, png, times.tobytes(), trans.tobytes(), morph_pos.tobytes()]
        bvs = []
        off = 0
        parts = []
        for b in blobs:
            pad = (-off) % 4
            if pad:
                parts.append(b"\0" * pad)
                off += pad
            bvs.append({"buffer": 0, "byteOffset": off, "byteLength": len(b)})
            parts.append(b)
            off += len(b)
        binary = b"".join(parts)
        doc = {
            "asset": {"version": "2.0"},
            "scenes": [{"nodes": [0, 1]}],
            "nodes": [
                {"name": "Main", "mesh": 0, "translation": [1.0, 0.5, -0.5]},
                {"name": "Mirrored", "mesh": 0, "scale": [-1.0, 1.0, 1.0]},
            ],
            "materials": [{"name": "Mat0", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
            "textures": [{"source": 0}],
            "images": [{"bufferView": 6, "mimeType": "image/png"}],
            "meshes": [{
                "name": "Organ",
                "primitives": [{
                    "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2, "COLOR_0": 3},
                    "indices": 4,
                    "material": 0,
                    "targets": [{"POSITION": 7}],
                }],
            }],
            "animations": [{
                "name": "Pulse",
                "samplers": [{"input": 5, "output": 6, "interpolation": "LINEAR"}],
                "channels": [{"sampler": 0, "target": {"node": 0, "path": "translation"}}],
            }],
            "buffers": [{"byteLength": len(binary)}],
            "bufferViews": bvs,
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 200, "type": "VEC3"},
                {"bufferView": 1, "componentType": 5126, "count": 200, "type": "VEC3"},
                {"bufferView": 2, "componentType": 5126, "count": 200, "type": "VEC2"},
                {"bufferView": 3, "componentType": 5126, "count": 200, "type": "VEC4"},
                {"bufferView": 4, "componentType": 5123, "count": 300, "type": "SCALAR"},
                {"bufferView": 7, "componentType": 5126, "count": 2, "type": "SCALAR"},
                {"bufferView": 8, "componentType": 5126, "count": 2, "type": "VEC3"},
                {"bufferView": 9, "componentType": 5126, "count": 200, "type": "VEC3"},
            ],
        }
        return _write_glb(path, doc, binary)

    def test_lhgb_roundtrip_both_readers_and_viewer_model(self):
        src = self._make_rich_glb(self.root / "rich.glb")
        for preset in ("high", "max", "lossless"):
            with self.subTest(preset=preset):
                dst = self.root / f"rich_{preset}.glb"
                info = compress_glb(src, dst, preset=preset)
                self.assertTrue(dst.read_bytes().startswith(b"LHGB"))
                self.assertLess(info["new_bytes"], info["orig_bytes"])
                rep = verify_glb(src, dst, repeats=1)
                self.assertTrue(rep["indices_exact"])
                if preset == "lossless":
                    self.assertEqual(rep["pos_max_abs"], 0.0)
                    self.assertEqual(rep["nrm_max_deg"], 0.0)
                else:
                    self.assertLess(rep["pos_max_rel_aabb"], 5e-5)
                    self.assertLess(rep["nrm_max_deg"], 1.0)

                # Verify gltf_loader preserves images, animations, morph targets, and UVs
                d0, d1 = gl.load(src), gl.load(dst)
                self.assertEqual(d0.images, d1.images)
                self.assertEqual(len(d1.animations), 1)
                np.testing.assert_array_equal(d0.animations[0].channels[0].values, d1.animations[0].channels[0].values)
                np.testing.assert_array_equal(d0.meshes[0].primitives[0].attributes["TEXCOORD_0"],
                                              d1.meshes[0].primitives[0].attributes["TEXCOORD_0"])
                np.testing.assert_array_equal(d0.meshes[0].primitives[0].targets[0]["POSITION"],
                                              d1.meshes[0].primitives[0].targets[0]["POSITION"])

                # Verify app.gltf.Gltf world-space reader AND viewer Model both load cleanly
                w0 = Gltf(src).primitives()
                w1 = Gltf(dst).primitives()
                self.assertEqual(len(w0), len(w1))
                for p0, p1 in zip(w0, w1):
                    np.testing.assert_array_equal(p0.idx, p1.idx)
                m = Model(dst)
                self.assertEqual(len(m.parts), 2)

    def test_lhgb_bounds_cancellation_and_corruption(self):
        src = self._make_rich_glb(self.root / "rich.glb")
        dst = self.root / "rich_z.glb"
        compress_glb(src, dst, preset="high")

        with patch.object(gd, "MAX_JSON_BYTES", 20), self.assertRaisesRegex(gd.GltfError, "JSON exceeds"):
            gl.load(dst)
        with patch.object(gd, "MAX_BUFFER_BYTES", 10), self.assertRaisesRegex(gd.GltfError, "BIN exceeds"):
            gl.load(dst)
        with patch.object(gd, "MAX_DECODED_BYTES", 64), self.assertRaisesRegex(gd.GltfError, "decoded"):
            gl.load(dst)

        token = LoadToken()
        token.cancel()
        with self.assertRaises(LoadCancelled), load_scope(token):
            gl.load(dst)

        bad = self.root / "trunc.glb"
        bad.write_bytes(dst.read_bytes()[:-3])
        with self.assertRaisesRegex(gd.GltfError, "declared length"):
            gl.load(bad)

    def test_lhgb_v2_reorders_owned_primitives_and_keeps_shared_ones(self):
        rng = np.random.default_rng(9)

        def grid(nx, ny, sx, sy, x0=0.0):
            # a sheet with its vertices in scrambled order, like a scanned mesh: strip order codes smaller
            ys, xs = np.mgrid[0:ny, 0:nx]
            pos = np.stack([xs.ravel() * sx + x0, ys.ravel() * sy, np.sin(xs.ravel() * 0.7) * 0.5], axis=1)
            q = (ys[:-1, :-1] * nx + xs[:-1, :-1]).ravel()
            faces = np.concatenate([np.stack([q, q + 1, q + nx], 1), np.stack([q + 1, q + nx + 1, q + nx], 1)])
            perm = rng.permutation(len(pos))
            inv = np.empty_like(perm)
            inv[perm] = np.arange(len(pos))
            return pos[perm].astype("<f4"), inv[faces].astype("<u4")

        pa, fa = grid(16, 12, 1.0, 1.0)
        n = len(pa)
        pa = np.vstack([pa, pa])                                # exact copy of every vertex: welded away
        fa[::2] += n
        fa = np.vstack([fa, fa[:5], [[0, 0, 1]]]).astype("<u4")  # repeated and degenerate triangles: dropped
        na = rng.normal(size=(len(pa), 3)).astype("<f4")
        na[n:] = na[:n]
        pb, fb = grid(16, 12, 1.0, 1.0, x0=20.0)                 # same bit depths as A: one joint position run
        pe, fe = grid(40, 4, 3.0, 0.2)
        pc = rng.uniform(-1.0, 1.0, (60, 3)).astype("<f4")      # shared by two primitives: kept in order
        fc = rng.integers(0, 60, 90).astype("<u4")
        fd = np.arange(48, dtype="<u4")
        pg, fg = grid(10, 6, 1.0, 1.0)                             # one index accessor drawn by two primitives
        m = len(pg)
        fg[::2] += m
        pg1 = np.vstack([pg, pg])                                 # copies equal in both primitives: welded away
        pg2 = np.vstack([pg * 1.5 + [0.0, 30.0, 0.0]] * 2).astype("<f4")
        arrays = [pa, na, fa, pb, fb, pe, fe, pc, fc, fd, pg1, pg2, fg]
        bvs, parts, off = [], [], 0
        for a in arrays:
            b = a.tobytes()
            parts.append(b + b"\0" * (-len(b) % 4))
            bvs.append({"buffer": 0, "byteOffset": off, "byteLength": len(b)})
            off += len(parts[-1])
        binary = b"".join(parts)
        acc = [{"bufferView": i, "componentType": 5126 if a.dtype.kind == "f" else 5125,
                "count": int(a.size // 3 if a.dtype.kind == "f" else a.size),
                "type": "VEC3" if a.dtype.kind == "f" else "SCALAR"} for i, a in enumerate(arrays)]
        doc = {
            "asset": {"version": "2.0"}, "scenes": [{"nodes": [0, 1]}], "nodes": [{"mesh": 0}, {"mesh": 1}],
            "meshes": [
                {"name": "Sheets", "primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1}, "indices": 2},
                                                  {"attributes": {"POSITION": 3}, "indices": 4},
                                                  {"attributes": {"POSITION": 5}, "indices": 6},
                                                  {"attributes": {"POSITION": 10}, "indices": 12},
                                                  {"attributes": {"POSITION": 11}, "indices": 12}]},
                {"name": "Shared", "primitives": [{"attributes": {"POSITION": 7}, "indices": 8},
                                                  {"attributes": {"POSITION": 7}, "indices": 9}]},
            ],
            "buffers": [{"byteLength": len(binary)}], "bufferViews": bvs, "accessors": acc,
        }
        src = _write_glb(self.root / "parts.glb", doc, binary)
        dst = self.root / "parts_v2.glb"
        info = compress_glb(src, dst, preset="v2")
        self.assertEqual(info["primitives_reordered"], 5)
        self.assertEqual(info["vertices_out"], info["vertices"] - n - 2 * m)
        self.assertEqual(info["triangles_out"], info["triangles"] - 6)
        self.assertLess(info["pos_max_rel_part_diag"], 6e-5)
        self.assertLess(info["nrm_max_deg"], 1.0)

        def canon(t):
            r = int(np.argmin(t))
            return tuple(int(x) for x in np.roll(t, -r))

        d0, d1 = gl.load(src), gl.load(dst)
        for p0, p1 in zip(d0.meshes[0].primitives, d1.meshes[0].primitives):
            # every loaded vertex lies on a source vertex and the triangles are the source's drawn triangles
            u0, inv0 = np.unique(p0.attributes["POSITION"], axis=0, return_inverse=True)
            v1 = p1.attributes["POSITION"]
            near = np.argmin(((v1[:, None, :] - u0[None]) ** 2).sum(axis=2), axis=1)
            diag = float(np.linalg.norm(u0.max(axis=0) - u0.min(axis=0)))
            self.assertLess(float(np.linalg.norm(v1 - u0[near], axis=1).max()), 6e-5 * diag)
            t0 = {canon(t) for t in inv0.reshape(-1)[p0.indices.reshape(-1, 3)] if len(set(t.tolist())) == 3}
            t1 = [canon(t) for t in near[p1.indices.reshape(-1, 3)]]
            self.assertEqual(len(t1), len(set(t1)))
            self.assertEqual(set(t1), t0)
        for p0, p1 in zip(d0.meshes[1].primitives, d1.meshes[1].primitives):
            np.testing.assert_array_equal(p0.indices, p1.indices)
            v0 = p0.attributes["POSITION"]
            diag = float(np.linalg.norm(v0.max(axis=0) - v0.min(axis=0)))
            self.assertLess(float(np.linalg.norm(v0 - p1.attributes["POSITION"], axis=1).max()), 6e-5 * diag)


class CompressedAtlasTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.atlas = self.root / "anatomy"
        self.atlas.mkdir()
        rng = np.random.default_rng(314)
        n_v = 300
        verts = np.zeros(n_v, dtype=VDTYPE)
        verts["pos"][:100] = rng.uniform(0.0, 0.2, (100, 3)).astype(np.float32)
        verts["pos"][100:250] = rng.uniform(-0.5, 0.5, (150, 3)).astype(np.float32)
        verts["pos"][250:] = rng.uniform(1.0, 1.05, (50, 3)).astype(np.float32)
        nrm = rng.normal(size=(n_v, 3)).astype(np.float32)
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        verts["nrm"] = nrm
        verts["obj"][:100] = 0
        verts["obj"][100:250] = 1
        verts["obj"][250:] = 2
        verts["mat"][:180] = 0
        verts["mat"][180:] = 1
        tris = np.vstack([
            rng.integers(0, 100, (120, 3), dtype="<u4"),
            rng.integers(100, 250, (180, 3), dtype="<u4"),
            rng.integers(250, 300, (60, 3), dtype="<u4"),
        ])
        (self.atlas / "vertices.bin").write_bytes(verts.tobytes())
        (self.atlas / "indices.bin").write_bytes(tris.tobytes())
        bounds = [[-0.5, -0.5, -0.5], [1.1, 1.1, 1.1]]
        parts = [
            dict(id=i, name=f"Struct{i}", base=f"Struct{i}", raw=f"Struct{i}", latin="", side="", role=None,
                 system="skeletal", subsystem=None, regions=["thorax"], collections=["Bones"],
                 bbox=bounds, centroid=[0, 0, 0], material=0, i_start=i * 360, i_count=360)
            for i in range(3)
        ]
        nodes = {"root": dict(id="root", name="Bones", children=[f"s:{i}" for i in range(3)])}
        nodes.update({f"s:{i}": dict(id=f"s:{i}", sid=i, name=f"Struct{i}", parent="root", children=[]) for i in range(3)})
        meta = dict(
            attribution=[], scene_bbox=bounds, counts=dict(vertices=n_v, triangles=len(tris)),
            systems=[dict(key="skeletal", name="Skeletal", subsystems=[])],
            regions=[dict(key="thorax", name="Thorax")],
            materials=[dict(name="Bone"), dict(name="Cartilage")],
            structures=parts, tree=dict(roots=["root"], nodes=nodes), landmarks=[],
        )
        (self.atlas / "anatomy.json").write_text(json.dumps(meta), encoding="utf-8")
        (self.atlas / "definitions.json").write_text("{}", encoding="utf-8")

    def test_atlas_presets_findings_and_no_concatenation(self):
        # Add findings sibling directory
        fdir = self.root / "findings"
        fdir.mkdir()
        finding = dict(name="Lesion", material="Red", subsystem="Test", note="Note",
                       bbox=[[0, 0, 0], [1, 1, 1]], centroid=[0, 0, 0], v_start=0, v_count=3, i_start=0, i_count=3)
        (fdir / "findings.json").write_text(json.dumps({
            "materials": [dict(name="Red", color=[1, 0, 0])], "findings": [finding]}), encoding="utf-8")
        fv = np.zeros(3, dtype=VDTYPE)
        fv["pos"] = np.eye(3, dtype=np.float32)
        np.savez(fdir / "findings.npz", verts=fv, tris=np.array([[0, 1, 2]], dtype="<u4"))

        for preset in ("high", "max", "lossless"):
            with self.subTest(preset=preset):
                out_dir = self.root / f"atlas_{preset}"
                info = compress_atlas(self.atlas, out_dir, preset=preset)
                self.assertLess(info["new_bytes"], info["orig_bytes"])
                rep = verify_atlas(self.atlas, out_dir, repeats=1)
                self.assertTrue(rep["indices_exact"] and rep["obj_exact"] and rep["mat_exact"])
                if preset == "lossless":
                    self.assertEqual(rep["pos_max_abs_m"], 0.0)
                else:
                    self.assertLess(rep["pos_max_um"], 50.0)
                    self.assertLess(rep["nrm_max_deg"], 1.0)

                # Load with findings attached and assert ZERO np.concatenate full-size copy
                ds = Dataset(out_dir)
                with patch("app.data.np.concatenate", side_effect=AssertionError("second allocation")):
                    with ds.prepare_for_display():
                        pass
                    v_arr, i_arr = ds.load_geometry()
                self.assertEqual(v_arr.dtype, np.uint8)
                self.assertEqual(len(v_arr), 303 * 28)
                self.assertEqual(len(i_arr), (360 + 1) * 12)
                tail_v, tail_i = ds.findings.geometry()
                self.assertEqual(v_arr[-len(tail_v):].tobytes(), tail_v)
                self.assertEqual(i_arr[-len(tail_i):].tobytes(), tail_i)

    def test_mixed_raw_and_compressed_plus_corruption_errors(self):
        out_dir = self.root / "atlas_mix"
        compress_atlas(self.atlas, out_dir, preset="high")

        # Mix: compressed vertices + raw indices
        mix1 = self.root / "mix1"
        mix1.mkdir()
        for f in ("anatomy.json", "definitions.json", "indices.bin"):
            (mix1 / f).write_bytes((self.atlas / f).read_bytes())
        (mix1 / "vertices.bin").write_bytes((out_dir / "vertices.bin").read_bytes())
        v1, i1 = Dataset(mix1).load_geometry()
        self.assertEqual(len(v1), 300 * 28)
        self.assertEqual(len(i1), 360 * 12)

        # Truncated compressed vertices fails cleanly
        (mix1 / "vertices.bin").write_bytes((out_dir / "vertices.bin").read_bytes()[:-5])
        with self.assertRaisesRegex(ValueError, "truncated"):
            Dataset(mix1).load_geometry()


if __name__ == "__main__":
    unittest.main()
