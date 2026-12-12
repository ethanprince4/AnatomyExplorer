"""Tiny native and GLB fixtures for CPU model preparation, with isolated stores."""
import gc
import json
import os
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

import numpy as np

from app.load_control import LoadCancelled, LoadToken
from app.micro.base import Part
from app.micro.geometry import Mesh
from app.variants import local_runtime as runtime
from app.viewer import lod, model_loading, prepared_cache as cache
from app.viewer.model import Model
from app.viewer.procedural import ProceduralModel

POS = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
NORMAL = np.tile(np.array([0, 0, 1], np.float32), (3, 1))
FACES = np.array([[0, 1, 2]], np.int32)


def native(path, rows, **arrays):
    members = {"meta": np.frombuffer(json.dumps({"parts": rows}).encode(), np.uint8)}
    for i in range(len(rows)):
        members.update({f"p{i}": POS + i, f"n{i}": NORMAL, f"i{i}": FACES})
    np.savez(path, **{**members, **arrays})


def entry(path, **companions):
    desc = SimpleNamespace(primary=SimpleNamespace(path=path), root=path.parent,
                           record={"static_recipe": True}, companions=companions)
    return SimpleNamespace(name="fixture", id="fixture", kind="glb" if path.suffix == ".glb" else "procedural",
                           variant="post", descriptor=desc)


def external_glb(path, *, morph=False, animated=False, offset=6):
    # Two instances, with interleaved external positions and vertex colors.
    raw = np.column_stack((POS, NORMAL)).tobytes() + np.array([0., 1., 2.], np.float32).tobytes()
    path.with_suffix(".bin").write_bytes(raw)
    prim = {"attributes": {"POSITION": 0, "COLOR_0": 1}}
    if morph:
        prim["targets"] = [{"POSITION": 1}]
    doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0, 1]}],
           "nodes": [{"name": "First", "mesh": 0}, {"name": "Second", "mesh": 0,
                      "translation": [offset, 1, -1], "scale": [.5, 2, 1]}],
           "meshes": [{"name": "triangle", "primitives": [prim]}],
           "buffers": [{"byteLength": len(raw), "uri": path.with_suffix(".bin").name}],
           "bufferViews": [{"buffer": 0, "byteLength": 72, "byteStride": 24},
                           {"buffer": 0, "byteOffset": 72, "byteLength": 12}],
           "accessors": [{"bufferView": 0, "byteOffset": start, "componentType": 5126,
                          "count": 3, "type": "VEC3"} for start in (0, 12)] +
                        [{"bufferView": 1, "componentType": 5126, "count": 3, "type": "SCALAR"}]}
    if animated:
        doc["animations"] = [{"samplers": [{"input": 2, "output": 0}],
                              "channels": [{"sampler": 0, "target": {"node": 0, "path": "translation"}}]}]
    blob = json.dumps(doc).encode()
    blob += b" " * (-len(blob) % 4)
    path.write_bytes(struct.pack("<4sIIII", b"glTF", 2, 20 + len(blob), len(blob), 0x4e4f534a) + blob)


class IsolatedStore(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.addCleanup(gc.collect)
        self.store = self.root / "cache"
        self.enterContext(patch.dict(os.environ, {"ANATOMY_PREPARED_CACHE": str(self.store)}))
        self.enterContext(patch.object(cache, "disk_allows", return_value=True))

    def save(self, model):
        if model.lod is None:
            model.lod = {}
        self.assertTrue(cache._save(model, model._prepared_plan))
        return self.store / model._prepared_key

    def same(self, cold, warm):
        for key in ("vertices", "indices", "bounds_min", "bounds_max"):
            np.testing.assert_array_equal(getattr(warm, key), getattr(cold, key), strict=True)
        self.assertEqual([p.look for p in cold.parts], [p.look for p in warm.parts])
        self.assertEqual([i.key for i in cold.items], [i.key for i in warm.items])
        for a, b in zip(cold.parts, warm.parts):
            for key in ("id", "first", "count", "vertex_base", "vertex_count", "local_radius",
                        "local_centre", "local_min", "local_max"):
                np.testing.assert_equal(getattr(a, key), getattr(b, key))


class GlbPreparation(IsolatedStore):
    def setUp(self):
        super().setUp()
        self.path = self.root / "tiny.glb"
        external_glb(self.path)
        self.request = entry(self.path)
        self.enterContext(patch.object(cache, "GLB_MIN_BYTES", 1))

    def build(self, cls=Model):
        with cache.opening(self.request):
            return cls(self.path)

    def test_library_queue_saves_reuses_and_replaces_a_damaged_glb_entry(self):
        from app.variants.catalog import DeferredVariantEntry
        from app.variants.local_library import LocalLibrary

        record = {"models": {"sample": {"variants": {"post": {"path": self.path.name, "static_recipe": True}}}}}
        (self.root / "library.json").write_text(json.dumps(record))
        library = LocalLibrary(self.root)

        def load():
            request = DeferredVariantEntry(library.metadata("sample"), library)
            with (patch("app.gpu.prep.ensure_clusters", lambda model: None),
                  patch("app.gpu.prep.ensure_pages", lambda model: None)):
                result = model_loading.prepare_model(request, LoadToken())
            cache.wait_for_saves()
            return result

        cold = load()
        hit = load()
        self.assertIsInstance(hit.vertices, np.memmap)
        self.same(cold, hit)
        del hit
        target = self.store / cold._prepared_key / "vertices.npy"
        target.write_bytes(b"truncated")
        rebuilt = load()
        self.assertNotIsInstance(rebuilt.vertices, np.memmap)
        self.same(cold, rebuilt)
        hit = load()
        self.assertIsInstance(hit.vertices, np.memmap)
        self.same(cold, hit)
        del hit

    def test_cold_warm_and_changed_external_data_with_unchanged_timestamp(self):
        ref = Model(self.path)
        cold = self.build()
        self.same(ref, cold)
        folder = self.save(cold)
        meta = folder / "meta.json"
        os.utime(meta, (1000, 1000))
        warm = self.build()
        self.same(cold, warm)
        self.assertIsInstance(warm.vertices, np.memmap)
        self.assertGreater(meta.stat().st_mtime, 1000)
        self.assertFalse(warm.vertices.flags.writeable)
        self.assertFalse(warm.indices.flags.writeable)
        del warm
        binary = self.path.with_suffix(".bin")
        stamp = binary.stat().st_mtime_ns
        values = np.fromfile(binary, np.float32)
        values[3] = .75
        values.tofile(binary)
        os.utime(binary, ns=(stamp, stamp))
        changed = self.build()
        self.assertNotEqual(cold._prepared_key, changed._prepared_key)
        self.assertEqual(changed.vertices[3, 13], .75)
        self.assertNotIsInstance(changed.vertices, np.memmap)

    def test_filter_sidecar_transform_and_cache_bypasses(self):
        class Filtered(Model):
            def keep_node(self, index):
                return index == 0

        cold = self.build()
        self.save(cold)
        filtered = self.build(Filtered)
        self.assertNotEqual(filtered._prepared_key, cold._prepared_key)
        self.assertEqual(len(filtered.parts), 1)
        external_glb(self.path, offset=10)
        self.assertNotEqual(self.build()._prepared_key, cold._prepared_key)
        external_glb(self.path)
        self.path.with_suffix(".viewer.json").write_text('{"viewer_settings":{"shadows":false}}')
        self.assertNotEqual(self.build()._prepared_key, cold._prepared_key)
        for options in ({"animated": True}, {"morph": True}, {}):
            external_glb(self.path, **options)
            if not options:
                self.request.descriptor.companions = {"lod": "optional.npz"}
            direct = self.build()
            self.assertIsNone(getattr(direct, "_prepared_plan", None))
            self.same(Model(self.path), direct)

    def test_bad_metadata_rolls_back_before_replacement_and_does_not_refresh_age(self):
        cold = self.build()
        folder = self.save(cold)
        meta = folder / "meta.json"
        data = json.loads(meta.read_text())
        data["parts"][1]["name"] = "stale"
        data["layout_digest"] = cache._layout_digest(data)  # fail after the first instance
        meta.write_text(json.dumps(data))
        os.utime(meta, (1000, 1000))
        with patch.object(cache, "drop_unfit") as drop:
            rebuilt = self.build()
            drop.assert_called_once_with(cold._prepared_key)
        self.same(cold, rebuilt)
        self.assertEqual(meta.stat().st_mtime, 1000)
        self.assertIsNone(cache.active())

    def test_malformed_bounds_and_streamed_lod_are_not_used(self):
        cold = self.build()
        level = cold.indices[:3].copy()
        cold.lod = {1: lod.PartLod(np.ones(lod.LEVELS), [level] * lod.LEVELS)}
        folder = self.save(cold)
        warm = self.build()
        arrays = warm.lod[1].indices
        np.testing.assert_array_equal(arrays[0], level, strict=True)
        self.assertTrue(all(x is arrays[0] and not x.flags.writeable for x in arrays))
        del warm, arrays
        meta = folder / "meta.json"
        original = meta.read_text()
        for invalid in ("forward_reference", "overrun", "bounds"):
            data = json.loads(original)
            if invalid == "bounds":
                data["parts"][0]["max"] = [1, 2]
            else:
                data["lod"][0]["levels"][0] = [0, 0, 2] if invalid == "forward_reference" else [0, 6, -1]
            data["layout_digest"] = cache._layout_digest(data)
            meta.write_text(json.dumps(data))
            with self.subTest(invalid=invalid), patch.object(cache, "drop_unfit"):
                rebuilt = self.build()
                self.assertNotIsInstance(rebuilt.vertices, np.memmap)
                self.same(cold, rebuilt)
                del rebuilt

    def test_cancel_hash_and_queue_before_save(self):
        with patch.object(cache, "_hash_array", side_effect=LoadCancelled), self.assertRaises(LoadCancelled):
            self.build()
        self.assertIsNone(getattr(cache._local, "opening", None))
        token = LoadToken()

        def cancel(model, check):
            token.cancel()
            return {}

        with (patch.object(model_loading, "_prepare_model", return_value=Model(self.path)),
              patch.object(lod, "build", cancel), patch.object(cache, "save_async") as save,
              self.assertRaises(LoadCancelled)):
            model_loading.prepare_model(self.request, token)
        save.assert_not_called()
        self.assertIsNone(getattr(cache._local, "opening", None))


class NativePreparation(IsolatedStore):
    def setUp(self):
        super().setUp()
        self.path = self.root / "sample.npz"

    def test_alias_and_explicit_metadata_survive_cache_and_retirement(self):
        rows = [dict(name="A", group="Layer", clip=False, bulk=True, feature={"id": 1}),
                dict(name="A", group="Layer", clip=True, bulk=False, feature={"id": 2})]
        native(self.path, rows, c0=POS, c1=NORMAL)
        cold = runtime.prepare_local_model(entry(self.path))
        self.save(cold)
        with patch.object(runtime, "decode_local_npz", side_effect=AssertionError("miss")):
            warm = runtime.prepare_local_model(entry(self.path))
        self.same(cold, warm)
        for model in (cold, warm):
            self.assertEqual(model.source.part_metadata, tuple(rows))
            self.assertEqual([item.clip for item in model.items], [False, True])
            np.testing.assert_array_equal(model.vertices[:, 13:16], np.vstack((NORMAL, NORMAL)))
            self.assertEqual(model._part_sources, [])
        del model, warm

    def test_inline_mapping_change_invalidates_color_cache(self):
        native(self.path, [{"name": "A"}])
        np.savez(self.root / "colors.npz", light=POS, dark=NORMAL)
        mapping = {"parts": [{"name": "A", "array_key": "light"}]}
        request = entry(self.path, colors="colors.npz", color_contract=mapping)
        cold = runtime.prepare_local_model(request)
        self.save(cold)
        mapping["parts"][0]["array_key"] = "dark"
        other = runtime.prepare_local_model(request)
        np.testing.assert_array_equal(other.vertices[:, 13:16], NORMAL)
        self.assertNotEqual(other._prepared_key, cold._prepared_key)

    def test_hook_positions_are_independent_and_shared_mesh_never_consumed(self):
        for shared in (False, True):
            original = POS.copy()
            mesh = Mesh().add(original, FACES, NORMAL)
            mesh._release_after_pack = shared
            parts = [Part("A", "Layer", "#ffffff", mesh, "")] * (2 if shared else 1)

            def provider(name, pos):
                pos[0, 0] += 1
                return None

            micro = SimpleNamespace(runtime_descriptor=True, scale_note="", viewer_vertex_colors=provider)
            result = ProceduralModel(micro, parts=parts)
            self.assertEqual(len(result.parts), len(parts))
            np.testing.assert_array_equal(original, POS)
            self.assertEqual(len(mesh.parts), 1)
            np.testing.assert_array_equal(result.vertices[::3, 0], np.ones(len(parts)))

    def test_bad_broadcast_or_late_color_rejected_before_source_release(self):
        mesh = Mesh().add(POS.copy(), FACES, NORMAL)
        mesh._release_after_pack = True
        part = Part("A", "Layer", "#ffffff", mesh, "")
        for colors in [np.broadcast_to([0., np.nan, .1], (3, 3)), np.zeros((3, 1)),
                       np.array([[.1] * 3, [.2] * 3, [.3, .4, 1.1]])]:
            micro = SimpleNamespace(runtime_descriptor=True, scale_note="",
                                    viewer_vertex_colors=lambda name, pos: colors)
            with self.assertRaisesRegex(ValueError, "vertex colors"):
                ProceduralModel(micro, parts=[part])
            self.assertEqual(len(mesh.parts), 1)

    def test_disposable_rows_and_colors_die_before_next_provider_call(self):
        native(self.path, [{"name": "A"}, {"name": "B"}], c0=NORMAL, c1=POS)
        from app.variants.anatomy_runtime_adapters.runtime import NativeBackend
        original = NativeBackend.procedural
        refs = []

        def observe(backend, micro, parts):
            provider = micro.viewer_vertex_colors

            def colors(name, pos):
                if name == "B":
                    self.assertTrue(all(r() is None for r in refs))
                value = provider(name, pos)
                refs.extend(weakref.ref(a) for a in (*parts[0 if name == "A" else 1].mesh.parts[0], value))
                return value

            micro.viewer_vertex_colors = colors
            return original(backend, micro, parts)

        with patch.object(NativeBackend, "procedural", observe):
            model = runtime.prepare_local_model(entry(self.path))
        self.assertTrue(all(r() is None for r in refs))
        np.testing.assert_array_equal(model.vertices[:, 13:16], np.vstack([NORMAL, POS]))

    def test_reject_malformed_positions_and_repair_wrong_normals(self):
        for bad in [np.zeros((3, 2)), np.zeros((3, 1, 3)), np.full_like(POS, np.inf)]:
            native(self.path, [{}], p0=bad)
            with self.assertRaisesRegex(ValueError, "vertex positions"):
                runtime.prepare_local_model(entry(self.path))
        native(self.path, [{}], p0=np.zeros((3, 1), np.uint16), b0=np.array([[0, 0, 0], [1, 1, 1]]))
        with self.assertRaisesRegex(ValueError, "vertex positions"):
            runtime.prepare_local_model(entry(self.path))
        native(self.path, [{}], n0=np.zeros((1, 3)))
        model = runtime.prepare_local_model(entry(self.path))
        np.testing.assert_array_equal(model.vertices[:, 3:6], NORMAL)
        self.assertTrue(any("regenerated" in w for w in model.runtime_warnings))

    def test_tile_boundary_preserves_normal_broadcast_and_rejects_extra_rows(self):
        micro = SimpleNamespace(runtime_descriptor=True, scale_note="")
        mesh = Mesh().add(POS, FACES, NORMAL[:1])
        part = Part("A", "Layer", "#ffffff", mesh, "")
        with patch("app.viewer.model._PACK_ROWS", 2):
            result = ProceduralModel(micro, parts=[part])
        np.testing.assert_array_equal(result.vertices[:, 3:6], NORMAL)
        part.mesh = Mesh().add(POS, FACES, np.vstack([NORMAL, NORMAL[:1]]))
        with patch("app.viewer.model._PACK_ROWS", 3), self.assertRaises(ValueError):
            ProceduralModel(micro, parts=[part])

    def test_stale_array_between_digest_samples_causes_rebuild(self):
        native(self.path, [{"name": "A"}])
        with (patch.object(cache, "DIGEST_BLOCK", 1), patch.object(cache, "DIGEST_TAIL", 1),
              patch.object(cache, "DIGEST_SAMPLES", 1)):
            cold = runtime.prepare_local_model(entry(self.path))
            target = self.save(cold) / "indices.npy"
            digest = cache.file_digest(target)
            with target.open("r+b") as stream:
                stream.seek(-12, os.SEEK_END)
                stream.write(struct.pack("<I", 1))
            os.utime(target, (1000, 1000))
            self.assertEqual(cache.file_digest(target), digest)
            rebuilt = runtime.prepare_local_model(entry(self.path))
            self.assertNotIsInstance(rebuilt.indices, np.memmap)
            self.same(cold, rebuilt)

    def test_hook_cancellation_propagates_without_retry_or_fallback(self):
        native(self.path, [{"name": "A"}])
        request = entry(self.path)
        request.descriptor.record["static_recipe"] = False
        with (patch("app.variants.anatomy_runtime_adapters.runtime._prepare_hooks",
                    side_effect=LoadCancelled) as hook, self.assertRaises(LoadCancelled)):
            runtime.prepare_local_model(request)
        hook.assert_called_once()

    def test_bad_cache_retry_cancel_keeps_original_and_does_not_touch_timestamp(self):
        native(self.path, [{"name": "A"}])
        request = entry(self.path)
        cold = runtime.prepare_local_model(request)
        folder = self.save(cold)
        meta = folder / "meta.json"
        data = json.loads(meta.read_text())
        data["decode"][0][0] = -1
        meta.write_text(json.dumps(data))
        os.utime(meta, (1000, 1000))
        with patch.object(runtime, "decode_local_npz", side_effect=LoadCancelled), self.assertRaises(LoadCancelled):
            runtime.prepare_local_model(request)
        self.assertEqual(meta.stat().st_mtime, 1000)
        self.assertEqual(json.loads(meta.read_text()), data)
        rebuilt = runtime.prepare_local_model(request)
        self.same(cold, rebuilt)
        self.assertFalse(meta.exists())
        self.save(rebuilt)
        hit = runtime.prepare_local_model(request)
        self.assertIsInstance(hit.vertices, np.memmap)
        self.same(cold, hit)
        del hit


if __name__ == "__main__":
    unittest.main()
