"""Tiny, isolated atlas fixtures. No QApplication, renderer, updater, or user preferences."""
import io
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from app import config
from app.data import Dataset, _read_buffer
from app.dataset_identity import (MANIFEST_NAME, DatasetIdentityError, build_manifest,
                                  read_installed_metadata, read_manifest)
from app.findings import VDTYPE


class AtlasStartupTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.atlas = self.root / "anatomy"
        self.atlas.mkdir()
        self.v = bytes(range(84))
        self.i = np.array([0, 1, 2], dtype="<u4").tobytes()
        (self.atlas / "vertices.bin").write_bytes(self.v)
        (self.atlas / "indices.bin").write_bytes(self.i)
        self.definitions = self.atlas / "definitions.json"
        self.definitions.write_text('{"wiki": "Oesophagus, see https://example.org/Oesophagus"}', encoding="utf-8")
        self.metadata = self.atlas / "anatomy.json"
        bounds = [[0, 0, 0], [1, 1, 1]]
        parts = [
            dict(id=i, name=name, base=name, raw=name, latin="Oesophagus", side="", role=None,
                 system="digestive", subsystem=sub, regions=["thorax"], collections=["Digestive tract"],
                 bbox=bounds, centroid=[0.5, 0.5, 0.5], material=0, i_start=0, i_count=3 if i == 0 else 0)
            for i, (name, sub) in enumerate((("Oesophagus", "Lower"), ("Pharynx", "Upper"), ("Other", None)))
        ]
        nodes = {"group": dict(id="group", name="Digestive tract", children=["s:0", "s:1", "s:2"])}
        nodes.update({f"s:{i}": dict(id=f"s:{i}", sid=i, name=s["name"], parent="group", children=[])
                      for i, s in enumerate(parts)})
        self.meta = dict(attribution=[], scene_bbox=bounds, counts=dict(vertices=3, triangles=1),
                         systems=[dict(key="digestive", name="Digestive", subsystems=[
                             dict(name="Upper", default_visible=True), dict(name="Lower", default_visible=False)])],
                         regions=[dict(key="thorax", name="Thorax")], materials=[dict(name="Base")],
                         structures=parts, tree=dict(roots=["group"], nodes=nodes),
                         landmarks=[dict(name="Oesophageal opening", sid=0)])
        self.metadata.write_text(json.dumps(self.meta), encoding="utf-8")
        content = self.root / "content"
        content.mkdir()
        (content / "descriptions_extra_test.json").write_text(
            '{"Oesophagus": {"description": "The oesophageal wall", "innervation": ["Nerve"]}}',
            encoding="utf-8")

    def add_findings(self):
        directory = self.root / "findings"
        directory.mkdir()
        finding = dict(name="Example", material="Overlay", subsystem="Finding", note="Key",
                       bbox=self.meta["scene_bbox"], centroid=[0, 0, 0], v_start=0, v_count=3, i_start=0, i_count=3)
        (directory / "findings.json").write_text(json.dumps({
            "materials": [dict(name="Overlay", color=[1, 0, 0])], "findings": [finding]}), encoding="utf-8")
        vertices = np.zeros(3, dtype=VDTYPE)
        vertices["pos"] = np.eye(3)
        np.savez(directory / "findings.npz", verts=vertices, tris=np.array([[0, 2, 1]], dtype="<u4"))
        vertices["obj"] = 3
        vertices["mat"] = 1
        return vertices.tobytes(), np.array([3, 5, 4], dtype="<u4").tobytes()

    def test_normalization_identity_indexes_and_independent_lists(self):
        ds = Dataset(self.atlas)
        self.assertIsNone(ds._definitions)
        self.assertEqual(ds.structures[0]["name"], "Esophagus")
        self.assertEqual(ds.structures[0]["latin"], "Oesophagus")
        self.assertEqual(ds.structures[0]["raw"], "Oesophagus")
        self.assertEqual(ds.structures[0]["def"], "extra:Oesophagus")
        self.assertEqual(ds.landmarks[0]["name"], "Esophageal opening")
        self.assertEqual(ds.muscles_by_nerve["Nerve"], [0])
        self.assertEqual(ds.by_name["Esophagus"], [0])
        self.assertEqual(ds.node_structures("group"), [2, 1, 0])
        self.assertEqual(ds.ancestors("s:0"), ["group"])
        self.assertEqual(ds.subsystem_of.tolist(), [1, 0, -1])
        self.assertEqual(ds.subsystem_of.dtype, np.int32)
        self.assertEqual(ds.subsystem_default, [True, False])
        self.assertIs(ds.structures[0]["name"], ds.nodes["s:0"]["name"])
        self.assertIs(ds.structures[0]["regions"][0], ds.structures[1]["regions"][0])
        ds.structures[0]["regions"].clear()
        self.assertEqual(ds.structures[1]["regions"], ["thorax"])
        self.assertEqual(ds.definitions, {"extra:Oesophagus": "The esophageal wall",
                                          "wiki": "Esophagus, see https://example.org/Oesophagus"})

    def test_no_subsystems(self):
        for part in self.meta["structures"]:
            part["subsystem"] = None
        self.metadata.write_text(json.dumps(self.meta), encoding="utf-8")
        ds = Dataset(self.atlas)
        self.assertEqual(ds.subsystems, [])
        self.assertEqual(ds.subsystem_of.tolist(), [-1] * 3)

    def test_final_arrays_include_exact_stamped_and_rebased_findings_without_concatenation(self):
        tail_v, tail_i = self.add_findings()
        ds = Dataset(self.atlas)
        with patch("app.data.np.concatenate", side_effect=AssertionError("second full-size allocation")):
            vertices, indices = ds.load_geometry()
        self.assertEqual(vertices.tobytes(), self.v + tail_v)
        self.assertEqual(indices.tobytes(), self.i + tail_i)
        for array in (vertices, indices):
            self.assertEqual(array.dtype, np.uint8)
            self.assertEqual(array.ndim, 1)
            self.assertTrue(array.flags.owndata and array.flags.c_contiguous and array.flags.writeable)
        vertices[-1] ^= 1
        self.assertEqual(ds.findings.geometry(), (tail_v, tail_i))
        self.assertEqual(ds.load_geometry()[0].tobytes(), self.v + tail_v)

    def test_short_reads_truncation_growth_and_empty_data(self):
        class Short(io.BytesIO):
            name = "tiny.bin"

            def readinto(self, target):
                return super().readinto(target[:2])

        self.assertEqual(_read_buffer(Short(b"abcde"), 5, b"fg").tobytes(), b"abcdefg")
        self.assertEqual(_read_buffer(Short(), 0, b"").tobytes(), b"")
        with self.assertRaisesRegex(ValueError, "truncated"):
            _read_buffer(Short(b"ab"), 3, b"")
        with self.assertRaisesRegex(ValueError, "grew"):
            _read_buffer(Short(b"abc"), 2, b"")

    def test_invalid_files_fail_before_publication(self):
        ds = Dataset(self.atlas)
        for v, i, message in (
                (b"version https://git-lfs.github.com/spec/v1", self.i, "Git LFS"),
                (self.v[:-1], self.i, "vertex stride"), (self.v, self.i[:-1], "index stride"),
                (self.v[:-28], self.i, "vertex count"), (self.v, self.i[:-4], "triangle count"),
                (self.v, self.i[:-4] + (3).to_bytes(4, "little"), "outside")):
            with self.subTest(message=message):
                (self.atlas / "vertices.bin").write_bytes(v)
                (self.atlas / "indices.bin").write_bytes(i)
                with self.assertRaisesRegex(ValueError, message):
                    ds.load_geometry()

    def test_startup_overlaps_window_construction_then_hands_off_once(self):
        ds = Dataset(self.atlas)
        entered = threading.Event()
        release = threading.Event()
        finished = threading.Event()
        original = ds._read_geometry

        def read():
            self.assertIsNot(threading.current_thread(), threading.main_thread())
            entered.set()
            self.assertTrue(release.wait(5))
            result = original()
            finished.set()
            return result

        with patch.object(ds, "_read_geometry", side_effect=read) as loader:
            with ds.prepare_for_display():
                self.assertTrue(entered.wait(5))
                release.set()
            self.assertTrue(finished.is_set())
            self.definitions.unlink()
            self.assertIn("wiki", ds.definitions)
            vertices, indices = ds.load_geometry()
            self.assertEqual((vertices.tobytes(), indices.tobytes()), (self.v, self.i))
            loader.assert_called_once()
            self.assertIsNone(ds._startup_geometry)
        (self.atlas / "vertices.bin").write_bytes(self.v[::-1])
        self.assertEqual(ds.load_geometry()[0].tobytes(), self.v[::-1])

    def test_early_consumer_joins_same_work_and_constructor_abort_drops_prefetch(self):
        ds = Dataset(self.atlas)
        with patch.object(ds, "_read_geometry", wraps=ds._read_geometry) as loader:
            with ds.prepare_for_display():
                self.assertEqual(ds.load_geometry()[0].tobytes(), self.v)
            loader.assert_called_once()
        self.assertIsNone(ds._startup_geometry)
        with self.assertRaisesRegex(RuntimeError, "window error"):
            with ds.prepare_for_display():
                raise RuntimeError("window error")
        self.assertIsNone(ds._startup_geometry)

    def test_geometry_failure_reaches_startup_and_bad_optional_definitions_can_be_retried(self):
        ds = Dataset(self.atlas)
        self.definitions.write_text("bad json", encoding="utf-8")
        (self.atlas / "indices.bin").write_bytes(self.i[:-1])
        with self.assertRaisesRegex(ValueError, "index stride"):
            with ds.prepare_for_display():
                pass
        self.assertIsNone(ds._startup_geometry)
        self.assertIsNone(ds._definitions)
        (self.atlas / "indices.bin").write_bytes(self.i)
        self.definitions.unlink()
        with ds.prepare_for_display():
            pass
        self.assertEqual(ds.load_geometry()[1].tobytes(), self.i)
        self.definitions.write_text('{"key": "Now available"}', encoding="utf-8")
        self.assertEqual(ds.definitions["key"], "Now available")

    def test_installed_metadata_read_once_and_manifest_still_checks_content(self):
        self.add_findings()
        manifest = build_manifest(self.atlas)
        (self.atlas / MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
        original = Path.open
        opens = []

        def track(path, *args, **kwargs):
            if path == self.metadata:
                opens.append(path)
            return original(path, *args, **kwargs)

        with patch.object(config, "FROZEN", True), patch.object(Path, "open", track):
            ds = Dataset(self.atlas)
        self.assertEqual(opens, [self.metadata])
        self.assertEqual(ds._dataset_content_id, manifest["content_id"])
        self.assertEqual(ds.n, 4)
        self.assertEqual(read_manifest(self.atlas, verify_content=True), manifest)
        (self.atlas / "vertices.bin").write_bytes(self.v[::-1])
        with self.assertRaisesRegex(DatasetIdentityError, "vertices.bin"):
            read_manifest(self.atlas, verify_content=True)
        self.assertEqual(read_installed_metadata(self.atlas), (manifest["content_id"], self.meta))
        for path in (self.metadata, self.root / "findings" / "findings.json"):
            raw = path.read_bytes()
            path.write_bytes(raw.replace(b'"', b"'", 1))
            with self.assertRaisesRegex(DatasetIdentityError, path.name):
                read_installed_metadata(self.atlas)
            path.write_bytes(raw)
        (self.atlas / "vertices.bin").write_bytes(self.v[:-1])
        with self.assertRaisesRegex(DatasetIdentityError, "wrong size"):
            read_installed_metadata(self.atlas)


if __name__ == "__main__":
    unittest.main()
