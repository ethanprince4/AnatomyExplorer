"""Storage regression tests using tiny, disposable sources and no live release."""
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packaging"))
import compact_windows_bundle as compact
import model_library_seed as seed
from app.updater import MANIFEST, PUBLIC_MANIFEST, UpdateError
from update_payload import create_payload


class StorageTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.source = self.root / "source"
        self.output = self.root / "new"
        self.source.mkdir()

    def write(self, name, content):
        path = self.source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return path

    def library(self):
        post = {"path": "organ/body.npz", "companions": {
            "viewer": "organ/guide_pre_refine.json", "colors": "organ/colors.npz"}}
        models = {"organ": {"variants": {"pre": "pre.npz", "post": post}}}
        self.write("library.json", json.dumps({"models": models}).encode())
        for name in ("organ/body.npz", "organ/colors.npz", "organ/guide_pre_refine.json",
                     "pre.npz", "preferences.json"):
            self.write(name, name.encode())

    @staticmethod
    def inventory(files):
        return {(Path(dest) / Path(src).name).as_posix(): Path(src).read_bytes() for src, dest in files}

    def test_direct_collection_has_same_inventory_and_only_stages_renames(self):
        self.library()
        isolated = seed.seed_files(self.source, self.root / "old")
        with patch.object(seed.shutil, "copy2", wraps=shutil.copy2) as copy:
            files = seed.seed_files(self.source, self.root / "new", direct_assets=True)
        self.assertEqual(copy.call_count, 1)
        self.assertEqual(self.inventory(files), self.inventory(isolated))
        staged = {p.name for p in self.output.rglob("*") if p.is_file()}
        self.assertEqual(staged, {"library.json", "guide.json"})
        self.assertEqual({Path(p).name for p, _ in files if Path(p).is_relative_to(self.source)},
                         {"body.npz", "colors.npz"})
        self.assertEqual(len(files), 4)
        with self.assertRaisesRegex(ValueError, "outside"):
            seed.seed_files(self.source, self.source / "stage", direct_assets=True)

    def test_direct_ci_deferral_preserves_renames_and_companions(self):
        self.library()
        files = seed.seed_files(self.source, self.root / "stage", direct_assets=True, link_assets=True)
        seed.install_seed_files(files, self.output)
        frozen = self.output / "data/local_model_library/organ"
        self.assertTrue(os.path.samefile(frozen / "body.npz", self.source / "organ/body.npz"))
        self.assertEqual((frozen / "guide.json").read_bytes(), b"organ/guide_pre_refine.json")
        self.assertEqual((frozen / "colors.npz").read_bytes(), b"organ/colors.npz")

    def test_portable_export_copies_each_selected_asset_once_and_is_independent(self):
        self.library()
        with patch.object(seed.shutil, "copy2", wraps=shutil.copy2) as copy:
            seed.export_post_library(self.source, self.output)
        self.assertEqual(copy.call_count, 3)
        self.assertTrue(all(Path(call.args[1]).is_relative_to(self.output) for call in copy.call_args_list))
        (self.output / "organ/body.npz").write_bytes(b"other")
        self.assertEqual((self.source / "organ/body.npz").read_bytes(), b"organ/body.npz")
        self.assertFalse((self.output / "preferences.json").exists())

    def test_no_collisions_with_generated_metadata_or_renamed_companions(self):
        self.library()
        for name in ("library.json", "organ/guide.json"):
            if name != "library.json":
                self.write(name, b"other")
            data = json.loads((self.source / "library.json").read_bytes())
            data["models"]["organ"]["variants"]["post"]["companions"]["other"] = name
            self.write("library.json", json.dumps(data).encode())
            with self.assertRaisesRegex(ValueError, "conflicting"):
                seed.seed_files(self.source, self.output, direct_assets=True)
            self.assertFalse(self.output.exists())

    def bundle(self):
        self.write("LayeredHuman.exe", b"launcher")
        self.write("AnatomyExplorer.exe", b"launcher")
        self.write("_internal/VERSION", b"4.0.15")
        self.write("_internal/data/local_model_library/organ.npz", b"already deflated")
        self.write("_internal/data/anatomy/indices.bin", b"index data")
        create_payload(self.source, self.root / "packs", "4.0.15")

    def test_compact_scope(self):
        for path, expected in (("_internal/data/local_model_library/model.glb", True),
                               ("_internal/data/local_model_library/model.npz", False),
                               ("_internal/data/anatomy/indices.bin", False),
                               ("_internal/PySide6/lib.dll", False), ("LayeredHuman.exe", False)):
            self.assertEqual(compact._eligible({"path": path, "size": 2 << 20}, False), expected)

    def test_compact_fallback_is_complete_independent_and_byte_exact(self):
        self.bundle()
        with patch.object(compact, "_compact_copy", return_value={"status": "unsupported"}) as attempt:
            report = compact.stage_bundle(self.source, self.output, include_atlas=True)
        attempt.assert_called_once_with(self.output / "_internal/data/anatomy/indices.bin")
        self.assertEqual(report["measured_stream_savings"], 0)
        self.assertEqual(report["verified_files"], 5)
        self.assertEqual(report["manifest_files"], 2)
        self.assertEqual(report["logical_bytes"], sum(p.stat().st_size for p in self.source.rglob("*") if p.is_file()))
        for p in self.source.rglob("*"):
            if p.is_file():
                copy = self.output / p.relative_to(self.source)
                self.assertEqual(copy.read_bytes(), p.read_bytes())
                self.assertFalse(os.path.samefile(p, copy))
        with self.assertRaises(FileExistsError):
            compact.stage_bundle(self.source, self.output)
        with self.assertRaises(ValueError):
            compact.stage_bundle(self.source, self.source / "child")

    def test_corruption_never_publishes_manifest_or_edits_source(self):
        self.bundle()
        def corrupt(path):
            path.write_bytes(b"wrong data")
            return {"status": "compressed"}
        with patch.object(compact, "_compact_copy", side_effect=corrupt):
            with self.assertRaisesRegex(UpdateError, "integrity"):
                compact.stage_bundle(self.source, self.output, include_atlas=True)
        self.assertEqual((self.source / "_internal/data/anatomy/indices.bin").read_bytes(), b"index data")
        for name in (MANIFEST, PUBLIC_MANIFEST):
            self.assertFalse((self.output / name).exists())

    def test_manifest_disagreement_and_unlisted_files_fail_before_copy(self):
        self.bundle()
        legacy = (self.source / MANIFEST).read_bytes()
        self.write(MANIFEST, b"{}")
        with self.assertRaisesRegex(UpdateError, "disagree"):
            compact.stage_bundle(self.source, self.output)
        self.write(MANIFEST, legacy)
        self.write("_internal/extra.txt", b"unlisted")
        with self.assertRaisesRegex(UpdateError, "Unexpected"):
            compact.stage_bundle(self.source, self.output)
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
