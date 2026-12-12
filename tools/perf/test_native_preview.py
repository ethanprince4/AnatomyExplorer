"""Small file/launcher tests only. No imported GUI, app, PyInstaller or GPU."""
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if __package__:
    from . import native_preview as build, preview_launcher as launch
else:
    import native_preview as build
    import preview_launcher as launch


class PreviewTest(unittest.TestCase):
    def setUp(self):
        build.LAB.mkdir(parents=True, exist_ok=True)
        directory = tempfile.TemporaryDirectory(dir=build.LAB)
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()

    def test_only_preview_arguments(self):
        self.assertEqual(launch.profile_path(self.root, []), self.root / "profile")
        token = "deafbeef00112233"
        self.assertEqual(launch.profile_path(self.root, ["--preview-smoke", token]),
                         self.root / "smoke" / token)
        for args in (["--ae-managed"], ["--ae-restart-helper"], ["--script", "quit"],
                     ["--preview-smoke", "../live"], ["--preview-smoke", token, "extra"]):
            with self.assertRaises(ValueError):
                launch.profile_path(self.root, args)

    def test_label_is_one_new_child(self):
        with patch.object(build, "LAB", self.root):
            for label in ("", "../live", "a/b", "C:\\live", "con", "."):
                with self.assertRaises(ValueError):
                    build.destination(label)
            with self.assertRaises(ValueError):
                build.build(build.destination("Source"))
            job = build.destination("cut-1")
            job.mkdir()
            with self.assertRaises(FileExistsError):
                build.build(job)

    def test_launch_environment_and_cache_writes(self):
        inherited = dict.fromkeys(("AE_INSTALL_BASE", "AE_READY_FILE", "AE_LOCAL_MODEL_LIBRARY",
                                   "AE_TEST_SETTINGS_DIR", "AE_MODEL_VARIANTS_DIR", "AE_DATASET_READY_FILE",
                                   "ANATOMY_CAMERA_FEED", "ANATOMY_PAGE_CACHE", "ANATOMY_CLUSTER_CACHE",
                                   "ANATOMY_PREPARED_CACHE"), "outside")
        profile = self.root / "profile"
        with patch.dict(os.environ, inherited, clear=True), patch.object(tempfile, "tempdir", None):
            launch.isolate(profile)
            self.assertFalse(inherited.keys() & os.environ.keys())
            for key in ("LOCALAPPDATA", "APPDATA", "USERPROFILE", "HOME", "TEMP", "TMP", "TMPDIR"):
                self.assertTrue(Path(os.environ[key]).is_relative_to(profile))
            self.assertEqual(Path(tempfile.gettempdir()), profile / "tmp")
            config = SimpleNamespace(ROOT=self.root, FROZEN=False, _user_base=lambda: profile / "local")
            with self.assertRaises(FileNotFoundError):
                launch.configure_paths(config, profile)
            seed = self.root / "data/local_model_library/library.json"
            seed.parent.mkdir(parents=True)
            seed.write_text("{}")
            launch.configure_paths(config, profile)
            data = self.root / "data/anatomy/samples.npz"
            reads, write = config.cache_candidates(data)
            self.assertEqual(reads, [write, data])
            for path in (config.USER_BASE, config.USER_DIR, config.LOG_DIR, write):
                self.assertTrue(path.is_relative_to(profile))
            config.FROZEN = True
            config.USER_DIR = self.root / "outside"
            with self.assertRaises(RuntimeError):
                launch.configure_paths(config, profile)

    def test_real_spec_can_be_redirected_without_execution(self):
        original = build.SPEC.read_text("utf-8")
        private = build.preview_spec(original, self.root)
        compile(private, "<private-preview-spec>", "exec")
        self.assertIn(repr(str(self.root / "stage")), private)
        self.assertIn(repr(str(build.LAUNCHER)), private)
        self.assertNotIn('ROOT / "packaging" / "launcher.py"', private)
        self.assertNotIn('ROOT / "packaging" / "build"', private)
        self.assertEqual(private.count('name="LayeredHumanPreview"'), 2)
        with self.assertRaises(ValueError):
            build.preview_spec(original.replace("launcher.py", "different.py"), self.root)

    def test_fixture_inventory_and_lfs(self):
        with patch.object(build, "ROOT", self.root):
            app = self.root / "app"
            app.mkdir()
            (app / "__init__.py").write_text("")
            asset = self.root / "file.npz"
            files = [(str(asset), "data/mini")]
            asset.write_text("version https://git-lfs.github.com/spec/v1\n")
            with self.assertRaises(ValueError):
                build.preview_inputs(files, self.root)
            asset.write_bytes(b"test fixture")
            self.assertEqual(build.preview_inputs(files, self.root), files)
            inventory = json.loads((self.root / "preview-inputs.json").read_text())
            self.assertEqual(set(inventory), {"app/__init__.py", "data/mini/file.npz"})
            self.assertEqual(inventory["data/mini/file.npz"], build.digest(asset))
            with self.assertRaises(ValueError):
                build.preview_inputs(files + files, self.root)

    def test_smoke_checks_only_fresh_evidence_and_rejects_updater_state(self):
        job = self.root / "source"

        def fake_start(command, **kwargs):
            self.assertEqual(command[3], str(build.LAUNCHER))
            self.assertEqual(kwargs["timeout"], 90)
            profile = launch.profile_path(job, command[4:])
            profile.mkdir(parents=True, exist_ok=False)
            ini = profile / "test.ini"
            for name in (ini, profile / "atlas.png", profile / "orbit.png"):
                name.write_bytes(b"fixture")
            report = dict(executable=command[0], frozen=False, settings=str(ini), user_dir=str(profile / "user"))
            (profile / "render.json").write_text(json.dumps(report))
            if with_updates:
                (profile / "local/AnatomyExplorer/updates").mkdir(parents=True)

        with patch.object(build.subprocess, "run", side_effect=fake_start), patch("builtins.print"):
            with_updates = False
            build.smoke(job)
            with_updates = True
            with self.assertRaises(RuntimeError):
                build.smoke(job)
        self.assertEqual(len(list((job / "smoke").iterdir())), 2)


if __name__ == "__main__":
    unittest.main()
