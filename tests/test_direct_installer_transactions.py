"""Offline Windows installer transactions, using only a tiny temporary payload."""
import copy
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest

from app import updater
from tests.fixture_paths import fixture_root

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packaging"))
from update_payload import create_payload

CSC = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
CONTENTS = {
    "LayeredHuman.exe": b"fixture",
    "AnatomyExplorer.exe": b"fixture",
    "_internal/VERSION": b"4.0.15",
    "_internal/empty": b"",
    "_internal/data.txt": b"sample",
    "LICENSE.txt": b"test",
}


def make_fixture(root):
    stage = root / "app.partial"
    (stage / "_internal").mkdir(parents=True)
    for name, data in CONTENTS.items():
        (stage / name).write_bytes(data)
    feed = root / "feed"
    manifest = create_payload(stage, feed, "4.0.15", install_manifest=False)
    packs = {name: {"size": size, "sha256": updater.file_sha(feed / name)}
             for name, size in manifest["packs"].items()}
    (root / "fixture-packs.json").write_text(json.dumps(packs), encoding="utf-8")
    (stage / ".verified").write_text("LayeredHuman.exe\t" + updater.sha(CONTENTS["LayeredHuman.exe"]) + "\n",
                                     encoding="ascii")
    return manifest


class DirectInstallerPayloadTests(unittest.TestCase):
    def test_fixture_matches_both_protocol_one_manifests(self):
        with tempfile.TemporaryDirectory() as directory:
            root = fixture_root(directory)
            manifest = make_fixture(root)
            for name, expected in [(updater.PUBLIC_MANIFEST, manifest),
                                   (updater.MANIFEST, updater.legacy_manifest(manifest))]:
                data = json.loads((root / "feed" / name).read_bytes())
                self.assertEqual(updater.validate_manifest(data), expected)
                self.assertLess(sum(file["size"] for file in data["files"]), 100)


@unittest.skipUnless(sys.platform == "win32" and CSC.is_file(), "requires Windows .NET Framework csc")
class DirectInstallerTransactionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.runner = fixture_root(directory.name) / "Check.exe"
        command = [
            str(CSC), "/nologo", "/target:exe", "/main:DirectInstallerFixture", "/optimize+",
            f"/out:{cls.runner}", f"/win32manifest:{ROOT / 'packaging/windows_installer/app.manifest'}",
            "/r:System.dll", "/r:System.Core.dll", "/r:System.Drawing.dll", "/r:System.Windows.Forms.dll",
            "/r:System.Web.Extensions.dll", str(ROOT / "packaging/direct_installer/DirectInstaller.cs"),
            str(ROOT / "tests/direct_installer_fixture.cs"),
        ]
        subprocess.run(command, cwd=cls.runner.parent, check=True, timeout=45)

    def setUp(self):
        directory = tempfile.TemporaryDirectory(dir=self.runner.parent)
        self.addCleanup(directory.cleanup)
        self.root = fixture_root(directory.name)
        self.stage = self.root / "app.partial"
        self.app = self.root / "app"
        self.manifest = make_fixture(self.root)
        self.public = self.root / "feed" / updater.PUBLIC_MANIFEST

    def run_fixture(self, command, status=0):
        result = subprocess.run([str(self.runner), command], cwd=self.root, capture_output=True,
                                text=True, timeout=15)
        self.assertEqual(result.returncode, status, result.stderr)
        return result

    def test_manifest_limits_and_layout(self):
        self.run_fixture("parse")
        stable = copy.deepcopy(self.manifest)
        del stable["channel"]
        self.public.write_text(json.dumps(stable), encoding="utf-8")
        self.run_fixture("parse")
        for name in ["_internal/con.txt", "_internal/Logs/temp", "_internal/data.txt/child",
                     "_internal/DATA.txt", "Uninstall Layered Human.exe", ".verified"]:
            with self.subTest(name=name):
                manifest = copy.deepcopy(self.manifest)
                manifest["files"].append(dict(manifest["files"][0], path=name))
                self.public.write_text(json.dumps(manifest), encoding="utf-8")
                self.run_fixture("parse", 2)
        for field in ("offset", "raw_size", "size"):
            with self.subTest(field=field):
                manifest = copy.deepcopy(self.manifest)
                blob = next(iter(manifest["blobs"].values()))
                blob[field] = 2**63 - 1 if field == "offset" else 2**32 + blob[field]
                self.public.write_text(json.dumps(manifest), encoding="utf-8")
                self.run_fixture("parse", 2)

    def test_new_stage_creates_only_marker_and_queues_every_file(self):
        self.stage.rename(self.root / "unused")
        pending = self.run_fixture("pending").stdout.splitlines()
        self.assertEqual(pending[0], "0")
        self.assertCountEqual(pending[1:], CONTENTS)
        self.assertEqual(list(self.stage.iterdir()), [self.stage / ".verified"])

    def test_resume_rechecks_bytes_and_reuses_files_missing_from_old_log(self):
        (self.stage / "LayeredHuman.exe").write_bytes(b"changed")
        pending = self.run_fixture("pending").stdout.splitlines()
        verified = sum(map(len, CONTENTS.values())) - len(CONTENTS["LayeredHuman.exe"])
        self.assertEqual(pending, [str(verified), "LayeredHuman.exe"])

    def test_unrelated_partial_is_left_alone(self):
        (self.stage / ".verified").unlink()
        self.run_fixture("pending", 2)
        self.assertFalse((self.stage / ".verified").exists())
        self.assertEqual((self.stage / "LICENSE.txt").read_bytes(), CONTENTS["LICENSE.txt"])

    def test_linked_directory_is_refused_before_reuse(self):
        import _winapi

        sibling = self.root / "sibling"
        sibling.mkdir()
        link = self.stage / "linked"
        _winapi.CreateJunction(str(sibling), str(link))
        self.addCleanup(link.rmdir)
        self.run_fixture("pending", 2)
        self.assertEqual(list(sibling.iterdir()), [])

    def test_file_failure_preserves_old_bytes_and_removes_temp(self):
        path = self.stage / "_internal/empty"
        path.write_bytes(b"previous")
        initial = set(self.stage.rglob("*"))
        damaged = copy.deepcopy(self.manifest)
        next(e for e in damaged["files"] if e["path"] == "_internal/empty")["sha256"] = "0" * 64
        self.public.write_text(json.dumps(damaged), encoding="utf-8")
        self.run_fixture("empty", 2)
        self.assertEqual(path.read_bytes(), b"previous")
        self.assertEqual(set(self.stage.rglob("*")), initial)
        self.public.write_text(json.dumps(self.manifest), encoding="utf-8")
        self.run_fixture("empty")
        self.assertEqual(path.read_bytes(), b"")
        self.assertEqual(set(self.stage.rglob("*")), initial)

    def test_cancel_then_finish_keeps_aliases_and_prunes_old_artifacts(self):
        (self.stage / "stale.download").write_bytes(b"partial")
        self.run_fixture("cancel", 2)
        self.assertFalse(self.app.exists())
        self.assertTrue((self.stage / ".verified").exists())
        self.run_fixture("finish")
        self.assertFalse(self.stage.exists())
        self.assertEqual((self.app / updater.PUBLIC_MANIFEST).read_bytes(), self.public.read_bytes())
        self.assertEqual(json.loads((self.app / updater.MANIFEST).read_bytes()), updater.legacy_manifest(self.manifest))
        for name in ["AnatomyExplorer.exe", updater.MANIFEST]:
            self.assertTrue((self.app / name).stat().st_file_attributes & stat.FILE_ATTRIBUTE_HIDDEN)
        self.assertTrue((self.app / "Uninstall Layered Human.exe").is_file())
        self.assertFalse((self.app / ".verified").exists())
        self.assertFalse((self.app / "stale.download").exists())

    def prepare_replacement(self):
        self.app.mkdir()
        (self.app / updater.MANIFEST).write_bytes(b"{}")
        (self.app / "AnatomyExplorer.exe").write_bytes(b"previous")
        unrelated = self.root / "app.old"
        unrelated.mkdir()
        (unrelated / "keep").write_bytes(b"unrelated")
        return unrelated / "keep"

    def test_success_only_retires_this_attempts_backup(self):
        keep = self.prepare_replacement()
        self.run_fixture("replace")
        self.assertEqual((self.app / "AnatomyExplorer.exe").read_bytes(), CONTENTS["AnatomyExplorer.exe"])
        self.assertEqual(keep.read_bytes(), b"unrelated")
        self.assertEqual(list(self.root.glob("LH-old-*")), [])

    def test_failed_promotion_restores_legacy_installation(self):
        keep = self.prepare_replacement()
        result = self.run_fixture("rollback", 3)
        self.assertIn("Fixture promotion failure", result.stderr)
        self.assertEqual((self.app / "AnatomyExplorer.exe").read_bytes(), b"previous")
        self.assertTrue(self.stage.is_dir())
        self.assertEqual(keep.read_bytes(), b"unrelated")
        self.assertEqual(list(self.root.glob("LH-old-*")), [])

    def test_blocked_rollback_preserves_and_reports_backup(self):
        keep = self.prepare_replacement()
        result = self.run_fixture("blocked", 2)
        backup, = self.root.glob("LH-old-*")
        self.assertIn(backup.name, result.stderr)
        self.assertEqual((backup / "AnatomyExplorer.exe").read_bytes(), b"previous")
        self.assertTrue(self.stage.is_dir())
        self.assertEqual(keep.read_bytes(), b"unrelated")
