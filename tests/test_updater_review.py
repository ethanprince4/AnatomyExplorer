"""Local upgrade, retry and recovery tests. All fixture executables are plain bytes."""
import os
from pathlib import Path
import shutil
import ssl
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from app import tls, updater as u
from tests.fixture_paths import fixture_root
from tests.test_updater import LocalSource
import update_payload as payload


def bundle(root, version, extra):
    files = {"AnatomyExplorer.exe": b"launcher " + version.encode(),
             "LayeredHuman.exe": b"launcher " + version.encode(),
             "_internal/VERSION": version.encode(), "_internal/data/keep": b"unchanged",
             "_internal/empty": b"", **extra}
    for name, data in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return payload.create_payload(root, root.with_name(root.name + "-packs"), version)


class LocalUpgrade(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = fixture_root(temp.name)
        self.base = self.root / "base"
        self.old = bundle(self.base, "4.0.15", {"_internal/one": b"file", "_internal/two/sub": b"sub"})
        self.target = self.root / "new"
        self.manifest = bundle(self.target, "4.0.16", {"_internal/one/sub": b"sub", "_internal/two": b"file"})
        self.source = LocalSource(self.root / "new-packs")
        self.store = u.UpdateStore(self.base, self.root / "store")
        self.identity = u.manifest_identity(self.manifest)
        self.stage = self.store.versions / (self.identity + ".staging")

    def prepare(self, **kw):
        return self.store.prepare(self.manifest, self.source, **kw)

    def test_upgrade_and_interrupted_stage_both_change_file_kinds(self):
        shutil.copytree(self.base, self.stage)
        (self.stage / "abandoned.tmp").write_bytes(b"part")
        progress = []
        result = self.prepare(progress=progress.append)
        count = len(self.manifest["files"])
        self.assertEqual(progress, [f"Preparing {i}/{count}" for i in range(1, count + 1)])
        self.assertEqual(result["status"], "ready")
        self.assertEqual(self.store.active(), self.base)
        active = self.store.activate()
        self.assertEqual((active / "_internal/two").read_bytes(), b"file")
        self.assertEqual((active / "_internal/one/sub").read_bytes(), b"sub")
        self.assertFalse((active / "abandoned.tmp").exists())
        self.assertFalse((active / "LayeredHuman.exe").samefile(self.base / "LayeredHuman.exe"))
        self.assertEqual(self.store.verify(self.base), self.old)
        self.store.healthy()
        self.store.request_rollback()
        self.assertTrue(self.store.rollback())
        self.assertEqual(self.store.active(), self.base)
        self.assertEqual(u.application_executable(self.store.active()).read_bytes(), b"launcher 4.0.15")

    def test_same_version_stays_current_and_damaged_prior_asset_is_repaired_only_in_new_version(self):
        self.assertEqual(self.store.prepare(self.old, self.source)["status"], "current")
        self.assertEqual(self.source.calls, 0)
        bad = self.base / "_internal/data/keep"
        bad.write_bytes(b"corrupted")
        self.assertEqual(self.prepare()["status"], "ready")
        dest = self.store.activate() / "_internal/data/keep"
        self.assertFalse(bad.samefile(dest))
        self.assertEqual(dest.read_bytes(), b"unchanged")
        self.assertEqual(bad.read_bytes(), b"corrupted")

    def test_partial_resume_rejects_same_size_cache_and_stage_damage(self):
        self.source.fail_at = 2
        with self.assertRaises(OSError):
            self.prepare()
        self.assertNotIn("pending", self.store.state())
        first = self.manifest["files"][0]
        digest = first["chunks"][0]
        cp = self.store.root / "chunks" / digest
        self.assertEqual(u.file_sha(cp), digest)
        for p in (cp, self.stage / first["path"]):
            p.write_bytes(b"?" * first["size"])
        with patch.object(self.source, "chunk", wraps=self.source.chunk) as requests:
            self.assertEqual(self.prepare()["status"], "ready")
        self.assertEqual(requests.call_args_list[0].args[0], self.manifest["blobs"][digest])
        self.assertEqual(self.store.verify(self.store.activate()), self.manifest)
        self.assertFalse(cp.exists())

    def test_tight_space_counts_only_verified_resume_bytes(self):
        # Interrupt after the first executable. The second uses its cached chunk.
        self.source.fail_at = 2
        with self.assertRaises(OSError):
            self.prepare()
        first = self.manifest["files"][0]
        cache = self.store.root / "chunks" / first["chunks"][0]
        saved = cache.read_bytes()
        total = sum(e["size"] for e in self.manifest["files"])
        reserve = 256 * 1024**2
        available = SimpleNamespace(free=reserve + 2 * total - 3 * len(saved))
        # Both identical launchers are already staged. Force one to use the cache.
        (self.stage / "LayeredHuman.exe").unlink()
        with patch.object(u.shutil, "disk_usage", return_value=available):
            cache.write_bytes(b"?" * len(saved))
            with self.assertRaisesRegex(u.UpdateError, "disk space"):
                self.prepare()
            cache.write_bytes(saved)
            self.assertEqual(self.prepare()["status"], "ready")
        self.assertEqual(self.store.verify(self.store.activate()), self.manifest)

    def test_cancel_cached_attempt_before_final_pass(self):
        shutil.copytree(self.target, self.stage)
        changed = []
        def cancel(message):
            if not changed:
                changed.append(message)
                self.store.set_channel("experimental")
        with patch.object(self.store, "verify", wraps=self.store.verify) as verify:
            result = self.prepare(progress=cancel)
        self.assertEqual(result["status"], "cancelled")
        self.assertNotIn("pending", self.store.state())
        self.assertEqual(self.source.calls, 0)
        verify.assert_not_called()
        self.assertEqual(self.store.active(), self.base)

    def test_interrupted_state_replace_preserves_pointer_and_retry_rechecks_completed_bytes(self):
        self.store.healthy()
        saved = self.store.state_file.read_bytes()
        replace = os.replace
        def interrupt(src, dest):
            if dest == self.store.state_file:
                raise PermissionError("fixture")
            return replace(src, dest)
        with patch.object(u.os, "replace", side_effect=interrupt), self.assertRaises(PermissionError):
            self.prepare()
        self.assertEqual(self.store.state_file.read_bytes(), saved)
        self.assertFalse(list(self.store.root.glob("*.tmp")))
        final = self.store.path(self.identity)
        exe = final / "LayeredHuman.exe"
        valid = exe.read_bytes()
        exe.write_bytes(b"?" * len(valid))
        with self.assertRaises(u.UpdateError):
            self.prepare()
        self.assertEqual(self.store.active(), self.base)
        self.assertNotIn("pending", self.store.state())
        exe.write_bytes(valid)
        with patch.object(self.source, "chunk", side_effect=AssertionError):
            self.assertEqual(self.prepare()["downloaded"], 0)
        self.assertEqual(self.store.activate(), final)

    def test_legacy_sidecar_must_match_public_before_activation(self):
        self.prepare()
        dest = self.store.path(self.identity)
        legacy = dest / u.MANIFEST
        original = legacy.read_bytes()
        legacy.write_bytes((self.base / u.MANIFEST).read_bytes())
        with self.assertRaises(u.UpdateError):
            self.store.activate()
        self.assertEqual(self.store.active(), self.base)
        legacy.write_bytes(original)
        self.assertEqual(self.store.activate(), dest)

    def test_rollback_checks_actual_launcher_when_only_legacy_manifest_remains(self):
        self.prepare()
        current = self.store.activate()
        (self.base / u.PUBLIC_MANIFEST).unlink()
        alias = self.base / "LayeredHuman.exe"
        alias.write_bytes(b"unverified file")
        with self.assertRaises(u.UpdateError):
            self.store.rollback()
        self.assertEqual(self.store.active(), current)
        alias.write_bytes((self.base / "AnatomyExplorer.exe").read_bytes())
        self.assertTrue(self.store.rollback())
        self.assertEqual(u.application_executable(self.store.active()).read_bytes(), b"launcher 4.0.15")

    def test_failed_trial_selects_verified_previous_launcher(self):
        self.prepare()
        prior = self.store.activate()
        self.store.healthy()
        newer = bundle(self.root / "later", "4.0.17", {})
        self.store.prepare(newer, LocalSource(self.root / "later-packs"))
        calls = []
        def child(command, env):
            calls.append(Path(command[0]))
            if len(calls) == 2:
                Path(env["AE_READY_FILE"]).write_text("ready")
            return SimpleNamespace(returncode=0 if len(calls) == 2 else 1, poll=lambda: 0)
        with patch.object(u, "store_for", return_value=self.store), patch.object(u.subprocess, "Popen", child):
            self.assertEqual(u.launch_managed([], base=self.base), 0)
        self.assertEqual(calls, [self.store.path(u.manifest_identity(newer)) / "LayeredHuman.exe",
                                 prior / "LayeredHuman.exe"])
        self.assertEqual(self.store.verify(self.store.active()), self.manifest)
        self.assertFalse(self.store.state()["trial"])

    def test_wrong_bytes_from_copy_fallback_cannot_publish_pack(self):
        source = self.root / "base-packs"
        name, = self.old["packs"]
        digest = u.file_sha(source / name)
        def damaged_copy(src, dest, size):
            data = src.read(size)
            dest.write(bytes([data[0] ^ 1]) + data[1:])
        for hashes in (None, {name: digest}):
            with self.subTest(catalog=bool(hashes)):
                out = self.root / str(bool(hashes))
                local = payload.LocalPacks(self.old, source, hashes)
                out.mkdir()
                with patch.object(payload.os, "link", side_effect=OSError), \
                     patch.object(payload.shutil, "copyfileobj", damaged_copy), self.assertRaises(u.UpdateError):
                    local.materialize(name, out)
                self.assertFalse((out / name).exists())
                self.assertEqual(u.file_sha(source / name), digest)
                local.materialize(name, out)
                self.assertEqual(u.file_sha(out / name), digest)

    def test_mac_signature_rejection_prevents_publication(self):
        base = self.root / "original.app"
        updated = self.root / "update.app"
        for app, version in ((base, "4.0.15"), (updated, "4.0.16")):
            (app / "Contents/MacOS").mkdir(parents=True)
            (app / "Contents/Resources").mkdir()
            (app / "Contents/MacOS/AnatomyExplorer").write_bytes(b"fixture")
            (app / "Contents/Resources/VERSION").write_text(version)
        packs = self.root / "mac"
        manifest = payload.create_payload(updated, packs, "4.0.16", "macos-arm64")
        store = u.UpdateStore(base, self.root / "macstore")
        with patch.object(sys, "platform", "darwin"), \
             patch.object(u.subprocess, "run", return_value=SimpleNamespace(returncode=1)) as check, \
             self.assertRaisesRegex(u.UpdateError, "signature"):
            store.prepare(manifest, LocalSource(packs))
        self.assertEqual(check.call_args.args[0][1:-1], ["--verify", "--deep", "--strict"])
        self.assertEqual(store.active(), base)
        self.assertNotIn("pending", store.state())

    def test_offline_tls_policy(self):
        ctx = tls.https_context()
        self.assertTrue(ctx.check_hostname)
        self.assertEqual(ctx.verify_mode, ssl.CERT_REQUIRED)
        self.assertGreaterEqual(ctx.minimum_version, ssl.TLSVersion.TLSv1_2)
        self.assertGreater(ctx.cert_store_stats()["x509_ca"], 0)
        with patch.object(tls.certifi, "where", return_value=str(self.root / "missing.pem")), self.assertRaises(OSError):
            tls.https_context()

    def test_same_offset_and_cached_chunks_survive_interrupted_write(self):
        # Scale chunk boundaries down for this synthetic multi-block file.
        with patch.object(u, "CHUNK_SIZE", 32), patch.object(payload, "CHUNK_SIZE", 32):
            old = self.root / "blocks-old"
            new = self.root / "blocks-new"
            name = "_internal/data/atlas"
            before = b"A" * 32 + b"B" * 32 + b"C" * 32 + b"tail"
            after = b"A" * 32 + b"D" * 32 + b"E" * 32 + b"tail"
            bundle(old, "4.0.15", {name: before})
            manifest = bundle(new, "4.0.16", {name: after})
            store = u.UpdateStore(old, self.root / "block-store")
            source = LocalSource(self.root / "blocks-new-packs")
            middle = manifest["blobs"][u.sha(b"E" * 32)]
            read = source.chunk
            def stop(blob, total):
                if blob == middle:
                    raise OSError("interrupted")
                return read(blob, total)
            with patch.object(source, "chunk", stop), self.assertRaisesRegex(OSError, "interrupted"):
                store.prepare(manifest, source)
            self.assertNotIn("pending", store.state())
            self.assertEqual((old / name).read_bytes(), before)
            with patch.object(source, "chunk", wraps=read) as ranges:
                result = store.prepare(manifest, source)
            ranges.assert_called_once_with(middle, manifest["packs"][middle["pack"]])
            self.assertEqual(result["downloaded"], middle["size"])
            self.assertEqual((store.activate() / name).read_bytes(), after)
            self.assertEqual((old / name).read_bytes(), before)

    def test_full_cache_still_needs_reserve_and_disk_verification(self):
        shutil.copytree(self.target, self.stage)
        with patch.object(u.shutil, "disk_usage", return_value=SimpleNamespace(free=256 * 1024**2 - 1)), \
             self.assertRaisesRegex(u.UpdateError, "disk space"):
            self.prepare()
        real = u.write_manifests
        def changed(stage, manifest):
            real(stage, manifest)
            path = stage / "LayeredHuman.exe"
            path.write_bytes(b"?" * path.stat().st_size)
        with patch.object(u, "write_manifests", changed), self.assertRaisesRegex(u.UpdateError, "integrity"):
            self.prepare()
        self.assertNotIn("pending", self.store.state())
        self.assertEqual(self.store.active(), self.base)

    def test_controller_progress_ready_and_damaged_pending_no_restart(self):
        # Run the real controller's callbacks synchronously without a Qt
        # application, worker thread, live opener or settings backend.
        from app.ui import updates
        source = self.source
        source.latest = Mock(return_value=self.manifest)
        button = Mock()
        dialog = SimpleNamespace(restart_button=button)
        view = SimpleNamespace(busy=False, closed=SimpleNamespace(is_set=lambda: False),
                               worker_generation=0, automatic_timer=Mock(), automatic=Mock(), dialog=dialog,
                               window=Mock(), notify_ready=Mock(), message=Mock(), completed=Mock(),
                               show_message=Mock(), deliver=lambda signal, data: signal.emit(data))
        view.window.qsettings.value.return_value = 0
        view.render_result = lambda result: updates.UpdateController.render_result(view, result)
        def run():
            with patch.object(updates.threading, "Thread") as worker:
                updates.UpdateController.check(view)
                worker.call_args.kwargs["target"]()
            updates.UpdateController.finish(view, view.completed.emit.call_args.args[0])
        with patch.object(updates, "store_for", return_value=self.store), \
             patch.object(updates, "CloudflareSource", return_value=source), \
             patch.object(updates, "isValid", return_value=True):
            run()
            n = len(self.manifest["files"])
            self.assertEqual([c.args[0] for c in view.message.emit.call_args_list[1:]],
                             [f"Preparing {i}/{n}" for i in range(1, n + 1)])
            self.assertEqual(view.result["status"], "ready")
            button.setEnabled.assert_called_with(True)
            self.assertEqual(self.store.active(), self.base)
            run()
            self.assertEqual(view.result["downloaded"], 0)
            view.notify_ready.reset_mock()
            (self.store.path(self.identity) / "LayeredHuman.exe").write_bytes(b"wrong")
            run()
            self.assertEqual(view.result["status"], "error")
            button.setEnabled.assert_called_with(False)
            view.notify_ready.assert_not_called()
            source.latest.assert_called_once()
            self.assertEqual(self.store.active(), self.base)

    def test_mismatched_sidecar_is_not_ready_even_before_first_activation(self):
        write = u.write_manifests
        for name in (u.PUBLIC_MANIFEST, u.MANIFEST):
            def interrupted(stage, manifest):
                write(stage, manifest)
                (stage / name).write_bytes((self.base / name).read_bytes())
            with self.subTest(name=name), patch.object(u, "write_manifests", interrupted), \
                 self.assertRaises(u.UpdateError):
                self.prepare()
            self.assertNotIn("pending", self.store.state())
            self.assertEqual(self.store.active(), self.base)
        self.assertEqual(self.prepare()["status"], "ready")
        self.assertEqual(self.store.verify(self.store.activate()), self.manifest)
