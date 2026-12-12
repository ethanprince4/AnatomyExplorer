"""Tiny, offline protocol-1 fixtures. No installed application or remote service."""
import copy
import io
import json
import os
import ssl
import tempfile
import unittest
import urllib.request
from email.message import Message
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from app import tls, updater as u
from tests.fixture_paths import fixture_root
from tests.test_updater_channels import package
from tests.test_updater import LocalSource, create_payload
import update_payload as payload


class LocalFixture(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = fixture_root(temporary.name)
        self.base = self.root / "base"
        package(self.base, "4.0.13")
        self.manifest, self.source = package(self.root / "candidate", "4.0.14")
        self.store = u.UpdateStore(self.base, self.root / "store")


class MetadataTests(LocalFixture):
    def test_device_aliases_controls_and_invalid_unicode(self):
        for name in ("COM¹.bin", "lpt² .txt", "CONIN$", "conout$.log", "aux .file", "\ud800", "bad\x00name"):
            with self.subTest(name=name), self.assertRaises(u.UpdateError):
                u.safe_path("_internal/" + name)
        for name in ("content.py", "computer.txt", "auxiliary", "com10.txt", "model_¹.npz"):
            self.assertEqual(u.safe_path("_internal/" + name), "_internal/" + name)

    def test_malformed_fields_are_protocol_errors(self):
        for field, value in (("version", "1.2." + "3" * 130), ("platform", []), ("packs", {42: 1}),
                             ("blobs", {None: {}}), ("files", [{"path": "_internal/file"}])):
            with self.subTest(field=field), self.assertRaises(u.UpdateError):
                u.validate_manifest(dict(self.manifest, **{field: value}))
        next(iter(self.manifest["blobs"].values()))["pack"] = []
        with self.assertRaises(u.UpdateError):
            u.validate_manifest(self.manifest)

    def test_file_directory_collisions_in_either_order_and_implicit_directory_limit(self):
        child = dict(self.manifest["files"][0], path="_internal/DATA/MODEL.BIN/resource")
        for order in ([child] + self.manifest["files"], self.manifest["files"] + [child]):
            with self.assertRaises(u.UpdateError):
                u.validate_manifest(dict(self.manifest, files=order))
        with patch.object(u, "MAX_STAGE_ENTRIES", 6), self.assertRaisesRegex(u.UpdateError, "entry limit"):
            u.validate_manifest(self.manifest)

    def test_transfer_cap_precedes_store_creation(self):
        with patch.object(u, "MAX_TRANSFER", 1), self.assertRaisesRegex(u.UpdateError, "transfer"):
            self.store.prepare(self.manifest, self.source)
        self.assertFalse(self.store.root.exists())
        self.assertEqual(self.source.bytes, 0)

    def test_actual_file_read_has_a_limit_even_when_size_changes(self):
        path = Mock()
        path.lstat.return_value = (self.base / "_internal/VERSION").lstat()
        stream = io.BytesIO(b"4.0.13 plus unexpected content")
        path.open.return_value = stream
        with patch.object(stream, "read", wraps=stream.read) as read, self.assertRaises(u.UpdateError):
            u.read_update_file(path, 128)
        read.assert_called_once_with(7)

    def test_duplicate_json_rejected_without_legacy_fallback(self):
        public = self.base / u.PUBLIC_MANIFEST
        raw = (self.base / u.MANIFEST).read_bytes()
        public.write_bytes(b'{"schema":1,' + raw[1:])
        for read in (lambda: u.read_manifest(self.base), lambda: payload.load_manifest(public)):
            with self.assertRaisesRegex(u.UpdateError, "Duplicate"):
                read()
        with self.assertRaises(u.UpdateError):
            u._update_json(b'{"schema":NaN}')

    def test_stored_mac_manifest_is_mandatory_for_private_versions(self):
        app = self.root / "4.0.14-0123456789abcdef" / u.LEGACY_MAC_BUNDLE
        (app / "Contents/Resources").mkdir(parents=True)
        (app / "Contents/Resources/VERSION").write_text("4.0.14")
        with patch.object(u, "local_inventory") as local:
            for read in (u.read_manifest, u.installed_metadata):
                with self.assertRaises(FileNotFoundError):
                    read(app)
            local.assert_not_called()


class TransportTests(unittest.TestCase):
    def test_https_requires_ca_roots_in_addition_to_verified_context(self):
        with patch.object(tls.ssl, "SSLContext") as factory:
            context = factory.return_value
            context.verify_mode, context.check_hostname = ssl.CERT_REQUIRED, True
            context.cert_store_stats.return_value = {"x509_ca": 0}
            with self.assertRaisesRegex(RuntimeError, "nonempty"):
                tls.https_context()

    def test_redirects_keep_location_policy_without_draining_body(self):
        for handler, url in ((u.SafeRedirect(), u.API),
                             (u.CloudflareRedirect(), u.CLOUDFLARE_ORIGIN + "/updates/channels/stable.json")):
            request = urllib.request.Request(url)
            request.timeout = 30
            handler.parent = Mock()
            response = Mock()
            headers = Message()
            headers["Location"] = url
            handler.http_error_307(request, response, 307, "redirect", headers)
            response.read.assert_not_called()
            response.close.assert_called_once()
            self.assertEqual(handler.parent.open.call_args.args[0].full_url, url)

    def test_oversize_duplicate_or_inconsistent_length_rejected(self):
        for lengths in (("27",), ("3", "3"), ("3, 4",), ("-1",)):
            headers = Message()
            for length in lengths:
                headers["Content-Length"] = length
            response = SimpleNamespace(status=200, headers=headers, read=Mock())
            with self.subTest(lengths=lengths), self.assertRaises(u.UpdateError):
                u._read_response(response, 5, None)
            response.read.assert_not_called()
        response = SimpleNamespace(status=200, headers={"Content-Length": "5"}, read=Mock(return_value=b"xyz"))
        with self.assertRaisesRegex(u.UpdateError, "Interrupted"):
            u._read_response(response, 5, None)
        response.read.assert_called_once_with(6)

    def test_inflate_refuses_unbounded_sizes_before_decompression(self):
        with patch.object(u.zlib, "decompressobj") as inflate:
            for size in (True, 0, -1, u.CHUNK_SIZE + 1):
                with self.subTest(size=size), self.assertRaises(u.UpdateError):
                    u.unpack_chunk(b"small", size, "0" * 64)
            inflate.assert_not_called()

    def test_bridge_and_cloudflare_only_request_attested_ranges(self):
        with patch.object(tls, "https_context"), patch.object(urllib.request, "build_opener"):
            sources = (u.GitHubSource(), u.CloudflareSource())
        for source in sources:
            with patch.object(source, "read") as read:
                blob = {"offset": 2, "size": 3, "pack": "pack"}
                source._bind_packs({"packs": {"pack": 10}, "blobs": {"sample": blob}}, {"pack": "fixture"})
                for change in ({"offset": 1}, {"size": 4}, {"pack": []}):
                    with self.assertRaises(u.UpdateError):
                        source.chunk(dict(blob, **change), 10)
                read.assert_not_called()
                read.return_value = b"xyz"
                self.assertEqual(source.chunk(blob, 10), b"xyz")
                read.assert_called_once_with("fixture", 3, {"Range": "bytes=2-4"}, "bytes 2-4/10")
                read.return_value = b"invalid"
                with self.assertRaises(u.UpdateError):
                    source.latest()
                self.assertEqual(source.urls, {})
                with self.assertRaises(u.UpdateError):
                    source.chunk(blob, 10)

    def test_invalid_bridge_origins_produce_protocol_errors(self):
        for url in ("https://@github.com/x", "https://github.com:/x", "https://github.com:bad/x",
                    "https://github.com:443/x#other", "\nhttps://github.com/", None):
            with self.subTest(url=url), self.assertRaises(u.UpdateError):
                u.trusted_url(url)


class StageTests(LocalFixture):
    def test_previous_file_can_become_a_directory(self):
        entry = next(e for e in self.manifest["files"] if e["path"] == "_internal/data/model.bin")
        previous = self.base / entry["path"]
        expected = previous.read_bytes()
        entry["path"] += "/part.bin"
        prior = self.base / entry["path"]
        lstat = Path.lstat

        def posix_lstat(path):
            if path == prior:
                raise NotADirectoryError(str(prior))
            return lstat(path)

        with patch.object(Path, "lstat", posix_lstat):
            self.assertEqual(self.store.prepare(self.manifest, self.source)["status"], "ready")
        self.assertEqual((self.store.activate() / entry["path"]).read_bytes(), expected)
        self.assertEqual(previous.read_bytes(), expected)

    def test_changed_manifest_and_extra_files_never_activate(self):
        self.store.prepare(self.manifest, self.source)
        pending = self.store.path(self.store.state()["pending"])
        u.atomic_json(pending / u.PUBLIC_MANIFEST, dict(self.manifest, changed=True))
        with self.assertRaisesRegex(u.UpdateError, "prepared version"):
            self.store.activate()
        u.atomic_json(pending / u.PUBLIC_MANIFEST, self.manifest)
        (pending / "LayeredHuman.exe").write_bytes(b"unlisted alias")
        with self.assertRaisesRegex(u.UpdateError, "Unexpected file"):
            self.store.activate()
        self.assertEqual(self.store.active(), self.base)
        self.assertNotIn("trial", self.store.state())

    def test_retry_after_state_write_failure_reverifies_without_restaging(self):
        def fail_publication(path, value):
            if path == self.store.state_file:
                raise PermissionError("state unavailable")
            return original(path, value)

        original = u.atomic_json
        with patch.object(u, "atomic_json", side_effect=fail_publication), self.assertRaises(PermissionError):
            self.store.prepare(self.manifest, self.source)
        self.assertFalse(self.store.state().get("pending"))
        with patch.object(self.source, "chunk") as chunk, patch.object(u.shutil, "disk_usage") as disk, \
                patch.object(self.store, "verify", wraps=self.store.verify) as verify:
            result = self.store.prepare(self.manifest, self.source)
        self.assertEqual(result["status"], "ready")
        self.assertEqual(result["downloaded"], 0)
        self.assertEqual(result["reused"], sum(e["size"] for e in self.manifest["files"]))
        verify.assert_called_once()
        chunk.assert_not_called()
        disk.assert_not_called()
        self.assertNotEqual(self.store.activate(), self.base)

    def test_reconstructed_file_has_one_final_disk_hash_and_still_checks_whole_file(self):
        with patch.object(u, "file_sha", wraps=u.file_sha) as hashed:
            self.store.prepare(self.manifest, self.source)
        reads = [c.args[0] for c in hashed.call_args_list
                 if c.args[0].name == "AnatomyExplorer.exe" and c.args[0].is_relative_to(self.store.versions)]
        self.assertEqual(len(reads), 1)
        changed = copy.deepcopy(self.manifest)
        changed["files"][0]["sha256"] = "0" * 64
        new_store = u.UpdateStore(self.base, self.root / "second")
        with self.assertRaisesRegex(u.UpdateError, "Completed file failed"):
            new_store.prepare(changed, self.source)
        self.assertNotIn("pending", new_store.state())

    def test_policy_change_stops_before_second_request(self):
        self.source.callback = lambda: self.store.set_channel("experimental")
        with patch.object(self.source, "chunk", wraps=self.source.chunk) as request:
            result = self.store.prepare(self.manifest, self.source)
        self.assertEqual(result["status"], "cancelled")
        self.assertEqual(request.call_count, 1)
        self.assertIsNone(self.store.state().get("pending"))
        self.assertEqual(self.store.active(), self.base)

    def test_abandoned_cache_part_cannot_modify_another_file(self):
        cache = self.store.root / "chunks"
        cache.mkdir(parents=True)
        sentinel = self.root / "other"
        sentinel.write_bytes(b"preserved")
        digest = self.manifest["files"][0]["chunks"][0]
        os.link(sentinel, cache / (digest + ".part"))
        unrelated = cache / "unrelated" / "notes.txt"
        unrelated.parent.mkdir()
        unrelated.write_text("untouched")
        self.store.prepare(self.manifest, self.source)
        self.assertEqual(sentinel.read_bytes(), b"preserved")
        self.assertEqual(unrelated.read_text(), "untouched")

    def test_corrupt_state_does_not_erase_recovery_versions(self):
        self.store.prepare(self.manifest, self.source)
        pending = self.store.path(self.store.state()["pending"])
        for raw in (b"bad", b'{"trial":"yes"}', b'{"current":null,"current":null}', b" " * (u.MAX_STATE + 1)):
            self.store.state_file.write_bytes(raw)
            self.assertEqual(self.store.active(), self.base)
            self.store.cleanup()
            with self.assertRaises(u.UpdateError):
                self.store.healthy()
            self.assertTrue(pending.is_dir())
            self.assertEqual(self.store.state_file.read_bytes(), raw)

    def test_reparse_points_are_not_traversed_even_if_reported_as_directories(self):
        self.store.versions.mkdir(parents=True)
        info = self.store.versions.lstat()
        junction = SimpleNamespace(st_mode=info.st_mode, st_file_attributes=0x400)
        real = u._lstat
        with patch.object(u, "_lstat", side_effect=lambda p: junction if p == self.store.versions else real(p)):
            with self.assertRaisesRegex(u.UpdateError, "storage"):
                self.store.prepare(self.manifest, self.source)
            self.store.cleanup()
        self.assertEqual(self.source.bytes, 0)
        self.assertEqual(list(self.store.versions.iterdir()), [])

    def test_damaged_previous_requires_verified_original_for_recovery(self):
        self.store.prepare(self.manifest, self.source)
        previous = self.store.activate()
        self.store.healthy()
        newer, source = package(self.root / "new", "4.0.15")
        self.store.prepare(newer, source)
        current = self.store.activate()
        (previous / "AnatomyExplorer.exe").write_bytes(b"corrupt")
        original = self.base / "AnatomyExplorer.exe"
        valid = original.read_bytes()
        original.write_bytes(b"corrupt")
        state = self.store.state()
        with self.assertRaises(u.UpdateError):
            self.store.rollback()
        self.assertEqual(self.store.state(), state)
        self.assertEqual(self.store.active(), current)
        original.write_bytes(valid)
        self.assertTrue(self.store.rollback())
        self.assertEqual(self.store.active(), self.base)
        self.assertEqual(self.store.state()["failed"], state["current"])

    def test_mac_copy_is_cancelled_if_rollback_arrives_before_swap(self):
        base, next_app = self.root / "Applications/Example.app", self.root / "new/Example.app"
        for bundle, version in ((base, "4.0.12"), (next_app, "4.0.13")):
            (bundle / "Contents/MacOS").mkdir(parents=True)
            (bundle / "Contents/Resources").mkdir()
            (bundle / "Contents/MacOS/AnatomyExplorer").write_bytes(b"fixture")
            (bundle / "Contents/Resources/VERSION").write_text(version)
        store = u.UpdateStore(base, self.root / "mac-store")
        packs = self.root / "mac-packs"
        manifest = create_payload(next_app, packs, "4.0.13", "macos-arm64")
        with patch.object(u.subprocess, "run", return_value=SimpleNamespace(returncode=0)):
            store.prepare(manifest, LocalSource(packs))
            active = store.activate()
            store.healthy()
            with self.assertRaisesRegex(u.UpdateError, "changed during replacement"):
                store.replace_base(lambda message: store.request_rollback() if message.startswith("Checking") else None)
        self.assertEqual(store.active(), active)
        self.assertTrue(store.state()["rollback_requested"])
        self.assertEqual((base / "Contents/Resources/VERSION").read_text(), "4.0.12")
        self.assertEqual(list(base.parent.iterdir()), [base])


class LocalPayloadTests(LocalFixture):
    def test_bundle_version_and_output_location_checked_before_compression(self):
        with patch.object(payload.gzip, "compress") as compress:
            with self.assertRaisesRegex(ValueError, "outside"):
                create_payload(self.base, self.base / "_internal/feed", "4.0.13")
            with self.assertRaisesRegex(ValueError, "version metadata"):
                create_payload(self.base, self.root / "feed", "4.0.14")
            compress.assert_not_called()

    def test_local_hash_catalog_has_a_size_limit_and_unique_fields(self):
        catalog = self.root / "hashes.json"
        name = next(iter(self.manifest["packs"]))
        member = json.dumps(name) + ":" + json.dumps("0" * 64)
        catalog.write_text("{" + member + "," + member + "}")
        with self.assertRaisesRegex(u.UpdateError, "Duplicate"):
            payload.load_pack_hashes(catalog)
        with patch.object(payload, "MAX_CATALOG", 4), self.assertRaisesRegex(u.UpdateError, "too large"):
            payload.load_pack_hashes(catalog)

    def test_pack_changed_after_whole_file_check_is_not_reused(self):
        folder = self.root / "feed"
        manifest = create_payload(self.base, folder, "4.0.13")
        name = next(iter(manifest["packs"]))
        path = folder / name
        packs = payload.LocalPacks(manifest, folder, {name: u.file_sha(path)})
        packs.path(name)
        path.write_bytes(b"short")
        with self.assertRaisesRegex(u.UpdateError, "pack size"):
            packs.path(name)

    def test_partial_copy_is_removed_and_retry_remains_exclusive(self):
        folder, out = self.root / "feed", self.root / "out"
        out.mkdir()
        manifest = create_payload(self.base, folder, "4.0.13")
        name = next(iter(manifest["packs"]))
        packs = payload.LocalPacks(manifest, folder)
        with patch.object(payload.os, "link", side_effect=OSError("cross-volume")), \
                patch.object(payload.shutil, "copyfileobj", side_effect=OSError("interrupted")), \
                self.assertRaisesRegex(OSError, "interrupted"):
            packs.materialize(name, out)
        self.assertFalse((out / name).exists())
        packs.materialize(name, out)
        self.assertEqual((out / name).read_bytes(), (folder / name).read_bytes())

    def test_rejected_inventory_cleans_only_new_packs(self):
        feed = self.root / "feed"
        feed.mkdir()
        existing = feed / "AnatomyExplorer-Windows-pack-0011.bin"
        existing.write_bytes(b"already here")
        with patch.object(payload, "MAX_FILES", 1), self.assertRaisesRegex(u.UpdateError, "too large"):
            create_payload(self.base, feed, "4.0.13")
        self.assertEqual(list(feed.iterdir()), [existing])
        self.assertEqual(existing.read_bytes(), b"already here")
