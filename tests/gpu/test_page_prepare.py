"""Worker page preparation and GUI handoff, using real page files and CPU HostSinks only."""
import ast
import inspect
import json
import os
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import test_page_cache as fixtures
from app.gpu import device, gpu_facts, prep
from app.load_control import LoadCancelled, LoadToken, load_scope
from app.viewer import model_loading

G, PC, R = fixtures.G, fixtures.PC, fixtures.R


def model():
    value = fixtures.keyed_model(n=12)
    for part in value.parts:
        part.has_morph = False
    return value


def fake_device(page_bytes=1 << 22, storage=6, name="CPU test adapter"):
    return SimpleNamespace(limits={"max-buffer-size": page_bytes,
                                   "max-storage-buffer-binding-size": page_bytes,
                                   "max-storage-buffers-per-shader-stage": storage},
                           adapter=SimpleNamespace(info={"device": name, "backend_type": "Test"}))


class Preparation(fixtures.StoreCase):
    def setUp(self):
        super().setUp()
        self.patch(gpu_facts, "_current", None)
        self.patch(gpu_facts, "_path", lambda: self.root / "user-cache" / "gpu_facts.json")
        self.patch(device, "_failure", None)
        self.patch(device, "get_gpu", mock.Mock(side_effect=AssertionError("worker requested GPU")))
        self.patch(device, "_create", mock.Mock(side_effect=AssertionError("worker created GPU")))
        self.patch(prep, "_settings", {"fast_renderer": True})
        env = mock.patch.dict(os.environ, {"ANATOMY_RENDERER": "wgpu", "ANATOMY_CULL": "on",
                                          "ANATOMY_CULL_MIN_TRIS": "1000", "ANATOMY_GEOM_COMPRESS": "off",
                                          "ANATOMY_PAGE_PREPARE": "on", "ANATOMY_WGPU_ADAPTER": "",
                                          "ANATOMY_WGPU_LIMITS": "", "ANATOMY_WGPU_APPLE7_BUFFER_MB": ""})
        env.start()
        self.addCleanup(env.stop)
        gpu_facts.publish(fake_device())

    def patch(self, obj, name, value):
        patch = mock.patch.object(obj, name, value)
        patch.start()
        self.addCleanup(patch.stop)

    def request(self, m):
        return prep.page_request(m, gpu_facts.read()["limits"])

    def upload(self, m, request=None, factory=G.HostSink):
        request = request or self.request(m)
        return R._geometry_for_model(m, factory, **request.options())

    def wait_result(self, queue):
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            result = queue.take_result()
            if result is not None:
                self.assertEqual(result.error, "")
                return result
            time.sleep(0.005)
        self.fail("CPU worker did not finish")

    def test_multipage_byte_equivalence_all_stages_and_no_gui_validation_or_bake(self):
        for stage, setting in ((0, "off"), (1, "stage1"), (2, "on")):
            with self.subTest(stage=stage):
                os.environ["ANATOMY_GEOM_COMPRESS"] = setting
                m = model()
                size = fixtures.three_page_bytes(m, cluster_order=True, compress=stage)
                gpu_facts.publish(fake_device(size, storage=5))
                request = self.request(m)
                expected = G.build_geometry(m, G.HostSink(), **request.options())
                prep.ensure_clusters(m)
                entry = prep.ensure_pages(m)
                self.assertIsNotNone(entry)
                maps = list(entry.found[3])
                self.assertTrue(all(not page.flags.writeable for page in maps))
                with mock.patch.object(PC, "_open", side_effect=AssertionError("GUI revalidated")) as opened, \
                     mock.patch.object(PC, "bake", side_effect=AssertionError("GUI rebaked")) as baked, \
                     mock.patch.object(G, "build_geometry", side_effect=AssertionError("GUI rebuilt")) as built:
                    actual = self.upload(m, request)
                opened.assert_not_called()
                baked.assert_not_called()
                built.assert_not_called()
                self.assert_same(expected, actual)
                self.assertEqual((actual.stage, len(actual.pages)), (stage, 3))
                self.assertTrue(all(page._mmap.closed for page in maps))
                self.assertIsNone(m._gpu_page_attempt)

    def test_actual_model_load_queue_runs_bake_validation_preread_on_worker(self):
        m, seen = model(), []
        self.patch(model_loading, "_prepare_model", lambda entry, token: entry)
        self.patch(fixtures.prepared_cache, "save_async", lambda model: None)
        for name in ("bake", "_open", "_preread"):
            original = getattr(PC, name)
            def record(*args, _name=name, _original=original, **kwargs):
                seen.append((_name, threading.current_thread().name))
                return _original(*args, **kwargs)
            self.patch(PC, name, record)
        queue = model_loading.ModelLoadQueue()
        self.addCleanup(queue.close)
        queue.request("m", m)
        result = self.wait_result(queue)
        self.assertIsNotNone(result.model._gpu_page_attempt.pages)
        self.assertTrue({"bake", "_open", "_preread"}.issubset({name for name, _ in seen}))
        self.assertEqual({thread for _, thread in seen}, {"model-load"})
        before = list(seen)
        self.upload(result.model)
        self.assertEqual(seen, before)

    def test_warm_worker_does_not_bake(self):
        m = model()
        prep.ensure_pages(m)
        prep.discard_pages(m)
        with mock.patch.object(PC, "bake", side_effect=AssertionError("warm worker baked")) as bake:
            self.assertIsNotNone(prep.ensure_pages(m))
        bake.assert_not_called()
        prep.discard_pages(m)

    def test_refusal_and_unexpected_worker_failure_do_not_repeat_disk_bake(self):
        for failure in ("floor", "exception", "post-bake-read"):
            with self.subTest(failure=failure):
                m = model()
                m._prepared_key += failure
                if failure == "floor":
                    patch = mock.patch.object(fixtures.prepared_cache, "disk_allows", return_value=False)
                elif failure == "exception":
                    patch = mock.patch.object(PC, "prepare", side_effect=OSError("unavailable"))
                else:
                    patch = mock.patch.object(PC, "_open", return_value=None)
                with patch:
                    self.assertIsNone(prep.ensure_pages(m))
                self.assertIsNotNone(m._gpu_page_attempt)
                with mock.patch.object(PC, "bake", side_effect=AssertionError("second disk bake")) as bake, \
                     mock.patch.object(G, "build_geometry", wraps=G.build_geometry) as build:
                    self.upload(m)
                bake.assert_not_called()
                build.assert_called_once()

    def test_missing_facts_and_skipped_models_never_touch_page_store(self):
        cases = ("facts", "stale", "backend", "off", "no-key", "animated", "morph", "alpha-cut", "diagnostic-off")
        for case in cases:
            with self.subTest(case=case), mock.patch.dict(os.environ), mock.patch.object(gpu_facts, "_current", gpu_facts.read()):
                m = model()
                if case == "facts":
                    gpu_facts._current = None
                    gpu_facts._path().unlink()
                elif case == "stale":
                    gpu_facts._current = dict(gpu_facts._current, created=0)
                elif case == "backend":
                    os.environ["ANATOMY_RENDERER"] = "opengl"
                elif case == "off":
                    os.environ["ANATOMY_PAGE_CACHE"] = "off"
                elif case == "no-key":
                    del m._prepared_key
                elif case == "animated":
                    m.anim_vertices = np.zeros((1, 3))
                elif case == "morph":
                    m.parts[0].has_morph = True
                elif case == "alpha-cut":
                    m.parts[0].look = fixtures.Look(texture=0, alpha_cut=0.5)
                else:
                    os.environ["ANATOMY_PAGE_PREPARE"] = "off"
                with mock.patch.object(PC, "prepare") as prepare:
                    self.assertIsNone(prep.ensure_pages(m))
                prepare.assert_not_called()
                self.assertIsNone(getattr(m, "_gpu_page_attempt", None))

    def test_changed_request_identity_lod_arrays_budget_and_cache_root_reject_handoff(self):
        cases = ("limits", "max-pages", "key", "lod", "compression", "order", "arrays", "budget", "root")
        for case in cases:
            with self.subTest(case=case), mock.patch.dict(os.environ):
                m = model()
                entry = prep.ensure_pages(m)
                maps = list(entry.found[3])
                request = self.request(m)
                if case == "limits":
                    request = prep.PageRequest.actual(request.page_bytes // 2, 4, True, 0)
                elif case == "max-pages":
                    request = prep.PageRequest.actual(request.page_bytes, 3, True, 0)
                elif case == "key":
                    m._prepared_key += "-changed"
                elif case == "lod":
                    m.lod = None
                elif case == "compression":
                    request = prep.PageRequest.actual(request.page_bytes, 4, True, "auto")
                elif case == "order":
                    request = prep.PageRequest.actual(request.page_bytes, 4, False, 0)
                elif case == "arrays":
                    m.vertices = m.vertices.copy()
                elif case == "budget":
                    os.environ["ANATOMY_GEOM_QERR"] = "0.25"
                else:
                    os.environ["ANATOMY_PAGE_CACHE"] = str(self.root / "other")
                key = PC.make_key(m, **request.options())
                self.assertIsNone(prep.take_pages(m, request, key, G.HostSink()))
                self.assertTrue(all(page._mmap.closed for page in maps))

    def test_different_adapter_or_actual_limits_reject_even_identical_page_request(self):
        for gpu in (fake_device(name="other adapter"), fake_device(storage=8)):
            m = model()
            entry = prep.ensure_pages(m)
            request = self.request(m)
            key = PC.make_key(m, **request.options())
            self.assertIsNone(prep.take_pages(m, request, key, SimpleNamespace(device=gpu)))
            self.assertIsNone(entry.found)
        m = model()
        prep.ensure_pages(m)
        request = self.request(m)
        attempt = prep.take_pages(m, request, PC.make_key(m, **request.options()), SimpleNamespace(device=fake_device()))
        self.assertIsNotNone(attempt)
        attempt.close()

    def test_corruption_before_prepare_rebakes_and_after_prepare_builds_without_rebake(self):
        m = model()
        entry = prep.ensure_pages(m)
        folder = entry.folder
        prep.discard_pages(m)
        path = folder / "page0.npy"
        with path.open("r+b") as fh:
            fh.seek(-1, 2)
            fh.write(b"\xff")
        with mock.patch.object(PC, "bake", wraps=PC.bake) as bake:
            self.assertIsNotNone(prep.ensure_pages(m))
        bake.assert_called_once()
        # A file changed after validation cannot be uploaded from the prepared mapping.
        path = m._gpu_page_attempt.pages.folder / "page0.npy"
        stat = path.stat()
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
        with mock.patch.object(PC, "bake") as bake, mock.patch.object(G, "build_geometry", wraps=G.build_geometry) as build:
            actual = self.upload(m)
        bake.assert_not_called()
        build.assert_called_once()
        self.assertEqual(actual.stage, 0)

    def test_cancel_during_single_page_bake_cleans_temps_and_is_retryable(self):
        m, token = model(), LoadToken()
        original = PC._FileSink.write
        def cancel_after_first_write(sink, *args):
            original(sink, *args)
            token.cancel()
        with mock.patch.object(PC._FileSink, "write", cancel_after_first_write), self.assertRaises(LoadCancelled):
            with load_scope(token):
                prep.ensure_pages(m)
        self.assertIsNone(m._gpu_page_attempt)
        self.assertEqual(self.entries(), [])
        self.assertIsNotNone(prep.ensure_pages(m))
        prep.discard_pages(m)

    def test_cancel_during_bounded_preread_closes_maps_and_keeps_complete_entry(self):
        m, token, seen, chunks = model(), LoadToken(), [], []
        original_copy, original_read = np.copyto, PC._preread
        def read(maps):
            seen.extend(maps)
            original_read(maps)
        def copy(dst, src):
            chunks.append(len(src))
            original_copy(dst, src)
            token.cancel()
        with mock.patch.object(PC, "CHUNK", 1024), mock.patch.object(PC, "_preread", read), \
             mock.patch.object(np, "copyto", copy), self.assertRaises(LoadCancelled):
            with load_scope(token):
                prep.ensure_pages(m)
        self.assertEqual(chunks, [1024])
        self.assertTrue(seen and all(page._mmap.closed for page in seen))
        self.assertIsNone(m._gpu_page_attempt)
        self.assertTrue(all(not name.startswith(".tmp-") for name in self.entries()))
        self.assertIsNotNone(prep.ensure_pages(m))
        prep.discard_pages(m)

    def test_cancel_during_validation_closes_partially_opened_mappings(self):
        m = model()
        gpu_facts.publish(fake_device(fixtures.three_page_bytes(m, cluster_order=True), storage=5))
        prep.ensure_pages(m)
        prep.discard_pages(m)
        token, maps = LoadToken(), []
        original = np.load
        def load(path, **kwargs):
            result = original(path, **kwargs)
            if Path(path).name == "page0.npy":
                maps.append(result)
                token.cancel()
            return result
        with mock.patch.object(np, "load", load), self.assertRaises(LoadCancelled):
            with load_scope(token):
                prep.ensure_pages(m)
        self.assertTrue(maps and all(page._mmap.closed for page in maps))
        self.assertIsNone(m._gpu_page_attempt)
        self.assertIsNotNone(prep.ensure_pages(m))
        prep.discard_pages(m)

    def test_cancel_at_prepare_scope_exit_discards_completed_handoff(self):
        m, token, pages = model(), LoadToken(), []
        self.patch(model_loading, "_prepare_model", lambda entry, token: entry)
        self.patch(fixtures.prepared_cache, "save_async", lambda model: None)
        original = prep.ensure_pages
        def prepare(value):
            pages.append(original(value))
            token.cancel()
        with mock.patch.object(prep, "ensure_pages", prepare), self.assertRaises(LoadCancelled):
            model_loading.prepare_model(m, token)
        self.assertIsNone(pages[0].found)
        self.assertIsNone(m._gpu_page_attempt)

    def test_active_worker_cancel_and_immediate_reopen_cannot_deliver_stale_pages(self):
        old, fresh = model(), model()
        entered, release, maps = threading.Event(), threading.Event(), []
        self.patch(model_loading, "_prepare_model", lambda entry, token: entry)
        self.patch(fixtures.prepared_cache, "save_async", lambda model: None)
        original = PC._preread
        def preread(mapped):
            if not entered.is_set():
                maps.extend(mapped)
                entered.set()
                if not release.wait(5):
                    raise RuntimeError("test did not release preread gate")
            original(mapped)
        with mock.patch.object(PC, "_preread", preread):
            queue = model_loading.ModelLoadQueue()
            self.addCleanup(queue.close)
            first = queue.request("m", old)
            try:
                self.assertTrue(entered.wait(5))
                queue.cancel("m")
                second = queue.request("m", fresh)
            finally:
                release.set()
            result = self.wait_result(queue)
        self.assertGreater(second, first)
        self.assertEqual(result.serial, second)
        self.assertIs(result.model, fresh)
        self.assertTrue(maps and all(page._mmap.closed for page in maps))
        self.assertIsNone(old._gpu_page_attempt)
        prep.discard_pages(fresh)

    def test_cancel_or_close_queued_result_releases_mappings_and_reopen_uses_new_serial(self):
        for action in ("cancel", "close"):
            m, done = model(), threading.Event()
            def prepare(entry, token):
                with load_scope(token):
                    prep.ensure_pages(entry)
                done.set()
                return entry
            queue = model_loading.ModelLoadQueue(prepare)
            self.addCleanup(queue.close)
            serial = queue.request("m", m)
            self.assertTrue(done.wait(5))
            deadline = time.monotonic() + 5
            with queue._condition:
                self.assertTrue(queue._condition.wait_for(lambda: queue._result is not None, deadline - time.monotonic()))
            entry = m._gpu_page_attempt.pages
            if action == "cancel":
                queue.cancel("m")
            else:
                queue.close()
            self.assertIsNone(entry.found)
            self.assertIsNone(queue.take_result())
            if action == "cancel":
                fresh = model()
                self.assertGreater(queue.request("m", fresh), serial)
                self.assertIs(self.wait_result(queue).model, fresh)
                prep.discard_pages(fresh)

    def test_failed_upload_destroys_partial_buffers_before_direct_fallback(self):
        m, destroyed = model(), []
        prep.ensure_pages(m)
        class FailingSink(G.HostSink):
            def write(self, handle, offset, arr):
                raise OSError("upload failed")
            def destroy(self, handle):
                destroyed.append(handle)
        sinks = iter([FailingSink(), G.HostSink()])
        with mock.patch.object(PC, "bake") as bake:
            self.upload(m, factory=lambda: next(sinks))
        bake.assert_not_called()
        self.assertEqual(len(destroyed), 1)


def test_pure_request_matches_actual_renderer_constructor_and_rules():
    # Execute the renderer's *actual* limit calculation up to its first graphics call,
    # rather than asserting a second hand-written copy of the calculation.
    tree = ast.parse(textwrap.dedent(inspect.getsource(R.WgpuRenderer.__init__)))
    function = tree.body[0]
    boundary = next(i for i, node in enumerate(function.body) if isinstance(node, ast.Assign)
                    and any(isinstance(t, ast.Attribute) and t.attr == "sample_support" for t in node.targets))
    function.body = function.body[:boundary]
    namespace = dict(vars(R))
    exec(compile(ast.fix_missing_locations(tree), "renderer-limit-prefix", "exec"), namespace)
    with mock.patch.dict(os.environ, {"ANATOMY_CULL": "on"}):
        for spelling in ("-", "_"):
            for count in (3, 5, 6, 8, 16):
                actual = fake_device(page_bytes=(1 << 22) + 100, storage=count)
                actual.limits = {k.replace("-", spelling): v for k, v in actual.limits.items()}
                actual.features, actual.queue = {"primitive-index"}, None
                gpu = SimpleNamespace(device=actual, queue=None, limits=actual.limits)
                renderer = SimpleNamespace()
                namespace["__init__"](renderer, gpu)
                for mode in ("off", "stage1", "on", "auto", "invalid"):
                    os.environ["ANATOMY_GEOM_COMPRESS"] = mode
                    renderer.geom_compress = mode
                    m = model()
                    request = prep.page_request(m, actual.limits)
                    self_request = prep.PageRequest.actual(renderer.page_bytes, renderer.max_pages,
                                                           R.WgpuRenderer._wants_cluster_order(
                                                               SimpleNamespace(cull_mode="on"), m),
                                                           R.WgpuRenderer._wants_compress(renderer, m))
                    assert request == self_request
    assert prep.MAX_PAGES == R.MAX_PAGES


def test_worker_module_imports_without_qt_or_wgpu(tmp_path):
    code = '''
import sys
class Guard:
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in {'wgpu', 'PySide6', 'PyQt6'}:
            raise AssertionError('forbidden worker import: ' + fullname)
sys.meta_path.insert(0, Guard())
from app.gpu import prep, gpu_facts, page_cache
from app.viewer.model_loading import ModelLoadQueue
assert not any(k.startswith(('wgpu', 'PySide6', 'PyQt6')) for k in sys.modules)
'''
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)


class Facts(fixtures.StoreCase):
    def setUp(self):
        super().setUp()
        for patch in (mock.patch.object(gpu_facts, "_current", None),
                      mock.patch.object(gpu_facts, "_path", lambda: self.root / "user-cache" / "gpu_facts.json")):
            patch.start()
            self.addCleanup(patch.stop)

    def test_persisted_facts_and_device_creation_hook_without_a_gpu(self):
        gpu = fake_device()
        gpu_facts.publish(gpu)
        expected = gpu_facts.read()
        gpu_facts._current = None
        assert gpu_facts.read() == expected
        assert gpu_facts.matches(expected, gpu)
        assert gpu_facts._path().parent != PC.cache_root()
        # _create's real publish call, with only the driver adapter stubbed.
        gpu.features, gpu.queue = set(), None
        adapter = SimpleNamespace(info=gpu.adapter.info, features=set(), limits=gpu.limits,
                                  request_device_sync=lambda **kw: gpu)
        with mock.patch.object(device, "_choose_adapter", return_value=adapter), \
             mock.patch.object(gpu_facts, "publish", wraps=gpu_facts.publish) as publish:
            created = device._create(None)
        assert created.device is gpu
        publish.assert_called_once_with(gpu)

    def test_stale_corrupt_invalid_limits_selection_and_write_failures_are_nonfatal(self):
        gpu_facts.publish(fake_device())
        valid = gpu_facts.read()
        for field, value in (("created", 0), ("version", -1), ("selection", ["other"]),
                             ("limits", {}), ("limits", {k: True for k in gpu_facts.LIMITS}),
                             ("limits", {k: -1 for k in gpu_facts.LIMITS}), ("platform", "other")):
            with mock.patch.object(gpu_facts, "_current", dict(valid, **{field: value})):
                assert gpu_facts.read() is None
        path = gpu_facts._path()
        original = path.read_bytes()
        with mock.patch.object(os, "replace", side_effect=OSError("locked")):
            gpu_facts.publish(fake_device())
        assert path.read_bytes() == original
        assert sorted(p.name for p in path.parent.iterdir()) == ["gpu_facts.json"]
        gpu_facts._current = None
        path.write_text("{broken", encoding="utf-8")
        assert gpu_facts.read() is None


def test_page_shaping_self_identity_invalidates_only_page_keys():
    cache = fixtures.prepared_cache
    m = model()
    with mock.patch.object(cache, "_code_ids", {}):
        before = PC.make_key(m, 1 << 22)
        cluster_before = fixtures.cluster_cache.make_key(m)
    original = cache._module_bytes
    def edited(name):
        return original(name) + (b"\n# page-cache edit\n" if name == "app.gpu.page_cache" else b"")
    with mock.patch.object(cache, "_code_ids", {}), mock.patch.object(cache, "_module_bytes", edited):
        assert PC.make_key(m, 1 << 22) != before
        assert fixtures.cluster_cache.make_key(m) == cluster_before
