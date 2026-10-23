"""Actual viewport selection with worker-prepared mappings; no widgets or GPU devices."""
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest import mock

import test_page_cache as fixtures
from app.gpu import device, gpu_facts, prep
from app.ui import model_view


class ViewportPageCleanup(fixtures.StoreCase):
    def setUp(self):
        super().setUp()
        self.enterContext(mock.patch.dict(os.environ, {
            "ANATOMY_RENDERER": "", "ANATOMY_CULL": "off",
            "ANATOMY_GEOM_COMPRESS": "off", "ANATOMY_PAGE_PREPARE": "on",
            "ANATOMY_WGPU_ADAPTER": "", "ANATOMY_WGPU_LIMITS": "",
            "ANATOMY_WGPU_APPLE7_BUFFER_MB": "",
        }))
        self.enterContext(mock.patch.object(prep, "_settings", {"renderer_backend": "wgpu"}))
        self.enterContext(mock.patch.object(device, "_failure", None))
        for name in ("get_gpu", "_create"):
            self.enterContext(mock.patch.object(device, name, side_effect=AssertionError("GPU requested")))
        self.enterContext(mock.patch.object(gpu_facts, "_current", None))
        self.enterContext(mock.patch.object(gpu_facts, "_path", return_value=self.root / "gpu_facts.json"))
        gpu_facts.publish(SimpleNamespace(
            limits={"max-buffer-size": 1 << 22, "max-storage-buffer-binding-size": 1 << 22,
                    "max-storage-buffers-per-shader-stage": 6},
            adapter=SimpleNamespace(info={"device": "CPU fixture", "backend_type": "Test"}),
        ))
        self.enterContext(mock.patch.object(model_view, "_wgpu_fallback_logged", False))
        self.model = fixtures.keyed_model(n=12)
        for part in self.model.parts:
            part.has_morph = False
        self.addCleanup(prep.discard_pages, self.model)
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="model-load-test") as worker:
            self.pages = worker.submit(prep.ensure_pages, self.model).result(timeout=10)
        self.assertIsNotNone(self.pages)
        self.attempt = self.model._gpu_page_attempt
        self.maps = list(self.pages.found[3])
        self.assertTrue(self.maps)
        self.assertTrue(all(not page._mmap.closed for page in self.maps))
        self.state, self.entry, self.parent = object(), object(), object()
        self.gl_view = SimpleNamespace()
        self.gl = self.enterContext(mock.patch.object(model_view, "ModelViewport", side_effect=self.build_gl))

    def build_gl(self, *args, **kwargs):
        # Cleanup must already be complete when the GL constructor starts.
        self.assertIsNone(self.model._gpu_page_attempt)
        self.assertIsNone(self.attempt.pages)
        self.assertIsNone(self.pages.found)
        self.assertTrue(all(page._mmap.closed for page in self.maps))
        return self.gl_view

    def make_viewport(self, settings):
        return model_view.make_viewport(self.model, self.state, settings, self.entry, self.parent)

    def assert_gl(self, settings, note=""):
        view = self.make_viewport(settings)
        self.assertIs(view, self.gl_view)
        self.gl.assert_called_once_with(self.model, self.state, settings, self.entry, parent=self.parent)
        self.assertEqual((view.renderer_label, view.renderer_note), ("Standard renderer", note))

    def test_wgpu_constructor_failure_closes_prepared_mappings(self):
        factory = mock.Mock(side_effect=RuntimeError("no adapter"))
        with mock.patch.dict(sys.modules, {"app.gpu.viewport": SimpleNamespace(WgpuModelViewport=factory)}):
            with self.assertLogs(model_view._LOG, level="WARNING"):
                self.assert_gl({"renderer_backend": "wgpu"}, "no adapter")
        factory.assert_called_once()

    def test_wgpu_probe_failure_before_upload_closes_prepared_mappings(self):
        view = SimpleNamespace(probe=mock.Mock(side_effect=RuntimeError("renderer unavailable")),
                               dispose=mock.Mock())
        factory = mock.Mock(return_value=view)
        with mock.patch.dict(sys.modules, {"app.gpu.viewport": SimpleNamespace(WgpuModelViewport=factory)}):
            with self.assertLogs(model_view._LOG, level="WARNING"):
                self.assert_gl({"renderer_backend": "wgpu"}, "renderer unavailable")
        view.dispose.assert_called_once_with()

    def test_wgpu_import_failure_closes_prepared_mappings(self):
        with mock.patch.dict(sys.modules, {"app.gpu.viewport": None}):
            with self.assertLogs(model_view._LOG, level="WARNING"):
                view = self.make_viewport({"renderer_backend": "wgpu"})
        self.assertIs(view, self.gl_view)
        self.assertEqual(view.renderer_label, "Standard renderer")
        self.assertTrue(view.renderer_note)

    def test_explicit_opengl_after_worker_preparation_closes_mappings(self):
        with mock.patch.dict(sys.modules, {"app.gpu.viewport": None}):
            self.assert_gl({"renderer_backend": "opengl"})

    def test_environment_switch_after_worker_preparation_closes_mappings(self):
        with mock.patch.dict(os.environ, {"ANATOMY_RENDERER": "opengl"}):
            self.assert_gl({"renderer_backend": "wgpu"})

    def test_successful_wgpu_consumes_handoff_without_discard(self):
        def upload():
            self.assertIs(self.model._gpu_page_attempt, self.attempt)
            self.assertTrue(all(not page._mmap.closed for page in self.maps))
            geometry = fixtures.R._geometry_for_model(
                self.model, fixtures.G.HostSink, **self.attempt.request.options())
            self.assertTrue(geometry.pages)

        view = SimpleNamespace(probe=mock.Mock(side_effect=upload), dispose=mock.Mock())
        factory = mock.Mock(return_value=view)
        with mock.patch.dict(sys.modules, {"app.gpu.viewport": SimpleNamespace(WgpuModelViewport=factory)}), \
                mock.patch.object(prep, "discard_pages", wraps=prep.discard_pages) as discard, \
                mock.patch.object(fixtures.PC, "bake", side_effect=AssertionError("handoff rebaked")):
            settings = {"renderer_backend": "wgpu"}
            self.assertIs(self.make_viewport(settings), view)
            discard.assert_not_called()
        factory.assert_called_once_with(self.model, self.state, settings, self.entry, parent=self.parent)
        view.probe.assert_called_once_with()
        view.dispose.assert_not_called()
        self.gl.assert_not_called()
        self.assertEqual((view.renderer_label, view.renderer_note), ("Fast renderer", ""))
        self.assertIsNone(self.model._gpu_page_attempt)
        self.assertTrue(all(page._mmap.closed for page in self.maps))

    def test_opengl_without_handoff_does_not_import_prep(self):
        prep.discard_pages(self.model)
        with mock.patch.dict(sys.modules, {"app.gpu.prep": None, "app.gpu.viewport": None}):
            self.assert_gl({"renderer_backend": "opengl"})
