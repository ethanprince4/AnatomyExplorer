"""The whole-body atlas view drawn by WgpuAtlasRenderer (app/gpu/atlas_renderer.py).

Everything but the drawing (camera, input, picking, labels, sections, overlay painting) is AtlasViewportCore's
(app/viewport.py), shared with the OpenGL Viewport. Two presenters (app/gpu/host.py) show the frames:
SwapchainAtlasViewport (GpuWidget) presents them through a wgpu swapchain where one can be made (Windows: discrete
GPUs, or any adapter with ANATOMY_WGPU_SWAPCHAIN=1; app/gpu/host.swapchain_unavailable), and
WgpuAtlasViewport (GlGpuWidget) otherwise copies them to OpenGL, which Qt composes with the window's floating chrome
as it does the OpenGL Viewport's frames. ``try_create`` makes the renderer and draws a first small frame before the
window wires the view up, so app/viewport.make_atlas_viewport can still choose the OpenGL view: no adapter, no cluster
cache yet (it takes 20 s to build; app/__main__.py builds it in the background after the first start), or a renderer
failure.
"""
from __future__ import annotations

from copy import copy
import logging
import os
import sys
import threading

from PySide6.QtCore import QTimer

from ..viewport import AtlasViewportCore
from .host import GlGpuWidget, GpuWidget, swapchain_unavailable, swapchain_wanted

_LOG = logging.getLogger(__name__)
_fallback_logged = False


class _WgpuAtlasView(AtlasViewportCore):
    """The wgpu atlas apart from the presenter it is mixed in front of."""
    # The presenter repaints the translucent label layer with each new frame (_frame_shown), with that frame's camera
    # (_capture_overlay), not each time a frame is drawn.
    _scene_paints_overlay = True

    def __init__(self, ds, state, settings, parent=None, gpu=None):
        AtlasViewportCore.__init__(self, ds, state, settings, parent)      # its super().__init__ is the presenter's
        if gpu is not None:
            self.gpu = gpu
        self.render_callback = self._render_into
        self._target = None
        self._announced = False

    # ------------------------------------------------------------------ the QOpenGLWidget calls the core makes
    def makeCurrent(self):
        """Nothing to make current: AtlasViewportCore brackets its pixel reads with these for OpenGL. Qt makes the
        presenter's own context current around paintGL."""

    def doneCurrent(self):
        """See makeCurrent."""

    def isValid(self):
        return self.renderer is not None

    # ------------------------------------------------------------------ renderer
    def create_renderer(self, preloaded=None):
        """Make the renderer from the cluster cache and draw one small frame; raise on any failure."""
        from ..ui.wall_background import viewport_background
        from .atlas_renderer import WgpuAtlasRenderer

        gpu = self._ensure_gpu()
        geom = []
        if callable(preloaded):
            def _take_preloaded():
                v, ix, lod = preloaded()
                geom.append((v, ix))
                return v, ix, lod

            renderer = WgpuAtlasRenderer(gpu, self.ds, None, None, build_lod=False, lod_data=_take_preloaded)
            vertices, indices = geom[0] if geom else self.ds.load_geometry()
        elif preloaded is not None:
            vertices, indices, lod = preloaded
            renderer = WgpuAtlasRenderer(gpu, self.ds, vertices, indices, build_lod=False, lod_data=lod)
        else:
            vertices, indices = self.ds.load_geometry()
            renderer = WgpuAtlasRenderer(gpu, self.ds, vertices, indices, build_lod=False)
        try:
            renderer.resize(96, 64)
            tex = self.make_output_texture(96, 64)
            try:
                renderer.render(tex, self.camera, viewport_background(self, self.settings), self.clip_uniforms())
                renderer.pick(48, 32)                    # waits for the frame
            finally:
                tex.destroy()
            if not renderer.frame_ok:
                raise RuntimeError("the first frame did not complete")
        except BaseException:
            renderer.release()
            raise
        self._attach_renderer(renderer, (vertices, indices), f"{gpu.info} · wgpu")

    def _dispose_gpu(self):
        try:
            if self.renderer is not None:
                self.renderer.release()
                self.renderer = None
        finally:
            self.release_surface()

    def dispose(self):
        """Throw away a view that was never shown (a failed start): free the GPU side and the state connection."""
        try:
            self.state.render_changed.disconnect(self._on_state)
        except (RuntimeError, TypeError):
            pass
        try:
            self._dispose_gpu()
        finally:
            self.setParent(None)
            self.deleteLater()

    # ------------------------------------------------------------------ frames
    def _render_into(self, texture, w, h):
        """The presenter's render callback: one frame through AtlasViewportCore.paintGL."""
        if self.renderer is None:
            return False
        self._target = texture
        try:
            AtlasViewportCore.paintGL(self)
        finally:
            self._target = None
        if self.renderer.frame_ok and not self._announced:
            self._announced = True
            QTimer.singleShot(0, self.glReady.emit)      # what OpenGL's initializeGL says; not from inside a paint
        return self.renderer.frame_ok

    def _frame_target(self, w, h):
        if self._target is not None:
            return self._target
        # A pick before the next paint (AtlasViewportCore._ensure_pick_frame) draws into the widget's own texture; the
        # next paint draws and shows the frame again.
        self.update()
        return self._ensure_texture(max(w, 2), max(h, 2))

    def _capture_overlay(self):
        # Input can move the camera and rendering can replace last_vp before the previous frame reaches the label layer.
        return copy(self.camera), self.renderer.last_vp.copy()

    def _frame_shown(self):
        # Qt composes the frame without repainting the label layer: ask for it now, so both reach the same flush.
        if self._overlay_drawn or self._overlay_visible():
            self._request_overlay_repaint(self.overlay)

    def paint_overlay(self, p):
        slot = self._display
        renderer = self.renderer
        if slot is None or slot.overlay is None or renderer is None:
            return super().paint_overlay(p)
        camera, vp = self.camera, renderer.last_vp
        try:
            self.camera, renderer.last_vp = slot.overlay
            super().paint_overlay(p)
        finally:
            self.camera, renderer.last_vp = camera, vp

    def on_present_error(self, message):
        _LOG.error("The fast atlas renderer stopped: %s", message)
        super().on_present_error(message)


class WgpuAtlasViewport(_WgpuAtlasView, GlGpuWidget):
    """The wgpu atlas with its frames composed by Qt on OpenGL (GlGpuWidget): where no swapchain can be made."""

    def __init__(self, ds, state, settings, parent=None, gpu=None):
        super().__init__(ds, state, settings, parent, gpu)
        self._picking = False

    def paintGL(self):
        """Qt's paint shows the newest frame (GlGpuWidget.paintGL). AtlasViewportCore._ensure_pick_frame calls paintGL
        for a fresh ID buffer before a pick: that draws one atlas frame, as on OpenGL."""
        if self._picking:
            AtlasViewportCore.paintGL(self)
        else:
            GlGpuWidget.paintGL(self)

    def _ensure_pick_frame(self):
        self._picking = True
        try:
            super()._ensure_pick_frame()
        finally:
            self._picking = False


class SwapchainAtlasViewport(_WgpuAtlasView, GpuWidget):
    """The wgpu atlas with its frames presented through a swapchain (GpuWidget). AtlasViewportCore.paintGL is only
    called for a pick frame (AtlasViewportCore._ensure_pick_frame): Qt's paints go to GpuWidget.paintEvent."""


def try_create(ds, state, settings, auto=False):
    """(view, note, cold): a started wgpu atlas view (SwapchainAtlasViewport where the adapter can present to a window
    here, else WgpuAtlasViewport), or None with the reason (empty when auto chose OpenGL) and whether the
    cluster cache is all that was missing. app/__main__.py builds a missing cache for the next start."""
    global _fallback_logged
    # On a discrete GPU outside macOS the fast atlas only wins with direct presentation.
    require_surface = auto and sys.platform != "darwin"
    can_present = swapchain_wanted()
    if require_surface and not can_present:
        from . import gpu_facts
        facts = gpu_facts.read()                       # the adapter of the last device made here; no wgpu start-up
        if facts is not None and facts["adapter"].get("adapter_type") == "DiscreteGPU":
            return None, "", False
    view = None
    preload_box = {}
    preload_thread = None
    try:
        from . import atlas_lod                         # imports wgpu
        from .device import get_gpu
        # Overlap CPU cluster-cache decompression with wgpu adapter/device creation (both release the GIL).
        gpu_driven = (os.environ.get("ANATOMY_ATLAS_GPU_DRIVEN") or "1").strip().lower() not in ("0", "false", "no", "off")
        if gpu_driven and ds is not None and (not require_surface or can_present) and atlas_lod.cache_available():
            def _preload():
                try:
                    v, ix = ds.load_geometry()
                    preload_box["ok"] = (v, ix, atlas_lod.build_atlas_lod(ds, v, ix, use_cache=True, build=False))
                except BaseException as exc:            # noqa: BLE001
                    preload_box["err"] = exc

            preload_thread = threading.Thread(target=_preload, name="atlas-lod-preload", daemon=True)
            preload_thread.start()
        gpu = get_gpu()
        if require_surface and gpu.adapter_type == "DiscreteGPU" and not can_present:
            return None, "", False
        if not atlas_lod.cache_available():
            return None, "the atlas cluster cache is not ready yet", True
        use_surface = not swapchain_unavailable(gpu)
        if require_surface and gpu.adapter_type == "DiscreteGPU" and not use_surface:
            return None, "", False
        preloaded = None
        if preload_thread is not None:
            def preloaded():
                preload_thread.join()
                if "err" in preload_box:
                    raise preload_box["err"]
                return preload_box["ok"]
        cls = SwapchainAtlasViewport if use_surface else WgpuAtlasViewport
        view = cls(ds, state, settings, gpu=gpu)
        view.create_renderer(preloaded=preloaded)
        return view, "", False
    except Exception as exc:                            # noqa: BLE001 - any wgpu problem means "use OpenGL"
        if view is not None:
            view.dispose()
        if not isinstance(exc, ImportError) and isinstance(exc, atlas_lod.AtlasLodCacheMissing):
            return None, str(exc), True
        if not _fallback_logged:
            _fallback_logged = True
            _LOG.warning("wgpu atlas renderer unavailable, using OpenGL: %s", exc)
        return None, str(exc) or type(exc).__name__, False
