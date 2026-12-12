"""GpuWidget and GlGpuWidget: Qt widgets that show what a wgpu renderer draws into an offscreen texture.

The widget owns one rgba8unorm texture of the widget's physical size (logical size x devicePixelRatioF) and asks a
callback to fill it. Three ways get it to the screen:

swapchain  GpuWidget on Qt's Windows platform with a discrete GPU, or anywhere there with ANATOMY_WGPU_SWAPCHAIN=1
           (swapchain_wanted / swapchain_unavailable; =0 turns it off). The frame goes
           to a wgpu surface on a native child window over the widget (_Swapchain); nothing passes through the CPU. The
           widget paints a transparent hole into the window's backing store, so the store's pixels over the widget are
           exactly what lies on top of the 3D view (the label layer, floating panels), premultiplied. Where Qt repaints
           them (_ChromeWatch) they are copied to a texture that a small pass lays over the frame. A native child window
           on its own, with Qt's child widgets blended over it by Windows, mis-blends their partial alpha (the
           embedding spike); composing the chrome on the GPU avoids that. Readbacks happen only for grab() and
           present_image().
copy       GpuWidget elsewhere, or when the surface cannot be made: the frame is copied to a mappable buffer and painted
           with QPainter.drawImage using a QImage whose devicePixelRatio maps it 1:1 to physical pixels. A frame
           repaints every child and overlapping sibling and copies the window through the CPU: with the atlas's
           floating chrome that held a 240 Hz screen to about 120 frames a second.
GL         GlGpuWidget (the atlas when the swapchain is off or not available): the copied frame is uploaded to an OpenGL
           texture that Qt composes under the window's other widgets on the GPU, as it does the OpenGL views. A frame
           repaints nothing else.

Two present modes for the copies (``present_mode`` or ANATOMY_PRESENT_MODE):

``sync``   render, copy, map and wait, paint the same frame. No latency, but CPU and GPU never overlap.
``async``  two buffers in a ring. A frame is mapped asynchronously and the newest completed one is painted; before
           painting, the previous frame is waited for, so the picture is at most one frame behind and the CPU
           prepares frame N+1 while the GPU draws frame N. Map completion wakes Qt for the last frame.

Rendering happens only after ``update()`` (or a resize or show). Keep the last completed buffer mapped for Qt
repaints in both modes. The QImage only borrows it during drawImage, before any reuse or teardown.
"""
from __future__ import annotations

from functools import partial
import logging
import math
import os
import sys
import time
import weakref

import moderngl
import numpy as np
import shiboken6
from PySide6.QtCore import QCoreApplication, QEvent, QObject, QPoint, QPointF, Qt, QThreadPool, QTimer, Signal, Slot
from PySide6.QtGui import QColor, QGuiApplication, QImage, QPainter, QRegion, QSurfaceFormat, QWindow
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import QWidget

from .device import Gpu, get_gpu

PRESENT_MODES = ("sync", "async")
DEFAULT_PRESENT_MODE = "async"             # chosen from tools/perf/gpu/present_bench.py numbers
OUTPUT_FORMAT = "rgba8unorm"
OUTPUT_USAGE = "RENDER_ATTACHMENT|COPY_SRC|TEXTURE_BINDING"
_RING = 2
_LOG = logging.getLogger(__name__)


def present_mode_from_env(default: str | None = None) -> str:
    mode = (os.environ.get("ANATOMY_PRESENT_MODE") or default or DEFAULT_PRESENT_MODE).strip().lower()
    return mode if mode in PRESENT_MODES else DEFAULT_PRESENT_MODE


def _promise_done(promise) -> bool:
    """True once the map callback has fired (wgpu-native's poller thread sets the event). wgpu-py 0.32 offers no public
    non-blocking test, and ``promise.then`` needs an asyncio loop that a Qt application does not have."""
    event = getattr(promise, "_thread_event", None)
    return True if event is None else bool(event.is_set())


def _release_on_destroy(owner, *_):
    # Direct deletion can skip hideEvent. Qt has disconnected the widget's
    # own slots at this point, but its child timers are still alive.
    widget = owner()
    if widget is not None:
        widget._dispose_gpu()


class _MapWake(QObject):
    """Relay wgpu's completion event to Qt. The pool job holds no widget or GPU objects."""
    ready = Signal(object)

    def wait(self, event):
        # Bound the worker lifetime even if a driver never resolves its map.
        event.wait(1.0)
        self.ready.emit(event)


class _Slot:
    __slots__ = ("buf", "promise", "frame", "w", "h", "view", "overlay")

    def __init__(self, buf):
        self.buf, self.promise, self.frame, self.w, self.h, self.view = buf, None, -1, 0, 0, None
        self.overlay = None


class _FramePresenter:
    """The frame ring shared by GpuWidget and GlGpuWidget, mixed in front of their Qt widget class. ``_blit`` and
    ``_clear`` show a frame with QPainter (GpuWidget); GlGpuWidget replaces them."""
    presentFailed = Signal(str)

    def _init_presenter(self, present_mode, gpu):
        self.gpu = gpu
        self.render_callback = None            # callable(texture, w, h) -> bool|None (False: nothing was drawn)
        self.present_mode = present_mode_from_env(present_mode)
        self.frame_cap_hz = None               # None: the screen's refresh rate; 0: uncapped (benchmarks)
        self.background = QColor(0, 0, 0)
        self.present_error = ""
        self._dirty = True
        self._tex = None
        self._size = (0, 0)
        self._slots: list[_Slot] = []
        self._ring_size = (0, 0)
        self._stride = 0
        self._frame = 0                        # frames rendered so far
        self._shown_frame = -1                 # newest completed frame available for painting
        self._blitted_frame = -1               # last frame handed to QPainter
        self._display: _Slot | None = None     # mapped slot for _shown_frame
        self._last_render_t = 0.0
        self._wake = _MapWake()
        self._wake.ready.connect(self._map_ready, Qt.QueuedConnection)
        self._waiting = None
        self._poll = QTimer(self)
        self._poll.setSingleShot(True)
        self._poll.setTimerType(Qt.PreciseTimer)
        self._poll.timeout.connect(self._poll_pending)
        self._kick_timer = QTimer(self)
        self._kick_timer.setSingleShot(True)
        self._kick_timer.setTimerType(Qt.PreciseTimer)
        self._kick_timer.timeout.connect(self._kick_frame)
        self.destroyed.connect(partial(_release_on_destroy, weakref.ref(self)))
        self.stats = {"renders": 0, "paints": 0, "render_ms": 0.0, "copy_ms": 0.0, "wait_ms": 0.0, "draw_ms": 0.0,
                      "paint_ms": 0.0}

    # ------------------------------------------------------------------ sizes and requests
    def _physical_size(self):
        dpr = self.devicePixelRatioF()
        return max(int(self.width() * dpr), 2), max(int(self.height() * dpr), 2)

    def update(self, *args):
        """Ask for a new frame (a plain repaint request from Qt only re-blits the last one)."""
        self._dirty = True
        if not args and self._tex is not None and self.isVisible():
            if self._defer_frame(time.perf_counter()):
                return
            if self._can_submit():
                # Coalesce input in this event-loop turn. Don't invalidate Qt's backing
                # store just to submit a frame whose pixels aren't available yet.
                if not self._kick_timer.isActive() or self._kick_timer.remainingTime() > 0:
                    self._kick_timer.start(0)
                return
        QWidget.update(self, *args)

    def _defer_frame(self, now):
        wait = self._frame_interval() - (now - self._last_render_t)
        if wait <= 0:
            return False
        if not self._kick_timer.isActive():
            self._kick_timer.start(math.ceil(wait * 1000))
        return True

    def _can_submit(self):
        # Leave first paint, resize, and overlapping submissions to paintEvent. In
        # particular, never reuse the mapped display outside a paint or run ahead
        # of Qt while a window is obscured and its paints are being suppressed.
        return (self.present_mode == "async" and self._display is not None
                and self._blitted_frame == self._shown_frame and not self._pending())

    def _kick_frame(self):
        if not self._dirty or self.present_error or not self.isVisible() or not self.updatesEnabled():
            return
        w, h = self._physical_size()
        if self._size != (w, h) or not self._can_submit():
            QWidget.update(self)
            return
        t0 = time.perf_counter()
        try:
            self._maybe_render(w, h)
            self._poll_pending()
        except Exception as exc:
            self.on_present_error(f"{type(exc).__name__}: {exc}")
        finally:
            # Keep render work in the presenter's cost even when no Qt blit was needed.
            self.stats["paint_ms"] += (time.perf_counter() - t0) * 1000.0

    def request_present_only(self):
        QWidget.update(self)

    def set_present_mode(self, mode: str):
        if mode not in PRESENT_MODES:
            raise ValueError(f"present mode must be one of {PRESENT_MODES}")
        if mode != self.present_mode:
            self._kick_timer.stop()
            self._release_ring()
            self.present_mode = mode
            self._dirty = True
            QWidget.update(self)

    def render_frame(self, texture, w, h):
        """Fill ``texture`` (w x h, rgba8unorm). Return False when nothing was drawn."""
        if self.render_callback is not None:
            return self.render_callback(texture, w, h)
        return False

    def on_present_error(self, message: str):
        self.present_error = message
        self.presentFailed.emit(message)

    # ------------------------------------------------------------------ resources
    def _ensure_gpu(self) -> Gpu:
        if self.gpu is None:
            self.gpu = get_gpu()
        return self.gpu

    def make_output_texture(self, w, h):
        return self._ensure_gpu().device.create_texture(size=(w, h, 1), format=OUTPUT_FORMAT, usage=OUTPUT_USAGE)

    def _ensure_texture(self, w, h):
        if self._tex is None or self._size != (w, h):
            self._release_ring()
            if self._tex is not None:
                self._tex.destroy()
            self._tex = self.make_output_texture(w, h)
            self._size = (w, h)
        return self._tex

    def _ensure_ring(self, w, h):
        if self._ring_size == (w, h) and self._slots:
            return
        self._release_ring()
        self._stride = (w * 4 + 255) & ~255                      # bytes_per_row must be a multiple of 256
        device = self._ensure_gpu().device
        count = _RING if self.present_mode == "async" else 1
        self._slots = [_Slot(device.create_buffer(size=self._stride * h, usage="MAP_READ|COPY_DST"))
                       for _ in range(count)]
        self._ring_size = (w, h)

    def _release_ring(self):
        """Settle every pending map, then free the buffers. Nothing of the old size is ever shown afterwards."""
        self._poll.stop()
        self._waiting = None
        for s in self._slots:
            s.view = None
            try:
                if s.promise is not None:
                    s.promise.sync_wait()
                if s.buf.map_state == "mapped":
                    s.buf.unmap()
            except Exception:
                pass
            try:
                s.buf.destroy()
            except Exception:
                pass
        self._slots = []
        self._ring_size = (0, 0)
        self._display = None
        self._shown_frame = -1
        self._blitted_frame = -1

    def _dispose_gpu(self):
        self.release_surface()

    def release_surface(self):
        """Free the texture and buffers (hidden tab). The next show renders again."""
        self._kick_timer.stop()
        self._release_ring()
        if self._tex is not None:
            try:
                self._tex.destroy()
            except Exception:
                pass
        self._tex, self._size = None, (0, 0)
        self._dirty = True

    # ------------------------------------------------------------------ events
    def resizeEvent(self, event):
        self._dirty = True                     # before Qt's resize handling: QOpenGLWidget paints inside it
        super().resizeEvent(event)

    def showEvent(self, event):
        super().showEvent(event)
        self._dirty = True

    def hideEvent(self, event):
        self.release_surface()
        super().hideEvent(event)

    def _paint_surface(self, painter, w, h, partial):
        if self._display is not None and self._size == (w, h):
            if self._blitted_frame != self._shown_frame and self.present_mode == "async":
                # The poll already delivered a frame. Don't put another render callback
                # in front of its first blit, even when the next input has arrived.
                self._present(painter, w, h)
                if self._dirty and not self._kick_timer.isActive():
                    self.update()
                return
            if partial:
                # A tooltip can invalidate just a small rectangle. Leave any new map
                # to the poll, which will request a full repaint for the changed image.
                self._blit(painter, self._display.view, w, h)
                if self._dirty and not self._kick_timer.isActive():
                    self.update()
                return
        self._maybe_render(w, h)
        self._present(painter, w, h)

    # ------------------------------------------------------------------ render and read back
    def _frame_interval(self) -> float:
        hz = self.frame_cap_hz
        if hz is None:
            screen = self.screen()
            hz = float(screen.refreshRate()) if screen is not None else 60.0
        return 0.0 if not hz else 0.92 / hz

    def _maybe_render(self, w, h):
        if self.present_error:
            return
        need = self._dirty or self._tex is None or self._size != (w, h)
        if not need:
            return
        now = time.perf_counter()
        if self._display is not None and self._size == (w, h) and self._defer_frame(now):
            return
        self._kick_timer.stop()
        self._dirty = False                          # cleared first: update() calls made while rendering ask for the next frame
        self._last_render_t = now
        tex = self._ensure_texture(w, h)
        r0 = time.perf_counter()
        drew = self.render_frame(tex, w, h)
        r1 = time.perf_counter()
        self.stats["render_ms"] += (r1 - r0) * 1000.0
        if drew is False or tex is not self._tex:   # a callback may have hidden the tab
            return
        self.stats["renders"] += 1
        self._ensure_ring(w, h)
        slot = self._queue_copy(tex, w, h)
        slot.overlay = self._capture_overlay()
        self.stats["copy_ms"] += (time.perf_counter() - r1) * 1000.0
        if self.present_mode == "sync":
            self._take(self._slots[0])

    def _capture_overlay(self):
        """Optional frame-local state for translucent children."""
        return None

    def _drop_view(self, slot: _Slot):
        """Release the borrowed pixels before the buffer is reused."""
        if slot.view is not None:
            if self._display is slot:
                self._display = None
            slot.view = slot.overlay = None
            if slot.buf.map_state == "mapped":
                slot.buf.unmap()

    def _queue_copy(self, tex, w, h):
        gpu = self._ensure_gpu()
        slot = self._free_slot()
        self._drop_view(slot)
        enc = gpu.device.create_command_encoder()
        enc.copy_texture_to_buffer({"texture": tex, "mip_level": 0, "origin": (0, 0, 0)},
                                   {"buffer": slot.buf, "offset": 0, "bytes_per_row": self._stride, "rows_per_image": h},
                                   (w, h, 1))
        gpu.queue.submit([enc.finish()])
        slot.promise = slot.buf.map_async("READ")
        slot.frame, slot.w, slot.h = self._frame, w, h
        self._frame += 1
        return slot

    def _free_slot(self) -> _Slot:
        # Use the spare first. If the next frame is already in flight we can recycle the
        # displayed slot: _present settles that previous submission before it needs pixels.
        for s in self._slots:
            if s.promise is None and s is not self._display:
                return s
        if self._display is not None:
            return self._display
        oldest = min(self._slots, key=lambda s: s.frame)
        self._take(oldest)
        return oldest

    def _take(self, slot: _Slot):
        """Promote a completed map directly. No intermediate full-frame CPU copy."""
        promise, slot.promise = slot.promise, None
        t0 = time.perf_counter()
        promise.sync_wait()
        self.stats["wait_ms"] += (time.perf_counter() - t0) * 1000.0
        try:
            if slot.frame > self._shown_frame and (slot.w, slot.h) == self._ring_size:
                if self._display is not None:
                    self._drop_view(self._display)
                slot.view = slot.buf.read_mapped(copy=False)
                self._display = slot
                self._shown_frame = slot.frame
                self._frame_shown()
        finally:
            if slot.view is None and slot.buf.map_state == "mapped":
                slot.buf.unmap()

    def _frame_shown(self):
        """A newer frame is now the one to paint (before Qt is asked to paint it)."""

    def _request_overlay_repaint(self, widget):
        """Ask Qt to repaint an overlay child for the frame just shown (overridden by GpuWidget's swapchain path)."""
        widget.update()

    def _collect(self, wait_below=None):
        """Take every completed map; with ``wait_below`` also wait for frames older than that number."""
        for s in sorted((s for s in self._slots if s.promise is not None), key=lambda s: s.frame):
            if (wait_below is not None and s.frame < wait_below) or _promise_done(s.promise):
                self._take(s)

    def _pending(self) -> bool:
        return any(s.promise is not None for s in self._slots)

    def _poll_pending(self):
        if not self._slots:
            return
        before = self._shown_frame
        try:
            self._collect()
        except Exception as exc:
            self.on_present_error(f"{type(exc).__name__}: {exc}")
            return
        if self._shown_frame != before:
            self.request_present_only()
        self._schedule_poll()

    @Slot(object)
    def _map_ready(self, event):
        # A paint, resize, mode switch or hide may already have retired this map.
        if event is self._waiting:
            self._waiting = None
            self._poll_pending()

    def _schedule_poll(self):
        # _present has already settled all but the newest submission. Wait off
        # the GUI thread for its notification, never for the pixels themselves.
        promise = next((s.promise for s in self._slots if s.promise is not None), None)
        if promise is None:
            self._waiting = None
            self._poll.stop()
            return
        event = getattr(promise, "_thread_event", None)
        if event is not None and not self.isHidden():
            if event is self._waiting:
                return
            if QThreadPool.globalInstance().tryStart(partial(self._wake.wait, event)):
                self._waiting = event
                self._poll.stop()
                return
        # No spare pool thread, or no native notification. Keep the timer path.
        self._waiting = None
        if not self._poll.isActive():
            self._poll.start(1)

    # ------------------------------------------------------------------ present
    def _blit(self, painter, data, w, h):
        dpr = self.devicePixelRatioF()
        img = QImage(data, w, h, self._stride, QImage.Format_RGBX8888)
        img.setDevicePixelRatio(dpr)
        if img.deviceIndependentSize().width() < self.width() or img.deviceIndependentSize().height() < self.height():
            painter.fillRect(self.rect(), self.background)
        t0 = time.perf_counter()
        painter.drawImage(QPointF(0, 0), img)
        self.stats["draw_ms"] += (time.perf_counter() - t0) * 1000.0
        del img

    def _clear(self, painter):
        painter.fillRect(self.rect(), self.background)

    def _present(self, painter, w, h):
        if self.present_mode == "async" and self._pending():
            self._collect(wait_below=self._frame - 1)  # at most one frame behind
            if self._display is None:                 # first frame or just resized
                self._collect(wait_below=self._frame)
        slot = self._display
        if slot is not None and (slot.w, slot.h) == (w, h):
            self._blit(painter, slot.view, w, h)
            self._blitted_frame = slot.frame
        else:
            self._clear(painter)
        self._schedule_poll()

    # ------------------------------------------------------------------ for tests and screenshots
    def present_image(self) -> np.ndarray:
        """Render now (when a frame was requested) and return the (h, w, 4) uint8 pixels the presenter would paint, read
        back through the active present mode's path."""
        w, h = self._physical_size()
        saved, self.frame_cap_hz = self.frame_cap_hz, 0
        try:
            self._maybe_render(w, h)
        finally:
            self.frame_cap_hz = saved
        if not self._slots:
            raise RuntimeError("nothing has been rendered")
        if self.present_mode == "async":
            self._collect(wait_below=self._frame)
            self._waiting = None
            self._poll.stop()
        if self._blitted_frame != self._shown_frame and self.isVisible():
            self.request_present_only()
        raw = np.frombuffer(self._display.view, dtype=np.uint8)
        return raw.reshape(h, self._stride)[:, :w * 4].reshape(h, w, 4).copy()


# ---------------------------------------------------------------------- the swapchain (module docstring)
SWAPCHAIN_FORMATS = ("bgra8unorm", "rgba8unorm")
_RENDER_ATTACHMENT = 0x10
_COMPOSE_WGSL = """
@group(0) @binding(0) var scene: texture_2d<f32>;
@group(0) @binding(1) var chrome: texture_2d<f32>;

@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}

// The frame with the window's widgets over it, blended as Qt blends them: the chrome holds premultiplied pixels.
@fragment fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let p = vec2<i32>(pos.xy);
    let s = textureLoad(scene, min(p, vec2<i32>(textureDimensions(scene)) - 1), 0).rgb;
    let c = textureLoad(chrome, p, 0);
    return vec4<f32>(s * (1.0 - c.a) + c.rgb, 1.0);
}
"""
_user32 = None
_surface_checked: dict = {}


def _win32():
    """(user32 with the signatures used here, ctypes, ctypes.wintypes)."""
    global _user32
    if _user32 is None:
        import ctypes
        from ctypes import wintypes
        u = ctypes.WinDLL("user32")
        u.EnableWindow.argtypes = (wintypes.HWND, wintypes.BOOL)
        u.IsWindowEnabled.argtypes = (wintypes.HWND,)
        u.GetWindowLongPtrW.argtypes = (wintypes.HWND, ctypes.c_int)
        u.GetWindowLongPtrW.restype = ctypes.c_ssize_t
        u.SetWindowLongPtrW.argtypes = (wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t)
        u.SetWindowLongPtrW.restype = ctypes.c_ssize_t
        u.GetClientRect.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.RECT))
        u.GetAncestor.argtypes = (wintypes.HWND, wintypes.UINT)
        u.GetAncestor.restype = wintypes.HWND
        u.MapWindowPoints.argtypes = (wintypes.HWND, wintypes.HWND, ctypes.POINTER(wintypes.POINT), wintypes.UINT)
        _user32 = (u, ctypes, wintypes)
    return _user32


def _client_size(hwnd) -> tuple[int, int]:
    u, ctypes, wintypes = _win32()
    rc = wintypes.RECT()
    u.GetClientRect(hwnd, ctypes.byref(rc))
    return rc.right - rc.left, rc.bottom - rc.top


def _origin_in_root(hwnd) -> tuple[int, int]:
    """Where the child window's pixels start in its top-level window's client area, which the backing store covers."""
    u, ctypes, wintypes = _win32()
    pt = wintypes.POINT(0, 0)
    u.MapWindowPoints(hwnd, u.GetAncestor(hwnd, 2), ctypes.byref(pt), 1)        # 2: GA_ROOT
    return pt.x, pt.y


def _store_image(store):
    """The backing store's QImage when it has the premultiplied alpha the swapchain composes with, else None."""
    device = store.paintDevice() if store is not None else None
    if device is None or device.devType() != 3:                                 # 3: QInternal::Image
        return None
    image = device if isinstance(device, QImage) else shiboken6.wrapInstance(shiboken6.getCppPointer(device)[0], QImage)
    return image if image.format() == QImage.Format_ARGB32_Premultiplied else None


def _paints_store(painter, window) -> bool:
    """Whether ``painter`` draws into ``window``'s backing store (a Qt repaint), not into a grab() or render() image."""
    engine = painter.paintEngine()
    store = window.backingStore()
    device = engine.paintDevice() if engine is not None else None
    target = store.paintDevice() if store is not None else None
    return (device is not None and target is not None
            and shiboken6.getCppPointer(device)[0] == shiboken6.getCppPointer(target)[0])


def _surface_format(ctx, gpu) -> str:
    caps = ctx._get_capabilities(gpu.adapter)
    fmt = next((f for f in SWAPCHAIN_FORMATS if f in caps["formats"]), None)
    if fmt is None or not caps["usages"] & _RENDER_ATTACHMENT or "opaque" not in caps["alpha_modes"]:
        raise RuntimeError(f"the window surface cannot take the frames: {caps}")
    return fmt


def _swapchain_setting() -> str:
    """ANATOMY_WGPU_SWAPCHAIN: "1" on wherever the surface can be made, "0" off, unset = "auto"."""
    v = (os.environ.get("ANATOMY_WGPU_SWAPCHAIN") or "auto").strip().lower()
    return "1" if v in ("1", "on", "yes", "true") else "0" if v in ("0", "off", "no", "false") else "auto"


def swapchain_wanted() -> bool:
    """Whether a GpuWidget may present through a swapchain: only on Qt's Windows platform, unless
    ANATOMY_WGPU_SWAPCHAIN=0. Which adapters actually use it is swapchain_unavailable's call ("auto": discrete GPUs
    only); otherwise frames are copied through the CPU as before."""
    if sys.platform != "win32" or _swapchain_setting() == "0":
        return False
    app = QGuiApplication.instance()
    return app is not None and app.platformName() == "windows"


def swapchain_unavailable(gpu: Gpu) -> str:
    """Why ``gpu``'s adapter cannot present to a window here, "" when it can. Checked once per process on a window that
    is never shown, so app/gpu/atlas_viewport.try_create can still choose the view that Qt composes with OpenGL."""
    if not swapchain_wanted():
        return "the swapchain is off here"
    # Integrated Vulkan can present black on a display driven by another GPU. Keep the copy path in auto.
    if _swapchain_setting() == "auto" and gpu.adapter_type != "DiscreteGPU":
        return "the swapchain is used on discrete GPUs only (ANATOMY_WGPU_SWAPCHAIN=1 forces it)"
    key = id(gpu.adapter)
    if key not in _surface_checked:
        window = QWindow()
        try:
            import wgpu
            ctx = wgpu.gpu.get_canvas_context({"window": int(window.winId()), "vsync": True})
            try:
                _surface_format(ctx, gpu)
                _surface_checked[key] = ""
            finally:
                ctx._release()
        except Exception as exc:                       # noqa: BLE001 - any failure means "copy the frames"
            _surface_checked[key] = f"{type(exc).__name__}: {exc}"
        finally:
            window.destroy()
    return _surface_checked[key]


class _ChromeWatch(QObject):
    """Tells each swapchain view where Qt repainted its window over it: an application event filter on paint events,
    installed only while a swapchain view is shown. Whatever paints over a view (its label layer, a floating panel, also
    an opaque one, which Qt paints without repainting the view under it) has to reach the view's chrome texture."""

    def __init__(self):
        super().__init__()
        self.views = []

    def add(self, view):
        if not any(v is view for v in self.views):
            if not self.views:
                QCoreApplication.instance().installEventFilter(self)
            self.views.append(view)

    def remove(self, view):
        self.views = [v for v in self.views if v is not view]
        app = QCoreApplication.instance()
        if not self.views and app is not None:
            app.removeEventFilter(self)

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Paint:
            for view in tuple(self.views):
                view._chrome_painted(obj, event)
        return False


_watch: _ChromeWatch | None = None


def _chrome_watch() -> _ChromeWatch:
    global _watch
    if _watch is None:
        _watch = _ChromeWatch()
    return _watch


class _Swapchain(QObject):
    """A wgpu surface on a native child window that covers a GpuWidget (module docstring, "swapchain").

    The child window is disabled, so Windows hands its mouse input to the top-level window and Qt routes it to the
    widget under the pointer as before; the container is transparent for Qt's mouse events and takes no focus."""

    def __init__(self, view, gpu):
        super().__init__()
        self.gpu = gpu
        self.vsync = QSurfaceFormat.defaultFormat().swapInterval() >= 1    # the swap interval the OpenGL views use
        self.window = QWindow()
        self.container = QWidget.createWindowContainer(self.window, view)
        self.container.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.container.setFocusPolicy(Qt.NoFocus)
        self.container.setGeometry(view.rect())
        self.container.lower()                 # under the label layer and the view's other children
        self.container.show()
        self.ctx = None
        self.hwnd = 0
        self.format = None
        self.size = (0, 0)
        self.chrome = None                     # bgra8unorm: the window's pixels over the view, premultiplied
        self.dirty = QRegion()                 # view rectangles (logical pixels) the chrome texture still lacks
        self.pipeline = None
        self.bind = None
        self.bound = (None, None)              # the scene and chrome textures in ``bind``
        self.stats = {"presents": 0, "skipped": 0, "upload_ms": 0.0, "present_ms": 0.0}
        # The view has painted into the window's backing store: before that the store may have no image to read.
        self.store_ready = False
        self.window.installEventFilter(self)

    def eventFilter(self, obj, event):
        # The native window is about to go (the widget is deleted, or moved to another window) or was made anew: a
        # surface must never outlive its window. The next frame makes one for the new window, once Qt has painted the
        # new top-level window's backing store.
        if event.type() == QEvent.PlatformSurface:
            self.store_ready = False
            self.suspend()
        return False

    def suspend(self):
        """Free the surface and the chrome (hidden view); the next present makes them again."""
        ctx, self.ctx = self.ctx, None
        self.hwnd, self.size = 0, (0, 0)
        self.bind, self.bound = None, (None, None)
        if self.chrome is not None:
            self.chrome.destroy()
            self.chrome = None
        if ctx is not None:
            try:
                if ctx.get_configuration() is not None:
                    ctx.unconfigure()
            finally:
                ctx._release()

    def close(self):
        """Give the window up (the view goes back to copying frames)."""
        self.suspend()
        self.container.hide()
        self.container.deleteLater()

    def _ensure(self, view) -> bool:
        hwnd = int(self.window.winId())
        u = _win32()[0]
        if self.ctx is None or hwnd != self.hwnd:
            import wgpu
            self.suspend()
            # WS_EX_TRANSPARENT (0x20): Qt finds the window under a captured pointer with CWP_SKIPTRANSPARENT, and this
            # one must not take the view's enter and leave events or its cursor while a drag holds the mouse.
            u.SetWindowLongPtrW(hwnd, -20, u.GetWindowLongPtrW(hwnd, -20) | 0x20)          # -20: GWL_EXSTYLE
            ctx = wgpu.gpu.get_canvas_context({"window": hwnd, "vsync": self.vsync})
            try:
                fmt = _surface_format(ctx, self.gpu)
            except BaseException:
                ctx._release()
                raise
            if fmt != self.format:
                self.format, self.pipeline = fmt, None
            self.ctx, self.hwnd = ctx, hwnd
        if u.IsWindowEnabled(hwnd):            # disabled: Windows gives its mouse input to the window under it
            u.EnableWindow(hwnd, False)
        size = _client_size(hwnd)
        if size[0] < 1 or size[1] < 1:
            return False
        if size != self.size:
            self.ctx.set_physical_size(*size)
            if self.ctx.get_configuration() is None:
                self.ctx.configure(device=self.gpu.device, format=self.format, usage="RENDER_ATTACHMENT",
                                   alpha_mode="opaque")
            if self.chrome is not None:
                self.chrome.destroy()
            self.chrome = self.gpu.device.create_texture(size=(size[0], size[1], 1), format="bgra8unorm",
                                                         usage="TEXTURE_BINDING|COPY_DST")
            self.size = size
            self.dirty = QRegion(view.rect())
        return True

    def _upload(self, view):
        """Copy the backing store's pixels over the view where Qt repainted them since the last present."""
        if self.dirty.isEmpty():
            return
        dirty, self.dirty = self.dirty, QRegion()
        image = _store_image(view.window().backingStore())
        if image is None:
            raise RuntimeError("the window's backing store is not a premultiplied image")
        ox, oy = _origin_in_root(self.hwnd)
        dpr = view.devicePixelRatioF()
        w, h = self.size
        iw, ih, bpl = image.width(), image.height(), image.bytesPerLine()
        bits = image.constBits()
        for r in (dirty if dirty.rectCount() <= 16 else (dirty.boundingRect(),)):
            x0 = max(math.floor(r.x() * dpr), -ox, 0)
            y0 = max(math.floor(r.y() * dpr), -oy, 0)
            x1 = min(math.ceil((r.x() + r.width()) * dpr), w, iw - ox)
            y1 = min(math.ceil((r.y() + r.height()) * dpr), h, ih - oy)
            if x1 > x0 and y1 > y0:
                self.gpu.queue.write_texture({"texture": self.chrome, "origin": (x0, y0, 0)}, bits,
                                             {"offset": (oy + y0) * bpl + (ox + x0) * 4, "bytes_per_row": bpl},
                                             (x1 - x0, y1 - y0, 1))

    def present(self, view, scene) -> bool:
        """Lay the window's pixels over ``scene`` (the frame) and show the result. False when the window shows nothing
        now (minimised, zero-sized)."""
        if not self.store_ready or not self._ensure(view):
            return False
        t0 = time.perf_counter()
        self._upload(view)
        t1 = time.perf_counter()
        import wgpu
        try:
            target = self.ctx.get_current_texture()
        except wgpu.DrawCancelled:
            self.stats["skipped"] += 1
            return False
        device = self.gpu.device
        if self.pipeline is None:
            module = device.create_shader_module(code=_COMPOSE_WGSL)
            self.pipeline = device.create_render_pipeline(
                layout="auto", vertex={"module": module, "entry_point": "vs"},
                fragment={"module": module, "entry_point": "fs", "targets": [{"format": self.format}]},
                primitive={"topology": "triangle-list"})
            self.bind = None
        if self.bind is None or self.bound[0] is not scene or self.bound[1] is not self.chrome:
            self.bind = device.create_bind_group(layout=self.pipeline.get_bind_group_layout(0), entries=[
                {"binding": 0, "resource": scene.create_view()},
                {"binding": 1, "resource": self.chrome.create_view()}])
            self.bound = (scene, self.chrome)
        enc = device.create_command_encoder()
        rp = enc.begin_render_pass(color_attachments=[{"view": target.create_view(), "load_op": "clear",
                                                       "store_op": "store", "clear_value": (0, 0, 0, 1)}])
        rp.set_pipeline(self.pipeline)
        rp.set_bind_group(0, self.bind)
        rp.draw(3)
        rp.end()
        self.gpu.queue.submit([enc.finish()])
        self.ctx.present()
        st = self.stats
        st["presents"] += 1
        st["upload_ms"] += (t1 - t0) * 1000.0
        st["present_ms"] += (time.perf_counter() - t1) * 1000.0
        return True


class GpuWidget(_FramePresenter, QWidget):
    """Presents each frame through a swapchain where it can, else paints it with QPainter into the window's backing
    store (module docstring)."""

    def __init__(self, parent=None, present_mode: str | None = None, gpu: Gpu | None = None):
        QWidget.__init__(self, parent)
        self.setAttribute(Qt.WA_OpaquePaintEvent, True)
        self.setAttribute(Qt.WA_NoSystemBackground, True)
        self._swap: _Swapchain | None = None
        self._swap_wanted = swapchain_wanted()       # False after a failure: frames are copied from then on
        self._presenting = False
        self._awaiting_chrome = False
        self._init_presenter(present_mode, gpu)
        self._chrome_timer = QTimer(self)
        self._chrome_timer.setSingleShot(True)
        self._chrome_timer.timeout.connect(self._swap_chrome)

    # ------------------------------------------------------------------ the swapchain's lifecycle
    def showEvent(self, event):
        super().showEvent(event)
        if self._swap_wanted and self._swap is None:
            try:
                gpu = self._ensure_gpu()
                reason = swapchain_unavailable(gpu)
                if reason:
                    self._swap_wanted = False
                    _LOG.debug("Using the copy presenter: %s", reason)
                else:
                    self._swap = _Swapchain(self, gpu)
            except Exception as exc:
                self._swap_failed(exc)
        if self._swap is not None:
            _chrome_watch().add(self)
            self.update()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._swap is not None:
            self._swap.container.setGeometry(self.rect())

    def release_surface(self):
        if self._swap is not None:
            self._awaiting_chrome = False
            self._chrome_timer.stop()
            _chrome_watch().remove(self)
            self._swap.suspend()
        super().release_surface()

    def _swap_failed(self, exc):
        _LOG.warning("Presenting through a wgpu swapchain failed; copying frames through the CPU instead: %s", exc)
        swap, self._swap = self._swap, None
        self._swap_wanted = False
        self._awaiting_chrome = False
        self._chrome_timer.stop()
        _chrome_watch().remove(self)
        if swap is not None:
            try:
                swap.close()
            except Exception:
                pass
        self._release_ring()
        self._dirty = True
        QWidget.update(self)

    # ------------------------------------------------------------------ requests
    def _schedule_swap_kick(self):
        if self.isVisible() and not self._defer_frame(time.perf_counter()):
            if not self._kick_timer.isActive() or self._kick_timer.remainingTime() > 0:
                self._kick_timer.start(0)

    def update(self, *args):
        if self._swap is None or args:
            return super().update(*args)
        self._dirty = True
        if not self._awaiting_chrome:
            self._schedule_swap_kick()

    def _kick_frame(self):
        if self._swap is None:
            return super()._kick_frame()
        if self._dirty and not self._awaiting_chrome:
            self._swap_frame()

    def request_present_only(self):
        if self._swap is None:
            return super().request_present_only()
        if not self._chrome_timer.isActive() or self._chrome_timer.remainingTime() > 0:
            self._chrome_timer.start(0)

    def _request_overlay_repaint(self, widget):
        widget.update()
        if (self._swap is not None and self._presenting and widget.isVisible()
                and widget.updatesEnabled() and not self.window().isMinimized()):
            # Let Qt's normal event loop process WM_TIMER / input and deliver UpdateRequest to paint the overlay
            # (calling sendPostedEvents synchronously inside the 0-ms kick timer starves WM_TIMER on Windows).
            # _chrome_painted shortens _chrome_timer to 0 once painting runs; the 30 ms fallback prevents wedging
            # if Qt suppresses a paint (e.g. an obscured window).
            self._awaiting_chrome = True
            self._chrome_timer.start(30)

    def _frame_interval(self) -> float:
        if self._swap is not None and self.frame_cap_hz is None and self._swap.vsync:
            return 0.0                 # the swapchain's vsync paces the frames, as the OpenGL views' swap does
        return super()._frame_interval()

    def _chrome_painted(self, widget, event):
        """_ChromeWatch: ``widget`` is being painted; note the part that lies over this view."""
        swap = self._swap
        if swap is None or not widget.isWidgetType() or widget is swap.container:
            return
        window = self.window()
        if widget.window() is not window:
            return
        offset = widget.mapTo(window, QPoint(0, 0)) - self.mapTo(window, QPoint(0, 0))
        region = event.region().translated(offset).intersected(self.rect())
        if region.isEmpty():
            return
        swap.dirty += region
        if not self._presenting and (not self._chrome_timer.isActive() or self._chrome_timer.remainingTime() > 0):
            self._chrome_timer.start(0)

    # ------------------------------------------------------------------ frames through the swapchain
    def _swap_render(self, w, h) -> bool:
        """Draw a frame into the texture. It is the frame shown from then on: no copy, no ring."""
        self._kick_timer.stop()
        self._dirty = False                          # cleared first: update() calls made while rendering ask for the next frame
        self._last_render_t = time.perf_counter()
        tex = self._ensure_texture(w, h)
        r0 = time.perf_counter()
        drew = self.render_frame(tex, w, h)
        self.stats["render_ms"] += (time.perf_counter() - r0) * 1000.0
        if drew is False or tex is not self._tex:   # a callback may have hidden the tab
            return False
        self.stats["renders"] += 1
        slot = _Slot(None)
        slot.frame, slot.w, slot.h, slot.overlay = self._frame, w, h, self._capture_overlay()
        self._frame += 1
        self._display = slot
        self._shown_frame = self._blitted_frame = slot.frame
        self._frame_shown()
        return True

    def _swap_chrome(self):
        """Present a frame deferred for its overlay repaint, or compose newly painted chrome over the current frame."""
        if not self._awaiting_chrome:
            self._swap_frame()
            return
        self._awaiting_chrome = False
        swap = self._swap
        if swap is None or self._presenting or self.present_error or not self.isVisible() or not self.updatesEnabled():
            return
        w, h = self._physical_size()
        if self._display is None or self._tex is None or self._size != (w, h):
            self._swap_frame()
            return
        t0 = time.perf_counter()
        self._presenting = True
        try:
            swap.present(self, self._tex)
        except Exception as exc:
            self._swap_failed(exc)
            return
        finally:
            self._presenting = False
            self.stats["paints"] += 1
            self.stats["paint_ms"] += (time.perf_counter() - t0) * 1000.0
        if self._dirty:
            self._schedule_swap_kick()

    def _swap_frame(self):
        """Draw a frame if one was asked for, let Qt paint what lies over the view, and present both."""
        swap = self._swap
        if swap is None or self._presenting or self.present_error or not self.isVisible() or not self.updatesEnabled():
            return
        t0 = time.perf_counter()
        self._presenting = True
        presented = False
        try:
            w, h = self._physical_size()
            if self._dirty or self._tex is None or self._size != (w, h):
                same_size = self._tex is not None and self._size == (w, h)
                if not (same_size and self._defer_frame(t0)):   # deferred: show the new chrome over the last frame
                    try:
                        self._swap_render(w, h)
                    except Exception as exc:
                        self.on_present_error(f"{type(exc).__name__}: {exc}")
                        return
            if self._display is None:                   # nothing drawn yet at this size
                return
            if self._awaiting_chrome:
                # Hold off the next kick until Qt paints the overlay and _swap_chrome presents this frame.
                self._kick_timer.stop()
                return
            try:
                swap.present(self, self._tex)
                presented = True
            except Exception as exc:
                self._swap_failed(exc)
        finally:
            self._presenting = False
            if presented:
                self.stats["paints"] += 1
            self.stats["paint_ms"] += (time.perf_counter() - t0) * 1000.0

    def _swap_current(self) -> bool:
        """Render now when a frame was asked for, whatever the frame cap; the chrome timer presents it."""
        w, h = self._physical_size()
        if self._dirty or self._tex is None or self._size != (w, h):
            if self._swap_render(w, h) and not self._chrome_timer.isActive():
                self._chrome_timer.start(0)
        return self._display is not None

    def _read_frame(self) -> np.ndarray:
        """The (h, w, 4) pixels of the texture, read back."""
        w, h = self._size
        data = self._ensure_gpu().queue.read_texture({"texture": self._tex, "mip_level": 0, "origin": (0, 0, 0)},
                                                     {"offset": 0, "bytes_per_row": w * 4}, (w, h, 1))
        return np.frombuffer(data, dtype=np.uint8).reshape(h, w, 4)

    def present_image(self) -> np.ndarray:
        if self._swap is None:
            return super().present_image()
        if not self._swap_current():
            raise RuntimeError("nothing has been rendered")
        return self._read_frame().copy()

    # ------------------------------------------------------------------ paint
    def paintEvent(self, event):
        if self._swap is not None:
            self._paint_swap(event)
            return
        t0 = time.perf_counter()
        w, h = self._physical_size()
        painter = QPainter(self)
        try:
            partial_paint = ((event.rect() != self.rect() or event.region().rectCount() > 1)
                             and event.region() != self.visibleRegion())
            before = self._blitted_frame
            self._paint_surface(painter, w, h, partial_paint)
            if partial_paint and self._blitted_frame != before:
                # Qt clipped drawImage to the damaged region. A scene change here
                # needs one full update, even if the last pending map was consumed.
                self.request_present_only()
        except Exception as exc:                     # a Qt paint handler must never raise
            self.on_present_error(f"{type(exc).__name__}: {exc}")
        finally:
            painter.end()
        st = self.stats
        st["paints"] += 1
        st["paint_ms"] += (time.perf_counter() - t0) * 1000.0

    def _paint_swap(self, event):
        painter = QPainter(self)
        try:
            if _paints_store(painter, self.window()):
                # The window's backing store: a transparent hole. The swapchain shows the frame there, with what Qt
                # paints over the view laid on top (_Swapchain.present).
                painter.setCompositionMode(QPainter.CompositionMode_Source)
                painter.fillRect(event.rect(), Qt.transparent)
                self._swap.store_ready = True
            elif self._swap_current():
                # grab() or render(): the frame itself, read back.
                pixels = self._read_frame()
                h, w = pixels.shape[:2]
                image = QImage(pixels.data, w, h, w * 4, QImage.Format_RGBX8888)
                image.setDevicePixelRatio(self.devicePixelRatioF())
                painter.fillRect(self.rect(), self.background)
                painter.drawImage(QPointF(0, 0), image)
                del image
            else:
                painter.fillRect(self.rect(), self.background)
        except Exception as exc:                     # a Qt paint handler must never raise
            self.on_present_error(f"{type(exc).__name__}: {exc}")
        finally:
            painter.end()


_GL_VERTEX = """#version 330 core
void main() {
    vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
"""
_GL_FRAGMENT = """#version 330 core
uniform sampler2D image;
uniform ivec2 size;      // the frame; the texture's rows keep the readback's padding
uniform int top;         // the framebuffer's top row: OpenGL counts rows from the bottom, the frame from the top
uniform vec3 background;
out vec4 color;
void main() {
    ivec2 p = ivec2(int(gl_FragCoord.x), top - int(gl_FragCoord.y));
    color = all(lessThan(p, size)) ? vec4(texelFetch(image, p, 0).rgb, 1.0) : vec4(background, 1.0);
}
"""


class GlGpuWidget(_FramePresenter, QOpenGLWidget):
    """Uploads each frame to an OpenGL texture that Qt composes with the window on the GPU (module docstring)."""

    def __init__(self, parent=None, present_mode: str | None = None, gpu: Gpu | None = None):
        QOpenGLWidget.__init__(self, parent)
        self._init_presenter(present_mode, gpu)
        self._gl = None                        # this context's program, texture and framebuffer; made on first use
        self._gl_frame = -1                    # the frame in the texture

    def initializeGL(self):
        self._gl = None                        # a new context: the first show, or the widget moved to another window

    def _frame_interval(self) -> float:
        # With a vsync'd swap (the app's default format) the swap paces frames, as it does the OpenGL views: a timer
        # with millisecond resolution set below the refresh interval only loses frames against it.
        if self.frame_cap_hz is None and self.format().swapInterval() >= 1:
            return 0.0
        return super()._frame_interval()

    def paintGL(self):
        t0 = time.perf_counter()
        try:
            w, h = self._physical_size()
            self._paint_surface(None, w, h, False)
            if self._dirty and self._size == (w, h) and self._can_submit():
                # Draw the next frame now, not after the swap: the GPU works on it while Qt composes the window and
                # waits for the screen, and the next paint finds it ready.
                self._maybe_render(w, h)
                self._schedule_poll()
        except Exception as exc:               # a Qt paint handler must never raise
            self.on_present_error(f"{type(exc).__name__}: {exc}")
        st = self.stats
        st["paints"] += 1
        st["paint_ms"] += (time.perf_counter() - t0) * 1000.0

    def _gl_target(self):
        g = self._gl
        if g is None:
            ctx = moderngl.create_context()
            prog = ctx.program(vertex_shader=_GL_VERTEX, fragment_shader=_GL_FRAGMENT)
            g = self._gl = {"ctx": ctx, "prog": prog, "vao": ctx.vertex_array(prog, []), "tex": None,
                            "fbo": None, "fbo_key": None}
        fid = self.defaultFramebufferObject()
        key = (fid, self.width(), self.height(), self.devicePixelRatioF())
        if g["fbo_key"] != key:                # detect_framebuffer records the size it sees
            g["fbo"], g["fbo_key"] = g["ctx"].detect_framebuffer(fid), key
        return g

    def _clear(self, painter):
        c = self.background
        self._gl_target()["fbo"].clear(c.redF(), c.greenF(), c.blueF(), 1.0)

    def _blit(self, painter, data, w, h):
        g = self._gl_target()
        size = (self._stride // 4, h)          # one upload of the padded rows, no repacking
        if g["tex"] is None or g["tex"].size != size:
            if g["tex"] is not None:
                g["tex"].release()
            g["tex"] = g["ctx"].texture(size, 4)
            self._gl_frame = -1
        frame = self._display.frame
        if self._gl_frame != frame:
            t0 = time.perf_counter()
            g["tex"].write(data)
            self._gl_frame = frame
            self.stats["draw_ms"] += (time.perf_counter() - t0) * 1000.0
        fbo, prog, c = g["fbo"], g["prog"], self.background
        fbo.use()
        prog["size"].value = (w, h)
        prog["top"].value = fbo.height - 1
        prog["background"].value = (c.redF(), c.greenF(), c.blueF())
        g["tex"].use(0)
        g["vao"].render(moderngl.TRIANGLES, vertices=3)
