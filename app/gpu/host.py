"""GpuWidget: a Qt widget that shows what a wgpu renderer draws into an offscreen texture.

There is no window surface. The widget owns one rgba8unorm texture of the widget's physical size (logical size x
devicePixelRatioF), asks a callback to fill it, copies it to a mappable buffer and paints the pixels with
QPainter.drawImage using a QImage whose devicePixelRatio maps it 1:1 to physical pixels. Because it is an ordinary
QWidget, child widgets (the model viewer's translucent label Overlay) stay on top and blend normally; the swapchain
route from the embedding spike mis-blended partial alpha under child widgets, this one does not.

Two present modes (``present_mode`` or ANATOMY_PRESENT_MODE):

``sync``   render, copy, map and wait, paint the same frame. No latency, but CPU and GPU never overlap.
``async``  two buffers in a ring. A frame is mapped asynchronously and the newest completed one is painted; before
           painting, the previous frame is waited for, so the picture is at most one frame behind and the CPU
           prepares frame N+1 while the GPU draws frame N. Map completion wakes Qt for the last frame.

Rendering happens only after ``update()`` (or a resize or show). Keep the last completed buffer mapped for Qt
repaints in both modes. The QImage only borrows it during drawImage, before any reuse or teardown.
"""
from __future__ import annotations

from functools import partial
import math
import os
import time
import weakref

import numpy as np
from PySide6.QtCore import QObject, QPointF, Qt, QThreadPool, QTimer, Signal, Slot
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtWidgets import QWidget

from .device import Gpu, get_gpu

PRESENT_MODES = ("sync", "async")
DEFAULT_PRESENT_MODE = "async"             # chosen from tools/perf/gpu/present_bench.py numbers
OUTPUT_FORMAT = "rgba8unorm"
OUTPUT_USAGE = "RENDER_ATTACHMENT|COPY_SRC|TEXTURE_BINDING"
_RING = 2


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


class GpuWidget(QWidget):
    presentFailed = Signal(str)

    def __init__(self, parent=None, present_mode: str | None = None, gpu: Gpu | None = None):
        QWidget.__init__(self, parent)
        self.setAttribute(Qt.WA_OpaquePaintEvent, True)
        self.setAttribute(Qt.WA_NoSystemBackground, True)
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
        QWidget.resizeEvent(self, event)
        self._dirty = True

    def showEvent(self, event):
        QWidget.showEvent(self, event)
        self._dirty = True

    def hideEvent(self, event):
        self.release_surface()
        QWidget.hideEvent(self, event)

    def paintEvent(self, event):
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
        finally:
            if slot.view is None and slot.buf.map_state == "mapped":
                slot.buf.unmap()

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
            painter.fillRect(self.rect(), self.background)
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
