"""Presenter scheduling and ownership with controllable maps. No adapter, render or visible window."""
import os
import unittest
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from app.gpu import host


class Timer:
    def __init__(self):
        self.starts = []
        self.delay = None

    def start(self, delay):
        self.starts.append(delay)
        self.delay = delay

    def isActive(self):
        return self.delay is not None

    def remainingTime(self):
        return self.delay

    def stop(self):
        self.delay = None

    def fire(self, callback):
        assert self.isActive()
        self.stop()
        callback()


class Buffer:
    """Invalidate the borrowed memoryview on unmap, as wgpu-py does."""
    def __init__(self, size, usage):
        self.data = bytearray(size)
        self.map_state = "unmapped"
        self.borrow = None
        self.destroyed = False
        self.waits = 0

    def map_async(self, mode):
        assert mode == "READ" and self.map_state == "unmapped" and not self.destroyed
        self.map_state = "pending"
        self.ready = Event()
        return SimpleNamespace(_thread_event=self.ready, sync_wait=self.resolve)

    def resolve(self):
        assert self.map_state == "pending"
        self.waits += int(not self.ready.is_set())
        self.map_state = "mapped"

    def read_mapped(self, copy):
        assert self.map_state == "mapped" and not copy and self.borrow is None
        self.borrow = memoryview(self.data).toreadonly()
        return self.borrow

    def unmap(self):
        assert self.map_state == "mapped"
        if self.borrow is not None:
            self.borrow.release()
            self.borrow = None
        self.map_state = "unmapped"

    def destroy(self):
        assert self.map_state == "unmapped"
        self.destroyed = True


class ScheduleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.now = 10.0
        self.enterContext(patch.object(host, "time", SimpleNamespace(perf_counter=lambda: self.now)))
        self.enterContext(patch.dict(os.environ, ANATOMY_PRESENT_MODE="async"))
        gpu = SimpleNamespace(device=Mock(create_buffer=Buffer), queue=Mock())
        w = self.w = host.GpuWidget(gpu=gpu)
        self.addCleanup(w.deleteLater)
        self.addCleanup(w.release_surface)
        self.assertEqual(w._kick_timer.timerType(), Qt.PreciseTimer)
        w._kick_timer, w._poll = Timer(), Timer()
        w.frame_cap_hz = 0
        w.isVisible = lambda: True
        w._physical_size = lambda: (3, 2)
        w.render_callback = Mock(return_value=True)
        w._blit = Mock()
        self.qt = self.enterContext(patch.object(host, "QWidget"))
        encoder = gpu.device.create_command_encoder.return_value

        def copy(source, dest, size):
            buf = dest["buffer"]
            self.assertEqual(buf.map_state, "unmapped")
            self.assertEqual(dest["bytes_per_row"], 256)
            buf.data[:] = bytes([w._frame + 1]) * len(buf.data)

        encoder.copy_texture_to_buffer.side_effect = copy
        self.paint()
        self.assertEqual(w._shown_frame, 0)
        self.assertEqual(w._display.buf.waits, 1)  # no blank first frame
        self.assertIs(w._blit.call_args.args[1], w._display.buf.borrow)

    def paint(self, partial=False):
        self.w._paint_surface(None, *self.w._physical_size(), partial)

    def submit(self):
        self.w.update()
        self.w._kick_timer.fire(self.w._kick_frame)
        return next(s.buf for s in self.w._slots if s.promise is not None)

    def test_single_change_idle_and_partial_overlay_while_map_completes(self):
        w = self.w
        old = w._display.buf.borrow
        buf = self.submit()
        self.assertEqual(w._blit.call_count, 1)  # submit didn't invalidate the old image
        self.qt.update.assert_not_called()
        self.paint()
        self.assertEqual(w._poll.starts, [1])     # repaint didn't restart the timer
        buf.ready.set()
        self.paint(partial=True)
        self.assertIs(w._blit.call_args.args[1], old)
        w._poll.fire(w._poll_pending)
        self.qt.update.assert_called_once_with(w)
        self.assertEqual(buf.waits, 0)
        with self.assertRaises(ValueError):
            old[0]
        self.paint()
        self.assertIs(w._blit.call_args.args[1], buf.borrow)
        self.assertEqual(w._blitted_frame, 1)
        self.assertFalse(w._poll.isActive() or w._kick_timer.isActive())
        self.paint()
        self.assertEqual(w.render_callback.call_count, 2)

    def test_overlap_reuses_only_two_slots_and_never_waits_for_newest(self):
        w = self.w
        first = w._display.buf
        second = self.submit()
        w.update()
        self.paint()
        self.assertEqual(len(w._slots), 2)
        self.assertEqual(first.map_state, "pending")
        self.assertEqual(second.waits, 1)
        self.assertIs(w._blit.call_args.args[1], second.borrow)
        self.assertEqual(w._blitted_frame, w._frame - 2)
        first.ready.set()
        w._poll.fire(w._poll_pending)
        self.paint()
        self.assertEqual(w._blitted_frame, w._frame - 1)
        self.assertEqual(w._display.view[0], 3)
        self.assertEqual(first.waits, 1)  # initial paint only

    def test_deadline_coalesces_burst_and_rechecks_before_submitting(self):
        w = self.w
        w.frame_cap_hz = 60
        for _ in range(10):
            w.update()
        self.assertEqual(w._kick_timer.starts, [16])
        self.now += .015
        w._kick_timer.fire(w._kick_frame)
        self.assertEqual(w._kick_timer.starts, [16, 1])
        self.assertEqual(w._frame, 1)
        self.now += .001
        w._kick_timer.fire(w._kick_frame)
        self.assertEqual(w._frame, 2)
        self.qt.update.assert_not_called()

    def test_ready_change_blits_before_following_render_and_preserves_dirty(self):
        w = self.w
        w.render_callback.side_effect = lambda *a: w.update()
        buf = self.submit()
        self.assertTrue(w._dirty)
        buf.ready.set()
        w._poll.fire(w._poll_pending)
        w._kick_timer.fire(w._kick_frame)    # still waiting on Qt to paint
        self.paint()
        self.assertEqual(w._blitted_frame, 1)
        self.assertEqual(w._frame, 2)
        w.render_callback.side_effect = None
        w._kick_timer.fire(w._kick_frame)
        self.assertEqual(w._frame, 3)

    def test_resize_hide_and_mode_switch_retire_borrowed_and_pending_buffers(self):
        w = self.w
        self.submit()
        old = [s.buf for s in w._slots]
        w._physical_size = lambda: (5, 3)
        self.paint()
        self.assertTrue(all(buf.destroyed for buf in old))
        self.assertEqual(w._blit.call_args.args[-2:], (5, 3))
        w.update()
        w.set_present_mode("sync")
        self.assertFalse(w._kick_timer.isActive())
        self.paint()
        self.assertEqual(len(w._slots), 1)
        self.assertEqual(w._blitted_frame, w._frame - 1)
        self.assertFalse(w._poll.isActive())
        w.set_present_mode("async")
        self.paint()
        self.submit()
        w.frame_cap_hz = 60
        w.update()
        w.release_surface()
        self.assertIsNone(w._display)
        self.assertFalse(w._poll.isActive() or w._kick_timer.isActive())
        self.paint()
        self.assertEqual(w._blitted_frame, w._frame - 1)

    def test_screenshot_owns_unpadded_bytes_after_reuse_and_release(self):
        w = self.w
        for mode in ("async", "sync"):
            w.set_present_mode(mode)
            w.update()
            img = w.present_image()
            self.assertEqual(img.shape, (2, 3, 4))
            expected = w._frame
            w.update()
            w.present_image()
            w.release_surface()
            self.assertTrue((img == expected).all())

    def test_skipped_frame_and_failed_map_dont_spin(self):
        w = self.w
        w.render_callback.return_value = False
        w.update()
        w._kick_timer.fire(w._kick_frame)
        self.assertEqual(w._display.view[0], 1)
        self.assertFalse(w._poll.isActive() or w._kick_timer.isActive())
        w.render_callback.return_value = True
        buf = self.submit()
        slot = next(s for s in w._slots if s.buf is buf)
        slot.promise.sync_wait = Mock(side_effect=RuntimeError("map failed"))
        buf.ready.set()
        w._poll.fire(w._poll_pending)
        self.assertIn("map failed", w.present_error)
        self.assertFalse(w._poll.isActive() or w._kick_timer.isActive())

    def test_callback_can_retire_surface_without_queueing_copy(self):
        w = self.w
        w.render_callback.side_effect = lambda *a: w.release_surface()
        w.update()
        w._kick_timer.fire(w._kick_frame)
        self.assertEqual(w._frame, 1)
        self.assertFalse(w._slots)
        self.assertFalse(w._poll.isActive())
