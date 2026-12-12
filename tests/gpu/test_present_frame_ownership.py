"""Qt backing store and frame ownership on a small WGPU viewport."""
import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtCore import QEvent, QEventLoop, QPoint, Qt, QTimer
from PySide6.QtGui import QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from shiboken6 import isValid

from app.config import DEFAULT_SETTINGS
from app.gpu import host
from app.gpu.device import GpuUnavailable, get_gpu
from app.gpu.viewport import WgpuModelViewport
from app.state import SceneState
from app.viewer.dataset import ModelDataset
from app.viewer.model import Group, Item, ViewerModel
from tools.perf.gpu.present_bench import StandInRenderer


class TaggedRenderer(StandInRenderer):
    def render(self, *args, **kwargs):
        self.last_vp = np.eye(4)
        self.last_vp[0, 3] = (self.frames % 3 - 1) / 2
        self.colour = (self.frames + 1, 61, 150, 255)
        super().render(*args, **kwargs)


class PresentFrameOwnership(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        try:
            cls.gpu = get_gpu()
        except GpuUnavailable as exc:
            raise unittest.SkipTest(str(exc)) from exc

    def setUp(self):
        model = ViewerModel()
        model.items = [Item(0, "aorta", "Aorta", "vessels")]
        model.groups = [Group("vessels", "Vessels", [0])]
        settings = dict(DEFAULT_SETTINGS)
        state = SceneState(ModelDataset(model), settings)
        v = self.v = WgpuModelViewport(model, state, settings, gpu=self.gpu, renderer_factory=TaggedRenderer)
        self.addCleanup(self.close_if_live)
        v.set_present_mode("async")
        v.frame_cap_hz = 0
        v.resize(400, 260)
        v.show()
        self.app.processEvents()
        self.assertTrue(v.interactive_ready, v.graphics_error)
        if not isinstance(v.backingStore().paintDevice(), QImage):
            self.skipTest("requires Qt's raster backing store")

    def close_if_live(self):
        if isValid(self.v):
            self.v.close()
            self.v.deleteLater()

    def pixel(self, x, y):
        # grab() would cause another paint and conceal stale backing-store pixels.
        return self.v.backingStore().paintDevice().pixelColor(x, y).getRgb()

    def test_partial_scene_update_and_capped_mode_switch(self):
        v = self.v
        v.frame_cap_hz = 1
        v.set_present_mode("sync")
        v.repaint()
        self.assertEqual(self.pixel(2, 2), (2, 61, 150, 255))
        v.frame_cap_hz = 0
        v.update(0, 0, 8, 8)
        v.repaint(0, 0, 8, 8)
        self.assertEqual(self.pixel(2, 2), self.pixel(100, 100))
        self.app.processEvents()
        self.app.processEvents()
        self.assertEqual(self.pixel(100, 100), (3, 61, 150, 255))

    def test_completed_map_and_partial_overlay_leave_a_full_paint(self):
        v = self.v
        with patch.object(host, "_promise_done", return_value=False):
            v.update()
            v._kick_frame()
        pending = next(s.promise for s in v._slots if s.promise)
        self.assertTrue(pending._thread_event.wait(2))
        v.render_callback = lambda *_: False
        v.update(0, 0, 8, 8)
        v.repaint(0, 0, 8, 8)
        self.assertEqual(self.pixel(2, 2), self.pixel(100, 100))
        loop = QEventLoop()
        QTimer.singleShot(30, loop.quit)
        loop.exec()
        self.assertEqual(self.pixel(100, 100), (2, 61, 150, 255))
        self.assertFalse(v._pending() or v._poll.isActive() or v._kick_timer.isActive())

    def test_measurement_projects_on_painted_frame_while_next_drag_is_pending(self):
        v = self.v
        v.measure_points = [np.zeros(3)]
        QTest.mousePress(v, Qt.LeftButton, pos=QPoint(40, 40))
        with patch.object(host, "_promise_done", return_value=False):
            QTest.mouseMove(v, QPoint(64, 44))
            v._kick_frame()
            QTest.mouseMove(v, QPoint(72, 48))
            v.repaint()
        self.assertEqual(v._blitted_frame, 1)
        self.assertEqual(v._frame, 3)
        self.assertEqual(self.pixel(2, 2), (2, 61, 150, 255))
        w, h = v._physical_size()
        self.assertEqual(self.pixel(w // 2, h // 2), (255, 196, 84, 255))
        self.assertEqual(v.renderer.last_vp[0, 3], .5)
        QTest.mouseRelease(v, Qt.LeftButton, pos=QPoint(72, 48))
        v.hide()
        self.app.sendPostedEvents(None, QEvent.MetaCall)
        self.assertFalse(v._slots or v._waiting or v._kick_timer.isActive())
        self.assertIsNone(v.renderer)

    def test_delete_without_hide_retires_pending_map_and_borrowed_pixels(self):
        v = self.v
        renderer, view = v.renderer, v._display.view
        with patch.object(host, "_promise_done", return_value=False):
            v.update()
            v._kick_frame()
        self.assertTrue(v._pending())
        v.deleteLater()
        self.app.sendPostedEvents(None, QEvent.DeferredDelete)
        self.app.processEvents()
        self.assertFalse(isValid(v))
        self.assertFalse(v._slots or v._waiting)
        self.assertIsNone(v._tex)
        self.assertTrue(renderer.released)
        with self.assertRaises(ValueError):
            view.nbytes
