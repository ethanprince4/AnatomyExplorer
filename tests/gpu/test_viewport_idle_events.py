"""Input and overlay invalidation on a hidden model widget with no graphics backend."""
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtWidgets import QApplication

from app.config import DEFAULT_SETTINGS
from app.gpu.viewport import WgpuModelViewport
from app.state import SceneState
from app.viewer import viewport_core
from app.viewer.dataset import ModelDataset
from app.viewer.model import Group, Item, ViewerModel


def mouse(x, y, button=Qt.LeftButton):
    return SimpleNamespace(position=lambda: QPointF(x, y), button=lambda: button,
                           modifiers=lambda: Qt.NoModifier)


class ViewportIdleEvents(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        model = ViewerModel()
        model.items = [Item(0, "aorta", "Aorta", "vessels")]
        model.groups = [Group("vessels", "Vessels", [0])]
        settings = dict(DEFAULT_SETTINGS)
        state = SceneState(ModelDataset(model), settings)
        self.now = 10.0
        self.enterContext(patch.object(viewport_core, "time", SimpleNamespace(perf_counter=lambda: self.now)))
        v = self.v = WgpuModelViewport(model, state, settings, renderer_factory=Mock())
        self.addCleanup(v.deleteLater)
        v.resize(640, 480)
        v.update = Mock()
        v.overlay.update = Mock()
        v.pick_at = Mock(return_value=-1)
        self.hovered = []
        v.hoverChanged.connect(self.hovered.append)

    def test_empty_moves_keep_pick_rate_without_invalidating_the_backing_store(self):
        v = self.v
        for i in range(10):
            self.now += .011
            v.mouseMoveEvent(mouse(60 + i, 80))
        self.assertEqual(v.pick_at.call_count, 4)
        v.update.assert_not_called()
        v.overlay.update.assert_not_called()
        self.assertEqual(v.hover_pos, QPointF(69, 80))
        self.assertFalse(self.hovered)

    def test_label_and_structure_enter_together_then_leave(self):
        v = self.v
        v._label_dot_rects = [(QRectF(30, 40, 20, 20), 0)]
        v.pick_at.return_value = 0
        v.mouseMoveEvent(mouse(40, 50))
        self.assertEqual(v._label_hover, 0)
        self.assertEqual(self.hovered, [0])
        v.update.assert_called_once_with()
        v.overlay.update.assert_called_once_with()
        v.overlay.update.reset_mock()
        v.leaveEvent(None)
        self.assertEqual(self.hovered, [0, -1])
        self.assertIsNone(v._label_hover)
        self.assertIsNone(v.hover_pos)
        v.overlay.update.assert_called_once_with()

    def test_tooltip_moves_between_picks_including_window_edge_flip(self):
        v = self.v
        v.pick_at.return_value = 0
        v.mouseMoveEvent(mouse(490.5, 405.5))
        old = v._tooltip_rect(110.25, 40.25)
        v._painted_tooltip = (0, old)
        v.overlay.update.reset_mock()
        v.update.reset_mock()
        self.now += .001
        v.mouseMoveEvent(mouse(610.5, 455.5))
        new = v._tooltip_rect(old.width(), old.height())
        self.assertLess(new.left(), 610.5)
        self.assertLess(new.top(), 455.5)
        dirty = v.overlay.update.call_args.args[0]
        self.assertTrue(dirty.contains(old.toAlignedRect()))
        self.assertTrue(dirty.contains(new.toAlignedRect()))
        self.assertLess(dirty.width(), v.width() // 2)
        v.mouseMoveEvent(mouse(610.5, 455.5))
        v.overlay.update.assert_called_once()
        v.pick_at.assert_called_once()
        v.update.assert_not_called()

    def test_private_or_disabled_names_still_pick_without_tracking_tooltip(self):
        v = self.v
        v.pick_at.return_value = 0
        v.mouseMoveEvent(mouse(40, 40))
        v.overlay.update.reset_mock()
        v.names_hidden = lambda: True
        self.now += .04
        v.mouseMoveEvent(mouse(50, 40))
        v.names_hidden = lambda: False
        v.settings["show_hover_tooltip"] = False
        self.now += .04
        v.mouseMoveEvent(mouse(60, 40))
        self.assertEqual(v.pick_at.call_count, 3)
        v.overlay.update.assert_not_called()

    def test_measurement_and_caption_toggles_change_only_the_overlay(self):
        v = self.v
        v.labels_on = True
        v._label_number_ids = (0,)
        v._label_dot_rects = [(QRectF(30, 40, 20, 20), 0)]
        v.mousePressEvent(mouse(40, 50))
        v.mouseReleaseEvent(mouse(40, 50))
        self.assertEqual(v._label_open, {0})
        v.show_all_labels(False)
        self.assertEqual(v._label_open, set())
        v.set_measure(True)
        v.world_at = Mock(return_value=(1., 2., 3.))
        v.mousePressEvent(mouse(80, 90))
        v.mouseReleaseEvent(mouse(80, 90))
        self.assertEqual(len(v.measure_points), 1)
        v.clear_measure()
        self.assertFalse(v.measure_points)
        v.update.assert_not_called()
        v.pick_at.assert_not_called()
        self.assertEqual(v.overlay.update.call_count, 5)

    def test_orbit_release_and_selection_still_reach_the_scene(self):
        v = self.v
        before = v.camera.yaw
        v.mousePressEvent(mouse(40, 50))
        v.mouseMoveEvent(mouse(60, 55))
        self.assertNotEqual(before, v.camera.yaw)
        v.update.reset_mock()
        v.mouseReleaseEvent(mouse(60, 55))
        v.update.assert_called_once_with()
        v.pick_at.assert_not_called()
        clicks = []
        v.structureClicked.connect(lambda sid, mods: clicks.append(sid))
        v.pick_at.return_value = 0
        v.mousePressEvent(mouse(40, 50))
        v.mouseReleaseEvent(mouse(40, 50))
        self.assertEqual(clicks, [0])
        v.pick_at.assert_called_once_with(QPointF(40, 50))

    def test_motion_requests_followup_then_settles_without_duplicate_overlay(self):
        v = self.v
        v.renderer = Mock(needs_frame=False)    # its frame is final: no follow-up paint once the camera rests
        v.interactive_ready = True
        v.camera.update = Mock(side_effect=[True, False, False])
        v._compute_labels = Mock()
        v._paint_frame()
        v.update.assert_called_once_with()
        v._compute_labels.assert_not_called()
        v._paint_frame()
        v._compute_labels.assert_called_once_with()
        v.update.assert_called_once_with()
        v.overlay.update.assert_not_called()
        v._scene_paints_overlay = False  # shared OpenGL path still requests the child paint
        v._paint_frame()
        v.overlay.update.assert_called_once_with()
