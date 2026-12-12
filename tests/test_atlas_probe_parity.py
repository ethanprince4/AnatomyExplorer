"""Label scheduling against the original projection and full-image algorithms."""
import importlib
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtWidgets import QApplication

from app.viewport import Viewport
from tests.atlas_static_transparent_parity import release_app
from tests.test_atlas_cut_label_counts import viewport as cut_view


APP = QApplication.instance() or QApplication([])


def reference_viewport():
    return importlib.import_module(release_app().__name__ + ".viewport").Viewport


class AtlasProbeParity(unittest.TestCase):
    def setUp(self):
        centers = np.array([[-.35, 0., 0.], [.3, -.05, .1], [1.4, .2, -.2], [.05, .4, .4]])
        self.mask = np.ones(4, bool)
        dataset = SimpleNamespace(n=4, scene_bbox=np.array([[-1.]*3, [1.]*3]), centroid=centers,
                                  bbox_min=centers-.125, bbox_max=centers+.125, nodes={},
                                  structures=[dict(name=str(i)) for i in range(4)])
        state = SimpleNamespace(render_changed=Mock(), visible_mask=lambda: self.mask, hovered=-1,
                                selected=[1], ghost_focus=None, system_alpha=np.ones(2))
        self.view = v = Viewport(dataset, state, dict(show_structure_labels=True))
        self.addCleanup(v.deleteLater)
        v.resize(651, 489)
        v.renderer = SimpleNamespace(frame_ok=True, size=(819, 607), last_vp=np.eye(4),
                                     pick_many=Mock(), read_id_image=Mock())

    def test_failed_and_empty_search_then_ghost_selection_and_resize(self):
        v = self.view
        v._on_body_search_entries = [SimpleNamespace(kind="structure", sids=[1])]
        v.renderer.pick_many.side_effect = lambda points: [-1]*len(points)
        v._update_on_body_search()
        self.assertFalse(v.on_body_search_markers)
        v.renderer.pick_many.side_effect = lambda points: [1]*len(points)
        v._update_on_body_search()
        self.assertEqual(len(v.on_body_search_markers), 1)
        for change in (lambda: setattr(v.state, "ghost_focus", np.ones(4, bool)),
                       lambda: v.state.selected.clear(),
                       lambda: v.state.system_alpha.__setitem__(1, .5),
                       lambda: v.resize(663, 514),
                       lambda: setattr(v.renderer, "size", (819, 603))):
            change()
            before = v.renderer.pick_many.call_count
            v._update_on_body_search()
            v._update_on_body_search()
            self.assertEqual(v.renderer.pick_many.call_count, before+1)
        v.renderer.last_vp[3, 3] = -1.
        v._update_on_body_search()
        self.assertEqual(v.renderer.pick_many.call_args.args[0].shape, (0, 2))
        self.assertFalse(v.on_body_search_markers)

    def test_reference_timer_stops_on_return_invalid_frame_and_group_removal(self):
        v = self.view
        v.set_radiology_section_labels([("One", [0], False)])
        v.renderer.read_id_image.return_value = np.zeros((17, 23), np.int32)
        v._update_reference_anchors()
        v._reference_pending_at -= 1
        v._update_reference_anchors()
        v.renderer.read_id_image.assert_called_once()
        v.renderer.last_vp[0, 3] = .25
        v._update_reference_anchors()
        self.assertTrue(v._reference_timer.isActive())
        v.renderer.last_vp[0, 3] = 0
        v._update_reference_anchors()
        self.assertFalse(v._reference_timer.isActive())
        v.renderer.last_vp[0, 3] = .2
        v._update_reference_anchors()
        v.renderer.frame_ok = False
        v._update_reference_anchors()
        self.assertFalse(v._reference_timer.isActive())
        self.assertIsNone(v._reference_key)
        v.renderer.frame_ok = True
        v.renderer.last_vp[0, 3] = .1
        v._update_reference_anchors()
        self.assertTrue(v._reference_timer.isActive())
        v.set_radiology_section_labels(None)
        self.assertFalse(v._reference_timer.isActive())
        v.renderer.read_id_image.assert_called_once()

    def test_click_after_orbit_uses_current_frame_once_and_rejects_hidden_id(self):
        v = self.view
        v._state_dirty = False
        v._pick_frame_key = v._frame_key()
        v.renderer.pick = Mock(return_value=1)
        events = []
        v.structureClicked.connect(lambda sid, _: events.append(sid))
        event = SimpleNamespace(position=lambda: QPointF(331.5, 204.25), modifiers=lambda: Qt.NoModifier,
                                button=lambda: Qt.LeftButton)
        def paint():
            v._pick_frame_key = v._frame_key()
            v._state_dirty = False
        with patch.object(v, "makeCurrent"), patch.object(v, "doneCurrent"), \
                patch.object(v, "paintGL", side_effect=paint) as redraw:
            v.camera.orbit(5., 2.)
            v.mousePressEvent(event)
            v.mouseReleaseEvent(event)
            self.assertEqual(events, [1])
            self.assertEqual(v.pick_at(event.position()), 1)
            redraw.assert_called_once()
            self.mask[1] = False
            v._state_dirty = True
            self.assertEqual(v.pick_at(event.position()), -1)
            self.assertEqual(redraw.call_count, 2)
            v.renderer.pick.assert_called_with(*v._gl_xy(event.position()))

    @unittest.skipUnless(os.environ.get("ATLAS_BASE_ROOT"), "Set ATLAS_BASE_ROOT to a reference checkout")
    def test_search_probe_order_matches_release_at_fractional_scale_and_eye_plane(self):
        old = reference_viewport()
        v = self.view
        v._on_body_search_entries = [SimpleNamespace(kind="group", sids=[0, 1, 0, 2]),
                                     SimpleNamespace(kind="structure", sids=[3])]
        calls = []
        def probe(points):
            calls.append(np.asarray(points).reshape(-1, 2))
            return [(i//25) % 4 for i in range(len(points))]
        v.renderer.pick_many.side_effect = probe
        for w, dz in ((1., 0.), (.43, -1.), (.1, 1.), (-1., 0.)):
            v.renderer.last_vp[3] = [0., 0., dz, w]
            v._on_body_search_key = None
            old._update_on_body_search(v)
            expected = v.on_body_search_markers
            v._on_body_search_key = None
            v._update_on_body_search()
            np.testing.assert_array_equal(calls[-2], calls[-1])
            self.assertEqual(expected, v.on_body_search_markers)

    @unittest.skipUnless(os.environ.get("ATLAS_BASE_ROOT"), "Set ATLAS_BASE_ROOT to a reference checkout")
    def test_sparse_cropped_labels_match_release_including_mutated_pin(self):
        old = reference_viewport()
        ids = np.zeros((311, 415), np.int32)
        ids[:35, :40] = 1
        ids[44:91, 110:190] = ids[-47:, -80:] = 2
        ids[179:180, 200:203] = 3
        groups = [("Margin", [0], False), ("Tie", [1], False), ("Second", [1], False),
                  ("Pinned", [1, 2], False, [320., 279.])]
        v = cut_view(ids, groups, logical_size=(661, 483))
        for pin in ([320., 279.], [214., 92.]):
            groups[-1][3][:] = pin
            reference = cut_view(ids, groups, logical_size=(661, 483))
            old._update_cut_pixel_labels(reference)
            v._structure_labels, v._structure_label_metadata = [], {}
            Viewport._update_cut_pixel_labels(v)
            self.assertEqual(reference._structure_labels, v._structure_labels)
            self.assertEqual(reference._structure_label_metadata, v._structure_label_metadata)
            self.assertEqual(reference._label_specimen_bounds, v._label_specimen_bounds)
        self.assertEqual(v.renderer.read_id_image.call_count, 2)

    @unittest.skipUnless(os.environ.get("ATLAS_BASE_ROOT"), "Set ATLAS_BASE_ROOT to a reference checkout")
    def test_fractional_caption_pixels_and_hit_rects_match_release_after_reflow(self):
        from PySide6.QtGui import QFont, QImage, QPainter
        from app.ui import label_rails

        reference = importlib.import_module(release_app().__name__ + ".ui.label_rails")
        rows = [(0, 0, 270.125, 172.75, "Left phrenic nerve"),
                (1, 1, 481.25, 198.625, "Right external intercostal muscle")]

        def paint(module, scale, width, selected):
            image = QImage(round(800*scale), round(480*scale), QImage.Format_ARGB32_Premultiplied)
            image.setDevicePixelRatio(scale)
            image.fill(0)
            painter = QPainter(image)
            try:
                hits = module.paint_label_rails(
                    painter, (800, 480), QFont("Segoe UI", 11), rows, (0, 1), {0, 1}, selected,
                    specimen_bounds=(248., 30., 521., 411.),
                    caption_zones={-1: (8, 50, width, 360), 1: (792-width, 50, width, 360)})
            finally:
                painter.end()
            return image, hits

        for scale, width, selected in ((1.25, 202, set()), (1.5, 113, {1}), (1.25, 202, set())):
            expected = paint(reference, scale, width, selected)
            actual = paint(label_rails, scale, width, selected)
            self.assertEqual(len(expected[1][2]), 2)
            self.assertEqual(actual, expected)
