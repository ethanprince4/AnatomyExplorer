"""Atlas overlay and camera regressions with a CPU-only picking buffer."""
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtCore import QPointF
from PySide6.QtWidgets import QApplication

from app.viewport import Viewport, _probe_pixels
from tests.test_atlas_cut_label_counts import viewport as cut_view


APP = QApplication.instance() or QApplication([])


class LabelScheduling(unittest.TestCase):
    def setUp(self):
        centers = np.array([[-.5, .25, 0.], [.5, -.25, 0.], [0., 0., 0.], [2., 0., 0.]])
        ds = SimpleNamespace(n=4, structures=[dict(name=str(i)) for i in range(4)],
                             scene_bbox=np.array([[-1., -1., -1.], [1., 1., 1.]]),
                             centroid=centers, bbox_min=centers-.125, bbox_max=centers+.125,
                             landmarks_of={0: [0]}, landmarks=[dict(sid=0, name='N', anchor=centers[0])])
        self.mask = np.ones(4, dtype=bool)
        state = SimpleNamespace(render_changed=Mock(), visible_mask=lambda: self.mask, hovered=-1,
                                selected=[2], ghost_focus=None, system_alpha=np.ones(2))
        self.view = v = Viewport(ds, state, dict(show_structure_labels=True))
        v.resize(641, 479)
        v.renderer = SimpleNamespace(frame_ok=True, last_vp=np.eye(4), size=(805, 602),
                                     pick_many=Mock(return_value=[2, 0, 1]), depths_at=Mock(return_value=[.8]))
        self.addCleanup(v.deleteLater)

    def test_pick_snapshot_is_by_value_and_does_not_reproject(self):
        v = self.view
        with patch.object(v.camera, "view", side_effect=AssertionError("redundant matrix")):
            for change in (
                    lambda: v.camera.target.__setitem__(0, 1.2),
                    lambda: v.camera.orbit(1., 2.),
                    lambda: v.camera.dolly(.9),
                    lambda: setattr(v.camera, "fov", 40.),
                    lambda: v.clip_on.__setitem__(1, True),
                    lambda: v.clip_pos.__setitem__(1, .2),
                    lambda: v.clip_flip.__setitem__(1, True),
                    lambda: setattr(v, "radiology_slice", True),
                    lambda: v.settings.update(render_scale=.73),
                    lambda: v.resize(700, 479)):
                original = v._frame_key()
                self.assertEqual(original, v._frame_key())
                change()
                self.assertNotEqual(original, v._frame_key())
        v._state_dirty = False
        v._pick_frame_key = v._frame_key()
        v.renderer.frame_ok = False
        with patch.object(v, "paintGL") as paint:
            v._ensure_pick_frame()
            paint.assert_called_once()

    def test_oblique_clip_planes_keep_the_original_axis_intercepts(self):
        v = self.view
        v.clip_axes = [(1., 2., 3.), (-.5, -.25, .75), (0., .6, -.8)]
        v.clip_pos = [.125, -.25, .75]
        v.clip_flip = [True, False, True]
        planes, _, _ = v.clip_uniforms()
        for i, plane in enumerate(planes):
            normal = np.asarray(v.clip_axes[i]) * (-1 if v.clip_flip[i] else 1)
            point = np.zeros(3)
            point[v.CLIP_AXIS[i]] = v.clip_pos[i]
            self.assertEqual(plane, (*normal, -float(normal @ point)))

    def test_batch_mapping_preserves_fractional_rounding_and_out_of_bounds(self):
        v = self.view
        x = np.array([-.1, 0., .5, 337.849, 640.999, 641.])
        y = np.array([-.1, 0., .5, 215.125, 478.999, 479.])
        expected = [v._gl_xy(QPointF(a, b)) for a, b in zip(x, y)]
        np.testing.assert_array_equal(_probe_pixels(x, y, v.width(), v.height(), v.renderer.size), expected)

    def test_selected_first_stable_ties_and_reuse_only_for_identical_probes(self):
        v = self.view
        v._update_structure_labels()
        self.assertEqual([sid for sid, x, y in v._structure_labels], [2, 0, 1])
        expected = [v._gl_xy(QPointF(*v.project(v.ds.centroid[i])[:2])) for i in (2, 0, 1)]
        np.testing.assert_array_equal(v.renderer.pick_many.call_args.args[0], expected)
        v.state.hovered = 1
        v._structure_label_open.clear()
        v._update_structure_labels()
        self.assertEqual(v._structure_label_open, set())
        v.renderer.pick_many.assert_called_once()
        layout = v._atlas_layout
        for change in (
                lambda: v.renderer.last_vp.__setitem__((0, 3), .05),
                lambda: v.state.system_alpha.__setitem__(0, .25),
                lambda: setattr(v.state, "ghost_focus", self.mask.copy()),
                lambda: v.state.ghost_focus.__setitem__(2, False),
                lambda: setattr(v.state, "part_alpha", np.ones(4)),
                lambda: v.state.part_alpha.__setitem__(0, .35),
                lambda: v.resize(642, 479),
                lambda: setattr(v.renderer, "size", (802, 601)),
                lambda: v.settings.update(max_landmarks=1)):
            change()
            before = v.renderer.pick_many.call_count
            v._update_structure_labels()
            self.assertEqual(v.renderer.pick_many.call_count, before + 1)
            self.assertIs(v._atlas_layout, layout)
        self.assertEqual([row[0] for row in v._structure_labels], [2])
        v.renderer.pick_many.return_value = [1, 0, 2]
        v.state.selected[:] = [1]
        v._update_structure_labels()
        self.assertEqual([row[0] for row in v._structure_labels], [1])
        v.set_lesson_label_mode(True)
        v._lesson_label_scope = {0, 2}
        v.renderer.pick_many.return_value = [0, 2]
        v._update_structure_labels()
        self.assertEqual([row[0] for row in v._structure_labels], [0])
        self.mask[0] = False
        v.renderer.pick_many.return_value = [2]
        v._update_structure_labels()
        self.assertEqual([row[0] for row in v._structure_labels], [2])

    def test_priority_prefix_expands_when_zoomed_in(self):
        v = self.view
        self.mask = np.ones(300, dtype=bool)
        v.ds.centroid = np.zeros((300, 3))
        v.ds.centroid[:290, 0] = 2.
        v.ds.bbox_min, v.ds.bbox_max = v.ds.centroid - .125, v.ds.centroid + .125
        v.settings["max_landmarks"] = 2
        v.renderer.pick_many.return_value = [-1, 291, -1, 293, 294, 295]
        v._update_structure_labels()
        self.assertEqual(len(v.renderer.pick_many.call_args.args[0]), 6)
        self.assertEqual([row[0] for row in v._structure_labels], [291, 293])

    def test_failed_probes_are_retried_and_invalid_frames_are_not_reused(self):
        v = self.view
        v.renderer.pick_many.side_effect = [[-1]*3, [2, 0, 1]]
        v._update_structure_labels()
        self.assertEqual(v._structure_labels, [])
        v._update_structure_labels()
        self.assertEqual(len(v._structure_labels), 3)
        v.renderer.frame_ok = False
        v._update_structure_labels()
        self.assertEqual(v._structure_labels, [])

    def test_hidden_landmarks_and_drag_do_not_force_readbacks(self):
        v = self.view
        v.landmark_hosts = [0]
        v.settings["show_structure_labels"] = False
        v._update_landmarks()
        v.renderer.depths_at.assert_not_called()
        v.settings["show_structure_labels"] = True
        v._update_landmarks()
        previous = list(v._lm_cache)
        self.assertEqual(len(previous), 1)
        v._update_landmarks()
        self.assertEqual(v._lm_cache, previous)
        v.renderer.depths_at.assert_called_once()
        v._press = QPointF(1., 1.)
        v.renderer.last_vp[0, 3] += .1
        v._update_landmarks()
        self.assertNotEqual(v._lm_cache, previous)
        v.renderer.depths_at.assert_called_once()
        v._press = None
        v._update_landmarks()
        self.assertEqual(v.renderer.depths_at.call_count, 2)

    def test_release_and_measurement_only_schedule_the_needed_layer(self):
        v = self.view
        with patch.object(v, "update") as gl, patch.object(v.overlay, "update") as overlay:
            v.mouseReleaseEvent(None)  # label press already handled
            v._press, v._moved = QPointF(10., 10.), True
            v.mouseReleaseEvent(None)
            v.clear_measure()
            gl.assert_not_called()
            overlay.assert_called_once()
            v._press, v._moved, v.auto_rotate = QPointF(10., 10.), True, True
            v.mouseReleaseEvent(None)
            gl.assert_called_once()

    def test_search_grid_preserves_sample_order_ranks_and_nearest_hit(self):
        v = self.view
        v._on_body_search_entries = [SimpleNamespace(kind="structure", sids=[3]),
                                     SimpleNamespace(kind="structure", sids=[0])]
        v.renderer.pick_many.return_value = [0] * 25
        v._update_on_body_search()
        expected = [v._gl_xy(QPointF(x, y)) for y in np.linspace(479*.3125, 479*.4375, 5)
                    for x in np.linspace(641*.1875, 641*.3125, 5)]
        np.testing.assert_array_equal(v.renderer.pick_many.call_args.args[0], expected)
        self.assertEqual(v.on_body_search_markers, [(2, 0, 641*.25, 479*.375, "0")])
        v._update_on_body_search()
        v.renderer.pick_many.assert_called_once()
        v.clip_on[0] = True
        v.renderer.pick_many.return_value = [1] * 25
        v._update_on_body_search()
        self.assertFalse(v.on_body_search_markers)

    def test_radiology_restarts_one_timer_and_cancels_it_when_settled(self):
        v = self.view
        v._radiology_label_groups = [("First", [0], False)]
        v.renderer.read_id_image = Mock(return_value=np.zeros((10, 10), dtype=np.int32))
        timer = v._reference_timer
        self.assertTrue(timer.isSingleShot())
        with patch("app.viewport.time.perf_counter", side_effect=[1., 1.1, 1.2, 1.3]):
            v._update_reference_anchors()
            self.assertTrue(timer.isActive())
            v.renderer.last_vp[0, 3] += .2
            v._update_reference_anchors()
            v._update_reference_anchors()
            v.renderer.read_id_image.assert_not_called()
            self.assertIs(v._reference_timer, timer)
            v._update_reference_anchors()
        self.assertFalse(timer.isActive())
        v.renderer.read_id_image.assert_called_once()

    def test_reference_crop_keeps_real_image_edges_and_first_component_tie(self):
        v = self.view
        ids = np.zeros((38, 60), dtype=np.int32)
        ids[:8, :6] = 1
        ids[7:13, 24:34] = 2
        ids[22:28, 38:48] = 2
        ids[-4:, -6:] = 3
        v.renderer.size = (60, 38)
        v.renderer.read_id_image = Mock(return_value=ids)
        v.renderer.world_at = lambda x, y: (x, y, 0.)
        v._radiology_label_groups = [("Border", [0], False), ("Tie", [1], False), ("Other", [2], False)]
        v._update_reference_anchors()
        v._reference_pending_at -= 1.
        v._update_reference_anchors()
        expected = [(sid, tuple(point), weight, name) for sid, point, weight, name in v._reference_anchors]
        self.assertEqual(expected[0][1][:2], (0., 0.))
        self.assertLess(expected[1][1][1], 13.)
        from scipy.ndimage import find_objects
        regions = dict(enumerate(find_objects(ids)))
        v._reference_key = None
        with patch("app.viewport._id_regions", return_value=regions):
            v._update_reference_anchors()
        self.assertEqual(expected, [(sid, tuple(point), weight, name)
                                    for sid, point, weight, name in v._reference_anchors])

    def test_empty_hover_does_not_invalidate_overlay_but_label_hover_does(self):
        v = self.view
        pos = QPointF(35., 40.)
        event = SimpleNamespace(position=lambda: pos)
        with patch.object(v.overlay, "update") as update, patch.object(v, "pick_at", return_value=-1):
            v.mouseMoveEvent(event)
            update.assert_not_called()
            v._structure_label_hover = 1
            v.mouseMoveEvent(event)
            update.assert_called_once()


class IndexedPlacement(unittest.TestCase):
    def test_indexed_cut_matches_direct_masks_for_pins_and_duplicate_labels(self):
        ids = np.zeros((256, 261), dtype=np.int32)
        ids[:10, :10] = 1
        ids[17:26, 25:36] = 2
        ids[80:148, 103:176] = 2
        ids[200:201, 200:202] = 3
        ids[-1:, -3:] = 4
        groups = [("1  First", [200000000, 0, 1], False, (110., 159.)),
                  ("2  Second", [1], False), ("Tiny pin", [0, 2], False, (201., 200.)),
                  ("Last", [3], False), ("Absent", [40], False)]
        a, b = (cut_view(ids, groups, logical_size=(529, 419)) for _ in range(2))
        with patch("app.viewport._id_regions", return_value=None):
            Viewport._update_cut_pixel_labels(a)
        Viewport._update_cut_pixel_labels(b)
        self.assertEqual(a._structure_labels, b._structure_labels)
        self.assertEqual(a._structure_label_metadata, b._structure_label_metadata)
        self.assertEqual(a._label_specimen_bounds, b._label_specimen_bounds)
        b.width = lambda: 640
        b._structure_labels = []
        Viewport._update_cut_pixel_labels(b)
        self.assertEqual(b.renderer.read_id_image.call_count, 2)
        self.assertNotEqual(a._label_specimen_bounds, b._label_specimen_bounds)
