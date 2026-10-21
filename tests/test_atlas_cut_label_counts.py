"""Cut-label selection and placement from CPU ID images; no Qt window or GL."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from app.viewport import Viewport


def viewport(ids, groups, *, logical_size=None):
    """IDs are top-down here; supply the renderer's bottom-up readback contract."""
    height, width = ids.shape
    logical_width, logical_height = logical_size or (width, height)
    return SimpleNamespace(
        renderer=SimpleNamespace(last_vp=np.eye(4), size=(width, height),
                                 read_id_image=Mock(return_value=ids[::-1].copy())),
        state=SimpleNamespace(visible_mask=lambda: np.ones(8, dtype=bool)),
        ds=SimpleNamespace(structures=[{"name": f"Tissue {sid}"} for sid in range(8)]),
        _radiology_label_groups=groups, section_anchors=[],
        lesson_label_mode_active=False, clip_uniforms=lambda: ((), (), 0),
        width=lambda: logical_width, height=lambda: logical_height,
        project=lambda point: point,
        _structure_labels=[], _structure_label_metadata={},
    )


def image():
    ids = np.zeros((96, 128), dtype=np.int32)
    ids[8:18, 8:20] = 1
    ids[40:70, 60:90] = 2
    ids[80, 110:113] = 3  # exactly three sampled pixels qualify
    ids[80, 116:118] = 4  # two do not
    ids[80, 120] = 5
    return ids


def host_ids(view):
    return [view._structure_label_metadata[key][0] for key, *_ in view._structure_labels]


class AtlasCutLabelCountsTests(unittest.TestCase):
    def test_threshold_preference_absent_ids_and_numbering(self):
        view = viewport(image(), [
            ("7  Thin tissue", [10**12, 5, 4, 3, np.int64(2), 0], False),
            ("Preferred tissue", ["1", 0], False),
            ("Too small", [3, 4, 5], False),
            ("No members", [], False),
        ])
        Viewport._update_cut_pixel_labels(view)
        self.assertEqual(host_ids(view), [2, 1])
        key, x, y = view._structure_labels[0]
        self.assertEqual((x, y), (110.5, 80.5))
        self.assertEqual(key, ("section", 2, "Thin tissue", 0))
        self.assertEqual(view._structure_label_metadata[key], (2, "Thin tissue", 7))
        self.assertEqual(view._label_specimen_bounds, (8, 8, 121, 81))

    def test_authored_pin_can_select_a_small_member_after_another_qualifies(self):
        view = viewport(image(), [
            ("Pinned tiny tissue", [0, 3], False, (116.2, 80.2)),
            ("Only tiny tissue", [3, 4], False, (116.2, 80.2)),
        ])
        Viewport._update_cut_pixel_labels(view)
        self.assertEqual(host_ids(view), [3])
        self.assertEqual(view._structure_labels[0][1:], (116.5, 80.5))

    def test_pin_in_empty_space_uses_nearest_qualifying_member(self):
        view = viewport(image(), [
            ("Near second tissue", [5, 4, 3, 0, 1], False, (80, 35)),
        ])
        Viewport._update_cut_pixel_labels(view)
        self.assertEqual(host_ids(view), [1])
        self.assertEqual(view._structure_labels[0][1:], (80.5, 40.5))

    def test_nearest_member_distance_ties_keep_lower_id(self):
        ids = np.zeros((30, 30), dtype=np.int32)
        ids[10:13, 8] = 1
        ids[10:13, 12] = 2
        view = viewport(ids, [("Tie", [1, 0], False, (10, 11))])
        Viewport._update_cut_pixel_labels(view)
        self.assertEqual(host_ids(view), [0])
        self.assertEqual(view._structure_labels[0][1:], (8.5, 11.5))

    def test_largest_component_and_duplicate_occurrences_keep_separate_anchors(self):
        ids = np.zeros((120, 180), dtype=np.int32)
        ids[5:7, 5:7] = 1
        ids[30:100, 50:160] = 1
        view = viewport(ids, [("2  First", [0], False), ("9  Second", [0], False)])
        Viewport._update_cut_pixel_labels(view)
        self.assertEqual(host_ids(view), [0, 0])
        points = np.array([row[1:] for row in view._structure_labels])
        self.assertTrue(np.all(points[:, 0] > 50))
        self.assertTrue(np.all(points[:, 1] > 30))
        self.assertGreaterEqual(np.linalg.norm(points[0] - points[1]), 24)
        self.assertEqual([view._structure_label_metadata[row[0]][2]
                          for row in view._structure_labels], [2, 9])

    def test_counts_use_exact_existing_sampling_and_coordinate_mapping(self):
        ids = np.zeros((1302, 1404), dtype=np.int32)  # step = 2, logical size differs
        ids[20, 30:36:2] = 1
        ids[21, 80:120] = 2  # never sampled: must not admit a label
        view = viewport(ids, [("Sampled", [1, 0], False)], logical_size=(702, 651))
        Viewport._update_cut_pixel_labels(view)
        self.assertEqual(host_ids(view), [0])
        self.assertAlmostEqual(view._structure_labels[0][1], 15.25)
        self.assertAlmostEqual(view._structure_labels[0][2], 10.25)
        self.assertEqual(view._label_specimen_bounds, (15, 10, 18, 11))

    def test_empty_image_empty_entries_and_failed_readback(self):
        for ids, groups in ((np.zeros((30, 40), dtype=np.int32), [("Absent", [0], False)]),
                            (image(), [])):
            view = viewport(ids, groups)
            Viewport._update_cut_pixel_labels(view)
            self.assertEqual(view._structure_labels, [])
        view = viewport(image(), [("Absent readback", [0], False)])
        view.renderer.read_id_image.return_value = None
        Viewport._update_cut_pixel_labels(view)
        self.assertEqual(view._structure_labels, [])
        self.assertFalse(hasattr(view, "_cut_label_pixels"))

    def test_lesson_scope_is_applied_before_label_placement(self):
        view = viewport(image(), None)
        view.section_anchors = [(0, None, 1), (1, None, 1), (2, None, 1)]
        view.lesson_label_mode_active = True
        view._lesson_label_scope = {1}
        Viewport._update_cut_pixel_labels(view)
        self.assertEqual(host_ids(view), [1])
        key = view._structure_labels[0][0]
        self.assertEqual(view._structure_label_metadata[key], (1, "Tissue 1", None))

    def test_shared_members_counted_once_and_absent_pin_fallbacks_not_rescanned(self):
        members = list(range(8, 300)) + [0]
        view = viewport(image(), [("Pinned", members, False, (22, 12)),
                                  ("Shared fallbacks", members, False)])
        with patch("app.viewport.np.count_nonzero", wraps=np.count_nonzero) as counts, \
                patch("app.viewport.np.nonzero", wraps=np.nonzero) as positions:
            Viewport._update_cut_pixel_labels(view)
        self.assertEqual(counts.call_count, len(members))
        # Bounds, one qualifying pin fallback, and each selected mask's bounds.
        image_scans = [call for call in positions.call_args_list
                       if call.args[0].shape == image().shape]
        self.assertEqual(len(image_scans), 4)
        self.assertEqual(host_ids(view), [0, 0])

    def test_pin_search_records_previously_unchecked_members_for_later_labels(self):
        view = viewport(image(), [("Pinned", [0, 7, 1], False, (22, 12)),
                                  ("Absent", [7], False), ("Other", [1], False)])
        with patch("app.viewport.np.count_nonzero", wraps=np.count_nonzero) as counts:
            Viewport._update_cut_pixel_labels(view)
        counts.assert_called_once()
        self.assertEqual(host_ids(view), [0, 1])

    def test_warm_cache_keeps_output_and_camera_change_recounts(self):
        view = viewport(image(), [("Tissue", [0], False)])
        Viewport._update_cut_pixel_labels(view)
        expected = (list(view._structure_labels), dict(view._structure_label_metadata),
                    view._label_specimen_bounds)
        view._structure_labels.clear()
        view._structure_label_metadata.clear()
        with patch("app.viewport.np.count_nonzero", side_effect=AssertionError("warm-cache count")):
            Viewport._update_cut_pixel_labels(view)
        self.assertEqual((view._structure_labels, view._structure_label_metadata,
                          view._label_specimen_bounds), expected)
        self.assertEqual(view.renderer.read_id_image.call_count, 1)
        view.renderer.last_vp[0, 3] = 1
        view.renderer.read_id_image.return_value = np.zeros_like(image())
        view._structure_labels = []
        view._structure_label_metadata = {}
        Viewport._update_cut_pixel_labels(view)
        self.assertEqual(view._structure_labels, [])
        self.assertIsNone(view._label_specimen_bounds)
        self.assertEqual(view.renderer.read_id_image.call_count, 2)


if __name__ == "__main__":
    unittest.main()
