"""CPU checks for conservative atlas culling, per-pass state, and GPU command lifetime."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from app.draw_ranges import Chunks, DrawRanges
from app.renderer import Renderer
from app.state import F_NOCLIP, F_OVERRIDE, F_SELECTED, F_VISIBLE
from tests.test_draw_ranges import MATERIALS, quad


PLANES = [(1., 0., 0., 0.), (0., 1., 0., 0.), (0., 0., 1., 0.)]
OFF = (PLANES, (0, 0, 0), 0)
CUT = (PLANES, (1, 0, 0), 0)


def fixture(materials=(0,), *, indirect=False):
    """Five disjoint patches per structure, three on the kept side of the cut."""
    centers = [(.3, .3), (-.3, .3), (.3, -.3), (-.3, -.3), (.6, .3)]
    vertices, structs = [], []
    for sid, mat in enumerate(materials):
        structs.append(dict(i_start=len(vertices), i_count=30))
        for x, y in centers:
            vertices.extend(quad((x, y, 0.), .06, sid, (mat, mat)))
    vb = b"".join(vertices)
    ib = np.arange(len(vertices), dtype="<u4").tobytes()
    r = Renderer.__new__(Renderer)
    r.ranges = DrawRanges.build(structs, MATERIALS, vb, ib)
    r.chunks = Chunks.build(r.ranges, vb, ib, size=2)
    r.ds = SimpleNamespace(structures=structs)
    r.ctx = Mock()
    r.ctx.buffer.side_effect = lambda reserve, dynamic: Mock(size=reserve)
    r.state_tex, r.state_blocks = Mock(), 1
    r._cmd_buf, r._cmd_data, r._lists_key = {}, {}, None
    r._indirect, r.use_ranges, r.use_occlusion = indirect, True, False
    r.animated = r.cap_depth = r.textured = r.detail = False
    r.anim = r.aux = r._occ = None
    r.size = (801, 603)
    state = np.zeros((2, len(materials), 4), np.float32)
    state[0, :, 3], state[1, :, 0] = F_VISIBLE, 1.
    r.update_state(state)
    return r


class RangeEdges(unittest.TestCase):
    def test_adaptive_bridge_threshold_and_ceiling(self):
        gaps = np.array([4095, 4096, 8192, 7, 5000]) * 3
        first = np.r_[0, np.cumsum(3 + gaps)]
        count = np.full(len(first), 3)
        for ceiling, keep in ((20, [0, 2, 3, 5]), (3, [0, 3, 5]), (2, [0, 3])):
            with self.subTest(ceiling=ceiling):
                start, length = DrawRanges.bridge(first, count, 2, ceiling)
                np.testing.assert_array_equal(start, first[keep])
                np.testing.assert_array_equal(start+length, first[np.r_[keep[1:], len(first)]-1]+3)
        start, count = DrawRanges.bridge(np.arange(600)*20001, np.full(600, 3), 64, 512)
        self.assertEqual(len(start), 512)
        self.assertTrue(np.all(start[1:] >= (start+count)[:-1]))

    def test_piece_order_clip_modes_exemptions_and_selection(self):
        r = fixture((0, 1))
        state = r._state_texture.copy()
        state[0, :, 3] = F_VISIBLE | F_SELECTED
        r.update_state(state)
        for clip, keep in ((CUT, [0, 2, 4]), ((PLANES, (1, 1, 0), 0), [0, 4]),
                           ((PLANES, (1, 1, 0), 1), [0, 1, 2, 4])):
            lists = r._frame_lists(np.eye(4), clip, {})
            for name, parts in (("opaque", [0]), ("transparent", [1]), ("mask", [0, 1])):
                first, count, triangles = lists[name]
                actual = [i for a, n in zip(first, count) for i in range(a, a+n, 6)]
                self.assertEqual(actual, [30*sid + 6*k for sid in parts for k in keep])
                self.assertEqual(triangles, len(actual)*2)
        state[0, 1, 3] += F_NOCLIP
        r.update_state(state)
        self.assertEqual(r._frame_lists(np.eye(4), CUT, {})["transparent"][2], 10)
        r.animated = True
        vp = np.eye(4)
        vp[0, 3] = 10
        self.assertEqual(r._frame_lists(vp, CUT, {})["mask"][2], 20)

    def test_uniform_only_for_identical_unbridged_unmodified_rows(self):
        r = fixture((0, 0, 0))
        state = r._state_texture.copy()
        self.assertEqual(r._frame_lists(np.eye(4), OFF, {})["uniform_state"], {"opaque": (1., 1.)})
        for flags, alpha in (([1, 1, 1], [1., .999, 1.]), ([1, 5, 1], [1.]*3),
                             ([F_OVERRIDE | F_VISIBLE]*3, [1.]*3), ([1, 0, 1], [1.]*3)):
            state[0, :, 3], state[1, :, 0] = flags, alpha
            r.update_state(state)
            r.LOOP_DRAWS = 1
            lists = r._frame_lists(np.eye(4), OFF, {})
            self.assertEqual(lists["uniform_state"], {})
        self.assertEqual(lists["opaque"][2], 30)
        r.LOOP_DRAWS = 2
        exact = r._frame_lists(np.eye(4), OFF, {})
        self.assertEqual(exact["opaque"][2], 20)
        self.assertEqual(exact["uniform_state"]["opaque"], (1., 1.))

    def test_mixed_material_pass_preserves_chunks_and_avoids_ao_bounds(self):
        r = fixture()
        r.ranges.alpha_min[0] = .4
        lists = r._frame_lists(np.eye(4), CUT, {})
        self.assertEqual([lists[name][2] for name in ("opaque", "transparent")], [10, 10])
        self.assertIsNone(r._ao_region)

    def test_late_chunk_adoption_grows_indirect_commands_and_preserves_offsets(self):
        r = fixture(indirect=True)
        chunks, r.chunks = r.chunks, None
        r._chunks_ready = Mock(is_set=Mock(return_value=False))
        r._frame_lists(np.eye(4), CUT, {})
        buf = r._cmd_buf["opaque"]
        self.assertEqual(buf.size, 20)
        r._chunks_result = chunks
        r._chunks_ready.is_set.return_value = True
        lists = r._frame_lists(np.eye(4), CUT, {})
        buf.orphan.assert_called_once_with(60)
        commands = np.frombuffer(buf.write.call_args.args[0], dtype="<u4").reshape(-1, 5)
        self.assertEqual(commands.tolist(), [[6, 1, offset, 0, 0] for offset in (0, 12, 24)])
        r.last_stats = {}
        vao = Mock()
        r._draw_pass(vao, "opaque", lists)
        self.assertEqual(vao.render_indirect.call_args.kwargs["count"], 3)
        self.assertEqual(buf.extra, {"draws": 3, "triangles": 6})
        self.assertIs(lists, r._frame_lists(np.eye(4), CUT, {}))
        self.assertEqual(buf.write.call_count, 2)

    def test_failed_upload_cannot_reuse_orphaned_storage_or_partial_lists(self):
        r = fixture((0, 1), indirect=True)
        r._frame_lists(np.eye(4), OFF, {})
        original = r._cmd_data.copy()
        buf = r._cmd_buf["transparent"]
        buf.write.side_effect = [RuntimeError("failed after orphan"), None]
        with self.assertRaisesRegex(RuntimeError, "after orphan"):
            r._frame_lists(np.eye(4), CUT, {})
        r._frame_lists(np.eye(4), OFF, {})
        for name, data in original.items():
            self.assertEqual(r._cmd_buf[name].write.call_count, 3)
            r._cmd_buf[name].write.assert_called_with(data)

    def test_contained_orbit_reuses_runs_but_drops_per_view_occlusion(self):
        r = fixture(indirect=True)
        r.use_occlusion, r.OCC_MIN_TRIANGLES = True, 0
        vp = np.eye(4)
        first = r._frame_lists(vp, OFF, {})
        r._pieces(first)
        old, region = first["occ"], r._ao_region
        vp[0, 3] = .1
        second = r._frame_lists(vp, OFF, {})
        self.assertIs(first["opaque"], second["opaque"])
        self.assertNotEqual(old["key"], second["occ"]["key"])
        self.assertNotIn("pieces", second["occ"])
        self.assertNotEqual(region, r._ao_region)
        vp[0, 3] = .8
        self.assertEqual(r._frame_lists(vp, OFF, {})["opaque"][2], 4)
        self.assertIsNone(r._ao_region)

    def test_perspective_bounds_round_out_and_reject_uncertain_w_or_nonfinite_boxes(self):
        r = fixture().ranges
        vp = np.eye(4)
        vp[3, 0] = .2
        lo, hi = r.projected_bounds(vp)
        x, y, w, h = r.part_regions(vp, np.array([0]), (191, 109))[0]
        p = r.scene_corners.astype("f4") @ vp.astype("f4").T
        xy = p[:, :2] / p[:, 3:]
        self.assertTrue(((lo < xy) & (xy < hi)).all())
        pixels = (xy+1)*[95.5, 54.5]
        self.assertTrue(((pixels >= [x+1, y+1]) & (pixels < [x+w-1, y+h-1])).all())
        vp[3, 3] = .01
        self.assertIsNone(r.projected_bounds(vp))
        self.assertEqual(r.part_regions(vp, np.array([0]), (191, 109)), [None])
        vp = np.eye(4)
        vp[0, 3] = 1-r.box_max[0, 0]-1e-7
        self.assertIsNone(r.projected_bounds(vp))
        r.box_min[0, 0] = np.nan
        r._finish_boxes(np.array([True]))
        self.assertIsNone(r.projected_bounds(np.eye(4)))

    def test_ao_wrap_and_scissor_cleanup_even_when_blur_fails(self):
        r = fixture()
        region = DrawRanges.ao_region(((-.999, -.1), (-.8, .1)), r.size)
        self.assertEqual(region[::2], (0, r.size[0]))
        self.assertIsNone(DrawRanges.ao_region(((-1., -1.), (1., 1.)), r.size))
        fbo = Mock()
        r.fs = {"blur": Mock()}
        r.fs["blur"].render.side_effect = RuntimeError("lost context")
        with self.assertRaisesRegex(RuntimeError, "lost context"):
            r._draw_ao(fbo, "blur", region)
        self.assertIsNone(fbo.scissor)
        fbo.clear.assert_called_once_with(1., 1., 1., 1.)

    def test_slice_joint_boundary_uses_full_clear_and_restores_hidden_state(self):
        r = fixture()
        inner, outer = 2158, 3235
        structs = [{} for _ in range(outer+1)]
        for sid, name, first in ((0, "Other", 0), (inner, "Mucosa of stomach", 6), (outer, "Stomach", 12)):
            structs[sid] = dict(id=sid, raw=name, material=2, i_start=first, i_count=6)
        r.ds.structures = structs
        r.cap_sids = np.array([0, inner, outer])
        r.cap_parts = [(0, 6), (6, 6), (12, 6)]
        r._slice_candidates = Mock(return_value=np.array([True, False, True]))
        r._state_flags = np.ones(outer+1, np.int32)
        r._state_flags[inner] = F_OVERRIDE
        r._state_texture = np.zeros((2, outer+1, 4), np.float32)
        r._state_texture[0, inner] = [.1, .22, .58, F_OVERRIDE]
        original = r._state_texture[0, inner].copy()
        r.p_parity, r.p_cap, r.p_capmix = {}, {}, {}
        r._set_geometry_uniforms = Mock()
        r.ranges.part_regions = Mock(return_value=[(2, 3, 6, 8), (12, 11, 5, 4)])
        for attr in ("parity_fbo", "parity_tex", "cap_fbo", "gbuffer", "vao_parity", "vao_cap",
                     "cap_color", "cap_normal", "cap_id", "cap_zp", "capmix_vao"):
            setattr(r, attr, Mock())
        r.state_tex.write.reset_mock()  # exclude the initial dataset upload
        r._draw_caps(np.eye(4), np.eye(4), None, None, None, {}, CUT, slice_only=True)
        clears = [c.kwargs["viewport"] for c in r.parity_fbo.clear.call_args_list]
        self.assertEqual(clears, [(2, 3, 6, 8), None])
        self.assertEqual([c.kwargs["first"] for c in r.vao_parity.render.call_args_list], [0, 6, 12])
        self.assertEqual([c.kwargs["first"] for c in r.vao_cap.render.call_args_list], [0, 6, 12])
        temporary, restored = r.state_tex.write.call_args_list
        self.assertEqual(temporary.kwargs["viewport"], (inner, 0, 1, 1))
        self.assertEqual(np.frombuffer(temporary.args[0], np.float32)[3], F_OVERRIDE | F_VISIBLE)
        self.assertEqual(restored.args[0], original.tobytes())
        np.testing.assert_array_equal(r._state_texture[0, inner], original)

    def test_image_snapshot_copies_inputs_and_excludes_unproved_or_dynamic_geometry(self):
        r = fixture()
        r.last_vp = np.eye(4)
        matrix = np.eye(4)
        clip = (np.array(PLANES), [1, 0, 0], 0)
        settings = {"custom_background": True}
        def key():
            return r._static_image_key(matrix, np.eye(4), np.ones(3), np.ones(3), np.ones(3),
                                       2., settings, clip, -1, False)
        original = key()
        self.assertIsNotNone(original)
        settings["fxaa"] = False
        r.screen_size = (961, 584)
        self.assertEqual(key(), original)
        for change in (lambda: matrix.__setitem__((1, 3), .125),
                       lambda: clip[0].__setitem__((0, 3), .125),
                       lambda: clip[1].__setitem__(2, 1),
                       lambda: settings.update(bg_bottom="#004488"),
                       lambda: settings.update(ssao_strength=.4),
                       lambda: r.update_state(r._state_texture)):
            before = key()
            change()
            self.assertNotEqual(before, key())
        for field in ("animated", "textured", "detail", "cap_depth"):
            setattr(r, field, True)
            self.assertIsNone(key())
            setattr(r, field, False)
        r.ranges, r._ranges_ready = None, Mock(is_set=Mock(return_value=False))
        self.assertIsNone(key())
        self.assertIsNone(r._frame_lists(np.eye(4), OFF, {}))
