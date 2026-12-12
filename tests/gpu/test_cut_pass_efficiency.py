"""Small CPU-only contracts for the cut and transparency passes. Never requests an adapter."""
import unittest
from unittest import mock

import numpy as np

from app.gpu import caps, cutclass
from app.gpu.shading_uniforms import SIZE, pack_shading_uniforms
from app.viewer.renderer import Renderer
from tests.gpu import test_caps_reuse as cap_fixture
from tests import test_oit_features as oit_fixture


class CutPlanning(unittest.TestCase):
    def test_batched_rects_match_scalar_projection_including_eye_plane_and_offscreen(self):
        scene = cap_fixture.Scene(14)
        rng = np.random.default_rng(12)
        for m in list(scene.mats.values())[1:]:
            m[:3, 3] = rng.uniform(-2, 2, 3)
        cut = [(p.item, [p], scene._box(p)) for p in scene.parts]
        cut.append((50, scene.parts[:2], np.concatenate([cut[0][2], cut[1][2]])))
        for vp in (np.eye(4), rng.normal(size=(4, 4)), np.eye(4)[[0, 1, 3, 2]]):
            got = caps._single_rects(cut, vp, 617, 319)
            expected = {it: Renderer._screen_rect(b, vp, 617, 319) for it, ps, b in cut if len(ps) == 1}
            self.assertEqual(got, expected)

    def test_strict_crossings_match_the_original_corner_test(self):
        scene = cap_fixture.Scene(18)
        # Two separated parts of the same item, neither intersecting on its own.
        scene.parts[1].item = 0
        scene.mats[1][0, 3], scene.mats[2][0, 3] = -0.6, 0.6
        scene.mats[3][0, 3] = 0.3     # exactly tangent
        scene.mats[4][0, 3] = np.nextafter(0.3, 0.0)
        scene.mats[5][0, 3] = np.nextafter(0.3, 1.0)
        rng = np.random.default_rng(44)
        for m in list(scene.mats.values())[5:]:
            m[:3] = rng.normal(size=(3, 4))
        groups = {}
        for p in reversed(scene.parts):
            groups.setdefault(p.item, []).append(p)
        for on in ((1, 0, 0), (0, 1, 1), (1, 1, 1)):
            if on[1]:
                scene.planes[1:] = rng.normal(size=(2, 4))
            actual, mats = caps._cut_items(scene, groups, scene.planes, on)
            expected = {}
            for it, parts in groups.items():
                box = np.concatenate([scene._box(p) for p in parts])
                for i in range(3):
                    dd = box @ scene.planes[i, :3] + scene.planes[i, 3]
                    if on[i] and dd.min() < 0 < dd.max():
                        expected[it] = box
            self.assertEqual([it for it, _, _ in actual], list(expected))
            if not on[1]:
                self.assertIn(0, expected)
                self.assertNotIn(2, expected)
                self.assertIn(3, expected)
                self.assertNotIn(4, expected)
            for it, parts, box in actual:
                np.testing.assert_array_equal(box, expected[it])
                for p in parts:
                    np.testing.assert_array_equal(mats[p.id], scene.part_matrix(p))
        scene._box = lambda p: np.full((8, 3), 2.0)
        self.assertEqual(caps._cut_items(scene, groups, scene.planes, (1, 0, 0)), ([], {}))

    def test_plane_drag_repacks_one_prefix_and_keeps_exact_materials(self):
        scene = cap_fixture.Scene(10)
        scene.parts[2].look.detail = (0.25, 15.0, 0.5, 2.0)
        scene.mats[4][0, 0] = -1
        scene.fs.override[6] = np.array([0.5, 0.125, 0.8])
        c = caps.CapPasses(cap_fixture.Device())
        scene.plan(c)
        scene.planes[0, 3] = 0.125
        scene.on, scene.mode = (1, 1, 0), 1
        with mock.patch.object(caps, "pack_shading_uniforms", wraps=pack_shading_uniforms) as pack:
            plan = scene.plan(c)
        self.assertEqual(pack.call_count, 1)
        self.assertEqual(plan.n_draws, 10)
        for pi, record in zip(plan.parts, plan.records):
            p = scene.parts[pi]
            values = {}
            Renderer._clip_uniforms(values.__setitem__, (scene.planes, scene.on, scene.mode))
            values.update(caps.look_uniforms(p, scene.fs))
            values.update(u_noclip=0, u_batched=0, u_flip=int(pi == 3), u_weight=0.0)
            self.assertEqual(record, pack_shading_uniforms(values))
        scene.look = lambda p: {"u_clip_mode": 0, "u_clip1": (0, 0, 0, -1)}
        self.assertNotEqual(scene.plan(c).records[0][:caps.CLIP_BYTES], plan.records[0][:caps.CLIP_BYTES])
        scene.look = None
        self.assertEqual(scene.plan(c).records, plan.records)

    def test_ortho_margin_and_conservative_single_plane(self):
        wc, axes, half = cutclass.box_world([[-1, -1, -1]] * 3, [[1, 1, 1]] * 3, np.stack([np.eye(4)] * 3))
        wc[:, 0] = [-2, 0, 2]
        lo, hi = cutclass.plane_bounds(wc, axes, half, np.eye(4), (1, 0, 0))
        self.assertEqual(lo.shape, (3, 1))
        with mock.patch.object(np.linalg, "norm", side_effect=AssertionError("orthographic depth is constant")):
            margin = cutclass.pixel_margin(wc, axes, half, None, 0.5, True, 1024)
        for mode in (0, 1):
            got = cutclass.classes_from_bounds(lo, hi, [1], margin, mode)
            self.assertEqual(got.tolist(), [cutclass.REMOVED, cutclass.STRADDLE, cutclass.KEPT])
            got = cutclass.classes_from_bounds(lo, hi, [1], np.full(3, np.inf), mode)
            self.assertEqual(got.tolist(), [cutclass.STRADDLE] * 3)


class CutCommands(unittest.TestCase):
    def test_disjoint_scissors_share_passes_and_overlap_is_an_order_barrier(self):
        scene = cap_fixture.Scene(4)
        c = caps.CapPasses(cap_fixture.Device())
        c.compact = False
        plan = scene.plan(c)
        c._pipe = lambda key: key
        rects = [(10, 20, 50, 60), (50, 30, 70, 60), (49, 59, 55, 90), (12, 34, 19, 45)]
        for ci, rect in zip(plan.items, rects):
            ci.rect = rect
        batches = list(caps._disjoint_batches(plan.items))
        self.assertEqual([[ci.item for ci in group] for group in batches], [[0, 1], [2, 3]])
        enc = mock.MagicMock()
        passes = [mock.MagicMock() for _ in range(8)]
        enc.begin_render_pass.side_effect = passes
        c.encode_gather(enc, plan, (object(), 14, 15))
        desc = [call.kwargs for call in enc.begin_render_pass.call_args_list]
        self.assertEqual(len(desc), 4)
        self.assertEqual(desc[0]["timestamp_writes"]["beginning_of_pass_write_index"], 14)
        self.assertEqual(desc[3]["timestamp_writes"]["end_of_pass_write_index"], 15)
        self.assertEqual([d["depth_stencil_attachment"]["depth_load_op"] for d in desc],
                         ["clear", "clear", "load", "load"])
        self.assertEqual([call.args[-1] for rp in passes[:4] for call in rp.draw_indexed.call_args_list],
                         [0, 1, 0, 1, 2, 3, 2, 3])
        self.assertEqual([call.args for call in passes[1].set_scissor_rect.call_args_list],
                         [(10, 180, 40, 40), (50, 180, 20, 30)])
        self.assertEqual(passes[2].draw.call_count, 2)  # local depth resets before the overlapping batch
        self.assertNotIn("nd_copy", c.t)
        self.assertIs(c._bg_lay.entries[3]["resource"], c.v["col"])
        ids, nd = cap_fixture.Texture(), cap_fixture.Texture()
        c.encode_lay_in(enc, ids, nd)
        enc.copy_texture_to_texture.assert_called_once_with(
            {"texture": nd, "origin": (10, 20, 0)}, {"texture": c.t["col"], "origin": (10, 20, 0)}, (60, 70, 1))
        c.encode_colour(enc, object())
        self.assertEqual(enc.begin_render_pass.call_args.kwargs["color_attachments"][0]["load_op"], "clear")
        c.encode_depth(enc, object(), gl_order=True)
        c.encode_depth(enc, object(), gl_order=False)
        for rp in passes[4:7]:
            rp.set_scissor_rect.assert_called_once_with(10, 20, 60, 70)
        passes[7].set_scissor_rect.assert_called_once_with(10, 150, 60, 70)
        c.ensure_targets(200, 100)
        self.assertEqual(c._scissor(False), (0, 0, 200, 100))

    def test_cut_release_drops_scratch_then_rebuilds(self):
        scene = cap_fixture.Scene()
        c = caps.CapPasses(cap_fixture.Device())
        c.compact, c.min_density = True, 0
        self.assertIsNotNone(scene.plan(c).mask)
        buffers = [*c._mb.values(), c._draw_buf, c._shade_buf, c._dsel_buf, c._clg[1]]
        c.release()
        self.assertTrue(all(b.destroyed for b in buffers))
        self.assertIsNone(c.last_mask)
        self.assertEqual(c._clg, (None, None))
        self.assertIsNotNone(scene.plan(c).mask)


class _BundleRecorder(oit_fixture.Recorder):
    def set_bind_group(self, index, group, offsets=()):
        if index == 1:
            self.binding = (offsets[0], group.desc["entries"][4]["resource"])
        if index == 2:
            self.page = group

    def draw(self, *args):
        self.draws.append((self.pipeline, self.binding, self.page, args))

    draw_indexed = draw


class GhostCommands(unittest.TestCase):
    def test_grouped_draw_order_physical_offsets_and_ranges(self):
        for stage in (0, 1, 2):
            scene = oit_fixture.Scene(72)
            scene.dev.create_render_bundle_encoder = lambda **kw: _BundleRecorder()
            pas = scene.pas
            geom = oit_fixture.geometry(72, stage)
            geom.pages.append(oit_fixture.geometry(1, stage).pages[0])
            geom.page_of[::5] = 1
            pas.set_geometry(geom)
            views = [object(), object()]
            ids = np.arange(72)
            looks = np.array([0, 4, 15])[ids % 3]
            first, count = ids * 6, np.full(len(ids), 6)
            tex = np.where(looks == 0, -1, ids % 2)
            rows = np.zeros((len(ids), 60), np.float32)
            rows[:, 53:56] = np.stack([ids % 2, ids / 100., ids / 80.], axis=1)

            def verify(order, camera):
                rec = scene.frame(parts=order, looks=looks[order], first=first[order], count=count[order],
                                  tex=tex[order], texture=views.__getitem__, rows=rows[order],
                                  glob={"u_campos": camera})
                k = pas._kept
                self.assertEqual(len(k.uniforms), len(np.unique(k.slot_look[:k.n_slots])))
                blob = next(b for buf, _, b in reversed(scene.dev.writes) if buf is pas._su_buf)
                self.assertEqual(len(blob), len(k.uniforms) * pas.su_stride)
                draws = [d for bundle in rec.bundles for d in bundle.draws]
                self.assertEqual(len(draws), len(order))
                for i, (pipe, (offset, view), page, args) in zip(order, draws):
                    self.assertEqual((args[0], args[2], args[-1]), (count[i], first[i], k.slot_of[i]))
                    self.assertEqual(len(args), 4 if stage else 5)
                    self.assertIs(view, pas._white if tex[i] == -1 else views[tex[i]])
                    self.assertIs(page, pas._page_bg[geom.page_of[i]])
                    self.assertEqual(oit_fixture.pipe_mask(pipe), looks[i])
                    expected = pack_shading_uniforms({"u_campos": camera}, scene.looks[looks[i]])
                    self.assertEqual(blob[offset:offset + SIZE], expected)
                np.testing.assert_array_equal(k.rows[k.slot_of[order]], rows[order])
                return rec.bundles

            original = verify(ids, (1., 2., 3.))
            self.assertEqual(len(original), 3)
            self.assertEqual(verify(ids, (3., 0., 1.)), original)
            self.assertEqual(verify(ids[1:], (1., 2., 3.))[1:], original[1:])
            first[10] += 3
            count[10] -= 3
            revised = verify(ids, (1., 2., 3.))
            self.assertIsNot(revised[0], original[0])
            self.assertEqual(revised[1:], original[1:])
            looks[0] = 8
            verify(ids[::-1], (2., 3., 4.))
            verify(ids[::2], (-1., 3., 4.))
            verify(ids, (2., 5., 4.))
            pas.set_geometry(None)
            self.assertIsNone(pas._draw_buf)
            self.assertIsNone(pas._su_buf)
            self.assertIsNone(pas._bg0_anim)

    def test_removed_global_override_restores_shared_look_and_pipeline(self):
        scene = oit_fixture.Scene()
        # Zero is both the default in an empty global block and an explicit override.
        off = scene.frame(looks=(15, 15), glob={"u_has_tex": 0})
        self.assertEqual(oit_fixture.bundle_masks(off), [11, 11])
        on = scene.frame(looks=(15, 15))
        self.assertEqual(oit_fixture.bundle_masks(on), [15, 15])
        k = scene.pas._kept
        self.assertEqual(k.uniform_slot.tolist(), [0, 0])
        self.assertEqual(k.blocks[1, :SIZE].tobytes(), scene.looks[15])


if __name__ == "__main__":
    unittest.main()
