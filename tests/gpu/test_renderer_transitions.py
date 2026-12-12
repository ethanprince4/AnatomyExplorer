"""Frame transitions on a single renderer, including reads before and after the ID cache fills."""
import unittest
from unittest.mock import patch

import numpy as np

from app.gpu.renderer import WgpuRenderer
from app.viewer.camera import OrbitCamera
from app.viewer.model import Look
from app.viewer.renderer import FrameState, Settings
from tests.gpu.test_frameprep import scene
from tests.gpu.test_pick_readback import _cpu_renderer
from tests.gpu.test_visibility_bundles import many_part_model


class FrameStateTests(unittest.TestCase):
    def test_mutable_material_and_pass_membership(self):
        r = scene()
        parts = r.model.parts
        p = parts[0]
        p.look.mottle = {"colour_a": [.2, .1, .5]}
        r._ps.set_materials(parts)
        self.assertFalse(r._ps.materials_changed(parts))
        p.look.mottle["colour_a"][0] = .8
        self.assertTrue(r._ps.materials_changed(parts))
        p.look.base = np.array([.9, .7, .2])
        r._ps.set_materials(parts)
        self.assertFalse(r._ps.materials_changed(parts))
        p.look.base[2] = .4
        self.assertTrue(r._ps.materials_changed(parts))
        p.look = Look(translucent=True, facing=(.1, .7, 2.0))
        r._ps.set_materials(parts)
        r._set_materials(parts)
        self.assertTrue(r._ps.see_through[0])
        np.testing.assert_array_equal(r._oit_base[1][0], np.array([.1, .7, 2, 1], np.float32))
        self.assertFalse(r._ps.materials_changed(parts))
        p.look.translucent = False
        self.assertTrue(r._ps.materials_changed(parts))
        r._ps.set_materials(parts)
        self.assertFalse(r._ps.see_through[0])
        p.role = "covering"
        self.assertTrue(r._ps.materials_changed(parts))

    def test_ids_at_uses_only_current_tile_and_gathers_only_misses(self):
        r = _cpu_renderer(67, 53)
        r.pick(3, 2)
        pts = [(3, 2), (3.9, 2.9), (-.1, 1), (31, 31), (67, 0)]
        self.assertEqual(r.ids_at(pts), [3353, 3353, -1, 1438, -1])
        r.queue.submit.assert_called_once()
        with patch.object(r, "_points", return_value=np.array([[8, 0, 0, 0]])) as gather:
            self.assertEqual(r.ids_at([(3, 2), (66, 52), (3, 2)]), [3353, 7, 3353])
            gather.assert_called_once_with([(66, 52)])
        r._ids_cache = None
        r.t["id"][50, 3, 0] = 11
        self.assertEqual(r.ids_at([(3, 2)]), [10])
        self.assertEqual(r.ids_at([(3, 2), (3, 2)]), [10, 10])
        self.assertEqual(r.queue.submit.call_count, 2)


class RendererTransitions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from app.gpu.device import GpuUnavailable, get_gpu
        try:
            cls.gpu = get_gpu()
        except GpuUnavailable as exc:
            raise unittest.SkipTest(str(exc)) from exc

    def setUp(self):
        import wgpu
        self.size = self.output = (139, 103)
        self.target = self.gpu.device.create_texture(
            size=(*self.output, 1), format="rgba8unorm",
            usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC)
        self.addCleanup(self.target.destroy)
        self.r = WgpuRenderer(self.gpu, cull="off", profile=True, prim_bits=3)
        self.addCleanup(self.r.release)
        self.m = many_part_model(25)
        self.cam = OrbitCamera()
        self.cam.frame_bounds(self.m.bounds_min, self.m.bounds_max, 139/103, yaw=.3, pitch=.2, duration=0)
        self.cam.snap()
        self.s = Settings(msaa=4, bounce=0)
        self.fs = FrameState(visible=np.ones(25, bool), selected=set())

    def render(self, r):
        r.render(self.target, self.size, self.cam, self.s, self.fs, out_size=self.output)

    def capture(self, r):
        self.render(r)
        w, h = self.size
        pts = [(w//2, h//2), (w//2+1, h//2), (0, 0), (w-1, h-1), (-1, 0)]
        single = r.ids_at(pts[:1])
        sparse = r.ids_at(pts)
        ids, flags = r.read_ids()
        self.assertEqual(single, sparse[:1])
        self.assertEqual(sparse, r.ids_at(pts))
        self.assertEqual(sparse, [int(ids[y, x]) for x, y in pts[:-1]] + [-1])
        tri = r.read_triangles()
        depth = r.read_depth()
        yy, xx = np.nonzero(ids >= 0)
        if len(xx):
            i = len(xx)//2
            x, y = int(xx[i]), int(yy[i])
            item, world, cap = r.pick(x, y)
            self.assertEqual((item, cap), (int(ids[y, x]), bool(flags[y, x] & 2)))
            np.testing.assert_array_equal(world, r.world_from_pixel(x, y, float(depth[y, x])))
        return (r.read_final(self.target, self.output), ids, flags, depth, r.read_normals(),
                tri, *r.triangle_info(tri))

    def test_camera_rows_and_material_changes_match_fresh_draws(self):
        r = self.r
        ref = WgpuRenderer(self.gpu, cull="off", prim_bits=3)
        self.addCleanup(ref.release)
        ref.render_bundles = False
        r.set_model(self.m)

        def check(name):
            # Force fresh rows and direct commands, retaining the same target and frame history.
            ref.set_model(self.m)
            expected = self.capture(ref)
            for attempt in range(2):
                actual = self.capture(r)
                for i, (a, b) in enumerate(zip(actual, expected)):
                    np.testing.assert_array_equal(a, b, err_msg=f"{name}, frame {attempt}, attachment {i}")
            return actual

        first = check("initial")
        self.cam.yaw += .24
        moved = check("camera")
        self.assertFalse(np.array_equal(first[1], moved[1]))
        self.cam.yaw -= .14
        self.fs.selected.add(12)
        selected = check("camera and selection")
        self.assertTrue(np.any(selected[2] & 1))
        self.fs.selected.clear()
        self.fs.visible[12] = False
        self.assertFalse(np.any(check("hidden")[1] == 12))
        self.fs.visible[12] = True
        self.m.item_offsets = np.zeros((25, 3))
        self.m.item_offsets[12, 0] = .3
        moved = check("new rows")
        self.m.item_offsets[12, 0] = -.3
        edited = check("in-place translation")
        self.assertFalse(np.array_equal(edited[1], moved[1]))
        self.m.parts[12].look.base = (.06, .9, .42)
        coloured = check("in-place material")
        self.assertFalse(np.array_equal(coloured[0], edited[0]))
        self.m.parts[12].look = Look(translucent=True, alpha=.45)
        self.assertFalse(np.any(check("translucent")[1] == 12))
        self.fs.opaque_materials = True
        self.assertTrue(np.any(check("force opaque")[1] == 12))
        self.fs.clip_on = (True, False, False)
        self.fs.clip_planes = np.array([[1., 0, 0, -2.1], [0, 1, 0, 0], [0, 0, 1, 0]])
        cut = check("cut")
        self.fs.clip_on = (False, False, False)
        with patch.object(r, "_vis_pipe", wraps=r._vis_pipe) as pipeline:
            r._read_pick_centre(0, 0)
            pipeline.assert_called_once_with(1, True)
        self.fs.clip_on = (True, False, False)
        self.fs.clip_planes[0, 3] = -1.2
        self.assertFalse(np.array_equal(cut[1], check("moved cut")[1]))
        self.fs.clip_on = (False, False, False)
        self.size, self.s.msaa = (31, 23), 1
        self.assertEqual(check("resize")[1].shape, (23, 31))
        self.fs.visible[:] = False
        blank = check("all hidden")
        self.assertTrue(np.all(blank[1] == -1))
        self.assertFalse(any(np.any(a) for a in blank[2:6]))
        self.fs.visible[:] = True
        self.assertTrue(np.any(check("restore")[1] >= 0))

    def test_model_swap_and_no_model_frame(self):
        r = self.r
        def empty():
            frame = self.capture(r)
            self.assertTrue(np.all(frame[1] == -1))
            self.assertFalse(any(np.any(a) for a in frame[2:6]))
            self.assertEqual(r.pick(60, 40), (-1, None, False))
            self.assertTrue(np.all(r.read_label_samples(11)[0] == -1))
            if r.profile:
                self.assertEqual((r.timings["shade_ms"], r.timings["ssao_ms"]), (0, 0))
        empty()
        r.set_model(self.m)
        prev = self.capture(r)
        old = int(prev[5].max())
        self.assertGreater(old, 0)
        r.set_model(many_part_model(1))
        self.fs = FrameState()
        self.assertEqual(int(r.triangle_info([old])[0][0]), -1)
        self.assertEqual(r.ids_at([(60, 40)]), [-1])
        self.assertIsNone(r.last_table)
        self.assertIsNone(r._ids_cache)
        self.assertLessEqual(int(self.capture(r)[1].max()), 0)
        r.release_model()
        empty()

    def test_failed_submission_does_not_publish_readbacks_or_reuse(self):
        r = self.r
        r.set_model(self.m)
        previous = self.capture(r)
        self.cam.yaw += .2
        with patch.object(r.queue, "submit", side_effect=RuntimeError("submit failed")):
            with self.assertRaisesRegex(RuntimeError, "submit failed"):
                self.render(r)
        self.assertFalse(r.frame_ok)
        self.assertIsNone(r._plain_frame)
        self.assertIsNone(r._ids_cache)
        self.assertEqual(r.read_ids(), (None, None))
        self.assertEqual(r.ids_at([(2, 2)]), [-1])
        self.assertTrue(np.all(r.triangle_info(previous[5])[0] == -1))
        with patch.object(r, "_geom_pipe", wraps=r._geom_pipe) as geom:
            recovered = self.capture(r)
            self.assertFalse(np.array_equal(previous[1], recovered[1]))
            self.assertEqual(geom.call_count, 1)
            self.capture(r)
            self.assertEqual(geom.call_count, 1)
