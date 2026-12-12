"""Renderer readbacks. The CPU cases never request an adapter. GPU cases use offscreen textures only."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.gpu.renderer import WgpuRenderer


class _Stage:
    """Poison the mapped memory on unmap so any views that escaped immediately fail comparisons."""
    def __init__(self, size, **_):
        self.size = size
        self.data = bytearray(size)
        self.mapped = self.destroyed = False

    def map_sync(self, mode, start, size):
        assert not self.mapped and not self.destroyed and start == 0 and 0 < size <= self.size
        self.mapped = True

    def read_mapped(self, start, size, *, copy):
        assert self.mapped and not copy
        return memoryview(self.data)[start:start + size].toreadonly()

    def unmap(self):
        assert self.mapped
        self.mapped = False
        self.data[:] = b"\xa5" * self.size

    def destroy(self):
        self.destroyed = True


class _Encoder:
    def copy_texture_to_buffer(self, src, dst, extent):
        x, y, _ = src.get("origin", (0, 0, 0))
        w, h, _ = extent
        a = src["texture"]
        assert a.shape[0] >= y + h and a.shape[1] >= x + w and min(x, y) >= 0
        assert not dst["buffer"].mapped and dst["bytes_per_row"] % 256 == 0
        for j in range(h):
            first = dst["offset"] + j * dst["bytes_per_row"]
            row = a[y + j, x:x + w].tobytes()
            assert first + len(row) <= dst["buffer"].size
            dst["buffer"].data[first:first + len(row)] = row

    def copy_buffer_to_buffer(self, src, start, dst, offset, size):
        assert not dst.mapped
        dst.data[offset:offset + size] = src[start:start + size]

    def finish(self):
        return self


def _cpu_renderer(w, h):
    r = WgpuRenderer.__new__(WgpuRenderer)
    r.device = SimpleNamespace(create_buffer=_Stage, create_command_encoder=_Encoder)
    r.queue = SimpleNamespace(submit=Mock())
    r.size, r.frame_ok, r._gather, r._ids_cache = (w, h), True, {}, None
    r.last_camera = (np.eye(4), None, w / h, False, (0.7, 0.6), (w, h))
    ids = np.arange(w * h, dtype=np.float32).reshape(h, w)
    r.t = {"id": np.stack((ids + 1, ids % 4), -1),
           "nd": np.stack((ids, ids * 2, -ids, ids + 0.25), -1),
           "tri": (ids.astype(np.uint32) | 0x7fc00000)[..., None]}
    return r


class CpuReadbackTests(unittest.TestCase):
    def test_exact_hover_coordinates_edges_and_frame_invalidation(self):
        for w, h in ((67, 53), (7, 3), (2, 32)):
            r = _cpu_renderer(w, h)
            for x, y in ((-0.1, 0), (0, -1), (w, 0), (0, h), (np.nan, 0)):
                self.assertEqual(r.pick(x, y), (-1, None, False))
            r.queue.submit.assert_not_called()
            r.pick(0, 0)
            r.pick(1, 1)
            self.assertEqual(r.ids_at([(1.75, 0.125)]), [(h - 1) * w + 1])
            self.assertEqual(r.queue.submit.call_count, 1)
            for x, y in ((0.25, 0.8), (w - 0.125, h - 0.25), (w / 2, h / 2), (0, h - 1), (w - 1, 0)):
                gy = h - 1 - int(y)
                i, point, cap = r.pick(x, y)
                j = gy * w + int(x)
                self.assertEqual((i, cap), (j, bool(j & 2)))
                d = j + 0.25
                np.testing.assert_array_equal(point, [((x + 0.5) / w * 2 - 1) * 0.7 * d,
                                                      ((gy + 0.5) / h * 2 - 1) * 0.6 * d, -d])
            r.frame_ok = False
            self.assertEqual(r.pick(w - 1, 0), (-1, None, False))
            self.assertIsNone(r.read_label_samples(2))
            self.assertEqual(r.ids_at([(0, 0)]), [-1])
            r.t["id"][h - 1, w - 1] = [31, 0]
            r._ids_cache, r.frame_ok = None, True
            self.assertEqual(r.pick(w - 1, 0)[0], 30)

    def test_centre_fallback_is_per_exact_pixel_and_per_frame(self):
        r = _cpu_renderer(5, 4)
        r.id_format, r.last_draws, r.last_prim_bits, r.last_vp = "r32uint", [1], 8, np.eye(4)
        r.last_table = np.zeros((2, 40), np.float32)
        r.last_table.view(np.uint32)[1, 33] = 17
        r.t["nd"][..., 3] = 0
        r.t["id"][..., 0] = 0
        r.t["nd"][2, 3, 3] = np.nan
        r._read_pick_centre = Mock(side_effect=[(257, 0.5), (0, 1.0), (0, 1.0)])
        item, world, cap = r.pick(3.75, 1.1)
        self.assertEqual((item, cap), (17, False))
        np.testing.assert_array_equal(world, [3.5 / 5 * 2 - 1, 2.5 / 4 * 2 - 1, 0])
        world[:] = 99
        self.assertEqual(r.pick(3, 1)[1][2], 0)
        self.assertEqual(r.ids_at([(3, 1)]), [-1])
        r._read_pick_centre.assert_called_once_with(3, 2)
        self.assertEqual(r.pick(2, 1), (-1, None, False))
        r._ids_cache = None
        self.assertEqual(r.pick(2, 1), (-1, None, False))
        self.assertEqual(r._read_pick_centre.call_count, 3)

    def test_padded_rows_are_detached_and_final_uses_its_own_size_and_orientation(self):
        r = _cpu_renderer(37, 5)
        ids, flags = r.read_ids()
        depth, normal, tri = r.read_depth(), r.read_normals(), r.read_triangles()
        target = np.arange(3 * 13 * 4, dtype=np.uint8).reshape(3, 13, 4)
        rgb = r.read_final(target, (13, 3))
        for got, expected in ((ids, r.t["id"][::-1, :, 0] - 1), (flags, r.t["id"][::-1, :, 1]),
                              (depth, r.t["nd"][::-1, :, 3]), (normal, r.t["nd"][::-1, :, :3]),
                              (tri, r.t["tri"][::-1, :, 0]), (rgb, target[..., :3])):
            self.assertTrue(got.flags.c_contiguous)
            np.testing.assert_array_equal(got, expected)
        self.assertEqual(r.ids_at([(0, 0), (36.5, 4.5), (-0.2, 2)]), [148, 36, -1])
        self.assertEqual(r.queue.submit.call_count, 5)

    def test_gathers_share_staging_and_keep_label_rounding_and_triangle_bits(self):
        r = _cpu_renderer(5, 3)
        grid = np.array([[0, 0, 1, 1], [1.5, 2.5, 3.5, 4.5], [3, 2, 3, 4],
                         [4, 5, 6, 7], [8, 1, 9, 10], [11, 3, 12, 0]], np.float32)
        r._gather_run = Mock(return_value=(_Encoder(), Mock(), {"out": grid.tobytes()}))
        ids, flags, depth, centre = r.read_label_samples(2)
        self.assertEqual(ids.dtype, np.int32)
        self.assertEqual(depth.dtype, np.float32)
        for got, col in zip((ids, flags, depth, centre), range(4)):
            values = grid[:, col].reshape(2, 3)
            expected = values if col == 2 else np.rint(values).astype(np.int32) - int(col != 1)
            np.testing.assert_array_equal(got, expected)
        stage = r._gather["stage"]
        grid.view(np.uint32)[:, 3] = [0, 1, 0x7fc01234, 0x7f800001, 0x80000001, 0xffffffff]
        r._gather_run.return_value = (_Encoder(), Mock(), {"out": grid.tobytes()})
        pts = r._points([(0, 0)] * 6)
        np.testing.assert_array_equal(pts.view(np.uint32), grid.view(np.uint32))
        self.assertIs(stage, r._gather["stage"])
        self.assertEqual(r.queue.submit.call_count, 2)
        self.assertEqual(r._points([]).shape, (0, 4))

    def test_failed_unpack_and_map_discard_unusable_staging(self):
        r = _cpu_renderer(2, 2)
        stage = r._readback_buffer(32)
        with self.assertRaisesRegex(ValueError, "unpack"):
            r._readback(_Encoder(), stage, 32, Mock(side_effect=ValueError("unpack")))
        self.assertTrue(stage.destroyed)
        self.assertFalse(stage.mapped)
        stage = r._readback_buffer(32)
        stage.map_sync = Mock(side_effect=RuntimeError("pending"))
        with self.assertRaisesRegex(RuntimeError, "pending"):
            r.read_depth()
        self.assertTrue(stage.destroyed)
        np.testing.assert_array_equal(r.read_depth(), r.t["nd"][::-1, :, 3])

    def test_grid_does_not_grow_the_point_list_and_large_captures_are_transient(self):
        r = _cpu_renderer(5, 4)
        r.bgl_gather = object()
        r.device.create_bind_group = Mock(side_effect=lambda **kw: object())
        r.device.create_buffer = lambda **kw: SimpleNamespace(destroy=Mock(), **kw)
        g = r._gather_buffers(640 * 360, 0)
        old_pts, out, bg = g["pts"], g["out"], g["bg"]
        self.assertEqual(old_pts.size, 64 * 8)
        self.assertIs(r._gather_buffers(60, 60)["bg"], bg)
        g = r._gather_buffers(65, 65)
        old_pts.destroy.assert_called_once()
        self.assertIs(g["out"], out)
        self.assertIsNot(g["bg"], bg)
        stage = r._readback_buffer(24576)
        self.assertIs(r._readback_buffer(512), stage)
        capture = r._readback_buffer(9 << 20)
        self.assertEqual(capture.size, 9 << 20)
        self.assertIs(r._gather["stage"], stage)
        capture.map_sync, capture.unmap, capture.read_mapped = Mock(), Mock(), Mock(return_value=b"x")
        self.assertEqual(r._readback(_Encoder(), capture, capture.size, bytes), b"x")
        capture.destroy.assert_called_once()

    def test_split_draw_and_lod_offsets_preserve_original_and_raw_culled_ids(self):
        r = _cpu_renderer(2, 2)
        r.last_prim_bits = 3
        r.last_table = np.zeros((4, 40), np.float32)
        tu = r.last_table.view(np.uint32)
        tu[1:, 32], tu[1:, 35], tu[1:, 28] = [0, 0, 1], [1, 1, 7], [57, 81, 123]
        r._ps = SimpleNamespace(first=np.array([[21, 57], [123, 123]], np.int64), levels=2)
        r.geom = SimpleNamespace(order=SimpleNamespace(original=lambda p, k, t: 99 - t))
        r.culler = SimpleNamespace(cd=SimpleNamespace(level_range=np.array([[0, 2], [1, -1]])),
                                   decode_ids=lambda a: (None, np.zeros_like(a), np.full_like(a, 27), np.full_like(a, 2)))
        p, level, t = r.triangle_info([[0, 9, 18], [31, 40, 0x80000004]])
        np.testing.assert_array_equal(p, [[-1, 0, 0], [1, -1, 0]])
        np.testing.assert_array_equal(level, [[-1, 1, 1], [7, -1, 1]])
        np.testing.assert_array_equal(t, [[-1, 98, 89], [92, -1, 27]])
        self.assertEqual(t.dtype, np.int64)

    def test_pick_bundle_has_independent_bindings_and_drops_with_the_draws(self):
        r = _cpu_renderer(5, 4)
        r.render_bundles, r.id_format = True, "r32uint"
        r._fs, r._bg0_vis, r._vis_page_bg, r.geom = SimpleNamespace(clip_on=[False]), object(), [object()], object()
        r._vis_bundle, r._vis_pipe, r._draw_slots = object(), Mock(return_value=object()), Mock()
        normal_bundle = r._vis_bundle
        r.last_draws = list(range(16))
        r._draws = SimpleNamespace(entries=r.last_draws)
        r.device.create_render_bundle_encoder = Mock(side_effect=lambda **_: Mock())
        rp = Mock()
        r._draw_pick_slots(rp)
        r._draw_pick_slots(rp)
        self.assertEqual(r._draw_slots.call_count, 1)
        self.assertEqual(rp.execute_bundles.call_count, 2)
        self.assertIs(r._vis_bundle, normal_bundle)
        r._bg0_vis = object()
        r._draw_pick_slots(rp)
        r._vis_pipe.return_value = object()
        r._draw_pick_slots(rp)
        r._draws = SimpleNamespace(entries=r.last_draws)
        r._draw_pick_slots(rp)
        self.assertEqual(r._draw_slots.call_count, 4)
        r.render_bundles = False
        r._draw_pick_slots(rp)
        r._draw_slots.assert_called_with(rp, r.last_draws)


class GpuReadbackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from app.gpu.device import get_gpu, GpuUnavailable
        try:
            cls.gpu = get_gpu()
        except GpuUnavailable as exc:
            raise unittest.SkipTest(str(exc)) from exc

    def scene(self, model, size):
        import wgpu
        from app.viewer.camera import OrbitCamera
        from app.viewer.renderer import Settings
        r = WgpuRenderer(self.gpu, cull="off", prim_bits=3)
        self.addCleanup(r.release)
        r.set_model(model)
        target = r.device.create_texture(size=(*size, 1), format="rgba8unorm",
                                        usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC)
        self.addCleanup(target.destroy)
        cam, s = OrbitCamera(), Settings()
        cam.set_scene(model.bounds_min, model.bounds_max)
        s.msaa = 4
        return r, target, cam, s

    def test_fresh_pixels_against_gather_and_unbundled_centre_after_state_changes(self):
        from app.viewer.renderer import FrameState
        from tests.gpu.test_visibility_bundles import many_part_model
        model = many_part_model(25)
        size = (133, 95)
        r, target, cam, s = self.scene(model, size)
        r.render_bundles = True
        cam.frame_bounds(model.bounds_min, model.bounds_max, size[0] / size[1], yaw=.3, pitch=.2, duration=0)
        cam.snap()
        prior = None
        for idx, fs in enumerate((FrameState(), FrameState(selected=frozenset({12}), visible=np.arange(25) % 2 == 0),
                                  FrameState(clip_on=(True, False, False),
                                             clip_planes=((1., 0., 0., -2.), (0., 1., 0., 0.), (0., 0., 1., 0.))),
                                  FrameState())):
            if idx == 2:
                cam.yaw += .3
                cam.snap()
            if idx == 3:
                size, s.msaa = (21, 17), 1
            w, h = size
            r.render(target, size, cam, s, fs, out_size=(133, 95))
            pts = [(x, y) for y in (0, h // 2, h - 1) for x in (0, w // 2, w - 1)]
            if prior is not None and idx < 3:
                pts.append(prior)
            rows = r._points(pts)
            for (x, y), row in zip(pts, rows):
                pair, d = r._pick_pixel(x, h - 1 - y)
                np.testing.assert_array_equal(pair, row[:2])
                self.assertEqual(d, float(row[2]))
            depth = r.read_depth()
            yy, xx = np.nonzero(depth > 0)
            self.assertGreater(len(xx), 0)
            prior = x, y = int(xx[0]), int(yy[0])
            item, point, cut = r.pick(x + .25, y + .9)
            values = r.ids_at(pts)
            ids, flags = r.read_ids()
            self.assertEqual(values, [ids[py, px] for px, py in pts])
            self.assertEqual((item, cut), (ids[y, x], bool(flags[y, x] & 2)))
            np.testing.assert_array_equal(point, r.world_from_pixel(x + .25, y, float(depth[y, x])))
            for step in (1, 4, 17):
                a, b, c, e = r.read_label_samples(step)
                cy = np.minimum(np.arange(0, h, step) + step // 2, h - 1)
                cx = np.minimum(np.arange(0, w, step) + step // 2, w - 1)
                for got, ref in ((a, ids[::step, ::step]), (b, flags[::step, ::step]),
                                 (c, depth[np.ix_(cy, cx)]), (e, ids[np.ix_(cy, cx)])):
                    np.testing.assert_array_equal(got, ref)
            self.assertLessEqual(r._gather["pts"].size, 64 * 8)
            # Exercise *both* 1x draws at identical viewport offsets, including a guaranteed visible pixel.
            for px, py in [(0, 0), (int(xx[len(xx) // 2]), int(yy[len(yy) // 2]))]:
                r.render_bundles = False
                ref = r._read_pick_centre(px, h - 1 - py)
                r.render_bundles = True
                self.assertEqual(r._read_pick_centre(px, h - 1 - py), ref)
        r.release_model()
        self.assertEqual(r.pick(0, 0), (-1, None, False))

    def test_thinner_than_msaa_feature_still_hits_the_exact_centre(self):
        from app.viewer.model import Look
        from tools.perf.gpu.caps_parity import SynthModel, box_mesh
        size = (129, 97)
        mesh = box_mesh(.001, .4, .1, np.random.default_rng(2))
        model = SynthModel([dict(mesh=mesh, matrix=np.eye(4), look=Look(base=(.7, .5, .2), rough=.6), item=0)],
                           [dict(name="thin")])
        r, target, cam, s = self.scene(model, size)
        cam.ortho, cam.ortho_width = True, 2.
        r.render(target, size, cam, s)
        if r.id_format != "r32uint" or r.samples != 4:
            self.skipTest("requires the 4x r32uint centre-fallback path")
        x, y = size[0] // 2, size[1] // 2
        self.assertEqual(r.read_depth()[y, x], 0)
        self.assertEqual(r.pick(x, y)[0], 0)
        self.assertEqual(r.pick(x + 1, y)[0], -1)
        self.assertEqual(r.pick(x - 1, y)[0], -1)
