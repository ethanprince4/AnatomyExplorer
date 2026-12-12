"""CPU-only contracts for the model viewer's optional OpenGL passes."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import moderngl
import numpy as np

from app.viewer import shaders
from app.viewer.camera import OrbitCamera
from app.viewer.model import Item, Look, Part, ViewerModel
from app.viewer.renderer import FrameState, Renderer, Settings


class _Object:
    """Record allocation, binding and draw order without an OpenGL context."""

    def __init__(self, ctx, *args, **options):
        self.ctx, self.args, self.options = ctx, args, options
        self.uniforms, self.draws, self.released = {}, [], 0

    def use(self, unit=None):
        if unit is None:
            self.ctx.fbo = self
        else:
            self.ctx.textures[unit] = self

    def get(self, name, default):
        return self.uniforms.setdefault(name, SimpleNamespace(write=self.write))

    def write(self, data, **kwargs):
        pass

    def clear(self, *args, **kwargs):
        pass

    def render(self, mode, *, vertices, first=0):
        self.draws.append((self.ctx.fbo, first, vertices))

    def release(self):
        self.released += 1


class _Context:
    info = {}
    version_code = 410
    max_samples = 8

    def __init__(self):
        self.textures, self.objects = {}, []

    def _allocate(self, *args, **options):
        obj = _Object(self, *args, **options)
        self.objects.append(obj)
        return obj

    program = vertex_array = texture = framebuffer = depth_texture = _allocate
    buffer = depth_renderbuffer = renderbuffer = _allocate

    def enable(self, flags):
        pass

    disable = enable

    def copy_framebuffer(self, dst, src):
        pass


def _model(compact=False):
    m = ViewerModel()
    if compact:
        m.kind = "procedural"
    verts, inds = [], []
    for i in range(2):
        p = Part(i + 1, 0, str(i), "", "", "", "", "", {}, Look(), item=i)
        xyz = np.array([[-.4, -.3, 0.], [.4, -.3, 0.], [0., .3, 0.]], np.float32)
        xyz[:, 0] += .35 * i
        m._add_part(p, xyz, np.tile([0., 0., 1.], (3, 1)), np.arange(3, dtype=np.uint32), verts, inds)
        m.items.append(Item(i, str(i), str(i), "", parts=[p]))
    m._finish(verts, inds)
    return m


class ViewerGlFallbackTests(unittest.TestCase):
    def setUp(self):
        self.ctx = _Context()
        spec = _Object(self.ctx)
        spec.layers = 6
        env = SimpleNamespace(spec=spec, sh=np.zeros((9, 3)))
        with patch("app.viewer.renderer.Environment", return_value=env):
            self.r = Renderer(self.ctx)
        self.addCleanup(self.r.release)
        self.target = self.ctx.framebuffer([])
        self.cam = OrbitCamera()
        self.m = _model()
        self.r.set_model(self.m)
        self.s = Settings(ao=False)
        self.fs = FrameState(visible=np.ones(2, dtype=bool))

    def frame(self, **kwargs):
        self.r.render(self.target, (96, 64), self.cam, self.s, self.fs, **kwargs)
        self.assertTrue(self.r.frame_ok)
        return self.r.t

    def test_passes_grow_on_demand_preserve_gi_and_share_depth(self):
        t = self.frame()
        core = t.copy()
        self.assertTrue({"ray_depth", "ao", "accum", "cap_id", "final"}.isdisjoint(t))
        self.assertIs(self.r.vaos["pre"].draws[-1][0], t["fbo_pre"])
        self.assertEqual(self.r.u[self.r.p_comp].cache["u_accum"], 0)
        self.s.ao = True
        self.frame()
        self.assertEqual(t["ray_depth"].args, ((96, 64), 1))
        self.assertEqual(t["ray_depth"].options, {"dtype": "f4"})
        self.assertEqual(t["ray_depth"].filter, (moderngl.NEAREST,) * 2)
        self.assertFalse(t["ray_depth"].repeat_x or t["ray_depth"].repeat_y)
        self.assertEqual(t["fbo_pre_ao"].args, ([t["nd"], t["id"], t["ray_depth"]], t["pre_depth"]))
        self.assertIs(self.r.vaos["pre"].draws[-1][0], t["fbo_pre_ao"])
        self.assertEqual(self.r.u[self.r.p_ssao].cache["u_ray_depth"], 2)
        self.assertNotIn("fbo_oit", t)
        self.fs.ghost = np.array([True, False])
        self.frame(out_size=(100, 75))
        self.assertEqual(t["fbo_oit"].args, ([t["acc_ms"], t["wgt_ms"]], t["depth_ms"]))
        for name, comps in (("acc_ms", 4), ("wgt_ms", 1)):
            self.assertEqual(t[name].args, ((96, 64), comps))
            self.assertEqual(t[name].options, {"samples": 8, "dtype": "f2"})
        self.assertIs(self.ctx.textures[1], t["accum"])
        self.assertIs(self.ctx.textures[2], t["weight"])
        self.assertIs(self.ctx.textures[0], t["final"])
        self.assertEqual({k: t[k] for k in core}, core)
        allocated = t.copy()
        self.fs.ghost[:] = False
        self.frame()
        self.assertEqual(self.r.u[self.r.p_comp].cache["u_weight"], 0)
        self.fs.ghost[:] = True
        self.frame()
        self.assertEqual(t, allocated)
        self.s.msaa = 4
        fresh = self.frame()
        self.assertTrue(all(obj.released == 1 for obj in allocated.values()))
        self.assertEqual(fresh["wgt_ms"].options["samples"], 4)
        self.assertNotIn("final", fresh)

    def test_bounce_only_reads_a_completed_resolve_at_the_current_size_and_samples(self):
        self.s.ao = True

        def check(expected, size=(96, 64)):
            self.r.render(self.target, size, self.cam, self.s, self.fs)
            self.assertEqual(self.r.u[self.r.p_ssao].cache["u_gi_on"], expected)

        check(0.0)  # no history at startup
        check(1.0)
        self.s.msaa = 4
        check(0.0)  # fresh target, even at the same resolution
        check(1.0)
        check(0.0, (97, 64))
        check(1.0, (97, 64))
        self.r.set_model(_model(compact=True))
        check(0.0, (97, 64))  # same framebuffer, different model
        check(1.0, (97, 64))
        self.s.bounce = 0.0
        check(0.0, (97, 64))
        self.s.bounce = 0.6
        self.s.ao = False
        self.frame()
        self.s.ao = True
        check(1.0)  # the AO-off frame still produced an opaque resolve
        self.fs.ghost = np.array([True, False])
        with patch.object(self.ctx, "renderbuffer", side_effect=moderngl.Error("allocation")):
            with self.assertRaises(moderngl.Error):
                self.frame()
        check(0.0)  # no valid frame after an interrupted pass
        check(1.0)

    def test_optional_allocation_failure_discards_only_new_objects_then_retries(self):
        before = self.frame().copy()
        self.fs.ghost = np.array([True, False])
        self.s.ao = True
        start = len(self.ctx.objects)
        with patch.object(self.ctx, "renderbuffer", side_effect=moderngl.Error("allocation")):
            with self.assertRaises(moderngl.Error):
                self.frame()
        self.assertFalse(self.r.frame_ok)
        self.assertEqual(self.r.t, before)
        self.assertTrue(all(obj.released == 0 for obj in before.values()))
        partial = self.ctx.objects[start:]
        self.assertTrue(partial)
        self.assertTrue(all(obj.released == 1 for obj in partial))
        self.assertIn("fbo_oit", self.frame())

    def test_light_uniforms_keep_the_shared_recorder_contract_when_ao_is_off(self):
        # The wgpu backend records GL light parameters against stand-in
        # textures. A missing optional GL attachment must not change them.
        fake = SimpleNamespace(t={"ao": Mock()}, white=Mock(), env=self.r.env, shadow_maps=self.r.shadow_maps,
                               _shadow_mats=self.r._shadow_mats, _shadow_texel=self.r._shadow_texel,
                               _shadow_soft=self.r._shadow_soft)
        lights = [(np.ones(3), np.ones(3), .2, .35)] * 3
        values = []
        for owner in (fake, self.r):
            rec = Mock()
            rec.prog.get.return_value = None
            Renderer._light_uniforms(owner, rec, self.cam.view_matrix(), self.cam.position(),
                                     lights, self.s, (96, 64), self.cam)
            values.append({name: np.asarray(value).tobytes() for (name, value), _ in rec.call_args_list})
        self.assertEqual(values[0], values[1])
        self.assertEqual(values[0]["u_ao_on"], np.asarray(0.).tobytes())
        self.assertIs(self.ctx.textures[0], self.r.white)
        fake.t["ao"].use.assert_called_once_with(0)

    def test_shadow_and_cut_reuse_respects_visibility_pose_and_model(self):
        r, m = self.r, self.m
        m.world_bounds = Mock(wraps=m.world_bounds)
        with patch.object(r, "_runs", wraps=r._runs) as runs:
            self.frame()
            self.assertEqual(sum(call.args[1] == "shadow" for call in runs.call_args_list), 1)
        depth = r.vaos["shadow_depth"]
        self.assertEqual([draw[0] for draw in depth.draws], [fbo for _, fbo in r.shadow_maps])
        self.assertFalse(r.vaos["shadow"].draws)
        self.cam.yaw += .1
        self.frame()
        self.assertEqual(len(depth.draws), 6)
        self.assertEqual(m.world_bounds.call_count, 1)
        self.fs.visible[1] = False
        self.frame()
        self.assertEqual(m.world_bounds.call_count, 2)
        self.assertEqual(depth.draws[-1][2], 3)
        self.fs.clip_on = (True, False, False)
        self.s.ao = True
        t = self.frame()
        self.assertEqual(len(r.vaos["shadow"].draws), 3)
        self.assertIs(r.fsq[r.p_capmix_pre].draws[-1][0], t["fbo_pre_ao"])
        self.assertIs(r.vaos["cap"].draws[-1][0], t["fbo_cap"])
        box = r._cap_boxes[1]
        self.s.ao = False
        self.cam.pitch += .1
        self.frame()
        self.assertIs(r.fsq[r.p_capmix_pre].draws[-1][0], t["fbo_pre"])
        self.assertIs(r._cap_boxes[1], box)
        m.item_offsets = np.zeros((2, 3))
        m.item_offsets[0, 0] = .1
        self.frame()
        self.assertIsNot(r._cap_boxes[1], box)
        self.assertEqual(m.world_bounds.call_count, 3)
        np.testing.assert_array_equal(r._cap_boxes[1], m._box(m.parts[0]))
        m.item_offsets[0, 0] += .1
        self.frame()
        self.assertEqual(m.world_bounds.call_count, 4)
        np.testing.assert_array_equal(r._cap_boxes[1], m._box(m.parts[0]))
        r.set_model(_model(compact=True))
        self.assertEqual(r._cap_boxes, {})
        self.assertIsNone(r._shadow_fit)
        self.fs.clip_on = (False,) * 3
        self.frame()
        self.assertTrue(r._compact_vertices)
        self.assertEqual(len(r.vaos["shadow_depth"].draws), 3)
        self.assertIs(r.geom["shadow_depth"], r.p_shadow_depth)
        self.assertEqual(r.p_shadow_depth.options["fragment_shader"], shaders.SHADOW_DEPTH_FS)


if __name__ == "__main__":
    unittest.main()
