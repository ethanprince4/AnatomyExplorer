"""Tiny real-GL atlas fixtures. Set ATLAS_BASE_ROOT to include a second source checkout."""
import os
import struct
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import moderngl
import numpy as np

from app.camera import OrbitCamera
from app.draw_ranges import Chunks
from app.renderer import Renderer
from app.state import F_GHOST, F_OVERRIDE, F_SELECTED, F_VISIBLE
from tests.atlas_static_transparent_parity import release_app
from tests.test_draw_ranges import MATERIALS, quad


def layered_scene():
    # Each part has a front and a reversed back wall. The large one contains
    # a smaller part. Adjacent vertices use different colors and material alphas.
    vertices, indices, structures, bounds = [], [], [], []
    materials = MATERIALS + [dict(MATERIALS[2], alpha=.72)]
    for sid, (x, z, half, mats) in enumerate(((0., .12, .43, (0, 2)), (.27, .23, .22, (1, 3)),
                                              (-.24, .18, .14, (2, 0)))):
        structures.append(dict(id=sid, i_start=len(indices), i_count=12, material=mats[0]))
        bounds.append(((x-half, -half, -z), (x+half, half, z)))
        for side in (1, -1):
            start = len(vertices)
            face = quad((x, 0., side*z), half, sid, mats)
            face[1] = face[1][:-2] + struct.pack("<H", mats[1])
            vertices.extend(face)
            indices.extend(start+i for i in (range(6) if side == 1 else reversed(range(6))))
    ds = SimpleNamespace(n=len(structures), structures=structures, materials=materials,
                         bbox_min=np.array(bounds)[:, 0], bbox_max=np.array(bounds)[:, 1])
    return ds, b"".join(vertices), np.array(indices, dtype="<u4").tobytes()


class AtlasPassParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.ctx = moderngl.create_standalone_context(require=410)
        except Exception as error:
            raise unittest.SkipTest(f"OpenGL 4.1 context unavailable: {error}")
        cls.addClassCleanup(cls.ctx.release)
        # Keep a live binding between captures. ModernGL remembers ctx.fbo even
        # after release, and both resize and depth readback restore that binding.
        cls.idle_target = cls.ctx.simple_framebuffer((1, 1))
        cls.addClassCleanup(cls.idle_target.release)
        cls.idle_target.use()

    def setUp(self):
        self.scene = layered_scene()
        self.camera = OrbitCamera()
        self.camera.target[:] = 0
        self.size = (143, 111)
        self.clip = ([(1., 0., 0., 0.), (0., 0., 1., 0.), (0., 1., 0., .08)], [0, 0, 0], 0)
        self.state = np.zeros((2, 3, 4), np.float32)
        self.state[0, :, 3] = F_VISIBLE
        self.state[1, :, 0] = 1.

    def make(self, cls=Renderer, *, generic=False):
        with patch.dict(os.environ, ANATOMY_STATIC_TRANSPARENT="0" if generic else "1"):
            r = cls(self.ctx, *self.scene)
        self.addCleanup(r.release)
        self.assertTrue(r.wait_ranges(5))
        r._indirect = r.use_occlusion = False
        r.use_ranges = not generic
        r.chunks = Chunks.build(r.ranges, *self.scene[1:], size=1)
        r.update_state(self.state)
        return r

    def capture(self, r, *, settings=None, hover=-1, selected=False, section=False):
        r.resize(*self.size)
        # A newly allocated, scissored Qt-like target on every frame, including repeats.
        target = self.ctx.simple_framebuffer(r.screen_size or self.size, components=4)
        try:
            target.use()
            target.clear(1., 0., 1., 1.)
            target.scissor = (0, 0, 2, 2)
            r.render(target, self.camera, settings or {}, self.clip, hover, selected, section)
            self.assertTrue(r.frame_ok)
            names = ["color_tex", "normal_tex", "id_tex", "depth_tex", "hdr_tex", "ldr_tex"]
            if (settings or {}).get("ssao", True):
                names += ["ao_tex", "blur_tex"]
            if selected and not section:
                names += ["mask_tex", "mask_depth"]
            snapshot = {name: getattr(r, name).read() for name in names}
            snapshot["window"] = target.read(components=4)
            points = [(0, 0), (self.size[0]//2, self.size[1]//2), (-1, 4), (52, 56)]
            snapshot["picks"] = r.pick_many(points)
            self.assertEqual(snapshot["picks"], [r.pick(*p) for p in points])
            self.assertEqual(self.ctx.error, "GL_NO_ERROR")
            return snapshot
        finally:
            self.idle_target.use()
            target.release()

    def compare(self, reference, actual, **kwargs):
        expected = self.capture(reference, **kwargs)
        observed = self.capture(actual, **kwargs)
        for name, value in expected.items():
            self.assertTrue(value == observed[name], f"{name} differs")
        return observed

    def test_smooth_materials_transparency_selection_and_clipping(self):
        generic, r = self.make(generic=True), self.make()
        self.assertIsNotNone(r.p_opaque_static)
        self.assertIsNotNone(r.p_transparent_static)
        first = self.compare(generic, r)
        self.assertEqual(first["picks"][1], 0)
        self.assertIsNotNone(r._ao_region)
        self.assertIn("transparent", r._lists["uniform_state"])
        self.state[0, 1, 3] = F_VISIBLE | F_OVERRIDE | F_SELECTED
        self.state[0, 1, :3] = (.18, .56, .4)
        self.state[0, 2, 3] = F_VISIBLE | F_GHOST
        for renderer in (generic, r):
            renderer.update_state(self.state)
        self.clip[1][:] = [1, 0, 1]
        for mode in (0, 1):
            self.clip = (*self.clip[:2], mode)
            self.compare(generic, r, selected=True, hover=2)
        self.assertNotIn("transparent", r._lists["uniform_state"])
        self.clip[1][:] = [0, 0, 0]
        self.state[1, :, 0] = .55
        for renderer in (generic, r):
            renderer.update_state(self.state)
        clear = self.compare(generic, r, selected=True)
        self.assertEqual(set(clear["ao_tex"]), {255})
        self.assertEqual(set(clear["picks"]), {-1})
        self.assertNotEqual(first["window"], clear["window"])

    def test_repeat_resolves_fresh_window_and_recovers_after_failed_present(self):
        r = self.make()
        original = self.capture(r)
        self.assertEqual(original, self.capture(r))
        self.assertEqual(r.last_stats["opaque"], (0, 0))
        with patch.object(r, "_present", side_effect=RuntimeError("lost target")):
            with self.assertRaisesRegex(RuntimeError, "lost target"):
                self.capture(r)
        self.assertFalse(r.frame_ok)
        self.assertEqual(r.pick(71, 55), -1)
        self.assertEqual(original, self.capture(r))
        self.assertGreater(r.last_stats["opaque"][0], 0)
        r.screen_size = (214, 166)
        resized = self.capture(r, settings={"fxaa": False})
        self.assertEqual(r.last_stats["opaque"], (0, 0))
        self.assertEqual(len(resized["window"]), 214*166*4)
        self.assertEqual(resized["depth_tex"], original["depth_tex"])
        r.resize(1, 1)
        self.assertFalse(r.frame_ok)
        self.assertEqual(r.pick(0, 0), -1)
        self.assertEqual(resized, self.capture(r, settings={"fxaa": False}))
        self.assertGreater(r.last_stats["opaque"][0], 0)

    def test_release_or_whole_buffer_after_input_changes(self):
        reference = self.make(release_app().renderer.Renderer) if os.environ.get("ATLAS_BASE_ROOT") else self.make(generic=True)
        r = self.make()
        options = {"settings": {"ssao": True}}
        self.compare(reference, r, **options)
        self.compare(reference, r, **options)
        self.assertEqual(r.last_stats["opaque"], (0, 0))
        for step in ("hover", "background", "pose", "clip", "translate", "state", "resize", "section"):
            with self.subTest(step=step):
                if step == "hover":
                    options["hover"] = 0
                elif step == "background":
                    options["settings"].update(custom_background=True, bg_top="#2d6677")
                elif step == "pose":
                    self.camera.target[0] = .05
                elif step == "clip":
                    self.clip[1][1] = 1
                elif step == "translate":
                    self.clip[0][1] = (0., 0., 1., .02)
                elif step == "state":
                    self.state[0, 2, 3] = 0
                    for renderer in (reference, r):
                        renderer.update_state(self.state)
                elif step == "resize":
                    self.size = (159, 125)
                elif step == "section":
                    options["section"] = True
                frame = self.compare(reference, r, **options)
                if step == "section":
                    self.assertEqual(frame["picks"][1], 0)
                    self.assertAlmostEqual(r.world_at(79, 62)[2], -.02)
                else:
                    self.assertGreater(r.last_stats["opaque"][0], 0)
