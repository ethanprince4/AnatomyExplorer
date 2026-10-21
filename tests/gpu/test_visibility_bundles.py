"""Visibility bundles preserve draw order, live buffer state, pixels and picking IDs."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from app.gpu.renderer import WgpuRenderer


class Commands:
    def __init__(self):
        self.commands = []

    def __getattr__(self, name):
        return lambda *args: self.commands.append((name, args))

    def finish(self, **kwargs):
        return tuple(self.commands)


class BundleCacheTests(unittest.TestCase):
    def setUp(self):
        self.recorded = []
        self.pipes = {}

        def encoder(**kwargs):
            enc = Commands()
            self.recorded.append((kwargs, enc))
            return enc

        r = self.r = SimpleNamespace(
            render_bundles=True, _vis_bundle=None, id_format="r32uint", _cmp=0,
            _bg0_vis=object(), _vis_page_bg=[object(), object()],
            geom=SimpleNamespace(page_of=[0, 1], pages=[
                SimpleNamespace(buffer=object(), index_byte_offset=256, index_bytes=1024),
                SimpleNamespace(buffer=object(), index_byte_offset=512, index_bytes=1024)]),
            device=SimpleNamespace(create_render_bundle_encoder=encoder))
        r._vis_pipe = lambda samples, clip: self.pipes.setdefault((samples, clip), object())
        r._draw_slots = lambda rp, entries: WgpuRenderer._draw_slots(r, rp, entries)
        self.entries = [(i + 1, i % 2, 0, i * 3, 3) for i in range(24)]

    def draw(self, entries=None, samples=4, clip=False):
        rp = Commands()
        WgpuRenderer._draw_plain_visibility(self.r, rp, self.entries if entries is None else entries, samples, clip)
        return rp.commands

    def test_recorded_commands_match_plain_order_and_reuse(self):
        direct = self.draw()
        replay = self.draw()
        self.assertEqual(self.recorded[0][1].commands, direct)
        self.assertEqual(replay[0][0], "execute_bundles")
        self.assertEqual(self.draw(), replay)
        self.assertEqual(len(self.recorded), 1)

    def test_changes_in_draws_bindings_and_pipeline_invalidate(self):
        self.draw()
        self.draw()
        changes = [lambda: setattr(self, "entries", self.entries[:-1]),
                   lambda: setattr(self.r, "_bg0_vis", object()),
                   lambda: setattr(self.r, "_vis_page_bg", [object(), object()]),
                   lambda: setattr(self.r, "geom", SimpleNamespace(**vars(self.r.geom)))]
        for change in changes:
            change()
            self.assertNotEqual(self.draw()[0][0], "execute_bundles")
            self.assertEqual(self.draw()[0][0], "execute_bundles")
        self.assertNotEqual(self.draw(samples=1)[0][0], "execute_bundles")
        self.assertNotEqual(self.draw(samples=1, clip=True)[0][0], "execute_bundles")

    def test_short_changing_and_disabled_lists_do_not_record(self):
        for _ in range(3):
            self.draw(list(self.entries))
            self.draw(self.entries[:2])
        self.r.render_bundles = False
        self.draw()
        self.draw()
        self.assertEqual(self.recorded, [])

    def test_compressed_draws_keep_first_vertex_and_instance(self):
        self.r._cmp = 2
        direct = self.draw()
        self.draw()
        self.assertEqual(self.recorded[0][1].commands, direct)
        draws = [args for name, args in direct if name == "draw"]
        self.assertEqual(draws, [(3, 1, i * 3, i + 1) for i in range(24)])


def many_part_model(n=48):
    from tools.perf.gpu.caps_parity import SynthModel, box_mesh, translate
    from app.viewer.model import Look
    mesh = box_mesh(0.35, 0.35, 0.35, np.random.default_rng(12))
    side = int(np.ceil(np.sqrt(n)))
    specs = [dict(mesh=mesh, matrix=translate(i % side, i // side, (i % 3) * 0.08),
                  look=Look(base=(0.6 + (i % 3) * 0.1, 0.25, 0.3), rough=0.6), item=i) for i in range(n)]
    return SynthModel(specs, [dict(name=f"part {i}") for i in range(n)])


class BundlePictureTests(unittest.TestCase):
    def assert_frames_match(self, renderers, target, size, cam, settings, fs, label,
                            require_bundle=True, replay_first=False):
        """Read the transition itself, then its first replay; never hide either behind warm-up."""
        bundled = renderers[1]
        draw = bundled._draw_plain_visibility
        executions = []

        class PassProbe:
            def __init__(self, rp):
                self.rp = rp

            def __getattr__(self, name):
                return getattr(self.rp, name)

            def execute_bundles(self, bundles):
                executions.extend(bundles)
                return self.rp.execute_bundles(bundles)

        def probe(rp, *args, **kwargs):
            return draw(PassProbe(rp), *args, **kwargs)

        frames = []
        with patch.object(bundled, "_draw_plain_visibility", side_effect=probe):
            for frame in range(2):
                executions.clear()
                pictures = []
                for r in renderers:
                    r.render(target, size, cam, settings, fs)
                    self.assertTrue(r.frame_ok, f"{label}, frame {frame}")
                    pictures.append((r.read_final(target, size), *r.read_ids(),
                                     r.read_depth(), r.read_triangles()))
                for name, a, b in zip(("colour", "item IDs", "flags", "depth", "packed triangles"),
                                      *pictures):
                    self.assertIsNotNone(a, f"{label}: {name}")
                    self.assertIsNotNone(b, f"{label}: {name}")
                    np.testing.assert_array_equal(a, b, err_msg=f"{label}, frame {frame}: {name}")
                self.assertTrue(np.any(pictures[1][1] >= 0), f"{label}: visible geometry")
                self.assertTrue(np.any(pictures[1][-1] != 0), f"{label}: packed geometry")
                if require_bundle and (frame == 1 or replay_first):
                    self.assertTrue(executions, f"{label}, frame {frame}: actual bundle execution")
                frames.append(pictures[1])
        return frames

    def test_state_transitions_match_unbundled_pixels_and_ids(self):
        import wgpu
        from app.gpu.device import get_gpu, GpuUnavailable
        from app.viewer.camera import OrbitCamera
        from app.viewer.renderer import FrameState, Settings
        try:
            gpu = get_gpu()
        except GpuUnavailable as exc:
            self.skipTest(str(exc))
        model = many_part_model()
        cam = OrbitCamera()
        size = (256, 192)
        cam.frame_bounds(model.bounds_min, model.bounds_max, size[0] / size[1], yaw=0.3, pitch=0.2, duration=0)
        cam.snap()
        settings = Settings()
        renderers = [WgpuRenderer(gpu, cull="off") for _ in range(2)]
        for r in renderers:
            r.set_model(model)
            self.addCleanup(r.release)
        renderers[0].render_bundles = False
        target = gpu.device.create_texture(size=(*size, 1), format="rgba8unorm",
            usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC)
        self.addCleanup(target.destroy)
        visible = np.ones(len(model.items), bool)
        visible[2] = False
        ghost = np.zeros(len(model.items), bool)
        ghost[4] = True
        states = [FrameState(), FrameState(selected=frozenset({1})), FrameState(hovered=3),
                  FrameState(visible=visible), FrameState(ghost=ghost),
                  FrameState(clip_on=(True, False, False), clip_planes=((1, 0, 0, -2.1), (0, 1, 0, 0), (0, 0, 1, 0))),
                  FrameState()]
        for idx, fs in enumerate(states):
            cam.yaw += 0.025
            cam.snap()
            self.assert_frames_match(renderers, target, size, cam, settings, fs,
                                     f"state {idx}", require_bundle=not any(fs.clip_on))
        self.assertIsNotNone(renderers[1]._vis_bundle[1], "the test actually replays a recorded bundle")
        # A bundle records resources, not their data. Moving a part, changing sample count and replacing the
        # output attachment must preserve live uploads and recreate commands when their compatibility changes.
        model.item_offsets = np.zeros((len(model.items), 3), np.float64)
        model.item_offsets[0] = (0.0, 0.4, 0.3)
        settings.msaa = 1
        size = (288, 176)
        resized = gpu.device.create_texture(size=(*size, 1), format="rgba8unorm",
            usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC)
        self.addCleanup(resized.destroy)
        for ortho in (True, False):
            cam.ortho = ortho
            cam.ortho_width = 12.0
            before_replacement = self.assert_frames_match(
                renderers, resized, size, cam, settings, FrameState(), f"resize/move ortho={ortho}")
        replacement = many_part_model(32)
        for r in renderers:
            r.set_model(replacement)
            self.assertIsNone(r._vis_bundle, "model replacement drops recorded resource references")
        after_replacement = self.assert_frames_match(
            renderers, resized, size, cam, settings, FrameState(), "model replacement")
        self.assertFalse(np.array_equal(before_replacement[0][1], after_replacement[0][1]),
                         "replacement must change visible item IDs")
        renderers[1].release_model()
        self.assertIsNone(renderers[1]._vis_bundle)

    def test_animated_morph_buffers_remain_live_during_bundle_replay(self):
        import wgpu
        from app.gpu.device import get_gpu, GpuUnavailable
        from app.viewer.camera import OrbitCamera
        from app.viewer.renderer import FrameState, Settings
        from tests.gpu.b2_scene import attach_animation, anim_frame
        try:
            gpu = get_gpu()
        except GpuUnavailable as exc:
            self.skipTest(str(exc))
        model = many_part_model(24)
        attach_animation(model)
        size = (256, 192)
        cam = OrbitCamera()
        cam.frame_bounds(model.bounds_min, model.bounds_max, size[0] / size[1],
                         yaw=0.3, pitch=0.2, duration=0)
        cam.snap()
        settings = Settings()
        settings.msaa = 1
        renderers = [WgpuRenderer(gpu, cull="off") for _ in range(2)]
        for r in renderers:
            self.addCleanup(r.release)
            r.set_model(model)
        renderers[0].render_bundles = False
        target = gpu.device.create_texture(size=(*size, 1), format="rgba8unorm",
            usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC)
        self.addCleanup(target.destroy)
        baseline = self.assert_frames_match(
            renderers, target, size, cam, settings,
            FrameState(anim_t=0.0, anim_frame=anim_frame(model, 0.0)), "animation initial")
        bundle = renderers[1]._vis_bundle[1]
        changed = self.assert_frames_match(
            renderers, target, size, cam, settings,
            FrameState(anim_t=0.5, anim_frame=anim_frame(model, 0.5)), "animation changed",
            replay_first=True)
        self.assertIs(renderers[1]._vis_bundle[1], bundle, "animation reuses the recorded bundle")
        for index, name in ((0, "colour"), (3, "depth")):
            self.assertFalse(np.array_equal(baseline[-1][index], changed[0][index]),
                             f"animation must change {name} on the first replay frame")


if __name__ == "__main__":
    unittest.main()
