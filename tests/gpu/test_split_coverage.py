"""Single-pass MSAA coverage policy, fallback and pixel parity on moving frames."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from app.gpu import split_coverage as coverage
from app.gpu.renderer import WgpuRenderer
from app.gpu.shade_split import ShadeSplit


class SplitCoverage(unittest.TestCase):
    def test_policy(self):
        self.assertFalse(coverage.supported(SimpleNamespace()))
        info = dict(vendor_id=0x8086, device_id=0xA780)
        gpu = SimpleNamespace(adapter=SimpleNamespace(info=info), backend="Vulkan", emulated="")
        self.assertTrue(coverage.supported(gpu))
        gpu.emulated = "apple7"
        self.assertFalse(coverage.supported(gpu))
        gpu.emulated = ""
        info.update(device_id=0x2216, vendor_id=0x10DE)
        for backend in ("Vulkan", "D3D12", "Metal"):
            gpu.backend = backend
            self.assertTrue(coverage.supported(gpu))
        gpu.backend = "OpenGL"
        self.assertFalse(coverage.supported(gpu))
        gpu.backend = "Vulkan"
        with patch.dict("os.environ", {"ANATOMY_COVERAGE_SPLIT": "0"}):
            self.assertFalse(coverage.supported(gpu))

        args = [4, 0, 1, 1, [0], False, (1920, 1080)]
        self.assertTrue(coverage.eligible(*args))
        for index, value in ((0, 1), (0, 2), (0, 8), (1, 1), (2, 0), (3, 2), (4, [0, 1]), (4, []),
                             (5, True), (6, (16385, 2))):
            changed = list(args)
            changed[index] = value
            self.assertFalse(coverage.eligible(*changed))
        with patch.object(coverage, "CAP_MAX_ROWS", 1 << 19):
            self.assertFalse(coverage.eligible(*args))

    def test_preflight_failure_uses_general_split_and_stays_disabled(self):
        r = SimpleNamespace(gpu=SimpleNamespace(), _warn_once=Mock())
        split = coverage.CoverageSplit(r)
        split.available = split.single = True
        key = (4, 1, 0, 0)
        with patch.object(split, "_coverage_pipes", side_effect=OSError("missing WGSL")) as fast, \
                patch.object(ShadeSplit, "_pipes", return_value="fallback") as general:
            split.skip.add("cls")
            self.assertEqual(split._pipes(*key), "fallback")
            fast.assert_not_called()
            split.skip.clear()
            self.assertEqual(split._pipes(*key), "fallback")
            self.assertFalse(split.available)
            self.assertEqual(split._pipes(*key), "fallback")
            fast.assert_called_once()
            r._warn_once.assert_called_once()
            self.assertEqual(general.call_count, 3)

    def test_separate_modules(self):
        r = SimpleNamespace(id_format="r32uint", _cmp=0, _modules={},
                            device=SimpleNamespace(create_shader_module=lambda code, label: code))
        plain = WgpuRenderer._resolve_module(r, 4, 1, 0)
        fast = WgpuRenderer._resolve_module(r, 4, 1, 0, coverage=True)
        self.assertNotIn("fn cs_cover4", plain)
        self.assertTrue(fast.startswith(plain))
        self.assertEqual(len(r._modules), 2)
        for entry in ("cs_cover4", "fs_cover4", "cs_x_args", "cs_x_shade"):
            self.assertEqual(fast.count("fn " + entry + "("), 1)


class SplitCoveragePixels(unittest.TestCase):
    def test_motion_history_and_fallback(self):
        import numpy as np
        from app.gpu.device import GpuUnavailable, get_gpu
        from app.viewer.renderer import FrameState, Settings
        from tests.gpu.test_visibility_bundles import many_part_model
        from tools.perf.gpu.pure_optimizations import camera_for, target_for

        try:
            gpu = get_gpu()
        except GpuUnavailable as exc:
            self.skipTest(str(exc))
        model = many_part_model(25)
        size = (193, 127)
        target = target_for(gpu, size)
        self.addCleanup(target.destroy)
        camera = camera_for(model, size)
        renderers = [WgpuRenderer(gpu, cull="off") for _ in range(2)]
        for i, renderer in enumerate(renderers):
            self.addCleanup(renderer.release)
            renderer.set_model(model)
            renderer.split.available = bool(i)   # exercise the specialization on the test GPU
            renderer.split.mode = "on"
        if renderers[0].max_samples < 4:
            self.skipTest("needs 4x MSAA")
        trial = renderers[1].split
        with patch.object(trial, "_coverage_pipes", wraps=trial._coverage_pipes) as fast:
            for frame in range(8):
                camera.orbit(4.0, .5)
                settings = Settings(msaa=1 if frame == 4 else 4)
                if frame >= 1:
                    settings.background = ((.15, .45, .7), (.2, .1, .3))
                state = FrameState(selected=frozenset([frame]), hovered=24)
                if frame == 2:
                    state.visible = np.zeros(25, bool)
                if frame == 5:
                    state.clip_on = (True, False, False)
                before = fast.call_count
                frames = []
                for renderer in renderers:
                    renderer.render(target, size, camera, settings, state)
                    frames.append((renderer.read_final(target, size), renderer.read_triangles(),
                                   renderer._read_texture(renderer.t["opaque"], 8, np.float16, 4),
                                   *renderer.read_label_samples(9)))
                self.assertEqual(fast.call_count - before, int(frame not in (2, 4, 5)))
                self.assertTrue(trial.available)
                (final, _, opaque, *_), (final_split, _, opaque_split, *_) = frames
                # The coverage resolve shades merged same-surface samples once, so only a few multi-surface edge
                # pixels may move; everything else, and the triangles and label samples, stays exact.
                d = np.abs(final_split.astype(int) - final.astype(int)).max(-1)
                self.assertLess(float((d > 2).mean()), 0.02, f"frame {frame}")
                self.assertLess(float(d.mean()), 0.5, f"frame {frame}")
                o = np.abs(opaque_split.astype(np.float32) - opaque.astype(np.float32)).max(-1)
                self.assertLess(float((o > 0.01).mean()), 0.03, f"frame {frame}")
                for k, (expected, actual) in enumerate(zip(*frames)):
                    if k not in (0, 2):
                        np.testing.assert_array_equal(actual, expected, err_msg=f"frame {frame}")


if __name__ == "__main__":
    unittest.main()
