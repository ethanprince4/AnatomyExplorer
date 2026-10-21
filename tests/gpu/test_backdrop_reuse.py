"""An owned backdrop remains pixel-identical when its redundant pass is omitted."""
from dataclasses import replace
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


class BackdropReuseTests(unittest.TestCase):
    def test_live_settings_resize_and_profile_match_redrawing(self):
        import wgpu
        from app.gpu.device import get_gpu, GpuUnavailable
        from app.gpu.renderer import WgpuRenderer
        from app.viewer.renderer import Settings, FrameState
        from tools.perf.gpu.pure_optimizations import camera_for, target_for
        from tests.gpu.test_visibility_bundles import many_part_model
        try:
            gpu = get_gpu()
        except GpuUnavailable as exc:
            self.skipTest(str(exc))
        model = many_part_model(20)
        rs = [WgpuRenderer(gpu, cull="off", profile=True) for _ in range(2)]
        for r in rs:
            r.set_model(model)
            self.addCleanup(r.release)
        size = (128, 96)
        target = target_for(gpu, size)
        self.addCleanup(target.destroy)
        cam = camera_for(model, size)
        base = Settings(msaa=4)
        settings = [base, base, replace(base, exposure=0.7), replace(base, tonemap=False),
                    replace(base, background=((0.1, 0.2, 0.4), (0.4, 0.1, 0.2))),
                    replace(base, background_spot=(0.3, 0.2, 0.1), background_spot_strength=0.5), base]
        with patch.object(rs[1].post, "run_backdrop", wraps=rs[1].post.run_backdrop) as draws:
            for index, s in enumerate(settings):
                for frame in range(2):
                    pictures = []
                    cam.yaw += 0.02
                    cam.snap()
                    for i, r in enumerate(rs):
                        if i == 0:
                            r._backdrop_cache = None
                        r.render(target, size, cam, s, FrameState())
                        pictures.append(r.read_final(target, size))
                    np.testing.assert_array_equal(*pictures, err_msg=f"settings {index}, frame {frame}")
            self.assertEqual(draws.call_count, 6)
            size = (150, 104)
            resized = target_for(gpu, size)
            self.addCleanup(resized.destroy)
            pictures = []
            for i, r in enumerate(rs):
                if i == 0:
                    r._backdrop_cache = None
                r.render(resized, size, cam, base, FrameState())
                pictures.append(r.read_final(resized, size))
            np.testing.assert_array_equal(*pictures)
            self.assertEqual(draws.call_count, 7)

    def test_failed_submission_does_not_validate_unwritten_background(self):
        from types import SimpleNamespace
        from app.gpu.device import get_gpu, GpuUnavailable
        from app.gpu.renderer import WgpuRenderer
        from app.viewer.camera import OrbitCamera
        from app.viewer.renderer import Settings
        from tools.perf.gpu.pure_optimizations import target_for
        try:
            gpu = get_gpu()
        except GpuUnavailable as exc:
            self.skipTest(str(exc))
        r = WgpuRenderer(gpu)
        from tests.gpu.test_visibility_bundles import many_part_model
        r.set_model(many_part_model(1))
        self.addCleanup(r.release)
        size = (64, 48)
        target = target_for(gpu, size)
        self.addCleanup(target.destroy)
        real = r.queue
        r.queue = SimpleNamespace(write_buffer=real.write_buffer, write_texture=real.write_texture,
                                 submit=lambda _: (_ for _ in ()).throw(RuntimeError("submit failed")))
        with self.assertRaisesRegex(RuntimeError, "submit failed"):
            r.render(target, size, OrbitCamera(), Settings())
        self.assertIsNone(r._backdrop_cache)
        r.queue = real
        with patch.object(r.post, "run_backdrop", wraps=r.post.run_backdrop) as draw:
            r.render(target, size, OrbitCamera(), Settings())
            draw.assert_called_once()


if __name__ == "__main__":
    unittest.main()
