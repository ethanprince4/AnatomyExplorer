"""Which renderer draws the atlas view (app/viewport.atlas_backend, app/gpu/atlas_viewport.try_create)."""
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app.viewport import atlas_backend


class AtlasBackendChoice(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        for key in ("ANATOMY_ATLAS_RENDERER", "ANATOMY_RENDERER"):
            os.environ.pop(key, None)

    def test_auto_unless_the_atlas_renderer_is_named(self):
        # The model viewer's fast renderer settings do not move the atlas.
        self.assertEqual(atlas_backend({}), "auto")
        self.assertEqual(atlas_backend({"fast_renderer": False, "renderer_backend": "opengl"}), "auto")
        os.environ["ANATOMY_RENDERER"] = "opengl"
        self.assertEqual(atlas_backend({}), "auto")
        self.assertEqual(atlas_backend({"atlas_renderer": "OpenGL"}), "opengl")
        os.environ["ANATOMY_ATLAS_RENDERER"] = "WGPU"
        self.assertEqual(atlas_backend({"atlas_renderer": "opengl"}), "wgpu")

    def test_auto_on_discrete_graphics_depends_on_direct_presentation_outside_macos(self):
        from app.gpu import atlas_viewport

        def start(kind, platform, auto, cache, hint=None, surface=False):
            gpu = SimpleNamespace(adapter_type=kind)
            facts = None if hint is None else {"adapter": {"adapter_type": hint}}
            with patch("app.gpu.device.get_gpu", return_value=gpu) as get_gpu, \
                    patch("app.gpu.gpu_facts.read", return_value=facts), \
                    patch("app.gpu.atlas_viewport.sys.platform", platform), \
                    patch("app.gpu.atlas_viewport.swapchain_wanted", return_value=surface), \
                    patch("app.gpu.atlas_lod.cache_available", return_value=cache):
                return atlas_viewport.try_create(None, None, {}, auto=auto), get_gpu.called

        self.assertEqual(start("DiscreteGPU", "win32", True, True), ((None, "", False), True))
        self.assertEqual(start("DiscreteGPU", "linux", True, False), ((None, "", False), True))  # no cache build
        # The adapter of the last device made on this machine settles it without starting wgpu.
        self.assertEqual(start("DiscreteGPU", "win32", True, True, hint="DiscreteGPU"), ((None, "", False), False))
        # With direct presentation enabled, even a cached discrete hint must allow first-run cache creation.
        (_, note, cold), _ = start("DiscreteGPU", "win32", True, False, hint="DiscreteGPU", surface=True)
        self.assertTrue(cold)
        self.assertIn("cache", note)
        # Anywhere the fast renderer is wanted, a missing cluster cache is reported as cold (built in the background).
        for kind, platform, auto, hint in (("IntegratedGPU", "win32", True, None),
                                           ("IntegratedGPU", "win32", True, "IntegratedGPU"),
                                           ("DiscreteGPU", "darwin", True, "DiscreteGPU"),
                                           ("DiscreteGPU", "win32", False, "DiscreteGPU")):
            (view, note, cold), _ = start(kind, platform, auto, False, hint)
            self.assertIsNone(view)
            self.assertTrue(cold)
            self.assertIn("cache", note)


if __name__ == "__main__":
    unittest.main()
