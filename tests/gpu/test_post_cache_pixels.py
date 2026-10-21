"""GPU verification of post-cache eviction; run only under the coordinator's GPU slot."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


class PostCachePixels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from app.gpu.device import GpuUnavailable, get_gpu
        except ImportError as exc:
            raise unittest.SkipTest(str(exc))
        try:
            cls.gpu = get_gpu()
        except GpuUnavailable as exc:
            raise unittest.SkipTest(str(exc))

    def test_evicted_uniforms_survive_until_submission(self):
        """All draws are encoded before submit, including more distinct groups/views than either cache holds."""
        from app.gpu import post as P
        dev = self.gpu.device
        cached, fresh = P.PostPasses(dev), P.PostPasses(dev)
        self.addCleanup(cached.forget)
        self.addCleanup(fresh.forget)
        encoder = dev.create_command_encoder()
        pairs = []
        for i in range(max(P.VIEW_KEEP, P.GROUP_KEEP) + 8):
            a, b = (P.make_texture(dev, 4, 4, "rgba16float") for _ in range(2))
            self.addCleanup(a.destroy)
            self.addCleanup(b.destroy)
            bottom = (i / 128, 0.1, 0.3)
            top = (0.2, 0.4, i / 256)
            cached.run_backdrop(a, bottom, top, encoder)
            fresh._drop_kept()  # same shaders and descriptors, with no inter-draw cache reuse
            fresh.run_backdrop(b, bottom, top, encoder)
            pairs.append((a, b))
        self.assertEqual(len(cached._groups), P.GROUP_KEEP)
        self.assertEqual(len(cached._views), P.VIEW_KEEP)
        dev.queue.submit([encoder.finish()])
        first = None
        for i, (a, b) in enumerate(pairs):
            got = P.read_texture(dev, a, np.float16, 4).view(np.uint16)
            expected = P.read_texture(dev, b, np.float16, 4).view(np.uint16)
            self.assertTrue(np.array_equal(got, expected), f"draw {i}: cached/fresh bits differ")
            if first is None:
                first = got.copy()
        self.assertFalse(np.array_equal(first, got), "different uniform bytes must affect the pixels")

    def test_reused_depth_view_observes_each_new_texture_upload(self):
        from app.gpu import post as P
        dev = self.gpu.device
        post = P.PostPasses(dev, far_mips=True)
        self.addCleanup(post.forget)
        w, h = 32, 16
        nd = P.make_texture(dev, w, h, "rgba32float")
        self.addCleanup(nd.destroy)
        rng = np.random.default_rng(71)
        initial_view = None
        for _ in range(3):
            data = rng.random((h, w, 4), dtype=np.float32)
            dev.queue.write_texture({"texture": nd}, data,
                                    {"bytes_per_row": w * 16, "rows_per_image": h}, (w, h, 1))
            depth = post.pack_depth(nd)
            view = post._tview(depth, base_mip_level=0, mip_level_count=1)
            if initial_view is None:
                initial_view = view
            self.assertIs(view, initial_view)
            got = P.read_texture(dev, depth, np.float32, 1)[..., 0]
            self.assertTrue(np.array_equal(got.view(np.uint32), data[..., 3].view(np.uint32)))


if __name__ == "__main__":
    unittest.main()
