"""Reading the culling governor's counters back must not change what a frame submits. wgpu-py 0.32's plain map_async("READ")
first submits an empty command buffer; that one extra submission after a counter frame made the next frame's
wgpuCommandEncoderFinish stall for 3-15 ms on an Intel iGPU. The counters must still arrive, with the frame's values.

    python -m pytest tests/gpu/test_cull_hitch.py -q -p no:cacheprovider
"""
import sys
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "tests", ROOT / "tests" / "gpu"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from test_frame_cull import GPU, H, W, camera_for, make_model, needs_gpu, target   # noqa: E402


@needs_gpu
class CounterReadback(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from app.gpu.renderer import WgpuRenderer
        from app.viewer.renderer import Settings
        cls.model = make_model()
        cls.s = Settings()
        cls.s.msaa = 4
        cls.tgt = target()
        cls.r = WgpuRenderer(GPU, cull="auto", cull_min_tris=100)       # the small test scene is ordered and has a governor
        cls.r.set_model(cls.model)

    @classmethod
    def tearDownClass(cls):
        cls.r.release()

    def test_counter_frames_submit_nothing_extra_and_read_back_the_frame(self):
        r, gov = self.r, self.r.gov
        self.assertIsNotNone(gov)
        culler, queue = r.culler, GPU.device.queue
        gov.save_tris = 1.0                                     # the scene saves more than that: probe, then stay culled
        gov._to("probe")
        gov.probe_frames = 0
        cam = camera_for(self.model)
        submits, extra, got = [], [], []
        arm, poll = culler.stats_arm, culler.stats_poll

        def submit(buffers):
            submits.append(len(buffers))
            return type(queue).submit(queue, buffers)

        def counted_arm(tag):
            n = len(submits)
            arm(tag)
            extra.append(len(submits) - n)

        def kept_poll():
            out = poll()
            got.extend(out)
            return out

        queue.submit, culler.stats_arm, culler.stats_poll = submit, counted_arm, kept_poll
        try:
            for _ in range(40):                                 # the probe's counter frames, then sampled ones while culling
                r.render(self.tgt, (W, H), cam, self.s, None)
                time.sleep(0.005)
        finally:
            del queue.submit, culler.stats_arm, culler.stats_poll
        self.assertEqual(gov.state, "cull")
        self.assertGreaterEqual(len(extra), 2, "no counter frames were armed")
        self.assertEqual(extra, [0] * len(extra), "arming the counter readback submitted command buffers")
        self.assertTrue(got, "no counters came back")
        st = culler.read_stats()                                # the same still view: every frame has the same counters
        self.assertGreater(st["kept"], 0)
        self.assertEqual(got[-1][1:], (st["kept"], st["pulled"]))


if __name__ == "__main__":
    unittest.main()
