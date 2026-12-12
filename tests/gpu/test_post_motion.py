"""CPU-only pass recording for the live AO/GI path, including size and mode transitions."""
from __future__ import annotations

import struct
import unittest
from unittest.mock import Mock

from tests.gpu.test_post_cache import Device, P, Texture


@unittest.skipIf(P is None, "wgpu unavailable")
class MotionPostTests(unittest.TestCase):
    def setUp(self):
        # Records the legacy half-size path (ANATOMY_POST_FAST=0); the renderer pixel tests run the fast one.
        self.post = P.PostPasses(Device(), ao_scale=1, gi_scale=2, far_mips=True, fast_ao=False)
        self.post._pipeline = lambda name, fmt, consts=None: ((name, fmt, consts), name)

    def frame(self, w=128, h=64, *, gi=1.0, ortho=0, packed=True, depth=None, reuse_prev=False):
        size = w, h, 1
        nd, prev, out = Texture(size, format="rgba32float"), Texture(size), Texture(size)
        if reuse_prev:
            out = prev
        if depth is None:
            depth = Texture(size, P.depth_mip_levels(w, h), "r32float")
        passes = []

        def begin(**desc):
            rp = Mock()
            passes.append((desc, rp))
            return rp

        encoder = Mock(begin_render_pass=begin)
        stamp = {"query_set": object(), "beginning_of_pass_write_index": 4}
        self.post.pending_ts = stamp
        self.post.run_ssao(nd, prev, out, tan=(0.5, 0.4), ortho=ortho, radius=0.1, power=1.6,
                           large=3.5, large_mix=0.8, gi_on=gi, depth=depth, depth_ready=packed, encoder=encoder)
        self.assertIsNone(self.post.pending_ts)
        self.assertEqual([d.get("timestamp_writes") for d, _ in passes], [stamp] + [None] * (len(passes) - 1))
        self.calls = []
        for desc, rp in passes:
            name, fmt, constants = rp.set_pipeline.call_args.args[0]
            views = [c["view"] for c in desc["color_attachments"]]
            entries = [entry["resource"] for entry in rp.set_bind_group.call_args.args[1].entries]
            rp.end.assert_called_once_with()
            self.calls.append((name, fmt, constants, views, entries))
        self.assertIs(self.calls[-1][3][0].texture, out)
        self.assertEqual([view.descriptor["base_mip_level"] for _, _, _, views, _ in self.calls
                          for view in views if view.texture is depth],
                         list(range(int(packed), depth.mip_level_count if self.post.far_mips else 1)))
        return [c[0] for c in self.calls]

    def test_split_co_writes_first_mip_and_preserves_projection_and_precision(self):
        self.assertEqual(self.frame(ortho=1), ["down_mip", "dmip", "dmip", "ssao_alpha", "ssao_half", "upsample"])
        down, _, _, ao, gi, up = self.calls
        self.assertEqual(down[1], ("rgba32float", "r8uint", "r32float"))
        self.assertIs(down[4][1].texture, down[3][2].texture)
        self.assertEqual(down[4][1].descriptor, dict(base_mip_level=0, mip_level_count=1))
        self.assertEqual(down[3][2].descriptor, dict(base_mip_level=1, mip_level_count=1))
        self.assertIs(down[3][2], self.calls[1][4][0])
        self.assertEqual(ao[1], "r16float")
        self.assertEqual(ao[3][0].texture.format, "r16float")
        self.assertIs(ao[3][0], up[4][3])
        self.assertEqual(ao[2], dict(ORTHO=1, MODE=1, MIP_MAX=3, MIP_OFF=3, SAMPLES=16))
        self.assertEqual(gi[2], dict(ao[2], MODE=2))
        self.assertEqual(ao[4][0]["buffer"].data, gi[4][0]["buffer"].data)
        self.assertEqual(struct.unpack_from("<i", up[4][0]["buffer"].data)[0], 1)

    def test_odd_sizes_pack_before_mips_and_round_up_only_the_representatives(self):
        for w, h in [(129, 64), (128, 65), (129, 65)]:
            with self.subTest(size=(w, h)):
                self.assertEqual(self.frame(w, h, packed=False),
                                 ["pack", "dmip", "dmip", "dmip", "ssao_alpha", "down", "ssao_half", "upsample"])
                self.assertEqual(self.calls[5][3][0].texture.size, ((w + 1) // 2, (h + 1) // 2, 1))
        self.assertEqual(self.frame(16, 16, packed=False), ["pack", "down_mip", "ssao_alpha", "ssao_half", "upsample"])
        self.assertEqual(self.frame(12, 12), ["ssao_alpha", "down", "ssao_half", "upsample"])

    def test_split_only_bypasses_zero_gi_at_packed_f32_threshold(self):
        depth = Texture((128, 64, 1), 4, "r32float")
        for value in [0.0, 0.5, 0.5 + 2 ** -26]:
            self.assertEqual(self.frame(gi=value, depth=depth), ["dmip"] * 3 + ["ssao"])
            self.assertEqual(self.calls[-1][2]["MODE"], 0)
            self.assertFalse(self.post._lo or self.post._hi)
        on = self.frame(gi=0.5 + 2 ** -24, depth=depth)
        self.assertEqual(on[0], "down_mip")
        self.assertEqual(self.frame(gi=0.0, depth=depth), ["dmip"] * 3 + ["ssao"])
        self.assertEqual(self.frame(depth=depth), on)
        self.assertEqual(self.calls[3][2]["ORTHO"], 0)
        self.post.ao_scale = 2
        self.assertEqual(self.frame(gi=0, depth=depth), ["down_mip", "dmip", "dmip", "ssao_half", "upsample"])
        self.assertEqual(self.calls[-2][2]["MODE"], 0)
        self.assertIs(self.calls[-1][4][2], self.calls[-1][4][3])
        self.post.ao_scale = self.post.gi_scale = 1
        self.assertEqual(self.frame(depth=depth), ["dmip"] * 3 + ["ssao"])
        self.post.far_mips = False
        self.post.gi_scale = 2
        self.assertEqual(self.frame(depth=depth), ["ssao_alpha", "down", "ssao_half", "upsample"])
        self.assertEqual(self.calls[0][2]["MIP_MAX"], 0)

    def test_when_output_reuses_previous_colour_no_gi_still_avoids_feedback(self):
        self.assertEqual(self.frame(gi=0, reuse_prev=True)[-3:], ["ssao_alpha", "ssao_half", "upsample"])
        _, _, _, views, entries = self.calls[-1]
        self.assertNotIn(views[0].texture, [v.texture for v in entries[1:]])


if __name__ == "__main__":
    unittest.main()
