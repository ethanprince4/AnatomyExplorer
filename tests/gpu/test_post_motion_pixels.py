"""Compare with an independent post.py and shader directory in ANATOMY_POST_REFERENCE.

Point it at the original checkout root. Only the pixel tests require an adapter.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import struct
import unittest
from unittest.mock import Mock

import numpy as np

from tests.gpu.test_post_cache import Device, P, Texture


def load_reference():
    path = os.environ.get("ANATOMY_POST_REFERENCE")
    if not path or P is None:
        raise unittest.SkipTest("requires wgpu and ANATOMY_POST_REFERENCE")
    src = Path(path) / "app/gpu/post.py"
    if src.samefile(P.__file__):
        raise ValueError("ANATOMY_POST_REFERENCE must be a separate checkout")
    spec = importlib.util.spec_from_file_location("app.gpu._original_post", src)
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    if original.WGSL_DIR.samefile(P.WGSL_DIR):
        raise ValueError("original and optimized shaders must be separate")
    return original


class ReferenceInputs(unittest.TestCase):
    def test_effective_tap_uniforms_and_modes(self):
        original = load_reference()

        def capture(module):
            p = module.PostPasses(Device(), *scales, far_mips=True)
            p.build_depth_mips = Mock()
            p._run = Mock()
            nd, prev, out = Texture(), Texture(), Texture()
            p.run_ssao(nd, prev, out, tan=(0.655, 0.35), ortho=ortho, radius=0.27, power=1.6,
                       large=3.7, large_mix=0.8, gi_on=gi, samples=11, depth=Texture(mip_level_count=3),
                       depth_ready=True, encoder=object())
            work = []
            for call in p._run.call_args_list:
                if not call.args[0].startswith("ssao"):
                    continue
                _, _, _, size, u, resources, _, constants = call.args
                self.assertIs(resources[0], nd)
                self.assertIs(resources[1], prev)
                mode = constants.get("MODE", struct.unpack_from("<i", u, 44)[0])
                projection = constants.get("ORTHO", struct.unpack_from("<i", u, 8)[0])
                common = size, u[:44], projection, tuple(constants[k] for k in ("SAMPLES", "MIP_MAX", "MIP_OFF"))
                if mode != 2:
                    work.append(("ao", common))
                if mode != 1 and struct.unpack_from("<f", u, 36)[0] > 0.5:
                    work.append(("gi", common))
            return work

        for scales in [(1, 1), (1, 2), (2, 2)]:
            for ortho in [0, 1]:
                for gi in [0, 0.5 + 2 ** -26, 0.5 + 2 ** -24, 1]:
                    with self.subTest(scales=scales, ortho=ortho, gi=gi):
                        self.assertEqual(capture(P), capture(original))


class ReferencePixels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = load_reference()
        from app.gpu.device import get_gpu
        gpu = get_gpu()
        cls.device = gpu.device
        print("Comparing post passes on", gpu.info)

    def test_motion_and_mode_switches(self):
        dev = self.device
        before, after = (m.PostPasses(dev) for m in (self.original, P))
        for p in (before, after):
            self.addCleanup(p.forget)
        rng = np.random.default_rng(514)
        for w, h in [(1, 1), (16, 20), (135, 99), (258, 256)]:
            nd, prev, raw, tmp, final = [P.make_texture(dev, w, h, fmt) for fmt in
                                         ["rgba32float"] + ["rgba16float"] * 4]
            for tex in (nd, prev, raw, tmp, final):
                self.addCleanup(tex.destroy)
            levels = P.depth_mip_levels(w, h)
            depth = dev.create_texture(size=(w, h, 1), format="r32float", usage=P.TEX_USAGE, mip_level_count=levels)
            self.addCleanup(depth.destroy)

            def upload(tex, data):
                dev.queue.write_texture({"texture": tex}, np.ascontiguousarray(data),
                                        {"bytes_per_row": data.nbytes // h, "rows_per_image": h}, (w, h, 1))

            def capture(p):
                p.ao_scale, p.gi_scale, p.far_mips = ao, gi, mips
                # Poison outputs and every mip before each run so an omitted write
                # cannot accidentally inherit the other implementation's results.
                for tex in (raw, tmp, final):
                    upload(tex, np.full((h, w, 4), -1 if p is before else -2, np.float16))
                for level in range(1, levels):
                    lw, lh = w >> level, h >> level
                    dev.queue.write_texture({"texture": depth, "mip_level": level},
                                            np.full((lh, lw), -1 if p is before else -2, np.float32),
                                            {"bytes_per_row": lw * 4, "rows_per_image": lh}, (lw, lh, 1))
                upload(depth, scene[..., 3] if ready else np.full((h, w), -3, np.float32))
                enc = dev.create_command_encoder()
                p.run_ssao(nd, prev, raw, tan=(0.47 * w / h, 0.47), ortho=ortho, radius=radius,
                           power=1.6, large=3.5, large_mix=0.8, gi_on=bounce, samples=samples,
                           depth=depth, depth_ready=ready, encoder=enc)
                p.run_blur(raw, nd, tmp, (1 / w, 0), encoder=enc)
                p.run_blur(tmp, nd, final, (0, 1 / h), encoder=enc)
                dev.queue.submit([enc.finish()])
                result = {key: P.read_texture(dev, tex, np.float16, 4).view(np.uint16)
                          for key, tex in [("raw", raw), ("horizontal", tmp), ("vertical", final)]}
                for level in range(levels if mips else 1):
                    lw, lh = w >> level, h >> level
                    data = dev.queue.read_texture({"texture": depth, "mip_level": level},
                                                  {"bytes_per_row": lw * 4, "rows_per_image": lh}, (lw, lh, 1))
                    result[f"level {level}"] = np.frombuffer(data, np.uint32).copy()
                if gi == 2 and (ao == 2 or bounce > 0.5):
                    lo = p._lo[w, h]
                    for key, dtype, channels in [("nd", np.float32, 4), ("off", np.uint8, 1), ("a", np.float16, 4)]:
                        result[key] = P.read_texture(dev, lo[key], dtype, channels).view(np.uint8)
                    if ao == 1:
                        hi = p._hi[w, h]
                        count = 1 if hi.format == "r16float" else 4
                        result["ao"] = P.read_texture(dev, hi, np.float16, count)[..., -1].view(np.uint16)
                return result

            for ao, gi, mips, ready, ortho, bounce, samples, radius in [
                (1, 2, True, True, 0, 1, 16, 0.18), (1, 2, True, False, 0, 0, 16, 0.25),
                (1, 2, True, True, 1, 1, 16, 0.77), (2, 2, True, True, 0, 0, 16, 0.27),
                (1, 1, True, False, 0, 1, 16, 0.48), (2, 2, False, False, 1, 1, 11, 0.18),
                (1, 2, False, True, 0, 1, 16, 0.15), (1, 2, True, True, 0, 1, 16, 0.94),
            ]:
                scene = rng.normal(size=(h, w, 4)).astype(np.float32)
                scene[..., :3] /= np.linalg.norm(scene[..., :3], axis=2, keepdims=True)
                scene[..., 3] = rng.uniform(1, 2, (h, w))
                scene[:h // 3, :, 3] = 1.4  # ties in the representative selection
                scene[rng.random((h, w)) < 0.25] = 0
                upload(nd, scene)
                upload(prev, rng.uniform(0, 6, size=(h, w, 4)).astype(np.float16))
                with self.subTest(size=(w, h), scales=(ao, gi), mips=mips, ready=ready, ortho=ortho, bounce=bounce):
                    expected, got = capture(before), capture(after)
                    for key in expected:
                        np.testing.assert_array_equal(got[key], expected[key], err_msg=key)
            before.forget()
            after.forget()
