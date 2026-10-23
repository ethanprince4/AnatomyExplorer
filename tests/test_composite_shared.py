"""Standalone CPU contracts ported from the frozen composite probe; no GPU use."""
import hashlib
from pathlib import Path
import struct
import unittest


class SharedCompositeTests(unittest.TestCase):
    def test_frozen_gpu_tested_shader_identity(self):
        source = (Path(__file__).resolve().parents[1] / "app/gpu/wgsl/post_composite.wgsl").read_text(encoding="utf-8")
        # Digest of shader_source('shared') from the frozen RTX results.
        # Normalize checkout newlines exactly as the production shader loader does.
        self.assertEqual(hashlib.sha256(source.encode()).hexdigest(),
                         "ed24d35c3b4a09e8ad31c9fa7fa5bb4f54d28cc5cee999c4707ccb861883e6bf")
        self.assertNotIn("override ", source)
        self.assertIn("if ((u.has_sel == 1) && !(u.hover < 0.5))", source)
        self.assertIn("eh = edge_id(v_uv, u.hover);", source)
        self.assertIn("if (u.has_sel == 1) { es = edge_sel(v_uv); }", source)
        pair = source.split("fn edge_pair(", 1)[1].split("@fragment", 1)[0]
        self.assertEqual(pair.count("textureSampleLevel(t_id"), 2)
        self.assertIn("eh += abs(th - ch);\n        es += abs(ts - cs);", pair)

    def test_packed_hover_and_integer_selection_predicates(self):
        cases = [(-float("inf"), False), (-1., False), (-0., False),
                 (.49999997, False), (.49999999, True), (.5, True),
                 (1., True), (float("inf"), True), (float("nan"), True)]
        for value, active in cases:
            packed, = struct.unpack("<f", struct.pack("<f", value))
            self.assertEqual(not (packed < .5), active)
            for selected in (-2147483648, -1, 0, 1, 2, 2147483647):
                self.assertEqual((selected == 1) and not (packed < .5), active and selected == 1)

    def test_scalar_predicates_at_half_boundaries_and_negative_flags(self):
        import numpy as np
        f = np.float32
        for flag, expected in [(-3., 1.), (-2., 0.), (-1., 1.),
                               (0., 0.), (.49999997, 1.), (.5, 1.),
                               (1.4999998, 1.), (1.5, 0.), (3., 1.)]:
            rounded = np.floor(f(f(flag) + f(.5)))
            selected = f(rounded - f(f(2) * np.floor(f(rounded / f(2)))))
            self.assertEqual(selected, f(expected))
        for value, expected in [(2.5, False), (2.5000002, True),
                                (3., True), (3.4999998, True), (3.5, False),
                                (float("nan"), False), (float("inf"), False)]:
            self.assertEqual(abs(f(f(value) - f(3))) < f(.5), expected)

    def test_edge_sum_clamp_and_inside_attenuation(self):
        import numpy as np
        f = np.float32
        for center in (f(0), f(1)):
            for differing in range(13):
                taps = [f(1) - center] * differing + [center] * (12 - differing)
                total = f(0)
                for tap in taps:
                    total = f(total + abs(f(tap - center)))
                actual = f(np.clip(f(total / f(4)), f(0), f(1)) * (f(.6) if center > f(.5) else f(1)))
                expected = f(min(differing / 4., 1.) * (f(.6) if center else f(1)))
                self.assertEqual(actual.tobytes(), expected.tobytes())

    def test_scalar_f32_channel_order_matches_independent_rings(self):
        import numpy as np
        f = np.float32
        rng = np.random.default_rng(821)
        samples = rng.integers(-4, 32, size=(1024, 13, 2)).astype(np.float32)
        samples[:20] += f(.49999997)
        def sel(x):
            value = np.floor(f(x + f(.5)))
            return f(value - f(f(2) * np.floor(f(value / f(2)))))
        def hov(x, target):
            return f(abs(f(x - target)) < f(.5))
        def finish(e, c):
            return f(np.clip(f(e / f(4)), f(0), f(1)) * (f(.6) if c > f(.5) else f(1)))
        def independent(taps, channel, predicate):
            c, e = predicate(taps[0, channel]), f(0)
            for tap in taps[1:]:
                e = f(e + abs(f(predicate(tap[channel]) - c)))
            return finish(e, c)
        for taps in samples:
            target = f(3)
            ch, cs = hov(taps[0, 0], target), sel(taps[0, 1])
            eh = es = f(0)
            for tap in taps[1:]:
                eh = f(eh + abs(f(hov(tap[0], target) - ch)))
                es = f(es + abs(f(sel(tap[1]) - cs)))
            actual = np.array([finish(eh, ch), finish(es, cs)])
            expected = np.array([independent(taps, 0, lambda x: hov(x, target)), independent(taps, 1, sel)])
            self.assertEqual(actual.tobytes(), expected.tobytes())
