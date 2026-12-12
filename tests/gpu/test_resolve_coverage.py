"""MSAA resolve regressions. Importing this module and running ResolveSource need no GPU."""
import itertools
import re
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "tests", ROOT / "tests" / "gpu"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np

from app.gpu import renderer as R


def _source(samples, fmt="r32uint", stage=0):
    device = SimpleNamespace(create_shader_module=lambda code, label: code)
    renderer = SimpleNamespace(device=device, _modules={}, id_format=fmt, _cmp=stage)
    return R.WgpuRenderer._resolve_module(renderer, samples, 1, 0)


class ResolveSource(unittest.TestCase):
    def test_assemble_every_id_format_sample_count_and_geometry_stage(self):
        for fmt, n, stage in itertools.product(R.ID_FORMATS, (1, 2, 4, 8), (0, 1, 2)):
            with self.subTest(fmt=fmt, samples=n, stage=stage):
                code = re.sub(r"//.*", "", _source(n, fmt, stage))
                self.assertIn(f"const SAMPLES: u32 = {n}u;", code)
                funcs = re.findall(r"\bfn (\w+)\(", code)
                self.assertEqual(len(funcs), len(set(funcs)))
                self.assertTrue({"fs_geom", "fs_geom_d", "fs_shade", "fs_shade_x", "cs_x_cls", "cs_x_shade",
                                 "raw_ids", "decode_ids", "take_id", "tri_normal"}.issubset(funcs))
                readers = set(re.findall(r"\b(lk_u_\w+)\(", code))
                self.assertFalse(readers.difference(funcs))
                self.assertNotRegex(code, r"\b(su|tri_attrs|load_ids|x_first)\b")

    def test_geometry_does_not_set_up_the_winner_twice(self):
        body = _source(4).split("fn geom_body(", 1)[1].split("@fragment", 1)[0]
        loop, rest = body.split("var stand = false;", 1)
        # One set-up per sample in the loop; the winner reuses it. The second call is the hole stand-in, which runs
        # only when the loop found no winner.
        self.assertEqual(loop.count("tri_setup("), 1)
        self.assertEqual(rest.split("if (best_id == 0u) {", 1)[1].count("tri_setup("), 1)
        self.assertIn("tri_normal(", body)
        self.assertNotRegex(body, r"\b(tri_col|tri_fib|tri_uv|anim_glow)\(")


CAP = 0xffffffff
TAG = 0x80000000


def _cases(n):
    # Tagged and plain aliases exercise grouping *after* decoding. A raw all-ones word
    # must be decoded before a cut face uses the same bit pattern as its sentinel.
    pool = (0, 1, 2, TAG | 1, TAG | 3, CAP)
    for v in pool:
        yield (v,) * n + (0,)
        yield (v,) * n + ((1 << n) - 1,)
    if n <= 4:
        for j, vals in enumerate(itertools.product(pool, repeat=n)):
            yield vals + (j % (1 << n),)
    else:
        rng = np.random.default_rng(8247)
        for vals in rng.choice(pool, size=(512, n)):
            yield tuple(vals) + (int(rng.integers(256)),)
        yield tuple(range(1, n + 1)) + (0,)
        yield (1, 0, 2, 3, TAG | 1, 3, 2, 0, 0)


def _expected(row):
    raw, cuts = row[:-1], row[-1]
    ids = [CAP if cuts & (1 << i) else v & (TAG - 1) for i, v in enumerate(raw)]
    out = [int(len(set(raw)) == 1)]
    for i, v in enumerate(ids):
        if v in (0, CAP):
            out.extend((v, 1))
        elif v not in ids[:i]:
            out.extend((v, ids.count(v)))
    return out + [0] * (2 * len(ids) + 1 - len(out))


def _probe(n):
    # Use the actual WGSL coverage code, substituting deterministic raw ids, depth and
    # cull mapping. This also tests 2x and 8x on adapters whose render targets only support 4x.
    code = _source(n)
    coverage = code[code.index("const ALL_SAMPLES:"):code.index("fn sign_nz(")]
    caps = code[code.index("fn shade_ids("):code.index("fn in_shade_pass(")]
    return f"const SAMPLES: u32 = {n}u;\n" + """
const CAP_SAMPLE: u32 = 0xffffffffu;
@group(0) @binding(0) var<storage, read> data: array<u32>;
@group(0) @binding(1) var<storage, read_write> results: array<u32>;
fn load_id_raw(p: vec2<i32>, s: i32) -> u32 { return data[u32(p.x) * (SAMPLES + 1u) + u32(s)]; }
fn decode_id(v: u32) -> u32 { return v & 0x7fffffffu; }
fn load_depth(p: vec2<i32>, s: i32) -> f32 {
    let cuts = load_id_raw(p, i32(SAMPLES));
    return select(0.0, 1.0, (cuts & (1u << u32(s))) != 0u);
}
fn cap_covers(z: f32, d: f32) -> bool { return z < d; }
""" + coverage + caps + """
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let px = vec2<i32>(g.xy);
    let raw = raw_ids(px);
    let ids = shade_ids(raw, px, 0.5);
    var j = g.x * (2u * SAMPLES + 1u);
    results[j] = select(0u, 1u, one_id(raw));
    var left = ALL_SAMPLES;
    for (var k = 0u; k < SAMPLES && left != 0u; k++) {
        let hit = take_id(ids, &left);
        results[j + 1u] = hit.x;
        results[j + 2u] = hit.y;
        j += 2u;
    }
}
"""


class ResolveCoverageGpu(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from app.gpu.device import GpuUnavailable, get_gpu
        try:
            cls.gpu = get_gpu()
        except GpuUnavailable as exc:
            raise unittest.SkipTest(str(exc)) from exc

    def test_wgsl_visits_each_triangle_once_and_keeps_background_and_caps_in_order(self):
        from wgpu.utils.compute import compute_with_buffers
        with patch("wgpu.utils.get_default_device", return_value=self.gpu.device):
            for n in (1, 2, 4, 8):
                with self.subTest(samples=n):
                    cases = list(_cases(n))
                    want = np.array([_expected(row) for row in cases], np.uint32)
                    got = compute_with_buffers({0: np.array(cases, np.uint32)}, {1: want.nbytes}, _probe(n), n=len(cases))
                    np.testing.assert_array_equal(np.frombuffer(got[1], np.uint32).reshape(want.shape), want)

    def test_moving_split_frame_matches_inline_after_coverage_changes(self):
        from test_frame_cull import camera_for, make_model
        from test_visbuf import target
        from app.viewer.renderer import FrameState, Settings
        model = make_model()
        model.vertices[:, 12] = model.vertices[:, 1]
        model.vertices[:, 13:16] = model.vertices[:, :3] * 0.3 + 0.5
        model.parts[0].look.stripe = dict(period=0.137, threshold=0.23, a_band_colour=(0.1, 0.3, 0.6),
                                          i_band_colour=(0.8, 0.4, 0.2))
        model.parts[1].look.use_vcol = True
        size = (181, 117)
        tgt = target(size)
        self.addCleanup(tgt.destroy)
        r = R.WgpuRenderer(self.gpu, cull="off")
        self.addCleanup(r.release)
        if r.max_samples < 2:
            self.skipTest("no multisampled visibility format")
        r.set_model(model)
        s = Settings()
        s.msaa, s.ao = 4, False  # isolate these passes from the previous-frame bounce texture
        for j, visible in enumerate(((True, True), (False, False), (False, True), (True, True))):
            s.stripes = j != 2
            cam = camera_for(model, yaw=0.45 + j * 0.13)
            fs = FrameState(visible=np.array(visible), selected=frozenset({j % 2}))
            captures = []
            for mode in ("off", "on"):
                r.split.mode = mode
                r.render(tgt, size, cam, s, fs)
                captures.append((*r.read_ids(), r.read_triangles(), r.read_depth(),
                                 r._read_texture(r.t["opaque"], 8, np.float16, 4).astype(np.float32)))
            a, b = captures
            for x, y in zip(a[:-1], b[:-1]):
                np.testing.assert_array_equal(x, y)
            self.assertEqual(bool(np.any(a[0] >= 0)), any(visible))
            self.assertTrue(np.isfinite(b[-1]).all())
            self.assertLess(float(np.abs(a[-1] - b[-1]).mean()), 1e-4)
            np.testing.assert_array_equal(a[-1][..., 3], b[-1][..., 3])
        self.assertGreaterEqual(r.split.items, 3)


if __name__ == "__main__":
    unittest.main()
