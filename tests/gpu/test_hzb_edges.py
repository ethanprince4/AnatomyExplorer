"""Real depth -> production HZB shaders -> production occluded() regression.

Run HzbEdgesCPU alone for source/oracle checks without importing wgpu. GPU tests
skip only when the dependency/adapter is unavailable, like adjacent GPU tests.
Fixtures derive from the frozen cull-odd-edge probe; no logs are runtime inputs.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
WGSL = ROOT / "app/gpu/wgsl"


def _block(source, marker):
    """Extract the actual production declaration, preserving its body verbatim."""
    start = source.index(marker)
    left = source.index("{", start)
    depth = 1
    for right in range(left + 1, len(source)):
        depth += (source[right] == "{") - (source[right] == "}")
        if depth == 0:
            return source[start:right + 1]
    raise ValueError(f"Unclosed declaration: {marker}")


def _query_source():
    source = (WGSL / "cull_test.wgsl").read_text(encoding="utf-8")
    parts = [(WGSL / "clip.wgsl").read_text(encoding="utf-8")]
    parts += [_block(source, marker) for marker in
              ("struct Cfg {", "struct Box {", "fn corner(", "fn occluded(")]
    parts.append("""
@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<uniform> cfg: Cfg;
struct ProbeBox { c: vec4<f32>, h: vec4<f32> }
@group(0) @binding(2) var<uniform> probe_box: ProbeBox;
@group(0) @binding(3) var<storage, read_write> answer: array<u32>;
@group(2) @binding(0) var hzb: texture_2d<f32>;
@compute @workgroup_size(1)
fn probe() {
    var b: Box;
    b.c = probe_box.c.xyz;
    b.h = probe_box.h.xyz;
    let identity = mat4x4<f32>(vec4<f32>(1,0,0,0), vec4<f32>(0,1,0,0),
                              vec4<f32>(0,0,1,0), vec4<f32>(0,0,0,1));
    answer[0] = select(0u,1u,occluded(identity,b));
}
""")
    return "\n\n".join(parts)


def _hzb0_source(samples):
    depth_type = "texture_depth_multisampled_2d" if samples > 1 else "texture_depth_2d"
    index = "s" if samples > 1 else "0"
    return (f"const SAMPLES: u32 = {samples}u;\nalias DepthTex = {depth_type};\n"
            f"fn load_depth(p: vec2<i32>, s: i32) -> f32 {{ return textureLoad(dsrc,p,{index}); }}\n"
            + (WGSL / "cull_hzb.wgsl").read_text(encoding="utf-8"))


def _depth_source(width, samples):
    signature = "@builtin(sample_index) sample: u32, " if samples > 1 else ""
    sample = "sample" if samples > 1 else "0u"
    return f"""
@group(0) @binding(0) var<storage,read> depths: array<f32>;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {{
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(p*2.0-1.0,0.0,1.0);
}}
@fragment fn fs({signature}@builtin(position) p: vec4<f32>) -> @builtin(frag_depth) f32 {{
    let z = depths[(u32(p.y)*{width}u+u32(p.x))*{samples}u+{sample}];
    if (z == 1.0) {{ discard; }} // A genuinely uncovered sample stays at clear depth.
    return z;
}}
"""


def _cases(samples):
    # name, width, height, padded query rectangle, uncovered samples, occluded
    specs = [
        ("bottom", 24, 22, (0, 19.5, 23.99, 21.99), (slice(16, None), slice(None), slice(None)), False),
        ("right", 22, 24, (19.5, 0, 21.99, 23.99), (slice(None), slice(16, None), slice(None)), False),
        ("corner_one_sample", 22, 22, (0, 0, 21.99, 21.99), (21, 21, samples - 1), False),
        ("interior_one_sample", 24, 22, (0, 0, 23.99, 21.99), (5, 7, samples - 1), False),
        ("odd_render_size", 23, 21, (0, 0, 22.99, 20.99), (20, 22, samples - 1), False),
        ("solid_occluder", 24, 22, (0, 0, 23.99, 21.99), None, True),
        ("power_two", 32, 32, (0, 0, 31.99, 31.99), (31, 31, samples - 1), False),
        ("width_one", 1, 22, (0, 0, .99, 21.99), (21, 0, samples - 1), False),
        ("height_one", 22, 1, (0, 0, 21.99, .99), (0, 21, samples - 1), False),
    ]
    for name, width, height, rect, hole, occluded in specs:
        depth = np.full((height, width, samples), .2, np.float32)
        if hole is not None:
            depth[hole] = 1
        yield name, depth, rect, occluded


def _reference_mips(depth):
    """Independent oracle: reduce original pixels directly, never previous mips.

    Each cell owns its dyadic pixel interval; the final cell owns the remaining
    image edge. This also handles axes that have already shrunk to one texel.
    """
    height, width, _ = depth.shape
    bw, bh = (width + 1) // 2, (height + 1) // 2
    result = []
    for level in range(max(bw, bh).bit_length()):
        mw, mh = max(1, bw >> level), max(1, bh >> level)
        stride = 2 ** (level + 1)
        mip = np.empty((mh, mw), np.float32)
        for y in range(mh):
            end_y = height if y == mh - 1 else (y + 1) * stride
            for x in range(mw):
                end_x = width if x == mw - 1 else (x + 1) * stride
                mip[y, x] = depth[y * stride:end_y, x * stride:end_x].max()
        result.append(mip)
    return result


class HzbEdgesCPU(unittest.TestCase):
    def test_source_assembly(self):
        source = (WGSL / "cull_test.wgsl").read_text(encoding="utf-8")
        query = _query_source()
        self.assertIn(_block(source, "fn occluded("), query)
        self.assertIn(_block(source, "fn corner("), query)
        for samples in (1, 4):
            self.assertTrue(_hzb0_source(samples).endswith(
                (WGSL / "cull_hzb.wgsl").read_text(encoding="utf-8")))
            self.assertEqual("@builtin(sample_index)" in _depth_source(22, samples), samples > 1)

    def test_reference_owns_every_original_sample_once_per_level(self):
        # Unique maxima expose missing rows/corners and accidental whole-image
        # max reductions. Independently assign every pixel to its dyadic owner.
        for width, height in ((22, 24), (24, 22), (23, 21), (1, 22), (22, 1), (1, 1), (32, 32)):
            depth = np.arange(height * width * 4, dtype=np.float32).reshape(height, width, 4)
            depth /= depth.size
            for level, mip in enumerate(_reference_mips(depth)):
                expected = np.zeros_like(mip)
                stride = 2 ** (level + 1)
                for y in range(height):
                    for x in range(width):
                        cy, cx = min(y // stride, mip.shape[0] - 1), min(x // stride, mip.shape[1] - 1)
                        expected[cy, cx] = max(expected[cy, cx], depth[y, x].max())
                np.testing.assert_array_equal(mip, expected)


class HzbEdgesGPU(unittest.TestCase):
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

    def test_depth_1x(self):
        self._check_samples(1)

    def test_depth_4x(self):
        self._check_samples(4)

    def _check_samples(self, samples):
        import wgpu

        device = self.gpu.device
        queue = device.queue
        BU, TU = wgpu.BufferUsage, wgpu.TextureUsage
        C, F = wgpu.ShaderStage.COMPUTE, wgpu.ShaderStage.FRAGMENT

        def layout(entries):
            return device.create_bind_group_layout(entries=entries)

        def group(bgl, resources):
            return device.create_bind_group(layout=bgl, entries=[
                dict(binding=i, resource=r) for i, r in enumerate(resources)])

        def resource(buffer):
            return dict(buffer=buffer, offset=0, size=buffer.size)

        def compute(source, entry, layouts):
            return device.create_compute_pipeline(
                layout=device.create_pipeline_layout(bind_group_layouts=layouts),
                compute=dict(module=device.create_shader_module(code=source), entry_point=entry))

        read = dict(binding=0, visibility=C, texture=dict(sample_type="unfilterable-float", view_dimension="2d"))
        store = dict(binding=1, visibility=C, storage_texture=dict(
            access="write-only", format="r32float", view_dimension="2d"))
        bn = layout([read, store])
        b0 = layout([dict(binding=0, visibility=C, texture=dict(
            sample_type="depth", view_dimension="2d", multisampled=samples > 1)), store])
        bquery = layout([dict(binding=i, visibility=C, buffer=dict(type="uniform")) for i in range(3)] +
                        [dict(binding=3, visibility=C, buffer=dict(type="storage"))])
        bempty, bread = layout([]), layout([read])
        bf = layout([dict(binding=0, visibility=F, buffer=dict(type="read-only-storage"))])
        p0 = compute(_hzb0_source(samples), "hzb0", [b0])
        pn = compute((WGSL / "cull_hzbn.wgsl").read_text(encoding="utf-8"), "hzbn", [bn])
        pq = compute(_query_source(), "probe", [bquery, bempty, bread])

        for name, depths, rect, expected_occluded in _cases(samples):
            with self.subTest(samples=samples, case=name):
                resources = []

                def keep(obj):
                    resources.append(obj)
                    return obj

                def uniform(data):
                    return keep(device.create_buffer_with_data(data=data, usage=BU.UNIFORM))

                try:
                    height, width, _ = depths.shape
                    expected = _reference_mips(depths)
                    hh, hw = expected[0].shape
                    data = keep(device.create_buffer_with_data(data=depths, usage=BU.STORAGE))
                    mod = device.create_shader_module(code=_depth_source(width, samples))
                    pf = device.create_render_pipeline(
                        layout=device.create_pipeline_layout(bind_group_layouts=[bf]),
                        vertex=dict(module=mod, entry_point="vs"),
                        fragment=dict(module=mod, entry_point="fs", targets=[]),
                        primitive=dict(topology="triangle-list"), multisample=dict(count=samples),
                        depth_stencil=dict(format="depth32float", depth_write_enabled=True, depth_compare="always"))
                    depth = keep(device.create_texture(size=(width, height, 1), format="depth32float",
                        sample_count=samples, usage=TU.RENDER_ATTACHMENT | TU.TEXTURE_BINDING))
                    hz = keep(device.create_texture(size=(hw, hh, 1), format="r32float",
                        mip_level_count=len(expected), usage=TU.STORAGE_BINDING | TU.TEXTURE_BINDING | TU.COPY_SRC))
                    views = [hz.create_view(base_mip_level=l, mip_level_count=1) for l in range(len(expected))]
                    # Exact Frame/Cfg offsets used by the frozen probe. Only screen
                    # is read from Frame; the query gets an explicit identity MVP.
                    frame = np.zeros(60, np.float32)
                    frame[48:52] = width, height, width, height
                    cfg = np.zeros(12, np.float32)
                    cfg.view(np.uint32)[:4] = len(expected), 0, hw, hh
                    cfg[4:6] = 4e-6, .5
                    x0, y0, x1, y1 = rect
                    ax, bx = (x0 + .5, x1 - .5) if x1 - x0 >= 1 else ((x0 + x1) / 2,) * 2
                    ay, by = (y0 + .5, y1 - .5) if y1 - y0 >= 1 else ((y0 + y1) / 2,) * 2
                    lo = np.array([2 * ax / width - 1, 1 - 2 * by / height, .6], np.float32)
                    hi = np.array([2 * bx / width - 1, 1 - 2 * ay / height, .6], np.float32)
                    box = np.zeros(8, np.float32)
                    box[:3], box[4:7] = (lo + hi) * .5, (hi - lo) * .5
                    buffers = [uniform(frame), uniform(cfg), uniform(box)]
                    answer = keep(device.create_buffer(size=4, usage=BU.STORAGE | BU.COPY_SRC))
                    bq = group(bquery, [resource(b) for b in buffers + [answer]])

                    enc = device.create_command_encoder()
                    rp = enc.begin_render_pass(color_attachments=[], depth_stencil_attachment=dict(
                        view=depth.create_view(), depth_load_op="clear", depth_store_op="store", depth_clear_value=1.0))
                    rp.set_pipeline(pf)
                    rp.set_bind_group(0, group(bf, [resource(data)]))
                    rp.draw(3)
                    rp.end()
                    cp = enc.begin_compute_pass()
                    cp.set_pipeline(p0)
                    cp.set_bind_group(0, group(b0, [depth.create_view(), views[0]]))
                    cp.dispatch_workgroups((hw + 7) // 8, (hh + 7) // 8, 1)
                    cp.end()
                    cp = enc.begin_compute_pass()
                    cp.set_pipeline(pn)
                    for level in range(1, len(expected)):
                        cp.set_bind_group(0, group(bn, [views[level - 1], views[level]]))
                        # Production ceil-sized dispatch against floor-sized mips
                        # also exercises the shader's out-of-bounds guard.
                        dw, dh = max(1, -(-hw >> level)), max(1, -(-hh >> level))
                        cp.dispatch_workgroups((dw + 7) // 8, (dh + 7) // 8, 1)
                    cp.end()
                    cp = enc.begin_compute_pass()
                    cp.set_pipeline(pq)
                    cp.set_bind_group(0, bq)
                    cp.set_bind_group(1, group(bempty, []))
                    cp.set_bind_group(2, group(bread, [hz.create_view()]))
                    cp.dispatch_workgroups(1)
                    cp.end()
                    queue.submit([enc.finish()])

                    for level, ref in enumerate(expected):
                        mh, mw = ref.shape
                        raw = queue.read_texture(dict(texture=hz, mip_level=level),
                            dict(offset=0, bytes_per_row=mw * 4, rows_per_image=mh), (mw, mh, 1))
                        actual = np.frombuffer(raw, np.float32).reshape(mh, mw)
                        np.testing.assert_array_equal(actual, ref, err_msg=f"{name}: mip {level}")
                    got = int(np.frombuffer(queue.read_buffer(answer), np.uint32)[0])
                    self.assertEqual(got, int(expected_occluded), "production occluded() result")
                finally:
                    for obj in reversed(resources):
                        obj.destroy()


if __name__ == "__main__":
    unittest.main()
