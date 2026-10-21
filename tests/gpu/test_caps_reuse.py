"""CPU-only cap reuse regression tests; no adapter, shader compilation or GPU work.

    python -m unittest discover -s tests/gpu -p test_caps_reuse.py -v

Run the real planner and binding/resource lifetime code against a recording device. Compare cached frames with an
uncached pack/upload path across mutable inputs; this checks bytes and draw/mask decisions, not rendered pixels.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from app.gpu import caps as C
from app.gpu.shading_uniforms import pack_shading_uniforms
from app.viewer.model import Look, ViewerModel
from app.viewer.renderer import FrameState, Settings


class Buffer:
    def __init__(self, size, label="", **kwargs):
        self.size, self.label = size, label
        self.data = bytearray(size)
        self.destroyed = False

    def destroy(self):
        self.destroyed = True


class Texture:
    def __init__(self, **kwargs):
        self.destroyed = False

    def create_view(self):
        return SimpleNamespace(texture=self)

    def destroy(self):
        self.destroyed = True


class Queue:
    def __init__(self):
        self.writes = []
        self.fail = False

    def write_buffer(self, buffer, offset, data):
        if buffer.destroyed:
            raise AssertionError("write to destroyed buffer")
        raw = bytes(data)
        if offset + len(raw) > buffer.size:
            raise AssertionError("write exceeds buffer")
        buffer.data[offset:offset + len(raw)] = raw
        if self.fail:
            self.fail = False
            raise RuntimeError("simulated failed upload")
        self.writes.append((buffer, offset, raw))


class Device:
    def __init__(self):
        self.queue = Queue()

    def create_buffer(self, **kwargs):
        return Buffer(**kwargs)

    def create_buffer_with_data(self, data, **kwargs):
        raw = bytes(data)
        b = Buffer(len(raw), **kwargs)
        b.data[:] = raw
        return b

    def create_texture(self, **kwargs):
        return Texture(**kwargs)

    def create_bind_group(self, **kwargs):
        return SimpleNamespace(**kwargs)

    def create_bind_group_layout(self, **kwargs):
        return SimpleNamespace(**kwargs)


class UncachedCaps(C.CapPasses):
    def _write_if_changed(self, name, buffer, data):
        self.device.queue.write_buffer(buffer, 0, data)


class Scene:
    _box = ViewerModel._box

    def __init__(self, n=3):
        self.parts = [SimpleNamespace(id=i + 1, item=i, look=Look(base=(0.2 + i / (n * 2), 0.4, 0.6)),
                                      local_min=np.full(3, -0.3), local_max=np.full(3, 0.3)) for i in range(n)]
        self.items = [SimpleNamespace(clip=True) for _ in self.parts]
        self.mats = {p.id: np.eye(4) for p in self.parts}
        self.bounds_min, self.bounds_max = np.full(3, -1.0), np.full(3, 1.0)
        count = 16 * 192
        page = SimpleNamespace(buffer=Buffer(n * count * 4, "geometry"), counts={"col": n * 64},
                               offsets_words=lambda: np.zeros(16, np.uint32),
                               index_byte_offset=0, index_bytes=n * count * 4)
        self.geom = SimpleNamespace(stage=0, pages=[page], page_of=np.zeros(n, np.int32),
                                    ranges=[[(i * count, count)] for i in range(n)],
                                    stream_base=np.zeros((n, 5), np.int64), vbase=np.arange(n, dtype=np.int64),
                                    const_tail=np.ones((n, 13), np.float32))
        self.geom.clusters = SimpleNamespace(level_range=np.arange(n).reshape(n, 1), uncullable=np.zeros(n, bool),
                                             r_ccount=np.full(n, 16), r_page=np.zeros(n, int),
                                             r_first=np.arange(n) * count, r_ntri=np.full(n, count // 3),
                                             r_cfirst=np.arange(n) * 16, cl_geom=np.zeros((n * 16, 8), np.float32))
        self.draws = list(self.parts)
        self.fs, self.settings = FrameState(), Settings()
        self.planes = np.array([(-1, 0, 0, 0), (0, -1, 0, 0.1), (0, 0, -1, 0.2)], np.float32)
        self.on, self.mode, self.size = (1, 0, 0), 0, (320, 240)
        self.camera = SimpleNamespace(ortho=True, near_far=lambda: (0.1, 20.0))
        self.view, self.proj = np.eye(4), np.eye(4)
        self.view[2, 3] = -3
        self.look = None

    def part_matrix(self, part):
        return self.mats[part.id]

    def plan(self, caps):
        return caps.plan(self, self.geom, self.draws, self.proj @ self.view, self.view, self.size,
                         self.fs, self.settings, (self.planes, self.on, self.mode), self.camera, look=self.look)


def snapshot(caps, plan):
    if plan is None:
        return None
    inputs = [bytes(caps._draw_buf.data[:plan.n_draws * C.CAPDRAW_BYTES]),
              bytes(caps._shade_buf.data[:plan.n_draws * caps.shade_stride]), bytes(caps._frame_ub.data)]
    mask = None
    if plan.mask is not None:
        m = plan.mask
        inputs.extend([bytes(caps._cc_ub.data), bytes(caps._mb["tab"].data[:m.table.nbytes]),
                       bytes(caps._mb["chk"].data[:m.chunks * 8]), bytes(caps._pg_buf.data[:len(m.pages) * caps.ubo_align])])
        mask = (m.table.tobytes(), m.pages, m.slots, m.chunks, m.pg_off)
    return ([(ci.item, ci.rect, ci.draws) for ci in plan.items], plan.n_draws, plan.size, plan.records,
            plan.ordinals, plan.parts, mask, inputs, caps.last_classes)


class ShadeReuseTests(unittest.TestCase):
    def test_in_place_inputs_signed_zero_nan_and_removed_fields(self):
        base = np.array([0.1, 0.2, 0.3], np.float32)
        values = {"u_base": base, "u_rough": np.float32(0.0), "u_clip_on": [1, 0, 0]}
        previous = C._pack_shade(values)
        self.assertIs(C._pack_shade(values, previous), previous)
        for value in (np.float32(-0.0), np.array([0x7FC00001], np.uint32).view(np.float32)[0],
                      np.array([0x7FC00002], np.uint32).view(np.float32)[0]):
            values["u_rough"] = value
            current = C._pack_shade(values, previous)
            self.assertNotEqual(current[1], previous[1])
            self.assertEqual(current[1], pack_shading_uniforms(values))
            self.assertIs(C._pack_shade(values, current), current)
            previous = current
        base[1] = 0.75
        values["u_clip_on"][1] = 1
        current = C._pack_shade(values, previous)
        self.assertNotEqual(current[1], previous[1])
        self.assertEqual(current[1], pack_shading_uniforms(values))
        del values["u_base"]
        self.assertEqual(C._pack_shade(values, current)[1], pack_shading_uniforms(values))

    def test_dtype_shape_and_validation_are_not_bypassed(self):
        values = {"u_base": np.ones(3, np.float32)}
        previous = C._pack_shade(values)
        values["u_base"] = np.ones(3, np.float64)
        self.assertNotEqual(C._pack_shade(values, previous)[0], previous[0])
        values["u_base"] = np.ones((3, 1), np.float32)
        self.assertNotEqual(C._pack_shade(values, previous)[0], previous[0])
        values["u_base"] = np.ones(2, np.float32)
        with self.assertRaises(ValueError):
            C._pack_shade(values, previous)
        with self.assertRaises(KeyError):
            C._pack_shade({"unknown_uniform": 1})
        ignored = {"u_rough": "0.5", "u_tex": object()}
        self.assertEqual(C._pack_shade(ignored), (None, pack_shading_uniforms(ignored)))


class CapReuseTests(unittest.TestCase):
    def setUp(self):
        self.scene = Scene()
        self.caps, self.reference = C.CapPasses(Device()), UncachedCaps(Device())
        for caps in (self.caps, self.reference):
            caps.classify, caps.compact, caps.min_density = True, True, 0

    def same(self):
        plan = self.scene.plan(self.caps)
        with mock.patch.object(C, "_pack_shade", lambda values, previous=None: (None, pack_shading_uniforms(values))):
            reference = self.scene.plan(self.reference)
        self.assertEqual(snapshot(self.caps, plan), snapshot(self.reference, reference))
        return plan

    def test_steady_frame_skips_packing_and_five_uploads_but_not_dispatches(self):
        first = self.same()
        self.assertIsNotNone(first.mask)
        self.caps.device.queue.writes.clear()
        with mock.patch.object(C, "pack_shading_uniforms", wraps=pack_shading_uniforms) as pack:
            second = self.scene.plan(self.caps)
        self.assertEqual(pack.call_count, 0)
        self.assertTrue(all(a is b for a, b in zip(first.records, second.records)))
        self.assertEqual([b.label for b, _, _ in self.caps.device.queue.writes], ["cap_frame", "cap_cull"])
        self.assertEqual(snapshot(self.caps, second), snapshot(self.reference, first))
        self.caps._pipe = lambda key: key         # command recording only; no shader compilation
        for plan in (first, second):
            enc = mock.MagicMock()
            self.caps.encode_gather(enc, plan)
            self.assertEqual(enc.begin_compute_pass.return_value.dispatch_workgroups.call_count, 3)
            self.assertEqual(enc.begin_render_pass.call_count, 2 * len(plan.items))

    def test_camera_resize_clip_modes_and_classification_stay_live(self):
        first = self.same()
        self.scene.view[0, 3] = 0.2
        moved = self.same()
        self.assertNotEqual(first.items[0].rect, moved.items[0].rect)
        old_targets = list(self.caps.t.values())
        self.scene.size = (640, 480)
        self.same()
        self.assertTrue(all(t.destroyed for t in old_targets))
        self.scene.proj[1, 1] = 1.5
        self.scene.camera.ortho = False
        self.scene.camera.near_far = lambda: (0.3, 40.0)
        self.same()
        for mode in (0, 1):
            for on in ((1, 1, 0), (1, 1, 1)):
                self.scene.mode, self.scene.on = mode, on
                self.scene.planes[:, 3] += 0.01
                self.same()
        self.scene.on = (0, 0, 0)
        self.assertIsNone(self.same())
        self.assertEqual(self.caps._shade_records, {})
        self.scene.on = (1, 0, 0)
        self.same()
        self.scene.camera.ortho = True
        self.scene.mats[2][0, 3] = 1.0
        self.assertLess(self.same().n_draws, first.n_draws)
        for cap in (self.caps, self.reference):
            cap.classify = False
        self.same()

    def test_materials_selection_hover_and_mutable_overrides(self):
        self.same()
        self.scene.fs.selected = {0, 2}
        self.scene.fs.hovered = 1
        self.scene.settings.highlight = (0.2, 0.3, 0.4)
        self.scene.settings.hover_highlight = (0.5, 0.6, 0.7)
        self.same()
        override = np.array([0.6, 0.2, 0.1], np.float32)
        self.scene.fs.override[0] = override
        self.same()
        override[0] = 0.8
        self.same()
        self.scene.fs.override.clear()
        self.scene.fs.colours = np.full((3, 3), 0.5)
        self.same()
        self.scene.fs.colours[1, 2] = 0.7
        self.same()
        self.scene.fs.colours = None
        look = self.scene.parts[0].look
        look.alpha, look.rough, look.metal, look.sss = 0.6, 0.7, 0.8, 0.1
        look.use_vcol, look.texture, look.alpha_cut = True, 0, 0.3
        look.detail = np.array([0.1, 0.2, 0.3, 0.4], np.float32)
        look.stripe = dict(period=0.1, threshold=0.4, a_band_colour=[0.2, 0.3, 0.4], i_band_colour=[0.4, 0.3, 0.2])
        look.mottle = dict(scale=2.0, from_min=0.2, from_max=0.8, colour_a=[0.1, 0.2, 0.3], colour_b=[0.3, 0.2, 0.1])
        self.same()
        look.detail[1] = 0.6
        look.stripe["a_band_colour"][0] = 0.7
        look.mottle["colour_b"][2] = 0.8
        self.scene.fs.opaque_materials = True
        self.same()
        look.stripe = look.mottle = look.detail = None
        self.same()

    def test_transforms_geometry_draw_order_and_custom_look_are_live(self):
        self.same()
        self.scene.mats[1][0, 0] = -1
        self.scene.mats[2][1, 3] = 0.1
        plan = self.same()
        self.assertTrue(plan.items[0].draws[0][5])
        g = self.scene.geom
        g.const_tail[0, C.COL_CONST] = (0.2, 0.3, 0.4, 0.5)
        g.stream_base[1, C.COL_STREAM] = -1
        g.vbase[2] = 16
        self.same()
        self.scene.parts[0].local_min[0] -= 0.1
        self.scene.parts[1].has_morph = True
        g.clusters.uncullable[1] = True
        self.scene.fs.anim_frame = np.ones((2, 3, 4), np.float32)
        g.ranges[1][0] = (32, 96)          # changed dynamic draw cannot reuse its old mask entry
        self.assertEqual(len(self.same().mask.table), 2)
        self.scene.draws.reverse()
        self.same()
        for stage in (1, 2, 0):
            g.stage = stage
            self.same()
        del g.pages[0].counts["col"]
        self.same()
        custom = {"u_base": np.array([0.5, 0.4, 0.3], np.float32), "u_weight": 0.9}
        self.scene.look = lambda p: custom
        self.same()
        custom["u_base"][1] = 0.8
        custom["u_clip_mode"] = 1        # custom callback can override even the base clip uniforms
        self.same()
        del custom["u_base"]
        self.same()

    def test_model_replacement_growth_release_and_buffer_recreation(self):
        self.same()
        old_draw, old_shade = self.caps._draw_buf, self.caps._shade_buf
        self.scene = Scene(20)
        self.same()
        self.assertTrue(old_draw.destroyed and old_shade.destroyed)
        self.assertEqual(len(self.caps._shade_records), 20)
        self.scene = Scene(1)
        self.same()
        self.assertEqual(len(self.caps._shade_records), 1)
        # Grow draw/shade storage without changing the next frame's input bytes.
        self.caps._grow(self.caps._draw_cap + 1)
        self.caps.device.queue.writes.clear()
        self.same()
        self.assertEqual([b.label for b, _, _ in self.caps.device.queue.writes],
                         ["cap_draws", "cap_shade", "cap_frame", "cap_cull"])
        self.assertIs(self.caps._bg0.entries[1]["resource"]["buffer"], self.caps._draw_buf)
        self.assertIs(self.caps._bg_su.entries[0]["resource"]["buffer"], self.caps._shade_buf)
        # Recreate metadata buffers at identical content and capacity; identity must force fresh writes and bindings.
        caps = self.caps
        caps._mb["tab"].destroy()
        del caps._mb["tab"]
        caps._mb["chk"].destroy()
        del caps._mb["chk"]
        caps._pg_buf.destroy()
        caps._pg_buf = Buffer(16, "cap_cull_pg")  # force _plan_masks' page-buffer growth path
        self.scene.geom.pages[0].buffer = Buffer(16384, "replacement_geometry")
        caps.device.queue.writes.clear()
        plan = self.same()
        labels = [b.label for b, _, _ in caps.device.queue.writes]
        for name in ("cap_tab", "cap_chk", "cap_cull_pg"):
            self.assertIn(name, labels)
        self.assertIs(plan.pages[0][0].entries[0]["resource"]["buffer"], self.scene.geom.pages[0].buffer)
        self.assertIs(plan.mask.bgs[0].entries[1]["resource"]["buffer"], caps._mb["tab"])
        self.assertIs(caps._bg_pg.entries[0]["resource"]["buffer"], caps._pg_buf)
        caps.release()
        self.assertEqual((caps._uploads, caps._shade_records, caps._index_of), ({}, {}, (None, None)))
        caps.device.queue.writes.clear()
        self.same()
        self.assertEqual(len(caps.device.queue.writes), 7)
        self.assertEqual(set(caps._uploads), {"draw", "shade", "tab", "chk", "pg"})

    def test_mask_modes_and_diagnostic_cull_uniform_rewrite(self):
        self.same()
        original = bytes(self.caps._cc_ub.data)
        self.caps.device.queue.write_buffer(self.caps._cc_ub, 48, bytes(16))
        self.same()
        self.assertEqual(bytes(self.caps._cc_ub.data), original)
        for attribute, value in (("compact", False), ("compact", True), ("min_density", 1e6),
                                 ("min_density", 0), ("mask_budget", 16 * 192 * 8), ("mask_budget", C.MASK_BUDGET)):
            for cap in (self.caps, self.reference):
                setattr(cap, attribute, value)
            self.same()

    def test_upload_failure_invalidates_old_bytes_and_new_buffer_is_written(self):
        caps = self.caps
        b = Buffer(16, "test")
        raw = bytearray(b"abcd")
        caps._write_if_changed("draw", b, raw)
        raw[0] = ord("z")
        caps._write_if_changed("draw", b, raw)
        self.assertEqual(bytes(b.data[:4]), b"zbcd")
        caps.device.queue.fail = True
        with self.assertRaisesRegex(RuntimeError, "failed upload"):
            caps._write_if_changed("draw", b, b"fail")
        caps._write_if_changed("draw", b, raw)
        self.assertEqual(bytes(b.data[:4]), b"zbcd")
        b2 = Buffer(16, "test")
        caps._write_if_changed("draw", b2, raw)
        self.assertEqual(bytes(b2.data[:4]), b"zbcd")
        before = len(caps.device.queue.writes)
        caps._write_if_changed("draw", b2, raw)
        self.assertEqual(len(caps.device.queue.writes), before)


if __name__ == "__main__":
    unittest.main()
