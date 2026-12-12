"""CPU-only contracts for cap planning and the pinned wgpu descriptor cache."""
from contextlib import ExitStack
from functools import wraps
import gc
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import wgpu

from app.gpu import caps
from app.gpu.shading_uniforms import pack_shading_uniforms
from app.viewer.model import ViewerModel
from app.viewer.renderer import Renderer
from tests.gpu.test_caps_reuse import Device, Scene, snapshot


class NodeScene(Scene, ViewerModel):
    part_matrix = ViewerModel.part_matrix

    def __init__(self):
        ViewerModel.__init__(self)
        Scene.__init__(self, 16)
        self.node_world = [np.eye(4), np.eye(4)]
        for i, p in enumerate(self.parts):
            p.node = i // 8


class CapInputs(unittest.TestCase):
    def test_node_sharing_preserves_per_item_offsets_and_live_matrices(self):
        scene = NodeScene()
        c = caps.CapPasses(Device())
        reference = caps.CapPasses(Device())
        # Wrapping the part transform disables sharing, also for the repeated nodes.
        def compare():
            plan = scene.plan(c)
            with patch.object(scene, "part_matrix", wraps=scene.part_matrix):
                other = scene.plan(reference)
            self.assertEqual(snapshot(c, plan), snapshot(reference, other))
            return plan

        self.assertEqual(compare().n_draws, 16)
        scene.node_world[1][0, 0] = -1
        scene.node_offsets[1] = np.array([.03, .07, .11])
        self.assertEqual([ci.draws[0][5] for ci in compare().items], [False]*8 + [True]*8)
        scene.item_offsets = np.zeros((16, 3))
        scene.item_offsets[1::2, 0] = .8
        self.assertEqual(compare().parts, list(range(0, 16, 2)))
        scene.node_offsets[1][0] = -.9
        self.assertEqual(compare().parts, [0, 2, 4, 6, 9, 11, 13, 15])
        scene.item_offsets = None
        scene.node_offsets.clear()
        scene.root[0, 0] = -1
        scene.draws.reverse()
        self.assertEqual(compare().parts, list(reversed(range(16))))
        with patch.object(scene, "node_matrix", wraps=scene.node_matrix) as custom:
            scene.plan(c)
            self.assertEqual(custom.call_count, 16)

    def test_material_hits_and_mutations_match_fresh_full_uniform_bytes(self):
        scene = Scene(10)
        c = caps.CapPasses(Device())
        lk = scene.parts[0].look
        scene.parts[1].look = lk
        lk.detail = (.25, 2., .5, 0.)
        lk.use_vcol = True

        def check():
            plan = scene.plan(c)
            for pi, record in zip(plan.parts, plan.records):
                p = scene.parts[pi]
                values = {}
                Renderer._clip_uniforms(values.__setitem__, (scene.planes, scene.on, scene.mode))
                values.update(caps.look_uniforms(p, scene.fs) if scene.look is None else scene.look(p))
                flip = int(np.linalg.det(scene.part_matrix(p)[:3, :3]) < 0)
                values.update(u_noclip=0, u_batched=0, u_flip=flip, u_weight=0.)
                self.assertEqual(record, pack_shading_uniforms(values))
            return plan.records

        before = check()
        with patch.object(caps, "look_uniforms", side_effect=AssertionError("unchanged look")):
            self.assertIs(scene.plan(c).records[0], before[0])
            scene.planes[0, 3] = .04
            scene.plan(c)
        check()
        lk.metal = -0.
        changed = check()
        lk.metal = 0.
        self.assertNotEqual(changed[0], check()[0])
        scene.mats[1][1, 1] = -1
        scene.fs.opaque_materials = True
        lk.alpha = .7
        check()
        scene.fs.opaque_materials = False
        scene.fs.override[0] = np.array([.11, .22, .33])
        check()
        scene.fs.override[0][2] = .5
        check()
        scene.fs.override.clear()
        check()
        scene.fs.colours = np.full((10, 3), .18)
        check()
        scene.fs.colours[0, 1] = .88
        check()
        scene.fs.colours = None
        lk.base = np.array(lk.base)
        lk.detail = list(lk.detail)
        check()
        lk.base[2] = .9
        lk.detail[1] = 15.
        check()
        lk.base = tuple(lk.base.tolist())
        lk.detail = tuple(lk.detail)
        check()
        scene.look = lambda p: {"u_base": lk.base, "u_clip_mode": 1}
        check()
        scene.look = None
        check()


@unittest.skipUnless(getattr(wgpu, "__version__", None) == "0.32.0", "pinned native encoder only")
class NativeGatherInputs(unittest.TestCase):
    def test_same_native_descriptors_as_public_path_including_after_gc(self):
        # No device, no adapter. Stop at the error-checked native boundary and inspect
        # only CFFI values allocated by the actual Python encoder.
        from wgpu.backends.wgpu_native import _api as api
        enc = api.GPUCommandEncoder("", None, None)
        captured = []

        def record(_encoder, d):
            self.assertFalse(d.nextInChain or d.timestampWrites or d.occlusionQuerySet or d.label.length)
            colours = bytes(api.ffi.buffer(d.colorAttachments, d.colorAttachmentCount *
                                           api.ffi.sizeof("WGPURenderPassColorAttachment"))) if d.colorAttachmentCount else b""
            captured.append((colours, bytes(api.ffi.buffer(d.depthStencilAttachment))))

        with ExitStack() as stack:
            stack.enter_context(patch.object(api.libf, "wgpuCommandEncoderBeginRenderPass", record))
            views = {}
            for i, (key, fmt) in enumerate((*caps.CAP_TARGETS, ("key", "depth32float"), ("parity", "depth32float"))):
                view = api.GPUTextureView("", None, None, SimpleNamespace(format=fmt), (32, 24, 1))
                # Give each attachment a different opaque handle. Restore None before destruction.
                stack.enter_context(patch.object(view, "_internal", api.ffi.cast("WGPUTextureView", 100 + i)))
                views[key] = view
            begin = caps._native_gather_begin(enc, views)
            self.assertIsNotNone(begin)
            cases = [(True, True), (False, True), (True, False), (False, False)]
            with patch.object(enc, "_create_render_pass_color_attachment",
                              wraps=enc._create_render_pass_color_attachment) as convert:
                for parity, clear in cases:
                    begin(parity, clear)
                gc.collect()
                for parity, clear in cases:
                    begin(parity, clear)
                self.assertEqual(convert.call_count, 8)
            for parity, clear in cases:
                colours, depth = caps._gather_attachments(views, parity, clear)
                enc.begin_render_pass(color_attachments=colours, depth_stencil_attachment=depth)
            self.assertEqual(len(set(captured[-4:])), 4)
            self.assertEqual(captured[:8], captured[-4:] * 2)
            with patch.object(wgpu, "__version__", "other"):
                self.assertIsNone(caps._native_gather_begin(enc, views))

            @wraps(enc.begin_render_pass)
            def instrumented(**kwargs):
                raise AssertionError("should not start a pass")

            with patch.object(enc, "begin_render_pass", instrumented):
                self.assertIsNone(caps._native_gather_begin(enc, views))

    def test_timestamps_use_public_encoder_even_with_many_overlaps(self):
        from unittest.mock import MagicMock
        c = caps.CapPasses(Device())
        c.compact = False
        c._pipe = lambda key: key
        enc = MagicMock()
        plan = Scene(10).plan(c)
        with patch.object(caps, "_native_gather_begin", side_effect=AssertionError("profiling")):
            c.encode_gather(enc, plan, (object(), 14, 15))
        desc = [call.kwargs for call in enc.begin_render_pass.call_args_list]
        self.assertEqual(len(desc), 20)
        self.assertEqual(desc[0]["timestamp_writes"]["beginning_of_pass_write_index"], 14)
        self.assertEqual(desc[-1]["timestamp_writes"]["end_of_pass_write_index"], 15)
        self.assertTrue(all("timestamp_writes" not in d for d in desc[1:-1]))


if __name__ == "__main__":
    unittest.main()
