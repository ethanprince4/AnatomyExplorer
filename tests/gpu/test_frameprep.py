"""Frame preparation contracts. The array tests never create a GPU device."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from app.gpu import cutclass, drawtable as dt
from app.gpu.renderer import DRAW_SELECTED, WgpuRenderer
from app.viewer.camera import OrbitCamera
from app.viewer.model import Look, ViewerModel
from app.viewer.renderer import FrameState, Settings


def scene(n=12, model_type=ViewerModel):
    rng = np.random.default_rng(865)
    m = model_type()
    m.items = [SimpleNamespace(clip=i % 3 != 0) for i in range(6)]
    m.parts = [SimpleNamespace(id=i+1, item=i % 6, node=i % 5, visible=True, role="", look=Look(),
                               local_radius=float(rng.random()), local_centre=rng.normal(size=3).astype(np.float32),
                               local_min=np.full(3, -1.0), local_max=np.ones(3)) for i in range(n)]
    m.node_world = [np.eye(4) for _ in range(4)]
    for mat in m.node_world:
        mat[:3] = rng.normal(size=(3, 4))
    m.root[:3] = rng.normal(size=(3, 4))
    m.node_weights = {0: 0.15, 1: 0.2}
    geom = SimpleNamespace(page_of=np.zeros(n, np.int32), anim_base=np.full(n, -1),
                           ranges=[[(3*i, 3), (3*n + 3*i, 3)] for i in range(n)],
                           gl_keys=[[i, 2*n - i] for i in range(n)], stream_base=np.full((n, 5), -1, np.int64),
                           vbase=np.arange(n), const_tail=rng.normal(size=(n, 13)).astype(np.float32))
    r = WgpuRenderer.__new__(WgpuRenderer)
    r.model, r.geom = m, geom
    r._ps = dt.PartStatics(m.parts, geom)
    r._lod = (np.arange(n), [p.id for p in m.parts], np.ones((n, 1)))
    r._level = {}
    r._xf = {}
    r._rest = r._xf_key = r._xa = r._rec = r._rec_key = r._draws = None
    r._item_state = r._item_inputs = r._visible_cache = r._table_inputs = r._oit_inputs = None
    r._unbatched = False
    r._look_keys = {p.id: "common" for p in m.parts}
    r._look_idx, r._look_tex, r._look_bytes, r._look_feat, r._tex_slots = {}, {}, [], [], []
    r._look_tex_arr = None
    r._sg_template = r._rig_cache = r._sg_runs = None
    r._cut_boxes = None
    r._cut_cache = None, None, None
    r._fake = SimpleNamespace()
    r._oit_base = dt.oit_base(m.parts, geom)
    r._fs = FrameState()
    r.prim_bits_max = 20
    r._refresh_transforms(m)
    return r


class FrameArrays(unittest.TestCase):
    def check_transforms(self, r):
        m = r.model
        r._refresh_transforms(m)
        parts = m.parts
        for indices in (np.arange(1, len(parts), 2), np.arange(len(parts))):
            xa = r._part_xf(indices)
            for i in indices:
                p = parts[i]
                M = m.part_matrix(p)
                centre, radius = m.part_sphere(p)
                self.assertEqual(r._spheres[0][i].tobytes(), centre.tobytes())
                self.assertEqual(r._spheres[1][i], radius)
                self.assertEqual(r._scales[i], np.linalg.norm(M[:3, :3], axis=0).max())
                self.assertEqual(xa["M"][i].tobytes(), M.tobytes())
                ref = np.zeros(28, np.float32)
                ref[:16] = M.T.reshape(-1)
                ref[16:].reshape(3, 4)[:, :3] = np.linalg.inv(M[:3, :3])
                self.assertEqual(xa["row"][i].tobytes(), ref.tobytes())
                self.assertEqual(xa["flip"][i], int(np.linalg.det(M[:3, :3]) < 0))
                self.assertEqual(xa["noclip"][i], int(not m.items[p.item].clip))
                self.assertEqual(xa["weight"][i], m.node_weights.get(p.node, 0.0))

    def test_batched_matches_scalar_even_after_mutating_live_state(self):
        r = scene()
        m = r.model
        self.check_transforms(r)
        rest = r._rest
        self.assertIsNotNone(rest)
        m.node_offsets = {45: np.zeros(3)}
        self.check_transforms(r)
        m.node_offsets[1] = np.array((0.3, 0.1, -0.4))
        m.item_offsets = np.zeros((6, 3))
        m.item_offsets[1] = (0.1, 0.4, -1)
        self.check_transforms(r)
        m.node_offsets[1][2] = -0.3
        m.item_offsets[2, 2] = 0.5
        m.items[1].clip = False
        m.node_weights[1] = 0.33
        self.check_transforms(r)
        self.assertIs(rest, r._rest)
        m.node_world[0][0, 1] += 0.02
        self.check_transforms(r)
        self.assertIsNot(rest, r._rest)
        m.root[1, :3] *= -1.0
        self.check_transforms(r)

    def test_custom_transforms_and_hidden_singular_part(self):
        class Custom(ViewerModel):
            def part_matrix(self, p):
                M = super().part_matrix(p).copy()
                M[2, 3] += p.id * 0.1
                return M
        r = scene(model_type=Custom)
        self.assertIsNone(r._rest)
        self.check_transforms(r)
        r = scene()
        r.model.node_world[0][:3] = 0
        r._refresh_transforms(r.model)
        r._part_xf(np.array([1, 2]))
        self.assertFalse(r._rest.have[0])

    def test_part_table_layout_matches_scalar_and_missing_page(self):
        r = scene()
        g = r.geom
        g.page_of[2] = -1
        g.stream_base[3, 3] = 1234
        g.anim_base[3] = 100
        r._make_ptab()
        want = np.zeros((len(r.model.parts), 20), np.uint32)
        for i, page in enumerate(g.page_of):
            if page >= 0:
                want[i, :5] = g.stream_base[i].astype(np.int32).view(np.uint32)
                want[i, 5] = g.vbase[i]
                want[i, 6:19] = g.const_tail[i].view(np.uint32)
                want[i, 19] = np.int32(g.anim_base[i]).view(np.uint32)
        self.assertEqual(r._ptab_words.tobytes(), want.tobytes())

    def test_pre_sort_cache_keeps_commands_but_updates_live_selected_and_moved_rows(self):
        r, s = scene(), Settings()
        indices = np.arange(12)
        fs = FrameState(selected={1})
        table, entries, _ = r._build_table(indices, s, fs)
        with patch.object(dt, "order_draws", side_effect=AssertionError("sorted twice")):
            self.assertIs(r._build_table(indices.copy(), s, fs)[0], table)
            fs.hovered = 1
            self.assertIs(r._build_table(indices, s, fs)[0], table)
        fs.selected.add(0)
        selected, commands, _ = r._build_table(indices, s, fs)
        self.assertIsNot(selected, table)
        self.assertIs(commands, entries)
        self.assertTrue(selected.view(np.uint32)[1, 34] & DRAW_SELECTED)
        self.assertFalse(table.view(np.uint32)[1, 34] & DRAW_SELECTED)
        fp, _ = r._frame_parts(entries)
        r.model.item_offsets = np.ones((6, 3))
        r._refresh_transforms(r.model)
        with patch.object(r, "_look_index", side_effect=AssertionError("translated look rebuilt")):
            moved, commands, _ = r._build_table(indices, s, fs)
        self.assertIs(commands, entries)
        self.assertNotEqual(moved.tobytes(), selected.tobytes())
        self.assertIsNot(fp, r._frame_parts(entries)[0])
        self.assertFalse(np.array_equal(fp.matrix, r._frame_parts(entries)[0].matrix))
        r._level_arr[2] = 1
        _, changed, _ = r._build_table(indices, s, fs)
        self.assertIsNot(changed, entries)
        self.assertEqual(changed[-1][1:4], (2, 1, 42))
        indices[2] = 4
        self.assertNotIn(2, [e[1] for e in r._build_table(indices, s, fs)[1]])
        r.prim_bits_max = 12
        self.assertEqual(r._build_table(indices, s, fs)[-1], 12)
        s.tissue = 0.4
        before = r._draws.table
        self.assertIsNot(r._build_table(indices, s, fs)[0], before)

    def test_translucency_visibility_and_item_mutations(self):
        r, fs, s = scene(), FrameState(), Settings()
        m = r.model
        m.parts[0].visible = m.parts[6].visible = False
        _, vis, ghost, alpha = r._state(fs)
        self.assertFalse(vis[0])
        m.parts[6].visible = True
        self.assertTrue(r._state(fs)[1][0])
        r._spheres = np.zeros((12, 3)), np.ones(12)
        vp = np.eye(4)
        def visible():
            return r._visible_idx(vp, vis, ghost, alpha, fs)
        def oit():
            return r._oit_frame(visible()[1], s, fs, ghost, alpha)
        self.assertEqual(len(visible()[0]), 10)
        vis[0] = ghost[1] = True
        self.assertEqual(visible()[1].tolist(), [1, 7])
        first = oit()
        with patch.object(dt, "order_draws", side_effect=AssertionError("sorted twice")):
            self.assertIs(first, oit())
        alpha[1] = .25
        self.assertEqual(oit()["rows"][0, 55], .25)
        s.ghost_alpha = .375
        self.assertEqual(oit()["rows"][0, 54], .375)
        fs.opaque_materials = True
        self.assertNotEqual(first["look"][0], oit()["look"][0])
        ghost[1] = False
        self.assertEqual(oit()["rows"][0, 53], 0)
        alpha[1] = 1
        self.assertFalse(len(visible()[1]))
        vp[0, 3] = 10
        self.assertFalse(len(visible()[0]))
        uploads = []
        r.items_tex = object()
        r.queue = SimpleNamespace(write_texture=lambda dst, a, *args: uploads.append(a))
        fs.colours = np.zeros((6, 3))
        fs.override[3] = [0.25, 0.5, 1]
        for _ in range(2):
            r._upload_item_state(fs, s, ghost, alpha)
        self.assertEqual(len(uploads), 1)
        fs.colours[1, 0] = .5
        fs.override[3][0] = .75
        r._upload_item_state(fs, s, ghost, alpha)
        self.assertEqual((uploads[-1][1, 1, 0], uploads[-1][1, 3, 0]), (.5, .75))

    def test_shade_template_is_canonical_after_each_change(self):
        from app.gpu.renderer import _GL, _Rec, pack_shading_uniforms
        r, s = scene(), Settings()
        r.env_sh = np.arange(27, dtype=np.float32).reshape(9, 3)
        r.rig = [dict(azimuth_deg=10, elevation_deg=-20, colour=[1, 1, 1], energy=5.0)]
        planes, on, size = np.zeros((3, 4), np.float32), [0, 0, 0], (192, 128)
        class Custom(OrbitCamera):
            def basis(self):
                a, b, c = super().basis()
                return a, b, -c
        for cam in (OrbitCamera(), Custom()):
            for k in range(10):
                cam.yaw += .03
                cam.target[1] += .01
                if k == 2:
                    r.rig[0]["colour"][0] *= .37
                    s.light_scale *= .5
                if k == 3:
                    planes[0, 3] += .05
                    on[0] = 1
                if k == 4:
                    r.env_sh[1, 0] += .25
                    cam.ortho = True
                if k == 5:
                    s.ao, s.ao_direct, s.bounce = False, .12, .7
                if k == 6:
                    size, s.env_spec, s.env_diffuse = (112, 80), 0.0, .3
                V, campos = cam.view_matrix(), cam.position()
                lights, clip = r._lights(V, s), (planes, on, 1)
                rec = _Rec()
                _GL._light_uniforms(r._gl_fake(), rec, V, campos, lights, s, size, cam)
                _GL._clip_uniforms(rec, clip)
                self.assertEqual(r._global_uniforms(V, campos, lights, s, size, cam, clip), pack_shading_uniforms(rec))

    def test_dedicated_uniform_writes_are_independent_and_retried(self):
        r, writes = scene(), []
        r._frame_bytes = r._shade_bytes = r._final_size = None
        r._frame_ub, r._sg, r._final_ub = "frame", "shade", "dims"
        r.queue = SimpleNamespace(write_buffer=lambda b, o, d: writes.append(b))
        f, sg, dims = np.zeros(60, np.float32), bytes(16), (80, 50, 160, 100)
        r._upload_uniforms(f, sg, dims)
        r._upload_uniforms(f.copy(), sg, dims)
        f[0] = .25
        r._upload_uniforms(f, sg, dims)
        self.assertEqual(writes, ["frame", "shade", "dims", "frame"])
        with patch.object(r.queue, "write_buffer", side_effect=RuntimeError("write failed")):
            with self.assertRaisesRegex(RuntimeError, "write failed"):
                r._upload_uniforms(f, b"x" * 16, dims)
        r._upload_uniforms(f, b"x" * 16, dims)
        self.assertEqual(writes[-1], "shade")

    def test_cut_bundle_respects_classes_and_replays_only_equal_runs(self):
        from tests.gpu.test_visibility_bundles import Commands
        r = scene(24)
        r._vis_bundle, r.render_bundles, r._cmp, r.id_format = None, True, 0, "r32uint"
        r.device = SimpleNamespace(create_render_bundle_encoder=lambda **kw: Commands())
        r.geom.pages = [SimpleNamespace(buffer=object(), index_byte_offset=0, index_bytes=300)]
        r._vis_page_bg, r._bg0_vis = [object()], object()
        pipes = [object(), object()]
        r._vis_pipe = lambda samples, clip: pipes[clip]
        entries = r._build_table(np.arange(24), Settings(), r._fs)[1]
        cls = {i: (cutclass.KEPT, cutclass.REMOVED, cutclass.STRADDLE)[i % 3] for i in range(24)}
        def draw():
            rp = Commands()
            r._draw_plain_visibility(rp, entries, 4, True, cls.copy())
            return rp.commands
        direct = draw()
        self.assertEqual([a[-1] for op, a in direct if op == "draw_indexed"], [i+1 for i in range(24) if i % 3 != 1])
        self.assertEqual(draw()[0][0], "execute_bundles")
        self.assertEqual(tuple(direct), r._vis_bundle[1])
        cls[2] = cutclass.REMOVED
        self.assertNotIn(3, [a[-1] for op, a in draw() if op == "draw_indexed"])
        self.assertIsNone(r._vis_bundle[1])
        self.assertEqual(draw()[0][0], "execute_bundles")
        pipes[0] = object()
        self.assertNotEqual(draw()[0][0], "execute_bundles")
