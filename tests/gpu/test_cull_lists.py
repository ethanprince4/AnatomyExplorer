"""Exercise the culler's live GPU lists, including equal-depth draw order."""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _parts(parts, level=0):
    from app.gpu.cull import FrameParts
    ids = np.asarray(parts, dtype=np.int64)
    return FrameParts(ids, np.full(len(ids), level), np.repeat(np.eye(4)[None], len(ids), axis=0),
                      ids % 2 == 0, np.zeros(len(ids)))


def _tied_model():
    """Four identical triangles repeated across workgroup boundaries, with a very short LOD."""
    from app.viewer.model import Look
    from app.viewer import lod
    vertices = np.zeros((12, 19), np.float32)
    vertices[:, :3] = np.tile([[-.8, -.8, 0], [.8, -.8, 0], [0, .8, 0]], (4, 1))
    vertices[:, 5] = 1
    parts, indices, levels = [], [], {}
    n = 64 * 65 + 1
    for i in range(4):
        tri = np.arange(3 * i, 3 * i + 3, dtype=np.uint32)
        parts.append(SimpleNamespace(id=i + 1, name=str(i), first=i * 3 * n, count=3 * n, vertex_base=3 * i,
                                     vertex_count=3, item=i, material_name="m", look=Look()))
        indices.append(np.tile(tri, n))
        levels[i + 1] = SimpleNamespace(indices=[tri] * lod.LEVELS)
    return SimpleNamespace(parts=parts, indices=np.concatenate(indices), vertices=vertices, lod=levels,
                           anim_vertices=None)


class CullerInputs(unittest.TestCase):
    @patch.dict(os.environ, ANATOMY_CULL_ORDER="auto")
    def test_cached_camera_order_retains_float64_and_active_lod(self):
        from app.gpu.cull import ClusterCuller
        c = object.__new__(ClusterCuller)
        c.P, c.R, c.G = 2, 3, 1
        c.gpu = SimpleNamespace(adapter_type="IntegratedGPU")
        c.cd = SimpleNamespace(uncullable=np.zeros(2, bool), r_page=np.zeros(3, int),
                               level_range=np.array([[0, 2], [1, 1]]))
        c.part_ord = np.arange(2)
        c._order_m = np.array([[1., 0., 0.], [-1., 0., 0.], [0., 0., 0.]])
        fp = _parts([0, 1])
        fp.matrix[:, 2, 0] = [1 + 2.**-35, 1]
        # The uploaded float32 matrices tie. Automatic page order must still use
        # the small negative float64 score, including when the parts key hits.
        c._frame_inputs(fp)
        view = np.eye(4)
        self.assertEqual(c.order_flags(view, fp, c._order_inputs), [1, 0, 0])
        view[2, 2] = -1
        self.assertEqual(c.order_flags(view, fp, c._order_inputs), [0, 0, 0])
        fp.level[0] = 1
        c._frame_inputs(fp)
        self.assertEqual(c.order_flags(view, fp, c._order_inputs), [1, 0, 0])
        self.assertEqual(c.order_flags(view, fp, c._order_inputs), c.order_flags(view, fp))

    def test_budget_obeys_device_limits_and_primitive_index(self):
        from app.gpu.cull import ClusterCuller
        c = object.__new__(ClusterCuller)
        c.geom = SimpleNamespace(pages=[SimpleNamespace(parts=[0], nverts=3)])
        c.cd_page_clusters = c.cap = np.array([7])
        c.gpu = SimpleNamespace(prim_index=True, features=set(), limits={})
        for binding, size, budget, expected in ((768, 4096, 448, 1), (4096, 1535, 448, 1),
                                               (4096, 4096, 63, 0), (4096, 4096, 128, 2)):
            c.gpu.limits = {"max-storage-buffer-binding-size": binding, "max-buffer-size": size}
            c.requested_budget = budget
            c._page_info(1)
            self.assertEqual(c.index_slots, expected)
            self.assertEqual(c.pull_pages, (0,))
        c.gpu.prim_index = False
        c._page_info(1)
        self.assertEqual(c.index_slots, 0)
        self.assertEqual(c.indexed_pages, ())
        self.assertEqual(c.pull_pages, (0,))


class CullerLists(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from app.gpu.device import GpuUnavailable, get_gpu
            import wgpu
        except ImportError as exc:
            raise unittest.SkipTest(str(exc))
        try:
            cls.gpu = get_gpu()
        except GpuUnavailable as exc:
            raise unittest.SkipTest(str(exc))
        cls.wgpu = wgpu

    def _targets(self, size):
        usage = self.wgpu.TextureUsage
        views = []
        for fmt in ("r32uint", "depth32float"):
            t = self.gpu.device.create_texture(size=(*size, 1), format=fmt,
                                               usage=usage.RENDER_ATTACHMENT | usage.TEXTURE_BINDING | usage.COPY_SRC)
            self.addCleanup(t.destroy)
            views.append(t.create_view())
        return views

    def _draw(self, c, fp, accept=False, clip=None, diagnostics=True):
        c.collect_stats = diagnostics
        enc = self.gpu.device.create_command_encoder()
        result = c.encode(enc, np.eye(4), np.eye(4), self.size, *self.views, 1, fp, clip=clip, ortho=True,
                          accept_all=accept, parts_key=fp)
        self.assertFalse(len(result.unculled))
        self.gpu.queue.submit([enc.finish()])
        stats = c.read_stats()
        self.assertEqual(stats["overflow"], 0)
        if diagnostics:
            self.assertEqual(stats["kept"], stats["p1"] + stats["p2"])
            self.assertEqual(stats["kept"], stats["idx_slots"] + stats["pull_slots"])
        if c.profile:
            times = c.read_timings(1)
            if accept:
                for stage in ("hzb0", "hzbn", "hzb_cull2", "cull2", "pass2"):
                    self.assertEqual(times[stage], 0)
            if not diagnostics:
                self.assertEqual(times["mark"], 0)
        return stats

    def _center(self):
        x, y = (v // 2 for v in self.size)
        data = self.gpu.queue.read_texture({"texture": self.views[0].texture, "origin": (x, y, 0)},
                                           {"bytes_per_row": 4, "rows_per_image": 1}, (1, 1, 1))
        return int(np.frombuffer(data, np.uint32)[0])

    def test_both_classes_and_phases_preserve_ties_and_history(self):
        from app.gpu import geometry as geo
        from app.gpu.cull import ClipState, ClusterCuller, CULL_TAG
        model = _tied_model()
        geom = geo.build_geometry(model, geo.GpuSink(self.gpu.device), 1 << 20, cluster_order=True,
                                  cluster_cache_use=False, compress=1)
        self.addCleanup(geom.release)
        self.assertEqual(geom.stage, 1)
        self.size = (17, 13)
        self.views = self._targets(self.size)
        clip = ClipState(on=(1, 0, 0))
        clip.planes[0] = (1, 0, 0, .1)
        c = ClusterCuller(self.gpu, geom, budget_tris=64 * 33, profile=True)
        self.addCleanup(c.release)
        c.classify_clip = True
        c.prepare(model)
        self.assertEqual(c.G, 1)
        cd = c.cd
        full = _parts(range(4))
        for mode in ("fwd", "rev"):
            with self.subTest(order=mode), patch.dict(os.environ, ANATOMY_CULL_ORDER=mode):
                c.reset()
                cold = self._draw(c, _parts([0, 1]), clip=clip)
                self.assertEqual(cold["p1"], 0)
                self.assertGreater(cold["p2"], 0)
                both = self._draw(c, full, clip=clip)
                self.assertEqual(both["kept"], int(c.cap[0]))
                self.assertGreater(both["pull_slots"], 0)
                if self.gpu.prim_index:
                    self.assertGreater(both["idx_slots"], 0)
                args = c.read_buffer("args").view(np.uint32).reshape(2, 2, 16)
                starts = c.read_buffer("dinfo").view(np.uint32).reshape(2, 2, 2)
                slots = c.read_buffer("slot_cluster").view(np.uint32).reshape(-1, 4)
                self.assertEqual(len(slots), 1 + int(c.cap[0]))
                for ph in range(2):
                    for cls in range(2):
                        r = cd.level_range[2 * ph + cls, 0]
                        n = int(cd.r_ccount[r])
                        first = int(cd.r_cfirst[r])
                        expected = np.arange(first, first + n)
                        if mode == "rev":
                            expected = expected[::-1]
                        at = int(starts[cls, ph, 0])
                        self.assertEqual(int(args[cls, ph, 0] + args[cls, ph, 8]), 192 * n)
                        np.testing.assert_array_equal(slots[at:at + n, 0], expected)
                        if ph == cls == 0:
                            self.assertEqual(self._center(), CULL_TAG | (int(expected[0]) << 6))
                # Only the cut class survives in these draws. The opposite list direction
                # must not change the primitive winning an exact depth tie.
                odd = _parts([1, 3])
                self._draw(c, odd, accept=True, clip=clip, diagnostics=False)
                r = cd.level_range[1 if mode == "fwd" else 3, 0]
                winner = int(cd.r_cfirst[r]) + (int(cd.r_ccount[r]) - 1 if mode == "rev" else 0)
                self.assertEqual(self._center(), CULL_TAG | (winner << 6))
                # Fully removed clusters still need history. Bringing back the
                # plane must preserve the first phase and the winning tie.
                removed = ClipState(on=(1, 0, 0))
                removed.planes[0] = (1, 0, 0, -100)
                c.reset()
                hidden = self._draw(c, odd, accept=True, clip=removed)
                self.assertGreater(hidden["active"], 0)
                self.assertEqual(hidden["kept"], 0)
                self.assertEqual(self._center(), 0)
                self.views = self._targets(self.size)
                warm = self._draw(c, odd, clip=clip)
                self.assertEqual(self._center(), CULL_TAG | (winner << 6))
                self.assertEqual(warm["p1"], warm["active"])
                self.assertEqual(warm["p2"], 0)
                self.assertEqual(warm["visible"], 1)
                lod = self._draw(c, _parts(range(4), level=1))
                self.assertEqual((lod["p1"], lod["p2"]), (0, 4))
                self.assertEqual(self._draw(c, full, accept=True)["kept"], int(c.cap[0]))
                self.assertEqual(self._draw(c, full, clip=clip)["p2"], 0)
                c.reset()
                self.assertEqual(self._draw(c, full)["p1"], 0)

    def test_index_limit_skips_only_the_ineligible_page(self):
        from app.gpu import geometry as geo
        from app.gpu.cull import ClusterCuller
        if not self.gpu.prim_index:
            self.skipTest("requires indexed draws")
        m = _tied_model()
        g = geo.build_geometry(m, geo.GpuSink(self.gpu.device), 110000, cluster_order=True, cluster_cache_use=False)
        self.addCleanup(g.release)
        self.assertEqual([len(p.parts) for p in g.pages], [2, 2])
        # Simulate an unencodable vertex range without allocating a huge page.
        # The referenced indices still point to the original six vertices.
        g.pages[1].v1 = g.pages[1].v0 + (1 << 31) + 1
        c = ClusterCuller(self.gpu, g)
        self.addCleanup(c.release)
        c.prepare(m)
        self.assertEqual(c.indexed_pages, (0,))
        self.assertEqual(c.pull_pages, (1,))
        self.assertEqual(c.buf["cidx"].size, 768 * int(c.cap[0]))
        self.size = (1, 1)
        self.views = self._targets(self.size)
        for accept in (True, False):
            st = self._draw(c, _parts(range(4)), accept=accept)
            self.assertEqual((st["idx_slots"], st["pull_slots"]), tuple(c.cap))
            self.assertEqual(st["visible"], 1)
            self.assertNotEqual(self._center(), 0)
        self.assertEqual(c.memory_report()["total_bytes"], sum(c.buf[k].size for k in ("cro", "cra", "crw", "crl", "cidx")))

    def test_balanced_gather_writes_last_row(self):
        from app.gpu import geometry as geo, clusters as cl
        from app.gpu.cull import ClusterCuller
        if not self.gpu.prim_index:
            self.skipTest("requires indexed draws")
        # Supply pre-clustered degenerate triangles. Distinct index words catch a
        # missing/stale final workgroup even when no triangle covers a sample.
        n = 32769
        at = np.array([0, n - 1])
        counts = np.array([n - 1, 1])
        cd = cl.ClusterData(r_part=np.arange(2), r_page=np.zeros(2, int), r_first=at * 192,
                            r_ntri=counts * 64, r_cfirst=at, r_tfirst=at * 64, r_ccount=counts,
                            level_range=np.repeat(np.arange(2)[:, None], cl.LEVEL_COUNT, axis=1),
                            uncullable=np.zeros(2, bool), page_cfirst=np.array([0, n]),
                            cl_geom=np.zeros((n, 8), np.float32), cl_range=np.repeat(np.arange(2, dtype=np.uint32), counts),
                            perm=np.empty(n * 64, np.uint32))
        pg = geo.Page(0, 0, n, [0, 1])
        pg.offs, pg.words = geo.section_layout({"pos": n, "index": n * 192})
        data = np.zeros(pg.words, np.uint32)
        start = pg.offs["index"]
        data[start:start + n * 192].reshape(n, 192)[:] = np.arange(n, dtype=np.uint32)[:, None]
        pg.buffer = self.gpu.device.create_buffer_with_data(data=data, usage=self.wgpu.BufferUsage.STORAGE)
        self.addCleanup(pg.buffer.destroy)
        g = SimpleNamespace(cluster_ordered=True, pages=[pg], clusters=cd, stage=0)
        c = ClusterCuller(self.gpu, g)
        self.addCleanup(c.release)
        self.size = (3, 5)
        self.views = self._targets(self.size)
        with patch.dict(os.environ, ANATOMY_CULL_ORDER="fwd"):
            c.prepare(None, n_parts=2)
            for parts, expected in (([0, 1], (16385, 2)), ([0], (32768, 1))):
                st = self._draw(c, _parts(parts), accept=True)
                count = 32767 + len(parts)
                self.assertEqual(st["idx_slots"], count)
                self.assertEqual(tuple(c.read_buffer("args").view(np.uint32)[12:14]), expected)
                gathered = c.read_buffer("cidx").view(np.uint32).reshape(n, 192)
                want = np.arange(count, dtype=np.uint32)
                if count == n:
                    want[-1] |= np.uint32(1 << 16)  # page-local ordinal 1
                np.testing.assert_array_equal(gathered[:count, 0], want)
                np.testing.assert_array_equal(gathered[:count, -1], want)


if __name__ == "__main__":
    unittest.main()
