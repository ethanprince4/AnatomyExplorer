"""Small CPU-only checks for exact packing, bounded scratch work and cache recovery."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_page_cache as fixtures
from app import cache_io
from app.gpu import cluster_cache as cc, clusters as cl, geometry as geo, page_cache as pc, quant
from app.load_control import LoadCancelled, LoadToken, load_scope
from app.viewer import prepared_cache


class ExactPacking(unittest.TestCase):
    def test_packed_normals_match_interleaved_reference_including_negative_zero(self):
        rng = np.random.default_rng(337)
        rows = rng.normal(size=(1741, 19)).astype(np.float32)
        normals = rows[:, 3:6]
        normals[:6] = [[-0., -0., -1.], [-0., 1., -1.], [0., 0., 0.],
                       [1e-31, 1e-31, -1e-31], [1e-30, -1e-30, 1e-30], [1., 1., -0.]]
        rows.setflags(write=False)
        n = rows[:, 3:6]
        l1 = np.abs(n).sum(axis=1, keepdims=True)
        safe = l1 > 1e-30
        xy = n[:, :2] / np.where(safe, l1, 1.0)
        sign = np.where(xy >= 0., 1., -1.).astype(np.float32)
        folded = (1.0 - np.abs(xy[:, ::-1])) * sign
        ref = np.where(safe, np.where(n[:, 2:3] < 0., folded, xy), 0.).astype(np.float32)
        self.assertEqual(geo.oct_encode(n).tobytes(), ref.tobytes())
        self.assertEqual(geo._pack_normals(n).tobytes(), geo.oct_pack(ref).tobytes())

    def test_cluster_order_bounds_lod_first_use_and_unused_tail_across_chunks(self):
        m = fixtures.keyed_model(n=14)
        # Leave some vertices unused and share the first two levels of part 1.
        m.indices[:m.parts[0].count] %= np.uint32(119)
        before = m.vertices.tobytes(), m.indices.tobytes()
        with mock.patch.object(cl, "_CHUNK", 64):
            cd = cl.build_clusters(m, threads=1)
        for pi, part in enumerate(m.parts):
            vb, vc = part.vertex_base, part.vertex_count
            pos = m.vertices[vb:vb + vc, :3]
            lo = pos.min(0).astype(np.float64)
            span = np.maximum(pos.max(0).astype(np.float64) - lo, 1e-12)
            first = {}
            for ri in np.flatnonzero(cd.r_part == pi):
                tri = cl._source_indices(m, part, cd.r_slot[ri]).reshape(-1, 3) - vb
                cen = (pos[tri[:, 0]].astype(np.float64) + pos[tri[:, 1]] + pos[tri[:, 2]]) * (1. / 3.)
                order = np.argsort(cl.morton_codes(cen, lo, span))
                at = cd.r_tfirst[ri]
                np.testing.assert_array_equal(cd.perm[at:at + len(order)], order)
                first.update(dict.fromkeys(tri[order].ravel().tolist()))
                for k in range(0, len(order), cl.CLUSTER_TRIS):
                    ids = tri[order[k:k + cl.CLUSTER_TRIS]].ravel() + vb
                    xyz = m.vertices[ids, :3].astype(np.float64)
                    g = cd.cl_geom[cd.r_cfirst[ri] + k // cl.CLUSTER_TRIS].astype(np.float64)
                    self.assertTrue(np.all(np.abs(xyz - g[:3]) <= g[4:7]))
                    delta = m.vertices[ids, 6:9].astype(np.float64)
                    self.assertEqual(g[3], np.sqrt((delta ** 2).sum(1)).astype(np.float32).max())
            first.update(dict.fromkeys(range(vc)))
            np.testing.assert_array_equal(cd.vorder[vb:vb + vc], np.array(list(first)) + vb)
        self.assertEqual(before, (m.vertices.tobytes(), m.indices.tobytes()))

    def test_mixed_wide_and_narrow_partial_cluster_on_nonzero_page_base(self):
        # The first cluster spans 16 bits. The second must store both halves.
        src = np.tile(np.array([3, 4, 5], np.uint32), 65)
        src[-3:] = (3, 4, 6)
        newof = np.array([5, 14, 65540, 90000], np.uint32)
        part = SimpleNamespace(name="wide", vertex_base=3, vertex_count=4)
        cd = SimpleNamespace(r_tfirst=[0], r_cfirst=[0], r_ntri=[65], perm=np.arange(65, dtype=np.uint32),
                             cl_base=np.array([5, cl.WIDE | 5], np.uint32))
        counts = dict(cdir=2, idx16=2 * geo.CL_WORDS, idxhi=geo.CL_WORDS)
        offsets, words = geo.section_layout(counts)
        page = geo.Page(0, 0, 200000, [0], offs=offsets, buffer=np.zeros(words * 4, np.uint8))
        geo._upload_compressed(geo.HostSink(), page, src, 0, len(src), 0, part, cd, 0, 70016, newof)
        self.assertEqual(page.nwide, 1)
        got = geo.decode_page_indices(page, page.buffer.view(np.uint32), 0, 384)
        np.testing.assert_array_equal(got[:len(src)], newof[src - 3] + 70016)
        self.assertTrue((got[len(src):] == 70021).all())
        cd.cl_base[1] = 5
        with self.assertRaises(geo.GeometryError):
            geo._upload_compressed(geo.HostSink(), page, src, 0, len(src), 0, part, cd, 0, 70016, newof)

    def test_quant_words_match_scalar_reference_with_float_and_zero_bit_blocks(self):
        rng = np.random.default_rng(82)
        pos = rng.integers(-900, 890, size=(6 * quant.BLOCK + 7, 3)).astype(np.float32) / 1024
        pos[64:128] = -0.
        pos[128] = [np.nan, np.inf, -0.]
        pos[192:320, 2] = 0.25
        pos[320:384] = 4.0
        pos[384:] = 0.
        with mock.patch.object(quant, "_CHUNK", 2):
            table, size, _, _ = quant.plan_part(pos, 0.0)
            data = quant.encode_part(pos, table)
        self.assertEqual(size, len(data))
        expected = bytearray()
        for block, entry in zip(quant._blocks_of(pos), table):
            self.assertEqual(len(expected) // 4, entry[0])
            packed = entry[1]
            if int(packed) & quant.FLOAT_FLAG:
                expected.extend(block.tobytes())
                continue
            bits = [(int(packed) >> shift) & 31 for shift in (0, 5, 10)]
            step = np.exp2(np.array([(int(entry[5]) >> shift) & 255 for shift in (0, 8, 16)]) - 127.)
            axes = np.rint((block.astype(np.float64) - entry[2:5].view(np.float32)) / step).astype(np.int64)
            stream, offset = 0, 0
            for vertex in axes:
                for value, width in zip(vertex, bits):
                    stream |= int(value) << offset
                    offset += width
            expected.extend(stream.to_bytes(offset // 8, "little"))
        self.assertEqual(data.tobytes(), bytes(expected))

    def test_chunked_quantised_page_matches_one_pass_and_cancellation_is_heard(self):
        m = fixtures.keyed_model(n=15)
        opts = dict(page_bytes=1 << 20, cluster_order=True, compress=2, cluster_cache_use=False)
        want = geo.build_geometry(m, geo.HostSink(), **opts)
        with mock.patch.object(geo, "SCAN_ROWS", 64), mock.patch.object(quant, "_CHUNK", 1):
            got = geo.build_geometry(m, geo.HostSink(), **opts)
        self.assertEqual(got.pages[0].buffer.tobytes(), want.pages[0].buffer.tobytes())
        np.testing.assert_array_equal(got.quant["err"], want.quant["err"])
        token = LoadToken()
        with self.assertRaises(LoadCancelled), load_scope(token):
            token.cancel()
            quant.plan_part(m.vertices[:, :3], 1e-8)
            self.fail("planner ignored cancellation")

    def test_empty_gpu_staging_needs_no_second_submit_or_adapter(self):
        sink = geo.GpuSink.__new__(geo.GpuSink)
        sink.staged = 0
        sink.finish()


class CacheIntegrity(fixtures.StoreCase):
    def corrupt_gap(self, path):
        # Right size and original sample digest, but a bit between samples changed.
        before = prepared_cache.file_digest(path)
        step = (path.stat().st_size - prepared_cache.DIGEST_TAIL) // prepared_cache.DIGEST_SAMPLES
        self.assertGreater(step, prepared_cache.DIGEST_BLOCK)
        with path.open("r+b") as stream:
            stream.seek(prepared_cache.DIGEST_BLOCK)
            old = stream.read(1)
            stream.seek(-1, 1)
            stream.write(bytes([old[0] ^ 1]))
        self.assertEqual(before, prepared_cache.file_digest(path))

    def test_unsampled_page_corruption_is_a_miss_and_rebuilds(self):
        m = fixtures.keyed_model(n=40)
        info = pc.bake(m, 1 << 20)
        path = self.store / info["key"] / "page0.npy"
        self.corrupt_gap(path)
        sink = mock.Mock(wraps=geo.HostSink())
        self.assertIsNone(pc.load(m, sink, 1 << 20))
        sink.create.assert_not_called()
        self.assertTrue(pc.bake(m, 1 << 20)["fresh"])
        self.assert_same(geo.build_geometry(m, geo.HostSink(), 1 << 20), pc.load(m, geo.HostSink(), 1 << 20))

    def test_unsampled_cluster_corruption_rejected_and_cancelled_save_is_retryable(self):
        m = fixtures.keyed_model(n=5)
        cd = cl.build_clusters(m, threads=1)
        cd.perm = np.arange(40000, dtype=np.uint32)
        key = cc.make_key(m)
        token = LoadToken()
        original = prepared_cache.write_array
        def cancel(path, array):
            original(path, array)
            token.cancel()
        with mock.patch.object(prepared_cache, "write_array", cancel), self.assertRaises(LoadCancelled), load_scope(token):
            cc.save(key, cd)
            self.fail("a cancelled save must raise")
        self.assertIsNone(prepared_cache.refused(cc.cache_root(), key))
        self.assertFalse(list(cc.cache_root().iterdir()))
        self.assertTrue(cc.save(key, cd))
        self.corrupt_gap(cc.cache_root() / key / "perm.npy")
        self.assertIsNone(cc.load(key))
        self.assertTrue(cc.save(key, cd))
        np.testing.assert_array_equal(cc.load(key).perm, cd.perm)

    def test_each_page_flushed_once_and_released_before_the_next_create(self):
        m = fixtures.keyed_model(n=8, levels=False)
        nv = m.parts[0].vertex_count
        size = geo.section_layout({"pos": nv, "nrm": nv, "dpos": nv, "index": m.parts[0].count})[1] * 4
        original = pc._FileSink.create
        original_flush, flushed = pc._flush_page, []
        def create(sink, *args):
            self.assertFalse(sink.maps)
            return original(sink, *args)
        def record(handle):
            flushed.append(Path(handle.filename).name)
            original_flush(handle)
        with mock.patch.object(pc._FileSink, "create", create), mock.patch.object(pc, "_flush_page", record):
            info = pc.bake(m, size)
            self.assertEqual(info["pages"], 3)
            self.assertEqual(flushed, ["page0.npy", "page1.npy", "page2.npy"])

    def test_impossible_page_counts_and_non_entry_paths_are_rejected_before_reading_arrays(self):
        m = fixtures.keyed_model(n=5)
        self.assertIsNone(pc.bake(m, 1 << 20, key="../outside"))
        self.assertFalse(cc.save("../outside", None))
        info = pc.bake(m, 1 << 20)
        path = self.store / info["key"] / "meta.json"
        meta = json.loads(path.read_text(encoding="utf-8"))
        path.write_text(json.dumps(dict(meta, pages=10**12)), encoding="utf-8")
        with mock.patch.object(prepared_cache, "files_match") as check:
            self.assertIsNone(pc.load(m, geo.HostSink(), 1 << 20))
        check.assert_not_called()

    def test_atlas_cache_refuses_pickle_and_preserves_previous_entry(self):
        dest = self.root / "values.npz"
        cache_io.save_npz(dest, data=np.arange(4))
        before = dest.read_bytes()
        with self.assertRaises(ValueError):
            cache_io.save_npz(dest, data=np.array([object()], dtype=object))
        self.assertEqual(before, dest.read_bytes())
        self.assertFalse(list(self.root.glob(".values-*.npz")))
