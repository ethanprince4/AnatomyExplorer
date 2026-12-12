"""CPU-only regressions for bounded geometry cache validation."""
import io
import json
import sys
import threading
import zipfile
import zlib
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_page_cache as fixtures
from app.gpu import cluster_cache as cc, page_cache as pc
from app.load_control import LoadCancelled, LoadToken, load_scope
from app.viewer import prepared_cache


class CacheBounds(fixtures.StoreCase):
    def rewrite(self, folder):
        meta = json.loads((folder / "meta.json").read_bytes())
        prepared_cache.write_meta(folder, meta)

    def test_malformed_member_is_rejected_before_numpy_allocates_its_claimed_shape(self):
        m = fixtures.keyed_model(n=4)
        info = pc.bake(m, 1 << 20)
        folder = self.store / info["key"]
        path = folder / "tables.npz"
        with zipfile.ZipFile(path) as z:
            members = {name: z.read(name) for name in z.namelist()}
        # Small ZIP member, enormous internal shape. Use a spy so a regression
        # cannot actually allocate the claimed array.
        header = io.BytesIO()
        np.lib.format.write_array_header_1_0(header, dict(descr="<i4", shape=(1 << 20,), fortran_order=False))
        members["page_of.npy"] = header.getvalue() + bytes(4 * len(m.parts))
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for name, data in members.items():
                z.writestr(name, data)
        self.rewrite(folder)
        with mock.patch.object(np.lib.format, "read_array", side_effect=AssertionError) as load:
            self.assertIsNone(pc._open(folder, info["key"], m))
        load.assert_not_called()
        self.assertTrue(pc.bake(m, 1 << 20)["fresh"])

    def test_page_disguised_as_an_archive_does_not_reach_upload_or_cleanup_as_a_map(self):
        m = fixtures.keyed_model(n=4)
        info = pc.bake(m, 1 << 20)
        folder = self.store / info["key"]
        page = folder / "page0.npy"
        size = page.stat().st_size
        with zipfile.ZipFile(page, "w") as z:
            z.writestr("data", b"")
        with page.open("ab") as f:
            f.truncate(size)
        self.rewrite(folder)
        sink = mock.Mock()
        self.assertIsNone(pc.load(m, sink, 1 << 20))
        sink.create.assert_not_called()

    def test_metadata_limit_checked_before_full_read(self):
        path = self.root / "oversize.json"
        path.write_bytes(b" " * 513)
        with self.assertRaises(ValueError):
            cc._read_bounded(path, 512)
        self.assertEqual(cc._read_bounded(path, 513), bytes(b" " * 513))

    def test_crc_covers_ordered_pairs_partial_tail_and_every_unsampled_gap(self):
        step = 4 << 20
        arr = np.zeros(2 * step + 5, np.uint8)
        for i in (step - 1, step, step + 7, 2 * step, len(arr) - 1):
            arr[i] += 1
            self.assertEqual(cc.payload_crc32(arr), [zlib.crc32(arr[a:a+step]) for a in range(0, len(arr), step)])
        self.assertEqual(cc.payload_crc32(arr[:step]), zlib.crc32(arr[:step]))
        self.assertEqual(cc.payload_crc32(arr[:-5]), [zlib.crc32(arr[:step]), zlib.crc32(arr[step:-5])])

    def test_cancel_joins_checksum_helper_before_releasing_mapping(self):
        path = self.root / "mapped.npy"
        data = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8, shape=(8 << 20,))
        token = LoadToken()
        caller = threading.current_thread()
        workers = []
        original = cc.array_crc32

        def check(a):
            if threading.current_thread() is caller:
                token.cancel()
            else:
                workers.append(threading.current_thread())
            return original(a)

        try:
            with mock.patch.object(cc, "array_crc32", check), self.assertRaises(LoadCancelled), load_scope(token):
                cc.payload_crc32(data)
                self.fail("returned despite cancellation")
            self.assertEqual(len(workers), 1)
            self.assertFalse(workers[0].is_alive())
        finally:
            data._mmap.close()
        path.unlink()
