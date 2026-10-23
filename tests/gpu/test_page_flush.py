"""CPU-only page flush bounds, durable publication, and cancellation cleanup."""
import mmap
import weakref
from types import SimpleNamespace
from unittest import mock

import numpy as np
import test_page_cache as fixtures
from app.load_control import LoadCancelled, LoadToken, load_scope

PC = fixtures.PC


class PageFlush(fixtures.StoreCase):
    def test_aligned_ranges_cover_npy_header_and_partial_final_chunk(self):
        step = mmap.ALLOCATIONGRANULARITY
        path = self.root / "page.npy"
        handle = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8, shape=(2 * step + 17,))
        handle[:] = 123
        mapping = handle._mmap
        calls = []

        class RecordingMap:
            def __len__(self):
                return len(mapping)

            def flush(self, offset, count):
                calls.append((offset, count))
                mapping.flush(offset, count)

        try:
            with mock.patch.object(PC, "CHUNK", step + 7), mock.patch.object(PC.time, "sleep") as yield_thread:
                PC._flush_page(SimpleNamespace(_mmap=RecordingMap()))
            self.assertGreater(handle.offset, 0)
            self.assertEqual(calls, [(0, step), (step, step), (2 * step, handle.offset + 17)])
            self.assertEqual(yield_thread.call_args_list, [mock.call(0.001)] * len(calls))
        finally:
            mapping.close()
        np.testing.assert_array_equal(np.load(path, allow_pickle=False), np.full(2 * step + 17, 123, np.uint8))

    def test_flush_failure_aborts_before_fsync_meta_or_rename_and_cleans_mappings(self):
        m = fixtures.keyed_model(n=12)
        mappings = []

        def fail(handle):
            mappings.append(weakref.ref(handle._mmap))
            raise OSError("flush failed")

        with mock.patch.object(PC, "_flush_page", fail), \
             mock.patch.object(PC._FileSink, "sync") as sync, \
             mock.patch.object(fixtures.prepared_cache, "write_meta") as meta, \
             mock.patch.object(fixtures.prepared_cache, "commit") as commit:
            self.assertIsNone(PC.bake(m, 1 << 22))
        sync.assert_not_called()
        meta.assert_not_called()
        commit.assert_not_called()
        self.assertEqual(self.entries(), [])
        self.assertTrue(mappings and all(mapping() is None for mapping in mappings))

    def test_cancel_between_flush_ranges_removes_partial_entry_and_allows_retry(self):
        m, token = fixtures.keyed_model(n=40), LoadToken()
        mappings = []
        original = PC._flush_page

        def record(handle):
            mappings.append(weakref.ref(handle._mmap))
            original(handle)

        with mock.patch.object(PC, "CHUNK", mmap.ALLOCATIONGRANULARITY), \
             mock.patch.object(PC, "_flush_page", record), \
             mock.patch.object(PC.time, "sleep", side_effect=lambda _: token.cancel()) as yield_thread, \
             mock.patch.object(fixtures.prepared_cache, "commit") as commit, \
             self.assertRaises(LoadCancelled):
            with load_scope(token):
                PC.bake(m, 1 << 22)
        yield_thread.assert_called_once_with(0.001)
        commit.assert_not_called()
        self.assertEqual(self.entries(), [])
        self.assertTrue(mappings and all(mapping() is None for mapping in mappings))
        self.assertTrue(PC.bake(m, 1 << 22)["fresh"])

    def test_all_mapped_flushes_precede_file_sync_then_meta_then_rename(self):
        m = fixtures.keyed_model(n=12)
        steps = []
        original_flush, original_sync = PC._flush_page, PC._FileSink.sync
        original_meta, original_commit = fixtures.prepared_cache.write_meta, fixtures.prepared_cache.commit

        def flush(handle):
            original_flush(handle)
            steps.append("flush")

        def sync(sink):
            original_sync(sink)
            steps.append("sync")

        with mock.patch.object(PC, "_flush_page", flush), \
             mock.patch.object(PC._FileSink, "sync", sync), \
             mock.patch.object(fixtures.prepared_cache, "write_meta",
                               side_effect=lambda *args: steps.append("meta") or original_meta(*args)), \
             mock.patch.object(fixtures.prepared_cache, "commit",
                               side_effect=lambda *args: steps.append("rename") or original_commit(*args)):
            self.assertTrue(PC.bake(m, 1 << 22)["fresh"])
        self.assertEqual(steps, ["flush", "sync", "meta", "rename"])
