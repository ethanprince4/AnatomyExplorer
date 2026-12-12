"""Warm model opens (app/viewer/model_loading.py, app/gpu/cluster_cache.py, app/gpu/page_cache.py).

The load thread hands a model over without importing label placement's scipy.ndimage (a few hundred milliseconds on the
first open of a process); it imports it after the handoff, never for a failed or cancelled load, and the handoff does
not wait for it. Checksums of several arrays computed together are each array's own payload_crc32, however the work
falls into rounds of threads, and a cancel joins every helper first. A changed byte anywhere in a page or cluster array,
the last ones checked and those checked on helper threads included, makes the entry a miss.

    python -m unittest tests.test_warm_load_perf
"""
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
import zlib
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tests", ROOT / "tests" / "gpu"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np                                              # noqa: E402

import test_page_cache as fixtures                              # noqa: E402  (tests/gpu)
from app.gpu import cluster_cache as cc                         # noqa: E402
from app.gpu import clusters as cl                              # noqa: E402
from app.gpu import geometry as geo                             # noqa: E402
from app.gpu import page_cache as pc                            # noqa: E402
from app.load_control import LoadCancelled, LoadToken, load_scope   # noqa: E402
from app.viewer import model_loading, prepared_cache            # noqa: E402

OPEN = r"""
import json, sys
from pathlib import Path
sys.path[:0] = [sys.argv[1], str(Path(sys.argv[1]) / "tests")]
from test_cluster_prepare import entry_of, write_model
from app.gpu import prep
from app.load_control import LoadToken
from app.viewer import prepared_cache
from app.viewer.model_loading import prepare_model
prep.use_settings({"fast_renderer": True})
path = Path(sys.argv[2]) / "model.npz"
if not path.exists():
    write_model(path, ribbon=False, sheets=6)
entry = entry_of(path)
model = prepare_model(entry, LoadToken())
scipy = "scipy.ndimage" in sys.modules
prepared_cache.wait_for_saves()
print(json.dumps({"scipy": scipy, "cached": bool(getattr(entry, "_prepared_used", False)),
                  "triangles": int(model.indices.size // 3)}))
"""


class LabelSupportOffTheOpen(unittest.TestCase):
    def test_cold_and_warm_open_leave_label_support_unimported(self):
        """A fresh process opens a library file twice (the second from the prepared cache): neither open imports it."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            env = {k: v for k, v in os.environ.items() if not k.startswith(("ANATOMY_", "AE_"))}
            env.update(ANATOMY_PREPARED_CACHE=str(Path(tmp) / "prepared_models"),
                       ANATOMY_CLUSTER_CACHE=str(Path(tmp) / "clusters"), ANATOMY_PAGE_CACHE=str(Path(tmp) / "pages"),
                       ANATOMY_CULL_MIN_TRIS="1000", LOCALAPPDATA=tmp, PYTHONIOENCODING="utf-8")
            opens = []
            for _ in range(2):
                done = subprocess.run([sys.executable, "-c", OPEN, str(ROOT), tmp], env=env, cwd=tmp,
                                      capture_output=True, text=True, timeout=300)
                self.assertEqual(done.returncode, 0, done.stderr)
                opens.append(json.loads(done.stdout.strip().splitlines()[-1]))
        self.assertEqual([o["cached"] for o in opens], [False, True])
        self.assertEqual([o["scipy"] for o in opens], [False, False])
        self.assertEqual(opens[0]["triangles"], opens[1]["triangles"])


class LabelSupportAfterHandoff(unittest.TestCase):
    def queue_with_warmup(self, prepare):
        """A queue whose warm-up records its thread and whether the result was waiting, then waits for ``gate``."""
        self.calls, self.entered, self.gate = [], threading.Event(), threading.Event()
        self.addCleanup(self.gate.set)

        def warm():
            with queue._condition:
                self.calls.append((threading.current_thread().name, queue._result is not None))
            self.entered.set()
            self.gate.wait(10)

        patch = mock.patch.object(model_loading, "warm_label_support", warm)
        patch.start()
        self.addCleanup(patch.stop)
        queue = model_loading.ModelLoadQueue(prepare)
        self.addCleanup(queue.close)
        return queue

    def wait_result(self, queue):
        with queue._condition:
            self.assertTrue(queue._condition.wait_for(lambda: queue._result is not None, 10))

    def finish(self, queue):
        queue.close()
        self.gate.set()
        queue._thread.join(10)
        self.assertFalse(queue._thread.is_alive())

    def test_warmup_runs_on_load_thread_after_the_model_is_handed_over(self):
        model = object()
        queue = self.queue_with_warmup(lambda entry, token: model)
        queue.request("m", "entry")
        self.assertTrue(self.entered.wait(10), "no warm-up after a successful load")
        self.assertEqual(self.calls, [("model-load", True)])
        result = queue.take_result()                    # while the warm-up is still running
        self.assertIs(result.model, model)
        self.finish(queue)
        self.assertEqual(len(self.calls), 1)

    def test_no_warmup_for_a_failed_or_cancelled_load(self):
        def fail(entry, token):
            raise ValueError("broken file")
        queue = self.queue_with_warmup(fail)
        queue.request("m", "entry")
        self.wait_result(queue)
        self.assertIn("broken file", queue.take_result().error)
        self.finish(queue)
        self.assertEqual(self.calls, [])

        started, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)

        def held(entry, token):
            started.set()
            release.wait(10)
            return object()
        queue = self.queue_with_warmup(held)
        queue.request("m", "entry")
        self.assertTrue(started.wait(10))
        queue.cancel("m")
        release.set()
        self.finish(queue)
        self.assertEqual(self.calls, [])


def reference_crc(array, step):
    data = np.asarray(array).tobytes(order="F" if array.flags.f_contiguous and not array.flags.c_contiguous else "C")
    if len(data) < 2 * step:
        return zlib.crc32(data)
    return [zlib.crc32(data[at:at + step]) for at in range(0, len(data), step)]


class BatchedChecksums(unittest.TestCase):
    STEP = 64

    def arrays(self):
        rng, step = np.random.default_rng(5), self.STEP
        return [np.zeros(0, np.uint8),
                rng.random((7, 3)).astype(np.float32),                          # one CRC, below two steps
                np.asfortranarray(rng.random((40, 3))),                         # 15 steps, Fortran order
                rng.integers(0, 1 << 31, 32, dtype=np.int32),                   # exactly two steps
                rng.integers(0, 255, 2 * step + 5, dtype=np.uint8),             # a partial last step
                rng.integers(0, 255, step, dtype=np.uint8)]

    def test_each_array_gets_its_own_checksum_in_order_for_any_thread_count(self):
        arrays = self.arrays()
        expected = [reference_crc(a, self.STEP) for a in arrays]
        with mock.patch.object(cc, "CRC_STEP", self.STEP):
            for threads in (2, 3, 8):
                with mock.patch.object(cc, "CRC_THREADS", threads):
                    self.assertEqual(cc.payload_crc32s(arrays), expected, threads)
            self.assertEqual([cc.payload_crc32(a) for a in arrays], expected)
            self.assertEqual(cc.payload_crc32s([]), [])

    def test_cancel_stops_at_the_next_round_and_joins_every_helper(self):
        data = np.arange(10 * self.STEP, dtype=np.uint8)                       # ten steps: rounds of three
        token, caller, calls = LoadToken(), threading.current_thread(), []
        original = cc.array_crc32

        def check(a):
            calls.append(threading.current_thread())
            if threading.current_thread() is caller:
                token.cancel()
            return original(a)

        with mock.patch.multiple(cc, CRC_STEP=self.STEP, CRC_THREADS=3, array_crc32=check):
            with self.assertRaises(LoadCancelled), load_scope(token):
                cc.payload_crc32s([data])
        self.assertEqual(len(calls), 3, "only the first round may run")
        self.assertEqual(sum(t is caller for t in calls), 1)
        self.assertFalse(any(t.is_alive() for t in calls if t is not caller))


class DamageAnywhereIsAMiss(fixtures.StoreCase):
    """The byte is changed and meta.json's sampled digest rewritten to fit, so that only the checksum can see it."""
    STEP = 256

    def setUp(self):
        super().setUp()
        for name, value in (("CRC_STEP", self.STEP), ("CRC_THREADS", 3)):
            patch = mock.patch.object(cc, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def flip(self, folder, name, at):
        path = folder / name
        with path.open("r+b") as stream:
            stream.seek(at)
            old = stream.read(1)
            stream.seek(at)
            stream.write(bytes([old[0] ^ 0x10]))
        meta_path = folder / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["digests"][name] = prepared_cache.file_digest(path)
        meta_path.write_text(json.dumps(meta), encoding="utf-8")

    def places(self, path, nbytes):
        """First, middle and last byte of the array data in the .npy file at ``path``."""
        size = path.stat().st_size
        first = size - nbytes
        return [first, first + nbytes // 2, size - 1]

    def test_last_page_damage_is_a_miss(self):
        m = fixtures.keyed_model(n=40)
        size = fixtures.three_page_bytes(m)
        info = pc.bake(m, size, max_pages=3)
        folder = self.store / info["key"]
        built = geo.build_geometry(m, geo.HostSink(), size, max_pages=3)
        self.assertEqual(len(built.pages), 3)
        page = folder / "page2.npy"
        nbytes = built.pages[2].words * 4
        self.assertGreater(nbytes, 2 * self.STEP)
        for at in self.places(page, nbytes):
            self.flip(folder, page.name, at)
            self.assertIsNone(pc.load(m, geo.HostSink(), size, max_pages=3), at)
            self.flip(folder, page.name, at)
            self.assert_same(built, pc.load(m, geo.HostSink(), size, max_pages=3))

    def test_last_cluster_array_damage_is_a_miss(self):
        m = fixtures.keyed_model(n=40)
        cd = cl.build_clusters(m, threads=1)
        key = cc.make_key(m)
        self.assertTrue(cc.save(key, cd))
        folder = cc.cache_root() / key
        name = next(n for n in reversed(cc._ARRAYS) if np.asarray(getattr(cd, n)).nbytes > 2 * self.STEP)
        nbytes = np.asarray(getattr(cd, name)).nbytes
        for at in self.places(folder / f"{name}.npy", nbytes):
            self.flip(folder, f"{name}.npy", at)
            self.assertIsNone(cc.load(key), (name, at))
            self.flip(folder, f"{name}.npy", at)
            loaded = cc.load(key)
            self.assertIsNotNone(loaded)
            np.testing.assert_array_equal(getattr(loaded, name), getattr(cd, name))
            del loaded


if __name__ == "__main__":
    unittest.main()
