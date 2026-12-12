"""Startup indexing must not crowd the first Details paint.

Relations, depth and section all start from the same surface samples. Started together without a valid samples
cache, each computed them, and three Python threads contended for the GIL with the UI thread around the first
click, doubling the time from opening Details to its first paint. Depth and section now start once relations has
the samples cached.
"""
import os
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtCore import QObject
from PySide6.QtWidgets import QApplication

import app.relations
from app.depth import DepthIndex
from app.main_window import MainWindow
from app.relations import RelationsIndex
from app.section import SectionIndex
from tests.fixture_paths import fixture_root

QAPP = QApplication.instance() or QApplication([])


class StartupHost(QObject):
    """What MainWindow._on_gl_ready touches, around the real background indices."""
    _on_gl_ready = MainWindow._on_gl_ready
    _start_sample_users = MainWindow._start_sample_users

    def __init__(self, ds):
        super().__init__()
        self.relations, self.depth_index, self.section_index = RelationsIndex(ds), DepthIndex(ds), SectionIndex(ds)
        self.perf_label = SimpleNamespace(setToolTip=lambda tip: None)
        self.viewport = SimpleNamespace(gl_info="")
        self._restore_pending = self._script = False

    def _depth_ready(self):
        pass


def pump_until(condition, timeout=20.0):
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("background indices did not settle")
        QAPP.processEvents()
        time.sleep(0.005)


class StartupIndexingTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix="anatomy-startup-indexing-")
        self.addCleanup(folder.cleanup)
        root = fixture_root(folder.name)
        dtype = np.dtype([("pos", "<f4", (3,)), ("normal", "<f4", (3,)),
                          ("structure", "<u2"), ("material", "<u2")])
        verts = np.zeros(6, dtype=dtype)
        verts["pos"] = [[0, 0, 0], [0.2, 0, 0], [0, 0.2, 0], [0.05, 0.05, 0.01], [0.1, 0.05, 0.01], [0.05, 0.1, 0.01]]
        verts["normal"] = [0, 0, 1]
        verts.tofile(root / "vertices.bin")
        np.arange(6, dtype="<u4").tofile(root / "indices.bin")
        self.ds = SimpleNamespace(dir=root, n=2, findings=None, structures=[
            {"id": 0, "i_start": 0, "i_count": 3, "system": "regions"},
            {"id": 1, "i_start": 3, "i_count": 3, "system": "skeletal"}])

    def settled(self, host):
        return all(index.ready or index.failed for index in (host.relations, host.depth_index, host.section_index))

    def test_surface_samples_are_computed_once_at_startup(self):
        real_save, gate, computed = app.relations.save_npz, threading.Event(), []

        def save(path, **arrays):
            computed.append(path)
            gate.wait(10)
            real_save(path, **arrays)

        host = StartupHost(self.ds)
        with patch("app.relations.save_npz", save):
            host._on_gl_ready()
            try:
                deadline = time.monotonic() + 0.3
                while time.monotonic() < deadline:
                    QAPP.processEvents()
                    time.sleep(0.005)
                while_relations_runs = len(computed), host.depth_index.ready or host.section_index.ready
            finally:
                gate.set()
            pump_until(lambda: self.settled(host))
        self.assertEqual(while_relations_runs, (1, False), "only relations samples the surfaces while it runs")
        self.assertEqual(len(computed), 1, "depth and section reuse the cached samples")
        self.assertTrue(host.relations.ready and host.depth_index.ready and host.section_index.ready)
        np.testing.assert_array_equal(host.section_index.owner, [0, 0, 0, 1, 1, 1])

    def test_relations_failure_still_brings_up_depth_and_section(self):
        host = StartupHost(self.ds)
        with patch("app.relations.sample_points", side_effect=OSError("atlas unreadable")):
            host._on_gl_ready()
            pump_until(lambda: self.settled(host))
        self.assertTrue(host.relations.failed)
        self.assertTrue(host.depth_index.ready and host.section_index.ready)


if __name__ == "__main__":
    unittest.main()
