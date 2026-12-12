"""Small CPU-only checks. No QApplication, model loading, graphics device or network."""
from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image

from tools.perf import native_parity as parity


class NativeParityTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.before, self.after, self.diff = (self.root / x for x in ("before", "after", "diff"))

    def test_absolute_rgb_deltas_are_exact_and_include_tiny_changes(self):
        a = Image.new("RGB", (5, 3), (100, 100, 100))
        a.save(self.before, "PNG")
        a.putpixel((1, 2), (99, 100, 100))
        a.putpixel((3, 1), (100, 91, 112))
        a.save(self.after, "PNG")
        diff = self.root / "delta.png"
        result = parity.compare_png(self.before, self.after, diff)
        self.assertFalse(result["equal"])
        self.assertEqual(result["changed_pixels"], 2)
        self.assertEqual(result["pixels"], 15)
        self.assertEqual(result["over_1"], 1)
        self.assertEqual(result["over_8"], 1)
        self.assertEqual(result["bbox_xyxy_exclusive"], (1, 1, 4, 3))
        self.assertEqual(result["max_channel_delta"], 12)
        self.assertAlmostEqual(result["mean_abs_rgb"], 22 / 45)
        with Image.open(diff) as delta:
            self.assertEqual(delta.getpixel((3, 1)), (0, 9, 12))

    def test_no_resampling(self):
        for path, size in [(self.before, (3, 2)), (self.after, (2, 3))]:
            Image.new("RGB", size).save(path, "PNG")
        result = parity.compare_png(self.before, self.after, self.diff)
        self.assertFalse(result["equal"])
        self.assertEqual(result["error"], "size mismatch")
        self.assertFalse(self.diff.exists())

    def fixture(self, path):
        path.mkdir()
        pages = {}
        for name in parity.PAGES:
            Image.new("RGB", (3, 2), (30, 60, 90)).save(path / f"{name}.png")
            pages[name] = {"stable": True, "state": {"selected": [4]},
                           "layout": {"rail": {"bounds_xywh": [0, 0, 1, 2]}}}
        data = {"schema": parity.SCHEMA, "complete": True, "pages": pages,
                "environment": {"dpr": 1}, "source": {"tree": str(path)}}
        parity.write_json(path / "capture.json", data)
        return data

    def compare_pair(self):
        with redirect_stdout(StringIO()):
            code = parity.compare(self.before, self.after, self.diff)
        return code, json.loads((self.diff / "comparison.json").read_text("utf-8"))

    def test_distinct_sources_can_match_and_output_is_never_reused(self):
        self.fixture(self.before)
        self.fixture(self.after)
        code, data = self.compare_pair()
        self.assertEqual(code, 0)
        self.assertTrue(data["equal"])
        self.assertEqual(data["pages"]["atlas"]["pixels"]["changed_pixels"], 0)
        with self.assertRaises(FileExistsError):
            self.compare_pair()

    def test_same_pixels_do_not_hide_changed_state_or_layout_or_unstable_page(self):
        self.fixture(self.before)
        data = self.fixture(self.after)
        data["environment"]["dpr"] = 2
        data["pages"]["atlas"]["layout"]["rail"]["bounds_xywh"][2] += 1
        data["pages"]["atlas"]["layout"]["button"] = {}
        data["pages"]["lessons"]["layout"] = {}
        data["pages"]["closeup"]["state"]["selected"] = [9]
        data["pages"]["models"]["stable"] = False
        parity.write_json(self.after / "capture.json", data)
        code, report = self.compare_pair()
        self.assertEqual(code, 1)
        self.assertIn("dpr", report["environment"]["changed"])
        pages = report["pages"]
        self.assertIn("rail", pages["atlas"]["layout"]["changed"])
        self.assertEqual(pages["atlas"]["layout"]["added"], ["button"])
        self.assertEqual(pages["lessons"]["layout"]["removed"], ["rail"])
        self.assertEqual(pages["closeup"]["state"]["changed"]["selected"]["before"], [4])
        for key in ("atlas", "lessons", "closeup", "models"):
            self.assertFalse(pages[key]["equal"])

    def test_incomplete_or_missing_page_rejected_even_if_both_trees_lack_it(self):
        data = self.fixture(self.before)
        data["complete"] = False
        parity.write_json(self.before / "capture.json", data)
        with self.assertRaises(RuntimeError):
            parity.load_capture(self.before)
        data["complete"] = True
        del data["pages"]["closeup"]
        parity.write_json(self.before / "capture.json", data)
        with self.assertRaises(RuntimeError):
            parity.load_capture(self.before)

    def test_environment_does_not_inherit_profiles_or_renderer_experiments(self):
        with patch.dict(os.environ, {"AE_INSTALL_BASE": "outside", "ANATOMY_CAMERA_FEED": "on",
                                    "ANATOMY_CULL": "off", "QT_QPA_PLATFORM": "offscreen",
                                    "PYTHONPATH": "outside", "WGPU_BACKEND_TYPE": "vulkan"}):
            env = parity.isolated_environment(self.root, "intel", "wgpu")
            self.assertEqual(os.environ["ANATOMY_CAMERA_FEED"], "on")
            for key in ("AE_INSTALL_BASE", "ANATOMY_CAMERA_FEED", "ANATOMY_CULL", "QT_QPA_PLATFORM",
                        "PYTHONPATH", "WGPU_BACKEND_TYPE"):
                self.assertNotIn(key, env)
            for key in ("APPDATA", "HOME", "LOCALAPPDATA", "USERPROFILE", "TMP", "TEMP"):
                self.assertEqual(Path(env[key]), self.root)
            self.assertEqual(env["ANATOMY_WGPU_ADAPTER"], "intel")
            self.assertEqual(env["OPENBLAS_NUM_THREADS"], "1")

    def test_python_audit_guard_in_disposable_process(self):
        self.before.mkdir()
        self.after.mkdir()
        program = """
import sys
from pathlib import Path
from tools.perf.native_parity import guard_io
root = Path(sys.argv[1])
errors = []
guard_io(root / 'before', root / 'after', errors)
(root / 'after' / 'ok.txt').write_text('ok')
for f in (lambda: (root / 'outside.txt').write_text('blocked'),
          lambda: sys.audit('socket.connect'), lambda: sys.audit('socket.getaddrinfo'),
          lambda: (root / 'after' / 'ok.txt').replace(root / 'outside.txt')):
    try:
        f()
    except PermissionError:
        continue
    raise RuntimeError('audit event unexpectedly allowed')
assert len(errors) == 4
"""
        subprocess.run([sys.executable, "-B", "-c", program, str(self.root)],
                       cwd=Path(parity.__file__).resolve().parents[2], check=True, timeout=10)
        self.assertFalse((self.root / "outside.txt").exists())

    def test_render_complete_is_distinct_from_latest_frame_presented(self):
        view = SimpleNamespace(isVisible=lambda: True, renderer=SimpleNamespace(frame_ok=True),
                               camera=SimpleNamespace(animating=False), interactive_ready=True,
                               present_mode="async", _dirty=False, _pending=lambda: False,
                               _frame=2, _shown_frame=0)
        self.assertFalse(parity.scene_ready(view))
        view._shown_frame = 1
        self.assertTrue(parity.scene_ready(view))
        view._blitted_frame = 0
        self.assertFalse(parity.scene_ready(view))
        view._blitted_frame = 1
        view._dirty = True
        self.assertFalse(parity.scene_ready(view))
        view.graphics_error = "model failed"
        with self.assertRaisesRegex(RuntimeError, "model failed"):
            parity.scene_ready(view)


if __name__ == "__main__":
    unittest.main()
