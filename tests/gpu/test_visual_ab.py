"""CPU-only checks for the independent WGPU comparison harness. No application imports."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from tools.perf.gpu import visual_ab as ab


class VisualABTests(unittest.TestCase):
    def test_exact_depth_even_when_signed_zero(self):
        a = np.array([[0, 1]], np.float32)
        b = np.array([[-0.0, np.nextafter(np.float32(1), np.float32(2))]], np.float32)
        row, _ = ab.compare_plane([a, a, b, b])
        self.assertEqual(row["stable_ab"], 2)
        self.assertGreater(row["max_abs_ab"], 0)
        self.assertEqual(row["aa"], 0)

    def test_distinguishes_control_noise_at_same_pixel(self):
        a = np.zeros((1, 4), np.uint32)
        a2 = np.array([[2, 0, 0, 0]], np.uint32)
        b = np.array([[3, 4, 0xFFFFFFFF, 0]], np.uint32)
        b2 = np.array([[3, 0, 0xFFFFFFFF, 8]], np.uint32)
        row, mask = ab.compare_plane([a, a2, b, b2])
        self.assertEqual([row[k] for k in ("ab", "aa", "bb", "ab_repeat", "stable_ab")], [3, 1, 2, 3, 1])
        self.assertEqual(row["max_abs_ab"], 4294967295)
        self.assertEqual(row["examples"][2]["xy"], [2, 0])
        self.assertTrue(mask.all())

    def test_rgba_counts_pixels_and_no_unsigned_wrap(self):
        a = np.zeros((1, 3, 4), np.uint8)
        b = a.copy()
        b[0, 1, :3] = [255, 1, 3]
        b[0, 2, 3] = 1
        row, mask = ab.compare_plane([a, a, b, b])
        self.assertEqual(row["ab"], 2)
        self.assertEqual(row["max_abs_ab"], 255)
        self.assertEqual(mask.tolist(), [[False, True, True]])

    def test_disallow_broadcast_or_dtype_conversion(self):
        a = np.ones((1, 1), np.float32)
        for b in (a.astype(np.float64), np.ones((1, 2), np.float32)):
            with self.assertRaises(ValueError):
                ab.changed(a, b)

    def test_replay_targets_are_visible_and_deterministic(self):
        ids = np.array([[-1, 5, 5], [3, -1, 3]], np.int32)
        self.assertEqual(ab.targets(ids), (3, 5))
        flags = np.zeros_like(ids)
        flags[0, 1] = 2
        self.assertIn([1, 0], ab.probe_points(ids, flags, 3))
        with self.assertRaises(RuntimeError):
            ab.targets(ids[:1])

    def test_child_uses_isolated_settings_and_no_inherited_app_overrides(self):
        with patch.dict(os.environ, {"ANATOMY_CULL": "off", "AE_LOCAL_MODEL_LIBRARY": "parent",
                                     "QT_SCREEN_SCALE_FACTORS": "3"}):
            env = ab.child_env(Path("isolated"), "Intel")
        self.assertNotIn("ANATOMY_CULL", env)
        self.assertNotIn("QT_SCREEN_SCALE_FACTORS", env)
        self.assertEqual(env["ANATOMY_WGPU_ADAPTER"], "Intel")
        self.assertEqual(env["LOCALAPPDATA"], "isolated")
        self.assertNotEqual(env["AE_LOCAL_MODEL_LIBRARY"], "parent")

    def test_grid_only_mismatch_and_native_diff_files(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            facts = []
            for i, role in enumerate(ab.ROLES):
                (out / role).mkdir()
                arrays = {k: np.zeros((2, 3), np.int32) for k in ab.PLANES}
                arrays["rgba"] = np.zeros((2, 3, 4), np.uint8)
                np.savez(out / role / "idle.npz", **arrays)
                facts.append({"size": [3, 2], "camera": [1], "probes": {"grid": i // 2}})
            row = ab.compare_frame(out, out, "idle", facts)
            self.assertEqual(row["different_any_pair"], 0)
            self.assertFalse(row["ok"])
            self.assertTrue(row["probe_mismatch"]["ab"])
            with Image.open(out / row["images"]["abs_rgb"]) as img:
                self.assertEqual(img.size, (3, 2))
                self.assertIsNone(img.getbbox())

    def test_stale_state_detected_even_if_trees_agree(self):
        frames = {key: dict(foreground=1, selected=1, primary=1, oit_draws=0, cut=0, size=[4, 2],
                            camera=key, rgba_sha256=key)
                  for key in ab.STATES}
        frames["hide"]["primary"] = 0
        frames["transparency"].update(primary=0, oit_draws=1)
        frames["clip"]["cut"] = 1
        frames["resize"]["size"] = [6, 4]
        self.assertEqual(ab.coverage(frames), [])
        frames["undo"]["primary"] = 0
        self.assertIn("hide/undo", ab.coverage(frames)[0])

    def test_portable_report_excludes_synthetic_pairs_and_records_crash(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "real").mkdir()
            row = dict(state="orbit", ok=True, images={"before": "a.png", "after": "b.png"},
                       planes={"rgba": {"ab": 0, "aa": 0}})
            ab.save_json(out / "real/comparison.json", {"frames": [row]})
            report = {"models": [dict(model="real", ok=True, comparison="real/comparison.json"),
                                 dict(model="synthetic", ok=False, error="capture failed")]}
            ab.report_records(out, report, "Intel")
            result = json.loads((out / "report.json").read_text(encoding="utf-8"))
            self.assertEqual([r["status"] for r in result["tests"]], ["pass", "fail"])
            self.assertEqual([r["before"] for r in result["screenshots"]], ["real/a.png"])
            self.assertEqual(result["evidence"][1]["path"], "summary.json")


if __name__ == "__main__":
    unittest.main()
