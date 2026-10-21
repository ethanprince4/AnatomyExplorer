"""Exact output and CPU timing comparison for atlas cut-label placement.

Synthetic fixtures exercise small label sets and shared authored fallbacks. These
measure the complete label-placement method, not rendered-frame or atlas FPS.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import statistics
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from app.viewport import Viewport
from tests.test_atlas_cut_label_counts import viewport


def baseline_method(ref):
    source = subprocess.check_output(["git", "show", f"{ref}:app/viewport.py"], cwd=ROOT, text=True)
    tree = ast.parse(source)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Viewport")
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_update_cut_pixel_labels")
    module = ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[]))
    namespace = {"np": np, "re": re}
    exec(compile(module, f"<{ref}:cut-labels>", "exec"), namespace)
    return namespace[fn.name]


def run(func, view):
    view._cut_label_pixels = None
    view._structure_labels = []
    view._structure_label_metadata = {}
    view._label_specimen_bounds = None
    func(view)
    return view._structure_labels, view._structure_label_metadata, view._label_specimen_bounds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-ref", default="d5f522fa")
    parser.add_argument("--out", type=Path, default=Path("logs/atlas-cut-labels.json"))
    args = parser.parse_args()
    before, after = baseline_method(args.baseline_ref), Viewport._update_cut_pixel_labels
    rng = np.random.default_rng(20261021)
    for case in range(150):
        ids = np.zeros((96, 128), dtype=np.int32)
        for sid in range(1, 9):
            y, x = rng.integers(0, 75), rng.integers(0, 100)
            h, w = rng.integers(1, 20), rng.integers(1, 25)
            ids[y:y + h, x:x + w] = sid
        groups = []
        for index in range(12):
            members = list(map(int, rng.integers(0, 40, size=rng.integers(0, 14))))
            pin = (float(rng.integers(-10, 140)), float(rng.integers(-10, 110))) if rng.random() < .65 else None
            groups.append((f"{index + 1}  Tissue {index}", members, False, pin))
        assert run(before, viewport(ids, groups)) == run(after, viewport(ids, groups)), case

    ids = np.zeros((800, 1280), dtype=np.int32)
    ids[300:370, 500:570] = 1
    ids[400:470, 700:770] = 2
    cases = {
        "one-unpinned": [("Tissue", [0], False)],
        "eight-unpinned": [(f"Tissue {i}", [i], False) for i in range(8)],
        "32-unpinned": [(f"Tissue {i}", [i], False) for i in range(32)],
        "128-fallbacks-unpinned": [("Tissue", list(range(8, 136)) + [0], False)],
        "128-fallbacks-pinned": [("Tissue", list(range(8, 136)) + [0, 1], False, (650, 390))],
        "eight-shared-fallback-groups": [(f"Tissue {i}", list(range(8, 136)) + [0], False) for i in range(8)],
    }
    result = {"baseline": args.baseline_ref, "random_exact_cases": 150, "size": [1280, 800],
              "rounds": 9, "iterations_per_round": 3,
              "viewport_sha256": hashlib.sha256((ROOT / "app/viewport.py").read_bytes()).hexdigest(), "cases": []}
    for name, groups in cases.items():
        views = [viewport(ids, groups), viewport(ids, groups)]
        funcs, samples = (before, after), [[], []]
        assert run(before, views[0]) == run(after, views[1]), name
        for repeat in range(9):
            for i in ((0, 1) if repeat % 2 == 0 else (1, 0)):
                start = perf_counter()
                for _ in range(3):
                    run(funcs[i], views[i])
                samples[i].append((perf_counter() - start) * 1000 / 3)
        times = list(map(statistics.median, samples))
        row = {"case": name, "before_ms": times[0], "after_ms": times[1], "speedup": times[0] / times[1]}
        result["cases"].append(row)
        print(json.dumps(row), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
