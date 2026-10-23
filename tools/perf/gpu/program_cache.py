"""Root-only, Git-free 4K post/final sharing A/B, including fresh-renderer reuse.

Import and --help are CPU only. --run-gpu requires root's serial GPU slot.
The same source and exact device run sharing=0 then sharing=1, two sequential
fresh renderers each. First and second frames are captured before any warmup,
with normal GI/history and identical ordered selection/OIT/cut/hide transitions.
Images and semantic reads happen AFTER queue-completed frame timings.

  python -B tools/perf/gpu/program_cache.py --run-gpu --size 3840 2160 --samples 4 --instrument --out logs/program-cache

Copy the working source tree to M5; no Git checkout, reference revision, Qt
window, GPU timestamp calibration, or network access is required. The default
small synthetic fixture exercises animation at stage 0 and static compression
at stages 1/2. --model/--catalog opt into a supplied model (assets read only).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CASES = ("normal_fit", "normal_orbit", "ghost_selection", "selection", "cut", "hidden", "shown", "restore", "cut_repeat")
CREATE_METHODS = tuple("create_" + kind for kind in (
    "shader_module", "bind_group_layout", "pipeline_layout", "render_pipeline", "compute_pipeline"))


class CreationMeter:
    """Optional serial diagnostic: native creation counts/time, all program families."""

    def __init__(self, device, enabled):
        self.device, self.enabled = device, enabled
        self.counts, self.seconds = Counter(), Counter()
        self.stack = ExitStack()

    def __enter__(self):
        if self.enabled:
            for name in CREATE_METHODS:
                original = getattr(self.device, name)
                def measured(_name=name, _original=original, **descriptor):
                    start = time.perf_counter()
                    try:
                        return _original(**descriptor)
                    finally:
                        self.counts[_name] += 1
                        self.seconds[_name] += time.perf_counter() - start
                self.stack.enter_context(patch.object(self.device, name, measured))
        return self

    def snapshot(self):
        return {"counts": dict(self.counts), "seconds": dict(self.seconds)}

    def __exit__(self, *args):
        return self.stack.__exit__(*args)


def delta(before, after):
    return {field: {key: values.get(key, 0) - before.get(field, {}).get(key, 0)
                    for key in values} for field, values in after.items()}


def animate_frame(model, frame_state, phase):
    # Static procedural models expose the method but have no animation payload.
    if getattr(model, "anim_vertices", None) is not None and callable(getattr(model, "anim_frame", None)):
        frame_state.anim_t = phase
        frame_state.anim_frame = model.anim_frame(phase)


def owned_stats(renderer):
    caches = {renderer.post._programs, renderer._final_programs}
    counts, seconds = Counter(), Counter()
    for cache in caches:
        stats = cache.statistics()
        counts.update(stats["counts"])
        seconds.update(stats["create_seconds"] or {})
    return {"counts": dict(counts), "seconds": dict(seconds)}


def compare_arrays(actual, reference):
    """Strict IDs/depth/picks; color differences remain explicit review evidence."""
    from tools.perf.gpu.oit_features import metrics
    result = {name: metrics(actual[name], reference[name]) for name in actual}
    semantic = all(m["equal"] and not m.get("nonfinite_values", 0)
                   for name, m in result.items() if name != "color")
    finite = all(not m.get("nonfinite_values", 0) and not m.get("shape_mismatch") for m in result.values())
    exact = finite and all(m["equal"] for m in result.values())
    # This optimization changes no arithmetic. A difference is reviewable, not
    # automatic permission to accept arbitrary spatial or radiometric changes.
    return {"metrics": result, "semantic_passed": bool(semantic and finite), "exact": bool(exact),
            "visual_review_needed": bool(not exact and semantic and finite)}


def capture(r, target, size, pixels=None):
    import numpy as np
    ids, flags = r.read_ids()
    depth = r.read_depth()
    if ids is None or depth is None:
        raise AssertionError("no completed semantic frame")
    if pixels is None:
        pixels = [(int(size[0] * x), int(size[1] * y)) for y in (.25, .5, .75) for x in (.25, .5, .75)]
        visible = np.flatnonzero(ids >= 0)
        if len(visible):
            pixels += [(int(i % size[0]), int(i // size[0])) for i in
                       visible[np.linspace(0, len(visible) - 1, min(9, len(visible)), dtype=int)]]
    picks = [[item, *([-1e300] * 3 if point is None else point), int(cap)]
             for item, point, cap in (r.pick(int(x), int(y)) for x, y in pixels)]
    return {"color": r.read_final(target, size), "ids": ids, "flags": flags, "depth": depth,
            "picks": np.asarray(picks), "pick_pixels": np.asarray(pixels)}


def acceptance(rows, reuse, timing_only=False):
    semantic = bool(rows) and all(row["checks_passed"] for row in rows)
    if not timing_only:
        semantic &= all(row.get("comparison", {}).get("semantic_passed", True) for row in rows)
    review = any(row.get("comparison", {}).get("visual_review_needed", False) for row in rows)
    exact = not timing_only and semantic and all(row.get("comparison", {}).get("exact", True) for row in rows)
    return {"passed": bool(semantic and reuse and not review), "semantic_passed": bool(semantic),
            "zero_recreated_post_final_creations": bool(reuse), "exact": bool(exact),
            "visual_review_needed": review, "parity_run": not timing_only}


def run_stage(args, stage):
    import numpy as np
    import wgpu
    from app.gpu.device import get_gpu, wait_idle
    from app.gpu.program_cache import program_cache
    from app.gpu.renderer import WgpuRenderer
    from app.viewer.camera import OrbitCamera
    from tools.perf.gpu import portable_viewer as portable
    from tools.perf.gpu.oit_features import make_fixture

    output = args.out / f"stage{stage}"
    output.mkdir(parents=True, exist_ok=True)
    size = tuple(args.size)
    hashes = portable.source_provenance()
    hashes["tools/perf/gpu/program_cache.py"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    gpu = get_gpu()
    name = gpu.name.lower()
    if not (("rtx" in name and "3080" in name) or ("apple" in name and "m5" in name and gpu.backend == "Metal")):
        raise RuntimeError(f"This experiment targets M5/Metal or RTX 3080 only; got {gpu.info}")
    if args.model:
        model, model_info = portable.load_model(args.model, args.catalog, output)
    else:
        model = make_fixture(output, animated=stage == 0)
        model_info = {"fixture": True, "animated": stage == 0, "triangles": int(model.triangle_count)}
    counts = np.zeros(len(model.items), np.int64)
    for part in model.parts:
        if part.visible:
            counts[part.item] += part.count
    if not len(counts) or not counts.max():
        raise ValueError("model has no visible parts")
    initial_focus = int(counts.argmax())
    report = {"size": size, "requested_samples": args.samples, "requested_stage": stage,
              "device": gpu.info, "model": model_info, "source_sha256": hashes, "instrumented": args.instrument,
              "notes": ["Same exact device; sequential fresh renderers; no rendered warmup or history reset.",
                        "Sharing=0 precedes sharing=1. Driver caches may already be warm; no cold-driver speedup claim.",
                        "Frame completion excludes image/ID/depth/pick readback; creation time is CPU wall time.",
                        "Offscreen render-to-completion is not GUI presentation or event-loop heartbeat latency."],
              "instances": [], "frames": []}
    def save():
        (output / "results.json").write_text(json.dumps(report, indent=2, default=portable.json_default,
                                                       allow_nan=False) + "\n", encoding="utf-8")

    cached_recreate_creates = None
    for enabled in (0, 1):
        os.environ["ANATOMY_GPU_PROGRAM_CACHE"] = str(enabled)
        if enabled:
            program_cache(gpu.device).clear()  # cold application library, not a cold driver
        for index in (1, 2):
            label = f"{'on' if enabled else 'off'}-renderer{index}"
            r, target = None, None
            with CreationMeter(gpu.device, args.instrument) as meter:
                native_before = meter.snapshot()
                if enabled:
                    stat = program_cache(gpu.device).statistics()
                    owned_before = {"counts": stat["counts"], "seconds": stat["create_seconds"] or {}}
                else:
                    owned_before = {"counts": {}, "seconds": {}}
                start = time.perf_counter()
                try:
                    r = WgpuRenderer(gpu, profile=False)
                    constructed = time.perf_counter()
                    r.set_model(model)
                    wait_idle(gpu)
                    uploaded = time.perf_counter()
                    if int(r.geom.stage) != stage:
                        raise AssertionError(f"requested stage {stage}, got {r.geom.stage}; compression requires a static model")
                    instance = {"label": label, "constructor_ms": (constructed-start)*1000,
                                "set_model_complete_ms": (uploaded-constructed)*1000,
                                "setup_post_final": delta(owned_before, owned_stats(r)),
                                "setup_all_programs": delta(native_before, meter.snapshot()) if args.instrument else None}
                    report["instances"].append(instance)
                    target = gpu.device.create_texture(size=(*size, 1), format="rgba8unorm",
                                 usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC)
                    focus = initial_focus
                    for case_index, name in enumerate(CASES):
                        actual_name = "cut" if name == "cut_repeat" else name
                        camera = OrbitCamera()
                        camera.frame_bounds(model.bounds_min, model.bounds_max, size[0]/size[1],
                                            yaw=.45 if name == "normal_orbit" else .2, pitch=.15, duration=0)
                        camera.snap()
                        fs, settings = portable.case_state(actual_name, model, focus, args.samples, args.appearance)
                        animate_frame(model, fs, .06 * case_index)
                        for frame in range(1, args.frames + 1):
                            owned, native = owned_stats(r), meter.snapshot()
                            begin = time.perf_counter()
                            r.render(target, size, camera, settings, fs)
                            submitted = time.perf_counter()
                            wait_idle(gpu)
                            completed = time.perf_counter()
                            row = {"instance": label, "case": name, "frame": frame,
                                   "submit_ms": (submitted-begin)*1000, "completion_ms": (completed-begin)*1000,
                                   "post_submit_wait_ms": (completed-submitted)*1000,
                                   "post_final": delta(owned, owned_stats(r)),
                                   "all_programs": delta(native, meter.snapshot()) if args.instrument else None,
                                   "actual_samples": r.samples, "geometry_stage": int(r.geom.stage),
                                   "bounce": settings.bounce, "ao": settings.ao,
                                   "clip_on": list(fs.clip_on), "selected": sorted(fs.selected),
                                   "oit_draws": r.oit.last_draws,
                                   "checks_passed": bool(r.frame_ok and r.samples == args.samples)}
                            if not r.frame_ok:
                                raise AssertionError(f"renderer rejected {label}/{name}/{frame}")
                            if case_index == 0 and frame == 1:
                                # No capture work precedes this setup-to-first-completed-frame interval.
                                instance["setup_to_first_frame_complete_ms"] = (completed-start)*1000
                            if not args.timing_only:
                                baseline = output / f"reference-{name}-{frame}.npz"
                                reference = None
                                if enabled or index == 2:
                                    with np.load(baseline, allow_pickle=False) as archive:
                                        reference = {key: archive[key] for key in archive.files}
                                arrays = capture(r, target, size, None if reference is None else reference["pick_pixels"])
                                ids, depth = arrays["ids"], arrays["depth"]
                                checks = {"shape": ids.shape == depth.shape == (size[1], size[0]),
                                          "valid_ids": bool(((ids >= -1) & (ids < len(model.items))).all()),
                                          "finite_depth": bool(np.isfinite(depth).all()),
                                          "nonnegative_depth": bool((depth >= 0).all()),
                                          "valid_picks": bool(np.isfinite(arrays["picks"]).all() and
                                              ((arrays["picks"][:, 0] >= -1) & (arrays["picks"][:, 0] < len(model.items))).all())}
                                row["cap_pixels"] = int(np.count_nonzero(arrays["flags"] & 2))
                                if name == "hidden":
                                    checks["hidden_item_absent"] = not bool((ids == focus).any())
                                if name in ("normal_fit", "shown", "restore"):
                                    checks["model_visible"] = bool((ids >= 0).any())
                                if name == "shown":
                                    checks["focus_restored"] = bool((ids == focus).any())
                                if case_index == 0 and frame == 1:
                                    visible, numbers = np.unique(ids[ids >= 0], return_counts=True)
                                    if len(visible):
                                        focus = int(visible[numbers.argmax()])
                                row["checks"] = checks
                                row["checks_passed"] &= all(checks.values())
                                if reference is None:
                                    np.savez_compressed(baseline, **arrays)
                                else:
                                    row["comparison"] = compare_arrays(arrays, reference)
                                if args.save_images or row.get("comparison", {}).get("visual_review_needed"):
                                    portable.write_png(output / f"{label}-{name}-{frame}.png", arrays["color"])
                                del arrays, reference
                            report["frames"].append(row)
                            save()
                    total = delta(owned_before, owned_stats(r))
                    instance["total_post_final"] = total
                    instance["cache"] = r._final_programs.statistics()
                    if enabled and index == 2:
                        cached_recreate_creates = sum(value for key, value in total["counts"].items() if key.startswith("create_"))
                    print(f"{label} stage {stage}: setup-to-first-frame {instance['setup_to_first_frame_complete_ms']:.2f} ms", flush=True)
                finally:
                    if r is not None:
                        wait_idle(gpu)
                        r.release()
                    if target is not None:
                        target.destroy()
                    r = target = None
            gc.collect()  # prior renderer gone; the exact device owns reusable programs
    report["acceptance"] = acceptance(report["frames"], cached_recreate_creates == 0, args.timing_only)
    after = portable.source_provenance()
    after["tools/perf/gpu/program_cache.py"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    report["source_unchanged"] = hashes == after
    report["acceptance"]["passed"] &= report["source_unchanged"]
    save()
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-gpu", action="store_true")
    parser.add_argument("--size", nargs=2, type=int, default=[3840, 2160])
    parser.add_argument("--samples", type=int, choices=[1, 4], default=4)
    parser.add_argument("--stages", nargs="+", type=int, choices=[0, 1, 2], default=[0])
    parser.add_argument("--frames", type=int, default=2, help="at least first and second frames per transition")
    parser.add_argument("--model")
    parser.add_argument("--catalog", action="store_true")
    parser.add_argument("--appearance", choices=["specimen", "harness-defaults"], default="specimen")
    parser.add_argument("--instrument", action="store_true", help="CPU creation wall times and all-family native counts")
    parser.add_argument("--save-images", action="store_true")
    parser.add_argument("--timing-only", action="store_true", help="skip semantic/image readbacks; no parity claim")
    parser.add_argument("--out", type=Path, default=ROOT / "logs/program-cache")
    args = parser.parse_args(argv)
    if not args.run_gpu:
        parser.error("GPU execution requires --run-gpu and root's serial GPU slot")
    if min(args.size) < 1 or args.frames < 2:
        parser.error("positive dimensions and at least two frames required")
    if args.catalog and not args.model:
        parser.error("--catalog requires --model")
    if os.environ.get("ANATOMY_WGPU_LIMITS"):
        parser.error("use actual M5/RTX 3080 device limits, without emulation")
    results = []
    # Restore diagnostic environment even if a native compile/render fails.
    with patch.dict(os.environ, {"ANATOMY_PREPARED_CACHE": "off", "ANATOMY_GPU_PROGRAM_CACHE_PROFILE": str(int(args.instrument))}):
        for stage in args.stages:
            os.environ["ANATOMY_GEOM_COMPRESS"] = {0: "off", 1: "stage1", 2: "on"}[stage]
            os.environ["ANATOMY_CULL"] = "off" if stage == 0 else "plain"
            results.append(run_stage(args, stage))
    for result in results:
        print(json.dumps(result["acceptance"], indent=2))
    return 0 if all(r["acceptance"]["passed"] for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
