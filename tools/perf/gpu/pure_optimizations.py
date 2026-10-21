"""Offscreen before/after image and frame-time checks, without changing model files.

python tools/perf/gpu/pure_optimizations.py --models synthetic256,tongue_papillae --out logs/pure-optimizations
Loads the three original GPU Python modules from --baseline-ref using git, without changing the checkout.
Both versions run the same renderer settings, cameras, geometry and frame history, serially on one GPU.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
import hashlib
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import types

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np


def original_module(name, ref):
    path = f"app/gpu/{name}.py"
    source = subprocess.check_output(["git", "show", f"{ref}:{path}"], cwd=ROOT).decode("utf-8")
    module = types.ModuleType(f"app.gpu._baseline_{name}")
    module.__package__ = "app.gpu"
    module.__file__ = str(ROOT / path)
    sys.modules[module.__name__] = module
    exec(compile(source, module.__file__, "exec"), module.__dict__)
    return module


def baseline_renderer(ref):
    post, caps, renderer = [original_module(n, ref) for n in ("post", "caps", "renderer")]
    renderer.PostPasses, renderer.CapPasses = post.PostPasses, caps.CapPasses
    return renderer.WgpuRenderer


def load_model(name):
    if name.startswith("synthetic"):
        from tests.gpu.test_visibility_bundles import many_part_model
        return many_part_model(int(name.removeprefix("synthetic")))
    if name == "cut_fixture":
        from tools.perf.gpu.caps_parity import build_scene
        return build_scene()
    from app.viewer.catalog import load_catalog
    from app.viewer.model_loading import prepare_model
    from app.load_control import LoadToken
    return prepare_model(load_catalog()[name], LoadToken())


def camera_for(model, size):
    from app.viewer.camera import OrbitCamera
    camera = OrbitCamera()
    camera.frame_bounds(model.bounds_min, model.bounds_max, size[0] / size[1], yaw=0.3, pitch=0.2, duration=0)
    camera.snap()
    return camera


def target_for(gpu, size):
    import wgpu
    return gpu.device.create_texture(size=(*size, 1), format="rgba8unorm",
        usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC)


def stats(values):
    return {"median_ms": statistics.median(values), "p95_ms": float(np.percentile(values, 95))}


def run(name, classes, gpu, args):
    from app.gpu.device import wait_idle
    from app.viewer.renderer import FrameState, Settings
    model = load_model(name)
    settings = Settings(msaa=4)
    size = tuple(args.size)
    renderers = [c(gpu) for c in classes]
    targets = [target_for(gpu, size) for _ in renderers]
    result = {"model": name, "triangles": int(model.triangle_count), "parts": len(model.parts),
              "size": size, "settings": asdict(settings), "parity": [], "timing": {}}
    try:
        for r in renderers:
            r.set_model(model)
            r._probe_bundles = r._probe_backdrops = 0
            if hasattr(r, "_draw_plain_visibility"):
                original = r._draw_plain_visibility
                def draw(*a, _r=r, _original=original, **kw):
                    _original(*a, **kw)
                    _r._probe_bundles += int(_r._vis_bundle is not None and _r._vis_bundle[1] is not None)
                r._draw_plain_visibility = draw
            backdrop = r.post.run_backdrop
            def draw_bg(*a, _r=r, _original=backdrop, **kw):
                _r._probe_backdrops += 1
                return _original(*a, **kw)
            r.post.run_backdrop = draw_bg
        n = len(model.items)
        visible, ghost, alpha = np.ones(n, bool), np.zeros(n, bool), np.ones(n, np.float32)
        visible[0] = False
        ghost[min(1, n - 1)] = True
        alpha[0] = 0.5
        cut = float((np.asarray(model.bounds_min)[0] + np.asarray(model.bounds_max)[0]) * 0.5)
        clip = dict(clip_on=(True, False, False), clip_planes=((-1, 0, 0, cut), (0, 1, 0, 0), (0, 0, 1, 0)))
        states = [("normal", FrameState()), ("selected", FrameState(selected=frozenset({0}))),
                  ("hidden", FrameState(visible=visible)), ("ghost", FrameState(ghost=ghost)),
                  ("alpha", FrameState(alpha=alpha)), ("cut", FrameState(**clip)),
                  ("cut_selected", FrameState(**clip, selected=frozenset({0}), hovered=min(1, n - 1))),
                  ("restored", FrameState())]
        camera = camera_for(model, size)
        for label, fs in states:
            # Compare the first changed frame too: warm-up alone can conceal a one-frame stale cache.
            for frame in range(4):
                pictures = []
                for r, target in zip(renderers, targets):
                    r.render(target, size, camera, settings, fs)
                    picture = (r.read_final(target, size), *r.read_ids())
                    if args.deep_parity:
                        triangle = r.read_triangles()
                        # All depths and packed triangle IDs; sampled original primitive/LOD mapping avoids
                        # spending most of a 4K test in the diagnostic helper's per-pixel Python conversion.
                        sy, sx = max(size[1] // 48, 1), max(size[0] // 64, 1)
                        picture += (r.read_depth(), triangle, *r.triangle_info(triangle[::sy, ::sx]))
                    pictures.append(picture)
                differences = [int(np.count_nonzero(a != b)) for a, b in zip(*pictures)]
                result["parity"].append({"state": label, "frame": frame, "differences": differences})
                if any(differences):
                    detail = {"model": name, "state": label, "frame": frame, "differences": differences,
                              "max_abs": [float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64)))) for a, b in zip(*pictures)]}
                    (args.out / "failure.json").write_text(json.dumps(detail, indent=2), encoding="utf-8")
                    raise AssertionError(f"{name} {label} frame {frame}: {differences}")
            if args.images and label in ("normal", "cut"):
                from PIL import Image
                for suffix, picture in zip(("before", "after"), pictures):
                    Image.fromarray(picture[0]).save(args.out / f"{name}-{label}-{suffix}.png")
        if not args.parity_only:
            for mode in ("orbit", "cut_orbit"):
                times = [{"encode": [], "completed": []} for _ in renderers]
                counters = [Counter() for _ in renderers]
                histories = [Counter() for _ in renderers]
                fs = FrameState(**clip) if mode == "cut_orbit" else FrameState()
                # Alternate run order each round; each version follows the same camera trajectory.
                for repeat in range(args.rounds):
                    for ri in ([0, 1] if repeat % 2 == 0 else [1, 0]):
                        r, target = renderers[ri], targets[ri]
                        camera = camera_for(model, size)
                        for _ in range(6):
                            r.render(target, size, camera, settings, fs)
                        wait_idle(gpu)
                        for i in range(args.frames):
                            camera.yaw = 0.3 + 0.002 * i
                            camera.snap()
                            start = time.perf_counter()
                            bundle_before, bg_before = r._probe_bundles, r._probe_backdrops
                            r.render(target, size, camera, settings, fs)
                            encoded = time.perf_counter()
                            wait_idle(gpu)
                            finish = time.perf_counter()
                            times[ri]["encode"].append((encoded - start) * 1000)
                            times[ri]["completed"].append((finish - start) * 1000)
                            counters[ri]["bundle_replays"] += r._probe_bundles - bundle_before
                            counters[ri]["backdrop_passes"] += r._probe_backdrops - bg_before
                            levels, counts = np.unique(r._level_arr, return_counts=True)
                            state = (bool(r.culled_frame), len(r.last_draws), tuple(zip(levels.tolist(), counts.tolist())))
                            histories[ri][state] += 1
                result["timing"][mode] = [{**{key: stats(value) for key, value in row.items()}, **counters[i],
                    "frame_states": [{"culled": k[0], "draw_slots": k[1], "lod_histogram": k[2], "frames": n}
                                     for k, n in histories[i].items()]} for i, row in enumerate(times)]
        result["samples"] = renderers[-1].samples
        result["draw_slots"] = len(renderers[-1].last_draws)
        result["culled_frame"] = renderers[-1].culled_frame
        return result
    finally:
        for r in renderers:
            r.release()
        for target in targets:
            target.destroy()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", default="synthetic256,cut_fixture,tongue_papillae")
    p.add_argument("--baseline-ref", default="d5f522fa")
    p.add_argument("--out", type=Path, default=Path("logs/pure-optimizations"))
    p.add_argument("--size", nargs=2, type=int, default=(1280, 800))
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--frames", type=int, default=24)
    p.add_argument("--images", action="store_true")
    p.add_argument("--parity-only", action="store_true")
    p.add_argument("--deep-parity", action="store_true")
    p.add_argument("--baseline-control", action="store_true", help="compare two untouched baseline renderers")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("ANATOMY_PREPARED_CACHE", "off")
    from app.gpu.device import get_gpu
    from app.gpu.renderer import WgpuRenderer
    gpu = get_gpu()
    classes = [baseline_renderer(args.baseline_ref), WgpuRenderer]
    if args.baseline_control:
        classes[1] = classes[0]
    sources = [ROOT / f"app/gpu/{name}.py" for name in ("renderer", "post", "caps")]
    hashes = lambda: {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources}
    result = {"baseline": args.baseline_ref, "gpu": gpu.info, "source_sha256": hashes(),
              "timing_order": ["baseline", "baseline" if args.baseline_control else "optimized"], "synchronization": "app.gpu.device.wait_idle (included in completed)",
              "parity_channels": ["rgb", "item_id", "flags"] + (["depth", "packed_triangle", "part", "lod", "original_triangle"] if args.deep_parity else []),
              "environment": {k: v for k, v in os.environ.items() if k.startswith(("ANATOMY_CULL", "ANATOMY_GEOM", "ANATOMY_SHADE", "ANATOMY_AO", "ANATOMY_RENDER_BUNDLES", "ANATOMY_WGPU"))},
              "models": []}
    for name in args.models.split(","):
        row = run(name, classes, gpu, args)
        result["models"].append(row)
        (args.out / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps({k: row[k] for k in ("model", "triangles", "parts", "size", "timing", "samples", "draw_slots", "culled_frame")}), flush=True)
    if hashes() != result["source_sha256"]:
        raise RuntimeError("Renderer source changed during this benchmark; rerun after edits finish")


if __name__ == "__main__":
    main()
