"""Portable, offscreen viewer measurements. Import, --help and --inspect-model are CPU only.

Root owns the serial GPU slot; GPU execution requires --run-gpu. No Qt application
or widget is created. The default is 3840x2160, requested 4x MSAA, 16 timed frames
per performance case. Actual MSAA/backend are always reported. Normal renderer
quality, geometry compression, culling and LOD policies remain in effect.
Appearance defaults to the current app's specimen palette, model look defaults,
and opening shadow setting. --appearance harness-defaults retains bare Settings.

  python -B tools/perf/gpu/portable_viewer.py --run-gpu --out logs/portable-fixture
  python -B tools/perf/gpu/portable_viewer.py --run-gpu --model /path/model.npz --out logs/model
  python -B tools/perf/gpu/portable_viewer.py --run-gpu --catalog --model muscular_artery --out logs/artery

NPZ uses the app's single-file reader; GLB/glTF uses Model. Catalog mode preserves
catalog companions/controls (copy its data library too). Normal LOD construction
and GPU preparation are retained; the GUI queue and unrelated SciPy warmup are
not included in load time. Source assets are read-only, derived caches default off.
No ignored research imports. This is a single-build diagnostic, not an A/B parity
claim; use oit_features.py with its verified reference for supported OIT A/B.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CASES = ("normal_fit", "normal_orbit", "normal_close", "ghost_selection",
         "selection", "cut", "hidden", "shown", "restore")
PERF_CASES = frozenset(CASES[:4])


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def json_default(value):
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, (Path, set, frozenset)):
        return str(value) if isinstance(value, Path) else sorted(value)
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def rss():
    """Current and peak process RSS without psutil; never label peak as current."""
    try:
        if sys.platform == "win32":
            import ctypes as c
            from ctypes import wintypes as w
            class Counters(c.Structure):
                _fields_ = [("cb", w.DWORD), ("faults", w.DWORD)] + [
                    (name, c.c_size_t) for name in ("peak", "current", "pp", "p", "pnp", "np", "pf", "ppf")]
            counters = Counters()
            counters.cb = c.sizeof(counters)
            kernel, psapi = c.WinDLL("kernel32"), c.WinDLL("psapi")
            kernel.GetCurrentProcess.restype = w.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [w.HANDLE, c.POINTER(Counters), w.DWORD]
            if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), c.byref(counters), counters.cb):
                raise OSError("GetProcessMemoryInfo failed")
            return {"current_bytes": counters.current, "peak_bytes": counters.peak, "source": "process working set"}
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
        current = int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())], text=True)) * 1024
        return {"current_bytes": current, "peak_bytes": peak, "source": "ps RSS / getrusage peak"}
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return {"current_bytes": None, "peak_bytes": None, "unavailable": str(exc)}


def load_model(model_path, catalog=False, output=None, prepare_gpu=True):
    """Existing CPU readers plus unchanged LOD/preparation; never rebuild source assets."""
    from app.load_control import LoadToken, load_scope
    from app.viewer.catalog import FileEntry, load_catalog
    from app.viewer import lod
    start = time.perf_counter()
    entry = None
    if model_path is None:
        from tests.gpu.b2_scene import glb_bytes
        if output is None:
            raise ValueError("fixture requires output folder")
        path = Path(output) / "fixture.glb"
        path.write_bytes(glb_bytes(alpha_cut=False))
        entry = FileEntry(path)
    elif catalog:
        entries = load_catalog()
        if model_path not in entries:
            raise ValueError(f"Catalog model {model_path!r} unavailable: {getattr(entries, 'error', '')}")
        entry = entries[model_path]
    else:
        path = Path(model_path).expanduser().resolve(strict=True)
        if path.suffix.lower() == ".npz":
            from app.variants.local_library import SingleFileLibrary
            from app.variants.catalog import LocalEntry
            store = SingleFileLibrary(path)
            entry = LocalEntry(store.catalog_index()[0], store)
        elif path.suffix.lower() in (".glb", ".gltf"):
            entry = FileEntry(path)
        else:
            raise ValueError("Model must be NPZ, GLB or glTF, or use --catalog")
    token = LoadToken()
    with load_scope(token):
        if hasattr(entry, "prepare_cpu"):
            model = entry.prepare_cpu(token)
        else:
            model = entry.load()
        loaded = time.perf_counter()
        if model.lod is None:
            model.lod = lod.build(model, token.check)
        lod_done = time.perf_counter()
        if prepare_gpu:
            from app.gpu.prep import ensure_clusters, ensure_pages
            ensure_clusters(model)
            ensure_pages(model)
    end = time.perf_counter()
    descriptor = getattr(entry, "descriptor", None)
    path = getattr(descriptor, "path", None) or getattr(entry, "path", None) or model.path
    assets = []
    if path is not None:
        candidates = {Path(path).resolve()}
        if descriptor is not None:
            for value in (getattr(descriptor, "runtime_controls", None),
                          *getattr(descriptor, "companions", {}).values()):
                value = value.get("path") if isinstance(value, dict) else value
                if isinstance(value, str):
                    candidates.add((Path(descriptor.root) / value).resolve())
        else:
            candidates.add(Path(path).with_suffix(".viewer.json"))
        assets = [{"path": str(p), "bytes": p.stat().st_size, "sha256": sha256(p)}
                  for p in sorted(candidates) if p.is_file()]
    return model, {"entry_id": entry.id, "assets": assets, "asset_bytes": sum(p["bytes"] for p in assets),
                   "load_s": loaded - start, "lod_s": lod_done - loaded, "cpu_gpu_prepare_s": end - lod_done,
                   "prepare_s": end - start, "triangles": int(model.triangle_count), "parts": len(model.parts),
                   "items": len(model.items), "vertices": len(model.vertices), "lod_parts": len(model.lod),
                   "cpu_vertex_bytes": model.vertices.nbytes, "cpu_index_bytes": model.indices.nbytes,
                   "bounds": [model.bounds_min, model.bounds_max], "warnings": getattr(model, "runtime_warnings", [])}


def appearance_settings(model, samples, profile="specimen", theme_name="gallery-slate", wall_range=(0., 1.)):
    """Mirror MainWindow._apply_specimen_background + ViewportCore initialization/sync.

    Pure settings construction: no window, QApplication, QSettings or UI control.
    The wall's viewport interval is explicit because an offscreen target has no
    studioShell position. Personal live preferences are intentionally not inferred.
    """
    from app.viewer.renderer import Settings
    settings = Settings(msaa=samples)
    if profile == "harness-defaults":
        return settings
    from app.config import DEFAULT_SETTINGS
    from app.ui import theme
    from app.viewer.model import srgb_to_linear
    from PySide6.QtGui import QColor
    if theme_name not in theme.THEMES:
        raise ValueError(f"Unknown specimen theme {theme_name!r}; choose {', '.join(theme.THEMES)}")
    def rgb(value):
        color = QColor(value)
        return color.redF(), color.greenF(), color.blueF()
    for key, value in getattr(model, "look_defaults", {}).items():
        setattr(settings, key, value)
    settings.shadows = False  # ViewportCore._init_core opening behavior
    palette = theme.palette(theme_name)
    top, bottom = QColor(palette["stage_top"]).getRgb()[:3], QColor(palette["stage_bottom"]).getRgb()[:3]
    def wall(fraction):
        # Same 8-bit rounding as ui.wall_background.viewport_background.
        return rgb(QColor(*(round(a + (b - a) * fraction) for a, b in zip(top, bottom))))
    settings.background = tuple(wall(fraction) for fraction in wall_range)
    settings.background_spot, settings.background_spot_strength = rgb(palette["spot"]), 1.
    settings.outline, settings.hover_outline = rgb(palette["select"]), rgb(DEFAULT_SETTINGS["hover_color"])
    settings.highlight, settings.hover_highlight = srgb_to_linear(settings.outline), srgb_to_linear(settings.hover_outline)
    settings.hover_outline_on = bool(DEFAULT_SETTINGS["hover_outline"])
    settings.ao, settings.ao_strength = bool(DEFAULT_SETTINGS["ssao"]), float(DEFAULT_SETTINGS["ssao_strength"])
    settings.ghost_alpha = float(DEFAULT_SETTINGS["ghost_alpha"])
    settings.msaa = samples  # explicit benchmark request; actual support is reported separately
    return settings


def case_state(name, model, focus, samples, profile="harness-defaults", theme_name="gallery-slate", wall_range=(0., 1.)):
    import numpy as np
    from app.viewer.renderer import FrameState
    fs, settings = FrameState(), appearance_settings(model, samples, profile, theme_name, wall_range)
    if name == "ghost_selection":
        fs.ghost = np.ones(len(model.items), bool)
        fs.ghost[focus] = False
        fs.selected = frozenset({focus})
    elif name in ("selection", "cut", "hidden", "shown"):
        fs.selected = frozenset({focus})
    if name == "cut":
        centre = (np.asarray(model.bounds_min) + np.asarray(model.bounds_max)) * .5
        fs.clip_planes = ((1., 0., 0., -float(centre[0])),) * 3
        fs.clip_on = (True, False, False)
    if name in ("hidden", "shown"):
        fs.visible = np.zeros(len(model.items), bool)
        for part in model.parts:
            fs.visible[part.item] |= part.visible
        if name == "hidden":
            fs.visible[focus] = False
    return fs, settings


def summarize(rows):
    import numpy as np
    return {key: {"median": statistics.median(row[key] for row in rows),
                  "p95": float(np.percentile([row[key] for row in rows], 95))}
            for key in ("completion_ms", "submit_ms", "post_submit_wait_ms")}


def calibrate_timestamps(gpu, calibrate):
    """Never fall back to the renderer's default/guessed timestamp period."""
    try:
        period = float(calibrate(gpu)[0])
    except Exception as exc:
        return {"timestamp_period_ns": None,
                "timestamp_unavailable": f"Timestamp calibration failed: {type(exc).__name__}: {exc}"}
    if not math.isfinite(period) or period <= 0:
        return {"timestamp_period_ns": None,
                "timestamp_unavailable": "Timestamp calibration period must be finite and positive "
                                         f"(received {period!r})."}
    return {"timestamp_period_ns": period, "timestamp_unavailable": None}


def collect_gpu_timings(renderer, measure, queries, calibration):
    """Validate every unaggregated duration, including nested culler stages.

    A median can hide a negative/nonfinite pass. Reject the whole case's GPU
    measurement when any sample is invalid; completed-wall rows stay separate.
    """
    def unavailable(reason):
        return {"gpu_ms": None, "gpu_ms_unavailable": reason}

    reason = calibration["timestamp_unavailable"]
    if reason is not None:
        return unavailable(reason)

    def invalid_duration(values, prefix=""):
        for key, value in values.items():
            path = f"{prefix}{key}"
            if isinstance(value, dict):
                reason = invalid_duration(value, path + ".")
                if reason:
                    return reason
            elif key.endswith("_ms") or prefix:
                # Culler stage names (e.g. pass1) have no _ms suffix.
                try:
                    valid = math.isfinite(value) and value >= 0
                except (TypeError, ValueError, OverflowError):
                    valid = False
                if not valid:
                    return f"{path} must be finite and nonnegative (received {value!r})"
        return None

    rows = []
    queries(True)
    try:
        for sample in range(3):
            measure()
            timings = dict(renderer.timings)
            reason = invalid_duration(timings)
            if reason:
                return unavailable(f"Timestamp sample {sample + 1}: {reason}.")
            durations = {key: float(value) for key, value in timings.items() if key.endswith("_ms")}
            if not durations or (rows and durations.keys() != rows[0].keys()):
                return unavailable(f"Timestamp sample {sample + 1}: missing or inconsistent duration fields.")
            rows.append(durations)
        return {"gpu_ms": {key: statistics.median(row[key] for row in rows) for key in rows[0]},
                "gpu_ms_unavailable": None}
    finally:
        queries(False)


def write_png(path, pixels):
    """QImage encoding only; no QApplication, widget or window."""
    import numpy as np
    from PySide6.QtGui import QImage
    a = np.ascontiguousarray(pixels, dtype=np.uint8)
    fmt = QImage.Format_RGBA8888 if a.shape[2] == 4 else QImage.Format_RGB888
    image = QImage(a.data, a.shape[1], a.shape[0], a.strides[0], fmt)
    if not image.save(str(path), "PNG"):
        raise OSError(f"Cannot save {path}")


def capture(renderer, target, size, folder, item_count, hidden=None):
    import numpy as np
    ids, flags = renderer.read_ids()
    depth = renderer.read_depth()
    color = renderer.read_final(target, size)
    if ids is None or depth is None:
        raise AssertionError("Renderer has no completed ID/depth frame")
    checks = {"shape": ids.shape == depth.shape == (size[1], size[0]),
              "finite_depth": bool(np.isfinite(depth).all()), "nonnegative_depth": bool((depth >= 0).all()),
              "valid_ids": bool(((ids >= -1) & (ids < item_count)).all())}
    if hidden is not None:
        checks["hidden_item_absent"] = not bool((ids == hidden).any())
    # Pick a bounded grid and visible samples. IDs and pick semantics remain those
    # of each backend (wgpu's centre fallback may hit an otherwise uncovered edge).
    pixels = [(int(size[0] * x), int(size[1] * y)) for y in (.25, .5, .75) for x in (.25, .5, .75)]
    visible = np.flatnonzero(ids >= 0)
    if visible.size:
        pixels += [(int(i % size[0]), int(i // size[0])) for i in
                   visible[np.linspace(0, len(visible) - 1, min(9, len(visible)), dtype=int)]]
    picks = []
    for x, y in pixels:
        item, point, cap = renderer.pick(x, y)
        valid = -1 <= item < item_count and (point is None or bool(np.isfinite(point).all()))
        checks["valid_picks"] = checks.get("valid_picks", True) and valid
        picks.append({"pixel": [x, y], "id_buffer": int(ids[y, x]), "item": int(item),
                      "world": None if point is None else np.asarray(point).tolist(), "cap": bool(cap)})
    write_png(folder.with_name(folder.name + "-color.png"), color)
    # False-color ID and normalized linear-depth images are diagnostics, not UI.
    u = (ids.astype(np.uint32) + np.uint32(1)) * np.uint32(2654435761)
    id_rgb = np.stack([(u >> shift) & 255 for shift in (0, 8, 16)], axis=-1).astype(np.uint8)
    write_png(folder.with_name(folder.name + "-ids.png"), id_rgb)
    positive = depth[np.isfinite(depth) & (depth > 0)]
    scale = float(positive.max()) if positive.size else 1.
    grey = np.clip(np.nan_to_num(depth / max(scale, 1e-30)) * 255, 0, 255).astype(np.uint8)
    write_png(folder.with_name(folder.name + "-depth.png"), np.repeat(grey[..., None], 3, axis=-1))
    values, counts = np.unique(ids, return_counts=True)
    return {"checks": checks, "passed": all(checks.values()), "visible_pixels": int(visible.size),
            "id_histogram": dict(zip(map(str, values.tolist()), counts.tolist())), "picks": picks,
            "depth_png_max": scale, "depth_max": float(positive.max()) if positive.size else 0.,
            "sha256": {key: hashlib.sha256(a.tobytes()).hexdigest() for key, a in
                       (("color", color), ("ids", ids), ("flags", flags), ("depth", depth))}}


def source_provenance():
    """Hashes work in a copied tree; Git metadata is optional and never required."""
    paths = [p for p in (ROOT / "app").rglob("*") if p.suffix in (".py", ".wgsl")]
    paths += [Path(__file__), ROOT / "tools/perf/gpu/oit_features.py",
              ROOT / "app/ui/resources/studio/specimen-palettes.json"]
    return {p.relative_to(ROOT).as_posix(): sha256(p) for p in sorted(paths)}


def renderer_info(r, backend):
    import numpy as np
    if backend == "wgpu":
        import wgpu
        memory = wgpu.diagnostics.get_dict().get("object_counts", {})
        levels = getattr(r, "_level_arr", None)
        return {"actual_samples": r.samples, "geometry_stage": int(r.geom.stage), "pages": len(r.geom.pages),
                "geometry_stats": r.geom.stats, "geometry_gpu_bytes": sum(p.buffer.size for p in r.geom.pages),
                "wgpu_resource_counts": memory, "physical_gpu_memory_bytes": None,
                "memory_note": "wgpu live resource estimates, not driver residency or physical VRAM/unified memory capacity",
                "culled": r.culled_frame, "oit_draws": r.oit.last_draws, "drawn_tris": getattr(r, "drawn_tris", None),
                "lod_histogram": [] if levels is None else [a.tolist() for a in np.unique(levels, return_counts=True)]}
    return {"actual_samples": r.samples, "geometry_stage": None, "physical_gpu_memory_bytes": None,
            "memory_note": "OpenGL does not expose portable physical/resident memory; listed buffers are partial allocation only",
            "geometry_buffer_bytes": sum(getattr(getattr(r, key, None), "size", 0) for key in ("vbo", "ibo", "abo", "item_vbo")),
            "drawn_tris": getattr(r, "drawn_tris", None), "lod_levels": getattr(r, "_level", {})}


def run(args):
    import numpy as np
    from app.viewer.camera import OrbitCamera
    out = args.out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault("ANATOMY_PREPARED_CACHE", "off")
    os.environ.setdefault("ANATOMY_RENDERER", "wgpu")
    versions = {}
    for package in ("numpy", "wgpu", "PySide6", "moderngl"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    result = {"status": "starting", "platform": platform.platform(), "machine": platform.machine(),
              "python": sys.version, "versions": versions, "size": args.size, "samples_requested": args.samples,
              "frames_per_performance_case": args.frames, "warmup_per_performance_case": args.warmup,
              "appearance": {"profile": args.appearance, "theme": args.theme, "wall_range": args.wall_range,
                             "scope": "App opening defaults plus model look defaults; explicit MSAA. No live user preferences, "
                                      "Qt overlays, or window-relative wall position unless supplied with --wall-range."},
              "source_sha256": source_provenance(), "rss_start": rss(), "cases": [],
              "environment": {k: v for k, v in os.environ.items() if k.startswith(("ANATOMY_", "AE_LOCAL_MODEL_LIBRARY"))},
              "notes": ["Single build, no cross-device parity claim; screenshots require visual review.",
                        "Primary timing is completed wall time: render submission + queue fence; "
                        "includes fence overhead, not pure GPU duration. No fence-baseline subtraction. "
                        "No image/pick readback in timed intervals.",
                        "First/replay captures precede warmup; replay color can differ from normal temporal bounce.",
                        "Normal LOD/culling/compression retained; no automatic quality reduction by this tool.",
                        "Load excludes GUI queue and SciPy warmup; source hashing occurs outside load/frame timings."]}
    r = target = ctx = gpu = None
    backend = None
    def save():
        (out / "results.json").write_text(json.dumps(result, indent=2, default=json_default, allow_nan=False), encoding="utf-8")
    save()
    try:
        model, result["model"] = load_model(args.model, args.catalog, out, prepare_gpu=not args.inspect_model)
        result["rss_after_load"] = rss()
        result["harness_default_settings"] = vars(appearance_settings(model, args.samples, "harness-defaults"))
        result["render_settings"] = vars(appearance_settings(model, args.samples, args.appearance, args.theme, args.wall_range))
        print(json.dumps({"model": result["model"], "rss": result["rss_after_load"]}, default=json_default), flush=True)
        if args.inspect_model:
            result["status"] = "cpu_model_inspected"
            return result
        from app.gpu.device import get_gpu, wait_idle
        from app.gpu.renderer import WgpuRenderer
        start = time.perf_counter()
        try:
            gpu = get_gpu()
            result["wgpu_adapter"] = {"info": dict(gpu.adapter.info), "features": sorted(gpu.adapter.features),
                                      "limits": dict(gpu.adapter.limits), "device_features": sorted(gpu.features),
                                      "device_limits": gpu.limits, "emulated": gpu.emulated}
            r = WgpuRenderer(gpu, profile=args.gpu_timings)
            backend = "wgpu"
            result["renderer_setup_s"] = time.perf_counter() - start
            upload_start = time.perf_counter()
            r.set_model(model)
            wait_idle(gpu)
            result["upload_s"] = time.perf_counter() - upload_start
        except Exception as exc:
            result["wgpu_unavailable"] = f"{type(exc).__name__}: {exc}"
            if r is not None:
                r.release()
                r = None
            from app.gpu.prep import discard_pages
            discard_pages(model)
            # Same fallback renderer as make_viewport, without a Qt viewport.
            import moderngl
            from app.viewer.renderer import Renderer
            fallback_start = time.perf_counter()
            ctx = moderngl.create_standalone_context(require=410)
            r = Renderer(ctx)
            backend = "opengl_fallback"
            result["renderer_setup_s"] = time.perf_counter() - fallback_start
            upload_start = time.perf_counter()
            r.set_model(model)
            ctx.finish()
            result["upload_s"] = time.perf_counter() - upload_start
            result["opengl"] = {"info": dict(ctx.info), "extensions": sorted(ctx.extensions),
                                "max_samples": ctx.max_samples}
        result.update(backend=backend, setup_and_upload_s=time.perf_counter() - start, rss_after_upload=rss())
        wait = (lambda: wait_idle(gpu)) if backend == "wgpu" else ctx.finish
        size = tuple(args.size)
        if backend == "wgpu":
            import wgpu
            target = gpu.device.create_texture(size=(*size, 1), format="rgba8unorm",
                       usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC)
        else:
            target = ctx.simple_framebuffer(size, components=4)
        query_set = getattr(r, "_qs", None)
        calibration = {"timestamp_period_ns": None,
                       "timestamp_unavailable": "GPU timestamps not requested." if not args.gpu_timings
                                                else "GPU timestamp queries unavailable on this renderer/backend."}
        if backend == "wgpu" and query_set is not None:
            from tools.perf.gpu.visbuf_check import calibrate_period_ns
            calibration = calibrate_timestamps(gpu, calibrate_period_ns)
            if calibration["timestamp_period_ns"] is not None:
                r.ts_period_ns = calibration["timestamp_period_ns"]
        result.update(calibration)
        def queries(on):
            if backend == "wgpu":
                r._qs = query_set if on else None
                if r.culler is not None:
                    r.culler.profile = on and query_set is not None
        queries(False)
        counts = np.zeros(len(model.items), np.int64)
        for part in model.parts:
            if part.visible:
                counts[part.item] += part.count
        if not counts.size or counts.max() == 0:
            raise ValueError("Model has no visible parts")
        focus = int(counts.argmax())
        result["focus_item"] = {"index": focus, "name": model.items[focus].name}
        for name in CASES:
            camera = OrbitCamera()
            camera.frame_bounds(model.bounds_min, model.bounds_max, size[0] / size[1], yaw=.2, pitch=.15, duration=0)
            camera.snap()
            if name == "normal_orbit":
                camera.yaw = .45
                camera.snap()
            if name == "normal_close":
                camera.distance *= args.close_scale
                camera.snap()
            fs, settings = case_state(name, model, focus, args.samples, args.appearance, args.theme, args.wall_range)
            row = {"name": name, "transitions": [], "frames": [], "camera_distance": camera.distance,
                   "render_settings": dict(vars(settings)), "frame_state": {
                       "selected": sorted(fs.selected), "ghost_items": [] if fs.ghost is None else np.flatnonzero(fs.ghost).tolist(),
                       "hidden_items": [] if fs.visible is None else np.flatnonzero(~fs.visible).tolist(),
                       "clip_planes": fs.clip_planes, "clip_on": fs.clip_on}}
            result["cases"].append(row)
            def measure():
                start = time.perf_counter()
                r.render(target, size, camera, settings, fs)
                submitted = time.perf_counter()
                wait()
                complete = time.perf_counter()
                if not r.frame_ok:
                    raise AssertionError(f"Renderer rejected {name}")
                return {"submit_ms": (submitted-start)*1000, "completion_ms": (complete-start)*1000,
                        "post_submit_wait_ms": (complete-submitted)*1000}
            for phase in ("first", "replay"):
                timing = measure()
                diagnostic = capture(r, target, size, out / f"{name}-{phase}", len(model.items),
                                     focus if name == "hidden" else None)
                if name in ("normal_fit", "normal_orbit", "shown", "restore"):
                    diagnostic["checks"]["model_visible"] = diagnostic["visible_pixels"] > 0
                if name == "normal_fit" and phase == "first":
                    visible_ids = {int(k): v for k, v in diagnostic["id_histogram"].items() if int(k) >= 0}
                    if visible_ids:
                        focus = max(visible_ids, key=visible_ids.get)
                        result["focus_item"] = {"index": focus, "name": model.items[focus].name,
                                                "chosen_from": "largest visible area in first fit frame"}
                if name == "shown":
                    diagnostic["checks"]["focus_restored"] = diagnostic["id_histogram"].get(str(focus), 0) > 0
                diagnostic["passed"] = all(diagnostic["checks"].values())
                row["transitions"].append({"phase": phase, **timing, **diagnostic})
                save()
            if name in PERF_CASES:
                for _ in range(args.warmup):
                    measure()
                for frame in range(args.frames):
                    if name == "normal_orbit":
                        camera.yaw = .45 + .25 * (frame + 1) / args.frames
                        camera.snap()
                    row["frames"].append(measure())
                row["summary_ms"] = summarize(row["frames"])
                row.update(collect_gpu_timings(r, measure, queries, calibration))
            row.update(renderer=renderer_info(r, backend), rss=rss())
            print(json.dumps({"case": name, "summary_ms": row.get("summary_ms"),
                              "actual_samples": r.samples, "backend": backend}), flush=True)
            save()
        result["passed"] = all(t["passed"] for c in result["cases"] for t in c["transitions"])
        result["status"] = "diagnostics_passed_visual_review_required" if result["passed"] else "diagnostic_failure"
        result["actual_samples"] = r.samples
        result["assets_unchanged"] = all(sha256(a["path"]) == a["sha256"] for a in result["model"]["assets"])
        if not result["assets_unchanged"]:
            result.update(passed=False, status="source_asset_changed_during_run")
        return result
    except Exception as exc:
        result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        result["rss_end"] = rss()
        save()
        try:
            if r is not None:
                r.release()
        finally:
            if target is not None:
                target.destroy() if backend == "wgpu" else target.release()
            if ctx is not None:
                ctx.release()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-gpu", action="store_true", help="root has acquired the serial GPU slot")
    parser.add_argument("--inspect-model", action="store_true", help="CPU loading/counts only; no adapter or renderer")
    parser.add_argument("--model", help="read-only NPZ/GLB/glTF path; omitted = small fixture")
    parser.add_argument("--catalog", action="store_true", help="--model is a catalog ID (requires catalog data)")
    parser.add_argument("--out", type=Path, required=True, help="new output folder, must not already exist")
    parser.add_argument("--size", nargs=2, type=int, default=[3840, 2160])
    parser.add_argument("--samples", type=int, choices=(1, 2, 4, 8), default=4)
    parser.add_argument("--frames", type=int, default=16, help="timed frames per performance case, 1..256")
    parser.add_argument("--warmup", type=int, default=2, help="warmup frames per performance case, 0..16")
    parser.add_argument("--close-scale", type=float, default=.35)
    parser.add_argument("--gpu-timings", action="store_true", help="separate calibrated GPU-query samples where supported")
    parser.add_argument("--appearance", choices=("specimen", "harness-defaults"), default="specimen")
    parser.add_argument("--theme", default="gallery-slate", help="app specimen theme key; default gallery-slate")
    parser.add_argument("--wall-range", nargs=2, type=float, default=[0., 1.],
                        help="viewport top/bottom as fractions of studioShell height; default full wall")
    args = parser.parse_args(argv)
    if not args.run_gpu and not args.inspect_model:
        parser.error("GPU work requires --run-gpu in root's serial GPU slot (or use --inspect-model)")
    if args.catalog and not args.model:
        parser.error("--catalog requires --model")
    if not 0 <= args.wall_range[0] <= args.wall_range[1] <= 1:
        parser.error("--wall-range must be ordered fractions in [0,1]")
    if not (1 <= args.frames <= 256 and 0 <= args.warmup <= 16 and min(args.size) > 0 and 0 < args.close_scale <= 1):
        parser.error("invalid frame count, size or close scale")
    result = run(args)
    return 0 if args.inspect_model or result.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
