"""Compare complete Layered Human source trees with the real WGPU viewport, offscreen.

Run from the trial tree with the matching Python environment. Example on a dedicated host:
python tools/perf/gpu/interactive_ab.py --baseline ../release-4.0.15-signed --out ../gpu-ab --exclusive
On shared Windows hosts use --gpu-run ../LayeredHuman-Performance-Lab/gpu_run.py instead.
Use --fast to exercise both arms and both adapters on one real model. No monitor/present FPS.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import faulthandler
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tempfile
import time

SCRIPT = Path(__file__).resolve()
RELEASE = "81ce168de5233e7c4c74a9c6b40bba6937572dbb"
SCENES = ("orbit", "cut", "ghost", "zoom", "close", "settled")
MODELS = "blood_cells,whole_heart,tongue_papillae,kidney_nephron"
ARMS = ("baseline", "trial")


def utc():
    return datetime.now(timezone.utc).isoformat()


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def digest(path):
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def file_set(root, files):
    return {p.relative_to(root).as_posix(): digest(p) for p in sorted(files)}


def signature(files):
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def app_files(root):
    files = file_set(root, (p for p in (root / "app").rglob("*") if p.suffix in (".py", ".wgsl")))
    if "app/gpu/renderer.py" not in files or "app/gpu/wgsl/resolve.wgsl" not in files:
        raise ValueError(f"Missing Layered Human sources or shaders in {root}")
    return files


def source(root):
    def git(*cmd):
        return subprocess.check_output(["git", "-C", str(root), *cmd], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    try:
        repo = Path(git("rev-parse", "--show-toplevel")).resolve() == root
    except (OSError, subprocess.CalledProcessError):
        repo = False
    files = app_files(root)
    return dict(root=str(root), app_sha256=signature(files), files=files,
                commit=git("rev-parse", "HEAD") if repo else None,
                changes=git("status", "--porcelain", "--", "app", "data/local_model_library").splitlines()
                if repo else None)


def stats(values):
    v = sorted(values)
    i = (len(v) - 1) * .95
    return dict(n=len(v), median=statistics.median(v),
                p95=v[int(i)] + (v[math.ceil(i)] - v[int(i)]) * (i - int(i)))


def model_files(root, descriptor):
    """Include controls and companions even when stored outside the model folder."""
    library = root / "data" / "local_model_library"
    asset = Path(descriptor.path).resolve(strict=True)
    if not asset.is_relative_to(library / "models"):
        raise RuntimeError(f"Model is outside the requested tree: {asset}")
    paths = {library / "library.json", asset, *(p for p in asset.parent.rglob("*") if p.is_file())}
    for value in (descriptor.runtime_controls, *descriptor.companions.values()):
        if isinstance(value, dict):
            value = value.get("path")
        if value:
            paths.add(library / value)
    resolved = {path.resolve(strict=True) for path in paths}
    for path in resolved:
        if not path.is_relative_to(library):
            raise RuntimeError(f"External model companion: {path}")
    return asset.relative_to(root).as_posix(), file_set(root, resolved)


def scene_plan(model, cfg):
    # Some catalogues (including the default fast heart) author no cuts at all.
    # Never drop an explicit request or hide a failure to find a visible target.
    skipped = {}
    if cfg["default_scenes"] and "cut" in cfg["scenes"] and not any(item.clip for item in model.items):
        skipped["cut"] = "Model has no authored clippable items"
    return [scene for scene in cfg["scenes"] if scene not in skipped], skipped


def choose_focus(model, state, scenes):
    visible = state.visible_mask()
    shown = [item for item in model.items if visible[item.index] and item.parts]
    # The cap pass uses opaque draws only. Coverings go through transparency.
    cuts = [item for item in shown if item.clip and state.part_alpha[item.index] >= .999
            and any(not p.look.translucent and p.role != "covering" for p in item.parts)]
    if "cut" in scenes and not cuts:
        raise ValueError("No visible opaque clippable item for cut")
    if not shown:
        raise ValueError("No visible model parts")
    return int(max(cuts or shown, key=lambda item: sum(int(p.count) for p in item.parts)).index)


def setup_scene(w, scene, focus):
    from PySide6.QtCore import QPointF
    w.state.clear_selection()
    w.state.clear_ghost()
    w.reset_view(animate=False)
    w.camera.snap()
    w.reveal_amount = w.reveal_target
    w.cut_on = False
    w.sections = [None] * 3
    w._press = None if scene == "settled" else QPointF(10., 10.)
    if scene == "cut":
        lo, hi = w.model.item_bounds([focus])
        w.sections[0] = [float((lo[0] + hi[0]) / 2), False]
    elif scene == "ghost":
        w.state.select([focus])
        w.state.set_ghost_focus([focus])
    elif scene == "close":
        w.camera.dolly(.54)
    w.invalidate_labels()


def move(camera, scene, i, n):
    if scene == "zoom":
        camera.dolly(.50 ** (1.0 / n))
    elif scene != "settled":
        camera.orbit(2.0, .4 * math.cos(2 * math.pi * i / n))


def measure(w, target, size, scene, focus, cfg):
    from app.gpu.device import wait_idle
    r = w.renderer
    gpu = w.gpu
    n = cfg["frames"]

    def warm():
        setup_scene(w, scene, focus)
        for _ in range(cfg["warmups"]):
            if not w.render_frame(target, *size):
                raise RuntimeError(w.graphics_error or "Viewport did not draw")
            wait_idle(gpu)
        if (not w.interactive_ready or w._render_size() != size or w._physical_size() != size
                or w.rsettings.msaa != 4 or r.samples != 4 or r.size != size or not w.rsettings.ao
                or w._render_scale() != 1. or r.post.ao_scale != 1 or r.post.gi_scale != 2):
            raise RuntimeError(f"Unexpected rendering settings: {size}, {r.size}, {r.samples}, {w.rsettings}")

    # Exercise motion-dependent paths at the beginning, middle and end, then
    # reset and warm the exact starting pose before either measured replay.
    setup_scene(w, scene, focus)
    for i in range(n):
        move(w.camera, scene, i, n)
        if i in (0, n // 2, n - 1):
            if not w.render_frame(target, *size):
                raise RuntimeError(w.graphics_error or "Moving warmup failed")
            wait_idle(gpu)
    warm()
    fs = w.frame_state()
    inputs = dict(settings=asdict(w.rsettings), ao_divisor=int(r.post.ao_scale),
                  gi_divisor=int(r.post.gi_scale), render_scale=float(w._render_scale()),
                  visible=fs.visible.nonzero()[0].tolist(), ghost=fs.ghost.nonzero()[0].tolist(),
                  selected=sorted(fs.selected), clip_on=list(fs.clip_on), clip_planes=list(fs.clip_planes),
                  opacity_sha256=hashlib.sha256(fs.alpha.tobytes()).hexdigest(),
                  ao_strength=float(w.rsettings.ao_strength), far_mips=bool(r.post.far_mips),
                  ghost_alpha=float(w.rsettings.ghost_alpha), ortho=bool(w.camera.ortho))
    samples = []
    for i in range(n):
        move(w.camera, scene, i, n)
        t0 = time.perf_counter_ns()
        drew = w.render_frame(target, *size)
        t1 = time.perf_counter_ns()
        wait_idle(gpu)
        t2 = time.perf_counter_ns()
        if not drew or r.size != size or r.samples != 4 or not r.frame_ok:
            raise RuntimeError(w.graphics_error or "Frame failed or resolution/MSAA changed")
        samples.append(dict(completed_ms=(t2 - t0) / 1e6, encode_ms=(t1 - t0) / 1e6,
                            vp_sha256=hashlib.sha256(r.last_vp.tobytes()).hexdigest(),
                            opaque_triangles=int(r.drawn_tris), accept_all=bool(r.cull_accept_all),
                            draws=len(r.last_draws), oit_draws=int(r.oit.last_draws), caps=bool(r._capon),
                            culled=bool(r.culled_frame)))
    if not all(s["draws"] or s["oit_draws"] for s in samples):
        raise RuntimeError(f"Empty scene: {scene}")
    if scene == "ghost" and (not inputs["ghost"] or not all(s["oit_draws"] for s in samples)):
        raise RuntimeError("No ghost transparency drawn")
    if scene == "cut" and not all(s["caps"] for s in samples):
        raise RuntimeError("Section did not engage the cap path")
    if len({s["vp_sha256"] for s in samples}) != (1 if scene == "settled" else n):
        raise RuntimeError(f"Unexpected camera motion in {scene}")
    result = dict(scenario=scene, inputs=inputs, samples=samples)
    if cfg["pipeline"]:
        warm()
        t0 = time.perf_counter_ns()
        for i in range(n):
            move(w.camera, scene, i, n)
            if not w.render_frame(target, *size):
                raise RuntimeError(w.graphics_error or "Pipelined frame failed")
        wait_idle(gpu)
        result["batch_ms"] = (time.perf_counter_ns() - t0) / 1e6
    return result


def worker(cfg, request):
    # Save setup diagnostics and partial rows outside the measurement loops.
    steps = []

    def step(label):
        steps.append(dict(step=label, utc=utc()))
        print(steps[-1]["utc"], cfg["raw"], label, flush=True)
        save(request.with_suffix(".setup"), steps)

    step("worker start")
    root = Path(cfg["root"])
    sys.path.insert(0, str(root))
    if (Path.cwd().resolve() != Path(os.environ["LOCALAPPDATA"]).resolve()
            or signature(app_files(root)) != cfg["app_sha256"]):
        raise RuntimeError(f"Wrong working directory or source changed: {root}")
    if cfg["vulkan_only"]:
        from wgpu.backends.wgpu_native.extras import set_instance_extras
        set_instance_extras(backends=["Vulkan"])
    import wgpu
    import numpy as np
    import PySide6
    from PySide6.QtWidgets import QApplication
    qt = QApplication(["interactive-ab"])
    from app.config import DEFAULT_SETTINGS, ROOT
    if ROOT.resolve() != root:
        raise RuntimeError(f"Wrong application root: {ROOT}")
    from app.gpu.device import get_gpu, wait_idle
    from app.gpu.viewport import WgpuModelViewport
    from app.load_control import LoadToken
    from app.state import SceneState
    from app.ui.model_view import tissue_opacity
    from app.viewer.catalog import load_catalog
    from app.viewer.dataset import ModelDataset
    from app.viewer.model_loading import prepare_model
    from app.viewer.prepared_cache import wait_for_saves

    step("selecting adapter")
    gpu = get_gpu()
    if cfg["vulkan_only"] and gpu.backend != "Vulkan":
        raise RuntimeError(f"Expected Vulkan, got {gpu.info}")
    adapter = dict(hardware=dict(gpu.adapter.info), name=gpu.name, backend=gpu.backend,
                   type=gpu.adapter_type, info=gpu.info, description=str(gpu.adapter.info.get("description", "")))
    print(cfg["arm"], cfg["model"], gpu.info, flush=True)
    if (gpu.emulated or gpu.adapter_type not in ("IntegratedGPU", "DiscreteGPU")
            or cfg["adapter"].lower() not in f"{gpu.name} {gpu.backend}".lower()):
        raise RuntimeError(f"Unexpected hardware for {cfg['adapter']}: {adapter}")
    entry = load_catalog()[cfg["model"]]
    step("reading model")
    path, files = model_files(root, entry.descriptor)
    m = prepare_model(entry, LoadToken())
    wait_for_saves()
    model = dict(id=entry.id, triangles=int(m.triangle_count), parts=len(m.parts), items=len(m.items),
                 path=path, files=files)
    settings = dict(DEFAULT_SETTINGS)
    state = SceneState(ModelDataset(m), settings)
    w = WgpuModelViewport(m, state, settings, entry, gpu=gpu)
    state.opaque_materials = False
    _, state.part_alpha = tissue_opacity(m, entry.id)
    size = tuple(cfg["size"])
    w.resize(size[0] // 2, size[1] // 2)
    if w.devicePixelRatioF() != 2 or w._physical_size() != size:
        raise RuntimeError(f"Expected DPR 2 and {size}, got {w.devicePixelRatioF()} and {w._physical_size()}")
    w.reset_view(animate=False)
    w.reveal_amount = w.reveal_target
    w.cut_on = False
    step("initializing viewport")
    w._init_backend()
    if w.graphics_error or w.renderer is None:
        raise RuntimeError(w.graphics_error or "WGPU renderer unavailable")
    target = w.make_output_texture(*size)
    try:
        if not w.render_frame(target, *size):
            raise RuntimeError(w.graphics_error or "First frame failed")
        wait_idle(gpu)
        step("first frame drained")
        scenes, model["skipped_scenes"] = scene_plan(m, cfg)
        model["focus"] = choose_focus(m, state, scenes)
        rows = []
        for scene in scenes:
            step("warming " + scene)
            row = measure(w, target, size, scene, model["focus"], cfg)
            rows.append(row)
            save(request.with_suffix(".checkpoint"), dict(config=cfg, gpu=adapter, model=model, rows=rows))
            step("finished " + scene)
            print(scene, stats([s["completed_ms"] for s in row["samples"]]), flush=True)
        for key, mod in tuple(sys.modules.items()):
            if (key == "app" or key.startswith("app.")) and getattr(mod, "__file__", None):
                if not Path(mod.__file__).resolve().is_relative_to(root / "app"):
                    raise RuntimeError(f"Cross-root import: {mod.__file__}")
        if signature(app_files(root)) != cfg["app_sha256"]:
            raise RuntimeError("Sources changed mid-run")
        return dict(config=cfg, pid=os.getpid(), finished_utc=utc(), gpu=adapter, model=model, rows=rows,
                    samples=int(w.renderer.samples), physical=list(w._physical_size()), dpr=w.devicePixelRatioF(),
                    runtime=dict(python=sys.version, wgpu=wgpu.__version__, numpy=np.__version__,
                                 qt=PySide6.__version__, platform=platform.platform()))
    finally:
        wait_idle(gpu)
        target.destroy()
        w.dispose()
        qt.quit()


def launch(cfg, out, runner, scratch=None):
    path = out / cfg["raw"]
    request = path.with_suffix(".request")
    save(request, cfg)
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("ANATOMY_", "WGPU_", "AE_", "QT_SCALE_", "QT_SCREEN_"))}
    with tempfile.TemporaryDirectory(dir=scratch or out, ignore_cleanup_errors=True) as tmp:
        tmp = str(Path(tmp).resolve())
        for key in ("TEMP", "TMP", "TMPDIR", "USERPROFILE", "HOME", "LOCALAPPDATA", "APPDATA",
                    "XDG_DATA_HOME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "WGPU_CACHE_DIR"):
            env[key] = tmp
        for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "RAYON_NUM_THREADS", "OMP_THREAD_LIMIT"):
            env[key] = "1"
        env.update(ANATOMY_WGPU_ADAPTER=cfg["adapter"], ANATOMY_RENDERER="wgpu",
                   AE_LOCAL_MODEL_LIBRARY=str(Path(tmp) / "empty"), ANATOMY_PREPARED_CACHE="off",
                   QT_QPA_PLATFORM="offscreen", QT_SCREEN_SCALE_FACTORS="2")
        cmd = [sys.executable, "-IB", "-X", f"pycache_prefix={tmp}", str(SCRIPT), "--worker", str(request)]
        if runner:
            cmd = [sys.executable, "-B", str(runner), *cmd]
        subprocess.run(cmd, cwd=tmp, env=env, check=True)
    result = json.loads(path.read_text(encoding="utf-8"))
    if result["config"] != cfg:
        raise RuntimeError(f"Worker returned a different configuration for {path}")
    return result


def compare(runs):
    ref = runs[0]
    for run in runs[1:]:
        for key in ("model", "gpu", "physical", "samples", "dpr", "runtime"):
            if run[key] != ref[key]:
                raise RuntimeError(f"Unmatched {key} in {run['config']['raw']}")
    skipped = ref["model"].get("skipped_scenes", {})
    scenes = [name for name in ref["config"]["scenes"] if name not in skipped]
    if any([row["scenario"] for row in run["rows"]] != scenes for run in runs):
        raise RuntimeError("Missing or unexpected scene in worker results")
    for i, scene in enumerate(scenes):
        rows = [r["rows"][i] for r in runs]
        def trajectory(row):
            return row["scenario"], row["inputs"], [s["vp_sha256"] for s in row["samples"]]
        if any(trajectory(row) != trajectory(rows[0]) for row in rows[1:]):
            raise RuntimeError(f"Unmatched camera or scene inputs for {scene}")
        arms = {}
        for arm in ARMS:
            blocks = [row for run, row in zip(runs, rows) if run["config"]["arm"] == arm]
            samples = [s for b in blocks for s in b["samples"]]
            result = {k: stats([s[k] for s in samples]) for k in ("completed_ms", "encode_ms")}
            result["round_medians_ms"] = [statistics.median(s["completed_ms"] for s in b["samples"]) for b in blocks]
            result["culled_frames"] = sum(s["culled"] for s in samples)
            result["cap_frames"] = sum(s["caps"] for s in samples)
            result["oit_frames"] = sum(s["oit_draws"] > 0 for s in samples)
            if "batch_ms" in blocks[0]:
                result["batch_ms_per_frame"] = stats([b["batch_ms"] / len(b["samples"]) for b in blocks])
            arms[arm] = result
        a, b = [arms[arm]["completed_ms"] for arm in ARMS]
        yield dict(adapter=ref["gpu"]["name"], backend=ref["gpu"]["backend"], adapter_type=ref["gpu"]["type"],
                   size=ref["physical"], msaa=ref["samples"], model=ref["model"]["id"],
                   triangles=ref["model"]["triangles"], parts=ref["model"]["parts"], scenario=scene,
                   speedup=a["median"] / b["median"], reduction_pct=100 * (1 - b["median"] / a["median"]),
                   p95_reduction_pct=100 * (1 - b["p95"] / a["p95"]),
                   round_speedups=[x / y for x, y in zip(*(arms[arm]["round_medians_ms"] for arm in ARMS))],
                   raw=[r["config"]["raw"] for r in runs], **arms)


def csv_names(s):
    names = [x.strip() for x in s.split(",")]
    if not all(names) or len(set(names)) != len(names):
        raise ValueError(f"Empty or duplicate entries: {s}")
    return names


def main():
    if sys.argv[1:2] == ["--worker"]:
        request = Path(sys.argv[2])
        cfg = json.loads(request.read_text(encoding="utf-8"))
        if cfg["timeout"]:
            faulthandler.dump_traceback_later(cfg["timeout"], exit=True)
        try:
            save(request.with_suffix(".json"), worker(cfg, request))
        finally:
            if cfg["timeout"]:
                faulthandler.cancel_dump_traceback_later()
        return
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", required=True, type=Path)
    ap.add_argument("--trial", type=Path, default=SCRIPT.parents[3])
    ap.add_argument("--baseline-sha256", help="Pinned app tree hash for a Git-free release export")
    ap.add_argument("--out", required=True, type=Path, help="New output directory")
    ap.add_argument("--scratch", type=Path, help="Parent for temporary worker profiles (default: output)")
    ap.add_argument("--vulkan-only", action="store_true", help="Limit WGPU discovery to Vulkan in each worker")
    ap.add_argument("--timeout", type=int, default=0, help="Worker timeout in seconds after lock acquisition (0: off)")
    ap.add_argument("--adapters", default="Intel,4070", help="Comma-separated device name fragments")
    ap.add_argument("--models", help=f"Comma-separated catalogue ids (default {MODELS})")
    ap.add_argument("--scenes", help="Comma-separated scenes (default: all, omitting cut for non-clippable models)")
    ap.add_argument("--size", default="1920x1080", help="Physical viewport pixels, e.g. 2560x1600")
    ap.add_argument("--rounds", type=int, default=2, help="Even, one baseline/trial pair per round")
    ap.add_argument("--frames", type=int)
    ap.add_argument("--warmups", type=int)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--pipeline", action="store_true", help="Also time a separate queue batch with one final drain")
    lock = ap.add_mutually_exclusive_group(required=True)
    lock.add_argument("--gpu-run", type=Path, help="Shared GPU lock command wrapper (one process per acquisition)")
    lock.add_argument("--exclusive", action="store_true", help="Dedicated host with no concurrent GPU jobs")
    args = ap.parse_args()
    if args.timeout < 0:
        ap.error("--timeout must be non-negative")
    adapters = csv_names(args.adapters)
    models = csv_names(args.models or ("whole_heart" if args.fast else MODELS))
    scenes = list(SCENES) if args.scenes is None else csv_names(args.scenes)
    size = [int(x) for x in args.size.lower().split("x")]
    frames = args.frames if args.frames is not None else (8 if args.fast else 32)
    warmups = args.warmups if args.warmups is not None else (5 if args.fast else 10)
    if args.rounds < 2 or args.rounds % 2 or frames < 2 or warmups < 1 or not set(scenes) <= set(SCENES):
        ap.error("Use even rounds >= 2, frames >= 2, warmups >= 1 and supported scenes")
    if len(size) != 2 or any(x % 2 for x in size) or size[0] < 640 or size[1] < 480:
        ap.error("Use even physical dimensions at least 640x480")
    roots = dict(baseline=args.baseline.resolve(), trial=args.trial.resolve())
    if roots["baseline"] == roots["trial"]:
        ap.error("Provide two distinct source trees")
    sources = {arm: source(root) for arm, root in roots.items()}
    base = sources["baseline"]
    if base["commit"] is None:
        if not args.baseline_sha256 or base["app_sha256"] != args.baseline_sha256:
            ap.error("Git-free baseline requires --baseline-sha256 from the clean signed tree")
    elif base["commit"] != RELEASE or base["changes"]:
        ap.error(f"Expected clean release {RELEASE} for app and model library")
    runner = args.gpu_run.resolve(strict=True) if args.gpu_run else None
    out = args.out.resolve()
    (out / "raw").mkdir(parents=True, exist_ok=False)
    plan = dict(adapters=adapters, models=models, scenes=scenes, size=size, rounds=args.rounds, frames=frames,
                vulkan_only=args.vulkan_only, timeout=args.timeout, default_scenes=args.scenes is None,
                warmups=warmups, pipeline=args.pipeline, lock=str(runner) if runner else "exclusive")
    report = dict(schema="layered-human.interactive-ab.v1", started_utc=utc(), sources=sources,
                  script_sha256=digest(SCRIPT), plan=plan, rows=[], order=[], skipped=[], complete=False)
    save(out / "partial.json", report)
    for mi, model in enumerate(models):
        for ai, adapter in enumerate(adapters):
            runs = []
            for ri in range(args.rounds):
                order = ARMS if (mi + ai + ri) % 2 == 0 else ARMS[::-1]
                for arm in order:
                    raw = f"raw/{len(report['order']):03d}-{arm}.json"
                    cfg = dict(arm=arm, root=str(roots[arm]), app_sha256=sources[arm]["app_sha256"],
                               vulkan_only=args.vulkan_only, timeout=args.timeout, default_scenes=plan["default_scenes"],
                               adapter=adapter, model=model, size=size, scenes=scenes, frames=frames,
                               warmups=warmups, pipeline=args.pipeline, round=ri + 1, raw=raw)
                    runs.append(launch(cfg, out, runner, args.scratch))
                    report["order"].append(cfg)
            report["rows"].extend(compare(runs))
            for scene, reason in runs[0]["model"]["skipped_scenes"].items():
                print(f"Skipping {model} / {scene}: {reason}", flush=True)
                report["skipped"].append(dict(model=model, adapter=adapter, scene=scene, reason=reason))
            save(out / "partial.json", report)
    if digest(SCRIPT) != report["script_sha256"] or any(source(root) != sources[k] for k, root in roots.items()):
        raise RuntimeError("Harness or application sources changed during the benchmark")
    report.update(complete=True, finished_utc=utc())
    save(out / "results.json", report)
    print(out / "results.json")


if __name__ == "__main__":
    main()
