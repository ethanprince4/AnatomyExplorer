"""Cross-check the real, hidden Qt atlas viewport in two independent interpreters.

    python -B tools/perf/atlas_ab.py OUT --baseline PATH_TO_RELEASE --trial PATH_TO_TRIAL

Use --gpu-run PATH_TO_GPU_RUN_PY to lock each short worker separately. No GL
context in the coordinator. Per-process driver hints may be set by the caller.
--expect-renderer checks the actual GL device, it does not select one.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time


CASES = ("normal", "hidden", "ghost", "clip")
SCRIPT = Path(__file__).resolve()


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def stats(values):
    ordered = sorted(values)
    return {"n": len(values), "median_ms": statistics.median(ordered),
            "p95_ms": ordered[math.ceil(.95 * len(ordered)) - 1]}


def revision(root):
    try:
        return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"],
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None  # exported source tree


def configure_case(w, name):
    import numpy as np

    w._press = None
    w.reset_view(animate=False)
    w.state.reset_visibility()
    w.clip_on = [name == "clip", False, False]
    w.clip_pos[0] = float(w.ds.scene_bbox[:, 0].mean())
    if name == "hidden":
        for system in ("muscular", "nervous"):
            w.state.set_system(w.ds.system_index[system], False, undo=False)
    elif name == "ghost":
        focus = np.flatnonzero(w.ds.system_of == w.ds.system_index["cardiovascular"])
        w.state.set_ghost_focus(focus)
    visible = w.state.visible_mask()
    return {"visible": int(visible.sum()), "visible_triangles": int(w.state.visible_triangle_count()[0]),
            "state_sha256": hashlib.sha256(w.state.build_texture()).hexdigest(),
            "clip": w.clip_uniforms(), "target": w.camera.target.tolist(),
            "distance": float(w.camera.distance), "fov": float(w.camera.fov)}


def check_gl(w):
    error = w.ctx.error
    if error != "GL_NO_ERROR" or not w.renderer.frame_ok:
        raise RuntimeError(f"Invalid atlas frame: {error}, frame_ok={w.renderer.frame_ok}")


def capture(w, directory, key):
    """Read the already completed frame. grabFramebuffer() would repaint it."""
    import numpy as np
    from PySide6.QtCore import QPointF

    width, height = w.renderer.size
    raw = w._fbo.read(viewport=(0, 0, width, height), components=4, alignment=1, dtype="f1")
    rgba = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 4)
    encoded = w.renderer.read_id_image(step=1)
    check_gl(w)
    if encoded is None or encoded.shape != (height, width):
        raise RuntimeError(f"{key}: full ID readback failed")
    ids = encoded - 1  # zero-based structure id, -1 for background
    hits = ids >= 0
    if not hits.any() or hits.all() or not np.ptp(rgba[:, :, :3]):
        raise RuntimeError(f"{key}: blank or invalid frame")
    if not w.state.visible_mask()[ids[hits]].all():
        raise RuntimeError(f"{key}: a hidden structure was pickable")
    # Both arrays use top-left coordinates on disk. Keep raw lossless data
    # outside timed loops, with no image encoder or color space conversion.
    np.savez(directory / f"{key}.npz", rgba=rgba[::-1], ids=ids[::-1])
    # Sample real QWidget picks on a fixed grid, including background and
    # the middle of the specimen. The same positions are used in both roots.
    probes = []
    for row in range(1, 16):
        for col in (-6, -3, -1, 0, 1, 3, 6):
            x, y = width // 2 + col * width // 64, height * row // 16
            pos = QPointF((x + .5) * w.width() / width, (y + .5) * w.height() / height)
            actual = int(w.pick_at(pos))
            expected = int(ids[height - 1 - y, x])
            if actual != expected:
                raise RuntimeError(f"{key}: pick_at({x},{y})={actual}, ID image={expected}")
            probes.append(actual)
    w.makeCurrent()  # pick_at calls doneCurrent
    check_gl(w)
    return {"hit_pixels": int(hits.sum()), "pick_ids": probes, "pick_hits": sum(i >= 0 for i in probes),
            "vp": w.renderer.last_vp.tolist()}


def run_case(w, directory, case, cfg):
    from PySide6.QtCore import QPointF

    scene = configure_case(w, case)
    w.makeCurrent()
    w.paintGL()
    w.ctx.finish()
    shots = {"front": capture(w, directory, case + "_front")}
    samples = []
    n, warm = cfg["frames"], cfg["warmup"]
    # Approach the front pose during warmup, then continue the same drag.
    # Keep the arc bounded for longer runs so front and drag cannot coincide.
    step = min(3., 135. / n)
    w._press = QPointF(10., 10.)
    w.camera.orbit(-warm * step, 0.)
    for i in range(1 - warm, n + 1):
        w.camera.orbit(step, 6. / n if i > 0 else 0.)
        t0 = time.perf_counter_ns()
        w.paintGL()
        t1 = time.perf_counter_ns()
        w.ctx.finish()
        t2 = time.perf_counter_ns()
        check_gl(w)
        if i > 0:
            samples.append({"frame": i, "submit_ms": (t1 - t0) / 1e6, "completed_ms": (t2 - t0) / 1e6,
                            "vp": w.renderer.last_vp.tolist()})
    shots["drag"] = capture(w, directory, case + "_drag")
    w._press = None
    w.paintGL()
    w.ctx.finish()
    shots["release"] = capture(w, directory, case + "_release")
    if shots["front"]["vp"] == shots["drag"]["vp"] or not any(s["pick_hits"] for s in shots.values()):
        raise RuntimeError(f"{case}: no camera motion or no positive picks")
    return {"scene": scene, "samples": samples, "captures": shots,
            "completed": stats([s["completed_ms"] for s in samples]),
            "submission": stats([s["submit_ms"] for s in samples])}


def initialize_hidden(app, w):
    """Deliver show/resize events before Qt creates the first framebuffer."""
    from PySide6.QtCore import Qt

    w.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    w.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
    w.show()
    app.processEvents()
    handle = w.windowHandle()
    if handle is not None and handle.isExposed():
        raise RuntimeError("Benchmark widget unexpectedly exposed")
    image = w.grabFramebuffer()
    if image.isNull() or not w.isValid() or w.renderer is None:
        raise RuntimeError(f"Invalid hidden atlas viewport: size={image.size()}, "
                           f"valid={w.isValid()}, renderer={w.renderer is not None}, DPR={w.devicePixelRatioF()}")


def worker(directory):
    cfg = read(directory / "config.json")
    harness_sha256 = hashlib.sha256(SCRIPT.read_bytes()).hexdigest()
    root = Path(cfg["root"])
    sys.path.insert(0, str(root))
    from app.__main__ import configure_qt
    from app import config
    if config.ROOT.resolve() != root:
        raise RuntimeError(f"Wrong app source root: {config.ROOT}")
    config.LOG_DIR, config.USER_DIR = directory / "logs", directory / "user"
    configure_qt()
    import moderngl
    import numpy as np
    import PySide6
    from PySide6.QtWidgets import QApplication
    from app.data import Dataset
    from app.state import SceneState
    from app.viewport import Viewport

    app = QApplication(["atlas_ab"])
    settings = dict(config.DEFAULT_SETTINGS)
    ds = Dataset(config.DATA_DIR)
    w = Viewport(ds, SceneState(ds, settings), settings)
    w.resize(cfg["width"], cfg["height"])
    w.reset_view(animate=False)
    initialize_hidden(app, w)
    w.makeCurrent()
    try:
        ctx, renderer = w.ctx, w.renderer
        gl = {k: ctx.info[k] for k in ("GL_VENDOR", "GL_RENDERER", "GL_VERSION")}
        print(root, gl, flush=True)
        if cfg["expect_renderer"].casefold() not in gl["GL_RENDERER"].casefold():
            raise RuntimeError("Unexpected GL_RENDERER: " + gl["GL_RENDERER"])
        size = (cfg["width"] * cfg["dpr"], cfg["height"] * cfg["dpr"])
        if tuple(renderer.size) != size or tuple(w._physical_size()) != size:
            raise RuntimeError(f"Requested {size}, got widget {w._physical_size()}, renderer {renderer.size}")
        if not renderer.wait_ranges(timeout=30):
            raise RuntimeError("Atlas draw ranges did not become ready")
        ctx.finish()
        check_gl(w)
        info = {"gl": gl, "size": size, "dpr": w.devicePixelRatioF(), "settings": settings,
                "structures": ds.n, "counts": ds.counts, "qt_platform": app.platformName(),
                "qt_opengl": os.environ.get("QT_OPENGL"), "harness_sha256": harness_sha256,
                "geometry_sha256": [hashlib.sha256(buf).hexdigest() for buf in w._section_geometry],
                "versions": [sys.version, np.__version__, PySide6.__version__, moderngl.__version__]}
        runs = {}
        for case in cfg["cases"]:
            runs[case] = run_case(w, directory, case, cfg)
            print(case, runs[case]["completed"], flush=True)
        sources = {}
        for name, mod in list(sys.modules.items()):
            if name.startswith("app.") and getattr(mod, "__file__", None):
                path = Path(mod.__file__).resolve()
                sources[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
        if hashlib.sha256(SCRIPT.read_bytes()).hexdigest() != harness_sha256:
            raise RuntimeError("Atlas harness changed during capture")
        write(directory / "raw.json",
              {"root": str(root), "head": revision(root), "pid": os.getpid(), "app_sha256": sources,
               "indirect": bool(renderer._indirect), "info": info, "cases": runs})
    finally:
        w.makeCurrent()
        w.renderer.release()
        w.doneCurrent()
        w.close()


def compare_frame(left, right, key):
    import numpy as np

    with np.load(left / f"{key}.npz") as a, np.load(right / f"{key}.npz") as b:
        delta = np.abs(a["rgba"].astype(np.int16) - b["rgba"])
        ids_a, ids_b = a["ids"], b["ids"]
        changed = ids_a != ids_b
        return {"pixels": int(changed.size), "color_changed_pixels": int(delta.any(axis=2).sum()),
                "max_channel_delta": int(delta.max()), "mean_abs_rgb": float(delta[:, :, :3].mean()),
                "id_changed_pixels": int(changed.sum()), "lost_hits": int(((ids_a >= 0) & (ids_b < 0)).sum()),
                "new_hits": int(((ids_a < 0) & (ids_b >= 0)).sum())}


def compare(left, right):
    a, b = [read(p / "raw.json") for p in (left, right)]
    different = [k for k in a["info"] if a["info"][k] != b["info"].get(k)]
    if different:
        raise RuntimeError(f"Device, dataset or configuration mismatch: {different}")
    result = {"gl": a["info"]["gl"], "physical_size": a["info"]["size"], "exact": True, "cases": {}}
    for case, old in a["cases"].items():
        new = b["cases"][case]
        if old["scene"] != new["scene"] or [s["vp"] for s in old["samples"]] != [s["vp"] for s in new["samples"]]:
            raise RuntimeError(f"{case}: different scene or camera trajectory")
        frames = {}
        for key, shot in old["captures"].items():
            trial = new["captures"][key]
            if shot["vp"] != trial["vp"]:
                raise RuntimeError(f"{case}/{key}: different capture cameras")
            diff = frames[key] = compare_frame(left, right, f"{case}_{key}")
            diff["pick_mismatches"] = sum(i != j for i, j in zip(shot["pick_ids"], trial["pick_ids"], strict=True))
            if diff["color_changed_pixels"] or diff["id_changed_pixels"] or diff["pick_mismatches"]:
                result["exact"] = False
        result["cases"][case] = {"baseline": old["completed"], "trial": new["completed"],
                                 "captures": frames}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="A new output directory")
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--trial", type=Path, default=SCRIPT.parents[2])
    parser.add_argument("--scratch", type=Path, help="Parent for temporary worker profiles (default: output)")
    parser.add_argument("--gpu-run", type=Path, help="Path to the shared GPU lock wrapper")
    parser.add_argument("--expect-renderer", default="", help="Require this substring in GL_RENDERER")
    parser.add_argument("--width", type=int, default=1280, help="Logical width")
    parser.add_argument("--height", type=int, default=800, help="Logical height")
    parser.add_argument("--dpr", type=int, choices=(1, 2), default=1)
    parser.add_argument("--frames", type=int, default=48)
    parser.add_argument("--warmup", type=int, default=6)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--reverse", action="store_true", help="Launch trial first for a counterbalanced repeat")
    args = parser.parse_args()
    if min(args.frames, args.warmup) < 1 or min(args.width, args.height) < 256:
        parser.error("frames and warmup must be positive, dimensions at least 256")
    roots = {"baseline": args.baseline.resolve(), "trial": args.trial.resolve()}
    for root in roots.values():
        if not (root / "app/viewport.py").is_file():
            parser.error(f"No atlas viewport in {root}")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    cfg = {k: getattr(args, k) for k in ("width", "height", "dpr", "cases", "frames", "warmup", "expect_renderer")}
    prefix = [sys.executable, "-B", str(args.gpu_run.resolve())] if args.gpu_run else []
    for label in (reversed(roots) if args.reverse else roots):
        dest = out / label
        dest.mkdir()
        write(dest / "config.json", dict(cfg, root=str(roots[label]), reverse=args.reverse))
        with tempfile.TemporaryDirectory(dir=args.scratch or dest, prefix="atlas-") as tmp:
            scratch = Path(tmp).resolve()
            env = dict(os.environ, QT_SCALE_FACTOR=str(args.dpr), QT_SCREEN_SCALE_FACTORS="1")
            for key in ("TMP", "TEMP", "TMPDIR", "HOME", "USERPROFILE", "LOCALAPPDATA", "APPDATA",
                        "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "__GL_SHADER_DISK_CACHE_PATH",
                        "CUDA_CACHE_PATH"):
                env[key] = str(scratch)
            cmd = [sys.executable, "-I", "-B", "-X", f"pycache_prefix={scratch / 'cache'}",
                   str(SCRIPT), "--worker", str(dest)]
            subprocess.run(prefix + cmd, cwd=scratch, env=env, check=True)
    result = compare(out / "baseline", out / "trial")
    write(out / "summary.json", result)
    print(out / "summary.json", "exact" if result["exact"] else "DIFFERENCES", flush=True)
    return 0 if result["exact"] else 1


if __name__ == "__main__":
    for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                     "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[variable] = "1"
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        worker(Path(sys.argv[2]))
    else:
        raise SystemExit(main())
