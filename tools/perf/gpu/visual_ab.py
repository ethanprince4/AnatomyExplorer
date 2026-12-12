"""Compare two independent source trees on the same WGPU adapter. Run on a GPU test host only.

python -B tools/perf/gpu/visual_ab.py --before BASE --after CANDIDATE --adapter Intel --out NEW_DIR \
    --gpu-run LAB/gpu_run.py --size 1280 800 --models synthetic tongue_papillae

The optional lock wrapper runs once per source/model/repeat. All comparisons and PNG encoding are
outside that lock. Nothing is timed. The first baseline fixes interaction IDs and pick coordinates.
A, B, A2, B2 all start fresh, including Python imports, WGSL, GPU device and derived caches.
Any mismatch, including control noise, returns nonzero. Retain the JSON for triage.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import faulthandler
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import traceback

import numpy as np


# Group by source for PAIRS, alternate sources when capturing.
CAPTURE_ORDER = ("before", "after", "before_repeat", "after_repeat")
ROLES = ("before", "before_repeat", "after", "after_repeat")
STATES = ("initial", "idle", "orbit", "select", "hover", "hide", "undo", "transparency",
          "opaque", "clip", "clip_orbit", "resize", "unclip", "resize_back")
PLANES = ("rgba", "ids", "flags", "depth", "triangle")
PAIRS = {"ab": (0, 2), "aa": (0, 1), "bb": (2, 3), "ab_repeat": (1, 3)}
EXAMPLES = {"initial", "orbit", "hover", "transparency", "clip", "resize"}


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sources(root):
    """Identify uncommitted renderer edits as well as the shader bytes behind each run."""
    files = [*sorted((root / "app/gpu").rglob("*.wgsl")), *sorted((root / "app/gpu").rglob("*.py")),
             root / "app/state.py", root / "app/viewer/viewport_core.py", root / "app/viewer/model.py",
             root / "tools/perf/gpu/caps_parity.py", root / "tools/perf/gpu/shade_parity.py"]
    if not any(p.suffix == ".wgsl" for p in files):
        raise RuntimeError(f"Missing WGSL in {root}")
    return {p.relative_to(root).as_posix(): digest(p.read_bytes()) for p in files}


def load_model(name):
    if name == "synthetic":
        from tools.perf.gpu.caps_parity import build_scene
        return None, build_scene(seed=11)
    from app.load_control import LoadToken
    from app.viewer.catalog import load_catalog
    from app.viewer.model_loading import prepare_model
    entry = load_catalog()[name]
    return entry, prepare_model(entry, LoadToken())


def section_plan(model_id, model):
    """Fix the plane once in the baseline. Viewport section slots are X, Z, Y."""
    if model_id == "synthetic":
        # Open the nested solids toward the +Z camera.
        return dict(section_axis=1, section_position=0., section_flip=True, section_target="nested solids")
    if model_id == "blood_cells":
        plasma = [item for item in model.items if item.clip and item.name == "Plasma"]
        if len(plasma) != 1:
            raise ValueError("Expected one clippable Plasma item in blood_cells")
        item = plasma[0]
        midpoint = np.mean(model.item_bounds([item.index]), axis=0)
        return dict(section_axis=2, section_position=float(midpoint[1]), section_flip=True,
                    section_target=[int(item.index), item.name])
    x = float((model.bounds_min[0] + model.bounds_max[0]) / 2)
    return dict(section_axis=0, section_position=x, section_flip=False, section_x=x)


def action(w, label, plan, size):
    state = w.state
    if label in ("initial", "resize_back", "resize"):
        width, height = size
        if label == "resize":
            width, height = width + 74, height + 38  # exercise non-aligned row pitch
        w.resize(width // 2, height // 2)
        if label == "initial":
            w.reset_view(animate=False)
            w.camera.snap()
    elif label in ("orbit", "clip_orbit"):
        from PySide6.QtCore import QPointF
        w._press = QPointF(21, 16)
        w.camera.orbit(13.0, -5.0)
    elif label == "select":
        state.select([plan["primary"]])
    elif label == "hover":
        state.set_hovered(plan["secondary"])
    elif label == "hide":
        state.set_hidden([plan["primary"]], True)
    elif label == "undo":
        if not state.undo():
            raise RuntimeError("The hide operation did not populate the undo stack")
    elif label in ("transparency", "opaque"):
        state.part_alpha[plan["primary"]] = 0.39 if label == "transparency" else 1.0
        state.render_changed.emit()
    elif label in ("clip", "unclip"):
        plane = (plan["section_position"], plan["section_flip"])
        w.sections[plan["section_axis"]] = plane if label == "clip" else None
        w.invalidate_labels()


def targets(ids):
    counts = np.bincount(ids[ids >= 0])
    order = sorted(np.flatnonzero(counts), key=lambda i: (-counts[i], i))
    if len(order) < 2:
        raise RuntimeError("Need two visible opaque items for independent select and hover")
    return int(order[0]), int(order[1])


def probe_points(ids, flags, primary):
    """Include a real item, a cut if present, and a fixed corner even on a mostly empty image."""
    points = [[0, 0]]
    for mask in (ids == primary, ids >= 0, (flags & 2) != 0):
        pos = np.flatnonzero(mask)
        if pos.size:
            y, x = divmod(int(pos[pos.size // 2]), ids.shape[1])
            if [x, y] not in points:
                points.append([x, y])
    return points


def triangle_mapping(renderer, packed):
    # Exact packed pixels plus this table cover every part, LOD and original triangle.
    codes = np.unique(packed)
    table = np.column_stack((codes, *renderer.triangle_info(codes))).astype("<i8")
    if np.any(table[codes != 0, 1:] < 0):
        raise ValueError("Unresolved non-background triangle")
    return dict(mapping_sha256=digest(table), distinct_codes=len(codes),
                levels=np.unique(table[table[:, 1] >= 0, 2]).tolist())


def probes(renderer, frame, points):
    ids = frame["ids"]
    h, w = ids.shape
    grid = [(w * (2*i+1) // 34, h * (2*j+1) // 22) for j in range(11) for i in range(17)]
    coords = grid + points
    x, y = np.array(coords).T
    packed = frame["triangle"][y, x]
    part, level, original = renderer.triangle_info(packed)
    items = renderer.ids_at(coords)
    triangles = renderer.triangles_at(coords)
    expected = [(int(p), int(t)) if p >= 0 else None for p, t in zip(part, original)]
    if not np.array_equal(items, ids[y, x]) or triangles != expected:
        raise RuntimeError("Point gathers disagree with full readback at sampled coordinates")
    picks = []
    for px, py in points:
        item, world, cap = renderer.pick(px, py)
        picks.append(dict(x=px, y=py, item=int(item), cut=bool(cap),
                          world=None if world is None else np.asarray(world).tolist()))
    table = np.column_stack((x, y, items, part, level, original)).astype("<i8")
    return {**triangle_mapping(renderer, frame["triangle"]), "picks": picks,
            "grid_count": len(coords), "grid_sha256": digest(table.tobytes()),
            "grid_examples_xy_item_part_lod_original": table[-len(points):].tolist()}


def capture(root, model_id, size, work, role, *, vulkan_only=False):
    """Executed by a fresh interpreter with only the selected source tree on its import path."""
    sys.path.insert(0, str(root))
    manifest = sources(root)
    if vulkan_only:
        from wgpu.backends.wgpu_native.extras import set_instance_extras
        set_instance_extras(backends=["Vulkan"])
    from PySide6.QtWidgets import QApplication
    import wgpu
    from app import config
    from app.gpu.device import get_gpu
    from app.gpu.renderer import WGSL, WgpuRenderer
    from app.gpu.viewport import WgpuModelViewport
    from app.state import SceneState
    from app.viewer.dataset import ModelDataset

    if config.ROOT.resolve() != root or WGSL.resolve() != root / "app/gpu/wgsl":
        raise RuntimeError("Renderer or WGSL was imported from the wrong tree")
    app = QApplication(["visual_ab"])
    entry, model = load_model(model_id)
    print("Selecting adapter", model_id, root, flush=True)
    gpu = get_gpu()
    if vulkan_only and gpu.backend != "Vulkan":
        raise RuntimeError(f"Expected Vulkan, got {gpu.info}")
    if gpu.adapter_type == "CPU" or gpu.emulated:
        raise RuntimeError(f"Need a real hardware adapter: {gpu.info}")
    settings = dict(config.DEFAULT_SETTINGS)
    state = SceneState(ModelDataset(model), settings)
    w = WgpuModelViewport(model, state, settings, entry, gpu=gpu)
    state.opaque_materials = model.kind == "procedural"
    state.part_alpha = np.ones(len(model.items), np.float32)
    if w.devicePixelRatioF() != 2:
        raise RuntimeError(f"Expected DPR 2, got {w.devicePixelRatioF()}")
    identity = dict(device_info=dict(gpu.adapter.info), qt_opengl=os.environ.get("QT_OPENGL"),
                    vulkan_only=vulkan_only, model=model_id, parts=len(model.parts), items=len(model.items),
                    triangles=int(model.triangle_count), adapter=str(gpu.info), wgpu=wgpu.__version__,
                    vertices_sha256=digest(np.ascontiguousarray(model.vertices)),
                    indices_sha256=digest(np.ascontiguousarray(model.indices)))
    data = dict(harness_sha256=digest(Path(__file__).read_bytes()),
                root=str(root), pid=os.getpid(), identity=identity, sources=manifest, frames={})
    plan_file = work / "plan.json"
    plan = (dict(section_plan(model_id, model), points={})
            if role == "before" else json.loads(plan_file.read_text(encoding="utf-8")))
    target = None
    try:
        for label in STATES:
            print(role, model_id, gpu.info, label, flush=True)
            action(w, label, plan, size)
            if label == "initial":
                w._init_backend()
                if not isinstance(w.renderer, WgpuRenderer):
                    raise RuntimeError(w.graphics_error or "Expected WgpuRenderer")
            width, height = w._physical_size()
            if target is None or tuple(target.size[:2]) != (width, height):
                if target is not None:
                    target.destroy()
                target = w._offscreen_begin(width, height)
            if not w._render_into(target, width, height):
                raise RuntimeError(w.graphics_error or f"Incomplete frame {label}")
            w._press = None
            r = w.renderer
            if (tuple(r.size) != (width, height) or r.samples != 4 or w.rsettings.msaa != 4
                    or target.format != "rgba8unorm"):
                raise RuntimeError(f"Unexpected render target {r.size}, {r.samples}x, {target.format}")
            raw = gpu.queue.read_texture({"texture": target}, {"bytes_per_row": width * 4},
                                         (width, height, 1))
            rgba = np.frombuffer(raw, np.uint8).reshape(height, width, 4)
            ids, flags = r.read_ids()
            frame = dict(rgba=rgba, ids=ids, flags=flags, depth=r.read_depth(), triangle=r.read_triangles())
            if not np.isfinite(frame["depth"]).all():
                raise RuntimeError(f"Non-finite depth in {label}")
            if role == "before":
                if label == "orbit":
                    plan["primary"], plan["secondary"] = targets(ids)
                plan["points"][label] = probe_points(ids, flags, plan.get("primary", -2))
            probe = probes(r, frame, plan["points"][label])
            primary = None if label in ("initial", "idle") else int((ids == plan["primary"]).sum())
            facts = dict(rgb_sha256=digest(np.ascontiguousarray(rgba[..., :3])),
                         culled=bool(r.culled_frame), drawn=int(r.drawn_tris),
                         size=[width, height], msaa=int(r.samples), camera=np.asarray(r.last_vp).tolist(),
                         foreground=int((ids >= 0).sum()), primary=primary, rgba_sha256=digest(rgba),
                         selected=int(np.count_nonzero(flags & 1)), cut=int(np.count_nonzero(flags & 2)),
                         oit_draws=int(r.oit.last_draws), probes=probe)
            data["frames"][label] = facts
            np.savez(work / role / f"{label}.npz", **frame)
    finally:
        if target is not None:
            target.destroy()
        w.dispose()
        app.quit()
    if role == "before":
        save_json(plan_file, plan)
    if manifest != sources(root):
        raise RuntimeError(f"Source edits during capture in {root}. Rerun against stable trees.")
    save_json(work / role / "capture.json", data)


def changed(a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        raise ValueError(f"Readback layout changed: {a.shape} {a.dtype} vs {b.shape} {b.dtype}")
    if a.dtype == np.float32:  # compare exact depth bits including the sign of zero
        a, b = a.view(np.uint32), b.view(np.uint32)
    mask = a != b
    return mask.any(axis=2) if mask.ndim == 3 else mask


def compare_plane(arrays):
    masks = {k: changed(arrays[i], arrays[j]) for k, (i, j) in PAIRS.items()}
    stable = masks["ab"] & ~(masks["aa"] | masks["bb"])
    union = masks["ab"] | masks["aa"] | masks["bb"]
    row = {k: int(m.sum()) for k, m in masks.items()}
    row.update(stable_ab=int(stable.sum()), examples=[], max_abs_ab=0)
    if union.any():
        a, _, b, _ = arrays
        if masks["ab"].any():
            row["max_abs_ab"] = float(np.max(np.abs(a[masks["ab"]].astype(float) - b[masks["ab"]])))
        for index in np.flatnonzero(union)[:5]:
            y, x = divmod(int(index), a.shape[1])
            row["examples"].append({"xy": [x, y], **{k: v[y, x].tolist() for k, v in zip(ROLES, arrays)}})
    return row, union


def coverage(frames):
    issues = []
    if not frames["initial"]["foreground"] or not frames["select"]["selected"]:
        issues.append("empty model or ineffective selection")
    if frames["idle"]["camera"] == frames["orbit"]["camera"]:
        issues.append("no camera movement on orbit")
    if frames["select"]["rgba_sha256"] == frames["hover"]["rgba_sha256"]:
        issues.append("no visual response on hover")
    if frames["hide"]["primary"] or not frames["undo"]["primary"]:
        issues.append("hide/undo failed to remove then restore primary item")
    if not frames["transparency"]["oit_draws"] or frames["transparency"]["primary"]:
        issues.append("primary item did not move to the transparency pass")
    if not frames["clip"]["cut"] or frames["unclip"]["cut"]:
        issues.append("missing cut face or stale cap after unclip")
    if frames["resize"]["size"] == frames["clip"]["size"] or frames["resize_back"]["size"] != frames["initial"]["size"]:
        issues.append("resize did not change then restore dimensions")
    return issues


def compare_frame(work, out, label, facts):
    from PIL import Image
    row = {"state": label, "size": facts[0]["size"], "planes": {}, "images": {}}
    row["probe_mismatch"] = {k: facts[i]["probes"] != facts[j]["probes"] for k, (i, j) in PAIRS.items()}
    row["camera_mismatch"] = any(f["camera"] != facts[0]["camera"] for f in facts)
    width, height = row["size"]
    union = np.zeros((height, width), bool)
    with ExitStack() as stack:
        files = [stack.enter_context(np.load(work / r / f"{label}.npz", allow_pickle=False)) for r in ROLES]
        for key in PLANES:
            arrays = [f[key] for f in files]
            row["planes"][key], mask = compare_plane(arrays)
            union |= mask
            if key == "rgba":
                before, _, after, _ = arrays
        row["different_any_pair"] = int(union.sum())
        row["ok"] = not (union.any() or any(row["probe_mismatch"].values()) or row["camera_mismatch"])
        if label in EXAMPLES or not row["ok"]:
            rgb_diff = np.abs(before[..., :3].astype(np.int16) - after[..., :3]).astype(np.uint8)
            for suffix, pix in (("before", before), ("after", after), ("abs_rgb", rgb_diff),
                                ("any_mismatch", union.astype(np.uint8) * 255)):
                name = f"{label}-{suffix}.png"
                Image.fromarray(pix).save(out / name, compress_level=1)
                row["images"][suffix] = name
    return row


def child_env(temp, adapter):
    # Keep the system graphics driver and interpreter paths, drop inherited app overrides.
    env = {k: v for k, v in os.environ.items() if not k.startswith(("ANATOMY_", "AE_", "QT_", "WGPU_"))}
    if sys.platform == "win32" and os.environ.get("QT_OPENGL") == "desktop":
        env["QT_OPENGL"] = "desktop"
    env.update({k: str(temp) for k in ("LOCALAPPDATA", "APPDATA", "HOME", "USERPROFILE", "XDG_DATA_HOME",
                                       "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "WGPU_CACHE_DIR",
                                       "TMP", "TEMP", "TMPDIR")})
    env.update({k: "1" for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                  "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS")})
    env.update(ANATOMY_PREPARED_CACHE="off", ANATOMY_RENDERER="wgpu", ANATOMY_WGPU_ADAPTER=adapter,
               AE_LOCAL_MODEL_LIBRARY=str(temp / "overlay"), PYTHONHASHSEED="0", PYTHONPATH="",
               QT_QPA_PLATFORM="offscreen", QT_SCALE_FACTOR="2", PYTHONDONTWRITEBYTECODE="1")
    return env


def run_model(args, name, out):
    out.mkdir()
    harness_sha256 = digest(Path(__file__).read_bytes())
    with tempfile.TemporaryDirectory(dir=args.scratch or out) as workdir:
        work = Path(workdir).resolve()
        runs = {}
        for role in CAPTURE_ORDER:
            root = args.before if role.startswith("before") else args.after
            temp = work / role
            temp.mkdir()
            cmd = [sys.executable, "-B", "-P", "-X", f"pycache_prefix={temp / 'pycache'}",
                   str(Path(__file__).resolve()), "--capture", role, "--out", str(work),
                   "--source", str(root), "--timeout", str(args.timeout),
                   "--models", name, "--size", *map(str, args.size)]
            if args.vulkan_only:
                cmd.append("--vulkan-only")
            if args.gpu_run:
                cmd = [sys.executable, "-B", str(args.gpu_run), *cmd]
            with (out / f"{role}.log").open("w", encoding="utf-8") as log:
                subprocess.run(cmd, cwd=temp, env=child_env(temp, args.adapter),
                               stdout=log, stderr=subprocess.STDOUT, check=True)
            runs[role] = json.loads((temp / "capture.json").read_text(encoding="utf-8"))
            if runs[role]["harness_sha256"] != harness_sha256 or Path(runs[role]["root"]) != root:
                raise RuntimeError(f"{role}: unexpected source root or harness changed during capture")
            save_json(out / f"{role}.json", runs[role])
        plan = json.loads((work / "plan.json").read_text(encoding="utf-8"))
        issues = []
        for role, run in runs.items():
            if run["identity"] != runs["before"]["identity"]:
                issues.append(f"{role}: input model geometry or adapter identity changed")
            if run["sources"] != runs[role.removesuffix("_repeat")]["sources"]:
                issues.append(f"{role}: source changed between repeats")
            issues.extend(f"{role}: {msg}" for msg in coverage(run["frames"]))
        rows = [compare_frame(work, out, label, [runs[r]["frames"][label] for r in ROLES]) for label in STATES]
        result = dict(model=name, identity=runs["before"]["identity"], plan=plan, issues=issues, frames=rows,
                      ok=not issues and all(row["ok"] for row in rows))
        save_json(out / "comparison.json", result)
        return result


def report_records(out, report, adapter):
    """Copyable v1 offline report sections. Only real model PNGs go into the screenshot list."""
    records = dict(version=1, tests=[], evidence=[], screenshots=[])
    for model in report["models"]:
        name = model["model"]
        title = f"WGPU visual parity on {adapter} / {name}"
        ref = f"visual-{adapter.lower().replace(' ', '-')}-{name}"
        path = out / model.get("comparison", "summary.json")
        records["evidence"].append(dict(id=ref, title=title, path=path.relative_to(out).as_posix(), raw=model))
        records["tests"].append(dict(name=title, evidence=[ref], status="pass" if model["ok"] else "fail",
            detail=("Exact matches in both repeats across every captured state." if model["ok"] else
                    "Inspect frame differences, repeat controls or process errors in the linked evidence.")))
        if name == "synthetic" or "comparison" not in model:
            continue
        comparison = json.loads(path.read_text(encoding="utf-8"))
        for row in comparison["frames"]:
            if row["state"] in ("orbit", "transparency", "clip") or not row["ok"]:
                images = row["images"]
                records["screenshots"].append(dict(name=f"{title} / {row['state']}", evidence=[ref],
                    before=f"{name}/{images['before']}", after=f"{name}/{images['after']}",
                    note=f"{row['planes']['rgba']['ab']} differing RGBA pixels in the first pair. "
                         f"{row['planes']['rgba']['aa']} in the baseline control."))
    save_json(out / "report.json", records)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--before", type=Path)
    ap.add_argument("--after", type=Path, default=Path(__file__).resolve().parents[3])
    ap.add_argument("--adapter")
    ap.add_argument("--models", nargs="+", default=["synthetic", "tongue_papillae"])
    ap.add_argument("--size", type=int, nargs=2, default=(1280, 800))
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--gpu-run", type=Path, help="Python GPU lock wrapper")
    ap.add_argument("--scratch", type=Path, help="Parent for temporary captures and profiles (default: output)")
    ap.add_argument("--vulkan-only", action="store_true", help="Limit WGPU discovery to Vulkan in each worker")
    ap.add_argument("--timeout", type=int, default=0, help="Worker timeout in seconds after lock acquisition (0: off)")
    ap.add_argument("--source", type=Path, help=argparse.SUPPRESS)
    ap.add_argument("--capture", choices=ROLES, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.timeout < 0:
        ap.error("--timeout must be non-negative")
    if args.capture:
        if not args.source or Path.cwd().resolve() != (args.out / args.capture).resolve():
            ap.error("Run the coordinator to create an isolated capture")
        if args.timeout:
            faulthandler.dump_traceback_later(args.timeout, exit=True)
        try:
            capture(args.source.resolve(strict=True), args.models[0], args.size, args.out, args.capture,
                    vulkan_only=args.vulkan_only)
        finally:
            if args.timeout:
                faulthandler.cancel_dump_traceback_later()
        return 0
    if not args.before or not args.adapter:
        ap.error("--before and --adapter are required")
    args.before, args.after = args.before.resolve(strict=True), args.after.resolve(strict=True)
    if args.before.samefile(args.after):
        ap.error("Provide two distinct source trees")
    if any(v % 2 for v in args.size) or args.size[0] < 640 or args.size[1] < 480:
        ap.error("DPR 2 requires even physical dimensions of at least 640x480")
    if any(not name.replace("_", "").isalnum() for name in args.models) or len(set(args.models)) != len(args.models):
        ap.error("Use unique catalog IDs or synthetic")
    if args.gpu_run:
        args.gpu_run = args.gpu_run.resolve(strict=True)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    report = dict(started=datetime.now(timezone.utc).isoformat(), command=sys.argv, models=[], ok=False)
    for name in args.models:
        try:
            result = run_model(args, name, out / name)
            report["models"].append(dict(model=name, ok=result["ok"], issues=result["issues"],
                failed_frames=[r["state"] for r in result["frames"] if not r["ok"]],
                comparison=f"{name}/comparison.json"))
        except Exception:
            report["models"].append(dict(model=name, ok=False, error=traceback.format_exc()))
        print(json.dumps(report["models"][-1]), flush=True)
        save_json(out / "summary.json", report)
    report.update(ok=all(m["ok"] for m in report["models"]), finished=datetime.now(timezone.utc).isoformat())
    save_json(out / "summary.json", report)
    report_records(out, report, args.adapter)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
