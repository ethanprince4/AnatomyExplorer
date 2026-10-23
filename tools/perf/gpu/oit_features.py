"""Root-only, serial GPU acceptance/performance harness for OIT feature specialization.

Requires --run-gpu. Import and --help never request an adapter. One model upload,
two OIT passes: unmodified 594d097 reference loaded from git, and working-tree
production. No imports from ignored research scripts and no production monkeypatch.

Parity captures the FIRST frame and its replay, through actual renderer look/cache
transitions, plus generic encode with alpha-test textures and non-boolean detail.
Each capture includes a repeated baseline to expose history drift. Bounce is zero
only for first-frame parity (to remove unrelated previous-frame GI); timing uses
normal bounce. Exact color/OIT differences are diagnostics requiring visual review;
IDs, depth and picking remain strict. --require-exact also gates color/OIT for CI.
Transition CPU submission and queue-completion timings precede all image reads,
with OIT pipeline creation counted separately from cached-pipeline latency. A fresh
pass cache does not imply a cold driver/compiler cache; the renderer is shared.

Animated fixture: stage 0. Static textured companion: stages 1/2 (the renderer
intentionally refuses compression for morph/procedural animation). Real models
are read-only; --catalog resolves --model as a catalog ID. They default to the
normal cases; new direct controls require visible textures. Outputs go to --out.

Root, AFTER other GPU jobs finish:
    python -B tools/perf/gpu/oit_features.py --run-gpu --size 3840 2160 --stages 0 1 2
    python -B tools/perf/gpu/oit_features.py --run-gpu --parity-only --cases new --stages 0 1 2
    python -B tools/perf/gpu/oit_features.py --run-gpu --catalog --model liver_lobule --cases normal --stages 0
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import types

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
BASE_REV = "594d09796f74228e54dcbcb313c616bc210c4df1"
REFERENCE_FILES = ("app/gpu/oit.py", *(f"app/gpu/wgsl/{name}.wgsl" for name in ("oit", "shading", "vertex", "geom")))
REFERENCE_SHA256 = dict(zip(REFERENCE_FILES, (
    "31df1f504ce5a4dd7c316812e5fd318e739096a2d2eebf45bad68fc57c99a003",
    "cf883cafae8849beb1959533a203972995779b01d73c824f99299b0fe64343ef",
    "f95ec34a894240c7fdb32cb093a27b95802741d05dfb127e4582c224c1b1e300",
    "8037747b13c209868bea368cd3655f1c932313090faf55b6df5f825797da7a20",
    "5d13ddf33f294b0864a9908f86a73f784b3bce6cb87729a3143e0d8370926336",
)))


def reference_sources(snapshot=None):
    """CPU only. Explicit snapshot/env opt-in; otherwise retain the pinned Git default.

    The manifest AND bytes must match hashes pinned here, before any Python executes.
    An untrusted manifest cannot bless replacement Python or redirect a file read.
    """
    snapshot = snapshot or os.environ.get("ANATOMY_OIT_REFERENCE")
    if snapshot:
        root = Path(snapshot).expanduser().resolve(strict=True)
        def bounded(path):
            candidate = (root / path).resolve(strict=True)
            if not candidate.is_relative_to(root) or not candidate.is_file():
                raise ValueError(f"reference path escapes snapshot or is not a file: {path}")
            return candidate
        manifest = json.loads(bounded("manifest.json").read_text(encoding="utf-8"))
        if manifest.get("revision") != BASE_REV or manifest.get("sha256") != REFERENCE_SHA256:
            raise ValueError("reference manifest revision, paths or SHA256 do not match pinned 594d097")
        sources = {path: bounded(path).read_bytes() for path in REFERENCE_FILES}
    else:
        sources = {path: subprocess.check_output(["git", "show", f"{BASE_REV}:{path}"], cwd=ROOT)
                   for path in REFERENCE_FILES}
    if {path: hashlib.sha256(data).hexdigest() for path, data in sources.items()} != REFERENCE_SHA256:
        raise ValueError("reference file SHA256 mismatch against pinned 594d097")
    return sources


def export_reference(folder):
    """CPU-only export from Git into a new folder; never overwrite existing files."""
    sources = {path: subprocess.check_output(["git", "show", f"{BASE_REV}:{path}"], cwd=ROOT)
               for path in REFERENCE_FILES}
    if {p: hashlib.sha256(b).hexdigest() for p, b in sources.items()} != REFERENCE_SHA256:
        raise ValueError("Git reference SHA256 mismatch")
    root = Path(folder).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=False)
    for path, data in sources.items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    (root / "manifest.json").write_text(json.dumps({"revision": BASE_REV, "sha256": REFERENCE_SHA256}, indent=2),
                                        encoding="utf-8")
    reference_sources(root)
    return root


def baseline_class(snapshot=None):
    """Load the pinned pass and WGSL into a separate namespace, without changing imports."""
    sources = reference_sources(snapshot)
    name = "_oit_features_reference"
    mod = types.ModuleType(name)
    mod.__file__ = str(ROOT / "app/gpu/oit.py")
    sys.modules[name] = mod  # dataclasses resolves annotations through this namespace
    exec(compile(sources["app/gpu/oit.py"], f"{BASE_REV}:app/gpu/oit.py", "exec"), mod.__dict__)
    mod._read = lambda file: sources[f"app/gpu/wgsl/{file}"].decode("utf-8")
    return mod.OitPass, {p: hashlib.sha256(b).hexdigest() for p, b in sources.items()}


def make_fixture(output, animated):
    import numpy as np
    from tests.gpu.b2_scene import glb_bytes, attach_animation, anim_frame
    from app.viewer.model import Model

    path = output / "fixture.glb"
    path.write_bytes(glb_bytes(alpha_cut=False))
    model = Model(path)
    model.lod = {}
    for i, part in enumerate(model.parts):
        if i < 3:
            part.look.translucent, part.look.alpha = True, .55
        if i == 0:
            part.look.stripe = {"period": .1, "threshold": .3, "edge": .025, "i_mix": 1., "shorten": .35,
                                "a_band_colour": [.55, .12, .1], "i_band_colour": [.8, .55, .45]}
            part.look.facing = (.1, .8, 1.5)
            part.has_fibre = True
            a, b = part.vertex_base, part.vertex_base + part.vertex_count
            model.vertices[a:b, 12] = model.vertices[a:b, 1] * 3.
        if i == 1:
            part.look.detail = (.25, 15., .5, 2.)
        if i == 2:
            part.look.mottle = {"scale": 6., "detail": 2., "from_min": .35, "from_max": .65,
                                "colour_a": [.4, .1, .08], "colour_b": [.75, .4, .3]}
        if i == 3:
            model.items[part.item].clip = False
    if animated:
        attach_animation(model)
        model.anim_frame = lambda t: anim_frame(model, t, modes={0: 2, 1: 1, 2: 0, 3: 0})
    else:
        model.vertices[:, 6:12] = 0
        for part in model.parts:
            part.has_morph = False
        model.node_weights = {p.node: 0. for p in model.parts}
    return model


def metrics(a, b):
    import numpy as np
    if a.shape != b.shape:
        return {"equal": False, "shape_mismatch": [a.shape, b.shape]}
    finite = np.isfinite(a) & np.isfinite(b)
    diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
    out = {"equal": bool(np.array_equal(a, b)), "different_values": int(np.count_nonzero(a != b)),
           "nonfinite_values": int(np.count_nonzero(~finite)),
           "max_abs": float(diff[finite].max()) if finite.any() else None,
           "mean_abs": float(diff[finite].mean()) if finite.any() else None}
    if a.dtype == np.uint8 and a.ndim == 3:
        pixel = diff[..., :3].max(-1)
        out.update(changed_pixels=int((pixel > 0).sum()), pixels_over_1=int((pixel > 1).sum()),
                   pixels_over_2=int((pixel > 2).sum()))
    return out


VISUAL_METRICS = frozenset({"color", "accum", "weight"})


def validation_status(rows, exercises=()):
    """Keep bit diagnostics without declaring every color bit a quality failure."""
    exact, render_ok, review = bool(rows), True, False
    for row in rows:
        for key, metric in row["metrics"].items():
            valid = not metric.get("shape_mismatch") and not metric.get("nonfinite_values", 0)
            equal = metric["equal"] and valid
            exact &= equal
            if not valid or (key not in VISUAL_METRICS and not equal):
                render_ok = False
            elif not equal:
                review = True
    render_ok &= all(check["passed"] for check in exercises)
    control_review = any(check.get("visual_review_needed", False) for check in exercises)
    review |= control_review
    exact &= not control_review
    return {"exact": bool(exact), "render_ok": bool(render_ok), "visual_review_needed": review,
            "status": ("render_failed" if not render_ok else "visual_review_needed" if review else
                       "exact" if rows else "not_run")}


def measure_submission(submit, wait, pas):
    """Parity-only wall timing; no texture reads or GPU timestamp-query changes."""
    before = len(pas._pipes), len(pas._res_pipes)
    start = time.perf_counter()
    submit()
    submitted = time.perf_counter()
    wait()
    completed = time.perf_counter()
    after = len(pas._pipes), len(pas._res_pipes)
    new = tuple(b - a for a, b in zip(before, after))
    return {"submit_ms": (submitted - start) * 1000,
            "completion_ms": (completed - start) * 1000,
            "post_submit_wait_ms": (completed - submitted) * 1000,
            "pipelines_before": before[0], "pipelines_after": after[0], "new_pipelines": new[0],
            "resolve_pipelines_before": before[1], "resolve_pipelines_after": after[1],
            "new_resolve_pipelines": new[1],
            "latency_kind": "pipeline_creation_inclusive" if any(new) else "cached_pipelines"}


def capture(renderer, target, size, pixels=None):
    import numpy as np
    r = renderer
    ids, flags = r.read_ids()
    if pixels is None:
        pixels = [(int(size[0] * x), int(size[1] * y)) for y in (.25, .5, .75) for x in (.25, .5, .75)]
        y, x = np.where(ids >= 0)
        if len(y):
            pixels += [(int(x[i]), int(y[i])) for i in np.linspace(0, len(y) - 1, min(9, len(y)), dtype=int)]
    picks = [[item, *([-1e300] * 3 if point is None else point), int(cap)]
             for item, point, cap in (r.pick(int(x), int(y)) for x, y in pixels)]
    return {"color": r.read_final(target, size), "ids": ids, "flags": flags, "depth": r.read_depth(),
            "accum": r._read_texture(r.oit_t["accum"], 8, np.float16, 4),
            "weight": r._read_texture(r.oit_t["weight"], 2, np.float16, 1),
            "picks": np.asarray(picks), "pick_pixels": np.asarray(pixels)}


def unpack_shade(block):
    """Invert ShadeU packing for direct-encode replay; layout is the production layout."""
    import numpy as np
    from app.gpu.shading_uniforms import FIELDS
    values = {}
    for f in FIELDS:
        dtype = {"f32": np.float32, "i32": np.int32, "u32": np.uint32}[f.base]
        if len(f.shape) < 2:
            a = np.frombuffer(block, dtype, f.shape[0] if f.shape else 1, f.offset).copy()
            values[f.name] = a if f.shape else a[0].item()
        else:
            a = np.stack([np.frombuffer(block, dtype, f.shape[1], f.offset + i * f.stride)
                          for i in range(f.shape[0])])
            values[f.name] = a.T.copy() if f.wgsl_type.startswith("mat") else a.copy()
    return values


def direct_draws(draws, name):
    """Independent source-alpha controls cannot be overridden by ghost/facing/item alpha."""
    from app.gpu.oit import OitDraw
    changed = []
    for draw in draws:
        u = dict(draw.uniforms)
        if name in ORDINARY_DIRECT_CASES:
            # Textured fixture draws retain actual UVs and checker alpha. Disable
            # all three alternate alpha sources, including the batched item table.
            if u["u_has_tex"] != 1 or draw.texture is None:
                continue
            u.update(u_ghost=0, u_batched=0, u_facing_on=0, u_alpha=.55, u_alpha_mul=1., u_alpha_cut=0.)
            if name == "direct_source_alpha_low":
                u["u_alpha"] = .2
            elif name == "direct_source_alpha_zero":
                u["u_alpha"] = 0.
            elif name == "direct_opacity_low":
                u["u_alpha_mul"] = .25
            elif name == "direct_alpha_cut":
                # .55 * texture alpha <= .55: every textured fragment must fail.
                # Unlike zero-alpha texels alone, this MUST alter positive coverage.
                u["u_alpha_cut"] = .6
        elif name == "direct_alpha_test_detail_nonzero":
            if u["u_has_tex"] == 1:
                u["u_alpha_cut"] = .5
            if u["u_detail_on"]:
                u["u_detail_on"] = -2  # shader's actual predicate, not == 1
        elif name == "direct_features_off":
            u.update(u_stripe=2, u_has_tex=0, u_mottle=0, u_detail_on=0)
        changed.append(OitDraw(draw.part, draw.first, draw.count, draw.item, u, draw.texture))
    if not changed:
        raise AssertionError(f"{name} needs visible textured OIT draws; use the synthetic fixture")
    return changed


def direct_exercise(name, reference, weight):
    """Check actual rendered coverage, not just the uniform values sent to encode."""
    import numpy as np
    finite = bool(np.isfinite(weight).all())
    positive = int(np.count_nonzero(weight > 0))
    check = {"case": name, "positive_weight_values": positive}
    if name == "direct_ordinary":
        check["passed"] = finite and positive > 0
    else:
        diff = metrics(reference, weight)
        check["control_metrics"] = diff
        if name in {"direct_source_alpha_zero", "direct_alpha_cut"}:
            passed = bool(np.all(weight == 0)) and bool(np.any(reference > 0))
        elif name == "direct_ordinary_restore":
            passed = positive > 0
            check["visual_review_needed"] = not diff["equal"]
        else:
            # Lower source alpha / opacity must retain coverage and lower total weight.
            passed = positive > 0 and float(weight.sum(dtype=np.float64)) < float(reference.sum(dtype=np.float64))
        check["passed"] = finite and passed
    return check


def direct_parity(r, passes, size, cases, wait, latency, exercises):
    """Generic encode controls; new ordinary inputs each have a first frame and replay."""
    import numpy as np
    from app.gpu.oit import OitDraw
    from app.gpu.shading_uniforms import SIZE
    k = passes["features"]._kept
    if k is None or not len(k.part):
        raise AssertionError("direct parity needs visible translucent fixture parts")
    draws = []
    for pi in k.part.tolist():
        slot = k.slot_of[pi]
        row = k.rows[slot]
        u = unpack_shade(k.blocks[slot, :SIZE].tobytes())
        u.update(u_model=row[:16].reshape(4, 4).T, u_nmat=row[16:28].reshape(3, 4)[:, :3].T,
                 u_weight=float(row[52]), u_ghost=int(row[53]), u_ghost_alpha=float(row[54]),
                 u_alpha_mul=float(row[55]), u_facing=row[56:59], u_facing_on=int(row[59]),
                 u_viewproj=r.last_vp)
        tx = r.model.parts[pi].look.texture
        texture = r._texture_view(tx) if tx is not None and u["u_has_tex"] == 1 else None
        first, count = r.geom.ranges[pi][int(r._level_arr[pi])]
        draws.append(OitDraw(pi, first, count, r.model.parts[pi].item, u, texture))
    out, controls = [], {}
    for name in cases:
        changed = direct_draws(draws, name)
        for phase in (("first", "replay") if name in ORDINARY_DIRECT_CASES else ("first",)):
            reference = None
            for variant in ("baseline", "features", "baseline_repeat"):
                pas = passes["baseline" if variant == "baseline_repeat" else variant]
                def submit():
                    enc = r.device.create_command_encoder()
                    pas.encode(enc, changed, size=size, samples=r.samples, depth_view=r.v["vis_depth"],
                               targets=r.oit_t, items=r._items_v, spec=r._spec_v, anim_tab=r.anim_section())
                    r.device.queue.submit([enc.finish()])
                measured = measure_submission(submit, wait, pas)
                latency.append({"case": name, "phase": phase, "variant": variant, "path": "direct", **measured})
                arrays = {"accum": r._read_texture(r.oit_t["accum"], 8, np.float16, 4),
                          "weight": r._read_texture(r.oit_t["weight"], 2, np.float16, 1)}
                if name in ORDINARY_DIRECT_CASES:
                    key = (variant, phase)
                    if name == "direct_ordinary":
                        controls[key] = arrays["weight"]
                    check = direct_exercise(name, controls[key], arrays["weight"])
                    exercises.append({**check, "phase": phase, "variant": variant})
                if reference is None:
                    reference = arrays
                else:
                    out.append({"case": name, "phase": phase, "variant": variant,
                                "metrics": {key: metrics(reference[key], value) for key, value in arrays.items()}})
    return out


STEPS = ("authored", "stripes_off", "stripes_on", "custom_colour", "restore_colour", "hidden",
         "hidden_stripes_off", "shown", "xray", "ghost_zero_source", "ghost_zero_alpha", "selection",
         "cut", "corner", "opaque_override", "restore")
ORDINARY_STEPS = ("ordinary_authored", "ordinary_opacity_low", "ordinary_opacity_zero", "ordinary_opacity_restore",
                  "ordinary_opaque", "ordinary_opaque_to_translucent", "ordinary_restore")
DIRECT_CASES = ("direct_authored", "direct_alpha_test_detail_nonzero", "direct_features_off", "direct_restore")
ORDINARY_DIRECT_CASES = ("direct_ordinary", "direct_source_alpha_low", "direct_source_alpha_zero",
                         "direct_opacity_low", "direct_alpha_cut", "direct_ordinary_restore")
ALL_CASES = STEPS + ORDINARY_STEPS + DIRECT_CASES + ORDINARY_DIRECT_CASES
CASE_GROUPS = {"normal": STEPS + DIRECT_CASES, "ordinary": ORDINARY_STEPS,
               "ordinary_direct": ORDINARY_DIRECT_CASES, "new": ORDINARY_STEPS + ORDINARY_DIRECT_CASES}


def select_cases(cases=None):
    """Canonical order preserves transitions; direct controls are explicit dependencies."""
    if cases is None:
        return ALL_CASES
    selected = set()
    for name in cases:
        if name not in ALL_CASES and name not in CASE_GROUPS:
            raise ValueError(f"unknown case {name!r}; choose from {', '.join(ALL_CASES + tuple(CASE_GROUPS))}")
        selected.update(CASE_GROUPS.get(name, (name,)))
    if selected.intersection(ORDINARY_DIRECT_CASES):
        selected.add("direct_ordinary")
    # This case must really transition from an opaque frame, even in a subset run.
    if "ordinary_opaque_to_translucent" in selected:
        selected.add("ordinary_opaque")
    if not selected:
        raise ValueError("select at least one case")
    return tuple(name for name in ALL_CASES if name in selected)


def motion_fraction(step, count):
    return min(max(step / max(count - 1, 1), 0.), 1.)


def case_state(name, *, item_count, focus, planes, samples=4, bounce=0.):
    import numpy as np
    from app.viewer.renderer import FrameState, Settings
    fs, settings = FrameState(), Settings(msaa=samples, bounce=bounce)
    if name in ORDINARY_STEPS:
        fs.ghost = np.zeros(item_count, bool)
        if name in {"ordinary_opacity_low", "ordinary_opacity_zero", "ordinary_opaque_to_translucent"}:
            fs.alpha = np.full(item_count, {"ordinary_opacity_low": .25, "ordinary_opacity_zero": 0.,
                                          "ordinary_opaque_to_translucent": .4}[name], np.float32)
        fs.opaque_materials = name in {"ordinary_opaque", "ordinary_opaque_to_translucent"}
    else:
        fs.ghost = np.ones(item_count, bool)
        fs.ghost[focus] = False
        settings.stripes = name not in {"stripes_off", "hidden_stripes_off", "shown"}
        if name == "custom_colour":
            fs.override = {i: (.2, .65, .35) for i in range(item_count)}
        if name == "ghost_zero_source":
            fs.alpha = np.zeros(item_count, np.float32)
        if name == "ghost_zero_alpha":
            settings.ghost_alpha = 0.
        if name in {"selection", "xray"}:
            fs.selected, fs.hovered = frozenset({focus}), (focus + 1) % item_count
        if name in {"cut", "corner"}:
            fs.clip_planes, fs.clip_on = planes, (True, name == "corner", name == "corner")
            fs.clip_mode = int(name == "corner")
        if name == "opaque_override":
            fs.opaque_materials = True
    return fs, settings


def run_stage(output, *, stage=0, size=(3840, 2160), samples=4, frames=12, warmup=4,
              model_path=None, catalog=False, parity=True, performance=True, distance_scale=1.0, cases=None,
              reference=None):
    """GPU work: call only in root's serial GPU slot. Returns metrics, never visual signoff."""
    import numpy as np
    import wgpu
    from app.gpu.device import get_gpu, wait_idle
    from app.gpu.renderer import WgpuRenderer
    from app.viewer.camera import OrbitCamera
    from app.gpu.oit import feature_masks

    selected = select_cases(["normal"] if cases is None and model_path is not None else cases)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    reference_type, reference_hashes = baseline_class(reference)
    start = time.perf_counter()
    if model_path is None:
        model = make_fixture(output, animated=stage == 0)
    else:
        from app.viewer.catalog import FileEntry, load_catalog
        from app.viewer.model_loading import prepare_model
        from app.load_control import LoadToken
        model = prepare_model(load_catalog()[model_path] if catalog else FileEntry(model_path), LoadToken())
    prepare_s = time.perf_counter() - start
    gpu = get_gpu()
    r = WgpuRenderer(gpu, profile=performance)
    r.cull_mode = "plain"  # ordered draw path, no timing-dependent GPU culling decisions
    r.geom_compress = {0: "off", 1: "stage1", 2: "on"}[stage]
    passes, target = {}, None
    result = {"reference_revision": BASE_REV, "reference_sha256": reference_hashes,
              "reference_source": str(reference or os.environ.get("ANATOMY_OIT_REFERENCE") or "git"),
              "source_sha256": {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in REFERENCE_FILES},
              "model": model_path or "synthetic", "prepare_s": prepare_s, "requested_stage": stage,
              "size": list(size), "samples_requested": samples, "gpu": gpu.info,
              "cases": list(selected), "parity_bounce": 0., "validation": [], "direct_validation": [],
              "exercise_checks": [], "transition_timing": [], "timing": [],
              "latency_notes": "Transition timings finish before capture/texture/pick reads with GPU queries disabled. "
                               "completion_ms includes submit and the queue fence. Pipeline counts cover only the "
                               "OIT draw/resolve caches. Creation-inclusive timings are separate from cached timings; "
                               "driver/compiler cache coldness is uncontrolled. Variants share renderer resources; "
                               "baseline initializes the renderer first. Steady GPU query timing is unchanged."}
    def save():
        (output / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    try:
        start = time.perf_counter()
        r.set_model(model)
        wait_idle(gpu)
        result.update(upload_s=time.perf_counter() - start, stage=int(r.geom.stage), parts=len(model.parts),
                      triangles=int(model.triangle_count))
        if int(r.geom.stage) != stage:
            raise AssertionError(f"requested stage {stage}, got {r.geom.stage}; use a static model for stages 1/2")
        passes["features"] = r.oit
        passes["baseline"] = reference_type(gpu.device, flip_y=True, depth_format="depth32float", aniso=8)
        passes["baseline"].set_geometry(r.geom)
        target = gpu.device.create_texture(size=(*size, 1), format="rgba8unorm",
                                          usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC)
        camera = OrbitCamera()
        camera.frame_bounds(model.bounds_min, model.bounds_max, size[0] / size[1], yaw=.2, pitch=.15, duration=0)
        camera.snap()
        distance = camera.distance * distance_scale
        result["distance_scale"] = distance_scale
        counts = np.zeros(len(model.items), np.int64)
        for part in model.parts:
            counts[part.item] += part.count
        focus = 3 if model_path is None else int(counts.argmax())
        centre = (np.asarray(model.bounds_min) + np.asarray(model.bounds_max)) * .5
        planes = ((1., 0., 0., -float(centre[0])), (0., 1., 0., -float(centre[1])), (0., 0., 1., -float(centre[2])))
        animated = callable(getattr(model, "anim_frame", None)) and getattr(model, "animation", None) is not None
        result["procedural_animation"] = animated
        qs = r._qs
        def queries(on):
            r._qs = qs if on else None
            if r.culler is not None:
                r.culler.profile = on and qs is not None
        def state(name, step, bounce=0., count=len(STEPS)):
            fs, settings = case_state(name, item_count=len(model.items), focus=focus,
                                      planes=planes, samples=samples, bounce=bounce)
            if name in {"hidden", "hidden_stripes_off"}:
                fs.visible = np.ones(len(model.items), bool)
                fs.visible[model.parts[0].item] = False
            fraction = motion_fraction(step, count)
            if animated:
                fs.anim_t = fraction
                fs.anim_frame = model.anim_frame(fs.anim_t)
            motion_step = step if count == len(STEPS) else (len(STEPS) - 1) * fraction
            camera.yaw = .2 + .017 * motion_step
            camera.distance = distance * (1. - .025 * motion_step)
            camera.snap()
            return fs, settings
        def render(variant, fs, settings):
            r.oit = passes[variant]
            r.render(target, size, camera, settings, fs)
            if not r.frame_ok:
                raise AssertionError(f"renderer rejected {variant}")
        seen = set()
        def measured_render(name, phase, variant, fs, settings, path="renderer"):
            actual = "baseline" if variant == "baseline_repeat" else variant
            measured = measure_submission(lambda: render(actual, fs, settings), lambda: wait_idle(gpu), passes[actual])
            result["transition_timing"].append({"case": name, "phase": phase, "variant": variant,
                                                 "path": path, "variant_first_render": actual not in seen, **measured})
            seen.add(actual)
        queries(False)
        if parity:
            for name in (name for name in selected if name in STEPS + ORDINARY_STEPS):
                sequence = ORDINARY_STEPS if name in ORDINARY_STEPS else STEPS
                fs, settings = state(name, sequence.index(name), count=len(sequence))
                for phase in ("first", "replay"):
                    baseline = None
                    for variant in ("baseline", "features", "baseline_repeat"):
                        measured_render(name, phase, variant, fs, settings)
                        arrays = capture(r, target, size, None if baseline is None else baseline["pick_pixels"])
                        if model_path is None and name in ORDINARY_STEPS:
                            # The opaque frame must really leave OIT, then return on
                            # the very first opacity-slider frame. Inspect current
                            # last_draws, not stale retained rows from an earlier frame.
                            positive = int(np.count_nonzero(arrays["weight"] > 0))
                            draws = r.oit.last_draws
                            if name == "ordinary_opaque":
                                exercised = draws == 0
                            elif name == "ordinary_opacity_zero":
                                exercised = draws > 0 and positive == 0
                            else:
                                exercised = draws > 0 and positive > 0
                            result["exercise_checks"].append({"case": name, "phase": phase, "variant": variant,
                                                               "oit_draws": draws, "positive_weight_values": positive,
                                                               "passed": bool(exercised)})
                        if baseline is None:
                            baseline = arrays
                        else:
                            row = {"case": name, "phase": phase, "variant": variant,
                                   "metrics": {key: metrics(baseline[key], value) for key, value in arrays.items()}}
                            if variant == "features":
                                kept = r.oit._kept
                                masks = (feature_masks(kept.blocks[kept.slot_of[kept.part]])
                                         if kept is not None and r.oit.last_draws else [])
                                row["masks"] = sorted(set(map(int, masks)))
                                row["pipelines"] = len(r.oit._pipes)
                                row["bundle_builds"] = kept.builds if kept is not None else 0
                            result["validation"].append(row)
                    save()
                print(f"stage {stage}: {name} first/replay captured", flush=True)
            direct_cases = tuple(name for name in selected if name in DIRECT_CASES + ORDINARY_DIRECT_CASES)
            if direct_cases:
                # A fixed seed makes direct-only subsets independent of the final
                # selected renderer case, including a fully opaque one.
                fs, settings = state("restore", len(STEPS) - 1)
                for variant in ("baseline", "features"):
                    measured_render("direct_setup", "setup", variant, fs, settings, path="direct_setup")
                result["direct_validation"] = direct_parity(r, passes, size, direct_cases, lambda: wait_idle(gpu),
                                                            result["transition_timing"], result["exercise_checks"])
        if performance:
            if qs is not None:
                from tools.perf.gpu.visbuf_check import calibrate_period_ns
                r.ts_period_ns = calibrate_period_ns(gpu)[0]
            result["timestamp_period_ns"] = r.ts_period_ns
            for run, variant in enumerate(("baseline", "features", "baseline")):
                queries(False)
                for _ in range(warmup):
                    fs, settings = state("xray", 0, bounce=.6)
                    render(variant, fs, settings)
                wait_idle(gpu)
                walls, submits = [], []
                for frame in range(frames):
                    fs, settings = state("xray", frame, bounce=.6, count=max(len(STEPS), frames))
                    start = time.perf_counter()
                    render(variant, fs, settings)
                    submitted = time.perf_counter()
                    wait_idle(gpu)
                    walls.append((time.perf_counter() - start) * 1000)
                    submits.append((submitted - start) * 1000)
                queries(True)
                timings = []
                for _ in range(6):
                    render(variant, fs, settings)
                    timings.append(dict(r.timings))
                gpu_ms = {key: statistics.median(t[key] for t in timings)
                          for key in timings[-1] if key.endswith("_ms")} if qs is not None else {}
                row = {"run": run, "variant": variant, "wall_ms": statistics.median(walls),
                       "wall_p95_ms": float(np.percentile(walls, 95)), "submit_ms": statistics.median(submits),
                       "gpu_ms": gpu_ms, "oit_draws": r.oit.last_draws, "pipelines": len(r.oit._pipes)}
                result["timing"].append(row)
                print(json.dumps(row), flush=True)
                save()
        validations = result["validation"] + result["direct_validation"]
        result.update(validation_status(validations, result["exercise_checks"]))
        result["counts"] = {"renderer_comparisons": len(result["validation"]),
                            "direct_comparisons": len(result["direct_validation"]),
                            "exercise_checks": len(result["exercise_checks"]),
                            "transition_timing_samples": len(result["transition_timing"])}
        result["actual_samples"] = r.samples
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        result.update(render_ok=False, status="render_failed")
        raise
    finally:
        wait_idle(gpu)
        # Renderer releases only its current OIT geometry binding; release the other too.
        for pas in passes.values():
            if pas is not r.oit:
                pas.set_geometry(None)
        r.release()
        if target is not None:
            target.destroy()
        save()
    return result


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "export-reference":
        exporter = argparse.ArgumentParser(description="CPU-only pinned OIT reference export (no adapter needed)")
        exporter.add_argument("folder", type=Path)
        args = exporter.parse_args(argv[1:])
        print(export_reference(args.folder))
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, help="verified exported reference folder; env ANATOMY_OIT_REFERENCE")
    parser.add_argument("--run-gpu", action="store_true", help="root has acquired its serial GPU slot")
    parser.add_argument("--size", nargs=2, type=int, default=[3840, 2160])
    parser.add_argument("--stages", nargs="+", type=int, choices=[0, 1, 2], default=[0, 1, 2])
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--model", help="omit for the textured/animated synthetic fixture")
    parser.add_argument("--catalog", action="store_true")
    parser.add_argument("--distance-scale", type=float, default=1.0, help="1 fits the model; 0.35 is a close view")
    parser.add_argument("--cases", nargs="+", choices=ALL_CASES + tuple(CASE_GROUPS),
                        help="canonical-order subset; normal retains the old 72 checks/stage, new adds 52/stage; "
                             "ordinary_direct selects all 6 direct controls; required predecessor/control cases are added")
    parser.add_argument("--require-exact", action="store_true",
                        help="CI: fail on any color/OIT bit difference as well as strict semantic/render failures")
    parser.add_argument("--parity-only", action="store_true")
    parser.add_argument("--perf-only", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT / "logs/oit-feature-integration")
    args = parser.parse_args(argv)
    if not args.run_gpu:
        parser.error("GPU execution is opt-in: root must pass --run-gpu in its serial GPU slot")
    if min(*args.size, args.frames, args.warmup) < 1 or args.distance_scale <= 0 or args.catalog and not args.model:
        parser.error("positive dimensions/frame counts and --model with --catalog required")
    if args.parity_only and args.perf_only:
        parser.error("choose either --parity-only or --perf-only")
    if args.perf_only and (args.cases or args.require_exact):
        parser.error("--cases and --require-exact require parity captures")
    os.environ.setdefault("ANATOMY_PREPARED_CACHE", "off")
    results = [run_stage(args.out / f"stage{stage}", stage=stage, size=tuple(args.size), samples=args.samples,
                         frames=args.frames, warmup=args.warmup, model_path=args.model, catalog=args.catalog,
                         parity=not args.perf_only, performance=not args.parity_only,
                         distance_scale=args.distance_scale, cases=args.cases, reference=args.reference) for stage in args.stages]
    for result in results:
        print(json.dumps({"stage": result["stage"], "status": result["status"], "exact": result["exact"],
                          "render_ok": result["render_ok"], "visual_review_needed": result["visual_review_needed"],
                          "counts": result["counts"], "require_exact": args.require_exact}), flush=True)
    return 0 if all(r["render_ok"] and (not args.require_exact or r["exact"]) for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
