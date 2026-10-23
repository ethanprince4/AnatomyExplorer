"""Serial, explicitly opted-in GPU A/B of CURRENT OIT shaders with native resolve 0/1.

No Git reference or ignored research-script dependency. Copies without .git work.
Both constructors override ANATOMY_OIT_NATIVE_RESOLVE, independently of its value.
The existing feature-only harness/tests stay strict: run those with
ANATOMY_OIT_NATIVE_RESOLVE=0 on Metal to isolate feature math against 594d097.

Root, after other GPU work finishes (do not run concurrently):
    python -B tools/perf/gpu/oit_native_resolve.py --run-gpu --stages 0 --out logs/native-integrated
    python -B tools/perf/gpu/oit_native_resolve.py --run-gpu --stages 0 --model /path/model.npz --out logs/native-model

Reuses the current feature harness's first/replay, baseline-repeat, direct encode,
semantic and exercise checks. Final RGB must differ by at most 1/255, final alpha
and IDs/flags/depth/picks must be exact. Intermediate float16 accum/weight retain
full difference metrics, without an invented exactness requirement. GPU timestamp
queries are disabled, including calibration; report only queue-completed wall time.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SOURCE_FILES = (
    "app/gpu/oit.py", "app/gpu/renderer.py", "app/gpu/post.py",
    *(f"app/gpu/wgsl/{name}.wgsl" for name in
      ("oit", "shading", "vertex", "geom", "post_composite", "post_common", "final")),
    "tools/perf/gpu/oit_features.py", "tools/perf/gpu/oit_native_resolve.py",
)


def source_hashes(root=ROOT):
    """Read the actual source files; no repository metadata, exports or writes."""
    return {name: hashlib.sha256((Path(root) / name).read_bytes()).hexdigest() for name in SOURCE_FILES}


def forced_resolve_class(base, enabled, instances):
    class ForcedResolve(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **dict(kwargs, native_resolve=enabled))
            instances.append(self)
    return ForcedResolve


def color_metrics(base_metrics, a, b):
    """Keep all existing metrics and separate RGB from final attachment alpha."""
    import numpy as np
    result = base_metrics(a, b)
    if a.shape == b.shape and a.dtype == b.dtype == np.uint8 and a.ndim == 3 and a.shape[-1] >= 3:
        diff = np.abs(a.astype(np.int16) - b.astype(np.int16))
        result["rgb_max_abs"] = int(diff[..., :3].max())
        result["rgb_mean_abs"] = float(diff[..., :3].mean())
        result["alpha_equal"] = bool(np.all(diff[..., 3:] == 0))
    return result


def acceptance(result):
    """Explicit native tolerance; does not modify feature-only harness assertions."""
    failures, rgb_max = [], 0
    rows = result["validation"] + result["direct_validation"]
    for row in rows:
        for name, metric in row["metrics"].items():
            valid = not metric.get("shape_mismatch") and not metric.get("nonfinite_values", 0)
            if row["variant"] == "baseline_repeat":
                valid &= metric["equal"]  # same path must be stable, including color
            elif name == "color":
                maximum = metric.get("rgb_max_abs")
                valid &= maximum is not None and maximum <= 1 and metric.get("alpha_equal", False)
                if maximum is not None:
                    rgb_max = max(rgb_max, maximum)
            elif name not in {"accum", "weight"}:
                valid &= metric["equal"]
            if not valid:
                failures.append({"case": row["case"], "phase": row.get("phase"),
                                 "variant": row["variant"], "metric": name})
    exercised = all(check["passed"] for check in result["exercise_checks"])
    return {"passed": bool(result["render_ok"] and exercised and not failures),
            "parity_run": bool(rows), "max_final_rgb_lsb": rgb_max if rows else None,
            "final_rgb_limit_lsb": 1, "failures": failures}


def run_stage(output, *, timing_case="xray", **kwargs):
    """GPU execution entry point; caller owns the serial GPU slot."""
    from app.gpu import oit, renderer
    from tools.perf.gpu import oit_features as harness

    if kwargs.get("reference") is not None:
        raise ValueError("native A/B requires the same current source, not an old reference")
    hashes = source_hashes()
    instances = {"baseline": [], "features": []}
    baseline = forced_resolve_class(oit.OitPass, False, instances["baseline"])
    candidate = forced_resolve_class(oit.OitPass, True, instances["features"])
    original_metrics, original_measure, original_state = harness.metrics, harness.measure_submission, harness.case_state
    model_identity = {}

    class WallRenderer(renderer.WgpuRenderer):
        def __init__(self, *args, **kw):
            super().__init__(*args, **dict(kw, profile=False))

        def set_model(self, model):
            source = getattr(model, "path", None) or kwargs.get("model_path")
            model_identity.update(requested=kwargs.get("model_path") or "synthetic",
                                  source=str(source) if source is not None else None)
            if source is not None and Path(source).is_file():
                with Path(source).open("rb") as stream:
                    model_identity["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
            return super().set_model(model)

    def measured(submit, wait, pas):
        before = pas.native_resolve_passes
        result = original_measure(submit, wait, pas)
        return dict(result, native_resolve_passes=pas.native_resolve_passes - before,
                    native_resolve_enabled=pas.native_resolve_enabled,
                    last_resolve_mode=pas.last_resolve_mode, oit_draws=pas.last_draws)

    def state(name, **kw):
        if name == "xray" and kw.get("bounce", 0) > 0:
            name = timing_case
        return original_state(name, **kw)

    # Patch only inside this serial diagnostic, and restore even on an exception.
    # No wrapper edits attachments: both paths exercise the integrated production pass.
    with ExitStack() as stack:
        for obj, name, value in (
            (renderer, "OitPass", candidate), (renderer, "WgpuRenderer", WallRenderer),
            (harness, "baseline_class", lambda snapshot=None: (baseline, hashes)),
            (harness, "BASE_REV", "current-working-tree-forced-native-0"),
            (harness, "metrics", lambda a, b: color_metrics(original_metrics, a, b)),
            (harness, "measure_submission", measured), (harness, "case_state", state),
        ):
            stack.enter_context(patch.object(obj, name, value))
        result = harness.run_stage(output, **kwargs)

    gate = acceptance(result)
    counts = {name: sum(p.native_resolve_passes for p in values) for name, values in instances.items()}
    # Verify the actual recorded path on every OIT submission, including direct encode.
    path_checks = [row["native_resolve_passes"] == int(row["variant"] == "features" and
                    result["actual_samples"] > 1 and row["oit_draws"] > 0)
                   for row in result["transition_timing"]]
    path_ok = counts["baseline"] == 0 and all(path_checks)
    if kwargs.get("performance", True) and timing_case != "ordinary_opaque" and result["actual_samples"] > 1:
        path_ok &= counts["features"] > 0
    unchanged = source_hashes() == hashes
    gate["passed"] &= path_ok and unchanged
    result.update(reference_source="current source files; constructor native_resolve=False; no Git reference",
                  source_sha256=hashes, reference_sha256=hashes, model_identity=model_identity,
                  native_acceptance=gate, render_ok=gate["passed"],
                  status=("native_parity_failed" if not gate["passed"] else
                          "not_run" if not gate["parity_run"] else
                          "exact" if result["exact"] else "accepted_1lsb"),
                  native_resolve={"variants": {"baseline": 0, "features": 1}, "passes": counts,
                                  "path_checks_passed": bool(path_ok), "source_unchanged": unchanged,
                                  "timing_case": timing_case},
                  latency_notes="Queue-completed wall time only, before readbacks. GPU timestamp queries and "
                                "calibration disabled; Metal pass timestamps are not acceptance evidence.")
    result.pop("timestamp_period_ns", None)
    for row in result["timing"]:
        row.pop("gpu_ms", None)
    (Path(output) / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


def main(argv=None):
    from tools.perf.gpu import oit_features as harness
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-gpu", action="store_true", help="root owns the serial GPU slot")
    parser.add_argument("--size", nargs=2, type=int, default=[3840, 2160])
    parser.add_argument("--stages", nargs="+", type=int, choices=[0, 1, 2], default=[0])
    parser.add_argument("--samples", type=int, choices=[1, 4], default=4)
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--model")
    parser.add_argument("--catalog", action="store_true")
    parser.add_argument("--distance-scale", type=float, default=1.)
    parser.add_argument("--cases", nargs="+", choices=harness.ALL_CASES + tuple(harness.CASE_GROUPS))
    parser.add_argument("--timing-case", choices=("xray", "ordinary_authored", "ordinary_opaque"), default="xray")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--parity-only", action="store_true")
    group.add_argument("--perf-only", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT / "logs/oit-native-resolve")
    args = parser.parse_args(argv)
    if not args.run_gpu:
        parser.error("GPU execution requires --run-gpu and root's serial GPU slot")
    if min(*args.size, args.frames, args.warmup) < 1 or not 0 < args.distance_scale < float("inf"):
        parser.error("positive finite dimensions, frame counts and distance scale required")
    if args.catalog and not args.model or args.perf_only and args.cases:
        parser.error("--catalog requires --model; --cases requires parity captures")
    if os.environ.get("ANATOMY_WGPU_LIMITS"):
        parser.error("use the actual device, without emulated limits")
    os.environ.setdefault("ANATOMY_PREPARED_CACHE", "off")
    results = [run_stage(args.out / f"stage{stage}", stage=stage, size=tuple(args.size), samples=args.samples,
                         frames=args.frames, warmup=args.warmup, model_path=args.model, catalog=args.catalog,
                         parity=not args.perf_only, performance=not args.parity_only, distance_scale=args.distance_scale,
                         cases=args.cases, timing_case=args.timing_case) for stage in args.stages]
    for result in results:
        print(json.dumps({key: result[key] for key in ("stage", "status", "native_acceptance", "native_resolve")}), flush=True)
    return 0 if all(result["render_ok"] for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
