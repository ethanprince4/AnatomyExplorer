"""CPU-only native OIT routing/resource/harness contracts. Never requests a GPU.

Root runs tools/perf/gpu/oit_native_resolve.py --run-gpu serially for GPU evidence.
Existing feature-only GPU tests need ANATOMY_OIT_NATIVE_RESOLVE=0 on Metal;
their exact assertions are deliberately unchanged.
"""
from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
import wgpu

from app.gpu import oit as O
from app.gpu.shading_uniforms import pack_shading_uniforms
from tools.perf.gpu import oit_native_resolve as diagnostic


class Handle:
    def __init__(self, **desc):
        self.desc, self.size, self.destroyed = desc, desc.get("size", 16), False

    def create_view(self):
        return Handle(texture=self)

    def destroy(self):
        self.destroyed = True


class Recorder:
    def __init__(self, **desc):
        self.desc, self.events, self.passes = desc, [], []
        self.ended = False

    def begin_render_pass(self, **desc):
        rp = Recorder(**desc)
        self.passes.append(rp)
        return rp

    def __getattr__(self, name):
        if name in {"set_pipeline", "set_bind_group", "set_index_buffer", "draw", "draw_indexed", "execute_bundles"}:
            return lambda *args: self.events.append((name, args))
        raise AttributeError(name)

    def end(self):
        self.ended = True

    def finish(self):
        return self


class Device:
    limits = {}

    def __init__(self, backend="Metal"):
        self.adapter = NS(info={"backend_type": backend})
        self.created, self.writes = [], []
        self.queue = NS(write_texture=lambda *args: None,
                        write_buffer=lambda buf, offset, data: self.writes.append((buf, offset, bytes(data))))

    def __getattr__(self, name):
        if not name.startswith("create_"):
            raise AttributeError(name)
        def create(**desc):
            obj = Recorder(**desc) if name == "create_render_bundle_encoder" else Handle(**desc)
            self.created.append((name, obj))
            return obj
        return create


@pytest.fixture(autouse=True)
def no_gpu(monkeypatch):
    monkeypatch.delenv("ANATOMY_OIT_NATIVE_RESOLVE", raising=False)
    for name in ("request_adapter_sync", "request_adapter_async", "enumerate_adapters_sync", "enumerate_adapters_async"):
        monkeypatch.setattr(wgpu.gpu, name, lambda *a, **kw: pytest.fail("CPU test requested a GPU"))


def scene(*, native=None, flip=True, samples=4, stage=0):
    device = Device()
    pas = O.OitPass(device, flip_y=flip, native_resolve=native)
    page = NS(buffer=Handle(size=1024), index=0, index_byte_offset=32, index_bytes=96,
              offsets_words=lambda: np.zeros(16, np.uint32))
    pas.set_geometry(NS(stage=stage, pages=[page], page_of=np.zeros(2, np.int32),
                        const_tail=np.zeros((2, 13), np.float32), vbase=np.zeros(2, np.int64),
                        stream_base=np.full((2, 5), -1, np.int64), anim_base=None))
    return pas, pas.make_targets(128, 96, samples)


def encode(pas, targets, *, parts=False, resolve=True, timestamps=None, count=3, empty=False, samples=None):
    enc, depth = Recorder(), Handle()
    common = dict(size=(128, 96), samples=targets["samples"] if samples is None else samples,
                  targets=targets, depth_view=depth, items=object(), spec=object(), resolve=resolve)
    values = [{**{name: i for _, name in O.FEATURE_FIELDS}, "u_model": np.eye(4), "u_nmat": np.eye(3),
               "u_viewproj": np.eye(4), "u_alpha_mul": 0.} for i in (0, 1)]
    draws = [] if empty else [O.OitDraw(i, i * 3, count, i, u) for i, u in enumerate(values)]
    if parts:
        n = len(draws)
        pas.encode_parts(enc, part=np.arange(n), level=np.zeros(n, np.int64), first=np.arange(n) * 3,
                         count=np.full(n, count), rows=O.pack_draws(draws, pas.geom)[:n],
                         look=np.arange(n), tex=np.full(n, -1), looks=[pack_shading_uniforms(u) for u in values],
                         glob=pack_shading_uniforms({}), glob_runs=[], texture=lambda tx: None,
                         vp_wgpu=np.eye(4), timestamps=timestamps, **common)
    else:
        pas.encode(enc, draws, **common)
    return enc, depth


@pytest.mark.parametrize("backend,expected", [("Metal", True), ("metal", True), ("Vulkan", False),
                                              ("D3D12", False), (None, False), ("", False)])
def test_backend_default_is_only_metal(backend, expected):
    assert O.OitPass(Device(backend), flip_y=True).native_resolve_enabled is expected


@pytest.mark.parametrize("info", [None, {}, {"device": "Apple M5"}, "Metal"])
def test_missing_or_malformed_metadata_falls_back(info):
    device = Device()
    device.adapter = NS(info=info)
    assert not O.OitPass(device, flip_y=True).native_resolve_enabled
    del device.adapter
    assert not O.OitPass(device, flip_y=True).native_resolve_enabled


def test_unavailable_adapter_property_falls_back():
    class Unavailable:
        @property
        def info(self):
            raise RuntimeError("unavailable")
    device = Device()
    device.adapter = Unavailable()
    assert not O.OitPass(device, flip_y=True).native_resolve_enabled


@pytest.mark.parametrize("value,expected", [("0", False), ("1", True), ("auto", True), ("", True), (" AUTO ", True)])
def test_environment_and_constructor_precedence(monkeypatch, value, expected):
    monkeypatch.setenv("ANATOMY_OIT_NATIVE_RESOLVE", value)
    assert O.OitPass(Device(), flip_y=True).native_resolve_enabled is expected
    for override in (False, True):
        assert O.OitPass(Device("Vulkan"), flip_y=True, native_resolve=override).native_resolve_enabled is override
    obj = O.OitPass(Device(), flip_y=True)
    monkeypatch.setenv("ANATOMY_OIT_NATIVE_RESOLVE", "0" if expected else "1")
    assert obj.native_resolve_enabled is expected  # fixed at construction


@pytest.mark.parametrize("value", ["2", "-1", "yes", "false"])
def test_invalid_environment_is_bounded_and_explicit_override_still_works(monkeypatch, value):
    monkeypatch.setenv("ANATOMY_OIT_NATIVE_RESOLVE", value)
    with pytest.raises(ValueError, match="auto, 0 or 1"):
        O.OitPass(Device(), flip_y=True)
    assert not O.OitPass(Device(), flip_y=True, native_resolve=False).native_resolve_enabled


@pytest.mark.parametrize("value", [0, 1, "0", "auto", []])
def test_constructor_requires_bool_or_none(value):
    with pytest.raises(TypeError, match="bool or None"):
        O.OitPass(Device(), flip_y=True, native_resolve=value)


@pytest.mark.parametrize("parts,flip,native,samples,resolve", list(product(
    (False, True), (False, True), (False, True), (1, 4), (False, True))))
def test_both_encoders_route_and_preserve_raw_msaa(parts, flip, native, samples, resolve):
    pas, targets = scene(native=native, flip=flip, samples=samples)
    use_native = native and flip and samples > 1 and resolve
    enc, depth = encode(pas, targets, parts=parts, resolve=resolve)
    assert len(enc.passes) == (2 if resolve and not use_native else 1)
    rp = enc.passes[0]
    for attachment, src, dst in zip(rp.desc["color_attachments"], ("acc_ms_v", "wgt_ms_v"), ("accum_v", "weight_v")):
        assert attachment["view"] is targets[src]
        assert attachment["load_op"] == "clear" and attachment["clear_value"] == (0, 0, 0, 1)
        assert attachment["store_op"] == ("discard" if use_native else "store")
        assert attachment.get("resolve_target") is (targets[dst] if use_native else None)
    actual_depth = rp.desc["depth_stencil_attachment"]
    assert actual_depth["depth_read_only"] is True
    assert (actual_depth["view"] is depth if parts else actual_depth["view"].desc["texture"] is depth)
    assert all(p.ended for p in enc.passes)
    assert pas.native_resolve_passes == int(use_native)
    assert pas.last_resolve_mode == ("native" if use_native else "custom" if resolve else "raw")
    assert pas.last_draws == 2
    if len(enc.passes) == 2:
        final = enc.passes[1]
        assert [a["view"] for a in final.desc["color_attachments"]] == [targets["accum_v"], targets["weight_v"]]
        assert ("set_bind_group", (0, targets["res_bg"])) in final.events
        assert ("draw", (3,)) in final.events
    assert "timestamp_writes" not in rp.desc


@pytest.mark.parametrize("native,resolve,flip", [(True, True, True), (False, True, True),
                                               (True, False, True), (True, True, False)])
def test_timestamp_span_includes_exactly_one_begin_and_end(native, resolve, flip):
    pas, targets = scene(native=native, flip=flip)
    query = object()
    enc, _ = encode(pas, targets, parts=True, resolve=resolve, timestamps=(query, 16, 17))
    stamps = [rp.desc["timestamp_writes"] for rp in enc.passes]
    assert stamps[0]["beginning_of_pass_write_index"] == 16
    assert stamps[-1]["end_of_pass_write_index"] == 17
    assert all(s["query_set"] is query for s in stamps)
    assert sum("beginning_of_pass_write_index" in s for s in stamps) == 1
    assert sum("end_of_pass_write_index" in s for s in stamps) == 1


@pytest.mark.parametrize("parts,stage", list(product((False, True), (0, 1, 2))))
def test_draw_order_specialization_and_pipeline_semantics_survive(parts, stage):
    records = []
    for native in (False, True):
        pas, targets = scene(native=native, stage=stage)
        enc, _ = encode(pas, targets, parts=parts)
        rp = enc.passes[0]
        draws = [event for bundle in (pas._kept.run if parts else [rp]) for event in bundle.events
                 if event[0] in {"draw", "draw_indexed"}]
        assert [args[-1] for _, args in draws] == [0, 1]
        assert all(name == ("draw" if stage else "draw_indexed") for name, _ in draws)
        pipes = [p.desc for key, p in pas._pipes.items()]
        assert [key[-1] for key in pas._pipes] == [0, 15]
        for desc in pipes:
            assert desc["multisample"] == {"count": 4}
            assert desc["depth_stencil"] == {"format": "depth32float", "depth_write_enabled": False, "depth_compare": "less"}
            assert desc["primitive"] == {"topology": "triangle-list", "cull_mode": "none", "front_face": "cw"}
            assert [t["format"] for t in desc["fragment"]["targets"]] == ["rgba16float", "r16float"]
            for target in desc["fragment"]["targets"]:
                assert target["blend"] == {"color": {"src_factor": "one", "dst_factor": "one", "operation": "add"},
                                           "alpha": {"src_factor": "zero", "dst_factor": "one-minus-src-alpha", "operation": "add"}}
        records.append(draws)
    assert records[0] == records[1]


@pytest.mark.parametrize("parts", [False, True])
def test_zero_draws_rejected_and_zero_count_still_clears_and_resolves(parts):
    pas, targets = scene()
    with pytest.raises(ValueError, match="no draws"):
        encode(pas, targets, parts=parts, empty=True)
    assert pas.native_resolve_passes == 0 and pas.last_resolve_mode == "none"
    enc, _ = encode(pas, targets, parts=parts, count=0)
    assert pas.native_resolve_passes == 1 and len(enc.passes) == 1
    assert all(a["load_op"] == "clear" for a in enc.passes[0].desc["color_attachments"])
    with pytest.raises(ValueError, match="another sample count"):
        encode(pas, targets, parts=parts, samples=1)
    assert pas.native_resolve_passes == 1


def test_resources_unchanged_custom_fallback_and_clear_remain_available():
    descriptors = []
    for native in (False, True):
        pas, targets = scene(native=native, samples=8)
        textures = [obj for name, obj in pas.device.created if name == "create_texture" and
                    obj.desc.get("label", "").startswith("oit.")]
        assert len(textures) == 4
        descriptors.append([obj.desc for obj in textures])
        assert [t.desc.get("sample_count", 1) for t in textures] == [8, 8, 1, 1]
        assert targets["res_bg"] is not None  # original custom path remains usable with these resources
        before = len(pas.device.created)
        enc = Recorder()
        pas.clear_resolved(enc, targets)
        pas._resolve(enc, 8, targets)
        assert len(pas.device.created) == before
        assert all("resolve_target" not in a for rp in enc.passes for a in rp.desc["color_attachments"])
        O.OitPass.destroy_targets(targets)
        assert all(t.destroyed for t in textures)
    assert descriptors[0] == descriptors[1]


def test_custom_flip_source_and_msaa_pipeline_are_retained():
    for flip, samples in product((False, True), (1, 4)):
        pas, _ = scene(native=True, flip=flip, samples=samples)
        source = next(obj.desc["code"] for name, obj in pas.device.created if name == "create_shader_module"
                      and obj.desc.get("label") == f"oit resolve x{samples}")
        assert "FLIP_ROWS" not in source and "SAMPLE_COUNT" not in source and "MS_TEX" not in source
        declaration = next(line for line in source.splitlines() if "var r_accum:" in line)
        assert ("texture_multisampled_2d<f32>" in declaration) == (samples > 1)
        assert f"{0 if flip else 1} == 0" in source
        assert pas._res_bgl[samples].desc["entries"][0]["texture"]["multisampled"] == (samples > 1)


def test_diagnostic_forces_both_current_classes_independent_of_environment(monkeypatch):
    monkeypatch.setenv("ANATOMY_OIT_NATIVE_RESOLVE", "invalid")
    for native in (False, True):
        instances = []
        cls = diagnostic.forced_resolve_class(O.OitPass, native, instances)
        pas = cls(Device(), flip_y=True, native_resolve=not native)
        assert instances == [pas] and pas.native_resolve_enabled is native
        assert cls.encode is O.OitPass.encode and cls.encode_parts is O.OitPass.encode_parts
        assert cls._code is O.OitPass._code


def test_source_copy_without_git_is_read_only_and_uses_current_files(tmp_path, monkeypatch):
    import subprocess
    for name in diagnostic.SOURCE_FILES:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((diagnostic.ROOT / name).read_bytes())
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **k: pytest.fail("must not read Git"))
    for name in ("write_bytes", "write_text"):
        monkeypatch.setattr(Path, name, lambda *a, **k: pytest.fail("must not write source"))
    assert diagnostic.source_hashes(tmp_path) == diagnostic.source_hashes()


@pytest.mark.parametrize("rgb_delta,alpha_delta,accepted", [(0, 0, True), (1, 0, True), (2, 0, False), (0, 1, False)])
def test_native_color_tolerance_is_explicit_and_bounded(rgb_delta, alpha_delta, accepted):
    from tools.perf.gpu.oit_features import metrics, validation_status
    a, b = np.zeros((2, 2, 4), np.uint8), np.zeros((2, 2, 4), np.uint8)
    b[0, 0, 0], b[0, 0, 3] = rgb_delta, alpha_delta
    metric = diagnostic.color_metrics(metrics, a, b)
    rows = [{"case": "xray", "variant": "features", "metrics": {"color": metric}}]
    result = dict(validation=rows, direct_validation=[], exercise_checks=[], **validation_status(rows))
    assert diagnostic.acceptance(result)["passed"] is accepted
    if rgb_delta or alpha_delta:
        assert not result["exact"]  # the existing feature harness still reports nonidentity


@pytest.mark.parametrize("name", ["ids", "flags", "depth", "picks", "pick_pixels", "accum", "weight"])
def test_semantics_nonfinite_and_baseline_repeat_remain_strict(name):
    from tools.perf.gpu.oit_features import metrics
    metric = metrics(np.array([0.]), np.array([1.]))
    row = {"case": "xray", "variant": "features", "metrics": {name: metric}}
    result = dict(validation=[row], direct_validation=[], exercise_checks=[], render_ok=True)
    assert diagnostic.acceptance(result)["passed"] is (name in {"accum", "weight"})
    row["variant"] = "baseline_repeat"
    assert not diagnostic.acceptance(result)["passed"]
    row["variant"] = "features"
    metric["nonfinite_values"] = 1
    assert not diagnostic.acceptance(result)["passed"]


@pytest.mark.parametrize("argv", [[], ["--run-gpu", "--samples", "0"],
                                  ["--run-gpu", "--distance-scale", "nan"],
                                  ["--run-gpu", "--perf-only", "--cases", "normal"]])
def test_diagnostic_invalid_cli_never_runs_gpu(monkeypatch, argv):
    monkeypatch.setattr(diagnostic, "run_stage", lambda *a, **kw: pytest.fail("GPU work must not start"))
    with pytest.raises(SystemExit) as exc:
        diagnostic.main(argv)
    assert exc.value.code == 2


@pytest.mark.parametrize("fail", [False, True])
def test_harness_uses_integrated_paths_disables_profiling_and_restores_hooks(tmp_path, monkeypatch, fail):
    from app.gpu import renderer
    from tools.perf.gpu import oit_features as harness
    monkeypatch.setenv("ANATOMY_OIT_NATIVE_RESOLVE", "invalid")
    monkeypatch.setenv("ANATOMY_OIT_REFERENCE", "unavailable-old-reference")
    profiles = []

    class FakeRenderer:
        def __init__(self, gpu, *, profile):
            profiles.append(profile)
            self.oit = renderer.OitPass(Device(), flip_y=True)

        def set_model(self, model):
            pass

    monkeypatch.setattr(renderer, "WgpuRenderer", FakeRenderer)

    def run(output, **kw):
        r = renderer.WgpuRenderer(None, profile=True)
        r.set_model(NS(path=None))
        base, hashes = harness.baseline_class()
        assert hashes == diagnostic.source_hashes()
        baseline = base(Device(), flip_y=True)
        assert not baseline.native_resolve_enabled and r.oit.native_resolve_enabled
        if fail:
            raise RuntimeError("simulated failure after hook installation")
        geom = scene(native=False)[0].geom
        for pas in (baseline, r.oit):
            pas.set_geometry(geom)
        targets = r.oit.make_targets(128, 96, 4)
        transition = []
        for name, pas in (("baseline", baseline), ("features", r.oit), ("baseline_repeat", baseline)):
            measured = harness.measure_submission(lambda: encode(pas, targets, parts=True), lambda: None, pas)
            transition.append(dict(variant=name, **measured))
        color = np.zeros((2, 2, 4), np.uint8)
        metric = harness.metrics(color, color)
        assert metric["rgb_max_abs"] == 0
        row = {"case": "xray", "variant": "features", "metrics": {"color": metric}}
        return dict(stage=0, actual_samples=4, validation=[row], direct_validation=[], exercise_checks=[],
                    render_ok=True, exact=True, transition_timing=transition, timestamp_period_ns=float("nan"),
                    timing=[{"wall_ms": 17., "gpu_ms": {"oit_ms": -1., "final_ms": float("nan")}}])

    monkeypatch.setattr(harness, "run_stage", run)
    originals = {(id(obj), name): getattr(obj, name) for obj, names in (
        (renderer, ("OitPass", "WgpuRenderer")),
        (harness, ("baseline_class", "BASE_REV", "metrics", "measure_submission", "case_state"))) for name in names}
    if fail:
        with pytest.raises(RuntimeError, match="simulated failure"):
            diagnostic.run_stage(tmp_path)
    else:
        result = diagnostic.run_stage(tmp_path)
        assert result["render_ok"] and result["native_resolve"]["passes"] == {"baseline": 0, "features": 1}
        assert result["native_resolve"]["path_checks_passed"] and result["native_resolve"]["source_unchanged"]
        assert result["timing"] == [{"wall_ms": 17.}]
        assert "timestamp_period_ns" not in result
        assert (tmp_path / "results.json").is_file()
    assert profiles == [False]
    for obj, names in ((renderer, ("OitPass", "WgpuRenderer")),
                       (harness, ("baseline_class", "BASE_REV", "metrics", "measure_submission", "case_state"))):
        for name in names:
            assert getattr(obj, name) is originals[id(obj), name]
