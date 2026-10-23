"""CPU harness contracts plus opt-in exact small-fixture GPU regression.

    ANATOMY_RUN_OIT_FEATURE_GPU=1 python -B -m pytest tests/gpu/test_oit_features.py -q

Root runs GPU checks serially; default collection never requests a GPU. The 4K
CLI keeps exact diagnostics, but color nonidentity needs review, not a failure.
"""
import os
from types import SimpleNamespace as NS

import numpy as np
import pytest

from tools.perf.gpu import oit_features as harness


def test_case_selection_preserves_normal_counts_and_adds_only_new_cases():
    normal = harness.select_cases(["normal"])
    new = harness.select_cases(["new"])
    assert normal == harness.STEPS + harness.DIRECT_CASES
    assert len(harness.STEPS) * 4 + len(harness.DIRECT_CASES) * 2 == 72
    assert new == harness.ORDINARY_STEPS + harness.ORDINARY_DIRECT_CASES
    assert len(new) * 4 == 52
    assert not set(normal).intersection(new)
    assert set(normal + new) == set(harness.select_cases())
    assert harness.select_cases(["direct_alpha_cut"]) == ("direct_ordinary", "direct_alpha_cut")
    assert harness.select_cases(["ordinary_opaque_to_translucent"]) == (
        "ordinary_opaque", "ordinary_opaque_to_translucent")
    assert harness.select_cases(["restore", "authored", "authored"]) == ("authored", "restore")
    with pytest.raises(ValueError, match="unknown case"):
        harness.select_cases(["typo"])
    with pytest.raises(ValueError, match="at least one"):
        harness.select_cases([])


@pytest.mark.parametrize("count", [1, 7, 12, 16, 64])
def test_animation_denominator_and_camera_motion_stay_in_range(count):
    values = [harness.motion_fraction(step, count) for step in range(count)]
    assert values[0] == 0.
    assert values[-1] == (0. if count == 1 else 1.)
    assert all(0. <= value <= 1. for value in values)
    assert min(1. - .025 * (len(harness.STEPS) - 1) * value for value in values) > 0


def test_ordinary_states_really_change_opaque_translucent_partition_without_ghosting():
    from app.gpu.drawtable import split_parts
    ps = NS(item=np.arange(4), see_through=np.array([True, True, True, False]))
    for name in harness.ORDINARY_STEPS:
        fs, settings = harness.case_state(name, item_count=4, focus=3, planes=())
        assert not fs.ghost.any() and settings.ghost_alpha > 0
        alpha = np.ones(4) if fs.alpha is None else fs.alpha
        opaque, through = split_parts(ps, np.ones(4, bool), fs.ghost, alpha, fs.opaque_materials, np.ones(4, bool))
        if name == "ordinary_opaque":
            assert opaque.tolist() == [0, 1, 2, 3] and not len(through)
        elif name in {"ordinary_opacity_low", "ordinary_opacity_zero", "ordinary_opaque_to_translucent"}:
            assert not len(opaque) and through.tolist() == [0, 1, 2, 3]
        else:
            assert opaque.tolist() == [3] and through.tolist() == [0, 1, 2]
    ghost, _ = harness.case_state("authored", item_count=4, focus=3, planes=())
    assert ghost.ghost.tolist() == [True, True, True, False]
    zero, _ = harness.case_state("ordinary_opacity_zero", item_count=4, focus=3, planes=())
    assert not zero.alpha.any()


def test_direct_source_alpha_and_cut_disable_every_alpha_override_and_keep_texture():
    from app.gpu.oit import OitDraw
    original = {"u_has_tex": 1, "u_ghost": 1, "u_batched": 1, "u_facing_on": 1, "u_detail_on": 1,
                "u_alpha": 1., "u_alpha_mul": 0., "u_alpha_cut": .9}
    texture = object()
    draw = OitDraw(0, 0, 3, 0, original, texture)
    for name in harness.ORDINARY_DIRECT_CASES:
        changed, = harness.direct_draws([draw], name)
        u = changed.uniforms
        assert changed.texture is texture
        assert u["u_has_tex"] == 1
        assert u["u_ghost"] == u["u_batched"] == u["u_facing_on"] == 0
        assert u["u_alpha"] == {"direct_source_alpha_low": .2, "direct_source_alpha_zero": 0.}.get(name, .55)
        assert u["u_alpha_mul"] == (.25 if name == "direct_opacity_low" else 1.)
        assert u["u_alpha_cut"] == (.6 if name == "direct_alpha_cut" else 0.)
    assert original["u_ghost"] == 1 and original["u_alpha"] == 1.
    detail, = harness.direct_draws([draw], "direct_alpha_test_detail_nonzero")
    assert detail.uniforms["u_detail_on"] == -2 and detail.uniforms["u_alpha_cut"] == .5
    with pytest.raises(AssertionError, match="visible textured"):
        harness.direct_draws([OitDraw(0, 0, 3, 0, {"u_has_tex": 0})], "direct_alpha_cut")


@pytest.mark.parametrize("name", ["direct_source_alpha_low", "direct_source_alpha_zero", "direct_opacity_low", "direct_alpha_cut"])
def test_direct_exercise_rejects_no_effect_even_when_both_variants_match(name):
    reference = np.array([0., 50., 100.], np.float16)
    assert not harness.direct_exercise(name, reference, reference)["passed"]
    changed = np.zeros_like(reference) if name in {"direct_source_alpha_zero", "direct_alpha_cut"} else reference * .5
    assert harness.direct_exercise(name, reference, changed)["passed"]


def test_transition_timing_stops_before_reads_and_separates_new_from_cached_pipelines(monkeypatch):
    times = iter([1., 1.01, 1.04, 2., 2.002, 2.005])
    monkeypatch.setattr(harness.time, "perf_counter", lambda: next(times))
    events, pas = [], NS(_pipes={}, _res_pipes={})
    def submit():
        events.append("submit")
        pas._pipes[4] = object()
        pas._res_pipes[4] = object()
    def wait():
        events.append("wait")
    first = harness.measure_submission(submit, wait, pas)
    events.append("capture")
    replay = harness.measure_submission(submit, wait, pas)
    assert events == ["submit", "wait", "capture", "submit", "wait"]
    assert first["submit_ms"] == pytest.approx(10.) and first["completion_ms"] == pytest.approx(40.)
    assert first["post_submit_wait_ms"] == pytest.approx(30.)
    assert first["new_pipelines"] == first["new_resolve_pipelines"] == 1
    assert first["latency_kind"] == "pipeline_creation_inclusive"
    assert replay["new_pipelines"] == replay["new_resolve_pipelines"] == 0
    assert replay["latency_kind"] == "cached_pipelines"


def test_direct_first_replay_counts_and_real_read_order_without_gpu():
    from app.gpu.shading_uniforms import SIZE, pack_shading_uniforms
    block = np.frombuffer(pack_shading_uniforms({"u_has_tex": 1, "u_detail_on": 1}), np.uint8).reshape(1, SIZE)
    rows = np.zeros((1, 64), np.float32)
    rows[0, :16] = np.eye(4).ravel()
    rows[0, 16:28] = np.eye(4, dtype=np.float32)[:3].ravel()
    rows[0, 53:56] = (1., .1, 1.)
    kept = NS(part=np.array([0]), slot_of=np.array([0]), rows=rows, blocks=block)
    events, current = [], {}
    class Pass:
        def __init__(self):
            self._kept, self._pipes, self._res_pipes = kept, {}, {}
        def encode(self, enc, draws, **kwargs):
            events.append("encode")
            current.update(draws[0].uniforms)
            self._pipes[4] = True
    def read(texture, *args):
        events.append("read")
        alpha = current["u_alpha"]
        weight = 0. if alpha < current["u_alpha_cut"] else alpha * current["u_alpha_mul"]
        return np.full((2, 2, 1 if texture == "weight" else 4), weight, np.float16)
    passes = {variant: Pass() for variant in ("baseline", "features")}
    r = NS(device=NS(create_command_encoder=lambda: NS(finish=lambda: object()),
                     queue=NS(submit=lambda commands: events.append("submit"))),
           model=NS(parts=[NS(look=NS(texture=0), item=0)]), _texture_view=lambda tx: object(),
           geom=NS(ranges=[[(0, 3)]]), _level_arr=np.array([0]), last_vp=np.eye(4), samples=4,
           v={"vis_depth": object()}, oit_t={"accum": "accum", "weight": "weight"},
           _items_v=object(), _spec_v=object(), anim_section=lambda: None, _read_texture=read)
    latency, exercises = [], []
    result = harness.direct_parity(r, passes, (2, 2), harness.ORDINARY_DIRECT_CASES,
                                   lambda: events.append("wait"), latency, exercises)
    assert len(result) == 24 and len(latency) == len(exercises) == 36
    assert {row["phase"] for row in result} == {"first", "replay"}
    assert events == ["encode", "submit", "wait", "read", "read"] * 36
    assert all(row["passed"] for row in exercises)
    assert harness.validation_status(result, exercises)["status"] == "exact"


@pytest.mark.parametrize("key", ["color", "accum", "weight"])
def test_color_nonidentity_is_diagnostic_with_exact_metrics_retained(key):
    a = np.zeros((2, 2, 4), np.uint8)
    b = a.copy()
    b[0, 0, 0] = 1
    metric = harness.metrics(a, b)
    assert metric["different_values"] == metric["changed_pixels"] == 1
    assert metric["pixels_over_1"] == metric["pixels_over_2"] == 0
    assert harness.validation_status([{"metrics": {key: metric}}]) == {
        "exact": False, "render_ok": True, "visual_review_needed": True, "status": "visual_review_needed"}


@pytest.mark.parametrize("key", ["ids", "flags", "depth", "picks", "pick_pixels"])
def test_ids_depth_and_pick_semantics_remain_strict(key):
    result = harness.validation_status([{"metrics": {key: harness.metrics(np.array([0]), np.array([1]))}}])
    assert not result["render_ok"] and result["status"] == "render_failed"


def test_nonfinite_shape_and_unexercised_inputs_are_actual_failures():
    for metric in (harness.metrics(np.array([0.]), np.array([np.nan])),
                   harness.metrics(np.zeros(1), np.zeros(2))):
        result = harness.validation_status([{"metrics": {"color": metric}}])
        assert not result["render_ok"] and result["status"] == "render_failed"
    result = harness.validation_status([{"metrics": {"weight": {"equal": True}}}], [{"passed": False}])
    assert not result["render_ok"]
    check = harness.direct_exercise("direct_ordinary_restore", np.array([1.]), np.array([1.00001]))
    assert check["passed"] and check["visual_review_needed"]
    assert harness.validation_status([{"metrics": {"weight": {"equal": True}}}], [check])["status"] == "visual_review_needed"


@pytest.mark.parametrize("require_exact,render_ok,expected", [(False, True, 0), (True, True, 1), (False, False, 1)])
def test_cli_diagnostic_gate_and_serial_subset_forwarding(monkeypatch, tmp_path, require_exact, render_ok, expected):
    calls = []
    def run(output, **kwargs):
        calls.append((output, kwargs))
        return {"stage": kwargs["stage"], "status": "visual_review_needed" if render_ok else "render_failed",
                "exact": False, "render_ok": render_ok, "visual_review_needed": True, "counts": {}}
    monkeypatch.setattr(harness, "run_stage", run)
    monkeypatch.setenv("ANATOMY_PREPARED_CACHE", "off")
    args = ["--run-gpu", "--parity-only", "--cases", "new", "--stages", "0", "1", "2",
            "--distance-scale", "0.35", "--out", str(tmp_path)]
    assert harness.main(args + (["--require-exact"] if require_exact else [])) == expected
    assert [kw["stage"] for _, kw in calls] == [0, 1, 2]
    assert all(kw["cases"] == ["new"] and kw["distance_scale"] == .35 and not kw["performance"] for _, kw in calls)
    assert all(kw["size"] == (3840, 2160) for _, kw in calls)


@pytest.mark.parametrize("args", [[], ["--run-gpu", "--cases", "typo"],
                                  ["--run-gpu", "--perf-only", "--cases", "new"],
                                  ["--run-gpu", "--perf-only", "--require-exact"]])
def test_invalid_cli_never_starts_gpu_work(monkeypatch, args):
    monkeypatch.setattr(harness, "run_stage", lambda *a, **kw: pytest.fail("must not start GPU work"))
    with pytest.raises(SystemExit) as exc:
        harness.main(args)
    assert exc.value.code == 2


@pytest.mark.skipif(os.environ.get("ANATOMY_RUN_OIT_FEATURE_GPU") != "1", reason="root-only serial GPU opt-in")
@pytest.mark.parametrize("stage", [0, 1, 2])
def test_feature_transition_first_frame_replay_and_direct_encode(tmp_path, stage):
    from tools.perf.gpu.oit_features import run_stage
    result = run_stage(tmp_path, stage=stage, size=(192, 144), samples=4, performance=False)
    failures = [{"case": row["case"], "phase": row.get("phase"), "variant": row["variant"], "metrics": row["metrics"]}
                for row in result["validation"] + result["direct_validation"]
                if any(not m["equal"] or m.get("nonfinite_values", 0) for m in row["metrics"].values())]
    assert result["stage"] == stage and result["procedural_animation"] == (stage == 0)
    assert result["render_ok"], result["exercise_checks"]
    assert result["exact"], failures
    assert result["counts"] == {"renderer_comparisons": 92, "direct_comparisons": 32,
                                "exercise_checks": 78, "transition_timing_samples": 188}
    masks = {mask for row in result["validation"] for mask in row.get("masks", [])}
    assert {0, 1, 6, 12} <= masks, masks
