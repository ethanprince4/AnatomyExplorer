"""CPU-only immutable-program contracts; never requests an adapter or GPU."""
from __future__ import annotations

import gc
import io
import os
import threading
import time
import weakref
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

from unittest.mock import patch

import wgpu

from app.gpu import post as P
from app.gpu.program_cache import ProgramCache, program_cache
from app.gpu.renderer import WgpuRenderer


class Handle:
    def __init__(self, device, kind, descriptor):
        self.device, self.kind, self.descriptor = device, kind, descriptor

    def destroy(self):
        fail("immutable programs must never be explicitly destroyed")


class Device:
    features = ()

    def __init__(self):
        self.created = []
        self.hook = None

    def __getattr__(self, name):
        if not name.startswith("create_"):
            raise AttributeError(name)

        def create(**descriptor):
            if self.hook is not None:
                self.hook(name, descriptor)
            result = Handle(self, name, descriptor)
            self.created.append(result)
            return result
        return create


def signature(value):
    if isinstance(value, Handle):
        return value.kind, signature(value.descriptor)
    if isinstance(value, dict):
        return tuple(sorted((k, signature(v)) for k, v in value.items()))
    if isinstance(value, (tuple, list)):
        return tuple(map(signature, value))
    return value


def final_renderer(device):
    r = WgpuRenderer.__new__(WgpuRenderer)
    r.device, r._pipes = device, {}
    from app.gpu.renderer import FRAME_BYTES
    r._frame_ub = device.create_buffer(size=FRAME_BYTES, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST, label="frame")
    r._layouts()  # fake device only: no renderer constructor or allocation
    return r


def wait_for(predicate):
    deadline = time.monotonic() + 3
    while not predicate():
        if time.monotonic() > deadline:
            fail("CPU worker did not reach the expected cache state")
        time.sleep(.001)


def fail(message):
    raise AssertionError(message)


class ProgramCacheTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ))
        os.environ.pop("ANATOMY_GPU_PROGRAM_CACHE", None)
        os.environ.pop("ANATOMY_GPU_PROGRAM_CACHE_PROFILE", None)
        for name in ("request_adapter_sync", "request_adapter_async", "enumerate_adapters_sync", "enumerate_adapters_async"):
            self.enterContext(patch.object(wgpu.gpu, name, lambda *a, **kw: fail("CPU test requested GPU")))

    def test_exact_device_ownership_and_private_override(self):
        a, b = Device(), Device()
        assert program_cache(a) is program_cache(a)
        assert program_cache(a) is not program_cache(b)
        one = program_cache(a).create("shader_module", code="source")
        two = program_cache(b).create("shader_module", code="source")
        assert one.value is not two.value
        with self.assertRaisesRegex(ValueError, "different device"):
            program_cache(b).create("pipeline_layout", bind_group_layouts=[one])
        os.environ["ANATOMY_GPU_PROGRAM_CACHE"] = "0"
        assert program_cache(a) is not program_cache(a)
        bypass = program_cache(a)
        assert bypass.create("shader_module", code="source").value is not one.value
        assert bypass.create("shader_module", code="source") is not bypass.create("shader_module", code="source")
        assert bypass.statistics()["entries"] == 0
        os.environ["ANATOMY_GPU_PROGRAM_CACHE"] = "1"
        assert program_cache(a).create("shader_module", code="source") is one


    def test_device_reset_leaves_old_consumers_valid(self):
        from app.gpu import device as D
        old_device, new_device = Device(), Device()
        old = program_cache(old_device)
        held = old.create("shader_module", code="source")
        self.enterContext(patch.object(D, "_gpu", SimpleNamespace(device=old_device)))
        self.enterContext(patch.object(D, "_failure", None))
        self.enterContext(patch.object(D, "_create", lambda wanted: SimpleNamespace(device=new_device)))
        D.reset_gpu()
        fresh = program_cache(D.get_gpu().device)
        assert fresh is not old
        assert fresh.create("shader_module", code="source").value is not held.value
        assert old.create("shader_module", code="source") is held


    def test_no_global_retention_of_device_cycles(self):
        device = Device()
        cache = program_cache(device)
        cache.create("shader_module", code="source")  # fake native handle refers back to device
        refs = weakref.ref(device), weakref.ref(cache)
        del cache, device
        gc.collect()
        assert all(ref() is None for ref in refs)


    def test_descriptor_snapshot_and_typed_keys(self):
        cache = program_cache(Device())
        entries = [{"binding": 0, "visibility": 2, "buffer": {"type": "uniform"}}]
        first = cache.create("bind_group_layout", entries=entries)
        entries[0]["buffer"]["type"] = "storage"
        second = cache.create("bind_group_layout", entries=entries)
        assert first is not second
        assert first.value.descriptor["entries"][0]["buffer"]["type"] == "uniform"
        assert second is cache.create("bind_group_layout", entries=list(reversed(entries)))
        assert cache.create("shader_module", code="a") is not cache.create("shader_module", code="b")
        assert cache.create("shader_module", code="a", label="x") is not cache.create("shader_module", code="a")
        assert cache.create("render_pipeline", constants={"v": -0.0}) is not cache.create("render_pipeline", constants={"v": 0.0})
        with self.assertRaises(TypeError):
            cache.create("render_pipeline", layout=object())
        with self.assertRaises(ValueError):
            cache.create("bind_group", entries=[])


    def test_actual_pipeline_descriptor_fields_invalidate(self):
        for change in [
            {"vertex": {"entry_point": "other"}},
            {"primitive": {"topology": "triangle-strip"}},
            {"multisample": {"count": 4}},
            {"depth_stencil": {"format": "depth32float", "depth_write_enabled": True}},
            {"fragment": {"targets": [{"format": "rgba16float"}]}},
            {"fragment": {"targets": [{"format": "rgba8unorm", "write_mask": 1}]}},
            {"fragment": {"targets": [{"format": "rgba8unorm", "blend": {"color": {"src_factor": "one"}}}]}},
            {"fragment": {"constants": {"MIP_MAX": 5.0}}},
        ]:
            cache = program_cache(Device())
            descriptor = dict(vertex={"entry_point": "vs"}, primitive={"topology": "triangle-list"},
                              fragment={"targets": [{"format": "rgba8unorm"}], "constants": {"MIP_MAX": 0.0}})
            before = cache.create("render_pipeline", **descriptor)
            assert before is not cache.create("render_pipeline", **(descriptor | change))
            assert before is cache.create("render_pipeline", **dict(reversed(list(descriptor.items()))))


    def test_bound_eviction_and_clear_preserve_live_programs(self):
        cache = ProgramCache(Device(), max_entries=2)
        a = cache.create("shader_module", code="a")
        b = cache.create("shader_module", code="b")
        assert cache.create("shader_module", code="a") is a
        cache.create("shader_module", code="c")
        assert cache.statistics()["entries"] == 2
        assert cache.create("shader_module", code="a") is a
        assert cache.create("shader_module", code="b") is not b
        cache.clear()
        assert cache.statistics()["entries"] == 0
        assert a.value.descriptor == {"code": "a"}
        assert cache.create("shader_module", code="a") is not a
        with self.assertRaises(ValueError):
            ProgramCache(Device(), max_entries=0)


    def test_evicted_layout_cannot_alias_pipeline_with_old_layout(self):
        cache = ProgramCache(Device(), max_entries=4)
        first = cache.create("bind_group_layout", entries=[])
        layout = cache.create("pipeline_layout", bind_group_layouts=[first])
        pipe = cache.create("render_pipeline", layout=layout)
        cache.create("shader_module", code="pressure-a")
        cache.create("shader_module", code="pressure-b")  # evicts first BGL root
        replacement = cache.create("bind_group_layout", entries=[])
        assert first.value is not replacement.value
        assert cache.create("render_pipeline", layout=layout) is pipe
        new_layout = cache.create("pipeline_layout", bind_group_layouts=[replacement])
        new_pipe = cache.create("render_pipeline", layout=new_layout)
        assert new_pipe is not pipe
        assert cache.create("render_pipeline", layout=layout) is pipe
        assert pipe.value.descriptor["layout"].descriptor["bind_group_layouts"] == [first.value]


    def test_single_flight_and_exception_retry_without_blocking_unrelated_hits(self):
        for fail in [False, True]:
            device = Device()
            cache = program_cache(device)
            hit = cache.create("shader_module", code="hit")
            entered, release = threading.Event(), threading.Event()
            error = RuntimeError("compile failed")

            def hook(name, descriptor):
                if descriptor.get("code") == "slow":
                    entered.set()
                    assert release.wait(3)
                    if fail:
                        raise error
            device.hook = hook
            with ThreadPoolExecutor(max_workers=3) as pool:
                try:
                    a = pool.submit(cache.create, "shader_module", code="slow")
                    assert entered.wait(3)
                    b = pool.submit(cache.create, "shader_module", code="slow")
                    wait_for(lambda: cache.statistics()["counts"].get("waits", 0) == 1)
                    # A different miss and a hit both finish while the compile is blocked.
                    assert pool.submit(cache.create, "shader_module", code="hit").result(1) is hit
                    assert pool.submit(cache.create, "shader_module", code="other").result(1)
                finally:
                    release.set()
                if fail:
                    for future in (a, b):
                        with self.assertRaises(RuntimeError) as exc:
                            future.result(1)
                        assert exc.exception is error
                    device.hook = None
                    assert cache.create("shader_module", code="slow")
                else:
                    assert a.result(1) is b.result(1)
            assert cache.statistics()["pending"] == 0
            assert sum(h.descriptor.get("code") == "slow" for h in device.created) == 1


    def test_clear_during_compile_does_not_publish_stale_completion(self):
        device = Device()
        cache = program_cache(device)
        entered, release = threading.Event(), threading.Event()
        def hook(name, desc):
            entered.set()
            assert release.wait(3)
        device.hook = hook
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(cache.create, "shader_module", code="a")
            try:
                assert entered.wait(3)
                cache.clear()
            finally:
                release.set()
            held = future.result(1)
        assert cache.statistics()["entries"] == 0
        assert cache.create("shader_module", code="a") is not held


    def test_post_reuse_and_instance_resource_isolation(self):
        device = Device()
        one, two = P.PostPasses(device), P.PostPasses(device)
        kwargs = dict(SAMPLES=16.0, MIP_MAX=0.0, MIP_OFF=3.0)
        a = one._pipeline("ssao", "rgba16float", kwargs)
        before = len(device.created)
        assert two._pipeline("ssao", "rgba16float", kwargs) == a
        assert len(device.created) == before
        assert two._pipeline("ssao", "rgba16float", kwargs | {"MIP_MAX": 5.0})[0] is not a[0]
        assert two._pipeline("ssao", "rgba8unorm", kwargs)[0] is not a[0]
        for name in ("_groups", "_views", "_depth", "_lo", "_hi", "_dmip"):
            assert getattr(one, name) is not getattr(two, name)
        bgl = one._pipeline("backdrop", "rgba16float")[1]
        data = P.pack_backdrop((0, 0, 0), (1, 1, 1))
        bg1, bg2 = one._group("backdrop", bgl, data, []), two._group("backdrop", bgl, data, [])
        assert bg1 is not bg2
        assert bg1.descriptor["entries"][0]["resource"]["buffer"] is not bg2.descriptor["entries"][0]["resource"]["buffer"]
        one.forget()
        assert two._pipeline("ssao", "rgba16float", kwargs) == a
        assert P.PostPasses(device)._pipeline("ssao", "rgba16float", kwargs) == a
        original = P._wgsl
        self.enterContext(patch.object(P, "_wgsl", lambda name: original(name) + "\n// changed generated source"))
        assert P.PostPasses(device)._pipeline("ssao", "rgba16float", kwargs)[0] is not a[0]


    def test_post_layout_and_entry_changes_invalidate_new_instances(self):
        device = Device()
        first = P.PostPasses(device)._pipeline("backdrop", "rgba16float")
        self.enterContext(patch.dict(P._LAYOUTS, {"backdrop": [P._U, P._TU]}))
        second = P.PostPasses(device)._pipeline("backdrop", "rgba16float")
        assert first[0] is not second[0] and first[1] is not second[1]
        self.enterContext(patch.dict(P._ENTRY, {"backdrop": "fs_other"}))
        third = P.PostPasses(device)._pipeline("backdrop", "rgba16float")
        assert third[0] is not second[0] and third[1] is second[1]


    def test_partial_failure_is_retryable_in_post_instance(self):
        device = Device()
        post = P.PostPasses(device)
        def fail(name, desc):
            if name == "create_pipeline_layout":
                raise RuntimeError("layout failed")
        device.hook = fail
        with self.assertRaises(RuntimeError):
            post._pipeline("backdrop", "rgba16float")
        device.hook = None
        assert post._pipeline("backdrop", "rgba16float")


    def test_final_reuses_matching_bgl_but_no_other_renderer_layouts(self):
        device = Device()
        one = final_renderer(device)
        pipe = one._final_pipe()
        two = final_renderer(device)
        before = len(device.created)
        assert two._final_pipe() is pipe
        assert one.bgl_final is two.bgl_final
        assert one.bgl0_vis is not two.bgl0_vis
        assert len(device.created) == before
        one._pipes.clear()  # existing geometry-stage invalidation
        assert one._final_pipe() is pipe
        assert pipe.descriptor["layout"].descriptor["bind_group_layouts"] == [two.bgl_final]
        one.release_model = lambda: None
        one.post, one.t = P.PostPasses(device), {}
        one.release()
        assert two._final_pipe() is pipe
        assert final_renderer(device)._final_pipe() is pipe

    def test_final_generated_source_invalidation(self):
        from app.gpu import renderer as R
        device = Device()
        before = final_renderer(device)._final_pipe()
        original = R._read_text
        with patch.object(R, "_read_text", lambda name: original(name) + "\n// new final source"):
            after = final_renderer(device)._final_pipe()
        assert before is not after


    def test_ab_native_descriptors_unchanged(self):
        def build(enabled):
            os.environ["ANATOMY_GPU_PROGRAM_CACHE"] = str(enabled)
            device = Device()
            post = P.PostPasses(device)
            pipes = [post._pipeline(name, "rgba16float", {"SAMPLES": 16.0} if name == "ssao" else None)[0]
                     for name in P._LAYOUTS]
            r = final_renderer(device)
            pipes.append(r._final_pipe())
            return [signature(pipe) for pipe in pipes]
        assert build(0) == build(1)


    def test_optional_creation_statistics(self):
        os.environ["ANATOMY_GPU_PROGRAM_CACHE_PROFILE"] = "1"
        cache = program_cache(Device())
        cache.create("shader_module", code="a")
        cache.create("shader_module", code="a")
        stats = cache.statistics()
        assert stats["counts"] == {"misses": 1, "create_shader_module": 1, "hits": 1}
        assert stats["create_seconds"]["shader_module"] >= 0

    def test_harness_gate_preserves_strict_semantics_and_visual_review(self):
        import numpy as np
        from tools.perf.gpu.program_cache import compare_arrays, acceptance
        arrays = {"color": np.zeros((2, 3, 4), np.uint8), "ids": np.zeros((2, 3), np.int32),
                  "depth": np.ones((2, 3), np.float32)}
        comparison = compare_arrays(arrays, arrays)
        row = {"checks_passed": True, "comparison": comparison}
        assert acceptance([row], True)["passed"]
        assert not acceptance([row], False)["passed"]
        changed = {key: value.copy() for key, value in arrays.items()}
        changed["color"][0, 0, 0] = 1
        row["comparison"] = compare_arrays(changed, arrays)
        assert acceptance([row], True)["visual_review_needed"]
        assert not acceptance([row], True)["passed"]
        changed["ids"][0, 0] = 1
        row["comparison"] = compare_arrays(changed, arrays)
        assert not acceptance([row], True)["semantic_passed"]
        assert not acceptance([row], True)["passed"]
        changed["depth"][0, 0] = np.nan
        assert not compare_arrays(changed, arrays)["semantic_passed"]

    def test_harness_meter_and_cli_are_opt_in(self):
        from tools.perf.gpu.program_cache import CreationMeter, main
        device = Device()
        with CreationMeter(device, True) as meter:
            device.create_shader_module(code="a")
            assert meter.snapshot()["counts"] == {"create_shader_module": 1}
        device.create_shader_module(code="b")
        assert meter.snapshot()["counts"] == {"create_shader_module": 1}
        with patch("sys.stdout", new=io.StringIO()), self.assertRaises(SystemExit) as result:
            main(["--help"])
        assert result.exception.code == 0
        with patch("sys.stderr", new=io.StringIO()), self.assertRaises(SystemExit) as result:
            main([])
        assert result.exception.code == 2

    def test_harness_static_procedural_method_is_not_animation(self):
        from types import SimpleNamespace
        from tools.perf.gpu.program_cache import animate_frame
        calls = []
        model = SimpleNamespace(anim_vertices=None, anim_frame=lambda t: calls.append(t) or "frame")
        frame = SimpleNamespace(anim_t=0, anim_frame=None)
        animate_frame(model, frame, .2)
        assert not calls and frame.anim_frame is None
        model.anim_vertices = object()
        animate_frame(model, frame, .3)
        assert calls == [.3] and frame.anim_frame == "frame" and frame.anim_t == .3


if __name__ == "__main__":
    unittest.main()
