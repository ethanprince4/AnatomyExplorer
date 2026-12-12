"""First-use contracts with no Qt, native device, driver or on-disk GPU facts."""
import sys
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from app.gpu import device, gpu_facts, program_cache


@pytest.fixture
def api(monkeypatch):
    for key in ("ANATOMY_WGPU_ADAPTER", "ANATOMY_WGPU_LIMITS", "ANATOMY_WGPU_APPLE7_BUFFER_MB"):
        monkeypatch.delenv(key, raising=False)
    driver = SimpleNamespace(request_adapter_sync=Mock(), enumerate_adapters_sync=Mock())
    monkeypatch.setitem(sys.modules, "wgpu", SimpleNamespace(gpu=driver, __version__="0.32.0"))
    monkeypatch.setattr(device, "_gpu", None)
    monkeypatch.setattr(device, "_failure", None)
    monkeypatch.setattr(gpu_facts, "_current", None)
    monkeypatch.setattr(gpu_facts, "publish", Mock())
    return driver


def adapter(name, backend, kind="DiscreteGPU"):
    return SimpleNamespace(info=dict(device=name, backend_type=backend, adapter_type=kind),
                           features={"timestamp-query-inside-passes", "primitive-index", "other"},
                           limits={"max-buffer-size": 2 << 30, "max-bind-groups": 10},
                           request_device_sync=Mock())


def test_default_requests_one_exact_device_on_the_calling_thread(api):
    selected = adapter("Discrete", "D3D12")
    api.request_adapter_sync.return_value = selected
    owner = threading.get_ident()

    def request(**kwargs):
        assert threading.get_ident() == owner
        return SimpleNamespace(queue=object(), features={"primitive-index"}, limits={"max-bind-groups": 8})

    selected.request_device_sync.side_effect = request
    gpu = device.get_gpu()
    assert device.get_gpu() is gpu and gpu.adapter is selected
    assert gpu.queue is gpu.device.queue and gpu.backend == "D3D12"
    assert gpu.prim_index and gpu.features == {"primitive-index"} and gpu.limits == {"max-bind-groups": 8}
    api.request_adapter_sync.assert_called_once_with(power_preference="high-performance")
    api.enumerate_adapters_sync.assert_not_called()
    selected.request_device_sync.assert_called_once_with(
        required_features=["primitive-index", "timestamp-query-inside-passes"], required_limits=selected.limits)
    gpu_facts.publish.assert_called_once_with(gpu.device)


def test_named_miss_reports_exact_snapshot_once_until_reset(api, monkeypatch):
    a = adapter(" A ", "Vulkan", "IntegratedGPU")
    b = adapter("B", "D3D12")
    api.enumerate_adapters_sync.side_effect = [[a, b], [b]]
    monkeypatch.setenv("ANATOMY_WGPU_ADAPTER", "absent")
    for _ in range(2):
        with pytest.raises(device.GpuUnavailable) as error:
            device.get_gpu()
        assert str(error.value) == ("ANATOMY_WGPU_ADAPTER='absent' matches none of: "
                                    "A | Vulkan | IntegratedGPU; B | D3D12 | DiscreteGPU")
    api.enumerate_adapters_sync.assert_called_once_with()
    api.request_adapter_sync.assert_not_called()
    a.request_device_sync.assert_not_called()
    b.request_device_sync.assert_not_called()
    device.reset_gpu()
    assert device.list_adapters() == ["B | D3D12 | DiscreteGPU"]


def test_named_ranking_and_stable_ties_still_include_all_backends(api):
    ig = adapter("Test 770", "Vulkan", "IntegratedGPU")
    dx = adapter("Test", "D3D12")
    vk = adapter("Test", "Vulkan")
    other = adapter("Test", "Vulkan")
    cpu = adapter("Basic", "D3D12", "CPU")
    api.enumerate_adapters_sync.return_value = [ig, dx, vk, other, cpu]
    for text, expected in (("Test", vk), ("770 vulkan", ig), ("d3D12", dx), ("CPU", cpu)):
        assert device._choose_adapter(text) is expected
    assert api.enumerate_adapters_sync.call_count == 4
    api.request_adapter_sync.assert_not_called()


def test_default_cpu_or_device_failure_does_not_retry_or_redirect(api):
    cpu = adapter("Basic", "D3D12", "CPU")
    gpu = adapter("A", "Metal")
    gpu.request_device_sync.side_effect = RuntimeError("driver failure")
    api.request_adapter_sync.side_effect = [cpu, gpu]
    with pytest.raises(device.GpuUnavailable, match="only a software adapter"):
        device.get_gpu()
    cpu.request_device_sync.assert_not_called()
    device.reset_gpu()
    for _ in range(2):
        with pytest.raises(device.GpuUnavailable, match="could not create a wgpu device on A: driver failure"):
            device.get_gpu()
    assert api.request_adapter_sync.call_count == 2
    api.enumerate_adapters_sync.assert_not_called()
    gpu.request_device_sync.assert_called_once()
    gpu_facts.publish.assert_not_called()


def test_named_apple7_request_still_clamps_limits_and_excludes_inside_passes(api, monkeypatch):
    a = adapter("A", "Metal")
    api.enumerate_adapters_sync.return_value = [a]
    a.request_device_sync.return_value = SimpleNamespace(queue=object(), features=set(), limits={})
    monkeypatch.setenv("ANATOMY_WGPU_LIMITS", "apple7")
    monkeypatch.setenv("ANATOMY_WGPU_ADAPTER", "Metal")
    assert device.get_gpu().emulated == "apple7"
    a.request_device_sync.assert_called_once_with(required_features=["primitive-index"],
        required_limits={"max-buffer-size": 1 << 30, "max-bind-groups": 8})
    assert a.limits["max-bind-groups"] == 10


@pytest.mark.parametrize("native,version,mode", [
    (True, "0.32.0", "READ_NOSYNC"), (True, "0.33.0", "READ"), (False, "0.32.0", "READ"),
])
def test_idle_still_submits_and_blocks_on_each_copy(api, native, version, mode):
    sys.modules["wgpu"].__version__ = version
    events = Mock()
    src = object()
    module = "wgpu.backends.wgpu_native._api" if native else "other"
    dst = type("Buffer", (), {"__module__": module})()
    dst.map_sync, dst.unmap = events.map, events.unmap
    dev = Mock()
    dev.create_buffer.side_effect = [src, dst]
    dev.create_command_encoder.return_value = events.encoder
    gpu = device.Gpu(None, dev, events.queue)
    for _ in range(2):
        device.wait_idle(gpu)
    assert dev.create_buffer.call_count == 2
    expected = [call.encoder.copy_buffer_to_buffer(src, 0, dst, 0, 16), call.encoder.finish(),
                call.queue.submit([events.encoder.finish.return_value]), call.map(mode), call.unmap()]
    assert events.mock_calls == expected * 2
    dst.map_sync.side_effect = RuntimeError("map failed")
    with pytest.raises(RuntimeError, match="map failed"):
        device.wait_idle(gpu)
    assert dst.map_sync.call_count == 3 and dst.unmap.call_count == 2


def test_uncontended_creation_needs_no_future_or_dependency_rehash(monkeypatch):
    class Source(str):
        def __hash__(self):
            hashes.append(self)
            return super().__hash__()

    hashes = []
    future = Mock(wraps=Future)
    monkeypatch.setattr(program_cache, "Future", future)
    dev = Mock()
    cache = program_cache.ProgramCache(dev)
    mod = cache.create("shader_module", code=Source("source"))
    assert hashes
    hashes.clear()
    pipe = cache.create("render_pipeline", vertex={"module": mod})
    assert cache.create("render_pipeline", vertex={"module": mod}) is pipe
    assert not hashes
    dev.create_render_pipeline.assert_called_once_with(vertex={"module": mod.value})
    future.assert_not_called()


def test_two_waiters_share_one_future_even_when_cleared(monkeypatch):
    entered, release = threading.Event(), threading.Event()
    joined = threading.Barrier(3)

    class Waiter(Future):
        def result(self, timeout=None):
            joined.wait(5)
            return super().result(5)

    def compile_module(**kw):
        entered.set()
        assert release.wait(5)
        return object()

    factory = Mock(side_effect=Waiter)
    monkeypatch.setattr(program_cache, "Future", factory)
    cache = program_cache.ProgramCache(SimpleNamespace(create_shader_module=compile_module))
    with ThreadPoolExecutor(max_workers=3) as pool:
        try:
            creator = pool.submit(cache.create, "shader_module", code="code")
            assert entered.wait(5)
            waiters = [pool.submit(cache.create, "shader_module", code="code") for _ in range(2)]
            joined.wait(5)
            cache.clear()
        finally:
            release.set()
        old = creator.result(5)
        assert all(w.result(5) is old for w in waiters)
    factory.assert_called_once_with()
    assert cache.statistics()["pending"] == cache.statistics()["entries"] == 0
    assert cache.create("shader_module", code="code") is not old
