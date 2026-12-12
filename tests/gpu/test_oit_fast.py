"""Regression tests for fast OIT rendering (1x/half-res depth-guided bilateral OIT,
specialized ghost shaders, cut-plane OBB classification, prebuilt LOD shift, and lazy GPU Ghost LOD).

CPU tests never enumerate or request a GPU:
    python -B -m pytest tests/gpu/test_oit_fast.py -q -p no:cacheprovider

Opt-in real Vulkan GPU verification (run serially via gpu_run.py):
    ANATOMY_RUN_OIT_FAST_GPU=1 WGPU_BACKEND_TYPE=Vulkan python -B -m pytest tests/gpu/test_oit_fast.py -q -p no:cacheprovider
"""
from __future__ import annotations

import os
from types import SimpleNamespace as NS

import numpy as np
import pytest
import wgpu

from app.gpu import oit as O
from app.gpu.drawtable import byte_runs
from app.gpu.shading_uniforms import FIELD_BY_NAME, pack_shading_uniforms


class Handle:
    def __init__(self, **desc):
        self.desc = desc
        self.size = desc.get("size", 16)
        self.destroyed = False

    def create_view(self):
        return Handle(texture=self)

    def destroy(self):
        self.destroyed = True


class Recorder:
    def __init__(self, **desc):
        self.desc = desc
        self.events = []
        self.passes = []
        self.pipeline = None
        self.draws = []
        self.bundles = []
        self.ended = False

    def begin_render_pass(self, **desc):
        rp = Recorder(**desc)
        self.passes.append(rp)
        return rp

    def set_pipeline(self, pipe):
        self.pipeline = pipe
        self.events.append(("set_pipeline", (pipe,)))

    def set_bind_group(self, *args):
        self.events.append(("set_bind_group", args))

    def set_index_buffer(self, *args):
        self.events.append(("set_index_buffer", args))

    def draw(self, *args):
        self.draws.append((self.pipeline, "draw", args))
        self.events.append(("draw", args))

    def draw_indexed(self, *args):
        self.draws.append((self.pipeline, "indexed", args))
        self.events.append(("draw_indexed", args))

    def execute_bundles(self, bundles):
        self.bundles = list(bundles)
        self.events.append(("execute_bundles", (list(bundles),)))

    def end(self):
        self.ended = True

    def finish(self):
        return self


class MockDevice:
    limits = {}

    def __init__(self, backend="Vulkan"):
        self.adapter = NS(info={"backend_type": backend})
        self.created = []
        self.writes = []
        self.queue = NS(
            write_texture=lambda *args: None,
            write_buffer=lambda buf, offset, data: self.writes.append((buf, offset, bytes(data))),
        )

    def __getattr__(self, name):
        if not name.startswith("create_"):
            raise AttributeError(name)

        def create(**desc):
            obj = Recorder(**desc) if name == "create_render_bundle_encoder" else Handle(**desc)
            self.created.append((name, obj))
            return obj

        return create


def _no_gpu_guard(monkeypatch):
    for name in ("request_adapter_sync", "request_adapter_async", "enumerate_adapters_sync", "enumerate_adapters_async"):
        monkeypatch.setattr(wgpu.gpu, name, lambda *a, **kw: pytest.fail("CPU test must not request a GPU"))


def _clear_oit_env(monkeypatch):
    for key in list(os.environ):
        if key.startswith("ANATOMY_OIT_"):
            monkeypatch.delenv(key, raising=False)


def _mock_geom(n=4, *, stage=0, ranges=None, clusters=None, anim_base=None):
    page = NS(
        buffer=Handle(size=4096),
        index=0,
        index_byte_offset=0,
        index_bytes=1024,
        offsets_words=lambda: np.zeros(16, np.uint32),
    )
    return NS(
        stage=stage,
        pages=[page],
        page_of=np.zeros(n, np.int32),
        const_tail=np.zeros((n, 13), np.float32),
        vbase=np.zeros(n, np.int64),
        vcount=np.full(n, 100, np.int64),
        stream_base=np.full((n, 5), -1, np.int64),
        anim_base=np.full(n, -1, np.int64) if anim_base is None else np.asarray(anim_base, np.int64),
        ranges=ranges,
        clusters=clusters,
    )


def _make_rows(n, *, ghost=True, weight=0.0, anim=-1, translates=None):
    rows = np.zeros((n, O.DRAW_FLOATS), np.float32)
    eye = np.eye(4, dtype=np.float32)
    nmat = np.eye(3, dtype=np.float32)
    iv = rows.view(np.int32)
    for i in range(n):
        m = eye.copy()
        if translates is not None:
            m[:3, 3] = translates[i]
        rows[i, 0:16] = m.T.reshape(-1)
        for j in range(3):
            rows[i, 16 + 4 * j:19 + 4 * j] = nmat[:, j]
        iv[i, 44:49] = -1
        iv[i, 50] = i
        iv[i, 51] = anim if isinstance(anim, int) else anim[i]
        rows[i, 52] = weight if isinstance(weight, float) else weight[i]
        rows[i, 53] = 1.0 if (ghost if isinstance(ghost, bool) else ghost[i]) else 0.0
        rows[i, 54] = 0.1
        rows[i, 55] = 1.0
    return rows


def _encode_scene(pas, targets, *, parts=(0, 1), count=6000, looks_spec=None, rows=None,
                  glob_dict=None, samples=4, resolve=True, timestamps=None, level=None):
    n = len(parts)
    if looks_spec is None:
        looks = [pack_shading_uniforms({"u_detail_on": 1})]
        look_idx = np.zeros(n, np.int64)
    else:
        looks = [pack_shading_uniforms(d) for d in looks_spec]
        look_idx = np.arange(n, dtype=np.int64)
    if rows is None:
        rows = _make_rows(n, ghost=True)
    counts = np.full(n, count, np.int64) if isinstance(count, int) else np.asarray(count, np.int64)
    levels = np.zeros(n, np.int64) if level is None else np.asarray(level, np.int64)
    glob_dict = glob_dict or {}
    enc = Recorder()
    depth = Handle()
    pas.encode_parts(
        enc,
        part=np.asarray(parts, np.int64),
        level=levels,
        first=np.arange(n, dtype=np.int64) * 3,
        count=counts,
        rows=rows,
        look=look_idx,
        tex=np.full(n, -1, np.int64),
        looks=looks,
        glob=pack_shading_uniforms(glob_dict),
        glob_runs=byte_runs([FIELD_BY_NAME[k] for k in glob_dict]),
        texture=lambda tx: Handle(),
        size=(256, 192),
        samples=samples,
        depth_view=depth,
        targets=targets,
        items=object(),
        spec=object(),
        vp_wgpu=np.eye(4, dtype=np.float32),
        resolve=resolve,
        timestamps=timestamps,
    )
    return enc


def test_wgsl_sections_and_code_contract():
    for stage in (0, 1, 2):
        head, tail = O.OitPass._code(stage)
        assert "fn vs_oit_ghost(" in head
        assert "fn fs_oit_ghost(" in head
        assert "override OIT_INDEXED: bool = false;" in head
        assert "override OIT_BACKFACE_COMP: bool = false;" in head
        assert "textureLoad(r_accum" in tail
        assert O.FAST_DEPTH_MARK not in tail
    dsrc, usrc, lv, lt = O.OitPass._aux_code()
    assert "fn oit_depth_down(" in dsrc
    assert "fn oit_upsample(" in usrc
    assert "fn lod_verts(" in lv
    assert "fn lod_tris(" in lt


@pytest.mark.parametrize("scale,samples,expected_passes", [(2, 4, 3), (2, 1, 3), (1, 4, 2), (1, 1, 1)])
def test_fast_path_pass_topology_timestamps_and_target_cleanup(monkeypatch, scale, samples, expected_passes):
    _no_gpu_guard(monkeypatch)
    _clear_oit_env(monkeypatch)
    monkeypatch.setenv("ANATOMY_OIT_SCALE", str(scale))
    dev = MockDevice()
    pas = O.OitPass(dev, flip_y=True)
    pas.set_geometry(_mock_geom(2))
    targets = pas.make_targets(256, 192, samples)
    query = object()
    enc = _encode_scene(pas, targets, count=3000, samples=samples, timestamps=(query, 16, 17))
    assert len(enc.passes) == expected_passes
    assert pas.last_resolve_mode == f"fast_s{scale}"
    stamps = [rp.desc.get("timestamp_writes", {}) for rp in enc.passes]
    assert stamps[0]["beginning_of_pass_write_index"] == 16
    assert stamps[-1]["end_of_pass_write_index"] == 17
    assert sum("beginning_of_pass_write_index" in s for s in stamps) == 1
    assert sum("end_of_pass_write_index" in s for s in stamps) == 1
    assert all(rp.ended for rp in enc.passes)
    # Destroy cleans up both standard and lazy fast auxiliary textures
    fast_textures = [v for k, v in targets.get("_fast", {}).items() if k in ("depth_1x", "depth_lo", "acc_lo", "wgt_lo")]
    assert len(fast_textures) == (3 if scale == 2 else (1 if samples > 1 else 0))
    O.OitPass.destroy_targets(targets)
    assert all(t.destroyed for t in fast_textures)


def test_fast_path_respects_small_scenes_raw_msaa_and_disable_env(monkeypatch):
    _no_gpu_guard(monkeypatch)
    _clear_oit_env(monkeypatch)
    dev = MockDevice()
    pas = O.OitPass(dev, flip_y=True)
    pas.set_geometry(_mock_geom(2))
    targets = pas.make_targets(128, 96, 4)

    # Small scene (< FAST_MIN_TRIS) keeps exact 4x MSAA path
    enc_small = _encode_scene(pas, targets, count=6, samples=4, resolve=True)
    assert pas.last_resolve_mode == "custom"
    assert len(enc_small.passes) == 2

    # resolve=False keeps raw MSAA even for large scenes
    enc_raw = _encode_scene(pas, targets, count=6000, samples=4, resolve=False)
    assert pas.last_resolve_mode == "raw"
    assert len(enc_raw.passes) == 1

    # ANATOMY_OIT_FAST=0 disables fast path completely
    monkeypatch.setenv("ANATOMY_OIT_FAST", "0")
    pas_off = O.OitPass(dev, flip_y=True)
    pas_off.set_geometry(_mock_geom(2))
    enc_off = _encode_scene(pas_off, targets, count=6000, samples=4, resolve=True)
    assert pas_off.last_resolve_mode == "custom"
    assert len(enc_off.passes) == 2


def test_fast_ghost_shader_eligibility_and_fallback_rules(monkeypatch):
    _no_gpu_guard(monkeypatch)
    _clear_oit_env(monkeypatch)
    monkeypatch.setenv("ANATOMY_OIT_FAST", "1")
    dev = MockDevice()
    pas = O.OitPass(dev, flip_y=True)
    # Part 0: eligible ghost; Part 1: regular translucent; Part 2: textured ghost;
    # Part 3: striped ghost; Part 4: morphed ghost; Part 5: animated ghost
    pas.set_geometry(_mock_geom(6, anim_base=[-1, -1, -1, -1, -1, 0]))
    targets = pas.make_targets(128, 96, 4)
    looks = [
        {"u_detail_on": 1},
        {"u_detail_on": 1},
        {"u_has_tex": 1},
        {"u_stripe": 1},
        {"u_detail_on": 1},
        {"u_detail_on": 1},
    ]
    rows = _make_rows(
        6,
        ghost=[True, False, True, True, True, True],
        weight=[0.0, 0.0, 0.0, 0.0, 0.5, 0.0],
        anim=[-1, -1, -1, -1, -1, 0],
    )
    _encode_scene(pas, targets, parts=(0, 1, 2, 3, 4, 5), count=600, looks_spec=looks, rows=rows)
    bundles = pas._kept.run
    entries = [b.pipeline.desc["fragment"]["entry_point"] for b in bundles]
    assert entries == ["fs_oit_ghost", "fs_oit", "fs_oit", "fs_oit", "fs_oit", "fs_oit"]
    vtx_entries = [b.pipeline.desc["vertex"]["entry_point"] for b in bundles]
    assert vtx_entries == ["vs_oit_ghost", "vs_oit", "vs_oit", "vs_oit", "vs_oit", "vs_oit"]
    # OIT_DISCARD must be False when no cut plane or alpha cut
    assert bundles[0].pipeline.desc["fragment"]["constants"]["OIT_DISCARD"] is False


def test_backface_cull_respects_mirroring_and_disables_on_cut_plane(monkeypatch):
    _no_gpu_guard(monkeypatch)
    _clear_oit_env(monkeypatch)
    monkeypatch.setenv("ANATOMY_OIT_FAST", "1")
    monkeypatch.setenv("ANATOMY_OIT_BACKFACE_CULL", "1")
    dev = MockDevice()
    pas = O.OitPass(dev, flip_y=True)
    pas.set_geometry(_mock_geom(2))
    targets = pas.make_targets(128, 96, 4)
    looks = [{"u_flip": 0}, {"u_flip": 1}]
    _encode_scene(pas, targets, parts=(0, 1), count=600, looks_spec=looks)
    culls = [b.pipeline.desc["primitive"]["cull_mode"] for b in pas._kept.run]
    comps = [b.pipeline.desc["fragment"]["constants"]["OIT_BACKFACE_COMP"] for b in pas._kept.run]
    assert culls == ["back", "front"]
    assert comps == [True, True]

    # Active cut plane forces cull_mode="none" and OIT_DISCARD=True so cut interiors remain visible
    _encode_scene(pas, targets, parts=(0, 1), count=600, looks_spec=looks, glob_dict={"u_clip_on": (1, 0, 0)})
    culls_cut = [b.pipeline.desc["primitive"]["cull_mode"] for b in pas._kept.run]
    discards_cut = [b.pipeline.desc["fragment"]["constants"]["OIT_DISCARD"] for b in pas._kept.run]
    assert culls_cut == ["none", "none"]
    assert discards_cut == [True, True]


def test_prebuilt_lod_bias_shifts_only_ghost_parts(monkeypatch):
    _no_gpu_guard(monkeypatch)
    _clear_oit_env(monkeypatch)
    monkeypatch.setenv("ANATOMY_OIT_FAST", "1")
    monkeypatch.setenv("ANATOMY_OIT_LOD_BIAS", "2")
    dev = MockDevice()
    pas = O.OitPass(dev, flip_y=True)
    ranges = [
        [(0, 9000), (9000, 3000), (12000, 900)],
        [(20000, 9000), (29000, 3000), (32000, 900)],
    ]
    pas.set_geometry(_mock_geom(2, ranges=ranges))
    targets = pas.make_targets(128, 96, 4)
    rows = _make_rows(2, ghost=[True, False])
    _encode_scene(pas, targets, parts=(0, 1), count=9000, rows=rows)
    # Part 0 (ghost) shifted from level 0 (9000) to level 2 (900); Part 1 (regular translucent) stayed at 9000
    drawn_counts = [b.draws[0][2][0] for b in pas._kept.run]
    assert drawn_counts == [900, 9000]


def test_cut_plane_obb_culling_and_early_z_upgrade(monkeypatch):
    _no_gpu_guard(monkeypatch)
    _clear_oit_env(monkeypatch)
    monkeypatch.setenv("ANATOMY_OIT_FAST", "1")
    dev = MockDevice()
    pas = O.OitPass(dev, flip_y=True)
    # 3 parts with unit half-extents centered at x = -5 (removed), x = 0 (straddling), x = +5 (kept)
    cl_geom = np.array([
        [-5.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0],
        [5.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0],
    ], dtype=np.float32)
    cd = NS(
        uncullable=np.zeros(3, dtype=bool),
        level_range=np.array([[0], [1], [2]], dtype=np.int32),
        r_cfirst=np.array([0, 1, 2], dtype=np.int64),
        r_ccount=np.array([1, 1, 1], dtype=np.int64),
        r_first=np.array([0, 3000, 6000], dtype=np.int64),
        r_ntri=np.array([1000, 1000, 1000], dtype=np.int64),
        cl_geom=cl_geom,
    )
    pas.set_geometry(_mock_geom(3, clusters=cd))
    targets = pas.make_targets(128, 96, 4)
    # Plane x >= 0 keeps positive x, removes negative x
    glob = {"u_clip0": (1.0, 0.0, 0.0, 0.0), "u_clip_on": (1, 0, 0), "u_clip_mode": 0}
    _encode_scene(pas, targets, parts=(0, 1, 2), count=3000, glob_dict=glob)
    bundles = pas._kept.run
    # Part 0 wholly removed -> 0 draw commands emitted in its bundle
    assert len(bundles[0].draws) == 0
    # Part 1 straddles -> drawn with OIT_DISCARD=True
    assert len(bundles[1].draws) == 1
    assert bundles[1].pipeline.desc["fragment"]["constants"]["OIT_DISCARD"] is True
    # Part 2 wholly kept -> drawn with OIT_DISCARD=False (hardware early-Z restored)
    assert len(bundles[2].draws) == 1
    assert bundles[2].pipeline.desc["fragment"]["constants"]["OIT_DISCARD"] is False


@pytest.mark.skipif(os.environ.get("ANATOMY_RUN_OIT_FAST_GPU") != "1", reason="opt-in real Vulkan GPU test")
def test_gpu_fast_oit_perceptual_match_and_gpu_lod(monkeypatch):
    from app.gpu.device import get_gpu, reset_gpu, wait_idle
    from app.gpu.renderer import WgpuRenderer
    from app.viewer.camera import OrbitCamera
    from app.viewer.renderer import FrameState, Settings
    from tools.perf import viewer_session as vs

    monkeypatch.setenv("WGPU_BACKEND_TYPE", "Vulkan")
    reset_gpu()
    gpu = get_gpu()
    entry, model, _ = vs.timed_prepare("tongue_papillae")
    w, h = 640, 360
    target = gpu.device.create_texture(
        size=(w, h, 1), format="rgba8unorm",
        usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC,
    )
    try:
        cam = OrbitCamera()
        lo, hi = model.world_bounds(visible_only=False)
        cam.target = (lo + hi) / 2.0
        cam.distance = cam.fit_distance(float(np.linalg.norm(hi - lo) / 2.0) * 0.95, w / h)
        cam.yaw, cam.pitch = 0.6, 0.4
        cam.snap()
        s = Settings()
        s.msaa = 4
        s.ao = False
        fs = FrameState()
        fs.visible = np.ones(len(model.items), dtype=bool)
        fs.ghost = np.ones(len(model.items), dtype=bool)
        fs.ghost[12] = False
        fs.selected = frozenset({12})
        fs.opaque_materials = True

        imgs = {}
        for tag, fast_env in (("ref", "0"), ("fast", "1")):
            monkeypatch.setenv("ANATOMY_OIT_FAST", fast_env)
            r = WgpuRenderer(gpu, profile=False)
            r.set_model(model)
            r.render(target, (w, h), cam, s, fs)
            wait_idle(gpu)
            imgs[tag] = r._read_texture(target, 4, np.uint8, 4, size=(w, h), top_first=True)[..., :3].astype(np.float32)
            assert np.isfinite(imgs[tag]).all()
            if tag == "fast":
                assert r.oit.last_resolve_mode.startswith("fast_")
            r.release()
        diff = np.abs(imgs["ref"] - imgs["fast"])
        mean_abs = float(diff.mean())
        p95 = float(np.percentile(diff.max(axis=2), 95))
        assert mean_abs < 1.5, f"mean RGB diff too high: {mean_abs}"
        assert p95 < 8.0, f"p95 RGB diff too high: {p95}"
    finally:
        target.destroy()
