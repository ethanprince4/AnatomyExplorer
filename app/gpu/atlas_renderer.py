"""Dedicated wgpu whole-body atlas renderer (app/gpu/atlas_renderer.py).

Independent of app/gpu/cull*.py and app/gpu/renderer.py (the 3D model viewer).
Starts with a clean 1:1 baseline path matching app/renderer.py (ANATOMY_ATLAS_GPU_DRIVEN=0), and layers on:
  - Compact 20-byte vertices (f32x3 pos + snorm16x2 oct normal + packed u16 obj/mat)
  - Per-structure LOD chosen on the GPU by projected error (ANATOMY_ATLAS_ERR_OP / _GHOST / _TRANS, pixels)
  - 64-triangle Morton clusters: frustum / clip / normal-cone culling and a compact, deterministic (structure
    ordered) index gather drawn with one indirect draw per pass
  - Optional 2-phase Hi-Z occlusion culling (ANATOMY_ATLAS_HIZ=1). Off by default: with LOD the remaining triangles
    are cheap enough that building the pyramid costs as much as it saves (Intel) or more (NVIDIA)
  - Half-resolution SSAO + blur scissored to the body, FXAA fused into the final pass (ANATOMY_ATLAS_FAST_POST)
  - The radiology slice-only view (render(radiology_slice=True), app/gpu/atlas_slice.py)
"""
from __future__ import annotations

import logging
import os
import struct
import time
from pathlib import Path

import numpy as np
import wgpu
from PySide6.QtGui import QColor

from ..config import BACKGROUND_DARK, BACKGROUND_LIGHT, SHADING
from ..draw_ranges import DrawRanges
from ..state import F_OVERRIDE, srgb_to_linear
from .device import Gpu, wait_idle

log = logging.getLogger("anatomy.gpu.atlas")
WGSL_DIR = Path(__file__).with_name("wgsl")
BU, TU, SS = wgpu.BufferUsage, wgpu.TextureUsage, wgpu.ShaderStage

GL_TO_WGPU_Z = np.array(
    [[1.0, 0.0, 0.0, 0.0],
     [0.0, 1.0, 0.0, 0.0],
     [0.0, 0.0, 0.5, 0.5],
     [0.0, 0.0, 0.0, 1.0]],
    dtype=np.float64,
)

FRAME_STRIDE = 1024  # 3 slots (opaque=0, transparent=1, mask=2) aligned >= 256 B
FRAME_BYTES = 592
CULL_UNIFORM_BYTES = 368
CTRL_BYTES = 384
ARGS_BYTES = 256  # indirect dispatch/draw args live in the first 256 B of the ctrl block
MAX_JOBS = 32768

_ATLAS_IN_DTYPE = np.dtype([("pos", "<f4", 3), ("nrm", "<f4", 3), ("obj", "<u2"), ("mat", "<u2")])
_ATLAS_GPU_DTYPE = np.dtype([("pos", "<f4", 3), ("nrm_oct", "<u4"), ("obj_mat", "<u4")])


def _env_bool(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    if v is None:
        return default
    return v.strip().lower() not in ("0", "false", "no", "off", "")


def _env_float(name: str, default: float) -> float:
    v = os.environ.get(name)
    if v is None:
        return default
    try:
        return float(v)
    except ValueError:
        return default


def _frustum_planes_wgpu(vp_wgpu: np.ndarray) -> np.ndarray:
    """Extract 6 inward-pointing normalized frustum planes for WebGPU clip space (z in [0, w])."""
    m = np.asarray(vp_wgpu, dtype=np.float64)
    raw = np.stack([
        m[3] + m[0],  # left
        m[3] - m[0],  # right
        m[3] + m[1],  # bottom
        m[3] - m[1],  # top
        m[2],         # near (z >= 0)
        m[3] - m[2],  # far  (z <= w)
    ], axis=0)
    norms = np.linalg.norm(raw[:, :3], axis=1, keepdims=True)
    raw /= np.maximum(norms, 1e-12)
    return raw.astype(np.float32)


def _normalize(v):
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def pack_oct_normals(nrm: np.ndarray) -> np.ndarray:
    """Vectorized float32 (N, 3) normals -> uint32 snorm16x2 octahedral encoding matching WGSL unpack2x16snorm."""
    n = np.asarray(nrm, dtype=np.float32)
    l1 = np.abs(n[:, 0]) + np.abs(n[:, 1]) + np.abs(n[:, 2])
    l1 = np.where(l1 > 1e-12, l1, 1.0)
    ox = n[:, 0] / l1
    oy = n[:, 1] / l1
    oz = n[:, 2] / l1
    neg = oz < 0.0
    if np.any(neg):
        sx = np.where(ox >= 0.0, 1.0, -1.0)
        sy = np.where(oy >= 0.0, 1.0, -1.0)
        nx = np.where(neg, (1.0 - np.abs(oy)) * sx, ox)
        ny = np.where(neg, (1.0 - np.abs(ox)) * sy, oy)
        ox, oy = nx, ny
    qx = np.clip(np.rint(ox * 32767.0), -32767.0, 32767.0).astype(np.int16).view(np.uint16).astype(np.uint32)
    qy = np.clip(np.rint(oy * 32767.0), -32767.0, 32767.0).astype(np.int16).view(np.uint16).astype(np.uint32)
    return qx | (qy << np.uint32(16))


def pack_vertices_gpu(vertices_bytes) -> np.ndarray:
    """Convert raw 28-byte atlas vertices into compact 20-byte GPU vertex array."""
    src = np.frombuffer(vertices_bytes, dtype=_ATLAS_IN_DTYPE)
    out = np.empty(len(src), dtype=_ATLAS_GPU_DTYPE)
    out["pos"] = src["pos"]
    out["nrm_oct"] = pack_oct_normals(src["nrm"])
    out["obj_mat"] = src["obj"].astype(np.uint32) | (src["mat"].astype(np.uint32) << np.uint32(16))
    return out


def _read_wgsl(name: str) -> str:
    return (WGSL_DIR / name).read_text(encoding="utf-8")


def _split_sections(src: str) -> tuple[str, dict[str, str]]:
    """Split a WGSL file with `// --- SECTION: NAME ---` markers into (header, {NAME: body})."""
    marker = "// --- SECTION: "
    parts = src.split(marker)
    header = parts[0]
    sections = {}
    for p in parts[1:]:
        line, body = p.split("\n", 1)
        name = line.replace("---", "").strip()
        sections[name] = body
    return header, sections


def _timestamp_period_ns(queue) -> float:
    try:
        from wgpu.backends.wgpu_native._ffi import lib
        return float(lib.wgpuQueueGetTimestampPeriod(queue._internal))
    except Exception:
        return 1.0


class WgpuAtlasRenderer:
    """Whole-body atlas renderer on wgpu (Vulkan / Metal / D3D12)."""

    def __init__(self, gpu: Gpu, ds, vertices, indices, *, profile: bool = False, gpu_driven: bool | None = None,
                 build_lod: bool = True, lod_data=None):
        """``build_lod=False``: raise atlas_lod.AtlasLodCacheMissing instead of building the cluster set (18 s) when it
        is not in the cache yet; the app's atlas view then starts on OpenGL (app/gpu/atlas_viewport.py)."""
        self.gpu = gpu
        self.device = gpu.device
        self.queue = gpu.queue
        self.ds = ds
        self.n_structures = len(ds.structures)
        self.profile = bool(profile) and ("timestamp-query" in gpu.features)
        self.gpu_driven = _env_bool("ANATOMY_ATLAS_GPU_DRIVEN", True) if gpu_driven is None else bool(gpu_driven)
        self.use_lod = _env_bool("ANATOMY_ATLAS_LOD", True)
        self.use_hiz = _env_bool("ANATOMY_ATLAS_HIZ", False)
        self.use_cone = _env_bool("ANATOMY_ATLAS_CONE", True)
        self.fast_post = _env_bool("ANATOMY_ATLAS_FAST_POST", True)
        self.err_px_opaque = _env_float("ANATOMY_ATLAS_ERR_OP", 0.70)
        self.err_px_ghost = _env_float("ANATOMY_ATLAS_ERR_GHOST", 2.00)
        self.err_px_trans = _env_float("ANATOMY_ATLAS_ERR_TRANS", 1.10)
        self.gl_info = gpu.info
        self.size = (0, 0)
        self.screen_size = None
        self.last_vp = np.identity(4, dtype=np.float64)
        self.last_proj = np.identity(4, dtype=np.float64)
        self.last_eye = np.zeros(3, dtype=np.float64)
        self.last_slice_plane = None
        self._prev_vp_wgpu = np.identity(4, dtype=np.float64)
        self._prev_hiz_valid = False
        self.frame_ok = False
        self.last_stats = {}
        self.last_pass_ms = {}
        self.last_cull_counts = {}
        self._released = False

        # Compact ID format: r16uint fits up to 65,534 structures at half the bandwidth of r32uint
        self._id_fmt = "r16uint" if self.n_structures < 65535 else "r32uint"
        self._id_dtype = np.uint16 if self._id_fmt == "r16uint" else np.uint32
        self._id_bpp = 2 if self._id_fmt == "r16uint" else 4

        # Scene bounding box corners for fast scissor/body_rect projection (no DrawRanges scan needed!)
        lo, hi = np.asarray(ds.scene_bbox[0], dtype=np.float64), np.asarray(ds.scene_bbox[1], dtype=np.float64)
        self._scene_corners = np.array(
            [[lo[0] if i == 0 else hi[0], lo[1] if j == 0 else hi[1], lo[2] if k == 0 else hi[2], 1.0]
             for i in (0, 1) for j in (0, 1) for k in (0, 1)],
            dtype=np.float64,
        )
        self._scene_extent = np.array([max(abs(lo[0]), abs(hi[0])), max(abs(lo[1]), abs(hi[1])),
                                       max(abs(lo[2]), abs(hi[2])), 1.0], dtype=np.float64)

        # Pack and upload static geometry (+ Morton LOD cluster hierarchy when gpu_driven)
        t0 = time.perf_counter()
        self.lod_data = None
        self.ranges = None
        self.use_ranges = not self.gpu_driven
        self.structs_buf = None
        self.clusters_buf = None
        self.tri_u16_buf = None
        self.tri_u32_buf = None
        self.cull_u_buf = None
        self.ctrl_buf = None
        self.ctrl_read_buf = None
        self.op_jobs_buf = None
        self.tr_jobs_buf = None
        self.mk_jobs_buf = None
        self.vis_list_buf = None
        self.p2_cands_buf = None
        self.cidx_buf = None
        self.gmode_buf = None
        self.args_buf = None
        self.lane_local_buf = None
        self.job_sums_buf = None
        self.ibo = None

        # Build shader modules & pipelines first so any background LOD cache preload finishes in parallel.
        self._build_pipelines()
        if self.gpu_driven:
            self._build_cull_pipelines()

        if self.gpu_driven:
            if callable(lod_data):
                vertices, indices, lod = lod_data()
            elif lod_data is not None:
                lod = lod_data
            else:
                from .atlas_lod import build_atlas_lod
                lod = build_atlas_lod(ds, vertices, indices, use_cache=True, build=build_lod)
            self.lod_data = lod
            self.vertex_count = len(lod.vertices_gpu)
            self.index_count = len(indices) // 4
            self.vbo = self.device.create_buffer_with_data(
                data=lod.vertices_gpu,
                usage=BU.VERTEX | BU.STORAGE | BU.COPY_DST,
            )
            self.structs_buf = self.device.create_buffer_with_data(
                data=lod.structs_gpu if len(lod.structs_gpu) else np.zeros(1, dtype=lod.structs_gpu.dtype),
                usage=BU.STORAGE,
            )
            self.clusters_buf = self.device.create_buffer_with_data(
                data=lod.clusters_gpu if len(lod.clusters_gpu) else np.zeros(1, dtype=lod.clusters_gpu.dtype),
                usage=BU.STORAGE,
            )
            # create_buffer_with_data rounds buffer size up to a multiple of 4 bytes without copying the whole array
            self.tri_u16_buf = self.device.create_buffer_with_data(
                data=lod.tri_idx_u16 if lod.tri_idx_u16.nbytes else bytes(16),
                usage=BU.STORAGE,
            )
            self.tri_u32_buf = self.device.create_buffer_with_data(
                data=lod.tri_idx_u32 if lod.tri_idx_u32.nbytes else bytes(16),
                usage=BU.STORAGE,
            )

            # GPU culling working buffers. One pass lists at most one LOD level per structure and no level has more
            # clusters or triangles than the whole cluster set / LOD 0, so these caps cannot overflow.
            lim = gpu.limits
            bind_cap = int(min(lim.get("max-storage-buffer-binding-size", 1 << 27), lim.get("max-buffer-size", 1 << 28)))
            self._max_vis = max(len(lod.clusters_gpu), 1)
            self._max_cidx_tris = max(1, min(self.index_count // 3, bind_cap // 12))
            self.cull_u_buf = self.device.create_buffer(size=CULL_UNIFORM_BYTES, usage=BU.UNIFORM | BU.COPY_DST)
            # A buffer cannot be storage-written and read as indirect args in one dispatch: args are copied out.
            self.ctrl_buf = self.device.create_buffer(size=CTRL_BYTES, usage=BU.STORAGE | BU.COPY_DST | BU.COPY_SRC)
            self.args_buf = self.device.create_buffer(size=ARGS_BYTES, usage=BU.INDIRECT | BU.COPY_DST)
            self.ctrl_read_buf = self.device.create_buffer(size=CTRL_BYTES, usage=BU.COPY_DST | BU.MAP_READ)
            self.op_jobs_buf = self.device.create_buffer(size=MAX_JOBS * 16, usage=BU.STORAGE)
            self.tr_jobs_buf = self.device.create_buffer(size=MAX_JOBS * 16, usage=BU.STORAGE)
            self.mk_jobs_buf = self.device.create_buffer(size=MAX_JOBS * 16, usage=BU.STORAGE)
            # Deterministic compaction scratch: one u32 per (group, lane) and one vec4 sum per group. Groups are
            # cull jobs (<= MAX_JOBS) or 64-candidate blocks of phase 2 (<= ceil(max_vis / 64)).
            n_groups = max(MAX_JOBS, (self._max_vis + 63) // 64)
            self.lane_local_buf = self.device.create_buffer(size=n_groups * 64 * 4, usage=BU.STORAGE)
            self.job_sums_buf = self.device.create_buffer(size=n_groups * 16, usage=BU.STORAGE)
            self.vis_list_buf = self.device.create_buffer(size=self._max_vis * 8, usage=BU.STORAGE)
            self.p2_cands_buf = self.device.create_buffer(size=self._max_vis * 8, usage=BU.STORAGE)
            self.cidx_buf = self.device.create_buffer(size=self._max_cidx_tris * 12, usage=BU.STORAGE | BU.INDEX)
            # 4 x 256B uniform slots for cs_gather mode (0=p1, 1=p2, 2=trans, 3=mask)
            gmode_data = bytearray(4 * 256)
            for m_idx in range(4):
                struct.pack_into("<4I", gmode_data, m_idx * 256, m_idx, self._max_vis, 0, 0)
            self.gmode_buf = self.device.create_buffer_with_data(data=bytes(gmode_data), usage=BU.UNIFORM)
        else:
            gpu_verts = pack_vertices_gpu(vertices)
            self.vertex_count = len(gpu_verts)
            idx_u32 = np.frombuffer(indices, dtype="<u4")
            self.index_count = len(idx_u32)
            self.vbo = self.device.create_buffer_with_data(
                data=gpu_verts,
                usage=BU.VERTEX | BU.STORAGE | BU.COPY_DST,
            )
            self.ibo = self.device.create_buffer_with_data(
                data=idx_u32,
                usage=BU.INDEX | BU.STORAGE | BU.COPY_DST,
            )
            self.ranges = DrawRanges.build(ds.structures, ds.materials, vertices, indices)

        # State buffer: N x 32 bytes (2 vec4<f32> per structure)
        n_st = max(self.n_structures, 1)
        self._state_data = np.zeros((n_st, 8), dtype=np.float32)
        self._state_flags = np.zeros(self.n_structures, dtype=np.int32)
        self._state_opacity = np.ones(self.n_structures, dtype=np.float32)
        self._state_version = 0
        self.state_buf = self.device.create_buffer(
            size=n_st * 32,
            usage=BU.STORAGE | BU.COPY_DST,
        )

        # Materials buffer: max(len(materials), 1) x 48 bytes (3 vec4<f32>)
        self.mat_buf = self._create_materials_buffer()

        # Frame uniform buffer: 3 x 1024B slots (opaque, transparent, mask)
        self.frame_buf = self.device.create_buffer(
            size=3 * FRAME_STRIDE,
            usage=BU.UNIFORM | BU.COPY_DST,
        )
        self._frame_staging = bytearray(3 * FRAME_STRIDE)

        # SSAO kernel + 4x4 noise texture (exact same seed=7 as app/renderer.py!)
        rng = np.random.default_rng(7)
        noise = np.zeros((4, 4, 4), dtype=np.float32)
        noise[..., :2] = rng.uniform(0, 1, (4, 4, 2))
        noise[..., 2] = 0.5
        noise[..., 3] = 1.0
        self.noise_tex = self.device.create_texture(
            size=(4, 4, 1),
            format="rgba32float",
            usage=TU.TEXTURE_BINDING | TU.COPY_DST,
        )
        self.queue.write_texture(
            {"texture": self.noise_tex},
            np.ascontiguousarray(noise, dtype=np.float32).tobytes(),
            {"bytes_per_row": 4 * 16, "rows_per_image": 4},
            (4, 4, 1),
        )
        kernel = np.zeros((16, 4), dtype=np.float32)
        for i in range(16):
            v = rng.uniform([-1, -1, 0.05], [1, 1, 1])
            v = _normalize(v) * rng.uniform(0.2, 1.0)
            scale = i / 16.0
            v *= 0.1 + 0.9 * scale * scale
            kernel[i, :3] = v
        self.kernel_buf = self.device.create_buffer_with_data(
            data=kernel,
            usage=BU.UNIFORM,
        )

        # Samplers
        self.samp_lin = self.device.create_sampler(
            mag_filter="linear", min_filter="linear",
            address_mode_u="clamp-to-edge", address_mode_v="clamp-to-edge",
        )
        self.samp_near = self.device.create_sampler(
            mag_filter="nearest", min_filter="nearest",
            address_mode_u="clamp-to-edge", address_mode_v="clamp-to-edge",
        )

        # Frame bind groups (3 slots)
        self._bg_geom = [
            self.device.create_bind_group(
                layout=self._bgl_geom,
                entries=[
                    {"binding": 0, "resource": {"buffer": self.frame_buf, "offset": slot * FRAME_STRIDE, "size": FRAME_BYTES}},
                    {"binding": 1, "resource": {"buffer": self.state_buf}},
                    {"binding": 2, "resource": {"buffer": self.mat_buf}},
                ],
            )
            for slot in range(3)
        ]
        self._bg_frame0 = self.device.create_bind_group(
            layout=self._bgl_frame,
            entries=[{"binding": 0, "resource": {"buffer": self.frame_buf, "offset": 0, "size": FRAME_BYTES}}],
        )

        # Static cull bind groups (independent of resize/Hi-Z)
        self._bg_cull_mask = None
        if self.gpu_driven:
            self._bg_select = self.device.create_bind_group(
                layout=self._bgl_select,
                entries=[
                    {"binding": 0, "resource": {"buffer": self.cull_u_buf}},
                    {"binding": 1, "resource": {"buffer": self.state_buf}},
                    {"binding": 2, "resource": {"buffer": self.structs_buf}},
                    {"binding": 3, "resource": {"buffer": self.ctrl_buf}},
                    {"binding": 4, "resource": {"buffer": self.op_jobs_buf}},
                    {"binding": 5, "resource": {"buffer": self.tr_jobs_buf}},
                    {"binding": 6, "resource": {"buffer": self.mk_jobs_buf}},
                ],
            )
            self._bg_gather = [
                self.device.create_bind_group(
                    layout=self._bgl_gather,
                    entries=[
                        {"binding": 0, "resource": {"buffer": self.gmode_buf, "offset": m_idx * 256, "size": 16}},
                        {"binding": 1, "resource": {"buffer": self.clusters_buf}},
                        {"binding": 2, "resource": {"buffer": self.tri_u16_buf}},
                        {"binding": 3, "resource": {"buffer": self.tri_u32_buf}},
                        {"binding": 4, "resource": {"buffer": self.vis_list_buf}},
                        {"binding": 5, "resource": {"buffer": self.ctrl_buf}},
                        {"binding": 6, "resource": {"buffer": self.cidx_buf}},
                    ],
                )
                for m_idx in range(4)
            ]
            self._bg_scan = [
                self.device.create_bind_group(
                    layout=self._bgl_scan,
                    entries=[
                        {"binding": 0, "resource": {"buffer": self.cull_u_buf}},
                        {"binding": 1, "resource": {"buffer": self.gmode_buf, "offset": m_idx * 256, "size": 16}},
                        {"binding": 2, "resource": {"buffer": self.ctrl_buf}},
                        {"binding": 3, "resource": {"buffer": self.job_sums_buf}},
                    ],
                )
                for m_idx in range(3)  # gmode slots 0..2 double as scan modes: p1, p2, transparent
            ]

        # Targets (created on resize)
        self._targets = {}
        self._views = {}
        self._post_bgs = {}
        self._hiz_tex = None
        self._hiz_size = (0, 0)
        self._hiz_mips = 0
        self._hiz_mip_views = []
        self._hiz_bgs = []
        self._cull_hiz_bgs = {}
        self._slice = None           # app/gpu/atlas_slice.AtlasSlice, made by the first slice-only frame

        # Optional GPU timestamp queries
        self._ts_qs = None
        self._ts_buf = None
        self._ts_read = None
        self._ts_period_ns = _timestamp_period_ns(self.queue)
        if self.profile:
            self._ts_max = 256
            self._ts_qs = self.device.create_query_set(type="timestamp", count=self._ts_max)
            self._ts_buf = self.device.create_buffer(
                size=self._ts_max * 8,
                usage=BU.QUERY_RESOLVE | BU.COPY_SRC,
            )
            self._ts_read = self.device.create_buffer(
                size=self._ts_max * 8,
                usage=BU.COPY_DST | BU.MAP_READ,
            )

        log.info("WgpuAtlasRenderer ready in %.3fs (%s, gpu_driven=%s, %d verts, %d tris)",
                 time.perf_counter() - t0, gpu.info, self.gpu_driven, self.vertex_count, self.index_count // 3)

    def _create_materials_buffer(self):
        n = max(len(self.ds.materials), 1)
        data = np.zeros((n, 3, 4), dtype=np.float32)
        for i, m in enumerate(self.ds.materials):
            data[i, 0, :3] = srgb_to_linear(m["color"])
            data[i, 0, 3] = m["alpha"]
            data[i, 1, :3] = srgb_to_linear(m["distinct"])
            data[i, 1, 3] = m["alpha"]
            spec, gloss, rim = SHADING.get(m["category"], SHADING["other"])
            data[i, 2, :3] = (spec, gloss, rim)
        return self.device.create_buffer_with_data(data=data, usage=BU.STORAGE | BU.COPY_DST)

    def _make_fs_pipe(self, sec_name, entry_point, bgl1_entries, target_fmt):
        dev = self.device
        bgl1 = dev.create_bind_group_layout(entries=bgl1_entries)
        pl = dev.create_pipeline_layout(bind_group_layouts=[self._bgl_frame, bgl1])
        mod = dev.create_shader_module(code=self._post_prefix + self._post_secs[sec_name])
        pipe = dev.create_render_pipeline(
            layout=pl,
            vertex={"module": mod, "entry_point": "vs_fullscreen"},
            primitive={"topology": "triangle-list"},
            fragment={"module": mod, "entry_point": entry_point, "targets": [{"format": target_fmt}]},
        )
        return bgl1, pipe

    def _build_pipelines(self):
        dev = self.device
        common = _read_wgsl("atlas_common.wgsl")
        geom_src = common + "\n" + _read_wgsl("atlas_geom.wgsl")
        post_hdr, post_secs = _split_sections(_read_wgsl("atlas_post.wgsl"))
        self._post_prefix = common + "\n" + post_hdr + "\n"
        self._post_secs = post_secs

        # Layouts
        self._bgl_geom = dev.create_bind_group_layout(entries=[
            {"binding": 0, "visibility": SS.VERTEX | SS.FRAGMENT, "buffer": {"type": "uniform"}},
            {"binding": 1, "visibility": SS.VERTEX | SS.FRAGMENT, "buffer": {"type": "read-only-storage"}},
            {"binding": 2, "visibility": SS.VERTEX | SS.FRAGMENT, "buffer": {"type": "read-only-storage"}},
        ])
        self._bgl_frame = dev.create_bind_group_layout(entries=[
            {"binding": 0, "visibility": SS.VERTEX | SS.FRAGMENT, "buffer": {"type": "uniform"}},
        ])

        self._pl_geom = dev.create_pipeline_layout(bind_group_layouts=[self._bgl_geom])
        self._mod_geom = dev.create_shader_module(code=geom_src)

        vbuf_layout = [{
            "array_stride": 20,
            "step_mode": "vertex",
            "attributes": [
                {"format": "float32x3", "offset": 0, "shader_location": 0},
                {"format": "uint32", "offset": 12, "shader_location": 1},
                {"format": "uint32", "offset": 16, "shader_location": 2},
            ],
        }]
        self._vbuf_layout = vbuf_layout
        self._opaque_targets = [
            {"format": "rgb10a2unorm"},
            {"format": "rgb10a2unorm"},
            {"format": self._id_fmt},
        ]
        self._trans_blend = {
            "color": {"src_factor": "src-alpha", "dst_factor": "one-minus-src-alpha", "operation": "add"},
            "alpha": {"src_factor": "one", "dst_factor": "one-minus-src-alpha", "operation": "add"},
        }

        # Build the initial-frame geometry pipelines now; clip and selection-mask variants build on first use.
        self._pipe_opaque = None
        self._pipe_opaque_noclip = dev.create_render_pipeline(
            layout=self._pl_geom,
            vertex={"module": self._mod_geom, "entry_point": "vs_geom", "buffers": vbuf_layout},
            primitive={"topology": "triangle-list", "cull_mode": "none", "front_face": "ccw"},
            depth_stencil={"format": "depth32float", "depth_write_enabled": True, "depth_compare": "less"},
            fragment={"module": self._mod_geom, "entry_point": "fs_opaque_noclip", "targets": self._opaque_targets},
        )
        self._pipe_trans = None
        self._pipe_trans_noclip = dev.create_render_pipeline(
            layout=self._pl_geom,
            vertex={"module": self._mod_geom, "entry_point": "vs_geom", "buffers": vbuf_layout},
            primitive={"topology": "triangle-list", "cull_mode": "back", "front_face": "ccw"},
            depth_stencil={"format": "depth32float", "depth_write_enabled": False, "depth_compare": "less"},
            fragment={"module": self._mod_geom, "entry_point": "fs_transparent_noclip",
                      "targets": [{"format": "rgba8unorm", "blend": self._trans_blend}]},
        )
        self._pipe_mask = None

        # Post pipelines: build only the active path now; alternate post and outline-final build on first use.
        self._bgl_ssao = self._pipe_ssao = None
        self._bgl_blur = self._pipe_blur = None
        self._bgl_final = self._pipe_final = None
        self._bgl_fxaa = self._pipe_fxaa = None
        self._bgl_ssao_h = self._pipe_ssao_h = None
        self._bgl_blur_h = self._pipe_blur_h = None
        self._bgl_fxaa_f = self._pipe_fxaa_f = None
        self._bgl_comp, self._pipe_comp = self._make_fs_pipe(
            "COMPOSITE", "fs_composite",
            [
                {"binding": 0, "visibility": SS.FRAGMENT, "texture": {"sample_type": "unfilterable-float", "view_dimension": "2d"}},
                {"binding": 1, "visibility": SS.FRAGMENT, "texture": {"sample_type": "float", "view_dimension": "2d"}},
                {"binding": 2, "visibility": SS.FRAGMENT, "texture": {"sample_type": "depth", "view_dimension": "2d"}},
                {"binding": 3, "visibility": SS.FRAGMENT, "sampler": {"type": "filtering"}},
            ],
            "rgba8unorm",
        )
        if self.fast_post and self.gpu_driven:
            self._ensure_fast_post_pipes()
        else:
            self._ensure_slow_post_pipes()
            self._ensure_pipe_final()

        # Batched pixel reads (pick, pick_many, world_at, depths_at)
        self._bgl_probe = dev.create_bind_group_layout(entries=[
            {"binding": 0, "visibility": SS.COMPUTE, "texture": {"sample_type": "uint", "view_dimension": "2d"}},
            {"binding": 1, "visibility": SS.COMPUTE, "texture": {"sample_type": "depth", "view_dimension": "2d"}},
            {"binding": 2, "visibility": SS.COMPUTE, "buffer": {"type": "read-only-storage"}},
            {"binding": 3, "visibility": SS.COMPUTE, "buffer": {"type": "storage"}},
        ])
        self._pipe_probe = dev.create_compute_pipeline(
            layout=dev.create_pipeline_layout(bind_group_layouts=[self._bgl_probe]),
            compute={"module": dev.create_shader_module(code=_read_wgsl("atlas_probe.wgsl")), "entry_point": "cs_probe"},
        )

    def _ensure_pipe_opaque(self):
        if self._pipe_opaque is None:
            self._pipe_opaque = self.device.create_render_pipeline(
                layout=self._pl_geom,
                vertex={"module": self._mod_geom, "entry_point": "vs_geom", "buffers": self._vbuf_layout},
                primitive={"topology": "triangle-list", "cull_mode": "none", "front_face": "ccw"},
                depth_stencil={"format": "depth32float", "depth_write_enabled": True, "depth_compare": "less"},
                fragment={"module": self._mod_geom, "entry_point": "fs_opaque", "targets": self._opaque_targets},
            )
        return self._pipe_opaque

    def _ensure_pipe_trans(self):
        if self._pipe_trans is None:
            self._pipe_trans = self.device.create_render_pipeline(
                layout=self._pl_geom,
                vertex={"module": self._mod_geom, "entry_point": "vs_geom", "buffers": self._vbuf_layout},
                primitive={"topology": "triangle-list", "cull_mode": "back", "front_face": "ccw"},
                depth_stencil={"format": "depth32float", "depth_write_enabled": False, "depth_compare": "less"},
                fragment={"module": self._mod_geom, "entry_point": "fs_transparent",
                          "targets": [{"format": "rgba8unorm", "blend": self._trans_blend}]},
            )
        return self._pipe_trans

    def _ensure_pipe_mask(self):
        if self._pipe_mask is None:
            self._pipe_mask = self.device.create_render_pipeline(
                layout=self._pl_geom,
                vertex={"module": self._mod_geom, "entry_point": "vs_geom", "buffers": self._vbuf_layout},
                primitive={"topology": "triangle-list", "cull_mode": "none", "front_face": "ccw"},
                depth_stencil={"format": "depth32float", "depth_write_enabled": True, "depth_compare": "less"},
                fragment={"module": self._mod_geom, "entry_point": "fs_mask", "targets": [{"format": "r8unorm"}]},
            )
        return self._pipe_mask

    def _ensure_fast_post_pipes(self):
        if self._pipe_ssao_h is None:
            self._bgl_ssao_h, self._pipe_ssao_h = self._make_fs_pipe(
                "SSAO_HALF", "fs_ssao_half",
                [
                    {"binding": 0, "visibility": SS.FRAGMENT, "buffer": {"type": "uniform"}},
                    {"binding": 1, "visibility": SS.FRAGMENT, "texture": {"sample_type": "depth", "view_dimension": "2d"}},
                    {"binding": 2, "visibility": SS.FRAGMENT, "texture": {"sample_type": "unfilterable-float", "view_dimension": "2d"}},
                    {"binding": 3, "visibility": SS.FRAGMENT, "texture": {"sample_type": "unfilterable-float", "view_dimension": "2d"}},
                ],
                "r8unorm",
            )
            self._bgl_blur_h, self._pipe_blur_h = self._make_fs_pipe(
                "BLUR_HALF", "fs_blur_half",
                [
                    {"binding": 0, "visibility": SS.FRAGMENT, "texture": {"sample_type": "float", "view_dimension": "2d"}},
                    {"binding": 1, "visibility": SS.FRAGMENT, "sampler": {"type": "filtering"}},
                ],
                "r8unorm",
            )
            self._bgl_fxaa_f, self._pipe_fxaa_f = self._make_fs_pipe(
                "FXAA_FUSED", "fs_fxaa_fused",
                [
                    {"binding": 0, "visibility": SS.FRAGMENT, "texture": {"sample_type": "float", "view_dimension": "2d"}},
                    {"binding": 1, "visibility": SS.FRAGMENT, "sampler": {"type": "filtering"}},
                ],
                "rgba8unorm",
            )

    def _ensure_slow_post_pipes(self):
        if self._pipe_ssao is None:
            self._bgl_ssao, self._pipe_ssao = self._make_fs_pipe(
                "SSAO_BASE", "fs_ssao_base",
                [
                    {"binding": 0, "visibility": SS.FRAGMENT, "buffer": {"type": "uniform"}},
                    {"binding": 1, "visibility": SS.FRAGMENT, "texture": {"sample_type": "depth", "view_dimension": "2d"}},
                    {"binding": 2, "visibility": SS.FRAGMENT, "texture": {"sample_type": "unfilterable-float", "view_dimension": "2d"}},
                    {"binding": 3, "visibility": SS.FRAGMENT, "texture": {"sample_type": "unfilterable-float", "view_dimension": "2d"}},
                ],
                "r8unorm",
            )
            self._bgl_blur, self._pipe_blur = self._make_fs_pipe(
                "BLUR_BASE", "fs_blur_base",
                [
                    {"binding": 0, "visibility": SS.FRAGMENT, "texture": {"sample_type": "float", "view_dimension": "2d"}},
                    {"binding": 1, "visibility": SS.FRAGMENT, "sampler": {"type": "filtering"}},
                ],
                "r8unorm",
            )
            self._bgl_fxaa, self._pipe_fxaa = self._make_fs_pipe(
                "FXAA", "fs_fxaa",
                [
                    {"binding": 0, "visibility": SS.FRAGMENT, "texture": {"sample_type": "float", "view_dimension": "2d"}},
                    {"binding": 1, "visibility": SS.FRAGMENT, "sampler": {"type": "filtering"}},
                ],
                "rgba8unorm",
            )

    def _ensure_pipe_final(self):
        if self._pipe_final is None:
            self._bgl_final, self._pipe_final = self._make_fs_pipe(
                "FINAL", "fs_final",
                [
                    {"binding": 0, "visibility": SS.FRAGMENT, "texture": {"sample_type": "unfilterable-float", "view_dimension": "2d"}},
                    {"binding": 1, "visibility": SS.FRAGMENT, "texture": {"sample_type": "unfilterable-float", "view_dimension": "2d"}},
                    {"binding": 2, "visibility": SS.FRAGMENT, "texture": {"sample_type": "depth", "view_dimension": "2d"}},
                    {"binding": 3, "visibility": SS.FRAGMENT, "texture": {"sample_type": "depth", "view_dimension": "2d"}},
                    {"binding": 4, "visibility": SS.FRAGMENT, "texture": {"sample_type": "uint", "view_dimension": "2d"}},
                ],
                "rgba8unorm",
            )

    @staticmethod
    def _storage_bgl(spec):
        """Compute layout from a type string: u = uniform, r = read-only storage, s = storage, t = texture."""
        kinds = {
            "u": {"buffer": {"type": "uniform"}},
            "r": {"buffer": {"type": "read-only-storage"}},
            "s": {"buffer": {"type": "storage"}},
            "t": {"texture": {"sample_type": "unfilterable-float", "view_dimension": "2d"}},
        }
        return [{"binding": i, "visibility": SS.COMPUTE, **kinds[k]} for i, k in enumerate(spec)]

    def _make_cp(self, sec_names, entries, bgl_entries):
        dev = self.device
        bgl = dev.create_bind_group_layout(entries=bgl_entries)
        pl = dev.create_pipeline_layout(bind_group_layouts=[bgl])
        names = (sec_names,) if isinstance(sec_names, str) else sec_names
        mod = dev.create_shader_module(code="\n".join([self._cull_hdr] + [self._cull_secs[n] for n in names]))
        pipes = {ep: dev.create_compute_pipeline(layout=pl, compute={"module": mod, "entry_point": ep})
                 for ep in entries}
        return bgl, pipes

    def _build_cull_pipelines(self):
        self._cull_hdr, self._cull_secs = _split_sections(_read_wgsl("atlas_cull.wgsl"))

        self._bgl_select, p_sel = self._make_cp(
            "SELECT_STRUCTS", ("cs_select_structs",),
            [
                {"binding": 0, "visibility": SS.COMPUTE, "buffer": {"type": "uniform"}},
                {"binding": 1, "visibility": SS.COMPUTE, "buffer": {"type": "read-only-storage"}},
                {"binding": 2, "visibility": SS.COMPUTE, "buffer": {"type": "read-only-storage"}},
                {"binding": 3, "visibility": SS.COMPUTE, "buffer": {"type": "storage"}},
                {"binding": 4, "visibility": SS.COMPUTE, "buffer": {"type": "storage"}},
                {"binding": 5, "visibility": SS.COMPUTE, "buffer": {"type": "storage"}},
                {"binding": 6, "visibility": SS.COMPUTE, "buffer": {"type": "storage"}},
            ],
        )
        self._cp_select = p_sel["cs_select_structs"]

        self._bgl_cull_p1, p_p1 = self._make_cp(
            ("LANE_SCAN", "CULL_P1"), ("cs_cull_p1", "cs_scatter_p1"), self._storage_bgl("urrtsssss"))
        self._cp_cull_p1 = p_p1["cs_cull_p1"]
        self._cp_scatter_p1 = p_p1["cs_scatter_p1"]

        self._bgl_cull_tr, p_tr = self._make_cp(
            ("LANE_SCAN", "CULL_TRANS"), ("cs_cull_trans", "cs_scatter_trans"), self._storage_bgl("urrtssss"))
        self._cp_cull_tr = p_tr["cs_cull_trans"]
        self._cp_scatter_tr = p_tr["cs_scatter_trans"]

        self._bgl_scan, p_scan = self._make_cp("SCAN", ("cs_scan",), self._storage_bgl("uuss"))
        self._cp_scan = p_scan["cs_scan"]

        self._bgl_gather, p_g = self._make_cp(
            "GATHER", ("cs_gather",),
            [
                {"binding": 0, "visibility": SS.COMPUTE, "buffer": {"type": "uniform"}},
                {"binding": 1, "visibility": SS.COMPUTE, "buffer": {"type": "read-only-storage"}},
                {"binding": 2, "visibility": SS.COMPUTE, "buffer": {"type": "read-only-storage"}},
                {"binding": 3, "visibility": SS.COMPUTE, "buffer": {"type": "read-only-storage"}},
                {"binding": 4, "visibility": SS.COMPUTE, "buffer": {"type": "read-only-storage"}},
                {"binding": 5, "visibility": SS.COMPUTE, "buffer": {"type": "read-only-storage"}},
                {"binding": 6, "visibility": SS.COMPUTE, "buffer": {"type": "storage"}},
            ],
        )
        self._cp_gather = p_g["cs_gather"]

        # Selection-mask and Hi-Z pipelines are built on first use.
        self._bgl_cull_mask = self._cp_cull_mk = self._cp_fin_mk = None
        self._bgl_cull_p2 = self._cp_cull_p2 = self._cp_scatter_p2 = None
        self._bgl_hiz_depth = self._cp_hiz_depth = None
        self._bgl_hiz_mip = self._cp_hiz_mip = None
        if self.use_hiz:
            self._ensure_hiz_pipes()

    def _ensure_cull_mask(self):
        if self._cp_cull_mk is None:
            self._bgl_cull_mask, p_mk = self._make_cp(
                "CULL_MASK", ("cs_cull_mask", "cs_finalize_mask"),
                [
                    {"binding": 0, "visibility": SS.COMPUTE, "buffer": {"type": "uniform"}},
                    {"binding": 1, "visibility": SS.COMPUTE, "buffer": {"type": "read-only-storage"}},
                    {"binding": 2, "visibility": SS.COMPUTE, "buffer": {"type": "read-only-storage"}},
                    {"binding": 3, "visibility": SS.COMPUTE, "buffer": {"type": "storage"}},
                    {"binding": 4, "visibility": SS.COMPUTE, "buffer": {"type": "storage"}},
                ],
            )
            self._cp_cull_mk = p_mk["cs_cull_mask"]
            self._cp_fin_mk = p_mk["cs_finalize_mask"]
            self._bg_cull_mask = self.device.create_bind_group(
                layout=self._bgl_cull_mask,
                entries=[
                    {"binding": 0, "resource": {"buffer": self.cull_u_buf}},
                    {"binding": 1, "resource": {"buffer": self.clusters_buf}},
                    {"binding": 2, "resource": {"buffer": self.mk_jobs_buf}},
                    {"binding": 3, "resource": {"buffer": self.ctrl_buf}},
                    {"binding": 4, "resource": {"buffer": self.vis_list_buf}},
                ],
            )

    def _ensure_hiz_pipes(self):
        if self._cp_cull_p2 is None:
            self._bgl_cull_p2, p_p2 = self._make_cp(
                ("LANE_SCAN", "CULL_P2"), ("cs_cull_p2", "cs_scatter_p2"), self._storage_bgl("urrtssss"))
            self._cp_cull_p2 = p_p2["cs_cull_p2"]
            self._cp_scatter_p2 = p_p2["cs_scatter_p2"]
            self._bgl_hiz_depth, p_hd = self._make_cp(
                "HIZ_DEPTH", ("cs_hiz_from_depth",),
                [
                    {"binding": 0, "visibility": SS.COMPUTE, "texture": {"sample_type": "depth", "view_dimension": "2d"}},
                    {"binding": 1, "visibility": SS.COMPUTE, "storage_texture": {"access": "write-only", "format": "r32float", "view_dimension": "2d"}},
                ],
            )
            self._cp_hiz_depth = p_hd["cs_hiz_from_depth"]
            self._bgl_hiz_mip, p_hm = self._make_cp(
                "HIZ_MIP", ("cs_hiz_mip",),
                [
                    {"binding": 0, "visibility": SS.COMPUTE, "texture": {"sample_type": "unfilterable-float", "view_dimension": "2d"}},
                    {"binding": 1, "visibility": SS.COMPUTE, "storage_texture": {"access": "write-only", "format": "r32float", "view_dimension": "2d"}},
                ],
            )
            self._cp_hiz_mip = p_hm["cs_hiz_mip"]

    def _build_hiz_targets(self, w: int, h: int):
        dev = self.device
        V = self._views
        if self._hiz_tex is not None:
            try:
                self._hiz_tex.destroy()
            except Exception:
                pass
            self._hiz_tex = None
        self._hiz_mip_views = []
        self._hiz_bgs = []
        self._cull_hiz_bgs = {}
        if self.use_hiz:
            self._ensure_hiz_pipes()
            hiz_w, hiz_h = max(w // 2, 1), max(h // 2, 1)
            mips = max(hiz_w, hiz_h).bit_length()
            self._hiz_size = (hiz_w, hiz_h)
            self._hiz_mips = mips
            self._hiz_tex = dev.create_texture(
                size=(hiz_w, hiz_h, 1),
                mip_level_count=mips,
                format="r32float",
                usage=TU.TEXTURE_BINDING | TU.STORAGE_BINDING,
            )
            full_hiz_view = self._hiz_tex.create_view()
            self._hiz_mip_views = [
                self._hiz_tex.create_view(base_mip_level=m, mip_level_count=1)
                for m in range(mips)
            ]
            self._hiz_bgs = [
                dev.create_bind_group(
                    layout=self._bgl_hiz_depth,
                    entries=[
                        {"binding": 0, "resource": V["depth"]},
                        {"binding": 1, "resource": self._hiz_mip_views[0]},
                    ],
                )
            ]
            for m in range(1, mips):
                self._hiz_bgs.append(
                    dev.create_bind_group(
                        layout=self._bgl_hiz_mip,
                        entries=[
                            {"binding": 0, "resource": self._hiz_mip_views[m - 1]},
                            {"binding": 1, "resource": self._hiz_mip_views[m]},
                        ],
                    )
                )
            self._cull_hiz_bgs["p2"] = dev.create_bind_group(
                layout=self._bgl_cull_p2,
                entries=[
                    {"binding": 0, "resource": {"buffer": self.cull_u_buf}},
                    {"binding": 1, "resource": {"buffer": self.clusters_buf}},
                    {"binding": 2, "resource": {"buffer": self.p2_cands_buf}},
                    {"binding": 3, "resource": full_hiz_view},
                    {"binding": 4, "resource": {"buffer": self.ctrl_buf}},
                    {"binding": 5, "resource": {"buffer": self.vis_list_buf}},
                    {"binding": 6, "resource": {"buffer": self.lane_local_buf}},
                    {"binding": 7, "resource": {"buffer": self.job_sums_buf}},
                ],
            )
        else:
            # Tiny 1x1 dummy texture satisfies the unused Hi-Z binding in p1/trans without allocating a mip pyramid.
            self._hiz_size = (1, 1)
            self._hiz_mips = 1
            self._hiz_tex = dev.create_texture(size=(1, 1, 1), format="r32float", usage=TU.TEXTURE_BINDING)
            full_hiz_view = self._hiz_tex.create_view()
        self._cull_hiz_bgs["p1"] = dev.create_bind_group(
            layout=self._bgl_cull_p1,
            entries=[
                {"binding": 0, "resource": {"buffer": self.cull_u_buf}},
                {"binding": 1, "resource": {"buffer": self.clusters_buf}},
                {"binding": 2, "resource": {"buffer": self.op_jobs_buf}},
                {"binding": 3, "resource": full_hiz_view},
                {"binding": 4, "resource": {"buffer": self.ctrl_buf}},
                {"binding": 5, "resource": {"buffer": self.vis_list_buf}},
                {"binding": 6, "resource": {"buffer": self.p2_cands_buf}},
                {"binding": 7, "resource": {"buffer": self.lane_local_buf}},
                {"binding": 8, "resource": {"buffer": self.job_sums_buf}},
            ],
        )
        self._cull_hiz_bgs["trans"] = dev.create_bind_group(
            layout=self._bgl_cull_tr,
            entries=[
                {"binding": 0, "resource": {"buffer": self.cull_u_buf}},
                {"binding": 1, "resource": {"buffer": self.clusters_buf}},
                {"binding": 2, "resource": {"buffer": self.tr_jobs_buf}},
                {"binding": 3, "resource": full_hiz_view},
                {"binding": 4, "resource": {"buffer": self.ctrl_buf}},
                {"binding": 5, "resource": {"buffer": self.vis_list_buf}},
                {"binding": 6, "resource": {"buffer": self.lane_local_buf}},
                {"binding": 7, "resource": {"buffer": self.job_sums_buf}},
            ],
        )

    def _ensure_post_bg(self, name: str):
        bg = self._post_bgs.get(name)
        if bg is not None:
            return bg
        dev = self.device
        V = self._views
        rt = TU.RENDER_ATTACHMENT | TU.TEXTURE_BINDING | TU.COPY_SRC
        w, h = self.size
        if name in ("ssao", "blur", "comp", "fxaa"):
            self._ensure_slow_post_pipes()
            if "ao" not in self._targets:
                self._targets["ao"] = dev.create_texture(size=(w, h, 1), format="r8unorm", usage=rt)
                self._targets["blur"] = dev.create_texture(size=(w, h, 1), format="r8unorm", usage=rt)
                V["ao"] = self._targets["ao"].create_view()
                V["blur"] = self._targets["blur"].create_view()
            if name == "ssao":
                bg = dev.create_bind_group(layout=self._bgl_ssao, entries=[
                    {"binding": 0, "resource": {"buffer": self.kernel_buf}},
                    {"binding": 1, "resource": V["depth"]},
                    {"binding": 2, "resource": V["normal"]},
                    {"binding": 3, "resource": self._noise_view},
                ])
            elif name == "blur":
                bg = dev.create_bind_group(layout=self._bgl_blur, entries=[
                    {"binding": 0, "resource": V["ao"]},
                    {"binding": 1, "resource": self.samp_lin},
                ])
            elif name == "comp":
                bg = dev.create_bind_group(layout=self._bgl_comp, entries=[
                    {"binding": 0, "resource": V["color"]},
                    {"binding": 1, "resource": V["blur"]},
                    {"binding": 2, "resource": V["depth"]},
                    {"binding": 3, "resource": self.samp_lin},
                ])
            else:
                bg = dev.create_bind_group(layout=self._bgl_fxaa, entries=[
                    {"binding": 0, "resource": V["ldr"]},
                    {"binding": 1, "resource": self.samp_lin},
                ])
        elif name in ("ssao_h", "blur_h", "comp_h", "fxaa_f_hdr", "fxaa_f_ldr"):
            self._ensure_fast_post_pipes()
            if "ao_h" not in self._targets:
                hw, hh = max((w + 1) // 2, 1), max((h + 1) // 2, 1)
                self._targets["ao_h"] = dev.create_texture(size=(hw, hh, 1), format="r8unorm", usage=rt)
                self._targets["blur_h"] = dev.create_texture(size=(hw, hh, 1), format="r8unorm", usage=rt)
                V["ao_h"] = self._targets["ao_h"].create_view()
                V["blur_h"] = self._targets["blur_h"].create_view()
            if name == "ssao_h":
                bg = dev.create_bind_group(layout=self._bgl_ssao_h, entries=[
                    {"binding": 0, "resource": {"buffer": self.kernel_buf}},
                    {"binding": 1, "resource": V["depth"]},
                    {"binding": 2, "resource": V["normal"]},
                    {"binding": 3, "resource": self._noise_view},
                ])
            elif name == "blur_h":
                bg = dev.create_bind_group(layout=self._bgl_blur_h, entries=[
                    {"binding": 0, "resource": V["ao_h"]},
                    {"binding": 1, "resource": self.samp_lin},
                ])
            elif name == "comp_h":
                bg = dev.create_bind_group(layout=self._bgl_comp, entries=[
                    {"binding": 0, "resource": V["color"]},
                    {"binding": 1, "resource": V["blur_h"]},
                    {"binding": 2, "resource": V["depth"]},
                    {"binding": 3, "resource": self.samp_lin},
                ])
            elif name == "fxaa_f_hdr":
                bg = dev.create_bind_group(layout=self._bgl_fxaa_f, entries=[
                    {"binding": 0, "resource": V["hdr"]},
                    {"binding": 1, "resource": self.samp_lin},
                ])
            else:
                bg = dev.create_bind_group(layout=self._bgl_fxaa_f, entries=[
                    {"binding": 0, "resource": V["ldr"]},
                    {"binding": 1, "resource": self.samp_lin},
                ])
        elif name == "final":
            self._ensure_pipe_final()
            bg = dev.create_bind_group(layout=self._bgl_final, entries=[
                {"binding": 0, "resource": V["hdr"]},
                {"binding": 1, "resource": V["mask"]},
                {"binding": 2, "resource": V["mask_depth"]},
                {"binding": 3, "resource": V["depth"]},
                {"binding": 4, "resource": V["id"]},
            ])
        self._post_bgs[name] = bg
        return bg

    # ------------------------------------------------------------------ targets
    def resize(self, w: int, h: int):
        w, h = max(int(w), 2), max(int(h), 2)
        if (w, h) == self.size:
            return
        self.frame_ok = False
        self._prev_hiz_valid = False
        self._release_targets()
        dev = self.device
        rt = TU.RENDER_ATTACHMENT | TU.TEXTURE_BINDING | TU.COPY_SRC
        hw, hh = max((w + 1) // 2, 1), max((h + 1) // 2, 1)
        self._targets = {
            "color": dev.create_texture(size=(w, h, 1), format="rgb10a2unorm", usage=rt),
            "normal": dev.create_texture(size=(w, h, 1), format="rgb10a2unorm", usage=rt),
            "id": dev.create_texture(size=(w, h, 1), format=self._id_fmt, usage=rt),
            "depth": dev.create_texture(size=(w, h, 1), format="depth32float", usage=rt),
            "mask": dev.create_texture(size=(w, h, 1), format="r8unorm", usage=rt),
            "mask_depth": dev.create_texture(size=(w, h, 1), format="depth32float", usage=rt),
            "hdr": dev.create_texture(size=(w, h, 1), format="rgba8unorm", usage=rt),
            "ldr": dev.create_texture(size=(w, h, 1), format="rgba8unorm", usage=rt),
        }
        if self.fast_post and self.gpu_driven:
            self._targets["ao_h"] = dev.create_texture(size=(hw, hh, 1), format="r8unorm", usage=rt)
            self._targets["blur_h"] = dev.create_texture(size=(hw, hh, 1), format="r8unorm", usage=rt)
        else:
            self._targets["ao"] = dev.create_texture(size=(w, h, 1), format="r8unorm", usage=rt)
            self._targets["blur"] = dev.create_texture(size=(w, h, 1), format="r8unorm", usage=rt)
        self._views = {k: t.create_view() for k, t in self._targets.items()}
        self._noise_view = self.noise_tex.create_view()
        self._post_bgs = {}
        self.size = (w, h)
        if self.gpu_driven:
            self._build_hiz_targets(w, h)

    def _release_targets(self):
        for t in self._targets.values():
            try:
                t.destroy()
            except Exception:
                pass
        if self._hiz_tex is not None:
            try:
                self._hiz_tex.destroy()
            except Exception:
                pass
            self._hiz_tex = None
        self._targets.clear()
        self._views.clear()
        self._post_bgs.clear()
        self._hiz_mip_views = []
        self._hiz_bgs = []
        self._cull_hiz_bgs = {}

    def _projected_body_rects(self, vp_gl: np.ndarray, w: int, h: int):
        """Return (use_scissor, comp_rect, fxaa_rect) in top-left pixel coords from the 8 scene_bbox corners."""
        p = self._scene_corners @ vp_gl.T
        tol = 1e-4 * (np.abs(vp_gl) @ self._scene_extent) + 1e-12
        pw = p[:, 3:] - tol[3]
        if not (np.abs(p[:, :3]) + tol[:3] < pw).all():
            return False, (0, 0, w, h), (0, 0, w, h)
        xy = p[:, :2] / p[:, 3:]
        margin = (tol[:2] + tol[3]) / pw
        lo = (xy - margin).min(axis=0)
        hi = (xy + margin).max(axis=0)
        # Convert GL NDC [-1, 1] -> top-left pixels
        x0 = int((lo[0] + 1.0) * 0.5 * w)
        x1 = int((hi[0] + 1.0) * 0.5 * w) + 1
        y0 = int((1.0 - hi[1]) * 0.5 * h)
        y1 = int((1.0 - lo[1]) * 0.5 * h) + 1
        # Padded rects: comp_rect has +12px margin (FXAA 4px reach + 3px outline + safety), fxaa_rect +4px
        cx0, cy0 = max(x0 - 12, 0), max(y0 - 12, 0)
        cx1, cy1 = min(x1 + 12, w), min(y1 + 12, h)
        if (cx1 - cx0) * (cy1 - cy0) >= 0.75 * w * h:
            return False, (0, 0, w, h), (0, 0, w, h)
        fx0, fy0 = max(x0 - 4, 0), max(y0 - 4, 0)
        fx1, fy1 = min(x1 + 4, w), min(y1 + 4, h)
        return True, (cx0, cy0, cx1, cy1), (fx0, fy0, fx1, fy1)

    def _pack_cull_uniforms(self, vp_wgpu, prev_vp_wgpu, proj_gl, eye, camera, settings, clip, has_selection):
        w, h = self.size
        frustum = _frustum_planes_wgpu(vp_wgpu)
        planes, on = clip[0], clip[1]
        clip_mode = int(clip[2]) if len(clip) > 2 else 0
        inv_focal_px = 2.0 / max(abs(float(proj_gl[1, 1])) * h, 1e-6)
        near = float(camera.near_far()[0])
        flags = (
            (1 if self.use_hiz else 0)
            | (2 if self.use_cone else 0)
            | (4 if self.use_lod else 0)
            | (8 if has_selection else 0)
        )
        head = (
            np.asarray(vp_wgpu, dtype=np.float32).T.tobytes()
            + np.asarray(prev_vp_wgpu, dtype=np.float32).T.tobytes()
            + frustum.tobytes()
        )
        tail = struct.pack(
            "<4f4f4f4i4f4f4I4I4f",
            *(float(x) for x in planes[0]),
            *(float(x) for x in planes[1]),
            *(float(x) for x in planes[2]),
            int(on[0]), int(on[1]), int(on[2]), clip_mode,
            float(eye[0]), float(eye[1]), float(eye[2]), float(inv_focal_px),
            float(self.err_px_opaque), float(self.err_px_ghost), float(near),
            1.0 if (self._prev_hiz_valid and self.use_hiz) else 0.0,
            int(self._hiz_size[0]), int(self._hiz_size[1]), int(self._hiz_mips), int(self.n_structures),
            int(self._max_cidx_tris), int(self._max_vis), int(MAX_JOBS), int(flags),
            float(settings.get("ghost_alpha", 0.1)), float(self.err_px_trans), 0.0, 0.0,
        )
        blob = head + tail
        assert len(blob) == CULL_UNIFORM_BYTES, f"expected {CULL_UNIFORM_BYTES}, got {len(blob)}"
        return blob

    def _encode_hiz_build(self, enc, ts_writes, label: str):
        hw, hh = self._hiz_size
        # Mip 0 from depth
        cp = enc.begin_compute_pass(timestamp_writes=ts_writes(label))
        cp.set_pipeline(self._cp_hiz_depth)
        cp.set_bind_group(0, self._hiz_bgs[0])
        cp.dispatch_workgroups((hw + 7) // 8, (hh + 7) // 8, 1)
        cp.end()
        mw, mh = hw, hh
        for m in range(1, self._hiz_mips):
            mw, mh = max(mw // 2, 1), max(mh // 2, 1)
            cp = enc.begin_compute_pass(timestamp_writes=ts_writes(label))
            cp.set_pipeline(self._cp_hiz_mip)
            cp.set_bind_group(0, self._hiz_bgs[m])
            cp.dispatch_workgroups((mw + 7) // 8, (mh + 7) // 8, 1)
            cp.end()

    # ------------------------------------------------------------------ state
    def update_state(self, tex):
        arr = np.asarray(tex, dtype=np.float32)
        n = self.n_structures
        self._state_data[:n, 0:4] = arr[0, :n, 0:4]
        self._state_data[:n, 4:8] = arr[1, :n, 0:4]
        self._state_flags = np.asarray(arr[0, :n, 3], dtype=np.int32).copy()
        self._state_opacity = np.asarray(arr[1, :n, 0], dtype=np.float32).copy()
        self._state_version += 1
        self.queue.write_buffer(self.state_buf, 0, np.ascontiguousarray(self._state_data))

    @staticmethod
    def _rgb(settings, key, default):
        c = QColor(settings.get(key, default))
        return (c.redF(), c.greenF(), c.blueF())

    def _pack_frame_slot(self, buf, offset, vp_wgpu, inv_vp, proj_wgpu, inv_proj, view, eye, key, fill,
                         settings, clip, hover_id, has_selection, pass_id, ao_radius, body_rect, slice_ndc=None):
        """``slice_ndc``: the slice-only view's plane in GL normalised device coordinates (Renderer._draw_caps)."""
        w, h = self.size
        dark = settings.get("dark_background", True)
        top, bot = BACKGROUND_DARK if dark else BACKGROUND_LIGHT
        if settings.get("custom_background"):
            top = self._rgb(settings, "bg_top", "#1d2127")
            bot = self._rgb(settings, "bg_bottom", "#090a0d")
        spot = self._rgb(settings, "bg_spot", "#303539")
        sel_disp = self._rgb(settings, "selection_color", "#4dc7ff")
        hov_disp = self._rgb(settings, "hover_color", "#ffd966")
        sel_lin = tuple(float(x) for x in srgb_to_linear(sel_disp))
        hov_lin = tuple(float(x) for x in srgb_to_linear(hov_disp))
        show_hover = hover_id >= 0 and settings.get("hover_outline", True)
        planes, on = clip[0], clip[1]
        clip_mode = int(clip[2]) if len(clip) > 2 else 0

        # Pack matrices in column-major order (.T) for WGSL mat4x4<f32>
        mats_bytes = (
            np.asarray(vp_wgpu, dtype=np.float32).T.tobytes()
            + np.asarray(inv_vp, dtype=np.float32).T.tobytes()
            + np.asarray(proj_wgpu, dtype=np.float32).T.tobytes()
            + np.asarray(inv_proj, dtype=np.float32).T.tobytes()
        )
        v3 = np.asarray(view[:3, :3], dtype=np.float32)
        rest = struct.pack(
            "<"
            "4f4f4f"   # view3 rows 0..2
            "4f4f4f"   # eye_ghost, light_key_crow, light_fill_pass
            "4f4f"     # sel_lin_ao, hover_lin_rad
            "4f4f4f"   # clip0..2
            "4i"       # clip_info
            "4f4f4f"   # bg_top_spot, bg_bot_ao, bg_spot_fxaa
            "4f4f"     # sel_disp_hid, hover_disp_hsel
            "4f4f"     # screen, body_rect
            "4i"       # cap_info
            "4f",      # slice_ndc_plane
            float(v3[0, 0]), float(v3[0, 1]), float(v3[0, 2]), 0.0,
            float(v3[1, 0]), float(v3[1, 1]), float(v3[1, 2]), 0.0,
            float(v3[2, 0]), float(v3[2, 1]), float(v3[2, 2]), 0.0,
            float(eye[0]), float(eye[1]), float(eye[2]), float(settings.get("ghost_alpha", 0.1)),
            float(key[0]), float(key[1]), float(key[2]), 1.0 if settings.get("color_mode") == 1 else 0.0,
            float(fill[0]), float(fill[1]), float(fill[2]), float(pass_id),
            sel_lin[0], sel_lin[1], sel_lin[2], float(settings.get("ssao_strength", 1.0)),
            hov_lin[0], hov_lin[1], hov_lin[2], float(ao_radius),
            *(float(x) for x in planes[0]),
            *(float(x) for x in planes[1]),
            *(float(x) for x in planes[2]),
            int(on[0]), int(on[1]), int(on[2]), clip_mode,
            float(top[0]), float(top[1]), float(top[2]), float(settings.get("bg_spot_strength", 0.0)),
            float(bot[0]), float(bot[1]), float(bot[2]), 1.0 if settings.get("ssao", True) else 0.0,
            float(spot[0]), float(spot[1]), float(spot[2]), 1.0 if settings.get("fxaa", True) else 0.0,
            float(sel_disp[0]), float(sel_disp[1]), float(sel_disp[2]), float(hover_id + 1) if show_hover else 0.0,
            float(hov_disp[0]), float(hov_disp[1]), float(hov_disp[2]), 1.0 if has_selection else 0.0,
            float(w), float(h), 1.0 / w, 1.0 / h,
            float(body_rect[0]), float(body_rect[1]), float(body_rect[2]), float(body_rect[3]),
            0, 0, 0 if slice_ndc is None else 1, 0,
            *((0.0, 0.0, 1.0, 0.0) if slice_ndc is None else (float(x) for x in slice_ndc)),
        )
        blob = mats_bytes + rest
        assert len(blob) == FRAME_BYTES, f"expected {FRAME_BYTES}, got {len(blob)}"
        buf[offset : offset + FRAME_BYTES] = blob

    # ------------------------------------------------------------------ render
    def render(self, target_tex, camera, settings, clip, hover_id=-1, has_selection=False, radiology_slice=False):
        self.frame_ok = False
        w, h = self.size
        if w < 2 or h < 2:
            return
        aspect = w / h
        view = camera.view()
        proj_gl = camera.proj(aspect)
        vp_gl = np.asarray(proj_gl @ view, dtype=np.float32).astype(np.float64)
        self.last_vp = vp_gl
        self.last_proj = proj_gl
        eye = camera.eye()
        self.last_eye = np.asarray(eye, dtype=np.float64).copy()
        self.last_slice_plane = None
        slice_only = bool(radiology_slice) and sum(bool(x) for x in clip[1]) == 1
        slice_ndc = None
        if slice_only:
            # As Renderer.render: a section has no retained side, so the plane is turned to put the eye on its removed
            # side. Only the cut faces are drawn, and selections get no outline.
            planes = list(clip[0])
            index = next(i for i, x in enumerate(clip[1]) if x)
            plane = np.asarray(planes[index], dtype=np.float64)
            if float(plane[:3] @ eye + plane[3]) >= 0.0:
                plane = -plane
            planes[index] = tuple(plane)
            self.last_slice_plane = plane.copy()
            clip = (planes, clip[1], 0)
            has_selection = False
            slice_ndc = np.linalg.inv(vp_gl).T @ plane
            slice_ndc /= max(float(np.max(np.abs(slice_ndc))), 1e-12)

        proj_wgpu = GL_TO_WGPU_Z @ proj_gl
        vp_wgpu = GL_TO_WGPU_Z @ vp_gl
        inv_vp = np.linalg.inv(vp_wgpu)
        inv_proj = np.linalg.inv(proj_wgpu)

        right, up, back = camera.basis()
        key = _normalize(-right * 0.55 + up * 0.75 + back * 0.80)
        fill = _normalize(right * 0.80 - up * 0.20 + back * 0.45)
        ao_radius = float(np.clip(camera.distance * 0.035, 0.0015, 0.06))

        on = tuple(int(x) for x in clip[1])
        any_clip = any(on)
        gd = self.gpu_driven
        fast = self.fast_post and gd
        show_hover = hover_id >= 0 and settings.get("hover_outline", True)

        runs_op = runs_tr = runs_mk = None
        if gd:
            use_scissor, comp_rect, fxaa_rect = self._projected_body_rects(vp_gl, w, h)
            if not slice_only:
                self.queue.write_buffer(self.cull_u_buf, 0, self._pack_cull_uniforms(
                    vp_wgpu, self._prev_vp_wgpu, proj_gl, eye, camera, settings, clip, has_selection))
        elif slice_only:
            use_scissor, comp_rect, fxaa_rect = False, (0, 0, w, h), (0, 0, w, h)
        else:
            # CPU pass lists via DrawRanges
            ghost = np.float32(settings.get("ghost_alpha", 0.1))
            planes = np.asarray(clip[0], dtype=np.float32)
            clip_mode = int(clip[2]) if len(clip) > 2 else 0
            section = (planes, on, clip_mode) if any_clip else None
            body_rect = (0, 0, w, h)
            if self.ranges is not None and self.use_ranges and self._state_version > 0:
                bounds = self.ranges.projected_bounds(vp_gl)
                view_arg = None if bounds is not None else vp_gl
                masks = self.ranges.passes(self._state_flags, self._state_opacity, ghost, view_arg, section)
                runs_op = self.ranges.runs(masks[0])
                runs_tr = self.ranges.runs(masks[1])
                runs_mk = self.ranges.runs(masks[2]) if has_selection else (np.empty(0, np.int64), np.empty(0, np.int64))
                ao_reg = self.ranges.ao_region(bounds, (w, h))
                if ao_reg is not None:
                    # ao_region is GL bottom-up (x, y_gl, rw, rh); convert to top-left!
                    rx, ry_gl, rw, rh = ao_reg
                    ry_top = h - (ry_gl + rh)
                    body_rect = (rx, ry_top, rx + rw, ry_top + rh)
            else:
                all_f = np.array([0], dtype=np.int64)
                all_c = np.array([self.index_count], dtype=np.int64)
                runs_op = runs_tr = (all_f, all_c)
                runs_mk = (all_f, all_c) if has_selection else (np.empty(0, np.int64), np.empty(0, np.int64))
            rx0, ry0, rx1, ry1 = body_rect
            use_scissor = (rx1 - rx0) * (ry1 - ry0) < 0.75 * w * h
            comp_rect = fxaa_rect = body_rect

        for slot, pass_id in ((0, 0), (1, 1), (2, 2)):
            self._pack_frame_slot(
                self._frame_staging, slot * FRAME_STRIDE,
                vp_wgpu, inv_vp, proj_wgpu, inv_proj, view, eye, key, fill,
                settings, clip, hover_id, has_selection, pass_id, ao_radius, fxaa_rect, slice_ndc,
            )
        self.queue.write_buffer(self.frame_buf, 0, bytes(self._frame_staging))

        enc = self.device.create_command_encoder()
        ts_labels = []

        def ts_writes(name):
            if not self.profile or len(ts_labels) * 2 + 2 > self._ts_max:
                return None
            idx = len(ts_labels) * 2
            ts_labels.append(name)
            return {
                "query_set": self._ts_qs,
                "beginning_of_pass_write_index": idx,
                "end_of_pass_write_index": idx + 1,
            }

        V = self._views
        target_view = target_tex.create_view()

        # 1-2. Opaque (+ selection mask) geometry; the slice-only view draws its cut faces instead
        if slice_only:
            if self._slice is None:
                from .atlas_slice import AtlasSlice
                self._slice = AtlasSlice(self)
            self._slice.encode(enc, ts_writes, vp_gl, self.last_slice_plane, self._state_flags)
        elif gd:
            self._encode_gpu_geometry(enc, ts_writes, any_clip, has_selection)
        else:
            rp = self._begin_opaque(enc, ts_writes, any_clip, self.ibo, clear=True)
            for f, c in zip(runs_op[0].tolist(), runs_op[1].tolist()):
                rp.draw_indexed(c, 1, f, 0, 0)
            rp.end()
            if has_selection:
                rp = self._begin_mask(enc, ts_writes, self.ibo)
                for f, c in zip(runs_mk[0].tolist(), runs_mk[1].tolist()):
                    rp.draw_indexed(c, 1, f, 0, 0)
                rp.end()

        # 3. SSAO + blur, scissored to the body's screen rect like OpenGL (half resolution on the fast path)
        rx0, ry0, rx1, ry1 = comp_rect
        if settings.get("ssao", True):
            if fast:
                bg_ssao = self._ensure_post_bg("ssao_h")
                bg_blur = self._ensure_post_bg("blur_h")
                hw, hh = self._targets["ao_h"].size[:2]
                hx0, hy0 = rx0 // 2, ry0 // 2
                hx1, hy1 = min((rx1 + 1) // 2, hw), min((ry1 + 1) // 2, hh)
                ao_passes = (("ssao", "ao_h", self._pipe_ssao_h, bg_ssao), ("blur", "blur_h", self._pipe_blur_h, bg_blur))
                sc = (hx0, hy0, max(hx1 - hx0, 1), max(hy1 - hy0, 1))
            else:
                bg_ssao = self._ensure_post_bg("ssao")
                bg_blur = self._ensure_post_bg("blur")
                ao_passes = (("ssao", "ao", self._pipe_ssao, bg_ssao), ("blur", "blur", self._pipe_blur, bg_blur))
                sc = (rx0, ry0, max(rx1 - rx0, 1), max(ry1 - ry0, 1))
            for label, tgt, pipe, bg in ao_passes:
                rp = enc.begin_render_pass(
                    color_attachments=[{"view": V[tgt], "clear_value": (1, 1, 1, 1), "load_op": "clear", "store_op": "store"}],
                    timestamp_writes=ts_writes(label),
                )
                if use_scissor:
                    rp.set_scissor_rect(*sc)
                rp.set_pipeline(pipe)
                rp.set_bind_group(0, self._bg_frame0)
                rp.set_bind_group(1, bg)
                rp.draw(3)
                rp.end()

        # 4. Composite -> hdr (fast path: body rect only; the fused FXAA pass paints the background outside it)
        comp_bg = self._ensure_post_bg("comp_h" if fast else "comp")
        rp = enc.begin_render_pass(
            color_attachments=[{"view": V["hdr"], "clear_value": (0, 0, 0, 1), "load_op": "clear", "store_op": "store"}],
            timestamp_writes=ts_writes("composite"),
        )
        if fast and use_scissor:
            rp.set_scissor_rect(rx0, ry0, max(rx1 - rx0, 1), max(ry1 - ry0, 1))
        rp.set_pipeline(self._pipe_comp)
        rp.set_bind_group(0, self._bg_frame0)
        rp.set_bind_group(1, comp_bg)
        rp.draw(3)
        rp.end()

        # 5. Transparent / ghosted geometry blended onto hdr, depth-tested against opaque depth
        tr_tris = 0
        if slice_only:
            pass
        elif gd:
            rp = self._begin_trans(enc, ts_writes, any_clip, self.cidx_buf)
            rp.draw_indexed_indirect(self.args_buf, 176)
            rp.end()
        else:
            tr_tris = int(runs_tr[1].sum()) // 3
            if tr_tris > 0:
                rp = self._begin_trans(enc, ts_writes, any_clip, self.ibo)
                for f, c in zip(runs_tr[0].tolist(), runs_tr[1].tolist()):
                    rp.draw_indexed(c, 1, f, 0, 0)
                rp.end()

        # 6. Final (outlines + luma) -> ldr. The fast path skips it when there is nothing to outline.
        fx_src = "hdr"
        if has_selection or show_hover or not fast:
            final_bg = self._ensure_post_bg("final")
            rp = enc.begin_render_pass(
                color_attachments=[{"view": V["ldr"], "clear_value": (0, 0, 0, 1), "load_op": "clear", "store_op": "store"}],
                timestamp_writes=ts_writes("final"),
            )
            rp.set_pipeline(self._pipe_final)
            rp.set_bind_group(0, self._bg_frame0)
            rp.set_bind_group(1, final_bg)
            rp.draw(3)
            rp.end()
            fx_src = "ldr"

        # 7. FXAA -> target
        fx_bg = self._ensure_post_bg("fxaa_f_" + fx_src if fast else "fxaa")
        rp = enc.begin_render_pass(
            color_attachments=[{"view": target_view, "clear_value": (0, 0, 0, 1), "load_op": "clear", "store_op": "store"}],
            timestamp_writes=ts_writes("fxaa"),
        )
        rp.set_pipeline(self._pipe_fxaa_f if fast else self._pipe_fxaa)
        rp.set_bind_group(0, self._bg_frame0)
        rp.set_bind_group(1, fx_bg)
        rp.draw(3)
        rp.end()

        read_ctrl = gd and self.profile and not slice_only
        if read_ctrl:
            enc.copy_buffer_to_buffer(self.ctrl_buf, 0, self.ctrl_read_buf, 0, CTRL_BYTES)
        if self.profile and ts_labels:
            n_q = len(ts_labels) * 2
            enc.resolve_query_set(self._ts_qs, 0, n_q, self._ts_buf, 0)
            enc.copy_buffer_to_buffer(self._ts_buf, 0, self._ts_read, 0, n_q * 8)

        self.queue.submit([enc.finish()])
        if slice_only:
            s = self._slice.last_stats
            self.last_stats = {"opaque": (s["tris"], s["parts"]), "transparent": (0, 0), "slice": s}
            self._prev_hiz_valid = False
        elif gd:
            self._prev_vp_wgpu = vp_wgpu
            self._prev_hiz_valid = self.use_hiz
            if read_ctrl:
                c = self._read_ctrl()
                self.last_cull_counts = c
                self.last_stats = {
                    "opaque": (c["p1_tris"] + c["p2_tris"], c["p1_vis"] + c["p2_vis"]),
                    "transparent": (c["tr_tris"], c["tr_vis"]),
                }
        else:
            self.last_stats = {
                "opaque": (int(runs_op[1].sum()) // 3, len(runs_op[0])),
                "transparent": (tr_tris, len(runs_tr[0])),
            }
        self.frame_ok = True

        if self.profile and ts_labels:
            self._read_timestamps(ts_labels)

    def _begin_opaque(self, enc, ts_writes, any_clip, index_buf, clear, label="opaque"):
        V = self._views
        load = "clear" if clear else "load"
        rp = enc.begin_render_pass(
            color_attachments=[
                {"view": V["color"], "clear_value": (0, 0, 0, 0), "load_op": load, "store_op": "store"},
                {"view": V["normal"], "clear_value": (0, 0, 0, 0), "load_op": load, "store_op": "store"},
                {"view": V["id"], "clear_value": (0, 0, 0, 0), "load_op": load, "store_op": "store"},
            ],
            depth_stencil_attachment={
                "view": V["depth"], "depth_clear_value": 1.0, "depth_load_op": load, "depth_store_op": "store",
            },
            timestamp_writes=ts_writes(label),
        )
        rp.set_pipeline(self._ensure_pipe_opaque() if any_clip else self._pipe_opaque_noclip)
        rp.set_bind_group(0, self._bg_geom[0])
        rp.set_vertex_buffer(0, self.vbo)
        rp.set_index_buffer(index_buf, "uint32")
        return rp

    def _begin_mask(self, enc, ts_writes, index_buf):
        V = self._views
        rp = enc.begin_render_pass(
            color_attachments=[{"view": V["mask"], "clear_value": (0, 0, 0, 0), "load_op": "clear", "store_op": "store"}],
            depth_stencil_attachment={"view": V["mask_depth"], "depth_clear_value": 1.0, "depth_load_op": "clear", "depth_store_op": "store"},
            timestamp_writes=ts_writes("mask"),
        )
        rp.set_pipeline(self._ensure_pipe_mask())
        rp.set_bind_group(0, self._bg_geom[2])
        rp.set_vertex_buffer(0, self.vbo)
        rp.set_index_buffer(index_buf, "uint32")
        return rp

    def _begin_trans(self, enc, ts_writes, any_clip, index_buf):
        rp = enc.begin_render_pass(
            color_attachments=[{"view": self._views["hdr"], "load_op": "load", "store_op": "store"}],
            depth_stencil_attachment={"view": self._views["depth"], "depth_read_only": True},
            timestamp_writes=ts_writes("transparent"),
        )
        rp.set_pipeline(self._ensure_pipe_trans() if any_clip else self._pipe_trans_noclip)
        rp.set_bind_group(0, self._bg_geom[1])
        rp.set_vertex_buffer(0, self.vbo)
        rp.set_index_buffer(index_buf, "uint32")
        return rp

    def _encode_gpu_geometry(self, enc, ts_writes, any_clip, has_selection):
        """GPU LOD select + cull, opaque in two Hi-Z phases, selection mask; leaves the transparent triangle
        list gathered in cidx_buf with its draw args at args_buf[176]."""
        args = self.args_buf

        def dispatch(label, pipe, bg, indirect_offset=None):
            cp = enc.begin_compute_pass(timestamp_writes=ts_writes(label))
            cp.set_pipeline(pipe)
            cp.set_bind_group(0, bg)
            if indirect_offset is None:
                cp.dispatch_workgroups(1, 1, 1)
            else:
                cp.dispatch_workgroups_indirect(args, indirect_offset)
            cp.end()

        def publish_args():
            enc.copy_buffer_to_buffer(self.ctrl_buf, 0, args, 0, ARGS_BYTES)

        if self.use_hiz and "p2" not in self._cull_hiz_bgs:
            self._build_hiz_targets(*self.size)
        enc.clear_buffer(self.ctrl_buf, 0, CTRL_BYTES)
        dispatch("cull", self._cp_select, self._bg_select)
        publish_args()
        # Phase 1: clusters visible against last frame's depth pyramid (all of them when there is none)
        bg_p1 = self._cull_hiz_bgs["p1"]
        dispatch("cull", self._cp_cull_p1, bg_p1, 0)
        dispatch("cull", self._cp_scan, self._bg_scan[0])
        publish_args()
        dispatch("cull", self._cp_scatter_p1, bg_p1, 0)
        dispatch("gather", self._cp_gather, self._bg_gather[0], 48)
        rp = self._begin_opaque(enc, ts_writes, any_clip, self.cidx_buf, clear=True, label="opaque_p1")
        rp.draw_indexed_indirect(args, 64)
        rp.end()
        if self.use_hiz:
            # Phase 2: clusters phase 1 rejected, retested against this frame's phase-1 depth
            self._encode_hiz_build(enc, ts_writes, "hiz")
            bg_p2 = self._cull_hiz_bgs["p2"]
            dispatch("cull", self._cp_cull_p2, bg_p2, 96)
            dispatch("cull", self._cp_scan, self._bg_scan[1])
            publish_args()
            dispatch("cull", self._cp_scatter_p2, bg_p2, 96)
            dispatch("gather", self._cp_gather, self._bg_gather[1], 112)
            rp = self._begin_opaque(enc, ts_writes, any_clip, self.cidx_buf, clear=False, label="opaque_p2")
            rp.draw_indexed_indirect(args, 128)
            rp.end()
        if has_selection:
            self._ensure_cull_mask()
            dispatch("cull", self._cp_cull_mk, self._bg_cull_mask, 32)
            dispatch("cull", self._cp_fin_mk, self._bg_cull_mask)
            publish_args()
            dispatch("gather", self._cp_gather, self._bg_gather[3], 208)
            rp = self._begin_mask(enc, ts_writes, self.cidx_buf)
            rp.draw_indexed_indirect(args, 224)
            rp.end()
        if self.use_hiz:
            # Final pyramid: occludes transparent clusters now and seeds next frame's phase 1
            self._encode_hiz_build(enc, ts_writes, "hiz")
        bg_tr = self._cull_hiz_bgs["trans"]
        dispatch("cull", self._cp_cull_tr, bg_tr, 16)
        dispatch("cull", self._cp_scan, self._bg_scan[2])
        publish_args()
        dispatch("cull", self._cp_scatter_tr, bg_tr, 16)
        dispatch("gather", self._cp_gather, self._bg_gather[2], 160)

    _CTRL_COUNTERS = ("op_jobs", "tr_jobs", "mk_jobs", "p1_vis", "p1_tris", "p2_cand", "p2_vis", "p2_tris",
                      "tr_vis", "tr_tris", "mk_vis", "mk_tris", "overflow")

    def _read_ctrl(self) -> dict:
        self.ctrl_read_buf.map_sync("READ")
        try:
            raw = np.frombuffer(self.ctrl_read_buf.read_mapped(256, 4 * len(self._CTRL_COUNTERS), copy=True), dtype=np.uint32)
        finally:
            self.ctrl_read_buf.unmap()
        return {k: int(v) for k, v in zip(self._CTRL_COUNTERS, raw)}

    def _read_timestamps(self, labels):
        n_q = len(labels) * 2
        self._ts_read.map_sync("READ")
        try:
            raw = np.frombuffer(self._ts_read.read_mapped(0, n_q * 8, copy=True), dtype=np.uint64)
        finally:
            self._ts_read.unmap()
        ms = {}
        for i, name in enumerate(labels):
            t0, t1 = int(raw[2 * i]), int(raw[2 * i + 1])
            ms[name] = ms.get(name, 0.0) + max(0, t1 - t0) * self._ts_period_ns / 1e6
        ms = {k: round(v, 4) for k, v in ms.items()}
        ms["gpu_span"] = round(max(0, int(raw[n_q - 1]) - int(raw[0])) * self._ts_period_ns / 1e6, 4)
        self.last_pass_ms = ms

    # ------------------------------------------------------------------ readbacks & picking
    def read_texture_rgba(self, tex) -> np.ndarray:
        """Read an rgba8unorm texture to a (H, W, 4) uint8 numpy array (top-left origin)."""
        w, h = tex.size[0], tex.size[1]
        stride = (w * 4 + 255) & ~255
        buf = self.device.create_buffer(size=stride * h, usage=BU.COPY_DST | BU.MAP_READ)
        enc = self.device.create_command_encoder()
        enc.copy_texture_to_buffer({"texture": tex}, {"buffer": buf, "bytes_per_row": stride, "rows_per_image": h}, (w, h, 1))
        self.queue.submit([enc.finish()])
        buf.map_sync("READ")
        try:
            raw = np.frombuffer(buf.read_mapped(copy=True), dtype=np.uint8).reshape(h, stride)
            out = raw[:, : w * 4].reshape(h, w, 4).copy()
        finally:
            buf.unmap()
            buf.destroy()
        return out

    def read_id_image(self, step: int = 1):
        """Return (H//step, W//step) int32 structure id+1 in GL bottom-up row order (matching app/renderer.py)."""
        if not self.frame_ok or "id" not in self._targets:
            return None
        w, h = self.size
        bpp = self._id_bpp
        stride = (w * bpp + 255) & ~255
        buf = self.device.create_buffer(size=stride * h, usage=BU.COPY_DST | BU.MAP_READ)
        enc = self.device.create_command_encoder()
        enc.copy_texture_to_buffer({"texture": self._targets["id"]}, {"buffer": buf, "bytes_per_row": stride, "rows_per_image": h}, (w, h, 1))
        self.queue.submit([enc.finish()])
        buf.map_sync("READ")
        try:
            raw = np.frombuffer(buf.read_mapped(copy=True), dtype=self._id_dtype).reshape(h, stride // bpp)[:, :w].copy()
        finally:
            buf.unmap()
            buf.destroy()
        # Convert top-down texture to GL bottom-up row order
        ids = raw[::-1][::step, ::step].astype(np.int32)
        ids[(ids < 1) | (ids > self.ds.n)] = 0
        return ids

    def _probe(self, points):
        """(ids, depths) of the last frame at GL pixels [(x, y), ...] (rows bottom-up): structure id + 1 (0 = none or
        outside the frame) and depth (NaN outside), read in one dispatch and one small readback."""
        pts = np.asarray(points, dtype=np.int64).reshape(-1, 2)
        n = len(pts)
        if not self.frame_ok or not n:
            return np.zeros(n, dtype=np.int64), np.full(n, np.nan, dtype=np.float32)
        w, h = self.size
        top = np.empty((n, 2), dtype=np.int32)
        top[:, 0] = np.clip(pts[:, 0], -1, w)
        top[:, 1] = np.clip(h - 1 - pts[:, 1], -1, h)
        dev = self.device
        pts_buf = dev.create_buffer_with_data(data=top, usage=BU.STORAGE)
        out_buf = dev.create_buffer(size=n * 8, usage=BU.STORAGE | BU.COPY_SRC)
        read_buf = dev.create_buffer(size=n * 8, usage=BU.COPY_DST | BU.MAP_READ)
        try:
            bg = dev.create_bind_group(layout=self._bgl_probe, entries=[
                {"binding": 0, "resource": self._views["id"]},
                {"binding": 1, "resource": self._views["depth"]},
                {"binding": 2, "resource": {"buffer": pts_buf}},
                {"binding": 3, "resource": {"buffer": out_buf}},
            ])
            enc = dev.create_command_encoder()
            cp = enc.begin_compute_pass()
            cp.set_pipeline(self._pipe_probe)
            cp.set_bind_group(0, bg)
            cp.dispatch_workgroups((n + 63) // 64)
            cp.end()
            enc.copy_buffer_to_buffer(out_buf, 0, read_buf, 0, n * 8)
            self.queue.submit([enc.finish()])
            read_buf.map_sync("READ")
            raw = np.frombuffer(read_buf.read_mapped(copy=True), dtype=np.uint32).reshape(n, 2)
            read_buf.unmap()
        finally:
            for buf in (pts_buf, out_buf, read_buf):
                buf.destroy()
        return raw[:, 0].astype(np.int64), raw.view(np.float32)[:, 1].copy()

    def pick(self, x: int, y: int) -> int:
        return self.pick_many([(x, y)])[0]

    def pick_many(self, points):
        """Structure ids (-1 for none) at GL pixels, read back together."""
        ids, _ = self._probe(points)
        return [int(v) - 1 if 1 <= v <= self.ds.n else -1 for v in ids]

    def depths_at(self, points):
        """Depth buffer values at GL pixels [(x, y), ...], read back together (None outside the frame)."""
        _, depths = self._probe(points)
        return [float(d) if 0.0 <= d <= 1.0 else None for d in depths]

    def world_at(self, x: int, y: int):
        d = float(self._probe([(x, y)])[1][0])
        if not 0.0 <= d < 1.0:                       # also nothing drawn there, outside the frame or NaN
            return None
        w, h = self.size
        ndc = np.array([(x + 0.5) / w * 2.0 - 1.0, (y + 0.5) / h * 2.0 - 1.0, d * 2.0 - 1.0, 1.0])
        p = np.linalg.inv(self.last_vp) @ ndc
        point = p[:3] / p[3]
        if self.last_slice_plane is not None:
            # Renderer.world_at: every pixel drawn in the slice-only view lies on this plane, so the pixel ray meets it
            # exactly instead of carrying the depth buffer's quantisation
            plane = self.last_slice_plane
            ray = point - self.last_eye
            den = float(plane[:3] @ ray)
            if abs(den) < 1e-12:
                return None
            point = self.last_eye - float(plane[:3] @ self.last_eye + plane[3]) / den * ray
        return point

    def release(self):
        if self._released:
            return
        self._released = True
        self._release_targets()
        if self._slice is not None:
            self._slice.release()
            self._slice = None
        for attr in ("vbo", "ibo", "state_buf", "mat_buf", "frame_buf", "kernel_buf", "noise_tex",
                     "_ts_qs", "_ts_buf", "_ts_read", "structs_buf", "clusters_buf", "tri_u16_buf", "tri_u32_buf",
                     "cull_u_buf", "ctrl_buf", "args_buf", "ctrl_read_buf", "op_jobs_buf", "tr_jobs_buf", "mk_jobs_buf",
                     "lane_local_buf", "job_sums_buf", "vis_list_buf", "p2_cands_buf", "cidx_buf", "gmode_buf"):
            obj = getattr(self, attr, None)
            if obj is not None:
                try:
                    obj.destroy()
                except Exception:
                    pass
                setattr(self, attr, None)
