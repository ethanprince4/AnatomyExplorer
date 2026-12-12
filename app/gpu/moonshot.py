"""Moonshot ultra-lean Nanite + 1x VisBuf + Temporal AO/GI + Fused TAAU/Composite GPU renderer.

Lives alongside WgpuRenderer (app/gpu/renderer.py) without modifying cull*.py or wgsl/cull_*.wgsl.
Designed to sustain 240+ FPS (<= 4.16 ms) at 1920x1080 on Intel integrated graphics across all
40 microanatomy/organ models (from 700K-tri blood_cells to 44M-tri liver_lobule and 5,791-part
axillary_skin) while matching the visual look (>= 38 dB PSNR, crisp silhouettes/papillae, OIT/ghost,
selection/hover outlines, labels and picking).

Environment controls:
  ANATOMY_MOONSHOT       : auto (default) | off | on / 1. auto: models >= 50k triangles, no cut, auto culling, on Vulkan
                           (the only backend it is verified on); the still and the moving frames of each model take the
                           path the GPU timer finds faster (MoonshotEngine.take_frame). on: any eligible model, always.
  ANATOMY_MOONSHOT_AA    : msaa (default) | taau. msaa renders the visibility buffer with the classic path's MSAA sample
                           count at full size and resolves samples like the classic resolve (same picture, no history).
                           taau: 1-sample visibility at ANATOMY_MOONSHOT_SCALE + temporal upsampling (faster, but 33-38 dB
                           against classic on dense models and blurred while moving).
  ANATOMY_MOONSHOT_SCALE : taau only: internal linear render scale (default 0.75 -> 1440x810 TAAU to 1080p)
  ANATOMY_MOONSHOT_ERR   : Nanite screen-space error threshold in output pixels (default 0.5; at 1.5 open tube rims
                           show dark notches)
"""
from __future__ import annotations

import logging
import math
import os
import threading
import time
from concurrent import futures
from pathlib import Path

import numpy as np
import wgpu

from app.viewer.renderer import _frustum_planes
from . import drawtable as dtab
from . import nanite_cache, nanite_dag
from .oit import OitPass
from .shading_uniforms import FIELD_BY_NAME

log = logging.getLogger("anatomy.gpu.moonshot")
WGSL = Path(__file__).with_name("wgsl")
BU, TU, SS = wgpu.BufferUsage, wgpu.TextureUsage, wgpu.ShaderStage

GL_TO_WGPU_Z = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0.5, 0.5], [0, 0, 0, 1]], dtype=np.float64)
Y_FLIP = np.diag([1.0, -1.0, 1.0, 1.0])

# 8-phase Halton(2, 3) subpixel jitter in [-0.5, +0.5) (in internal pixel units).
_HALTON8 = np.array([
    (0.500000 - 0.5, 0.333333 - 0.5),
    (0.250000 - 0.5, 0.666667 - 0.5),
    (0.750000 - 0.5, 0.111111 - 0.5),
    (0.125000 - 0.5, 0.444444 - 0.5),
    (0.625000 - 0.5, 0.777778 - 0.5),
    (0.375000 - 0.5, 0.222222 - 0.5),
    (0.875000 - 0.5, 0.555556 - 0.5),
    (0.062500 - 0.5, 0.888889 - 0.5),
], dtype=np.float64)

# Standard 4x MSAA RGSS sample offsets for scale == 1.0 exact convergence.
_RGSS4 = np.array([
    (-0.125, -0.375),
    ( 0.375, -0.125),
    (-0.375,  0.125),
    ( 0.125,  0.375),
], dtype=np.float64)

MAX_VIS_CLUSTERS = 262143           # up to 16.8M visible triangles per frame: prim + 64 fits the 24 id bits (moonshot_vis.wgsl)
_MAX_ERR_BOOST = 8.0                # a visible list that still overflows at this LOD coarsening sends the model to classic
GRID_W = 32768
PART_FLOATS = 32                    # 128 B per PartState
LOOK_FLOATS = 20                    # 80 B per FastLook

# Byte offsets into ShadeU for extracting FastLook fields cleanly.
_OFF = {name: FIELD_BY_NAME[name].offset // 4 for name in (
    "u_base", "u_rough", "u_emis", "u_metal", "u_f0", "u_wrap", "u_highlight",
    "u_batched", "u_use_vcol", "u_detail_on", "u_flip", "u_stripe", "u_stripe_a",
    "u_detail", "u_highlight_col",
)}


_BUILD_LOCK = threading.Lock()
# RAM a DAG build adds per triangle: a base plus a share per worker thread (measured 60-79 B/tri on kidney_nephron, 72-130
# on pancreas and 186 on cardiac_muscle with 2-8 threads; ms_buildmem.py). A build must leave _BUILD_SPARE free.
_BUILD_B_PER_TRI = 60
_BUILD_B_PER_TRI_THREAD = 16
_BUILD_SPARE = 2 << 30
_STILL_FRAMES = 12      # still frames a view accumulates (jitter samples) before it counts as final
_PASSES = ("cull_ms", "vis1_ms", "hzb_ms", "cull2_ms", "vis2_ms", "aogi_ms", "cover_ms", "shade_ms", "oit_ms", "resolve_ms")  # timings
_OIT_PASS = _PASSES.index("oit_ms")
# Path arbiter ("auto" mode, take_frame): a ready model alternates blocks of _AB_BLOCK frames between the two paths, the
# first frame of a block a warm-up and the others timed on the GPU, until each path has _AB_SAMPLES times; moonshot keeps
# the model only when its median frame is below _AB_GAIN x the classic path's. Still and moving frames are judged apart
# (the classic path does far less work while the camera rests). Measured again after _AB_RECHECK frames of the class.
_AB_BLOCK = 4
_AB_SAMPLES = 9
_AB_FRAMES = 2 * _AB_BLOCK * -(-_AB_SAMPLES // (_AB_BLOCK - 1))
_AB_GAIN = 0.97
_AB_RECHECK = 1800


class _PathVote:
    """Arbiter state of one class of frames (still or moving camera): the verdict (True moonshot, False classic, None
    not measured yet), frames into the running comparison (-1: none), frames since the verdict, the frame times
    (classic, moonshot) and the comparison's generation (timings of an older one are dropped)."""
    __slots__ = ("prefer", "k", "after", "times", "gen")

    def __init__(self):
        self.prefer: bool | None = None
        self.k, self.after, self.gen = -1, 0, 0
        self.times: tuple[list, list] = ([], [])


def _spawn(fn, arg) -> futures.Future:
    """Run fn(arg) on a daemon thread (closing the app must not wait for a DAG build); fn must not raise."""
    fut: futures.Future = futures.Future()
    threading.Thread(target=lambda: fut.set_result(fn(arg)), name="moonshot-dag", daemon=True).start()
    return fut


def _free_ram() -> int | None:
    """Free physical memory in bytes (None: this platform does not say)."""
    if os.name == "nt":
        import ctypes

        class _MemStatus(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + \
                       [(n, ctypes.c_ulonglong) for n in ("total", "avail", "page_total", "page_avail", "virt_total",
                                                           "virt_avail", "ext_avail")]
        s = _MemStatus()
        s.length = ctypes.sizeof(s)
        return int(s.avail) if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)) else None
    try:
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError):
        return None


def _map_read_mode(buf) -> str:
    """READ_NOSYNC as in cull.py stats_arm: no extra empty submit (which stalls the next frame on Intel)."""
    if getattr(wgpu, "__version__", None) == "0.32.0" and type(buf).__module__ == "wgpu.backends.wgpu_native._api":
        return "READ_NOSYNC"
    return "READ"


def _timestamp_period_ns(queue) -> float:
    """Nanoseconds per timestamp tick (wgpu reports raw ticks: about 52 ns on Intel Vulkan, 1 on most others)."""
    try:
        from wgpu.backends.wgpu_native._ffi import lib
        return float(lib.wgpuQueueGetTimestampPeriod(queue._internal))
    except Exception:
        return 1.0


def mode_enabled() -> str:
    v = os.environ.get("ANATOMY_MOONSHOT", "auto").strip().lower()
    if v in ("1", "on", "true", "yes", "force"):
        return "on"
    if v == "auto":
        return "auto"
    return "off"


def _env_float(name: str, default: float, lo: float, hi: float) -> float:
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        return max(lo, min(hi, float(raw)))
    except ValueError:
        return default


def _read_wgsl(name: str) -> str:
    return (WGSL / name).read_text(encoding="utf-8")


# The visibility-buffer reads that become multisampled in the MSAA mode (textureLoad's last argument is then the sample).
_MS_DECLS = (
    ("var vis_id: texture_2d<u32>", "var vis_id: texture_multisampled_2d<u32>"),
    ("var vis_depth: texture_depth_2d", "var vis_depth: texture_depth_multisampled_2d"),
    ("var hzb_src_depth: texture_depth_2d", "var hzb_src_depth: texture_depth_multisampled_2d"),
    ("var t_depth: texture_depth_2d", "var t_depth: texture_depth_multisampled_2d"),
)


def _vis_wgsl(name: str, ms: bool) -> str:
    src = _read_wgsl(name)
    if ms:
        for a, b in _MS_DECLS:
            src = src.replace(a, b)
    return src


def _entry(binding: int, kind: str, vis: int, **kw) -> dict:
    e = {"binding": binding, "visibility": vis}
    if kind == "u":
        e["buffer"] = {"type": "uniform"}
    elif kind == "r":
        e["buffer"] = {"type": "read-only-storage"}
    elif kind == "w":
        e["buffer"] = {"type": "storage"}
    elif kind == "tu":
        e["texture"] = {"sample_type": "uint", "view_dimension": "2d"}
    elif kind == "tum":
        e["texture"] = {"sample_type": "uint", "view_dimension": "2d", "multisampled": True}
    elif kind == "tf":
        e["texture"] = {"sample_type": "unfilterable-float", "view_dimension": "2d"}
    elif kind == "tl":
        e["texture"] = {"sample_type": "float", "view_dimension": "2d"}
    elif kind == "td":
        e["texture"] = {"sample_type": "depth", "view_dimension": "2d"}
    elif kind == "tdm":
        e["texture"] = {"sample_type": "depth", "view_dimension": "2d", "multisampled": True}
    elif kind == "ta":
        e["texture"] = {"sample_type": "float", "view_dimension": "2d-array"}
    elif kind == "s_lin":
        e["sampler"] = {"type": "filtering"}
    elif kind == "s_near":
        e["sampler"] = {"type": "non-filtering"}
    elif kind == "sw_r32f":
        e["storage_texture"] = {"access": "write-only", "format": "r32float", "view_dimension": "2d"}
    elif kind == "sw_r16f":
        e["storage_texture"] = {"access": "write-only", "format": "r16float", "view_dimension": "2d"}
    elif kind == "sw_r32u":
        e["storage_texture"] = {"access": "write-only", "format": "r32uint", "view_dimension": "2d"}
    elif kind == "sw_rg32u":
        e["storage_texture"] = {"access": "write-only", "format": "rg32uint", "view_dimension": "2d"}
    elif kind == "sw_rgba16f":
        e["storage_texture"] = {"access": "write-only", "format": "rgba16float", "view_dimension": "2d"}
    return e


def _res_buf(b) -> dict:
    return {"buffer": b, "offset": 0, "size": b.size}


def _hzb_size(w: int, h: int) -> tuple[int, int, int]:
    """HZB base dimensions (one texel per 2x2 pixel block, moonshot_hzb.wgsl) and mip count down to 1x1."""
    hw, hh = (w + 1) // 2, (h + 1) // 2
    return hw, hh, max(hw, hh).bit_length()


def _depth_mips(w: int, h: int) -> int:
    n = 1
    while n <= 5 and (min(w, h) >> n) >= 8:
        n += 1
    return n


def _upload_chunked(device, queue, buf, arr: np.ndarray, chunk_bytes: int = 64 << 20) -> None:
    """Upload large numpy array to GPU buffer in bounded staging chunks (safe for 600 MB buffers)."""
    raw = np.ascontiguousarray(arr).view(np.uint8).reshape(-1)
    n = raw.nbytes
    if n <= chunk_bytes:
        queue.write_buffer(buf, 0, raw)
        return
    src = device.create_buffer(size=16, usage=BU.COPY_SRC)
    dst = device.create_buffer(size=16, usage=BU.COPY_DST | BU.MAP_READ)
    try:
        for off in range(0, n, chunk_bytes):
            end = min(off + chunk_bytes, n)
            queue.write_buffer(buf, off, raw[off:end])
            enc = device.create_command_encoder()
            enc.copy_buffer_to_buffer(src, 0, dst, 0, 16)
            queue.submit([enc.finish()])
            mode = "READ_NOSYNC" if getattr(wgpu, "__version__", None) == "0.32.0" else wgpu.MapMode.READ
            dst.map_sync(mode)
            dst.unmap()
    finally:
        src.destroy()
        dst.destroy()


def _pack_fast_looks(look_bytes_list: list[bytes]) -> np.ndarray:
    """Convert WgpuRenderer's 624-byte ShadeU look records into compact 80-byte FastLook rows."""
    n = max(len(look_bytes_list), 1)
    out = np.zeros((n, LOOK_FLOATS), dtype=np.float32)
    out_u = out.view(np.uint32)
    o = _OFF
    for i, blob in enumerate(look_bytes_list):
        f = np.frombuffer(blob, dtype=np.float32)
        iv = np.frombuffer(blob, dtype=np.int32)
        stripe = int(iv[o["u_stripe"]])
        if stripe == 2:
            out[i, 0:3] = f[o["u_stripe_a"]:o["u_stripe_a"] + 3]
        else:
            out[i, 0:3] = f[o["u_base"]:o["u_base"] + 3]
        out[i, 3] = min(max(float(f[o["u_rough"]]), 0.04), 1.0)
        out[i, 4:7] = f[o["u_emis"]:o["u_emis"] + 3]
        out[i, 7] = f[o["u_metal"]]
        out[i, 8] = f[o["u_f0"]]
        out[i, 9] = f[o["u_wrap"]]
        out[i, 10] = f[o["u_highlight"]]
        flags = (
            (1 if int(iv[o["u_batched"]]) == 1 else 0)
            | (2 if int(iv[o["u_use_vcol"]]) == 1 else 0)
            | (4 if int(iv[o["u_detail_on"]]) != 0 else 0)
            | (8 if int(iv[o["u_flip"]]) == 1 else 0)
        )
        out_u[i, 11] = np.uint32(flags)
        out[i, 12:16] = f[o["u_detail"]:o["u_detail"] + 4]
        out[i, 16:19] = f[o["u_highlight_col"]:o["u_highlight_col"] + 3]
    return out


class MoonshotEngine:
    """Self-contained Nanite + 1x VisBuf + Temporal AO/GI + TAAU engine attached to a WgpuRenderer."""

    def __init__(self, renderer):
        self.r = renderer
        self.gpu = renderer.gpu
        self.device = renderer.device
        self.queue = renderer.queue
        self.mode = mode_enabled()
        self.aa = "taau" if os.environ.get("ANATOMY_MOONSHOT_AA", "msaa").strip().lower() == "taau" else "msaa"
        self.scale = _env_float("ANATOMY_MOONSHOT_SCALE", 0.75, 0.5, 1.0)
        self.err_thresh = _env_float("ANATOMY_MOONSHOT_ERR", 0.5, 0.2, 8.0)
        self._pipe_n = None             # visibility samples the cached pipelines are built for (0 = TAAU)

        self.dag: nanite_dag.NaniteDag | None = None
        self.ready = False
        self.need_readback = False
        self.last_active = False
        self._hdr_fmt = "rg11b10ufloat" if "rg11b10ufloat-renderable" in getattr(self.device, "features", ()) else "rgba16float"
        self._part_const_col: np.ndarray | None = None
        self._first_cl: np.ndarray | None = None    # part -> its first cluster (triangle_info)
        self._tri_order: dict = {}                  # part -> level-0 stored -> original triangle (triangle_info)
        self._stat_ring: list = []                  # [MAP_READ buffer, pending map promise or None] (drawn_tris)
        self.drawn_tris = 0
        self._err_boost = 1.0       # LOD error multiplier after a visible-list overflow (per model)
        self._job = None            # (model, Future[NaniteDag | None]) while a background DAG build runs
        # Path arbiter (take_frame): a vote per camera class (still, moving), the view-projection of the last frame, the
        # path and vote of the frame being timed, the timing slots.
        self._ab_votes = (_PathVote(), _PathVote())
        self._ab_key = None
        self._ab_cam = None
        self._ab_cur: bool | None = None
        self._ab_vote: _PathVote | None = None
        self._ab_gen = 0
        self._ab_ring: list = []    # [query set, resolve, MAP_READ buffer, state, path, vote, generation, CPU t0, CPU ms]
        self._ab_ts = "timestamp-query" in getattr(self.device, "features", ())
        self._ab_period_ms = _timestamp_period_ns(self.queue) * 1e-6
        self._ab_t0 = 0.0

        self._mbuf: dict = {}           # model-lifetime GPU buffers
        self._t: dict = {}              # size-lifetime textures/views
        self._oit_t = None
        self._size_key = None           # (rw, rh, ow, oh)
        self._bgs: dict = {}            # cached bind groups
        self._pipes: dict = {}          # cached pipelines
        self._bgls: dict = {}           # cached bind group layouts
        self._ub: dict = {}             # dedicated uniform buffers
        self._max_vis = 0               # allocated capacity in visible clusters

        # Temporal state
        self._ping = 0
        self._frame_idx = 0
        self._still_count = 0
        self._hist_valid = False
        self._hzb_valid = False
        self._hzb_slot = 0
        self._vis_valid = False
        self._vis_key = None
        self._nd_mask = 0
        self._dmip_valid = False
        self._cover_valid = False
        self._x_reg_cap = 0
        self._prev_vp_unjit = np.eye(4, dtype=np.float64)
        self._prev_vp_rast = np.eye(4, dtype=np.float64)
        self._prev_cam_key = None

        # Cached CPU state to keep orbit frames near-zero CPU!
        self._part_key = None
        self._part_arr = None
        self._look_written = 0
        self._look_buf = None
        self._oit_all_cache = None
        self._target_bgs: dict = {}     # (id(target), ping) -> resolve bind group

        # Reusable host staging arrays (zero per-frame numpy allocations!)
        self._cf_u = np.zeros(112, dtype=np.float32)       # 448 B CullFrame
        self._vf_p1 = np.zeros(20, dtype=np.float32)       # 80 B VisFrame phase 1
        self._vf_p2 = np.zeros(20, dtype=np.float32)       # 80 B VisFrame phase 2
        self._gf_u = np.zeros(44, dtype=np.float32)        # 176 B GeoFrame
        self._aogi_u = np.zeros(48, dtype=np.float32)      # 192 B AoGiU
        self._sg_u = np.zeros(124, dtype=np.float32)       # 496 B ShadeGlobal
        self._res_u = np.zeros(68, dtype=np.float32)       # 272 B ResolveU

        self._s_lin = self.device.create_sampler(
            mag_filter="linear", min_filter="linear", mipmap_filter="nearest",
            address_mode_u="clamp-to-edge", address_mode_v="clamp-to-edge",
        )
        self._s_near = self.device.create_sampler(
            mag_filter="nearest", min_filter="nearest", mipmap_filter="nearest",
            address_mode_u="clamp-to-edge", address_mode_v="clamp-to-edge",
        )
        self._dummy_tex = self.device.create_texture(
            size=(1, 1, 1), format="rgba16float", usage=TU.TEXTURE_BINDING, label="ms_dummy_rgba",
        )
        self._dummy_tex_v = self._dummy_tex.create_view()
        self._dummy_r16 = self.device.create_texture(
            size=(1, 1, 1), format="r16float", usage=TU.TEXTURE_BINDING, label="ms_dummy_r16",
        )
        self._dummy_r16_v = self._dummy_r16.create_view()
        # Two-phase HZB occlusion culling (False: frustum/LOD culling only, no depth pyramid; a profiling switch).
        self.occlusion = True
        # Per-pass GPU timestamps while the renderer profiles: timings = pass name -> ms of the last frame.
        self.timings: dict = {}
        self._qs = None
        if getattr(renderer, "profile", False):
            self._qs = self.device.create_query_set(type="timestamp", count=2 * len(_PASSES))
            self._qbuf = self.device.create_buffer(size=16 * len(_PASSES), usage=BU.QUERY_RESOLVE | BU.COPY_SRC)
        self._init_uniforms()

    def _init_uniforms(self):
        d = self.device
        U = BU.UNIFORM | BU.COPY_DST
        self._ub = {
            "cf": d.create_buffer(size=self._cf_u.nbytes, usage=U, label="ms_cf"),
            "vf1": d.create_buffer(size=self._vf_p1.nbytes, usage=U, label="ms_vf1"),
            "vf2": d.create_buffer(size=self._vf_p2.nbytes, usage=U, label="ms_vf2"),
            "gcfg0": d.create_buffer_with_data(data=np.array([0, 0, 0, 0], np.uint32), usage=U, label="ms_gcfg0"),
            "gcfg1": d.create_buffer_with_data(data=np.array([1, 0, 0, 0], np.uint32), usage=U, label="ms_gcfg1"),
            "gf": d.create_buffer(size=self._gf_u.nbytes, usage=U, label="ms_gf"),
            "aogi": d.create_buffer(size=self._aogi_u.nbytes, usage=U, label="ms_aogi"),
            "sg": d.create_buffer(size=self._sg_u.nbytes, usage=U, label="ms_sg"),
            "res": d.create_buffer(size=self._res_u.nbytes, usage=U, label="ms_res"),
            "xcnt": d.create_buffer(size=64, usage=BU.STORAGE | BU.COPY_DST, label="ms_xcnt"),
            "xargs": d.create_buffer(size=16, usage=BU.STORAGE | BU.INDIRECT | BU.COPY_DST, label="ms_xargs"),
        }

    # ------------------------------------------------------------------ eligibility
    def eligible_model(self, model) -> bool:
        if self.mode == "off" or model is None:
            return False
        if getattr(model, "anim_vertices", None) is not None:
            return False
        if any(p.has_morph for p in model.parts):
            return False
        if any(p.look.texture is not None for p in model.parts):
            return False
        if len(model.parts) == 0 or len(model.parts) > 65535 or len(model.items) >= 32767:
            return False
        if self.mode == "auto":
            # Activate for all real models (>= 50k tris); leave tiny synthetic test fixtures on reference path.
            if int(getattr(model, "triangle_count", 0)) < 50_000:
                return False
            if self.r.cull_mode != "auto":
                return False
            gpu = self.r.gpu
            if getattr(gpu, "backend", "") != "Vulkan" or getattr(gpu, "emulated", False):
                return False        # verified on Vulkan only (Intel, NVIDIA); Metal's limits differ (device.APPLE7_LIMITS)
        return True

    def can_render_frame(self, w: int, h: int, any_clip: bool, feat: int) -> bool:
        if not self.ready or any_clip:
            return False
        if self.mode == "auto" and (min(w, h) < 240 or self.r.profile):
            return False
        # Fallback if any look uses stripe==1, mottle==1, tex, morph, or anim.
        from .renderer import FEAT_ANIM, FEAT_MORPH, FEAT_MOTTLE, FEAT_STRIPE, FEAT_TEX
        if feat & (FEAT_STRIPE | FEAT_MOTTLE | FEAT_TEX | FEAT_MORPH | FEAT_ANIM):
            return False
        return True

    # ------------------------------------------------------------------ model lifecycle
    def set_model(self, model) -> None:
        self.release_model()
        if not self.eligible_model(model):
            return
        dag = nanite_cache.load(model)          # cached: memory-mapped, no build
        if dag is not None or self.mode == "on":
            self._install(model, dag if dag is not None else self._build(model))
            return
        # First open of this model: build the DAG off the UI thread (a 44M-triangle model takes most of a minute);
        # the classic path draws until poll() installs it.
        self._job = (model, _spawn(self._build, model))

    @staticmethod
    def _build(model) -> nanite_dag.NaniteDag | None:
        try:
            with _BUILD_LOCK:       # one build at a time
                # Half the cores (at most 8; more barely help): the UI thread and the frame encoding keep the rest. Fewer
                # threads when free RAM is short (a 44M-triangle model needs ~8 GB with 8 threads, ~3 GB with 1); none
                # when even one thread would not fit.
                threads = max(1, min(8, (os.cpu_count() or 4) // 2))
                free = _free_ram()
                if free is not None:
                    tris = int(getattr(model, "triangle_count", 0))

                    def need(n: int) -> int:
                        return tris * (_BUILD_B_PER_TRI + _BUILD_B_PER_TRI_THREAD * n) + _BUILD_SPARE

                    while threads > 1 and need(threads) > free:
                        threads //= 2
                    if need(threads) > free:
                        log.info("moonshot: %.1f GB free, a cluster DAG build needs %.1f GB; classic path for this model",
                                 free / 2 ** 30, need(threads) / 2 ** 30)
                        return None
                return nanite_cache.load_or_build(model, threads=threads)
        except Exception as exc:
            log.warning("moonshot: cluster DAG build failed; staying on the classic path: %s", exc)
            return None

    def poll(self) -> None:
        """Install a finished background DAG build and collect arbiter timings (the renderer calls this before each frame)."""
        self._ab_poll()
        job = self._job
        if job is None or not job[1].done():
            return
        self._job = None
        if job[0] is self.r.model:
            self._install(job[0], job[1].result())

    def wait_ready(self, timeout: float | None = None) -> bool:
        """Block until a pending background build is installed (benchmarks and checks); True when the path is ready."""
        job = self._job
        if job is not None:
            futures.wait([job[1]], timeout)
            self.poll()
        return self.ready

    @property
    def converging(self) -> bool:
        """The last frame came from this path and either TAAU still gathers samples or the cold-start HZB pass has not
        completed yet (the next frame runs full 2-phase occlusion before freezing a still view)."""
        return self.last_active and (self._still_count < _STILL_FRAMES
                                     or bool(self._pipe_n and self.occlusion and not self._vis_valid))

    def _msaa_samples(self) -> int:
        """Visibility samples of the MSAA mode: the classic path's sample count for this frame; 0 = TAAU mode."""
        r = self.r
        if self.aa != "msaa":
            return 0
        n = int(r.samples or 1)
        if n > 8 or (n > 1 and r.sample_support.get("r32uint", 1) < n):
            return 0
        return n

    def _install(self, model, dag: nanite_dag.NaniteDag | None) -> None:
        if dag is None:
            return
        try:
            max_stor = int(self.r.limits.get(
                "max_storage_buffer_binding_size",
                self.r.limits.get("max-storage-buffer-binding-size", 1 << 30),
            ))
            for arr in (dag.verts, dag.idx16, dag.clusters, dag.nodes, dag.idxhi, dag.vcol, dag.block_part):
                if arr.nbytes > max_stor:
                    log.warning("moonshot: buffer %d B exceeds adapter limit %d B; disabling for model", arr.nbytes, max_stor)
                    return
            self.dag = dag
            # Precompute sqrt-encoded constant vertex color per part (packed u32 rgba8unorm for PartState.mdata.w).
            verts_arr = model.vertices
            pcc = np.full(len(model.parts), 0xFFFFFFFF, dtype=np.uint32)
            for pi, p in enumerate(model.parts):
                if int(p.vertex_count) > 0:
                    c0 = np.clip(np.asarray(verts_arr[int(p.vertex_base), 13:17], dtype=np.float32), 0.0, 1.0)
                    u8 = np.rint(np.sqrt(c0) * 255.0).astype(np.uint8)
                    pcc[pi] = u8.view(np.uint32)[0]
            self._part_const_col = pcc
            self._upload_dag(dag)
            self.ready = True
            self.reset_temporal()
        except Exception as exc:
            log.warning("moonshot: model prepare failed; falling back to classic path: %s", exc)
            self.release_model()

    def _upload_dag(self, dag: nanite_dag.NaniteDag) -> None:
        d, q = self.device, self.queue
        SR = BU.STORAGE | BU.COPY_DST
        SW = BU.STORAGE | BU.COPY_DST | BU.COPY_SRC
        IDX = BU.STORAGE | BU.INDEX | BU.COPY_DST

        def mk_ro(arr: np.ndarray, label: str):
            sz = max(16, (int(arr.nbytes) + 3) & ~3)
            buf = d.create_buffer(size=sz, usage=SR, label=label)
            _upload_chunked(d, q, buf, arr)
            return buf

        # Dynamic compact index capacity: cap at min(MAX_VIS_CLUSTERS, max(n_clusters, 4096)).
        # 65,536 visible clusters = 4.19M tris = 48 MiB compact_idx (plenty for any single frame after LOD+HZB!).
        max_vis = min(MAX_VIS_CLUSTERS, max(dag.n_clusters, 4096))
        # compact_idx is bound whole as storage: stay inside the adapter's binding limit.
        max_stor = int(self.r.limits.get("max_storage_buffer_binding_size",
                                         self.r.limits.get("max-storage-buffer-binding-size", 1 << 27)))
        max_vis = max(4096, min(max_vis, max_stor // (nanite_dag.CLUSTER_IDX * 4)))
        self._max_vis = max_vis
        self._err_boost = 1.0
        q.write_buffer(self._ub["gcfg0"], 0, np.array([0, max_vis, 0, 0], dtype=np.uint32))
        q.write_buffer(self._ub["gcfg1"], 0, np.array([1, max_vis, 0, 0], dtype=np.uint32))

        self._mbuf = {
            "verts": mk_ro(dag.verts, "ms_verts"),
            "block_part": mk_ro(dag.block_part, "ms_bpart"),
            "vcol": mk_ro(dag.vcol, "ms_vcol"),
            "clusters": mk_ro(dag.clusters, "ms_clusters"),
            "idx16": mk_ro(dag.idx16, "ms_idx16"),
            "idxhi": mk_ro(dag.idxhi, "ms_idxhi"),
            "nodes": mk_ro(dag.nodes, "ms_nodes"),
            "parts": d.create_buffer(size=max(128, dag.n_parts * PART_FLOATS * 4), usage=SR, label="ms_parts"),
            "active_nodes": d.create_buffer(size=max(16, dag.n_nodes * 4), usage=SW, label="ms_act_nodes"),
            "vis_clusters": d.create_buffer(size=max(16, max_vis * 4), usage=SW, label="ms_vis_cl"),
            "p2_cands": d.create_buffer(size=max(16, max_vis * 4), usage=SW, label="ms_p2_cands"),
            "compact_idx": d.create_buffer(size=max(16, max_vis * nanite_dag.CLUSTER_IDX * 4), usage=IDX, label="ms_compact_idx"),
            "counters": d.create_buffer(size=64, usage=SW, label="ms_counters"),
            "indirect": d.create_buffer(size=128, usage=BU.STORAGE | BU.INDIRECT | BU.COPY_DST, label="ms_indirect"),
        }
        self._part_arr = np.zeros((max(dag.n_parts, 1), PART_FLOATS), dtype=np.float32)
        self._part_key = None
        self._look_written = 0
        self._oit_all_cache = None
        self._bgs.clear()

    def release_model(self) -> None:
        self.ready = False
        self._ab_votes, self._ab_key, self._ab_cam, self._ab_cur = (_PathVote(), _PathVote()), None, None, None
        self._job = None            # a background build still finishes (and fills the disk cache); its result is dropped
        self.need_readback = False
        self.last_active = False
        self.dag = None
        self._part_const_col = None
        self._first_cl = None
        self._tri_order = {}
        for b in self._mbuf.values():
            try:
                b.destroy()
            except Exception:
                pass
        self._mbuf.clear()
        if self._look_buf is not None:
            try:
                self._look_buf.destroy()
            except Exception:
                pass
            self._look_buf = None
        self._look_written = 0
        self._part_key = None
        self._part_arr = None
        self._oit_all_cache = None
        self._bgs.clear()
        self.drawn_tris = 0
        self.reset_temporal()

    def release(self) -> None:
        self.release_model()
        for t in self._t.values():
            if hasattr(t, "destroy"):
                try:
                    t.destroy()
                except Exception:
                    pass
        self._t.clear()
        if self._oit_t is not None:
            OitPass.destroy_targets(self._oit_t)
            self._oit_t = None
        self._size_key = None
        self._target_bgs.clear()
        for s in self._stat_ring:
            s[0].destroy()
        self._stat_ring = []
        for s in self._ab_ring:
            for o in s[:3]:
                o.destroy()
        self._ab_ring = []

    # ------------------------------------------------------------------ path arbiter ("auto" mode)
    def take_frame(self, size, vp) -> bool:
        """Whether this frame takes the moonshot path. "on": whenever the model is ready. "auto": the ready model is timed
        against the classic path first (see _AB_BLOCK), still and moving frames apart (vp: the view-projection matrix;
        the camera rests while it equals the last frame's), and each class stays with its faster path; the comparison
        runs again after _AB_RECHECK frames of the class and when the render size or sample count changes. Without
        timestamp queries nothing can be compared and the classic path keeps the model."""
        self._ab_cur = None
        if not self.ready:
            return False
        if self.mode != "auto":
            return True
        if not self._ab_ts:
            return False
        moving = self._ab_cam is None or not np.array_equal(vp, self._ab_cam)
        self._ab_cam = vp
        key = (int(size[0]), int(size[1]), int(self.r.samples or 1))
        if key != self._ab_key:
            self._ab_key = key
            for v in self._ab_votes:
                self._ab_start(v)
        v = self._ab_votes[int(moving)]
        if v.k < 0:
            v.after += 1
            if v.after >= _AB_RECHECK:
                self._ab_start(v)
        if v.k < 0:
            return bool(v.prefer)
        k = v.k
        v.k += 1
        if k < _AB_FRAMES:
            path = (k // _AB_BLOCK) % 2 == 0
            if k % _AB_BLOCK:
                self._ab_cur, self._ab_vote, self._ab_t0 = path, v, time.perf_counter()
            return path
        if k >= _AB_FRAMES + 60:            # the timings never came back: decide on what there is
            self._ab_decide(v)
        return v.prefer is not False

    def _ab_start(self, v: _PathVote) -> None:
        self._ab_gen += 1
        v.k, v.times, v.gen = 0, ([], []), self._ab_gen

    def _ab_decide(self, v: _PathVote) -> None:
        cl, ms = v.times
        v.prefer = bool(cl and ms and float(np.median(ms)) < _AB_GAIN * float(np.median(cl)))
        v.k, v.after = -1, 0
        log.info("moonshot: %s path for %s frames of this model (frame median %.2f ms vs classic %.2f ms, %d/%d samples)",
                 "moonshot" if v.prefer else "classic", "moving" if v is self._ab_votes[1] else "still",
                 np.median(ms) if ms else float("nan"), np.median(cl) if cl else float("nan"), len(ms), len(cl))

    def ab_open(self, enc, path: bool):
        """Start timing this frame when the arbiter samples it (path: True moonshot, False classic): its command buffer on
        the GPU, and the CPU from take_frame to ab_close. Returns the slot for ab_close (None: not timed)."""
        if self._ab_cur is not path:
            return None
        self._ab_cur = None
        slot = next((s for s in self._ab_ring if s[3] is None), None)
        if slot is None:
            if len(self._ab_ring) >= 8:
                return None
            d = self.device
            slot = [d.create_query_set(type="timestamp", count=2),
                    d.create_buffer(size=16, usage=BU.QUERY_RESOLVE | BU.COPY_SRC, label="ms_ab_resolve"),
                    d.create_buffer(size=16, usage=BU.MAP_READ | BU.COPY_DST, label="ms_ab_read"),
                    None, None, None, 0, 0.0, 0.0]
            self._ab_ring.append(slot)
        enc.begin_compute_pass(timestamp_writes={"query_set": slot[0], "beginning_of_pass_write_index": 0}).end()
        slot[3:8] = ["open", path, self._ab_vote, self._ab_vote.gen, self._ab_t0]
        return slot

    def ab_close(self, enc, slot) -> None:
        """End the timing ab_open started; the times are read back from the next frame on (poll)."""
        if slot is None:
            return
        enc.begin_compute_pass(timestamp_writes={"query_set": slot[0], "end_of_pass_write_index": 1}).end()
        enc.resolve_query_set(slot[0], 0, 2, slot[1], 0)
        enc.copy_buffer_to_buffer(slot[1], 0, slot[2], 0, 16)
        slot[3], slot[8] = "closed", (time.perf_counter() - slot[7]) * 1e3

    def _ab_poll(self) -> None:
        """Collect the timed frames: a frame costs the longer of its GPU and its CPU time (the two overlap in a running
        viewer), so a GPU-bound adapter compares GPU work and a fast one the Python encoding."""
        for s in self._ab_ring:
            st = s[3]
            if st is None:
                continue
            if st == "open":                # the frame never reached ab_close
                s[3] = None
                continue
            if st == "closed":              # submitted with the last frame: map it (never waits)
                s[3] = s[2].map_async(_map_read_mode(s[2]))
                continue
            event = getattr(st, "_thread_event", None)
            if event is None or not event.is_set():
                continue
            s[3] = None
            try:
                st.sync_wait()
                t = np.frombuffer(bytes(s[2].read_mapped(copy=False)), dtype=np.uint64)
                dt = int(t[1]) - int(t[0])
            finally:
                if s[2].map_state == "mapped":
                    s[2].unmap()
            v, s[5] = s[5], None
            if dt > 0 and v.k >= 0 and s[6] == v.gen:
                v.times[int(s[4])].append(max(dt * self._ab_period_ms, s[8]))
        for v in self._ab_votes:
            if v.k >= 0 and min(len(v.times[0]), len(v.times[1])) >= _AB_SAMPLES:
                self._ab_decide(v)

    def invalidate_materials(self) -> None:
        self._part_key = None
        self._look_written = 0
        self.reset_temporal()

    def reset_temporal(self) -> None:
        self._hist_valid = False
        self._hzb_valid = False
        self._vis_valid = False
        self._vis_key = None
        self._nd_mask = 0
        self._dmip_valid = False
        self._cover_valid = False
        self._still_count = 0
        self._prev_cam_key = None

    # ------------------------------------------------------------------ pipelines
    def _ensure_pipelines(self, n: int) -> None:
        """n: visibility samples per pixel of the MSAA mode (0: the 1-sample TAAU mode)."""
        if self._pipes and self._pipe_n == n:
            return
        self._pipes, self._bgls = {}, {}
        self._bgs.clear()
        self._pipe_n = n
        ms = n > 1
        tu_v, td_v = ("tum", "tdm") if ms else ("tu", "td")
        d = self.device
        C, V, F = SS.COMPUTE, SS.VERTEX, SS.FRAGMENT

        # 1. Cull pipelines (indirect sits in group 2 so indirect-dispatched cull_p1/p2 never bind it as RW storage)
        m_cull = d.create_shader_module(code=_read_wgsl("moonshot_cull.wgsl"), label="ms_cull")
        bgl_c0 = d.create_bind_group_layout(entries=[
            _entry(0, "u", C), _entry(1, "r", C), _entry(2, "r", C),
            _entry(3, "w", C), _entry(4, "w", C),
        ])
        bgl_c1 = d.create_bind_group_layout(entries=[
            _entry(0, "r", C), _entry(1, "w", C), _entry(2, "w", C), _entry(3, "tf", C),
        ])
        bgl_c2 = d.create_bind_group_layout(entries=[_entry(0, "w", C)])
        bgl_empty = d.create_bind_group_layout(entries=[])
        self._bg_empty = d.create_bind_group(layout=bgl_empty, entries=[])
        pl_c0 = d.create_pipeline_layout(bind_group_layouts=[bgl_c0])
        pl_c01 = d.create_pipeline_layout(bind_group_layouts=[bgl_c0, bgl_c1])
        pl_c02 = d.create_pipeline_layout(bind_group_layouts=[bgl_c0, bgl_empty, bgl_c2])
        self._bgls["c0"], self._bgls["c1"], self._bgls["c2"], self._bgls["empty"] = bgl_c0, bgl_c1, bgl_c2, bgl_empty
        self._pipes["cull_nodes"] = d.create_compute_pipeline(layout=pl_c0, compute={"module": m_cull, "entry_point": "cs_cull_nodes"})
        self._pipes["args_nodes"] = d.create_compute_pipeline(layout=pl_c02, compute={"module": m_cull, "entry_point": "cs_args_nodes"})
        self._pipes["cull_p1"] = d.create_compute_pipeline(layout=pl_c01, compute={"module": m_cull, "entry_point": "cs_cull_p1"})
        self._pipes["fin_p1"] = d.create_compute_pipeline(layout=pl_c02, compute={"module": m_cull, "entry_point": "cs_finalize_p1"})
        self._pipes["cull_p2"] = d.create_compute_pipeline(layout=pl_c01, compute={"module": m_cull, "entry_point": "cs_cull_p2"})
        self._pipes["fin_p2"] = d.create_compute_pipeline(layout=pl_c02, compute={"module": m_cull, "entry_point": "cs_finalize_p2"})

        # 2. Gather pipeline
        m_gat = d.create_shader_module(code=_read_wgsl("moonshot_gather.wgsl"), label="ms_gather")
        bgl_gat = d.create_bind_group_layout(entries=[
            _entry(0, "r", C), _entry(1, "r", C), _entry(2, "r", C),
            _entry(3, "r", C), _entry(4, "r", C), _entry(5, "w", C), _entry(6, "u", C),
        ])
        self._bgls["gat"] = bgl_gat
        self._pipes["gather"] = d.create_compute_pipeline(
            layout=d.create_pipeline_layout(bind_group_layouts=[bgl_gat]),
            compute={"module": m_gat, "entry_point": "cs_gather"},
        )

        # 3. HZB + depth mip pipelines
        m_hzb = d.create_shader_module(code=_vis_wgsl("moonshot_hzb.wgsl", ms), label="ms_hzb")
        bgl_hi = d.create_bind_group_layout(entries=[_entry(0, td_v, C), _entry(1, "sw_r32f", C)])
        bgl_hm = d.create_bind_group_layout(entries=[_entry(2, "tf", C), _entry(3, "sw_r32f", C)])
        self._bgls["hi"], self._bgls["hm"] = bgl_hi, bgl_hm
        self._pipes["hzb_init"] = d.create_compute_pipeline(
            layout=d.create_pipeline_layout(bind_group_layouts=[bgl_hi]),
            compute={"module": m_hzb, "entry_point": "cs_hzb_init", "constants": {"HZB_SAMPLES": max(n, 1)}},
        )
        self._pipes["hzb_mip"] = d.create_compute_pipeline(
            layout=d.create_pipeline_layout(bind_group_layouts=[bgl_hm]),
            compute={"module": m_hzb, "entry_point": "cs_hzb_mip"},
        )
        self._pipes["dmip"] = d.create_compute_pipeline(
            layout=d.create_pipeline_layout(bind_group_layouts=[bgl_hm]),
            compute={"module": m_hzb, "entry_point": "cs_dmip"},
        )

        # 4. 1x Visibility raster pipelines (Phase 1 & Phase 2)
        m_vis = d.create_shader_module(code=_read_wgsl("moonshot_vis.wgsl"), label="ms_vis")
        bgl_vis = d.create_bind_group_layout(entries=[
            _entry(0, "u", V | F), _entry(1, "r", V), _entry(2, "r", V), _entry(3, "r", V), _entry(4, "r", F),
        ])
        self._bgls["vis"] = bgl_vis
        pl_vis = d.create_pipeline_layout(bind_group_layouts=[bgl_vis])
        for tag, ep in (("vis_p1", "fs_p1"), ("vis_p2", "fs_p2")):
            self._pipes[tag] = d.create_render_pipeline(
                layout=pl_vis,
                vertex={"module": m_vis, "entry_point": "vs"},
                fragment={"module": m_vis, "entry_point": ep, "targets": [{"format": "r32uint"}]},
                primitive={"topology": "triangle-list", "cull_mode": "none", "front_face": "ccw"},
                depth_stencil={"format": "depth32float", "depth_write_enabled": True, "depth_compare": "less"},
                multisample={"count": max(n, 1)},
                label=f"ms_{tag}",
            )

        # 5. Half-res Geo + Lazy Readback pipelines
        m_geo = d.create_shader_module(code=_vis_wgsl("moonshot_geo.wgsl", ms), label="ms_geo")
        bgl_g0 = d.create_bind_group_layout(entries=[
            _entry(0, "u", C | F), _entry(1, "r", C | F), _entry(2, "r", C | F),
            _entry(3, "r", C | F), _entry(4, "r", C | F), _entry(5, tu_v, C | F), _entry(6, td_v, C | F),
            _entry(7, "r", C | F),
        ])
        bgl_g1 = d.create_bind_group_layout(entries=[_entry(0, "sw_rg32u", C), _entry(1, "sw_r32f", C)])
        self._bgls["g0"], self._bgls["g1"] = bgl_g0, bgl_g1
        self._pipes["half_geo"] = d.create_compute_pipeline(
            layout=d.create_pipeline_layout(bind_group_layouts=[bgl_g0, bgl_g1]),
            compute={"module": m_geo, "entry_point": "cs_half_geo"},
        )
        self._pipes["readback"] = d.create_render_pipeline(
            layout=d.create_pipeline_layout(bind_group_layouts=[bgl_g0]),
            vertex={"module": m_geo, "entry_point": "vs_fsq"},
            fragment={"module": m_geo, "entry_point": "fs_readback",
                      "targets": [{"format": "r32uint"}, {"format": "rg32float"}, {"format": "rgba32float"}]},
            primitive={"topology": "triangle-list", "cull_mode": "none"},
            label="ms_readback",
        )

        # 6. Temporal AO + Qtr GI + Tiled Blur pipelines
        m_ao = d.create_shader_module(code=_read_wgsl("moonshot_aogi.wgsl"), label="ms_aogi")
        bgl_ao0 = d.create_bind_group_layout(entries=[
            _entry(0, "u", C), _entry(1, "tu", C), _entry(2, "tf", C),
            _entry(3, "tl", C), _entry(4, "tl", C), _entry(5, "tu", C),
            _entry(6, "s_lin", C), _entry(7, "s_near", C),
        ])
        bgl_ao1 = d.create_bind_group_layout(entries=[_entry(0, "sw_r16f", C), _entry(1, "sw_rgba16f", C)])
        bgl_bl = d.create_bind_group_layout(entries=[
            _entry(0, "tl", C), _entry(1, "tu", C), _entry(2, "sw_rgba16f", C), _entry(3, "tl", C), _entry(4, "s_lin", C),
        ])
        self._bgls["ao0"], self._bgls["ao1"], self._bgls["bl"] = bgl_ao0, bgl_ao1, bgl_bl
        pl_ao = d.create_pipeline_layout(bind_group_layouts=[bgl_ao0, bgl_ao1])
        self._pipes["ao_lo"] = d.create_compute_pipeline(layout=pl_ao, compute={"module": m_ao, "entry_point": "cs_ao_lo"})
        self._pipes["gi_qtr"] = d.create_compute_pipeline(layout=pl_ao, compute={"module": m_ao, "entry_point": "cs_gi_qtr"})
        pl_bl = d.create_pipeline_layout(bind_group_layouts=[bgl_empty, bgl_empty, bgl_bl])
        self._pipes["blur_h"] = d.create_compute_pipeline(layout=pl_bl, compute={"module": m_ao, "entry_point": "cs_blur_h"})
        self._pipes["blur_v"] = d.create_compute_pipeline(layout=pl_bl, compute={"module": m_ao, "entry_point": "cs_blur_v"})

        # 7. Direct shade pipeline (4x MSAA uses split coverage + compute extra-sample shade for full EU occupancy)
        m_sh = d.create_shader_module(code=_vis_wgsl("moonshot_shade.wgsl", ms), label="ms_shade")
        sh_vis = (F | C) if n == 4 else F
        bgl_sh0 = d.create_bind_group_layout(entries=[
            _entry(0, "u", sh_vis), _entry(1, "r", sh_vis), _entry(2, "r", sh_vis),
            _entry(3, "r", sh_vis), _entry(4, "r", sh_vis), _entry(5, "r", sh_vis), _entry(6, "r", sh_vis),
        ])
        bgl_sh1 = d.create_bind_group_layout(entries=[
            _entry(0, tu_v, sh_vis), _entry(1, "tf", sh_vis), _entry(2, "tf", sh_vis),
            _entry(3, "tu", sh_vis), _entry(4, "ta", sh_vis), _entry(5, "s_lin", sh_vis), _entry(6, td_v, sh_vis),
        ])
        self._bgls["sh0"], self._bgls["sh1"] = bgl_sh0, bgl_sh1
        if n == 4:
            bgl_xcov = d.create_bind_group_layout(entries=[
                _entry(0, "w", C), _entry(2, "sw_rg32u", C), _entry(3, "sw_r32u", C),
            ])
            bgl_xarg = d.create_bind_group_layout(entries=[
                _entry(0, "w", C), _entry(1, "w", C), _entry(8, "sw_r32u", C),
            ])
            bgl_xsh = d.create_bind_group_layout(entries=[
                _entry(4, "tu", C), _entry(5, "sw_rgba16f", C), _entry(9, "tu", C),
            ])
            bgl_xfs = d.create_bind_group_layout(entries=[
                _entry(6, "tu", F), _entry(7, "tf", F),
            ])
            self._bgls["xcov"], self._bgls["xarg"] = bgl_xcov, bgl_xarg
            self._bgls["xsh"], self._bgls["xfs"] = bgl_xsh, bgl_xfs
            self._pipes["cover4"] = d.create_compute_pipeline(
                layout=d.create_pipeline_layout(bind_group_layouts=[bgl_sh0, bgl_sh1, bgl_xcov]),
                compute={"module": m_sh, "entry_point": "cs_cover4"},
                label="ms_cover4",
            )
            self._pipes["x_args"] = d.create_compute_pipeline(
                layout=d.create_pipeline_layout(bind_group_layouts=[bgl_sh0, bgl_empty, bgl_xarg]),
                compute={"module": m_sh, "entry_point": "cs_x_args"},
                label="ms_x_args",
            )
            self._pipes["x_shade"] = d.create_compute_pipeline(
                layout=d.create_pipeline_layout(bind_group_layouts=[bgl_sh0, bgl_sh1, bgl_xsh]),
                compute={"module": m_sh, "entry_point": "cs_x_shade"},
                label="ms_x_shade",
            )
            self._pipes["shade"] = d.create_render_pipeline(
                layout=d.create_pipeline_layout(bind_group_layouts=[bgl_sh0, bgl_sh1, bgl_xfs]),
                vertex={"module": m_sh, "entry_point": "vs_fsq"},
                fragment={"module": m_sh, "entry_point": "fs_cover4",
                          "targets": [{"format": self._hdr_fmt}, {"format": "r16uint"}]},
                primitive={"topology": "triangle-list", "cull_mode": "none"},
                label="ms_shade",
            )
        else:
            frag_sh = {"module": m_sh, "entry_point": "fs_shade_ms" if n > 1 else "fs_shade",
                       "targets": [{"format": self._hdr_fmt}, {"format": "r16uint"}]}
            if n > 1:
                frag_sh["constants"] = {"SAMPLES": n}
            self._pipes["shade"] = d.create_render_pipeline(
                layout=d.create_pipeline_layout(bind_group_layouts=[bgl_sh0, bgl_sh1]),
                vertex={"module": m_sh, "entry_point": "vs_fsq"},
                fragment=frag_sh,
                primitive={"topology": "triangle-list", "cull_mode": "none"},
                label="ms_shade",
            )

        # 8. Fused TAA/TAAU + Composite + Flip pipeline
        m_res = d.create_shader_module(code=_vis_wgsl("moonshot_resolve.wgsl", ms), label="ms_resolve")
        bgl_res = d.create_bind_group_layout(entries=[
            _entry(0, "u", F), _entry(1, "tf", F), _entry(2, td_v, F), _entry(3, "tu", F),
            _entry(4, "tl", F), _entry(5, "tu", F), _entry(6, "tl", F), _entry(7, "tl", F), _entry(8, "s_lin", F),
        ])
        self._bgls["res"] = bgl_res
        self._pipes["resolve"] = d.create_render_pipeline(
            layout=d.create_pipeline_layout(bind_group_layouts=[bgl_res]),
            vertex={"module": m_res, "entry_point": "vs_fsq"},
            fragment={"module": m_res, "entry_point": "fs_resolve",
                      "targets": [{"format": "rgba8unorm"}, {"format": self._hdr_fmt}, {"format": "r16uint"}]},
            primitive={"topology": "triangle-list", "cull_mode": "none"},
            label="ms_resolve",
        )

    # ------------------------------------------------------------------ targets
    def _ensure_targets(self, w: int, h: int, ow: int, oh: int, n: int) -> tuple[int, int]:
        if n:
            rw, rh = w, h
        else:
            rw = max(16, int(round(w * self.scale)) & ~1)
            rh = max(16, int(round(h * self.scale)) & ~1)
        key = (rw, rh, ow, oh, n)
        if self._size_key == key and self._t:
            return rw, rh
        for t in self._t.values():
            if hasattr(t, "destroy"):
                try:
                    t.destroy()
                except Exception:
                    pass
        if self._oit_t is not None:
            OitPass.destroy_targets(self._oit_t)
            self._oit_t = None
        d = self.device
        RA, TB, SB = TU.RENDER_ATTACHMENT, TU.TEXTURE_BINDING, TU.STORAGE_BINDING
        hw, hh = (rw + 1) // 2, (rh + 1) // 2
        qw, qh = max((hw + 1) // 2, 1), max((hh + 1) // 2, 1)
        hzb_w, hzb_h, hzb_m = _hzb_size(rw, rh)
        dmips = _depth_mips(hw, hh)

        t = {}
        ns = max(n, 1)
        t["vis_id"] = d.create_texture(size=(rw, rh, 1), format="r32uint", sample_count=ns, usage=RA | TB, label="ms_vis_id")
        t["vis_depth"] = d.create_texture(size=(rw, rh, 1), format="depth32float", sample_count=ns, usage=RA | TB, label="ms_vis_depth")
        t["hdr"] = d.create_texture(size=(rw, rh, 1), format=self._hdr_fmt, usage=RA | TB, label="ms_hdr")
        t["item"] = d.create_texture(size=(rw, rh, 1), format="r16uint", usage=RA | TB, label="ms_item")

        # Ping-pong HZB (prev vs cur), half-res nd_lo (prev vs cur), AO/GI (prev vs cur), output history (prev vs cur)
        for i in (0, 1):
            t[f"hzb{i}"] = d.create_texture(size=(hzb_w, hzb_h, 1), format="r32float", mip_level_count=hzb_m,
                                            usage=TB | SB, label=f"ms_hzb{i}")
            t[f"nd_lo{i}"] = d.create_texture(size=(hw, hh, 1), format="rg32uint", usage=TB | SB, label=f"ms_nd_lo{i}")
            t[f"ao_f{i}"] = d.create_texture(size=(hw, hh, 1), format="rgba16float", usage=TB | SB, label=f"ms_ao_f{i}")
            t[f"hist{i}"] = d.create_texture(size=(ow, oh, 1), format=self._hdr_fmt, usage=RA | TB, label=f"ms_hist{i}")
            t[f"meta{i}"] = d.create_texture(size=(ow, oh, 1), format="r16uint", usage=RA | TB, label=f"ms_meta{i}")

        t["depth_lo"] = d.create_texture(size=(hw, hh, 1), format="r32float", mip_level_count=dmips, usage=TB | SB, label="ms_depth_lo")
        t["ao_raw"] = d.create_texture(size=(hw, hh, 1), format="r16float", usage=TB | SB, label="ms_ao_raw")
        t["gi_qtr"] = d.create_texture(size=(qw, qh, 1), format="rgba16float", usage=TB | SB, label="ms_gi_qtr")
        t["ao_tmp"] = d.create_texture(size=(hw, hh, 1), format="rgba16float", usage=TB | SB, label="ms_ao_tmp")
        if n == 4:
            ent_h = max(128, min(1024, (((rw * rh // 2) + 4095) // 4096 + 15) & ~15))
            self._x_reg_cap = (4096 * ent_h) // 16
            t["xidx"] = d.create_texture(size=(rw, rh, 1), format="r32uint", usage=TB | SB, label="ms_xidx")
            t["xent"] = d.create_texture(size=(4096, ent_h, 1), format="rg32uint", usage=TB | SB, label="ms_xent")
            t["xres"] = d.create_texture(size=(4096, ent_h, 1), format="rgba16float", usage=TB | SB, label="ms_xres")
            t["xcnt_t"] = d.create_texture(size=(16, 1, 1), format="r32uint", usage=TB | SB, label="ms_xcnt_t")
        else:
            self._x_reg_cap = 0

        v = {}
        for k, tex in t.items():
            v[k] = tex.create_view()
        for i in (0, 1):
            v[f"hzb{i}_mips"] = [t[f"hzb{i}"].create_view(base_mip_level=m, mip_level_count=1) for m in range(hzb_m)]
        v["depth_lo_mips"] = [t["depth_lo"].create_view(base_mip_level=m, mip_level_count=1) for m in range(dmips)]

        self._t = t
        self._v = v
        self._dims = (rw, rh, ow, oh, hw, hh, qw, qh, hzb_w, hzb_h, hzb_m, dmips)
        self._oit_t = self.r.oit.make_targets(rw, rh, ns)
        self._size_key = key
        self._bgs.clear()
        self._target_bgs.clear()
        self.reset_temporal()
        return rw, rh

    # ------------------------------------------------------------------ CPU state sync (fast!)
    def _sync_parts_and_looks(self, s, fs, vis, ghost, alpha) -> tuple[np.ndarray, int]:
        """Vectorized sync of PartState + FastLook buffers. O(1) no-op on camera orbit!"""
        r = self.r
        m = r.model
        ps = r._ps
        dag = self.dag
        n = len(m.parts)

        # Look state & selection/visibility key
        records = r._look_state(s, fs)
        chosen = frozenset(fs.selected)
        key = (
            r._xf, records,
            vis.tobytes() if hasattr(vis, "tobytes") else None,
            ghost.tobytes() if hasattr(ghost, "tobytes") else None,
            alpha.tobytes() if hasattr(alpha, "tobytes") else None,
            chosen, bool(fs.opaque_materials),
        )
        if self._part_key == key:
            return self._oit_idx_cached, self._feat_cached

        # Split opaque vs translucent across ALL parts (no CPU frustum test: GPU handles frustum in 0.03 ms!)
        all_in = np.ones(n, dtype=bool)
        opaque_idx, oit_idx = dtab.split_parts(ps, vis, ghost, alpha, bool(fs.opaque_materials), all_in)
        self._oit_idx_cached = oit_idx

        all_idx = np.arange(n, dtype=np.int64)
        xa = r._part_xf(all_idx)
        rec = r._look_recs(all_idx, s, fs, records)

        # Ensure FastLook GPU buffer holds all look records
        if self._look_buf is None or self._look_written < len(r._look_bytes):
            packed = _pack_fast_looks(r._look_bytes)
            if self._look_buf is not None:
                self._look_buf.destroy()
            self._look_buf = self.device.create_buffer_with_data(
                data=np.ascontiguousarray(packed), usage=BU.STORAGE | BU.COPY_DST, label="ms_looks",
            )
            self._look_written = len(r._look_bytes)
            self._bgs.pop("sh0", None)

        # Compute frame feature mask across opaque parts
        feat = 0
        if len(opaque_idx):
            for lk_i in np.unique(rec[opaque_idx]).tolist():
                feat |= r._look_feat[lk_i]
        self._feat_cached = feat

        # Pack PartState rows vectorized!
        arr = self._part_arr
        au = arr.view(np.uint32)
        arr[:n, 0:28] = xa["row"][:n]
        # Scale per part: max column norm of M[:3,:3]
        M = xa["M"][:n, :3, :3]
        scales = np.linalg.norm(M, axis=1).max(axis=1).astype(np.float32)
        arr[:n, 19] = scales
        au[:n, 23] = dag.part_cbase[:n]
        au[:n, 27] = dag.part_vbase[:n]

        items = ps.item[:n]
        au[:n, 28] = items.astype(np.uint32)
        au[:n, 29] = rec[:n].astype(np.uint32)

        is_op = np.zeros(n, dtype=np.uint32)
        if len(opaque_idx):
            is_op[opaque_idx] = 1
        if len(chosen) == 1:
            sel = (items == next(iter(chosen))).astype(np.uint32)
        elif chosen:
            sel = np.isin(items, np.fromiter(chosen, dtype=np.int64, count=len(chosen))).astype(np.uint32)
        else:
            sel = np.zeros(n, dtype=np.uint32)
        flags = (
            is_op
            | (xa["flip"][:n].astype(np.uint32) << np.uint32(1))
            | (sel << np.uint32(2))
            | (xa["noclip"][:n].astype(np.uint32) << np.uint32(3))
        )
        au[:n, 30] = flags
        au[:n, 31] = self._part_const_col[:n] if self._part_const_col is not None else np.uint32(0xFFFFFFFF)

        self.queue.write_buffer(self._mbuf["parts"], 0, np.ascontiguousarray(arr[:n]))
        self._part_key = key
        # Scene visibility/transform change invalidates temporal history cleanly
        self.reset_temporal()
        return oit_idx, feat

    # ------------------------------------------------------------------ bind group cache
    def _ensure_bgs(self, ping: int) -> None:
        d = self.device
        mb = self._mbuf
        v = self._v
        ub = self._ub
        prev = 1 - ping
        r = self.r

        if "c0" not in self._bgs:
            self._bgs["c0"] = d.create_bind_group(layout=self._bgls["c0"], entries=[
                {"binding": 0, "resource": _res_buf(ub["cf"])},
                {"binding": 1, "resource": _res_buf(mb["parts"])},
                {"binding": 2, "resource": _res_buf(mb["nodes"])},
                {"binding": 3, "resource": _res_buf(mb["active_nodes"])},
                {"binding": 4, "resource": _res_buf(mb["counters"])},
            ])
            self._bgs["c2"] = d.create_bind_group(layout=self._bgls["c2"], entries=[
                {"binding": 0, "resource": _res_buf(mb["indirect"])},
            ])
            for p_i in (0, 1):
                self._bgs[f"c1_{p_i}"] = d.create_bind_group(layout=self._bgls["c1"], entries=[
                    {"binding": 0, "resource": _res_buf(mb["clusters"])},
                    {"binding": 1, "resource": _res_buf(mb["vis_clusters"])},
                    {"binding": 2, "resource": _res_buf(mb["p2_cands"])},
                    {"binding": 3, "resource": v[f"hzb{p_i}"]},
                ])
                self._bgs[f"gat{p_i}"] = d.create_bind_group(layout=self._bgls["gat"], entries=[
                    {"binding": 0, "resource": _res_buf(mb["clusters"])},
                    {"binding": 1, "resource": _res_buf(mb["idx16"])},
                    {"binding": 2, "resource": _res_buf(mb["idxhi"])},
                    {"binding": 3, "resource": _res_buf(mb["vis_clusters"])},
                    {"binding": 4, "resource": _res_buf(mb["counters"])},
                    {"binding": 5, "resource": _res_buf(mb["compact_idx"])},
                    {"binding": 6, "resource": _res_buf(ub[f"gcfg{p_i}"])},
                ])
                self._bgs[f"vis{p_i}"] = d.create_bind_group(layout=self._bgls["vis"], entries=[
                    {"binding": 0, "resource": _res_buf(ub[f"vf{p_i + 1}"])},
                    {"binding": 1, "resource": _res_buf(mb["verts"])},
                    {"binding": 2, "resource": _res_buf(mb["block_part"])},
                    {"binding": 3, "resource": _res_buf(mb["parts"])},
                    {"binding": 4, "resource": _res_buf(mb["counters"])},
                ])
                hm = v[f"hzb{p_i}_mips"]
                self._bgs[f"hi{p_i}"] = d.create_bind_group(layout=self._bgls["hi"], entries=[
                    {"binding": 0, "resource": v["vis_depth"]},
                    {"binding": 1, "resource": hm[0]},
                ])
                self._bgs[f"hm{p_i}"] = [
                    d.create_bind_group(layout=self._bgls["hm"], entries=[
                        {"binding": 2, "resource": hm[k - 1]},
                        {"binding": 3, "resource": hm[k]},
                    ]) for k in range(1, len(hm))
                ]
            dm = v["depth_lo_mips"]
            self._bgs["dm"] = [
                d.create_bind_group(layout=self._bgls["hm"], entries=[
                    {"binding": 2, "resource": dm[k - 1]},
                    {"binding": 3, "resource": dm[k]},
                ]) for k in range(1, len(dm))
            ]
            self._bgs["g0"] = d.create_bind_group(layout=self._bgls["g0"], entries=[
                {"binding": 0, "resource": _res_buf(ub["gf"])},
                {"binding": 1, "resource": _res_buf(mb["compact_idx"])},
                {"binding": 2, "resource": _res_buf(mb["verts"])},
                {"binding": 3, "resource": _res_buf(mb["block_part"])},
                {"binding": 4, "resource": _res_buf(mb["parts"])},
                {"binding": 5, "resource": v["vis_id"]},
                {"binding": 6, "resource": v["vis_depth"]},
                {"binding": 7, "resource": _res_buf(mb["vis_clusters"])},
            ])
            for p_i in (0, 1):
                pr = 1 - p_i
                self._bgs[f"g1_{p_i}"] = d.create_bind_group(layout=self._bgls["g1"], entries=[
                    {"binding": 0, "resource": v[f"nd_lo{p_i}"]},
                    {"binding": 1, "resource": dm[0]},
                ])
                self._bgs[f"ao0_{p_i}"] = d.create_bind_group(layout=self._bgls["ao0"], entries=[
                    {"binding": 0, "resource": _res_buf(ub["aogi"])},
                    {"binding": 1, "resource": v[f"nd_lo{p_i}"]},
                    {"binding": 2, "resource": v["depth_lo"]},
                    {"binding": 3, "resource": v[f"hist{pr}"]},
                    {"binding": 4, "resource": v[f"ao_f{pr}"]},
                    {"binding": 5, "resource": v[f"nd_lo{pr}"]},
                    {"binding": 6, "resource": self._s_lin},
                    {"binding": 7, "resource": self._s_near},
                ])
                self._bgs[f"bl_h_{p_i}"] = d.create_bind_group(layout=self._bgls["bl"], entries=[
                    {"binding": 0, "resource": v["ao_raw"]},
                    {"binding": 1, "resource": v[f"nd_lo{p_i}"]},
                    {"binding": 2, "resource": v["ao_tmp"]},
                    {"binding": 3, "resource": v["gi_qtr"]},
                    {"binding": 4, "resource": self._s_lin},
                ])
                self._bgs[f"bl_v_{p_i}"] = d.create_bind_group(layout=self._bgls["bl"], entries=[
                    {"binding": 0, "resource": v["ao_tmp"]},
                    {"binding": 1, "resource": v[f"nd_lo{p_i}"]},
                    {"binding": 2, "resource": v[f"ao_f{p_i}"]},
                    {"binding": 3, "resource": v["gi_qtr"]},
                    {"binding": 4, "resource": self._s_lin},
                ])
            self._bgs["ao1"] = d.create_bind_group(layout=self._bgls["ao1"], entries=[
                {"binding": 0, "resource": v["ao_raw"]},
                {"binding": 1, "resource": v["gi_qtr"]},
            ])

        if "sh0" not in self._bgs:
            self._bgs["sh0"] = d.create_bind_group(layout=self._bgls["sh0"], entries=[
                {"binding": 0, "resource": _res_buf(ub["sg"])},
                {"binding": 1, "resource": _res_buf(mb["compact_idx"])},
                {"binding": 2, "resource": _res_buf(mb["verts"])},
                {"binding": 3, "resource": _res_buf(mb["block_part"])},
                {"binding": 4, "resource": _res_buf(mb["parts"])},
                {"binding": 5, "resource": _res_buf(self._look_buf)},
                {"binding": 6, "resource": _res_buf(mb["vcol"])},
            ])
        if self._pipe_n == 4 and "xcov" not in self._bgs:
            self._bgs["xcov"] = d.create_bind_group(layout=self._bgls["xcov"], entries=[
                {"binding": 0, "resource": _res_buf(ub["xcnt"])},
                {"binding": 2, "resource": v["xent"]},
                {"binding": 3, "resource": v["xidx"]},
            ])
            self._bgs["xarg"] = d.create_bind_group(layout=self._bgls["xarg"], entries=[
                {"binding": 0, "resource": _res_buf(ub["xcnt"])},
                {"binding": 1, "resource": _res_buf(ub["xargs"])},
                {"binding": 8, "resource": v["xcnt_t"]},
            ])
            self._bgs["xsh"] = d.create_bind_group(layout=self._bgls["xsh"], entries=[
                {"binding": 4, "resource": v["xent"]},
                {"binding": 5, "resource": v["xres"]},
                {"binding": 9, "resource": v["xcnt_t"]},
            ])
            self._bgs["xfs"] = d.create_bind_group(layout=self._bgls["xfs"], entries=[
                {"binding": 6, "resource": v["xidx"]},
                {"binding": 7, "resource": v["xres"]},
            ])

        env_id = (id(r.items_tex), id(r.env_spec))
        if self._bgs.get("sh1_key") != env_id:
            r._shade_bind_group()
            for p_i in (0, 1):
                self._bgs[f"sh1_{p_i}"] = d.create_bind_group(layout=self._bgls["sh1"], entries=[
                    {"binding": 0, "resource": v["vis_id"]},
                    {"binding": 1, "resource": r._items_v},
                    {"binding": 2, "resource": v[f"ao_f{p_i}"]},
                    {"binding": 3, "resource": v[f"nd_lo{p_i}"]},
                    {"binding": 4, "resource": r._spec_v},
                    {"binding": 5, "resource": r.post.s_env},
                    {"binding": 6, "resource": v["vis_depth"]},
                ])
            self._bgs["sh1_key"] = env_id

        res_key = (ping, prev)
        if f"res_{ping}" not in self._bgs:
            self._bgs[f"res_{ping}"] = d.create_bind_group(layout=self._bgls["res"], entries=[
                {"binding": 0, "resource": _res_buf(ub["res"])},
                {"binding": 1, "resource": v["hdr"]},
                {"binding": 2, "resource": v["vis_depth"]},
                {"binding": 3, "resource": v["item"]},
                {"binding": 4, "resource": v[f"hist{prev}"]},
                {"binding": 5, "resource": v[f"meta{prev}"]},
                {"binding": 6, "resource": self._oit_t["accum"].create_view() if self._oit_t else self._dummy_tex_v},
                {"binding": 7, "resource": self._oit_t["weight"].create_view() if self._oit_t else self._dummy_r16_v},
                {"binding": 8, "resource": self._s_lin},
            ])

    # ------------------------------------------------------------------ main frame
    def render_frame(self, target, size, out_size, camera, s, fs, vis, ghost, alpha, V, Pm, VP, campos, halves, lights, near, far) -> bool:
        """Execute the full Moonshot frame directly into `target` (out_size). `size` is the requested render resolution:
        the internal visibility buffer is `scale` times it and the readback targets (renderer.t) are exactly it.
        Returns True if handled."""
        r = self.r
        w, h = size
        ow, oh = out_size
        oit_idx, feat = self._sync_parts_and_looks(s, fs, vis, ghost, alpha)
        if not self.can_render_frame(w, h, False, feat):
            return False
        if not self.last_active:
            self.reset_temporal()

        n = self._msaa_samples()
        self._ensure_pipelines(n)
        rw, rh = self._ensure_targets(w, h, ow, oh, n)
        _, _, _, _, hw, hh, qw, qh, hzb_w, hzb_h, hzb_m, dmips = self._dims
        r._upload_item_state(fs, s, ghost, alpha)
        r._frame_feat = feat

        # Detect static vs moving camera (still MSAA frames reuse vis_id/vis_depth/compact_idx/xidx directly!).
        cam_key = (V.tobytes(), Pm.tobytes(), (w, h, ow, oh))
        vis_key = (cam_key, self.err_thresh, self._err_boost, self.occlusion)
        is_still = self._hist_valid and (cam_key == self._prev_cam_key)
        reuse_vis = bool(n and self._vis_valid and vis_key == self._vis_key)
        if n:
            self._still_count = _STILL_FRAMES       # MSAA mode: every frame is final (no history, no jitter)
        elif is_still:
            self._still_count = min(self._still_count + 1, _STILL_FRAMES)
        else:
            self._still_count = 0
        self._prev_cam_key = cam_key

        # Subpixel jitter: none in the MSAA mode; RGSS4 at scale=1.0 (exact 4x MSAA pattern), Halton8 for TAAU.
        if n:
            jx, jy = 0.0, 0.0
        elif self.scale >= 0.999:
            jx, jy = _RGSS4[self._frame_idx & 3]
        else:
            jx, jy = _HALTON8[self._frame_idx & 7]

        # Build exact NDC-translation jittered projection matrix (works identically for perspective AND ortho!)
        T_jit = np.eye(4, dtype=np.float64)
        T_jit[0, 3] = 2.0 * jx / rw
        T_jit[1, 3] = 2.0 * jy / rh
        Pm_jit = T_jit @ Pm
        VP_jit = Pm_jit @ V
        vp_jit_wgpu = GL_TO_WGPU_Z @ VP_jit             # un-negated Y (matches resolve/shade ndc_of)
        vp_unjit_wgpu = GL_TO_WGPU_Z @ VP               # un-negated Y
        vp_jit_rast = Y_FLIP @ vp_jit_wgpu              # Y-negated (matches vis raster & HZB)
        vp_cur_rast = Y_FLIP @ vp_unjit_wgpu

        inv_vp_jit = np.linalg.inv(vp_jit_wgpu)
        inv_V = np.linalg.inv(V)

        # Projection scale for screen-space error projection, in pixels of the requested render resolution (the classic
        # path's LOD uses the same).
        if camera.ortho:
            proj_scale = h / max(2.0 * float(halves[1]), 1e-6)
        else:
            proj_scale = 0.5 * h * abs(float(Pm[1, 1]))

        planes = _frustum_planes(VP)
        ping = self._ping
        prev = 1 - ping
        self._ensure_bgs(ping)

        # ---- Pack uniforms in-place (zero allocations!)
        # 1. CullFrame
        cf = self._cf_u
        cfu = cf.view(np.uint32)
        cf[0:16] = vp_jit_rast.T.reshape(-1)
        cf[16:32] = vp_cur_rast.T.reshape(-1)
        cf[32:48] = self._prev_vp_rast.T.reshape(-1)
        cf[48:64] = V.T.reshape(-1)
        cf[64:88] = planes.astype(np.float32).reshape(-1)
        cf[88:92] = (rw, rh, proj_scale, self.err_thresh * self._err_boost)
        cf[92:96] = (hzb_w, hzb_h, hzb_m, 1.0 if self._hzb_valid else 0.0)
        cfu[96:100] = (self.dag.n_nodes, self.dag.n_clusters, self._max_vis, 1 if camera.ortho else 0)
        self.queue.write_buffer(self._ub["cf"], 0, cf)

        # 2. VisFrame P1 & P2
        vf1 = self._vf_p1
        vf1[0:16] = vp_jit_rast.T.reshape(-1)
        vf1.view(np.uint32)[16:20] = (0, self._max_vis, 0, 0)
        self.queue.write_buffer(self._ub["vf1"], 0, vf1)
        vf2 = self._vf_p2
        vf2[0:16] = vf1[0:16]
        vf2.view(np.uint32)[16:20] = (1, self._max_vis, 0, 0)
        self.queue.write_buffer(self._ub["vf2"], 0, vf2)

        # 3. GeoFrame
        gf = self._gf_u
        gf[0:16] = vp_jit_wgpu.T.reshape(-1)
        gf[16:32] = V.T.reshape(-1)
        gf[32:36] = (rw, rh, w, h)          # zw: the readback targets' size (renderer.t)
        gf[36:40] = (halves[0], halves[1], near, far)
        gf.view(np.uint32)[40:44] = (1 if camera.ortho else 0, 0, 0, 0)
        self.queue.write_buffer(self._ub["gf"], 0, gf)

        # 4. AoGiU
        run_ao = bool(s.ao)
        if run_ao:
            radius = float(s.ao_radius or r._auto_ao_radius())
            ao_u = self._aogi_u
            ao_u[0:16] = inv_V.T.reshape(-1)
            ao_u[16:32] = self._prev_vp_unjit.T.reshape(-1)
            ao_u[32:36] = (halves[0], halves[1], radius, radius * 0.03)
            ao_u[36:40] = (1.6 * float(s.ao_strength), float(s.ao_large), float(s.ao_large_mix), 1.0 if s.bounce > 0 else 0.0)
            ao_u[40:44] = (float(self._frame_idx & 7), 1.0 if self._hist_valid else 0.0, 1.0 if camera.ortho else 0.0, float(dmips - 1))
            ao_u[44:48] = (hw, hh, rw, rh)
            self.queue.write_buffer(self._ub["aogi"], 0, ao_u)

        # 5. ShadeGlobal
        bg_bottom, bg_top, bg_spot, spot_strength, _ = r._backdrop(s)
        sg = self._sg_u
        sg[0:16] = vp_jit_wgpu.T.reshape(-1)
        sg[16:32] = V.T.reshape(-1)
        sg[32:35] = campos
        sg[35] = 1.0 if run_ao else 0.0
        sg[36:39] = camera.forward_dir() if hasattr(camera, "forward_dir") else camera.basis()[2]
        sg[39] = float(s.ao_direct)
        sg[40:44] = (float(s.env_diffuse), float(s.env_spec), float(s.bounce * s.light_scale), 6.0)
        from .renderer import FEAT_DETAIL
        sg[44:48] = (rw, rh, 1.0 if camera.ortho else 0.0, 1.0 if (feat & FEAT_DETAIL) else 0.0)
        for li in range(3):
            ldir, lrad, lsz, _ = lights[li]
            sg[48 + li * 4:51 + li * 4] = ldir
            sg[51 + li * 4] = lsz
            sg[60 + li * 4:63 + li * 4] = lrad
            sg[63 + li * 4] = 0.0
        sh = r.env_sh
        for k in range(9):
            sg[72 + k * 4:75 + k * 4] = sh[k]
            sg[75 + k * 4] = 0.0
        sg[108:111] = bg_bottom
        sg[111] = 0.0
        sg[112:115] = bg_top
        sg[115] = 0.0
        sg[116:119] = bg_top if bg_spot is None else bg_spot
        sg[119] = spot_strength
        sg[120:124] = (near, far, 0.0, 0.0)
        sg.view(np.uint32)[122] = np.uint32(self._x_reg_cap)
        self.queue.write_buffer(self._ub["sg"], 0, sg)

        # Optional OIT (translucent/ghost parts, e.g., axillary_skin or ghost mode!)
        oit_draws = None
        if len(oit_idx):
            r._level_arr, r._level_dict = r._lod_array(V, halves, camera.ortho, rh), None
            oit_draws = r._oit_frame(oit_idx, s, fs, ghost, alpha)
            if oit_draws is not None:
                if r._tab is None:
                    r._ensure_table(1, max(len(r._look_bytes), 1))
                clip_zeros = (np.zeros((3, 4), np.float32), (0, 0, 0), 0)
                sg_oit = r._global_uniforms(V, campos, lights, s, (rw, rh), camera, clip_zeros)
        else:
            r.oit.last_draws = 0

        # 6. ResolveU
        hov = fs.hovered + 1 if fs.hovered >= 0 else s.hovered
        hover_out = float(hov if s.hover_outline_on and hov - 1 not in fs.selected else 0)
        ru = self._res_u
        ru[0:16] = inv_vp_jit.T.reshape(-1)
        ru[16:32] = vp_unjit_wgpu.T.reshape(-1)
        ru[32:48] = self._prev_vp_unjit.T.reshape(-1)
        ru[48:52] = (rw, rh, ow, oh)
        ru[52:56] = (jx, jy, -1.0 if n else float(self._still_count), 1.0 if self._hist_valid else 0.0)
        ru[56:59] = s.outline
        ru[59] = hover_out
        ru[60:63] = s.hover_outline
        ru[63] = float(s.exposure)
        ru[64:68] = (max(1.5, oh / 540.0), 1.0 if oit_draws is not None else 0.0,
                     1.0 if (fs.selected or s.selected) else 0.0, 1.0 if s.tonemap else 0.0)
        self.queue.write_buffer(self._ub["res"], 0, ru)

        # ---- Encode ultra-lean command buffer!
        enc = self.device.create_command_encoder()
        ab = self.ab_open(enc, True)
        p = self._pipes
        bgs = self._bgs
        ind = self._mbuf["indirect"]
        v = self._v
        hzb_p2 = self._hzb_valid

        if not reuse_vis:
            self._nd_mask = 0
            self._dmip_valid = False
            self._cover_valid = False
            hzb_src = self._hzb_slot
            hzb_dst = 1 - hzb_src
            enc.clear_buffer(self._mbuf["counters"], 0, 64)

            # PASS 1: Nanite Coarse Node Cull + P1 Cluster LOD/Frustum/Prev-HZB Cull + P1 Gather (1 compute pass!)
            n_wg = (self.dag.n_nodes + 63) // 64
            gx_n = min(n_wg, GRID_W)
            gy_n = max(1, (n_wg + GRID_W - 1) // GRID_W)
            cp = enc.begin_compute_pass(**self._tw(0))
            cp.set_pipeline(p["cull_nodes"])
            cp.set_bind_group(0, bgs["c0"])
            cp.dispatch_workgroups(gx_n, gy_n, 1)
            cp.set_pipeline(p["args_nodes"])
            cp.set_bind_group(0, bgs["c0"])
            cp.set_bind_group(1, self._bg_empty)
            cp.set_bind_group(2, bgs["c2"])
            cp.dispatch_workgroups(1, 1, 1)
            cp.set_pipeline(p["cull_p1"])
            cp.set_bind_group(0, bgs["c0"])
            cp.set_bind_group(1, bgs[f"c1_{hzb_src}"])
            cp.dispatch_workgroups_indirect(ind, 0)
            cp.set_pipeline(p["fin_p1"])
            cp.set_bind_group(0, bgs["c0"])
            cp.set_bind_group(1, self._bg_empty)
            cp.set_bind_group(2, bgs["c2"])
            cp.dispatch_workgroups(1, 1, 1)
            cp.set_pipeline(p["gather"])
            cp.set_bind_group(0, bgs["gat0"])
            cp.dispatch_workgroups_indirect(ind, 16)
            cp.end()

            # PASS 2a: Visibility Raster Phase 1 (1 indirect indexed draw for entire model!)
            rp = enc.begin_render_pass(**self._tw(1),
                color_attachments=[{"view": v["vis_id"], "load_op": "clear", "store_op": "store", "clear_value": (0, 0, 0, 0)}],
                depth_stencil_attachment={"view": v["vis_depth"], "depth_load_op": "clear", "depth_store_op": "store",
                                          "depth_clear_value": 1.0},
            )
            rp.set_pipeline(p["vis_p1"])
            rp.set_bind_group(0, bgs["vis0"])
            rp.set_index_buffer(self._mbuf["compact_idx"], "uint32")
            rp.draw_indexed_indirect(ind, 32)
            rp.end()

            # PASS 2b: Build HZB, then Phase 2 Disoccluded Cull + Phase 2 Gather
            if self.occlusion:
                cp = enc.begin_compute_pass(**self._tw(2))
                cp.set_pipeline(p["hzb_init"])
                cp.set_bind_group(0, bgs[f"hi{hzb_dst}"])
                cp.dispatch_workgroups((hzb_w + 7) // 8, (hzb_h + 7) // 8, 1)
                mw, mh = hzb_w, hzb_h
                for bg_m in bgs[f"hm{hzb_dst}"]:
                    mw, mh = max(1, mw >> 1), max(1, mh >> 1)
                    cp.set_pipeline(p["hzb_mip"])
                    cp.set_bind_group(0, bg_m)
                    cp.dispatch_workgroups((mw + 7) // 8, (mh + 7) // 8, 1)
                if hzb_p2:
                    if self._qs is not None:
                        cp.end()
                        cp = enc.begin_compute_pass(**self._tw(3))
                    cp.set_pipeline(p["cull_p2"])
                    cp.set_bind_group(0, bgs["c0"])
                    cp.set_bind_group(1, bgs[f"c1_{hzb_dst}"])
                    cp.dispatch_workgroups_indirect(ind, 64)
                    cp.set_pipeline(p["fin_p2"])
                    cp.set_bind_group(0, bgs["c0"])
                    cp.set_bind_group(1, self._bg_empty)
                    cp.set_bind_group(2, bgs["c2"])
                    cp.dispatch_workgroups(1, 1, 1)
                    cp.set_pipeline(p["gather"])
                    cp.set_bind_group(0, bgs["gat1"])
                    cp.dispatch_workgroups_indirect(ind, 80)
                cp.end()
                self._hzb_slot = hzb_dst

            # PASS 2c: Visibility Raster Phase 2 (only when prev HZB was valid!)
            if hzb_p2:
                rp = enc.begin_render_pass(**self._tw(4),
                    color_attachments=[{"view": v["vis_id"], "load_op": "load", "store_op": "store"}],
                    depth_stencil_attachment={"view": v["vis_depth"], "depth_load_op": "load", "depth_store_op": "store"},
                )
                rp.set_pipeline(p["vis_p2"])
                rp.set_bind_group(0, bgs["vis1"])
                rp.set_index_buffer(self._mbuf["compact_idx"], "uint32")
                rp.draw_indexed_indirect(ind, 96)
                rp.end()

        # PASS 3 + 4: Half-Res Geo + Depth Mips + Temporal AO + Qtr GI + Tiled Blur (ALL IN ONE COMPUTE PASS!!)
        if run_ao:
            cp = enc.begin_compute_pass(**self._tw(5))
            if not reuse_vis or not (self._nd_mask & (1 << ping)):
                cp.set_pipeline(p["half_geo"])
                cp.set_bind_group(0, bgs["g0"])
                cp.set_bind_group(1, bgs[f"g1_{ping}"])
                cp.dispatch_workgroups((hw + 7) // 8, (hh + 7) // 8, 1)
                self._nd_mask |= 1 << ping
            if not reuse_vis or not self._dmip_valid:
                dw, dh = hw, hh
                for bg_d in bgs["dm"]:
                    dw, dh = max(1, dw >> 1), max(1, dh >> 1)
                    cp.set_pipeline(p["dmip"])
                    cp.set_bind_group(0, bg_d)
                    cp.dispatch_workgroups((dw + 7) // 8, (dh + 7) // 8, 1)
                self._dmip_valid = True
            cp.set_pipeline(p["ao_lo"])
            cp.set_bind_group(0, bgs[f"ao0_{ping}"])
            cp.set_bind_group(1, bgs["ao1"])
            cp.dispatch_workgroups((hw + 7) // 8, (hh + 7) // 8, 1)
            cp.set_pipeline(p["gi_qtr"])
            cp.set_bind_group(0, bgs[f"ao0_{ping}"])
            cp.set_bind_group(1, bgs["ao1"])
            cp.dispatch_workgroups((qw + 7) // 8, (qh + 7) // 8, 1)
            cp.set_pipeline(p["blur_h"])
            cp.set_bind_group(0, self._bg_empty)
            cp.set_bind_group(1, self._bg_empty)
            cp.set_bind_group(2, bgs[f"bl_h_{ping}"])
            cp.dispatch_workgroups((hw + 63) // 64, hh, 1)
            cp.set_pipeline(p["blur_v"])
            cp.set_bind_group(0, self._bg_empty)
            cp.set_bind_group(1, self._bg_empty)
            cp.set_bind_group(2, bgs[f"bl_v_{ping}"])
            cp.dispatch_workgroups((hw + 7) // 8, (hh + 15) // 16, 1)
            cp.end()

        # PASS 5a: 4x MSAA split coverage + extra-sample compute shade (reuses classification on still frames!)
        if n == 4:
            run_cover = not reuse_vis or not self._cover_valid
            if run_cover:
                enc.clear_buffer(self._ub["xcnt"], 0, 64)
            cp = enc.begin_compute_pass(**self._tw(6))
            if run_cover:
                cp.set_pipeline(p["cover4"])
                cp.set_bind_group(0, bgs["sh0"])
                cp.set_bind_group(1, bgs[f"sh1_{ping}"])
                cp.set_bind_group(2, bgs["xcov"])
                cp.dispatch_workgroups((rw + 7) // 8, (rh + 7) // 8, 1)
                cp.set_pipeline(p["x_args"])
                cp.set_bind_group(0, bgs["sh0"])
                cp.set_bind_group(1, self._bg_empty)
                cp.set_bind_group(2, bgs["xarg"])
                cp.dispatch_workgroups(1, 1, 1)
                self._cover_valid = True
            cp.set_pipeline(p["x_shade"])
            cp.set_bind_group(0, bgs["sh0"])
            cp.set_bind_group(1, bgs[f"sh1_{ping}"])
            cp.set_bind_group(2, bgs["xsh"])
            cp.dispatch_workgroups_indirect(self._ub["xargs"], 0)
            cp.end()

        # PASS 5b: Direct Shade + Inline 4-Tap Bilateral AO/GI
        rp = enc.begin_render_pass(**self._tw(7),
            color_attachments=[
                {"view": v["hdr"], "load_op": "clear", "store_op": "store", "clear_value": (0, 0, 0, 1)},
                {"view": v["item"], "load_op": "clear", "store_op": "store", "clear_value": (0, 0, 0, 0)},
            ],
        )
        rp.set_pipeline(p["shade"])
        rp.set_bind_group(0, bgs["sh0"])
        rp.set_bind_group(1, bgs[f"sh1_{ping}"])
        if n == 4:
            rp.set_bind_group(2, bgs["xfs"])
        rp.draw(3)
        rp.end()

        # PASS 5c: Optional OIT (translucent / ghost parts) using vis_depth at internal resolution (rw, rh)!
        if oit_draws is not None:
            r._shade_bind_group()
            r.oit.encode_parts(
                enc, **oit_draws, looks=r._look_bytes, glob=sg_oit, glob_runs=r._sg_runs,
                texture=r._texture_view, size=(rw, rh), samples=max(n, 1), depth_view=v["vis_depth"],
                targets=self._oit_t, items=r._items_v, spec=r._spec_v, vp_wgpu=vp_jit_wgpu,
                anim_tab=r.anim_section(),
                timestamps=(self._qs, 2 * _OIT_PASS, 2 * _OIT_PASS + 1) if self._qs is not None else None,
            )

        # PASS 6: Fused TAA/TAAU + OIT Composite + PBR-Neutral Tonemap + sRGB + Outlines + Y-Flip -> target!
        t_view = self._target_bgs.get(id(target))
        if t_view is None or t_view[0] is not target:
            if len(self._target_bgs) >= 8:
                self._target_bgs.clear()
            t_view = (target, target.create_view())
            self._target_bgs[id(target)] = t_view
        rp = enc.begin_render_pass(**self._tw(9),
            color_attachments=[
                {"view": t_view[1], "load_op": "clear", "store_op": "store", "clear_value": (0, 0, 0, 1)},
                {"view": v[f"hist{ping}"], "load_op": "clear", "store_op": "store", "clear_value": (0, 0, 0, 1)},
                {"view": v[f"meta{ping}"], "load_op": "clear", "store_op": "store", "clear_value": (0, 0, 0, 0)},
            ],
        )
        rp.set_pipeline(p["resolve"])
        rp.set_bind_group(0, bgs[f"res_{ping}"])
        rp.draw(3)
        rp.end()

        # Only an HZB-culled pass (or occlusion-off) is complete for still reuse and overflow detection: a cold-start
        # pass without HZB draws every frustum cluster and can overflow on 20-44M-tri models before HZB runs on frame 2.
        complete_vis = hzb_p2 or not self.occlusion
        stat = self._stat_slot() if (not reuse_vis and complete_vis
                                     and (not self._vis_valid or self._frame_idx % 4 == 0)) else None
        if stat is not None:
            enc.copy_buffer_to_buffer(self._mbuf["counters"], 0, stat[0], 0, 32)
        if self._qs is not None:
            occ = self.occlusion
            ran = (not reuse_vis, not reuse_vis, not reuse_vis and occ, not reuse_vis and occ and hzb_p2,
                   not reuse_vis and hzb_p2, run_ao, n == 4, True, oit_draws is not None, True)
            for i, on in enumerate(ran):
                if not on:
                    enc.begin_compute_pass(**self._tw(i)).end()
            enc.resolve_query_set(self._qs, 0, 2 * len(_PASSES), self._qbuf, 0)
        self.ab_close(enc, ab)
        self.queue.submit([enc.finish()])
        if self._qs is not None:
            ts = np.frombuffer(bytes(self.queue.read_buffer(self._qbuf, 0, 16 * len(_PASSES))), dtype=np.uint64).astype(np.float64)
            kk = float(getattr(r, "ts_period_ns", 1.0)) * 1e-6
            self.timings = {k: float(ts[2 * i + 1] - ts[2 * i]) * kk if ran[i] else 0.0 for i, k in enumerate(_PASSES)}
            self.timings["total_ms"] = sum(self.timings.values())
        if stat is not None:
            stat[1] = stat[0].map_async(_map_read_mode(stat[0]))
            stat[2] = self._err_boost

        # Advance temporal state
        self._prev_vp_unjit = vp_unjit_wgpu
        if not reuse_vis:
            self._prev_vp_rast = vp_cur_rast
            self._hzb_valid = self.occlusion
            self._vis_valid = bool(n and complete_vis)
            self._vis_key = vis_key
        self._ping = 1 - ping
        self._frame_idx += 1
        self._hist_valid = True
        self.need_readback = True
        self.last_active = True
        r.culled_frame = True
        self._poll_stats()
        r.drawn_tris = self.drawn_tris
        r.frame_ok = True
        return True

    def _tw(self, i: int) -> dict:
        """timestamp_writes of pass i of _PASSES while profiling, else nothing."""
        if self._qs is None:
            return {}
        return {"timestamp_writes": {"query_set": self._qs, "beginning_of_pass_write_index": 2 * i,
                                     "end_of_pass_write_index": 2 * i + 1}}

    # ------------------------------------------------------------------ drawn-triangle counters (never waits)
    def _stat_slot(self):
        for s in self._stat_ring:
            if s[1] is None:
                return s
        if len(self._stat_ring) < 4:
            s = [self.device.create_buffer(size=32, usage=BU.MAP_READ | BU.COPY_DST, label="ms_stats_rb"), None, 1.0]
            self._stat_ring.append(s)
            return s
        return None

    def _poll_stats(self) -> None:
        """Counters of the latest sampled frame: triangles sent (visible clusters of both phases x 64), and overflow of the
        visible / phase-2 lists. An overflowing list drops clusters (holes, missing parts): coarsen the LOD for this model,
        and give the model to the classic path when even _MAX_ERR_BOOST does not fit."""
        for s in self._stat_ring:
            event = getattr(s[1], "_thread_event", None)
            if event is None or not event.is_set():
                continue
            promise, s[1] = s[1], None
            try:
                promise.sync_wait()
                c = np.frombuffer(bytes(s[0].read_mapped(copy=False)), dtype=np.uint32)
                p1 = min(int(c[1]), self._max_vis)
                self.drawn_tris = (p1 + min(int(c[3]), self._max_vis - p1)) * nanite_dag.CLUSTER_TRIS
                overflow = int(c[4]) > 0 or int(c[2]) > self._max_vis
            finally:
                if s[0].map_state == "mapped":
                    s[0].unmap()
            if overflow and self.ready and s[2] == self._err_boost:     # samples taken before the last boost don't count
                self._err_boost *= 1.5
                self.reset_temporal()
                if self._err_boost > _MAX_ERR_BOOST:
                    log.warning("moonshot: visible cluster list overflows (%d clusters); classic path for this model", self._max_vis)
                    self.ready = False
                else:
                    log.info("moonshot: visible cluster list overflow; LOD error x%.2f", self._err_boost)

    # ------------------------------------------------------------------ lazy on-demand readback
    def ensure_readback(self) -> None:
        """Lazily populate renderer.t['tri', 'id', 'nd'] at the render resolution when pick/labels/read_* is called."""
        if not self.need_readback or not self.ready:
            return
        r = self.r
        if not r.t or "tri" not in r.v:
            return
        enc = self.device.create_command_encoder()
        rp = enc.begin_render_pass(
            color_attachments=[
                {"view": r.v["tri"], "load_op": "clear", "store_op": "store", "clear_value": (0, 0, 0, 0)},
                {"view": r.v["id"], "load_op": "clear", "store_op": "store", "clear_value": (0, 0, 0, 0)},
                {"view": r.v["nd"], "load_op": "clear", "store_op": "store", "clear_value": (0, 0, 0, 0)},
            ],
        )
        rp.set_pipeline(self._pipes["readback"])
        rp.set_bind_group(0, self._bgs["g0"])
        rp.draw(3)
        rp.end()
        self.queue.submit([enc.finish()])
        self.need_readback = False

    def triangle_info(self, ids) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(part, DAG level, original triangle) int64 arrays of readback triangle ids (global cluster * 64 + triangle + 1,
        0 = background), -1 where unknown. Level-0 triangles map back to model.indices[part.first:...] through the build's
        Morton order; coarser levels are simplified triangles with no original number (-1)."""
        ids = np.asarray(ids, dtype=np.uint32)
        part = np.full(ids.shape, -1, dtype=np.int64)
        level = np.full(ids.shape, -1, dtype=np.int64)
        tri = np.full(ids.shape, -1, dtype=np.int64)
        dag, model = self.dag, self.r.model
        if dag is None or model is None:
            return part, level, tri
        k = ids.astype(np.int64) - 1
        ci = k >> 6
        ok = (k >= 0) & (ci < dag.n_clusters)
        cl = dag.clusters[ci[ok]]
        t_in = k[ok] & 63
        live = t_in < ((cl[:, 10] >> np.uint32(16)) & np.uint32(0xFF))
        ok[ok] = live
        cl, t_in, c_ok = cl[live], t_in[live], ci[ok]
        p = (cl[:, 10] & np.uint32(0xFFFF)).astype(np.int64)
        lv = cl[:, 15].astype(np.int64)
        part[ok], level[ok] = p, lv
        if self._first_cl is None:
            # Clusters are stored part by part, level 0 first, so a part's first cluster opens its level-0 run.
            self._first_cl = np.searchsorted(dag.clusters[:, 10] & np.uint32(0xFFFF), np.arange(dag.n_parts, dtype=np.uint32))
        orig = np.full(len(p), -1, dtype=np.int64)
        for pi in np.unique(p[lv == 0]).tolist():
            sel = (p == pi) & (lv == 0)
            stored = (c_ok[sel] - int(self._first_cl[pi])) * nanite_dag.CLUSTER_TRIS + t_in[sel]
            orig[sel] = self._l0_order(model, pi)[stored]
        tri[ok] = orig
        return part, level, tri

    def _l0_order(self, model, pi: int) -> np.ndarray:
        """Level-0 stored triangle -> original triangle of part `pi` (the build's Morton order, recomputed on demand)."""
        order = self._tri_order.get(pi)
        if order is None:
            p = model.parts[pi]
            vb, vc = int(p.vertex_base), int(p.vertex_count)
            pos = np.asarray(model.vertices[vb:vb + vc, 0:3], dtype=np.float32)
            tris = np.asarray(model.indices[p.first:p.first + p.count], dtype=np.uint32).reshape(-1, 3) - np.uint32(vb)
            lo = pos.min(axis=0).astype(np.float64)
            span = np.maximum(pos.max(axis=0).astype(np.float64) - lo, 1e-12)
            order = self._tri_order[pi] = nanite_dag._morton_order_tris(pos, tris, lo, span).astype(np.int64)
        return order
