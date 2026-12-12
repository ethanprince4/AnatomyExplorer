"""WgpuRenderer: the model viewer's frame on wgpu (static scenes), with compact GPU geometry and a visibility buffer.

The pass order, targets, formats and uniform values are those of the GL renderer's ``render`` (app/viewer/renderer.py):

  backdrop          full-screen gradient (GL: drawn into the MSAA colour buffer, so every uncovered sample holds it)
  visibility pass   one indexed draw per part (split every 2**prim_bits triangles) into an MSAA id target
                    (r32uint, or rgba8uint when r32uint cannot be multisampled) plus depth32float:
                    id = (draw_slot << prim_bits) | primitive_index, slot 0 = background. Rendered bottom-up with GL's
                    row order and sample pattern.
  geometry resolve  (resolve.wgsl fs_geom) GL's single-sample pre-pass: for each pixel the front-most triangle among those
                    of its samples that contains the pixel CENTRE; none: background, or, when every sample is covered, the
                    triangle of sample 0 extrapolated to the centre. Writes tri (r32uint), id (rg32float:
                    item + 1, flags) and nd (rgba32float: view-space normal, linear depth).
  SSAO + blur       post.py, reading the previous frame's resolved colour (`opaque`) exactly as GL's u_prev
  shaded resolve    (resolve.wgsl fs_shade) GL's MSAA colour buffer, resolved: each distinct triangle of a pixel's samples is
                    shaded once at the pixel centre (shading.wgsl, explicit quad derivatives) and weighted by the samples it
                    covers; uncovered samples hold the backdrop; 16-bit float like GL's buffer. Written to `opaque`.
  composite         post.py (accum / weight are zero: no translucent items yet)
  final             flips the GL-ordered picture into the target and scales it to out_size.

All intermediate textures keep GL's row order (row 0 = bottom); the target and every readback array are top row first.

Cut faces (caps.py): see the cap steps in render(). Refused by set_model (NotImplementedError, the Qt view then builds the
OpenGL viewport): alpha-cut textures. Not supported: the vertex-pulling raster path for adapters without
"primitive-index".
"""
from __future__ import annotations

import logging
import math
import operator
import os
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import wgpu

from app.viewer import lod as _lod
from app.viewer.camera import OrbitCamera
from app.viewer.environment import make_env, sh9_irradiance
from app.viewer.model import ViewerModel
from app.viewer.renderer import (DEFAULT_RIG, DEFAULT_WORLD, FrameState, Renderer as _GL, Settings,  # noqa: F401
                                 _frustum_planes, _look_key, _transparent_pass, backdrop_linear)
from . import cutclass
from . import drawtable as dtab
from . import geometry as geo
from .caps import CapPasses
from .clusters import ClusterError
from .cull import ClipState, ClusterCuller, FrameParts
from .cull_policy import CullGovernor
from .moonshot import MoonshotEngine
from .oit import OitPass
from .post import PostPasses, depth_mip_levels, pack_backdrop
from .program_cache import program_cache
from .split_coverage import CoverageSplit, eligible as coverage_eligible
from .shading_uniforms import FIELD_BY_NAME, SIZE as SHADE_SIZE, pack_shading_uniforms

log = logging.getLogger("anatomy.gpu")
WGSL = Path(__file__).with_name("wgsl")
BU, TU, SS = wgpu.BufferUsage, wgpu.TextureUsage, wgpu.ShaderStage
FRAME_BYTES = 240
DRAW_FLOATS = dtab.DRAW_FLOATS
PTAB_STRIDE = 20
STORAGE_PER_STAGE = 6                     # at most this many storage buffers bound by any stage of any pipeline (the Metal floor is 8)
MAX_PAGES = STORAGE_PER_STAGE - 2        # the resolve binds the table buffer, the culler's decode table and up to MAX_PAGES page buffers
CULL_MIN_TRIS = 1_000_000                # drawn triangles from which the cluster culler runs (ANATOMY_CULL=auto); see docs/renderer-perf
CULL_LAY_BYTES = 80                      # CullLay (wgsl/cull_tables.wgsl): five vec4<u32>
DEC_CRO, DEC_LAY = 8, 9                  # bindings of the decode tables in the resolve's group 2
SHADE_WORDS = SHADE_SIZE // 4
TAB_ALIGN = 64                           # words (256 bytes: the storage offset alignment limit's upper bound)
GL_TO_WGPU_Z = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0.5, 0.5], [0, 0, 0, 1]], dtype=np.float64)
DRAW_NOCLIP, DRAW_MIRRORED, DRAW_SELECTED = dtab.DRAW_NOCLIP, dtab.DRAW_MIRRORED, dtab.DRAW_SELECTED
_ITEM_CLIP = operator.attrgetter("clip")
_PART_VISIBLE = operator.attrgetter("visible")
ID_FORMATS = ("r32uint", "rgba8uint")
ADD = {"operation": "add", "src_factor": "one", "dst_factor": "one"}

# ShadeU fields that belong to a part's look / transform (GL sets them per draw); everything else is frame-wide.
PER_PART = ("u_flip", "u_noclip", "u_weight", "u_batched", "u_base", "u_alpha", "u_rough", "u_metal", "u_f0", "u_wrap",
            "u_emis", "u_use_vcol", "u_alpha_cut", "u_has_tex", "u_stripe", "u_stripe_p", "u_shorten", "u_stripe_a",
            "u_stripe_b", "u_mottle", "u_mottle_p", "u_mottle_a", "u_mottle_b", "u_detail_on", "u_detail", "u_highlight",
            "u_highlight_col")
assert all(n in FIELD_BY_NAME for n in PER_PART)


class RendererError(RuntimeError):
    pass


class _Null:
    """Stands in for the GL textures the GL renderer's uniform code touches."""
    layers = 6

    def use(self, *a, **k):
        return None


class _Rec(dict):
    """A uniform recorder: the GL renderer's `u(name, value)` calls land in a dict."""

    def __init__(self):
        super().__init__()
        # GL's code writes the SH coefficients raw through the program member: prog.get("u_sh").write(bytes)
        self.prog = SimpleNamespace(get=lambda name, default=None: self if name == "u_sh" else default)

    def __call__(self, name, value):
        self[name] = value

    def write(self, data):
        self["u_sh"] = np.frombuffer(data, dtype=np.float32).reshape(9, 3).copy()


def _max_samples(device, fmt):
    """Largest sample count (8, 4, 2) the device can create for both `fmt` and depth32float, else 1."""
    for n in (8, 4, 2):
        try:
            for f in (fmt, "depth32float"):
                device.create_texture(size=(8, 8, 1), format=f, sample_count=n, usage=TU.RENDER_ATTACHMENT)
            return n
        except Exception:
            continue
    return 1


def _prelude_ids(id_fmt):
    """WGSL for the visibility module: the id output type."""
    if id_fmt == "r32uint":
        return "alias IdOut = u32;\nfn pack_id(id: u32) -> IdOut { return id; }"
    return ("alias IdOut = vec4<u32>;\n"
            "fn pack_id(id: u32) -> IdOut { return vec4<u32>(id & 255u, (id >> 8u) & 255u, (id >> 16u) & 255u, id >> 24u); }")


# The resolve reads ids through these: an id written by the culler (bit 31 set, cull_decode.wgsl) becomes the renderer's own
# (draw slot << bits) | primitive, so everything after the load is the same code as for plain ids.
_DECODE_IDS = """fn decode_id(raw: u32) -> u32 {
    if (cull_is_culled(raw)) {
        let d = cull_decode(raw, frame.info.x);
        return (d.x << frame.info.x) | d.y;
    }
    return raw;
}
fn load_id(p: vec2<i32>, s: i32) -> u32 { return decode_id(load_id_raw(p, s)); }"""


def _decode_wgsl():
    """cull_tables.wgsl + cull_decode.wgsl with the decode group moved into group 2 of the resolve (bindings DEC_CRO, DEC_LAY)."""
    dec = _read_text("cull_decode.wgsl")
    for b, to in ((0, DEC_CRO), (1, DEC_LAY)):
        old = f"@group(__GROUP__) @binding({b})"
        assert dec.count(old) == 1
        dec = dec.replace(old, f"@group(2) @binding({to})")
    assert "__GROUP__" not in re.sub(r"//.*", "", dec)
    return _read_text("cull_tables.wgsl") + "\n" + dec


def _prelude_resolve(id_fmt, samples, n_pages, page0, compressed=False):
    """Generated WGSL for the resolve module: sample access (group 2) and the pages of one pass (group 3, geometry.geom_prelude)."""
    out = [f"const SAMPLES: u32 = {samples}u;"]
    ms = samples > 1
    ty_id = "texture_multisampled_2d<u32>" if ms else "texture_2d<u32>"
    out.append(f"@group(2) @binding(0) var vis_id: {ty_id};")
    out.append("@group(2) @binding(2) var bg_tex: texture_2d<f32>;")
    out.append(("@group(2) @binding(6) var vis_depth: texture_depth_multisampled_2d;" if ms else
                "@group(2) @binding(6) var vis_depth: texture_depth_2d;") + "\n@group(2) @binding(7) var cap_col: texture_2d<f32>;")
    out.append(f"fn load_depth(p: vec2<i32>, s: i32) -> f32 {{ return textureLoad(vis_depth, p, {'s' if ms else '0'}); }}")
    out.append("@group(1) @binding(0) var<uniform> pass_info: vec4<u32>;")
    out.append("const CAP_SAMPLE: u32 = 0xffffffffu;\n"
               "fn q24(x: f32) -> f32 { return round(clamp(x, 0.0, 1.0) * 16777215.0) / 16777215.0; }\n"
               "fn cap_covers(zp: f32, sample_depth: f32) -> bool { return zp > 0.0 && q24(zp) < q24(sample_depth); }")
    s = "s" if ms else "0"
    if id_fmt == "r32uint":
        out.append(f"fn load_id_raw(p: vec2<i32>, s: i32) -> u32 {{ return textureLoad(vis_id, p, {s}).x; }}")
    else:
        out.append(f"fn load_id_raw(p: vec2<i32>, s: i32) -> u32 {{ let v = textureLoad(vis_id, p, {s}); "
                   f"return v.x | (v.y << 8u) | (v.z << 16u) | (v.w << 24u); }}")
    out.append(_DECODE_IDS)
    out.append(f"const GROUP_PAGE0: u32 = {page0}u;\nconst GROUP_PAGES: u32 = {n_pages}u;")
    out.append(geo.geom_prelude(n_pages, 3, 0, compressed=compressed))
    return "\n".join(out)


# Surface features of a look that shading.wgsl can switch off per pipeline (its `override FEAT_*` constants).
FEAT_STRIPE, FEAT_MOTTLE, FEAT_TEX, FEAT_DETAIL = 1, 2, 4, 8
FEAT_MORPH, FEAT_ANIM = 16, 32        # morph.wgsl: some drawn item has a morph weight / procedural animation (frame level, not per look)
FEAT_ALL = 15
FEAT_FRAME_ALL = FEAT_ALL | FEAT_MORPH | FEAT_ANIM      # every switch on (nothing compiled out)
_FEAT_NAMES = (("FEAT_STRIPE", FEAT_STRIPE), ("FEAT_MOTTLE", FEAT_MOTTLE), ("FEAT_TEX", FEAT_TEX), ("FEAT_DETAIL", FEAT_DETAIL))
_MORPH_NAMES = (("FEAT_MORPH", FEAT_MORPH), ("FEAT_ANIM", FEAT_ANIM))


AO_SCALES = {"full": (1, 1), "gi": (1, 2), "half": (2, 2)}      # ANATOMY_AO_SCALE -> (ao_scale, gi_scale) of PostPasses


def ao_gi_scales():
    """(ao_scale, gi_scale) for PostPasses: ANATOMY_AO_SCALE = full (AO and GI at full resolution, the GL picture), gi
    (default: AO full, the GI term at half resolution) or half (both at half). See docs/renderer-perf/port-changes.md."""
    v = os.environ.get("ANATOMY_AO_SCALE", "gi").strip().lower() or "gi"
    if v not in AO_SCALES:
        log.warning("ANATOMY_AO_SCALE=%r is not one of %s; using 'gi'", v, "/".join(AO_SCALES))
        v = "gi"
    return AO_SCALES[v]


def ao_far_mips():
    """PostPasses.far_mips: far SSAO taps read a coarser level of the depth texture, so the pass costs the same at any
    zoom (default on). ANATOMY_AO_DEPTH_MIPS = 0 / off / no / false puts every tap back on the full-size depth."""
    return os.environ.get("ANATOMY_AO_DEPTH_MIPS", "1").strip().lower() not in ("0", "off", "no", "false")


def _look_features(rec):
    """FEAT_* bits of a look record: the features whose per-look uniform switch is on."""
    return ((FEAT_STRIPE if int(rec.get("u_stripe", 0)) == 1 else 0) | (FEAT_MOTTLE if int(rec.get("u_mottle", 0)) == 1 else 0)
            | (FEAT_TEX if int(rec.get("u_has_tex", 0)) == 1 else 0) | (FEAT_DETAIL if int(rec.get("u_detail_on", 0)) == 1 else 0))


def _apply_look_wgsl():
    """apply_look(rec) selects the look record `rec` (a ShadeU in the `looks` section of the table buffer): it only sets the
    private word offset `cur_lb`. Each per-part field has a reader lk_<name>() that loads it from the table where it is used,
    bit-exact (floats and ints are bitcast); see _su_reads. No copy of the 624-byte ShadeU is made."""
    lines = ["fn apply_look(rec: u32) {", f"    cur_lb = tinfo.z + rec * {SHADE_WORDS}u;", "}"]
    for n in PER_PART:
        f = FIELD_BY_NAME[n]
        w = f.offset // 4
        ty = {"f32": "f32", "i32": "i32", "u32": "u32"}[f.base]
        if f.shape == ():
            lines.append(f"fn lk_{n}() -> {ty} {{ return bitcast<{ty}>(tab_w(cur_lb + {w}u)); }}")
        else:
            k = f.shape[0]
            parts = ", ".join(f"bitcast<{ty}>(tab_w(cur_lb + {w + j}u))" for j in range(k))
            lines.append(f"fn lk_{n}() -> vec{k}<{ty}> {{ return vec{k}<{ty}>({parts}); }}")
    return "\n".join(lines)


def _su_reads(src):
    """Rewrite every `su.u_x` of the resolve module: per-part fields (PER_PART) -> lk_u_x() (read from the look record of the
    shaded part), the rest -> sg.u_x (the frame-wide uniform). The values are those of the former private copy
    (`su = sg; apply_look(rec)` overwrote exactly the PER_PART fields), but the compiler loads them where they are used
    instead of holding or spilling a 624-byte copy per shaded triangle (docs/renderer-perf/port-changes.md)."""
    return re.sub(r"\bsu\.(u_\w+)", lambda m: (f"lk_{m.group(1)}()" if m.group(1) in PER_PART else f"sg.{m.group(1)}"), src)


def _read_text(name):
    return (WGSL / name).read_text(encoding="utf-8")


def _entry(binding, kind, vis, **kw):
    e = {"binding": binding, "visibility": vis}
    if kind == "u":
        e["buffer"] = {"type": "uniform"}
    elif kind == "r":
        e["buffer"] = {"type": "read-only-storage"}
    elif kind == "w":
        e["buffer"] = {"type": "storage"}
    elif kind == "tu":
        e["texture"] = {"sample_type": "uint", "view_dimension": "2d", "multisampled": kw.get("ms", False)}
    elif kind == "tf":
        e["texture"] = {"sample_type": "unfilterable-float", "view_dimension": "2d"}
    elif kind == "tl":
        e["texture"] = {"sample_type": "float", "view_dimension": "2d"}
    elif kind == "td":
        e["texture"] = {"sample_type": "depth", "view_dimension": "2d", "multisampled": kw.get("ms", False)}
    elif kind == "ta":
        e["texture"] = {"sample_type": "float", "view_dimension": "2d-array"}
    elif kind == "s":
        e["sampler"] = {"type": "filtering"}
    return e


def _srgb_to_linear(c):
    c = c.astype(np.float32) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb8(c):
    c = np.clip(c, 0.0, 1.0)
    return np.rint(np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055) * 255.0).astype(np.uint8)


def mip_chain(rgba):
    """(h, w, 4) uint8 sRGB+alpha -> all mip levels down to 1x1, 2x2 box filtered in linear light (alpha linear), the size
    halving (rounded down) per level as GL's glGenerateMipmap."""
    levels = [rgba]
    cur = rgba
    while cur.shape[0] > 1 or cur.shape[1] > 1:
        h, w = cur.shape[:2]
        h2, w2 = max(h // 2, 1), max(w // 2, 1)
        lin = np.empty((h, w, 4), np.float32)
        lin[..., :3] = _srgb_to_linear(cur[..., :3])
        lin[..., 3] = cur[..., 3] / 255.0
        if h % 2 == 0 and w % 2 == 0:
            small = lin.reshape(h2, 2, w2, 2, 4).mean(axis=(1, 3))
        else:                                   # odd sizes: area average of each destination texel's source span
            ys = np.linspace(0, h, h2 + 1).astype(int)
            xs = np.linspace(0, w, w2 + 1).astype(int)
            small = np.empty((h2, w2, 4), np.float32)
            for j in range(h2):
                for i in range(w2):
                    small[j, i] = lin[ys[j]:max(ys[j + 1], ys[j] + 1), xs[i]:max(xs[i + 1], xs[i] + 1)].mean(axis=(0, 1))
        nxt = np.empty((h2, w2, 4), np.uint8)
        nxt[..., :3] = _linear_to_srgb8(small[..., :3])
        nxt[..., 3] = np.rint(np.clip(small[..., 3], 0, 1) * 255.0).astype(np.uint8)
        levels.append(nxt)
        cur = nxt
    return levels


def _align(n, a=256):
    return (n + a - 1) // a * a


def _geometry_for_model(model, sink_factory, page_bytes, max_pages, cluster_order, compress):
    """Load GPU pages from the per-user store, populating it on a miss; retain the normal build as fallback.

    The store has its own identity and shaping checks. Models without a prepared identity (and animated models) simply
    take the existing build path. Cache failures are deliberately misses: a failed partial upload is abandoned with
    its sink, so the normal build cannot inherit staged writes to destroyed buffers.
    """
    from . import page_cache, prep

    key = page_cache.make_key(model, page_bytes, max_pages, cluster_order, compress)
    sink = sink_factory()
    attempt = prep.take_pages(model, prep.PageRequest.actual(page_bytes, max_pages, cluster_order, compress), key, sink)
    if attempt is not None:
        try:
            if attempt.pages is not None:
                geom = page_cache.load(model, sink, page_bytes, max_pages=max_pages, cluster_order=cluster_order,
                                       compress=compress, key=key, prepared=attempt.pages)
                if geom is not None:
                    return geom
        except Exception as exc:
            log.debug("wgpu prepared pages missed; building geometry normally: %s", exc)
        finally:
            attempt.close()
        # Failed worker bake/validation/upload: never bake this attempt a second time on the GUI.
        return geo.build_geometry(model, sink_factory(), page_bytes, max_pages=max_pages,
                                  cluster_order=cluster_order, compress=compress)
    if key is not None and page_cache.cache_root() is not None:
        options = dict(max_pages=max_pages, cluster_order=cluster_order, compress=compress, key=key)
        try:
            geom = page_cache.load(model, sink, page_bytes, **options)
            if geom is not None:
                return geom
            if page_cache.bake(model, page_bytes, **options) is not None:
                # A first open bakes to disk, then takes the same verified read path as subsequent opens.
                sink = sink_factory()
                geom = page_cache.load(model, sink, page_bytes, **options)
                if geom is not None:
                    return geom
        except Exception as exc:
            log.debug("wgpu page cache miss; building geometry normally: %s", exc)
    return geo.build_geometry(model, sink_factory(), page_bytes, max_pages=max_pages,
                              cluster_order=cluster_order, compress=compress)


def _array_key(value):
    """Snapshot mutable frame input. Shape and dtype matter as well as the underlying bytes."""
    if value is None:
        return None
    a = np.asarray(value)
    return a.dtype, a.shape, a.tobytes()


_VIEW_FIELDS = tuple(FIELD_BY_NAME[name].offset // 4 for name in
                     ("u_view", "u_campos", "u_viewdir", "u_ldir0", "u_ldir1", "u_ldir2"))


class WgpuRenderer:
    """GL Renderer's public API on wgpu. ``gpu`` is app.gpu.device.Gpu (or anything with device, queue, features,
    limits, info, prim_index)."""

    def __init__(self, gpu, page_bytes=None, resolve_group_pages=None, prim_bits=20, profile=False, max_pages=None,
                 cull=None, cull_min_tris=None):
        self.gpu = gpu
        self.device, self.queue = gpu.device, gpu.queue
        feats = set(getattr(gpu, "features", None) or self.device.features)
        self.features = feats
        if not getattr(gpu, "prim_index", "primitive-index" in feats):
            raise RendererError("this adapter has no 'primitive-index' feature (vertex-pulling path is not built yet)")
        self.gl_info = getattr(gpu, "info", "wgpu")
        self.limits = dict(getattr(gpu, "limits", None) or self.device.limits)
        self.page_bytes = int(page_bytes) if page_bytes else geo.page_limit(self.device)
        n_stor = int(self.limits.get("max_storage_buffers_per_shader_stage",
                                     self.limits.get("max-storage-buffers-per-shader-stage", 8)))
        # Layout v2: the fragment stage of the resolve binds the table buffer, the culler's decode table and up to max_pages page
        # buffers; every other stage binds fewer. K x page_bytes is the geometry capacity (a model needing more pages raises GeometryError).
        k = max_pages if max_pages is not None else resolve_group_pages
        self.max_pages = max(1, min(int(k) if k else MAX_PAGES, MAX_PAGES, n_stor - 2))
        self.prim_bits_max = int(prim_bits)
        self.profile = bool(profile) and "timestamp-query" in feats
        self.ts_period_ns = 1.0
        # ---- id format and sample counts (r32uint has no multisampling without adapter-specific format features)
        self.sample_support = {f: _max_samples(self.device, f) for f in ID_FORMATS}
        self.id_format = "r32uint" if self.sample_support["r32uint"] >= self.sample_support["rgba8uint"] else "rgba8uint"
        self.max_samples = self.sample_support[self.id_format]
        # ---- state like the GL renderer's
        # ---- cluster culling (cull.py). cull_mode: "on" / "off" / "auto" (ANATOMY_CULL); "auto" culls the frames that draw
        # at least cull_min_tris triangles. The mode also decides, at set_model, whether the geometry is stored in cluster order
        # (static models only; "auto" only when the model's level-0 triangle total reaches cull_min_tris), so set it before.
        mode = (cull if cull is not None else os.environ.get("ANATOMY_CULL", "auto")).strip().lower()
        self.cull_mode = mode if mode in ("on", "off", "auto", "plain") else "auto"   # "plain": cluster-ordered geometry, never culled (diagnostic)
        self.cull_min_tris = int(cull_min_tris if cull_min_tris is not None else
                                 float(os.environ.get("ANATOMY_CULL_MIN_TRIS") or CULL_MIN_TRIS))
        # cut views: classify draws against the cut planes (cutclass.py); ANATOMY_CUT_CLASSIFY=0 sends every draw through the discard
        self.classify_cut = os.environ.get("ANATOMY_CUT_CLASSIFY", "1") != "0"
        self.split = CoverageSplit(self)                 # shaded resolve with the extra triangles of edge pixels in a compute pass (ANATOMY_SHADE_SPLIT)
        self.moonshot = MoonshotEngine(self)             # Nanite cluster-LOD + 1x visbuf + temporal AO/GI + TAAU fast path (ANATOMY_MOONSHOT)
        self._cut_cache = (None, None, None)
        self._cut_boxes = None
        self.culler = None
        self.gov = None                      # auto: per-frame choice between the culler and the plain draw (cull_policy.py)
        self.culled_frame = False            # did the last frame go through the culler
        self.cull_accept_all = False         # ... with every cluster accepted (compressed geometry below cull_min_tris)
        gc_mode = os.environ.get("ANATOMY_GEOM_COMPRESS", "auto").strip().lower()
        self.geom_compress = gc_mode if gc_mode in ("on", "off", "auto", "stage1") else "auto"      # compressed geometry (cluster-ordered models)
        self._cmp = 0                        # the current geometry's stage: 0 plain, 1 compressed indices, 2 + quantised positions (keys of every module / pipeline)
        self.cull_stats = None
        self.model = None
        self.geom = None
        self.size = None
        self.samples = None
        self.last_vp = np.eye(4)
        self.last_camera = None
        self.frame_ok = False
        self._lod = None
        self._level = {}
        self._xf = {}
        self._xf_key = None
        self._rest = None
        self._visible_cache = self._table_inputs = self._oit_inputs = None
        self._item_inputs = None
        self._spheres = self._scales = None
        # Per-part arrays (drawtable.py) and the last built table. Only the mutable material
        # snapshots need checking per part while transforms and visible rows stay unchanged.
        self._ps = None
        self._xa = None
        self._rec = None
        self._rec_key = None
        self._draws = None
        self._draws_on_gpu = None            # the table whose rows are in the table buffer now
        self.render_bundles = os.environ.get("ANATOMY_RENDER_BUNDLES", "1") != "0"
        self._vis_bundle = None              # one repeated visibility command list; buffer contents remain live
        self._final_bg = None
        self._plain_frame = None
        self._frame_bytes = self._shade_bytes = self._final_size = None
        self._backdrop_inputs = None
        self._backdrop_cache = None          # owned background texture and its exact packed uniform bytes
        self._fs = None
        self._ids_cache = None
        self.t = {}
        self.v = {}
        self.timings = {}
        self.last_table = None               # (n + 1, 40) float32 draw table of the last frame (slot -> record)
        self.last_draws = []                 # [(slot, part index, level, first_index, index_count)] of the last frame
        self.last_prim_bits = 20
        self._pipes = {}
        self._modules = {}
        self._warned = set()
        self._frame_ub = self.device.create_buffer(size=FRAME_BYTES, usage=BU.UNIFORM | BU.COPY_DST, label="frame")
        self._sg = self.device.create_buffer(size=SHADE_SIZE, usage=BU.UNIFORM | BU.COPY_DST, label="shade_global")
        self._tab = None                     # the one table buffer (tables.wgsl)
        self._tinfo = self.device.create_buffer(size=16, usage=BU.UNIFORM | BU.COPY_DST, label="tinfo")
        self._tab_caps = (0, 0)              # (draw rows, look records) the buffer has room for
        self._tab_off = {}                   # section -> first word
        self._ptab_words = None
        self._bg0_vis = self._bg0_res = None
        self._dummy = self.device.create_buffer(size=16, usage=BU.STORAGE, label="dummy")
        self._look_idx, self._look_bytes, self._looks_written = {}, [], 0
        self._look_feat, self._frame_feat = [], FEAT_FRAME_ALL      # per look: FEAT_* bits it uses; OR over the frame's draws
        self._item_state = None
        self.items_tex = None
        self._anim_key = None
        self._anim_data = None
        self._tex = {}                       # image index -> (texture, view)
        self._tex_slots = []                 # image indices that get a shade-pass slot (1 + position)
        self._look_tex = {}                  # looks-table record -> image index (u_has_tex == 1)
        self._pass_ub = {}
        self._env_key = None
        self.env_spec = self.env_src = None
        self.env_sh = None
        self.rig, self.world = DEFAULT_RIG, DEFAULT_WORLD
        self.model_diag = 1.0
        self._fake = SimpleNamespace(_texture=lambda i: _Null())
        ao, gi = ao_gi_scales()
        self.post = PostPasses(self.device, ao_scale=ao, gi_scale=gi, far_mips=ao_far_mips())
        self.oit = OitPass(self.device, flip_y=True, depth_format="depth32float", aniso=8)
        self.caps = CapPasses(self.device)
        self._dec_dummy = None
        self._bg_vis_none = None
        self._cap_none = self.device.create_texture(size=(1, 1, 1), format="rgba32float", usage=TU.TEXTURE_BINDING,
                                                    label="cap_none").create_view()
        self._capon = 0
        self._bg_vis_cap = None
        self._bg_vis_size = None
        self._cap_col_v = None
        self.oit_t = None
        self._oit_base = None                # drawtable.oit_base of the model: the fixed part of the translucent records
        self._look_tex_arr = None            # _look_tex as an array over the look records
        self._sg_runs = None                 # byte ranges of the frame-wide fields in a ShadeU record
        self._sg_template = self._rig_cache = None
        self._items_v = self._spec_v = None
        self._layouts()
        self._gather = {}
        self._qs = None
        if self.profile:
            self._qs = self.device.create_query_set(type="timestamp", count=18)
            self._qbuf = self.device.create_buffer(size=144, usage=BU.QUERY_RESOLVE | BU.COPY_SRC | BU.COPY_DST)
        d = self.device
        self._s_ao = d.create_sampler(mag_filter="linear", min_filter="linear", address_mode_u="clamp-to-edge",
                                      address_mode_v="clamp-to-edge")
        self._s_tex = d.create_sampler(mag_filter="linear", min_filter="linear", mipmap_filter="linear",
                                       address_mode_u="repeat", address_mode_v="repeat", max_anisotropy=8)
        self._s_final = d.create_sampler(mag_filter="linear", min_filter="linear", address_mode_u="clamp-to-edge",
                                         address_mode_v="clamp-to-edge")
        white = d.create_texture(size=(1, 1, 1), format="rgba8unorm", usage=TU.TEXTURE_BINDING | TU.COPY_DST)
        d.queue.write_texture({"texture": white, "mip_level": 0, "origin": (0, 0, 0)},
                              np.full((1, 1, 4), 255, np.uint8), {"bytes_per_row": 4, "rows_per_image": 1}, (1, 1, 1))
        self._white = white
        self._white_view = white.create_view()
        self._final_ub = d.create_buffer(size=16, usage=BU.UNIFORM | BU.COPY_DST, label="final_dims")

    # ------------------------------------------------------------------ layouts and pipelines
    def _layouts(self):
        d = self.device
        V, F, C = SS.VERTEX, SS.FRAGMENT, SS.COMPUTE
        FC = F | C                      # groups of the shaded resolve that its compute twin (shade_split.py) binds as well
        # group 0, one layout per kind of stage (a V | F entry counts against both stages): frame, table buffer, table offsets, sg
        self.bgl0_vis = d.create_bind_group_layout(entries=[_entry(0, "u", V | F), _entry(1, "r", V | F), _entry(2, "u", V | F)])
        self.bgl0_res = d.create_bind_group_layout(entries=[_entry(0, "u", FC), _entry(1, "r", FC), _entry(2, "u", FC),
                                                            _entry(4, "u", FC)])
        self.bgl0_cmp = d.create_bind_group_layout(entries=[_entry(0, "u", C)])
        # Gather reads the frame uniform and resolved textures, even on a backdrop-only frame.
        self._bg0_cmp = d.create_bind_group(layout=self.bgl0_cmp, entries=[
            {"binding": 0, "resource": {"buffer": self._frame_ub, "offset": 0, "size": FRAME_BYTES}}])
        self.bgl_vispage = d.create_bind_group_layout(entries=[_entry(0, "r", V), _entry(1, "u", V)])
        self.bgl_empty = d.create_bind_group_layout(entries=[])
        self.bg_empty = d.create_bind_group(layout=self.bgl_empty, entries=[])
        self.bgl_shade = d.create_bind_group_layout(entries=[
            _entry(0, "u", FC), _entry(1, "tf", FC), _entry(2, "tl", FC), _entry(3, "ta", FC), _entry(4, "tl", FC),
            _entry(5, "s", FC), _entry(6, "s", FC), _entry(7, "s", FC)])
        self.bgl_res = d.create_bind_group_layout(entries=[_entry(3, "tu", C), _entry(4, "tf", C), _entry(5, "tf", C)])
        self.bgl_gather = d.create_bind_group_layout(
            entries=[_entry(60, "u", C), _entry(61, "r", C), _entry(62, "w", C)])
        self._final_programs = program_cache(d)
        self._final_bgl = self._final_programs.create("bind_group_layout",
            entries=[_entry(0, "u", F), _entry(1, "tl", F), _entry(2, "s", F)])
        self.bgl_final = self._final_bgl.value
        self._bgl_cache = {}

    def _bgl_vis(self, samples):
        key = ("vis", samples > 1)
        if key not in self._bgl_cache:
            self._bgl_cache[key] = self.device.create_bind_group_layout(
                entries=[_entry(0, "tu", SS.FRAGMENT, ms=samples > 1), _entry(2, "tl", SS.FRAGMENT),
                         _entry(6, "td", SS.FRAGMENT, ms=samples > 1), _entry(7, "tf", SS.FRAGMENT),
                         _entry(DEC_CRO, "r", SS.FRAGMENT), _entry(DEC_LAY, "u", SS.FRAGMENT)])
        return self._bgl_cache[key]

    def _bgl_pages(self, n):
        key = ("pages", n)
        if key not in self._bgl_cache:
            ents = [_entry(i, "r", SS.FRAGMENT | SS.COMPUTE) for i in range(n)] + [_entry(n, "u", SS.FRAGMENT | SS.COMPUTE)]
            self._bgl_cache[key] = self.device.create_bind_group_layout(entries=ents)
        return self._bgl_cache[key]

    def _layout(self, *bgls):
        return self.device.create_pipeline_layout(bind_group_layouts=list(bgls))

    def _vis_module(self):
        key = ("vis", self.id_format)
        if key not in self._modules:
            code = ("enable primitive_index;\n" + _prelude_ids(self.id_format) + "\n" + _read_text("clip.wgsl") + "\n"
                    + _read_text("tables.wgsl") + "\n" + geo.geom_prelude(1, 1, 0, uniform_binding=1, compressed=self._cmp) + "\n"
                    + _read_text("geom.wgsl") + "\n" + _read_text("morph.wgsl") + "\n" + _read_text("visbuf.wgsl"))
            self._modules[key] = self.device.create_shader_module(code=code, label="visbuf")
        return self._modules[key]

    def _resolve_module(self, samples, n_pages, page0, *, coverage=False):
        key = ("resolve", self.id_format, samples, n_pages, page0, coverage)
        if key not in self._modules:
            clip = _read_text("clip.wgsl")
            assert "fn clipped(" in clip
            clip = clip.replace("fn clipped(", "fn clipped_draw(")          # shading.wgsl has its own `clipped`
            shading = _read_text("shading.wgsl")
            decl = "@group(1) @binding(0) var<uniform> su: ShadeU;"
            assert decl in shading
            shading = _su_reads(shading.replace(decl, "var<private> cur_lb: u32;"))   # word offset of the shaded part's look
            resolve = _read_text("resolve.wgsl")
            assert resolve.count("su = sg;") == 1
            resolve = _su_reads(resolve.replace("su = sg;", ""))          # apply_look(rec) now only sets cur_lb
            code = "\n".join([_prelude_resolve(self.id_format, samples, n_pages, page0, self._cmp), clip, shading,
                              _read_text("tables.wgsl"), _read_text("geom.wgsl"), _read_text("morph.wgsl"),
                              _decode_wgsl(), resolve, _apply_look_wgsl()])
            assert not re.search(r"\bsu\b", re.sub(r"//.*", "", code)), "a use of `su` outside su.u_* is left in the resolve module"
            if coverage:
                code += "\n" + _read_text("resolve_coverage4.wgsl")
            self._modules[key] = self.device.create_shader_module(code=code, label=f"resolve{n_pages}@{page0}")
        return self._modules[key]

    def _vis_pipe(self, samples, clip):
        feat = self._frame_feat & (FEAT_MORPH | FEAT_ANIM)
        key = ("vis", samples, clip, feat)
        if key not in self._pipes:
            m = self._vis_module()
            consts = {n: float(bool(feat & b)) for n, b in _MORPH_NAMES}
            self._pipes[key] = self.device.create_render_pipeline(
                layout=self._layout(self.bgl0_vis, self.bgl_vispage),
                vertex={"module": m, "entry_point": "vs", "constants": consts},
                fragment={"module": m, "entry_point": "fs_clip" if clip else "fs", "targets": [{"format": self.id_format}]},
                primitive={"topology": "triangle-list", "cull_mode": "none", "front_face": "ccw"},
                depth_stencil={"format": "depth32float", "depth_write_enabled": True, "depth_compare": "less"},
                multisample={"count": samples}, label=f"vis{'_clip' if clip else ''}x{samples}")
        return self._pipes[key]

    def _geom_pipe(self, samples, n_pages, page0, fuse=False):
        feat = self._frame_feat & (FEAT_MORPH | FEAT_ANIM)
        key = ("geom", samples, n_pages, page0, feat, fuse)
        if key not in self._pipes:
            m = self._resolve_module(samples, n_pages, page0)
            self._pipes[key] = self.device.create_render_pipeline(
                layout=self._layout(self.bgl0_res, self.bgl_shade, self._bgl_vis(samples), self._bgl_pages(n_pages)),
                vertex={"module": m, "entry_point": "vs_fsq"},
                fragment={"module": m, "entry_point": "fs_geom_d" if fuse else "fs_geom",
                          "constants": {n: float(bool(feat & b)) for n, b in _MORPH_NAMES},
                          "targets": [{"format": "r32uint"}, {"format": "rg32float"}, {"format": "rgba32float"}]
                          + ([{"format": "r32float"}] if fuse else [])},
                primitive={"topology": "triangle-list", "cull_mode": "none"},
                depth_stencil={"format": "depth32float", "depth_write_enabled": True, "depth_compare": "less"},
                label=f"geom{n_pages}@{page0}")
        return self._pipes[key]

    def _shade_pipe(self, samples, n_pages, page0, feat=FEAT_FRAME_ALL):
        key = ("shade", samples, n_pages, page0, feat)
        if key not in self._pipes:
            m = self._resolve_module(samples, n_pages, page0)
            self._pipes[key] = self.device.create_render_pipeline(
                layout=self._layout(self.bgl0_res, self.bgl_shade, self._bgl_vis(samples), self._bgl_pages(n_pages)),
                vertex={"module": m, "entry_point": "vs_fsq"},
                fragment={"module": m, "entry_point": "fs_shade",
                          "constants": {n: float(bool(feat & b)) for n, b in _FEAT_NAMES + _MORPH_NAMES},
                          "targets": [{"format": "rgba16float", "blend": {"color": ADD, "alpha": ADD}}]},
                primitive={"topology": "triangle-list", "cull_mode": "none"},
                label=f"shade{n_pages}@{page0}")
        return self._pipes[key]

    def _final_pipe(self):
        if "final" not in self._pipes:
            programs = self._final_programs
            m = programs.create("shader_module", code=_read_text("final.wgsl"), label="final")
            layout = programs.create("pipeline_layout", bind_group_layouts=[self._final_bgl])
            self._pipes["final"] = programs.create("render_pipeline",
                layout=layout, vertex={"module": m, "entry_point": "vs_fsq"},
                fragment={"module": m, "entry_point": "fs_final", "targets": [{"format": "rgba8unorm"}]},
                primitive={"topology": "triangle-list"}, label="final").value
        return self._pipes["final"]

    def _gather_pipe(self, name):
        key = ("gather", name)
        if key not in self._pipes:
            m = self._resolve_module(1, 1, 0)
            self._pipes[key] = self.device.create_compute_pipeline(
                layout=self._layout(self.bgl0_cmp, self.bgl_empty, self.bgl_res, self.bgl_gather),
                compute={"module": m, "entry_point": name}, label=name)
        return self._pipes[key]

    # ------------------------------------------------------------------ model
    def set_model(self, model):
        self.release_model()
        cut = [p.id for p in model.parts if p.look.texture is not None and p.look.alpha_cut > 0.0]
        if cut:                          # the visibility pass cannot discard by texture alpha yet: OpenGL draws such models
            raise NotImplementedError(f"alpha-cut textures are not supported by the wgpu renderer yet ({len(cut)} part(s), "
                                      f"e.g. {cut[0]})")
        try:
            self.model = model
            order = self._wants_cluster_order(model)
            compress = order and self._wants_compress(model)
            try:
                self.geom = _geometry_for_model(model, lambda: geo.GpuSink(self.device), self.page_bytes,
                                                self.max_pages, order, compress)
                if int(self.geom.stage) != self._cmp:              # modules and pipelines are built for one of the stages
                    self._cmp = int(self.geom.stage)
                    self._pipes.clear()
                    self._modules.clear()
            except geo.GeometryError as exc:
                log.warning("wgpu renderer: model does not fit the geometry layout, the OpenGL viewport is used: %s", exc)
                raise
            levels = getattr(model, "lod", None) or {}
            parts = model.parts
            where = {p.id: i for i, p in enumerate(parts)}
            coarse = [p for p in parts if p.id in levels]
            self._lod = (np.array([where[p.id] for p in coarse]), [p.id for p in coarse],
                         np.array([levels[p.id].cells for p in coarse], dtype=np.float64)) if coarse else None
            self._ps = dtab.PartStatics(parts, self.geom)
            self._set_materials(parts)
            self._xa = self._draws_on_gpu = None
            self._make_page_groups()
            self._make_ptab()
            self._make_culler(model)
            self.oit.set_geometry(self.geom)
            side = model.sidecar.get("lights") or {}
            self.rig = side.get("rig") or DEFAULT_RIG
            self.world = side.get("world") or DEFAULT_WORLD
            diag = float(np.linalg.norm(model.bounds_max - model.bounds_min))
            self.model_diag = max(diag, 1e-3)
            n_items = max(len(model.items), 1)
            self.items_tex = self.device.create_texture(size=(n_items, 3, 1), format="rgba32float",
                                                        usage=TU.TEXTURE_BINDING | TU.COPY_DST, label="items")
            self._item_state = None
            self._xf_key = None
            self._anim_key = None
            self._anim_data = None
            self._tab_caps = (0, 0)
            self.moonshot.set_model(model)
            self.frame_ok = False
        except Exception:
            self.release_model()
            raise

    def _set_materials(self, parts):
        # A material edit can move a draw between passes or change its texture slot. Reset all
        # consumers of look indices together: index zero may now describe a different material.
        self._look_keys = {p.id: _look_key(p.look) for p in parts}
        self._unbatched = any(k is None for k in self._look_keys.values())
        self._look_idx, self._look_bytes, self._looks_written = {}, [], 0
        self._look_feat, self._frame_feat = [], FEAT_FRAME_ALL
        self._look_tex = {}
        self._tex_slots = sorted({p.look.texture for p in parts if p.look.texture is not None})
        self._oit_base = dtab.oit_base(parts, self.geom)
        self._look_tex_arr = self._bg_shade = None
        self._visible_cache = self._table_inputs = self._oit_inputs = None
        self._rec = self._rec_key = self._draws = None
        if hasattr(self, "moonshot"):
            self.moonshot.invalidate_materials()

    def _wants_cluster_order(self, model):
        """Cluster-ordered geometry (and so the culler) only for static models: no procedural animation, no morph targets (the
        culler's vertex stage moves nothing but the part matrix) and, in "auto", enough triangles for the culler to ever run.
        Below cull_min_tris the source order is kept and the cluster build is skipped (plain draws of ordered geometry were
        measured ~27 % slower on an integrated GPU for 25M-triangle parts)."""
        if self.cull_mode == "off":
            return False
        if getattr(model, "anim_vertices", None) is not None or any(p.has_morph for p in model.parts):
            return False
        if self.cull_mode in ("on", "plain"):
            return True
        return sum(int(p.count) for p in model.parts) // 3 >= self.cull_min_tris

    def _wants_compress(self, model):
        """Compressed geometry for a cluster-ordered model: stage 1 = vertex renumbering + u16 cluster-relative indices, stage 2 =
        and quantised positions (geometry.py, quant.py). ANATOMY_GEOM_COMPRESS = on (stage 2 for every cluster-ordered model) /
        stage1 / off / auto (default: the smallest stage whose pages fit the adapter's capacity max_pages x page_bytes, plain
        pages if they do; build_geometry decides). Every other model keeps the plain u32-index layout and draw path."""
        return {"on": 2, "stage1": 1, "off": False}.get(self.geom_compress, "auto")

    def _make_culler(self, model):
        """The cluster culler of an ordered geometry (None for the rest); makes the resolve's group 2 point at its decode tables."""
        self.culler = None
        if self.geom is not None and self.geom.cluster_ordered:
            culler = ClusterCuller(self.gpu, self.geom, id_format=self.id_format, profile=self.profile)
            try:
                self.cull_stats = culler.prepare(model)
            except ClusterError as exc:
                log.warning("wgpu renderer: the cluster culler is off for this model: %s", exc)
                culler.release()
            else:
                self.culler = culler
                self.gov = CullGovernor.for_adapter(getattr(self.gpu, "adapter_type", ""),
                                                    save_tris=int(float(os.environ["ANATOMY_CULL_SAVE_TRIS"])) if os.environ.get("ANATOMY_CULL_SAVE_TRIS") else None,
                                                    blind_min_tris=self.cull_min_tris)
        self._bg_vis_none = self._bg_vis_cap = None
        if self.t:
            self._bg_vis_none = self._make_bg_vis(self._cap_none)
            self._bg_vis = self._bg_vis_none

    def _make_ptab(self):
        g = self.geom
        n = len(self.model.parts)
        words = np.zeros((max(n, 1), PTAB_STRIDE), dtype=np.uint32)
        if n:
            words[:n, 0:5] = np.asarray(g.stream_base)[:n]
            words[:n, 5] = np.asarray(g.vbase)[:n]
            words[:n, 6:19] = np.asarray(g.const_tail, dtype=np.float32)[:n].view(np.uint32)
            words[:n, 19] = np.asarray(g.anim_base)[:n]
            words[:n][np.asarray(g.page_of)[:n] < 0] = 0
        self._ptab_words = words

    def _make_page_groups(self):
        d = self.device
        g = self.geom
        self._page_ub = []
        self._vis_page_bg = []
        for page in g.pages:
            ub = d.create_buffer_with_data(data=page.offsets_words(), usage=BU.UNIFORM, label=f"page{page.index}.offs")
            self._page_ub.append(ub)
            self._vis_page_bg.append(d.create_bind_group(layout=self.bgl_vispage, entries=[
                {"binding": 0, "resource": {"buffer": page.buffer, "offset": 0, "size": page.buffer.size}},
                {"binding": 1, "resource": {"buffer": ub, "offset": 0, "size": ub.size}}]))
        n = len(g.pages)
        offs = g.page_offsets()
        ub = d.create_buffer_with_data(data=offs, usage=BU.UNIFORM, label="pages.offs")
        self._page_ub.append(ub)
        ents = [{"binding": i, "resource": {"buffer": pg.buffer, "offset": 0, "size": pg.buffer.size}} for i, pg in enumerate(g.pages)]
        ents.append({"binding": n, "resource": {"buffer": ub, "offset": 0, "size": ub.size}})
        # every page in one bind group (a model with more pages than max_pages never gets here: GeometryError)
        self._groups = [(0, n, d.create_bind_group(layout=self._bgl_pages(n), entries=ents))] if n else []

    def release_model(self):
        # A new model has a different slot namespace, even if the render size never changes.
        self.frame_ok = False
        self.last_table = self.last_camera = self._ids_cache = self._fs = None
        self.last_draws = []
        self.drawn_tris = 0
        self._vis_bundle = None              # drop recorded references before releasing their buffers
        self._plain_frame = self._rest = None
        self._visible_cache = self._table_inputs = self._oit_inputs = self._item_inputs = None
        self._cut_cache = (None, None, None)
        self._cut_boxes = None
        self.oit.set_geometry(None)
        self.caps.release()
        self._bg_vis_cap = self._cap_col_v = None
        self._bg_vis_none = None
        self._capon = 0
        if self.culler is not None:
            self.culler.release()
        self.culler = None
        self.culled_frame = False
        if self.geom is not None:
            self.geom.release()
        self.geom = None
        self.model = None
        self._lod = None
        self._level = {}
        self._xf = {}
        self._xf_key = None
        self._ps = self._xa = self._rec = self._rec_key = self._draws = self._draws_on_gpu = None
        self._oit_base = self._look_tex_arr = None
        self._vis_page_bg, self._groups = [], []
        for ub in getattr(self, "_page_ub", []):
            ub.destroy()
        self._page_ub = []
        if self._tab is not None:
            self._tab.destroy()
            self._tab = None
        self._tab_caps, self._tab_off, self._ptab_words = (0, 0), {}, None
        self._looks_written = 0
        self._anim_data = None
        if self.items_tex is not None:
            self.items_tex.destroy()
            self.items_tex = None
        for tex, _view in self._tex.values():
            tex.destroy()
        self._tex, self._tex_slots, self._look_tex = {}, [], {}
        self._bg0_vis = self._bg0_res = None
        self._bg_shade = None
        if hasattr(self, "moonshot"):
            self.moonshot.release_model()

    def release(self):
        self.release_model()
        for tex in self.t.values():
            if hasattr(tex, "destroy"):
                tex.destroy()
        self.post.forget()                   # with its scratch textures of every size
        if hasattr(self, "moonshot"):
            self.moonshot.release()
        self._final_bg = None
        self._backdrop_cache = None
        self.t = {}
        self.size = self.samples = None

    # ------------------------------------------------------------------ per-frame CPU work (ported from the GL renderer)
    def _state(self, fs):
        m = self.model
        n = len(m.items)
        if fs is None:
            fs = FrameState()
        vis = fs.visible
        if vis is None:
            vis = np.zeros(n, dtype=bool)
            visible = np.frombuffer(bytes(map(bool, map(_PART_VISIBLE, m.parts))), dtype=bool)
            vis[self._ps.item[visible]] = True
        ghost = fs.ghost if fs.ghost is not None else np.zeros(n, dtype=bool)
        alpha = fs.alpha if fs.alpha is not None else np.ones(n, dtype=np.float32)
        return fs, vis, ghost, alpha

    def _refresh_transforms(self, m):
        # Rest matrices can also be replaced/edited in place. A snapshot avoids relying on a recycled list id.
        base = (_array_key(m.root), _array_key(m.node_world))
        clip = bytes(map(bool, map(_ITEM_CLIP, m.items)))
        key = (base, clip, m.node_weights.copy(), {n: _array_key(o) for n, o in m.node_offsets.items()},
               _array_key(m.item_offsets))
        if key == self._xf_key:
            return
        # Only standard ViewerModel methods follow the transform decomposition in drawtable. Tools and
        # custom models with their own transforms continue to get their own part_sphere / part_matrix calls.
        if self._xf_key is None or base != self._xf_key[0]:
            standard = (len(m.parts) and isinstance(m, ViewerModel) and m.root.dtype == np.float64 and
                        all(getattr(getattr(m, name), "__func__", None) is getattr(ViewerModel, name)
                            for name in ("node_matrix", "part_matrix", "part_sphere")))
            self._rest = dtab.PartTransforms(m) if standard else None
        if self._rest is not None:
            spheres, xa = self._rest.frame(m, self._ps.item, clip)
            old = self._xf
            self._xf = {}
            self._spheres, self._scales = spheres, self._rest.scale
            n = len(m.parts)
            self._xa = dict(xa, of=self._xf, have=np.zeros(n, dtype=bool),
                            row=np.zeros((n, dtab.XF_FLOATS), dtype=np.float32))
            # Translations affect neither the look record nor the normal matrix.
            if (self._rec_key is not None and self._rec_key[0] is old and self._xf_key is not None
                    and self._xf_key[:3] == key[:3]):
                self._rec_key = (self._xf, self._rec_key[1])
            self._xf_key = key
            return
        self._xf = {}                    # a new object: the per-part arrays and the draw table built from the old one are stale
        spheres = [m.part_sphere(p) for p in m.parts]
        self._spheres = (np.array([c for c, _r in spheres], dtype=np.float64).reshape(-1, 3),
                         np.array([r for _c, r in spheres], dtype=np.float64))
        self._scales = np.zeros(len(m.parts))
        if self._lod is not None:
            for i in self._lod[0]:
                self._scales[i] = float(np.max(np.linalg.norm(m.part_matrix(m.parts[i])[:3, :3], axis=0)))
        self._xf_key = key

    def _transform(self, p):
        """(model matrix, normal matrix, mirrored, morph weight, never cut, key) of a part, once per change."""
        xf = self._xf.get(p.id)
        if xf is None:
            m = self.model
            M = m.part_matrix(p)
            weight = float(m.node_weights.get(p.node, 0.0))
            flip = 1 if np.linalg.det(M[:3, :3]) < 0 else 0
            noclip = 0 if m.items[p.item].clip else 1
            xf = (M, np.linalg.inv(M[:3, :3]).T, flip, weight, noclip, (M.tobytes(), flip, weight, noclip))
            self._xf[p.id] = xf
        return xf

    def _part_xf(self, idx):
        """The values of _transform as arrays over the model's parts, filled for the parts in ``idx`` (the others are filled
        when a frame first draws them): M (n, 4, 4), row (n, 28) float32 = the table's matrix and normal-matrix floats, flip,
        weight, noclip. They belong to one transform state (self._xf) and are dropped with it."""
        xa = self._xa
        if xa is None or xa["of"] is not self._xf:
            n = len(self.model.parts)
            xa = self._xa = {"of": self._xf, "have": np.zeros(n, dtype=bool), "M": np.zeros((n, 4, 4), dtype=np.float64),
                             "row": np.zeros((n, dtab.XF_FLOATS), dtype=np.float32), "flip": np.zeros(n, dtype=np.int64),
                             "weight": np.zeros(n, dtype=np.float64), "noclip": np.zeros(n, dtype=np.int64)}
        miss = idx[~xa["have"][idx]]
        if len(miss) and self._rest is not None:
            self._rest.fill_rows(xa, miss)
            xa["have"][miss] = True
        elif len(miss):
            parts = self.model.parts
            for i in miss.tolist():
                M, nmat, flip, weight, noclip, _key = self._transform(parts[i])
                xa["M"][i] = M
                xa["row"][i, 0:16] = np.ascontiguousarray(M.T).reshape(-1)
                xa["row"][i, 16:28].reshape(3, 4)[:, :3] = nmat.T
                xa["flip"][i], xa["weight"][i], xa["noclip"][i] = flip, weight, noclip
            xa["have"][miss] = True
        return xa

    def _look_state(self, s, fs):
        """Return the model-wide look map for these settings. Unseen parts still have record -1."""
        own = None
        if self._unbatched:
            own = (frozenset(fs.selected), fs.hovered, s.hovered, tuple(s.highlight), tuple(s.hover_highlight),
                   tuple(sorted((int(i), tuple(float(x) for x in c)) for i, c in fs.override.items())),
                   _array_key(fs.colours))
        key = (bool(fs.opaque_materials), bool(s.stripes), round(float(s.tissue), 6), own)
        if self._rec is None or self._rec_key is None or self._rec_key[0] is not self._xf or self._rec_key[1] != key:
            self._rec = np.full(len(self.model.parts), -1, dtype=np.int64)
            self._rec_key = (self._xf, key)
        return self._rec

    def _look_recs(self, idx, s, fs, rec=None):
        """Looks-table record of every part (-1: not asked for yet under the current look state), filled for the parts in
        ``idx`` in that order (new records are appended in draw order, as _look_index was called before). A part's record
        depends on its look and transform and on the frame's opaque / stripes / tissue switches; a part that is not batched
        (a textured one) also on its item's flat colour, selection and hover."""
        if rec is None:
            rec = self._look_state(s, fs)
        miss = idx[rec[idx] < 0]
        if len(miss):
            parts = self.model.parts
            xa = self._part_xf(miss)
            for i in miss.tolist():
                rec[i] = self._look_index(parts[i], s, fs, int(xa["flip"][i]), int(xa["noclip"][i]), float(xa["weight"][i]))
        return rec

    def _lod_pick(self, V, halves, ortho, h):
        """Level of the parts that have coarser levels (self._lod), in that order: the coarsest whose cell is at most a pixel."""
        where, ids, cells = self._lod
        centres, radii = self._spheres
        if ortho:
            pixel = np.full(len(ids), 2.0 * halves[1] / h)
        else:
            depth = -(centres[where] @ V[2, :3] + V[2, 3]) - radii[where]
            pixel = np.maximum(depth, 0.0) * (2.0 * halves[1] / h)
        return np.sum(cells * self._scales[where][:, None] <= pixel[:, None], axis=1)

    def _lod_levels(self, V, halves, ortho, h):
        if self._lod is None:
            return {}
        return {pid: int(k) for pid, k in zip(self._lod[1], self._lod_pick(V, halves, ortho, h)) if k}

    def _lod_array(self, V, halves, ortho, h):
        """_lod_levels as an array over the model's parts (0: full detail), what the frame reads."""
        level = np.zeros(len(self.model.parts), dtype=np.int64)
        if self._lod is not None:
            level[self._lod[0]] = self._lod_pick(V, halves, ortho, h)
        return level

    @property
    def _level(self):
        """{part id: level} of the parts drawn coarser than level 0 (the GL renderer's form; made from the array when read)."""
        if self._level_dict is None:
            arr, lod = self._level_arr, self._lod
            self._level_dict = ({} if arr is None or lod is None else
                                {pid: int(arr[i]) for i, pid in zip(lod[0].tolist(), lod[1]) if arr[i]})
        return self._level_dict

    @_level.setter
    def _level(self, levels):
        self._level_dict, self._level_arr = levels, None

    def _levels(self):
        """The level of every part of the model as an array (from the dict when a tool has set self._level)."""
        if self._level_arr is None:
            arr = np.zeros(len(self.model.parts), dtype=np.int64)
            index_of = self._ps.index_of
            for pid, k in (self._level_dict or {}).items():
                if pid in index_of:
                    arr[index_of[pid]] = k
            self._level_arr = arr
        return self._level_arr

    def _visible_idx(self, VP, vis, ghost, alpha, fs):
        """(opaque part indices, translucent part indices) of this frame, in model order: the GL renderer's culling."""
        key = (_array_key(VP), _array_key(vis), _array_key(ghost), _array_key(alpha), bool(fs.opaque_materials))
        cached = self._visible_cache
        if cached is not None and cached[0] is self._xf and cached[1] == key:
            return cached[2]
        planes = _frustum_planes(VP)
        centres, radii = self._spheres
        inside = np.all(planes[:, :3] @ centres.T + planes[:, 3:4] >= -radii, axis=0) if len(radii) else np.zeros(0, dtype=bool)
        result = dtab.split_parts(self._ps, vis, ghost, alpha, bool(fs.opaque_materials), inside)
        self._visible_cache = self._xf, key, result
        return result

    def visible_parts(self, VP, vis, ghost, alpha, fs):
        """(opaque parts, translucent parts) of this frame, in model order: the GL renderer's culling."""
        parts = self.model.parts
        draws, oit = self._visible_idx(VP, vis, ghost, alpha, fs)
        return [parts[i] for i in draws.tolist()], [parts[i] for i in oit.tolist()]

    def _warn_once(self, key, message):
        """States this step does not render: say so once per model instead of silently drawing something else."""
        if key not in self._warned:
            self._warned.add(key)
            log.warning("wgpu renderer: %s", message)

    def _check_supported(self, m, fs, draws, oit, any_clip):
        if len(oit):
            pass

    # ------------------------------------------------------------------ targets
    def _pick_samples(self, msaa):
        want = max(1, int(msaa))
        for n in (8, 4, 2):
            if n <= want and n <= self.max_samples:
                return n
        return 1

    def _decode_resources(self):
        """The resolve's decode tables: the culler's (cro, lay) or one-word dummies (a culled id never reaches them)."""
        if self.culler is not None and self.culler.buf:
            cro, lay = self.culler.decode_bind_group_entries()
        else:
            if self._dec_dummy is None:
                self._dec_dummy = (self.device.create_buffer(size=16, usage=BU.STORAGE, label="dec_cro"),
                                   self.device.create_buffer(size=CULL_LAY_BYTES, usage=BU.UNIFORM, label="dec_lay"))
            cro, lay = self._dec_dummy
        return ({"buffer": cro, "offset": 0, "size": cro.size}, {"buffer": lay, "offset": 0, "size": CULL_LAY_BYTES})

    def _make_bg_vis(self, cap_col_view):
        cro, lay = self._decode_resources()
        return self.device.create_bind_group(layout=self._bgl_vis(self.samples), entries=[
            {"binding": 0, "resource": self.v["vis_id"]}, {"binding": 2, "resource": self.v["bg"]},
            {"binding": 6, "resource": self.v["vis_depth"]},
            {"binding": 7, "resource": cap_col_view}, {"binding": DEC_CRO, "resource": cro}, {"binding": DEC_LAY, "resource": lay}])

    def _ensure_targets(self, w, h, samples):
        if self.size == (w, h) and self.samples == samples and self.t:
            return
        for tex in self.t.values():
            tex.destroy()
        if self.oit_t is not None:
            OitPass.destroy_targets(self.oit_t)
        # its kept views, bind groups and depth-chain records are of the textures just destroyed, and its own scratch
        # textures of any other render size (window, render scale, a grab at another scale) are not used again
        self.post.forget(keep=(w, h))
        self._final_bg = None
        self._plain_frame = None
        d = self.device
        RA, TB, CS, CD = TU.RENDER_ATTACHMENT, TU.TEXTURE_BINDING, TU.COPY_SRC, TU.COPY_DST
        t = {}
        t["vis_id"] = d.create_texture(size=(w, h, 1), format=self.id_format, sample_count=samples, usage=RA | TB,
                                       label="vis_id")
        t["vis_depth"] = d.create_texture(size=(w, h, 1), format="depth32float", sample_count=samples, usage=RA | TB,
                                          label="vis_depth")
        t["res_order"] = d.create_texture(size=(w, h, 1), format="depth32float", usage=RA, label="res_order")
        t["tri"] = d.create_texture(size=(w, h, 1), format="r32uint", usage=RA | TB | CS, label="tri")
        t["id"] = d.create_texture(size=(w, h, 1), format="rg32float", usage=RA | TB | CS, label="id")
        t["nd"] = d.create_texture(size=(w, h, 1), format="rgba32float", usage=RA | TB | CS, label="nd")
        t["ssao_depth"] = d.create_texture(size=(w, h, 1), format="r32float", usage=RA | TB | CS, label="ssao_depth",
                                           mip_level_count=depth_mip_levels(w, h) if self.post.far_mips else 1)
        t["bg"] = d.create_texture(size=(w, h, 1), format="rgba16float", usage=RA | TB | CS | CD, label="backdrop")
        t["opaque"] = d.create_texture(size=(w, h, 1), format="rgba16float", usage=RA | TB | CS | CD, label="opaque")
        t["ao"] = d.create_texture(size=(w, h, 1), format="rgba16float", usage=RA | TB, label="ao")
        t["ao_tmp"] = d.create_texture(size=(w, h, 1), format="rgba16float", usage=RA | TB, label="ao_tmp")
        t["accum"] = d.create_texture(size=(w, h, 1), format="rgba16float", usage=RA | TB, label="accum")
        t["weight"] = d.create_texture(size=(w, h, 1), format="r16float", usage=RA | TB, label="weight")
        t["comp"] = d.create_texture(size=(w, h, 1), format="rgba8unorm", usage=RA | TB, label="composite")
        self.t = t
        self.v = {k: v.create_view() for k, v in t.items()}
        self.v["ssao_depth"] = t["ssao_depth"].create_view(base_mip_level=0, mip_level_count=1)   # the geometry pass's target
        self.oit_t = self.oit.make_targets(w, h, samples)
        self.size, self.samples = (w, h), samples
        self._bg_vis_none = self._make_bg_vis(self._cap_none)
        self._bg_vis_cap = None
        self._bg_vis = self._bg_vis_none
        self._bg_res = d.create_bind_group(layout=self.bgl_res, entries=[
            {"binding": 3, "resource": self.v["tri"]}, {"binding": 4, "resource": self.v["id"]},
            {"binding": 5, "resource": self.v["nd"]}])
        self._bg_shade = None

    def _tab_layout(self, rows_cap, looks_cap):
        """Word offsets of the sections of the table buffer (tables.wgsl) and its size in words."""
        n_parts = max(len(self.model.parts), 1)
        n_items = max(len(self.model.items), 1)
        sizes = (("ptab", n_parts * PTAB_STRIDE), ("anim", n_items * 12), ("looks", looks_cap * SHADE_WORDS),
                 ("draws", rows_cap * DRAW_FLOATS))
        off, at = {}, 0
        for name, n in sizes:
            off[name] = at
            at += -(-n // TAB_ALIGN) * TAB_ALIGN
        return off, at

    def _ensure_table(self, rows, looks):
        rows_cap, looks_cap = self._tab_caps
        if self._tab is not None and rows_cap >= rows and looks_cap >= looks:
            return
        rows_cap = max(rows_cap, 64, 1 << (max(rows, 1) - 1).bit_length())
        looks_cap = max(looks_cap, 16, 1 << (max(looks, 1) - 1).bit_length())
        if self._tab is not None:
            self._tab.destroy()
        off, words = self._tab_layout(rows_cap, looks_cap)
        self._tab = self.device.create_buffer(size=words * 4, usage=BU.STORAGE | BU.COPY_DST, label="tab")
        self._tab_caps, self._tab_off = (rows_cap, looks_cap), off
        self._draws_on_gpu = None                # a new buffer holds no draw rows yet
        # the sections that persist between frames are written again (draws are written every frame, the anim section by
        # _upload_anim when its key changes: forget the key)
        self.queue.write_buffer(self._tab, off["ptab"] * 4, np.ascontiguousarray(self._ptab_words))
        if self._look_bytes:
            self.queue.write_buffer(self._tab, off["looks"] * 4, np.frombuffer(b"".join(self._look_bytes), dtype=np.uint8))
        self._looks_written = len(self._look_bytes)
        if self._anim_data is not None:
            self.queue.write_buffer(self._tab, off["anim"] * 4, self._anim_data)
        self.queue.write_buffer(self._tinfo, 0, np.array([off["ptab"], off["anim"], off["looks"], off["draws"]], dtype=np.uint32))
        d = self.device
        res = lambda b, o=0, n=None: {"buffer": b, "offset": o, "size": b.size - o if n is None else n}
        frame = res(self._frame_ub, 0, FRAME_BYTES)
        self._bg0_vis = d.create_bind_group(layout=self.bgl0_vis, entries=[
            {"binding": 0, "resource": frame}, {"binding": 1, "resource": res(self._tab)},
            {"binding": 2, "resource": res(self._tinfo)}])
        self._bg0_res = d.create_bind_group(layout=self.bgl0_res, entries=[
            {"binding": 0, "resource": frame}, {"binding": 1, "resource": res(self._tab)},
            {"binding": 2, "resource": res(self._tinfo)}, {"binding": 4, "resource": res(self._sg, 0, SHADE_SIZE)}])

    def anim_section(self):
        """(buffer, byte offset, byte size) of the per-item animation table inside the table buffer."""
        n_items = max(len(self.model.items), 1)
        return self._tab, self._tab_off["anim"] * 4, n_items * 48

    # ------------------------------------------------------------------ shading data
    def _ambient(self):
        world = self.world or DEFAULT_WORLD
        return round(float(np.mean(world.get("ambient_colour", [0.5] * 3))) * float(world.get("ambient_strength", 0.3)), 4)

    def _auto_ao_radius(self):
        um = self.model.um_per_bu() if self.model else 0
        if um and um <= 50:
            return 4.5 / um                     # 4.5 um: the gaps between packed cells
        return self.model_diag * 0.017

    def _refresh_env(self, s):
        key = (round(s.studio, 3), self._ambient())
        if key == self._env_key:
            return
        env = make_env(studio=s.studio, ambient=self._ambient())
        self.env_sh = sh9_irradiance(env)
        spec, src = self.post.build_env_spec(env)
        if self.env_spec is not None:
            self.env_spec.destroy()
            self.env_src.destroy()
        self.env_spec, self.env_src = spec, src
        self._env_key = key
        self._bg_shade = None

    def _lights(self, V, s):
        """The camera-relative light rig as the GL renderer builds it: [(direction, radiance, size, factor)] x 3."""
        key = (s.light_scale, tuple((spec["azimuth_deg"], spec["elevation_deg"], tuple(spec.get("colour", (1, 1, 1))),
                                    spec["energy"], spec.get("size_factor", 0.35)) for spec in (self.rig or DEFAULT_RIG)[:3]))
        if self._rig_cache is None or self._rig_cache[0] != key:
            rig = []
            for az, el, colour, energy, factor in key[1]:
                az, el = math.radians(az), math.radians(el)
                dv = np.array([math.cos(el) * math.sin(az), math.sin(el), math.cos(el) * math.cos(az)])
                E = np.array(colour, float) * float(energy) / math.pi * s.light_scale
                rig.append((dv, E, float(factor) * 0.5642, float(factor)))
            self._rig_cache = key, rig
        Rinv = V[:3, :3].T
        lights = []
        for dv, E, size_eq, factor in self._rig_cache[1]:
            L = Rinv @ dv
            lights.append((L / np.linalg.norm(L), E, size_eq, factor))
        while len(lights) < 3:
            lights.append((np.array([0.0, 1.0, 0.0]), np.zeros(3), 0.1, 0.1))
        return lights

    def _gl_fake(self):
        return SimpleNamespace(
            t={"ao": _Null()}, shadow_maps=[(_Null(),)] * 3, _shadow_mats=[np.eye(4)] * 3, _shadow_texel=[0.01] * 3,
            _shadow_soft=[1.0] * 3, env=SimpleNamespace(spec=_Null(), sh=self.env_sh), white=_Null())

    def _global_uniforms(self, V, campos, lights, s, size, camera, clip):
        """The frame-wide ShadeU bytes: what GL's _draw_shaded sets once per pass (the same functions, on a recorder)."""
        # Only the six view fields change on an orbit. Build a fresh canonical template for every other
        # change, including edits to the rig and clip arrays in place. Keep the offsets from the WGSL layout.
        key = (size, bool(camera.ortho), bool(s.ao), float(s.ao_direct), float(s.env_diffuse), float(s.env_spec),
               float(s.bounce * s.light_scale), _array_key(self.env_sh), tuple((E.tobytes(), sz) for _, E, sz, _ in lights),
               _array_key(clip[0]), tuple(clip[1]), int(clip[2]))
        if self._sg_template is not None and self._sg_template[0] == key:
            data = self._sg_template[1].copy()
            view, eye, back, *dirs = _VIEW_FIELDS
            data[view:view + 16].reshape(4, 4)[:] = V.T
            data[eye:eye + 3] = campos
            # OrbitCamera.basis constructs two unused cross products to return this direction.
            data[back:back + 3] = (camera.forward_dir() if getattr(camera.basis, "__func__", None) is OrbitCamera.basis
                                   else camera.basis()[2])
            for offset, light in zip(dirs, lights):
                data[offset:offset + 3] = light[0]
            return data.tobytes()
        rec = _Rec()
        fake = self._gl_fake()
        _GL._light_uniforms(fake, rec, V, campos, lights, s, size, camera)
        _GL._clip_uniforms(rec, clip)
        if self._sg_runs is None:           # the bytes those two functions set, for the translucent pass's per-draw records
            self._sg_runs = dtab.byte_runs([FIELD_BY_NAME[name] for name in rec if name in FIELD_BY_NAME])
        packed = pack_shading_uniforms(rec)
        self._sg_template = key, np.frombuffer(packed, dtype=np.float32)
        return packed

    def _oit_frame(self, oit_idx, s, fs, ghost, alpha):
        """The translucent draws of the frame (GL's pass 5, `_draw_shaded(p_oit, ...)`) as arrays in the main pass's draw
        order, the arguments of OitPass.encode_parts; None when nothing is drawn. A part's ShadeU look record is the one
        the opaque pass uses (_look_recs: GL's _set_look, flip, morph weight, noclip, batched and, when not batched, the
        highlight), so nothing is packed per part here; the frame-wide fields are laid over it in the pass."""
        ps = self._ps
        levels = self._levels()
        records = self._look_state(s, fs)
        key = (_array_key(oit_idx), levels.tobytes(), _array_key(ghost), _array_key(alpha),
               float(s.ghost_alpha), bool(fs.opaque_materials))
        old = self._oit_inputs
        if old is not None and old[0] is self._xf and old[1] is records and old[2] == key:
            return old[3]
        idx, k, first, count = dtab.order_draws(ps, oit_idx, levels)
        if not len(idx):
            return None
        xa = self._part_xf(idx)
        rec = self._look_recs(idx, s, fs, records)[idx]
        item = ps.item[idx]
        rows = dtab.oit_rows(self._oit_base[0], self._oit_base[1], idx, xa["row"][idx], xa["weight"][idx],
                             np.asarray(ghost)[item], np.asarray(alpha)[item], float(s.ghost_alpha), bool(fs.opaque_materials))
        ta = self._look_tex_arr
        if ta is None or len(ta) != len(self._look_bytes):
            ta = self._look_tex_arr = np.array([-1 if self._look_tex.get(i) is None else int(self._look_tex[i])
                                                for i in range(len(self._look_bytes))], dtype=np.int64)
        result = {"part": idx, "level": k, "first": first, "count": count, "rows": rows, "look": rec, "tex": ta[rec]}
        self._oit_inputs = self._xf, records, key, result
        return result

    def _look_index(self, p, s, fs, flip, noclip, weight):
        """Index of the ShadeU record of this part's look in the looks table (built once per distinct look state)."""
        lk = self._look_keys[p.id]
        batched = lk is not None
        it = p.item
        sig = (lk if batched else ("part", p.id), flip, noclip, round(weight, 6), bool(fs.opaque_materials),
               bool(s.stripes), round(float(s.tissue), 6))
        if not batched:
            flat = fs.override.get(it)
            if flat is None and fs.colours is not None:
                flat = tuple(float(x) for x in fs.colours[it])
            hl = 0.45 if it in fs.selected else (0.18 if (it == fs.hovered or (s.hovered and s.hovered == it + 1)) else 0.0)
            sig += (None if flat is None else tuple(flat), hl, tuple(s.highlight), tuple(s.hover_highlight))
        idx = self._look_idx.get(sig)
        if idx is not None:
            return idx
        rec = _Rec()
        _GL._set_look(self._fake, rec, p, s, fs, batched)
        rec("u_flip", flip)
        rec("u_weight", weight)
        rec("u_noclip", noclip)
        rec("u_batched", 1 if batched else 0)
        self._look_tex[len(self._look_bytes)] = p.look.texture if int(rec.get("u_has_tex", 0)) == 1 else None
        if not batched:
            if it in fs.selected:
                rec("u_highlight", 0.45)
                rec("u_highlight_col", np.array(s.highlight))
            elif it == fs.hovered or (s.hovered and s.hovered == it + 1):
                rec("u_highlight", 0.18)
                rec("u_highlight_col", np.array(s.hover_highlight))
            else:
                rec("u_highlight", 0.0)
        idx = len(self._look_bytes)
        self._look_bytes.append(pack_shading_uniforms(rec))
        self._look_feat.append(_look_features(rec))
        self._look_idx[sig] = idx
        return idx

    def _upload_item_state(self, fs, s, ghost, alpha):
        """Per item: (id + 1, selected, highlight, x-ray), (flat colour, on), (highlight colour, opacity): GL's items_tex."""
        n = len(self.model.items)
        inputs = (_array_key(ghost), _array_key(alpha), _array_key(fs.colours),
                  tuple((i, tuple(c)) for i, c in fs.override.items()), frozenset(fs.selected),
                  fs.hovered, s.hovered, tuple(s.highlight), tuple(s.hover_highlight))
        if self._item_inputs == inputs:
            return
        st = np.zeros((3, max(n, 1), 4), dtype=np.float32)
        st[0, :n, 0] = np.arange(1, n + 1)
        st[0, :n, 3] = ghost
        st[2, :n, 3] = alpha
        for hovered in {fs.hovered, s.hovered - 1 if s.hovered else -1}:
            if 0 <= hovered < n and hovered not in fs.selected:
                st[0, hovered, 2] = 0.18
                st[2, hovered, :3] = s.hover_highlight
        for it in fs.selected:
            if 0 <= it < n:
                st[0, it, 1] = 1.0
                st[0, it, 2] = 0.45
                st[2, it, :3] = s.highlight
        if fs.colours is not None:
            st[1, :n, :3] = np.asarray(fs.colours, dtype=np.float32)[:n]
            st[1, :n, 3] = 1.0
        for it, colour in fs.override.items():
            if 0 <= it < n:
                st[1, it] = (*colour, 1.0)
        data = st.tobytes()
        if data != self._item_state:
            self.queue.write_texture({"texture": self.items_tex, "mip_level": 0, "origin": (0, 0, 0)}, st,
                                     {"bytes_per_row": st.shape[1] * 16, "rows_per_image": 3}, (st.shape[1], 3, 1))
            self._item_state = data
        self._item_inputs = inputs

    def _upload_anim(self, fs):
        """Per item (u_aw, u_ag) and the cycle phase, for morph.wgsl; all zero (animation off) unless the model has animation
        vertices and the frame carries an animation frame, exactly GL's `_anim_uniforms` condition."""
        m = self.model
        n = len(m.items)
        on = m.anim_vertices is not None and fs.anim_frame is not None
        key = (np.float32(fs.anim_t).tobytes(), _array_key(fs.anim_frame)) if on else None
        if key == self._anim_key:
            return
        tab = np.zeros((n, 3, 4), np.float32)
        if on:
            tab[:, 0] = np.asarray(fs.anim_frame)[0, :n]
            tab[:, 1] = np.asarray(fs.anim_frame)[1, :n]
            tab[:, 2, 0] = np.float32(fs.anim_t)
            tab[:, 2, 1] = 1.0
        if self._tab is not None:
            self.queue.write_buffer(self._tab, self._tab_off["anim"] * 4, tab)
        self._anim_key, self._anim_data = key, tab

    def _slot_of(self, image_index):
        return 0 if image_index is None else 1 + self._tex_slots.index(image_index)

    def _texture_view(self, image_index):
        """The albedo of glTF image `image_index`: rgba8unorm-srgb with a full mip chain (GL: GL_SRGB8_ALPHA8, build_mipmaps,
        trilinear, anisotropy 8, longest side capped at 4096); a white texel when the image cannot be read."""
        hit = self._tex.get(image_index)
        if hit is not None:
            return hit[1]
        try:
            import io
            from PIL import Image
            im = Image.open(io.BytesIO(self.model.doc.images[image_index])).convert("RGBA")
            if max(im.size) > 4096:
                k = 4096 / max(im.size)
                im = im.resize((max(1, int(im.size[0] * k)), max(1, int(im.size[1] * k))), Image.LANCZOS)
            levels = mip_chain(np.asarray(im, dtype=np.uint8))
            tex = self.device.create_texture(size=(im.size[0], im.size[1], 1), format="rgba8unorm-srgb", mip_level_count=len(levels),
                                             usage=TU.TEXTURE_BINDING | TU.COPY_DST, label=f"albedo{image_index}")
            for k, lv in enumerate(levels):
                self.queue.write_texture({"texture": tex, "mip_level": k, "origin": (0, 0, 0)}, np.ascontiguousarray(lv),
                                         {"bytes_per_row": lv.shape[1] * 4, "rows_per_image": lv.shape[0]}, (lv.shape[1], lv.shape[0], 1))
            view = tex.create_view()
        except Exception:                       # a bad image draws white, as GL falls back to its white texture
            tex, view = self._white, self._white.create_view()
        self._tex[image_index] = (tex if tex is not self._white else self.device.create_texture(
            size=(1, 1, 1), format="rgba8unorm", usage=TU.TEXTURE_BINDING), view)
        return view

    def _shade_bind_group(self, slot=0, first=0):
        """Group 1 of the resolve passes: items, AO, specular environment, the albedo of texture `slot` (0: white) and the pass
        info (slot, 1 = add the backdrop)."""
        if not self._bg_shade:
            self._items_v = self.items_tex.create_view()
            self._spec_v = self.env_spec.create_view(dimension="2d-array")
            self._bg_shade = {}
        key = (slot, first, self._capon)
        if key not in self._bg_shade:
            ub = self._pass_ub.get(key)
            if ub is None:
                ub = self.device.create_buffer_with_data(data=np.array([slot, first, self._capon, 0], np.uint32), usage=BU.UNIFORM,
                                                         label=f"pass{key}")
                self._pass_ub[key] = ub
            albedo = self._white_view if slot == 0 else self._texture_view(self._tex_slots[slot - 1])
            self._bg_shade[key] = self.device.create_bind_group(layout=self.bgl_shade, entries=[
                {"binding": 0, "resource": {"buffer": ub, "offset": 0, "size": 16}},
                {"binding": 1, "resource": self._items_v},
                {"binding": 2, "resource": self.v["ao"]},
                {"binding": 3, "resource": self._spec_v},
                {"binding": 4, "resource": albedo},
                {"binding": 5, "resource": self._s_ao}, {"binding": 6, "resource": self.post.s_env},
                {"binding": 7, "resource": self._s_tex}])
        return self._bg_shade[key]

    # ------------------------------------------------------------------ the draw table
    def _build_table(self, draws, s, fs):
        """Sort the parts into the GL draw order, split long draws and fill the table. Returns (table, entries,
        prim_bits) where entries are (slot, part index, level, first_index, index_count) per draw."""
        ps = self._ps
        if not isinstance(draws, np.ndarray):          # a list of parts (the form visible_parts returns)
            draws = np.fromiter((ps.index_of[p.id] for p in draws), dtype=np.int64, count=len(draws))
        # Compare the *inputs* before sorting, selecting and gathering every field again. Each map of
        # look indices is append-only (-1 -> record), and was filled for all of these draws on a hit.
        chosen = frozenset(fs.selected)
        anim_on = self.model.anim_vertices is not None and fs.anim_frame is not None
        scalars = (bool(anim_on), int(self.prim_bits_max))
        levels = self._levels()
        records = self._look_state(s, fs)
        key = (_array_key(draws), levels.tobytes(), chosen, scalars)
        old, d = self._table_inputs, self._draws
        if (d is not None and d.xf is self._xf and old is not None and old[0] is records and old[1] == key):
            self._frame_feat = d.feat
            return d.table, d.entries, d.bits
        idx, k, first, count = dtab.order_draws(ps, draws, levels)
        xa = self._part_xf(idx)
        rec = self._look_recs(idx, s, fs, records)[idx]
        item = ps.item[idx]
        if len(chosen) == 1:
            sel = item == next(iter(chosen))
        else:
            sel = np.isin(item, np.fromiter(chosen, dtype=np.int64, count=len(chosen))) if chosen else np.zeros(len(idx), dtype=bool)
        sig = np.stack([idx, k, sel.astype(np.int64), rec])
        if d is not None and d.same(sig, scalars, self._xf):       # nothing the table is made of has changed: the last one
            self._table_inputs = records, key
            self._frame_feat = d.feat
            return d.table, d.entries, d.bits
        flags = xa["noclip"][idx] * DRAW_NOCLIP + xa["flip"][idx] * DRAW_MIRRORED + sel * DRAW_SELECTED
        weight = xa["weight"][idx]
        if self._tex_slots:
            used, inverse = np.unique(rec, return_inverse=True)
            tex_of = np.array([self._slot_of(self._look_tex.get(r)) for r in used.tolist()], dtype=np.int64)
            tex_slot = tex_of[inverse.reshape(-1)]
            slots = sorted({0, *tex_of.tolist()})
        else:
            used = np.unique(rec)
            tex_slot = np.zeros_like(rec)
            slots = [0]
        try:
            table, entries, bits, slot0 = dtab.build_rows(idx, k, first, count, self.prim_bits_max, xa["row"][idx], item,
                                                          ps.page[idx], flags, weight, rec, tex_slot)
        except dtab.SlotError as exc:
            raise RendererError(f"{exc.args[0]} draw slots do not fit a 32-bit visibility id") from None
        feat = 0
        for r in used.tolist():
            feat |= self._look_feat[r]
        if np.any(weight != 0.0):
            feat |= FEAT_MORPH
        if anim_on and np.any(ps.anim[idx]):
            feat |= FEAT_ANIM
        self._frame_feat = feat
        # Material/selection/transform changes can leave every draw command intact. Commands bind
        # the live table, so preserve their bundle while replacing the table and culler inputs.
        if d is not None and entries == d.entries:
            entries = d.entries
        self._draws = dtab.FrameDraws(sig=sig, scalars=scalars, xf=self._xf, table=table, entries=entries, bits=bits, feat=feat,
                                      slot0=slot0, tex_slots=slots,
                                      drawn_tris=int((count // 3).sum()))
        self._table_inputs = records, key
        return table, entries, bits

    def _frame_draws(self, entries):
        """What is kept with the draw table whose entry list is ``entries`` (None: not the kept table's list)."""
        d = self._draws
        return d if d is not None and d.entries is entries else None

    # ------------------------------------------------------------------ frame
    def _ts(self, qs, a, b=None, only=None):
        """timestamp_writes for a pass: begin index a, end index b (either may be None)."""
        if qs is None:
            return None
        tw = {"query_set": qs}
        if a is not None:
            tw["beginning_of_pass_write_index"] = a
        if b is not None:
            tw["end_of_pass_write_index"] = b
        return tw

    def _want_cull(self, drawn_tris, any_drawn, key=None):
        """Does this frame cull for real? "on" always, "off" / "plain" never; "auto" asks the governor (cull_policy.py), which reads the
        culler's counters of recent frames and compares what culling saves with what it costs. Compressed geometry that is not culled
        still goes through the culler, accepting every cluster (see _use_cull)."""
        if self.culler is None or not any_drawn:
            return False
        if self.cull_mode in ("off", "plain"):
            return False
        if self.cull_mode == "on":
            return True
        if self.gov is None:
            return drawn_tris >= self.cull_min_tris
        return self.gov.decide(drawn_tris, key)

    def _use_cull(self, drawn_tris, any_drawn, want=None):
        """Does this frame go through the cluster culler? (the geometry must be cluster ordered, i.e. a culler exists)"""
        if self.culler is None or not any_drawn:
            return False
        if self._cmp:                       # compressed geometry has no hardware index buffer: opaque parts always go through the culler
            return True
        return self._want_cull(drawn_tris, any_drawn) if want is None else want

    def _frame_parts(self, entries):
        """(FrameParts for the culler, model part index per row) of the frame's draw entries: one row per part, in table order,
        slot0 = the part's first draw slot (its slots are consecutive). Made once per built table."""
        d = self._frame_draws(entries)
        if d is not None:
            if d.parts is None:
                idx = d.sig[0]
                xa = self._part_xf(idx)
                d.parts = (FrameParts(part=idx.copy(), level=d.sig[1].copy(), matrix=xa["M"][idx],
                                      noclip=xa["noclip"][idx].astype(np.uint32), weight=xa["weight"][idx].astype(np.float32),
                                      slot0=d.slot0.astype(np.uint32)), idx.tolist())
            return d.parts
        first = {}
        for slot, pi, k, _first, _count in entries:
            if pi not in first:
                first[pi] = (slot, k)
        pis = list(first)
        parts = self.model.parts
        xf = [self._transform(parts[pi]) for pi in pis]
        fp = FrameParts(part=np.array(pis, dtype=np.int64), level=np.array([first[pi][1] for pi in pis], dtype=np.int64),
                        matrix=np.stack([x[0] for x in xf]).astype(np.float64), noclip=np.array([x[4] for x in xf], dtype=np.uint32),
                        weight=np.array([x[3] for x in xf], dtype=np.float32),
                        slot0=np.array([first[pi][0] for pi in pis], dtype=np.uint32))
        return fp, pis

    def _draw_slots(self, rp, entries):
        """One indexed draw per entry (slot, part, level, first index, index count) with the plain visibility pipeline set."""
        current = -1
        cmp = self._cmp
        for slot, pi, k_, first, count in entries:
            page = int(self.geom.page_of[pi])
            if page != current:
                rp.set_bind_group(1, self._vis_page_bg[page])
                if not cmp:
                    rp.set_index_buffer(self.geom.pages[page].buffer, "uint32", self.geom.pages[page].index_byte_offset,
                                        self.geom.pages[page].index_bytes)
                current = page
            if cmp:                      # compressed pages: vertex_index = logical index position (geom.wgsl g_vertex)
                rp.draw(count, 1, first, slot)
            else:
                rp.draw_indexed(count, 1, first, 0, slot)

    def _draw_plain_visibility(self, rp, entries, samples, clip, classes=None):
        """Replay unchanged visibility commands without encoding each part through Python again.

        Bundles retain bindings, not their buffer contents: the current camera, draw table and animation uploads
        are still read on every execution. A changed draw list or resource invalidates the sole cached bundle.
        Wait for a repeated list before recording it, so changing LOD/frustum lists keep the ordinary path.
        For a cut, the current part classes must also match, including all skipped parts.
        """
        if classes is None:
            pipe, clipped = self._vis_pipe(samples, clip), None
        else:
            used = set(classes.values())
            pipe = self._vis_pipe(samples, False) if cutclass.KEPT in used else None
            clipped = self._vis_pipe(samples, True) if cutclass.STRADDLE in used else None
            if pipe is None and clipped is None:
                return
        key = (entries, pipe, clipped, self._bg0_vis, self.geom, self._vis_page_bg)
        kept = self._vis_bundle
        commands = rp
        if self.render_bundles and len(entries) >= 16:
            if kept is not None and all(a is b for a, b in zip(kept[0], key)) and kept[2] == classes:
                if kept[1] is not None:
                    rp.execute_bundles([kept[1]])
                    return
                commands = self.device.create_render_bundle_encoder(
                    color_formats=[self.id_format], depth_stencil_format="depth32float", sample_count=samples,
                    label="model visibility")
            else:
                self._vis_bundle = (key, None, classes)
        else:
            self._vis_bundle = None
        if classes is None:
            commands.set_pipeline(pipe)
            commands.set_bind_group(0, self._bg0_vis)
            self._draw_slots(commands, entries)
        else:
            commands.set_bind_group(0, self._bg0_vis)
            self._draw_cut(commands, entries, classes, pipe, clipped)
        if commands is not rp:
            bundle = commands.finish(label="model visibility")
            self._vis_bundle = (key, bundle, classes)
            rp.execute_bundles([bundle])

    def _cut_classes(self, entries, planes, on, mode, V, Pm, height, ortho):
        """{part index: cutclass class} of the parts the frame draws (plain path of a cut view). The signed distances of the part's
        world box to the planes depend on the box, its matrix of this frame (explode and node offsets included) and the planes,
        not on the camera: they are kept until one of those changes; only the pixel margin (cutclass.pixel_margin) is per frame.
        Morphed and animated parts are never proved: STRADDLE."""
        anim_on = self.model.anim_vertices is not None and self._fs.anim_frame is not None
        d = self._frame_draws(entries)
        if d is None:
            pis = tuple(sorted({e[1] for e in entries}))
        else:
            if d.cut_parts is None:
                d.cut_parts = tuple(sorted(d.sig[0].tolist()))
            pis = d.cut_parts
        key = (planes.tobytes(), tuple(on), int(mode), bool(anim_on), pis)
        xf_id, ckey, st = self._cut_cache
        if xf_id is not self._xf or ckey != key:
            if self._cut_boxes is None:
                self._cut_boxes = (np.asarray([p.local_min for p in self.model.parts], np.float64),
                                   np.asarray([p.local_max for p in self.model.parts], np.float64))
            idx = np.asarray(pis, dtype=np.int64)
            xa = self._part_xf(idx)
            lo, hi = self._cut_boxes
            wc, A, h = cutclass.box_world(lo[idx], hi[idx], xa["M"][idx])
            dlo, dhi = cutclass.plane_bounds(wc, A, h, planes, on)
            plen = [float(np.linalg.norm(planes[i][:3].astype(np.float64))) for i in range(3) if on[i]]
            straddle = xa["weight"][idx] != 0.0
            if anim_on:
                straddle |= self._ps.anim[idx]
            st = (wc, A, h, dlo, dhi, plen, straddle, xa["noclip"][idx].astype(bool))
            self._cut_cache = (self._xf, key, st)
        wc, A, h, dlo, dhi, plen, straddle, never = st
        tan_y = abs(1.0 / Pm[1, 1])
        res = cutclass.classes_from_bounds(dlo, dhi, plen, cutclass.pixel_margin(wc, A, h, V, tan_y, ortho, height), mode, straddle, never)
        return dict(zip(pis, res.tolist()))

    def _draw_cut(self, rp, entries, cls, pipe, clipped):
        """_draw_slots of a cut view: parts wholly on the removed side are skipped, the ones wholly on the kept side take the plain
        fragment stage (early depth rejection), the rest the discard. Draw order is kept (runs of one class between pipeline sets)."""
        run, last = [], None
        for e in entries:
            c = cls[e[1]]
            if c == cutclass.REMOVED:
                continue
            if c != last and run:
                rp.set_pipeline(clipped if last == cutclass.STRADDLE else pipe)
                self._draw_slots(rp, run)
                run = []
            last = c
            run.append(e)
        if run:
            rp.set_pipeline(clipped if last == cutclass.STRADDLE else pipe)
            self._draw_slots(rp, run)

    def _upload_uniforms(self, f, sg, size):
        """The three buffers are dedicated to this renderer. Publish a new value only after its write succeeds."""
        frame = f.tobytes()
        if self._frame_bytes != frame:
            self.queue.write_buffer(self._frame_ub, 0, f)
            self._frame_bytes = frame
        if self._shade_bytes != sg:
            self.queue.write_buffer(self._sg, 0, np.frombuffer(sg, dtype=np.uint8))
            self._shade_bytes = sg
        if self._final_size != size:
            self.queue.write_buffer(self._final_ub, 0, np.asarray(size, dtype=np.float32))
            self._final_size = size

    def _backdrop(self, s):
        """The background settings often stay constant over thousands of camera updates."""
        world = self.world or DEFAULT_WORLD
        top, bottom = s.background if s.background is not None else (world.get("top_hex", "#20242b"),
                                                                     world.get("bottom_hex", "#12141a"))
        colour = getattr(s, "background_spot", None)
        strength = float(getattr(s, "background_spot_strength", 0.0))
        key = (tuple(top), tuple(bottom), None if colour is None else tuple(colour), strength, float(s.exposure), bool(s.tonemap))
        if self._backdrop_inputs is not None and self._backdrop_inputs[0] == key:
            return self._backdrop_inputs[1]
        k = 2.0 ** -float(s.exposure)
        spot = None if colour is None else np.array(backdrop_linear(colour, s.tonemap)) * k
        bottom = np.array(backdrop_linear(bottom, s.tonemap)) * k
        top = np.array(backdrop_linear(top, s.tonemap)) * k
        result = bottom, top, spot, strength, pack_backdrop(bottom, top, spot, strength)
        self._backdrop_inputs = key, result
        return result

    @property
    def needs_frame(self) -> bool:
        """The last frame is not final yet: the moonshot path is still adding samples to a still view. The view
        keeps repainting until it is."""
        return self.moonshot.converging

    def render(self, target, size, camera, s, fs=None, out_size=None):
        """Render one frame into ``target`` (a wgpu texture, rgba8unorm, RENDER_ATTACHMENT). ``size`` is the render
        resolution, ``out_size`` the target's when the picture is scaled on the way."""
        self.frame_ok = False
        w, h = max(int(size[0]), 2), max(int(size[1]), 2)
        ow, oh = (int(out_size[0]), int(out_size[1])) if out_size is not None else (w, h)
        self._ids_cache = None
        samples = self._pick_samples(s.msaa)
        self._ensure_targets(w, h, samples)
        self._refresh_env(s)
        aspect = w / h
        camera.aspect = aspect
        V = camera.view_matrix()
        Pm = camera.proj_matrix(aspect)
        VP = Pm @ V
        self.last_vp = VP
        campos = camera.position()
        halves = camera.ortho_halves(aspect) if camera.ortho else camera.half_tans(aspect)
        self.last_camera = (V, Pm, aspect, camera.ortho, halves, (w, h))
        near, far = camera.near_far()
        m = self.model
        have = m is not None and self.geom is not None
        fs, vis, ghost, alpha = self._state(fs) if m is not None else (fs or FrameState(), None, None, None)
        self._fs = fs
        if m is not None:
            if self._ps.materials_changed(m.parts):
                if any(p.look.texture is not None and p.look.alpha_cut > 0.0 for p in m.parts):
                    raise NotImplementedError("alpha-cut textures are not supported by the wgpu renderer yet")
                self._set_materials(m.parts)
                self._ps.set_materials(m.parts)
            self._refresh_transforms(m)
            self._level_arr, self._level_dict = self._lod_array(V, halves, camera.ortho, h), None
        clip_planes = np.array(fs.clip_planes, dtype=np.float32)
        clip_on = tuple(int(bool(x)) for x in fs.clip_on)
        any_clip = any(clip_on)
        self.moonshot.poll()
        if have and not any_clip and self.moonshot.take_frame((w, h), VP):
            lights = self._lights(V, s)
            if self.moonshot.render_frame(target, (w, h), (ow, oh), camera, s, fs, vis, ghost, alpha,
                                          V, Pm, VP, campos, halves, lights, near, far):
                self._pick_clipped = False
                return
        # This frame takes the classic path: the readback targets and the triangle ids are its own.
        self.moonshot.need_readback = False
        self.moonshot.last_active = False
        draws, oit_idx = [], ()
        if m is not None:
            # part indices; the part objects only for the pass that walks them (cut faces)
            draws, oit_idx = self._visible_idx(VP, vis, ghost, alpha, fs)
            self._check_supported(m, fs, draws, oit_idx, any_clip)
            self._upload_item_state(fs, s, ghost, alpha)
            self._upload_anim(fs)
        lights = self._lights(V, s)
        clip = (clip_planes, clip_on, int(fs.clip_mode))
        # ---- cut faces: which items are cut and the per-part uniforms (None when nothing is cut)
        cplan = None
        if any_clip and have and len(draws):
            cplan = self.caps.plan(m, self.geom, [m.parts[i] for i in draws.tolist()], VP, V, (w, h), fs, s, clip, camera)
        elif not any_clip and self.caps.t:
            self.caps.release()
        self._capon = 0 if cplan is None else 1
        if self._bg_vis_none is None:
            self._bg_vis_none = self._make_bg_vis(self._cap_none)
        if cplan is None:
            self._bg_vis = self._bg_vis_none
        else:
            if self._bg_vis_cap is None or self._cap_col_v is not self.caps.v["col"] or self._bg_vis_size != (w, h, samples):
                self._cap_col_v = self.caps.v["col"]
                self._bg_vis_cap = self._make_bg_vis(self._cap_col_v)
                self._bg_vis_size = (w, h, samples)
            self._bg_vis = self._bg_vis_cap
        sg = self._global_uniforms(V, campos, lights, s, (w, h), camera, clip)
        table, entries, bits = (self._build_table(draws, s, fs) if have else
                                (np.zeros((1, DRAW_FLOATS), np.float32), [], self.prim_bits_max))
        self.last_table, self.last_draws, self.last_prim_bits = table, entries, bits
        # translucent and x-rayed parts (after the table, so the opaque draws take their look records first, as before)
        oit_draws = self._oit_frame(oit_idx, s, fs, ghost, alpha) if (have and len(oit_idx)) else None
        if oit_draws is None:
            self.oit.last_draws = 0
        if have:
            self._ensure_table(len(table), len(self._look_bytes))
        if have and self._looks_written < len(self._look_bytes):
            blob = np.frombuffer(b"".join(self._look_bytes[self._looks_written:]), dtype=np.uint8)
            self.queue.write_buffer(self._tab, self._tab_off["looks"] * 4 + self._looks_written * SHADE_SIZE, blob)
            self._looks_written = len(self._look_bytes)

        f = np.zeros(60, dtype=np.float32)
        u = f.view(np.uint32)
        vp_wgpu = GL_TO_WGPU_Z @ VP
        f[:16].reshape(4, 4)[:] = vp_wgpu.T
        f[16:32].reshape(4, 4)[:] = V.T
        f[32:44] = clip_planes.reshape(-1)
        u[44:47] = clip_on
        u[47] = int(fs.clip_mode)
        f[48:52] = (w, h, ow, oh)
        f[52:56] = (halves[0], halves[1], near, far)
        u[56:60] = (bits, samples, len(entries), 1 if camera.ortho else 0)
        self._upload_uniforms(f, sg, (w, h, ow, oh))
        if have and self._draws_on_gpu is not table:  # the same table object as last frame is already in the buffer
            self.queue.write_buffer(self._tab, self._tab_off["draws"] * 4, np.ascontiguousarray(table))
            self._draws_on_gpu = table

        enc = self.device.create_command_encoder()
        ab = self.moonshot.ab_open(enc, False)              # the path arbiter times this frame (moonshot.take_frame)
        qs = self._qs
        post = self.post
        T, V_ = self.t, self.v
        # ---- 0. backdrop (GL: drawn into the MSAA colour buffer after its clear)
        bg_bottom, bg_top, spot, spot_strength, packed_bg = self._backdrop(s)
        backdrop_key = (T["bg"], packed_bg)
        # Only this pass writes the owned background texture. Camera / scene changes merely sample it, so retain
        # its exact pixels until the target or packed shader inputs change. Commit the key only after submission.
        if self._backdrop_cache != backdrop_key:
            post.pending_ts = self._ts(qs, 12, 13)
            post.run_backdrop(T["bg"], bg_bottom, bg_top, encoder=enc, spot=spot, spot_strength=spot_strength)
        elif qs:
            enc.begin_compute_pass(timestamp_writes=self._ts(qs, 12, 13)).end()
        # ---- 1. visibility pass
        classify = any_clip and self.classify_cut
        fd = self._frame_draws(entries)
        self.drawn_tris = drawn_tris = fd.drawn_tris if fd is not None else sum(e[4] for e in entries) // 3   # also read by the status-bar readout
        if self.culler is not None and self.gov is not None and self.cull_mode == "auto":
            for tag, kept, pulled in self.culler.stats_poll():       # counters of earlier culled frames, never waited for
                self.gov.observe(tag, kept, pulled)
        real = self._want_cull(drawn_tris, bool(entries), bool(any_clip))
        self.culled_frame = use_cull = self._use_cull(drawn_tris, bool(entries), real)
        self.cull_accept_all = bool(use_cull and self._cmp and not real)
        if self.culler is not None:
            self.culler.stats_wanted = bool(real and self.gov is not None and self.cull_mode == "auto" and self.gov.want_counters())
        # Plain visibility and geometry depend only on the model's pages, draw rows, frame bytes and
        # geometry pipeline. Their attachments are renderer-owned. OIT only reads their depth. Cuts
        # overwrite them, and cluster history and live animation must still advance on every frame.
        # SSAO, bounce from the last opaque frame, shading, OIT and composition always run as usual.
        run_ao = bool(s.ao and (entries or oit_draws is not None or cplan is not None))
        fuse_depth = run_ao and cplan is None
        plain = fd is not None and not (use_cull or any_clip or self._anim_key is not None)
        previous, self._plain_frame = self._plain_frame, None
        frame_key = (self._frame_bytes, self._frame_feat, fuse_depth)
        reuse_geom = plain and previous is not None and previous[0] is fd and previous[1] == frame_key
        # Leave one replay to prime a long command list for the next camera move.
        reuse_vis = reuse_geom and previous[2]
        if use_cull:
            # cluster culling: the culler records both visibility passes itself (compute runs between them). Parts it cannot
            # bound come back as `unculled` and are drawn here with the plain pipeline, ids stay (slot << bits) | primitive.
            if qs:
                enc.begin_compute_pass(timestamp_writes=self._ts(qs, 0, 1)).end()      # slots 0, 1 are replaced by the culler's
            fp, pis = self._frame_parts(entries)

            def draw_plain(rp_, positions, entries=entries, pis=pis, fd=fd):
                which = np.asarray(positions).tobytes()
                if fd is not None and fd.plain[0] == which:        # the same parts of the same table as last frame
                    some = fd.plain[1]
                else:
                    want = {pis[i] for i in positions}
                    some = [e for e in entries if e[1] in want]
                    if fd is not None:
                        fd.plain = (which, some)
                if classify and some:
                    # Only the unculled subset needs a CPU classification. The culler classifies the rest.
                    cls = self._cut_classes(some, clip_planes, clip_on, fs.clip_mode, V, Pm, h, bool(camera.ortho))
                    return self._draw_plain_visibility(rp_, some, samples, any_clip, cls)
                self._draw_plain_visibility(rp_, some, samples, any_clip)

            self.culler.encode(enc, V, Pm, (w, h), V_["vis_id"], V_["vis_depth"], samples, fp,
                               clip=ClipState(planes=clip_planes, on=clip_on, mode=int(fs.clip_mode)), ortho=bool(camera.ortho),
                               draw_unculled=draw_plain, out_size=(ow, oh), bits=bits, accept_all=self.cull_accept_all,
                               parts_key=fd)
        elif reuse_vis:
            if qs:
                enc.begin_compute_pass(timestamp_writes=self._ts(qs, 0, 1)).end()
        else:
            rp = enc.begin_render_pass(
                color_attachments=[{"view": V_["vis_id"], "load_op": "clear", "store_op": "store", "clear_value": (0, 0, 0, 0)}],
                depth_stencil_attachment={"view": V_["vis_depth"], "depth_load_op": "clear", "depth_store_op": "store",
                                          "depth_clear_value": 1.0},
                **({"timestamp_writes": self._ts(qs, 0, 1)} if qs else {}))
            if entries:
                if classify:
                    cls = self._cut_classes(entries, clip_planes, clip_on, fs.clip_mode, V, Pm, h, bool(camera.ortho))
                    self._draw_plain_visibility(rp, entries, samples, any_clip, cls)
                else:
                    self._draw_plain_visibility(rp, entries, samples, any_clip)
            rp.end()
        # No opaque surfaces: clear the resolved attachments and copy the backdrop directly.
        # A translucent-only frame still needs the cleared visibility depth for OIT.
        groups = self._groups if entries or cplan is not None else []
        # ---- 2. geometry resolve (GL's pre-pass: ids, normals, depth), one pass per group of pages
        # nd.w is written as a fourth target (no post_pack pass) when the SSAO runs and nothing edits nd afterwards (cut faces do)
        if reuse_geom and qs:
            enc.begin_compute_pass(timestamp_writes=self._ts(qs, 2, 3)).end()
        for gi, grp in enumerate(() if reuse_geom else groups or [None]):
            op = "clear" if gi == 0 else "load"
            tw = {}
            if qs and gi == 0:
                tw.update({"query_set": qs, "beginning_of_pass_write_index": 2})
            if qs and gi == max(len(groups), 1) - 1:
                tw.update({"query_set": qs, "end_of_pass_write_index": 3})
            rp = enc.begin_render_pass(
                color_attachments=[{"view": V_[n], "load_op": op, "store_op": "store", "clear_value": (0, 0, 0, 0)}
                                   for n in ("tri", "id", "nd") + (("ssao_depth",) if fuse_depth else ())],
                depth_stencil_attachment={"view": V_["res_order"], "depth_load_op": op, "depth_store_op": "store",
                                          "depth_clear_value": 1.0}, **({"timestamp_writes": tw} if tw else {}))
            if grp is not None:
                p0, n, bg = grp
                rp.set_pipeline(self._geom_pipe(samples, n, p0, fuse_depth))
                rp.set_bind_group(0, self._bg0_res)
                rp.set_bind_group(1, self._shade_bind_group())
                rp.set_bind_group(2, self._bg_vis)
                rp.set_bind_group(3, bg)
                rp.draw(3)
            rp.end()
        # ---- 2a. cut faces (GL's CAPMIX_PRE_FS): gather the innermost cut face per pixel, lay it into id / nd
        if cplan is not None:
            self.caps.encode_gather(enc, cplan, (qs, 14, 15) if qs else None)
            self.caps.encode_lay_in(enc, T["id"], T["nd"])
        # ---- 2b. translucent and x-rayed parts: weighted blended OIT into the visibility pass's depth (GL pass 5);
        # encoded after the shaded resolve (below), which still needs the visibility depth without the cut faces
        # ---- 3. SSAO (reads the previous frame's resolved colour, `opaque`) and the two blur passes
        if run_ao:
            radius = s.ao_radius or self._auto_ao_radius()
            post.pending_ts = self._ts(qs, 4, None)
            post.run_ssao(T["nd"], T["opaque"], T["ao"], tan=(halves[0], halves[1]), ortho=1 if camera.ortho else 0,
                          radius=float(radius), power=float(1.6 * s.ao_strength), large=float(s.ao_large),
                          large_mix=float(s.ao_large_mix), gi_on=1.0 if s.bounce > 0 else 0.0, samples=16, encoder=enc,
                          depth=T["ssao_depth"], depth_ready=fuse_depth)
            post.run_blur(T["ao"], T["nd"], T["ao_tmp"], (1.0 / w, 0.0), encoder=enc)
            post.pending_ts = self._ts(qs, None, 5)
            post.run_blur(T["ao_tmp"], T["nd"], T["ao"], (0.0, 1.0 / h), encoder=enc)
        elif qs:
            enc.begin_compute_pass(timestamp_writes=self._ts(qs, 4, 5)).end()
        # ---- 3b. shade the cut faces (after the AO, which they read)
        if cplan is not None:
            self._shade_bind_group()
            cg = self.caps.shade_bind_group(self._sg, self._items_v, self.v["ao"], self._spec_v, self._white_view,
                                            self._s_ao, self.post.s_env, self._s_tex)
            self.caps.encode_colour(enc, cg)
        # ---- 4. shaded resolve into `opaque`
        if groups:
            slots = fd.tex_slots if fd is not None else sorted({0, *(int(table[e[0], 38].view(np.uint32)) for e in entries)})
            plan = [(p0, n, bg, sl) for (p0, n, bg) in groups for sl in slots]
            for gi, (p0, n, bg, sl) in enumerate(plan):
                tw = {}
                sx = None
                if self.split.enabled(samples, n):          # the extra triangles of edge pixels in a compute pass first
                    # A single pass owns every sample, including background. Other passes need
                    # the general split's cap, page and texture filtering and additive blend.
                    self.split.single = (self.split.available and fd is not None and len(plan) == 1
                                         and coverage_eligible(samples, p0, n, len(self.geom.pages), slots,
                                                               any_clip or cplan is not None, (w, h)))
                    sx = self.split.prepare(enc, samples, n, p0, self._frame_feat, self._shade_bind_group(sl, 1 if gi == 0 else 0),
                                            bg, (w, h), (qs, 6) if qs and gi == 0 else None)
                if qs and gi == 0 and sx is None:
                    tw.update({"query_set": qs, "beginning_of_pass_write_index": 6})
                if qs and gi == len(plan) - 1:
                    tw.update({"query_set": qs, "end_of_pass_write_index": 7})
                rp = enc.begin_render_pass(
                    color_attachments=[{"view": V_["opaque"], "load_op": "clear" if gi == 0 else "load", "store_op": "store",
                                        "clear_value": (0, 0, 0, 0)}], **({"timestamp_writes": tw} if tw else {}))
                rp.set_pipeline(self._shade_pipe(samples, n, p0, self._frame_feat) if sx is None else sx[0])
                rp.set_bind_group(0, self._bg0_res)
                rp.set_bind_group(1, self._shade_bind_group(sl, 1 if gi == 0 else 0))
                rp.set_bind_group(2, self._bg_vis if sx is None else sx[1])
                rp.set_bind_group(3, bg)
                rp.draw(3)
                rp.end()
        else:
            enc.copy_texture_to_texture({"texture": T["bg"], "mip_level": 0, "origin": (0, 0, 0)},
                                        {"texture": T["opaque"], "mip_level": 0, "origin": (0, 0, 0)}, (w, h, 1))
            if qs:
                enc.begin_compute_pass(timestamp_writes=self._ts(qs, 6, 7)).end()
        # ---- 4b. cut faces into the visibility depth (GL: depth_ms after CAPMIX_FS), then the translucent pass tests against it
        if cplan is not None:
            self.caps.encode_depth(enc, V_["vis_depth"], samples, gl_order=True)
        if oit_draws is not None:
            self._shade_bind_group()
            self.oit.encode_parts(enc, **oit_draws, looks=self._look_bytes, glob=sg, glob_runs=self._sg_runs,
                                  texture=self._texture_view, size=(w, h), samples=samples, depth_view=V_["vis_depth"],
                                  targets=self.oit_t, items=self._items_v, spec=self._spec_v, vp_wgpu=vp_wgpu,
                                  anim_tab=self.anim_section(), timestamps=(qs, 16, 17) if qs else None)
        # ---- 5. composite (no translucent items yet: accum / weight stay zero)
        hov = fs.hovered + 1 if fs.hovered >= 0 else s.hovered
        post.pending_ts = self._ts(qs, 8, 9)
        post.run_composite(T["opaque"], self.oit_t["accum"] if oit_draws is not None else T["accum"],
                           self.oit_t["weight"] if oit_draws is not None else T["weight"], T["id"], T["comp"], oit_on=oit_draws is not None,
                           has_sel=bool(fs.selected or s.selected),
                           hover=float(hov if s.hover_outline_on and hov - 1 not in fs.selected else 0),
                           outline=s.outline, hover_outline=s.hover_outline, exposure=float(s.exposure),
                           tonemap=bool(s.tonemap), encoder=enc)
        # ---- 6. into the target: flip to top-first, scale when the window is not the render size
        fin = self._final_bg                # (target, composite view, target view, bind group): made once per target and size
        if fin is None or fin[1] is not V_["comp"]:
            fin = self._final_bg = (target, V_["comp"], target.create_view(), self.device.create_bind_group(
                layout=self.bgl_final, entries=[
                    {"binding": 0, "resource": {"buffer": self._final_ub, "offset": 0, "size": 16}},
                    {"binding": 1, "resource": V_["comp"]}, {"binding": 2, "resource": self._s_final}]))
        elif fin[0] is not target:          # the output attachment isn't a resource of the bind group
            fin = self._final_bg = (target, fin[1], target.create_view(), fin[3])
        bgf = fin[3]
        rp = enc.begin_render_pass(
            color_attachments=[{"view": fin[2], "load_op": "clear", "store_op": "store",
                                "clear_value": (0, 0, 0, 1)}], **({"timestamp_writes": self._ts(qs, 10, 11)} if qs else {}))
        rp.set_pipeline(self._final_pipe())
        rp.set_bind_group(0, bgf)
        rp.draw(3)
        rp.end()
        if qs:
            if cplan is None:                                  # slots 14, 15 (the cap gather) must be written before they are resolved
                enc.begin_compute_pass(timestamp_writes=self._ts(qs, 14, 15)).end()
            if oit_draws is None:                              # and 16, 17 (the translucent pass)
                enc.begin_compute_pass(timestamp_writes=self._ts(qs, 16, 17)).end()
            enc.resolve_query_set(qs, 0, 18, self._qbuf, 0)
        self.moonshot.ab_close(enc, ab)
        self.queue.submit([enc.finish()])
        if plain:
            self._plain_frame = (fd, frame_key, self._vis_bundle is None or reuse_geom)
        self._backdrop_cache = backdrop_key
        if use_cull and self.culler.stats_wanted:
            self.culler.stats_arm(self.gov.tag)
        if qs:
            ts = np.frombuffer(bytes(self.queue.read_buffer(self._qbuf, 0, 18 * 8)), dtype=np.uint64).astype(np.float64)
            kk = self.ts_period_ns * 1e-6
            d = lambda a, b: (ts[b] - ts[a]) * kk
            cull_t = self.culler.read_timings(self.ts_period_ns) if use_cull else None
            self.timings = {"backdrop_ms": d(12, 13), "vis_ms": cull_t["total_ms"] if use_cull else d(0, 1), "geom_ms": d(2, 3), "ssao_ms": d(4, 5) if run_ao else 0.0,
                            "shade_ms": d(6, 7) if groups else 0.0, "composite_ms": d(8, 9), "final_ms": d(10, 11),
                            "caps_ms": d(14, 15) if cplan is not None else 0.0,
                            "oit_ms": d(16, 17) if oit_draws is not None else 0.0}
            self.timings["cull"] = cull_t                     # per stage ms of the culler (None: not culled)
            self.timings["resolve_ms"] = self.timings["geom_ms"] + self.timings["shade_ms"]
            self.timings["total_ms"] = sum(v for kx, v in self.timings.items() if kx.endswith("_ms") and kx != "resolve_ms")
        # FrameState is caller-owned. A later edit must not change the pipeline used to re-pick
        # the submitted image against the original frame uniform.
        self._pick_clipped = any_clip
        self.frame_ok = True

    # ------------------------------------------------------------------ readbacks (GL semantics)
    def _unproject(self, gx, gy, d):
        """World point at GL pixel (gx, gy) (y up) whose linear view depth is d."""
        V, Pm, aspect, ortho, halves, (w, h) = self.last_camera
        cache = self._readback_frame()
        if "inverse" not in cache:
            cache["inverse"] = np.linalg.inv(V)
        ndc = np.array([gx / w * 2 - 1, gy / h * 2 - 1])
        if ortho:
            pv = np.array([ndc[0] * halves[0], ndc[1] * halves[1], -d, 1.0])
        else:
            pv = np.array([ndc[0] * halves[0] * d, ndc[1] * halves[1] * d, -d, 1.0])
        return (cache["inverse"] @ pv)[:3]

    def _readback_frame(self):
        # render() clears _ids_cache *before* every frame, even at the same size, camera and draw list.
        # Only detached CPU data belongs here. Reusable GPU scratch in _gather never implies a cache hit.
        ms = getattr(self, "moonshot", None)
        if ms is not None and ms.need_readback:
            ms.ensure_readback()
        if self._ids_cache is None:
            self._ids_cache = {}
        return self._ids_cache

    def _readback_buffer(self, size):
        """One synchronous staging buffer per renderer. Don't retain a large screenshot's allocation."""
        size = int(size)
        buf = self._gather.get("stage")
        if buf is not None and buf.size >= size:
            return buf
        keep = size <= (8 << 20)
        capacity = max(32768, 1 << (size - 1).bit_length()) if keep else size
        new = self.device.create_buffer(size=capacity, usage=BU.COPY_DST | BU.MAP_READ, label="readback")
        if keep:
            self._gather["stage"] = new
            if buf is not None:
                buf.destroy()
        return new

    def _readback(self, enc, buf, size, unpack):
        """Submit the copy with its producer and unpack while mapped. No mapped view may escape unpack()."""
        try:
            self.queue.submit([enc.finish()])
            # The pinned wgpu-native backend's own queue.read_buffer uses READ_NOSYNC after an explicit
            # submit. It omits a second, empty submit. map_sync still waits for *this* buffer's GPU copy.
            mode = wgpu.MapMode.READ
            if getattr(wgpu, "__version__", None) == "0.32.0" and type(buf).__module__ == "wgpu.backends.wgpu_native._api":
                mode = "READ_NOSYNC"
            buf.map_sync(mode, 0, size)
            try:
                return unpack(buf.read_mapped(0, size, copy=False))
            finally:
                buf.unmap()
        except Exception:
            # A failed map can leave a buffer pending. Never submit another copy into that buffer.
            if self._gather.get("stage") is buf:
                del self._gather["stage"]
            raise
        finally:
            if self._gather.get("stage") is not buf:
                buf.destroy()

    def _gather_buffers(self, n, n_pts):
        g = self._gather
        d = self.device
        if "params" not in g:
            g["params"] = d.create_buffer(size=32, usage=BU.UNIFORM | BU.COPY_DST, label="gather_params")
        # The grid shader needs a valid binding but reads no point list, even for hundreds of thousands of cells.
        for k, count, stride, usage in (("pts", max(1, n_pts), 8, BU.COPY_DST), ("out", n, 16, BU.COPY_SRC)):
            if k not in g or g[k].size < count * stride:
                cap = max(64, 1 << (count - 1).bit_length())
                new = d.create_buffer(size=cap * stride, usage=BU.STORAGE | usage, label="gather_" + k)
                g.pop("bg", None)
                if k in g:
                    g[k].destroy()
                g[k] = new
        if "bg" not in g:
            g["bg"] = d.create_bind_group(layout=self.bgl_gather, entries=[
                {"binding": 60, "resource": {"buffer": g["params"], "offset": 0, "size": 32}},
                {"binding": 61, "resource": {"buffer": g["pts"], "offset": 0, "size": g["pts"].size}},
                {"binding": 62, "resource": {"buffer": g["out"], "offset": 0, "size": g["out"].size}}])
        return g

    def _gather_run(self, entry, n_out, params, pts=None):
        ms = getattr(self, "moonshot", None)
        if ms is not None and ms.need_readback:
            ms.ensure_readback()
        g = self._gather_buffers(max(n_out, 1), 0 if pts is None else len(pts))
        self.queue.write_buffer(g["params"], 0, np.array(params, dtype=np.uint32))
        if pts is not None and len(pts):
            self.queue.write_buffer(g["pts"], 0, np.ascontiguousarray(pts, dtype=np.int32))
        enc = self.device.create_command_encoder()
        cp = enc.begin_compute_pass()
        cp.set_pipeline(self._gather_pipe(entry))
        cp.set_bind_group(0, self._bg0_cmp)
        cp.set_bind_group(1, self.bg_empty)
        cp.set_bind_group(2, self._bg_res)
        cp.set_bind_group(3, g["bg"])
        return enc, cp, g

    def _gather_finish(self, enc, cp, g, n_out, unpack):
        cp.end()
        size = n_out * 16
        buf = self._readback_buffer(size)
        enc.copy_buffer_to_buffer(g["out"], 0, buf, 0, size)
        return self._readback(enc, buf, size, unpack)

    def _points(self, pts):
        """(n, 4) float32 rows (item + 1, flags, depth, triangle id bits) at pixels (x, y from the top-left)."""
        pts = np.asarray(pts, dtype=np.int32).reshape(-1, 2)
        n = len(pts)
        if not n:
            return np.empty((0, 4), dtype=np.float32)
        w, h = self.size
        enc, cp, g = self._gather_run("cs_points", n, [w, h, 0, 0, 0, n, 0, 0], pts)
        cp.dispatch_workgroups((n + 63) // 64)
        return self._gather_finish(enc, cp, g, n, lambda data: np.frombuffer(data, np.float32).reshape(n, 4).copy())

    def _pick_pixel(self, x, gy):
        """Exact resolved values, in GL row order. Adjacent pointer events can use the same small read."""
        frame = self._readback_frame()
        tile = frame.get("tile")
        if tile is None or not (tile[0] <= x < tile[0] + 32 and tile[1] <= gy < tile[1] + 32):
            w, h = self.size
            x0, y0 = max(0, min(x - 16, w - 32)), max(0, min(gy - 16, h - 32))
            extent = (min(w, 32), min(h, 32), 1)
            # 32 texels fit exactly into 256 (id) and 512 (normal/depth) byte rows. The last row
            # of a narrow target may have padding. Only in-bounds coordinates ever index the tile.
            rows = extent[1]
            size = 768 * rows
            buf = self._readback_buffer(size)
            enc = self.device.create_command_encoder()
            for key, offset, bpr in (("id", 0, 256), ("nd", 256 * rows, 512)):
                enc.copy_texture_to_buffer({"texture": self.t[key], "origin": (x0, y0, 0)},
                                           {"buffer": buf, "offset": offset, "bytes_per_row": bpr}, extent)
            data = self._readback(enc, buf, size, bytes)
            ids = np.frombuffer(data, np.float32, count=64 * rows).reshape(rows, 32, 2)
            depth = np.frombuffer(data, np.float32, offset=256 * rows).reshape(rows, 32, 4)[..., 3]
            frame["tile"] = tile = (x0, y0, ids, depth)
        x0, y0, ids, depth = tile
        return ids[gy - y0, x - x0], float(depth[gy - y0, x - x0])

    def pick(self, x, y):
        """(item index or -1, world point or None, on a cut face) under render pixel (x, y from the top-left)."""
        if self.last_camera is None or not self.t or not self.frame_ok:
            return -1, None, False
        V, Pm, aspect, ortho, halves, (w, h) = self.last_camera
        if not (0 <= x < w and 0 <= y < h):
            return -1, None, False
        gy = h - 1 - int(y)
        r, d = self._pick_pixel(int(x), gy)
        if not math.isfinite(d) or d <= 0.0:
            return self._pick_centre(int(x), int(y))
        return int(round(float(r[0]))) - 1, self._unproject(x + 0.5, gy + 0.5, d), (int(round(float(r[1]))) & 2) != 0

    def _draw_pick_slots(self, rp):
        """The exact unculled 1x draw. Keep its commands with their draw list, separate from the MSAA bundle."""
        pipe = self._vis_pipe(1, getattr(self, "_pick_clipped", False))
        draws = self._frame_draws(self.last_draws)
        if draws is None or not self.render_bundles or len(self.last_draws) < 16:
            rp.set_pipeline(pipe)
            rp.set_bind_group(0, self._bg0_vis)
            self._draw_slots(rp, self.last_draws)
            return
        # FrameDraws is replaced when the entries change and dropped on model release. A resized
        # table can still change its bindings. The live camera, table and animation uploads are read on replay.
        key = (self.last_draws, pipe, self._bg0_vis, self.geom, self._vis_page_bg)
        kept = getattr(draws, "_pick_bundle", None)
        if kept is None or not all(a is b for a, b in zip(kept[0], key)):
            be = self.device.create_render_bundle_encoder(color_formats=[self.id_format],
                                                         depth_stencil_format="depth32float", sample_count=1,
                                                         label="pick centre")
            be.set_pipeline(pipe)
            be.set_bind_group(0, self._bg0_vis)
            self._draw_slots(be, self.last_draws)
            draws._pick_bundle = kept = (key, be.finish(label="pick centre"))
        rp.execute_bundles([kept[1]])

    def _pick_centre(self, x, y):
        """GL's pre-pass is ONE sample at the pixel centre, so a feature thinner than the MSAA samples can still be hit
        there. Called only when the resolved buffers hold the background at (x, y): the visibility pass is drawn again
        single-sampled with a 1x1 target and the viewport translated to the pixel. Returns (item or -1, world point or None, False)."""
        ms = getattr(self, "moonshot", None)
        if not self.last_draws or self.id_format != "r32uint" or (ms is not None and ms.last_active):
            # A moonshot frame has no classic draw list; its readback already samples the one-sample visibility buffer.
            return -1, None, False
        w, h = self.size
        gy = h - 1 - y
        frame = self._readback_frame()
        centre = frame.get("centre")
        if centre is None or centre[:2] != (x, y):
            vid, z = self._read_pick_centre(x, gy)
            frame["centre"] = (x, y, vid, z)
        else:
            vid, z = centre[2:]
        slot = vid >> self.last_prim_bits
        if slot == 0 or slot >= len(self.last_table):
            return -1, None, False
        item = int(self.last_table.view(np.uint32)[slot, 33])
        ndc = np.array([(x + 0.5) / w * 2 - 1, (gy + 0.5) / h * 2 - 1, z, 1.0])
        q = np.linalg.inv(GL_TO_WGPU_Z @ self.last_vp) @ ndc
        return item, (q[:3] / q[3]), False

    def _read_pick_centre(self, x, gy):
        w, h = self.size
        pt = getattr(self, "_pick_t", None)
        if pt is None:
            RA = TU.RENDER_ATTACHMENT
            pt = {"id": self.device.create_texture(size=(1, 1, 1), format=self.id_format, usage=RA | TU.COPY_SRC,
                                                   label="pick_id"),
                  "depth": self.device.create_texture(size=(1, 1, 1), format="depth32float", usage=RA | TU.COPY_SRC,
                                                      label="pick_depth")}
            pt["id_view"] = pt["id"].create_view()
            pt["depth_view"] = pt["depth"].create_view()
            self._pick_t = pt
        enc = self.device.create_command_encoder()
        rp = enc.begin_render_pass(
            color_attachments=[{"view": pt["id_view"], "load_op": "clear", "store_op": "store",
                                "clear_value": (0, 0, 0, 0)}],
            depth_stencil_attachment={"view": pt["depth_view"], "depth_load_op": "clear",
                                      "depth_store_op": "store", "depth_clear_value": 1.0})
        rp.set_viewport(-x, -gy, w, h, 0.0, 1.0)      # the full-size picture translated so pixel (x, gy) is the 1x1 target
        self._draw_pick_slots(rp)
        rp.end()
        buf = self._readback_buffer(512)
        for key, offset in (("id", 0), ("depth", 256)):
            enc.copy_texture_to_buffer({"texture": pt[key]},
                                       {"buffer": buf, "offset": offset, "bytes_per_row": 256}, (1, 1, 1))
        return self._readback(enc, buf, 512, lambda data: (
            int(np.frombuffer(data, np.uint32, count=1)[0]), float(np.frombuffer(data, np.float32, count=1, offset=256)[0])))

    def read_label_samples(self, step):
        """(ids, flags, depth, centre ids) on a grid of cells `step` pixels wide, top row first, or None."""
        if not self.frame_ok or not self.t:
            return None
        w, h = self.size
        step = int(step)
        gw, gh = -(-w // step), -(-h // step)
        enc, cp, g = self._gather_run("cs_labels", gw * gh, [w, h, gw, gh, step, 0, 0, 0])
        cp.dispatch_workgroups((gw + 7) // 8, (gh + 7) // 8)

        def unpack(data):
            v = np.frombuffer(data, np.float32).reshape(gh, gw, 4)
            return (self._int_plane(v[..., 0], True), self._int_plane(v[..., 1]), v[..., 2].copy(),
                    self._int_plane(v[..., 3], True))

        return self._gather_finish(enc, cp, g, gw * gh, unpack)

    @staticmethod
    def _int_plane(values, item=False):
        # Same round-to-nearest as rint(...).astype(int32), directly into the caller's contiguous array.
        plane = np.empty(values.shape, dtype=np.int32)
        np.rint(values, out=plane, casting="unsafe")
        if item:
            plane -= 1
        return plane

    def _read_texture(self, tex, bytes_per_px, dtype, comps, *, unpack=None, size=None, top_first=False):
        ms = getattr(self, "moonshot", None)
        if ms is not None and ms.need_readback and any(tex is self.t.get(k) for k in ("tri", "id", "nd")):
            ms.ensure_readback()
        w, h = self.size if size is None else size
        bpr = _align(w * bytes_per_px)
        buf = self._readback_buffer(bpr * h)
        enc = self.device.create_command_encoder()
        enc.copy_texture_to_buffer({"texture": tex, "mip_level": 0, "origin": (0, 0, 0)},
                                   {"buffer": buf, "offset": 0, "bytes_per_row": bpr, "rows_per_image": h}, (w, h, 1))

        def rows(data):
            # The final target is already top-first. The intermediate textures use GL row order.
            # Decode only the requested channels and skip padding, directly from the mapped rows.
            a = np.ndarray((h, w, comps), dtype, buffer=data, strides=(bpr, bytes_per_px, np.dtype(dtype).itemsize))
            if not top_first:
                a = a[::-1]
            return a.copy() if unpack is None else unpack(a)

        return self._readback(enc, buf, bpr * h, rows)

    def read_ids(self):
        """(h, w) item index (-1 background) and (h, w) flags of the last frame, top row first."""
        if not self.frame_ok or not self.t:
            return None, None
        frame = self._readback_frame()
        if "ids" not in frame:
            frame["ids"] = self._read_texture(self.t["id"], 8, np.float32, 2, unpack=lambda a: (
                self._int_plane(a[..., 0], True), self._int_plane(a[..., 1])))
        return frame["ids"]

    def read_depth(self):
        """(h, w) linear view depth of the last frame (0 background), top row first."""
        if not self.frame_ok or not self.t:
            return None
        return self._read_texture(self.t["nd"], 16, np.float32, 4, unpack=lambda a: a[..., 3].copy())

    def read_normals(self):
        """(h, w, 3) view-space unit normals of the last frame (0 background), top row first."""
        if not self.frame_ok or not self.t:
            return None
        return self._read_texture(self.t["nd"], 16, np.float32, 4, unpack=lambda a: a[..., :3].copy())

    def read_triangles(self):
        """(h, w) uint32 packed triangle id ((slot << prim_bits) | primitive), 0 background (extra, for checks). The resolve has
        decoded culled ids already, so this is the plain id either way; for cluster-ordered geometry its primitive is the STORED
        triangle number: use triangle_info / read_model_triangles for the model's own triangle numbers."""
        if not self.frame_ok or not self.t:
            return None
        return self._read_texture(self.t["tri"], 4, np.uint32, 1, unpack=lambda a: a[..., 0].copy())

    def triangle_info(self, ids):
        """(part index, LOD level, ORIGINAL triangle) int64 arrays of packed triangle ids of the last frame (-1 where the id is
        the background or outside the table). The original triangle is the index in model.indices[part.first:...] (level 0) or
        model.lod[part.id].indices[level - 1] counted in triangles. Plain ids ((slot << bits) | primitive) of cluster-ordered
        parts go through geom.order (stored -> original); ids with bit 31 set are raw culled ids (culler.decode_ids). After a moonshot
        frame the ids are its own (MoonshotEngine.triangle_info): the level is the cluster-DAG level, the triangle -1 above level 0."""
        ms = getattr(self, "moonshot", None)
        if ms is not None and ms.last_active:
            return ms.triangle_info(ids)
        ids = np.asarray(ids, dtype=np.uint32)
        part = np.full(ids.shape, -1, dtype=np.int64)
        level = np.full(ids.shape, -1, dtype=np.int64)
        tri = np.full(ids.shape, -1, dtype=np.int64)
        if self.last_table is None or self.geom is None or not self.frame_ok:
            return part, level, tri
        culled = (ids & np.uint32(0x80000000)) != 0
        if culled.any() and self.culler is not None:
            _c, cp, ct, rr = self.culler.decode_ids(ids)
            cd = self.culler.cd
            part[culled], tri[culled] = cp[culled], ct[culled]
            level[culled] = [int(np.nonzero(cd.level_range[p] == r)[0][0]) if r >= 0 else -1 for p, r in zip(cp[culled], rr[culled])]
        slot = ids >> np.uint32(self.last_prim_bits)
        ok = ~culled & (slot > 0) & (slot < len(self.last_table))
        if ok.any():
            tu = self.last_table.view(np.uint32)
            # Read just three columns per pixel. PartStatics.first already contains the level-zero
            # fallback for short LOD lists. Split slots start partway through that same index range.
            rows = slot[ok]
            pi, k = tu[rows, 32], tu[rows, 35]
            first = self._ps.first[pi, np.where(k < self._ps.levels, k, 0)]
            stored = (tu[rows, 28] - first) // 3 + (ids[ok] & np.uint32((1 << self.last_prim_bits) - 1))
            part[ok], level[ok] = pi, k
            tri[ok] = self.geom.order.original(pi, k, stored) if self.geom.order is not None else stored
        return part, level, tri

    def read_model_triangles(self):
        """((h, w) part index, (h, w) original triangle number) of the last frame, -1 on the background; top row first."""
        t = self.read_triangles()
        if t is None:
            return None, None
        part, _level, tri = self.triangle_info(t)
        return part, tri

    def triangles_at(self, points):
        """[(part index, original triangle) or None, ...] at render pixels [(x, y from the top-left), ...] of the last frame."""
        if not self.frame_ok or not self.t:
            return [None] * len(points)
        w, h = self.size
        ok = [i for i, (x, y) in enumerate(points) if 0 <= x < w and 0 <= y < h]
        out = [None] * len(points)
        if ok:
            r = self._points([(int(points[i][0]), int(points[i][1])) for i in ok])
            part, _level, tri = self.triangle_info(r.view(np.uint32)[:, 3])
            for j, i in enumerate(ok):
                if part[j] >= 0:
                    out[i] = (int(part[j]), int(tri[j]))
        return out

    def ids_at(self, points):
        """Item index at render pixels [(x, y from the top-left), ...] of the last frame (-1: background / outside)."""
        if not self.frame_ok or not self.t:
            return [-1] * len(points)
        w, h = self.size
        out = [-1] * len(points)
        frame = self._readback_frame()
        cached = frame.get("ids")
        if cached is not None:
            for i, (x, y) in enumerate(points):
                if 0 <= x < w and 0 <= y < h:
                    out[i] = int(cached[0][int(y), int(x)])
            return out
        if len(points) == 1:
            x, y = points[0]
            if 0 <= x < w and 0 <= y < h:
                # As in cs_points, sample the resolved ID only. The centre fallback belongs to pick().
                pair, _ = self._pick_pixel(int(x), h - 1 - int(y))
                out[0] = int(round(float(pair[0]))) - 1
            return out
        tile = frame.get("tile")
        ok = []
        for i, (x, y) in enumerate(points):
            if 0 <= x < w and 0 <= y < h:
                if tile is not None:
                    dx, dy = int(x) - tile[0], h - 1 - int(y) - tile[1]
                    if 0 <= dx < 32 and 0 <= dy < 32:
                        out[i] = int(round(float(tile[2][dy, dx, 0]))) - 1
                        continue
                ok.append(i)
        if ok:
            r = self._points([(int(points[i][0]), int(points[i][1])) for i in ok])
            for i, row in zip(ok, r):
                out[i] = int(round(float(row[0]))) - 1
        return out

    def world_from_pixel(self, x, y, d):
        """World point at render pixel (x, y from the top-left) and linear depth d of the last frame."""
        if self.last_camera is None or not self.frame_ok:
            return None
        h = self.last_camera[5][1]
        return self._unproject(x + 0.5, h - 1 - y + 0.5, d)

    def read_final(self, target, size):
        """(h, w, 3) uint8 copy of a rendered rgba8unorm target, top row first."""
        return self._read_texture(target, 4, np.uint8, 4, size=size, top_first=True, unpack=lambda a: a[..., :3].copy())
