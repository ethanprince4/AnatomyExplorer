"""Full-screen post passes of the wgpu renderer: backdrop, SSAO, blur, composite, blit and the environment prefilter.

Ports of app/viewer/shaders.py (see wgsl/post_common.wgsl for the list of GLSL -> WGSL differences). Every texture
keeps GL's row order (row 0 = bottom); see the first difference listed there.

Each ``run_*`` takes wgpu textures (not views) and records into ``encoder`` (a GPUCommandEncoder) when given, else it
makes and submits its own. Immutable programs share a bounded exact-device library. Texture views and uniform
buffers / bind groups stay instance-local; bounded view and bind-group caches evict the least recently used entry.

Texture formats:
  nd rgba32float, id rg32float, ao / ao_tmp rgba16float, split AO scratch r16float, opaque / accum / prev rgba16float,
  weight r16float, composite and blit targets rgba8unorm, backdrop target rgba16float, prefiltered env array rgba16float,
  packed fast half-res nd rg32uint (octahedral normal + f32 depth with 2-bit block offset).

Fast half-resolution AO/GI path (``fast_ao``, default on when ``gi_scale == 2`` and ``far_mips`` or ``ao_scale == 2``):
  1. Downsample nd -> packed rg32uint (+ depth mip 1 on even sizes, + half-res prev colour when GI is active).
  2. Build remaining depth mips.
  3. Combined half-res AO + GI in a single pass (``fs_ssao_fast``) with incremental golden-angle trig rotation.
  4. Separable 7-tap workgroup shared-memory tiled bilateral compute blur at half-res (``cs_blur_h_lo``, ``cs_blur_v_lo``).
  5. Full-res 4-tap joint-bilateral upsample (``fs_upsample_fast``) guided by full-res nd.
  6. Subsequent full-res ``run_blur`` H/V calls on the same encoder reuse the already-blurred result without redoing
     full-res 13-tap passes.
"""
from __future__ import annotations

import os
import struct
from collections import OrderedDict
from pathlib import Path

import numpy as np
import wgpu

from .program_cache import program_cache

WGSL_DIR = Path(__file__).with_name("wgsl")
ROUGH_LAYERS = 6
SPEC_W, SPEC_H = 256, 128

TEX_USAGE = (wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.RENDER_ATTACHMENT
             | wgpu.TextureUsage.COPY_SRC | wgpu.TextureUsage.COPY_DST)

# bind layout kinds
_U, _TF, _TU, _SL, _SN, _SR, _TI, _ST = (
    "uniform", "tex_f", "tex_u", "samp_lin", "samp_near", "samp_env", "tex_i", "stor_rgba16f",
)

# Entries may be plain kind strings (sequential bindings 0..n-1) or explicit (binding, kind) pairs.
_LAYOUTS = {
    "backdrop": [_U],
    "blit": [_TF, _SL],
    "blur": [_U, _TF, _TU, _SL, _SN],
    "blur_h_lo": [(5, _TF), (6, _TI), (7, _ST)],
    "blur_h_merge": [(5, _TF), (6, _TI), (7, _ST), (8, _TF), (9, _SL)],
    "blur_v_lo": [(5, _TF), (6, _TI), (7, _ST)],
    "ssao": [_U, _TU, _TF, _SL, _SN, _TU],
    "ssao_alpha": [_U, _TU, _TF, _SL, _SN, _TU],
    "pack": [_TU],
    "dmip": [_TU],
    "ssao_half": [_U, _TU, _TF, _SL, _SN, _TU, _TU, _TI],
    "ssao_fast": [(0, _U), (2, _TF), (3, _SL), (4, _SN), (5, _TU), (8, _TI)],
    "ssao_ao_lo": [(0, _U), (4, _SN), (5, _TU), (8, _TI)],
    "ssao_gi_qtr": [(0, _U), (2, _TF), (3, _SL), (4, _SN), (5, _TU), (8, _TI)],
    "down": [_TU],
    "down_mip": [_TU, _TU],
    "down_fast": [(0, _TU)],
    "down_fast_mip": [(0, _TU)],
    "down_fast_gi": [(0, _TU), (2, _TF), (3, _SL)],
    "down_fast_mip_gi": [(0, _TU), (2, _TF), (3, _SL)],
    "upsample": [_U, _TU, _TF, _TF, _TU],
    "upsample_fast": [(1, _TU), (2, _TF), (5, _TI)],
    "prefilter": [_U, _TF, _SR],
    "composite": [_U, _TF, _TF, _TF, _TU, _SL, _SN],
}
_COMPUTE_PASSES = {"blur_h_lo", "blur_h_merge", "blur_v_lo"}
_ENTRY = {
    "backdrop": "fs_backdrop", "blit": "fs_blit", "blur": "fs_blur",
    "blur_h_lo": "cs_blur_h_lo", "blur_h_merge": "cs_blur_h_merge", "blur_v_lo": "cs_blur_v_lo",
    "ssao": "fs_ssao", "ssao_alpha": "fs_ssao_alpha", "ssao_half": "fs_ssao_half", "ssao_fast": "fs_ssao_fast",
    "ssao_ao_lo": "fs_ssao_ao_lo", "ssao_gi_qtr": "fs_ssao_gi_qtr",
    "prefilter": "fs_prefilter", "composite": "fs_composite", "pack": "fs_pack",
    "down": "fs_down", "down_mip": "fs_down_mip",
    "down_fast": "fs_down_fast", "down_fast_mip": "fs_down_fast_mip",
    "down_fast_gi": "fs_down_fast_gi", "down_fast_mip_gi": "fs_down_fast_mip_gi",
    "upsample": "fs_upsample", "upsample_fast": "fs_upsample_fast", "dmip": "fs_dmip",
}
_FILE = {
    "ssao_half": "ssao", "ssao_alpha": "ssao", "ssao_fast": "ssao", "ssao_ao_lo": "ssao", "ssao_gi_qtr": "ssao",
    "down_mip": "down", "down_fast": "down", "down_fast_mip": "down",
    "down_fast_gi": "down", "down_fast_mip_gi": "down",
    "blur_h_lo": "blur", "blur_h_merge": "blur", "blur_v_lo": "blur",
    "upsample_fast": "upsample",
}

# sizes of the packed structs (asserted in tests/gpu/test_post_parity.py against the WGSL struct layout)
UNIFORM_SIZES = {
    "backdrop": 48, "ssao": 48, "blur": 16, "prefilter": 16, "composite": 64, "blit": 0, "pack": 0,
    "ssao_half": 48, "ssao_alpha": 48, "ssao_fast": 48, "ssao_ao_lo": 48, "ssao_gi_qtr": 48,
    "down": 0, "down_mip": 0, "down_fast": 0, "down_fast_mip": 0, "down_fast_gi": 0, "down_fast_mip_gi": 0,
    "upsample": 16, "upsample_fast": 0, "dmip": 0, "blur_h_lo": 0, "blur_h_merge": 0, "blur_v_lo": 0,
}

# Depth chain of the SSAO taps (PostPasses.far_mips, wgsl/post_dmip.wgsl): a tap 2^(DEPTH_MIP_OFF + k) pixels or more
# from the pixel it shades reads level k, up to DEPTH_MIP_MAX.
DEPTH_MIP_MAX = 5
DEPTH_MIP_OFF = 3
VIEW_KEEP, GROUP_KEEP = 64, 96        # maximum kept texture views / bind groups of PostPasses


def depth_mip_levels(w, h):
    """Levels of the SSAO depth texture for a (w, h) target: 1 (level 0 only) under 16 px, else level 0 plus up to
    DEPTH_MIP_MAX halvings, the coarsest still at least 8 texels on its short side."""
    n = 1
    while n <= DEPTH_MIP_MAX and (min(int(w), int(h)) >> n) >= 8:
        n += 1
    return n


def _f(*v):
    return [float(x) for x in v]


def pack_backdrop(bottom, top, spot=None, spot_strength=0.0):
    # bottom 0, top 16, pool colour/strength 32
    return struct.pack("<4f4f4f", *_f(*bottom), 0.0, *_f(*top), 0.0,
                       *_f(*(top if spot is None else spot)), float(spot_strength) if spot is not None else 0.0)


def pack_ssao(tan, ortho, samples, radius, bias, power, large, large_mix, gi_on, mode=0):
    # tan 0, ortho 8 (i32), samples 12 (i32), radius 16, bias 20, power 24, large 28, large_mix 32, gi_on 36,
    # mode 44 (i32): 0 AO + GI, 1 AO only, 2 GI only
    return struct.pack("<2f2i6f2i", *_f(*tan), int(ortho), int(samples),
                       *_f(radius, bias, power, large, large_mix, gi_on), 0, int(mode))


def pack_upsample(mode):
    # mode 0 (i32): 0 = all four channels from the half-res texture, 1 = rgb from it and alpha from the full-res one
    return struct.pack("<4i", int(mode), 0, 0, 0)


def pack_blur(dir_):
    return struct.pack("<4f", *_f(*dir_), 0.0, 0.0)


def pack_prefilter(rough, src_w):
    return struct.pack("<4f", *_f(rough, src_w), 0.0, 0.0)


def pack_composite(outline, hover, hover_outline, exposure, texel, outline_px, oit_on, has_sel, tonemap):
    # outline 0, hover 12, hover_outline 16, exposure 28, texel 32, outline_px 40, oit_on 44 (i32),
    # has_sel 48 (i32), tonemap 52 (i32), pad to 64
    return struct.pack("<3ff3ff2ff3i2i", *_f(*outline), float(hover), *_f(*hover_outline), float(exposure),
                       *_f(*texel), float(outline_px), int(oit_on), int(has_sel), int(tonemap), 0, 0)


def _wgsl(name: str) -> str:
    return (WGSL_DIR / "post_common.wgsl").read_text() + "\n" + (WGSL_DIR / f"post_{_FILE.get(name, name)}.wgsl").read_text()


def _iter_layout(name):
    for i, item in enumerate(_LAYOUTS[name]):
        if isinstance(item, tuple):
            yield item[0], item[1]
        else:
            yield i, item


def _layout_entry(binding, kind, vis=wgpu.ShaderStage.FRAGMENT):
    if kind == _U:
        return {"binding": binding, "visibility": vis, "buffer": {"type": "uniform"}}
    if kind == _TI:
        return {"binding": binding, "visibility": vis, "texture": {"sample_type": "uint", "view_dimension": "2d"}}
    if kind == _TF:
        return {"binding": binding, "visibility": vis, "texture": {"sample_type": "float", "view_dimension": "2d"}}
    if kind == _TU:
        return {"binding": binding, "visibility": vis,
                "texture": {"sample_type": "unfilterable-float", "view_dimension": "2d"}}
    if kind == _ST:
        return {"binding": binding, "visibility": vis,
                "storage_texture": {"access": "write-only", "format": "rgba16float", "view_dimension": "2d"}}
    if kind in (_SL, _SR):
        return {"binding": binding, "visibility": vis, "sampler": {"type": "filtering"}}
    return {"binding": binding, "visibility": vis, "sampler": {"type": "non-filtering"}}


def _view(t):
    return t.create_view() if hasattr(t, "create_view") else t


def _env_int(name, default, lo, hi):
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        return max(lo, min(hi, int(raw)))
    except ValueError:
        return default


class PostPasses:
    """``ao_scale`` / ``gi_scale`` (1 or 2; gi_scale defaults to ao_scale) set the resolution of the SSAO pass.
    ``far_mips`` (default off) lets far SSAO taps read coarser depth levels.
    ``fast_ao`` (default from ANATOMY_POST_FAST, on by default) enables the combined half-res AO+GI, shared-memory
    tiled half-res bilateral blur, and joint-bilateral upsample pipeline whenever ``gi_scale == 2`` and
    (``far_mips`` or ``ao_scale == 2``)."""

    def __init__(self, device, ao_scale=1, gi_scale=None, far_mips=False, fast_ao=None):
        self.device = device
        self._programs = program_cache(device)
        self.far_mips = bool(far_mips)
        if fast_ao is None:
            self.fast_ao = os.environ.get("ANATOMY_POST_FAST", "1").strip().lower() not in ("0", "off", "no", "false")
        else:
            self.fast_ao = bool(fast_ao)
        self.fast_ao_samples = _env_int("ANATOMY_FAST_AO_SAMPLES", 8, 4, 16)
        self.fast_gi_dirs = _env_int("ANATOMY_FAST_GI_DIRS", 6, 4, 12)
        self.fast_gi_steps = _env_int("ANATOMY_FAST_GI_STEPS", 5, 3, 8)
        self.fast_gi_quarter = os.environ.get("ANATOMY_FAST_GI_QUARTER", "1").strip().lower() not in ("0", "off", "no", "false")
        self._dmip = {}                 # id(depth texture) -> (texture, pipeline, one view per level, bind groups)
        self.ao_scale = int(ao_scale)
        self.gi_scale = int(self.ao_scale if gi_scale is None else gi_scale)
        assert self.ao_scale in (1, 2) and self.gi_scale in (1, 2) and self.gi_scale >= self.ao_scale, (ao_scale, gi_scale)
        self._lo = {}                   # (w, h) -> half-res scratch textures of the legacy half-res path
        self._lo_fast = {}              # (w, h) -> half-res scratch textures of the fast combined AO/GI + compute blur path
        self._hi = {}                   # (w, h) -> full-res r16float AO scratch (legacy ao_scale 1, gi_scale 2)
        self._pipes = {}
        self._layouts = {}
        self._mods = {}
        self.pending_ts = None          # {"query_set", "beginning_of_pass_write_index" / "end_of_pass_write_index"}
        self._fast_blur = None          # tracks already-blurred fast AO output across run_ssao -> run_blur(H) -> run_blur(V)
        self.s_lin = device.create_sampler(mag_filter="linear", min_filter="linear", mipmap_filter="nearest",
                                           address_mode_u="clamp-to-edge", address_mode_v="clamp-to-edge")
        self.s_near = device.create_sampler(mag_filter="nearest", min_filter="nearest", mipmap_filter="nearest",
                                            address_mode_u="clamp-to-edge", address_mode_v="clamp-to-edge")
        self.s_env = device.create_sampler(mag_filter="linear", min_filter="linear", mipmap_filter="linear",
                                           address_mode_u="repeat", address_mode_v="clamp-to-edge")
        self.float32_filterable = "float32-filterable" in device.features
        self._depth = {}                # (w, h) -> r32float copy of nd.w, the only channel the hot SSAO taps need
        # A pass that runs again with the same textures and the same uniform bytes (every frame of a still or orbiting
        # view) takes its texture views, uniform buffer and bind group from here instead of making them again.
        # Holding resources keeps their ids their own. Eviction only drops references: commands already encoded
        # may still need these resources. Only forget() destroys scratch textures, after the owner has submitted.
        self._views = OrderedDict()     # (id(texture), view descriptor) -> (texture, view)
        self._groups = OrderedDict()    # (pass, uniform bytes, ids of the resources) -> (resources, bind group)

    # ------------------------------------------------------------------ plumbing
    def _drop_kept(self):
        self._views.clear()
        self._groups.clear()

    def forget(self, keep=None):
        """The owner of the textures calls this when it destroys them or changes their size, with no frame of them
        still to be submitted. Drops the kept views, bind groups and depth-chain records, and destroys this object's
        own scratch textures (the half-size sets, the full-size AO texture, the packed depth) of every size but
        ``keep`` = (w, h), the size of the frames to come (None: of every size). Without this one set stayed per
        size for ever, so a window edge being dragged filled the card (100 sizes: 102 sets)."""
        self._drop_kept()
        self._dmip.clear()
        self._fast_blur = None
        keep = None if keep is None else (int(keep[0]), int(keep[1]))
        for held in (self._lo, self._lo_fast, self._hi, self._depth):
            for key in [k for k in held if k != keep]:
                gone = held.pop(key)
                for tex in (gone.values() if isinstance(gone, dict) else (gone,)):
                    tex.destroy()

    def _tview(self, t, **desc):
        """A view of texture ``t`` with this descriptor, made once while kept (views pass through unchanged)."""
        if not hasattr(t, "create_view"):
            return t
        key = (id(t), tuple(sorted(desc.items())))
        hit = self._views.get(key)
        if hit is None:
            if len(self._views) >= VIEW_KEEP:
                self._views.popitem(last=False)
            hit = self._views[key] = (t, t.create_view(**desc))
        else:
            self._views.move_to_end(key)
        return hit[1]

    def _group(self, name, bgl, uniform, resources):
        """The bind group of pass ``name`` for these uniform bytes and resources (textures, views, samplers, in layout
        order). A uniform buffer is never rewritten: other bytes give another buffer and group."""
        key = (name, id(bgl), bytes(uniform), tuple(id(r) for r in resources))
        hit = self._groups.get(key)
        if hit is not None:
            self._groups.move_to_end(key)
            return hit[1]
        if len(self._groups) >= GROUP_KEEP:
            # Zoom / hover can supply new bytes every frame. Keep the hot blur / blit / backdrop groups instead
            # of rebuilding all of them (including their mapped uniform buffers) at each capacity boundary.
            self._groups.popitem(last=False)
        dev = self.device
        entries = []
        res = list(resources)
        for binding, kind in _iter_layout(name):
            if kind == _U:
                assert len(uniform) == UNIFORM_SIZES[name], (name, len(uniform))
                ub = dev.create_buffer_with_data(data=uniform, usage=wgpu.BufferUsage.UNIFORM)
                entries.append({"binding": binding, "resource": {"buffer": ub, "offset": 0, "size": len(uniform)}})
                continue
            r = res.pop(0)
            if kind in (_TF, _TU, _TI, _ST):
                r = self._tview(r)
            entries.append({"binding": binding, "resource": r})
        bg = dev.create_bind_group(layout=bgl, entries=entries)
        self._groups[key] = ([bgl, *resources], bg)     # keep layout/resource identities alive with the group
        return bg

    def _pipeline(self, name, fmt, consts=None):
        # Specializing projection changes ray coordinates on Intel and NVIDIA
        # Vulkan. Use the exact packed projection and share the pipeline across
        # cameras, retaining only the AO/GI mode specialization.
        if consts and "ORTHO" in consts:
            consts = {k: v for k, v in consts.items() if k != "ORTHO"}
        key = (name, fmt, tuple(sorted((consts or {}).items())))
        if key in self._pipes:
            return self._pipes[key]
        programs = self._programs
        src_name = _FILE.get(name, name)
        if src_name not in self._mods:
            self._mods[src_name] = programs.create("shader_module", code=_wgsl(name))
        is_compute = name in _COMPUTE_PASSES
        vis = wgpu.ShaderStage.COMPUTE if is_compute else wgpu.ShaderStage.FRAGMENT
        if name not in self._layouts:
            bgl = programs.create(
                "bind_group_layout",
                entries=[_layout_entry(b, k, vis) for b, k in _iter_layout(name)],
            )
            self._layouts[name] = (bgl, programs.create("pipeline_layout", bind_group_layouts=[bgl]))
        mod = self._mods[src_name]
        bgl, pl = self._layouts[name]
        if is_compute:
            pipe_val = self.device.create_compute_pipeline(
                layout=pl.value,
                compute={"module": mod.value, "entry_point": _ENTRY[name],
                         **({"constants": dict(consts)} if consts else {})},
            )
            self._pipes[key] = (pipe_val, bgl.value)
            return self._pipes[key]
        else:
            pipe = programs.create(
                "render_pipeline",
                layout=pl,
                vertex={"module": mod, "entry_point": "vs_fsq"},
                primitive={"topology": "triangle-list", "cull_mode": "none"},
                fragment={"module": mod, "entry_point": _ENTRY[name],
                          **({"constants": dict(consts)} if consts else {}),
                          "targets": [{"format": f} for f in (fmt if isinstance(fmt, tuple) else (fmt,))]},
            )
        self._pipes[key] = (pipe.value, bgl.value)
        return self._pipes[key]

    def _run(self, name, target_view, fmt, size, uniform, resources, encoder=None, consts=None):
        dev = self.device
        pipe, bgl = self._pipeline(name, fmt, consts)
        bg = self._group(name, bgl, uniform, resources)
        enc = dev.create_command_encoder() if encoder is None else encoder
        tw, self.pending_ts = self.pending_ts, None          # the renderer's GPU timing of the next pass (or None)
        views = target_view if isinstance(target_view, tuple) else (target_view,)
        rp = enc.begin_render_pass(color_attachments=[{
            "view": v, "load_op": "clear", "store_op": "store", "clear_value": (0, 0, 0, 1)} for v in views],
            **({"timestamp_writes": tw} if tw else {}))
        rp.set_pipeline(pipe)
        rp.set_bind_group(0, bg)
        rp.set_viewport(0, 0, size[0], size[1], 0.0, 1.0)
        rp.draw(3, 1, 0, 0)
        rp.end()
        if encoder is None:
            dev.queue.submit([enc.finish()])

    def _run_compute(self, name, groups, resources, encoder=None, consts=None):
        dev = self.device
        pipe, bgl = self._pipeline(name, "compute", consts)
        bg = self._group(name, bgl, b"", resources)
        enc = dev.create_command_encoder() if encoder is None else encoder
        tw, self.pending_ts = self.pending_ts, None
        cp = enc.begin_compute_pass(**({"timestamp_writes": tw} if tw else {}))
        cp.set_pipeline(pipe)
        cp.set_bind_group(0, bg)
        cp.dispatch_workgroups(groups[0], groups[1], groups[2])
        cp.end()
        if encoder is None:
            dev.queue.submit([enc.finish()])

    # ------------------------------------------------------------------ passes
    def run_backdrop(self, target, bottom, top, encoder=None, fmt="rgba16float", spot=None, spot_strength=0.0):
        """bottom/top: scene-linear rgb already multiplied by 2**-exposure (renderer.py L813-815)."""
        self._run("backdrop", self._tview(target), fmt, target.size[:2],
                  pack_backdrop(bottom, top, spot, spot_strength), [], encoder)

    def run_blit(self, src, target, encoder=None, fmt="rgba8unorm"):
        self._run("blit", self._tview(target), fmt, target.size[:2], b"", [src, self.s_lin], encoder)

    def _use_fast_ao(self, nd, out):
        w, h = nd.size[:2]
        return (self.fast_ao and self.gi_scale == 2 and (self.far_mips or self.ao_scale == 2)
                and out.size[:2] == (w, h) and min(w, h) >= 16)

    def run_ssao(self, nd, prev, out, *, tan, ortho, radius, power, large, large_mix, gi_on, samples=16,
                 bias=None, encoder=None, depth=None, depth_ready=False):
        """Writes AO in .a and one-bounce GI colour in .rgb. ``bias`` defaults to radius * 0.03, ``power`` is
        1.6 * ao_strength, ``gi_on`` is 1.0 if bounce > 0 else 0.0 (renderer.py L766-788)."""
        self._fast_blur = None
        bias = radius * 0.03 if bias is None else bias
        u = pack_ssao(tan, ortho, samples, radius, bias, power, large, large_mix, gi_on)
        if depth is None or not depth_ready:
            depth = self.pack_depth(nd, encoder, depth)
        # Test the value as packed for WGSL. With GI disabled the split path would upsample
        # four zero RGBs and copy full-size AO through another half-float store unchanged.
        gi_enabled = struct.unpack_from("<f", u, 36)[0] > 0.5
        if self._use_fast_ao(nd, out):
            self._run_ssao_fast(nd, prev, out, u, depth, gi_enabled, samples, ortho, encoder)
            return

        split = self.ao_scale == 1 and self.gi_scale == 2
        half = self.gi_scale == 2
        if split and not gi_enabled:
            # A standalone caller can supply a different output size or reuse prev.
            # In those cases keep the original upsample coordinates and bindings.
            half = out.size[:2] != nd.size[:2] or out is prev
        mip_max = 0
        lo = None
        if self.far_mips and getattr(depth, "mip_level_count", 1) > 1:
            mip_max = depth.mip_level_count - 1
            # Mips round down, representative blocks round up. Only equal extents can
            # share a render pass. The input remains the caller's actual level zero.
            w, h = nd.size[:2]
            if half and w % 2 == h % 2 == 0 and depth.size[:2] == nd.size[:2]:
                lo = self._lo_set(nd, encoder, depth)
            self.build_depth_mips(depth, encoder, first_level=2 if lo is not None else 1)
        # Describe both modes with the same packed camera and lighting. The pipeline
        # uses the uniform projection and specializes only the AO/GI loops.
        sc = {"SAMPLES": float(int(samples)), "MIP_MAX": float(mip_max), "MIP_OFF": float(DEPTH_MIP_OFF),
              "ORTHO": float(int(ortho) == 1), "MODE": 0.0}
        inputs = [nd, prev, self.s_lin, self.s_near, depth]
        if not half:
            self._run("ssao", self._tview(out), "rgba16float", out.size[:2], u, inputs, encoder, sc)
            return
        if split:
            hi = self._hi_tex(nd)
            self._run("ssao_alpha", self._tview(hi), "r16float", hi.size[:2], u, inputs, encoder, dict(sc, MODE=1.0))
        else:
            hi = None
        if lo is None:
            lo = self._lo_set(nd, encoder)
        self._run("ssao_half", self._tview(lo["a"]), "rgba16float", lo["a"].size[:2], u,
                  [*inputs, lo["nd"], lo["off"]], encoder, dict(sc, MODE=2.0) if split else sc)
        self._run("upsample", self._tview(out), "rgba16float", out.size[:2], pack_upsample(1 if hi is not None else 0),
                  [nd, lo["a"], lo["a"] if hi is None else hi, lo["nd"]], encoder)

    def _lo_fast_set(self, nd, prev, gi_enabled, encoder, depth_mip1=None, need_prev=False):
        key = tuple(nd.size[:2])
        if key not in self._lo_fast:
            hw, hh = (key[0] + 1) // 2, (key[1] + 1) // 2
            qw, qh = max((hw + 1) // 2, 1), max((hh + 1) // 2, 1)
            ra = wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC
            st = ra | wgpu.TextureUsage.STORAGE_BINDING

            def mk(sz, fmt, usage, label):
                return self.device.create_texture(size=(sz[0], sz[1], 1), format=fmt, usage=usage, label=label)
            self._lo_fast[key] = {
                "a": mk((hw, hh), "rgba16float", st, "ao_lo_a"),
                "b": mk((hw, hh), "rgba16float", st, "ao_lo_b"),
                "ao": mk((hw, hh), "r16float", ra, "ao_lo_r"),
                "gi": mk((qw, qh), "rgba16float", ra, "gi_qtr"),
                "nd_p": mk((hw, hh), "rg32uint", ra, "ao_lo_ndp"),
                "prev": mk((hw, hh), "rgba16float", ra, "ao_lo_prev"),
            }
        lo = self._lo_fast[key]
        hw, hh = lo["a"].size[:2]
        nd_v = self._tview(lo["nd_p"])
        if depth_mip1 is not None:
            dst_m1 = self._tview(depth_mip1, base_mip_level=1, mip_level_count=1)
            if need_prev:
                self._run("down_fast_mip_gi", (nd_v, dst_m1, self._tview(lo["prev"])),
                          ("rg32uint", "r32float", "rgba16float"), (hw, hh), b"", [nd, prev, self.s_lin], encoder)
            else:
                self._run("down_fast_mip", (nd_v, dst_m1), ("rg32uint", "r32float"), (hw, hh), b"", [nd], encoder)
        else:
            if need_prev:
                self._run("down_fast_gi", (nd_v, self._tview(lo["prev"])), ("rg32uint", "rgba16float"),
                          (hw, hh), b"", [nd, prev, self.s_lin], encoder)
            else:
                self._run("down_fast", nd_v, "rg32uint", (hw, hh), b"", [nd], encoder)
        return lo

    def _run_ssao_fast(self, nd, prev, out, u, depth, gi_enabled, samples, ortho, encoder):
        w, h = nd.size[:2]
        enc = self.device.create_command_encoder() if encoder is None else encoder
        mip_max = 0
        wrote_mip1 = False
        if self.far_mips and getattr(depth, "mip_level_count", 1) > 1:
            mip_max = depth.mip_level_count - 1
            wrote_mip1 = (w % 2 == 0 and h % 2 == 0 and depth.size[:2] == (w, h))
        use_qtr = self.fast_gi_quarter and min(w, h) >= 32
        lo = self._lo_fast_set(nd, prev, gi_enabled, enc, depth_mip1=depth if wrote_mip1 else None,
                               need_prev=(gi_enabled and not use_qtr))
        if mip_max > 0:
            self.build_depth_mips(depth, enc, first_level=2 if wrote_mip1 else 1)

        ao_n = min(int(samples), self.fast_ao_samples)
        hw, hh = lo["a"].size[:2]
        if use_qtr:
            # Focused half-res r16float AO + optional quarter-res GI merged inside cs_blur_h_merge
            sc_ao = {"MIP_MAX": float(mip_max), "AO_SAMPLES": float(ao_n)}
            self._run("ssao_ao_lo", self._tview(lo["ao"]), "r16float", (hw, hh), u,
                      [self.s_near, depth, lo["nd_p"]], enc, sc_ao)
            if gi_enabled:
                qw, qh = lo["gi"].size[:2]
                sc_gi = {"MIP_MAX": float(mip_max), "GI_DIRS": float(self.fast_gi_dirs), "GI_STEPS": float(self.fast_gi_steps)}
                self._run("ssao_gi_qtr", self._tview(lo["gi"]), "rgba16float", (qw, qh), u,
                          [prev, self.s_lin, self.s_near, depth, lo["nd_p"]], enc, sc_gi)
            self._run_compute("blur_h_merge", ((hw + 63) // 64, hh, 1),
                              [lo["ao"], lo["nd_p"], lo["b"], lo["gi"], self.s_lin], enc,
                              {"MERGE_GI": 1.0 if gi_enabled else 0.0})
        else:
            sc = {
                "MIP_MAX": float(mip_max),
                "AO_SAMPLES": float(ao_n),
                "GI_DIRS": float(self.fast_gi_dirs),
                "GI_STEPS": float(self.fast_gi_steps),
                "GI_ENABLE": 1.0 if gi_enabled else 0.0,
            }
            self._run("ssao_fast", self._tview(lo["a"]), "rgba16float", (hw, hh), u,
                      [lo["prev"] if gi_enabled else prev, self.s_lin, self.s_near, depth, lo["nd_p"]], enc, sc)
            self._run_compute("blur_h_lo", ((hw + 63) // 64, hh, 1), [lo["a"], lo["nd_p"], lo["b"]], enc)
        self._run_compute("blur_v_lo", ((hw + 7) // 8, (hh + 15) // 16, 1), [lo["b"], lo["nd_p"], lo["a"]], enc)
        self._run("upsample_fast", self._tview(out), "rgba16float", (w, h), b"", [nd, lo["a"], lo["nd_p"]], enc)

        if encoder is None:
            self.device.queue.submit([enc.finish()])
        else:
            self._fast_blur = ("ssao", encoder, out, nd)

    def _lo_set(self, nd, encoder, depth=None):
        """Half-res scratch textures of the legacy half-res path (a: SSAO result; nd: normal/depth of each 2x2 block's
        representative pixel; off: which pixel of the block, dx + 2 dy), owned by this object (one set per size)."""
        key = tuple(nd.size[:2])
        if key not in self._lo:
            hw, hh = (key[0] + 1) // 2, (key[1] + 1) // 2
            usage = wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC

            def mk(fmt, label):
                return self.device.create_texture(size=(hw, hh, 1), format=fmt, usage=usage, label=label)
            self._lo[key] = {"a": mk("rgba16float", "ao_lo"), "nd": mk("rgba32float", "ao_lo_nd"),
                             "off": mk("r8uint", "ao_lo_off")}
        lo = self._lo[key]
        views = (self._tview(lo["nd"]), self._tview(lo["off"]))
        if depth is None:
            self._run("down", views, ("rgba32float", "r8uint"), lo["nd"].size[:2], b"", [nd], encoder)
        else:
            src = self._tview(depth, base_mip_level=0, mip_level_count=1)
            dst = self._tview(depth, base_mip_level=1, mip_level_count=1)
            self._run("down_mip", (*views, dst), ("rgba32float", "r8uint", "r32float"),
                      lo["nd"].size[:2], b"", [nd, src], encoder)
        return lo

    def _hi_tex(self, nd):
        key = tuple(nd.size[:2])
        if key not in self._hi:
            self._hi[key] = self.device.create_texture(
                size=(key[0], key[1], 1), format="r16float", label="ao_hi",
                usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC)
        return self._hi[key]

    def pack_depth(self, nd, encoder=None, out=None):
        """Exact copy of nd.w into an r32float texture (4 B per texel instead of 16). The SSAO taps (up to 128 per pixel)
        read only this channel; the pass costs one 16 B read and one 4 B write per pixel. The texture is owned by this
        object (one per size) and rewritten by every call."""
        key = tuple(nd.size[:2])
        t = out if out is not None else self._depth.get(key)
        want = depth_mip_levels(*key) if self.far_mips else 1
        if t is None or (out is None and t.mip_level_count != want):
            t = self._depth[key] = self.device.create_texture(
                size=(key[0], key[1], 1), format="r32float", mip_level_count=want,
                usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.RENDER_ATTACHMENT
                | wgpu.TextureUsage.COPY_SRC, label="ssao_depth")
        # a pending timestamp (the renderer's begin index of ssao_ms) lands on this first pass of the chain
        self._run("pack", self._tview(t, base_mip_level=0, mip_level_count=1), "r32float", key, b"", [nd], encoder)
        return t

    def build_depth_mips(self, depth, encoder=None, *, first_level=1):
        """Fill the remaining levels from the preceding one. Start at 2 only when down_mip wrote level 1."""
        n = int(depth.mip_level_count)
        if n <= first_level:
            return
        dev = self.device
        st = self._dmip.get(id(depth))
        if st is None:
            if len(self._dmip) >= 4:                # sizes come and go with the window; never more than a few alive
                self._dmip.clear()
            pipe, bgl = self._pipeline("dmip", "r32float")
            views = [self._tview(depth, base_mip_level=i, mip_level_count=1) for i in range(n)]
            bgs = [dev.create_bind_group(layout=bgl, entries=[{"binding": 0, "resource": views[i]}]) for i in range(n - 1)]
            st = self._dmip[id(depth)] = (depth, pipe, views, bgs)      # holds the texture, so its id stays its own
        _t, pipe, views, bgs = st
        enc = dev.create_command_encoder() if encoder is None else encoder
        for i in range(first_level, n):
            tw, self.pending_ts = self.pending_ts, None     # the begin index of ssao_ms lands on the first level
            rp = enc.begin_render_pass(color_attachments=[{
                "view": views[i], "load_op": "clear", "store_op": "store", "clear_value": (0, 0, 0, 0)}],
                **({"timestamp_writes": tw} if tw else {}))
            rp.set_pipeline(pipe)
            rp.set_bind_group(0, bgs[i - 1])
            rp.draw(3, 1, 0, 0)
            rp.end()
        if encoder is None:
            dev.queue.submit([enc.finish()])

    def run_blur(self, src, nd, out, direction, encoder=None):
        """direction = (1/w, 0) for the horizontal pass, (0, 1/h) for the vertical one."""
        fb = self._fast_blur
        if encoder is not None and fb is not None and fb[1] is encoder and fb[3] is nd:
            if fb[0] == "ssao" and fb[2] is src:
                self._fast_blur = ("blur_h", encoder, out, nd, src)
                if self.pending_ts is not None:
                    tw, self.pending_ts = self.pending_ts, None
                    encoder.begin_compute_pass(timestamp_writes=tw).end()
                return
            if fb[0] == "blur_h" and fb[2] is src:
                ao_tex = fb[4]
                self._fast_blur = None
                if out is ao_tex:
                    if self.pending_ts is not None:
                        tw, self.pending_ts = self.pending_ts, None
                        encoder.begin_compute_pass(timestamp_writes=tw).end()
                    return
                self._run("blit", self._tview(out), "rgba16float", out.size[:2], b"", [ao_tex, self.s_lin], encoder)
                return
        self._fast_blur = None
        self._run("blur", self._tview(out), "rgba16float", out.size[:2], pack_blur(direction),
                  [src, nd, self.s_lin, self.s_near], encoder)

    def run_composite(self, opaque, accum, weight, idtex, out, *, oit_on, has_sel, hover, outline, hover_outline,
                      exposure, tonemap, outline_px=None, encoder=None, fmt="rgba8unorm"):
        """hover is the item id to outline (0 = none), already resolved as in renderer.py L859-861.
        texel and outline_px are derived from the target size as in renderer.py L866-867."""
        w, h = out.size[0], out.size[1]
        u = pack_composite(outline, hover, hover_outline, exposure, (1.0 / w, 1.0 / h),
                           max(1.5, h / 540.0) if outline_px is None else outline_px,
                           1 if oit_on else 0, 1 if has_sel else 0, 1 if tonemap else 0)
        self._run("composite", self._tview(out), fmt, (w, h), u,
                  [opaque, accum, weight, idtex, self.s_lin, self.s_near], encoder)

    # ------------------------------------------------------------------ environment
    def make_env_source(self, env_rgb: np.ndarray):
        """Equirect radiance (h, w, 3) float32 -> mipmapped texture (full chain, 2x2 box filter on the CPU, like
        glGenerateMipmap on a power-of-two image). rgba32float if float32-filterable, else rgba16float."""
        dev = self.device
        h, w, _ = env_rgb.shape
        levels = int(np.floor(np.log2(max(w, h)))) + 1
        fmt = "rgba32float" if self.float32_filterable else "rgba16float"
        tex = dev.create_texture(size=(w, h, 1), mip_level_count=levels, format=fmt,
                                 usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST
                                 | wgpu.TextureUsage.COPY_SRC)
        cur = np.concatenate([env_rgb.astype(np.float32), np.ones((h, w, 1), np.float32)], -1)
        for lv in range(levels):
            lh, lw = cur.shape[:2]
            data = np.ascontiguousarray(cur if fmt == "rgba32float" else cur.astype(np.float16))
            dev.queue.write_texture({"texture": tex, "mip_level": lv, "origin": (0, 0, 0)}, data,
                                    {"bytes_per_row": lw * 4 * data.itemsize, "rows_per_image": lh}, (lw, lh, 1))
            if lv + 1 < levels:
                a = cur
                if lh > 1:
                    nh = lh // 2
                    a = (a[0:2 * nh:2] + a[1:2 * nh:2]) * 0.5
                if lw > 1:
                    nw = lw // 2
                    a = (a[:, 0:2 * nw:2] + a[:, 1:2 * nw:2]) * 0.5
                cur = a.astype(np.float32)
        return tex

    def run_prefilter(self, src, target, rough, src_w, encoder=None, layer=None, fmt=None):
        """One roughness step into ``target`` (a texture, or with ``layer`` a layer of a 2d-array texture)."""
        w, h = target.size[0], target.size[1]
        fmt = fmt or target.format
        if layer is not None:
            view = self._tview(target, dimension="2d", base_array_layer=layer, array_layer_count=1)
        else:
            view = self._tview(target)
        self._run("prefilter", view, fmt, (w, h), pack_prefilter(rough, src_w), [src, self.s_env], encoder)

    def build_env_spec(self, env_rgb: np.ndarray):
        """Prefiltered specular array (SPEC_W x SPEC_H x ROUGH_LAYERS, rgba16float), layer i = roughness i/5.
        Rows run along v like GL's array. Returns (spec_texture, source_texture)."""
        dev = self.device
        src = self.make_env_source(env_rgb)
        spec = dev.create_texture(size=(SPEC_W, SPEC_H, ROUGH_LAYERS), format="rgba16float",
                                  usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.RENDER_ATTACHMENT
                                  | wgpu.TextureUsage.COPY_SRC)
        enc = dev.create_command_encoder()
        for i in range(ROUGH_LAYERS):
            self.run_prefilter(src, spec, i / (ROUGH_LAYERS - 1), float(env_rgb.shape[1]), enc, layer=i,
                               fmt="rgba16float")
        dev.queue.submit([enc.finish()])
        return spec, src


# ---------------------------------------------------------------------- helpers shared with the parity tool
def make_texture(device, w, h, fmt, data=None, extra_usage=0):
    tex = device.create_texture(size=(w, h, 1), format=fmt, usage=TEX_USAGE | extra_usage)
    if data is not None:
        data = np.ascontiguousarray(data)
        comps = data.shape[2] if data.ndim == 3 else 1
        device.queue.write_texture({"texture": tex, "mip_level": 0, "origin": (0, 0, 0)}, data,
                                   {"bytes_per_row": w * comps * data.itemsize, "rows_per_image": h}, (w, h, 1))
    return tex


def read_texture(device, tex, dtype, comps, layer=0):
    w, h = tex.size[0], tex.size[1]
    itemsize = np.dtype(dtype).itemsize
    m = device.queue.read_texture({"texture": tex, "mip_level": 0, "origin": (0, 0, layer)},
                                  {"bytes_per_row": w * comps * itemsize, "rows_per_image": h}, (w, h, 1))
    return np.frombuffer(m, dtype=dtype).reshape(h, w, comps).copy()
