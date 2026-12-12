"""Radiology slice-only view for the wgpu atlas: WgpuAtlasRenderer.render(radiology_slice=True).

The port of app/renderer.py Renderer._draw_caps with slice_only, _slice_candidates and _slice_cap_domains. OpenGL draws
the cut faces part by part: it clears a parity texture, draws the part's front faces into it, then the part's caps.
Here each part (or joint domain: the stomach wall) owns a rectangle of one parity buffer, the screen rectangle of the
part of its bounding box on the kept side of the plane, so a whole run of parts goes through one parity pass and one
cap pass (wgsl/atlas_slice.wgsl). Runs are cut so their rectangles fit the buffer. Every face fragment the part keeps
lies in that box region, so the rectangle loses nothing and the picture is OpenGL's - including caps OpenGL draws
outside the part's own section, where the plane misses the part but a back face shows through an opening in a mesh
that is not closed (the right atrium in the cardiomyopathy case).
"""
from __future__ import annotations

import numpy as np
import wgpu

from .atlas_renderer import _read_wgsl, _split_sections

BU, TU, SS = wgpu.BufferUsage, wgpu.TextureUsage, wgpu.ShaderStage

# The atlas stomach wall: outer and inner surfaces share one parity domain (Renderer._slice_cap_domains)
STOMACH_PAIR = (2158, 3235)
STOMACH_NAMES = ("Mucosa of stomach", "Stomach")

_CORNERS = np.array([[i & 1, (i >> 1) & 1, (i >> 2) & 1] for i in range(8)], dtype=bool)
_EDGES = np.array([(i, i | b) for i in range(8) for b in (1, 2, 4) if not i & b], dtype=np.int64)   # 12 box edges
_PAD = 3                     # pixels around each rectangle: float32 rasterisation against float64 projection
_GROW = 1 << 20              # parity and gather buffers grow in steps of this many words / entries


class AtlasSlice:
    """Pipelines, buffers and the per-frame plan of the slice-only view; made on its first frame."""

    def __init__(self, r):
        self.r = r
        dev = r.device
        ds = r.ds
        structs = ds.structures
        n = r.n_structures
        noclip = getattr(ds, "noclip_mask", None)
        if noclip is None:
            noclip = np.zeros(n, dtype=bool)
        self.cap_sids = np.array([i for i, st in enumerate(structs) if not noclip[i] and st["i_count"]], dtype=np.int64)
        lo, hi = ds.bbox_min[self.cap_sids], ds.bbox_max[self.cap_sids]
        self._center = (lo + hi) * 0.5
        self._half = (hi - lo) * 0.5
        # Rectangles come from the union of the catalogue box and the box of the vertices actually drawn
        self.box_lo, self.box_hi = ds.bbox_min.astype(np.float64), ds.bbox_max.astype(np.float64)
        if r.lod_data is not None:
            sg = r.lod_data.structs_gpu
            has = (sg["meta_flags"] & 2) != 0
            self.box_lo[has] = np.minimum(self.box_lo[has], sg["bmin"][has])
            self.box_hi[has] = np.maximum(self.box_hi[has], sg["bmax"][has])
        self.material = np.array([int(st["material"]) for st in structs], dtype=np.int64)
        self.pair = STOMACH_PAIR if len(structs) > STOMACH_PAIR[1] and all(
            structs[sid].get("id") == sid and structs[sid].get("raw") == name
            for sid, name in zip(STOMACH_PAIR, STOMACH_NAMES)) else None
        self.i_start = np.array([int(st["i_start"]) for st in structs], dtype=np.int64)
        self.i_count = np.array([int(st["i_count"]) for st in structs], dtype=np.int64)

        common = _read_wgsl("atlas_common.wgsl")
        self.bgl = dev.create_bind_group_layout(entries=[
            {"binding": 0, "visibility": SS.VERTEX | SS.FRAGMENT, "buffer": {"type": "read-only-storage"}},
            {"binding": 1, "visibility": SS.FRAGMENT, "buffer": {"type": "storage"}},
        ])
        layout = dev.create_pipeline_layout(bind_group_layouts=[r._bgl_geom, self.bgl])
        mod = dev.create_shader_module(code=common + "\n" + _read_wgsl("atlas_slice.wgsl"))
        prim = {"topology": "triangle-list", "cull_mode": "none", "front_face": "ccw"}
        self.pipe_parity = dev.create_render_pipeline(
            layout=layout,
            vertex={"module": mod, "entry_point": "vs_slice", "buffers": r._vbuf_layout},
            primitive=prim,
            depth_stencil={"format": "depth32float", "depth_write_enabled": False, "depth_compare": "always"},
            fragment={"module": mod, "entry_point": "fs_parity", "targets": []},
        )
        self.pipe_cap = dev.create_render_pipeline(
            layout=layout,
            vertex={"module": mod, "entry_point": "vs_slice", "buffers": r._vbuf_layout},
            primitive=prim,
            depth_stencil={"format": "depth32float", "depth_write_enabled": True, "depth_compare": "less"},
            fragment={"module": mod, "entry_point": "fs_cap", "targets": [
                {"format": "rgb10a2unorm"}, {"format": "rgb10a2unorm"}, {"format": r._id_fmt}, {"format": "r32float"}]},
        )
        post_hdr, post_secs = _split_sections(_read_wgsl("atlas_post.wgsl"))
        self.bgl_depth = dev.create_bind_group_layout(entries=[
            {"binding": 0, "visibility": SS.FRAGMENT, "texture": {"sample_type": "unfilterable-float", "view_dimension": "2d"}},
        ])
        mod_d = dev.create_shader_module(code=common + "\n" + post_hdr + "\n" + post_secs["CAP_DEPTH"])
        self.pipe_depth = dev.create_render_pipeline(
            layout=dev.create_pipeline_layout(bind_group_layouts=[r._bgl_frame, self.bgl_depth]),
            vertex={"module": mod_d, "entry_point": "vs_fullscreen"},
            primitive={"topology": "triangle-list"},
            depth_stencil={"format": "depth32float", "depth_write_enabled": True, "depth_compare": "always"},
            fragment={"module": mod_d, "entry_point": "fs_cap_depth", "targets": []},
        )

        self.tab = np.zeros((max(n, 1), 4), dtype=np.uint32)
        self.tab_buf = dev.create_buffer(size=self.tab.nbytes, usage=BU.STORAGE | BU.COPY_DST)
        lim = r.gpu.limits
        self._bind_cap = int(min(lim.get("max-storage-buffer-binding-size", 1 << 27), lim.get("max-buffer-size", 1 << 28)))
        self.parity_buf = None
        self.parity_words = 0
        self.bg = None
        # gpu_driven geometry: the drawn parts' full-detail (LOD 0) clusters gathered into one index buffer
        self.g_ctrl = self.g_vis = self.g_idx = self.g_bg = None
        self.g_vis_cap = self.g_idx_cap = 0
        if r.gpu_driven:
            self.g_ctrl = dev.create_buffer(size=64, usage=BU.STORAGE | BU.COPY_DST)
        self._geo_key = None
        self._geo_ranges = {}            # sid -> (first index, index count) in the buffer the draws use
        self.last_stats = {}

    # ------------------------------------------------------------------ plan
    def _domains(self, plane, flags):
        """[(members, override)] in drawing order: Renderer._slice_candidates and _slice_cap_domains. ``override`` maps
        a member drawn on behalf of the visible one (the stomach wall with one layer hidden) to that owner."""
        normal = np.asarray(plane[:3], dtype=np.float64)
        radius = self._half @ np.abs(normal)
        distance = self._center @ normal + float(plane[3])
        keep = (np.abs(distance) <= radius + 1e-7 * np.linalg.norm(normal)) & ((flags[self.cap_sids] & 1) != 0)
        parts = self.cap_sids[keep].tolist()
        pair = self.pair
        visible = [p for p in parts if pair and p in pair]
        if not visible:
            return [([p], {}) for p in parts]
        override = {}
        if len(visible) == 1:
            owner = visible[0]
            override = {sid: owner for sid in pair if sid != owner}
        domains, grouped = [], False
        for p in parts:
            if p in pair:
                if not grouped:
                    domains.append((list(pair), override))
                    grouped = True
            else:
                domains.append(([p], {}))
        return domains

    def _rects(self, vp, plane, sids, size):
        """(n, 4) int64 x0, y0, x1, y1 (top-left pixels, padded, clipped to the frame) of each box's kept part: the
        points where the plane cuts its edges and its corners on the kept side (plane >= 0; the eye is on the other)."""
        W, H = size
        lo, hi = self.box_lo[sids], self.box_hi[sids]
        corners = np.where(_CORNERS, hi[:, None, :], lo[:, None, :])                 # (n, 8, 3)
        d = corners @ np.asarray(plane[:3], dtype=np.float64) + float(plane[3])
        a, b = _EDGES[:, 0], _EDGES[:, 1]
        da, db = d[:, a], d[:, b]
        cross = (da * db <= 0.0) & (da != db)
        t = np.where(cross, da / np.where(cross, da - db, 1.0), 0.0)
        pa = corners[:, a]
        pts = np.concatenate([pa + (corners[:, b] - pa) * t[..., None], corners], axis=1)   # (n, 20, 3)
        valid = np.concatenate([cross, d >= 0.0], axis=1)
        p = pts @ vp[:, :3].T + vp[:, 3]                                                  # GL clip coordinates
        w = p[..., 3]
        behind = (valid & (w <= 1e-9)).any(axis=1)                    # the cut reaches behind the eye: whole frame
        ok = valid & (w > 1e-9)
        wsafe = np.where(ok, w, 1.0)
        px = (p[..., 0] / wsafe + 1.0) * 0.5 * W
        py = (1.0 - p[..., 1] / wsafe) * 0.5 * H
        big = 1e30
        x0 = np.where(ok, px, big).min(axis=1)
        x1 = np.where(ok, px, -big).max(axis=1)
        y0 = np.where(ok, py, big).min(axis=1)
        y1 = np.where(ok, py, -big).max(axis=1)
        out = np.zeros((len(sids), 4), dtype=np.int64)
        has = ok.any(axis=1)
        out[has, 0] = np.clip(np.floor(x0[has]) - _PAD, 0, W)
        out[has, 1] = np.clip(np.floor(y0[has]) - _PAD, 0, H)
        out[has, 2] = np.clip(np.ceil(x1[has]) + _PAD + 1, 0, W)
        out[has, 3] = np.clip(np.ceil(y1[has]) + _PAD + 1, 0, H)
        out[behind] = (0, 0, W, H)
        return out

    def _geometry(self, enc, order):
        """Index ranges of the parts in ``order``; on the gpu_driven path their LOD 0 clusters are gathered (once per
        set of parts) into g_idx, in that order, so a run of consecutive parts is one draw."""
        r = self.r
        key = np.asarray(order, dtype=np.int64).tobytes()
        if key == self._geo_key:
            return
        self._geo_key = None
        if not r.gpu_driven:
            self._geo_ranges = {sid: (int(self.i_start[sid]), int(self.i_count[sid])) for sid in order}
            self._geo_key = key
            return
        lod = r.lod_data
        sg = lod.structs_gpu
        sids = np.asarray(order, dtype=np.int64)
        cf = sg["lod_cfirst"][sids, 0].astype(np.int64)
        cc = sg["lod_ccount"][sids, 0].astype(np.int64)
        n_cl = int(cc.sum())
        ends = np.cumsum(cc)
        cl = np.arange(n_cl, dtype=np.int64) - np.repeat(ends - cc, cc) + np.repeat(cf, cc)
        tris = (lod.clusters_gpu["tri_count_sid"][cl] & 0xFF).astype(np.int64)
        tri_end = np.cumsum(tris)
        tri_off = tri_end - tris
        per_sid_end = np.concatenate([[0], tri_end])[ends] if n_cl else np.zeros(len(sids), dtype=np.int64)
        per_sid_start = np.concatenate([[0], per_sid_end[:-1]])
        total = int(tri_end[-1]) if n_cl else 0
        if total * 12 > self._bind_cap:
            raise RuntimeError(f"slice geometry of {total} triangles does not fit one buffer")
        dev = r.device
        if n_cl > self.g_vis_cap or total > self.g_idx_cap or self.g_bg is None:
            for buf in (self.g_vis, self.g_idx):
                if buf is not None:
                    buf.destroy()
            self.g_vis_cap = max(self.g_vis_cap, -(-max(n_cl, 1) // 4096) * 4096)
            self.g_idx_cap = min(max(self.g_idx_cap, -(-max(total, 1) // _GROW) * _GROW), self._bind_cap // 12)
            self.g_vis = dev.create_buffer(size=self.g_vis_cap * 8, usage=BU.STORAGE | BU.COPY_DST)
            self.g_idx = dev.create_buffer(size=self.g_idx_cap * 12, usage=BU.STORAGE | BU.INDEX)
            self.g_bg = dev.create_bind_group(layout=r._bgl_gather, entries=[
                {"binding": 0, "resource": {"buffer": r.gmode_buf, "offset": 0, "size": 16}},   # mode 0: count at word 15
                {"binding": 1, "resource": {"buffer": r.clusters_buf}},
                {"binding": 2, "resource": {"buffer": r.tri_u16_buf}},
                {"binding": 3, "resource": {"buffer": r.tri_u32_buf}},
                {"binding": 4, "resource": {"buffer": self.g_vis}},
                {"binding": 5, "resource": {"buffer": self.g_ctrl}},
                {"binding": 6, "resource": {"buffer": self.g_idx}},
            ])
        if n_cl:
            r.queue.write_buffer(self.g_vis, 0, np.column_stack((cl, tri_off)).astype(np.uint32).tobytes())
            ctrl = np.zeros(16, dtype=np.uint32)
            ctrl[15] = n_cl
            r.queue.write_buffer(self.g_ctrl, 0, ctrl.tobytes())
            cp = enc.begin_compute_pass()
            cp.set_pipeline(r._cp_gather)
            cp.set_bind_group(0, self.g_bg)
            cp.dispatch_workgroups(min(n_cl, 32768), -(-n_cl // 32768), 1)
            cp.end()
        self._geo_ranges = {int(s): (int(a) * 3, int(b - a) * 3) for s, a, b in zip(sids, per_sid_start, per_sid_end)}
        self._geo_key = key

    def _ensure_parity(self, words):
        if words <= self.parity_words and self.bg is not None:
            return
        if self.parity_buf is not None:
            self.parity_buf.destroy()
        self.parity_words = max(self.parity_words, -(-max(words, 1) // _GROW) * _GROW)
        self.parity_words = min(self.parity_words, self._bind_cap // 4)
        self.parity_buf = self.r.device.create_buffer(size=self.parity_words * 4, usage=BU.STORAGE | BU.COPY_DST)
        self.bg = self.r.device.create_bind_group(layout=self.bgl, entries=[
            {"binding": 0, "resource": {"buffer": self.tab_buf}},
            {"binding": 1, "resource": {"buffer": self.parity_buf}},
        ])

    def _zp_target(self):
        r = self.r
        if "zp" not in r._targets:
            w, h = r.size
            r._targets["zp"] = r.device.create_texture(
                size=(w, h, 1), format="r32float", usage=TU.RENDER_ATTACHMENT | TU.TEXTURE_BINDING)
            r._views["zp"] = r._targets["zp"].create_view()
            r._post_bgs["cap_depth"] = r.device.create_bind_group(
                layout=self.bgl_depth, entries=[{"binding": 0, "resource": r._views["zp"]}])
        return r._views["zp"]

    # ------------------------------------------------------------------ frame
    def encode(self, enc, ts_writes, vp, plane, flags):
        """The cut faces into the G-buffer (color, normal, id) and their depth on the plane into the depth buffer.
        ``vp``: the GL view-projection; ``plane``: the section plane, oriented so the eye is on its removed side."""
        r = self.r
        W, H = r.size
        V = r._views
        domains = self._domains(plane, flags)
        order = [sid for members, _ in domains for sid in members]
        self._geometry(enc, order)

        tab = self.tab
        tab[:] = 0
        chunks = []                    # [(parity words, [(first, count), ...])]
        if domains:
            sids = np.asarray(order, dtype=np.int64)
            rects = self._rects(vp, plane, sids, (W, H))
            frame_words = W * H
            budget = min(max(2 * frame_words, 1), self._bind_cap // 4)
            used, draws, k = 0, [], 0
            for members, override in domains:
                rect = rects[k:k + len(members)]
                k += len(members)
                rect = rect[(rect[:, 2] > rect[:, 0]) & (rect[:, 3] > rect[:, 1])]       # empty: box not cut
                x0, y0 = (int(rect[:, 0].min()), int(rect[:, 1].min())) if len(rect) else (0, 0)
                x1, y1 = (int(rect[:, 2].max()), int(rect[:, 3].max())) if len(rect) else (0, 0)
                rw, rh = x1 - x0, y1 - y0
                if used and used + rw * rh > budget:
                    if draws:
                        chunks.append((used, draws))
                    used, draws = 0, []
                for sid in members:
                    owner = override.get(sid)
                    ov = 0 if owner is None else (owner + 1) | ((int(self.material[owner]) + 1) << 16)
                    tab[sid] = (used, x0 | (y0 << 16), rw | (rh << 16), ov)
                    first, count = self._geo_ranges[sid]
                    if count:
                        if draws and draws[-1][0] + draws[-1][1] == first:
                            draws[-1] = (draws[-1][0], draws[-1][1] + count)
                        else:
                            draws.append((first, count))
                used += rw * rh
            if draws:
                chunks.append((used, draws))
        r.queue.write_buffer(self.tab_buf, 0, tab.tobytes())
        self._ensure_parity(max((c[0] for c in chunks), default=1))
        zp_view = self._zp_target()
        index_buf = self.g_idx if r.gpu_driven else r.ibo

        for i, (words, draws) in enumerate(chunks or [(0, [])]):
            if draws:
                enc.clear_buffer(self.parity_buf, 0, max(words, 1) * 4)
                rp = enc.begin_render_pass(
                    color_attachments=[],
                    depth_stencil_attachment={"view": V["mask_depth"], "depth_read_only": True},
                    timestamp_writes=ts_writes("slice_parity"),
                )
                self._bind(rp, self.pipe_parity, index_buf)
                for first, count in draws:
                    rp.draw_indexed(count, 1, first, 0, 0)
                rp.end()
            load = "clear" if i == 0 else "load"
            rp = enc.begin_render_pass(
                color_attachments=[
                    {"view": V["color"], "clear_value": (0, 0, 0, 0), "load_op": load, "store_op": "store"},
                    {"view": V["normal"], "clear_value": (0, 0, 0, 0), "load_op": load, "store_op": "store"},
                    {"view": V["id"], "clear_value": (0, 0, 0, 0), "load_op": load, "store_op": "store"},
                    {"view": zp_view, "clear_value": (0, 0, 0, 0), "load_op": load, "store_op": "store"},
                ],
                depth_stencil_attachment={
                    "view": V["mask_depth"], "depth_clear_value": 1.0, "depth_load_op": load, "depth_store_op": "store",
                },
                timestamp_writes=ts_writes("slice_cap"),
            )
            if draws:
                self._bind(rp, self.pipe_cap, index_buf)
                for first, count in draws:
                    rp.draw_indexed(count, 1, first, 0, 0)
            rp.end()

        # CAPMIX_FS: the winning cut face's depth on the plane becomes the scene depth (1 where nothing was cut)
        rp = enc.begin_render_pass(
            color_attachments=[],
            depth_stencil_attachment={
                "view": V["depth"], "depth_clear_value": 1.0, "depth_load_op": "clear", "depth_store_op": "store",
            },
            timestamp_writes=ts_writes("slice_depth"),
        )
        rp.set_pipeline(self.pipe_depth)
        rp.set_bind_group(0, r._bg_frame0)
        rp.set_bind_group(1, r._post_bgs["cap_depth"])
        rp.draw(3)
        rp.end()
        tris = sum(c for _, d in chunks for _, c in d) // 3
        self.last_stats = {"parts": len(domains), "tris": tris, "chunks": len(chunks),
                           "parity_words": max((c[0] for c in chunks), default=0)}

    def _bind(self, rp, pipe, index_buf):
        r = self.r
        rp.set_pipeline(pipe)
        rp.set_bind_group(0, r._bg_geom[0])
        rp.set_bind_group(1, self.bg)
        rp.set_vertex_buffer(0, r.vbo)
        rp.set_index_buffer(index_buf, "uint32")

    def release(self):
        for attr in ("tab_buf", "parity_buf", "g_ctrl", "g_vis", "g_idx"):
            buf = getattr(self, attr, None)
            if buf is not None:
                try:
                    buf.destroy()
                except Exception:
                    pass
                setattr(self, attr, None)
        self.bg = self.g_bg = None
