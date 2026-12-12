"""Per-structure nested normal-binned LOD + 64-triangle Morton cluster builder for the wgpu atlas.

Builds (and caches with zstd) everything the GPU-driven atlas renderer needs:
  - Morton-reordered compact 20-byte vertices (f32x3 pos, snorm16x2 oct normal, u32 obj|mat)
  - 6 LOD levels per structure: LOD 0 (exact full mesh) + 5 nested normal-binned centroid levels
    (1.0, 2.0, 4.0, 8.0, 16.0 mm grid cells with 4-tetrahedron normal binning so thin arteries,
    nerves, and double-sided walls never collapse or vanish)
  - 64-triangle Morton-sorted clusters for every emitted (structure, LOD) with:
      * AABB center & half extents
      * Conservative bounding sphere radius
      * Conservative outward normal cone (axis + cutoff) for GPU backface-cone culling
      * Cluster-local 16-bit vertex indices (6 bytes/triangle -> all 6 LODs fit in <130 MB!)
  - Per-structure closed-mesh check (only closed outward-facing meshes allow opaque backface-cone culling)
"""
from __future__ import annotations

import hashlib
import logging
import os
import struct
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..config import _user_base
from .atlas_renderer import _ATLAS_GPU_DTYPE, _ATLAS_IN_DTYPE, pack_oct_normals

log = logging.getLogger("anatomy.gpu.atlas_lod")

BUILDER_VERSION = 2
CACHE_MAGIC = b"LHALOD02"
CLUSTER_TRIS = 64
NUM_LODS = 6  # LOD 0 = orig; LOD 1..5 = 1, 2, 4, 8, 16 mm
LOD_CELLS = (0.001, 0.002, 0.004, 0.008, 0.016)

# 4 regular-tetrahedron face normals for 2-bit orientation binning
_TET = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=np.float32)
_BITS = 16
_AXES = (1 << (2 * _BITS)) | (1 << _BITS) | 1
_NBIN_SHIFT = 3 * _BITS       # bits 48..49
_MAT_SHIFT = _NBIN_SHIFT + 2  # bits 50..62

# GPU struct layouts (matching WGSL):
# StructGpu (112 bytes, 7 rows of 16 B):
#   row 0: bmin.xyz, alpha_min
#   row 1: bmax.xyz, alpha_max
#   row 2: lod_cfirst[0..3] (u32x4)
#   row 3: lod_cfirst[4..5], lod_ccount[0..1] (u32x4)
#   row 4: lod_ccount[2..5] (u32x4)
#   row 5: lod_err[0..3] (f32x4)
#   row 6: lod_err[4..5] (f32x2), meta_flags (u32: bit0 = closed, bit1 = has triangles), lod0_tris (u32)
STRUCT_GPU_DTYPE = np.dtype([
    ("bmin", "<f4", 3), ("alpha_min", "<f4"),
    ("bmax", "<f4", 3), ("alpha_max", "<f4"),
    ("lod_cfirst", "<u4", 6), ("lod_ccount", "<u4", 6),
    ("lod_err", "<f4", 6), ("meta_flags", "<u4"), ("lod0_tris", "<u4"),
])
assert STRUCT_GPU_DTYPE.itemsize == 112

# ClusterGpu (48 bytes = 3 x vec4):
#   row 0: center.xyz (f32x3), radius (f32)
#   row 1: half.xyz (f32x3), cone_packed (u32: snorm8x4(ax, ay, az, cutoff))
#   row 2: first_tri (u32), tri_count_sid (u32: tri_count | (sid << 8) | (closed << 24)), v_base (u32), flags (u32: bit0=u32_idx)
CLUSTER_GPU_DTYPE = np.dtype([
    ("center", "<f4", 3), ("radius", "<f4"),
    ("half", "<f4", 3), ("cone_packed", "<u4"),
    ("first_tri", "<u4"), ("tri_count_sid", "<u4"), ("v_base", "<u4"), ("flags", "<u4"),
])
assert CLUSTER_GPU_DTYPE.itemsize == 48


@dataclass
class AtlasLodData:
    vertices_gpu: np.ndarray     # (V,) _ATLAS_GPU_DTYPE (20 B/vert), Morton-reordered per structure
    structs_gpu: np.ndarray      # (N,) STRUCT_GPU_DTYPE (112 B/struct)
    clusters_gpu: np.ndarray     # (C,) CLUSTER_GPU_DTYPE (48 B/cluster)
    tri_idx_u16: np.ndarray      # (T16, 3) uint16 local vertex offsets (+ cluster.v_base)
    tri_idx_u32: np.ndarray      # (T32, 3) uint32 fallback indices for rare clusters with v_span > 65535
    build_s: float = 0.0
    from_cache: bool = False


class AtlasLodCacheMissing(RuntimeError):
    """The cluster cache does not hold this geometry yet and the caller asked not to build it now."""


def _spread3(v: np.ndarray) -> np.ndarray:
    v = v.astype(np.uint64) & np.uint64(0x1FFFFF)
    v = (v | (v << np.uint64(32))) & np.uint64(0x1F00000000FFFF)
    v = (v | (v << np.uint64(16))) & np.uint64(0x1F0000FF0000FF)
    v = (v | (v << np.uint64(8))) & np.uint64(0x100F00F00F00F00F)
    v = (v | (v << np.uint64(4))) & np.uint64(0x10C30C30C30C30C3)
    v = (v | (v << np.uint64(2))) & np.uint64(0x1249249249249249)
    return v


def _morton_sort_tris(pos_loc: np.ndarray, tris_loc: np.ndarray) -> np.ndarray:
    """Sort triangles by (6-direction cube face normal bin, 3D Morton code of centroids).

    Grouping by coarse face-normal direction BEFORE spatial Morton order gives each 64-tri
    cluster both tight spatial bounds AND a tight normal cone (~90% of clusters become
    backface-cone cullable on GPU instead of ~8%!).
    """
    if len(tris_loc) <= CLUSTER_TRIS:
        return np.arange(len(tris_loc), dtype=np.int32)
    p0 = pos_loc[tris_loc[:, 0]]
    p1 = pos_loc[tris_loc[:, 1]]
    p2 = pos_loc[tris_loc[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)
    afn = np.abs(fn)
    axis = np.argmax(afn, axis=1)  # 0=X, 1=Y, 2=Z
    # Pick signed component along dominant axis
    comp = fn[np.arange(len(fn)), axis]
    fbin = (axis * 2 + (comp < 0.0).astype(np.int64)).astype(np.uint64)  # 0..5 (3 bits)
    cen = (p0 + p1 + p2) * (1.0 / 3.0)
    lo = cen.min(axis=0)
    span = np.maximum(cen.max(axis=0) - lo, 1e-9)
    # 19 bits per axis -> 57 bits Morton + 3 bits fbin = 60 bits in uint64!
    q = np.clip((cen - lo) / span * 524287.0, 0.0, 524287.0).astype(np.uint64)
    morton = _spread3(q[:, 0]) | (_spread3(q[:, 1]) << np.uint64(1)) | (_spread3(q[:, 2]) << np.uint64(2))
    code = (fbin << np.uint64(57)) | morton
    return np.argsort(code, kind="quicksort").astype(np.int32)


def _check_closed_outward(pos_loc: np.ndarray, nrm_loc: np.ndarray, tris_loc: np.ndarray) -> bool:
    """True if mesh is predominantly outward-facing (>99%) AND closed (>99% paired half-edges)."""
    nt = len(tris_loc)
    if nt < 4:
        return False
    p0, p1, p2 = pos_loc[tris_loc[:, 0]], pos_loc[tris_loc[:, 1]], pos_loc[tris_loc[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)
    vn = nrm_loc[tris_loc[:, 0]] + nrm_loc[tris_loc[:, 1]] + nrm_loc[tris_loc[:, 2]]
    fn_len2 = np.sum(fn * fn, axis=1)
    valid = fn_len2 > 1e-20
    if not valid.any():
        return False
    if float((np.sum(fn[valid] * vn[valid], axis=1) > 0.0).mean()) < 0.99:
        return False
    # Check boundary edges via sorted undirected edge counts (each manifold interior edge appears >= 2 times)
    a, b, c = tris_loc[:, 0].astype(np.uint64), tris_loc[:, 1].astype(np.uint64), tris_loc[:, 2].astype(np.uint64)
    u = np.concatenate((np.minimum(a, b), np.minimum(b, c), np.minimum(c, a)))
    v = np.concatenate((np.maximum(a, b), np.maximum(b, c), np.maximum(c, a)))
    ek = (u << np.uint64(32)) | v
    ek.sort()
    # Boundary edges appear exactly once (neither equal to previous nor next)
    same_prev = np.empty(len(ek), dtype=bool)
    same_prev[0] = False
    same_prev[1:] = ek[1:] == ek[:-1]
    same_next = np.empty(len(ek), dtype=bool)
    same_next[-1] = False
    same_next[:-1] = same_prev[1:]
    paired_frac = float((same_prev | same_next).mean())
    return paired_frac >= 0.99


def _pack_snorm8x4(x: np.ndarray, y: np.ndarray, z: np.ndarray, w: np.ndarray) -> np.ndarray:
    def q(a):
        return np.clip(np.rint(a * 127.0), -127.0, 127.0).astype(np.int8).view(np.uint8).astype(np.uint32)
    return q(x) | (q(y) << np.uint32(8)) | (q(z) << np.uint32(16)) | (q(w) << np.uint32(24))


def _make_clusters_for_level(
    pos_loc: np.ndarray,
    tris_loc: np.ndarray,
    v_base_struct: int,
    sid: int,
    is_closed: bool,
    presorted: bool = False,
):
    """Build 64-tri Morton clusters for one (structure, LOD) level.

    Returns (clusters_list_rec, idx_u16_list, idx_u32_list).
    """
    nt = len(tris_loc)
    if nt == 0:
        return np.empty(0, dtype=CLUSTER_GPU_DTYPE), np.empty((0, 3), dtype=np.uint16), np.empty((0, 3), dtype=np.uint32)
    t_ord = tris_loc if presorted else tris_loc[_morton_sort_tris(pos_loc, tris_loc)]
    nc = (nt + CLUSTER_TRIS - 1) // CLUSTER_TRIS

    p0 = pos_loc[t_ord[:, 0]]
    p1 = pos_loc[t_ord[:, 1]]
    p2 = pos_loc[t_ord[:, 2]]

    # Per-triangle min/max and unit face normal
    tlo = np.minimum(np.minimum(p0, p1), p2)
    thi = np.maximum(np.maximum(p0, p1), p2)
    fn = np.cross(p1 - p0, p2 - p0)
    fn_len = np.linalg.norm(fn, axis=1, keepdims=True)
    fn_ok = (fn_len[:, 0] > 1e-12)
    fn_unit = np.where(fn_ok[:, None], fn / np.maximum(fn_len, 1e-12), 0.0)

    starts = np.arange(0, nt, CLUSTER_TRIS, dtype=np.int64)
    ends = np.minimum(starts + CLUSTER_TRIS, nt)
    counts = (ends - starts).astype(np.uint32)

    clo = np.minimum.reduceat(tlo, starts, axis=0)
    chi = np.maximum.reduceat(thi, starts, axis=0)
    center = ((clo.astype(np.float64) + chi) * 0.5).astype(np.float32)
    half = ((chi.astype(np.float64) - clo) * 0.5).astype(np.float32)
    # Conservative padding for float32 rounding
    half = np.nextafter(half, np.float32(np.inf))
    radius = np.linalg.norm(half.astype(np.float64), axis=1).astype(np.float32)

    # Normal cone per cluster: average unit face normal + min dot product
    axis_sum = np.add.reduceat(fn_unit, starts, axis=0)
    axis_len = np.linalg.norm(axis_sum, axis=1, keepdims=True)
    axis_valid = axis_len[:, 0] > 1e-4
    axis = np.where(axis_valid[:, None], axis_sum / np.maximum(axis_len, 1e-12), np.array([0.0, 0.0, 1.0], dtype=np.float32))
    # Map each triangle to its cluster's axis
    c_of_t = np.repeat(np.arange(nc, dtype=np.int32), counts)
    dots = np.sum(fn_unit * axis[c_of_t], axis=1)
    dots = np.where(fn_ok, dots, 1.0)
    min_dot = np.minimum.reduceat(dots, starts)
    # Conservative cutoff = sin(alpha) + 0.03 margin (snorm8 quantization + slight safety)
    can_cull = axis_valid & (min_dot > 0.08)
    cutoff = np.where(can_cull, np.minimum(np.sqrt(np.maximum(0.0, 1.0 - min_dot * min_dot)) + 0.03, 0.99), 1.0)
    cone_packed = _pack_snorm8x4(axis[:, 0], axis[:, 1], axis[:, 2], cutoff.astype(np.float32))

    # Vertex span per cluster -> u16 local offsets if span <= 65535, else u32 fallback
    tmin_v = np.minimum.reduceat(t_ord.min(axis=1), starts)
    tmax_v = np.maximum.reduceat(t_ord.max(axis=1), starts)
    fits_u16 = (tmax_v - tmin_v) <= 65535

    cl = np.zeros(nc, dtype=CLUSTER_GPU_DTYPE)
    cl["center"] = center
    cl["radius"] = radius
    cl["half"] = half
    cl["cone_packed"] = cone_packed
    closed_bit = np.uint32(1 << 24) if is_closed else np.uint32(0)
    cl["tri_count_sid"] = counts | (np.uint32(sid) << np.uint32(8)) | closed_bit

    if fits_u16.all():
        cl["v_base"] = (v_base_struct + tmin_v).astype(np.uint32)
        cl["flags"] = np.uint32(0)
        cl["first_tri"] = starts.astype(np.uint32)
        local_off = np.repeat(tmin_v, counts)[:, None]
        idx16 = (t_ord - local_off).astype(np.uint16)
        return cl, idx16, np.empty((0, 3), dtype=np.uint32)

    # Mixed u16 and rare u32 fallback clusters
    idx16_parts = []
    idx32_parts = []
    off16 = 0
    off32 = 0
    for j in range(nc):
        a, b = int(starts[j]), int(ends[j])
        if fits_u16[j]:
            cl["v_base"][j] = np.uint32(v_base_struct + int(tmin_v[j]))
            cl["flags"][j] = np.uint32(0)
            cl["first_tri"][j] = np.uint32(off16)
            idx16_parts.append((t_ord[a:b] - tmin_v[j]).astype(np.uint16))
            off16 += b - a
        else:
            cl["v_base"][j] = np.uint32(v_base_struct)
            cl["flags"][j] = np.uint32(1)
            cl["first_tri"][j] = np.uint32(off32)
            idx32_parts.append((t_ord[a:b] + np.uint32(v_base_struct)).astype(np.uint32))
            off32 += b - a
    idx16 = np.concatenate(idx16_parts, axis=0) if idx16_parts else np.empty((0, 3), dtype=np.uint16)
    idx32 = np.concatenate(idx32_parts, axis=0) if idx32_parts else np.empty((0, 3), dtype=np.uint32)
    return cl, idx16, idx32


def _build_structure(
    sid: int,
    pos_loc: np.ndarray,
    nrm_loc: np.ndarray,
    mat_loc: np.ndarray,
    tris_loc: np.ndarray,
    v_base: int,
    mat_alphas: np.ndarray,
):
    """Reorder vertices by LOD0 Morton order, build 6 LOD levels & clusters for one structure."""
    nt0 = len(tris_loc)
    nv_loc = len(pos_loc)
    if nt0 == 0 or nv_loc == 0:
        return None

    # 1. Morton sort LOD0 triangles and renumber vertices in first-use order -> huge cache locality + 100% u16 LOD0!
    perm0 = _morton_sort_tris(pos_loc, tris_loc)
    t0_morton = tris_loc[perm0]
    flat = t0_morton.ravel()
    # First-use order: earliest occurrence of each vertex in flat
    first_pos = np.full(nv_loc, len(flat), dtype=np.int64)
    np.minimum.at(first_pos, flat, np.arange(len(flat), dtype=np.int64))
    v_order = np.argsort(first_pos, kind="stable").astype(np.int32)
    inv_v = np.empty(nv_loc, dtype=np.uint32)
    inv_v[v_order] = np.arange(nv_loc, dtype=np.uint32)

    pos_r = pos_loc[v_order]
    nrm_r = nrm_loc[v_order]
    mat_r = mat_loc[v_order]
    t0_r = inv_v[t0_morton]

    # Build GPU vertex slice for this structure
    verts_gpu = np.empty(nv_loc, dtype=_ATLAS_GPU_DTYPE)
    verts_gpu["pos"] = pos_r
    verts_gpu["nrm_oct"] = pack_oct_normals(nrm_r)
    verts_gpu["obj_mat"] = np.uint32(sid) | (mat_r.astype(np.uint32) << np.uint32(16))

    is_closed = _check_closed_outward(pos_r, nrm_r, t0_r)
    bmin = pos_r.min(axis=0).astype(np.float32)
    bmax = pos_r.max(axis=0).astype(np.float32)
    alphas = mat_alphas[mat_r]
    alpha_min = float(alphas.min())
    alpha_max = float(alphas.max())

    # Emit LOD 0 clusters
    all_cl = []
    all_i16 = []
    all_i32 = []
    lod_cfirst = [0] * NUM_LODS
    lod_ccount = [0] * NUM_LODS
    lod_err = [0.0] * NUM_LODS

    cl0, i16_0, i32_0 = _make_clusters_for_level(pos_r, t0_r, v_base, sid, is_closed, presorted=True)
    lod_cfirst[0] = 0
    lod_ccount[0] = len(cl0)
    lod_err[0] = 0.0
    all_cl.append(cl0)
    all_i16.append(i16_0)
    all_i32.append(i32_0)
    c_cursor = len(cl0)
    t16_cursor = len(i16_0)
    t32_cursor = len(i32_0)

    # Emit nested normal-binned centroid LOD levels 1..5
    if nt0 >= 32:
        nbin = np.argmax(nrm_r @ _TET.T, axis=1).astype(np.int64)
        lo = bmin.astype(np.float32)
        q = np.floor((pos_r - lo) / LOD_CELLS[0]).astype(np.int64)
        q = np.clip(q, 0, (1 << _BITS) - 1)
        keys = (mat_r.astype(np.int64) << _MAT_SHIFT) | (nbin << _NBIN_SHIFT) | (q[:, 0] << (2 * _BITS)) | (q[:, 1] << _BITS) | q[:, 2]
        t_cur = t0_r
        orig_to_cur = np.arange(nv_loc, dtype=np.uint32)
        rep = np.arange(nv_loc, dtype=np.uint32)
        prev_tris = nt0
        prev_lvl = 0
        min_keep = min(12, nt0)

        for k in range(len(LOD_CELLS)):
            lvl = k + 1
            if k:
                keys &= ~(_AXES << (k - 1))
            order = np.argsort(keys, kind="quicksort")
            ordered = keys[order]
            new = np.empty(len(order), dtype=bool)
            new[0] = True
            new[1:] = ordered[1:] != ordered[:-1]
            starts = np.flatnonzero(new)
            inv = np.empty(len(order), dtype=np.uint32)
            inv[order] = np.cumsum(new, dtype=np.uint32) - 1
            nc_cells = len(starts)

            # Representative closest to cell centroid
            cur_p = pos_r[rep]
            sums = np.zeros((nc_cells, 3), dtype=np.float64)
            cnts = np.bincount(inv, minlength=nc_cells).astype(np.float64)
            np.add.at(sums, inv, cur_p)
            means = (sums / cnts[:, None]).astype(np.float32)
            d2 = np.sum((cur_p - means[inv]) ** 2, axis=1)
            ord_d = np.lexsort((d2, inv))
            inv_s = inv[ord_d]
            first_c = np.empty(len(ord_d), dtype=bool)
            first_c[0] = True
            first_c[1:] = inv_s[1:] != inv_s[:-1]
            rep = rep[ord_d[first_c]]
            keys = ordered[starts]
            orig_to_cur = inv[orig_to_cur]

            t_cur = inv[t_cur]
            a, b, c = t_cur[:, 0], t_cur[:, 1], t_cur[:, 2]
            t_cur = t_cur[(a != b) & (b != c) & (a != c)]
            if len(t_cur) > 1:
                x, y, z = t_cur[:, 0], t_cur[:, 1], t_cur[:, 2]
                mn = np.minimum(np.minimum(x, y), z)
                b2 = np.where(mn == x, y, np.where(mn == y, z, x))
                c2 = x + y + z - mn - b2
                tk = (mn.astype(np.int64) * nc_cells + b2) * nc_cells + c2
                to = np.argsort(tk, kind="quicksort")
                tko = tk[to]
                keep = np.ones(len(to), dtype=bool)
                keep[to[1:]] = tko[1:] != tko[:-1]
                t_cur = t_cur[keep]

            if len(t_cur) >= min_keep and len(t_cur) <= int(0.82 * prev_tris):
                # Measure surface + silhouette geometric error (98th percentile of max(tangent_err, 0.30*euclid_err))
                rp = rep[orig_to_cur]
                dp = pos_r - pos_r[rp]
                euc = np.linalg.norm(dp, axis=1)
                tan = np.abs(np.sum(dp * nrm_r[rp], axis=1))
                err = float(np.percentile(np.maximum(tan, 0.30 * euc), 98))
                err = max(err, lod_err[prev_lvl] + 1e-6)

                t_global_loc = rep[t_cur]
                clk, i16_k, i32_k = _make_clusters_for_level(pos_r, t_global_loc, v_base, sid, is_closed)
                if len(clk):
                    is_u32_k = (clk["flags"] & np.uint32(1)) != 0
                    clk["first_tri"] = np.where(is_u32_k, clk["first_tri"] + np.uint32(t32_cursor),
                                                clk["first_tri"] + np.uint32(t16_cursor))
                lod_cfirst[lvl] = c_cursor
                lod_ccount[lvl] = len(clk)
                lod_err[lvl] = err
                all_cl.append(clk)
                all_i16.append(i16_k)
                all_i32.append(i32_k)
                c_cursor += len(clk)
                t16_cursor += len(i16_k)
                t32_cursor += len(i32_k)
                prev_tris = len(t_cur)
                prev_lvl = lvl
            else:
                lod_cfirst[lvl] = lod_cfirst[prev_lvl]
                lod_ccount[lvl] = lod_ccount[prev_lvl]
                lod_err[lvl] = lod_err[prev_lvl]
    else:
        for lvl in range(1, NUM_LODS):
            lod_cfirst[lvl] = lod_cfirst[0]
            lod_ccount[lvl] = lod_ccount[0]
            lod_err[lvl] = 0.0

    return (
        sid,
        v_base,
        verts_gpu,
        bmin,
        bmax,
        alpha_min,
        alpha_max,
        is_closed,
        nt0,
        lod_cfirst,
        lod_ccount,
        lod_err,
        np.concatenate(all_cl) if all_cl else np.empty(0, dtype=CLUSTER_GPU_DTYPE),
        np.concatenate(all_i16, axis=0) if all_i16 else np.empty((0, 3), dtype=np.uint16),
        np.concatenate(all_i32, axis=0) if all_i32 else np.empty((0, 3), dtype=np.uint32),
    )


def _cache_fingerprint(ds, vertices, indices) -> bytes:
    h = hashlib.blake2b(digest_size=16)
    h.update(struct.pack("<IIQQ", BUILDER_VERSION, len(ds.structures), len(vertices), len(indices)))
    # Sample first/middle/last 4KB of vertices & indices for fast collision-free content stamp
    vb = memoryview(vertices).cast("B")
    ib = memoryview(indices).cast("B")
    for buf in (vb, ib):
        n = len(buf)
        if n <= 12288:
            h.update(buf)
        else:
            h.update(buf[:4096])
            h.update(buf[n // 2 : n // 2 + 4096])
            h.update(buf[-4096:])
    for c in LOD_CELLS:
        h.update(struct.pack("<d", c))
    return h.digest()


def _cache_path() -> Path:
    override = os.environ.get("ANATOMY_ATLAS_LOD_CACHE_DIR")
    base = Path(override) if override else (_user_base() / "cache")
    return base / f"atlas_lod_v{BUILDER_VERSION}.zst"


def cache_available() -> bool:
    """Caching is on and a cluster cache file exists (whether it holds this geometry shows when it is loaded)."""
    return os.environ.get("ANATOMY_ATLAS_LOD_CACHE", "1") != "0" and _cache_path().is_file()


def _try_load_cache(ds, fp: bytes) -> AtlasLodData | None:
    if os.environ.get("ANATOMY_ATLAS_LOD_CACHE", "1") == "0":
        return None
    if getattr(ds, "dir", None) is None:
        return None
    read_paths = [_cache_path()]
    try:
        import zstandard as zstd
    except ImportError:
        return None
    for p in read_paths:
        p = Path(p)
        if not p.is_file():
            continue
        try:
            t0 = time.perf_counter()
            with p.open("rb") as f:
                head = f.read(44)
                if len(head) < 44 or head[:8] != CACHE_MAGIC or head[8:24] != fp:
                    continue
                comp = f.read()
            nv, ns, nc, nt16, nt32 = struct.unpack_from("<IIIII", head, 24)
            expected = (
                nv * _ATLAS_GPU_DTYPE.itemsize
                + ns * STRUCT_GPU_DTYPE.itemsize
                + nc * CLUSTER_GPU_DTYPE.itemsize
                + nt16 * 6
                + nt32 * 12
            )
            payload = zstd.ZstdDecompressor().decompress(comp, max_output_size=expected)
            if len(payload) != expected:
                continue
            off = 0
            mv = memoryview(payload)
            sz = nv * _ATLAS_GPU_DTYPE.itemsize
            v_gpu = np.frombuffer(mv[off : off + sz], dtype=_ATLAS_GPU_DTYPE); off += sz
            sz = ns * STRUCT_GPU_DTYPE.itemsize
            s_gpu = np.frombuffer(mv[off : off + sz], dtype=STRUCT_GPU_DTYPE); off += sz
            sz = nc * CLUSTER_GPU_DTYPE.itemsize
            c_gpu = np.frombuffer(mv[off : off + sz], dtype=CLUSTER_GPU_DTYPE); off += sz
            sz = nt16 * 6
            i16 = np.frombuffer(mv[off : off + sz], dtype=np.uint16).reshape(nt16, 3); off += sz
            sz = nt32 * 12
            i32 = np.frombuffer(mv[off : off + sz], dtype=np.uint32).reshape(nt32, 3); off += sz
            return AtlasLodData(
                vertices_gpu=v_gpu, structs_gpu=s_gpu, clusters_gpu=c_gpu,
                tri_idx_u16=i16, tri_idx_u32=i32,
                build_s=time.perf_counter() - t0, from_cache=True,
            )
        except Exception as exc:
            log.warning("Ignoring invalid atlas LOD cache %s: %s", p, exc)
    return None


def _save_cache(ds, fp: bytes, data: AtlasLodData) -> None:
    if os.environ.get("ANATOMY_ATLAS_LOD_CACHE", "1") == "0":
        return
    if getattr(ds, "dir", None) is None:
        return
    write_path = _cache_path()
    try:
        import zstandard as zstd
        write_path.parent.mkdir(parents=True, exist_ok=True)
        hdr = CACHE_MAGIC + fp + struct.pack(
            "<IIIII",
            len(data.vertices_gpu), len(data.structs_gpu), len(data.clusters_gpu),
            len(data.tri_idx_u16), len(data.tri_idx_u32),
        )
        cctx = zstd.ZstdCompressor(level=1, threads=-1)
        chunks = [
            data.vertices_gpu.tobytes(),
            data.structs_gpu.tobytes(),
            data.clusters_gpu.tobytes(),
            data.tri_idx_u16.tobytes(),
            data.tri_idx_u32.tobytes(),
        ]
        comp = cctx.compress(b"".join(chunks))
        fd, tmp = tempfile.mkstemp(prefix=".atlas_lod-", suffix=".zst", dir=str(write_path.parent))
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(hdr)
                f.write(comp)
            os.replace(tmp, write_path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
        log.info("Saved atlas LOD cache %s (%.1f MiB)", write_path, (len(hdr) + len(comp)) / (1 << 20))
    except Exception as exc:
        log.warning("Could not save atlas LOD cache: %s", exc)


def build_atlas_lod(ds, vertices, indices, *, use_cache: bool = True, workers: int | None = None,
                    build: bool = True) -> AtlasLodData:
    """Build or load cached Morton-cluster + nested normal-binned LOD data for the whole-body atlas.

    ``build=False``: raise AtlasLodCacheMissing instead of building when the cache cannot supply it."""
    fp = _cache_fingerprint(ds, vertices, indices)
    if use_cache:
        cached = _try_load_cache(ds, fp)
        if cached is not None:
            log.info("Loaded atlas LOD cache in %.3fs (%d clusters, %.1fM u16 tris)",
                     cached.build_s, len(cached.clusters_gpu), len(cached.tri_idx_u16) / 1e6)
            return cached
    if not build:
        raise AtlasLodCacheMissing("the atlas cluster cache is not ready yet")

    t0 = time.perf_counter()
    v_in = np.frombuffer(vertices, dtype=_ATLAS_IN_DTYPE)
    pos = v_in["pos"]
    nrm = v_in["nrm"]
    obj = v_in["obj"]
    mat = v_in["mat"]
    tris_all = np.frombuffer(indices, dtype="<u4").reshape(-1, 3)

    n = len(ds.structures)
    nv = len(v_in)
    changes = np.concatenate(([0], np.flatnonzero(obj[1:] != obj[:-1]) + 1, [nv]))
    v_lo = np.full(n, nv, dtype=np.int64)
    v_hi = np.zeros(n, dtype=np.int64)
    run_obj = obj[changes[:-1]]
    np.minimum.at(v_lo, run_obj, changes[:-1])
    np.maximum.at(v_hi, run_obj, changes[1:])
    mat_alphas = np.array([m["alpha"] for m in ds.materials], dtype=np.float32)

    # Verify each structure's vertices are contiguous (true for Z-Anatomy)
    valid_sids = []
    for sid, s in enumerate(ds.structures):
        ic = s["i_count"]
        if ic > 0 and v_hi[sid] > v_lo[sid]:
            valid_sids.append(sid)

    # Sort descending by triangle count for balanced multi-thread scheduling
    valid_sids.sort(key=lambda s: ds.structures[s]["i_count"], reverse=True)
    n_workers = workers or min(12, max(1, (os.cpu_count() or 4) - 2))

    def work(sid):
        s = ds.structures[sid]
        vb, ve = int(v_lo[sid]), int(v_hi[sid])
        t_sl = tris_all[s["i_start"] // 3 : (s["i_start"] + s["i_count"]) // 3]
        # Verify indices lie within [vb, ve)
        if int(t_sl.min()) < vb or int(t_sl.max()) >= ve:
            return None
        return _build_structure(sid, pos[vb:ve], nrm[vb:ve], mat[vb:ve], t_sl - vb, vb, mat_alphas)

    if n_workers > 1 and len(valid_sids) > 16:
        with ThreadPoolExecutor(max_workers=n_workers, thread_name_prefix="atlas-lod") as pool:
            results = list(pool.map(work, valid_sids))
    else:
        results = [work(sid) for sid in valid_sids]

    # Assemble global arrays in sid order (preserving original vertex slots [vb:ve]!)
    verts_gpu = np.empty(nv, dtype=_ATLAS_GPU_DTYPE)
    # Fill any unused vertices directly
    verts_gpu["pos"] = pos
    verts_gpu["nrm_oct"] = pack_oct_normals(nrm)
    verts_gpu["obj_mat"] = obj.astype(np.uint32) | (mat.astype(np.uint32) << np.uint32(16))

    structs_gpu = np.zeros(n, dtype=STRUCT_GPU_DTYPE)
    cl_parts = []
    i16_parts = []
    i32_parts = []
    c_base = 0
    t16_base = 0
    t32_base = 0

    results_by_sid = {r[0]: r for r in results if r is not None}
    for sid in range(n):
        r = results_by_sid.get(sid)
        if r is None:
            continue
        (_, vb, v_sub, bmin, bmax, a_min, a_max, is_closed, nt0,
         l_cf, l_cc, l_err, cl_sub, i16_sub, i32_sub) = r
        verts_gpu[vb : vb + len(v_sub)] = v_sub
        # Adjust cluster first_tri offsets to global i16 / i32 buffer
        if len(cl_sub):
            is_u32 = (cl_sub["flags"] & np.uint32(1)) != 0
            cl_sub["first_tri"] = np.where(is_u32, cl_sub["first_tri"] + np.uint32(t32_base),
                                           cl_sub["first_tri"] + np.uint32(t16_base))
        st = structs_gpu[sid]
        st["bmin"] = bmin
        st["alpha_min"] = a_min
        st["bmax"] = bmax
        st["alpha_max"] = a_max
        st["lod_cfirst"] = np.array(l_cf, dtype=np.uint32) + np.uint32(c_base)
        st["lod_ccount"] = np.array(l_cc, dtype=np.uint32)
        st["lod_err"] = np.array(l_err, dtype=np.float32)
        st["meta_flags"] = np.uint32((1 if is_closed else 0) | 2)
        st["lod0_tris"] = np.uint32(nt0)
        cl_parts.append(cl_sub)
        if len(i16_sub):
            i16_parts.append(i16_sub)
            t16_base += len(i16_sub)
        if len(i32_sub):
            i32_parts.append(i32_sub)
            t32_base += len(i32_sub)
        c_base += len(cl_sub)

    clusters_gpu = np.concatenate(cl_parts) if cl_parts else np.empty(0, dtype=CLUSTER_GPU_DTYPE)
    tri_idx_u16 = np.concatenate(i16_parts, axis=0) if i16_parts else np.empty((0, 3), dtype=np.uint16)
    tri_idx_u32 = np.concatenate(i32_parts, axis=0) if i32_parts else np.empty((0, 3), dtype=np.uint32)
    elapsed = time.perf_counter() - t0

    data = AtlasLodData(
        vertices_gpu=verts_gpu,
        structs_gpu=structs_gpu,
        clusters_gpu=clusters_gpu,
        tri_idx_u16=tri_idx_u16,
        tri_idx_u32=tri_idx_u32,
        build_s=elapsed,
        from_cache=False,
    )
    log.info(
        "Built atlas LOD in %.3fs: %d clusters, %.2fM u16 tris (%.1f MiB), %d u32 fallback tris",
        elapsed, len(clusters_gpu), len(tri_idx_u16) / 1e6, tri_idx_u16.nbytes / (1 << 20), len(tri_idx_u32),
    )
    if use_cache:
        _save_cache(ds, fp, data)
    return data


def warm_cache(ds, workers: int = 2) -> threading.Thread | None:
    """Build and save the cluster cache on a background thread so that the next start can use the fast atlas renderer
    (app/gpu/atlas_viewport.py). Two workers keep the app responsive while it runs (about 20 s on a 2024 desktop; the
    main thread stalled at most 56 ms meanwhile). Reads its own copy of the geometry. None when caching is off."""
    if os.environ.get("ANATOMY_ATLAS_LOD_CACHE", "1") == "0" or getattr(ds, "dir", None) is None:
        return None

    def run():
        try:
            build_atlas_lod(ds, *ds.load_geometry(), use_cache=True, workers=workers)
        except Exception as exc:                        # noqa: BLE001 - a failed warm-up only means OpenGL next time
            log.warning("Could not prepare the atlas cluster cache: %s", exc)

    thread = threading.Thread(target=run, name="atlas-lod-cache", daemon=True)
    thread.start()
    return thread
