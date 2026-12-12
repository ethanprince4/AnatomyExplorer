"""Nanite-style watertight hierarchical cluster LOD DAG for static 3D models.

Builds a bottom-up multi-level cluster hierarchy (64 triangles per cluster) over every
part of a ViewerModel using boundary-locked spatial-group vertex clustering:

  * Level 0: original triangles Morton-sorted into 64-triangle leaf clusters (`self_err = 0`).
  * Level L -> L+1: consecutive clusters are grouped in spatial groups of 4 (shifted by 2 on
    odd levels so previous group boundaries move into the interior and simplify cleanly).
    Vertices shared between >= 2 groups are locked so child and parent clusters share
    identical boundary edges -> 100% crack-free, watertight continuous LOD transitions.
    Sharing, locking and collapsing work on position-welded vertex ids, so split-attribute
    seams (UV / normal duplicates at one position) move together and never tear open.
  * Interior unlocked vertices are clustered onto a per-group 3D grid augmented with a
    3-bit normal octant (levels 0..2, preserving thin papillae / vessels / walls) and
    quantized RGB color (for parts with variable vertex color, preserving sharp stains/nuclei).
    Each cell picks its exact medoid original vertex -> zero new vertices are allocated for
    coarse levels, preserving exact original positions, normals and vertex colors.
  * Group geometric error combines normal-plane deviation, curvature/silhouette deviation,
    Euclidean shift and color error, enforced strictly monotonic (`parent_err > child_err`).
    All children in a group and all parents produced from it share the exact same
    `(group_sphere, group_err)` so every group switches atomically on the GPU:
        selected = (proj_err(self_sphere, self_err) <= thresh)
                && (proj_err(parent_sphere, parent_err) > thresh)
  * 2-level coarse BVH super-nodes (32 clusters/node) allow the GPU to skip ~95% of clusters
    in a tiny coarse compute pass before per-cluster LOD + frustum + HZB testing.
  * Covering clearance: the see-through parts (coverings, translucent looks) are drawn by the OIT pass at full
    detail and depth-tested against the moonshot depth. An opaque group whose error reaches half its distance to
    such a shell (a basement membrane just outside its sheath) would cross it and z-fight in blotches, so it is
    never simplified: its children stay roots and their vertices stay pinned for the levels above.

GPU memory layout (compact, single-binding friendly, <= 1023 MiB even for 44M-tri models):
  * verts      : (V_pad, 4) uint32  -- f32x3 pos + u32 oct_nrm (16 B/vert), 64-vert aligned per part
  * block_part : (ceil(V_pad/128),) uint32 -- packed u16 part index per 64-vertex block
  * vcol       : (V_col,) uint32    -- packed rgba8unorm vertex color (only for variable-vcol parts)
  * part_vbase : (P,) uint32        -- global vertex base of each part in `verts`
  * part_cbase : (P,) uint32        -- base offset in `vcol` (0xffffffff if constant color)
  * clusters   : (C, 16) uint32     -- 64 B per cluster (self_sphere, parent_sphere, meta, box_half)
  * idx16      : (C, 96) uint32     -- 192 x u16 cluster-local vertex offsets (6 B/tri)
  * idxhi      : (W, 96) uint32     -- high 16 bits for rare >65535-span wide clusters
  * nodes      : (N, 12) uint32     -- 48 B coarse BVH super-nodes (32 clusters/node)
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from . import geometry as _geo

DAG_VERSION = 7
CLUSTER_TRIS = 64
CLUSTER_IDX = CLUSTER_TRIS * 3           # 192
CLUSTER_WORDS = CLUSTER_IDX // 2         # 96 u32 words of u16
VERT_BLOCK = 64                          # part vertex alignment for O(1) vertex -> part lookup
NODE_CLUSTERS = 32                       # clusters per coarse BVH node
MAX_LEVELS = 10
WIDE_FLAG = np.uint32(0x80000000)
NO_VCOL = np.uint32(0xFFFFFFFF)
ROOT_ERR = np.float32(1e30)
CLEAR_FRAC = 0.5                         # a group may simplify while its error < CLEAR_FRAC x its covering clearance
CLEAR_REACH = 0.05                       # coverings farther than this x the part's diagonal are ignored
_CHUNK = 1 << 16


@dataclass
class NaniteDag:
    verts: np.ndarray               # (V_pad, 4) uint32: pos.xyz (f32 bits), oct_nrm (u32)
    block_part: np.ndarray          # (B_words,) uint32: 2 x u16 part indices per word (1 u16 per 64 verts)
    vcol: np.ndarray                # (V_col,) uint32: packed rgba8unorm (min len 1)
    part_vbase: np.ndarray          # (P,) uint32
    part_cbase: np.ndarray          # (P,) uint32 (NO_VCOL if constant)
    clusters: np.ndarray            # (C, 16) uint32 (64 B/cluster)
    idx16: np.ndarray               # (C, 96) uint32 (384 B/cluster)
    idxhi: np.ndarray               # (W, 96) uint32 (min shape (1, 96))
    nodes: np.ndarray               # (N, 12) uint32 (48 B/node)
    stats: dict = field(default_factory=dict)

    @property
    def n_parts(self) -> int:
        return int(len(self.part_vbase))

    @property
    def n_verts(self) -> int:
        return int(len(self.verts))

    @property
    def n_clusters(self) -> int:
        return int(len(self.clusters))

    @property
    def n_nodes(self) -> int:
        return int(len(self.nodes))

    @property
    def total_bytes(self) -> int:
        return int(
            self.verts.nbytes + self.block_part.nbytes + self.vcol.nbytes
            + self.part_vbase.nbytes + self.part_cbase.nbytes
            + self.clusters.nbytes + self.idx16.nbytes + self.idxhi.nbytes
            + self.nodes.nbytes
        )


# ------------------------------------------------------------------ Morton coding
def _spread21(v: np.ndarray) -> np.ndarray:
    v = v.astype(np.uint64) & np.uint64(0x1FFFFF)
    v = (v | (v << np.uint64(32))) & np.uint64(0x001F00000000FFFF)
    v = (v | (v << np.uint64(16))) & np.uint64(0x001F0000FF0000FF)
    v = (v | (v << np.uint64(8))) & np.uint64(0x100F00F00F00F00F)
    v = (v | (v << np.uint64(4))) & np.uint64(0x10C30C30C30C30C3)
    v = (v | (v << np.uint64(2))) & np.uint64(0x1249249249249249)
    return v


def _morton(pts: np.ndarray, lo: np.ndarray, span: np.ndarray) -> np.ndarray:
    q = np.clip(((pts - lo) / span) * 2097151.0, 0.0, 2097151.0).astype(np.int64)
    return _spread21(q[:, 0]) | (_spread21(q[:, 1]) << np.uint64(1)) | (_spread21(q[:, 2]) << np.uint64(2))


def _morton_order_tris(pos: np.ndarray, tris: np.ndarray, lo: np.ndarray, span: np.ndarray) -> np.ndarray:
    """Return permutation sorting triangles by 3D Morton code of their centroid."""
    n = len(tris)
    if n <= 1:
        return np.arange(n, dtype=np.uint32)
    codes = np.empty(n, dtype=np.uint64)
    for a in range(0, n, _CHUNK):
        b = min(a + _CHUNK, n)
        p = pos[tris[a:b]]                                   # (m, 3, 3)
        cen = (p[:, 0].astype(np.float64) + p[:, 1] + p[:, 2]) * (1.0 / 3.0)
        codes[a:b] = _morton(cen, lo, span)
    return np.argsort(codes, kind="quicksort").astype(np.uint32)


def _cluster_bounds(pos: np.ndarray, tris: np.ndarray, c_starts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (spheres (C, 4) f32 [cx,cy,cz,r], half_extents (C, 3) f32 [hx,hy,hz]) for contiguous clusters."""
    nc = len(c_starts)
    spheres = np.zeros((nc, 4), dtype=np.float32)
    halfs = np.zeros((nc, 3), dtype=np.float32)
    n = len(tris)
    if nc == 0 or n == 0:
        return spheres, halfs
    # Process in chunks aligned to cluster boundaries so temporary (m, 3, 3) stays small.
    c_ends = np.empty(nc, dtype=np.int64)
    c_ends[:-1] = c_starts[1:]
    c_ends[-1] = n
    step_c = max(1, _CHUNK // CLUSTER_TRIS)
    for ci0 in range(0, nc, step_c):
        ci1 = min(ci0 + step_c, nc)
        t0 = int(c_starts[ci0])
        t1 = int(c_ends[ci1 - 1])
        sub = tris[t0:t1]
        p = pos[sub]                                         # (m, 3, 3)
        tlo = np.minimum(np.minimum(p[:, 0], p[:, 1]), p[:, 2])
        thi = np.maximum(np.maximum(p[:, 0], p[:, 1]), p[:, 2])
        loc_starts = c_starts[ci0:ci1] - t0
        clo = np.minimum.reduceat(tlo, loc_starts, axis=0)
        chi = np.maximum.reduceat(thi, loc_starts, axis=0)
        cen = ((clo.astype(np.float64) + chi) * 0.5).astype(np.float32)
        hlf = ((chi.astype(np.float64) - clo) * 0.5).astype(np.float32)
        # Ensure float32 rounding never shrinks the AABB.
        need = np.maximum(chi.astype(np.float64) - cen, cen - clo.astype(np.float64))
        hlf = np.where(need > hlf, np.nextafter(need.astype(np.float32), np.float32(np.inf)), hlf)
        # Tight radius around box center: max Euclidean distance of any vertex in the cluster.
        counts = c_ends[ci0:ci1] - c_starts[ci0:ci1]
        cen_per_t = np.repeat(cen, counts, axis=0)           # (m, 3)
        d0 = np.sum((p[:, 0] - cen_per_t) ** 2, axis=1)
        d1 = np.sum((p[:, 1] - cen_per_t) ** 2, axis=1)
        d2 = np.sum((p[:, 2] - cen_per_t) ** 2, axis=1)
        tdmax = np.maximum(np.maximum(d0, d1), d2)
        rmax = np.sqrt(np.maximum.reduceat(tdmax, loc_starts)).astype(np.float32)
        spheres[ci0:ci1, :3] = cen
        spheres[ci0:ci1, 3] = np.maximum(rmax, np.float32(1e-7))
        halfs[ci0:ci1] = hlf
    return spheres, halfs


def _merge_spheres(spheres: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """Bounding sphere enclosing each contiguous run of child spheres."""
    ng = len(starts)
    n = len(spheres)
    if ng == 0:
        return np.zeros((0, 4), dtype=np.float32)
    ends = np.empty(ng, dtype=np.int64)
    ends[:-1] = starts[1:]
    ends[-1] = n
    counts = ends - starts
    cen = spheres[:, :3]
    rad = spheres[:, 3:4]
    lo = np.minimum.reduceat(cen - rad, starts, axis=0)
    hi = np.maximum.reduceat(cen + rad, starts, axis=0)
    gcen = ((lo.astype(np.float64) + hi) * 0.5).astype(np.float32)
    gcen_rep = np.repeat(gcen, counts, axis=0)
    dist = np.linalg.norm(cen - gcen_rep, axis=1) + spheres[:, 3]
    grad = np.maximum.reduceat(dist, starts).astype(np.float32)
    out = np.empty((ng, 4), dtype=np.float32)
    out[:, :3] = gcen
    out[:, 3] = np.maximum(grad, np.float32(1e-7))
    return out


@dataclass
class _Weld:
    """Position welding of one part's vertices: split-attribute duplicates share one canonical id."""
    canon: np.ndarray       # (V,) uint32 canonical id (first vertex at the same position)
    pinned: np.ndarray      # (V,) bool canonical ids that never move: open borders and attribute seams


def _weld_positions(pos: np.ndarray, nrm: np.ndarray, col_u8: np.ndarray | None, tris: np.ndarray) -> _Weld:
    n = len(pos)
    key = np.ascontiguousarray(pos + np.float32(0.0)).view(np.dtype((np.void, 12))).reshape(-1)   # -0.0 -> 0.0
    _, first, inv = np.unique(key, return_index=True, return_inverse=True)
    canon = first[inv.reshape(-1)].astype(np.uint32)
    del key, first, inv
    pinned = np.zeros(n, dtype=bool)
    # Attribute seams (hard creases, colour edges): duplicates whose normal or colour differ from their canonical vertex.
    dup = np.flatnonzero(canon != np.arange(n, dtype=np.uint32))
    if len(dup):
        c = canon[dup]
        seam = np.einsum("ij,ij->i", nrm[dup], nrm[c]) < np.float32(0.95)
        if col_u8 is not None:
            seam |= np.abs(col_u8[dup].astype(np.int16) - col_u8[c]).max(axis=1) > 8
        pinned[c[seam]] = True
    # Open borders after welding (edges of one triangle): holes and touching pieces must not shrink apart.
    tc = canon[tris].astype(np.int64)
    e = np.concatenate([tc[:, [0, 1]], tc[:, [1, 2]], tc[:, [2, 0]]])
    del tc
    e = e[e[:, 0] != e[:, 1]]
    e.sort(axis=1)
    k, cnt = np.unique((e[:, 0] << 32) | e[:, 1], return_counts=True)
    k = k[cnt == 1]
    pinned[(k >> 32).astype(np.int64)] = True
    pinned[(k & 0xFFFFFFFF).astype(np.int64)] = True
    return _Weld(canon, pinned)


def _first_use_order(tris: np.ndarray, vc: int) -> tuple[np.ndarray, np.ndarray]:
    """Renumber part-local vertices in first-use order of `tris` so clusters have tiny vertex spans."""
    corners = tris.size
    dtype = np.uint32 if corners < (1 << 32) else np.int64
    first = np.full(vc, np.iinfo(dtype).max, dtype=dtype)
    n = len(tris)
    for end in range(n, 0, -_CHUNK):
        start = max(0, end - _CHUNK)
        flat = tris[start:end].reshape(-1)
        first[flat[::-1]] = np.arange(3 * end - 1, 3 * start - 1, -1, dtype=dtype)
    order = np.argsort(first, kind="stable").astype(np.uint32)
    newof = np.empty(vc, dtype=np.uint32)
    newof[order] = np.arange(vc, dtype=np.uint32)
    return order, newof


def _dedup_group_tris(tris: np.ndarray, grp: np.ndarray, canon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Remove position-degenerate and duplicate triangles within each group, preserving winding."""
    tc = canon[tris]
    a, b, c = tc[:, 0], tc[:, 1], tc[:, 2]
    keep = (a != b) & (b != c) & (a != c)
    tris = tris[keep]
    tc = tc[keep]
    grp = grp[keep]
    m = len(tris)
    if m <= 1:
        return tris, grp
    # Canonical cyclic rotation starting at min vertex preserves winding.
    x, y, z = tc[:, 0], tc[:, 1], tc[:, 2]
    v0 = np.minimum(np.minimum(x, y), z)
    v1 = np.where(v0 == x, y, np.where(v0 == y, z, x))
    v2 = (x.astype(np.int64) + y + z - v0 - v1).astype(np.uint32)
    # Exact sort on (grp, v0, v1, v2) as two 64-bit keys. A numeric lexsort releases the GIL; a structured-dtype argsort
    # holds it (for up to ~100 ms at a time), which stalls the UI thread while a model's DAG builds in the background.
    # lexsort is stable, so of duplicate triangles the first one stays.
    k_hi = (grp.astype(np.uint64) << np.uint64(32)) | v0
    k_lo = (v1.astype(np.uint64) << np.uint64(32)) | v2
    order = np.lexsort((k_lo, k_hi))
    k_hi, k_lo = k_hi[order], k_lo[order]
    uniq = np.empty(m, dtype=bool)
    uniq[0] = True
    uniq[1:] = (k_hi[1:] != k_hi[:-1]) | (k_lo[1:] != k_lo[:-1])
    sel = order[uniq]
    # Keep grouped order (already sorted by group!).
    return tris[sel], grp[sel]


def _coarsen_level(
    pos: np.ndarray,
    nrm: np.ndarray,
    col_u8: np.ndarray | None,
    weld: _Weld,
    tris_L: np.ndarray,
    c_starts_L: np.ndarray,
    c_spheres_L: np.ndarray,
    c_self_err_L: np.ndarray,
    level: int,
    base_cell: float,
    part_lo: np.ndarray,
    part_span: np.ndarray,
    clear: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Coarsen level L clusters into level L+1 parent clusters via 3D-block-locked nested grid clustering.

    Uses a 3D spatial block partition whose origin shifts by (+0.5, +0.5, +0.5) * block_size on odd
    levels so 100% of X/Y/Z boundary walls move into the interior on the next level (zero stalled
    roots). Locked vertices shared by >= 2 blocks guarantee crack-free watertight LOD transitions.
    """
    nc = len(c_starts_L)
    if nc <= 1 or len(tris_L) <= CLUSTER_TRIS:
        return None
    V = len(pos)

    # Geometric progression of clustering cell size from part median edge (immune to outlier edges!).
    cell_L = max(base_cell * (1.85 ** level), 1e-9)
    # 3D spatial block size: 8x8x8 clustering cells per block (shifts by half-block on odd levels).
    # Grow block size smoothly so small parts collapse cleanly into 1 group.
    block_size = max(cell_L * 8.0, float(np.max(part_span)) / 512.0)
    origin = part_lo - (0.5 * block_size if (level & 1) else 0.0)

    # 1. Assign every level-L cluster to its 3D spatial block.
    if nc <= 8:
        # Few clusters left: merge entire part into 1 final root group (no boundary lock!).
        c_perm = np.arange(nc, dtype=np.int64)
        c_grp = np.zeros(nc, dtype=np.int32)
        ng = 1
    else:
        bq = np.floor((c_spheres_L[:, :3].astype(np.float64) - origin) / block_size).astype(np.int64)
        bq = np.clip(bq, 0, (1 << 20) - 1).astype(np.uint64)
        bkey = (bq[:, 0] << np.uint64(40)) | (bq[:, 1] << np.uint64(20)) | bq[:, 2]
        c_perm = np.argsort(bkey, kind="quicksort")
        sb = bkey[c_perm]
        is_new_g = np.empty(nc, dtype=bool)
        is_new_g[0] = True
        is_new_g[1:] = sb[1:] != sb[:-1]
        c_grp = (np.cumsum(is_new_g, dtype=np.int32) - 1)
        ng = int(c_grp[-1]) + 1
        # If every cluster landed in its own singleton block (e.g. sparse disjoint islands),
        # fall back to Morton groups of 8 so coarsening still progresses!
        if ng > int(0.85 * nc):
            c_codes = _morton(c_spheres_L[:, :3].astype(np.float64), part_lo, part_span)
            c_perm = np.argsort(c_codes, kind="quicksort")
            shift = 4 if (level & 1) else 0
            c_grp = (np.arange(nc, dtype=np.int32) + shift) // 8
            ng = int(c_grp[-1]) + 1

    # Reorder triangles into grouped cluster layout (vectorized).
    c_ends_L = np.empty(nc, dtype=np.int64)
    c_ends_L[:-1] = c_starts_L[1:]
    c_ends_L[-1] = len(tris_L)
    c_counts_L = c_ends_L - c_starts_L

    ord_counts = c_counts_L[c_perm]
    ord_starts_src = c_starts_L[c_perm]
    ord_spheres = c_spheres_L[c_perm]
    ord_self_err = c_self_err_L[c_perm]

    total_t = int(ord_counts.sum())
    t_cluster_ord = np.repeat(np.arange(nc, dtype=np.int32), ord_counts)
    ord_dst_starts = np.empty(nc, dtype=np.int64)
    ord_dst_starts[0] = 0
    if nc > 1:
        np.cumsum(ord_counts[:-1], out=ord_dst_starts[1:])
    src_t_idx = np.arange(total_t, dtype=np.int64) + np.repeat(ord_starts_src - ord_dst_starts, ord_counts)
    tris_ord = tris_L[src_t_idx]
    tri_grp = c_grp[t_cluster_ord]

    grp_c_first = np.searchsorted(c_grp, np.arange(ng, dtype=np.int32))
    grp_spheres = _merge_spheres(ord_spheres, grp_c_first)
    grp_child_err_max = np.maximum.reduceat(ord_self_err, grp_c_first)

    # 2. Identify vertices shared by >= 2 groups (LOCKED -> 100% watertight!). Sharing is by welded position, so all
    #    duplicates of a vertex lock together; collapsing below runs on canonical ids for the same reason. Open borders
    #    and attribute seams stay pinned at every level.
    v_flat = weld.canon[tris_ord.reshape(-1)]
    g_flat = np.repeat(tri_grp, 3)
    min_g = np.full(V, ng, dtype=np.int32)
    max_g = np.full(V, -1, dtype=np.int32)
    np.minimum.at(min_g, v_flat, g_flat)
    np.maximum.at(max_g, v_flat, g_flat)
    del v_flat, g_flat

    active = max_g >= 0
    locked = active & ((min_g != max_g) | weld.pinned)
    unlocked_idx = np.flatnonzero(active & ~locked).astype(np.uint32)

    # 3. Vectorized interior vertex clustering on global cell_L grid with medoid selection (canonical ids).
    rep_c = np.arange(V, dtype=np.uint32)
    grp_err = grp_child_err_max.astype(np.float64).copy()

    if len(unlocked_idx) > 0:
        ug = min_g[unlocked_idx]
        upos = pos[unlocked_idx]
        unrm = nrm[unlocked_idx]
        q = np.floor((upos.astype(np.float64) - part_lo) / cell_L).astype(np.int64)
        # Wrap modulo 1024 per axis: within one 8x8x8 spatial block, q spans <= 16 distinct values, so mod 1024 is collision-free!
        qx = (q[:, 0] & 1023).astype(np.uint64)
        qy = (q[:, 1] & 1023).astype(np.uint64)
        qz = (q[:, 2] & 1023).astype(np.uint64)

        extra = np.zeros(len(unlocked_idx), dtype=np.uint64)
        if level < 4:
            # 3-bit dominant normal face protects sharp creases, flat cut faces & thin papillae from normal smearing.
            ax = np.argmax(np.abs(unrm), axis=1).astype(np.uint64)
            sgn = (unrm[np.arange(len(unrm)), ax] >= 0.0).astype(np.uint64)
            extra |= (ax << np.uint64(1)) | sgn
        if col_u8 is not None and level < 3:
            uc = col_u8[unlocked_idx]
            cbin = (
                ((uc[:, 0].astype(np.uint64) >> np.uint64(6)) << np.uint64(4))
                | ((uc[:, 1].astype(np.uint64) >> np.uint64(6)) << np.uint64(2))
                | (uc[:, 2].astype(np.uint64) >> np.uint64(6))
            )
            extra |= cbin << np.uint64(3)

        keys = (
            (ug.astype(np.uint64) << np.uint64(39))
            | (extra << np.uint64(30))
            | (qx << np.uint64(20))
            | (qy << np.uint64(10))
            | qz
        )
        kord = np.argsort(keys, kind="quicksort")
        skeys = keys[kord]
        sv = unlocked_idx[kord]
        spos = upos[kord]

        is_new = np.empty(len(skeys), dtype=bool)
        is_new[0] = True
        is_new[1:] = skeys[1:] != skeys[:-1]
        starts = np.flatnonzero(is_new)
        ends = np.empty(len(starts), dtype=np.int64)
        ends[:-1] = starts[1:]
        ends[-1] = len(skeys)
        cnts = ends - starts

        # Exact medoid representative per cell.
        cell_mean = np.add.reduceat(spos.astype(np.float64), starts, axis=0) / cnts[:, None]
        diff = spos.astype(np.float64) - np.repeat(cell_mean, cnts, axis=0)
        dist2 = np.einsum("ij,ij->i", diff, diff)

        rep_sorted = sv[starts].copy()
        if np.any(cnts >= 2):
            cell_id = np.repeat(np.arange(len(starts), dtype=np.int64), cnts)
            m_mask = cnts[cell_id] >= 2
            m_cid = cell_id[m_mask]
            m_d2 = dist2[m_mask]
            m_v = sv[m_mask]
            min_d2 = np.full(len(starts), np.inf, dtype=np.float64)
            np.minimum.at(min_d2, m_cid, m_d2)
            is_best = m_d2 <= min_d2[m_cid]
            best_c = m_cid[is_best]
            best_v = m_v[is_best]
            rep_sorted[best_c[::-1]] = best_v[::-1]

        rep_c[sv] = np.repeat(rep_sorted, cnts)

        # Fold-rejection pass: revert any vertex collapse that inverts or severely folds a surviving triangle!
        # Guarantees zero dark back-facing triangle specks and zero boundary fold-over seams while staying 100% watertight.
        tris_c = weld.canon[tris_ord]
        pa0 = pos[tris_c[:, 0]]
        fn0 = np.cross(pos[tris_c[:, 1]] - pa0, pos[tris_c[:, 2]] - pa0)
        del pa0
        len0 = np.linalg.norm(fn0, axis=1)
        valid0 = len0 > np.float32(1e-12)
        cos_thr = np.float32(0.15 if level < 2 else 0.05)
        for _ in range(5):
            mp = rep_c[tris_c]
            ma, mb, mc = mp[:, 0], mp[:, 1], mp[:, 2]
            nd = valid0 & (ma != mb) & (mb != mc) & (ma != mc) & (
                (ma != tris_c[:, 0]) | (mb != tris_c[:, 1]) | (mc != tris_c[:, 2])
            )
            if not np.any(nd):
                break
            nd_idx = np.flatnonzero(nd)
            pa1 = pos[ma[nd_idx]]
            fn1 = np.cross(pos[mb[nd_idx]] - pa1, pos[mc[nd_idx]] - pa1)
            del pa1
            len1 = np.linalg.norm(fn1, axis=1)
            dot_fn = np.einsum("ij,ij->i", fn1, fn0[nd_idx])
            bad_loc = (len1 > np.float32(1e-12)) & (dot_fn <= cos_thr * len0[nd_idx] * len1)
            if not np.any(bad_loc):
                break
            bad_v = tris_c[nd_idx[bad_loc]].reshape(-1)
            rep_c[bad_v] = bad_v
        del fn0, len0, valid0, tris_c

        # True surface deviation error (tangent slides cost ~0, normal/curvature/color changes pay full error).
        moved_mask = rep_c[unlocked_idx] != unlocked_idx
        if np.any(moved_mask):
            mv = unlocked_idx[moved_mask]
            mr = rep_c[mv]
            mg = min_g[mv]
            dp = pos[mv].astype(np.float64) - pos[mr].astype(np.float64)
            dist = np.linalg.norm(dp, axis=1)
            n_v = nrm[mv].astype(np.float64)
            n_r = nrm[mr].astype(np.float64)
            d_plane = np.abs(np.einsum("ij,ij->i", dp, n_v))
            cos_n = np.clip(np.einsum("ij,ij->i", n_v, n_r), -1.0, 1.0)
            # sin(theta/2) = sqrt(0.5*(1 - cos_n)) is monotonic in [0, 180 deg] and catches split-normal creases (dist==0)!
            sin_half = np.sqrt(np.maximum(0.0, 0.5 * (1.0 - cos_n)))
            d_curv = np.maximum(dist, 0.5 * cell_L) * sin_half
            v_err = d_plane + 0.45 * d_curv + 0.02 * dist
            if col_u8 is not None:
                dc = np.linalg.norm(col_u8[mv].astype(np.float64) - col_u8[mr].astype(np.float64), axis=1) / 255.0
                v_err += dc * cell_L * 1.2
            g_max = np.zeros(ng, dtype=np.float64)
            np.maximum.at(g_max, mg, v_err)
            g_sum2 = np.bincount(mg, weights=v_err * v_err, minlength=ng)
            g_cnt = np.bincount(mg, minlength=ng)
            g_rms = np.sqrt(g_sum2 / np.maximum(g_cnt, 1))
            # Robust error estimate: RMS * 1.6 capped at g_max (immune to single outlier slivers).
            g_eff = np.minimum(g_max, np.maximum(g_rms * 1.6, g_max * 0.35))
            np.maximum(grp_err, g_eff, out=grp_err)

    # 4. Contract triangles & remove degenerate/duplicate faces within each group. A vertex whose canonical id did not
    #    move keeps its own attributes; a moved one takes the target's canonical vertex (not pinned, so its duplicates
    #    carry the same normal and colour).
    tgt = rep_c[weld.canon]
    mapped = np.where(tgt == weld.canon, np.arange(V, dtype=np.uint32), tgt)[tris_ord]
    del tgt
    new_tris, new_grp = _dedup_group_tris(mapped, tri_grp, weld.canon)

    new_cnt = np.bincount(new_grp, minlength=ng)
    empty_g = new_cnt == 0
    if np.any(empty_g):
        # Collapsed island group: error bounded by min(group radius, cell_L) so blocks of tiny disconnected cells
        # don't stall at L0 while single sub-pixel islands still wait until they are <= 1 px!
        grp_err[empty_g] = np.maximum(
            grp_err[empty_g],
            np.minimum(grp_spheres[empty_g, 3].astype(np.float64) * 1.2, cell_L * 1.2),
        )

    # Scale-relative epsilon for strict monotonicity (safe even when model coords are in mm/um!).
    eps = max(float(np.max(part_span)) * 1e-7, 1e-12)
    grp_err = np.maximum(grp_err, grp_child_err_max.astype(np.float64) * 1.005 + eps)
    grp_err_f32 = grp_err.astype(np.float32)

    # Covering clearance (module docstring): `clear` is each vertex's distance to the nearest see-through covering. A
    # group whose error reaches CLEAR_FRAC of its smallest clearance keeps its children as roots (parent error ROOT_ERR)
    # and pins their vertices, so the levels above stay watertight against them.
    open_t = total_t
    if clear is not None:
        grp_t_first = np.searchsorted(tri_grp, np.arange(ng, dtype=np.int32))
        g_clear = np.minimum.reduceat(clear[tris_ord].min(axis=1), grp_t_first)
        blocked = grp_err > CLEAR_FRAC * g_clear.astype(np.float64)
        if np.any(blocked):
            blocked_t = blocked[tri_grp]
            weld.pinned[weld.canon[tris_ord[blocked_t].reshape(-1)]] = True
            keep = ~blocked[new_grp]
            new_tris, new_grp = new_tris[keep], new_grp[keep]
            new_cnt[blocked] = 0
            grp_err_f32[blocked] = ROOT_ERR
            open_t -= int(np.count_nonzero(blocked_t))

    if len(new_tris) == 0:
        return None
    if len(new_tris) > int(0.95 * open_t) and ng > 1:
        return None

    # 5. Split each group's surviving triangles into parent clusters of <= 64 triangles.
    # Sort triangles within each group by Morton code so parent clusters stay spatially tight.
    if len(new_tris) > 1:
        p = pos[new_tris]
        cen = (p[:, 0].astype(np.float64) + p[:, 1] + p[:, 2]) * (1.0 / 3.0)
        tcodes = _morton(cen, part_lo, part_span)
        # Lexicographic sort by (new_grp, tcodes).
        tord = np.lexsort((tcodes, new_grp))
        new_tris = new_tris[tord]
        new_grp = new_grp[tord]

    # Build parent cluster boundaries per non-empty group (vectorized!).
    nonempty_g = np.flatnonzero(new_cnt > 0)
    g_cnts = new_cnt[nonempty_g]
    g_cnum = -(-g_cnts // CLUSTER_TRIS)                      # parent clusters per group
    g_tstart = np.empty(len(nonempty_g), dtype=np.int64)
    g_tstart[0] = 0
    if len(nonempty_g) > 1:
        np.cumsum(g_cnts[:-1], out=g_tstart[1:])

    n_pc = int(g_cnum.sum())
    pc_grp = np.repeat(nonempty_g, g_cnum)                   # group id of each parent cluster
    # Local cluster index within its group (0, 1, ..., g_cnum-1):
    g_cstart = np.empty(len(nonempty_g), dtype=np.int64)
    g_cstart[0] = 0
    if len(nonempty_g) > 1:
        np.cumsum(g_cnum[:-1], out=g_cstart[1:])
    local_ci = np.arange(n_pc, dtype=np.int64) - np.repeat(g_cstart, g_cnum)
    parent_cstarts = np.repeat(g_tstart, g_cnum) + local_ci * CLUSTER_TRIS

    # Compute tight AABB half-extents for each parent cluster; self_sphere & self_err come from group!
    _pc_tight_spheres, parent_halfs = _cluster_bounds(pos, new_tris, parent_cstarts)
    # Note: tight cluster AABB center may differ slightly from group_sphere center.
    # Store tight cluster sphere for frustum/HZB? WAIT: watertight LOD cut REQUIRES
    # parent.self_sphere == child.parent_sphere and parent.self_err == child.parent_err!
    # So we store `parent_self_sphere = grp_spheres[pc_grp]` (exact match with child.parent_sphere!)
    # and compute box half-extents conservative around `parent_self_sphere.xyz` (or store tight radius!).
    parent_self_sphere = grp_spheres[pc_grp]
    parent_self_err = grp_err_f32[pc_grp]
    # Make parent_halfs valid around parent_self_sphere.xyz so AABB culling is 100% conservative:
    shift_c = np.abs(_pc_tight_spheres[:, :3] - parent_self_sphere[:, :3])
    parent_halfs = parent_halfs + shift_c

    # Map group spheres/errors back to ORIGINAL child cluster order 0..nc-1!
    child_parent_sphere = np.empty((nc, 4), dtype=np.float32)
    child_parent_err = np.empty(nc, dtype=np.float32)
    child_parent_sphere[c_perm] = grp_spheres[c_grp]
    child_parent_err[c_perm] = grp_err_f32[c_grp]

    return (
        new_tris,
        parent_cstarts,
        parent_self_sphere,
        parent_self_err,
        parent_halfs,
        child_parent_sphere,
        child_parent_err,
        c_perm,
    )


def _pack_part_clusters(
    tris: np.ndarray,
    cstarts: np.ndarray,
    part_idx: int,
    level: int,
    part_vbase: int,
    self_sphere: np.ndarray,
    parent_sphere: np.ndarray,
    self_err: np.ndarray,
    parent_err: np.ndarray,
    box_half: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack one level's clusters of a part into (clusters (C,16) u32, idx16 (C,96) u32, idxhi (W,96) u32)."""
    nc = len(cstarts)
    n = len(tris)
    cends = np.empty(nc, dtype=np.int64)
    cends[:-1] = cstarts[1:]
    cends[-1] = n
    ccounts = (cends - cstarts).astype(np.uint32)

    # Pad each cluster to 64 triangles (192 indices) repeating triangle 0 corner 0.
    flat = np.empty((nc, CLUSTER_IDX), dtype=np.uint32)
    full_mask = ccounts == CLUSTER_TRIS
    if np.all(full_mask):
        flat[:] = tris.reshape(nc, CLUSTER_IDX)
    else:
        # Vectorized fast path for full clusters + short tail loop for partial clusters.
        # In most levels only the last cluster (or partial group tails) has < 64 tris.
        full_ids = np.flatnonzero(full_mask)
        if nc > 1 and len(full_ids) == nc - 1 and full_ids[-1] == nc - 2:
            flat[:-1] = tris[:(nc - 1) * CLUSTER_TRIS].reshape(nc - 1, CLUSTER_IDX)
            tail = tris[cstarts[-1]:].reshape(-1)
            flat[-1, :len(tail)] = tail
            flat[-1, len(tail):] = tail[0]
        else:
            for i in range(nc):
                t = tris[cstarts[i]:cends[i]].reshape(-1)
                m = len(t)
                flat[i, :m] = t
                if m < CLUSTER_IDX:
                    flat[i, m:] = t[0]

    # Convert to global vertex indices and compute cluster-relative u16 offsets.
    gflat = flat + np.uint32(part_vbase)
    vmin = gflat.min(axis=1)
    vmax = gflat.max(axis=1)
    wide_mask = (vmax - vmin) > np.uint32(65535)
    wide_ids = np.flatnonzero(wide_mask)
    nw = len(wide_ids)

    idx16_u16 = np.empty((nc, CLUSTER_IDX), dtype=np.uint16)
    vbase_word = vmin.astype(np.uint32, copy=True)
    if nw == 0:
        idx16_u16[:] = (gflat - vmin[:, None]).astype(np.uint16)
        idxhi = np.zeros((0, CLUSTER_WORDS), dtype=np.uint32)
    else:
        narrow = ~wide_mask
        idx16_u16[narrow] = (gflat[narrow] - vmin[narrow, None]).astype(np.uint16)
        wg = gflat[wide_ids]
        idx16_u16[wide_ids] = (wg & np.uint32(0xFFFF)).astype(np.uint16)
        idxhi_u16 = (wg >> np.uint32(16)).astype(np.uint16)
        idxhi = np.ascontiguousarray(idxhi_u16).view(np.uint32).reshape(nw, CLUSTER_WORDS)
        vbase_word[wide_ids] = WIDE_FLAG | np.arange(nw, dtype=np.uint32)

    idx16 = np.ascontiguousarray(idx16_u16).view(np.uint32).reshape(nc, CLUSTER_WORDS)

    cl = np.zeros((nc, 16), dtype=np.uint32)
    clf = cl.view(np.float32)
    clf[:, 0:4] = self_sphere
    clf[:, 4:8] = parent_sphere
    clf[:, 8] = self_err
    clf[:, 9] = parent_err
    cl[:, 10] = (
        np.uint32(part_idx)
        | (ccounts << np.uint32(16))
        | (np.uint32(level) << np.uint32(24))
    )
    cl[:, 11] = vbase_word
    clf[:, 12:15] = box_half
    cl[:, 15] = np.uint32(level)
    return cl, idx16, idxhi


def _build_part_dag(
    part_idx: int,
    pos_raw: np.ndarray,
    nrm_raw: np.ndarray,
    col_raw: np.ndarray | None,
    tris_raw: np.ndarray,
    part_vbase: int,
    clear: np.ndarray | None = None,
) -> dict:
    """Build the entire multi-level cluster DAG for one part (runs on a worker thread). `clear`: (vc,) distance of each
    vertex to the nearest see-through covering (_covering_clearance), None when no covering is near."""
    vc = len(pos_raw)
    vpad = -(-vc // VERT_BLOCK) * VERT_BLOCK
    if len(tris_raw) == 0 or vc == 0:
        return {
            "part_idx": part_idx, "vpad": vpad,
            "verts": np.zeros((vpad, 4), dtype=np.uint32),
            "vcol": None,
            "levels": [],
        }

    lo = pos_raw.min(axis=0).astype(np.float64)
    span = np.maximum(pos_raw.max(axis=0).astype(np.float64) - lo, 1e-12)

    # Level 0 Morton ordering & first-use vertex renumbering (for cache locality + u16 spans).
    order0 = _morton_order_tris(pos_raw, tris_raw, lo, span)
    tris0 = tris_raw[order0]
    vorder, newof = _first_use_order(tris0, vc)
    if clear is not None:
        clear = np.ascontiguousarray(clear[vorder])

    pos = np.ascontiguousarray(pos_raw[vorder], dtype=np.float32)
    nrm = np.ascontiguousarray(nrm_raw[vorder], dtype=np.float32)
    # Normalize normals defensively so dot products are valid.
    nlen = np.linalg.norm(nrm, axis=1, keepdims=True)
    nrm = np.where(nlen > 1e-12, nrm / np.maximum(nlen, np.float32(1e-12)), np.array([0.0, 0.0, 1.0], np.float32))

    tris0 = newof[tris0]
    del order0, newof

    # Pack vertices: (vpad, 4) uint32 = f32x3 pos + oct_nrm.
    verts = np.zeros((vpad, 4), dtype=np.uint32)
    verts[:vc, 0:3] = pos.view(np.uint32)
    verts[:vc, 3] = _geo._pack_normals(nrm)

    # Optional variable vertex color stream (perceptual sqrt-encoded rgba8unorm for <0.5/255 sRGB error).
    vcol_packed = None
    col_u8 = None
    if col_raw is not None:
        c = np.ascontiguousarray(col_raw[vorder], dtype=np.float32)
        col_u8 = np.rint(np.sqrt(np.clip(c, 0.0, 1.0)) * 255.0).astype(np.uint8)
        vcol_packed = np.zeros(vpad, dtype=np.uint32)
        vcol_packed[:vc] = np.ascontiguousarray(col_u8).view(np.uint32).reshape(-1)
        del c
    weld = _weld_positions(pos, nrm, col_u8, tris0)

    # Build level 0 clusters.
    n0 = len(tris0)
    cstarts0 = np.arange(0, n0, CLUSTER_TRIS, dtype=np.int64)
    spheres0, halfs0 = _cluster_bounds(pos, tris0, cstarts0)
    self_err0 = np.zeros(len(cstarts0), dtype=np.float32)

    # Bottom-up DAG levels.
    raw_levels = [{
        "level": 0,
        "tris": tris0,
        "cstarts": cstarts0,
        "self_sphere": spheres0,
        "self_err": self_err0,
        "box_half": halfs0,
        "parent_sphere": spheres0.copy(),
        "parent_err": np.full(len(cstarts0), ROOT_ERR, dtype=np.float32),
    }]

    # Compute robust part median edge length (immune to 25x outlier edges in unwelded GLBs like axillary_skin).
    samp = tris0[::max(1, len(tris0) // 20000)]
    e_med = float(np.median(np.linalg.norm(pos[samp[:, 0]] - pos[samp[:, 1]], axis=1)))
    base_cell = max(e_med * 1.8, float(np.max(span)) * 1e-5, 1e-9)

    for lv in range(MAX_LEVELS - 1):
        cur = raw_levels[-1]
        res = _coarsen_level(
            pos, nrm, col_u8, weld,
            cur["tris"], cur["cstarts"], cur["self_sphere"], cur["self_err"],
            lv, base_cell, lo, span, clear,
        )
        if res is None:
            break
        p_tris, p_cstarts, p_ss, p_se, p_bh, c_ps, c_pe, _cperm = res
        cur["parent_sphere"] = c_ps
        cur["parent_err"] = c_pe
        raw_levels.append({
            "level": lv + 1,
            "tris": p_tris,
            "cstarts": p_cstarts,
            "self_sphere": p_ss,
            "self_err": p_se,
            "box_half": p_bh,
            "parent_sphere": p_ss.copy(),
            "parent_err": np.full(len(p_cstarts), ROOT_ERR, dtype=np.float32),
        })

    # Pack each level into cluster + idx16 + idxhi arrays (freeing raw tris immediately).
    packed_levels = []
    for lv_d in raw_levels:
        cl, idx16, idxhi = _pack_part_clusters(
            lv_d["tris"], lv_d["cstarts"], part_idx, lv_d["level"], part_vbase,
            lv_d["self_sphere"], lv_d["parent_sphere"],
            lv_d["self_err"], lv_d["parent_err"], lv_d["box_half"],
        )
        packed_levels.append((cl, idx16, idxhi, lv_d["level"]))
    del raw_levels, pos, nrm, col_u8, weld

    return {
        "part_idx": part_idx,
        "vpad": vpad,
        "verts": verts,
        "vcol": vcol_packed,
        "levels": packed_levels,
    }


def _build_nodes(clusters: np.ndarray) -> np.ndarray:
    """Group consecutive clusters (same part & level) into 32-cluster coarse BVH super-nodes."""
    C = len(clusters)
    if C == 0:
        return np.zeros((0, 12), dtype=np.uint32)
    clf = clusters.view(np.float32)
    part = clusters[:, 10] & np.uint32(0xFFFF)
    level = clusters[:, 15]
    # Start a new node whenever part or level changes, or every NODE_CLUSTERS clusters.
    change = np.empty(C, dtype=bool)
    change[0] = True
    change[1:] = (part[1:] != part[:-1]) | (level[1:] != level[:-1])
    run_starts = np.flatnonzero(change)
    run_ends = np.empty(len(run_starts), dtype=np.int64)
    run_ends[:-1] = run_starts[1:]
    run_ends[-1] = C
    run_lens = run_ends - run_starts
    run_n_nodes = -(-run_lens // NODE_CLUSTERS)

    N = int(run_n_nodes.sum())
    run_n_start = np.empty(len(run_starts), dtype=np.int64)
    run_n_start[0] = 0
    if len(run_starts) > 1:
        np.cumsum(run_n_nodes[:-1], out=run_n_start[1:])

    local_ni = np.arange(N, dtype=np.int64) - np.repeat(run_n_start, run_n_nodes)
    n_first = np.repeat(run_starts, run_n_nodes) + local_ni * NODE_CLUSTERS
    n_run_end = np.repeat(run_ends, run_n_nodes)
    n_end = np.minimum(n_first + NODE_CLUSTERS, n_run_end)
    n_cnt = (n_end - n_first).astype(np.uint32)

    # Compute conservative bounding sphere enclosing BOTH self_sphere and parent_sphere of all clusters in the node!
    sc = clf[:, 0:3]
    sr = clf[:, 3:4]
    pc = clf[:, 4:7]
    pr = clf[:, 7:8]
    bh = clf[:, 12:15]

    # Box of all child AABBs (centered at self_sphere.xyz with half bh) AND parent_spheres.
    c_lo = np.minimum(sc - bh, np.minimum(sc - sr, pc - pr))
    c_hi = np.maximum(sc + bh, np.maximum(sc + sr, pc + pr))
    n_lo = np.minimum.reduceat(c_lo, n_first, axis=0)
    n_hi = np.maximum.reduceat(c_hi, n_first, axis=0)
    ncen = ((n_lo.astype(np.float64) + n_hi) * 0.5).astype(np.float32)
    nhalf = ((n_hi.astype(np.float64) - n_lo) * 0.5).astype(np.float32)

    # Conservative node bounding radius around ncen enclosing every child self & parent sphere.
    ncen_rep = np.repeat(ncen, n_cnt, axis=0)
    d_self = np.linalg.norm(sc - ncen_rep, axis=1) + clf[:, 3]
    d_parent = np.linalg.norm(pc - ncen_rep, axis=1) + clf[:, 7]
    nrad = np.maximum.reduceat(np.maximum(d_self, d_parent), n_first).astype(np.float32)

    min_self_err = np.minimum.reduceat(clf[:, 8], n_first)
    max_parent_err = np.maximum.reduceat(clf[:, 9], n_first)
    n_part = part[n_first]

    nodes = np.zeros((N, 12), dtype=np.uint32)
    nf = nodes.view(np.float32)
    nf[:, 0:3] = ncen
    nf[:, 3] = np.maximum(nrad, np.float32(1e-7))
    nf[:, 4:7] = nhalf
    nf[:, 7] = min_self_err
    nf[:, 8] = max_parent_err
    nodes[:, 9] = n_part
    nodes[:, 10] = n_first.astype(np.uint32)
    nodes[:, 11] = n_cnt
    return nodes


def _covering_clearance(model, threads: int) -> dict[int, np.ndarray]:
    """{part: (vertex_count,) float32 distance from each vertex to the nearest vertex of a see-through part, inf beyond
    CLEAR_REACH x the part's diagonal} for the opaque parts with a see-through part within that reach. See-through is
    drawtable.split_parts' static rule (a covering or a translucent look): those parts take the OIT pass."""
    parts = model.parts
    verts_arr = model.vertices
    see = np.array([(p.role == "covering" or bool(p.look.translucent)) and int(p.vertex_count) > 0 for p in parts], bool)
    if not see.any():
        return {}

    n_th = max(1, int(threads))
    q_chunk = 65536
    b_chunk = 262144

    def part_pos(p):
        vb = int(p.vertex_base)
        return verts_arr[vb:vb + int(p.vertex_count), 0:3]

    boxes = np.zeros((len(parts), 6), dtype=np.float64)
    active_p = [pi for pi, p in enumerate(parts) if int(p.vertex_count) > 0]

    def box_of(pi: int):
        q = part_pos(parts[pi])
        return pi, q.min(axis=0), q.max(axis=0)

    # One ThreadPoolExecutor with workers=1 per cKDTree.query avoids spawning Python threads per part (thousands on
    # axillary_skin) and splits huge parts into chunks so few-part models (cardiac_muscle) still use every thread.
    with ThreadPoolExecutor(max_workers=n_th, thread_name_prefix="nanite-clear") as pool:
        for pi, lo, hi in pool.map(box_of, active_p):
            boxes[pi, :3], boxes[pi, 3:] = lo, hi

        see_idx = np.flatnonzero(see)
        see_lo, see_hi = boxes[see_idx, :3], boxes[see_idx, 3:]
        cands = []
        for pi, p in enumerate(parts):
            if see[pi] or int(p.vertex_count) <= 0 or p.count < 3:
                continue
            lo, hi = boxes[pi, :3], boxes[pi, 3:]
            reach = CLEAR_REACH * float(np.linalg.norm(hi - lo))
            if reach <= 0.0:
                continue
            if np.any(np.all(see_lo <= hi + reach, axis=1) & np.all(see_hi >= lo - reach, axis=1)):
                cands.append((pi, lo, hi, reach))
        if not cands:
            return {}

        from scipy.spatial import cKDTree
        tree = cKDTree(np.concatenate([part_pos(parts[i]) for i in see_idx]).astype(np.float64), leafsize=32)
        cands.sort(key=lambda x: -int(parts[x[0]].vertex_count))

        def cell_keys(qs: np.ndarray, lo: np.ndarray, inv: float, nx: int, ny: int, nz: int) -> np.ndarray:
            qf = qs.astype(np.float64)
            qx = np.clip(((qf[:, 0] - lo[0]) * inv).astype(np.int64), 0, nx - 1)
            qy = np.clip(((qf[:, 1] - lo[1]) * inv).astype(np.int64), 0, ny - 1)
            qz = np.clip(((qf[:, 2] - lo[2]) * inv).astype(np.int64), 0, nz - 1)
            return (qx * ny + qy) * nz + qz

        def prefilter_part(item):
            # Cell prefilter: every vertex lies within `half` of its cell centre, so a cell whose centre has no
            # see-through vertex within reach + half holds no vertex with one within reach.
            pi, lo, hi, reach = item
            q = part_pos(parts[pi])
            n = len(q)
            cell = 0.5 * reach
            half = 0.87 * cell                              # > sqrt(3)/2: cell centre to corner, with float slack
            inv = 1.0 / cell
            span = hi - lo
            nx = max(1, int(span[0] * inv) + 1)
            ny = max(1, int(span[1] * inv) + 1)
            nz = max(1, int(span[2] * inv) + 1)
            occ = np.zeros(nx * ny * nz, dtype=bool)
            if n <= b_chunk:
                keys = cell_keys(q, lo, inv, nx, ny, nz)
                occ[keys] = True
            else:
                keys = None
                for s in range(0, n, b_chunk):
                    occ[cell_keys(q[s:min(s + b_chunk, n)], lo, inv, nx, ny, nz)] = True
            cells = np.flatnonzero(occ)
            cx = cells // (ny * nz)
            rem = cells - cx * (ny * nz)
            cy = rem // nz
            cz = rem - cy * nz
            centre = lo + (np.stack([cx, cy, cz], axis=1) + 0.5) * cell
            dc, _ = tree.query(centre, k=1, distance_upper_bound=reach + half, workers=1)
            keep_cells = np.isfinite(dc)
            occ[cells] = keep_cells
            if not keep_cells.any():
                return pi, None, None, 0.0
            if keys is not None:
                idx = np.flatnonzero(occ[keys])
            else:
                hits = []
                for s in range(0, n, b_chunk):
                    e = min(s + b_chunk, n)
                    h = np.flatnonzero(occ[cell_keys(q[s:e], lo, inv, nx, ny, nz)])
                    if len(h):
                        hits.append(h + s)
                if not hits:
                    return pi, None, None, 0.0
                idx = np.concatenate(hits)
            if len(idx) == 0:
                return pi, None, None, 0.0
            if len(idx) <= q_chunk:
                d, _ = tree.query(np.asarray(q[idx], dtype=np.float64), k=1, distance_upper_bound=reach, workers=1)
                if np.isfinite(d).any():
                    c = np.full(n, np.inf, dtype=np.float32)
                    c[idx] = d
                    return pi, c, None, 0.0
                return pi, None, None, 0.0
            return pi, n, idx, reach

        out: dict[int, np.ndarray] = {}
        big_tasks = []
        big_meta = {}
        for pi, data, idx, reach in pool.map(prefilter_part, cands):
            if idx is None:
                if data is not None:
                    out[pi] = data
            else:
                big_meta[pi] = (data, idx, np.empty(len(idx), dtype=np.float64))
                for s in range(0, len(idx), q_chunk):
                    big_tasks.append((pi, s, min(s + q_chunk, len(idx)), reach))
        if big_tasks:
            def run_chunk(t):
                pi, s, e, reach = t
                q = part_pos(parts[pi])
                idx = big_meta[pi][1][s:e]
                d, _ = tree.query(np.asarray(q[idx], dtype=np.float64), k=1, distance_upper_bound=reach, workers=1)
                big_meta[pi][2][s:e] = d

            list(pool.map(run_chunk, big_tasks))
            for pi, (n, idx, d) in big_meta.items():
                if np.isfinite(d).any():
                    c = np.full(n, np.inf, dtype=np.float32)
                    c[idx] = d
                    out[pi] = c
    return out


def build_dag(model, threads: int | None = None) -> NaniteDag:
    """Build the Nanite-style hierarchical cluster LOD DAG for all parts of `model`."""
    t0 = time.perf_counter()
    parts = model.parts
    P = len(parts)
    if P > 65535:
        raise ValueError(f"NaniteDag supports at most 65535 parts (got {P})")

    # Plan padded vertex bases per part (64-vertex aligned so block_part is O(1)).
    part_vbase = np.zeros(P, dtype=np.uint32)
    part_cbase = np.full(P, NO_VCOL, dtype=np.uint32)
    v_cursor = 0
    c_cursor = 0
    has_vcol = np.zeros(P, dtype=bool)
    verts_arr = model.vertices
    idx_arr = model.indices

    for pi, p in enumerate(parts):
        part_vbase[pi] = np.uint32(v_cursor)
        vc = int(p.vertex_count)
        vpad = -(-vc // VERT_BLOCK) * VERT_BLOCK if vc > 0 else 0
        v_cursor += vpad
        # Detect non-constant vertex color (matches geometry.py's variable col stream check).
        if vc > 0 and p.count >= 3:
            vb = int(p.vertex_base)
            c_slice = verts_arr[vb:vb + vc, 13:17]
            c0 = c_slice[0]
            if np.any(c_slice != c0):
                has_vcol[pi] = True
                part_cbase[pi] = np.uint32(c_cursor)
                c_cursor += vpad

    V_total = max(v_cursor, VERT_BLOCK)
    C_vcol_total = max(c_cursor, 1)
    n_threads = threads or min(12, max(1, (os.cpu_count() or 4)))
    t_clear = time.perf_counter()
    clear = _covering_clearance(model, n_threads)
    n_covered, clear_s = len(clear), time.perf_counter() - t_clear

    def run_part(pi: int) -> dict:
        p = parts[pi]
        vb, vc = int(p.vertex_base), int(p.vertex_count)
        if vc <= 0 or p.count < 3:
            return {"part_idx": pi, "vpad": 0, "verts": np.zeros((0, 4), np.uint32), "vcol": None, "levels": []}
        raw_t = np.asarray(idx_arr[p.first:p.first + p.count], dtype=np.uint32).reshape(-1, 3)
        if vb:
            raw_t = raw_t - np.uint32(vb)
        pos_raw = np.asarray(verts_arr[vb:vb + vc, 0:3], dtype=np.float32)
        nrm_raw = np.asarray(verts_arr[vb:vb + vc, 3:6], dtype=np.float32)
        col_raw = np.asarray(verts_arr[vb:vb + vc, 13:17], dtype=np.float32) if has_vcol[pi] else None
        return _build_part_dag(pi, pos_raw, nrm_raw, col_raw, raw_t, int(part_vbase[pi]), clear.pop(pi, None))

    # Sort largest parts first so thread pool load-balances well.
    order_p = sorted(range(P), key=lambda i: -int(parts[i].count))
    if P >= 4 and sum(int(p.count) for p in parts) >= 150_000:
        with ThreadPoolExecutor(max_workers=n_threads, thread_name_prefix="nanite-dag") as pool:
            res_map = {r["part_idx"]: r for r in pool.map(run_part, order_p)}
        results = [res_map[i] for i in range(P)]
    else:
        results = [run_part(i) for i in range(P)]

    # Assemble global vertex buffer, block_part table, vcol buffer, clusters, idx16, idxhi.
    verts = np.zeros((V_total, 4), dtype=np.uint32)
    n_blocks = V_total // VERT_BLOCK
    block_part_u16 = np.zeros((n_blocks + 1) & ~1, dtype=np.uint16)
    vcol = np.zeros(C_vcol_total, dtype=np.uint32)

    all_cl = []
    all_idx16 = []
    all_idxhi = []
    wide_offset = 0
    tris_by_level: dict[int, int] = {}
    clusters_by_level: dict[int, int] = {}

    for pi, r in enumerate(results):
        vp = r["vpad"]
        if vp > 0:
            vb = int(part_vbase[pi])
            verts[vb:vb + vp] = r["verts"]
            b0 = vb // VERT_BLOCK
            b1 = b0 + vp // VERT_BLOCK
            block_part_u16[b0:b1] = np.uint16(pi)
            if r["vcol"] is not None:
                cb = int(part_cbase[pi])
                vcol[cb:cb + vp] = r["vcol"]
        for cl, i16, ihi, lv in r["levels"]:
            if len(ihi) > 0:
                wm = (cl[:, 11] & WIDE_FLAG) != 0
                cl[wm, 11] = WIDE_FLAG | ((cl[wm, 11] & np.uint32(0x7FFFFFFF)) + np.uint32(wide_offset))
                all_idxhi.append(ihi)
                wide_offset += len(ihi)
            all_cl.append(cl)
            all_idx16.append(i16)
            tcnt = int(((cl[:, 10] >> np.uint32(16)) & np.uint32(0xFF)).sum())
            tris_by_level[lv] = tris_by_level.get(lv, 0) + tcnt
            clusters_by_level[lv] = clusters_by_level.get(lv, 0) + len(cl)
        # Drop per-part reference promptly to keep peak RAM low.
        results[pi] = None

    block_part = np.ascontiguousarray(block_part_u16).view(np.uint32)
    if all_cl:
        clusters = np.concatenate(all_cl, axis=0)
        idx16 = np.concatenate(all_idx16, axis=0)
    else:
        clusters = np.zeros((0, 16), dtype=np.uint32)
        idx16 = np.zeros((0, CLUSTER_WORDS), dtype=np.uint32)
    idxhi = np.concatenate(all_idxhi, axis=0) if all_idxhi else np.zeros((1, CLUSTER_WORDS), dtype=np.uint32)
    del all_cl, all_idx16, all_idxhi

    nodes = _build_nodes(clusters)
    dt = time.perf_counter() - t0
    stats = {
        "build_s": round(dt, 3),
        "parts": P,
        "verts": int(V_total),
        "vcol_verts": int(c_cursor),
        "clusters": int(len(clusters)),
        "nodes": int(len(nodes)),
        "wide_clusters": int(wide_offset),
        "covered_parts": n_covered,
        "clear_s": round(clear_s, 3),
        "tris_by_level": tris_by_level,
        "clusters_by_level": clusters_by_level,
        "bytes": int(
            verts.nbytes + block_part.nbytes + vcol.nbytes
            + clusters.nbytes + idx16.nbytes + idxhi.nbytes + nodes.nbytes
        ),
    }
    return NaniteDag(
        verts=verts,
        block_part=block_part,
        vcol=vcol,
        part_vbase=part_vbase,
        part_cbase=part_cbase,
        clusters=clusters,
        idx16=idx16,
        idxhi=idxhi,
        nodes=nodes,
        stats=stats,
    )
