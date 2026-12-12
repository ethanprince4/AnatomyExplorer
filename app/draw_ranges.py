"""What the whole-body renderer has to send to the GPU in a frame.

The atlas keeps every structure in one vertex buffer and one index buffer. Drawing the whole index buffer in each
pass costs the same whatever is on screen, so the renderer asks this module which structures a pass can touch and
draws only their index ranges, in buffer order.

The answer is always a superset of what the shaders would keep: the vertex shader still tests visibility, opacity
and selection for every vertex it is given, and the GPU still clips. A structure is left out only when it cannot
produce a pixel in that pass (hidden, wrong pass, wholly outside the view, wholly cut away), and what is left is
drawn in the same order as before, so the picture is the same to the last bit.

Nothing here needs OpenGL. DrawRanges.build returns None when the layout of a dataset cannot be proved (index
ranges that overlap or leave gaps, vertices of a structure that are not one block tagged with its id); the renderer
then draws the whole buffer as it always did.
"""
from __future__ import annotations

import numpy as np

VERTEX_STRIDE = 28            # "3f 3f u2 u2": position, normal, structure id, material id
OBJ_OFFSET = 24
OPAQUE_ALPHA = 0.995          # GEOMETRY_VS: transparent = alpha < 0.995
ALPHA_BAND = 1e-4             # a structure this close to the limit goes to both passes; the shader decides
F_VISIBLE, F_GHOST, F_SELECTED, F_NOCLIP = 1, 2, 4, 64
REL_TOL = 1e-5                # about 40 x the rounding of a float32 matrix product

# the six sides of the view volume as rows applied to the view-projection matrix: a point is beyond a side when
# (side @ vp) @ (x, y, z, 1) > 0, that is x > w, -x > w, y > w, -y > w, z > w, -z > w
_SIDES = np.array([[s if a == k else 0.0 for k in range(3)] + [-1.0] for a in range(3) for s in (1.0, -1.0)])
_CORNERS = np.array([[i & 1, (i >> 1) & 1, (i >> 2) & 1] for i in range(8)], dtype=bool)


def _coordinates(vb, nv):
    """x, y and z of every vertex as three strided 1-D views of the vertex bytes.

    Boxes are reduced one coordinate at a time: numpy holds the GIL through a whole 2-D reduceat (tens of
    milliseconds on the atlas), and these builds run on a thread beside the GUI thread."""
    return [np.ndarray((nv,), dtype="<f4", buffer=vb, offset=4 * k, strides=(VERTEX_STRIDE,)) for k in range(3)]


class DrawRanges:
    def __init__(self):
        self.n = 0
        self.first = self.count = None            # per structure, in indices
        self.order = None                         # structures that have triangles, in index-buffer order
        self.sorted_first = self.sorted_end = None
        self.box_min = self.box_max = None        # float64 (n, 3), from the vertex buffer itself
        self.box_ok = None                        # finite box: may be tested against the view
        self.center = self.half = None            # of the boxes, (n, 3)
        self.extent = None                        # largest |coordinate| per axis over all boxes, and 1 for w
        self.alpha_min = self.alpha_max = None    # material alpha range over the structure's vertices
        self.triangles = 0

    # ------------------------------------------------------------------ load
    @classmethod
    def build(cls, structures, materials, vertices, indices):
        """Ranges, boxes and material alphas for a dataset, or None when its layout cannot be proved."""
        try:
            return cls._build(structures, materials, vertices, indices)
        except Exception:               # noqa: BLE001 - any doubt about the layout means: draw the whole buffer
            return None

    @classmethod
    def _build(cls, structures, materials, vertices, indices):
        n = len(structures)
        vb = np.frombuffer(vertices, dtype=np.uint8)
        ib = np.frombuffer(indices, dtype=np.uint8)
        if n == 0 or len(vb) % VERTEX_STRIDE or len(ib) % 4 or not len(vb) or not len(ib):
            return None
        nv = len(vb) // VERTEX_STRIDE
        idx = ib.view("<u4")
        first = np.array([s["i_start"] for s in structures], dtype=np.int64)
        count = np.array([s["i_count"] for s in structures], dtype=np.int64)
        if (count < 0).any() or (count % 3).any() or (first < 0).any():
            return None
        order = np.flatnonzero(count > 0)
        order = order[np.argsort(first[order], kind="stable")]
        if not len(order):
            return None
        f, c = first[order], count[order]
        # the ranges must tile the index buffer exactly: no gap (it would not be drawn), no overlap (drawn twice)
        if f[0] != 0 or f[-1] + c[-1] != len(idx) or (f[1:] != f[:-1] + c[:-1]).any():
            return None

        # runs of vertices that share a structure id and a material (a muscle and its tendon are two materials)
        tag = np.ndarray((nv,), dtype="<u4", buffer=vb, offset=OBJ_OFFSET, strides=(VERTEX_STRIDE,))
        starts = np.concatenate(([0], np.flatnonzero(tag[1:] != tag[:-1]) + 1))
        if len(starts) > max(64 * n + 1024, nv // 8):
            return None
        ends = np.concatenate((starts[1:], [nv]))
        run_obj = (tag[starts] & 0xFFFF).astype(np.int64)
        run_mat = (tag[starts] >> 16).astype(np.int64)
        if run_obj.max() >= n or run_mat.max() >= len(materials):
            return None
        v_lo = np.full(n, nv, dtype=np.int64)
        v_hi = np.zeros(n, dtype=np.int64)
        v_len = np.zeros(n, dtype=np.int64)
        np.minimum.at(v_lo, run_obj, starts)
        np.maximum.at(v_hi, run_obj, ends)
        np.add.at(v_len, run_obj, ends - starts)
        has_v = v_len > 0
        if (v_hi[has_v] - v_lo[has_v] != v_len[has_v]).any():      # a structure's vertices are not one block
            return None
        # every index of a structure's range must point into that structure's own block of vertices
        i_min = np.minimum.reduceat(idx, f)
        i_max = np.maximum.reduceat(idx, f)
        if not has_v[order].all() or (i_min < v_lo[order]).any() or (i_max >= v_hi[order]).any():
            return None

        self = cls()
        self.n, self.first, self.count, self.order = n, first, count, order
        self.sorted_first, self.sorted_end = f, f + c
        self.triangles = int(c.sum() // 3)
        alpha = np.array([m["alpha"] for m in materials], dtype=np.float32)[run_mat]
        self.alpha_min = np.full(n, np.inf, dtype=np.float32)
        self.alpha_max = np.full(n, -np.inf, dtype=np.float32)
        np.minimum.at(self.alpha_min, run_obj, alpha)
        np.maximum.at(self.alpha_max, run_obj, alpha)

        # boxes from the positions that are drawn (the blocks tile the vertex buffer in v_lo order)
        blocks = np.flatnonzero(has_v)
        blocks = blocks[np.argsort(v_lo[blocks], kind="stable")]
        # one coordinate at a time (_coordinates)
        cuts = v_lo[blocks]
        self.box_min = np.zeros((n, 3))
        self.box_max = np.zeros((n, 3))
        for k, coord in enumerate(_coordinates(vb, nv)):
            self.box_min[blocks, k] = np.minimum.reduceat(coord, cuts)
            self.box_max[blocks, k] = np.maximum.reduceat(coord, cuts)
        self._finish_boxes(has_v)
        return self

    def _finish_boxes(self, has_v):
        ok = has_v & np.isfinite(self.box_min).all(axis=1) & np.isfinite(self.box_max).all(axis=1)
        self.box_ok = ok
        lo = np.where(ok[:, None], self.box_min, 0.0)
        hi = np.where(ok[:, None], self.box_max, 0.0)
        self.center = (lo + hi) * 0.5
        self.half = (hi - lo) * 0.5
        ext = np.maximum(np.abs(lo).max(axis=0), np.abs(hi).max(axis=0)) if ok.any() else np.zeros(3)
        self.extent = np.append(ext, 1.0)
        self.scene_corners = None
        if ok.any() and np.all(ok == has_v):
            corners = np.ones((8, 4))
            corners[:, :3] = np.where(_CORNERS, hi[ok].max(axis=0), lo[ok].min(axis=0))
            self.scene_corners = corners

    # ------------------------------------------------------------------ frame
    def projected_bounds(self, vp):
        """Conservative NDC bounds when the *entire* dataset is inside the frustum, else None.

        With positive clip w, each perspective coordinate attains its extrema at corners. Include the
        float32 dot-product uncertainty in the numerator and denominator before taking the bounds.
        A contained scene needs no per-structure view test, even when the camera has just rotated.
        """
        if self.scene_corners is None:
            return None
        vp = np.asarray(vp, dtype=np.float64)
        p = self.scene_corners @ vp.T
        tol = REL_TOL * (np.abs(vp) @ self.extent) + 1e-12
        w = p[:, 3:] - tol[3]
        if not (np.abs(p[:, :3]) + tol[:3] < w).all():
            return None
        xy = p[:, :2] / p[:, 3:]
        # |xy| < 1, so the change in xy when w is rounded is at most tol[3] / w.
        margin = (tol[:2] + tol[3]) / w
        return (xy - margin).min(axis=0), (xy + margin).max(axis=0)

    @staticmethod
    def ao_region(bounds, size):
        """Scissor for both AO passes. Leave room for bilinear blur taps, including wrap at texture edges."""
        if bounds is None:
            return None
        start, end = [], []
        for lo, hi, length in zip(*bounds, size):
            a, b = int((lo + 1) * 0.5 * length) - 4, int((hi + 1) * 0.5 * length) + 5
            if a <= 0 or b >= length:
                a, b = 0, length
            start.append(a)
            end.append(b)
        x, y = start
        w, h = end[0] - x, end[1] - y
        if w * h > 0.75 * size[0] * size[1]:
            return None
        return x, y, w, h

    def part_regions(self, vp, ids, size):
        """Padded pixel rectangle of each part, or None for a full clear if its projection is uncertain.

        Used for slice parity only, where all of a visible part's vertices are kept. Compute all eight
        projected corners together and allow for float32 errors even at the edges of a zoomed-in view.
        """
        if not len(ids):
            return []
        vp = np.asarray(vp, dtype=np.float64)
        xyz = np.where(_CORNERS, self.box_max[ids, None, :], self.box_min[ids, None, :])
        p = xyz @ vp[:, :3].T + vp[:, 3]
        tol = REL_TOL * (np.abs(vp) @ self.extent) + 1e-12
        valid = self.box_ok[ids] & (p[:, :, 3] > tol[3]).all(axis=1)
        if not valid.any():
            return [None] * len(ids)
        p = p[valid]
        w = p[:, :, 3:]
        xy = p[:, :, :2] / w
        margin = (tol[:2] + np.abs(xy) * tol[3]) / (w - tol[3])
        scale = 0.5 * np.asarray(size)
        lo = np.clip(((xy - margin).min(axis=1) + 1) * scale - 2, 0, np.asarray(size) - 1).astype(int)
        hi = np.clip(((xy + margin).max(axis=1) + 1) * scale + 3, 1, size).astype(int)
        rects = iter(np.column_stack((lo, hi - lo)).tolist())
        return [tuple(next(rects)) if ok else None for ok in valid]

    def _least(self, rows):
        """Smallest value of rows @ (x, y, z, 1) over each structure's box: (n, len(rows))."""
        return self.center @ rows[:, :3].T + rows[:, 3] - self.half @ np.abs(rows[:, :3]).T

    def outside_view(self, vp):
        """True for structures whose box lies wholly beyond one side of the view volume (-w <= x, y, z <= w)."""
        vp = np.asarray(vp, dtype=np.float64)
        rows = _SIDES @ vp
        tol = REL_TOL * (np.abs(_SIDES) @ (np.abs(vp) @ self.extent)) + 1e-12   # from the largest sum of |terms|
        return (self._least(rows) > tol).any(axis=1) & self.box_ok

    def inside_view(self, vp):
        """True for structures whose box lies wholly inside the view volume, by the margin outside_view uses."""
        vp = np.asarray(vp, dtype=np.float64)
        rows = _SIDES @ vp
        tol = REL_TOL * (np.abs(_SIDES) @ (np.abs(vp) @ self.extent)) + 1e-12
        most = self.center @ rows[:, :3].T + rows[:, 3] + self.half @ np.abs(rows[:, :3]).T
        return (most < -tol).all(axis=1) & self.box_ok

    def cut_away(self, clip, flags):
        """True for structures a section removes completely (shaders.clipped is true at every point of the box)."""
        planes = np.asarray(clip[0], dtype=np.float32).astype(np.float64).reshape(-1, 4)
        mode = int(clip[2]) if len(clip) > 2 else 0
        active = [i for i in range(min(3, len(planes))) if int(clip[1][i]) == 1]
        if not active:
            return np.zeros(self.n, dtype=bool)
        rows = -planes[active]                                       # removed where plane @ p < 0
        tol = REL_TOL * (np.abs(rows) @ self.extent) + 1e-9
        gone = self._least(rows) > tol
        gone = gone.all(axis=1) if mode == 1 else gone.any(axis=1)
        return gone & self.box_ok & ((np.asarray(flags) & F_NOCLIP) == 0)

    def classify(self, flags, opacity, ghost_alpha):
        """(drawable, may be opaque, may be transparent, selected) per structure, from the state texture's values."""
        flags = np.asarray(flags, dtype=np.int64)
        opacity = np.asarray(opacity, dtype=np.float32)
        live = ((flags & F_VISIBLE) != 0) & (self.count > 0)
        a0, a1 = self.alpha_min * opacity, self.alpha_max * opacity
        lo, hi = np.minimum(a0, a1), np.maximum(a0, a1)
        ghost = (flags & F_GHOST) != 0
        g = np.float32(ghost_alpha)
        lo = np.where(ghost, np.minimum(lo, g), lo)
        hi = np.where(ghost, np.minimum(hi, g), hi)
        # not (x < limit) rather than x >= limit: a NaN alpha is opaque in the shader too
        return (live, ~(hi < OPAQUE_ALPHA - ALPHA_BAND), ~(lo >= OPAQUE_ALPHA + ALPHA_BAND),
                (flags & F_SELECTED) != 0)

    def passes(self, flags, opacity, ghost_alpha, vp=None, clip=None):
        """Boolean masks (opaque, transparent, selection mask) of the structures each pass has to be given.

        flags, opacity: per structure, as packed for the state texture (row 0 alpha, row 1 red).
        vp, clip: leave out to skip the view test or the section test (an animated model moves its vertices).
        """
        live, opaque, transparent, selected = self.classify(flags, opacity, ghost_alpha)
        if vp is not None:
            live = live & ~self.outside_view(vp)
        if clip is not None:
            live = live & ~self.cut_away(clip, flags)
        return live & opaque, live & transparent, live & selected

    def runs(self, mask):
        """(first index, index count) of the draws for the structures in mask: neighbours in the buffer are joined."""
        m = mask[self.order]
        edge = np.diff(np.concatenate(([False], m, [False])).astype(np.int8))
        start, stop = np.flatnonzero(edge == 1), np.flatnonzero(edge == -1)
        first = self.sorted_first[start]
        return first, self.sorted_end[stop - 1] - first

    @staticmethod
    def bridge(first, count, limit, max_draws=None):
        """Join the smallest gaps first. On the loop path, spend extra draws to avoid large hidden meshes."""
        if len(first) <= limit:
            return first, count
        end = first + count
        gaps = first[1:] - end[:-1]
        if max_draws is not None:
            # A fixed 64 draws can nearly double the triangles of an isolated system. Keep gaps of at
            # least 4096 triangles where possible, with a hard ceiling on the number of GL calls.
            limit = max(limit, min(max_draws, 1 + int(np.count_nonzero(gaps >= 3 * 4096))))
            if limit >= len(first):
                return first, count
        keep = np.sort(np.argsort(gaps, kind="stable")[len(gaps) - (limit - 1):])     # the largest gaps stay gaps
        start = np.concatenate(([0], keep + 1))
        stop = np.concatenate((keep, [len(first) - 1]))
        return first[start], end[stop] - first[start]

    @staticmethod
    def commands(first, count):
        """glMultiDrawElementsIndirect records: count, instances, first index, base vertex, base instance."""
        cmd = np.zeros((len(first), 5), dtype="<u4")
        cmd[:, 0], cmd[:, 1], cmd[:, 2] = count, 1, first
        return cmd


CHUNK_TRIANGLES = 4096        # triangles in one piece of a structure (the unit that is hidden when it is covered)
CHUNK_BLOCK = 1 << 18         # indices looked up at a time while the boxes are measured (short holds of the GIL)


class Chunks:
    """The structures' index ranges cut into pieces of CHUNK_TRIANGLES triangles, each with its own box.

    A piece is what the renderer leaves out when it is covered by what lies in front of it (app/renderer.py,
    _draw_opaque_covered). The pieces tile the index buffer in buffer order, so any choice of pieces is drawn in
    the order the whole buffer would be drawn in. The boxes come from the positions the piece's triangles use.
    """

    def __init__(self):
        self.n = 0
        self.first = self.count = None            # per piece, in indices, in buffer order
        self.end = None
        self.struct = None                        # the structure a piece belongs to
        self.center = self.half = None            # float64 (n, 3)
        self.box_ok = None
        self.extent = None

    @classmethod
    def build(cls, ranges, vertices, indices, size=CHUNK_TRIANGLES):
        """Pieces and boxes for a dataset whose layout DrawRanges has proved, or None on any doubt."""
        try:
            return cls._build(ranges, vertices, indices, int(size))
        except Exception:               # noqa: BLE001 - no pieces means: nothing is hidden for being covered
            return None

    @classmethod
    def _build(cls, ranges, vertices, indices, size):
        if ranges is None or size < 1:
            return None
        vb = np.frombuffer(vertices, dtype=np.uint8)
        idx = np.frombuffer(indices, dtype=np.uint8).view("<u4")
        nv = len(vb) // VERTEX_STRIDE
        step = 3 * size
        f, e = ranges.sorted_first, ranges.sorted_end
        pieces = (e - f + step - 1) // step                     # per structure, in buffer order
        owner = np.repeat(ranges.order, pieces)
        base = np.repeat(f, pieces)
        k = np.arange(int(pieces.sum())) - np.repeat(np.cumsum(pieces) - pieces, pieces)
        first = base + k * step
        end = np.minimum(first + step, np.repeat(e, pieces))
        if first[0] != 0 or end[-1] != len(idx) or (first[1:] != end[:-1]).any() or (end <= first).any():
            return None
        self = cls()
        self.n, self.first, self.end, self.count, self.struct = len(first), first, end, end - first, owner
        coords = _coordinates(vb, nv)
        lo = np.empty((self.n, 3), dtype=np.float32)
        hi = np.empty((self.n, 3), dtype=np.float32)
        a = 0
        while a < self.n:                                        # a block of whole pieces at a time
            b = max(int(np.searchsorted(end, first[a] + CHUNK_BLOCK, side="right")), a + 1)
            used = idx[first[a]:end[b - 1]]
            cuts = first[a:b] - first[a]
            for k, coord in enumerate(coords):                   # one coordinate at a time (_coordinates)
                p = coord[used]
                lo[a:b, k] = np.minimum.reduceat(p, cuts)
                hi[a:b, k] = np.maximum.reduceat(p, cuts)
            a = b
        ok = np.isfinite(lo).all(axis=1) & np.isfinite(hi).all(axis=1)
        self.box_ok = ok
        lo = np.where(ok[:, None], lo, 0.0).astype(np.float64)
        hi = np.where(ok[:, None], hi, 0.0).astype(np.float64)
        self.center, self.half = (lo + hi) * 0.5, (hi - lo) * 0.5
        ext = np.maximum(np.abs(lo).max(axis=0), np.abs(hi).max(axis=0)) if ok.any() else np.zeros(3)
        self.extent = np.append(ext, 1.0)
        return self

    def _least(self, rows, pad=None, sel=None):
        """Smallest value of row @ (x, y, z, 1) over each piece's box (grown by pad on every side): one array a row.
        sel: the pieces to look at (indices), all when left out.

        Matrix-vector products on purpose: on tens of thousands of pieces the matrix-matrix product spends over a
        millisecond a call starting its threads.
        """
        out = []
        center, half = (self.center, self.half) if sel is None else (self.center[sel], self.half[sel])
        for row in np.ascontiguousarray(rows, dtype=np.float64):
            size = np.abs(row[:3])
            v = center @ row[:3]
            v -= half @ size
            v += row[3]
            if pad is not None:
                v -= pad * size.sum()
            out.append(v)
        return out

    def outside_view(self, vp, maybe=None):
        """As DrawRanges.outside_view, per piece.

        maybe: per structure, False where the whole structure is in view (DrawRanges.inside_view). Its pieces lie
        inside its box, so they cannot be outside and are not looked at: the answer is the same, sooner.
        """
        vp = np.asarray(vp, dtype=np.float64)
        rows = _SIDES @ vp
        tol = REL_TOL * (np.abs(_SIDES) @ (np.abs(vp) @ self.extent)) + 1e-12
        sel = None if maybe is None else np.flatnonzero(np.asarray(maybe)[self.struct])
        beyond = np.zeros(self.n if sel is None else len(sel), dtype=bool)
        if len(beyond):
            for v, t in zip(self._least(rows, sel=sel), tol):
                beyond |= v > t
        if sel is None:
            return beyond & self.box_ok
        out = np.zeros(self.n, dtype=bool)
        out[sel] = beyond
        return out & self.box_ok

    def cut_away(self, clip, flags):
        """As DrawRanges.cut_away, per piece; flags are per structure."""
        planes = np.asarray(clip[0], dtype=np.float32).astype(np.float64).reshape(-1, 4)
        mode = int(clip[2]) if len(clip) > 2 else 0
        active = [i for i in range(min(3, len(planes))) if int(clip[1][i]) == 1]
        if not active:
            return np.zeros(self.n, dtype=bool)
        rows = -planes[active]
        tol = REL_TOL * (np.abs(rows) @ self.extent) + 1e-9
        beyond = [v > t for v, t in zip(self._least(rows), tol)]
        gone = np.logical_and.reduce(beyond) if mode == 1 else np.logical_or.reduce(beyond)
        return gone & self.box_ok & ((np.asarray(flags)[self.struct] & F_NOCLIP) == 0)

    def padding(self, vp, pad):
        """World distance each box is grown by before it is tested: pad * (largest clip w over the box) + a floor.

        The box shader (renderer.BOX_VS) computes the same in float32; the floor and the pixel of padding cover the
        difference, the rounding of the positions and the steps of the depth buffer.
        """
        w = np.asarray(vp, dtype=np.float64)[3]
        far = self.center @ w[:3] + w[3] + self.half @ np.abs(w[:3])
        return pad * np.maximum(far, 0.0) + BOX_FLOOR * float(self.extent[:3].max() + 1.0)

    def at_near(self, vp, pad):
        """True for pieces whose grown box reaches the near side of the view volume or has no usable box.

        Such a box cannot be tested by drawing it (the GPU would cut its front off), so its piece is always drawn.
        """
        vp = np.asarray(vp, dtype=np.float64)
        row = (vp[2] + vp[3])[None, :]                           # z + w >= 0 inside the view volume
        grown = 2.0 * self.padding(vp, pad)                      # twice what the shader uses: on the safe side
        tol = REL_TOL * float(np.abs(row[0]) @ self.extent) + 1e-12
        return (self._least(row, grown)[0] <= tol) | ~self.box_ok

    def runs(self, mask):
        """(first index, index count) of the draws for the pieces in mask: neighbours in the buffer are joined."""
        edge = np.diff(np.concatenate(([False], mask, [False])).astype(np.int8))
        start, stop = np.flatnonzero(edge == 1), np.flatnonzero(edge == -1)
        first = self.first[start]
        return first, self.end[stop - 1] - first


BOX_FLOOR = 2e-5              # of the scene size (plus 1): least padding of a tested box, in world units
