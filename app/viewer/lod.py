"""Coarser copies of large parts, for drawing them where their triangles are smaller than a pixel.

A model built for close-up study (the kidney goes from the whole organ down to podocyte foot processes) spends most of
its triangles on detail that covers a pixel or less at the opening view. Each large part gets a few coarser index lists
over its own vertices, made by vertex clustering: every vertex is replaced by the first vertex of its grid cell and the
triangles that collapse are dropped. The cell doubles from level to level. The renderer draws the coarsest level whose
cell is no bigger than a pixel at the part's nearest point, so the picture changes by under a pixel.
"""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from threading import Event

import numpy as np

WORKERS = 3                 # threads building parts' levels at once (results do not depend on it)
LEVELS = 4
MIN_TRIANGLES = 2000        # smaller parts cost little at any distance
MIN_KEEP = 50               # a level never takes a part below this many triangles
MIN_GAIN = 0.8              # a level is kept only if it drops at least a fifth of the triangles
_BITS = 21                  # grid coordinates per axis packed into one int64 key
_AXES = (1 << (2 * _BITS)) | (1 << _BITS) | 1
_BLOCK = 128 * 1024
REFERENCE_PIXELS = 1000     # a part gets levels only if its finest one is under a pixel with the whole model this
                            # many pixels across (about the opening view); other parts would draw in full anyway


class PartLod:
    """One part's coarser levels: the cell size of each (in the part's own units) and its triangles."""

    __slots__ = ("cells", "indices")

    def __init__(self, cells, indices):
        self.cells = cells          # (LEVELS,) float64, non-decreasing
        self.indices = indices      # LEVELS uint32 arrays (a level that gained nothing repeats the one before)


def _triangle_keys(t, n):
    """Rotate non-collapsed triangles to start at their smallest cell, keeping winding."""
    x, y, z = t.T
    a = np.minimum(np.minimum(x, y), z)
    b = np.where(a == x, y, np.where(a == y, z, x))
    c = x + y + z - a - b                # cell numbers are below 2**21
    return (a.astype(np.int64) * n + b) * n + c


def _cell_keys(local, cell, check):
    """Pack the finest grid once, with bounded scratch even on multi-million vertex parts."""
    lo = local.min(0)
    keys = np.empty(len(local), np.int64)
    for start in range(0, len(local), _BLOCK):
        if check is not None:
            check()
        q = np.floor((local[start:start + _BLOCK] - lo) / cell).astype(np.int64)
        if int(q.max()) >= 1 << _BITS or int(q.min()) < 0:
            return None
        keys[start:start + len(q)] = (q[:, 0] << (2 * _BITS)) | (q[:, 1] << _BITS) | q[:, 2]
    return keys


def _group_cells(keys, representatives):
    """Return occupied keys, earliest original vertex per key and the input-to-cell map."""
    order = np.argsort(keys, kind="stable")
    ordered = keys[order]
    new = np.empty(len(order), dtype=bool)
    new[0] = True
    new[1:] = ordered[1:] != ordered[:-1]
    starts = np.flatnonzero(new)
    if representatives is None:
        first = order[starts]
    else:
        # Child cells are in key order. Their first vertices need not be in source order.
        first = np.minimum.reduceat(representatives[order], starts)
    inverse = np.empty(len(order), dtype=np.uint32)
    inverse[order] = np.cumsum(new, dtype=np.uint32) - 1
    return ordered[starts], first, inverse


def _contract(tris, base, inverse, n, check):
    """Map surviving faces to parent cells in source order, including their original winding."""
    t = np.empty(tris.shape, np.uint32)
    used = 0
    for start in range(0, len(tris), _BLOCK):
        if check is not None:
            check()
        block = tris[start:start + _BLOCK]
        faces = inverse[block - base if base else block]
        a, b, c = faces.T
        kept = faces[(a != b) & (b != c) & (a != c)]
        t[used:used + len(kept)] = kept
        used += len(kept)
    t = t[:used]
    if n < (1 << _BITS) and used:
        keys = _triangle_keys(t, n)
        order = np.argsort(keys, kind="stable")
        ordered = keys[order]
        keep = np.ones(used, dtype=bool)
        keep[order[1:]] = ordered[1:] != ordered[:-1]
        t = t[keep]
    return t


def part_levels(pos, tris, vertex_base, vertex_count, max_cell=np.inf, check=None):
    """The coarser levels of one part (``tris``: (n, 3) global vertex indices), or None if it gains nothing or its
    finest level's cell (in the part's units) would be larger than ``max_cell``."""
    if len(tris) < MIN_TRIANGLES or vertex_count <= 0:
        return None
    if int(tris.min()) < vertex_base or int(tris.max()) >= vertex_base + vertex_count:
        return None             # the part shares vertices outside its own range
    local = pos[vertex_base:vertex_base + vertex_count]
    sample = tris[::max(1, len(tris) // 20000)]
    cell = 2.0 * float(np.median(np.linalg.norm(pos[sample[:, 0]] - pos[sample[:, 1]], axis=1)))
    if not np.isfinite(cell) or cell <= 0.0 or cell > max_cell:
        return None
    keys = _cell_keys(local, cell, check)
    if keys is None:
        return None
    first, t, cells, out = None, tris, [], []
    kept_count = len(tris)
    for k in range(LEVELS):
        if check is not None:
            check()
        # The grids are nested. Clear one bit on each axis to merge children. A collapsed
        # triangle stays collapsed and cyclic duplicates stay identical in every parent.
        # Keep even unreferenced cells: they may own a parent's earliest original vertex.
        if k:
            keys &= ~(_AXES << (k - 1))
        keys, first, inverse = _group_cells(keys, first)
        t = _contract(t, vertex_base if k == 0 else 0, inverse, len(first), check)
        del inverse
        if len(t) >= MIN_KEEP and len(t) < MIN_GAIN * kept_count:
            kept_count = len(t)
            cur = (first + vertex_base).astype(np.uint32)[t].reshape(-1)
            cur_cell = cell * (1 << k)
        elif not out:
            return None
        else:
            cur_cell = cells[-1]
        cells.append(cur_cell)
        out.append(cur)
        if len(t) < MIN_KEEP:
            cells.extend([cur_cell] * (LEVELS - len(cells)))
            out.extend([cur] * (LEVELS - len(out)))
            break
    return PartLod(np.array(cells), out)


def build(model, check=None):
    """{part id: PartLod} for the parts of ``model`` that gain from coarser levels. Textured parts are left alone
    (clustering would smear their texture across seams), and so is an animated model (its vertices move)."""
    if model.anim_vertices is not None or model.vertices is None:
        return {}
    pos = model.vertices[:, :3]
    pixel = float(np.linalg.norm(np.asarray(model.bounds_max) - np.asarray(model.bounds_min))) / REFERENCE_PIXELS

    def one(p, check_part):
        tris = model.indices[p.first:p.first + p.count].reshape(-1, 3)
        scale = float(np.max(np.linalg.norm(model.part_matrix(p)[:3, :3], axis=0)))
        return part_levels(pos, tris, p.vertex_base, p.vertex_count, pixel / max(scale, 1e-12), check_part)

    todo = []
    for p in model.parts:
        if check is not None:
            check()
        if p.count < 3 * MIN_TRIANGLES or p.look.texture is not None:
            continue
        todo.append(p)
    out = {}
    # Each part is independent and numpy's sorts release the GIL: a few workers cut the wait on big models.
    # Refill as workers finish. A slow first part must not block the rest of the queue.
    workers = min(WORKERS, len(todo))
    if workers > 1:
        stop = Event()

        def check_worker():
            if stop.is_set():
                raise InterruptedError("detail level build stopped")

        pool = ThreadPoolExecutor(workers, thread_name_prefix="model-lod")
        pending = {}
        remaining = iter(todo)
        try:
            for _ in range(workers):
                p = next(remaining)
                pending[pool.submit(one, p, check_worker)] = p
            while pending:
                if check is not None:
                    check()
                finished, _ = wait(pending, timeout=0.05 if check is not None else None,
                                   return_when=FIRST_COMPLETED)
                if check is not None:
                    check()  # cancellation may have arrived during the final wait
                for future in finished:
                    q = pending.pop(future)
                    lod = future.result()
                    if lod is not None:
                        out[q.id] = lod
                    p = next(remaining, None)
                    if p is not None:
                        pending[pool.submit(one, p, check_worker)] = p
        except BaseException:
            stop.set()
            pool.shutdown(wait=False, cancel_futures=True)
            raise
        pool.shutdown()
        return {p.id: out[p.id] for p in todo if p.id in out}
    for p in todo:
        if check is not None:
            check()
        lod = one(p, check)
        if check is not None:
            check()
        if lod is not None:
            out[p.id] = lod
    return out
