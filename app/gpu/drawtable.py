"""The frame's draw list from per-part arrays (numpy only, no GPU object): which parts a frame draws, in which order,
and the rows of the draw table (tables.wgsl, DRAW_FLOATS floats per draw slot).

The renderer used to walk the model's parts in Python on every frame (a visibility test, a level lookup, a sort tuple
and about ten row writes per part). Here the per-part facts live in arrays: PartStatics for what is fixed while a model
is on the GPU, and the functions below turn the frame's state (shown items, x-ray, opacity, chosen levels, transforms,
look records) into the same table with array operations. renderer.py keeps the result and reuses it while its inputs
are unchanged (FrameDraws.same).

Draw order: by the GL renderer's index-buffer span start of the drawn level, then by part index (geometry.gl_order_keys).
A draw of more than 2**bits triangles is split over consecutive slots; a visibility id is (slot << bits) | primitive.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field

import numpy as np

DRAW_FLOATS = 40
DRAW_NOCLIP, DRAW_MIRRORED, DRAW_SELECTED = 1, 2, 4
XF_FLOATS = 28                           # of a row: the model matrix (16, column major), then the normal matrix (3 x vec4)


class SlotError(RuntimeError):
    """The frame's draw slots do not fit a 32-bit visibility id (args[0]: the slot count at 8 primitive bits)."""


def _material_equal(a, b):
    """Some procedural looks supply NumPy colours, including inside nested recipes."""
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.array_equal(a, b)
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_material_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_material_equal(x, y) for x, y in zip(a, b))
    return a == b


class PartStatics:
    """Per part, fixed while a model is on the GPU. ``first`` / ``count`` / ``key`` are (parts, levels): the index range
    and the GL order key of every level, level 0's where a part has no such level (the renderer falls back to it)."""

    def __init__(self, parts, geom):
        n = len(parts)
        levels = max([1] + [len(r) for r in geom.ranges[:n]] + [len(k) for k in geom.gl_keys[:n]])
        self.n, self.levels = n, levels
        self.index_of = {p.id: i for i, p in enumerate(parts)}
        self.item = np.fromiter((p.item for p in parts), dtype=np.int64, count=n)
        self.page = np.asarray(geom.page_of, dtype=np.int64).reshape(-1)[:n].copy()
        self.first = np.zeros((n, levels), dtype=np.int64)
        self.count = np.zeros((n, levels), dtype=np.int64)
        self.key = np.zeros((n, levels), dtype=np.int64)
        for i in range(n):
            rng, keys = geom.ranges[i], geom.gl_keys[i]
            for k in range(levels):
                self.first[i, k], self.count[i, k] = rng[k] if k < len(rng) else rng[0]
                self.key[i, k] = keys[k] if k < len(keys) else keys[0]
        anim = getattr(geom, "anim_base", None)
        self.anim = (np.asarray(anim).reshape(-1)[:n] >= 0) if anim is not None else np.zeros(n, dtype=bool)
        self.set_materials(parts)
        # The usual level-0 list is already in GL order. A subset in model order keeps that property.
        self.ordered = bool(np.all(self.key[1:, 0] >= self.key[:-1, 0]))
        self.complete = bool(np.all(self.count[:, 0] >= 3) and np.all(self.page >= 0))

    def set_materials(self, parts):
        # Keep the small mutable look dictionaries separate from immutable geometry. In particular
        # stripe and mottle recipes can be edited in place, and a Look can be shared by many parts.
        self.materials = deepcopy([(p.role, vars(p.look)) for p in parts])
        self.see_through = np.fromiter((p.role == "covering" or bool(p.look.translucent) for p in parts),
                                       dtype=bool, count=self.n)

    def materials_changed(self, parts):
        # Dictionary equality compares the usual scalar/tuple fields in C. No new look keys or
        # packed records are constructed on an ordinary camera frame.
        for p, (role, look) in zip(parts, self.materials):
            try:
                if p.role != role or p.look.__dict__ != look:
                    return True
            except ValueError:  # multi-element arrays have no scalar truth value
                if not _material_equal(vars(p.look), look):
                    return True
        return False


class PartTransforms:
    """The standard ViewerModel transforms, split at the point where the per-frame translations are added.

    A separation or reveal changes translation only. Keep the exact node matrices, scale, determinant and
    (lazily, for drawn parts only) inverse of the linear part until a rest transform changes. The scalar
    renderer path remains available for models that supply their own part transforms or bounds.
    """

    def __init__(self, model):
        parts = model.parts
        n = len(parts)
        self.nodes = [p.node for p in parts]
        self.rest = np.asarray([model.node_matrix(node) for node in self.nodes]).reshape(n, 4, 4)
        self.centre = np.ones((n, 4, 1), dtype=np.float64)
        self.centre[:, :3, 0] = [p.local_centre for p in parts]
        self.scale = np.linalg.norm(self.rest[:, :3, :3], axis=1).max(axis=1)
        self.radius = self.scale * np.asarray([p.local_radius for p in parts], dtype=np.float64)
        self.flip = (np.linalg.det(self.rest[:, :3, :3]) < 0).astype(np.int64)
        self.have = np.zeros(n, dtype=bool)
        self.inverse = np.empty((n, 3, 3), dtype=np.float32)

    def frame(self, model, item, clip):
        """As ViewerModel.part_matrix / part_sphere. Keep both additions in order and transform the
        homogeneous local centre *after* translation, including for offscreen parts (frustum and LOD).
        """
        M = self.rest
        if model.node_offsets or model.item_offsets is not None:
            M = M.copy()
            moved = np.zeros(len(item), dtype=bool)
            if model.node_offsets:
                offsets = model.node_offsets
                moved = np.fromiter(map(offsets.__contains__, self.nodes), bool, len(item))
                if moved.any():
                    M[moved, :3, 3] += [offsets[node] for node in self.nodes if node in offsets]
            if model.item_offsets is not None:
                ex = model.item_offsets[item]
                np.add(M[:, :3, 3], ex, out=M[:, :3, 3], where=(moved | ex.any(axis=1))[:, None])
        centres = (M @ self.centre)[:, :3, 0].copy()
        weights = model.node_weights
        weight = np.fromiter((weights.get(node, 0.0) for node in self.nodes), np.float64, len(item))
        noclip = (np.frombuffer(clip, dtype=np.uint8)[item] == 0).astype(np.int64)
        return (centres, self.radius), dict(M=M, flip=self.flip, weight=weight, noclip=noclip)

    def fill_rows(self, xa, miss):
        need = miss[~self.have[miss]]
        if len(need):
            self.inverse[need] = np.linalg.inv(self.rest[need, :3, :3])
            self.have[need] = True
        # The transpose of the inverse transpose is the inverse itself, padded out to three vec4s.
        row = xa["row"]
        row[miss, :16] = xa["M"][miss].transpose(0, 2, 1).reshape(-1, 16)
        row[:, 16:].reshape(-1, 3, 4)[miss, :, :3] = self.inverse[miss]


def split_parts(ps, vis, ghost, alpha, opaque_materials, inside):
    """(opaque part indices, translucent part indices) of a frame, each in model order: a part is drawn when its item is
    shown and its bounding sphere is in the frustum (``inside``, per part); it takes the translucent pass when its item is
    x-rayed or below full opacity, or (unless materials are forced opaque) it is a covering or has a translucent look."""
    it = ps.item
    keep = np.asarray(vis, dtype=bool)[it] & np.asarray(inside, dtype=bool).reshape(-1)
    through = np.asarray(ghost, dtype=bool)[it] | (np.asarray(alpha, dtype=np.float64)[it] < 0.999)
    if not opaque_materials:
        through |= ps.see_through
    return np.flatnonzero(keep & ~through), np.flatnonzero(keep & through)


def order_draws(ps, draw_idx, level):
    """(part index, level, first index, index count) of the opaque draws in draw order. ``level`` is the chosen level of
    every part of the model. Parts without geometry on a page or with less than a triangle at that level are dropped."""
    idx = np.asarray(draw_idx, dtype=np.int64).reshape(-1)
    k = np.asarray(level, dtype=np.int64)[idx]
    if ps.complete and ps.ordered and not k.any() and np.all(idx[1:] >= idx[:-1]):
        return idx, k, ps.first[idx, 0], ps.count[idx, 0]
    kk = np.where(k < ps.levels, k, 0)
    first, count = ps.first[idx, kk], ps.count[idx, kk]
    ok = (count >= 3) & (ps.page[idx] >= 0)
    idx, k, kk, first, count = idx[ok], k[ok], kk[ok], first[ok], count[ok]
    o = np.lexsort((idx, ps.key[idx, kk]))
    return idx[o], k[o], first[o], count[o]


def pick_bits(tris, bits_max):
    """(primitive bits, slots per draw, slot count): the most primitive bits (at most bits_max, at least 8) with which
    every slot, slot 0 included, keeps bit 31 of the id clear (the culler's ids own that bit)."""
    bits = int(bits_max)
    while True:
        per = -(-tris // (1 << bits))
        n_slots = int(per.sum())
        if n_slots + 1 <= (1 << (31 - bits)):
            return bits, per, n_slots
        bits -= 1
        if bits < 8:
            raise SlotError(n_slots)


@dataclass
class FrameDraws:
    """One built draw table and everything read off it, kept by the renderer until an input changes."""
    sig: np.ndarray                      # (4, n): part index, level, selected, look record of the draws, in draw order
    scalars: tuple                       # the inputs that are not per draw (see WgpuRenderer._build_table)
    xf: object                           # the transform state the rows were built from (identity)
    table: np.ndarray                    # (slots + 1, DRAW_FLOATS) float32
    entries: list                        # [(slot, part index, level, first index, index count)]
    bits: int
    feat: int = 0
    slot0: np.ndarray = None             # (n,) first slot of each draw
    tex_slots: list = field(default_factory=lambda: [0])    # the shade-pass texture slots the table uses, 0 first
    drawn_tris: int = 0
    parts: object = None                 # the culler's FrameParts and the part index list, built when first asked for
    plain: tuple = (None, None)          # (positions bytes, entries of those draws): the culler's unculled draws
    cut_parts: tuple = None              # sorted part indices (the key of the cut classification)

    def same(self, sig, scalars, xf):
        return self.xf is xf and self.scalars == scalars and self.sig.shape == sig.shape and bool(np.array_equal(self.sig, sig))


def build_rows(idx, k, first, count, bits_max, xrow, item, page, flags, weight, rec, tex_slot):
    """(table, entries, bits, first slot of each draw). Every argument after ``bits_max`` is per draw, in draw order: the
    XF_FLOATS transform floats, item, page, DRAW_* flags, morph weight, looks-table record and shade-pass texture slot."""
    tris = count // 3
    bits, per, n_slots = pick_bits(tris, bits_max)
    cap = 1 << bits
    if n_slots == len(idx) and np.all(per == 1):
        rows = slice(None)
        n, e_first = tris, first
        slot0 = np.arange(1, n_slots + 1, dtype=np.int64)
    else:
        start = np.cumsum(per) - per                   # row (slot - 1) of each draw's first slot
        rows = np.repeat(np.arange(len(idx), dtype=np.int64), per)
        a = (np.arange(n_slots, dtype=np.int64) - start[rows]) * cap
        n = np.minimum(cap, tris[rows] - a)
        e_first = first[rows] + 3 * a
        slot0 = start + 1
    table = np.zeros((n_slots + 1, DRAW_FLOATS), dtype=np.float32)
    body = table[1:]
    bu = body.view(np.uint32)
    e_part, e_level = idx[rows], k[rows]
    body[:, 0:XF_FLOATS] = xrow[rows]
    bu[:, 28] = e_first
    bu[:, 30] = n
    bu[:, 31] = page[rows]
    bu[:, 32] = e_part
    bu[:, 33] = item[rows]
    bu[:, 34] = flags[rows]
    bu[:, 35] = e_level
    body[:, 36] = weight[rows]
    bu[:, 37] = rec[rows]
    bu[:, 38] = tex_slot[rows]
    entries = list(zip(range(1, n_slots + 1), e_part.tolist(), e_level.tolist(), e_first.tolist(), (3 * n).tolist()))
    return table, entries, bits, slot0


# ---- the translucent pass (oit.py): the OitDraw records of oit.wgsl from per-part arrays
OIT_FLOATS = 60


def oit_base(parts, geom):
    """((parts, OIT_FLOATS) float32, (parts, 4) float32): what is fixed in a part's OitDraw record while the model is on the
    GPU (constant attributes, stream bases, first vertex, item, animation base; oit.pack_draws writes the same fields per
    draw), and its facing-weighted opacity (alpha min, alpha max, exponent, 1), zeros for a look without one."""
    n = len(parts)
    base = np.zeros((n, OIT_FLOATS), dtype=np.float32)
    iv = base.view(np.int32)
    base[:, 28:41] = np.asarray(geom.const_tail, dtype=np.float32)[:n]
    sb = np.asarray(geom.stream_base)[:n]
    iv[:, 44:48] = sb[:, 0:4]
    iv[:, 48] = sb[:, 4]
    iv[:, 49] = np.asarray(geom.vbase)[:n]
    iv[:, 50] = np.fromiter((p.item for p in parts), dtype=np.int64, count=n)
    anim = getattr(geom, "anim_base", None)
    iv[:, 51] = -1 if anim is None else np.asarray(anim).reshape(-1)[:n]
    facing = np.zeros((n, 4), dtype=np.float32)
    for i, p in enumerate(parts):
        if p.look.facing:
            facing[i, 0:3] = np.asarray(p.look.facing, dtype=np.float32)
            facing[i, 3] = 1.0
    return base, facing


def oit_rows(base, facing, idx, xrow, weight, ghost, alpha, ghost_alpha, opaque_materials):
    """(draws, OIT_FLOATS) float32: the records of the translucent draws ``idx`` (part indices in draw order). ``xrow`` are
    their XF_FLOATS transform floats, ``weight`` their morph weights, ``ghost`` / ``alpha`` the x-ray flag and opacity of
    their items (the shader reads them from the items texture instead when the part is batched, so they are written for
    every part). A facing-weighted opacity is off while materials are forced opaque (GL's _set_look)."""
    r = base[idx]
    r[:, 0:XF_FLOATS] = xrow
    r[:, 52] = weight
    r[:, 53] = np.asarray(ghost, dtype=bool)
    r[:, 54] = ghost_alpha
    r[:, 55] = alpha
    if not opaque_materials:
        r[:, 56:60] = facing[idx]
    return r


def byte_runs(fields):
    """[(first byte, end byte)] covered by ``fields`` (anything with offset and size), merged where they touch."""
    runs = []
    for a, b in sorted((int(f.offset), int(f.offset) + int(f.size)) for f in fields):
        if runs and a <= runs[-1][1]:
            runs[-1][1] = max(runs[-1][1], b)
        else:
            runs.append([a, b])
    return [(a, b) for a, b in runs]
