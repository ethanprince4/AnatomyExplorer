"""Load user-owned local models directly into the native CPU viewer model.

No builders, payload hashes, lineage receipts, or complete-library checks. Shape
checks exist only where the renderer needs valid buffers. Optional stale sidecars
produce warnings and do not prevent other models or versions from opening.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json
import os
import struct
import uuid

import numpy as np

from ..load_control import LoadCancelled
from ..viewer.part_guide import load_part_guide


def _get(value, key, default=None):
    return value.get(key, default) if isinstance(value, dict) else getattr(value, key, default)


def _check(token):
    if token is not None:
        for name in ("check", "checkpoint", "raise_if_cancelled"):
            method = getattr(token, name, None)
            if callable(method):
                method()
                return


def _path(value, root):
    value = _get(value, "path", value)
    path = Path(value)
    return path if path.is_absolute() else Path(root) / path


def _json(value, root, warnings, label):
    if value is None:
        return {}
    if isinstance(value, dict) and "path" not in value:
        return deepcopy(value)
    try:
        return json.loads(_path(value, root).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, TypeError) as exc:
        warnings.append(f"{label} unavailable: {exc}")
        return {}


_BLOCK = 128 * 1024
_PARALLEL_BYTES = 16 << 20
_LHP1_MAGIC = b"LHP1"
_LHP2_MAGIC = b"LHP2"
_LHC1_MAGIC = b"LHC1"
_LHP1_HDR = struct.Struct("<4sIIBBBB3d3dHHHH")    # 72 bytes
_LHP1_CHUNK = struct.Struct("<IIBBHI")            # 16 bytes
_LHC1_HDR = struct.Struct("<4sIBBHI")             # 16 bytes
_LHP1_HAS_NRM = 0x01
_LHP1_HAS_COL = 0x02
_LHP1_COL_U16 = 0x04
_LHP1_CHECK_ZERO_NRM = 0x08
_LHP1_LOSSLESS_POS = 0x10
_LHP1_LOSSLESS_NRM = 0x20

# LHP2 container structs & flags
_LHP2_PREFIX = struct.Struct("<4sBBH")             # 8 bytes: magic, mode, flags, reserved
_LHP2_MODE_MESH = 0
_LHP2_MODE_REF_PART = 1
_LHP2_MODE_REF_SUBSET = 2
_LHP2_MODE_INSTANCED = 3
_LHP2_MESH_HDR = struct.Struct("<IIBBBB3d3dHHHH")  # 68 bytes
_LHP2_POS_CH = struct.Struct("<IIIIIIII")          # 32 bytes: v_off, v_cnt, ex, ey, ez, sm_comp, esc_comp, pflags
_LHP2_IDX_CH = struct.Struct("<IIIIIIBBHIII")      # 40 bytes: tri_off, elem_cnt, next_v_start, n_old, n_esc, ops_comp, esc_nb, imode, pad, sm_comp, esc_comp, res
_LHP2_NRM_CH = struct.Struct("<IIIIIII")           # 28 bytes: v_off, v_cnt, ex, ey, sm_comp, esc_comp, nflags
_LHP2_COL_CH = struct.Struct("<IIII")              # 16 bytes: v_off, v_cnt, cflags, comp_size
_LHP2_REF_HDR = struct.Struct("<I12fI")            # 56 bytes: src_part, mat4x3, col_len
_LHP2_SUB_HDR = struct.Struct("<III12fIII")        # 72 bytes: src_part, nv, nt, mat4x3, vmask_comp, fmask_comp, col_len
_LHP2_INST_HDR = struct.Struct("<IIII")            # 16 bytes: n_templates, total_v, total_t, rem_len
_LHP2_TMPL_HDR = struct.Struct("<IIIBBH3f3fIIII")  # 56 bytes
_LHP2_F_NRM_SMOOTH = 0x01
_LHP2_F_NRM_RESIDUAL = 0x02
_LHP2_F_NRM_OCT = 0x04
_LHP2_F_HAS_COL = 0x08
_LHP2_F_COL_CONST = 0x10
_LHP2_F_COL_U16 = 0x20
_LHP2_F_IDX_STRIP = 0x40
_LHP2_F_POS_ESC = 0x80
_LHP2_REF_HAS_COL = 0x01
_LHP2_REF_COL_CONST = 0x02
_LHP2_REF_FLIP = 0x04
_LHP2_REF_USE_SRC_COL = 0x08
_LHP2_T_SMOOTH_NRM = 0x01
_LHP2_T_LIN_F16 = 0x02
_LHP2_T_COL_CONST = 0x04
_LHP2_T_COL_LINEAR = 0x08
_LHP2_T_COL_VERT = 0x10


def _normalize(normals, threshold, token):
    """Normalize in place, returning a mask only when some rows require repair."""
    bad = None
    for start in range(0, len(normals), _BLOCK):
        _check(token)
        block = normals[start:start + _BLOCK]
        # Same three squares and left-to-right sum as norm(axis=1). Keep the
        # input precision and divide, rather than multiply by a reciprocal.
        x, y, z = block.T
        length = np.sqrt(x * x + y * y + z * z)
        good = length > threshold
        if good.all():
            block /= length[:, None]
        else:
            if bad is None:
                bad = np.zeros(len(normals), dtype=bool)
            bad[start:start + len(block)] = ~good
            np.divide(block, length[:, None], out=block, where=good[:, None])
    return bad


def _normals(vertices, faces, token=None):
    normals = np.zeros_like(vertices, dtype=np.float64)
    # Bound the triangle gather and edge temporaries even for a single huge part.
    cross = np.empty((len(faces), 3), dtype=np.float64)
    for start in range(0, len(faces), _BLOCK):
        _check(token)
        tri = vertices[faces[start:start + _BLOCK]].astype(np.float64)
        cross[start:start + _BLOCK] = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        del tri
    # One weighted bincount per axis over the three corner lists in order: the same additions, in the same order,
    # as three np.add.at passes, so the result is bit-identical and several times faster.
    corners = np.ascontiguousarray(faces.T, dtype=np.intp).ravel()
    for axis in range(3):
        _check(token)
        normals[:, axis] = np.bincount(corners, weights=np.tile(cross[:, axis], 3), minlength=len(normals))
    del corners, cross
    bad = _normalize(normals, 0, token)
    if bad is not None:
        normals[bad] = [0, 0, 1]
    return normals.astype(np.float32)


def _decode_lhc1(raw, count, warnings, name):
    from ..gltf_data import decode_srgb8_colors_into, decode_u16_colors_into, zstd_decompress
    buf = raw.tobytes()
    magic, n, width, mode, _, comp_size = _LHC1_HDR.unpack_from(buf, 0)
    if magic != _LHC1_MAGIC or _LHC1_HDR.size + comp_size != len(buf) or n != count or width not in (3, 4) or mode not in (8, 16):
        warnings.append(f"{name}: incompatible vertex colors omitted; material color retained")
        return None
    bpe = width if mode == 8 else width * 2
    planes = zstd_decompress(memoryview(buf)[_LHC1_HDR.size:], max_output_size=n * bpe)
    out = np.empty((n, width), dtype=np.float32)
    if mode == 8:
        decode_srgb8_colors_into(planes, n, width, out)
    else:
        decode_u16_colors_into(planes, n, width, out)
    return out[:, :3].copy() if width == 4 else out


def _colors(values, count, warnings, name):
    if values is None:
        return None
    source = np.asarray(values)
    if (source.ndim == 1 and source.dtype == np.uint8 and len(source) >= _LHC1_HDR.size
            and source[:4].tobytes() == _LHC1_MAGIC):
        return _decode_lhc1(source, count, warnings, name)
    if source.shape == (count, 4):
        source = source[:, :3]
    color = np.ascontiguousarray(source, dtype=np.float32)
    if source.dtype.kind in "ui":
        color /= np.iinfo(source.dtype).max
    # Both reductions propagate NaN. Avoid three full-size boolean temporaries.
    if color.shape != (count, 3) or (color.size and not (color.min() >= 0 and color.max() <= 1)):
        warnings.append(f"{name}: incompatible vertex colors omitted; material color retained")
        return None
    return color


def _positions(archive, keys, i, token):
    raw = archive[f"p{i}"]
    # Return malformed shapes unchanged to the named validation below. Applying
    # a 3-vector span to (n, 1) first would invent two missing coordinates.
    if raw.ndim != 2 or raw.shape[1] != 3:
        return raw
    if raw.dtype.kind != "u" or f"b{i}" not in keys:
        return raw.astype(np.float32, copy=False)
    lo, span = archive[f"b{i}"]
    if np.shape(span) != (3,) or len(raw) <= _BLOCK:
        return (raw.astype(np.float64) / 65535.0 * span + lo).astype(np.float32)
    out = np.empty_like(raw, dtype=np.float32)
    for start in range(0, len(raw), _BLOCK):
        _check(token)
        block = raw[start:start + _BLOCK].astype(np.float64)
        out[start:start + _BLOCK] = block / 65535.0 * span + lo
    return out


def _faces(indices, count, name, compact):
    direct = indices.ndim == 2 and indices.shape[1] == 3
    # The viewer packs uint32. A signed int32 delta after a valid prefix in
    # [0, 2**31) cannot overflow back into that range: the first bad prefix
    # is negative or >= count. Wider/unsigned deltas keep the int64 path.
    narrow = compact and count <= 2**31 and np.can_cast(indices.dtype, np.int32, casting="safe")
    faces = indices.astype(np.int32 if narrow else np.int64, copy=False)
    if not direct:
        flat = faces.ravel()
        np.cumsum(flat, dtype=flat.dtype, out=flat)
        faces = flat.reshape(-1, 3)
    if faces.size and (faces.min() < 0 or faces.max() >= count):
        raise ValueError(f"{name}: triangle refers to a missing vertex")
    return faces


def _decode_part(archive, keys, i, original, token, compact):
    _check(token)
    warnings = []
    row = deepcopy(original)
    name = row.setdefault("name", f"Part {i + 1}")
    vertices = _positions(archive, keys, i, token)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
        raise ValueError(f"{name}: unreadable vertex positions")
    _check(token)
    faces = _faces(archive[f"i{i}"], len(vertices), name, compact)
    _check(token)
    normals = None
    if f"n{i}" in keys:
        raw = archive[f"n{i}"]
        normals = raw.astype(np.float32, copy=False)
        if raw.dtype.kind in "iu":
            normals /= 127.0
        del raw
    if normals is None or normals.shape != vertices.shape or not np.isfinite(normals).all():
        warnings.append(f"{name}: missing or incompatible normals regenerated")
        normals = _normals(vertices, faces, token)
    else:
        bad = _normalize(normals, 1e-20, token)
        if bad is not None:
            normals[bad] = _normals(vertices, faces, token)[bad]
            warnings.append(f"{name}: zero normals repaired")
    _check(token)
    colors = _colors(archive[f"c{i}"] if f"c{i}" in keys else None, len(vertices), warnings, name)
    return (row, vertices, normals, faces, colors), warnings


def _parse_lhp1(blob, name):
    if blob.ndim != 1 or blob.dtype != np.uint8 or len(blob) < _LHP1_HDR.size:
        raise ValueError(f"{name}: unreadable compressed part header")
    buf = memoryview(blob)
    (magic, n_verts, n_tris, flags, pos_bits, nrm_bits, _,
     lx, ly, lz, sx, sy, sz, n_pc, n_nc, n_ic, n_cc) = _LHP1_HDR.unpack_from(buf, 0)
    if magic != _LHP1_MAGIC:
        raise ValueError(f"{name}: invalid compressed part magic")
    lo = np.array([lx, ly, lz], dtype=np.float64)
    span = np.array([sx, sy, sz], dtype=np.float64)
    if not (np.isfinite(lo).all() and np.isfinite(span).all()):
        raise ValueError(f"{name}: unreadable vertex positions")
    total_chunks = n_pc + n_nc + n_ic + n_cc
    offset = _LHP1_HDR.size
    table_end = offset + total_chunks * _LHP1_CHUNK.size
    if table_end > len(buf):
        raise ValueError(f"{name}: truncated compressed part chunk table")
    defs = [_LHP1_CHUNK.unpack_from(buf, offset + k * _LHP1_CHUNK.size) for k in range(total_chunks)]
    cursor = table_end
    streams = []
    idx = 0
    for count in (n_pc, n_nc, n_ic, n_cc):
        group = []
        for _ in range(count):
            e_off, e_cnt, nbytes, cflags, _, c_size = defs[idx]
            idx += 1
            if cursor + c_size > len(buf):
                raise ValueError(f"{name}: truncated compressed part payload")
            group.append((e_off, e_cnt, nbytes, cflags, buf[cursor:cursor + c_size]))
            cursor += c_size
        streams.append(group)
    if cursor != len(buf):
        raise ValueError(f"{name}: trailing bytes in compressed part payload")
    return {
        "n_verts": n_verts, "n_tris": n_tris, "flags": flags,
        "pos_bits": pos_bits, "nrm_bits": nrm_bits, "lo": lo, "span": span,
        "pos_chunks": streams[0], "nrm_chunks": streams[1],
        "idx_chunks": streams[2], "col_chunks": streams[3],
    }


def _decode_lhp1_parts(archive, parts, token, compact):
    from ..gltf_data import (decode_oct_normals_into, decode_pos_quant_into,
                             decode_srgb8_colors_into, decode_u16_colors_into,
                             decode_u32_deltas_into, zstd_decompress)
    from ..load_control import LoadToken

    check = (lambda: _check(token)) if token is not None else None
    parsed = []
    arrays = []
    tasks = []
    total_comp = 0
    for i, original in enumerate(parts):
        _check(token)
        row = deepcopy(original)
        name = row.setdefault("name", f"Part {i + 1}")
        blob = archive[f"z{i}"]
        total_comp += len(blob)
        info = _parse_lhp1(blob, name)
        n_verts = info["n_verts"]
        n_tris = info["n_tris"]
        flags = info["flags"]
        pos_bits = info["pos_bits"]
        nrm_bits = info["nrm_bits"]
        lo, span = info["lo"], info["span"]

        verts = np.empty((n_verts, 3), dtype=np.float32)
        nrms = np.empty((n_verts, 3), dtype=np.float32) if (flags & _LHP1_HAS_NRM) else None
        faces_i32 = np.empty((n_tris, 3), dtype=np.int32)
        faces_flat = faces_i32.ravel()
        cols = np.empty((n_verts, 3), dtype=np.float32) if (flags & _LHP1_HAS_COL) else None

        # Verify chunk coverage before scheduling decode tasks
        for expected_len, chunks, label in (
            (n_verts, info["pos_chunks"], "positions"),
            (n_verts if nrms is not None else 0, info["nrm_chunks"], "normals"),
            (n_tris * 3, info["idx_chunks"], "indices"),
            (n_verts if cols is not None else 0, info["col_chunks"], "colors"),
        ):
            cur = 0
            for e_off, e_cnt, *_ in chunks:
                if e_off != cur or e_off + e_cnt > expected_len:
                    raise ValueError(f"{name}: invalid compressed {label} chunks")
                cur += e_cnt
            if cur != expected_len:
                raise ValueError(f"{name}: incomplete compressed {label} chunks")

        for e_off, e_cnt, _, _, chunk_buf in info["pos_chunks"]:
            if flags & _LHP1_LOSSLESS_POS:
                def _job_pos_raw(b=chunk_buf, s=e_off, c=e_cnt, dst=verts):
                    if check:
                        check()
                    raw = zstd_decompress(b, max_output_size=c * 12)
                    planes = np.frombuffer(raw, dtype=np.uint8).reshape(12, c)
                    dst[s:s + c] = np.ascontiguousarray(planes.T).view(np.float32).reshape(c, 3)
                tasks.append(_job_pos_raw)
            else:
                def _job_pos(b=chunk_buf, s=e_off, c=e_cnt, lo_=lo, sp_=span, pb=pos_bits, dst=verts):
                    if check:
                        check()
                    raw = zstd_decompress(b, max_output_size=c * 6)
                    decode_pos_quant_into(raw, c, lo_, sp_, pb, dst[s:s + c], check=check)
                tasks.append(_job_pos)

        if nrms is not None:
            for e_off, e_cnt, _, _, chunk_buf in info["nrm_chunks"]:
                if flags & _LHP1_LOSSLESS_NRM:
                    def _job_nrm_raw(b=chunk_buf, s=e_off, c=e_cnt, dst=nrms):
                        if check:
                            check()
                        raw = zstd_decompress(b, max_output_size=c * 12)
                        planes = np.frombuffer(raw, dtype=np.uint8).reshape(12, c)
                        dst[s:s + c] = np.ascontiguousarray(planes.T).view(np.float32).reshape(c, 3)
                    tasks.append(_job_nrm_raw)
                else:
                    bpe = 2 if nrm_bits <= 8 else 4
                    def _job_nrm(b=chunk_buf, s=e_off, c=e_cnt, nb=nrm_bits, bpe_=bpe, dst=nrms):
                        if check:
                            check()
                        raw = zstd_decompress(b, max_output_size=c * bpe_)
                        decode_oct_normals_into(raw, c, nb, dst[s:s + c], check=check)
                    tasks.append(_job_nrm)

        for e_off, e_cnt, nbytes, _, chunk_buf in info["idx_chunks"]:
            def _job_idx(b=chunk_buf, s=e_off, c=e_cnt, nb=nbytes, dst=faces_flat, nv=n_verts, nm=name):
                if check:
                    check()
                raw = zstd_decompress(b, max_output_size=c * nb)
                sl = dst[s:s + c]
                decode_u32_deltas_into(raw, c, nb, sl, check=check)
                if c and (int(sl.min()) < 0 or int(sl.max()) >= nv):
                    raise ValueError(f"{nm}: triangle refers to a missing vertex")
            tasks.append(_job_idx)

        if cols is not None:
            is_u16 = bool(flags & _LHP1_COL_U16)
            bpe = 6 if is_u16 else 3
            for e_off, e_cnt, _, _, chunk_buf in info["col_chunks"]:
                def _job_col(b=chunk_buf, s=e_off, c=e_cnt, u16=is_u16, bpe_=bpe, dst=cols):
                    if check:
                        check()
                    raw = zstd_decompress(b, max_output_size=c * bpe_)
                    if u16:
                        decode_u16_colors_into(raw, c, 3, dst[s:s + c], check=check)
                    else:
                        decode_srgb8_colors_into(raw, c, 3, dst[s:s + c], check=check)
                tasks.append(_job_col)

        parsed.append((row, name, info))
        arrays.append((verts, nrms, faces_i32, cols))

    workers = min(len(tasks), min(12, max(1, os.cpu_count() or 1)))
    if workers > 1 and (token is None or type(token) is LoadToken) and total_comp >= 512 * 1024:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="npz-z") as pool:
            for _ in pool.map(lambda fn: fn(), tasks):
                _check(token)
    else:
        for fn in tasks:
            _check(token)
            fn()

    rows = []
    warnings = []
    for (row, name, info), (verts, nrms, faces_i32, cols) in zip(parsed, arrays):
        _check(token)
        flags = info["flags"]
        if (flags & _LHP1_LOSSLESS_POS) and not np.isfinite(verts).all():
            raise ValueError(f"{name}: unreadable vertex positions")
        faces = faces_i32 if (compact and len(verts) <= 2**31) else faces_i32.astype(np.int64)
        if nrms is None:
            warnings.append(f"{name}: missing or incompatible normals regenerated")
            nrms = _normals(verts, faces, token)
        elif (flags & _LHP1_LOSSLESS_NRM) and not np.isfinite(nrms).all():
            warnings.append(f"{name}: missing or incompatible normals regenerated")
            nrms = _normals(verts, faces, token)
        elif flags & (_LHP1_CHECK_ZERO_NRM | _LHP1_LOSSLESS_NRM):
            bad = _normalize(nrms, 1e-20, token)
            if bad is not None:
                nrms[bad] = _normals(verts, faces, token)[bad]
                warnings.append(f"{name}: zero normals repaired")
        rows.append((row, verts, nrms, faces, cols))
    return rows, warnings


def _cofactor_3x3(A):
    """Exact cofactor matrix for (..., 3, 3) row-vector transforms: cof = det(A) * inv(A).T."""
    cof = np.empty_like(A)
    a0, a1, a2 = A[..., 0, :], A[..., 1, :], A[..., 2, :]
    cof[..., 0, 0] = a1[..., 1] * a2[..., 2] - a1[..., 2] * a2[..., 1]
    cof[..., 0, 1] = a1[..., 2] * a2[..., 0] - a1[..., 0] * a2[..., 2]
    cof[..., 0, 2] = a1[..., 0] * a2[..., 1] - a1[..., 1] * a2[..., 0]
    cof[..., 1, 0] = a2[..., 1] * a0[..., 2] - a2[..., 2] * a0[..., 1]
    cof[..., 1, 1] = a2[..., 2] * a0[..., 0] - a2[..., 0] * a0[..., 2]
    cof[..., 1, 2] = a2[..., 0] * a0[..., 1] - a2[..., 1] * a0[..., 0]
    cof[..., 2, 0] = a0[..., 1] * a1[..., 2] - a0[..., 2] * a1[..., 1]
    cof[..., 2, 1] = a0[..., 2] * a1[..., 0] - a0[..., 0] * a1[..., 2]
    cof[..., 2, 2] = a0[..., 0] * a1[..., 1] - a0[..., 1] * a1[..., 0]
    det = a0[..., 0] * cof[..., 0, 0] + a0[..., 1] * cof[..., 0, 1] + a0[..., 2] * cof[..., 0, 2]
    return cof, det


def _affine_apply(arr, A, t=None):
    """Thread-safe tiled (N, 3) @ (3, 3) [+ (3,)] without calling OpenBLAS sgemm from worker threads."""
    n = len(arr)
    out = np.empty((n, 3), dtype=np.float32)
    if not n:
        return out
    a00, a01, a02 = A[0, 0], A[0, 1], A[0, 2]
    a10, a11, a12 = A[1, 0], A[1, 1], A[1, 2]
    a20, a21, a22 = A[2, 0], A[2, 1], A[2, 2]
    t0 = t[0] if t is not None else None
    t1 = t[1] if t is not None else None
    t2 = t[2] if t is not None else None
    for s in range(0, n, _BLOCK):
        sl = arr[s:s + _BLOCK]
        o = out[s:s + _BLOCK]
        x, y, z = sl[:, 0], sl[:, 1], sl[:, 2]
        np.multiply(x, a00, out=o[:, 0]); o[:, 0] += y * a10; o[:, 0] += z * a20
        np.multiply(x, a01, out=o[:, 1]); o[:, 1] += y * a11; o[:, 1] += z * a21
        np.multiply(x, a02, out=o[:, 2]); o[:, 2] += y * a12; o[:, 2] += z * a22
        if t is not None:
            o[:, 0] += t0; o[:, 1] += t1; o[:, 2] += t2
    return out


def _unit_normals_inplace(n):
    """Normalize (N, 3) float32 normals in place column-by-column (3x faster than broadcast divide)."""
    if not len(n):
        return
    ln = np.einsum("ij,ij->i", n, n)
    np.sqrt(ln, out=ln)
    good = ln > np.float32(1e-20)
    if good.all():
        for k in range(3):
            n[:, k] /= ln
    else:
        np.divide(n, ln[:, None], out=n, where=good[:, None])
        n[~good] = (0.0, 0.0, 1.0)


def _parse_lhp2_mesh(buf, offset, end_offset, flags, name):
    if offset + _LHP2_MESH_HDR.size > end_offset:
        raise ValueError(f"{name}: truncated LHP2 mesh header")
    (n_verts, n_tris, bx, by, bz, nrm_bits,
     lx, ly, lz, sx, sy, sz,
     n_pc, n_ic, n_nc, n_cc) = _LHP2_MESH_HDR.unpack_from(buf, offset)
    cur = offset + _LHP2_MESH_HDR.size
    lo = np.array([lx, ly, lz], dtype=np.float64)
    span = np.array([sx, sy, sz], dtype=np.float64)
    if not (np.isfinite(lo).all() and np.isfinite(span).all()):
        raise ValueError(f"{name}: non-finite LHP2 bounds")
    col_const = None
    if flags & _LHP2_F_COL_CONST:
        if cur + 12 > end_offset:
            raise ValueError(f"{name}: truncated LHP2 constant color")
        col_const = np.array(struct.unpack_from("<3f", buf, cur), dtype=np.float32)
        cur += 12
    tables_need = (n_pc * _LHP2_POS_CH.size + n_ic * _LHP2_IDX_CH.size
                   + n_nc * _LHP2_NRM_CH.size + n_cc * _LHP2_COL_CH.size)
    if cur + tables_need > end_offset:
        raise ValueError(f"{name}: truncated LHP2 chunk table")
    pos_defs = [_LHP2_POS_CH.unpack_from(buf, cur + k * _LHP2_POS_CH.size) for k in range(n_pc)]
    cur += n_pc * _LHP2_POS_CH.size
    idx_defs = [_LHP2_IDX_CH.unpack_from(buf, cur + k * _LHP2_IDX_CH.size) for k in range(n_ic)]
    cur += n_ic * _LHP2_IDX_CH.size
    nrm_defs = [_LHP2_NRM_CH.unpack_from(buf, cur + k * _LHP2_NRM_CH.size) for k in range(n_nc)]
    cur += n_nc * _LHP2_NRM_CH.size
    col_defs = [_LHP2_COL_CH.unpack_from(buf, cur + k * _LHP2_COL_CH.size) for k in range(n_cc)]
    cur += n_cc * _LHP2_COL_CH.size

    pos_chunks = []
    for v_off, v_cnt, ex, ey, ez, sm_c, esc_c, pf in pos_defs:
        if cur + sm_c + esc_c > end_offset:
            raise ValueError(f"{name}: truncated LHP2 position payload")
        sm_b = buf[cur:cur + sm_c]; cur += sm_c
        esc_b = buf[cur:cur + esc_c]; cur += esc_c
        pos_chunks.append((v_off, v_cnt, (ex, ey, ez), pf, sm_b, esc_b))

    idx_chunks = []
    for tri_off, elem_cnt, nv_st, n_old, n_esc, ops_c, esc_nb, imode, _, sm_c, esc_c, _ in idx_defs:
        if cur + ops_c + sm_c + esc_c > end_offset:
            raise ValueError(f"{name}: truncated LHP2 index payload")
        ops_b = buf[cur:cur + ops_c]; cur += ops_c
        sm_b = buf[cur:cur + sm_c]; cur += sm_c
        esc_b = buf[cur:cur + esc_c]; cur += esc_c
        idx_chunks.append((tri_off, elem_cnt, nv_st, n_old, n_esc, esc_nb, imode, ops_b, sm_b, esc_b))

    nrm_chunks = []
    for v_off, v_cnt, ex, ey, sm_c, esc_c, nf in nrm_defs:
        if cur + sm_c + esc_c > end_offset:
            raise ValueError(f"{name}: truncated LHP2 normal payload")
        sm_b = buf[cur:cur + sm_c]; cur += sm_c
        esc_b = buf[cur:cur + esc_c]; cur += esc_c
        nrm_chunks.append((v_off, v_cnt, (ex, ey), nf, sm_b, esc_b))

    col_chunks = []
    for v_off, v_cnt, cf, cs in col_defs:
        if cur + cs > end_offset:
            raise ValueError(f"{name}: truncated LHP2 color payload")
        cb = buf[cur:cur + cs]; cur += cs
        col_chunks.append((v_off, v_cnt, cf, cb))

    if cur != end_offset:
        raise ValueError(f"{name}: trailing bytes in LHP2 mesh payload")
    return {
        "n_verts": n_verts, "n_tris": n_tris, "flags": flags,
        "bits3": (bx, by, bz), "nrm_bits": nrm_bits, "lo": lo, "span": span,
        "col_const": col_const,
        "pos_chunks": pos_chunks, "idx_chunks": idx_chunks,
        "nrm_chunks": nrm_chunks, "col_chunks": col_chunks,
    }


def _schedule_lhp2_mesh(info, name, check, *, nrm_threads=1):
    """Arrays of one MESH part plus its decode jobs: (arrays, first, then), each job a (cost, fn) pair.
    The ``then`` jobs (normals from decoded positions and triangles) may only start once every ``first`` job is done."""
    from ..gltf_data import (
        compute_smooth_normals, decode_esc_i8_deltas_into, decode_hwm_indices_into, decode_oct_normals_into,
        decode_oct_nrm_residual_into, decode_pos_esc_i8_into, decode_pos_quant_into,
        decode_srgb8_colors_into, decode_strip_chunk_into, decode_u16_colors_into,
        decode_u32_deltas_into, zstd_decompress,
    )
    stage1 = []
    stage2 = []
    n_verts = info["n_verts"]
    n_tris = info["n_tris"]
    flags = info["flags"]
    bits3 = info["bits3"]
    nrm_bits = info["nrm_bits"]
    lo, span = info["lo"], info["span"]

    verts = np.empty((n_verts, 3), dtype=np.float32)
    nrms = np.empty((n_verts, 3), dtype=np.float32)
    faces_i32 = np.empty((n_tris, 3), dtype=np.int32)
    faces_flat = faces_i32.ravel()
    cols = None
    if flags & _LHP2_F_HAS_COL:
        if flags & _LHP2_F_COL_CONST:
            cols = np.broadcast_to(info["col_const"], (n_verts, 3)).copy()
        else:
            cols = np.empty((n_verts, 3), dtype=np.float32)

    # Validate chunk coverage
    cur = 0
    for v_off, v_cnt, *_ in info["pos_chunks"]:
        if v_off != cur or v_off + v_cnt > n_verts:
            raise ValueError(f"{name}: invalid LHP2 position chunks")
        cur += v_cnt
    if cur != n_verts:
        raise ValueError(f"{name}: incomplete LHP2 position chunks")

    cur = 0
    for t_off, e_cnt, _nvs, _no, _ne, _enb, imode, *_ in info["idx_chunks"]:
        if imode == 1:
            if t_off != cur or t_off + e_cnt > n_tris:
                raise ValueError(f"{name}: invalid LHP2 strip chunks")
            cur += e_cnt
        else:
            if t_off != cur or t_off + e_cnt > n_tris * 3:
                raise ValueError(f"{name}: invalid LHP2 index chunks")
            cur += e_cnt
    expected_i = n_tris if (info["idx_chunks"] and info["idx_chunks"][0][6] == 1) else n_tris * 3
    if n_tris and cur != expected_i:
        raise ValueError(f"{name}: incomplete LHP2 index chunks")

    # Stage 1: POS
    use_pos_esc = bool(flags & _LHP2_F_POS_ESC)
    n_active_axes = sum(1 for b in bits3 if b > 0)
    for v_off, v_cnt, esc_c3, pf, sm_b, esc_b in info["pos_chunks"]:
        cost = 15 * v_cnt
        if use_pos_esc and pf == 0:
            def _job_p(sb=sm_b, eb=esc_b, ec=esc_c3, s=v_off, c=v_cnt, lo_=lo, sp_=span, b3=bits3, na=n_active_axes, dst=verts):
                if check:
                    check()
                sm_raw = zstd_decompress(sb, max_output_size=c * na) if len(sb) else b""
                tot_e = ec[0] + ec[1] + ec[2]
                esc_raw = zstd_decompress(eb, max_output_size=tot_e * 2) if len(eb) else b""
                decode_pos_esc_i8_into(sm_raw, esc_raw, ec, c, lo_, sp_, b3, dst[s:s + c], check=check)
            stage1.append((cost, _job_p))
        else:
            pb = bits3[0]
            def _job_p1(sb=sm_b, s=v_off, c=v_cnt, lo_=lo, sp_=span, b_=pb, dst=verts):
                if check:
                    check()
                raw = zstd_decompress(sb, max_output_size=c * 6)
                decode_pos_quant_into(raw, c, lo_, sp_, b_, dst[s:s + c], check=check)
            stage1.append((cost, _job_p1))

    # Stage 1: IDX
    for t_off, e_cnt, nv_st, n_old, n_esc, esc_nb, imode, ops_b, sm_b, esc_b in info["idx_chunks"]:
        if imode == 1:
            def _job_strip(ob=ops_b, sb=sm_b, eb=esc_b, s=t_off, c=e_cnt, nvs=nv_st, no=n_old, ne=n_esc, enb=esc_nb, dst=faces_i32, nv=n_verts, nm=name):
                if check:
                    check()
                ops_raw = zstd_decompress(ob, max_output_size=c)
                sm_raw = zstd_decompress(sb, max_output_size=no) if len(sb) else b""
                esc_raw = zstd_decompress(eb, max_output_size=ne * enb) if len(eb) else b""
                sl = dst[s:s + c]
                decode_strip_chunk_into(ops_raw, sm_raw, esc_raw, no, ne, enb, nvs, sl, check=check)
                if c and (int(sl.min()) < 0 or int(sl.max()) >= nv):
                    raise ValueError(f"{nm}: triangle refers to a missing vertex")
            stage1.append((30 * e_cnt, _job_strip))
        elif imode == 2:
            def _job_iesc(sb=sm_b, eb=esc_b, s=t_off, c=e_cnt, ne=n_esc, enb=esc_nb, dst=faces_flat, nv=n_verts, nm=name):
                if check:
                    check()
                sm_raw = zstd_decompress(sb, max_output_size=c) if len(sb) else b""
                esc_raw = zstd_decompress(eb, max_output_size=ne * enb) if len(eb) else b""
                sl = dst[s:s + c]
                decode_esc_i8_deltas_into(sm_raw, esc_raw, enb, ne, sl, check=check)
                if c and (int(sl.min()) < 0 or int(sl.max()) >= nv):
                    raise ValueError(f"{nm}: triangle refers to a missing vertex")
            stage1.append((5 * e_cnt, _job_iesc))
        elif imode == 3:
            def _job_hwm(sb=sm_b, eb=esc_b, s=t_off, c=e_cnt, st=nv_st, ne=n_esc, enb=esc_nb, dst=faces_flat, nv=n_verts, nm=name):
                if check:
                    check()
                sm_raw = zstd_decompress(sb, max_output_size=c) if len(sb) else b""
                esc_raw = zstd_decompress(eb, max_output_size=ne * enb) if len(eb) else b""
                sl = dst[s:s + c]
                decode_hwm_indices_into(sm_raw, esc_raw, enb, ne, st, sl, check=check)
                if c and (int(sl.min()) < 0 or int(sl.max()) >= nv):
                    raise ValueError(f"{nm}: triangle refers to a missing vertex")
            stage1.append((4 * e_cnt, _job_hwm))
        else:
            def _job_id1(sb=sm_b, s=t_off, c=e_cnt, enb=esc_nb, dst=faces_flat, nv=n_verts, nm=name):
                if check:
                    check()
                raw = zstd_decompress(sb, max_output_size=c * enb)
                sl = dst[s:s + c]
                decode_u32_deltas_into(raw, c, enb, sl, check=check)
                if c and (int(sl.min()) < 0 or int(sl.max()) >= nv):
                    raise ValueError(f"{nm}: triangle refers to a missing vertex")
            stage1.append((5 * e_cnt, _job_id1))

    # Stage 1: COL
    if cols is not None and not (flags & _LHP2_F_COL_CONST):
        is_u16 = bool(flags & _LHP2_F_COL_U16)
        bpe = 6 if is_u16 else 3
        for v_off, v_cnt, _, cb in info["col_chunks"]:
            def _job_col(b=cb, s=v_off, c=v_cnt, u16=is_u16, bpe_=bpe, dst=cols):
                if check:
                    check()
                raw = zstd_decompress(b, max_output_size=c * bpe_)
                if u16:
                    decode_u16_colors_into(raw, c, 3, dst[s:s + c], check=check)
                else:
                    decode_srgb8_colors_into(raw, c, 3, dst[s:s + c], check=check)
            stage1.append((5 * v_cnt, _job_col))

    # Normals: either Stage 1 (direct oct) or Stage 2 (smooth / smooth + residual)
    if flags & _LHP2_F_NRM_OCT:
        bpe = 2 if nrm_bits <= 8 else 4
        for v_off, v_cnt, _, _, sm_b, _ in info["nrm_chunks"]:
            def _job_noct(b=sm_b, s=v_off, c=v_cnt, nb=nrm_bits, bpe_=bpe, dst=nrms):
                if check:
                    check()
                raw = zstd_decompress(b, max_output_size=c * bpe_)
                decode_oct_normals_into(raw, c, nb, dst[s:s + c], check=check)
            stage1.append((8 * v_cnt, _job_noct))
    else:
        residual = info["nrm_chunks"] if flags & _LHP2_F_NRM_RESIDUAL else ()

        def _job_nrm(v=verts, f=faces_i32, dst=nrms, chunks=residual, nb=nrm_bits, thr=nrm_threads):
            if check:
                check()
            compute_smooth_normals(v, f, threads=thr, check=check, out=dst)

            def _patch(chunk):
                v_off, v_cnt, ec2, _, sm_b, esc_b = chunk
                if check:
                    check()
                sm_raw = zstd_decompress(sm_b, max_output_size=v_cnt * 2) if len(sm_b) else b""
                esc_raw = zstd_decompress(esc_b, max_output_size=(ec2[0] + ec2[1]) * 2) if len(esc_b) else b""
                decode_oct_nrm_residual_into(sm_raw, esc_raw, ec2, None, nb, dst[v_off:v_off + v_cnt], check=check)
            if thr > 1 and len(chunks) > 1:
                from concurrent.futures import ThreadPoolExecutor
                with ThreadPoolExecutor(max_workers=min(thr, len(chunks)), thread_name_prefix="npz-nres") as pool:
                    list(pool.map(_patch, chunks))
            else:
                for chunk in chunks:
                    _patch(chunk)
        stage2.append(((45 * n_tris + 10 * n_verts) // max(1, nrm_threads), _job_nrm))

    return (verts, nrms, faces_i32, cols), stage1, stage2


def _decode_lhp2_instanced(buf, offset, end_offset, flags, name, check):
    from ..gltf_data import (
        compute_smooth_normals, decode_srgb8_colors_into,
        decode_u16_cols_into, zstd_decompress,
    )
    if offset + _LHP2_INST_HDR.size > end_offset:
        raise ValueError(f"{name}: truncated LHP2 instanced header")
    n_templates, total_v, total_t, rem_len = _LHP2_INST_HDR.unpack_from(buf, offset)
    cur = offset + _LHP2_INST_HDR.size
    has_col = bool(flags & _LHP2_REF_HAS_COL)
    col_const_rgb = None
    if has_col and (flags & _LHP2_REF_COL_CONST):
        if cur + 12 > end_offset:
            raise ValueError(f"{name}: truncated LHP2 instanced constant color")
        col_const_rgb = np.array(struct.unpack_from("<3f", buf, cur), dtype=np.float32)
        cur += 12

    verts = np.empty((total_v, 3), dtype=np.float32)
    nrms = np.empty((total_v, 3), dtype=np.float32)
    faces = np.empty((total_t, 3), dtype=np.int32)
    cols = np.empty((total_v, 3), dtype=np.float32) if has_col else None
    if cols is not None and col_const_rgb is not None:
        cols[:] = col_const_rgb

    v_cur = 0
    t_cur = 0
    for _ in range(n_templates):
        if check:
            check()
        if cur + _LHP2_TMPL_HDR.size > end_offset:
            raise ValueError(f"{name}: truncated LHP2 template header")
        (vt, ft, n_inst, t_flags, _, _,
         tlx, tly, tlz, tsx, tsy, tsz,
         t_comp, trans_comp, lin_comp, col_comp) = _LHP2_TMPL_HDR.unpack_from(buf, cur)
        cur += _LHP2_TMPL_HDR.size
        need = t_comp + trans_comp + lin_comp + col_comp
        if cur + need > end_offset:
            raise ValueError(f"{name}: truncated LHP2 template payload")
        t_blob = buf[cur:cur + t_comp]; cur += t_comp
        tr_blob = buf[cur:cur + trans_comp]; cur += trans_comp
        ln_blob = buf[cur:cur + lin_comp]; cur += lin_comp
        cl_blob = buf[cur:cur + col_comp]; cur += col_comp

        # Unpack template geometry
        smooth_t = bool(t_flags & _LHP2_T_SMOOTH_NRM)
        exp_t = vt * 12 + (0 if smooth_t else vt * 12) + ft * 12
        t_raw = zstd_decompress(t_blob, max_output_size=exp_t)
        if len(t_raw) != exp_t:
            raise ValueError(f"{name}: LHP2 template size mismatch")
        t_mv = memoryview(t_raw)
        tp = np.frombuffer(t_mv[:vt * 12], dtype="<f4").reshape(vt, 3)
        off_f = vt * 12
        if smooth_t:
            tn = None
        else:
            tn = np.frombuffer(t_mv[off_f:off_f + vt * 12], dtype="<f4").reshape(vt, 3)
            off_f += vt * 12
        tf = np.frombuffer(t_mv[off_f:off_f + ft * 12], dtype="<i4").reshape(ft, 3)
        if smooth_t:
            tn = compute_smooth_normals(tp, tf, threads=1, check=check)

        # Unpack instance translations (n_inst, 3)
        tr_raw = zstd_decompress(tr_blob, max_output_size=n_inst * 6)
        q_tr = np.empty((n_inst, 3), dtype=np.uint16)
        decode_u16_cols_into(tr_raw, n_inst, 3, 16, q_tr, check=check)
        trans = q_tr.astype(np.float32) * (np.array([tsx, tsy, tsz], dtype=np.float32) / np.float32(65535.0)) + np.array([tlx, tly, tlz], dtype=np.float32)
        del q_tr

        # Unpack instance 3x3 linear transforms (n_inst, 3, 3)
        is_f16 = bool(t_flags & _LHP2_T_LIN_F16)
        bpe_lin = 18 if is_f16 else 36
        ln_raw = zstd_decompress(ln_blob, max_output_size=n_inst * bpe_lin)
        if len(ln_raw) != n_inst * bpe_lin:
            raise ValueError(f"{name}: LHP2 linear transform size mismatch")
        ln_planes = np.frombuffer(ln_raw, dtype=np.uint8).reshape(bpe_lin, n_inst)
        A = np.ascontiguousarray(ln_planes.T).view("<f2" if is_f16 else "<f4").reshape(n_inst, 3, 3).astype(np.float32, copy=False)
        del ln_planes, ln_raw

        # Unpack optional template colors
        inst_c_const = None
        inst_c_lin = None
        if cols is not None and col_const_rgb is None and col_comp:
            if t_flags & _LHP2_T_COL_CONST:
                c_raw = zstd_decompress(cl_blob, max_output_size=n_inst * 3)
                inst_c_const = np.empty((n_inst, 3), dtype=np.float32)
                decode_srgb8_colors_into(c_raw, n_inst, 3, inst_c_const, check=check)
            elif t_flags & _LHP2_T_COL_LINEAR:
                c_raw = zstd_decompress(cl_blob, max_output_size=n_inst * 24)
                cp = np.frombuffer(c_raw, dtype=np.uint8).reshape(24, n_inst)
                inst_c_lin = np.ascontiguousarray(cp.T).view("<f2").reshape(n_inst, 4, 3).astype(np.float32)
            elif t_flags & _LHP2_T_COL_VERT:
                c_raw = zstd_decompress(cl_blob, max_output_size=n_inst * vt * 3)
                decode_srgb8_colors_into(c_raw, n_inst * vt, 3, cols[v_cur:v_cur + n_inst * vt], check=check)

        # Tile BLAS expansion across instances so peak temp RAM stays small (< 30 MB)
        if v_cur + n_inst * vt > total_v or t_cur + n_inst * ft > total_t:
            raise ValueError(f"{name}: LHP2 instanced count overflow")
        batch = max(1, min(n_inst, 200_000 // max(vt, 1)))
        for bs in range(0, n_inst, batch):
            if check:
                check()
            be = min(bs + batch, n_inst)
            nb = be - bs
            Ab = A[bs:be]
            vs = v_cur + bs * vt
            ve = vs + nb * vt
            # Written in place. Positions (nb, vt, 3) = tp @ Ab + t; normals = normalize(sign(det) * (tn @ cof(Ab))),
            # divided column by column (a broadcast divide over (n, 3) rows is three times slower, same result).
            pv = verts[vs:ve].reshape(nb, vt, 3)
            np.matmul(tp, Ab, out=pv)
            pv += trans[bs:be, None, :]
            cof, det = _cofactor_3x3(Ab)
            neg = det < np.float32(0.0)
            if neg.any():
                cof[neg] *= np.float32(-1.0)
            nv_b = nrms[vs:ve]
            np.matmul(tn, cof, out=nv_b.reshape(nb, vt, 3))
            ln = np.einsum("ij,ij->i", nv_b, nv_b)
            np.sqrt(ln, out=ln)
            good = ln > np.float32(1e-20)
            if good.all():
                for k in range(3):
                    nv_b[:, k] /= ln
            else:
                np.divide(nv_b, ln[:, None], out=nv_b, where=good[:, None])
                nv_b[~good] = (0.0, 0.0, 1.0)
            # Faces: template faces + per-instance vertex base offset
            fs = t_cur + bs * ft
            fe = fs + nb * ft
            fb = faces[fs:fe].reshape(nb, ft, 3)
            np.add(tf[None, :, :], np.arange(vs, ve, vt, dtype=np.int32)[:, None, None], out=fb)
            if neg.any():
                fb[neg] = fb[neg][:, :, [0, 2, 1]]
            # Colors
            if inst_c_const is not None:
                cols[vs:ve] = np.repeat(inst_c_const[bs:be], vt, axis=0)
            elif inst_c_lin is not None:
                cb_lin = inst_c_lin[bs:be]  # (nb, 4, 3): row 0 = c0, rows 1..3 = G
                cv = np.einsum("vj,njk->nvk", tp, cb_lin[:, 1:4, :], optimize=True)
                cv += cb_lin[:, 0:1, :]
                np.clip(cv, np.float32(0.0), np.float32(1.0), out=cv)
                cols[vs:ve] = cv.reshape(nb * vt, 3)
                del cv

        v_cur += n_inst * vt
        t_cur += n_inst * ft

    if rem_len:
        if cur + rem_len != end_offset:
            raise ValueError(f"{name}: LHP2 instanced remainder length mismatch")
        if rem_len < _LHP2_PREFIX.size:
            raise ValueError(f"{name}: truncated LHP2 remainder header")
        rmagic, rmode, rflags, _ = _LHP2_PREFIX.unpack_from(buf, cur)
        if rmagic != _LHP2_MAGIC or rmode != _LHP2_MODE_MESH:
            raise ValueError(f"{name}: invalid LHP2 remainder magic or mode")
        rinfo = _parse_lhp2_mesh(buf, cur + _LHP2_PREFIX.size, end_offset, rflags, name)
        (rv, rn, rf, rc), s1, s2 = _schedule_lhp2_mesh(rinfo, name, check, nrm_threads=1)
        for _, fn in s1 + s2:
            fn()
        if v_cur + len(rv) != total_v or t_cur + len(rf) != total_t:
            raise ValueError(f"{name}: LHP2 instanced + remainder total mismatch")
        verts[v_cur:v_cur + len(rv)] = rv
        nrms[v_cur:v_cur + len(rn)] = rn
        if len(rf):
            faces[t_cur:t_cur + len(rf)] = rf + np.int32(v_cur)
        if cols is not None and col_const_rgb is None:
            if rc is not None:
                cols[v_cur:v_cur + len(rv)] = rc
            else:
                cols[v_cur:v_cur + len(rv)] = 1.0
        v_cur += len(rv)
        t_cur += len(rf)
    elif cur != end_offset:
        raise ValueError(f"{name}: trailing bytes in LHP2 instanced payload")

    if v_cur != total_v or t_cur != total_t:
        raise ValueError(f"{name}: LHP2 instanced total count mismatch")
    return verts, nrms, faces, cols


def _run_job_graph(groups, workers, token):
    """Run job groups [(first, then)], each job a (cost, fn) pair. A group's ``then`` jobs are queued once all its
    ``first`` jobs are done; idle workers always take the most expensive ready job. workers <= 1: in order, here."""
    pending = sum(len(first) + len(then) for first, then in groups)
    if workers <= 1 or pending <= 1:
        for first, then in groups:
            for _, fn in first + then:
                _check(token)
                fn()
        return
    import heapq
    import threading

    cond = threading.Condition()
    heap = []
    left = [len(first) for first, _ in groups]
    errors = []
    seq = 0

    def push(g, jobs, stage):
        nonlocal seq
        for cost, fn in jobs:
            heapq.heappush(heap, (-cost, seq, g, stage, fn))
            seq += 1

    for g, (first, then) in enumerate(groups):
        if first:
            push(g, first, 0)
        else:
            push(g, then, 1)

    def worker():
        nonlocal pending
        while True:
            with cond:
                while not heap and pending and not errors:
                    cond.wait()
                if errors or not pending:
                    cond.notify_all()
                    return
                _, _, g, stage, fn = heapq.heappop(heap)
            try:
                fn()
            except BaseException as exc:     # noqa: BLE001 - re-raised on the calling thread
                with cond:
                    errors.append(exc)
                    cond.notify_all()
                return
            with cond:
                pending -= 1
                if stage == 0:
                    left[g] -= 1
                    if not left[g]:
                        push(g, groups[g][1], 1)
                cond.notify_all()

    threads = [threading.Thread(target=worker, name=f"npz-z2-{k}", daemon=True) for k in range(min(workers, pending))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    _check(token)


def _decode_lhp2_parts(archive, parts, token, compact):
    from ..gltf_data import zstd_decompress
    from ..load_control import LoadToken

    check = (lambda: _check(token)) if token is not None else None
    n_parts = len(parts)
    results = [None] * n_parts
    rows_meta = []
    groups = []
    meshes = []
    stage3_refs = []
    total_comp = 0
    nrm_tris = 0

    for i, original in enumerate(parts):
        _check(token)
        row = deepcopy(original)
        name = row.setdefault("name", f"Part {i + 1}")
        blob = archive[f"z{i}"]
        total_comp += len(blob)
        rows_meta.append((row, name))
        if blob.ndim != 1 or blob.dtype != np.uint8 or len(blob) < 4:
            raise ValueError(f"{name}: unreadable compressed part header")
        magic4 = blob[:4].tobytes()
        if magic4 == _LHP1_MAGIC:
            # Seamlessly support mixed LHP1 parts inside an LHP2 archive
            sub_rows, _ = _decode_lhp1_parts({f"z0": blob}, [row], token, compact)
            _, v, n, f, c = sub_rows[0]
            results[i] = (v, n, f.astype(np.int32, copy=False), c)
            continue
        if magic4 != _LHP2_MAGIC or len(blob) < _LHP2_PREFIX.size:
            raise ValueError(f"{name}: invalid compressed part magic")
        buf = memoryview(blob)
        _, mode, flags, _ = _LHP2_PREFIX.unpack_from(buf, 0)
        if mode == _LHP2_MODE_MESH:
            info = _parse_lhp2_mesh(buf, _LHP2_PREFIX.size, len(buf), flags, name)
            meshes.append((i, info, name))
            if not flags & _LHP2_F_NRM_OCT:
                nrm_tris += info["n_tris"]
        elif mode == _LHP2_MODE_INSTANCED:
            if len(buf) < _LHP2_PREFIX.size + _LHP2_INST_HDR.size:
                raise ValueError(f"{name}: truncated LHP2 instanced header")
            total_t = _LHP2_INST_HDR.unpack_from(buf, _LHP2_PREFIX.size)[2]
            def _job_inst(idx=i, b=buf, fl=flags, nm=name):
                results[idx] = _decode_lhp2_instanced(b, _LHP2_PREFIX.size, len(b), fl, nm, check)
            groups.append(([(20 * total_t, _job_inst)], []))
        elif mode in (_LHP2_MODE_REF_PART, _LHP2_MODE_REF_SUBSET):
            stage3_refs.append((i, mode, flags, buf, name))
        else:
            raise ValueError(f"{name}: unsupported LHP2 mode {mode}")

    cpu = max(1, os.cpu_count() or 1)
    use_pool = (token is None or type(token) is LoadToken) and total_comp >= 256 * 1024
    max_w = min(12, cpu)
    for i, info, name in meshes:
        # Normals of a part that holds much of the model's triangles get threads of their own.
        share = info["n_tris"] / nrm_tris if nrm_tris and not info["flags"] & _LHP2_F_NRM_OCT else 0.0
        thr = max(1, min(8, round(max_w * share))) if use_pool and info["n_tris"] >= 1_000_000 else 1
        results[i], first, then = _schedule_lhp2_mesh(info, name, check, nrm_threads=thr)
        groups.append((first, then))
    _run_job_graph(groups, max_w if use_pool else 1, token)

    def _run_jobs(jobs, pool_workers):
        if not jobs:
            return
        w = min(len(jobs), pool_workers)
        if w > 1 and use_pool:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=w, thread_name_prefix="npz-z2") as pool:
                for _ in pool.map(lambda fn: fn(), jobs):
                    _check(token)
        else:
            for fn in jobs:
                _check(token)
                fn()

    # Stage 3: decode REF_PART and REF_SUBSET parts in parallel
    def _decode_ref(item):
        idx, mode, flags, buf, name = item
        if check:
            check()
        off = _LHP2_PREFIX.size
        if mode == _LHP2_MODE_REF_PART:
            if off + _LHP2_REF_HDR.size > len(buf):
                raise ValueError(f"{name}: truncated LHP2 ref header")
            vals = _LHP2_REF_HDR.unpack_from(buf, off)
            src_idx = vals[0]
            mat = np.array(vals[1:13], dtype=np.float32).reshape(4, 3)
            col_len = vals[13]
            cur = off + _LHP2_REF_HDR.size
            if src_idx >= n_parts or results[src_idx] is None:
                raise ValueError(f"{name}: invalid LHP2 ref source part {src_idx}")
            sv, sn, sf, sc = results[src_idx]
            A, t = mat[:3, :], mat[3, :]
            if not np.isfinite(mat).all():
                raise ValueError(f"{name}: non-finite LHP2 ref transform")
            v = _affine_apply(sv, A, t)
            cof, det = _cofactor_3x3(A)
            if det < np.float32(0.0):
                cof = -cof
            n = _affine_apply(sn, cof)
            _unit_normals_inplace(n)
            f = sf[:, [0, 2, 1]].copy() if (flags & _LHP2_REF_FLIP) else sf.copy()
            c = None
            if flags & _LHP2_REF_HAS_COL:
                if flags & _LHP2_REF_USE_SRC_COL:
                    c = sc.copy() if sc is not None else None
                elif flags & _LHP2_REF_COL_CONST:
                    if cur + 12 != len(buf):
                        raise ValueError(f"{name}: invalid LHP2 ref constant color")
                    rgb = np.array(struct.unpack_from("<3f", buf, cur), dtype=np.float32)
                    c = np.broadcast_to(rgb, (len(v), 3)).copy()
                else:
                    if cur + col_len != len(buf):
                        raise ValueError(f"{name}: truncated LHP2 ref color payload")
                    c = _decode_lhc1(np.frombuffer(buf[cur:cur + col_len], dtype=np.uint8), len(v), [], name)
            elif cur != len(buf):
                raise ValueError(f"{name}: trailing bytes in LHP2 ref payload")
            results[idx] = (v, n, f, c)
        else:
            if off + _LHP2_SUB_HDR.size > len(buf):
                raise ValueError(f"{name}: truncated LHP2 subset header")
            vals = _LHP2_SUB_HDR.unpack_from(buf, off)
            src_idx, nv, nt = vals[0], vals[1], vals[2]
            mat = np.array(vals[3:15], dtype=np.float32).reshape(4, 3)
            vm_c, fm_c, col_len = vals[15], vals[16], vals[17]
            cur = off + _LHP2_SUB_HDR.size
            if cur + vm_c + fm_c + col_len != len(buf):
                raise ValueError(f"{name}: truncated LHP2 subset payload")
            if src_idx >= n_parts or results[src_idx] is None:
                raise ValueError(f"{name}: invalid LHP2 subset source part {src_idx}")
            sv, sn, sf, sc = results[src_idx]
            if not np.isfinite(mat).all():
                raise ValueError(f"{name}: non-finite LHP2 subset transform")
            vm_raw = zstd_decompress(buf[cur:cur + vm_c], max_output_size=(len(sv) + 7) // 8); cur += vm_c
            fm_raw = zstd_decompress(buf[cur:cur + fm_c], max_output_size=(len(sf) + 7) // 8); cur += fm_c
            v_keep = np.unpackbits(np.frombuffer(vm_raw, dtype=np.uint8))[:len(sv)].astype(bool)
            f_keep = np.unpackbits(np.frombuffer(fm_raw, dtype=np.uint8))[:len(sf)].astype(bool)
            if int(v_keep.sum()) != nv or int(f_keep.sum()) != nt:
                raise ValueError(f"{name}: LHP2 subset mask count mismatch")
            v_remap = np.cumsum(v_keep, dtype=np.int32) - np.int32(1)
            A, t = mat[:3, :], mat[3, :]
            v = _affine_apply(sv[v_keep], A, t)
            cof, det = _cofactor_3x3(A)
            if det < np.float32(0.0):
                cof = -cof
            n = _affine_apply(sn[v_keep], cof)
            _unit_normals_inplace(n)
            f = v_remap[sf[f_keep]]
            if flags & _LHP2_REF_FLIP:
                f = f[:, [0, 2, 1]].copy()
            c = None
            if flags & _LHP2_REF_HAS_COL:
                if flags & _LHP2_REF_USE_SRC_COL:
                    c = sc[v_keep].copy() if sc is not None else None
                elif flags & _LHP2_REF_COL_CONST:
                    rgb = np.array(struct.unpack_from("<3f", buf, cur), dtype=np.float32)
                    c = np.broadcast_to(rgb, (len(v), 3)).copy()
                else:
                    c = _decode_lhc1(np.frombuffer(buf[cur:cur + col_len], dtype=np.uint8), len(v), [], name)
            results[idx] = (v, n, f, c)

    _run_jobs([lambda it=it: _decode_ref(it) for it in stage3_refs], max_w)

    rows = []
    warnings = []
    for (row, name), (verts, nrms, faces_i32, cols) in zip(rows_meta, results):
        _check(token)
        faces = faces_i32 if (compact and len(verts) <= 2**31) else faces_i32.astype(np.int64)
        rows.append((row, verts, nrms, faces, cols))
    return rows, warnings


def decode_local_npz(path, token=None, warnings=None, *, _compact=False):
    """Return independent decoded rows in file order. Only viewer conversion opts into compact indices."""
    from ..load_control import LoadToken
    _check(token)
    warnings = warnings if warnings is not None else []
    rows = []
    with np.load(path, allow_pickle=False) as archive:
        keys = set(archive.files)
        raw_meta = archive["meta"]
        metadata = json.loads(raw_meta.tobytes().decode("utf-8"))
        parts = metadata["parts"]
        if parts and all(f"z{i}" in keys for i in range(len(parts))):
            # Dispatch transparently whether parts are LHP1, LHP2, or mixed
            first = archive["z0"]
            if len(first) >= 4 and first[:4].tobytes() == _LHP2_MAGIC:
                decoded_rows, msgs = _decode_lhp2_parts(archive, parts, token, _compact)
            else:
                decoded_rows, msgs = _decode_lhp1_parts(archive, parts, token, _compact)
            rows.extend(decoded_rows)
            warnings.extend(msgs)
            return metadata, rows
        workers = min(len(parts), 3, (os.cpu_count() or 1) - 1)

        def decode(i):
            return _decode_part(archive, keys, i, parts[i], token, _compact)

        # ZipFile synchronizes reads on the one open file. Each member has
        # its own inflater and array. Only the calling thread publishes rows
        # and warnings, in source order. Custom callbacks stay on that thread.
        pool = None
        if (workers > 1 and (token is None or type(token) is LoadToken)
                and sum(info.file_size for info in archive.zip.infolist()) >= _PARALLEL_BYTES):
            from concurrent.futures import ThreadPoolExecutor
            pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="npz")
        try:
            results = (pool.map if pool else map)(decode, range(len(parts)))
            for row, messages in results:
                _check(token)
                rows.append(row)
                warnings.extend(messages)
        finally:
            if pool:
                pool.shutdown(wait=True, cancel_futures=True)
    return metadata, rows


def _prune_selectors(value, names, warnings, context="controls"):
    selector_lists = {"hidden", "visible_parts", "part_names", "label_keys", "show_parts", "hide_parts", "selected_parts"}
    if isinstance(value, list):
        return [_prune_selectors(v, names, warnings, context) for v in value]
    if not isinstance(value, dict):
        return value
    result = {}
    for key, item in value.items():
        if key in selector_lists and isinstance(item, list) and all(isinstance(x, str) for x in item):
            absent = sorted(set(item) - names)
            if absent:
                warnings.append(f"{context}: removed-part references ignored: {', '.join(absent)}")
            result[key] = [x for x in item if x in names]
        elif key == "hosts" and isinstance(item, dict):
            absent = set(item) - names
            if absent:
                warnings.append(f"{context}: removed host references ignored: {', '.join(sorted(absent))}")
            result[key] = {k: deepcopy(v) for k, v in item.items() if k in names}
        else:
            result[key] = _prune_selectors(item, names, warnings, context)
    return result


def _companions(descriptor):
    value = _get(descriptor, "companions", {}) or {}
    if isinstance(value, dict):
        return value
    return {_get(v, "role", str(i)): v for i, v in enumerate(value)}


def _controls(entry, descriptor, metadata, decoded, warnings):
    from .anatomy_runtime_adapters import controls as helpers
    here = Path(helpers.__file__).parent
    root = _get(descriptor, "root", Path(_get(descriptor.primary, "path")).parent)
    companions = _companions(descriptor)
    supplied = {role: _json(value, root, warnings, role) for role, value in companions.items()
                if str(_get(value, "path", value)).lower().endswith(".json") or (isinstance(value, dict) and "path" not in value)}
    controls = _json(_get(descriptor, "runtime_controls", companions.get("runtime_controls")), root, warnings, "Runtime controls")
    names = [r[0]["name"] for r in decoded]
    if _get(_get(descriptor, "record", {}), "static_recipe", False):
        # Final standalone models carry their own presentation. Older organ
        # hooks and recipes describe different parts and must not leak into it.
        native = helpers._native(metadata, entry.id)
        native.update(helpers._native(supplied.get("teaching_recipe", {}), entry.id))
        native.update(deepcopy(controls.get("native", {})))
        native.setdefault("summary", getattr(entry, "summary", ""))
        native.setdefault("scale_note", getattr(entry, "scale_note", ""))
        native.setdefault("metres_per_unit", 0.0)
        if not isinstance(native.get("home_view"), (list, tuple)):
            native["home_view"] = [-.62, .42]
        native.setdefault("cutaway", [[1, 0, 0], [0, 0, 1]])
        native.setdefault("cut_at", [0, 0])
        native.setdefault("cut_on", False)
        native.setdefault("viewer_cameras", {})
        native["labels_on_open"] = False
        viewer = deepcopy(controls.get("viewer", {}))
        viewer.setdefault("mixed_schematic_scale", entry.id in helpers.MIXED_MODELS)
        viewer.setdefault("scale_note", native["scale_note"])
        result = dict(native=native, viewer=viewer, documents=[],
            teaching_views=[], functional_sequences=[], verified_documents=supplied,
            source_part_names=names, part_names=names,
            parts=[deepcopy(row) for row, *_ in decoded])
        # GLB geometry is read after its sidecar. Its selectors can only be
        # checked once those actual mesh names are available below.
        return _prune_selectors(result, set(names), warnings) if names else result
    controls["source_part_names"] = [p["name"] for p in controls.get("parts", [])] or list(names)
    inherited = json.loads((here / "inherited_defaults.json").read_text(encoding="utf-8"))
    native = deepcopy(inherited.get(entry.id, {}))
    native.update(deepcopy(helpers.EXPLICIT_DEFAULTS.get(entry.id, {})))
    docs = deepcopy(controls.get("documents", []))
    if not docs:
        folder = here / "source_data" / entry.id
        for path in sorted(folder.glob("document_*.json"), key=lambda p: int(p.stem.split("_")[-1])):
            docs.append(json.loads(path.read_text(encoding="utf-8")))
    views, sequences = [], []
    for document in docs:
        native.update(helpers._native(document, entry.id))
        if not views:
            views = helpers._views(document)
        sequences.extend(helpers._sequences(document))
    native.update(helpers._native(metadata, entry.id))
    for role in ("comparison", "native_defaults", "teaching_recipe", "teaching_views", "native_controls", "viewer"):
        if role in supplied:
            native.update(helpers._native(supplied[role], entry.id))
            views = helpers._views(supplied[role]) or views
    native.update(deepcopy(controls.get("native", {})))
    views = controls.get("teaching_views", views)
    sequences = controls.get("functional_sequences", sequences)
    cameras = deepcopy(native.get("viewer_cameras", {}))
    for view in views:
        camera = deepcopy(view.get("native_camera", view.get("camera", {})))
        if not camera:
            continue
        name = helpers._view_name(view, entry.id)
        if not name:
            continue
        if "visible_parts" in view:
            camera["hidden"] = [n for n in names if n not in view["visible_parts"]]
        if "hosts" in view:
            camera["hidden"] = [n for n in names if not view["hosts"].get(n, {}).get("visible", False)]
        for field in ("cut_on", "labels_on", "sections", "tissue_opacity_percent"):
            if field in view:
                camera[field] = deepcopy(view[field])
        camera.setdefault("note", view.get("caption", view.get("purpose", "")))
        cameras[name] = camera
    native["viewer_cameras"] = cameras
    native.setdefault("summary", getattr(entry, "summary", ""))
    native.setdefault("scale_note", getattr(entry, "scale_note", "") or "Scale not supplied for this local model.")
    native.setdefault("metres_per_unit", 0.0)
    native.setdefault("home_view", [-.62, .42])
    native.setdefault("cutaway", [[1, 0, 0], [0, 0, 1]])
    native.setdefault("cut_at", [0, 0])
    native.setdefault("cut_on", False)
    if native.get("start_view") not in cameras:
        native["start_view"] = next(iter(cameras), None)
    controls.update(native=native, documents=docs, teaching_views=views, functional_sequences=sequences,
                    parts=[deepcopy(r[0]) for r in decoded], part_names=names,
                    verified_documents={**controls.get("verified_documents", {}), **supplied})
    controls.setdefault("viewer", {})
    controls["viewer"].setdefault("mixed_schematic_scale", entry.id in helpers.MIXED_MODELS)
    controls["viewer"].setdefault("scale_note", native["scale_note"])
    return _prune_selectors(controls, set(names), warnings) if names else controls


def _load_color_companion(descriptor, decoded, warnings, token=None):
    companions = _companions(descriptor)
    if "colors" not in companions:
        return
    root = _get(descriptor, "root", Path(descriptor.primary.path).parent)
    contract = _json(companions.get("color_contract"), root, warnings, "Color mapping")
    rows = {row.get("name"): row for row in contract.get("parts", [])}
    try:
        with np.load(_path(companions["colors"], root), allow_pickle=False) as archive:
            for i, (meta, vertices, normals, faces, inline) in enumerate(decoded):
                _check(token)
                if inline is not None:
                    continue
                key = rows.get(meta["name"], {}).get("array_key", f"c{i}")
                if key not in archive:
                    continue
                colors = _colors(archive[key], len(vertices), warnings, meta["name"])
                decoded[i] = (meta, vertices, normals, faces, colors)
    except (OSError, ValueError, KeyError) as exc:
        warnings.append(f"Optional color companion unavailable: {exc}")


def _animation(descriptor, micro, parts, controls, warnings, decoded, token):
    companions = _companions(descriptor)
    if "animation" not in companions:
        return
    root = descriptor.root
    source_names = controls.get("source_part_names", [p.name for p in parts])
    attached = 0
    try:
        with np.load(_path(companions["animation"], root), allow_pickle=False) as archive:
            for part, source in zip(parts, decoded):
                _check(token)
                if part.name not in source_names:
                    warnings.append(f"{part.name}: no source animation mapping; displayed statically")
                    continue
                index = source_names.index(part.name)
                if f"m{index}" not in archive:
                    continue
                morph = archive[f"m{index}"].astype(np.float32, copy=False)
                phase = archive[f"f{index}"]
                count = len(source[1])
                if morph.ndim != 3 or morph.shape[0] != count or morph.shape[2] != 3 or phase.shape != (count,) or not np.isfinite(morph).all() or not np.isfinite(phase).all():
                    warnings.append(f"{part.name}: stale vertex animation disabled; geometry remains available")
                    continue
                part.anim = {"morph": morph, "phase": phase}
                attached += 1
        if attached and descriptor.model_id == "pancreas":
            from .anatomy_runtime_adapters.pancreas_animation import make_animation
            micro.animation = make_animation()
        elif attached:
            warnings.append("Animation channels are present but no compatible native animation controller was supplied")
    except (OSError, ValueError, KeyError) as exc:
        warnings.append(f"Optional animation unavailable: {exc}")


def _component_descriptor(entry, descriptor, warnings):
    component = getattr(entry, 'component', 'main')
    if component == 'main':return descriptor, None
    components = _get(descriptor, 'components', {}) or {}
    record = components.get(component, _companions(descriptor).get(component))
    root = Path(_get(descriptor, 'root', Path(descriptor.primary.path).parent))
    try:
        if record is None:raise ValueError('No saved component was imported')
        record = dict(record) if isinstance(record, dict) else {'path':record}
        primary = record.get('primary', record)
        path = _path(primary, root)
        if path.suffix.lower() not in ('.npz', '.glb') or not path.is_file():
            raise ValueError('The saved component file is missing or unsupported')
        child = SimpleNamespace(model_id=entry.id, variant=entry.variant, root=root,
            primary=SimpleNamespace(path=path, format=path.suffix[1:]),
            companions=record.get('companions', {}), runtime_controls=record.get('runtime_controls'),
            token=(*_get(descriptor,'token',(entry.id,entry.variant)),component), record=record)
        return child, component
    except (OSError,ValueError,TypeError,KeyError) as exc:
        warnings.append(f'{component} unavailable: {exc}. Showing the main model instead.')
        entry.component='main'
        return descriptor, None


def _component_controls(entry, descriptor, metadata, decoded, warnings):
    """A separate scene must never inherit the organ's cameras or physical ruler."""
    from .anatomy_runtime_adapters.components import INSET_SCALE_NOTE
    controls = _json(_get(descriptor,'runtime_controls'),descriptor.root,warnings,'Component controls')
    names=[row['name'] for row,*_ in decoded]
    native=dict(summary='Separate enlarged cell inset.', scale_note=INSET_SCALE_NOTE,
                metres_per_unit=0.,cut_on=False,labels_on_open=False,home_view=[-.62,.42],
                cutaway=[[1,0,0],[0,0,1]],cut_at=[0,0])
    pose={'type':'ORTHO','position':[2.4,2.8,3.2],'target':[0,.1,0],'ortho_width':2.7,'cut_on':False}
    native['viewer_cameras']={
        'V1':dict(pose,title='Cell walls and open lumens',hidden=[n for n in names if n.endswith('/ nucleus') or n.endswith('/ basement membrane')]),
        'V2':dict(pose,title='Basal lamina and nuclei',hidden=[])}
    native['start_view']='V1'
    native.update(deepcopy(controls.get('native',{})))
    native['metres_per_unit']=0.  # Component coordinates are an enlarged schematic space.
    controls.update(native=native,parts=[deepcopy(row) for row,*_ in decoded],part_names=names,
        documents=[],verified_documents={},teaching_views=controls.get('teaching_views',[]),
        functional_sequences=controls.get('functional_sequences',[]),source_part_names=names,
        viewer={'mixed_schematic_scale':True,'scale_note':native['scale_note']})
    return _prune_selectors(controls,set(names),warnings)


def _local_parts(decoded, cached, token, disposable):
    from ..micro.base import Part
    from ..micro.geometry import Mesh
    from ..viewer.prepared_cache import StubMesh
    parts = []
    for row, vertices, normals, faces, _ in decoded:
        _check(token)
        if cached is not None:
            mesh = StubMesh(len(vertices), len(faces))
        elif disposable:
            # Already validated, privately owned arrays. Mesh.add would widen
            # compact indices again. Only these disposable local chunks may be
            # released by the viewer as soon as it packs each part.
            mesh = Mesh()
            mesh.parts.append((vertices, normals, faces))
            mesh._release_after_pack = True
        else:
            mesh = Mesh().add(vertices, faces, normals)
        part = Part(row["name"], row.get("group", "Model"), row.get("color", "#c98f88"),
                    mesh, row.get("description", ""),
                    **{key: row[key] for key in ("alpha", "category", "label", "rank", "clip", "bulk", "detail") if key in row})
        for key, value in row.items():
            if key not in ("mesh", "anim"):
                setattr(part, key, deepcopy(value))
        parts.append(part)
    return parts


def prepare_local_model(entry, token=None):
    """Open a library model. The prepared-model cache is used when it holds this exact file; any trouble with it
    (stale, damaged, mismatched) falls back to the ordinary decode-and-build path without a message.

    An entry that was read as good but does not fit what the file builds is replaced: the file is opened again under
    the same key without the entry (so the model keeps its identity, and its clusters can be kept), and only when that
    open has worked is the entry removed, so that this open's save puts a fresh one in its place. That happens once
    per key and run: if the entry does not fit a second time, or cannot be removed, the key is opened with the cache
    off for the rest of the run (prepared_cache.may_replace, drop_unfit, unfit)."""
    from ..viewer import prepared_cache
    if getattr(entry, "_prepared_used", False):
        entry._prepared_used = False
    try:
        return _prepare_local_model(entry, token, True)
    except LoadCancelled:
        raise
    except Exception:
        if not getattr(entry, "_prepared_used", False):
            raise
    key = getattr(entry, "_prepared_tried", None)
    entry._prepared_used = False
    if not prepared_cache.may_replace(key):
        return _prepare_local_model(entry, token, False)
    model = _prepare_local_model(entry, token, True, lookup=False)
    prepared_cache.drop_unfit(key)
    return model


def _prepare_local_model(entry, token, use_cache, lookup=True):
    from .anatomy_runtime_adapters.runtime import NativeBackend, _prepare_hooks, _hook, _resolve_fit_cameras, _retire_native_backing
    _check(token)
    descriptor = getattr(entry, "descriptor", None) or entry.store.resolve(entry.id, entry.variant)
    entry.descriptor = descriptor
    warnings = []
    descriptor, component = _component_descriptor(entry, descriptor, warnings)
    standalone = bool(_get(_get(descriptor, "record", {}), "static_recipe", False))
    root = Path(_get(descriptor, "root", Path(descriptor.primary.path).parent))
    path = _path(descriptor.primary, root)
    # Some older native teaching hooks call this field 'sha256' but only use a
    # 64-hex string as a view/session binding. This random opaque session token
    # is NOT a checksum, is never persisted as evidence, and binds no file bytes.
    local_binding = uuid.uuid4().hex + uuid.uuid4().hex
    companions = _companions(descriptor)
    assets = {role: SimpleNamespace(path=_path(value, root)) for role, value in companions.items()
              if not isinstance(value, dict) or "path" in value}
    bound = SimpleNamespace(model_id=entry.id, variant=entry.variant, label=getattr(entry, "label", entry.variant),
                            root=root, token=_get(descriptor, "token", (entry.id, entry.variant, str(path))),
                            companions=companions, assets=assets,
                            primary=SimpleNamespace(path=path, format=path.suffix.lower().lstrip("."), sha256=local_binding),
                            generation_id="local", descriptor_sha256=None)
    backend = NativeBackend()
    if path.suffix.lower() == ".npz":
        from ..viewer import prepared_cache
        guide = load_part_guide(entry.id)
        retired = guide.excluded_groups
        # The key holds what the files contain, not where they lie. A library model also names itself, because its
        # hooks and guide can shape the parts; a file opened on its own has no hooks, so a copy of it shares the entry.
        owner = None if standalone and str(entry.id).startswith("file:") else [str(entry.id), bool(standalone)]
        # Inline companions (notably color_contract) can change the packed colors
        # without touching the mesh or the external color archive.
        inputs = [(role, assets[role].path if role in assets else value) for role, value in companions.items()]
        key = (prepared_cache.make_key(path, inputs, retired, owner=owner)
               if use_cache and not component else None)
        if key and prepared_cache.unfit(key):
            key = None                  # its entry did not fit twice in this run: as with the cache off
        prepared_key = key              # kept under its own name: the loops below use ``key`` for other things
        cached = prepared_cache.lookup(key, touch=False) if key and lookup else None
        entry._prepared_used = cached is not None
        entry._prepared_tried = key if cached is not None else None
        # A native hook can retain a mesh or read a color provider again.
        # Transfer ownership only when no hook can observe the source parts.
        disposable = cached is None and (standalone or bool(component))
        if cached is not None:
            # stand-in arrays of the recorded sizes: the real ones come memory-mapped from the cache
            with np.load(path, allow_pickle=False) as archive:
                metadata = json.loads(archive["meta"].tobytes().decode("utf-8"))
            decoded = prepared_cache.stub_rows(metadata, cached.manifest)
            warnings.extend(cached.decode_warnings)
        else:
            metadata, decoded = decode_local_npz(path, token, warnings, _compact=disposable)
        sizes = [(len(v), len(f), c is not None) for _, v, _, f, c in decoded]
        kept = list(range(len(decoded)))
        if retired:
            # Parts a model's guide retires (the adrenal gland that came with the kidney); references to them in
            # views and recipes are pruned like any removed part.
            kept = [i for i, row in enumerate(decoded) if row[0].get("group", "Model") not in retired]
            decoded = [decoded[i] for i in kept]
            metadata = {**metadata, "parts": [p for p in metadata.get("parts", []) if p.get("group", "Model") not in retired]}
        if cached is None:
            _load_color_companion(descriptor, decoded, warnings, token)
        if key and cached is None:
            for i, slot in enumerate(kept):
                sizes[slot] = (sizes[slot][0], sizes[slot][1], decoded[i][4] is not None)
            plan = dict(key=key, source=dict(path=str(path)), decode=sizes, warnings=list(warnings))
        else:
            plan = None
        controls = (_component_controls(entry, descriptor, metadata, decoded, warnings) if component else
                    _controls(entry, descriptor, metadata, decoded, warnings))
        part_metadata = [row[0] for row in decoded]
        parts = _local_parts(decoded, cached, token, disposable)
        micro = backend.micro(entry.id, entry.name, controls["native"].get("summary", ""), parts)
        for key, value in controls["native"].items():
            setattr(micro, key, deepcopy(value))
        colors = {row["name"]: color for row, v, n, f, color in decoded if color is not None}
        color_uses = Counter(row["name"] for row in part_metadata) if disposable and colors else None
        linear = {row["name"]: row["color_linear"] for row in part_metadata if "color_linear" in row}
        def vertex_colors(name, positions):
            if name in colors:
                if color_uses is None:
                    return colors[name]
                # Preserve last-color-wins for repeated part names, then release.
                color_uses[name] -= 1
                return colors[name] if color_uses[name] else colors.pop(name)
            if name in linear:
                return np.broadcast_to(np.asarray(linear[name], dtype=np.float32), (len(positions), 3))
            return None
        micro.viewer_vertex_colors = vertex_colors
        micro.runtime_descriptor = bound
        _animation(bound, micro, parts, controls, warnings, decoded, token)
        del decoded
        hooks_available = not standalone
        try:
            if not component and not standalone:
                _prepare_hooks(bound, micro, controls, parts)
        except LoadCancelled:
            raise
        except Exception as exc:
            hooks_available = False
            warnings.append(f"Some model-specific controls are unavailable for these parts: {exc}")
        if cached is not None:
            from app.viewer.procedural import ProceduralModel
            with prepared_cache.using(cached):
                model = ProceduralModel(micro, parts=parts)
            model.lod = cached.lod
        else:
            model = backend.procedural(micro, parts)
            model._prepared_plan = plan
        # What the cluster store knows this model by (app/gpu/cluster_cache.py), on a first open (arrays in RAM) as
        # on a later one (arrays mapped from the entry of this key): the first open can then save its clusters.
        model._prepared_key = prepared_key
        try:
            if not standalone and entry.id == "tooth" and controls["documents"]:
                _hook(entry.id, "teaching").apply_to_viewer_model(model, controls["documents"][0], model_id=entry.id)
            elif not standalone and entry.id == "tongue_papillae" and controls["documents"]:
                _hook(entry.id, "teaching").install_native_metadata(model, contract=controls["documents"][0], model_id=entry.id)
        except LoadCancelled:
            raise
        except Exception as exc:
            warnings.append(f"Some teaching metadata could not follow the current parts: {exc}")
        model.metres_per_unit = float(controls["native"].get("metres_per_unit", 0))
        catalog = controls.get("verified_documents", {}).get("catalog", {})
        for item in model.items:
            display = catalog.get("parts", {}).get(item.key, {})
            if display.get("name"):
                item.name = display["name"]
            if not item.description and display.get("description"):
                item.description = display["description"]
            if display.get("atlas"):
                item.atlas = list(display["atlas"])
            if guide.names.get(item.key):
                # A readable name in place of a build label; the key and the old name still find the part.
                item.former_names = [item.name]
                item.name = guide.names[item.key]
        _retire_native_backing(model, part_metadata)
    elif path.suffix.lower() == ".glb":
        from app.viewer.model import Model
        controls = (_component_controls(entry, descriptor, {}, [], warnings) if component else
                    _controls(entry, descriptor, {}, [], warnings))
        side = controls.get("verified_documents", {}).get("viewer")
        guide = load_part_guide(entry.id)
        class LocalGLB(Model):
            def _load_sidecar(self):
                if isinstance(side, dict) and side:
                    return deepcopy(side)
                return super()._load_sidecar()
            def keep_node(self, node_index):
                return self.doc.nodes[node_index].extras.get("group", "Model") not in guide.excluded_groups
        model = LocalGLB(path)
        transported = getattr(model, "native_transport", {}).get("controls")
        if isinstance(transported, dict):
            # Exact native-to-GLB copies carry their resolved teaching state.
            # Bare GLB loading must not replace it with unrelated organ defaults.
            controls = deepcopy(transported)
        catalog = controls.get("verified_documents", {}).get("catalog")
        if catalog:
            from app.viewer.catalog import apply_meta
            apply_meta(model, catalog)
        for item in model.items:
            if guide.names.get(item.key):
                item.former_names = [item.name]
                item.name = guide.names[item.key]
        names = {item.key for item in model.items}
        controls = _prune_selectors(controls, names, warnings)
        if transported is not None:
            model.cameras = deepcopy(controls["native"].get("viewer_cameras", model.cameras))
        else:
            model.cameras = _prune_selectors(model.cameras, names, warnings, "GLB cameras")
        if 'lod' in assets:
            from ..viewer import precomputed_lod
            binding = {role: asset.path for role, asset in assets.items() if role in ('viewer', 'catalog')}
            runtime_controls = _get(descriptor, 'runtime_controls')
            if runtime_controls is not None:
                binding['runtime_controls'] = _path(runtime_controls, root)
            try:
                model.lod = precomputed_lod.load(model, assets['lod'].path, path, binding,
                                                check=lambda: _check(token))
                model.precomputed_lod_used = True
            except LoadCancelled:
                raise
            except Exception as exc:
                warnings.append(f"Optional precomputed LOD ignored; ordinary geometry preparation retained: {exc}")
                model.precomputed_lod_used = False
        hooks_available = not standalone if transported is not None else True
    else:
        raise ValueError("Local model must be NPZ or GLB")
    try:
        _resolve_fit_cameras(model, controls)
    except LoadCancelled:
        raise
    except Exception as exc:
        warnings.append(f"An optional named-camera anchor is unavailable: {exc}")
    if not model.cameras:
        lo, hi = np.asarray(model.bounds_min), np.asarray(model.bounds_max)
        center = (lo + hi) * .5
        radius = max(float(np.linalg.norm(hi - lo)), .001)
        model.cameras = {"Home": {"position": (center + radius * np.array([1., .6, 1.5])).tolist(), "target": center.tolist(), "type": "PERSP", "fov_deg": 40, "hidden": []}}
    model.camera_order = list(model.cameras)
    controls["native"]["viewer_cameras"] = deepcopy(model.cameras)
    opening = controls["native"].get("start_view")
    if opening not in model.cameras:
        opening = model.sidecar.get("start_view")
    if opening not in model.cameras:
        opening = next(iter(model.cameras))
    controls["native"]["start_view"] = opening
    model.sidecar.update(deepcopy(controls.get("viewer", {})))
    model.sidecar.update(start_view=opening, variant=entry.variant, variant_label=bound.label, model_id=entry.id, local_library=True)
    if component:
        model.runtime_component_id = component
        model.runtime_component_descriptor = descriptor
        model.metres_per_unit = 0.
        model.sidecar["component_id"] = component
    model.runtime_controls = controls
    model.runtime_descriptor = bound
    model.runtime_identity = bound.token
    model.runtime_entry = entry
    model.runtime_hooks_available = hooks_available
    model.runtime_warnings = list(dict.fromkeys(warnings))
    entry.micro = SimpleNamespace(labels_on_open=controls["native"].get("labels_on_open", False))
    entry.scale_note = controls["native"].get("scale_note", getattr(entry, "scale_note", ""))
    _check(token)
    return model
