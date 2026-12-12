"""Perceptually lossless & lossless asset compression converter and verifier for Layered Human.

Supports:
  - Local model .npz archives (LHP1 chunked Zstd inside ZIP_STORED .npz + LHC1 color companions)
  - Binary glTF .glb models (LHGB with unreferenced-view stripping + chunked Zstd streams; v2 presets also weld and
    renumber primitives that own their accessors and store joint escape-coded positions and high-water-mark indices)
  - Anatomy atlas buffers (LHAV1 vertices.bin + LHAI1 indices.bin with per-structure AABB q16 + oct normals)
  - Histology image audit (PNG/JPG -> WebP savings report without modifying source files)

By default, never overwrites source files in place; write converted copies to a separate output directory.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import struct
import sys
import tempfile
import time
import zipfile
from collections import Counter
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.data import (
    LHAI_MAGIC,
    LHAV_MAGIC,
    Dataset,
    _ATLAS_RUN_DTYPE,
    _ATLAS_VDTYPE,
    _LHAI_CHUNK,
    _LHAI_HDR,
    _LHAV_CHUNK,
    _LHAV_HDR,
)
from app.gltf_data import (
    LHGB_MAGIC,
    Accessors,
    _LHGB_CHUNK,
    _LHGB_COL_META,
    _LHGB_HDR,
    _LHGB_IDX2_CH,
    _LHGB_NRM2_CH,
    _LHGB_NRM2_META,
    _LHGB_POS2_CH,
    _LHGB_POS2_META,
    _LHGB_POS_META,
    _LHGB_SIMPLE_META,
    _LHGB_STREAM,
    _LHGB_STREAM_COL,
    _LHGB_STREAM_IDX,
    _LHGB_STREAM_IDX2,
    _LHGB_STREAM_NRM,
    _LHGB_STREAM_NRM2,
    _LHGB_STREAM_POS,
    _LHGB_STREAM_POS2,
    _LHGB_STREAM_RAW,
    compute_smooth_normals,
    decode_pos_esc_i8_into,
    decode_strip_chunk_into,
    encode_esc_i8_deltas,
    encode_hwm_indices,
    encode_oct_normals,
    encode_oct_nrm_residual,
    encode_pos_esc_i8,
    encode_srgb8_colors,
    encode_strip_lifo,
    encode_u16_colors,
    encode_u16_cols,
    encode_u32_deltas,
    load_buffers,
    oct_quantize,
    quantize_positions,
    quantize_positions_axes,
    read_container,
    zstd_compress,
)
from app.variants.local_runtime import (
    _LHC1_HDR,
    _LHC1_MAGIC,
    _LHP1_CHECK_ZERO_NRM,
    _LHP1_CHUNK,
    _LHP1_COL_U16,
    _LHP1_HAS_COL,
    _LHP1_HAS_NRM,
    _LHP1_HDR,
    _LHP1_LOSSLESS_NRM,
    _LHP1_LOSSLESS_POS,
    _LHP1_MAGIC,
    _LHP2_COL_CH,
    _LHP2_F_COL_CONST,
    _LHP2_F_COL_U16,
    _LHP2_F_HAS_COL,
    _LHP2_F_IDX_STRIP,
    _LHP2_F_NRM_OCT,
    _LHP2_F_NRM_RESIDUAL,
    _LHP2_F_NRM_SMOOTH,
    _LHP2_F_POS_ESC,
    _LHP2_IDX_CH,
    _LHP2_INST_HDR,
    _LHP2_MAGIC,
    _LHP2_MESH_HDR,
    _LHP2_MODE_INSTANCED,
    _LHP2_MODE_MESH,
    _LHP2_MODE_REF_PART,
    _LHP2_MODE_REF_SUBSET,
    _LHP2_NRM_CH,
    _LHP2_POS_CH,
    _LHP2_PREFIX,
    _LHP2_REF_COL_CONST,
    _LHP2_REF_FLIP,
    _LHP2_REF_HAS_COL,
    _LHP2_REF_HDR,
    _LHP2_REF_USE_SRC_COL,
    _LHP2_SUB_HDR,
    _LHP2_T_COL_CONST,
    _LHP2_T_COL_LINEAR,
    _LHP2_T_COL_VERT,
    _LHP2_T_LIN_F16,
    _LHP2_T_SMOOTH_NRM,
    _LHP2_TMPL_HDR,
    _cofactor_3x3,
    decode_local_npz,
)

PRESETS = {
    "high": {"pos_bits": 16, "nrm_bits": 10, "col_mode": 8, "zstd_level": 12, "lossless": False, "version": 1},
    "max": {"pos_bits": 15, "nrm_bits": 8, "col_mode": 8, "zstd_level": 15, "lossless": False, "version": 1},
    "lossless": {"pos_bits": 32, "nrm_bits": 32, "col_mode": 16, "zstd_level": 12, "lossless": True, "version": 1},
    # v2: decodes faster than LHP1 (the loading-time rule): high-water-mark indices and stored octahedral normals.
    "v2": {
        "version": 2, "pos_bits": 13, "pos_min_bits": 8, "pos_max_bits": 14,
        "target_rel": 5.5e-5, "nrm_bits": 8, "nrm_smooth_p50": 1.4, "nrm_smooth_p95": 3.8,
        "nrm_deadzone_deg": 1.3, "col_mode": 8, "zstd_level": 19, "lossless": False,
        "instancing": True, "part_refs": True, "weld_exact": True, "idx_mode": "hwm", "nrm_mode": "oct",
    },
    # v2_small: about 20% smaller than v2 but about twice as slow to decode as LHP1 (strip indices, smooth normals
    # recomputed on load plus sparse residuals).
    "v2_small": {
        "version": 2, "pos_bits": 13, "pos_min_bits": 8, "pos_max_bits": 14,
        "target_rel": 5.5e-5, "nrm_bits": 8, "nrm_smooth_p50": 1.4, "nrm_smooth_p95": 3.8,
        "nrm_deadzone_deg": 1.3, "col_mode": 8, "zstd_level": 19, "lossless": False,
        "instancing": True, "part_refs": True, "weld_exact": True, "idx_mode": "strip", "nrm_mode": "auto",
    },
}

_NPZ_POS_CHUNK = 1_000_000
_NPZ_IDX_CHUNK = 3_000_000
_GLB_VERT_CHUNK = 1_500_000
_GLB_IDX_CHUNK = 4_500_000
_ATLAS_VERT_CHUNK = 450_000
_ATLAS_IDX_CHUNK = 3_000_000


def _normal_angle_deg(n0: np.ndarray, n1: np.ndarray) -> np.ndarray:
    """Numerically stable angle in degrees (Kahan formula: exact 0.0 for identical float32 normals)."""
    a = np.asarray(n0, dtype=np.float64)
    b = np.asarray(n1, dtype=np.float64)
    la = np.linalg.norm(a, axis=1, keepdims=True)
    lb = np.linalg.norm(b, axis=1, keepdims=True)
    a = np.divide(a, la, out=np.zeros_like(a), where=la > 1e-12)
    b = np.divide(b, lb, out=np.zeros_like(b), where=lb > 1e-12)
    chord = np.linalg.norm(a - b, axis=1)
    return np.degrees(2.0 * np.arcsin(np.clip(0.5 * chord, 0.0, 1.0)))


def _ensure_safe_dst(src: Path, dst: Path, in_place: bool) -> None:
    if src.resolve() == dst.resolve() and not in_place:
        raise ValueError(f"Refusing to overwrite source in place without --in-place: {src}")


def _write_atomic(dst: Path, write_fn) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=str(dst.parent))
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        write_fn(tmp)
        tmp.replace(dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _linear_to_srgb255(c: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(c, dtype=np.float32), 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1.0 / 2.4) - 0.055) * 255.0


# ------------------------------------------------------------------ NPZ compression (LHP1 + LHC1)

def _encode_lhp1_part(pos: np.ndarray, nrm: np.ndarray | None, faces: np.ndarray, col: np.ndarray | None, cfg: dict) -> np.ndarray:
    level = cfg["zstd_level"]
    lossless = cfg["lossless"]
    pos_bits = 32 if lossless else cfg["pos_bits"]
    nrm_bits = 32 if lossless else cfg["nrm_bits"]
    col_mode = cfg["col_mode"]

    pos = np.ascontiguousarray(pos, dtype=np.float32)
    n_verts = len(pos)
    faces_i32 = np.ascontiguousarray(faces, dtype=np.int32).reshape(-1, 3)
    n_tris = len(faces_i32)

    flags = 0
    if lossless:
        flags |= _LHP1_LOSSLESS_POS
        lo = np.zeros(3, dtype=np.float64)
        span = np.zeros(3, dtype=np.float64)
        q_pos = None
    else:
        q_pos, lo, span = quantize_positions(pos, bits=pos_bits)

    pos_chunks = []
    if n_verts:
        for s in range(0, n_verts, _NPZ_POS_CHUNK):
            e = min(s + _NPZ_POS_CHUNK, n_verts)
            c = e - s
            if lossless:
                raw = np.ascontiguousarray(pos[s:e].view(np.uint8).reshape(c, 12).T).tobytes()
            else:
                raw = encode_u16_cols(q_pos[s:e], bits=pos_bits)
            blob = zstd_compress(raw, level=level, threads=-1)
            pos_chunks.append((s, c, 0, 0, blob))

    nrm_chunks = []
    if nrm is not None and len(nrm) == n_verts:
        flags |= _LHP1_HAS_NRM
        nrm = np.ascontiguousarray(nrm, dtype=np.float32)
        if lossless:
            flags |= _LHP1_LOSSLESS_NRM
        else:
            # Check if any source normal is near-zero so loader only runs repair check when needed
            l1 = np.abs(nrm[:, 0]) + np.abs(nrm[:, 1]) + np.abs(nrm[:, 2])
            if bool(np.any(l1 < 1e-12)):
                flags |= _LHP1_CHECK_ZERO_NRM
        if n_verts:
            for s in range(0, n_verts, _NPZ_POS_CHUNK):
                e = min(s + _NPZ_POS_CHUNK, n_verts)
                c = e - s
                if lossless:
                    raw = np.ascontiguousarray(nrm[s:e].view(np.uint8).reshape(c, 12).T).tobytes()
                else:
                    raw = encode_oct_normals(nrm[s:e], bits=nrm_bits)
                blob = zstd_compress(raw, level=level, threads=-1)
                nrm_chunks.append((s, c, 0, 0, blob))

    idx_chunks = []
    flat = faces_i32.ravel()
    if len(flat):
        for s in range(0, len(flat), _NPZ_IDX_CHUNK):
            e = min(s + _NPZ_IDX_CHUNK, len(flat))
            c = e - s
            nbytes, raw = encode_u32_deltas(flat[s:e])
            blob = zstd_compress(raw, level=level, threads=-1)
            idx_chunks.append((s, c, nbytes, 0, blob))

    col_chunks = []
    if col is not None and len(col) == n_verts:
        flags |= _LHP1_HAS_COL
        col = np.ascontiguousarray(col[:, :3], dtype=np.float32)
        if col_mode == 16:
            flags |= _LHP1_COL_U16
        if n_verts:
            for s in range(0, n_verts, _NPZ_POS_CHUNK):
                e = min(s + _NPZ_POS_CHUNK, n_verts)
                c = e - s
                raw = encode_u16_colors(col[s:e]) if col_mode == 16 else encode_srgb8_colors(col[s:e])
                blob = zstd_compress(raw, level=level, threads=-1)
                col_chunks.append((s, c, 0, 0, blob))

    header = _LHP1_HDR.pack(
        _LHP1_MAGIC, n_verts, n_tris, flags, pos_bits, nrm_bits, 0,
        float(lo[0]), float(lo[1]), float(lo[2]),
        float(span[0]), float(span[1]), float(span[2]),
        len(pos_chunks), len(nrm_chunks), len(idx_chunks), len(col_chunks),
    )
    all_chunks = pos_chunks + nrm_chunks + idx_chunks + col_chunks
    table = b"".join(_LHP1_CHUNK.pack(o, c, nb, cf, 0, len(b)) for o, c, nb, cf, b in all_chunks)
    body = b"".join(b for *_, b in all_chunks)
    return np.frombuffer(header + table + body, dtype=np.uint8).copy()


def _encode_lhc1_color(col: np.ndarray, mode: int = 8, level: int = 12) -> np.ndarray:
    c = np.ascontiguousarray(col, dtype=np.float32)
    if c.ndim != 2 or c.shape[1] not in (3, 4):
        raise ValueError(f"Unsupported color array shape: {c.shape}")
    raw = encode_u16_colors(c) if mode == 16 else encode_srgb8_colors(c)
    blob = zstd_compress(raw, level=level, threads=-1)
    hdr = _LHC1_HDR.pack(_LHC1_MAGIC, len(c), c.shape[1], mode, 0, len(blob))
    return np.frombuffer(hdr + blob, dtype=np.uint8).copy()


def compress_npz(src: Path, dst: Path, *, preset: str = "high", pos_bits: int | None = None,
                 nrm_bits: int | None = None, zstd_level: int | None = None, in_place: bool = False,
                 preserve_vertex_order: bool = False) -> dict:
    src, dst = Path(src), Path(dst)
    _ensure_safe_dst(src, dst, in_place)
    cfg = dict(PRESETS[preset])
    if pos_bits is not None:
        cfg["pos_bits"] = pos_bits
        cfg["pos_max_bits"] = pos_bits
    if nrm_bits is not None:
        cfg["nrm_bits"] = nrm_bits
    if zstd_level is not None:
        cfg["zstd_level"] = zstd_level

    t0 = time.perf_counter()
    orig_size = src.stat().st_size
    with np.load(src, allow_pickle=False) as arc:
        is_model = "meta" in arc.files
        if not is_model:
            # Companion color archive (e.g. vertex_colors.npz)
            out_arrays = {}
            for key in arc.files:
                arr = arc[key]
                if arr.ndim == 2 and arr.shape[1] in (3, 4) and arr.dtype.kind == "f":
                    out_arrays[key] = _encode_lhc1_color(arr, mode=cfg["col_mode"], level=cfg["zstd_level"])
                else:
                    out_arrays[key] = arr
            def _save_col(p):
                with p.open("wb") as fh:
                    np.savez(fh, **out_arrays)
            _write_atomic(dst, _save_col)
            new_size = dst.stat().st_size
            return {
                "kind": "npz_colors", "src": str(src), "dst": str(dst), "preset": preset,
                "orig_bytes": orig_size, "new_bytes": new_size,
                "saved_pct": round(100.0 * (1.0 - new_size / max(orig_size, 1)), 2),
                "encode_s": round(time.perf_counter() - t0, 3),
            }

    if cfg.get("version") == 2:
        return compress_npz_v2(src, dst, cfg, preset=preset, preserve_vertex_order=preserve_vertex_order,
                               orig_size=orig_size, t0=t0)

    metadata, rows = decode_local_npz(src, _compact=True)
    with np.load(src, allow_pickle=False) as arc:
        meta_bytes = arc["meta"].copy()

    out_arrays = {"meta": meta_bytes}
    for i, (_row, pos, nrm, faces, col) in enumerate(rows):
        out_arrays[f"z{i}"] = _encode_lhp1_part(pos, nrm, faces, col, cfg)

    def _save_model(p):
        with p.open("wb") as fh:
            np.savez(fh, **out_arrays)
    _write_atomic(dst, _save_model)
    new_size = dst.stat().st_size
    return {
        "kind": "npz_model", "src": str(src), "dst": str(dst), "preset": preset,
        "parts": len(rows), "vertices": int(sum(len(r[1]) for r in rows)),
        "triangles": int(sum(len(r[3]) for r in rows)),
        "orig_bytes": orig_size, "new_bytes": new_size,
        "saved_pct": round(100.0 * (1.0 - new_size / max(orig_size, 1)), 2),
        "encode_s": round(time.perf_counter() - t0, 3),
    }


def verify_npz(src: Path, dst: Path, *, repeats: int = 2) -> dict:
    with np.load(src, allow_pickle=False) as arc:
        if "meta" not in arc.files:
            # Verify color companion
            t0 = time.perf_counter()
            with np.load(src, allow_pickle=False) as a0:
                orig = {k: a0[k].astype(np.float32) for k in a0.files}
            orig_ms = (time.perf_counter() - t0) * 1000.0
            from app.variants.local_runtime import _colors
            t0 = time.perf_counter()
            with np.load(dst, allow_pickle=False) as a1:
                dec = {k: _colors(a1[k], len(orig[k]), [], k) for k in a1.files}
            new_ms = (time.perf_counter() - t0) * 1000.0
            max_srgb = 0.0
            for k in orig:
                err = float(np.abs(_linear_to_srgb255(orig[k][:, :3]) - _linear_to_srgb255(dec[k][:, :3])).max())
                max_srgb = max(max_srgb, err)
            return {"kind": "npz_colors", "orig_decode_ms": round(orig_ms, 1), "new_decode_ms": round(new_ms, 1),
                    "color_max_srgb255_err": round(max_srgb, 3), "indices_exact": True}

    orig_times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        meta0, rows0 = decode_local_npz(src, _compact=True)
        orig_times.append((time.perf_counter() - t0) * 1000.0)
    new_times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        meta1, rows1 = decode_local_npz(dst, _compact=True)
        new_times.append((time.perf_counter() - t0) * 1000.0)

    assert meta0 == meta1, "NPZ metadata mismatch"
    assert len(rows0) == len(rows1), "NPZ part count mismatch"

    max_pos_rel = 0.0
    max_pos_abs = 0.0
    pos_err_sum = 0.0
    pos_err_cnt = 0
    ang_sum = 0.0
    ang_cnt = 0
    max_ang = 0.0
    max_col_srgb = 0.0
    for (r0, p0, n0, f0, c0), (r1, p1, n1, f1, c1) in zip(rows0, rows1):
        assert r0 == r1, f"Part metadata mismatch: {r0.get('name')}"
        assert np.array_equal(f0, f1), f"Index mismatch in part {r0.get('name')}"
        assert p0.shape == p1.shape and p1.dtype == np.float32
        assert n0.shape == n1.shape and n1.dtype == np.float32
        if len(p0):
            diff = np.linalg.norm(p0.astype(np.float64) - p1.astype(np.float64), axis=1)
            span = p0.max(axis=0).astype(np.float64) - p0.min(axis=0).astype(np.float64)
            diag = float(np.linalg.norm(span))
            mx = float(diff.max())
            max_pos_abs = max(max_pos_abs, mx)
            if diag > 0:
                max_pos_rel = max(max_pos_rel, mx / diag)
            pos_err_sum += float(diff.sum())
            pos_err_cnt += len(p0)

            step = max(1, len(n0) // 50000)
            deg = _normal_angle_deg(n0[::step], n1[::step])
            ang_sum += float(deg.sum())
            ang_cnt += len(deg)
            max_ang = max(max_ang, float(deg.max()))
        if c0 is not None:
            assert c1 is not None and c0.shape == c1.shape
            step = max(1, len(c0) // 50000)
            ce = float(np.abs(_linear_to_srgb255(c0[::step]) - _linear_to_srgb255(c1[::step])).max())
            max_col_srgb = max(max_col_srgb, ce)
        else:
            assert c1 is None

    return {
        "kind": "npz_model",
        "orig_decode_ms": round(min(orig_times), 1),
        "new_decode_ms": round(min(new_times), 1),
        "speedup": round(min(orig_times) / max(min(new_times), 0.1), 2),
        "pos_max_rel_aabb": float(f"{max_pos_rel:.3e}"),
        "pos_max_abs": float(f"{max_pos_abs:.3e}"),
        "pos_mean_abs": float(f"{(pos_err_sum / max(pos_err_cnt, 1)):.3e}"),
        "nrm_mean_deg": round(ang_sum / max(ang_cnt, 1), 4),
        "nrm_max_deg": round(max_ang, 4),
        "color_max_srgb255_err": round(max_col_srgb, 3) if max_col_srgb > 0 else 0.0,
        "indices_exact": True,
    }


# ------------------------------------------------------------------ NPZ compression v2 (LHP2)
#
# Per part, after an exact weld (same position bits, normal and colour) and removal of triangles that draw nothing
# (repeated vertex, exact zero area) or are exact duplicates, the smallest of:
#   REF_PART   an affine copy of an earlier part (header only),
#   INSTANCED  repeated connected components stored once plus one affine transform per copy,
#   MESH       vertices renumbered in LIFO strip (first-use) order, per-axis adaptive quantization with escape-coded
#              deltas; preset v2 stores high-water-mark indices and octahedral normals (fast to decode), v2_small
#              strip connectivity and normals recomputed at load plus sparse octahedral residuals where they differ.
# Parts whose vertex order is keyed by a companion file keep every vertex in order (MESH with delta indices).

_V2_VCHUNK = 1_000_000
_V2_ICHUNK = 3_000_000
_H1 = np.uint64(0x9E3779B97F4A7C15)
_H2 = np.uint64(0xBF58476D1CE4E5B9)
_H3 = np.uint64(0x94D049BB133111EB)


def _hash_cols(cols) -> np.ndarray:
    h = np.full(len(cols[0]), _H1, dtype=np.uint64)
    for c in cols:
        h ^= np.asarray(c).astype(np.uint64)
        h *= _H2
        h ^= h >> np.uint64(29)
        h *= _H3
        h ^= h >> np.uint64(32)
    return h


def _first_equal_rows(cols) -> np.ndarray:
    """rep[i] = index of the first row equal to row i; rows are given as equal-length integer columns."""
    n = len(cols[0])
    if n == 0:
        return np.empty(0, dtype=np.int64)
    _, first, inv = np.unique(_hash_cols(cols), return_index=True, return_inverse=True)
    rep = first[inv.ravel()]
    for c in cols:
        if not np.array_equal(np.asarray(c)[rep], c):       # 64-bit hash collision: exact fallback
            _, first, inv = np.unique(np.stack(cols, axis=1), axis=0, return_index=True, return_inverse=True)
            return first[inv.ravel()]
    return rep


def _unit_rows(n: np.ndarray) -> np.ndarray:
    n = np.asarray(n, dtype=np.float32)
    length = np.sqrt((n * n).sum(axis=1))
    out = np.zeros_like(n)
    np.divide(n, length[:, None], out=out, where=length[:, None] > 1e-20)
    return out


def _v2_weld_cols(pos: np.ndarray, nrm: np.ndarray | None, col: np.ndarray | None) -> list:
    """Integer columns that are equal for two vertices exactly when they may merge: same position bits, same 12-bit
    octahedral normal, same sRGB8 colour."""
    n = len(pos)
    pu = pos.view(np.uint32).reshape(n, 3)
    cols = [pu[:, 0], pu[:, 1], pu[:, 2]]
    if nrm is not None:
        oq = oct_quantize(nrm, bits=12).astype(np.int64) + 32768
        code = oq[:, 0] | (oq[:, 1] << 16)
        code[np.abs(nrm).sum(axis=1) < 1e-12] = -1
        cols.append(code)
    if col is not None:
        c8 = np.rint(_linear_to_srgb255(col[:, :3])).astype(np.int64)
        cols.append(c8[:, 0] | (c8[:, 1] << 8) | (c8[:, 2] << 16))
    return cols


def _v2_weld_map(cols: list):
    """(keep mask, old -> new index map) merging rows equal in every column; kept rows keep their relative order."""
    rep = _first_equal_rows(cols)
    keep = rep == np.arange(len(rep))
    new_idx = (np.cumsum(keep) - 1).astype(np.int32)
    return keep, new_idx[rep]


def _v2_weld(pos: np.ndarray, nrm: np.ndarray | None, col: np.ndarray | None):
    """Merge exact duplicate vertices. Returns (keep mask, old -> new index map)."""
    return _v2_weld_map(_v2_weld_cols(pos, nrm, col))


def _v2_clean_faces(faces: np.ndarray, positions: list, dedupe: bool) -> np.ndarray:
    """Drop triangles that draw nothing (repeated vertex, exact zero area under every one of the vertex position
    arrays drawn with these faces) and exact duplicates (same winding)."""
    f = faces
    ok = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])
    for s in range(0, len(f), 2_000_000):
        fs = f[s:s + 2_000_000]
        drawn = np.zeros(len(fs), dtype=bool)
        for pos in positions:
            p0 = pos[fs[:, 0]].astype(np.float64)
            drawn |= np.any(np.cross(pos[fs[:, 1]] - p0, pos[fs[:, 2]] - p0) != 0.0, axis=1)
        ok[s:s + len(fs)] &= drawn
    f = f[ok]
    if dedupe and len(f):
        r = np.argmin(f, axis=1)
        rot = np.take_along_axis(f, (r[:, None] + np.arange(3)) % 3, axis=1)
        rep = _first_equal_rows([rot[:, 0], rot[:, 1], rot[:, 2]])
        f = f[rep == np.arange(len(f))]
    return np.ascontiguousarray(f, dtype=np.int32)


def _v2_bits(span: np.ndarray, diag: float, cfg: dict) -> tuple:
    """Per-axis bits so the worst vertex error stays below target_rel of the part's bounding-box diagonal."""
    tol_ax = cfg["target_rel"] * diag / np.sqrt(3.0)
    out = []
    for c in range(3):
        if span[c] <= 0.0:
            out.append(0)
            continue
        need = int(np.ceil(np.log2(span[c] / (2.0 * tol_ax) + 1.0))) if tol_ax > 0 else cfg["pos_max_bits"]
        out.append(int(min(max(need, cfg["pos_min_bits"]), cfg["pos_max_bits"])))
    return tuple(out)


def _v2_z(cfg: dict):
    level = cfg["zstd_level"]
    threads = cfg.get("zstd_threads", -1)
    return lambda b: zstd_compress(b, level=level, threads=threads) if b else b""


def _v2_strip_order(faces: np.ndarray, nv: int):
    """LIFO strip connectivity. Returns (order, strips, faces renumbered in first-use order); order[k] is the input
    vertex of new vertex k (unreferenced vertices are dropped)."""
    order, strips = encode_strip_lifo(faces, nv)
    dec = np.empty((len(faces), 3), dtype=np.int32)
    for tri_off, tri_cnt, nvs, ops, n_old, n_esc, esc_nb, sm_b, esc_b in strips:
        decode_strip_chunk_into(ops, sm_b, esc_b, n_old, n_esc, esc_nb, nvs, dec[tri_off:tri_off + tri_cnt])
    return order.astype(np.int64), strips, dec


_LOD_SAMPLE = 20000    # app.viewer.lod.part_levels sizes a part's grid from every (count // this)-th triangle


def _lod_first_edge(pos: np.ndarray, faces: np.ndarray) -> float:
    """Median length of the triangles' first edges (vertex 0 to vertex 1) over the stride sample of triangles
    app.viewer.lod.part_levels measures."""
    if not len(faces):
        return 0.0
    s = faces[::max(1, len(faces) // _LOD_SAMPLE)]
    return float(np.median(np.linalg.norm(pos[s[:, 0]] - pos[s[:, 1]], axis=1)))


def _v2_loaded_positions(pos, order, cfg, diag=None):
    """Positions (indexed like ``pos``) as the loader decodes the vertices ``order`` of a v2 part: quantized per axis
    over exactly those vertices (as _encode_lhp2_mesh and compress_glb_v2 do), then scaled back in float32."""
    used = pos[order]
    span0 = used.max(axis=0).astype(np.float64) - used.min(axis=0).astype(np.float64)
    q, lo, span, bits3 = quantize_positions_axes(used, _v2_bits(span0, float(np.linalg.norm(span0)) if diag is None
                                                                 else diag, cfg))
    out = np.zeros((len(pos), 3), dtype=np.float32)
    for c in range(3):
        col = np.full(len(used), np.float32(float(lo[c])), dtype=np.float32)
        if bits3[c]:
            col += np.multiply(q[:, c], np.float32(float(span[c]) / float((1 << bits3[c]) - 1)), dtype=np.float32)
        out[order, c] = col
    return out


def _v2_lod_sample_match(pos, order, dec_faces, ref):
    """app.viewer.lod.part_levels sizes a part's grid from the median first edge of every step-th triangle, which
    decides whether the part gets coarser levels at all and how coarse they are. Strip order moves the triangles and
    starts each at the edge it shares with the one before, so that median shifts by up to a third (elongated nuclei,
    biased source samples). Steer it back to the source's (``ref``): at as few sampled slots as it takes, put a
    triangle from the slot's own stride window in the slot, rotated so its first edge is the one wanted, then number
    the vertices in first-use order again. Swaps stay among neighbouring triangles: the index stream barely grows."""
    tri = order[dec_faces]
    n = len(tri)
    if not n or not ref > 0.0:
        return order, dec_faces
    step = max(1, n // _LOD_SAMPLE)
    slots = np.arange(0, n, step)
    edges = np.empty((n, 3), dtype=np.float32)          # edge r: vertex r to vertex r + 1
    for r in range(3):
        edges[:, r] = np.linalg.norm(pos[tri[:, r]] - pos[tri[:, (r + 1) % 3]], axis=1)
    cur = edges[slots, 0]
    med = float(np.median(cur))
    if abs(med - ref) <= 0.002 * ref:
        return order, dec_faces
    win = np.minimum(slots[:, None] + np.arange(step), n - 1)
    cand = edges[win].reshape(len(slots), -1)             # per slot: window offset * 3 + rotation
    rows = np.arange(len(slots))
    if med < ref:
        cand = np.where(cand >= ref, cand, np.inf)
        pick = np.argmin(cand, axis=1)
        gap = cand[rows, pick] - ref
        wrong = cur < ref
    else:
        cand = np.where(cand <= ref, cand, -np.inf)
        pick = np.argmax(cand, axis=1)
        gap = ref - cand[rows, pick]
        wrong = cur > ref
    # Enough slots on ref's side that the median lands next to it, taking the candidates closest to ref.
    need = max(1, (len(slots) + 1) // 2 - int((~wrong).sum()))
    choice = np.flatnonzero(wrong & np.isfinite(gap))
    choice = choice[np.argsort(gap[choice], kind="stable")[:need]]
    if not len(choice):
        return order, dec_faces
    at = slots[choice]
    src = win[choice, pick[choice] // 3]
    moved = np.take_along_axis(tri[src], (np.arange(3) + (pick[choice] % 3)[:, None]) % 3, axis=1)
    tri[src] = tri[at]
    tri[at] = moved
    uniq, first = np.unique(tri.ravel(), return_index=True)
    order = uniq[np.argsort(first, kind="stable")]
    new_id = np.empty(len(pos), dtype=np.int32)
    new_id[order] = np.arange(len(order), dtype=np.int32)
    return order, new_id[tri]


def _encode_lhp2_mesh(pos, nrm, faces, col, cfg, *, reorder=True, diag=None, first_edge=None):
    """One MESH-mode part. Returns (blob, order): order[k] = input vertex of loaded vertex k (None = unchanged).
    ``first_edge``: the source's _lod_first_edge (see _v2_lod_sample_match), None to keep the strip order."""
    z = _v2_z(cfg)
    nb = int(cfg["nrm_bits"])
    pos = np.ascontiguousarray(pos, dtype=np.float32)
    faces = np.ascontiguousarray(faces, dtype=np.int32).reshape(-1, 3)
    nt = len(faces)
    flags = _LHP2_F_POS_ESC
    idx_tab, idx_pay = [], []
    if reorder and nt:
        order, strips, dec_faces = _v2_strip_order(faces, len(pos))
        if cfg.get("idx_mode", "strip") == "hwm":
            # Same vertex order, indices as high-water-mark distances: a third faster to decode than strips.
            if first_edge is not None:
                lp = _v2_loaded_positions(pos, order, cfg, diag)     # the loader's lengths, not the source's
                order, dec_faces = _v2_lod_sample_match(lp, order, dec_faces, first_edge)
            flat = dec_faces.ravel()
            start = 0
            for s in range(0, len(flat), _V2_ICHUNK):
                part = flat[s:s + _V2_ICHUNK]
                n_esc, esc_nb, sm_b, esc_b = encode_hwm_indices(part, start)
                sc, ec = z(sm_b), z(esc_b)
                idx_tab.append(_LHP2_IDX_CH.pack(s, len(part), start, 0, n_esc, 0, esc_nb, 3, 0, len(sc), len(ec), 0))
                idx_pay += [b"", sc, ec]
                start = max(start, int(part.max()) + 1)
        else:
            flags |= _LHP2_F_IDX_STRIP
            for tri_off, tri_cnt, nvs, ops, n_old, n_esc, esc_nb, sm_b, esc_b in strips:
                oc, sc, ec = z(ops), z(sm_b), z(esc_b)
                idx_tab.append(_LHP2_IDX_CH.pack(tri_off, tri_cnt, nvs, n_old, n_esc, len(oc), esc_nb, 1, 0,
                                                 len(sc), len(ec), 0))
                idx_pay += [oc, sc, ec]
        pos = pos[order]
        nrm = None if nrm is None else nrm[order]
        col = None if col is None else col[order]
    else:
        order = None
        dec_faces = faces
        flat = faces.ravel()
        for s in range(0, len(flat), _V2_ICHUNK):
            part = flat[s:s + _V2_ICHUNK]
            n_esc, esc_nb, sm_b, esc_b = encode_esc_i8_deltas(part)
            sc, ec = z(sm_b), z(esc_b)
            nb0, raw0 = encode_u32_deltas(part)
            c0 = z(raw0)
            if len(c0) < len(sc) + len(ec):
                idx_tab.append(_LHP2_IDX_CH.pack(s, len(part), 0, 0, 0, 0, nb0, 0, 0, len(c0), 0, 0))
                idx_pay += [b"", c0, b""]
            else:
                idx_tab.append(_LHP2_IDX_CH.pack(s, len(part), 0, 0, n_esc, 0, esc_nb, 2, 0, len(sc), len(ec), 0))
                idx_pay += [b"", sc, ec]

    nv = len(pos)
    if nv:
        span0 = pos.max(axis=0).astype(np.float64) - pos.min(axis=0).astype(np.float64)
    else:
        span0 = np.zeros(3)
    if diag is None:
        diag = float(np.linalg.norm(span0))
    q, lo, span, bits3 = quantize_positions_axes(pos, _v2_bits(span0, diag, cfg))
    dec_pos = np.empty((nv, 3), dtype=np.float32)
    pos_tab, pos_pay = [], []
    for s in range(0, nv, _V2_VCHUNK):
        e = min(s + _V2_VCHUNK, nv)
        sm_b, esc_b, ec3 = encode_pos_esc_i8(q[s:e], bits3)
        decode_pos_esc_i8_into(sm_b, esc_b, ec3, e - s, lo, span, bits3, dec_pos[s:e])
        sc, ec = z(sm_b), z(esc_b)
        pos_tab.append(_LHP2_POS_CH.pack(s, e - s, ec3[0], ec3[1], ec3[2], len(sc), len(ec), 0))
        pos_pay += [sc, ec]

    nrm_tab, nrm_pay = [], []
    if nrm is None:
        flags |= _LHP2_F_NRM_SMOOTH
    elif cfg.get("nrm_mode", "auto") == "oct":
        # Stored normals: recomputing smooth normals on load costs ten times more than decoding these.
        n0 = _unit_rows(nrm)
        flags |= _LHP2_F_NRM_OCT
        for s in range(0, nv, _V2_VCHUNK):
            e = min(s + _V2_VCHUNK, nv)
            oc = z(encode_oct_normals(n0[s:e], bits=nb))
            nrm_tab.append(_LHP2_NRM_CH.pack(s, e - s, 0, 0, len(oc), 0, 0))
            nrm_pay.append(oc)
    else:
        dz = float(cfg["nrm_deadzone_deg"])
        n0 = _unit_rows(nrm)
        sm = compute_smooth_normals(dec_pos, dec_faces)
        if not bool(((n0 * sm).sum(axis=1) < np.float32(np.cos(np.radians(dz)))).any()):
            flags |= _LHP2_F_NRM_SMOOTH
        else:
            res, octs = [], []
            for s in range(0, nv, _V2_VCHUNK):
                e = min(s + _V2_VCHUNK, nv)
                rs, re_, rc = encode_oct_nrm_residual(n0[s:e], sm[s:e], bits=nb, deadzone_deg=dz)
                res.append((s, e - s, rc, z(rs), z(re_)))
                octs.append((s, e - s, z(encode_oct_normals(n0[s:e], bits=nb))))
            r_size = sum(len(r[3]) + len(r[4]) for r in res)
            o_size = sum(len(o[2]) for o in octs)
            if r_size <= cfg.get("nrm_res_ratio", 0.9) * o_size:
                flags |= _LHP2_F_NRM_RESIDUAL
                for s, c, rc, sc, ec in res:
                    nrm_tab.append(_LHP2_NRM_CH.pack(s, c, rc[0], rc[1], len(sc), len(ec), 0))
                    nrm_pay += [sc, ec]
            else:
                flags |= _LHP2_F_NRM_OCT
                for s, c, oc in octs:
                    nrm_tab.append(_LHP2_NRM_CH.pack(s, c, 0, 0, len(oc), 0, 0))
                    nrm_pay.append(oc)

    col_tab, col_pay, const = [], [], b""
    if col is not None and nv:
        flags |= _LHP2_F_HAS_COL
        c3 = np.ascontiguousarray(col[:, :3], dtype=np.float32)
        if bool((c3 == c3[0]).all()):
            flags |= _LHP2_F_COL_CONST
            const = struct.pack("<3f", *(float(x) for x in c3[0]))
        else:
            u16 = cfg["col_mode"] == 16
            if u16:
                flags |= _LHP2_F_COL_U16
            for s in range(0, nv, _V2_VCHUNK):
                e = min(s + _V2_VCHUNK, nv)
                b = z(encode_u16_colors(c3[s:e]) if u16 else encode_srgb8_colors(c3[s:e]))
                col_tab.append(_LHP2_COL_CH.pack(s, e - s, 0, len(b)))
                col_pay.append(b)

    blob = b"".join([
        _LHP2_PREFIX.pack(_LHP2_MAGIC, _LHP2_MODE_MESH, flags, 0),
        _LHP2_MESH_HDR.pack(nv, nt, bits3[0], bits3[1], bits3[2], nb, *(float(x) for x in lo),
                            *(float(x) for x in span), len(pos_tab), len(idx_tab), len(nrm_tab), len(col_tab)),
        const, *pos_tab, *idx_tab, *nrm_tab, *col_tab, *pos_pay, *idx_pay, *nrm_pay, *col_pay,
    ])
    return blob, order


def _encode_lhp2_instanced(pos, nrm, faces, col, cfg, diag):
    """Repeated connected components that are affine copies of one template -> INSTANCED part, or None."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    nv, nt = len(pos), len(faces)
    min_inst = cfg.get("inst_min_count", 4)
    min_vt = cfg.get("inst_min_verts", 12)
    if nt < 1000:
        return None
    g = csr_matrix((np.ones(2 * nt, dtype=np.int8),
                    (np.concatenate([faces[:, 0], faces[:, 1]]), np.concatenate([faces[:, 1], faces[:, 2]]))),
                   shape=(nv, nv))
    n_comp, lab = connected_components(g, directed=False)
    del g
    if n_comp < min_inst:
        return None
    vcnt = np.bincount(lab, minlength=n_comp)
    vord = np.argsort(lab, kind="stable")
    vstart = np.zeros(n_comp, dtype=np.int64)
    vstart[1:] = np.cumsum(vcnt)[:-1]
    local = np.empty(nv, dtype=np.int64)
    local[vord] = np.arange(nv) - np.repeat(vstart, vcnt)
    flab = lab[faces[:, 0]]
    fcnt = np.bincount(flab, minlength=n_comp)
    ford = np.argsort(flab, kind="stable")
    fstart = np.zeros(n_comp, dtype=np.int64)
    fstart[1:] = np.cumsum(fcnt)[:-1]
    lf = local[faces[ford]]
    frank = np.arange(nt) - np.repeat(fstart, fcnt)
    has_f = fcnt > 0
    ch = np.zeros(n_comp, dtype=np.uint64)
    ch[has_f] = np.add.reduceat(_hash_cols([lf[:, 0], lf[:, 1], lf[:, 2], frank]), fstart[has_f])
    key = _hash_cols([ch, vcnt, fcnt])
    cid = np.flatnonzero(has_f & (vcnt >= min_vt))
    if not len(cid):
        return None
    _, inv, cnt = np.unique(key[cid], return_inverse=True, return_counts=True)
    if int(vcnt[cid][cnt[inv.ravel()] >= min_inst].sum()) < cfg.get("inst_min_frac", 0.15) * nv:
        return None
    o = np.argsort(inv.ravel(), kind="stable")
    groups = [grp for grp, c in zip(np.split(cid[o], np.cumsum(cnt)[:-1]), cnt) if c >= min_inst]

    tol = cfg["target_rel"] * diag
    max_ang = np.float32(np.cos(np.radians(cfg.get("nrm_inst_max_deg", 1.6))))
    dz_cos = np.float32(np.cos(np.radians(cfg["nrm_deadzone_deg"])))
    z = _v2_z(cfg)
    part_const = col is not None and nv and bool((col[:, :3] == col[0, :3]).all())
    n_unit = None if nrm is None else _unit_rows(nrm)
    inst_v = np.zeros(nv, dtype=bool)
    inst_f = np.zeros(nt, dtype=bool)
    templates = []
    order_parts = []
    for members in groups:
        c0 = members[0]
        vt, ft = int(vcnt[c0]), int(fcnt[c0])
        tf = lf[fstart[c0]:fstart[c0] + ft]
        fidx = fstart[members][:, None] + np.arange(ft)
        members = members[(lf[fidx] == tf[None]).all(axis=(1, 2))]
        if len(members) < min_inst:
            continue
        fidx = fstart[members][:, None] + np.arange(ft)
        vidx = vord[vstart[members][:, None] + np.arange(vt)]
        X = pos[vidx].astype(np.float64)
        tp = (X[0] - X[0].mean(axis=0)).astype(np.float32)
        B = np.hstack([tp.astype(np.float64), np.ones((vt, 1))])
        M = np.einsum("kv,nvj->nkj", np.linalg.pinv(B), X)
        A, t = M[:, :3, :], M[:, 3, :]
        scale = np.abs(A).max(axis=(1, 2))
        ok = np.linalg.det(A) > 1e-6 * scale ** 3
        t32 = t.astype(np.float32)
        tl = t32.min(axis=0)
        ts = t32.max(axis=0) - tl
        q = np.zeros((len(members), 3), dtype=np.uint16)
        for c in range(3):
            if ts[c] > 0:
                q[:, c] = np.clip(np.rint((t[:, c] - tl[c]) / ts[c] * 65535.0), 0, 65535).astype(np.uint16)
        trans = q.astype(np.float32) * (ts / np.float32(65535.0)) + tl

        smooth_t = False
        tn = None
        if nrm is not None:
            tn_s = compute_smooth_normals(tp, tf.astype(np.int32))
            nt0 = n_unit[vidx[0]]
            smooth_t = bool(((tn_s * nt0).sum(axis=1) >= dz_cos).all())
            tn = tn_s if smooth_t else nt0
        best = None
        for f16 in (True, False):
            Aq = A.astype(np.float16 if f16 else np.float32)
            if not np.isfinite(Aq).all():
                continue
            Ad = Aq.astype(np.float32)
            rec = np.einsum("vj,njk->nvk", tp, Ad, optimize=True) + trans[:, None, :]
            good = ok & (np.sqrt(((rec - X) ** 2).sum(axis=-1)).max(axis=-1) <= tol)
            if tn is not None:
                cof, _ = _cofactor_3x3(Ad)
                nn = np.einsum("vj,njk->nvk", tn, cof, optimize=True)
                nn /= np.maximum(np.linalg.norm(nn, axis=-1, keepdims=True), np.float32(1e-20))
                good &= ((nn * n_unit[vidx]).sum(axis=-1) >= max_ang).all(axis=-1)
            if best is None or int(good.sum()) > 1.02 * int(best[1].sum()):
                best = (f16, good, Aq)
        if best is None:
            continue
        f16, good, Aq = best
        if int(good.sum()) < min_inst:
            continue
        members, vidx, fidx, Aq, qg = members[good], vidx[good], fidx[good], Aq[good], q[good]
        n_inst = len(members)
        t_flags = (_LHP2_T_SMOOTH_NRM if (smooth_t or nrm is None) else 0) | (_LHP2_T_LIN_F16 if f16 else 0)
        tblob = tp.tobytes()
        if not t_flags & _LHP2_T_SMOOTH_NRM:
            tblob += np.ascontiguousarray(tn, dtype="<f4").tobytes()
        tblob += np.ascontiguousarray(tf, dtype="<i4").tobytes()
        bpe = 18 if f16 else 36
        lin = np.ascontiguousarray(Aq.reshape(n_inst, 9).view(np.uint8).reshape(n_inst, bpe).T).tobytes()
        cblob = b""
        if col is not None and not part_const:
            C = col[vidx][..., :3]
            if bool((C == C[:, :1, :]).all()):
                t_flags |= _LHP2_T_COL_CONST
                cblob = z(encode_srgb8_colors(np.ascontiguousarray(C[:, 0, :])))
            else:
                t_flags |= _LHP2_T_COL_VERT
                cblob = z(encode_srgb8_colors(np.ascontiguousarray(C.reshape(-1, 3))))
        tl_d = tl.astype(np.float64)
        ts_d = ts.astype(np.float64)
        parts = [z(tblob), z(encode_u16_cols(qg, bits=16)), z(lin), cblob]
        templates.append(_LHP2_TMPL_HDR.pack(vt, ft, n_inst, t_flags, 0, 0, *tl_d, *ts_d, *(len(p) for p in parts))
                         + b"".join(parts))
        inst_v[vidx.ravel()] = True
        inst_f[ford[fidx.ravel()]] = True
        order_parts.append(vidx.ravel())
    if not templates or int(inst_v.sum()) < cfg.get("inst_min_frac", 0.15) * nv:
        return None

    rem_faces = faces[~inst_f]
    rem_blob = b""
    rem_nv = 0
    if len(rem_faces):
        used = np.zeros(nv, dtype=bool)
        used[rem_faces.ravel()] = True
        rmap = (np.cumsum(used) - 1).astype(np.int32)
        rv = np.flatnonzero(used)
        rem_blob, rorder = _encode_lhp2_mesh(pos[rv], None if nrm is None else nrm[rv], rmap[rem_faces],
                                             None if (col is None or part_const) else col[rv], cfg, diag=diag)
        order_parts.append(rv[rorder])
        rem_nv = len(rorder)
    flags = 0
    const = b""
    if col is not None:
        flags |= _LHP2_REF_HAS_COL
        if part_const:
            flags |= _LHP2_REF_COL_CONST
            const = struct.pack("<3f", *(float(x) for x in col[0, :3]))
    total_v = int(sum(len(o) for o in order_parts))
    total_t = int(inst_f.sum()) + len(rem_faces)
    assert total_v == int(inst_v.sum()) + rem_nv
    blob = b"".join([_LHP2_PREFIX.pack(_LHP2_MAGIC, _LHP2_MODE_INSTANCED, flags, 0),
                     _LHP2_INST_HDR.pack(len(templates), total_v, total_t, len(rem_blob)), const,
                     *templates, rem_blob])
    return blob, np.concatenate(order_parts)


def _encode_lhp2_ref(src_dec, src_order, pos, nrm, col, cfg, diag, src_idx):
    """REF_PART: this part as src_dec @ A + t (src_dec = the loader's arrays of an identical-topology part)."""
    sv, sn, _sf, sc = src_dec
    exp = pos[src_order].astype(np.float64)
    B = np.hstack([sv.astype(np.float64), np.ones((len(sv), 1))])
    M, *_ = np.linalg.lstsq(B, exp, rcond=None)
    A = M[:3].astype(np.float32)
    t = M[3].astype(np.float32)
    cof, det = _cofactor_3x3(A)
    if not det > 0 or not np.isfinite(M).all():
        return None
    if float(np.sqrt(((sv @ A + t - exp) ** 2).sum(axis=1)).max()) > cfg["target_rel"] * diag:
        return None
    if nrm is not None:
        n = sn @ cof
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), np.float32(1e-20))
        if float((n * _unit_rows(nrm[src_order])).sum(axis=1).min()) < np.cos(np.radians(cfg.get("nrm_inst_max_deg", 1.6))):
            return None
    flags = 0
    tail = b""
    if col is not None:
        flags |= _LHP2_REF_HAS_COL
        c3 = np.ascontiguousarray(col[src_order, :3], dtype=np.float32)
        if sc is not None and np.array_equal(np.rint(_linear_to_srgb255(sc)), np.rint(_linear_to_srgb255(c3))):
            flags |= _LHP2_REF_USE_SRC_COL
        elif bool((c3 == c3[0]).all()):
            flags |= _LHP2_REF_COL_CONST
            tail = struct.pack("<3f", *(float(x) for x in c3[0]))
        else:
            tail = _encode_lhc1_color(c3, mode=cfg["col_mode"], level=cfg["zstd_level"]).tobytes()
    col_len = len(tail) if (flags & _LHP2_REF_HAS_COL) and not (flags & (_LHP2_REF_USE_SRC_COL | _LHP2_REF_COL_CONST)) else 0
    return (_LHP2_PREFIX.pack(_LHP2_MAGIC, _LHP2_MODE_REF_PART, flags, 0)
            + _LHP2_REF_HDR.pack(src_idx, *(float(x) for x in A.ravel()), *(float(x) for x in t), col_len) + tail)


def _canon_faces(f: np.ndarray) -> np.ndarray:
    f = np.asarray(f, dtype=np.int64)
    if not len(f):
        return f.reshape(0, 3)
    r = np.argmin(f, axis=1)
    f = np.take_along_axis(f, (r[:, None] + np.arange(3)) % 3, axis=1)
    return f[np.lexsort(f.T[::-1])]


def _v2_part_errors(dec, clean, order, diag) -> dict:
    """Compare the loader's arrays for one part with the cleaned input it encodes (exact face sets)."""
    v, n, f, c = dec
    pos, nrm, faces, col = clean
    idx = np.arange(len(pos)) if order is None else order
    if len(v) != len(idx):
        raise AssertionError(f"vertex count {len(v)} != {len(idx)}")
    if not np.array_equal(_canon_faces(idx[f]), _canon_faces(faces)):
        raise AssertionError("triangles differ from the cleaned input")
    out = {"pos_rel": 0.0, "nrm_max": 0.0, "nrm_p999": 0.0, "nrm_sum": 0.0, "nrm_cnt": 0, "col_srgb": 0.0}
    if len(v):
        err = np.sqrt(((v.astype(np.float64) - pos[idx]) ** 2).sum(axis=1)).max()
        out["pos_rel"] = float(err / diag) if diag > 0 else float(err)
        if nrm is not None:
            n0 = nrm[idx]
            good = np.abs(n0).sum(axis=1) > 1e-12
            deg = _normal_angle_deg(n0[good], n[good])
            if len(deg):
                out.update(nrm_max=float(deg.max()), nrm_p999=float(np.percentile(deg, 99.9)),
                           nrm_sum=float(deg.sum()), nrm_cnt=int(len(deg)))
        if col is not None:
            if c is None:
                raise AssertionError("colours lost")
            out["col_srgb"] = float(np.abs(_linear_to_srgb255(col[idx, :3]) - _linear_to_srgb255(c[:, :3])).max())
    return out


def compress_npz_v2(src: Path, dst: Path, cfg: dict, *, preset: str, preserve_vertex_order: bool,
                    orig_size: int, t0: float) -> dict:
    from app.variants.local_runtime import _decode_lhp2_parts

    metadata, rows = decode_local_npz(src, _compact=True)
    with np.load(src, allow_pickle=False) as arc:
        meta_bytes = arc["meta"].copy()
    out_arrays = {"meta": meta_bytes}
    cleans, orders, diags, modes = [], [], [], []
    ref_index: dict = {}
    decoded: dict = {}
    v_in = t_in = v_out = t_out = 0
    for i, (row, pos, nrm, faces, col) in enumerate(rows):
        name = row.get("name", f"Part {i + 1}")
        pos = np.ascontiguousarray(pos, dtype=np.float32)
        faces = np.ascontiguousarray(faces, dtype=np.int32).reshape(-1, 3)
        col = None if col is None else np.ascontiguousarray(col[:, :3], dtype=np.float32)
        v_in += len(pos)
        t_in += len(faces)
        first_edge = _lod_first_edge(pos, faces)        # as app.viewer.lod sees the source part
        if not preserve_vertex_order and cfg.get("weld_exact", True) and len(pos):
            keep, remap = _v2_weld(pos, nrm, col)
            faces = remap[faces]
            pos = pos[keep]
            nrm = None if nrm is None else nrm[keep]
            col = None if col is None else col[keep]
        faces = _v2_clean_faces(faces, [pos], cfg.get("dedupe_tris", True))
        diag = float(np.linalg.norm(pos.max(axis=0).astype(np.float64) - pos.min(axis=0))) if len(pos) else 0.0
        reorder = not preserve_vertex_order and len(faces) > 0
        blob = order = None
        mode = "mesh"
        key = None
        if reorder:
            key = (len(pos), len(faces), hashlib.blake2b(faces.tobytes(), digest_size=16).digest(),
                   nrm is None, col is None)
            if cfg.get("part_refs", True):
                for j in ref_index.get(key, []):
                    if not np.array_equal(cleans[j][2], faces):
                        continue
                    if j not in decoded:
                        dec_rows, _ = _decode_lhp2_parts({"z0": out_arrays[f"z{j}"]}, [{"name": "src"}], None, True)
                        decoded[j] = dec_rows[0][1:]
                    blob = _encode_lhp2_ref(decoded[j], orders[j], pos, nrm, col, cfg, diag, j)
                    if blob is not None:
                        order, mode = orders[j], "ref"
                        break
            if blob is None and cfg.get("instancing", True):
                r = _encode_lhp2_instanced(pos, nrm, faces, col, cfg, diag)
                if r is not None:
                    # An instanced part decodes slower than the same part as a mesh: keep it only where it saves
                    # a fifth of the bytes (often it is even larger: few copies, or a big remainder).
                    mesh = _encode_lhp2_mesh(pos, nrm, faces, col, cfg, reorder=reorder, diag=diag,
                                             first_edge=first_edge)
                    if len(r[0]) <= cfg.get("inst_max_ratio", 0.8) * len(mesh[0]):
                        (blob, order), mode = r, "instanced"
                    else:
                        blob, order = mesh
        if blob is None:
            blob, order = _encode_lhp2_mesh(pos, nrm, faces, col, cfg, reorder=reorder, diag=diag,
                                            first_edge=first_edge)
        if mode != "ref" and key is not None:
            ref_index.setdefault(key, []).append(i)
        out_arrays[f"z{i}"] = np.frombuffer(blob, dtype=np.uint8)
        cleans.append((pos, nrm, faces, col))
        orders.append(order)
        diags.append(diag)
        modes.append(mode)
        v_out += len(pos) if order is None else len(order)
        t_out += len(faces)

    def _save_model(p):
        with p.open("wb") as fh:
            np.savez(fh, **out_arrays)
    _write_atomic(dst, _save_model)
    new_size = dst.stat().st_size
    encode_s = time.perf_counter() - t0

    # Self-check through the real loader: every part, exact triangle sets, worst errors.
    meta1, rows1 = decode_local_npz(dst, _compact=True)
    if meta1 != metadata or len(rows1) != len(rows):
        raise AssertionError(f"{dst}: metadata or part count changed")
    worst = {"pos_rel": 0.0, "nrm_max": 0.0, "nrm_p999": 0.0, "nrm_sum": 0.0, "nrm_cnt": 0, "col_srgb": 0.0}
    for i, (row, v, n, f, c) in enumerate(rows1):
        try:
            e = _v2_part_errors((v, n, f, c), cleans[i], orders[i], diags[i])
        except AssertionError as exc:
            raise AssertionError(f"{dst} part {i} {row.get('name')}: {exc}") from None
        for k in ("pos_rel", "nrm_max", "nrm_p999", "col_srgb"):
            worst[k] = max(worst[k], e[k])
        worst["nrm_sum"] += e["nrm_sum"]
        worst["nrm_cnt"] += e["nrm_cnt"]
    return {
        "kind": "npz_model", "src": str(src), "dst": str(dst), "preset": preset,
        "parts": len(rows), "modes": dict(Counter(modes)),
        "vertices": v_in, "triangles": t_in, "vertices_out": v_out, "triangles_out": t_out,
        "orig_bytes": orig_size, "new_bytes": new_size,
        "saved_pct": round(100.0 * (1.0 - new_size / max(orig_size, 1)), 2),
        "encode_s": round(encode_s, 3),
        "pos_max_rel_part_diag": float(f"{worst['pos_rel']:.3e}"),
        "nrm_max_deg": round(worst["nrm_max"], 3), "nrm_p999_deg": round(worst["nrm_p999"], 3),
        "nrm_mean_deg": round(worst["nrm_sum"] / max(worst["nrm_cnt"], 1), 4),
        "color_max_srgb255_err": round(worst["col_srgb"], 3),
    }


# ------------------------------------------------------------------ GLB compression (LHGB)

def _glb_prelude(src: Path, cfg: dict) -> SimpleNamespace:
    """Shared LHGB front end: classify the accessors the streams can hold, pack every other referenced bufferView
    into one raw buffer and renumber the accessors that remain."""
    gltf, binchunk = read_container(src)
    buffers = load_buffers(gltf, binchunk, src.parent)
    acc = Accessors(gltf, buffers)

    doc = deepcopy(gltf)
    accessors = doc.get("accessors", [])
    old_bvs = doc.get("bufferViews", [])

    # 1. Track EVERY referenced accessor and its semantic usage across meshes, targets, animations.
    acc_roles: dict[int, set[str]] = {}
    for mesh in doc.get("meshes", []):
        for prim in mesh.get("primitives", []):
            if "indices" in prim:
                acc_roles.setdefault(prim["indices"], set()).add("INDICES")
            for sem, ai in prim.get("attributes", {}).items():
                acc_roles.setdefault(ai, set()).add(sem)
            for tgt in prim.get("targets", []):
                for sem, ai in tgt.items():
                    acc_roles.setdefault(ai, set()).add(f"TARGET_{sem}")
    for anim in doc.get("animations", []):
        for samp in anim.get("samplers", []):
            for k in ("input", "output"):
                if k in samp:
                    acc_roles.setdefault(samp[k], set()).add("ANIM")
    for skin in doc.get("skins", []):
        if "inverseBindMatrices" in skin:
            acc_roles.setdefault(skin["inverseBindMatrices"], set()).add("SKIN")

    # Classify compressible mesh accessors (non-sparse, pure single-role).
    pos_accs, nrm_accs, idx_accs, col_accs = [], [], [], []
    col_width = None
    stream_acc_set: set[int] = set()
    if not cfg["lossless"]:
        for ai in sorted(acc_roles):
            roles = acc_roles[ai]
            rec = accessors[ai]
            if "sparse" in rec or len(roles) != 1:
                continue
            role = next(iter(roles))
            if role == "POSITION" and rec.get("type") == "VEC3" and rec.get("componentType") == 5126:
                pos_accs.append(ai)
                stream_acc_set.add(ai)
            elif role == "NORMAL" and rec.get("type") == "VEC3" and rec.get("componentType") == 5126:
                nrm_accs.append(ai)
                stream_acc_set.add(ai)
            elif role == "INDICES" and rec.get("type") == "SCALAR" and rec.get("componentType") in (5121, 5123, 5125) and not rec.get("normalized", False):
                idx_accs.append(ai)
                stream_acc_set.add(ai)
            elif role == "COLOR_0" and rec.get("type") in ("VEC3", "VEC4"):
                w = 3 if rec["type"] == "VEC3" else 4
                if col_width is None or col_width == w:
                    col_width = w
                    col_accs.append(ai)
                    stream_acc_set.add(ai)

    # 2. Compact all remaining referenced bufferViews (images, animations, morphs, UVs, non-stream accessors)
    #    into a single dense raw buffer 0, automatically stripping all unreferenced bufferViews!
    needed_old_bvs: set[int] = set()
    for ai in acc_roles:
        if ai in stream_acc_set:
            continue
        rec = accessors[ai]
        if "bufferView" in rec:
            needed_old_bvs.add(rec["bufferView"])
        if "sparse" in rec:
            needed_old_bvs.add(rec["sparse"]["indices"]["bufferView"])
            needed_old_bvs.add(rec["sparse"]["values"]["bufferView"])
    for im in doc.get("images", []):
        if "bufferView" in im:
            needed_old_bvs.add(im["bufferView"])

    raw_parts = []
    raw_cursor = 0
    bv_remap: dict[int, int] = {}
    new_bvs = []
    for old_bvi in sorted(needed_old_bvs):
        old_bv = old_bvs[old_bvi]
        view_data, stride = acc.view_bytes(old_bvi)
        # 4-byte align each view in the packed raw buffer
        pad = (-raw_cursor) % 4
        if pad:
            raw_parts.append(b"\0" * pad)
            raw_cursor += pad
        nbv = {"buffer": 0, "byteOffset": raw_cursor, "byteLength": len(view_data)}
        if stride is not None:
            nbv["byteStride"] = stride
        if "target" in old_bv:
            nbv["target"] = old_bv["target"]
        if "name" in old_bv:
            nbv["name"] = old_bv["name"]
        bv_remap[old_bvi] = len(new_bvs)
        new_bvs.append(nbv)
        raw_parts.append(bytes(view_data))
        raw_cursor += len(view_data)
    raw_bin = b"".join(raw_parts)

    # Compact accessors table to only referenced accessors and remap references cleanly
    acc_remap: dict[int, int] = {}
    new_accessors = []
    for old_ai in sorted(acc_roles):
        rec = deepcopy(accessors[old_ai])
        if old_ai in stream_acc_set:
            rec.pop("bufferView", None)
            rec.pop("byteOffset", None)
            role = next(iter(acc_roles[old_ai]))
            if role == "INDICES":
                rec["componentType"] = 5125
                rec.pop("normalized", None)
            else:
                rec["componentType"] = 5126
                rec.pop("normalized", None)
        else:
            if "bufferView" in rec:
                rec["bufferView"] = bv_remap[rec["bufferView"]]
            if "sparse" in rec:
                rec["sparse"]["indices"]["bufferView"] = bv_remap[rec["sparse"]["indices"]["bufferView"]]
                rec["sparse"]["values"]["bufferView"] = bv_remap[rec["sparse"]["values"]["bufferView"]]
        acc_remap[old_ai] = len(new_accessors)
        new_accessors.append(rec)

    for mesh in doc.get("meshes", []):
        for prim in mesh.get("primitives", []):
            if "indices" in prim:
                prim["indices"] = acc_remap[prim["indices"]]
            for sem in list(prim.get("attributes", {})):
                prim["attributes"][sem] = acc_remap[prim["attributes"][sem]]
            for tgt in prim.get("targets", []):
                for sem in list(tgt):
                    tgt[sem] = acc_remap[tgt[sem]]
    for anim in doc.get("animations", []):
        for samp in anim.get("samplers", []):
            for k in ("input", "output"):
                if k in samp:
                    samp[k] = acc_remap[samp[k]]
    for skin in doc.get("skins", []):
        if "inverseBindMatrices" in skin:
            skin["inverseBindMatrices"] = acc_remap[skin["inverseBindMatrices"]]
    for im in doc.get("images", []):
        if "bufferView" in im:
            im["bufferView"] = bv_remap[im["bufferView"]]

    doc["accessors"] = new_accessors
    doc["bufferViews"] = new_bvs
    doc["buffers"] = [{"byteLength": len(raw_bin)}] if (raw_bin or new_bvs) else []
    return SimpleNamespace(
        gltf=gltf, acc=acc, doc=doc, acc_remap=acc_remap, stream_acc_set=stream_acc_set, raw_bin=raw_bin,
        pos_accs=pos_accs, nrm_accs=nrm_accs, idx_accs=idx_accs, col_accs=col_accs,
        stripped_bvs=max(0, len(old_bvs) - len(needed_old_bvs) - len(stream_acc_set)))


def compress_glb(src: Path, dst: Path, *, preset: str = "high", pos_bits: int | None = None,
                 nrm_bits: int | None = None, zstd_level: int | None = None, in_place: bool = False) -> dict:
    src, dst = Path(src), Path(dst)
    _ensure_safe_dst(src, dst, in_place)
    cfg = dict(PRESETS[preset])
    if pos_bits is not None:
        cfg["pos_bits"] = pos_bits
        cfg["pos_max_bits"] = pos_bits
    if nrm_bits is not None:
        cfg["nrm_bits"] = nrm_bits
    if zstd_level is not None:
        cfg["zstd_level"] = zstd_level
    if cfg.get("version") == 2:
        return compress_glb_v2(src, dst, cfg, preset=preset)

    t0 = time.perf_counter()
    orig_size = src.stat().st_size
    g = _glb_prelude(src, cfg)
    acc, doc, acc_remap = g.acc, g.doc, g.acc_remap
    pos_accs, nrm_accs, idx_accs, col_accs = g.pos_accs, g.nrm_accs, g.idx_accs, g.col_accs
    level = cfg["zstd_level"]
    streams_out = []

    # Helper to chunk accessor-aligned lists
    def _build_chunks(items, target_elems, encode_chunk_fn):
        chunks = []
        cur_items = []
        cur_count = 0
        chunk_off = 0
        for item in items:
            arr = item[0]
            if cur_items and cur_count + len(arr) > target_elems:
                nbytes, raw_bytes = encode_chunk_fn(cur_items)
                chunks.append((chunk_off, cur_count, nbytes, 0, zstd_compress(raw_bytes, level=level, threads=-1)))
                chunk_off += cur_count
                cur_items = []
                cur_count = 0
            cur_items.append(item)
            cur_count += len(arr)
        if cur_items:
            nbytes, raw_bytes = encode_chunk_fn(cur_items)
            chunks.append((chunk_off, cur_count, nbytes, 0, zstd_compress(raw_bytes, level=level, threads=-1)))
        return chunks

    # Stream 1: POS
    if pos_accs:
        p_bits = cfg["pos_bits"]
        meta_arr = np.empty(len(pos_accs), dtype=_LHGB_POS_META)
        q_items = []
        offset = 0
        for idx_i, old_ai in enumerate(pos_accs):
            arr = acc.get(old_ai, as_float=True)
            q, lo, span = quantize_positions(arr, bits=p_bits)
            cnt = len(q)
            meta_arr[idx_i]["acc"] = acc_remap[old_ai]
            meta_arr[idx_i]["offset"] = offset
            meta_arr[idx_i]["count"] = cnt
            meta_arr[idx_i]["lo"] = lo.astype(np.float32)
            meta_arr[idx_i]["span"] = span.astype(np.float32)
            q_items.append((q,))
            offset += cnt
        chunks = _build_chunks(q_items, _GLB_VERT_CHUNK, lambda it: (0, encode_u16_cols(np.vstack([x[0] for x in it]), bits=p_bits)))
        streams_out.append((_LHGB_STREAM_POS, p_bits, offset, meta_arr.tobytes(), chunks))

    # Stream 2: NRM
    if nrm_accs:
        n_bits = cfg["nrm_bits"]
        meta_arr = np.empty(len(nrm_accs), dtype=_LHGB_SIMPLE_META)
        n_items = []
        offset = 0
        for idx_i, old_ai in enumerate(nrm_accs):
            arr = acc.get(old_ai, as_float=True)
            cnt = len(arr)
            meta_arr[idx_i]["acc"] = acc_remap[old_ai]
            meta_arr[idx_i]["offset"] = offset
            meta_arr[idx_i]["count"] = cnt
            n_items.append((arr,))
            offset += cnt
        chunks = _build_chunks(n_items, _GLB_VERT_CHUNK, lambda it: (0, encode_oct_normals(np.vstack([x[0] for x in it]), bits=n_bits)))
        streams_out.append((_LHGB_STREAM_NRM, n_bits, offset, meta_arr.tobytes(), chunks))

    # Stream 3: IDX
    if idx_accs:
        meta_arr = np.empty(len(idx_accs), dtype=_LHGB_SIMPLE_META)
        i_items = []
        offset = 0
        for idx_i, old_ai in enumerate(idx_accs):
            arr = acc.get(old_ai, as_float=False).reshape(-1)
            cnt = len(arr)
            meta_arr[idx_i]["acc"] = acc_remap[old_ai]
            meta_arr[idx_i]["offset"] = offset
            meta_arr[idx_i]["count"] = cnt
            i_items.append((arr.astype(np.int32, copy=False),))
            offset += cnt
        chunks = _build_chunks(i_items, _GLB_IDX_CHUNK, lambda it: encode_u32_deltas(np.concatenate([x[0] for x in it])))
        streams_out.append((_LHGB_STREAM_IDX, 0, offset, meta_arr.tobytes(), chunks))

    # Stream 4: COL
    if col_accs:
        c_mode = cfg["col_mode"]
        meta_arr = np.empty(len(col_accs), dtype=_LHGB_COL_META)
        c_items = []
        offset = 0
        for idx_i, old_ai in enumerate(col_accs):
            arr = acc.get(old_ai, as_float=True)
            cnt = len(arr)
            meta_arr[idx_i]["acc"] = acc_remap[old_ai]
            meta_arr[idx_i]["offset"] = offset
            meta_arr[idx_i]["count"] = cnt
            meta_arr[idx_i]["width"] = arr.shape[1]
            c_items.append((arr,))
            offset += cnt
        enc_c = encode_u16_colors if c_mode == 16 else encode_srgb8_colors
        chunks = _build_chunks(c_items, _GLB_VERT_CHUNK, lambda it: (0, enc_c(np.vstack([x[0] for x in it]))))
        streams_out.append((_LHGB_STREAM_COL, c_mode, offset, meta_arr.tobytes(), chunks))

    new_size = _write_lhgb(dst, doc, g.raw_bin, streams_out, level)
    return {
        "kind": "glb", "src": str(src), "dst": str(dst), "preset": preset,
        "meshes": len(doc.get("meshes", [])),
        "stripped_buffer_views": g.stripped_bvs,
        "orig_bytes": orig_size, "new_bytes": new_size,
        "saved_pct": round(100.0 * (1.0 - new_size / max(orig_size, 1)), 2),
        "encode_s": round(time.perf_counter() - t0, 3),
    }


def _write_lhgb(dst: Path, doc: dict, raw_bin: bytes, streams: list, level: int) -> int:
    """Write an LHGB container (Zstd JSON, stream directory, then per stream its metadata, chunk table and chunks).
    streams: (kind, param, total_elems, meta_bytes, [(offset, count, nbytes, flags, blob)]). Returns the file size."""
    if raw_bin:
        raw = (_LHGB_STREAM_RAW, 0, len(raw_bin), b"", [(0, len(raw_bin), 0, 0, zstd_compress(raw_bin, level=level, threads=-1))])
        streams = [raw] + streams
    json_bytes = json.dumps(doc, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    json_comp = zstd_compress(json_bytes, level=level, threads=-1)
    dir_parts = []
    payload_parts = []
    for kind, param, total_elems, meta_raw, chunks in streams:
        meta_comp = zstd_compress(meta_raw, level=level, threads=-1) if meta_raw else b""
        ctab = b"".join(_LHGB_CHUNK.pack(o, c, nb, cf, 0, len(b)) for o, c, nb, cf, b in chunks)
        cbody = b"".join(b for *_, b in chunks)
        dir_parts.append(_LHGB_STREAM.pack(kind, param, len(chunks), total_elems, len(meta_raw), len(meta_comp),
                                           len(ctab) + len(cbody)))
        payload_parts += [meta_comp, ctab, cbody]
    dir_blob = b"".join(dir_parts)
    payload_blob = b"".join(payload_parts)
    total_len = _LHGB_HDR.size + len(json_comp) + len(dir_blob) + len(payload_blob)
    header = _LHGB_HDR.pack(LHGB_MAGIC, 1, 0, len(json_bytes), len(json_comp), len(streams), 0, total_len)

    def _write(path: Path):
        with path.open("wb") as f:
            f.write(header)
            f.write(json_comp)
            f.write(dir_blob)
            f.write(payload_blob)

    _write_atomic(dst, _write)
    return dst.stat().st_size


def _first_use(flat: np.ndarray) -> bool:
    """True when indices number their vertices in order of first use (0 first, never above the largest so far + 1)."""
    if not len(flat) or flat[0] != 0:
        return False
    return bool((flat[1:] <= np.maximum.accumulate(flat)[:-1] + 1).all())


def compress_glb_v2(src: Path, dst: Path, cfg: dict, *, preset: str) -> dict:
    """LHGB with v2 streams. The primitives drawing one index accessor, when each alone uses its POSITION, NORMAL and
    COLOR_0 accessors, are welded, cleaned and renumbered in strip (first-use) order where that codes smaller than
    their source order (generated grids keep theirs). Positions are quantized per accessor to the bits its size needs
    and coded as escape-coded deltas, one stream per run of accessors with equal bit depths (POS2 mode 2); indices as
    one high-water-mark stream per run of first-use accessors (IDX2 mode 4), else as deltas; normals as octahedral.
    Every stream accessor is then checked through the real loader."""
    t0 = time.perf_counter()
    orig_size = src.stat().st_size
    g = _glb_prelude(src, cfg)
    acc, gltf, doc, rm = g.acc, g.gltf, g.doc, g.acc_remap
    z = _v2_z(cfg)
    refs = Counter()
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            refs.update(prim.get("attributes", {}).values())
            if "indices" in prim:
                refs[prim["indices"]] += 1
            for tgt in prim.get("targets", []):
                refs.update(tgt.values())

    # Index accessors whose every primitive owns its vertex accessors, with one vertex count: weld (vertices equal
    # in every primitive), clean and renumber once, and apply the same vertex order to each primitive.
    users = {}
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            if "indices" in prim:
                users.setdefault(prim["indices"], []).append(prim)

    def owns(prim):
        attrs = prim.get("attributes", {})
        if ("POSITION" not in attrs or prim.get("mode", 4) != 4 or prim.get("targets")
                or set(attrs) - {"POSITION", "NORMAL", "COLOR_0"}
                or ("COLOR_0" in attrs and gltf["accessors"][attrs["COLOR_0"]]["type"] != "VEC3")):
            return False
        return all(a in g.stream_acc_set and refs[a] == 1 for a in attrs.values())

    nb = int(cfg["nrm_bits"])

    def group_bytes(data, faces):
        """Standalone coded size of one index accessor's primitives, to choose source or strip vertex order."""
        n = 0
        for pos, _, _ in data:
            span0 = pos.max(axis=0).astype(np.float64) - pos.min(axis=0)
            q, _, _, b3 = quantize_positions_axes(pos, _v2_bits(span0, float(np.linalg.norm(span0)), cfg))
            sm, esc, _ = encode_pos_esc_i8(q, b3)
            n += len(z(sm)) + len(z(esc))
        nrms = [d[1] for d in data if d[1] is not None]
        if nrms:
            n += len(z(encode_oct_normals(np.concatenate(nrms), bits=nb)))
        flat = faces.ravel()
        _, _, sm, esc = encode_hwm_indices(flat, 0) if _first_use(flat) else encode_esc_i8_deltas(flat)
        return n + len(z(sm)) + len(z(esc))

    final = {}          # old accessor -> the array it now stores (reordered primitives only)
    reordered = {}      # old index accessor -> (order, cleaned faces) for the triangle check
    sems = ("POSITION", "NORMAL", "COLOR_0")
    for ia, prims in users.items():
        if ia not in g.stream_acc_set or gltf["accessors"][ia]["count"] % 3 or not all(owns(p) for p in prims):
            continue
        attrs = [p["attributes"] for p in prims]
        nv = gltf["accessors"][attrs[0]["POSITION"]]["count"]
        if any(gltf["accessors"][a["POSITION"]]["count"] != nv for a in attrs):
            continue
        faces0 = acc.get(ia, as_float=False).reshape(-1, 3).astype(np.int32)
        if int(faces0.max()) >= nv:
            continue
        data0 = [[acc.get(a[s]) if s in a else None for s in sems] for a in attrs]
        data, faces = data0, faces0
        if cfg.get("weld_exact", True):
            keep, remap = _v2_weld_map([c for d in data for c in _v2_weld_cols(*d)])
            faces = remap[faces]
            data = [[None if x is None else x[keep] for x in d] for d in data]
        faces = _v2_clean_faces(faces, [d[0] for d in data], cfg.get("dedupe_tris", True))
        if not len(faces):
            continue
        order, _, dec_faces = _v2_strip_order(faces, len(data[0][0]))
        order, dec_faces = _v2_lod_sample_match(_v2_loaded_positions(data[0][0], order, cfg), order, dec_faces,
                                                _lod_first_edge(data0[0][0], faces0))
        data = [[None if x is None else x[order] for x in d] for d in data]
        if group_bytes(data, dec_faces) >= group_bytes(data0, faces0):
            continue
        for a, d in zip(attrs, data):
            for s, x in zip(sems, d):
                if x is not None:
                    final[a[s]] = x
        final[ia] = dec_faces.ravel()
        reordered[ia] = (order, faces)

    def arr_of(a, as_float=True):
        if a in final:
            return final[a]
        arr = acc.get(a, as_float=as_float)
        return arr if as_float else arr.reshape(-1)

    streams = []
    accs_out = doc["accessors"]
    if g.pos_accs:
        items = []
        for pa in g.pos_accs:
            arr = arr_of(pa)
            span0 = arr.max(axis=0).astype(np.float64) - arr.min(axis=0)
            q, lo, span, bits3 = quantize_positions_axes(arr, _v2_bits(span0, float(np.linalg.norm(span0)), cfg))
            items.append((bits3, pa, q, lo, span))
        items.sort(key=lambda it: it[0])            # stable: runs of equal bit depths, accessor order within a run
        runs, run_cnt = [], 0
        for k, it in enumerate(items):
            if runs and items[runs[-1][0]][0] == it[0] and run_cnt + len(it[2]) <= _V2_VCHUNK:
                runs[-1].append(k)
                run_cnt += len(it[2])
            else:
                runs.append([k])
                run_cnt = len(it[2])
        meta = np.zeros(len(items), dtype=_LHGB_POS2_META)
        chunks, off = [], 0
        for run in runs:
            bits3 = items[run[0]][0]
            inv = np.array([1.0 / ((1 << b) - 1) if b else 0.0 for b in bits3])
            c_off = off
            for k in run:
                _, pa, q, lo, span = items[k]
                lo32, span32 = lo.astype(np.float32), span.astype(np.float32)
                meta[k]["acc"], meta[k]["offset"], meta[k]["count"] = rm[pa], off, len(q)
                meta[k]["bx"], meta[k]["by"], meta[k]["bz"] = bits3
                meta[k]["lo"], meta[k]["span"] = lo32, span32
                off += len(q)
                # POSITION bounds exactly as the loader decodes them
                dq = q.astype(np.float32)
                dq *= (span32.astype(np.float64) * inv).astype(np.float32)
                dq += lo32
                rec = accs_out[rm[pa]]
                rec["min"] = [float(x) for x in dq.min(axis=0)]
                rec["max"] = [float(x) for x in dq.max(axis=0)]
            sm_b, esc_b, ec3 = encode_pos_esc_i8(np.concatenate([items[k][2] for k in run]), bits3)
            sc, ec = z(sm_b), z(esc_b)
            chunks.append((c_off, off - c_off, 0, 0, _LHGB_POS2_CH.pack(*ec3, len(sc), len(ec), 2) + sc + ec))
        streams.append((_LHGB_STREAM_POS2, 0, off, meta.tobytes(), chunks))

    def vertex_stream(kind, param, accs, dtype, encode):
        meta = np.zeros(len(accs), dtype=dtype)
        arrs, off = [], 0
        for k, a in enumerate(accs):
            arr = arr_of(a)
            meta[k]["acc"], meta[k]["offset"], meta[k]["count"] = rm[a], off, len(arr)
            if "width" in dtype.names:
                meta[k]["width"] = arr.shape[1]
            arrs.append(arr)
            off += len(arr)
        allv = np.concatenate(arrs)
        chunks = [(s, min(_V2_VCHUNK, off - s), 0, 0, z(encode(allv[s:s + _V2_VCHUNK]))) for s in range(0, off, _V2_VCHUNK)]
        streams.append((kind, param, off, meta.tobytes(), chunks))

    if g.nrm_accs:
        nb = int(cfg["nrm_bits"])
        vertex_stream(_LHGB_STREAM_NRM, nb, g.nrm_accs, _LHGB_SIMPLE_META, lambda a: encode_oct_normals(a, bits=nb))
    if g.col_accs:
        c_mode = cfg["col_mode"]
        vertex_stream(_LHGB_STREAM_COL, c_mode, g.col_accs, _LHGB_COL_META,
                      encode_u16_colors if c_mode == 16 else encode_srgb8_colors)

    if g.idx_accs:
        flats = [arr_of(ia, as_float=False).astype(np.int32, copy=False) for ia in g.idx_accs]
        fu = [_first_use(f) for f in flats]
        meta = np.zeros(len(flats), dtype=_LHGB_SIMPLE_META)
        off = 0
        for k, (ia, f) in enumerate(zip(g.idx_accs, flats)):
            meta[k]["acc"], meta[k]["offset"], meta[k]["count"] = rm[ia], off, len(f)
            off += len(f)
        chunks, c_off, k = [], 0, 0
        while k < len(flats):
            j, cnt = k, 0
            while j < len(flats) and (j == k or cnt + len(flats[j]) <= _V2_ICHUNK):
                cnt += len(flats[j])
                j += 1
            parts, a = [], k
            while a < j:
                if fu[a]:
                    # one high-water-mark stream for the run: each accessor numbered on from the last one's vertices
                    b, base, vals = a, 0, []
                    while b < j and fu[b]:
                        vals.append(flats[b].astype(np.int64) + base)
                        base += int(flats[b].max()) + 1
                        b += 1
                    v, mode = np.concatenate(vals), 4
                    n_esc, esc_nb, sm_b, esc_b = encode_hwm_indices(v, 0)
                else:
                    b, v, mode = a + 1, flats[a], 2
                    n_esc, esc_nb, sm_b, esc_b = encode_esc_i8_deltas(v)
                sc, ec = z(sm_b), z(esc_b)
                parts.append(_LHGB_IDX2_CH.pack(0, 0, n_esc, len(v), esc_nb, mode, 0, 0, len(sc), len(ec)) + sc + ec)
                a = b
            chunks.append((c_off, cnt, 0, 0, b"".join(parts)))
            c_off += cnt
            k = j
        streams.append((_LHGB_STREAM_IDX2, 0, off, meta.tobytes(), chunks))

    for a, arr in final.items():
        rec = accs_out[rm[a]]
        rec["count"] = int(len(arr))
        if a not in g.pos_accs:
            rec.pop("min", None)
            rec.pop("max", None)
    new_size = _write_lhgb(dst, doc, g.raw_bin, streams, cfg["zstd_level"])
    encode_s = time.perf_counter() - t0

    # Self-check through the real loader: every stream accessor, exact triangle sets, worst errors.
    gltf1, bin1 = read_container(dst)
    acc1 = Accessors(gltf1, load_buffers(gltf1, bin1, dst.parent))
    pos_rel = nrm_max = nrm_sum = col_err = 0.0
    nrm_cnt = 0
    for pa in g.pos_accs:
        ref = arr_of(pa).astype(np.float64)
        err = float(np.sqrt(((acc1.get(rm[pa]) - ref) ** 2).sum(axis=1)).max())
        diag = float(np.linalg.norm(ref.max(axis=0) - ref.min(axis=0)))
        pos_rel = max(pos_rel, err / diag if diag > 0 else err)
    for na in g.nrm_accs:
        ref = arr_of(na)
        good = np.abs(ref).sum(axis=1) > 1e-12
        deg = _normal_angle_deg(ref[good], acc1.get(rm[na])[good])
        if len(deg):
            nrm_max = max(nrm_max, float(deg.max()))
            nrm_sum += float(deg.sum())
            nrm_cnt += len(deg)
    for ca in g.col_accs:
        ref = arr_of(ca)
        col_err = max(col_err, float(np.abs(_linear_to_srgb255(ref[:, :3]) - _linear_to_srgb255(acc1.get(rm[ca])[:, :3])).max()))
    for ia in g.idx_accs:
        dec = acc1.get(rm[ia], as_float=False).reshape(-1)
        if ia in reordered:
            order, faces = reordered[ia]
            if not np.array_equal(_canon_faces(order[dec.reshape(-1, 3)]), _canon_faces(faces)):
                raise AssertionError(f"{dst}: triangles of accessor {ia} differ from the cleaned input")
        elif not np.array_equal(dec, arr_of(ia, as_float=False)):
            raise AssertionError(f"{dst}: indices of accessor {ia} changed")
    return {
        "kind": "glb", "src": str(src), "dst": str(dst), "preset": preset,
        "meshes": len(doc.get("meshes", [])), "primitives_reordered": sum(len(users[ia]) for ia in reordered),
        "stripped_buffer_views": g.stripped_bvs,
        "vertices": int(sum(gltf["accessors"][a]["count"] for a in g.pos_accs)),
        "triangles": int(sum(gltf["accessors"][a]["count"] for a in g.idx_accs) // 3),
        "vertices_out": int(sum(len(arr_of(a)) for a in g.pos_accs)),
        "triangles_out": int(sum(accs_out[rm[a]]["count"] for a in g.idx_accs) // 3),
        "orig_bytes": orig_size, "new_bytes": new_size,
        "saved_pct": round(100.0 * (1.0 - new_size / max(orig_size, 1)), 2),
        "encode_s": round(encode_s, 3),
        "pos_max_rel_part_diag": float(f"{pos_rel:.3e}"),
        "nrm_max_deg": round(nrm_max, 3), "nrm_mean_deg": round(nrm_sum / max(nrm_cnt, 1), 4),
        "color_max_srgb255_err": round(col_err, 3),
    }


def verify_glb(src: Path, dst: Path, *, repeats: int = 2) -> dict:
    from app.viewer import gltf_loader as gl

    orig_times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        doc0 = gl.load(src)
        orig_times.append((time.perf_counter() - t0) * 1000.0)
    new_times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        doc1 = gl.load(dst)
        new_times.append((time.perf_counter() - t0) * 1000.0)

    assert len(doc0.meshes) == len(doc1.meshes), "GLB mesh count mismatch"
    assert len(doc0.nodes) == len(doc1.nodes), "GLB node count mismatch"
    assert len(doc0.materials) == len(doc1.materials), "GLB material count mismatch"
    assert doc0.images == doc1.images, "GLB embedded images mismatch"

    max_pos_rel = 0.0
    max_pos_abs = 0.0
    pos_err_sum = 0.0
    pos_err_cnt = 0
    ang_sum = 0.0
    ang_cnt = 0
    max_ang = 0.0

    for m0, m1 in zip(doc0.meshes, doc1.meshes):
        assert len(m0.primitives) == len(m1.primitives)
        for p0, p1 in zip(m0.primitives, m1.primitives):
            assert np.array_equal(p0.indices, p1.indices), f"GLB index mismatch in mesh {m0.name}"
            v0, v1 = p0.attributes["POSITION"], p1.attributes["POSITION"]
            assert v0.shape == v1.shape and v1.dtype == np.float32
            diff = np.linalg.norm(v0.astype(np.float64) - v1.astype(np.float64), axis=1)
            span = v0.max(axis=0).astype(np.float64) - v0.min(axis=0).astype(np.float64)
            diag = float(np.linalg.norm(span))
            mx = float(diff.max())
            max_pos_abs = max(max_pos_abs, mx)
            if diag > 0:
                max_pos_rel = max(max_pos_rel, mx / diag)
            pos_err_sum += float(diff.sum())
            pos_err_cnt += len(v0)

            n0 = p0.attributes.get("NORMAL")
            n1 = p1.attributes.get("NORMAL")
            if n0 is not None:
                assert n1 is not None and n0.shape == n1.shape
                step = max(1, len(n0) // 2000)
                deg = _normal_angle_deg(n0[::step], n1[::step])
                ang_sum += float(deg.sum())
                ang_cnt += len(deg)
                max_ang = max(max_ang, float(deg.max()))

    return {
        "kind": "glb",
        "orig_decode_ms": round(min(orig_times), 1),
        "new_decode_ms": round(min(new_times), 1),
        "speedup": round(min(orig_times) / max(min(new_times), 0.1), 2),
        "pos_max_rel_aabb": float(f"{max_pos_rel:.3e}"),
        "pos_max_abs": float(f"{max_pos_abs:.3e}"),
        "pos_mean_abs": float(f"{(pos_err_sum / max(pos_err_cnt, 1)):.3e}"),
        "nrm_mean_deg": round(ang_sum / max(ang_cnt, 1), 4),
        "nrm_max_deg": round(max_ang, 4),
        "indices_exact": True,
    }


# ------------------------------------------------------------------ Atlas compression (LHAV1 + LHAI1)

def compress_atlas(src_dir: Path, dst_dir: Path, *, preset: str = "high", pos_bits: int | None = None,
                   nrm_bits: int | None = None, zstd_level: int | None = None, in_place: bool = False) -> dict:
    src_dir, dst_dir = Path(src_dir), Path(dst_dir)
    _ensure_safe_dst(src_dir / "vertices.bin", dst_dir / "vertices.bin", in_place)
    cfg = dict(PRESETS[preset])
    if pos_bits is not None:
        cfg["pos_bits"] = pos_bits
    if nrm_bits is not None:
        cfg["nrm_bits"] = nrm_bits
    if zstd_level is not None:
        cfg["zstd_level"] = zstd_level

    t0 = time.perf_counter()
    v_src = src_dir / "vertices.bin"
    i_src = src_dir / "indices.bin"
    orig_v = v_src.stat().st_size
    orig_i = i_src.stat().st_size

    # Copy supporting metadata files when writing to a separate directory so Dataset(dst_dir) works directly
    dst_dir.mkdir(parents=True, exist_ok=True)
    if src_dir.resolve() != dst_dir.resolve():
        for name in ("anatomy.json", "definitions.json", "LICENSE", "samples.npz", "depth.npz"):
            sp = src_dir / name
            if sp.is_file():
                shutil.copy2(sp, dst_dir / name)

    # Read raw via Dataset (works even if source is already compressed)
    v_raw = np.fromfile(v_src, dtype=np.uint8)
    i_raw = np.fromfile(i_src, dtype=np.uint8)
    if v_raw[:8].tobytes() == LHAV_MAGIC or i_raw[:8].tobytes() == LHAI_MAGIC:
        ds = Dataset(src_dir)
        orig_findings = ds.findings
        ds.findings = None
        v_raw, i_raw = ds._read_geometry()
        ds.findings = orig_findings

    verts = v_raw.view(_ATLAS_VDTYPE)
    tris = i_raw.view("<u4")
    n_verts = len(verts)
    n_indices = len(tris)
    level = cfg["zstd_level"]
    lossless = cfg["lossless"]

    # --- Encode vertices.bin (LHAV1) ---
    v_chunks = []
    if lossless:
        for s in range(0, n_verts, _ATLAS_VERT_CHUNK):
            e = min(s + _ATLAS_VERT_CHUNK, n_verts)
            c = e - s
            blob = zstd_compress(v_raw[s * 28:e * 28].tobytes(), level=level, threads=-1)
            v_chunks.append((s, c, 0, 0, b"", blob, b"", b""))
        v_hdr = _LHAV_HDR.pack(LHAV_MAGIC, n_verts, 32, 32, len(v_chunks), 1)
    else:
        p_bits = cfg["pos_bits"]
        n_bits = cfg["nrm_bits"]
        obj = verts["obj"]
        if n_verts:
            changes = np.nonzero(obj[1:] != obj[:-1])[0] + 1
            starts = np.concatenate([[0], changes])
            ends = np.concatenate([changes, [n_verts]])
        else:
            starts = ends = np.empty(0, dtype=np.int64)

        # Group contiguous structure runs into ~_ATLAS_VERT_CHUNK vertex chunks
        run_groups = []
        g_start = 0
        g_count = 0
        for r_idx in range(len(starts)):
            rc = int(ends[r_idx] - starts[r_idx])
            if g_count and g_count + rc > _ATLAS_VERT_CHUNK:
                run_groups.append((g_start, r_idx))
                g_start = r_idx
                g_count = 0
            g_count += rc
        if len(starts):
            run_groups.append((g_start, len(starts)))

        for r0, r1 in run_groups:
            cs = int(starts[r0])
            ce = int(ends[r1 - 1])
            c_cnt = ce - cs
            n_runs = r1 - r0
            runs_meta = np.empty(n_runs, dtype=_ATLAS_RUN_DTYPE)
            q_chunk = np.empty((c_cnt, 3), dtype=np.uint16)
            local = 0
            for k, r_idx in enumerate(range(r0, r1)):
                rs, re = int(starts[r_idx]), int(ends[r_idx])
                rc = re - rs
                p_slice = verts["pos"][rs:re]
                qk, lo, span = quantize_positions(p_slice, bits=p_bits)
                runs_meta[k]["obj"] = obj[rs]
                runs_meta[k]["pad"] = 0
                runs_meta[k]["count"] = rc
                runs_meta[k]["lo"] = lo.astype(np.float32)
                runs_meta[k]["span"] = span.astype(np.float32)
                q_chunk[local:local + rc] = qk
                local += rc
            meta_raw = runs_meta.tobytes()
            m_blob = zstd_compress(meta_raw, level=level, threads=-1)
            p_blob = zstd_compress(encode_u16_cols(q_chunk, bits=p_bits), level=level, threads=-1)
            n_blob = zstd_compress(encode_oct_normals(verts["nrm"][cs:ce], bits=n_bits), level=level, threads=-1)
            t_blob = zstd_compress(encode_u16_cols(verts["mat"][cs:ce], bits=16), level=level, threads=-1)
            v_chunks.append((cs, c_cnt, n_runs, len(meta_raw), m_blob, p_blob, n_blob, t_blob))
        v_hdr = _LHAV_HDR.pack(LHAV_MAGIC, n_verts, p_bits, n_bits, len(v_chunks), 0)

    v_table = b"".join(
        _LHAV_CHUNK.pack(s, c, nr, mu, len(mb), len(pb), len(nb), len(tb))
        for s, c, nr, mu, mb, pb, nb, tb in v_chunks
    )
    def _write_v(path: Path):
        with path.open("wb") as f:
            f.write(v_hdr)
            f.write(v_table)
            for _, _, _, _, mb, pb, nb, tb in v_chunks:
                f.write(mb); f.write(pb); f.write(nb); f.write(tb)
    _write_atomic(dst_dir / "vertices.bin", _write_v)

    # --- Encode indices.bin (LHAI1) ---
    i_chunks = []
    for s in range(0, n_indices, _ATLAS_IDX_CHUNK):
        e = min(s + _ATLAS_IDX_CHUNK, n_indices)
        c = e - s
        nbytes, raw = encode_u32_deltas(tris[s:e])
        blob = zstd_compress(raw, level=level, threads=-1)
        i_chunks.append((s, c, nbytes, blob))
    i_hdr = _LHAI_HDR.pack(LHAI_MAGIC, n_indices, len(i_chunks), 0, 0)
    i_table = b"".join(_LHAI_CHUNK.pack(s, c, nb, len(b)) for s, c, nb, b in i_chunks)
    def _write_i(path: Path):
        with path.open("wb") as f:
            f.write(i_hdr)
            f.write(i_table)
            for *_, b in i_chunks:
                f.write(b)
    _write_atomic(dst_dir / "indices.bin", _write_i)

    new_v = (dst_dir / "vertices.bin").stat().st_size
    new_i = (dst_dir / "indices.bin").stat().st_size
    return {
        "kind": "atlas", "src": str(src_dir), "dst": str(dst_dir), "preset": preset,
        "vertices": n_verts, "triangles": n_indices // 3,
        "orig_v_bytes": orig_v, "new_v_bytes": new_v,
        "orig_i_bytes": orig_i, "new_i_bytes": new_i,
        "orig_bytes": orig_v + orig_i, "new_bytes": new_v + new_i,
        "saved_pct": round(100.0 * (1.0 - (new_v + new_i) / max(orig_v + orig_i, 1)), 2),
        "encode_s": round(time.perf_counter() - t0, 3),
    }


def verify_atlas(src_dir: Path, dst_dir: Path, *, repeats: int = 3) -> dict:
    ds0 = Dataset(src_dir)
    ds1 = Dataset(dst_dir)
    # Compare base atlas buffers independently of optional findings path
    ds0.findings = None
    ds1.findings = None
    meta0 = json.loads((src_dir / "anatomy.json").read_text(encoding="utf-8"))
    ds0.counts = dict(meta0["counts"])
    ds1.counts = dict(meta0["counts"])

    orig_times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        v0, i0 = ds0._read_geometry()
        orig_times.append((time.perf_counter() - t0) * 1000.0)
    new_times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        v1, i1 = ds1._read_geometry()
        new_times.append((time.perf_counter() - t0) * 1000.0)

    assert np.array_equal(i0, i1), "Atlas indices mismatch"
    vs0 = v0.view(_ATLAS_VDTYPE)
    vs1 = v1.view(_ATLAS_VDTYPE)
    assert np.array_equal(vs0["obj"], vs1["obj"]), "Atlas obj IDs mismatch"
    assert np.array_equal(vs0["mat"], vs1["mat"]), "Atlas mat IDs mismatch"

    p0, p1 = vs0["pos"].astype(np.float64), vs1["pos"].astype(np.float64)
    diff = np.linalg.norm(p0 - p1, axis=1)
    span = p0.max(axis=0) - p0.min(axis=0)
    diag = float(np.linalg.norm(span))

    step = max(1, len(vs0) // 100000)
    deg = _normal_angle_deg(vs0["nrm"][::step], vs1["nrm"][::step])

    return {
        "kind": "atlas",
        "orig_decode_ms": round(min(orig_times), 1),
        "new_decode_ms": round(min(new_times), 1),
        "speedup": round(min(orig_times) / max(min(new_times), 0.1), 2),
        "pos_max_abs_m": float(f"{float(diff.max()):.3e}"),
        "pos_max_um": round(float(diff.max()) * 1e6, 2),
        "pos_mean_um": round(float(diff.mean()) * 1e6, 2),
        "pos_max_rel_scene": float(f"{float(diff.max()) / max(diag, 1e-12):.3e}"),
        "nrm_mean_deg": round(float(deg.mean()), 4),
        "nrm_max_deg": round(float(deg.max()), 4),
        "obj_exact": True,
        "mat_exact": True,
        "indices_exact": True,
    }


# ------------------------------------------------------------------ Histology audit

def audit_histology(hist_dir: Path, *, quality: int = 92, sample_out: Path | None = None) -> dict:
    from PIL import Image

    hist_dir = Path(hist_dir)
    img_dir = hist_dir / "images"
    pngs = sorted(img_dir.glob("*.png"))
    jpgs = sorted(img_dir.glob("*.jpg"))
    thumbs = sorted((hist_dir / "thumbs").glob("*.jpg")) if (hist_dir / "thumbs").is_dir() else []

    png_orig = png_webp_q = png_webp_ll = 0
    for p in pngs:
        png_orig += p.stat().st_size
        with Image.open(p) as im:
            buf = io.BytesIO()
            im.save(buf, format="WEBP", lossless=True, quality=75)
            png_webp_ll += buf.tell()
            rgb = im.convert("RGB") if im.mode not in ("RGB", "RGBA") else im
            buf = io.BytesIO()
            rgb.save(buf, format="WEBP", quality=quality, method=4)
            png_webp_q += buf.tell()
            if sample_out is not None and p == pngs[0]:
                sample_out.mkdir(parents=True, exist_ok=True)
                (sample_out / (p.stem + ".webp")).write_bytes(buf.getvalue())

    jpg_orig = jpg_webp_q = 0
    for p in jpgs:
        jpg_orig += p.stat().st_size
        with Image.open(p) as im:
            buf = io.BytesIO()
            im.save(buf, format="WEBP", quality=min(quality, 90), method=4)
            jpg_webp_q += buf.tell()

    thumb_orig = sum(p.stat().st_size for p in thumbs)
    catalog_sz = (hist_dir / "catalog.json").stat().st_size if (hist_dir / "catalog.json").is_file() else 0
    total_orig = png_orig + jpg_orig + thumb_orig + catalog_sz
    total_png_only_webp = png_webp_q + jpg_orig + thumb_orig + catalog_sz
    total_all_webp = png_webp_q + jpg_webp_q + thumb_orig + catalog_sz
    return {
        "kind": "histology_audit",
        "png_count": len(pngs), "png_orig_bytes": png_orig,
        "png_webp_lossless_bytes": png_webp_ll,
        "png_webp_lossy_bytes": png_webp_q,
        "jpg_count": len(jpgs), "jpg_orig_bytes": jpg_orig,
        "jpg_webp_bytes": jpg_webp_q,
        "thumbs_bytes": thumb_orig, "catalog_bytes": catalog_sz,
        "total_orig_bytes": total_orig,
        "total_png_to_webp_bytes": total_png_only_webp,
        "total_all_to_webp_bytes": total_all_webp,
        "saved_png_to_webp_pct": round(100.0 * (1.0 - total_png_only_webp / max(total_orig, 1)), 2),
        "saved_all_to_webp_pct": round(100.0 * (1.0 - total_all_webp / max(total_orig, 1)), 2),
    }


# ------------------------------------------------------------------ Library batch converter

def compress_library(src_lib: Path, dst_lib: Path, *, models: list[str] | None = None,
                     preset: str = "high", pos_bits: int | None = None, nrm_bits: int | None = None,
                     zstd_level: int | None = None, verify: bool = False) -> list[dict]:
    sys.path.insert(0, str(REPO_ROOT / "packaging"))
    from model_library_seed import post_library_data

    src_lib, dst_lib = Path(src_lib).resolve(), Path(dst_lib).resolve()
    if dst_lib.is_relative_to(src_lib):
        raise ValueError("Destination library directory must be outside the source library")
    release, assets = post_library_data(src_lib)
    self_checked = PRESETS[preset].get("version", 1) == 2     # v2 encoders check every part through the loader
    rows = list(release["models"].items()) if isinstance(release["models"], dict) else [(m["id"], m) for m in release["models"]]
    want = set(models) if models else None

    results = []
    for mid, m in rows:
        if want is not None and mid not in want:
            continue
        post = m["variants"]["post"]
        rel_primary = post["path"]
        src_p = src_lib / rel_primary
        dst_p = dst_lib / rel_primary
        if src_p.suffix.lower() == ".glb":
            res = compress_glb(src_p, dst_p, preset=preset, pos_bits=pos_bits, nrm_bits=nrm_bits, zstd_level=zstd_level)
            res["model_id"] = mid
            if verify and not self_checked:
                res["verify"] = verify_glb(src_p, dst_p)
            results.append(res)
        elif src_p.suffix.lower() == ".npz":
            comps_chk = post.get("companions", {})
            has_ext_col = isinstance(comps_chk, dict) and "colors" in comps_chk
            res = compress_npz(src_p, dst_p, preset=preset, pos_bits=pos_bits, nrm_bits=nrm_bits,
                               zstd_level=zstd_level, preserve_vertex_order=has_ext_col)
            res["model_id"] = mid
            if verify and not self_checked:
                res["verify"] = verify_npz(src_p, dst_p)
            results.append(res)
        # Also convert companion .npz files (e.g. vertex_colors.npz) and copy JSON sidecars
        comps = post.get("companions", {})
        if isinstance(comps, dict):
            for role, val in comps.items():
                rel_c = val["path"] if isinstance(val, dict) and "path" in val else (val if isinstance(val, str) else None)
                if not rel_c:
                    continue
                sc, dc = src_lib / rel_c, dst_lib / rel_c
                if not sc.is_file():
                    continue
                if sc.suffix.lower() == ".npz":
                    cres = compress_npz(sc, dc, preset=preset, pos_bits=pos_bits, nrm_bits=nrm_bits, zstd_level=zstd_level)
                    cres["model_id"] = f"{mid}:{role}"
                    if verify:
                        cres["verify"] = verify_npz(sc, dc)
                    results.append(cres)
                else:
                    dc.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(sc, dc)
    return results


# ------------------------------------------------------------------ CLI

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Compress and verify Layered Human geometry assets.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def _add_common(p):
        p.add_argument("--preset", choices=sorted(PRESETS), default="high", help="Quality preset (default: high)")
        p.add_argument("--pos-bits", type=int, default=None, help="Override position quantization bits (14..16)")
        p.add_argument("--nrm-bits", type=int, default=None, help="Override octahedral normal bits (8..15)")
        p.add_argument("--zstd-level", type=int, default=None, help="Override Zstd compression level (1..19)")
        p.add_argument("--verify", action="store_true", help="Verify round-trip accuracy and decode speed")
        p.add_argument("--in-place", action="store_true", help="Allow overwriting the input file")

    p_npz = sub.add_parser("npz", help="Compress a single .npz model or color archive")
    p_npz.add_argument("src", type=Path); p_npz.add_argument("dst", type=Path)
    _add_common(p_npz)

    p_glb = sub.add_parser("glb", help="Compress a single .glb model to LHGB")
    p_glb.add_argument("src", type=Path); p_glb.add_argument("dst", type=Path)
    _add_common(p_glb)

    p_atl = sub.add_parser("atlas", help="Compress data/anatomy/ vertices.bin and indices.bin")
    p_atl.add_argument("src_dir", type=Path); p_atl.add_argument("dst_dir", type=Path)
    _add_common(p_atl)

    p_lib = sub.add_parser("library", help="Batch-compress models from data/local_model_library")
    p_lib.add_argument("src_lib", type=Path); p_lib.add_argument("dst_lib", type=Path)
    p_lib.add_argument("--models", default="", help="Comma-separated model IDs (default: all 40 release models)")
    p_lib.add_argument("--report", type=Path, default=None, help="Optional JSON report output path")
    _add_common(p_lib)

    p_hist = sub.add_parser("histology-audit", help="Audit data/histology/ PNG/JPG -> WebP savings (read-only)")
    p_hist.add_argument("src_dir", type=Path)
    p_hist.add_argument("--quality", type=int, default=92)

    args = ap.parse_args(argv)
    if args.cmd == "npz":
        res = compress_npz(args.src, args.dst, preset=args.preset, pos_bits=args.pos_bits,
                           nrm_bits=args.nrm_bits, zstd_level=args.zstd_level, in_place=args.in_place)
        if args.verify and PRESETS[args.preset].get("version", 1) == 1:     # v2 checks itself while encoding
            res["verify"] = verify_npz(args.src, args.dst)
        print(json.dumps(res, indent=2))
    elif args.cmd == "glb":
        res = compress_glb(args.src, args.dst, preset=args.preset, pos_bits=args.pos_bits,
                           nrm_bits=args.nrm_bits, zstd_level=args.zstd_level, in_place=args.in_place)
        if args.verify and PRESETS[args.preset].get("version", 1) == 1:
            res["verify"] = verify_glb(args.src, args.dst)
        print(json.dumps(res, indent=2))
    elif args.cmd == "atlas":
        res = compress_atlas(args.src_dir, args.dst_dir, preset=args.preset, pos_bits=args.pos_bits,
                             nrm_bits=args.nrm_bits, zstd_level=args.zstd_level, in_place=args.in_place)
        if args.verify:
            res["verify"] = verify_atlas(args.src_dir, args.dst_dir)
        print(json.dumps(res, indent=2))
    elif args.cmd == "library":
        models = [m.strip() for m in args.models.split(",") if m.strip()] or None
        res = compress_library(args.src_lib, args.dst_lib, models=models, preset=args.preset,
                               pos_bits=args.pos_bits, nrm_bits=args.nrm_bits,
                               zstd_level=args.zstd_level, verify=args.verify)
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps(res, indent=2))
    elif args.cmd == "histology-audit":
        res = audit_histology(args.src_dir, quality=args.quality)
        print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
