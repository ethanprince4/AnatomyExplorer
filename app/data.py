import json
import os
import struct
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .terminology import american_text, display_content

LHAV_MAGIC = b"LHAV1\x00\x00\x00"
LHAI_MAGIC = b"LHAI1\x00\x00\x00"
_LHAV_HDR = struct.Struct("<8sIBBHQ")             # 24 bytes
_LHAV_CHUNK = struct.Struct("<IIIIIIII")          # 32 bytes
_LHAI_HDR = struct.Struct("<8sIHHQ")              # 24 bytes
_LHAI_CHUNK = struct.Struct("<IIII")              # 16 bytes
_ATLAS_VDTYPE = np.dtype([("pos", "<f4", 3), ("nrm", "<f4", 3), ("obj", "<u2"), ("mat", "<u2")])
_ATLAS_RUN_DTYPE = np.dtype([("obj", "<u2"), ("pad", "<u2"), ("count", "<u4"), ("lo", "<f4", 3), ("span", "<f4", 3)])


def _parse_lhav(stream, total_size):
    raw = stream.read(total_size)
    if len(raw) != total_size or total_size < _LHAV_HDR.size:
        raise ValueError("vertices.bin is truncated or has an invalid compressed header")
    if stream.read(1):
        raise ValueError("vertices.bin grew while loading geometry")
    magic, n_verts, pos_bits, nrm_bits, n_chunks, flags = _LHAV_HDR.unpack_from(raw, 0)
    if magic != LHAV_MAGIC:
        raise ValueError("vertices.bin has an invalid compressed magic")
    if flags not in (0, 1):
        raise ValueError(f"vertices.bin has unsupported compression flags: {flags}")
    if flags == 0 and (not (8 <= pos_bits <= 16) or nrm_bits not in (8, 9, 10, 11, 12, 13, 14, 15)):
        raise ValueError("vertices.bin has unsupported quantization parameters")
    table_end = _LHAV_HDR.size + n_chunks * _LHAV_CHUNK.size
    if table_end > total_size:
        raise ValueError("vertices.bin has a truncated compressed chunk table")
    mv = memoryview(raw)
    chunks = []
    cursor = table_end
    v_cursor = 0
    for k in range(n_chunks):
        v_start, v_count, n_runs, meta_uncomp, meta_comp, pos_comp, nrm_comp, mat_comp = _LHAV_CHUNK.unpack_from(
            raw, _LHAV_HDR.size + k * _LHAV_CHUNK.size
        )
        if v_start != v_cursor or v_start + v_count > n_verts:
            raise ValueError("vertices.bin has invalid compressed chunk ranges")
        need = meta_comp + pos_comp + nrm_comp + mat_comp
        if cursor + need > total_size:
            raise ValueError("vertices.bin is truncated in compressed payload")
        m_buf = mv[cursor:cursor + meta_comp]; cursor += meta_comp
        p_buf = mv[cursor:cursor + pos_comp]; cursor += pos_comp
        n_buf = mv[cursor:cursor + nrm_comp]; cursor += nrm_comp
        t_buf = mv[cursor:cursor + mat_comp]; cursor += mat_comp
        chunks.append((v_start, v_count, n_runs, meta_uncomp, m_buf, p_buf, n_buf, t_buf))
        v_cursor += v_count
    if v_cursor != n_verts or cursor != total_size:
        raise ValueError("vertices.bin compressed payload size mismatch")
    return n_verts, pos_bits, nrm_bits, flags, chunks


def _parse_lhai(stream, total_size):
    raw = stream.read(total_size)
    if len(raw) != total_size or total_size < _LHAI_HDR.size:
        raise ValueError("indices.bin is truncated or has an invalid compressed header")
    if stream.read(1):
        raise ValueError("indices.bin grew while loading geometry")
    magic, n_indices, n_chunks, flags, _ = _LHAI_HDR.unpack_from(raw, 0)
    if magic != LHAI_MAGIC or flags != 0:
        raise ValueError("indices.bin has an invalid compressed header")
    if n_indices % 3:
        raise ValueError("indices.bin compressed index count is not a multiple of three")
    table_end = _LHAI_HDR.size + n_chunks * _LHAI_CHUNK.size
    if table_end > total_size:
        raise ValueError("indices.bin has a truncated compressed chunk table")
    mv = memoryview(raw)
    chunks = []
    cursor = table_end
    i_cursor = 0
    for k in range(n_chunks):
        i_start, i_count, nbytes, comp_size = _LHAI_CHUNK.unpack_from(raw, _LHAI_HDR.size + k * _LHAI_CHUNK.size)
        if i_start != i_cursor or i_start + i_count > n_indices or nbytes not in (1, 2, 3, 4):
            raise ValueError("indices.bin has invalid compressed chunk metadata")
        if cursor + comp_size > total_size:
            raise ValueError("indices.bin is truncated in compressed payload")
        chunks.append((i_start, i_count, nbytes, mv[cursor:cursor + comp_size]))
        cursor += comp_size
        i_cursor += i_count
    if i_cursor != n_indices or cursor != total_size:
        raise ValueError("indices.bin compressed payload size mismatch")
    return n_indices, chunks


def _decode_atlas_compressed(vf, vsize, v_comp, ix, isize, i_comp, expected_verts, expected_tris, tail_v, tail_i):
    from concurrent.futures import ThreadPoolExecutor
    from .gltf_data import (decode_oct_normals_into, decode_u16_cols_into,
                            decode_u32_deltas_into, zstd_decompress)

    tasks = []
    if v_comp:
        n_verts, pos_bits, nrm_bits, v_flags, v_chunks = _parse_lhav(vf, vsize)
        v_raw_bytes = n_verts * 28
    else:
        if vsize % 28:
            raise ValueError("vertices.bin is truncated or has an invalid vertex stride")
        v_raw_bytes = vsize
        v_chunks = None

    if i_comp:
        n_indices, i_chunks = _parse_lhai(ix, isize)
        i_raw_bytes = n_indices * 4
    else:
        if isize % 4:
            raise ValueError("indices.bin is truncated or has an invalid index stride")
        i_raw_bytes = isize
        i_chunks = None

    if v_raw_bytes + len(tail_v) != expected_verts * 28:
        raise ValueError("vertices.bin and findings do not match the anatomy vertex count")
    if i_raw_bytes + len(tail_i) != expected_tris * 12:
        raise ValueError("indices.bin and findings do not match the anatomy triangle count")

    if v_comp:
        vertices = np.empty(v_raw_bytes + len(tail_v), dtype=np.uint8)
        if tail_v:
            memoryview(vertices)[v_raw_bytes:] = tail_v
        v_struct = vertices[:v_raw_bytes].view(_ATLAS_VDTYPE)
        if v_flags == 1:
            for v_start, v_count, _, _, _, p_buf, _, _ in v_chunks:
                def _job_vraw(s=v_start, c=v_count, b=p_buf):
                    raw = zstd_decompress(b, max_output_size=c * 28)
                    if len(raw) != c * 28:
                        raise ValueError("vertices.bin lossless chunk size mismatch")
                    vertices[s * 28:(s + c) * 28] = np.frombuffer(raw, dtype=np.uint8)
                tasks.append(_job_vraw)
        else:
            inv_maxv = np.float32(1.0 / float((1 << pos_bits) - 1))
            nrm_bpe = 2 if nrm_bits <= 8 else 4
            for v_start, v_count, n_runs, meta_uncomp, m_buf, p_buf, n_buf, t_buf in v_chunks:
                def _job_v(s=v_start, c=v_count, nr=n_runs, mu=meta_uncomp, mb=m_buf, pb=p_buf, nb=n_buf, tb=t_buf):
                    meta_raw = zstd_decompress(mb, max_output_size=mu)
                    if len(meta_raw) != nr * _ATLAS_RUN_DTYPE.itemsize:
                        raise ValueError("vertices.bin run metadata size mismatch")
                    runs = np.frombuffer(meta_raw, dtype=_ATLAS_RUN_DTYPE)
                    if int(runs["count"].sum()) != c:
                        raise ValueError("vertices.bin run counts do not match chunk vertex count")
                    if len(runs) and not (np.isfinite(runs["lo"]).all() and np.isfinite(runs["span"]).all()):
                        raise ValueError("vertices.bin contains non-finite quantized bounds")
                    pos_raw = zstd_decompress(pb, max_output_size=c * 6)
                    q = np.empty((c, 3), dtype=np.uint16)
                    decode_u16_cols_into(pos_raw, c, 3, pos_bits, q)
                    pos_f32 = q.astype(np.float32)
                    del q
                    cur = 0
                    for rec in runs:
                        cnt = int(rec["count"])
                        sl = pos_f32[cur:cur + cnt]
                        sl *= rec["span"] * inv_maxv
                        sl += rec["lo"]
                        cur += cnt
                    dst = v_struct[s:s + c]
                    dst["pos"] = pos_f32
                    del pos_f32
                    dst["obj"] = np.repeat(runs["obj"], runs["count"])
                    nrm_raw = zstd_decompress(nb, max_output_size=c * nrm_bpe)
                    nrm_f32 = np.empty((c, 3), dtype=np.float32)
                    decode_oct_normals_into(nrm_raw, c, nrm_bits, nrm_f32)
                    dst["nrm"] = nrm_f32
                    del nrm_f32
                    mat_raw = zstd_decompress(tb, max_output_size=c * 2)
                    mat_u16 = np.empty(c, dtype=np.uint16)
                    decode_u16_cols_into(mat_raw, c, 1, 16, mat_u16)
                    dst["mat"] = mat_u16
                tasks.append(_job_v)
    else:
        vertices = _read_buffer(vf, vsize, tail_v)

    if i_comp:
        indices = np.empty(i_raw_bytes + len(tail_i), dtype=np.uint8)
        if tail_i:
            memoryview(indices)[i_raw_bytes:] = tail_i
        idx_i32 = indices[:i_raw_bytes].view(np.int32)
        for i_start, i_count, nbytes, c_buf in i_chunks:
            def _job_i(s=i_start, c=i_count, nb=nbytes, b=c_buf):
                raw = zstd_decompress(b, max_output_size=c * nb)
                sl = idx_i32[s:s + c]
                decode_u32_deltas_into(raw, c, nb, sl)
                if c and int(sl.min()) < 0:
                    raise ValueError("atlas index refers to a vertex outside the geometry buffer")
            tasks.append(_job_i)
    else:
        indices = _read_buffer(ix, isize, tail_i)

    workers = min(len(tasks), min(16, max(1, os.cpu_count() or 1)))
    if workers > 1 and (v_raw_bytes + i_raw_bytes) >= 1 << 20:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="atlas-z") as pool:
            for _ in pool.map(lambda fn: fn(), tasks):
                pass
    else:
        for fn in tasks:
            fn()
    return vertices, indices


def _display_record(record, strings):
    """Share repeated names and IDs within this atlas, never mutable containers."""
    row = display_content(record)
    for key, value in row.items():
        if isinstance(value, str):
            row[key] = strings.setdefault(value, value)
        elif key in ("children", "regions", "collections", "innervation") and isinstance(value, list):
            for i, text in enumerate(value):
                if isinstance(text, str):
                    value[i] = strings.setdefault(text, text)
    return row


def _read_buffer(stream, size, tail):
    """Read directly into the renderer's final contiguous array, including room for findings."""
    array = np.empty(size + len(tail), dtype=np.uint8)
    view = memoryview(array)
    offset = 0
    while offset < size:
        count = stream.readinto(view[offset:size])
        if not count:
            raise ValueError(f"{stream.name} was truncated while loading geometry")
        offset += count
    if stream.read(1):
        raise ValueError(f"{stream.name} grew while loading geometry")
    view[size:] = tail
    return array


class Dataset:
    """Loads the prebuilt anatomy dataset (see tools/build_dataset.py)."""

    def __init__(self, data_dir: Path):
        self.dir = data_dir
        from .config import FROZEN
        if FROZEN:
            # Fail visibly before loading an incomplete/mixed installation. The
            # large geometry hashes were verified at packaging time.
            from .dataset_identity import read_installed_metadata
            self._dataset_content_id, meta = read_installed_metadata(data_dir)
        else:
            meta = json.loads((data_dir / "anatomy.json").read_text(encoding="utf-8"))
        from .findings import attach as attach_findings
        self.findings = attach_findings(meta, data_dir)   # pathology meshes, if they have been built
        self.attribution = meta["attribution"]
        self.systems = meta["systems"]
        self.system_index = {s["key"]: i for i, s in enumerate(self.systems)}
        self.regions = meta["regions"]
        self.region_bit = {r["key"]: 1 << i for i, r in enumerate(self.regions)}
        self.materials = meta["materials"]
        self.structures = meta["structures"]
        self.tree_roots = meta["tree"]["roots"]
        self.nodes = meta["tree"]["nodes"]
        self.landmarks = meta["landmarks"]
        self.scene_bbox = np.array(meta["scene_bbox"], dtype=np.float64)
        self.counts = meta["counts"]
        del meta
        self._definitions = None
        self._startup_geometry = None
        from .extra_content import apply as apply_extra, load as load_extra
        self.extra_definitions = apply_extra(self, load_extra(data_dir.parent / "content"))   # hand-written gaps
        # Apply supplements against authored names before normalizing English
        # labels. Stable node/definition keys, URLs and Latin remain unchanged.
        self.systems = display_content(self.systems)
        self.regions = display_content(self.regions)
        # Replace one decoded row at a time instead of keeping two full trees alive.
        strings = {key: key for key in self.nodes}
        for records in (self.structures, self.landmarks):
            for i, row in enumerate(records):
                records[i] = _display_record(row, strings)
        for key, node in self.nodes.items():
            self.nodes[key] = _display_record(node, strings)
        del strings

        n = len(self.structures)
        self.n = n
        self.bbox_min = np.array([s["bbox"][0] for s in self.structures], dtype=np.float64)
        self.bbox_max = np.array([s["bbox"][1] for s in self.structures], dtype=np.float64)
        self.centroid = np.array([s["centroid"] for s in self.structures], dtype=np.float64)
        self.system_of = np.array([self.system_index[s["system"]] for s in self.structures], dtype=np.int32)
        self.region_mask = np.array(
            [sum(self.region_bit[r] for r in s["regions"]) for s in self.structures], dtype=np.int64)
        self.subsystems = []
        sub_ids = {}
        sub_of = np.full(n, -1, dtype=np.int32)
        for sid, s in enumerate(self.structures):
            if s["subsystem"]:
                key = (s["system"], s["subsystem"])
                if key not in sub_ids:
                    sub_ids[key] = len(self.subsystems)
                    self.subsystems.append(key)
                sub_of[sid] = sub_ids[key]
        order = {(s["key"], x["name"]): (i, j) for i, s in enumerate(self.systems) for j, x in enumerate(s["subsystems"])}
        remap = sorted(range(len(self.subsystems)), key=lambda k: order.get(self.subsystems[k], (99, 99)))
        # Reserve the final slot for NumPy's -1 (no subsystem), including an empty atlas.
        new_index = np.full(len(remap) + 1, -1, dtype=np.int32)
        new_index[remap] = np.arange(len(remap), dtype=np.int32)
        self.subsystems = [self.subsystems[k] for k in remap]
        sub_ids = {k: i for i, k in enumerate(self.subsystems)}
        self.subsystem_of = new_index[sub_of]
        self.subsystem_index = sub_ids
        self.subsystem_system = np.array([self.system_index[k[0]] for k in self.subsystems], dtype=np.int32)
        self.subsystems_by_system = [np.nonzero(self.subsystem_system == i)[0] for i in range(len(self.systems))]
        sub_defaults = {(s["key"], x["name"]): x["default_visible"] for s in self.systems for x in s["subsystems"]}
        self.subsystem_default = [sub_defaults.get(k, True) for k in self.subsystems]

        self.node_of_structure = {}
        self.parent_node = {}
        for nid, node in self.nodes.items():
            if "sid" in node:
                self.node_of_structure[node["sid"]] = nid
            for c in node["children"]:
                self.parent_node[c] = nid

        self.by_base = defaultdict(list)
        self.by_name = defaultdict(list)
        for s in self.structures:
            self.by_base[(s["base"], s["system"], s["role"])].append(s["id"])
            self.by_name[s["base"]].append(s["id"])

        self.attachments_on = defaultdict(list)
        self.attachments_of_muscle = defaultdict(list)
        for s in self.structures:
            if s["system"] == "attachments":
                if "on" in s:
                    self.attachments_on[s["on"]].append(s["id"])
                self.attachments_of_muscle[(s["base"], s["side"])].append(s["id"])

        self.landmarks_of = defaultdict(list)
        for i, lm in enumerate(self.landmarks):
            self.landmarks_of[lm["sid"]].append(i)

        self.muscles_by_nerve = defaultdict(list)
        for s in self.structures:
            for nerve in s.get("innervation", ()):
                self.muscles_by_nerve[nerve].append(s["id"])

    @property
    def definitions(self):
        if self._definitions is None:
            definitions = json.loads((self.dir / "definitions.json").read_text(encoding="utf-8"))
            if not isinstance(definitions, dict):
                raise ValueError("definitions.json must contain a dictionary")
            definitions.update(self.extra_definitions)
            for key, text in definitions.items():
                definitions[key] = american_text(text)
            self._definitions = definitions
        return self._definitions

    @contextmanager
    def prepare_for_display(self):
        """Overlap atlas I/O with native window construction only. Join before showing it."""
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="atlas-startup") as worker:
            future = self._startup_geometry = worker.submit(self._prepare_atlas)
            try:
                yield
                future.result()  # deliver failures to the existing startup dialog, before Qt paints
            except BaseException:
                self._startup_geometry = None
                raise

    def _prepare_atlas(self):
        # First selection should not have to parse the whole dictionary on the GUI thread.
        # A missing or malformed optional dictionary still permits opening the atlas.
        try:
            self.definitions
        except (OSError, ValueError):
            pass
        return self._read_geometry()

    def load_geometry(self):
        # A one-shot handoff, not a geometry cache. Later loads read fresh, independent buffers.
        if self._startup_geometry is not None:
            future, self._startup_geometry = self._startup_geometry, None
            return future.result()
        return self._read_geometry()

    def _read_geometry(self):
        with (self.dir / "vertices.bin").open("rb", buffering=0) as vf, (
                self.dir / "indices.bin").open("rb", buffering=0) as ix:
            v_head = vf.read(64)
            if v_head.startswith(b"version https://git-lfs.github.com/spec/v1"):
                raise ValueError("vertices.bin is a Git LFS pointer; download the dataset files before opening the atlas")
            vf.seek(0)
            i_head = ix.read(8)
            ix.seek(0)
            vsize = os.fstat(vf.fileno()).st_size
            isize = os.fstat(ix.fileno()).st_size
            v_comp = v_head.startswith(LHAV_MAGIC)
            i_comp = i_head.startswith(LHAI_MAGIC)
            if v_comp or i_comp:
                v, i = self.findings.geometry() if self.findings is not None else (b"", b"")
                vertices, indices = _decode_atlas_compressed(
                    vf, vsize, v_comp, ix, isize, i_comp,
                    int(self.counts["vertices"]), int(self.counts["triangles"]), v, i,
                )
            else:
                if vsize % 28:
                    raise ValueError("vertices.bin is truncated or has an invalid vertex stride")
                if isize % 4:
                    raise ValueError("indices.bin is truncated or has an invalid index stride")
                v, i = self.findings.geometry() if self.findings is not None else (b"", b"")
                if vsize + len(v) != int(self.counts["vertices"]) * 28:
                    raise ValueError("vertices.bin and findings do not match the anatomy vertex count")
                if isize + len(i) != int(self.counts["triangles"]) * 12:
                    raise ValueError("indices.bin and findings do not match the anatomy triangle count")
                vertices = _read_buffer(vf, vsize, v)
                indices = _read_buffer(ix, isize, i)
        if len(indices) and indices.view("<u4").max() >= len(vertices) // 28:
            raise ValueError("atlas index refers to a vertex outside the geometry buffer")
        return vertices, indices

    def node_structures(self, nid):
        out = []
        stack = [nid]
        while stack:
            node = self.nodes[stack.pop()]
            if "sid" in node:
                out.append(node["sid"])
            stack.extend(node["children"])
        return out

    def ancestors(self, nid):
        chain = []
        p = self.parent_node.get(nid)
        while p is not None:
            chain.append(p)
            p = self.parent_node.get(p)
        return list(reversed(chain))

    def bounds_of(self, sids):
        sids = list(sids)
        if not sids:
            return None
        return self.bbox_min[sids].min(axis=0), self.bbox_max[sids].max(axis=0)

    def counterpart(self, sid):
        s = self.structures[sid]
        return [x for x in self.by_base[(s["base"], s["system"], s["role"])] if x != sid]

    def structures_named(self, base):
        return list(self.by_name.get(american_text(base), ()))
