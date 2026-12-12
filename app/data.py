import json
import os
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .terminology import american_text, display_content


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
            if vf.read(64).startswith(b"version https://git-lfs.github.com/spec/v1"):
                raise ValueError("vertices.bin is a Git LFS pointer; download the dataset files before opening the atlas")
            vf.seek(0)
            vsize = os.fstat(vf.fileno()).st_size
            isize = os.fstat(ix.fileno()).st_size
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
