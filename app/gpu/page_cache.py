"""Store of GPU-ready geometry pages: what geometry.build_geometry hands to its sink, kept as plain files, so a later
open writes the files to the GPU instead of scanning, packing and reordering the model again.

* Where: ``<per-user cache folder>/gpu_pages/<key>/`` (beside ``prepared_models`` and ``clusters``, never next to the
  models). ``ANATOMY_PAGE_CACHE`` overrides the folder and ``=off`` disables the store; ``ANATOMY_PREPARED_CACHE=off``
  disables it too. ``ANATOMY_PAGE_CACHE_GB`` is the size cap (default 6); ``prune`` keeps the folder under it, least
  recently opened entries first.
* An entry: ``page<i>.npy`` (the page buffer, byte for byte what the sink received), ``tables.npz`` (the per-part
  tables of GpuGeometry, compressed without pickle), ``tables.json`` (the page records, the statistics and the other
  scalars) and ``meta.json`` (key, versions, request, resulting stage, byte sizes, sampled digests and full payload CRCs).
* Not stored: the draw-order keys (``gl_keys`` follow the parts' looks and materials, which are resolved at open time
  and are not part of any key; ``load`` computes them from the model in hand) and the cluster tables (``load`` takes
  the set from the cluster store and binds it to the stored layout with the functions build_geometry uses).
* Key: the cluster key of the model for cluster-ordered pages (cluster_cache.make_key: the prepared-model key, the
  cluster build and the model's layout), else the prepared-model key and the layout; ``PAGES_VERSION``; a hash of the
  source text of ``SHAPING_MODULES``; the page limit; the page count limit; the cluster-order flag; the compress
  request (not the stage: "auto" decides that while it builds, and meta.json records it). Limits, not a card name: any
  adapter with the same limits takes the same pages. A model without a prepared key, or an animated one, has no key.
* Quantised pages (stage 2) also depend on the error budget, which follows from the model's bounds and part matrices
  as they are when the pages are built. Those can move while a model is open, so the budget is not in the key (a
  different rounding would make every open miss): the entry records the budget and ``load`` accepts a stage-2 entry
  only when the model in hand gives exactly that budget again. ``bake`` replaces an entry whose budget no longer fits.
* Saved the way the other stores are, with prepared_cache's helpers: pages are written straight into their files
  (np.lib.format.open_memmap: no copy of a page sits in RAM), every file is flushed, meta.json goes last, then one
  rename; an entry an open accepts is never removed to be replaced; an entry is removed whole or left whole; what dead
  writers left is cleared before a save starts; nothing is written unless the volume keeps its free floor; a refused or failed key is remembered for the run.
* Anything that goes wrong reading or writing the store means "no pages" (None): the caller builds as before.
"""
from __future__ import annotations

import hashlib
import json
import math
import mmap
import os
import time
import zipfile
from pathlib import Path

import numpy as np

from app.load_control import LoadCancelled, checkpoint
from app.viewer import prepared_cache as _prep

from . import cluster_cache
from . import clusters as cl
from . import geometry as geo
from . import quant as _q

PAGES_VERSION = 2
DEFAULT_CAP_GB = 6.0
# modules whose source text shapes a page (the cluster or prepared key under it carries the hashes of the rest)
SHAPING_MODULES = ("app.gpu.page_cache", "app.gpu.geometry", "app.gpu.quant", "app.gpu.clusters")
CHUNK = 16 << 20                           # bytes per sink.write when a stored page is handed over
_TABLES = ("page_of", "vbase", "vcount", "stream_base", "const_tail", "anim_base", "ranges", "range_counts")
_QUANT_ARRAYS = ("blocks", "words", "err", "budget")


class _Refused(Exception):
    """The store will not take this entry (too little disk, larger than the cap)."""


# ---------------------------------------------------------------------------------------------------- location
def cache_root():
    value = os.environ.get("ANATOMY_PAGE_CACHE", "")
    if value.lower() in ("off", "0", "false", "none"):
        return None
    if value:
        return Path(value)
    base = _prep.cache_root()
    return None if base is None else base.parent / "gpu_pages"


def cap_bytes():
    try:
        return int(float(os.environ.get("ANATOMY_PAGE_CACHE_GB", DEFAULT_CAP_GB)) * (1 << 30))
    except ValueError:
        return int(DEFAULT_CAP_GB * (1 << 30))


# ---------------------------------------------------------------------------------------------------- key
def compress_request(compress):
    """The compress argument as build_geometry reads it: 0, 1, 2 or "auto"."""
    return "auto" if isinstance(compress, str) and compress == "auto" else (min(int(compress), 2) if compress else 0)


def make_key(model, page_bytes, max_pages=None, cluster_order=False, compress=False):
    """Hex key of the pages build_geometry makes for these arguments, or None when the model has no identity."""
    try:
        if getattr(model, "anim_vertices", None) is not None:
            return None
        if cluster_order:
            base, shape = cluster_cache.make_key(model), None          # the cluster key holds the layout already
        else:
            base, shape = cluster_cache.prepared_identity(model), cluster_cache.model_shape(model)
        if base is None:
            return None
        ident = {"v": PAGES_VERSION, "code": _prep.code_id(SHAPING_MODULES), "base": base, "shape": shape,
                 "ordered": bool(cluster_order), "page_bytes": int(page_bytes),
                 "max_pages": None if max_pages is None else int(max_pages), "compress": compress_request(compress),
                 "floats": geo.VERTEX_FLOATS}
        return hashlib.sha256(json.dumps(ident, sort_keys=True).encode()).hexdigest()[:40]
    except Exception:
        return None


# ---------------------------------------------------------------------------------------------------- writing
def _flush_page(handle):
    """Flush the whole mapping, including its NPY header, without one page-sized GIL hold.

    CPython 3.12's mmap.flush holds the GIL during the OS call. Aligned, bounded
    ranges and an explicit yield let the GUI run between calls; an individual OS
    call can still stall. The caller must fsync the file afterwards for durability.
    """
    mapping = handle._mmap
    step = max(1, CHUNK // mmap.ALLOCATIONGRANULARITY) * mmap.ALLOCATIONGRANULARITY
    for at in range(0, len(mapping), step):
        checkpoint()
        mapping.flush(at, min(step, len(mapping) - at))
        time.sleep(0.001)                  # Sleep(0) can immediately reacquire the GIL and starve Qt on Windows
    checkpoint()


class _FileSink:
    """A build_geometry sink whose buffers are the entry's page files, mapped for writing: what the build writes goes to
    the file through the system's file cache and no page is ever held as an array in RAM. Before a file is made the
    store's cap and the free-disk floor are asked."""

    def __init__(self, folder, root):
        self.folder, self.root = folder, root
        self.maps, self.paths, self.total = [], [], 0
        self.checksums = []

    def create(self, size, label=""):
        checkpoint()
        size = max(int(size), 4)
        if self.total + size + 128 * (len(self.paths) + 1) > cap_bytes():
            raise _Refused("larger than the cache size limit")
        if not _prep.disk_allows(self.root, size + 128):
            raise _Refused("too little free disk space")
        path = self.folder / f"{label or 'page' + str(len(self.paths))}.npy"
        handle = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8, shape=(size,))
        self.maps.append(handle)
        self.paths.append(path)
        self.total += size
        return handle

    def write(self, handle, offset, arr):
        checkpoint()                       # also hear cancellation within a single large page
        raw = np.ascontiguousarray(arr).view(np.uint8).reshape(-1)
        handle[offset:offset + raw.size] = raw

    def read(self, handle, offset=0, size=None):
        end = handle.size if size is None else offset + size
        return np.array(handle[offset:end])

    def finish(self):
        checkpoint()

    def destroy(self, handle):
        pass

    def finish_page(self, page):
        """Flush exactly once and release the writable mapping before the next page allocation."""
        handle = page.buffer
        checksum = cluster_cache.payload_crc32(handle)
        _flush_page(handle)
        self.checksums.append(checksum)
        page.buffer = None
        self.maps.pop()

    def unmap(self):
        """Let go of every mapping, including incomplete pages after failure/cancellation. The files close when the
        last reference goes, so the caller must hold none (Page.buffer). Only completed saves explicitly flush."""
        self.maps = []

    def sync(self):
        """Every page file on the disk before the call returns."""
        for path in self.paths:
            checkpoint()
            with open(path, "r+b") as fh:
                os.fsync(fh.fileno())


def _plain(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"{type(value).__name__} is not stored as JSON")


def _write_file(path, write):
    with open(path, "wb") as fh:
        write(fh)
        fh.flush()
        os.fsync(fh.fileno())


def _tables(geom, model):
    """(scalars for tables.json, arrays for tables.npz) of a built geometry; neither holds gl_keys or cluster tables."""
    pages = [{"index": int(p.index), "v0": int(p.v0), "v1": int(p.v1), "parts": [int(i) for i in p.parts],
              "offs": {k: int(v) for k, v in p.offs.items()}, "counts": {k: int(v) for k, v in p.counts.items()},
              "words": int(p.words), "nlogical": int(p.nlogical), "nwide": int(p.nwide)} for p in geom.pages]
    scalars = {"pages": pages, "stats": geom.stats, "page_bytes": int(geom.page_bytes), "compressed": bool(geom.compressed),
               "stage": int(geom.stage), "ordered": geom.clusters is not None, "parts": len(model.parts),
               "vertices": int(len(model.vertices)), "indices": int(len(model.indices)), "quant": None}
    flat = [(int(first), int(count)) for levels in geom.ranges for first, count in levels]
    arrays = {"page_of": np.asarray(geom.page_of), "vbase": np.asarray(geom.vbase), "vcount": np.asarray(geom.vcount),
              "stream_base": np.asarray(geom.stream_base), "const_tail": np.asarray(geom.const_tail),
              "anim_base": np.asarray(geom.anim_base), "ranges": np.array(flat, dtype=np.int64).reshape(-1, 2),
              "range_counts": np.array([len(levels) for levels in geom.ranges], dtype=np.int64)}
    if geom.quant is not None:
        scalars["quant"] = {k: v for k, v in geom.quant.items() if k not in _QUANT_ARRAYS}
        for name in _QUANT_ARRAYS:
            arrays["quant_" + name] = np.asarray(geom.quant[name])
    return scalars, arrays


def bake(model, page_bytes, max_pages=None, cluster_order=False, compress=False, progress=None, cluster_progress=None,
         cluster_cache_use=True, key=None):
    """Build the model's pages for these build_geometry arguments straight into the store. Returns the entry's meta.json
    (plus ``"fresh"``: True when this call wrote the entry, False when a good one was there already), or None when the
    store holds no entry afterwards: no key, the store is off, the entry was refused or the build failed. The reason is
    then remembered and the same key is not tried again in this run. Raises only what a progress callback raises (a
    cancelled load), which is not remembered."""
    root = cache_root()
    if root is None:
        return None
    if key is None:
        key = make_key(model, page_bytes, max_pages, cluster_order, compress)
    if not cluster_cache.valid_key(key) or _prep.refused(root, key):
        return None
    passed = []

    def passing(callback):
        if callback is None:
            return None

        def call(*args):
            try:
                return callback(*args)
            except BaseException as exc:
                passed.append(exc)
                raise
        return call

    final = root / key
    if final.exists():
        found = _open(final, key, model)
        if found is not None:
            return dict(found[0], fresh=False)
    try:
        root.mkdir(parents=True, exist_ok=True)
        _prep.clear_leftovers(root)         # what dead writers left must not be what makes the floor refuse this save
        claim = _prep.TempFolder(root, key)
    except OSError as exc:
        _prep.refuse(root, key, f"{type(exc).__name__}: {exc}")
        return None
    temp = claim.path
    sink = _FileSink(temp, root)
    try:
        outcome = _write(key, model, root, temp, final, sink, passed,
                         dict(progress=passing(progress), max_pages=max_pages, cluster_order=cluster_order,
                              cluster_progress=passing(cluster_progress), cluster_cache_use=cluster_cache_use,
                              compress=compress), page_bytes)
    finally:
        sink.unmap()
        claim.release()
    if isinstance(outcome, BaseException):
        raise outcome
    if isinstance(outcome, str):
        _prep.refuse(root, key, outcome)
        return None
    return outcome


def _write(key, model, root, temp, final, sink, passed, build, page_bytes):
    """The meta of the entry this call put in place, else the reason (text) the store holds none, else the exception a
    progress callback raised (without its traceback, whose frames would keep the page files mapped). Never raises."""
    started = time.perf_counter()

    def valid(folder):
        return _open(folder, key, model) is not None

    try:
        temp.mkdir()
        geom = geo.build_geometry(model, sink, page_bytes, **build)
        scalars, arrays = _tables(geom, model)
        if sink.maps or len(sink.checksums) != len(geom.pages):
            raise ValueError("unfinished page mapping")
        sink.sync()
        checkpoint()
        text = json.dumps(scalars, default=_plain, separators=(",", ":")).encode("utf-8")
        # Keep page files directly mappable. Only the small, repetitive table data is deflated.
        reserve = len(text) + sum(a.nbytes + 256 for a in arrays.values()) + 4096
        if not _prep.disk_allows(root, reserve):
            raise _Refused("too little free disk space")
        _write_file(temp / "tables.npz", lambda fh: np.savez_compressed(fh, allow_pickle=False, **arrays))
        _write_file(temp / "tables.json", lambda fh: fh.write(text))
        meta = {"version": PAGES_VERSION, "key": key, "code": _prep.code_id(SHAPING_MODULES), "created": time.time(),
                "prepared": cluster_cache.prepared_identity(model),
                "clusters": cluster_cache.make_key(model) if build["cluster_order"] else None,
                "page_bytes": int(page_bytes), "max_pages": None if build["max_pages"] is None else int(build["max_pages"]),
                "ordered": bool(build["cluster_order"]), "compress": compress_request(build["compress"]),
                "stage": int(geom.stage), "pages": len(geom.pages), "bytes": int(sink.total),
                "page_crc32": sink.checksums, "tables_sha256": hashlib.sha256(text).hexdigest(),
                "seconds": round(time.perf_counter() - started, 3)}
        _prep.write_meta(temp, meta)
        if sum(path.stat().st_size for path in temp.iterdir()) > cap_bytes():
            raise _Refused("larger than the cache size limit")
        checkpoint()
        if not _prep.commit(temp, final, valid):
            return "the entry could not be put in place"
        if temp.exists():                   # another writer's good entry was there first: it stays, this one is dropped
            found = _open(final, key, model)
            return "the entry could not be read back" if found is None else dict(found[0], fresh=False)
        prune(root, keep=key)
        return dict(meta, fresh=True)
    except _Refused as exc:
        return str(exc)
    except LoadCancelled as exc:
        return exc.with_traceback(None)     # cancellation is never a refused key
    except Exception as exc:
        if passed and exc is passed[-1]:
            passed.clear()
            return exc.with_traceback(None)
        return f"{type(exc).__name__}: {exc}"


def prune(root, keep=None, cap=None):
    """Remove least recently opened entries until the folder fits the cap (prepared_cache.prune_store)."""
    _prep.prune_store(root, cap_bytes() if cap is None else cap, keep)


# ---------------------------------------------------------------------------------------------------- reading
def _geo_ids(model):
    return [i for i, p in enumerate(model.parts) if p.vertex_count > 0 or p.count > 0]


def _budget_fits(model, quant, budget):
    """True when the model in hand gives the stage-2 error budget the stored pages were quantised with, bit for bit."""
    ids = _geo_ids(model)
    now, (wpp, dmin) = _q.budget_part_space(model, ids)
    want = np.zeros(len(model.parts), dtype=np.float64)
    for i in ids:
        want[i] = now[i]
    return (_q.qerr_pixels() == quant["pixels"] and wpp == quant["world_per_pixel"] and dmin == quant["min_distance"]
            and budget.dtype == np.float64 and np.array_equal(want, budget))


def _read_tables(path, n, stage):
    """Validate both ZIP lengths and embedded NPY headers before reading numeric payloads.

    The writer emits simple native numeric arrays with v1 headers. np.load on a
    compressed member would allocate the shape in the NPY header before checking
    that the ZIP member actually contains that much data.
    """
    shapes = {"page_of": ((n,), np.int32), "vbase": ((n,), np.int64), "vcount": ((n,), np.int64),
              "stream_base": ((n, len(geo.VARIABLE)), np.int64), "anim_base": ((n,), np.int64),
              "const_tail": ((n, geo.VERTEX_FLOATS - 6), np.float32), "range_counts": ((n,), np.int64)}
    if stage == 2:
        for name in _QUANT_ARRAYS:
            shapes["quant_" + name] = ((n,), np.int64 if name in ("blocks", "words") else np.float64)
    with zipfile.ZipFile(path) as archive:
        def read(name, shape, dtype):
            checkpoint()
            item = archive.getinfo(name + ".npy")
            size = math.prod(shape) * np.dtype(dtype).itemsize
            if item.compress_type not in (zipfile.ZIP_DEFLATED, zipfile.ZIP_STORED) or not size < item.file_size <= size + 256:
                raise ValueError("unexpected table size or encoding")
            with archive.open(item) as src:
                if np.lib.format.read_magic(src) != (1, 0):
                    raise ValueError("unexpected table format")
                dims, fortran, actual = np.lib.format.read_array_header_1_0(src, max_header_size=256)
                if dims != shape or actual != dtype or src.tell() + size != item.file_size:
                    raise ValueError("unexpected table layout")
                data = src.read(size + 1)
                if len(data) != size:
                    raise ValueError("truncated table")
                return np.frombuffer(data, dtype=dtype).copy().reshape(shape, order="F" if fortran else "C")

        names = {name + ".npy" for name in shapes} | {"ranges.npy"}
        if len(archive.infolist()) != len(names) or set(archive.namelist()) != names:
            raise ValueError("unexpected page tables")
        arrays = {name: read(name, *layout) for name, layout in shapes.items()}
        counts = arrays["range_counts"]
        if np.any(counts < 1) or np.any(counts > cl.LEVEL_COUNT):
            raise ValueError("invalid range counts")
        arrays["ranges"] = read("ranges", (int(counts.sum()), 2), np.int64)
        return arrays


def _open(folder, key, model):
    """(meta, scalars, arrays, [every page file memory mapped]) of the entry in ``folder`` when it is whole and fits the
    model in hand, else None. meta.json must name this key and version and list every file with the byte size and digest it has
    on disk; the tables must have the model's part count and array sizes; every page file must hold the bytes its record
    says, every byte with the checksum meta.json records (all pages checked together, cluster_cache.payload_crc32s); a
    stage-2 entry must have been quantised with the budget the model gives now."""
    maps, complete = [], False
    try:
        checkpoint()
        n = len(model.parts)
        meta = json.loads(cluster_cache._read_bounded(folder / "meta.json", (128 << 10) + 512 * n))
        if meta.get("version") != PAGES_VERSION or meta.get("key") != key:
            return None
        count = meta["pages"]
        if (type(count) is not int or count < 0 or count > n or len(meta["page_crc32"]) != count
                or len(meta["files"]) != count + 2 or meta["files"]["tables.npz"] > 16384 + 512 * n
                or (meta["max_pages"] is not None and count > meta["max_pages"])):
            return None
        if not _prep.files_match(folder, meta, ["tables.json", "tables.npz"] + [f"page{i}.npy" for i in range(count)]):
            return None
        checkpoint()
        content = cluster_cache._read_bounded(folder / "tables.json", 16384 + 2048 * n)
        if hashlib.sha256(content).hexdigest() != meta["tables_sha256"]:
            return None
        t = json.loads(content)
        if (t["stage"] not in (0, 1, 2) or t["stage"] != meta["stage"] or t["ordered"] != meta["ordered"]
                or t["compressed"] != (t["stage"] != 0) or t["page_bytes"] != meta["page_bytes"]
                or t["parts"] != n or t["vertices"] != len(model.vertices) or t["indices"] != len(model.indices)
                or len(t["pages"]) != count or (t["quant"] is not None) != (t["stage"] == 2)):
            return None
        a = _read_tables(folder / "tables.npz", n, t["stage"])
        if np.any(a["page_of"] < -1) or np.any(a["page_of"] >= count):
            return None
        if t["stage"] == 2 and not _budget_fits(model, t["quant"], a["quant_budget"]):
            return None
        for i, record in enumerate(t["pages"]):
            checkpoint()
            if (record["index"] != i or type(record["words"]) is not int or record["words"] * 4 > t["page_bytes"]
                    or any(k not in geo.SECTION_WORDS or type(v) is not int or v < 0 for k, v in record["counts"].items())
                    or geo.section_layout(record["counts"]) != (record["offs"], record["words"])):
                return None
            path = folder / f"page{i}.npy"
            size = record["words"] * 4
            if not size < meta["files"][path.name] <= size + 256:
                return None
            with path.open("rb") as stream:
                if np.lib.format.read_magic(stream) != (1, 0):
                    return None
            data = np.load(path, mmap_mode="r", allow_pickle=False, max_header_size=256)
            maps.append(data)
            if data.dtype != np.uint8 or data.shape != (size,) or data.offset + size != meta["files"][path.name]:
                return None
        if sum(data.nbytes for data in maps) != meta["bytes"]:
            return None
        if cluster_cache.payload_crc32s(maps) != meta["page_crc32"]:
            return None
        complete = True
        return meta, t, a, maps
    except LoadCancelled:
        raise
    except Exception:
        return None
    finally:
        if not complete:
            _close_maps(maps)


def _close_maps(maps):
    for data in maps:
        data._mmap.close()
    maps.clear()


def _file_stamps(folder, meta):
    """Cheap handoff guard; the worker already checked the store's digests. No page bytes read on the GUI."""
    stamps = {}
    for name in ["meta.json", *meta["files"]]:
        st = (folder / name).stat()
        stamps[name] = (st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino)
    return stamps


class PreparedPages:
    """One validated entry, owning only read-only page mappings and small tables. Never GPU objects."""

    def __init__(self, folder, key, found):
        self.folder, self.key, self.found = folder, key, found
        self.stamps = _file_stamps(folder, found[0])

    def matches(self, model, key):
        try:
            if self.found is None or key != self.key or self.folder.parent != cache_root():
                return False
            meta, t, a, _maps = self.found
            return (self.stamps == _file_stamps(self.folder, meta)
                    and (int(t["stage"]) < 2 or _budget_fits(model, t["quant"], a["quant_budget"])))
        except Exception:
            return False

    def close(self):
        if self.found is not None:
            _close_maps(self.found[3])
            self.found = None

    def __del__(self):
        self.close()


def _preread(maps):
    """Revisit the start of each mapping for upload. The CRC pass has already touched every byte."""
    prefix = min(CHUNK, mmap.ALLOCATIONGRANULARITY)
    scratch = np.empty(min(prefix, max((len(data) for data in maps), default=0)), np.uint8)
    for data in maps:
        checkpoint()
        count = min(prefix, len(data))
        np.copyto(scratch[:count], data[:count])
    checkpoint()


def prepare(model, page_bytes, max_pages=None, cluster_order=False, compress=False, key=None):
    """Worker-only open/bake, validation and bounded preread; same atomic/refusal protocol as synchronous loads."""
    root = cache_root()
    key = key or make_key(model, page_bytes, max_pages, cluster_order, compress)
    if root is None or not cluster_cache.valid_key(key):
        return None
    folder = root / key
    found = _open(folder, key, model)
    if found is None:
        def progress(_done, _total):
            checkpoint()
        if bake(model, page_bytes, max_pages, cluster_order, compress,
                progress=progress, cluster_progress=progress, key=key) is None:
            return None
        found = _open(folder, key, model)
    if found is None:
        return None
    try:
        _prep.mark_opened(folder)
        entry = PreparedPages(folder, key, found)
        _preread(found[3])
        if not entry.matches(model, key):
            entry.close()
            return None
        return entry
    except BaseException:
        _close_maps(found[3])
        raise


def load(model, sink, page_bytes, max_pages=None, cluster_order=False, compress=False, progress=None,
         cluster_progress=None, cluster_cache_use=True, key=None, prepared=None):
    """The GpuGeometry build_geometry would return for these arguments, with every page written to ``sink`` from the
    store, or None when the store has no entry that is whole and fits the model (the caller then builds).

    A cluster-ordered entry needs the model's cluster set, taken as build_geometry takes it (riding on the model, from
    the cluster store, or built); what that step raises (ClusterError, a cancel from ``cluster_progress``) is raised
    here too, as is what ``progress`` raises. Nothing else is raised."""
    root = cache_root()
    if root is None:
        return None
    if key is None:
        key = make_key(model, page_bytes, max_pages, cluster_order, compress)
    if not cluster_cache.valid_key(key):
        return None
    folder = root / key
    found = (prepared.found if prepared.matches(model, key) else None) if prepared is not None else _open(folder, key, model)
    if found is None:
        return None
    try:
        return _upload(model, sink, page_bytes, found, folder, progress, cluster_progress, cluster_cache_use)
    finally:
        if prepared is None:
            _close_maps(found[3])


def _upload(model, sink, page_bytes, found, folder, progress, cluster_progress, cluster_cache_use):
    meta, t, a, maps = found
    clusters0 = None
    if t["ordered"]:
        clusters0 = cluster_cache.get_clusters(model, None, progress=cluster_progress, use_cache=cluster_cache_use)
    try:
        ends = np.cumsum(a["range_counts"])
        flat = a["ranges"].tolist()
        ranges = [[(first, count) for first, count in flat[end - k:end]]
                  for end, k in zip(ends.tolist(), a["range_counts"].tolist())]
        quant = None
        if t["quant"] is not None:
            quant = dict(t["quant"], **{name: a["quant_" + name] for name in _QUANT_ARRAYS})
        clusters = order = None
        if clusters0 is not None:
            clusters = cl.bind_layout(clusters0, a["page_of"], ranges)
            if quant is not None:
                clusters = geo._inflate_bounds(clusters, quant["err"])
            order = geo.TriangleOrder(clusters)
        base, lods = geo.gl_order_keys(model)                       # draw order: from the looks the model has now
        gl_keys = [[base[p.id]] + list(lods.get(p.id, [])) for p in model.parts]
    except Exception:
        return None
    pages, passed = [], []
    try:
        for record, data in zip(t["pages"], maps):
            page = geo.Page(index=int(record["index"]), v0=int(record["v0"]), v1=int(record["v1"]),
                            parts=[int(i) for i in record["parts"]], offs=dict(record["offs"]),
                            counts=dict(record["counts"]), words=int(record["words"]),
                            nlogical=int(record["nlogical"]), nwide=int(record["nwide"]))
            page.buffer = sink.create(page.words * 4, f"page{page.index}")
            pages.append(page)
            for at in range(0, len(data), CHUNK):
                checkpoint()
                sink.write(page.buffer, at, data[at:at + CHUNK])
            if progress:
                try:
                    progress(len(pages), len(maps))
                except BaseException as exc:
                    passed.append(exc)
                    raise
        sink.finish()
    except Exception as exc:
        for page in pages:
            try:
                sink.destroy(page.buffer)
            except Exception:
                pass
        if isinstance(exc, LoadCancelled) or (passed and exc is passed[-1]):
            raise
        return None
    _prep.mark_opened(folder)                                         # read now: the last to be pruned (never raises)
    return geo.GpuGeometry(sink=sink, pages=pages, page_of=a["page_of"], vbase=a["vbase"], vcount=a["vcount"],
                           ranges=ranges, stream_base=a["stream_base"], const_tail=a["const_tail"], gl_keys=gl_keys,
                           stats=t["stats"], page_bytes=page_bytes, anim_base=a["anim_base"], clusters=clusters,
                           order=order, compressed=bool(t["compressed"]), stage=int(t["stage"]), quant=quant)
