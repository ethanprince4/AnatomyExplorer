"""Prepared-model cache: the CPU arrays a library model needs after decode, build and lod.build, kept uncompressed.

Opening a big library model spends seconds inflating the .npz members, undoing the index delta coding, packing the
(V, 19) vertex array and clustering the coarser LOD levels. None of that changes between two opens of the same file, so
the result is stored once as plain .npy files and memory-mapped on the next open.
Large static GLBs also reuse packing and LOD, after the normal reader has validated and decoded the document.
Their key covers the actual decoded arrays, document, selected nodes, transforms and sidecar (static_glb_key).

* Where: ``<per-user cache folder>/prepared_models/<key>/`` (never next to the models, never under data/).
  ``ANATOMY_PREPARED_CACHE`` overrides the folder, ``ANATOMY_PREPARED_CACHE_GB`` the size cap (default 8), and
  ``ANATOMY_PREPARED_CACHE=off`` switches the cache off.
* Key: what the source file holds (its size and a digest of its zip directory: name, CRC-32 and size of every
  member; never its path or modified time, so a copied or moved file finds the same entry) + its companion files
  (``.npz`` the same way, the others by a hash of their bytes) + who opens it + retired groups + the LOD constants +
  ``FORMAT_VERSION`` + a hash of the source text of the modules that shape the arrays (``SHAPING_MODULES``), so an
  edit to one of them gives new entries without anyone remembering to bump the version.
* A save writes a temporary folder next to the final one: every array flushed to disk, then ``meta.json`` (which
  lists the byte size and a digest of every file, ``file_digest``) flushed last, then one rename. An open checks
  those sizes and digests, so a file of the right size whose written end never reached the disk is a miss, rebuilt
  on that open and replaced. An entry an open accepts is never removed to be replaced: the later writer drops its
  own temporary folder.
* An entry is removed whole or left whole (``remove_entry``): it is first renamed aside, which fails while any of
  its files is open or mapped; what was moved aside loses ``meta.json`` first.
* No save unless it leaves free the larger of ``MIN_FREE_BYTES`` and ``MIN_FREE_FRACTION`` of the volume. A key
  whose save was refused or failed is remembered until the program closes and not tried again on every open.
  Before the floor is asked, what writers that are gone left behind is removed (``clear_leftovers``); a writer is
  alive while it holds the lock beside its temporary folder (``TempFolder``).
* Anything that goes wrong (missing files, wrong sizes or shapes, a full disk, a locked file) means "no cache": the
  caller runs the normal path. Nothing here ever raises into the loader.

The helpers of the "identity" and "safe saving" sections are shared with the other stores (app/gpu/cluster_cache.py).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import marshal
import os
import shutil
import threading
import time
import uuid
import zipfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from ..load_control import LoadCancelled, checkpoint

FORMAT_VERSION = 2
VERTEX_FLOATS = 19                 # shared on-disk and viewer layout, without importing a model to open a cache
DEFAULT_CAP_GB = 8.0
MIN_FREE_BYTES = 10 << 30          # a save must leave free at least this much ...
MIN_FREE_FRACTION = 0.10           # ... and at least this share of the volume
HASH_LIMIT_BYTES = 64 << 20        # a companion that is not a zip is hashed whole up to this size
GLB_MIN_BYTES = 64 << 20           # avoid a separate store entry for small, fast-to-pack imports
TEMP_PREFIX = ".tmp-"              # every name under a store that is not an entry starts with this
ASIDE_PREFIX = ".tmp-gone-"        # an entry moved aside to be deleted: nobody's, removable at any time
LOCK_SUFFIX = ".lock"              # beside a writer's temporary folder: locked for as long as the writer lives
DIGEST_TAIL = 64 << 10             # file_digest: the last bytes of a file ...
DIGEST_BLOCK = 4 << 10             # ... and blocks of this size ...
DIGEST_SAMPLES = 16                # ... at this many places spread evenly over the rest
# Modules whose source text shapes the stored arrays: the store itself, the decode and normals, the mesh arrays and
# base colours, the vertex layout and packing, the detail levels.
SHAPING_MODULES = ("app.viewer.prepared_cache", "app.variants.local_runtime", "app.micro.geometry", "app.micro.base",
                   "app.viewer.model", "app.viewer.procedural", "app.viewer.lod")


class PreparedMismatch(Exception):
    """The cached arrays do not fit the model being built; the caller must rebuild normally."""


# ---------------------------------------------------------------------------------------------------- location
def cache_root():
    value = os.environ.get("ANATOMY_PREPARED_CACHE", "")
    if value.lower() in ("off", "0", "false", "none"):
        return None
    if value:
        return Path(value)
    try:
        from ..config import _user_base
        return Path(_user_base()) / "cache" / "prepared_models"
    except Exception:
        return None


def cap_bytes():
    try:
        return int(float(os.environ.get("ANATOMY_PREPARED_CACHE_GB", DEFAULT_CAP_GB)) * (1 << 30))
    except ValueError:
        return int(DEFAULT_CAP_GB * (1 << 30))


def _stat(path):
    try:
        st = os.stat(path)
        return [int(st.st_size), int(st.st_mtime_ns)]
    except OSError:
        return [-1, -1]


# ---------------------------------------------------------------------------------------------------- identity
def zip_directory_digest(path):
    """Digest of a zip's directory (name, CRC-32 and size of every member, in directory order), or None when the
    file is not a readable zip. Only the directory at the end of the file is read, never the members."""
    try:
        digest = hashlib.sha256()
        with zipfile.ZipFile(path) as archive:
            for info in archive.infolist():
                digest.update(f"{info.filename}\0{info.CRC:08x}\0{info.file_size}\n".encode("utf-8", "surrogateescape"))
        return digest.hexdigest()
    except Exception:
        return None


def _located(path):
    size, mtime = _stat(path)
    return ["stat", os.path.normcase(os.path.abspath(path)), size, mtime]


def source_identity(path):
    """What a model file contributes to a key: its size and zip-directory digest, wherever it lies. A file that is
    not a zip (it cannot be decoded either) keeps the old identity of path, size and modified time."""
    digest = zip_directory_digest(path)
    if digest is None:
        return _located(path)
    return ["zip", _stat(path)[0], digest]


def companion_identity(path):
    """Bind inline JSON directly, archives by directory and small companion files by their bytes."""
    if isinstance(path, dict):
        return ["inline", path]
    if str(path).lower().endswith((".npz", ".zip")):
        return source_identity(path)
    try:
        if os.stat(path).st_size > HASH_LIMIT_BYTES:
            return _located(path)
        digest = hashlib.sha256()
        with open(path, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                digest.update(block)
        return ["bytes", digest.hexdigest()]
    except OSError:
        return _located(path)


_code_ids = {}


def _module_bytes(name):
    """The source text of a module (line ends normalised); in a build that ships no source, its compiled code."""
    spec = importlib.util.find_spec(name)
    loader = spec.loader
    try:
        text = loader.get_source(name)
    except Exception:
        text = None
    if text is not None:
        return text.replace("\r\n", "\n").replace("\r", "\n").encode("utf-8")
    try:
        return marshal.dumps(loader.get_code(name))
    except Exception:
        return Path(spec.origin).read_bytes()


def code_id(modules):
    """Short hash of the code of ``modules``, worked out once per run. Raises when a module cannot be read."""
    modules = tuple(modules)
    found = _code_ids.get(modules)
    if found is None:
        digest = hashlib.sha256()
        for name in modules:
            data = _module_bytes(name)
            digest.update(f"{name}\0{len(data)}\0".encode())
            digest.update(data)
        found = _code_ids[modules] = digest.hexdigest()[:16]
    return found


def make_key(path, companions=(), retired=(), owner=None):
    """Hex key of a source file and everything else the prepared arrays depend on, or None.

    ``owner`` names the library model that opens the file (its hooks and guide can shape the parts); None for a file
    opened on its own, whose key then depends on nothing but what the files hold."""
    try:
        from . import lod
        ident = {
            "v": FORMAT_VERSION,
            "code": code_id(SHAPING_MODULES),
            "source": source_identity(path),
            "companions": sorted([str(role), *companion_identity(p)] for role, p in companions),
            "owner": owner,
            "retired": sorted(str(r) for r in retired),
            "lod": [lod.LEVELS, lod.MIN_TRIANGLES, lod.MIN_KEEP, lod.MIN_GAIN, lod._BITS, lod.REFERENCE_PIXELS],
            "layout": [VERTEX_FLOATS],
        }
        return hashlib.sha256(json.dumps(ident, sort_keys=True).encode()).hexdigest()[:40]
    except Exception:
        return None


def _hash_array(digest, array):
    """Bind the actual decoded values, including strided or externally supplied buffers."""
    digest.update(f"{array.dtype.str} {array.shape}\n".encode())
    for start in range(0, len(array), 256 * 1024):
        checkpoint()
        digest.update(np.ascontiguousarray(array[start:start + 256 * 1024]))


def static_glb_key(model, nodes, packed_bytes):
    """Identity of the GLB draw inputs, after file validation and node filtering on the CPU queue.

    A GLB may have external buffers. Hash the arrays we received from the reader, never another
    read of a path that could already have changed. Keep morphs, clips and optional portable
    LODs on their original paths. A document used directly outside prepare_model stays uncached.
    """
    try:
        entry = getattr(_local, "opening", None)
        if (packed_bytes < GLB_MIN_BYTES or getattr(entry, "kind", None) != "glb"
                or getattr(entry, "component", "main") != "main" or model.path.suffix.lower() != ".glb"
                or model.doc.animations or cache_root() is None):
            return None
        companions = getattr(getattr(entry, "descriptor", None), "companions", {})
        if not isinstance(companions, dict) or "lod" in companions:
            return None
        from . import lod
        doc = model.doc
        meshes = sorted({doc.nodes[i].mesh for i in nodes})
        if any(p.targets for i in meshes for p in doc.meshes[i].primitives):
            return None
        digest = hashlib.sha256()
        code = code_id((*SHAPING_MODULES, "app.viewer.gltf_loader", "app.gltf_data"))
        identity = ["glb", FORMAT_VERSION, code, VERTEX_FLOATS, np.__version__,
                    lod.LEVELS, lod.MIN_TRIANGLES, lod.MIN_KEEP, lod.MIN_GAIN, lod._BITS,
                    lod.REFERENCE_PIXELS, doc.json, model.sidecar, nodes]
        # Preserve JSON order: the first matching custom attribute may determine the fibre channel.
        digest.update(json.dumps(identity, separators=(",", ":")).encode())
        for i in nodes:
            _hash_array(digest, model.node_matrix(i))
        for i in meshes:
            for prim in doc.meshes[i].primitives:
                _hash_array(digest, prim.indices)
                for name, values in prim.attributes.items():
                    digest.update(json.dumps(name).encode())
                    _hash_array(digest, values)
        return digest.hexdigest()[:40]
    except LoadCancelled:
        raise
    except Exception:
        return None


# ---------------------------------------------------------------------------------------------------- safe saving
def write_array(path, array, lod_total=None):
    """One array as a plain .npy. Stream the LOD chunks instead of concatenating them in RAM."""
    with open(path, "wb") as fh:
        if lod_total is None:
            np.save(fh, array, allow_pickle=False)
        else:
            header = dict(descr=np.dtype(np.uint32).str, fortran_order=False, shape=(lod_total,))
            np.lib.format.write_array_header_1_0(fh, header)
            for level in array:
                fh.write(memoryview(np.ascontiguousarray(level)).cast("B"))
        fh.flush()
        os.fsync(fh.fileno())


def file_digest(path):
    """Short digest an open can afford on every file: the file's size, ``DIGEST_SAMPLES`` blocks of ``DIGEST_BLOCK``
    bytes spread evenly from its start, and its last ``DIGEST_TAIL`` bytes (a small file is hashed whole).

    It catches a file of the right size whose written end, or any stretch that covers one of the sampled blocks,
    never reached the disk and reads back as zeros. It does not catch damage that lies wholly between two samples
    (at most a sixteenth of the file in one piece), nor a lost stretch whose true content was zeros as well."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        size = os.fstat(fh.fileno()).st_size
        digest.update(b"%d\0" % size)
        body = size - DIGEST_TAIL
        if body <= DIGEST_SAMPLES * DIGEST_BLOCK:
            digest.update(fh.read())
        else:
            for i in range(DIGEST_SAMPLES):
                fh.seek(body * i // DIGEST_SAMPLES)
                digest.update(fh.read(DIGEST_BLOCK))
            fh.seek(body)
            digest.update(fh.read(DIGEST_TAIL))
    return digest.hexdigest()[:32]


def write_meta(folder, meta):
    """``meta.json``, written last and flushed: it adds the byte size and the digest (``file_digest``) of every file
    already in the folder."""
    names = sorted(f.name for f in folder.iterdir() if f.is_file() and f.name != "meta.json")
    files = {name: int((folder / name).stat().st_size) for name in names}
    digests = {name: file_digest(folder / name) for name in names}
    with open(folder / "meta.json", "w", encoding="utf-8") as fh:
        fh.write(json.dumps({**meta, "files": files, "digests": digests}))
        fh.flush()
        os.fsync(fh.fileno())


def files_match(folder, meta, required=(), *, check_mtimes=False):
    """True when ``meta`` lists every required file and every listed file has its recorded byte size and its recorded
    digest on disk. An entry whose ``meta.json`` holds no digests (written before they were recorded) does not match."""
    files, digests = meta.get("files"), meta.get("digests")
    if not isinstance(files, dict) or not isinstance(digests, dict) or any(name not in files for name in required):
        return False
    try:
        stamps = {}
        for name, size in files.items():
            if os.path.basename(name) != name:
                return False
            stat = os.stat(folder / name)
            if stat.st_size != int(size):
                return False
            if check_mtimes and _sampled(stat.st_size):
                stamps[name] = stat.st_mtime_ns
        if check_mtimes and meta.get("sampled_mtimes") != stamps:
            return False
        for name in files:
            if not digests.get(name) or digests[name] != file_digest(folder / name):
                return False
    except (OSError, TypeError, ValueError):
        return False
    return True


def _delete_folder(folder):
    """Delete a folder that is no entry (a temporary folder, or an entry already moved aside), ``meta.json`` first, so
    that what is left when the rest cannot go holds nothing an open could take. True when the folder is gone."""
    try:
        (folder / "meta.json").unlink()
    except FileNotFoundError:
        pass
    except OSError:
        return False
    shutil.rmtree(folder, ignore_errors=True)
    return not folder.exists()


def remove_entry(folder):
    """Remove an entry whole or leave it whole. The folder is first renamed to a ``.tmp-gone-`` name, which no open,
    no prune and no save takes for an entry; Windows refuses that rename while any file of the entry is open or mapped
    (in this or another process), and then nothing has been touched: the entry stays valid and the answer is False.
    Once moved aside the folder is deleted, ``meta.json`` first; what cannot be deleted at once is cleared by
    ``clear_leftovers`` before a later save. True when no entry is left under the name (also when there was none).
    A temporary folder (a ``.tmp-`` name) is deleted where it lies: True when it is gone."""
    folder = Path(folder)
    if folder.name.startswith(TEMP_PREFIX):
        return _delete_folder(folder)
    aside = folder.with_name(f"{ASIDE_PREFIX}{folder.name[:12]}-{uuid.uuid4().hex[:8]}")
    try:
        os.rename(folder, aside)
    except FileNotFoundError:
        return True
    except OSError:
        return False                       # still whole and readable: leave it alone
    _delete_folder(aside)
    return True


def prune_store(root, cap, keep=None):
    """Remove the least recently opened entries of a store (by the time of ``meta.json``; a folder without one goes
    first) until what is left fits ``cap`` bytes. ``keep`` names an entry that stays. An entry that cannot be removed
    (``remove_entry`` False: it is open somewhere) stays whole, counts as not freed, and the next one is tried.
    Temporary names are not entries and are not counted: ``clear_leftovers`` deals with them."""
    entries = []
    try:
        for folder in Path(root).iterdir():
            if folder.name.startswith(TEMP_PREFIX) or not folder.is_dir():
                continue
            try:
                stamp = (folder / "meta.json").stat().st_mtime
            except OSError:
                stamp = 0.0                # no meta: a broken entry, first to go
            entries.append((stamp, folder.name, folder, _folder_bytes(folder)))
        entries.sort(key=lambda e: e[:2])
        total = sum(e[3] for e in entries)
        for _stamp, name, folder, size in entries:
            if total <= cap:
                break
            if keep is not None and name == keep:
                continue
            if remove_entry(folder):
                total -= size
    except OSError:
        pass


# ---------------------------------------------------------------------------------------------------- temporary folders
def _lock(path, create=False):
    """An open descriptor that holds the exclusive lock on the file ``path`` (made first when ``create``), or None when
    another holder has the lock or the file cannot be opened. The lock belongs to the descriptor, so a second attempt in
    the same process fails like one from another process; the system drops it when the descriptor closes or the process
    ends, however it ends."""
    try:
        fd = os.open(path, os.O_RDWR | (os.O_CREAT if create else 0))
    except OSError:
        return None
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if not os.path.samestat(os.fstat(fd), os.stat(path)):      # deleted under us by a cleaner: not our lock
                raise OSError("the lock file was replaced")
        return fd
    except OSError:
        os.close(fd)
        return None


class TempFolder:
    """A writer's temporary folder ``.tmp-<key>-<process id>-<random>`` under a store (``path``; the writer makes it),
    with the lock that marks its writer as alive: ``<path>.lock`` beside it, locked before the folder exists and until
    ``release``. Raises OSError when no lock can be had."""

    def __init__(self, root, key):
        for _ in range(3):
            path = Path(root) / f"{TEMP_PREFIX}{str(key)[:12]}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
            lock_path = path.with_name(path.name + LOCK_SUFFIX)
            fd = _lock(lock_path, create=True)
            if fd is not None:
                self.path, self._lock_path, self._fd = path, lock_path, fd
                return
        raise OSError("no lock for a temporary folder")

    def release(self):
        """Delete the folder when it is still there (it was not renamed into place), then give the lock up. A folder
        that cannot be deleted now (a file of it still mapped) is from then on a leftover any later save clears."""
        if self.path.exists():
            remove_entry(self.path)
        fd, self._fd = self._fd, None
        if fd is not None:
            os.close(fd)
            try:
                os.unlink(self._lock_path)
            except OSError:
                pass


def _process_runs(pid):
    """False only when it is certain that no process has this id."""
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes
            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel.OpenProcess.restype = wintypes.HANDLE
            kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
            kernel.WaitForSingleObject.restype = wintypes.DWORD
            kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
            kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
            handle = kernel.OpenProcess(0x00100000 | 0x1000, False, pid)       # SYNCHRONIZE | QUERY_LIMITED_INFORMATION
            if not handle:
                return ctypes.get_last_error() != 87       # 87: no such process; anything else (no access): it runs
            try:
                return kernel.WaitForSingleObject(handle, 0) != 0              # 0: it has ended
            finally:
                kernel.CloseHandle(handle)
        except Exception:
            return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True
    return True


def _unlocked_writer_may_live(name):
    """For a temporary folder that has no lock file: True when a writer could still be filling it. That is only a writer
    of a version from before the lock (its name holds its process id, and that process still runs). In this process
    every live writer holds a lock, so a folder of ours without one is finished; a name without a process id (an entry
    moved aside, anything else) has no writer."""
    if name.startswith(ASIDE_PREFIX):
        return False
    try:
        pid = int(name.rsplit("-", 2)[1])
    except (IndexError, ValueError):
        return False
    return pid != os.getpid() and _process_runs(pid)


def clear_leftovers(root):
    """Remove from a store what writers that are gone left behind, so that it cannot be what makes the free-disk floor
    refuse a save: every save calls this before it asks the floor. Returns how many folders went.

    How a live writer is told from a dead one: a writer holds the system lock on ``<folder>.lock`` from before it makes
    its temporary folder until it has renamed or deleted it (``TempFolder``), and the system drops the lock when the
    process ends. So a temporary folder whose lock can be taken here has no writer and is removed; one whose lock is
    held, by another process or by another thread of this one, is never touched, whatever its age. A folder without a
    lock file is an entry moved aside by ``remove_entry`` (always removed), a finished writer's folder that could not
    be deleted then, or the folder of a version from before the lock, which is kept while its process still runs
    (``_unlocked_writer_may_live``). No age limit is used."""
    root, removed = Path(root), 0
    try:
        names = set(os.listdir(root))
    except OSError:
        return 0
    stems = {n[:-len(LOCK_SUFFIX)] if n.endswith(LOCK_SUFFIX) else n for n in names if n.startswith(TEMP_PREFIX)}
    for stem in sorted(stems):
        try:
            lock_path = root / (stem + LOCK_SUFFIX)
            if lock_path.name in names:
                fd = _lock(lock_path)
                if fd is None:
                    continue                           # its writer is alive (or the lock cannot be asked): not ours
                try:
                    if stem in names and _delete_folder(root / stem):
                        removed += 1
                finally:
                    os.close(fd)
                os.unlink(lock_path)
            elif not _unlocked_writer_may_live(stem) and _delete_folder(root / stem):
                removed += 1
        except OSError:
            pass
    return removed


def commit(temp, final, valid):
    """Rename a finished temporary folder into place. ``valid(folder)`` says whether an open would accept what is
    there. A valid entry stays as it is (the caller then drops its temporary folder); a broken one is removed first.
    True when ``final`` holds a good entry afterwards."""
    if final.exists():
        if valid(final):
            return True
        if not remove_entry(final):
            return False
    try:
        os.replace(temp, final)
    except OSError:
        return bool(valid(final))          # another writer got there first
    try:                                   # the rename itself, where the system can flush a folder
        fd = os.open(final.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass
    return True


def _disk_usage(folder):
    probe = Path(folder)
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    return shutil.disk_usage(probe)


def disk_allows(root, need):
    """True when writing ``need`` bytes under ``root`` leaves the volume its free floor."""
    try:
        usage = _disk_usage(root)
        return usage.free - int(need) >= max(MIN_FREE_BYTES, int(usage.total * MIN_FREE_FRACTION))
    except Exception:
        return False


_refused = {}                              # (store folder, key) -> why its save did not happen, for this run


def refuse(root, key, why):
    _refused[(str(root), key)] = str(why)


def refused(root, key):
    """Why the save of ``key`` was refused or failed earlier in this run, or None."""
    return _refused.get((str(root), key))


# ---------------------------------------------------------------------------------------------------- stub meshes
# All coordinates address the same immutable zero. Each stand-in still has its
# own shape and flags, even across parts supplied to custom hooks.
_ZERO = bytes(8)


def _stub_array(rows, dtype):
    return np.ndarray((rows, 3), dtype=dtype, buffer=_ZERO, strides=(0, 0))


class StubMesh:
    """Stands in for ``micro.geometry.Mesh`` when the real arrays are not needed: right shapes, no memory."""

    def __init__(self, vertex_count, triangle_count):
        self._arrays = (_stub_array(vertex_count, np.float32), _stub_array(vertex_count, np.float32),
                        _stub_array(triangle_count, np.int64))
        self.parts = []

    def arrays(self):
        return self._arrays


def stub_rows(metadata, manifest):
    """Decoded rows like ``decode_local_npz`` makes, but with zero-memory arrays of the recorded sizes."""
    from copy import deepcopy
    entries = metadata["parts"]
    if len(entries) != len(manifest):
        raise PreparedMismatch("part count changed")
    rows = []
    for i, (original, (nv, nf, coloured)) in enumerate(zip(entries, manifest)):
        checkpoint()
        if (type(nv) is not int or type(nf) is not int or not 0 <= nv < 1 << 32
                or not 0 <= nf < 1 << 32 or type(coloured) is not bool):
            raise PreparedMismatch("invalid part dimensions")
        row = deepcopy(original)
        row.setdefault("name", f"Part {i + 1}")
        verts = _stub_array(nv, np.float32)
        faces = _stub_array(nf, np.int64)
        colors = _stub_array(nv, np.float32) if coloured else None
        rows.append((row, verts, verts, faces, colors))
    return rows


# ---------------------------------------------------------------------------------------------------- loading
def _sampled(size):
    return size > DIGEST_TAIL + DIGEST_SAMPLES * DIGEST_BLOCK


def _sampled_mtimes(folder, names):
    """Also reject changes between digest samples when a derived array has been rewritten.
    Small arrays are already hashed in full. The LRU timestamp belongs only to meta.json.
    """
    stamps = {}
    for name in names:
        stat = (folder / name).stat()
        if _sampled(stat.st_size):
            stamps[name] = stat.st_mtime_ns
    return stamps


def _layout_digest(meta):
    """Cover the JSON layout as well as the on-disk array digests, including shared level offsets."""
    fields = ("key", "vertices", "floats", "indices", "decode", "warnings", "parts",
              "bounds_min", "bounds_max", "lod", "lod_total", "sampled_mtimes")
    return hashlib.sha256(json.dumps([meta[k] for k in fields], sort_keys=True).encode()).hexdigest()


def _map_array(folder, meta, name):
    # The manifest only admits NPY files. Skip np.load's separate archive
    # sniff, retaining NumPy's header size limit and object dtype rejection.
    array = np.lib.format.open_memmap(folder / name, mode="r")
    if array.offset + array.nbytes != meta["files"][name]:
        raise PreparedMismatch("array extent differs")
    return array


class Prepared:
    """One cache entry, opened: memory-mapped arrays plus the small metadata of the parts and LOD levels."""

    def __init__(self, folder, meta):
        self.folder = folder
        self.meta = meta
        self.manifest = [tuple(m) for m in meta["decode"]]
        self.decode_warnings = list(meta["warnings"])
        self.part_meta = meta["parts"]
        boxes = []
        for part in self.part_meta:
            checkpoint()
            if (not isinstance(part["name"], str)
                    or any(type(part[k]) is not int for k in ("id", "first", "count", "base", "n"))
                    or part["n"] <= 0 or part["count"] <= 0 or part["count"] % 3):
                raise PreparedMismatch("invalid part dimensions")
            radius = part["radius"]
            if type(radius) not in (float, int) or not np.isfinite(radius) or radius < 0:
                raise PreparedMismatch("invalid part bounds")
            boxes.append((part["min"], part["max"], part["centre"]))
        if boxes:
            bounds = np.asarray(boxes, dtype=np.float32)
            if (bounds.shape != (len(boxes), 3, 3) or not np.isfinite(bounds).all()
                    or (bounds[:, 0] > bounds[:, 1]).any()):
                raise PreparedMismatch("invalid part bounds")
        # These arrays are immutable. Copy-on-write would reserve commit for their entire
        # size on Windows, even if a page-cache hit never touches most of the vertices.
        self.vertices = _map_array(folder, meta, "vertices.npy")
        self.indices = _map_array(folder, meta, "indices.npy")
        if (meta["floats"] != VERTEX_FLOATS or self.vertices.shape != (meta["vertices"], VERTEX_FLOATS)
                or self.vertices.dtype != np.float32 or not self.vertices.flags.c_contiguous):
            raise PreparedMismatch("vertex array shape")
        if self.indices.shape != (meta["indices"],) or self.indices.dtype != np.uint32 or self.indices.size % 3:
            raise PreparedMismatch("index array shape")
        self.bounds = (np.array(meta["bounds_min"], dtype=np.float64), np.array(meta["bounds_max"], dtype=np.float64))
        if any(b.shape != (3,) or not np.isfinite(b).all() for b in self.bounds) or np.any(self.bounds[0] > self.bounds[1]):
            raise PreparedMismatch("model bounds")
        self.lod = self._load_lod(folder, meta)

    @staticmethod
    def _load_lod(folder, meta):
        from .lod import PartLod
        if not meta["lod"]:
            if meta["lod_total"] != 0:
                raise PreparedMismatch("unexpected lod array")
            return {}
        flat = _map_array(folder, meta, "lod.npy")
        if flat.shape != (meta["lod_total"],) or flat.dtype != np.uint32:
            raise PreparedMismatch("lod array shape")
        out, cursor = {}, 0
        counts = {p["id"]: p["count"] for p in meta["parts"]}
        for entry in meta["lod"]:
            checkpoint()
            pid = entry["id"]
            cells = np.array(entry["cells"], dtype=np.float64)
            if (type(pid) is not int or pid not in counts or pid in out
                    or cells.shape != (len(entry["levels"]),) or not cells.size
                    or not np.isfinite(cells).all() or cells[0] <= 0 or (cells[1:] < cells[:-1]).any()):
                raise PreparedMismatch("invalid lod part or cells")
            levels = []
            for offset, length, same_as in entry["levels"]:
                if any(type(x) is not int for x in (offset, length, same_as)):
                    raise PreparedMismatch("invalid lod range type")
                if same_as == -1:
                    if (offset != cursor or not 0 < length <= counts[pid] or length % 3
                            or offset + length > flat.size):
                        raise PreparedMismatch("invalid lod range")
                    cursor += length
                    view = flat[offset:cursor]
                elif offset == length == 0 and 0 <= same_as < len(levels):
                    view = levels[same_as]
                else:
                    raise PreparedMismatch("invalid shared lod range")
                levels.append(view)
            out[pid] = PartLod(cells, levels)
        if cursor != flat.size:
            raise PreparedMismatch("unused lod data")
        return out

    def validate_layout(self):
        """Check the metadata before using a cache hit to construct any viewer parts."""
        from .lod import LEVELS
        if (self.meta.get("layout_digest") != _layout_digest(self.meta)
                or any(len(level.indices) != LEVELS for level in self.lod.values())):
            raise PreparedMismatch("cached geometry layout differs")

    def part_geometry(self, k, name, vertex_count, index_count):
        """Recorded draw range and bounds of the k-th part added; checked against what the builder is adding."""
        if k >= len(self.part_meta):
            raise PreparedMismatch("more parts than recorded")
        m = self.part_meta[k]
        if m["name"] != name or m["n"] != vertex_count or m["count"] != index_count:
            raise PreparedMismatch(f"part {k} differs")
        return m


def mark_opened(folder):
    """Note that the entry in ``folder`` was opened now: the time of its ``meta.json``, by which ``prune_store`` takes
    the least recently opened first. Used by all three stores, after the entry was read and found good. Never raises:
    an entry that cannot be marked (a read-only store, a file another program holds) is as good as one that can."""
    try:
        os.utime(Path(folder) / "meta.json")
    except Exception:
        pass


def lookup(key, *, touch=True):
    """Builders defer the LRU update until the model actually accepts the entry in using()."""
    root = cache_root()
    if root is None or not key:
        return None
    prepared = _read_entry(root / key, key)
    if prepared is not None and touch:
        mark_opened(root / key)
    return prepared


# An entry can pass every check of _read_entry and still not fit what the file builds (a part of another size in its
# meta.json): the builder then raises while it takes the arrays. Such an entry is replaced once per run; if the entry
# of that key does not fit a second time, the key is opened without the store for the rest of the run.
_replaced = set()                          # (store folder, key): its entry did not fit and was to be replaced, this run
_unfit = set()                             # (store folder, key): opened without the store for the rest of this run


def unfit(key):
    """Is ``key`` opened without the store for the rest of this run (its entry did not fit and could not be replaced)."""
    root = cache_root()
    return root is not None and (str(root), key) in _unfit


def may_replace(key):
    """The entry of ``key`` was opened and did not fit. True when no entry of this key was replaced in this run yet:
    the caller opens the file again under the same key without the entry and then calls ``drop_unfit``. False once one
    was (the fresh entry does not fit either, or the first could not be removed): the key is then ``unfit``, so this
    never loops."""
    root = cache_root()
    if root is None or not key:
        return False
    mark = (str(root), key)
    if mark in _replaced or mark in _unfit:
        _unfit.add(mark)
        return False
    return True


def drop_unfit(key):
    """Remove the entry of ``key`` that did not fit, so that the save of the model just opened puts a fresh one in its
    place (a save never replaces an entry that reads as good), and remember that this key had its one replacement.
    The arrays of the failed open may still be mapped by what that open left in cycles, so a refused removal is tried
    once more after a collection. False when the entry is still there: the key is then ``unfit``."""
    root = cache_root()
    if root is None or not key:
        return False
    folder = root / key
    _replaced.add((str(root), key))
    gone = remove_entry(folder)
    if not gone:
        import gc
        gc.collect()
        gone = remove_entry(folder)
    if not gone:
        _unfit.add((str(root), key))
    return gone


def _read_entry(folder, key):
    """The entry in ``folder`` opened, or None: its meta.json must name this key and version and list every file
    with the byte size and the digest it has on disk, and the arrays must have the recorded shapes. An entry written
    before the sizes or the digests were recorded is not accepted."""
    try:
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        if meta.get("version") != FORMAT_VERSION or meta.get("key") != key:
            return None
        required = ["vertices.npy", "indices.npy"] + (["lod.npy"] if meta["lod"] else [])
        if set(meta["files"]) != set(required) or not files_match(folder, meta, required, check_mtimes=True):
            return None
        return Prepared(folder, meta)
    except LoadCancelled:
        raise
    except Exception:
        return None


# builders ask the active entry (thread-local: loads run on worker threads) for the arrays
_local = threading.local()


@contextmanager
def opening(entry):
    """Expose the current queue request to the GLB builder, including its resolved companions."""
    previous = getattr(_local, "opening", None)
    _local.opening = entry
    try:
        yield
    finally:
        _local.opening = previous


@contextmanager
def using(prepared):
    if prepared is not None:
        prepared.validate_layout()
    previous = getattr(_local, "active", None)
    _local.active = prepared
    try:
        yield prepared
        if prepared is not None:
            mark_opened(prepared.folder)
    finally:
        _local.active = previous


def active():
    return getattr(_local, "active", None)


# ---------------------------------------------------------------------------------------------------- saving
_inflight = set()
_inflight_lock = threading.Lock()
_threads = []


def eligible(model):
    """Static, array-backed library models only (animated models keep their per-part source arrays)."""
    try:
        return (getattr(model, "_prepared_plan", None) is not None and model.vertices is not None
                and model.anim_vertices is None and getattr(model, "animation", None) is None
                and model.lod is not None and model.vertices.ndim == 2 and model.vertices.dtype == np.float32
                and model.indices.dtype == np.uint32 and model.indices.ndim == 1
                and len(model._geom_log) == len(model.parts))
    except Exception:
        return False


def _part_entries(model):
    out = []
    for p, (first, count, base, n, lo, hi, centre, radius) in zip(model.parts, model._geom_log):
        out.append({"name": p.name, "id": int(p.id), "first": int(first), "count": int(count), "base": int(base),
                    "n": int(n), "min": [float(x) for x in lo], "max": [float(x) for x in hi],
                    "centre": [float(x) for x in centre], "radius": float(radius)})
    return out


def _lod_entries(model):
    flat, entries, offset = [], [], 0
    for pid, part_lod in model.lod.items():
        seen, levels = {}, []
        for level in part_lod.indices:
            level = np.asarray(level)
            if level.dtype != np.uint32 or level.ndim != 1:
                raise ValueError("unexpected LOD level layout")
            same = seen.get(id(level), -1)
            if same >= 0:
                levels.append([0, 0, same])
                continue
            seen[id(level)] = len(levels)
            levels.append([offset, int(level.size), -1])
            flat.append(level)
            offset += int(level.size)
        entries.append({"id": int(pid), "cells": [float(c) for c in part_lod.cells], "levels": levels})
    return flat, entries, offset


def _folder_bytes(folder):
    total = 0
    try:
        for f in folder.iterdir():
            try:
                total += f.stat().st_size
            except OSError:
                pass
    except OSError:
        pass
    return total


def prune(root, keep=None, cap=None):
    """Remove least recently used entries until the folder fits the cap (``prune_store``)."""
    prune_store(root, cap_bytes() if cap is None else cap, keep)


def _save(model, plan):
    """Write the entry of ``plan["key"]``. A save that is refused or fails is remembered for this run (see
    ``refused``) and not tried again; the model is open either way."""
    root = cache_root()
    key = plan["key"]
    if root is None or refused(root, key):
        return False
    try:
        why = _write(model, plan, root, key)
    except Exception as exc:
        why = f"{type(exc).__name__}: {exc}"
    if why:
        refuse(root, key, why)
    return not why


def _write(model, plan, root, key):
    """None when the store holds a good entry for ``key`` afterwards, else the reason it does not."""
    final = root / key

    def valid(folder):
        return _read_entry(folder, key) is not None

    if final.exists() and valid(final):
        return None                     # another writer finished first: its entry stays
    clear_leftovers(root)               # what dead writers left must not be what makes the floor refuse this save
    bytes_needed = int(model.vertices.nbytes + model.indices.nbytes)
    flat, lod_entries, lod_total = _lod_entries(model)
    bytes_needed += 4 * lod_total
    if bytes_needed > cap_bytes():
        return "larger than the cache size limit"
    if not disk_allows(root, bytes_needed):
        return "too little free disk space"
    root.mkdir(parents=True, exist_ok=True)
    claim = TempFolder(root, key)
    temp = claim.path
    try:
        temp.mkdir()
        write_array(temp / "vertices.npy", model.vertices)
        write_array(temp / "indices.npy", model.indices)
        if flat:
            write_array(temp / "lod.npy", flat, lod_total)
        meta = {"version": FORMAT_VERSION, "key": key, "code": code_id(SHAPING_MODULES), "created": time.time(),
                "source": plan["source"],
                "vertices": int(model.vertices.shape[0]), "floats": int(model.vertices.shape[1]),
                "indices": int(model.indices.size), "decode": [list(m) for m in plan["decode"]],
                "warnings": plan["warnings"], "parts": _part_entries(model),
                "bounds_min": [float(x) for x in model._finish_bounds[0]],
                "bounds_max": [float(x) for x in model._finish_bounds[1]],
                "lod": lod_entries, "lod_total": int(lod_total)}
        meta["sampled_mtimes"] = _sampled_mtimes(temp, [p.name for p in temp.iterdir()])
        meta["layout_digest"] = _layout_digest(meta)
        write_meta(temp, meta)
        if not commit(temp, final, valid):
            return "the entry could not be put in place"
        prune(root, keep=key)
        return None
    finally:
        claim.release()


def save_async(model):
    """Store a freshly prepared model's arrays in the background. Silent on any failure."""
    try:
        root = cache_root()
        if not eligible(model) or root is None:
            return
        plan = model._prepared_plan
        if refused(root, plan["key"]):
            return
        with _inflight_lock:
            if plan["key"] in _inflight:
                return
            _inflight.add(plan["key"])

        def run():
            try:
                _save(model, plan)
            except Exception:
                pass
            finally:
                with _inflight_lock:
                    _inflight.discard(plan["key"])

        thread = threading.Thread(target=run, name="prepared-cache-save", daemon=True)
        _threads.append(thread)
        thread.start()
    except Exception:
        pass


def wait_for_saves(timeout=600.0):
    """Block until background saves finish (tests, benchmarks, and a clean shutdown)."""
    deadline = time.time() + timeout
    for thread in list(_threads):
        thread.join(max(0.0, deadline - time.time()))
    _threads[:] = [t for t in _threads if t.is_alive()]
