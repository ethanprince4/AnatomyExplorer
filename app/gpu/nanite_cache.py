"""Disk cache for NaniteDag (app/gpu/nanite_dag.py), stored beside cluster_cache and prepared_models.

* Where: ``<per-user cache folder>/nanite_dag/<key>/`` (never inside the install / data folder).
  ``ANATOMY_NANITE_CACHE`` overrides the folder; ``off`` / ``0`` disables it.
* Atomic write protocol: write every array to a temp sibling dir, write meta.json last,
  atomic rename into place; any failure falls back to building cleanly.
* Loads arrays memory-mapped (`mmap_mode="r"`) for near-instant subsequent opens.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import time
from pathlib import Path

import numpy as np

from app.viewer import prepared_cache as _prep
from . import cluster_cache as _cc
from . import nanite_dag as _dag

log = logging.getLogger("anatomy.gpu.nanite")

SHAPING_MODULES = ("app.gpu.nanite_dag", "app.gpu.nanite_cache")
_ARRAYS = ("verts", "block_part", "vcol", "part_vbase", "part_cbase", "clusters", "idx16", "idxhi", "nodes")
DEFAULT_CAP_GB = 6.0


def cache_root() -> Path | None:
    value = os.environ.get("ANATOMY_NANITE_CACHE", "").strip()
    if value.lower() in ("off", "0", "false", "none"):
        return None
    if value:
        return Path(value)
    base = _prep.cache_root()
    return None if base is None else base.parent / "nanite_dag"


def make_key(model) -> str | None:
    ident = _cc.prepared_identity(model)
    if ident is None:
        # Also support GLB models with a stable source_path + mtime + size (e.g. axillary_skin)
        src = getattr(model, "source_path", None) or getattr(model, "path", None)
        if src:
            try:
                st = os.stat(src)
                ident = hashlib.sha256(f"{os.path.abspath(src)}:{st.st_size}:{st.st_mtime_ns}".encode()).hexdigest()[:32]
            except OSError:
                return None
        else:
            return None
    try:
        code = _prep.code_id(SHAPING_MODULES)
        h = hashlib.sha256()
        h.update(f"{len(model.vertices)} {len(model.indices)} {len(model.parts)}\n".encode())
        for p in model.parts:
            h.update(f"{int(p.first)} {int(p.count)} {int(p.vertex_base)} {int(p.vertex_count)}\n".encode())
        shape = h.hexdigest()[:16]
    except Exception:
        return None
    payload = json.dumps({
        "prepared": ident,
        "v": _dag.DAG_VERSION,
        "code": code,
        "ct": _dag.CLUSTER_TRIS,
        "nc": _dag.NODE_CLUSTERS,
        "ml": _dag.MAX_LEVELS,
        "shape": shape,
    }, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:40]


def _prune(root: Path, cap_bytes: int) -> None:
    try:
        entries = []
        total = 0
        for d in root.iterdir():
            if not d.is_dir() or d.name.startswith("."):
                continue
            sz = sum(f.stat().st_size for f in d.iterdir() if f.is_file())
            total += sz
            entries.append((d.stat().st_mtime, sz, d))
        if total <= cap_bytes:
            return
        entries.sort()
        for _mt, sz, d in entries:
            if total <= cap_bytes:
                break
            shutil.rmtree(d, ignore_errors=True)
            total -= sz
    except Exception:
        pass


def load(model, key: str | None = None) -> _dag.NaniteDag | None:
    root = cache_root()
    if root is None:
        return None
    key = key or make_key(model)
    if key is None:
        return None
    folder = root / key
    meta_p = folder / "meta.json"
    if not meta_p.is_file():
        return None
    try:
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if meta.get("version") != _dag.DAG_VERSION or meta.get("key") != key:
            return None
        arrays = {}
        for name in _ARRAYS:
            fp = folder / f"{name}.npy"
            if not fp.is_file() or fp.stat().st_size != meta["files"].get(name):
                return None
            arrays[name] = np.load(fp, mmap_mode="r")
        try:
            os.utime(folder, None)
        except OSError:
            pass
        return _dag.NaniteDag(stats=dict(meta.get("stats") or {}, cache_hit=True), **arrays)
    except Exception as exc:
        log.debug("nanite_cache load miss (%s): %s", key, exc)
        return None


def save(dag: _dag.NaniteDag, key: str | None) -> bool:
    root = cache_root()
    if root is None or key is None:
        return False
    folder = root / key
    if (folder / "meta.json").is_file():
        return True
    try:
        root.mkdir(parents=True, exist_ok=True)
        tmp = root / f".tmp-{key}-{os.getpid()}-{int(time.time() * 1000)}"
        tmp.mkdir(parents=True, exist_ok=True)
        try:
            files = {}
            for name in _ARRAYS:
                arr = getattr(dag, name)
                fp = tmp / f"{name}.npy"
                np.save(fp, np.ascontiguousarray(arr))
                files[name] = fp.stat().st_size
            meta = {"version": _dag.DAG_VERSION, "key": key, "files": files, "stats": dag.stats}
            (tmp / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            try:
                tmp.rename(folder)
            except OSError:
                if (folder / "meta.json").is_file():
                    shutil.rmtree(tmp, ignore_errors=True)
                    return True
                shutil.rmtree(folder, ignore_errors=True)
                tmp.rename(folder)
        except Exception:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        cap_gb = float(os.environ.get("ANATOMY_NANITE_CACHE_GB", DEFAULT_CAP_GB))
        _prune(root, int(cap_gb * (1 << 30)))
        return True
    except Exception as exc:
        log.debug("nanite_cache save skipped (%s): %s", key, exc)
        return False


def load_or_build(model, threads: int | None = None) -> _dag.NaniteDag:
    key = make_key(model)
    dag = load(model, key)
    if dag is not None:
        return dag
    dag = _dag.build_dag(model, threads)
    save(dag, key)
    return dag
