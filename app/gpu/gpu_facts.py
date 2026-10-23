"""CPU-only hints from a device created by the GUI; never discover or create a GPU here.

The first-ever open without facts keeps the synchronous renderer path. Persisted
facts are speculative until the upload device confirms adapter identity and limits.
Only the per-user derived cache is written, even when model/page caches are redirected.
"""
from __future__ import annotations

import json
import os
import platform
import tempfile
import time
from pathlib import Path

VERSION = 1
MAX_AGE = 30 * 24 * 60 * 60
LIMITS = ("max-buffer-size", "max-storage-buffer-binding-size", "max-storage-buffers-per-shader-stage")
_current = None                         # plain data only; assigned atomically after device creation


def _path():
    from app.config import _user_base
    return Path(_user_base()) / "cache" / "gpu_facts.json"


def _selection():
    return [os.environ.get(k, "").strip().lower() for k in
            ("ANATOMY_WGPU_ADAPTER", "ANATOMY_WGPU_LIMITS", "ANATOMY_WGPU_APPLE7_BUFFER_MB")]


def limits_of(limits):
    """Validate the required limits; accept either wgpu spelling without guessing missing values."""
    result = {}
    for key in LIMITS:
        value = limits.get(key.replace("-", "_"), limits.get(key))
        if type(value) is not int or not (1 <= value <= (1 << 53)):
            raise ValueError(f"invalid device limit {key}")
        result[key] = value
    if min(result[k] for k in LIMITS[:2]) < 256 or result[LIMITS[2]] < 3:
        raise ValueError("device limits cannot hold geometry pages")
    return result


def signature(device):
    """Only read an already-created device. This function is called by device creation / GUI upload."""
    info = dict(device.adapter.info)
    identity = {k: str(info.get(k, "")) for k in
                ("vendor", "architecture", "device", "description", "backend_type", "adapter_type")}
    if not identity["device"] or not identity["backend_type"]:
        raise ValueError("adapter identity is missing")
    return {"adapter": identity, "limits": limits_of(device.limits)}


def publish(device):
    """Keep a plain snapshot and atomically persist it. All failures are nonfatal."""
    global _current
    temp = None
    try:
        facts = dict(signature(device), version=VERSION, created=time.time(),
                     platform=platform.platform(), selection=_selection())
        _current = facts
        path = _path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", prefix=".gpu-facts-", suffix=".tmp",
                                         dir=path.parent, delete=False) as fh:
            temp = Path(fh.name)
            json.dump(facts, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(temp, path)
    except Exception:
        pass
    finally:
        if temp is not None:
            try:
                temp.unlink(missing_ok=True)
            except OSError:
                pass


def read():
    """A recent compatible hint, or None. No Qt, wgpu import, device access or adapter enumeration."""
    try:
        facts = _current
        if facts is None:
            path = _path()
            if path.stat().st_size > 16 << 10:
                return None
            facts = json.loads(path.read_text(encoding="utf-8"))
        if (facts["version"] != VERSION or facts["selection"] != _selection()
                or facts["platform"] != platform.platform()
                or not 0 <= time.time() - facts["created"] <= MAX_AGE
                or not facts["adapter"]["device"] or not facts["adapter"]["backend_type"]):
            return None
        return dict(facts, limits=limits_of(facts["limits"]), adapter=dict(facts["adapter"]))
    except Exception:
        return None


def matches(facts, device):
    try:
        return signature(device) == {k: facts[k] for k in ("adapter", "limits")}
    except Exception:
        return False
