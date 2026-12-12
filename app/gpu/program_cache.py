"""Bounded, exact-device reuse of immutable post/final GPU programs.

The device owns the cache, not a global map whose values keep devices alive.
Resetting the application's Gpu singleton therefore leaves old consumers valid
and a newly created device gets a separate generation. Eviction/clear only drop
references; callers and encoded commands retain the objects they still need.

ANATOMY_GPU_PROGRAM_CACHE=0 bypasses library reuse for A/B runs (the existing
per-instance dictionaries still avoid repeated creation within a pass).
No GPU work happens on import. Compilation is synchronous, single-flight per
descriptor, and runs outside the cache lock. This is reuse, not warmup.
"""
from __future__ import annotations

import os
import struct
import threading
from collections import Counter, OrderedDict
from concurrent.futures import Future
from dataclasses import dataclass
from time import perf_counter

PROGRAM_KEEP = 256
_ATTRIBUTE = "_anatomy_post_final_programs"
_attach_lock = threading.Lock()
_KINDS = frozenset(("shader_module", "bind_group_layout", "pipeline_layout", "render_pipeline"))


@dataclass(frozen=True, eq=False)
class Program:
    """A native object and its immutable descriptor/dependency identity.

    Identity equality is intentional: a re-created layout after eviction must
    not hit a pipeline made with an older layout, even with identical schemas.
    Keys retain dependency Programs (and their exact source/descriptor keys).
    """

    generation: object
    key: tuple
    value: object


def _snapshot(value, generation):
    """Copy descriptors, producing both a typed hashable key and native kwargs."""
    if isinstance(value, Program):
        if value.generation is not generation:
            raise ValueError("program belongs to a different device/cache generation")
        # Identity already pins the entire dependency, including its descriptor. Embedding
        # its key again would recursively rehash the layout and shader on every lookup.
        return ("program", value), value.value
    if isinstance(value, dict):
        if not all(isinstance(k, str) for k in value):
            raise TypeError("descriptor keys must be strings")
        parts = [(k, _snapshot(v, generation)) for k, v in sorted(value.items())]
        return ("dict", tuple((k, v[0]) for k, v in parts)), {k: v[1] for k, v in parts}
    if isinstance(value, (tuple, list)):
        parts = [_snapshot(v, generation) for v in value]
        return ("sequence", tuple(v[0] for v in parts)), [v[1] for v in parts]
    if value is None or isinstance(value, (str, bytes, bool, int)):
        return (type(value).__name__, value), value
    if isinstance(value, float):
        # Preserve signed zero and NaN payloads; Python's equality loses these.
        return ("float", struct.pack("!d", value)), value
    raise TypeError(f"unsupported program descriptor value: {type(value).__name__}")


class ProgramCache:
    """At most max_entries retained roots and max_entries outstanding creations.

    Dependency references travel with each root; only the four immutable kinds
    above are accepted. A clear during creation prevents stale publication but
    does not invalidate the result for the caller already waiting for it.
    """

    def __init__(self, device, max_entries=PROGRAM_KEEP, *, profile=False, enabled=True):
        if int(max_entries) < 1:
            raise ValueError("max_entries must be positive")
        self.device = device
        self.generation = object()
        self.max_entries = int(max_entries)
        self.profile = bool(profile)
        self.enabled = bool(enabled)
        self._condition = threading.Condition()
        self._entries = OrderedDict()
        self._pending = {}
        self._epoch = 0
        self._counts = Counter()
        self._create_seconds = Counter()

    def create(self, kind, **descriptor):
        if kind not in _KINDS:
            raise ValueError(f"not a shared immutable program kind: {kind}")
        frozen, native = _snapshot(descriptor, self.generation)
        key = (kind, frozen)
        if not self.enabled:
            return self._compile(kind, key, native)
        with self._condition:
            while True:
                found = self._entries.get(key)
                if found is not None:
                    self._entries.move_to_end(key)
                    self._counts["hits"] += 1
                    return found
                pending_key = (self._epoch, key)
                if pending_key in self._pending:
                    # Only a second caller needs a Future. The creator picks it up under
                    # this same lock when it publishes the result or exception.
                    pending = self._pending[pending_key]
                    if pending is None:
                        pending = self._pending[pending_key] = Future()
                    self._counts["waits"] += 1
                    break
                if len(self._pending) < self.max_entries:
                    pending = self._pending[pending_key] = None
                    self._counts["misses"] += 1
                    break
                self._condition.wait()  # releases lock; hits need not wait for compiles
        if pending is not None:
            return pending.result()

        try:
            result = self._compile(kind, key, native)
        except BaseException as exc:
            with self._condition:
                pending = self._pending.pop(pending_key)
                self._condition.notify_all()
            if pending is not None:
                pending.set_exception(exc)
            raise
        with self._condition:
            if pending_key[0] == self._epoch:
                self._entries[key] = result
                while len(self._entries) > self.max_entries:
                    self._entries.popitem(last=False)
                    self._counts["evictions"] += 1
            pending = self._pending.pop(pending_key)
            self._condition.notify_all()
        if pending is not None:
            pending.set_result(result)
        return result

    def _compile(self, kind, key, native):
        start = perf_counter() if self.profile else None
        try:
            value = getattr(self.device, "create_" + kind)(**native)
        except BaseException:
            with self._condition:
                self._counts["failures"] += 1
            raise
        elapsed = None if start is None else perf_counter() - start
        with self._condition:
            self._counts["create_" + kind] += 1
            if elapsed is not None:
                self._create_seconds[kind] += elapsed
        return Program(self.generation, key, value)

    def clear(self):
        """Forget retained programs without destroying objects held by consumers."""
        with self._condition:
            self._epoch += 1
            self._entries.clear()
            self._condition.notify_all()

    def statistics(self):
        with self._condition:
            return {"entries": len(self._entries), "pending": len(self._pending),
                    "max_entries": self.max_entries, "counts": dict(self._counts),
                    "create_seconds": dict(self._create_seconds) if self.profile else None}


def program_cache(device):
    """Get the exact device's library, or an uncached facade when sharing is off.

    Sample the switch when constructing an owner; existing owners keep their
    library. No global object retains a device or any of its program resources.
    """
    profile = os.environ.get("ANATOMY_GPU_PROGRAM_CACHE_PROFILE", "0") == "1"
    if os.environ.get("ANATOMY_GPU_PROGRAM_CACHE", "1") == "0":
        return ProgramCache(device, profile=profile, enabled=False)
    with _attach_lock:
        cache = getattr(device, _ATTRIBUTE, None)
        if cache is None:
            cache = ProgramCache(device, profile=profile)
            setattr(device, _ATTRIBUTE, cache)
        if not isinstance(cache, ProgramCache) or cache.device is not device:
            raise ValueError("program cache owner is not this device")
        return cache
