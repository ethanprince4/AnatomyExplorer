"""Read-only, serialized CPU loading and bounded result handoff.

One worker owns at most one model. It waits for the GUI to take its result before
starting the next request; pending requests hold metadata, never geometry. No
worker accesses a widget, QObject, OpenGL context, or the shared model registry.
"""
from collections import deque
from copy import deepcopy
from dataclasses import dataclass, field
from threading import Condition, Thread
from time import perf_counter

from ..load_control import LoadCancelled, LoadToken, checkpoint, load_scope


class ModelCacheUnavailable(RuntimeError):
    pass


def load_cached_procedural(entry):
    """Use the existing readers without editing toolkit bytes/cache digests.

Ordinary stale/missing caches now fail instead of running arbitrary builders
inside an interactive load. Explicit build tools retain their existing behavior.
Protected/custom frozen readers keep their own verification and decoding rules.
"""
    from ..micro.base import MicroModel
    from ..micro.anim import AnimatedModel, load_anim
    from ..micro.cache import load_parts, source_digest
    # The recovered frozen-reader helper is not a current-main dependency.
    # Its absence must not break an ordinary read-only cache request. A shipped
    # helper, when present, keeps its own strict protected-payload checks.
    from importlib import import_module
    try:
        protection = import_module("app.micro.protection")
    except ModuleNotFoundError as exc:
        if exc.name != "app.micro.protection":
            raise
        frozen_parts = lambda _model: None
    else:
        frozen_parts = protection.frozen_parts
    from .procedural import ProceduralModel

    source = entry.micro
    # Do not copy a previous synchronous caller's potentially huge cached arrays.
    # deepcopy rebinds bound methods and the frozen Jejunum reader's partial to
    # the private instance, unlike a shallow copy of that reader.
    memo = {id(value): None for name in ('_parts', '_colors')
            if (value := getattr(source, name, None)) is not None}
    micro = deepcopy(source, memo)
    micro._parts = None
    checkpoint()
    ordinary = ('parts' not in vars(source)
                and type(source).parts in (MicroModel.parts, AnimatedModel.parts))
    if ordinary:
        parts = frozen_parts(micro)
        checkpoint()
        if parts is None:
            digest = source_digest(micro)
            checkpoint()
            parts = load_parts(micro.id, digest)
            checkpoint()
            if parts is not None and isinstance(micro, AnimatedModel):
                if not load_anim(micro.id, parts, digest):
                    parts = None
                checkpoint()
            if not parts:
                raise ModelCacheUnavailable(
                    f'{entry.name}: its prebuilt model cache is missing, damaged or out of date. '
                    'Prepare the cache with the model build tool, then reopen this model.')
        micro._parts = parts
    else:
        # The catalogue's two model-owned frozen readers perform their own
        # hash/encoding/camera/color checks and do not use ordinary rebuilds.
        # New custom reader types must obey this read-only contract too.
        parts = micro.parts()
        checkpoint()
    model = ProceduralModel(micro, parts=parts)
    checkpoint()
    # Geometry and animation were copied into viewer-owned buffers. These source
    # meshes are needed only during conversion, not by playback/labels/picking.
    model._part_sources = []
    micro._parts = None
    if hasattr(micro, '_colors'):
        micro._colors = None
    return model


def prepare_model(entry, token):
    model = None
    try:
        with load_scope(token):
            from .prepared_cache import opening, save_async
            with opening(entry):
                model = _prepare_model(entry, token)
            checkpoint()
            from .model import ViewerModel
            if isinstance(model, ViewerModel) and model.lod is None:
                from .lod import build
                model.lod = build(model, checkpoint)
            # A library file leaves its prepared arrays behind for the next open (background, silent).
            checkpoint()
            save_async(model)
            # CPU-only clusters, page bake/validation and bounded preread belong to this worker too.
            from ..gpu.prep import ensure_clusters, ensure_pages
            ensure_clusters(model)
            ensure_pages(model)
            return model
    except BaseException:
        # Include cancellation in load_scope's exit check, after ensure_pages returned.
        if model is not None:
            from ..gpu.prep import discard_pages
            discard_pages(model)
        raise


_label_support_warmed = False


def warm_label_support():
    """Import what label placement needs (scipy.ndimage), once per process.

    The first import takes a few hundred milliseconds and nothing in reading, preparing or drawing a model needs it. The
    load thread calls this after it has handed a model over, while the GUI thread uploads that model, so the first
    label pass finds the module imported, or waits only for the rest of the import, and no open waits for it.
    """
    global _label_support_warmed
    if _label_support_warmed:
        return
    _label_support_warmed = True
    try:
        from scipy.ndimage import distance_transform_edt  # noqa: F401
    except Exception:
        pass  # the label pass imports it itself and reports its own failure there; the load thread must live on


def _prepare_model(entry, token):
    from ..variants.catalog import DeferredVariantEntry, VariantPreferenceCommit
    if isinstance(entry, (DeferredVariantEntry, VariantPreferenceCommit)):
        return entry.prepare_cpu(token)
    from ..variants.anatomy_runtime_adapters import VariantEntry
    if isinstance(entry, VariantEntry):
        return entry.prepare_cpu(token)
    from .catalog import ProceduralEntry
    if isinstance(entry, ProceduralEntry):
        return load_cached_procedural(entry)
    return entry.load()


@dataclass
class LoadRequest:
    key: str
    serial: int
    entry: object
    token: LoadToken = field(default_factory=LoadToken)


@dataclass
class LoadResult:
    key: str
    serial: int
    model: object = None
    seconds: float = 0.0
    error: str = ''


class ModelLoadQueue:
    """Thread-safe CPU service. Cancellation/reopen uses serial identities.

Close is non-blocking. A read already in a native operation finishes that
operation, reaches a checkpoint, discards its arrays and exits. The daemon has
no Qt objects or source writes. Derived page writes use the cache's atomic protocol.
"""
    def __init__(self, prepare=prepare_model):
        self._prepare = prepare
        self._condition = Condition()
        self._pending = {}
        self._waiting = deque()
        self._active = None
        self._result = None
        self._serial = 0
        self._closed = False
        self._thread = None

    @property
    def pending(self):
        with self._condition:
            return bool(self._pending)

    def request(self, key, entry):
        with self._condition:
            if self._closed:
                raise RuntimeError('Model loader is closed')
            existing = self._pending.get(key)
            if existing is not None:
                return existing.serial
            self._serial += 1
            request = LoadRequest(key, self._serial, entry)
            self._pending[key] = request
            self._waiting.append(request)
            if self._thread is None:
                self._thread = Thread(target=self._run, name='model-load', daemon=True)
                try:
                    self._thread.start()
                except Exception:
                    self._thread = None
                    self._waiting.remove(request)
                    del self._pending[key]
                    raise
            self._condition.notify_all()
            return request.serial

    def cancel(self, key):
        with self._condition:
            request = self._pending.pop(key, None)
            if request is None:
                return
            request.token.cancel()
            # Remove queued metadata immediately, including callbacks on entries.
            self._waiting = deque(r for r in self._waiting if r is not request)
            if self._result is not None and self._result.serial == request.serial:
                self._discard_result(self._result)
                self._result = None
            self._condition.notify_all()

    def take_result(self):
        with self._condition:
            result, self._result = self._result, None
            if result is None:
                return None
            current = self._pending.get(result.key)
            if current is None or current.serial != result.serial:
                self._discard_result(result)
                self._condition.notify_all()
                return None
            del self._pending[result.key]
            self._condition.notify_all()
            return result

    def close(self):
        with self._condition:
            self._closed = True
            for request in self._pending.values():
                request.token.cancel()
            self._pending.clear()
            self._waiting.clear()
            self._discard_result(self._result)
            self._result = None
            self._condition.notify_all()

    @staticmethod
    def _discard_result(result):
        if result is not None and result.model is not None:
            from ..gpu.prep import discard_pages
            discard_pages(result.model)

    def _run(self):
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closed or
                                         (self._waiting and self._result is None))
                if self._closed:
                    return
                request = self._waiting.popleft()
                self._active = request
            start = perf_counter()
            result = model = None
            try:
                model = self._prepare(request.entry, request.token)
                request.token.check()
                result = LoadResult(request.key, request.serial, model, perf_counter() - start)
                model = None  # never retain the previous result in the idle frame
            except LoadCancelled:
                if model is not None:
                    from ..gpu.prep import discard_pages
                    discard_pages(model)
                model = None
                result = LoadResult(request.key, request.serial, error="Model loading was cancelled.")
            except Exception as error:
                if model is not None:
                    from ..gpu.prep import discard_pages
                    discard_pages(model)
                model = None
                # No traceback/exception object crosses the handoff: it can retain
                # every partially decoded array through its stack frames.
                result = LoadResult(request.key, request.serial, seconds=perf_counter() - start,
                                    error=f'{type(error).__name__}: {error}')
            with self._condition:
                posted = not self._closed and not request.token.cancelled
                if posted:
                    self._result = result
                else:
                    self._discard_result(result)
                self._active = None
                self._condition.notify_all()
            warm = posted and result.model is not None
            result = request = None
            if warm:
                warm_label_support()
