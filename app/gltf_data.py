"""Validated glTF bytes shared by the authored and downloaded model readers.

This module owns container framing, local resource access, accessor decoding and
scene topology. Callers keep their distinct materials, naming and transforms.
Decoded accessors are cached, read-only arrays. No network access is performed;
external resources must resolve inside the selected model's directory.
"""
from __future__ import annotations

from .load_control import checkpoint

import base64
import binascii
import json
import os
import stat
import struct
from collections import deque
from pathlib import Path, PureWindowsPath
from urllib.parse import unquote, urlsplit

import numpy as np

GLB_MAGIC = b"glTF"
CHUNK_JSON = 0x4E4F534A
CHUNK_BIN = 0x004E4942
COMPONENT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
UNSUPPORTED = {"KHR_draco_mesh_compression", "EXT_meshopt_compression", "KHR_texture_basisu"}
NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}
# Independent limits. JSON may include a whole base64-encoded model. Bound its
# structural complexity separately from the bytes in strings. Array accounting
# includes sparse/zero-filled accessors, which need not have backing storage.
MAX_JSON_BYTES = 256 * 1024 * 1024
MAX_BUFFER_BYTES = 2 * 1024**3
MAX_IMAGE_BYTES = 256 * 1024 * 1024
MAX_IMAGES_BYTES = 512 * 1024 * 1024
MAX_ACCESSOR_BYTES = 512 * 1024 * 1024
MAX_DECODED_BYTES = 2 * 1024**3
MAX_GEOMETRY_BYTES = 2 * 1024**3
MAX_PARTS = 100_000
_FLOAT_MAX = float(np.finfo(np.float32).max)


class GltfError(Exception):
    """An import could not be safely decoded; the current scene remains usable."""


def _uint(value, label, minimum=0):
    if type(value) is not int or value < minimum:
        raise GltfError(f"{label} must be an integer >= {minimum}")
    return value


def _at(values, index, label):
    index = _uint(index, label)
    if index >= len(values):
        raise GltfError(f"{label} {index} is out of range")
    return values[index]


def _array(value, label):
    if not isinstance(value, list):
        raise GltfError(f"{label} must be an array")
    return value


def _object(value, label):
    if not isinstance(value, dict):
        raise GltfError(f"{label} must be an object")
    return value


def _number(value, label):
    if type(value) not in (float, int) or not -_FLOAT_MAX <= value <= _FLOAT_MAX:
        raise GltfError(f"{label} must be a finite float32 number")
    return value


def _vector(values, size, label):
    if not isinstance(values, (list, tuple)) or len(values) != size:
        raise GltfError(f"{label} must have {size} components")
    for value in values:
        _number(value, label)
    return values


def _file_size(stream):
    info = os.fstat(stream.fileno())
    if not stat.S_ISREG(info.st_mode):
        raise GltfError("model resources must be regular files")
    return info.st_size


def _read(stream, size):
    checkpoint()
    data = stream.read(size)
    checkpoint()
    if len(data) != size:
        raise GltfError("truncated glTF resource")
    return data


def _invalid_constant(_):
    raise GltfError("glTF JSON contains a non-finite number")


def _json(stream, size, encoding):
    if size > MAX_JSON_BYTES:
        raise GltfError("glTF JSON exceeds the import limit")
    data = _read(stream, size)
    # Conservative pre-parse bound on Python object expansion. Large base64
    # strings don't contain any of these delimiters.
    if len(data) > 2_000_000 and sum(data.count(c) for c in (b",", b"[", b"{")) > 2_000_000:
        raise GltfError("glTF JSON has too many elements")
    return _object(json.loads(data.decode(encoding), parse_constant=_invalid_constant), "glTF JSON")


def _read_chunks(stream, binary_only):
    length = _file_size(stream)
    header = stream.read(12)
    if header[:4] != GLB_MAGIC:
        if binary_only:
            raise GltfError("not a binary glTF file")
        stream.seek(0)
        return _json(stream, length, "utf-8-sig"), None
    if length < 20 or len(header) != 12:
        raise GltfError("file is shorter than a GLB header")
    _, version, declared = struct.unpack("<4sII", header)
    if version != 2:
        raise GltfError(f"GLB version {version}; only 2 is supported")
    if length != declared:
        raise GltfError("GLB declared length does not match the file")

    doc = binary = None
    offset = 12
    chunks = 0
    while offset < length:
        checkpoint()
        chunks += 1
        if chunks > 4096:
            raise GltfError("too many GLB chunks")
        if offset + 8 > length:
            raise GltfError("truncated GLB chunk header")
        size, kind = struct.unpack("<II", _read(stream, 8))
        end = offset + 8 + size
        if size % 4 or end > length:
            raise GltfError("invalid GLB chunk length")
        if offset == 12 and kind != CHUNK_JSON:
            raise GltfError("the first GLB chunk must be JSON")
        if kind == CHUNK_JSON:
            if doc is not None:
                raise GltfError("duplicate GLB JSON chunk")
            doc = _json(stream, size, "utf-8")
        elif kind == CHUNK_BIN:
            if binary is not None:
                raise GltfError("duplicate GLB BIN chunk")
            if size > MAX_BUFFER_BYTES:
                raise GltfError("GLB BIN exceeds the import limit")
            binary = memoryview(_read(stream, size))
        else:
            stream.seek(end)  # ignore optional chunks without retaining their contents
        offset = end
    return doc, binary


def _check_materials(doc):
    textures = doc.get("textures", [])
    for texture in textures:
        if "source" in texture:
            _at(doc.get("images", []), texture["source"], "texture image")
        if "sampler" in texture:
            _at(doc.get("samplers", []), texture["sampler"], "texture sampler")
        _object(texture.get("extensions", {}), "texture extensions")
    for material in doc.get("materials", []):
        pbr = _object(material.get("pbrMetallicRoughness", {}), "PBR material")
        extensions = _object(material.get("extensions", {}), "material extensions")
        for ext in extensions.values():
            _object(ext, "material extension")
        sg = extensions.get("KHR_materials_pbrSpecularGlossiness", {})
        for record, field in ((pbr, "baseColorTexture"), (sg, "diffuseTexture")):
            if field in record:
                info = _object(record[field], field)
                _at(textures, info.get("index"), "material texture")
                _uint(info.get("texCoord", 0), "texture coordinates")
        for record, field, width in ((pbr, "baseColorFactor", 4), (sg, "diffuseFactor", 4),
                                     (material, "emissiveFactor", 3)):
            if field in record:
                _vector(record[field], width, field)
        for record, field in ((material, "alphaCutoff"), (pbr, "roughnessFactor"), (pbr, "metallicFactor")):
            if field in record:
                _number(record[field], field)
        for key, fields in (
            ("emissive_strength", ("emissiveStrength",)), ("ior", ("ior",)),
            ("specular", ("specularFactor", "specularColorFactor")), ("transmission", ("transmissionFactor",)),
            ("volume", ("thicknessFactor", "attenuationColor")), ("clearcoat", ("clearcoatFactor", "clearcoatRoughnessFactor")),
            ("sheen", ("sheenColorFactor", "sheenRoughnessFactor")),
        ):
            ext = extensions.get("KHR_materials_" + key, {})
            for field in fields:
                if field in ext:
                    if "Color" in field:
                        _vector(ext[field], 3, field)
                    else:
                        _number(ext[field], field)


def read_container(path, *, binary_only=False):
    checkpoint()
    try:
        with Path(path).open("rb") as stream:
            doc, binary = _read_chunks(stream, binary_only)
        version = _object(doc.get("asset"), "asset").get("version")
        if version != "2.0" and not (type(version) is float and version == 2.0):
            raise GltfError("only glTF version 2.0 is supported")
        required = _array(doc.get("extensionsRequired", []), "extensionsRequired")
        if any(not isinstance(ext, str) for ext in required):
            raise GltfError("required extensions must be strings")
        missing = UNSUPPORTED.intersection(required)
        if missing:
            raise GltfError(f"needs {', '.join(sorted(missing))}, which this reader does not decode")
        for key in ("buffers", "bufferViews", "accessors", "meshes", "scenes", "nodes",
                    "materials", "images", "textures", "samplers", "animations"):
            table = _array(doc.get(key, []), key)
            if len(table) > 250_000:
                raise GltfError(f"too many {key}")
            for entry in table:
                _object(entry, key)
                if "name" in entry and not isinstance(entry["name"], str):
                    raise GltfError(f"{key} names must be strings")
        _check_materials(doc)
        for mesh in doc.get("meshes", []):
            for prim in _array(mesh.get("primitives", []), "mesh primitives"):
                _object(prim, "primitive")
                _uint(prim.get("mode", 4), "primitive mode")
                _object(prim.get("attributes", {}), "primitive attributes")
                if "material" in prim:
                    _at(doc.get("materials", []), prim["material"], "primitive material")
        return doc, binary
    except (OSError, ValueError, RecursionError, OverflowError) as exc:
        raise GltfError("unreadable or invalid glTF container") from exc


def read_uri(uri, folder, *, missing_ok=False, max_bytes=None, prefix=None):
    """Read a local resource. A buffer may declare only a prefix of a larger file."""
    checkpoint()
    limit = MAX_BUFFER_BYTES if max_bytes is None else max_bytes
    if not isinstance(uri, str):
        raise GltfError("resource URI must be a string")
    if uri.startswith("data:"):
        comma = uri.find(",")
        if comma < 0 or not uri.endswith(";base64", 0, comma):
            raise GltfError("only base64 data URIs are supported")
        length = len(uri) - comma - 1
        padding = 2 if uri.endswith("==") else int(uri.endswith("="))
        if length % 4 or length // 4 * 3 - padding > limit:
            raise GltfError("invalid or oversized base64 resource")
        try:
            return base64.b64decode(uri[comma + 1:], validate=True)
        except (ValueError, binascii.Error) as exc:
            raise GltfError("invalid base64 resource") from exc
    try:
        if len(uri) > 32768 or any(ord(c) < 32 for c in uri):
            raise GltfError("invalid character in resource URI")
        parts = urlsplit(uri)
        if parts.scheme or parts.netloc or parts.query or parts.fragment:
            raise GltfError("resource URI must be a local relative path")
        name = unquote(parts.path, errors="strict")
        # Apply Windows drive, device and stream rules even on other platforms.
        if (not name or name.startswith("/") or "\\" in name or ":" in name
                or any(ord(c) < 32 for c in name)
                or any(PureWindowsPath(part).is_reserved() for part in name.split("/"))):
            raise GltfError("resource URI must be a local relative path")
        folder = Path(folder).resolve()
        path = (folder / name).resolve()
        if not path.is_relative_to(folder):
            raise GltfError("resource URI escapes the model directory")
        if not stat.S_ISREG(path.stat().st_mode):
            raise GltfError("model resources must be regular files")
        with path.open("rb") as stream:
            size = _file_size(stream)
            if prefix is not None:
                if size < prefix:
                    raise GltfError("buffer is shorter than its declared length")
                size = prefix
            if size > limit:
                raise GltfError("glTF resource exceeds the import limit")
            return _read(stream, size)
    except FileNotFoundError as exc:
        if missing_ok:
            return b""
        raise GltfError("missing glTF resource") from exc
    except (OSError, RuntimeError, ValueError, OverflowError) as exc:
        raise GltfError("invalid or unreadable glTF resource") from exc


def load_buffers(gltf, binchunk, folder):
    out = []
    remaining = MAX_BUFFER_BYTES - (len(binchunk) if binchunk is not None else 0)
    for i, record in enumerate(gltf.get("buffers", [])):
        checkpoint()
        size = _uint(record.get("byteLength"), f"buffer {i} byteLength")
        uri = record.get("uri")
        if uri is None:
            if i != 0 or binchunk is None:
                raise GltfError(f"buffer {i} has no URI or matching BIN chunk")
            raw = binchunk
        else:
            if size > remaining:
                raise GltfError("glTF buffers exceed the import limit")
            raw = memoryview(read_uri(uri, folder, max_bytes=remaining, prefix=size))
            remaining -= len(raw)
        if len(raw) < size:
            raise GltfError(f"buffer {i} is shorter than its declared length")
        out.append(raw[:size])  # chunk padding is not addressable accessor data
    return out


class Accessors:
    """Typed read-only arrays, validated before allocation or construction of views."""

    def __init__(self, gltf, buffers):
        self.g = gltf
        self.buffers = buffers
        self.cache = {}
        self.decoded_bytes = 0

    def reserve(self, size):
        """Charge cached logical data and expanded index/animation arrays once."""
        if self.decoded_bytes + size > MAX_DECODED_BYTES:
            raise GltfError("decoded glTF arrays exceed the import limit")
        self.decoded_bytes += size

    def view_bytes(self, index):
        view = _object(_at(self.g.get("bufferViews", []), index, "bufferView"), "bufferView")
        raw = _at(self.buffers, view.get("buffer"), "buffer")
        offset = _uint(view.get("byteOffset", 0), "bufferView byteOffset")
        size = _uint(view.get("byteLength"), "bufferView byteLength")
        if offset + size > len(raw):
            raise GltfError("bufferView runs past its buffer")
        stride = view.get("byteStride")
        if stride is not None:
            _uint(stride, "byteStride", 4)
            if stride > 252 or stride % 4:
                raise GltfError("byteStride must be a multiple of 4 between 4 and 252")
        return raw[offset:offset + size], stride

    def image_bytes(self, image, folder=None, *, remaining=None):
        """Keep encoded image bytes. The world-space reader uses embedded images only."""
        limit = MAX_IMAGE_BYTES if remaining is None else min(remaining, MAX_IMAGE_BYTES)
        if "bufferView" in image:
            raw, _ = self.view_bytes(image["bufferView"])
            if len(raw) > limit:
                raise GltfError("encoded glTF image exceeds the import limit")
            return bytes(raw)
        uri = image.get("uri", "")
        if not isinstance(uri, str):
            raise GltfError("image URI must be a string")
        if uri and (folder is not None or uri.startswith("data:")):
            return read_uri(uri, folder, missing_ok=True, max_bytes=limit)
        return None

    def _dense(self, record, count, kind, dtype):
        width = NCOMP[kind]
        offset = _uint(record.get("byteOffset", 0), "accessor byteOffset")
        if "bufferView" not in record:
            if offset:
                raise GltfError("an accessor without a bufferView cannot have a byteOffset")
            return np.zeros((count, width), dtype=dtype)
        raw, stride = self.view_bytes(record["bufferView"])
        view = self.g["bufferViews"][record["bufferView"]]
        if offset % dtype.itemsize or (offset + view.get("byteOffset", 0)) % dtype.itemsize:
            raise GltfError("accessor is not aligned to its component size")
        rows = int(kind[-1]) if kind.startswith("MAT") else width
        columns = rows if kind.startswith("MAT") else 1
        column_stride = ((rows * dtype.itemsize + 3) // 4) * 4 if columns > 1 else rows * dtype.itemsize
        element_stride = columns * column_stride
        element_end = (columns - 1) * column_stride + rows * dtype.itemsize
        stride = stride or element_stride
        if stride < element_stride or stride % dtype.itemsize:
            raise GltfError("accessor byteStride is smaller than its element or misaligned")
        end = offset + (count - 1) * stride + element_end if count else offset
        if end > len(raw):
            raise GltfError("accessor runs past the end of its buffer view")
        # ndarray(buffer=...) checks bounds too, unlike as_strided. Matrix column
        # padding is preserved by strides and removed only in the returned copy.
        data = np.ndarray((count, columns, rows), dtype=dtype, buffer=raw,
                          offset=offset, strides=(stride, column_stride, dtype.itemsize))
        return data.reshape(count, width)

    def _sparse(self, sparse, count, kind, dtype):
        size = _uint(_object(sparse, "sparse").get("count"), "sparse count", 1)
        if size > count:
            raise GltfError("sparse count exceeds accessor count")
        indices = _object(sparse.get("indices"), "sparse indices")
        values = _object(sparse.get("values"), "sparse values")
        for entry in (indices, values):
            view = _at(self.g.get("bufferViews", []), entry.get("bufferView"), "sparse bufferView")
            if "byteStride" in view:
                raise GltfError("sparse data must be tightly packed")
        component = _uint(indices.get("componentType"), "sparse index componentType")
        if component not in (5121, 5123, 5125):
            raise GltfError("sparse indices must be unsigned integers")
        idx_dtype = np.dtype(COMPONENT[component]).newbyteorder("<")
        where = self._dense(indices, size, "SCALAR", idx_dtype).reshape(-1)
        if where[-1] >= count or not _increasing(where):
            raise GltfError("sparse indices must increase strictly within the accessor")
        return where, self._dense(values, size, kind, dtype)

    def get(self, index, as_float=True, *, normalize=None):
        checkpoint()
        _uint(index, "accessor")
        normalize = as_float if normalize is None else normalize
        key = (index, as_float, normalize)
        if key in self.cache:
            return self.cache[key]
        try:
            record = _object(_at(self.g.get("accessors", []), index, "accessor"), "accessor")
            component = _uint(record["componentType"], "accessor componentType")
            dtype = np.dtype(COMPONENT[component]).newbyteorder("<")
            kind = record["type"]
            width = NCOMP[kind]
            count = _uint(record["count"], "accessor count", 1)
            if count * width * 4 > MAX_ACCESSOR_BYTES:
                raise GltfError("decoded accessor exceeds the import limit")
            normalized = record.get("normalized", False)
            if type(normalized) is not bool or normalized and component not in (5120, 5121, 5122, 5123):
                raise GltfError("only byte and short components can be normalized")
            scale = normalize and normalized
            output = np.dtype(np.float32) if as_float or scale else dtype
            self.reserve(count * width * output.itemsize)

            # Validate sparse inputs before allocating their potentially much larger base.
            sparse = self._sparse(record["sparse"], count, kind, dtype) if "sparse" in record else None
            data = self._dense(record, count, kind, dtype if "bufferView" in record else output)
            # Keep immutable, packed inputs as views. Convert strided or integer
            # inputs directly to their final layout, and never patch shared bytes.
            if "bufferView" in record and data.dtype == output and (sparse or data.flags.writeable):
                data = data.copy()
            else:
                data = np.ascontiguousarray(data, dtype=output)
            if sparse:
                where, values = sparse
                data[where] = values
            if scale:
                data /= np.iinfo(dtype).max
                if dtype.kind == "i":
                    np.maximum(data, -1.0, out=data)
            elif dtype.kind == "f" and not _finite(data):
                raise GltfError(f"accessor {index} contains non-finite values")
            data.flags.writeable = False
            self.cache[key] = data
            return data
        except (KeyError, IndexError, TypeError, ValueError, OverflowError) as exc:
            raise GltfError(f"invalid accessor {index}") from exc

    def indices(self, index, vertex_count):
        """Unsigned scalar triangle/strip/fan indices, checked before GPU upload."""
        record = _object(_at(self.g.get("accessors", []), index, "indices accessor"), "indices accessor")
        if (record.get("type") != "SCALAR" or record.get("componentType") not in (5121, 5123, 5125)
                or record.get("normalized", False)):
            raise GltfError("primitive indices must be non-normalized unsigned SCALAR values")
        indices = self.get(index, as_float=False).reshape(-1)
        if indices.max() >= vertex_count:
            raise GltfError("primitive has indices past its vertices")
        return indices


def _finite(data):
    # Cap temporary boolean masks even for very large accessors.
    flat = data.reshape(-1)
    for i in range(0, len(flat), 1 << 20):
        checkpoint()
        if not np.isfinite(flat[i:i + (1 << 20)]).all():
            return False
    return True


def _increasing(values):
    for i in range(0, len(values) - 1, 1 << 20):
        checkpoint()
        chunk = values[i:i + (1 << 20) + 1]
        if np.any(chunk[1:] <= chunk[:-1]):
            return False
    return True


def check_attribute(semantic, data, count, *, morph=False):
    if len(data) != count:
        raise GltfError("mesh attributes have inconsistent vertex counts")
    if semantic in ("POSITION", "NORMAL") or (morph and semantic == "TANGENT"):
        widths = (3,)
    elif semantic.startswith("TEXCOORD_"):
        widths = (2,)
    elif semantic.startswith("COLOR_"):
        widths = (3, 4)
    else:
        return  # custom attributes retain the accessor's own shape
    if data.shape[1] not in widths:
        raise GltfError("incorrect vertex attribute width")


class GeometryBudget:
    """Count output separately from shared data. Model._build expands every mesh instance."""

    def __init__(self):
        self.parts = self.size = self.viewer_indices = 0

    def add(self, size, parts=0, *, viewer_indices=0):
        self.parts += parts
        self.size += size
        self.viewer_indices += viewer_indices
        # The shipped axillary skin needs 2.06 GB of vertices plus 249 MB
        # of indices. Keep each buffer and the entire world output at 2 GiB.
        if (self.parts > MAX_PARTS or self.size > MAX_GEOMETRY_BYTES
                or self.viewer_indices > MAX_GEOMETRY_BYTES
                or self.size + self.viewer_indices > MAX_GEOMETRY_BYTES + 256 * 1024**2):
            raise GltfError("expanded mesh geometry exceeds the import limit")


def triangles(acc, prim, n, budget, *, instances=1, world=False, flip=False):
    """Produce a checked triangle list, writing strips and fans in final winding order."""
    src = acc.indices(prim["indices"], n) if "indices" in prim else None
    length = len(src) if src is not None else n
    mode = prim.get("mode", 4)
    if length < 3:
        return None
    if mode == 4 and length % 3 and not world:
        raise GltfError("mesh triangle indices are not a multiple of three")
    count = length // 3 if mode == 4 else length - 2
    dtype = np.dtype(np.int64 if world else np.uint32)
    size = count * 3 * dtype.itemsize
    if size > MAX_GEOMETRY_BYTES:
        raise GltfError("expanded triangle list exceeds the import limit")
    # Model._build packs each instance into 19 float32 columns and uint32 indices.
    # The world-space reader charges its compacted vertices after the remap.
    if world:
        budget.add(instances * size, parts=instances)
    else:
        budget.add(instances * n * 19 * 4, parts=instances, viewer_indices=instances * size)
    if mode == 4 and not flip and src is not None and src.dtype == dtype:
        return src.reshape(-1, 3)
    if not world:
        acc.reserve(size)
    if src is None:
        src = np.arange(length, dtype=dtype)
    if mode == 4:
        src = src[:count * 3].reshape(-1, 3)
        if not flip:
            return src.astype(dtype, copy=False)
    tri = np.empty((count, 3), dtype=dtype)
    a, b, c = tri.T
    if flip:
        b, c = c, b
    if mode == 4:
        a[:], b[:], c[:] = src.T
    else:
        a[:] = src[0] if mode == 6 else src[:-2]
        b[:], c[:] = src[1:-1], src[2:]
        if mode == 5:
            a[1::2], b[1::2] = src[2:-1:2], src[1:-2:2]
    return tri


def scene_topology(gltf):
    """Validate the entire strict forest; return selected roots and parent indices."""
    nodes = gltf.get("nodes", [])
    parents = [None] * len(nodes)
    for i, node in enumerate(nodes):
        checkpoint()
        for key, width in (("matrix", 16), ("translation", 3), ("rotation", 4), ("scale", 3)):
            if key in node:
                _vector(node[key], width, key)
        if "mesh" in node:
            _at(gltf.get("meshes", []), node["mesh"], "node mesh")
        for child in _array(node.get("children", []), "node children"):
            _at(nodes, child, "child node")
            if parents[child] is not None:
                raise GltfError("a scene node cannot have multiple parents or duplicate edges")
            parents[child] = i
    pending = deque(i for i, parent in enumerate(parents) if parent is None)
    visited = 0
    while pending:
        i = pending.popleft()
        visited += 1
        pending.extend(nodes[i].get("children", []))
    if visited != len(nodes):
        raise GltfError("scene node hierarchy contains a cycle")
    scenes = gltf.get("scenes", [])
    roots = _array(_at(scenes, gltf.get("scene", 0), "scene").get("nodes", []), "scene roots") if scenes else [
        i for i, parent in enumerate(parents) if parent is None]
    for root in roots:
        _at(nodes, root, "scene root")
        if parents[root] is not None:
            raise GltfError("a scene root cannot also be a child")
    if len(set(roots)) != len(roots):
        raise GltfError("duplicate scene roots")
    return list(roots), parents
