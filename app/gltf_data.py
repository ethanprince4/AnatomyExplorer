"""Validated glTF bytes shared by the authored and downloaded model readers.

This module owns container framing, local resource access, accessor decoding and
scene topology. Callers keep their distinct materials, naming and transforms.
Decoded accessors are cached, read-only arrays. No network access is performed;
external resources must resolve inside the selected model's directory.
"""
from __future__ import annotations

from .load_control import _current as _load_token_var, checkpoint

import base64
import binascii
from concurrent.futures import ThreadPoolExecutor
import json
import os
import stat
import struct
import threading
from collections import deque
from pathlib import Path, PureWindowsPath
from urllib.parse import unquote, urlsplit

import numpy as np

GLB_MAGIC = b"glTF"
LHGB_MAGIC = b"LHGB"
CHUNK_JSON = 0x4E4F534A
CHUNK_BIN = 0x004E4942
_LHGB_HDR = struct.Struct("<4sHHIIHHQ")          # 28 bytes
_LHGB_STREAM = struct.Struct("<BBHIIIQ")        # 24 bytes
_LHGB_CHUNK = struct.Struct("<IIBBHI")          # 16 bytes
_LHGB_STREAM_RAW = 0
_LHGB_STREAM_POS = 1
_LHGB_STREAM_NRM = 2
_LHGB_STREAM_IDX = 3
_LHGB_STREAM_COL = 4
_LHGB_STREAM_POS2 = 11
_LHGB_STREAM_NRM2 = 12
_LHGB_STREAM_IDX2 = 13
_LHGB_POS_META = np.dtype([("acc", "<u4"), ("offset", "<u4"), ("count", "<u4"), ("lo", "<f4", 3), ("span", "<f4", 3)])
_LHGB_POS2_META = np.dtype([
    ("acc", "<u4"), ("offset", "<u4"), ("count", "<u4"),
    ("bx", "u1"), ("by", "u1"), ("bz", "u1"), ("pflags", "u1"),
    ("lo", "<f4", 3), ("span", "<f4", 3),
])
_LHGB_NRM2_META = np.dtype([
    ("acc", "<u4"), ("offset", "<u4"), ("count", "<u4"),
    ("pos_acc", "<u4"), ("idx_acc", "<u4"),
    ("nmode", "u1"), ("nbits", "u1"), ("pad", "<u2"),
])
_LHGB_SIMPLE_META = np.dtype([("acc", "<u4"), ("offset", "<u4"), ("count", "<u4")])
_LHGB_COL_META = np.dtype([("acc", "<u4"), ("offset", "<u4"), ("count", "<u4"), ("width", "<u4")])
_LHGB_POS2_CH = struct.Struct("<IIIIII")          # 24 bytes: esc_x, esc_y, esc_z, sm_comp, esc_comp, flags
_LHGB_IDX2_CH = struct.Struct("<IIIIBBHIII")      # 32 bytes: next_v_start, n_old, n_esc, tri_cnt, esc_nb, imode, pad, ops_comp, sm_comp, esc_comp
_LHGB_NRM2_CH = struct.Struct("<IIIII")           # 20 bytes: esc_x, esc_y, sm_comp, esc_comp, flags
_CODEC_TILE = 65536
_ZSTD_LOCAL = threading.local()
_SRGB8_TO_LINEAR = np.array(
    [(i / 255.0) / 12.92 if (i / 255.0) <= 0.04045 else (((i / 255.0) + 0.055) / 1.055) ** 2.4 for i in range(256)],
    dtype=np.float32,
)
_U8_TO_FLOAT = np.arange(256, dtype=np.float32) / np.float32(255.0)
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
    if header[:4] == LHGB_MAGIC:
        return _read_lhgb(stream, header, length)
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
    if isinstance(binchunk, _CompressedGltfBinary):
        out = [binchunk]
        remaining = MAX_BUFFER_BYTES - binchunk.compressed_bytes
        for i, record in enumerate(gltf.get("buffers", [])):
            if i == 0 and record.get("uri") is None:
                continue
            checkpoint()
            size = _uint(record.get("byteLength"), f"buffer {i} byteLength")
            uri = record.get("uri")
            if uri is None:
                raise GltfError(f"buffer {i} has no URI or matching BIN chunk")
            if size > remaining:
                raise GltfError("glTF buffers exceed the import limit")
            raw = memoryview(read_uri(uri, folder, max_bytes=remaining, prefix=size))
            remaining -= len(raw)
            if len(raw) < size:
                raise GltfError(f"buffer {i} is shorter than its declared length")
            out.append(raw[:size])
        return out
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
        self._compressed = None
        if buffers and isinstance(buffers[0], _CompressedGltfBinary):
            self._compressed = buffers[0]
            buffers = list(buffers)
            buffers[0] = self._compressed.raw_buffer()
        self.buffers = buffers
        self.cache = {}
        self.decoded_bytes = 0

    def reserve(self, size):
        """Charge cached logical data and expanded index/animation arrays once."""
        if self.decoded_bytes + size > MAX_DECODED_BYTES:
            raise GltfError("decoded glTF arrays exceed the import limit")
        self.decoded_bytes += size

    def prefetch_compressed(self):
        """Decode all compressed bulk streams concurrently when they fit in the import limit."""
        if self._compressed is not None:
            self._compressed.prefetch_all(MAX_DECODED_BYTES - self.decoded_bytes)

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
            if self._compressed is not None and index in self._compressed.accessor_map:
                data = self._compressed.accessor(index, count, width, output, self)
                self.cache[key] = data
                return data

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


# ------------------------------------------------------------------ LH v1 compressed geometry codec

def _zstd_module():
    try:
        import zstandard
        return zstandard
    except ImportError as exc:
        raise ValueError("zstandard is required to read compressed Layered Human assets") from exc


def _zstd_dctx():
    dctx = getattr(_ZSTD_LOCAL, "dctx", None)
    if dctx is None:
        dctx = _zstd_module().ZstdDecompressor()
        _ZSTD_LOCAL.dctx = dctx
    return dctx


def zstd_compress(data, *, level=12, threads=0):
    zstd = _zstd_module()
    return zstd.ZstdCompressor(level=level, threads=threads).compress(data)


def zstd_decompress(data, *, max_output_size=None):
    zstd = _zstd_module()
    try:
        if max_output_size is not None:
            params = zstd.get_frame_parameters(data)
            content_size = params.content_size
            if content_size >= 0 and content_size > max_output_size:
                raise ValueError("compressed payload exceeds expected output size")
            out = _zstd_dctx().decompress(data, max_output_size=max_output_size)
            if len(out) > max_output_size:
                raise ValueError("compressed payload exceeds expected output size")
            return out
        return _zstd_dctx().decompress(data)
    except zstd.ZstdError as exc:
        raise ValueError(f"corrupt zstd stream: {exc}") from exc


def encode_u32_deltas(values):
    """1D delta + ZigZag + compact byte-plane split for non-negative int32/uint32 streams."""
    flat = np.asarray(values, dtype=np.int32).ravel()
    if not flat.size:
        return 1, b""
    d = np.empty_like(flat)
    d[0] = flat[0]
    d[1:] = flat[1:] - flat[:-1]
    zz = ((d << np.int32(1)) ^ (d >> np.int32(31))).view(np.uint32)
    mx = int(zz.max())
    nbytes = 1 if mx <= 0xFF else (2 if mx <= 0xFFFF else (3 if mx <= 0xFFFFFF else 4))
    planes = np.ascontiguousarray(zz.view(np.uint8).reshape(-1, 4)[:, :nbytes].T)
    return nbytes, planes.tobytes()


def decode_u32_deltas_into(planes_buf, count, nbytes, out_i32, *, check=None):
    """L2-cache-tiled in-place unsplit + ZigZag decode + prefix sum into out_i32."""
    if count == 0:
        return
    if nbytes not in (1, 2, 3, 4) or len(planes_buf) != count * nbytes:
        raise ValueError("invalid delta-encoded u32 byte-plane payload")
    planes = np.frombuffer(planes_buf, dtype=np.uint8).reshape(nbytes, count)
    tile = min(_CODEC_TILE, count)
    tmp_u8 = np.zeros((tile, 4), dtype=np.uint8)
    tmp_u32 = tmp_u8.view(np.uint32).ravel()
    tmp_i32 = tmp_u8.view(np.int32).ravel()
    tmp_sign = np.empty(tile, dtype=np.uint32)
    carry = np.int32(0)
    for start in range(0, count, tile):
        if check is not None:
            check()
        end = min(start + tile, count)
        m = end - start
        buf = tmp_u8[:m]
        for b in range(nbytes):
            buf[:, b] = planes[b, start:end]
        if nbytes < 4:
            buf[:, nbytes:] = 0
        z = tmp_u32[:m]
        s_u32 = tmp_sign[:m]
        np.bitwise_and(z, np.uint32(1), out=s_u32)
        s_i32 = s_u32.view(np.int32)
        np.negative(s_i32, out=s_i32)
        np.right_shift(z, np.uint32(1), out=z)
        dst = out_i32[start:end]
        np.bitwise_xor(tmp_i32[:m], s_i32, out=dst)
        np.cumsum(dst, dtype=np.int32, out=dst)
        if carry:
            dst += carry
        carry = dst[-1]


def encode_u16_cols(arr, bits=16):
    """Modular N-bit (<=16) 1D delta along axis 0 + ZigZag + channel/byte plane split."""
    q = np.asarray(arr, dtype=np.uint16)
    if q.ndim == 1:
        q = q[:, None]
    n, cols = q.shape
    if n == 0:
        return b""
    if bits == 16:
        dq = np.empty_like(q)
        dq[0] = q[0]
        dq[1:] = q[1:] - q[:-1]
        ds = dq.view(np.int16)
    elif 8 <= bits < 16:
        maxv = (1 << bits) - 1
        half = 1 << (bits - 1)
        mod = 1 << bits
        ds = np.empty((n, cols), dtype=np.int16)
        ds[0] = q[0].astype(np.int16)
        dm = (q[1:].astype(np.int32) - q[:-1].astype(np.int32)) & maxv
        dm = np.where(dm >= half, dm - mod, dm)
        ds[1:] = dm.astype(np.int16)
    else:
        raise ValueError(f"unsupported u16 quantization bit width: {bits}")
    zz = ((ds << np.int16(1)) ^ (ds >> np.int16(15))).view(np.uint16)
    planes = np.ascontiguousarray(zz.view(np.uint8).reshape(n, cols, 2).transpose(1, 2, 0))
    return planes.tobytes()


def decode_u16_cols_into(planes_buf, count, cols, bits, out_u16, *, check=None):
    """L2-cache-tiled decode of planar ZigZag u16 deltas into out_u16 (count, cols) or (count,)."""
    if count == 0:
        return
    if not (8 <= bits <= 16) or len(planes_buf) != count * cols * 2:
        raise ValueError("invalid delta-encoded u16 byte-plane payload")
    planes = np.frombuffer(planes_buf, dtype=np.uint8).reshape(cols, 2, count)
    dst_2d = out_u16.reshape(count, cols)
    tile = min(_CODEC_TILE, count)
    tmp_u8 = np.empty((tile, 2), dtype=np.uint8)
    tmp_u16 = tmp_u8.view(np.uint16).ravel()
    tmp_i16 = tmp_u8.view(np.int16).ravel()
    tmp_sign = np.empty(tile, dtype=np.uint16)
    mask = np.uint16((1 << bits) - 1) if bits < 16 else None
    for c in range(cols):
        carry = np.uint16(0)
        p0, p1 = planes[c, 0], planes[c, 1]
        for start in range(0, count, tile):
            if check is not None:
                check()
            end = min(start + tile, count)
            m = end - start
            tmp_u8[:m, 0] = p0[start:end]
            tmp_u8[:m, 1] = p1[start:end]
            z = tmp_u16[:m]
            s_u16 = tmp_sign[:m]
            np.bitwise_and(z, np.uint16(1), out=s_u16)
            s_i16 = s_u16.view(np.int16)
            np.negative(s_i16, out=s_i16)
            np.right_shift(z, np.uint16(1), out=z)
            np.bitwise_xor(tmp_i16[:m], s_i16, out=tmp_i16[:m])
            col_dst = dst_2d[start:end, c]
            np.cumsum(z, dtype=np.uint16, out=col_dst)
            if carry:
                col_dst += carry
            if mask is not None:
                col_dst &= mask
            carry = col_dst[-1]


def quantize_positions(pos, bits=16):
    """Quantize (N, 3) float positions to per-AABB uint16 + float64 (lo, span)."""
    p = np.asarray(pos, dtype=np.float64)
    if not len(p):
        return np.empty((0, 3), dtype=np.uint16), np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
    lo = p.min(axis=0)
    hi = p.max(axis=0)
    span = hi - lo
    safe = np.where(span > 0.0, span, 1.0)
    maxv = float((1 << bits) - 1)
    q = np.rint(np.clip((p - lo) / safe, 0.0, 1.0) * maxv).astype(np.uint16)
    return q, lo, span


def encode_pos_quant(pos, bits=16):
    q, lo, span = quantize_positions(pos, bits=bits)
    return encode_u16_cols(q, bits=bits), lo, span


def decode_pos_quant_into(planes_buf, count, lo, span, bits, out_f32, *, check=None):
    """Decode planar quantized positions directly into out_f32 (count, 3) using L2-resident tiles."""
    if count == 0:
        return
    if not (8 <= bits <= 16) or len(planes_buf) != count * 6:
        raise ValueError("invalid quantized position payload")
    planes = np.frombuffer(planes_buf, dtype=np.uint8).reshape(3, 2, count)
    tile = min(_CODEC_TILE, count)
    tmp_u8 = np.empty((tile, 2), dtype=np.uint8)
    tmp_u16 = tmp_u8.view(np.uint16).ravel()
    tmp_i16 = tmp_u8.view(np.int16).ravel()
    tmp_sign = np.empty(tile, dtype=np.uint16)
    tmp_q = np.empty(tile, dtype=np.uint16)
    maxv = float((1 << bits) - 1)
    mask = np.uint16((1 << bits) - 1) if bits < 16 else None
    for c in range(3):
        scale_c = np.float32(float(span[c]) / maxv)
        lo_c = np.float32(float(lo[c]))
        carry = np.uint16(0)
        p0, p1 = planes[c, 0], planes[c, 1]
        for start in range(0, count, tile):
            if check is not None:
                check()
            end = min(start + tile, count)
            m = end - start
            tmp_u8[:m, 0] = p0[start:end]
            tmp_u8[:m, 1] = p1[start:end]
            z = tmp_u16[:m]
            s_u16 = tmp_sign[:m]
            np.bitwise_and(z, np.uint16(1), out=s_u16)
            s_i16 = s_u16.view(np.int16)
            np.negative(s_i16, out=s_i16)
            np.right_shift(z, np.uint16(1), out=z)
            np.bitwise_xor(tmp_i16[:m], s_i16, out=tmp_i16[:m])
            q_tile = tmp_q[:m]
            np.cumsum(z, dtype=np.uint16, out=q_tile)
            if carry:
                q_tile += carry
            if mask is not None:
                q_tile &= mask
            carry = q_tile[-1]
            dst = out_f32[start:end, c]
            dst[:] = q_tile
            dst *= scale_c
            dst += lo_c


def encode_oct_normals(nrm, bits=10):
    """Octahedral normal quantization (8..15 bits) + delta + planar split.
    Preserves zero normals via sentinel (-128 for <=8b, -32768 for >8b)."""
    if bits not in (8, 9, 10, 11, 12, 13, 14, 15):
        raise ValueError(f"unsupported octahedral normal bit width: {bits}")
    n = np.asarray(nrm, dtype=np.float32)
    if not len(n):
        return b""
    x, y, z = n[:, 0], n[:, 1], n[:, 2]
    l1 = np.abs(x) + np.abs(y) + np.abs(z)
    zero = l1 < 1e-12
    safe_l1 = np.where(zero, np.float32(1.0), l1)
    ox = x / safe_l1
    oy = y / safe_l1
    neg_z = z < 0.0
    if np.any(neg_z):
        nx = (np.float32(1.0) - np.abs(oy[neg_z])) * np.where(ox[neg_z] >= 0.0, np.float32(1.0), np.float32(-1.0))
        ny = (np.float32(1.0) - np.abs(ox[neg_z])) * np.where(oy[neg_z] >= 0.0, np.float32(1.0), np.float32(-1.0))
        ox[neg_z] = nx
        oy[neg_z] = ny
    maxv = (1 << (bits - 1)) - 1
    if bits <= 8:
        oq = np.empty((len(n), 2), dtype=np.int8)
        oq[:, 0] = np.clip(np.rint(ox * maxv), -maxv, maxv).astype(np.int8)
        oq[:, 1] = np.clip(np.rint(oy * maxv), -maxv, maxv).astype(np.int8)
        if np.any(zero):
            oq[zero] = np.int8(-128)
        do = np.empty_like(oq)
        do[0] = oq[0]
        do[1:] = (oq[1:].view(np.uint8) - oq[:-1].view(np.uint8)).view(np.int8)
        return np.ascontiguousarray(do.T).tobytes()
    oq = np.empty((len(n), 2), dtype=np.int16)
    oq[:, 0] = np.clip(np.rint(ox * maxv), -maxv, maxv).astype(np.int16)
    oq[:, 1] = np.clip(np.rint(oy * maxv), -maxv, maxv).astype(np.int16)
    if np.any(zero):
        oq[zero] = np.int16(-32768)
    return encode_u16_cols(oq.view(np.uint16), bits=16)


def decode_oct_normals_into(planes_buf, count, bits, out_f32, *, check=None):
    """L2-cache-tiled branchless octahedral normal decoder directly into out_f32 (count, 3)."""
    if count == 0:
        return
    if bits not in (8, 9, 10, 11, 12, 13, 14, 15):
        raise ValueError(f"unsupported octahedral normal bit width: {bits}")
    bpe = 2 if bits <= 8 else 4
    if len(planes_buf) != count * bpe:
        raise ValueError("invalid octahedral normal payload")
    inv = np.float32(1.0 / float((1 << (bits - 1)) - 1))
    sentinel = -128 if bits <= 8 else -32768
    tile = min(_CODEC_TILE, count)
    if bits <= 8:
        planes = np.frombuffer(planes_buf, dtype=np.int8).reshape(2, count)
        q0_buf = np.empty(tile, dtype=np.int8)
        q1_buf = np.empty(tile, dtype=np.int8)
        scratch = np.empty((5, tile), dtype=np.float32)
        c0 = c1 = 0
        for start in range(0, count, tile):
            if check is not None:
                check()
            end = min(start + tile, count)
            m = end - start
            q0 = q0_buf[:m]
            q1 = q1_buf[:m]
            np.add.accumulate(planes[0, start:end], out=q0)
            np.add.accumulate(planes[1, start:end], out=q1)
            if c0:
                q0 += np.int8(c0)
            if c1:
                q1 += np.int8(c1)
            c0, c1 = int(q0[-1]), int(q1[-1])
            _oct_unfold_tile(q0, q1, inv, sentinel, out_f32[start:end], scratch[:, :m])
    else:
        planes = np.frombuffer(planes_buf, dtype=np.uint8).reshape(2, 2, count)
        tmp_u8 = np.empty((tile, 2), dtype=np.uint8)
        tmp_u16 = tmp_u8.view(np.uint16).ravel()
        tmp_i16 = tmp_u8.view(np.int16).ravel()
        tmp_sign = np.empty(tile, dtype=np.uint16)
        q0_buf = np.empty(tile, dtype=np.int16)
        q1_buf = np.empty(tile, dtype=np.int16)
        c0 = np.uint16(0)
        c1 = np.uint16(0)
        scratch = np.empty((5, tile), dtype=np.float32)
        for start in range(0, count, tile):
            if check is not None:
                check()
            end = min(start + tile, count)
            m = end - start
            q0 = q0_buf[:m]
            q1 = q1_buf[:m]
            for ch, q_dst, carry in ((0, q0, c0), (1, q1, c1)):
                tmp_u8[:m, 0] = planes[ch, 0, start:end]
                tmp_u8[:m, 1] = planes[ch, 1, start:end]
                z = tmp_u16[:m]
                s_u16 = tmp_sign[:m]
                np.bitwise_and(z, np.uint16(1), out=s_u16)
                s_i16 = s_u16.view(np.int16)
                np.negative(s_i16, out=s_i16)
                np.right_shift(z, np.uint16(1), out=z)
                np.bitwise_xor(tmp_i16[:m], s_i16, out=tmp_i16[:m])
                qu = q_dst.view(np.uint16)
                np.cumsum(z, dtype=np.uint16, out=qu)
                if carry:
                    qu += carry
            c0, c1 = q0.view(np.uint16)[-1], q1.view(np.uint16)[-1]
            _oct_unfold_tile(q0, q1, inv, sentinel, out_f32[start:end], scratch[:, :m])


def _oct_unfold_tile(q0, q1, inv, sentinel, dst, scratch=None):
    """Octahedral (q0, q1) -> unit normals in dst (m, 3); zero-normal sentinels -> 0. scratch: (5, m) float32 reused
    between tiles; every pass writes into it (fresh temporaries per pass cost page faults and GIL round trips)."""
    if scratch is None:
        scratch = np.empty((5, len(q0)), dtype=np.float32)
    x, y, z, t, w = scratch
    np.multiply(q0, inv, out=x, dtype=np.float32, casting="unsafe")
    np.multiply(q1, inv, out=y, dtype=np.float32, casting="unsafe")
    np.abs(x, out=z)
    np.subtract(np.float32(1.0), z, out=z)
    np.abs(y, out=t)
    z -= t                                        # z = 1 - |x| - |y|
    np.negative(z, out=t)
    np.maximum(t, np.float32(0.0), out=t)         # t = max(-z, 0): fold of the lower hemisphere
    np.copysign(t, x, out=w)                      # x is never -0.0 (an integer times inv)
    x -= w
    np.copysign(t, y, out=w)
    y -= w
    np.multiply(x, x, out=w)
    np.multiply(y, y, out=t)
    w += t
    np.multiply(z, z, out=t)
    w += t
    np.sqrt(w, out=w)
    np.maximum(w, np.float32(1e-12), out=w)
    np.divide(np.float32(1.0), w, out=w)
    np.multiply(x, w, out=dst[:, 0])
    np.multiply(y, w, out=dst[:, 1])
    np.multiply(z, w, out=dst[:, 2])
    zero = (q0 == sentinel) & (q1 == sentinel)
    if zero.any():
        dst[zero] = 0.0


def encode_srgb8_colors(col):
    """Perceptually lossless IEC 61966-2-1 sRGB8 (RGB + optional linear u8 A) + delta + planar split."""
    c = np.clip(np.asarray(col, dtype=np.float32), 0.0, 1.0)
    n, width = c.shape
    if n == 0:
        return b""
    rgb = c[:, :3]
    srgb = np.where(rgb <= 0.0031308, rgb * 12.92, 1.055 * np.power(rgb, 1.0 / 2.4) - 0.055)
    q = np.empty((n, width), dtype=np.uint8)
    q[:, :3] = np.rint(np.clip(srgb, 0.0, 1.0) * 255.0).astype(np.uint8)
    if width == 4:
        q[:, 3] = np.rint(c[:, 3] * 255.0).astype(np.uint8)
    dq = np.empty_like(q)
    dq[0] = q[0]
    dq[1:] = q[1:] - q[:-1]
    return np.ascontiguousarray(dq.T).tobytes()


def decode_srgb8_colors_into(planes_buf, count, width, out_f32, *, check=None):
    if count == 0:
        return
    if width not in (3, 4) or len(planes_buf) != count * width:
        raise ValueError("invalid sRGB8 color payload")
    planes = np.frombuffer(planes_buf, dtype=np.uint8).reshape(width, count)
    tile = min(_CODEC_TILE, count)
    tmp = np.empty(tile, dtype=np.uint8)
    lin = np.empty(tile, dtype=np.float32)
    for ch in range(width):
        lut = _SRGB8_TO_LINEAR if ch < 3 else _U8_TO_FLOAT
        carry = 0
        plane = planes[ch]
        for start in range(0, count, tile):
            if check is not None:
                check()
            end = min(start + tile, count)
            m = end - start
            t = tmp[:m]
            np.add.accumulate(plane[start:end], out=t)
            if carry:
                t += np.uint8(carry)
            carry = int(t[-1])
            np.take(lut, t, out=lin[:m])
            out_f32[start:end, ch] = lin[:m]


def encode_u16_colors(col):
    c = np.clip(np.asarray(col, dtype=np.float32), 0.0, 1.0)
    q = np.rint(c * 65535.0).astype(np.uint16)
    return encode_u16_cols(q, bits=16)


def decode_u16_colors_into(planes_buf, count, width, out_f32, *, check=None):
    if count == 0:
        return
    if width not in (3, 4) or len(planes_buf) != count * width * 2:
        raise ValueError("invalid u16 color payload")
    q = np.empty((count, width), dtype=np.uint16)
    decode_u16_cols_into(planes_buf, count, width, 16, q, check=check)
    np.multiply(q, np.float32(1.0 / 65535.0), out=out_f32, casting="unsafe")


def _chunk_accessors(meta, a0, a1, c_off, c_cnt, what):
    """Offsets and counts of the accessors a0..a1 of a stream chunk, which must tile [c_off, c_off + c_cnt) exactly."""
    offs = meta["offset"][a0:a1].astype(np.int64)
    cnts = meta["count"][a0:a1].astype(np.int64)
    if a0 >= a1 or offs[0] != c_off or offs[-1] + cnts[-1] != c_off + c_cnt:
        raise GltfError(f"LHGB v2 {what} chunk does not cover whole accessors")
    return offs, cnts


def _decode_pos2_joint(mv, c_off, c_cnt, a0, a1, meta, out, check):
    """POS2 mode 2: every accessor of the chunk quantized to the chunk's shared bit depths against its own bounds,
    then delta + escape coded as one stream; decoded to integers in place and scaled per accessor."""
    ex, ey, ez, sm_c, esc_c, _ = _LHGB_POS2_CH.unpack_from(mv, 0)
    cur = _LHGB_POS2_CH.size
    if cur + sm_c + esc_c != len(mv):
        raise GltfError("invalid LHGB v2 joint position chunk")
    offs, cnts = _chunk_accessors(meta, a0, a1, c_off, c_cnt, "joint position")
    bits3 = (int(meta["bx"][a0]), int(meta["by"][a0]), int(meta["bz"][a0]))
    if not (np.all(meta["bx"][a0:a1] == bits3[0]) and np.all(meta["by"][a0:a1] == bits3[1])
            and np.all(meta["bz"][a0:a1] == bits3[2])):
        raise GltfError("LHGB v2 joint position chunk mixes bit depths")
    n_active = sum(1 for b in bits3 if b > 0)
    sm_raw = zstd_decompress(mv[cur:cur + sm_c], max_output_size=c_cnt * n_active) if sm_c else b""
    cur += sm_c
    esc_raw = zstd_decompress(mv[cur:cur + esc_c], max_output_size=(ex + ey + ez) * 2) if esc_c else b""
    maxv = np.array([float((1 << b) - 1) if b else 0.0 for b in bits3])
    q = out[c_off:c_off + c_cnt]
    decode_pos_esc_i8_into(sm_raw, esc_raw, (ex, ey, ez), c_cnt, np.zeros(3), maxv, bits3, q, check=check)
    inv = np.array([1.0 / m if m else 0.0 for m in maxv])
    scale = (meta["span"][a0:a1].astype(np.float64) * inv).astype(np.float32)
    lo = meta["lo"][a0:a1]
    for k in range(a1 - a0):
        dst = out[offs[k]:offs[k] + cnts[k]]
        dst *= scale[k]
        dst += lo[k]


def _rebase_joint_indices(sl, pos_cur, meta):
    """IDX2 mode 4: the accessors of one high-water-mark stream were numbered one after another (each in order of
    first use), so each one's first index is its base."""
    offsets = meta["offset"]
    a0 = int(np.searchsorted(offsets, pos_cur, side="left"))
    a1 = int(np.searchsorted(offsets, pos_cur + len(sl), side="left"))
    offs, cnts = _chunk_accessors(meta, a0, a1, pos_cur, len(sl), "joint index")
    for o, c in zip((offs - pos_cur).tolist(), cnts.tolist()):
        seg = sl[o:o + c]
        seg -= seg[0]


class _CompressedGltfBinary:
    """Lazy, parallel-decoded backing store for LHGB v1 compressed GLB containers."""

    def __init__(self, streams, accessor_map, raw_stream, compressed_bytes):
        self._streams = streams
        self.accessor_map = accessor_map
        self._raw_stream = raw_stream
        self._raw_buf = None
        self._decoded = {}
        self.compressed_bytes = compressed_bytes

    def raw_buffer(self):
        if self._raw_buf is None:
            if self._raw_stream is None or self._raw_stream["total_elems"] == 0:
                self._raw_buf = memoryview(b"")
            else:
                expected = self._raw_stream["total_elems"]
                if expected > MAX_BUFFER_BYTES:
                    raise GltfError("GLB BIN exceeds the import limit")
                chunks = self._raw_stream["chunks"]
                if len(chunks) != 1:
                    raise GltfError("invalid LHGB raw buffer chunking")
                raw = zstd_decompress(chunks[0][4], max_output_size=expected)
                if len(raw) != expected:
                    raise GltfError("LHGB raw buffer length mismatch")
                self._raw_buf = memoryview(raw)
                self._raw_stream["chunks"] = None
        return self._raw_buf

    def _stream_bytes(self, kind):
        stream = self._streams[kind]
        total = stream["total_elems"]
        if kind in (_LHGB_STREAM_POS, _LHGB_STREAM_NRM, _LHGB_STREAM_POS2, _LHGB_STREAM_NRM2):
            return total * 12
        if kind in (_LHGB_STREAM_IDX, _LHGB_STREAM_IDX2):
            return total * 4
        if kind == _LHGB_STREAM_COL:
            meta = stream["meta"]
            w = int(meta["width"][0]) if len(meta) else 3
            return total * w * 4
        return 0

    def _prepare_stream(self, kind, check):
        stream = self._streams[kind]
        total = stream["total_elems"]
        param = stream["param"]
        meta = stream["meta"]
        chunks = stream["chunks"]
        if kind == _LHGB_STREAM_POS:
            if param not in (14, 15, 16):
                raise GltfError(f"unsupported LHGB position precision: {param}")
            if total * 12 > MAX_DECODED_BYTES:
                raise GltfError("decoded glTF arrays exceed the import limit")
            if len(meta) and not (np.isfinite(meta["lo"]).all() and np.isfinite(meta["span"]).all()):
                raise GltfError("non-finite quantized position bounds")
            out = np.empty((total, 3), dtype=np.float32)
            inv_maxv = np.float32(1.0 / float((1 << param) - 1))
            offsets = meta["offset"]
            def fn(ch, out=out, inv_maxv=inv_maxv, offsets=offsets, meta=meta, param=param):
                c_off, c_cnt, _, _, blob = ch
                if check is not None:
                    check()
                raw = zstd_decompress(blob, max_output_size=c_cnt * 6)
                q = np.empty((c_cnt, 3), dtype=np.uint16)
                decode_u16_cols_into(raw, c_cnt, 3, param, q, check=check)
                a0 = int(np.searchsorted(offsets, c_off, side="left"))
                a1 = int(np.searchsorted(offsets, c_off + c_cnt, side="left"))
                for ai in range(a0, a1):
                    off = int(meta["offset"][ai])
                    cnt = int(meta["count"][ai])
                    s = off - c_off
                    dst = out[off:off + cnt]
                    dst[:] = q[s:s + cnt]
                    dst *= meta["span"][ai] * inv_maxv
                    dst += meta["lo"][ai]
            return out, [(fn, ch) for ch in chunks]
        if kind == _LHGB_STREAM_NRM:
            if param not in (8, 9, 10, 11, 12, 13, 14, 15):
                raise GltfError(f"unsupported LHGB normal precision: {param}")
            if total * 12 > MAX_DECODED_BYTES:
                raise GltfError("decoded glTF arrays exceed the import limit")
            out = np.empty((total, 3), dtype=np.float32)
            bpe = 2 if param <= 8 else 4
            def fn(ch, out=out, param=param, bpe=bpe):
                c_off, c_cnt, _, _, blob = ch
                if check is not None:
                    check()
                raw = zstd_decompress(blob, max_output_size=c_cnt * bpe)
                decode_oct_normals_into(raw, c_cnt, param, out[c_off:c_off + c_cnt], check=check)
            return out, [(fn, ch) for ch in chunks]
        if kind == _LHGB_STREAM_IDX:
            if total * 4 > MAX_DECODED_BYTES:
                raise GltfError("decoded glTF arrays exceed the import limit")
            out = np.empty(total, dtype=np.uint32)
            out_i32 = out.view(np.int32)
            def fn(ch, out_i32=out_i32):
                c_off, c_cnt, nbytes, _, blob = ch
                if check is not None:
                    check()
                if nbytes not in (1, 2, 3, 4):
                    raise GltfError("invalid LHGB index byte-plane width")
                raw = zstd_decompress(blob, max_output_size=c_cnt * nbytes)
                sl = out_i32[c_off:c_off + c_cnt]
                decode_u32_deltas_into(raw, c_cnt, nbytes, sl, check=check)
                if c_cnt and sl.min() < 0:
                    raise GltfError("negative decoded LHGB index")
            return out, [(fn, ch) for ch in chunks]
        if kind == _LHGB_STREAM_COL:
            if param not in (8, 16) or not len(meta):
                raise GltfError("invalid LHGB color stream")
            width = int(meta["width"][0])
            if width not in (3, 4) or not np.all(meta["width"] == width):
                raise GltfError("invalid LHGB color width")
            if total * width * 4 > MAX_DECODED_BYTES:
                raise GltfError("decoded glTF arrays exceed the import limit")
            out = np.empty((total, width), dtype=np.float32)
            bpe = width if param == 8 else width * 2
            def fn(ch, out=out, param=param, width=width, bpe=bpe):
                c_off, c_cnt, _, _, blob = ch
                if check is not None:
                    check()
                raw = zstd_decompress(blob, max_output_size=c_cnt * bpe)
                if param == 8:
                    decode_srgb8_colors_into(raw, c_cnt, width, out[c_off:c_off + c_cnt], check=check)
                else:
                    decode_u16_colors_into(raw, c_cnt, width, out[c_off:c_off + c_cnt], check=check)
            return out, [(fn, ch) for ch in chunks]
        if kind == _LHGB_STREAM_POS2:
            if total * 12 > MAX_DECODED_BYTES:
                raise GltfError("decoded glTF arrays exceed the import limit")
            if len(meta) and not (np.isfinite(meta["lo"]).all() and np.isfinite(meta["span"]).all()):
                raise GltfError("non-finite quantized position bounds")
            out = np.empty((total, 3), dtype=np.float32)
            offsets = meta["offset"]
            def fn(ch, out=out, offsets=offsets, meta=meta):
                c_off, c_cnt, _, _, blob = ch
                if check is not None:
                    check()
                # A POS2 chunk is one joint stream (mode 2) or tightly packed per-accessor sub-blobs (modes 0, 1)
                a0 = int(np.searchsorted(offsets, c_off, side="left"))
                a1 = int(np.searchsorted(offsets, c_off + c_cnt, side="left"))
                mv = memoryview(blob)
                if len(mv) >= _LHGB_POS2_CH.size and _LHGB_POS2_CH.unpack_from(mv, 0)[5] == 2:
                    _decode_pos2_joint(mv, c_off, c_cnt, a0, a1, meta, out, check)
                    return
                cur = 0
                for ai in range(a0, a1):
                    off = int(meta["offset"][ai])
                    cnt = int(meta["count"][ai])
                    bx, by, bz = int(meta["bx"][ai]), int(meta["by"][ai]), int(meta["bz"][ai])
                    if cur + _LHGB_POS2_CH.size > len(mv):
                        raise GltfError("truncated LHGB v2 position subheader")
                    ex, ey, ez, sm_c, esc_c, pmode = _LHGB_POS2_CH.unpack_from(mv, cur)
                    cur += _LHGB_POS2_CH.size
                    if cur + sm_c + esc_c > len(mv):
                        raise GltfError("truncated LHGB v2 position payload")
                    sm_blob = mv[cur:cur + sm_c]; cur += sm_c
                    esc_blob = mv[cur:cur + esc_c]; cur += esc_c
                    lo = meta["lo"][ai].astype(np.float64)
                    span = meta["span"][ai].astype(np.float64)
                    if pmode == 0:
                        n_active = (bx > 0) + (by > 0) + (bz > 0)
                        sm_raw = zstd_decompress(sm_blob, max_output_size=cnt * n_active) if sm_c else b""
                        esc_raw = zstd_decompress(esc_blob, max_output_size=(ex + ey + ez) * 2) if esc_c else b""
                        decode_pos_esc_i8_into(sm_raw, esc_raw, (ex, ey, ez), cnt, lo, span, (bx, by, bz), out[off:off + cnt], check=check)
                    elif pmode == 1:
                        raw = zstd_decompress(sm_blob, max_output_size=cnt * 6)
                        decode_pos_quant_into(raw, cnt, lo, span, bx, out[off:off + cnt], check=check)
                    else:
                        raise GltfError(f"unsupported LHGB v2 position mode {pmode}")
                if cur != len(mv):
                    raise GltfError("trailing bytes in LHGB v2 position chunk")
            return out, [(fn, ch) for ch in chunks]
        if kind == _LHGB_STREAM_IDX2:
            if total * 4 > MAX_DECODED_BYTES:
                raise GltfError("decoded glTF arrays exceed the import limit")
            out = np.empty(total, dtype=np.uint32)
            out_i32 = out.view(np.int32)
            idx_meta = meta
            def fn(ch, out_i32=out_i32, idx_meta=idx_meta):
                c_off, c_cnt, _, _, blob = ch
                if check is not None:
                    check()
                mv = memoryview(blob)
                cur = 0
                pos_cur = c_off
                end_cur = c_off + c_cnt
                while pos_cur < end_cur:
                    if cur + _LHGB_IDX2_CH.size > len(mv):
                        raise GltfError("truncated LHGB v2 index subheader")
                    nv_st, n_old, n_esc, sub_cnt, esc_nb, imode, _, ops_c, sm_c, esc_c = _LHGB_IDX2_CH.unpack_from(mv, cur)
                    cur += _LHGB_IDX2_CH.size
                    if cur + ops_c + sm_c + esc_c > len(mv) or pos_cur + sub_cnt > end_cur:
                        raise GltfError("truncated LHGB v2 index payload")
                    ops_b = mv[cur:cur + ops_c]; cur += ops_c
                    sm_b = mv[cur:cur + sm_c]; cur += sm_c
                    esc_b = mv[cur:cur + esc_c]; cur += esc_c
                    sl = out_i32[pos_cur:pos_cur + sub_cnt]
                    if imode == 1:
                        if sub_cnt % 3:
                            raise GltfError("LHGB v2 strip index count not divisible by 3")
                        n_tris = sub_cnt // 3
                        ops_raw = zstd_decompress(ops_b, max_output_size=n_tris)
                        sm_raw = zstd_decompress(sm_b, max_output_size=n_old) if sm_c else b""
                        esc_raw = zstd_decompress(esc_b, max_output_size=n_esc * esc_nb) if esc_c else b""
                        decode_strip_chunk_into(ops_raw, sm_raw, esc_raw, n_old, n_esc, esc_nb, nv_st, sl.reshape(n_tris, 3), check=check)
                    elif imode == 0:
                        if esc_nb not in (1, 2, 3, 4):
                            raise GltfError("invalid LHGB v2 delta width")
                        raw = zstd_decompress(sm_b, max_output_size=sub_cnt * esc_nb)
                        decode_u32_deltas_into(raw, sub_cnt, esc_nb, sl, check=check)
                    elif imode == 2:
                        sm_raw = zstd_decompress(sm_b, max_output_size=sub_cnt) if sm_c else b""
                        esc_raw = zstd_decompress(esc_b, max_output_size=n_esc * esc_nb) if esc_c else b""
                        decode_esc_i8_deltas_into(sm_raw, esc_raw, esc_nb, n_esc, sl, check=check)
                    elif imode in (3, 4):
                        sm_raw = zstd_decompress(sm_b, max_output_size=sub_cnt) if sm_c else b""
                        esc_raw = zstd_decompress(esc_b, max_output_size=n_esc * esc_nb) if esc_c else b""
                        decode_hwm_indices_into(sm_raw, esc_raw, esc_nb, n_esc, nv_st, sl, check=check)
                        if imode == 4:
                            _rebase_joint_indices(sl, pos_cur, idx_meta)
                    else:
                        raise GltfError(f"unsupported LHGB v2 index mode {imode}")
                    if sub_cnt and sl.min() < 0:
                        raise GltfError("negative decoded LHGB v2 index")
                    pos_cur += sub_cnt
                if cur != len(mv):
                    raise GltfError("trailing bytes in LHGB v2 index chunk")
            return out, [(fn, ch) for ch in chunks]
        if kind == _LHGB_STREAM_NRM2:
            if total * 12 > MAX_DECODED_BYTES:
                raise GltfError("decoded glTF arrays exceed the import limit")
            out = np.empty((total, 3), dtype=np.float32)
            # NRM2 depends on decoded POS/POS2 and IDX/IDX2 for smooth/residual modes.
            pos_arr = self._decoded.get(_LHGB_STREAM_POS2)
            if pos_arr is None:
                pos_arr = self._decoded.get(_LHGB_STREAM_POS)
            idx_arr = self._decoded.get(_LHGB_STREAM_IDX2)
            if idx_arr is None:
                idx_arr = self._decoded.get(_LHGB_STREAM_IDX)
            offsets = meta["offset"]
            acc_map = self.accessor_map
            def fn(ch, out=out, offsets=offsets, meta=meta, pos_arr=pos_arr, idx_arr=idx_arr, acc_map=acc_map):
                c_off, c_cnt, _, _, blob = ch
                if check is not None:
                    check()
                a0 = int(np.searchsorted(offsets, c_off, side="left"))
                a1 = int(np.searchsorted(offsets, c_off + c_cnt, side="left"))
                mv = memoryview(blob)
                cur = 0
                for ai in range(a0, a1):
                    off = int(meta["offset"][ai])
                    cnt = int(meta["count"][ai])
                    nmode = int(meta["nmode"][ai])
                    nbits = int(meta["nbits"][ai])
                    dst = out[off:off + cnt]
                    if nmode == 0:
                        # Pure smooth normal synthesis (0 payload bytes!)
                        p_acc = int(meta["pos_acc"][ai])
                        i_acc = int(meta["idx_acc"][ai])
                        _, po, pc, _ = acc_map[p_acc]
                        _, io, ic, _ = acc_map[i_acc]
                        if pc != cnt or ic % 3 or pos_arr is None or idx_arr is None:
                            raise GltfError("invalid LHGB v2 smooth normal reference")
                        p_sl = pos_arr[po:po + pc]
                        f_sl = idx_arr[io:io + ic].view(np.int32).reshape(-1, 3)
                        dst[:] = compute_smooth_normals(p_sl, f_sl, threads=1, check=check)
                    elif nmode == 1:
                        # Smooth normals + sparse octahedral residual
                        if cur + _LHGB_NRM2_CH.size > len(mv):
                            raise GltfError("truncated LHGB v2 normal residual header")
                        ex, ey, sm_c, esc_c, _ = _LHGB_NRM2_CH.unpack_from(mv, cur)
                        cur += _LHGB_NRM2_CH.size
                        if cur + sm_c + esc_c > len(mv):
                            raise GltfError("truncated LHGB v2 normal residual payload")
                        sm_b = mv[cur:cur + sm_c]; cur += sm_c
                        esc_b = mv[cur:cur + esc_c]; cur += esc_c
                        p_acc = int(meta["pos_acc"][ai])
                        i_acc = int(meta["idx_acc"][ai])
                        _, po, pc, _ = acc_map[p_acc]
                        _, io, ic, _ = acc_map[i_acc]
                        if pc != cnt or ic % 3 or pos_arr is None or idx_arr is None:
                            raise GltfError("invalid LHGB v2 normal residual reference")
                        p_sl = pos_arr[po:po + pc]
                        f_sl = idx_arr[io:io + ic].view(np.int32).reshape(-1, 3)
                        sm_nrm = compute_smooth_normals(p_sl, f_sl, threads=1, check=check)
                        sm_raw = zstd_decompress(sm_b, max_output_size=cnt * 2) if sm_c else b""
                        esc_raw = zstd_decompress(esc_b, max_output_size=(ex + ey) * 2) if esc_c else b""
                        decode_oct_nrm_residual_into(sm_raw, esc_raw, (ex, ey), sm_nrm, nbits, dst, check=check)
                    elif nmode == 2:
                        # Direct octahedral normals
                        if cur + _LHGB_NRM2_CH.size > len(mv):
                            raise GltfError("truncated LHGB v2 oct normal header")
                        _, _, sm_c, _, _ = _LHGB_NRM2_CH.unpack_from(mv, cur)
                        cur += _LHGB_NRM2_CH.size
                        if cur + sm_c > len(mv):
                            raise GltfError("truncated LHGB v2 oct normal payload")
                        sm_b = mv[cur:cur + sm_c]; cur += sm_c
                        bpe = 2 if nbits <= 8 else 4
                        raw = zstd_decompress(sm_b, max_output_size=cnt * bpe)
                        decode_oct_normals_into(raw, cnt, nbits, dst, check=check)
                    else:
                        raise GltfError(f"unsupported LHGB v2 normal mode {nmode}")
                if cur != len(mv):
                    raise GltfError("trailing bytes in LHGB v2 normal chunk")
            return out, [(fn, ch) for ch in chunks]
        raise GltfError(f"unsupported LHGB stream kind: {kind}")

    def prefetch_all(self, budget_bytes):
        # Stage 1: independent streams (POS, IDX, COL, v1 NRM)
        stage1 = [k for k in (_LHGB_STREAM_POS, _LHGB_STREAM_POS2, _LHGB_STREAM_NRM,
                              _LHGB_STREAM_IDX, _LHGB_STREAM_IDX2, _LHGB_STREAM_COL)
                  if k in self._streams and k not in self._decoded]
        stage2 = [k for k in (_LHGB_STREAM_NRM2,) if k in self._streams and k not in self._decoded]
        pending = stage1 + stage2
        if not pending:
            return
        total_bytes = sum(self._stream_bytes(k) for k in pending)
        if total_bytes > budget_bytes:
            return
        token = _load_token_var.get()
        check = token.check if token is not None else None
        for group in (stage1, stage2):
            if not group:
                continue
            outputs = {}
            tasks = []
            for k in group:
                out, k_tasks = self._prepare_stream(k, check)
                outputs[k] = out
                tasks.extend(k_tasks)
            g_bytes = sum(self._stream_bytes(k) for k in group)
            workers = min(len(tasks), min(16, max(1, os.cpu_count() or 1))) if len(tasks) > 1 and g_bytes >= 1 << 20 else 1
            if workers <= 1:
                for fn, ch in tasks:
                    fn(ch)
            else:
                with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="lhgb") as pool:
                    for _ in pool.map(lambda pair: pair[0](pair[1]), tasks):
                        pass
            for k, out in outputs.items():
                out.flags.writeable = False
                self._streams[k]["chunks"] = None
                self._decoded[k] = out

    def _decode_stream(self, kind):
        if kind in self._decoded:
            return self._decoded[kind]
        if kind == _LHGB_STREAM_NRM2:
            for dep in (_LHGB_STREAM_POS2, _LHGB_STREAM_POS, _LHGB_STREAM_IDX2, _LHGB_STREAM_IDX):
                if dep in self._streams and dep not in self._decoded:
                    self._decode_stream(dep)
        token = _load_token_var.get()
        check = token.check if token is not None else None
        out, tasks = self._prepare_stream(kind, check)
        total = self._streams[kind]["total_elems"]
        workers = min(len(tasks), min(8, max(1, os.cpu_count() or 1))) if len(tasks) > 1 and total >= 100_000 else 1
        if workers <= 1:
            for fn, ch in tasks:
                fn(ch)
        else:
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="lhgb") as pool:
                for _ in pool.map(lambda pair: pair[0](pair[1]), tasks):
                    pass
        out.flags.writeable = False
        self._streams[kind]["chunks"] = None
        self._decoded[kind] = out
        return out

    def accessor(self, index, count, width, output, _accessors):
        kind, offset, acc_count, extra = self.accessor_map[index]
        if acc_count != count:
            raise GltfError(f"LHGB accessor {index} count mismatch")
        if kind in (_LHGB_STREAM_IDX, _LHGB_STREAM_IDX2):
            if width != 1:
                raise GltfError(f"LHGB index accessor {index} must be SCALAR")
            data = self._decode_stream(kind)[offset:offset + count].reshape(count, 1)
        elif kind in (_LHGB_STREAM_POS, _LHGB_STREAM_NRM, _LHGB_STREAM_POS2, _LHGB_STREAM_NRM2):
            if width != 3:
                raise GltfError(f"LHGB vector accessor {index} must be VEC3")
            data = self._decode_stream(kind)[offset:offset + count]
        elif kind == _LHGB_STREAM_COL:
            if width != extra:
                raise GltfError(f"LHGB color accessor {index} width mismatch")
            data = self._decode_stream(kind)[offset:offset + count]
        else:
            raise GltfError(f"unsupported LHGB stream kind {kind}")
        if data.dtype != output:
            data = np.ascontiguousarray(data, dtype=output)
            data.flags.writeable = False
        return data


def _read_lhgb(stream, header12, length):
    if length < _LHGB_HDR.size or len(header12) != 12:
        raise GltfError("file is shorter than an LHGB header")
    rest = _read(stream, _LHGB_HDR.size - 12)
    _, version, flags, json_uncomp, json_comp, n_streams, _, declared = _LHGB_HDR.unpack(header12 + rest)
    if version not in (1, 2) or flags != 0:
        raise GltfError(f"unsupported LHGB version {version} (flags {flags})")
    if length != declared:
        raise GltfError("LHGB declared length does not match the file")
    if json_uncomp > MAX_JSON_BYTES:
        raise GltfError("glTF JSON exceeds the import limit")
    if n_streams > 16:
        raise GltfError("too many LHGB streams")
    json_raw = zstd_decompress(_read(stream, json_comp), max_output_size=json_uncomp)
    if len(json_raw) != json_uncomp:
        raise GltfError("LHGB JSON length mismatch")
    if len(json_raw) > 2_000_000 and sum(json_raw.count(c) for c in (b",", b"[", b"{")) > 2_000_000:
        raise GltfError("glTF JSON has too many elements")
    doc = _object(json.loads(json_raw.decode("utf-8"), parse_constant=_invalid_constant), "glTF JSON")

    dir_bytes = _read(stream, n_streams * _LHGB_STREAM.size)
    entries = [_LHGB_STREAM.unpack_from(dir_bytes, i * _LHGB_STREAM.size) for i in range(n_streams)]
    total_payload = sum(e[5] + e[6] for e in entries)
    if total_payload > MAX_BUFFER_BYTES:
        raise GltfError("GLB BIN exceeds the import limit")
    if _LHGB_HDR.size + json_comp + len(dir_bytes) + total_payload != length:
        raise GltfError("LHGB stream directory does not match file length")

    streams = {}
    accessor_map = {}
    raw_stream = None
    for kind, param, n_chunks, total_elems, meta_uncomp, meta_comp, data_total in entries:
        checkpoint()
        if kind in streams:
            raise GltfError(f"duplicate LHGB stream kind {kind}")
        if n_chunks > 4096:
            raise GltfError("too many LHGB stream chunks")
        meta = None
        if meta_comp:
            if meta_uncomp > MAX_JSON_BYTES:
                raise GltfError("LHGB stream metadata exceeds the import limit")
            meta_raw = zstd_decompress(_read(stream, meta_comp), max_output_size=meta_uncomp)
            if len(meta_raw) != meta_uncomp:
                raise GltfError("LHGB stream metadata length mismatch")
            dt = (_LHGB_POS_META if kind == _LHGB_STREAM_POS else
                  _LHGB_POS2_META if kind == _LHGB_STREAM_POS2 else
                  _LHGB_NRM2_META if kind == _LHGB_STREAM_NRM2 else
                  _LHGB_COL_META if kind == _LHGB_STREAM_COL else _LHGB_SIMPLE_META)
            if meta_uncomp % dt.itemsize:
                raise GltfError("misaligned LHGB accessor metadata")
            meta = np.frombuffer(meta_raw, dtype=dt)
            cursor = 0
            for rec in meta:
                acc_idx = int(rec["acc"])
                off = int(rec["offset"])
                cnt = int(rec["count"])
                if off != cursor or cnt < 1 or off + cnt > total_elems:
                    raise GltfError("invalid LHGB accessor table layout")
                if acc_idx in accessor_map:
                    raise GltfError(f"duplicate LHGB accessor mapping {acc_idx}")
                extra = int(rec["width"]) if kind == _LHGB_STREAM_COL else 0
                accessor_map[acc_idx] = (kind, off, cnt, extra)
                cursor += cnt
            if cursor != total_elems:
                raise GltfError("LHGB accessor table does not match stream length")

        ctab_size = n_chunks * _LHGB_CHUNK.size
        if ctab_size > data_total:
            raise GltfError("truncated LHGB chunk directory")
        ctab = _read(stream, ctab_size)
        chunk_defs = [_LHGB_CHUNK.unpack_from(ctab, i * _LHGB_CHUNK.size) for i in range(n_chunks)]
        if ctab_size + sum(c[5] for c in chunk_defs) != data_total:
            raise GltfError("LHGB chunk sizes do not match stream length")
        chunks = []
        cursor = 0
        for c_off, c_cnt, nbytes, cflags, _, c_comp in chunk_defs:
            checkpoint()
            if c_off != cursor or c_off + c_cnt > total_elems:
                raise GltfError("invalid LHGB chunk bounds")
            blob = _read(stream, c_comp)
            chunks.append((c_off, c_cnt, nbytes, cflags, blob))
            cursor += c_cnt
        if cursor != total_elems:
            raise GltfError("LHGB chunks do not cover stream length")
        entry = {"kind": kind, "param": param, "total_elems": total_elems, "meta": meta, "chunks": chunks}
        streams[kind] = entry
        if kind == _LHGB_STREAM_RAW:
            raw_stream = entry

    return doc, _CompressedGltfBinary(streams, accessor_map, raw_stream, total_payload)


# ------------------------------------------------------------------ LH v2 compressed geometry primitives


def encode_esc_i8_deltas(values):
    """1D delta -> int8 ([-127..127], -128 escape) + ZigZag byte-plane int32 escapes."""
    flat = np.asarray(values, dtype=np.int32).ravel()
    if not flat.size:
        return 0, 1, b"", b""
    d = np.empty_like(flat)
    d[0] = flat[0]
    d[1:] = flat[1:] - flat[:-1]
    is_esc = (d < -127) | (d > 127)
    small = np.where(is_esc, -128, d).astype(np.int8)
    esc = d[is_esc]
    n_esc = int(len(esc))
    if n_esc:
        zz = ((esc << np.int32(1)) ^ (esc >> np.int32(31))).view(np.uint32)
        mx = int(zz.max())
        nb = 1 if mx <= 0xFF else (2 if mx <= 0xFFFF else (3 if mx <= 0xFFFFFF else 4))
        esc_bytes = np.ascontiguousarray(zz.view(np.uint8).reshape(n_esc, 4)[:, :nb].T).tobytes()
    else:
        nb = 1
        esc_bytes = b""
    return n_esc, nb, small.tobytes(), esc_bytes


def decode_esc_i8_deltas_into(small_buf, esc_buf, esc_nb, n_esc, out_i32, *, check=None):
    """Decode escape-coded int8 deltas directly into out_i32."""
    count = len(out_i32)
    if count == 0:
        return
    if len(small_buf) != count or esc_nb not in (1, 2, 3, 4) or len(esc_buf) != n_esc * esc_nb:
        raise ValueError("invalid escape-coded delta payload")
    small = np.frombuffer(small_buf, dtype=np.int8)
    if check is not None:
        check()
    out_i32[:] = small
    if n_esc:
        planes = np.frombuffer(esc_buf, dtype=np.uint8).reshape(esc_nb, n_esc)
        tmp = np.zeros((n_esc, 4), dtype=np.uint8)
        for b in range(esc_nb):
            tmp[:, b] = planes[b]
        z = tmp.view(np.uint32).ravel()
        sign = -(z & np.uint32(1)).view(np.int32)
        esc = (z >> np.uint32(1)).view(np.int32) ^ sign
        mask = small == -128
        if int(mask.sum()) != n_esc:
            raise ValueError("escape count mismatch in delta stream")
        out_i32[mask] = esc
    if check is not None:
        check()
    np.cumsum(out_i32, dtype=np.int32, out=out_i32)


def encode_hwm_indices(values, start=0):
    """High-water-mark index coding for vertices numbered in order of first use: d = hwm - index, where hwm (one past
    the largest index so far, at least start) is the next new vertex. d == 0 is a new vertex; d >= 255 is the byte
    255 plus the value in ZigZag-free byte-plane escapes. Returns (n_esc, esc_nb, small_bytes, esc_bytes)."""
    flat = np.asarray(values, dtype=np.int64).ravel()
    if not flat.size:
        return 0, 1, b"", b""
    hwm = np.empty_like(flat)
    hwm[0] = start
    np.maximum.accumulate(flat[:-1] + 1, out=hwm[1:])
    np.maximum(hwm[1:], start, out=hwm[1:])
    d = hwm - flat
    if int(d.min()) < 0:
        raise ValueError("indices are not numbered in order of first use")
    is_esc = d >= 255
    small = np.where(is_esc, 255, d).astype(np.uint8)
    esc = d[is_esc].astype(np.uint32)
    n_esc = int(len(esc))
    if n_esc:
        mx = int(esc.max())
        nb = 1 if mx <= 0xFF else (2 if mx <= 0xFFFF else (3 if mx <= 0xFFFFFF else 4))
        esc_bytes = np.ascontiguousarray(esc.view(np.uint8).reshape(n_esc, 4)[:, :nb].T).tobytes()
    else:
        nb = 1
        esc_bytes = b""
    return n_esc, nb, small.tobytes(), esc_bytes


def decode_hwm_indices_into(small_buf, esc_buf, esc_nb, n_esc, start, out_i32, *, check=None):
    """Decode encode_hwm_indices directly into out_i32: index = start + (new vertices before it) - d, so a new vertex
    (d == 0) is the next one. Cache-tiled passes with out-of-place int32 prefix sums (numpy releases the GIL there,
    not in casting or in-place accumulates), no per-index Python work."""
    count = len(out_i32)
    if count == 0:
        return
    if len(small_buf) != count or esc_nb not in (1, 2, 3, 4) or len(esc_buf) != n_esc * esc_nb:
        raise ValueError("invalid high-water-mark index payload")
    d8 = np.frombuffer(small_buf, dtype=np.uint8)
    esc = None
    if n_esc:
        planes = np.frombuffer(esc_buf, dtype=np.uint8).reshape(esc_nb, n_esc)
        tmp = np.zeros((n_esc, 4), dtype=np.uint8)
        for b in range(esc_nb):
            tmp[:, b] = planes[b]
        esc = tmp.view(np.uint32).ravel()
        if int(esc.max()) > 0x7FFFFFFF:
            raise ValueError("high-water-mark index escape out of range")
        esc = esc.view(np.int32)
    tile = min(_CODEC_TILE, count)
    is_new = np.empty(tile, dtype=np.int32)
    dist = np.empty(tile, dtype=np.int32) if n_esc else None
    esc_mask = np.empty(tile, dtype=bool) if n_esc else None
    hwm = int(start)
    e_cur = 0
    for s in range(0, count, tile):
        if check is not None:
            check()
        e = min(s + tile, count)
        m = e - s
        dt = d8[s:e]
        o = out_i32[s:e]
        nw = is_new[:m]
        np.equal(dt, 0, out=nw, casting="unsafe")
        last = int(nw[-1])
        nw[0] += hwm                              # exclusive prefix sum of new vertices, offset by hwm
        o[0] = hwm
        if m > 1:
            np.add.accumulate(nw[:-1], out=o[1:])
        hwm = int(o[-1]) + last
        if esc is None:
            np.subtract(o, dt, out=o)
            continue
        dv = dist[:m]
        np.copyto(dv, dt, casting="unsafe")
        em = esc_mask[:m]
        np.equal(dt, 255, out=em)
        k = int(np.count_nonzero(em))
        if k:
            if e_cur + k > n_esc:
                raise ValueError("escape count mismatch in index stream")
            dv[em] = esc[e_cur:e_cur + k]
            e_cur += k
        o -= dv
    if e_cur != n_esc:
        raise ValueError("escape count mismatch in index stream")


def quantize_positions_axes(pos, bits3):
    """Quantize (N, 3) float positions with per-axis bit depths (bx, by, bz) in 0..16."""
    p = np.asarray(pos, dtype=np.float64)
    bx, by, bz = (int(bits3[0]), int(bits3[1]), int(bits3[2]))
    if not len(p):
        return np.empty((0, 3), dtype=np.uint16), np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64), (bx, by, bz)
    lo = p.min(axis=0)
    hi = p.max(axis=0)
    span = hi - lo
    q = np.zeros((len(p), 3), dtype=np.uint16)
    actual_bits = [bx, by, bz]
    for c in range(3):
        bc = actual_bits[c]
        if span[c] <= 0.0 or bc <= 0:
            actual_bits[c] = 0
            span[c] = 0.0
        else:
            maxv = float((1 << bc) - 1)
            q[:, c] = np.rint(np.clip((p[:, c] - lo[c]) / span[c], 0.0, 1.0) * maxv).astype(np.uint16)
    return q, lo, span, tuple(actual_bits)


def encode_pos_esc_i8(q_u16, bits3):
    """Per-axis modular 1D delta -> uint8 (bits<=8) or escape-coded int8 + ZigZag u16 byte-planes (9..16)."""
    q = np.asarray(q_u16, dtype=np.uint16)
    n = len(q)
    if n == 0:
        return b"", b"", (0, 0, 0)
    sm_parts = []
    esc_parts = []
    esc_counts = [0, 0, 0]
    for c in range(3):
        b = int(bits3[c])
        if b == 0:
            continue
        if b <= 8:
            mask = (1 << b) - 1
            col = q[:, c].astype(np.uint8)
            d = np.empty(n, dtype=np.uint8)
            d[0] = col[0] & mask
            d[1:] = (col[1:] - col[:-1]) & mask
            sm_parts.append(d.tobytes())
        elif b <= 16:
            col = q[:, c]
            if b == 16:
                dq = np.empty(n, dtype=np.uint16)
                dq[0] = col[0]
                dq[1:] = col[1:] - col[:-1]
                ds = dq.view(np.int16)
            else:
                mask = (1 << b) - 1
                half = 1 << (b - 1)
                mod = 1 << b
                ds = np.empty(n, dtype=np.int16)
                ds[0] = col[0].astype(np.int16)
                dm = (col[1:].astype(np.int32) - col[:-1].astype(np.int32)) & mask
                dm = np.where(dm >= half, dm - mod, dm)
                ds[1:] = dm.astype(np.int16)
            is_esc = (ds < -127) | (ds > 127)
            sm = np.where(is_esc, -128, ds).astype(np.int8)
            sm_parts.append(sm.tobytes())
            esc = ds[is_esc]
            esc_counts[c] = int(len(esc))
            if len(esc):
                zz = ((esc << np.int16(1)) ^ (esc >> np.int16(15))).view(np.uint16)
                esc_parts.append(np.ascontiguousarray(zz.view(np.uint8).reshape(len(esc), 2).T).tobytes())
        else:
            raise ValueError(f"unsupported position bit width: {b}")
    return b"".join(sm_parts), b"".join(esc_parts), tuple(esc_counts)


def decode_pos_esc_i8_into(small_buf, esc_buf, esc_counts, count, lo, span, bits3, out_f32, *, check=None):
    """Fused L2-cache-friendly decode of per-axis escape-coded positions directly into out_f32 (count, 3). The prefix
    sums run out of place on int32 tiles: numpy holds the GIL through in-place or casting accumulates, and the decode
    jobs of one model run on threads side by side."""
    if count == 0:
        return
    n_active = sum(1 for b in bits3 if b > 0)
    tot_esc = int(esc_counts[0]) + int(esc_counts[1]) + int(esc_counts[2])
    if len(small_buf) != count * n_active or len(esc_buf) != tot_esc * 2:
        raise ValueError("invalid escape-coded position payload")
    sm_mv = memoryview(small_buf)
    esc_mv = memoryview(esc_buf)
    sm_cur = 0
    esc_cur = 0
    tile = min(_CODEC_TILE, count)
    d32 = np.empty(tile, dtype=np.int32)
    q32 = np.empty(tile, dtype=np.int32)
    for c in range(3):
        if check is not None:
            check()
        b = int(bits3[c])
        lo_c = np.float32(float(lo[c]))
        if b == 0:
            out_f32[:, c] = lo_c
            continue
        if b > 16:
            raise ValueError(f"unsupported position bit width: {b}")
        scale_c = np.float32(float(span[c]) / float((1 << b) - 1))
        mask = np.int32((1 << b) - 1)
        col = np.frombuffer(sm_mv[sm_cur:sm_cur + count], dtype=np.uint8 if b <= 8 else np.int8)
        sm_cur += count
        ne = int(esc_counts[c]) if b > 8 else 0
        e_vals = None
        if ne:
            ep = np.frombuffer(esc_mv[esc_cur:esc_cur + ne * 2], dtype=np.uint8).reshape(2, ne)
            esc_cur += ne * 2
            et = np.empty((ne, 2), dtype=np.uint8)
            et[:, 0] = ep[0]
            et[:, 1] = ep[1]
            ez = et.view(np.uint16).ravel()
            esign = -(ez & np.uint16(1)).view(np.int16)
            e_vals = (ez >> np.uint16(1)).view(np.int16) ^ esign
        carry = 0
        e_off = 0
        for s in range(0, count, tile):
            if check is not None:
                check()
            e = min(s + tile, count)
            m = e - s
            sl = col[s:e]
            d = d32[:m]
            q = q32[:m]
            np.copyto(d, sl, casting="unsafe")
            if e_vals is not None:
                em = sl == -128
                cnt_e = int(np.count_nonzero(em))
                if cnt_e:
                    if e_off + cnt_e > ne:
                        raise ValueError("position escape overflow")
                    d[em] = e_vals[e_off:e_off + cnt_e]
                    e_off += cnt_e
            if carry:
                d[0] += carry
            np.add.accumulate(d, out=q)
            np.bitwise_and(q, mask, out=q)        # modular: the deltas are taken modulo 2**b
            carry = int(q[-1])
            dst = out_f32[s:e, c]
            np.multiply(q, scale_c, out=dst, dtype=np.float32, casting="unsafe")
            dst += lo_c
        if e_off != ne:
            raise ValueError("position escape count mismatch")


def _build_dual_adj(faces, n_verts):
    T = len(faces)
    if T == 0:
        return np.empty((0, 3), dtype=np.int32)
    u = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0]]).astype(np.int64)
    v = np.concatenate([faces[:, 2], faces[:, 0], faces[:, 1]]).astype(np.int64)
    lo = np.minimum(u, v)
    hi = np.maximum(u, v)
    keys = lo * max(int(n_verts), 1) + hi
    order = np.argsort(keys, kind="mergesort")
    ks = keys[order]
    same = ks[1:] == ks[:-1]
    if len(same) > 1:
        pair_idx = np.flatnonzero(same & np.concatenate([[True], ~same[:-1]]) & np.concatenate([~same[1:], [True]]))
    else:
        pair_idx = np.flatnonzero(same)
    h1 = order[pair_idx]
    h2 = order[pair_idx + 1]
    opp = (u[h1] == v[h2]) & (v[h1] == u[h2])
    h1 = h1[opp]
    h2 = h2[opp]
    twin = np.full(3 * T, -1, dtype=np.int32)
    twin[h1] = h2
    twin[h2] = h1
    return twin.reshape(3, T).T


def encode_strip_lifo(faces, n_verts, *, chunk_tris=750_000):
    """LIFO boundary-hugging strip encoder with first-use vertex renumbering and parallel chunk splits.

    Returns (v_old_of_new (int32), chunks) where each chunk is:
      (tri_off, tri_cnt, next_v_start, ops_bytes, n_old, n_esc, esc_nb, small_bytes, esc_bytes).
    Every chunk begins on an OP_S strip start so chunks decode independently in parallel.
    """
    faces_i32 = np.ascontiguousarray(faces, dtype=np.int32).reshape(-1, 3)
    T = len(faces_i32)
    if T == 0:
        return np.empty(0, dtype=np.int32), []
    twin = _build_dual_adj(faces_i32, n_verts)
    f0 = faces_i32[:, 0].tolist()
    f1 = faces_i32[:, 1].tolist()
    f2 = faces_i32[:, 2].tolist()
    t0, t1, t2 = twin[:, 0], twin[:, 1], twin[:, 2]
    nt0 = np.where(t0 >= 0, t0 % T, -1).tolist(); ns0 = np.where(t0 >= 0, t0 // T, 0).tolist()
    nt1 = np.where(t1 >= 0, t1 % T, -1).tolist(); ns1 = np.where(t1 >= 0, t1 // T, 0).tolist()
    nt2 = np.where(t2 >= 0, t2 % T, -1).tolist(); ns2 = np.where(t2 >= 0, t2 // T, 0).tolist()

    visited = bytearray(T)
    v_map = [-1] * n_verts
    next_v = 0
    v_old_of_new = []

    chunks = []
    cur_tri_off = 0
    cur_nv_start = 0
    cur_ops = bytearray()
    cur_old = []

    frontier = []
    seed_cursor = 0
    out_i = 0

    def _flush():
        nonlocal cur_tri_off, cur_nv_start, cur_ops, cur_old
        if not cur_ops:
            return
        n_old = len(cur_old)
        n_esc, esc_nb, sm_b, esc_b = encode_esc_i8_deltas(cur_old)
        chunks.append((cur_tri_off, len(cur_ops), cur_nv_start, bytes(cur_ops), n_old, n_esc, esc_nb, sm_b, esc_b))
        cur_tri_off += len(cur_ops)
        cur_nv_start = next_v
        cur_ops = bytearray()
        cur_old = []

    def get_tri_verts(t, rot):
        if rot == 0:
            return f0[t], f1[t], f2[t]
        if rot == 1:
            return f1[t], f2[t], f0[t]
        return f2[t], f0[t], f1[t]

    def get_nbr(t, rot, which):
        s = (rot + which) % 3
        if s == 0:
            return nt0[t], ns0[t]
        if s == 1:
            return nt1[t], ns1[t]
        return nt2[t], ns2[t]

    def opp_vert(t, s):
        return f0[t] if s == 0 else (f1[t] if s == 1 else f2[t])

    def map_v(ov):
        nonlocal next_v
        nv = v_map[ov]
        if nv >= 0:
            return nv, False
        nv = next_v
        next_v += 1
        v_map[ov] = nv
        v_old_of_new.append(ov)
        return nv, True

    while out_i < T:
        if len(cur_ops) >= chunk_tris:
            _flush()
        t = -1
        while frontier:
            cand = frontier.pop()
            if not visited[cand]:
                t = cand
                break
        if t < 0:
            while seed_cursor < T and visited[seed_cursor]:
                seed_cursor += 1
            t = seed_cursor
        visited[t] = 1
        rot = 0
        for r in range(3):
            nt_ab, _ = get_nbr(t, r, 2)
            if nt_ab >= 0 and visited[nt_ab]:
                rot = r
                break
        else:
            for r in range(3):
                nt_bc, _ = get_nbr(t, r, 0)
                if nt_bc >= 0 and not visited[nt_bc]:
                    rot = r
                    break
        oa, ob, oc = get_tri_verts(t, rot)
        na, a_new = map_v(oa)
        nb, b_new = map_v(ob)
        nc, c_new = map_v(oc)
        cur_ops.append(2 | (4 if c_new else 0) | (8 if a_new else 0) | (16 if b_new else 0))
        if not a_new:
            cur_old.append(na)
        if not b_new:
            cur_old.append(nb)
        if not c_new:
            cur_old.append(nc)
        out_i += 1
        nt_ab, _ = get_nbr(t, rot, 2)
        if nt_ab >= 0 and not visited[nt_ab]:
            frontier.append(nt_ab)
        cur_t, cur_rot = t, rot
        prefer_dir = 0
        while len(cur_ops) < chunk_tris:
            r_t, r_s = get_nbr(cur_t, cur_rot, 0)
            l_t, l_s = get_nbr(cur_t, cur_rot, 1)
            can_r = r_t >= 0 and not visited[r_t]
            can_l = l_t >= 0 and not visited[l_t]
            if not can_r and not can_l:
                break
            if can_r and can_l:
                vr = v_map[opp_vert(r_t, r_s)] >= 0
                vl = v_map[opp_vert(l_t, l_s)] >= 0
                if vr != vl:
                    choose = 0 if vr else 1
                else:
                    rn0, rn1, rn2 = nt0[r_t], nt1[r_t], nt2[r_t]
                    rv = (rn0 < 0 or visited[rn0]) + (rn1 < 0 or visited[rn1]) + (rn2 < 0 or visited[rn2])
                    ln0, ln1, ln2 = nt0[l_t], nt1[l_t], nt2[l_t]
                    lv = (ln0 < 0 or visited[ln0]) + (ln1 < 0 or visited[ln1]) + (ln2 < 0 or visited[ln2])
                    choose = (0 if rv > lv else 1) if rv != lv else prefer_dir
                frontier.append(l_t if choose == 0 else r_t)
            elif can_r:
                choose = 0
            else:
                choose = 1
            if choose == 0:
                nxt_t = r_t
                nxt_rot = (r_s + 1) % 3
                visited[nxt_t] = 1
                _, _, ox = get_tri_verts(nxt_t, nxt_rot)
                nx, x_new = map_v(ox)
                cur_ops.append(0 | (4 if x_new else 0))
                if not x_new:
                    cur_old.append(nx)
                out_i += 1
                cur_t, cur_rot = nxt_t, nxt_rot
                prefer_dir = 1
            else:
                nxt_t = l_t
                nxt_rot = (l_s + 1) % 3
                visited[nxt_t] = 1
                _, _, ox = get_tri_verts(nxt_t, nxt_rot)
                nx, x_new = map_v(ox)
                cur_ops.append(1 | (4 if x_new else 0))
                if not x_new:
                    cur_old.append(nx)
                out_i += 1
                cur_t, cur_rot = nxt_t, nxt_rot
                prefer_dir = 0
    _flush()
    return np.asarray(v_old_of_new, dtype=np.int32), chunks


def decode_strip_chunk_into(ops_buf, small_buf, esc_buf, n_old, n_esc, esc_nb, next_v_start, out_faces, *, check=None):
    """L2-cache-tiled 100% vectorized NumPy strip decoder writing directly into out_faces (T, 3)."""
    T = len(out_faces)
    if T == 0:
        return
    if len(ops_buf) != T:
        raise ValueError("invalid strip ops length")
    ops = np.frombuffer(ops_buf, dtype=np.uint8)
    if (ops[0] & 3) != 2:
        raise ValueError("strip chunk must begin with an OP_S start triangle")
    if n_old:
        old_refs = np.empty(n_old, dtype=np.int32)
        decode_esc_i8_deltas_into(small_buf, esc_buf, esc_nb, n_esc, old_refs, check=check)
    else:
        old_refs = np.empty(0, dtype=np.int32)

    tile = min(_CODEC_TILE, T)
    idx_base = np.arange(tile, dtype=np.int32)
    next_v = int(next_v_start)
    old_cur = 0
    prev_a = np.int32(0)
    prev_b = np.int32(0)
    prev_c = np.int32(0)

    for start in range(0, T, tile):
        if check is not None:
            check()
        end = min(start + tile, T)
        m = end - start
        op = ops[start:end]
        kind = op & 3
        is_s = kind == 2
        s_idx = np.flatnonzero(is_s)
        n_s = len(s_idx)

        s_before = np.cumsum(is_s, dtype=np.int32)
        c_pos = idx_base[:m] + (s_before << 1)
        M = m + 2 * n_s
        is_new = np.zeros(M, dtype=bool)
        is_new[c_pos] = (op & 4) != 0
        if n_s:
            s_base = c_pos[s_idx] - 2
            is_new[s_base] = (op[s_idx] & 8) != 0
            is_new[s_base + 1] = (op[s_idx] & 16) != 0

        tokens = np.empty(M, dtype=np.int32)
        n_new = int(is_new.sum())
        n_old_tile = M - n_new
        if old_cur + n_old_tile > n_old:
            raise ValueError("strip old_refs underflow")
        tokens[is_new] = np.arange(next_v, next_v + n_new, dtype=np.int32)
        next_v += n_new
        if n_old_tile:
            tokens[~is_new] = old_refs[old_cur:old_cur + n_old_tile]
            old_cur += n_old_tile

        c = tokens[c_pos]
        idx = idx_base[:m]

        write_a = (kind == 0) | is_s
        src_a = np.empty(m + 1, dtype=np.int32)
        src_a[0] = prev_a
        r_idx = np.flatnonzero(kind == 0)
        if len(r_idx):
            if r_idx[0] == 0:
                src_a[1] = prev_c
                if len(r_idx) > 1:
                    src_a[r_idx[1:] + 1] = c[r_idx[1:] - 1]
            else:
                src_a[r_idx + 1] = c[r_idx - 1]
        if n_s:
            src_a[s_idx + 1] = tokens[s_base]
        a = src_a[np.maximum.accumulate(np.where(write_a, idx + 1, 0))]

        write_b = (kind == 1) | is_s
        src_b = np.empty(m + 1, dtype=np.int32)
        src_b[0] = prev_b
        l_idx = np.flatnonzero(kind == 1)
        if len(l_idx):
            if l_idx[0] == 0:
                src_b[1] = prev_c
                if len(l_idx) > 1:
                    src_b[l_idx[1:] + 1] = c[l_idx[1:] - 1]
            else:
                src_b[l_idx + 1] = c[l_idx - 1]
        if n_s:
            src_b[s_idx + 1] = tokens[s_base + 1]
        b = src_b[np.maximum.accumulate(np.where(write_b, idx + 1, 0))]

        dst = out_faces[start:end]
        dst[:, 0] = a
        dst[:, 1] = b
        dst[:, 2] = c
        prev_a, prev_b, prev_c = a[-1], b[-1], c[-1]
    if old_cur != n_old:
        raise ValueError("strip old_refs count mismatch")


_NRM_BLOCK = 1 << 20      # faces per scatter block; fixed so results do not depend on the thread count
_NRM_TILE = 16384
_NRM_ONES = None
_NRM_INDPTR = None


def _nrm_block_normals(pos, faces, check):
    """Area-weighted normal sums of one face block: (first vertex, (window, 3) float32 sums)."""
    global _NRM_ONES, _NRM_INDPTR
    from scipy.sparse import csc_array

    n = len(faces)
    fn = np.empty((n, 3), dtype=np.float32)
    for ts in range(0, n, _NRM_TILE):
        if check is not None:
            check()
        te = min(ts + _NRM_TILE, n)
        g = np.take(pos, faces[ts:te].ravel(), axis=0).reshape(te - ts, 3, 3)
        e1 = g[:, 1] - g[:, 0]
        e2 = g[:, 2] - g[:, 0]
        o = fn[ts:te]
        np.multiply(e1[:, 1], e2[:, 2], out=o[:, 0])
        o[:, 0] -= e1[:, 2] * e2[:, 1]
        np.multiply(e1[:, 2], e2[:, 0], out=o[:, 1])
        o[:, 1] -= e1[:, 0] * e2[:, 2]
        np.multiply(e1[:, 0], e2[:, 1], out=o[:, 2])
        o[:, 2] -= e1[:, 1] * e2[:, 0]
    if _NRM_INDPTR is None:
        _NRM_ONES = np.ones(3 * _NRM_BLOCK, dtype=np.float32)
        _NRM_INDPTR = np.arange(0, 3 * _NRM_BLOCK + 1, 3, dtype=np.int32)
    lo = int(faces.min())
    hi = int(faces.max())
    idx = faces.ravel()
    if lo:
        idx = idx - np.int32(lo)
    if check is not None:
        check()
    # Vertex-by-face incidence (CSC: three entries per face column) times face normals: a C scatter-add.
    inc = csc_array((_NRM_ONES[:3 * n], idx, _NRM_INDPTR[:n + 1]), shape=(hi - lo + 1, n))
    return lo, inc @ fn


def _nrm_unit_rows(nrm, s, e, check):
    for ts in range(s, e, _NRM_TILE):
        if check is not None:
            check()
        sl = nrm[ts:min(ts + _NRM_TILE, e)]
        x, y, z = sl[:, 0], sl[:, 1], sl[:, 2]
        length = np.sqrt(x * x + y * y + z * z)
        good = length > np.float32(1e-20)
        if good.all():
            sl /= length[:, None]
        else:
            np.divide(sl, length[:, None], out=sl, where=good[:, None])
            sl[~good] = (0.0, 0.0, 1.0)


def compute_smooth_normals(pos, faces, *, threads=1, check=None, out=None):
    """Area-weighted smooth vertex normals (float32), (0, 0, 1) where a vertex has no area; into out if given.

    Faces are summed in fixed blocks of _NRM_BLOCK, block results added in block order, so the result is the same
    for any thread count (the encoder relies on matching the loader bit for bit)."""
    nv = len(pos)
    nf = len(faces)
    nrm = out if out is not None else np.empty((nv, 3), dtype=np.float32)
    if nv == 0:
        return nrm
    if nf == 0:
        nrm[:] = (0.0, 0.0, 1.0)
        return nrm
    pos = np.ascontiguousarray(pos, dtype=np.float32)
    faces = np.ascontiguousarray(faces, dtype=np.int32).reshape(-1, 3)
    if nf <= _NRM_BLOCK:
        lo, part = _nrm_block_normals(pos, faces, check)
        if lo == 0 and len(part) == nv and out is None:
            nrm = part
        else:
            nrm[:lo] = 0.0
            nrm[lo:lo + len(part)] = part
            nrm[lo + len(part):] = 0.0
    else:
        starts = range(0, nf, _NRM_BLOCK)
        job = lambda s: _nrm_block_normals(pos, faces[s:s + _NRM_BLOCK], check)  # noqa: E731
        nrm[:] = 0.0
        if threads > 1:
            with ThreadPoolExecutor(max_workers=min(threads, len(starts)), thread_name_prefix="nrm") as pool:
                for lo, part in pool.map(job, starts):
                    nrm[lo:lo + len(part)] += part
        else:
            for s in starts:
                lo, part = job(s)
                nrm[lo:lo + len(part)] += part
    if threads > 1 and nv >= 400_000:
        nw = min(threads, 8)
        vb = np.linspace(0, nv, nw + 1, dtype=np.int64)
        with ThreadPoolExecutor(max_workers=nw, thread_name_prefix="nrm-u") as pool:
            list(pool.map(lambda i: _nrm_unit_rows(nrm, int(vb[i]), int(vb[i + 1]), check), range(nw)))
    else:
        _nrm_unit_rows(nrm, 0, nv, check)
    return nrm


def oct_quantize(nrm, bits=8):
    """Quantize unit normals to (N, 2) int16 octahedral coordinates in [-maxv, maxv]."""
    n = np.asarray(nrm, dtype=np.float32)
    if not len(n):
        return np.empty((0, 2), dtype=np.int16)
    x, y, z = n[:, 0], n[:, 1], n[:, 2]
    l1 = np.abs(x) + np.abs(y) + np.abs(z)
    safe = np.where(l1 < np.float32(1e-12), np.float32(1.0), l1)
    ox = x / safe
    oy = y / safe
    neg = z < np.float32(0.0)
    if np.any(neg):
        nx = (np.float32(1.0) - np.abs(oy[neg])) * np.where(ox[neg] >= np.float32(0.0), np.float32(1.0), np.float32(-1.0))
        ny = (np.float32(1.0) - np.abs(ox[neg])) * np.where(oy[neg] >= np.float32(0.0), np.float32(1.0), np.float32(-1.0))
        ox[neg] = nx
        oy[neg] = ny
    maxv = (1 << (bits - 1)) - 1
    oq = np.empty((len(n), 2), dtype=np.int16)
    oq[:, 0] = np.clip(np.rint(ox * maxv), -maxv, maxv).astype(np.int16)
    oq[:, 1] = np.clip(np.rint(oy * maxv), -maxv, maxv).astype(np.int16)
    return oq


def encode_oct_nrm_residual(nrm_orig, nrm_smooth, bits=8, deadzone_deg=1.2):
    """Sparse octahedral residual (nrm_orig - nrm_smooth) with deadzone -> escape-coded int8."""
    n = len(nrm_orig)
    if n == 0:
        return b"", b"", (0, 0)
    oq0 = oct_quantize(nrm_orig, bits=bits)
    oq_sm = oct_quantize(nrm_smooth, bits=bits)
    res = (oq0.astype(np.int32) - oq_sm.astype(np.int32)).astype(np.int16)
    if deadzone_deg > 0.0:
        cos_thr = np.float32(np.cos(np.radians(deadzone_deg)))
        dots = (nrm_orig[:, 0] * nrm_smooth[:, 0]
                + nrm_orig[:, 1] * nrm_smooth[:, 1]
                + nrm_orig[:, 2] * nrm_smooth[:, 2])
        res[dots >= cos_thr] = 0
    sm_parts = []
    esc_parts = []
    esc_counts = [0, 0]
    for c in range(2):
        col = res[:, c]
        is_esc = (col < -127) | (col > 127)
        sm = np.where(is_esc, -128, col).astype(np.int8)
        sm_parts.append(sm.tobytes())
        esc = col[is_esc]
        esc_counts[c] = int(len(esc))
        if len(esc):
            zz = ((esc << np.int16(1)) ^ (esc >> np.int16(15))).view(np.uint16)
            esc_parts.append(np.ascontiguousarray(zz.view(np.uint8).reshape(len(esc), 2).T).tobytes())
    return b"".join(sm_parts), b"".join(esc_parts), tuple(esc_counts)


def decode_oct_nrm_residual_into(small_buf, esc_buf, esc_counts, nrm_smooth, bits, out_nrm, *, check=None):
    """Apply sparse octahedral residuals onto smooth normals, only unfolding the vertices that carry one.

    nrm_smooth=None: out_nrm already holds the smooth normals and is patched in place."""
    n = len(out_nrm)
    if n == 0:
        return
    if bits not in (8, 9, 10, 11, 12):
        raise ValueError(f"unsupported residual normal bit width: {bits}")
    ex, ey = int(esc_counts[0]), int(esc_counts[1])
    if len(small_buf) != n * 2 or len(esc_buf) != (ex + ey) * 2:
        raise ValueError("invalid normal residual payload")
    if nrm_smooth is not None:
        out_nrm[:] = nrm_smooth
    sm = np.frombuffer(small_buf, dtype=np.int8).reshape(2, n)
    if check is not None:
        check()
    nz = np.flatnonzero(np.bitwise_or(sm[0], sm[1]))
    res = [sm[0][nz].astype(np.int32), sm[1][nz].astype(np.int32)]
    esc_mv = memoryview(esc_buf)
    e_cur = 0
    for c, ne in ((0, ex), (1, ey)):
        if not ne:
            continue
        ep = np.frombuffer(esc_mv[e_cur:e_cur + ne * 2], dtype=np.uint8).reshape(2, ne)
        e_cur += ne * 2
        et = np.empty((ne, 2), dtype=np.uint8)
        et[:, 0] = ep[0]
        et[:, 1] = ep[1]
        ez = et.view(np.uint16).ravel()
        esign = -(ez & np.uint16(1)).view(np.int16)
        vals = (ez >> np.uint16(1)).view(np.int16) ^ esign
        em = res[c] == -128
        if int(em.sum()) != ne:
            raise ValueError("normal residual escape mismatch")
        res[c][em] = vals
    if not len(nz):
        return
    if check is not None:
        check()
    maxv = (1 << (bits - 1)) - 1
    inv = np.float32(1.0 / float(maxv))
    oq_sm = oct_quantize(out_nrm[nz], bits=bits)
    res[0] += oq_sm[:, 0]
    res[1] += oq_sm[:, 1]
    q0 = np.clip(res[0], -maxv, maxv).astype(np.int16)
    q1 = np.clip(res[1], -maxv, maxv).astype(np.int16)
    patched = np.empty((len(nz), 3), dtype=np.float32)
    _oct_unfold_tile(q0, q1, inv, -32768, patched)
    out_nrm[nz] = patched
