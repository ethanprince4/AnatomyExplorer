"""Tiny owned glTF fixtures. Exercise limits by reducing them, never by loading large files."""
import base64
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from app import gltf_data as gd
from app.gltf import Gltf
from app.load_control import LoadCancelled, LoadToken, load_scope
from app.viewer import gltf_loader as gl
from tests.general_fixtures import write_fixture_model


def _uri(blob):
    return "data:application/octet-stream;base64," + base64.b64encode(blob).decode("ascii")


def _chunk(tag, blob):
    body = blob + (b" " if tag == b"JSON" else b"\0") * (-len(blob) % 4)
    return struct.pack("<I4s", len(body), tag) + body


def _glb(path, doc, binary, *, extra=b""):
    chunks = _chunk(b"JSON", json.dumps(doc).encode()) + _chunk(b"BIN\0", binary) + extra
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 12 + len(chunks)) + chunks)
    return path


def _quad():
    pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], "<f4")
    binary = pos.tobytes() + struct.pack("<4I", 0, 1, 2, 3)
    return {
        "asset": {"version": "2.0"}, "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"mode": 5, "attributes": {"POSITION": 0}, "indices": 1}]}],
        "buffers": [{"byteLength": len(binary)}],
        "bufferViews": [{"buffer": 0, "byteLength": 48}, {"buffer": 0, "byteOffset": 48, "byteLength": 16}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3"},
                      {"bufferView": 1, "componentType": 5125, "count": 4, "type": "SCALAR"}],
    }, binary


class ImportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "fixture.glb"
        self.doc, self.binary = _quad()

    def save(self):
        return _glb(self.path, self.doc, self.binary)

    def test_product_fixture_and_instancing(self):
        write_fixture_model(self.path)
        view = gl.load(self.path)
        world = Gltf(self.path).primitives()
        self.assertEqual(len(world), 2)
        self.assertEqual(view.scene_roots, [0, 1])
        p = view.meshes[0].primitives[0]
        np.testing.assert_array_equal(world[0].pos, p.attributes["POSITION"])
        np.testing.assert_array_equal(world[0].idx.ravel(), p.indices)
        np.testing.assert_allclose(world[1].pos, world[0].pos * .5 + [.6, .1, 0], atol=1e-7)
        with patch.object(gd, "MAX_GEOMETRY_BYTES", 8 * 19 * 4 + 36 * 4):
            with self.assertRaisesRegex(gd.GltfError, "expanded mesh"):
                gl.load(self.path)
        with patch.object(gd, "MAX_PARTS", 1):
            with self.assertRaisesRegex(gd.GltfError, "expanded mesh"):
                Gltf(self.path).primitives()
            self.assertEqual(len(Gltf(self.path).primitives(lambda names: names[0] == "Fixture block")), 1)

    def test_sibling_prefix_data_uri_bom_and_optional_images(self):
        path = self.root / "mesh.gltf"
        (self.root / "my data.bin").write_bytes(self.binary + b"unused")
        (self.root / "textures").mkdir()
        (self.root / "textures" / "a b.bin").write_bytes(b"img")
        self.doc["images"] = [{"uri": "textures/a%20b.bin"}, {"uri": "absent.png"}, {"uri": _uri(b"ABC")}]
        for uri in ("my%20data.bin", _uri(self.binary)):
            with self.subTest(uri=uri):
                self.doc["buffers"][0]["uri"] = uri
                path.write_text(json.dumps(self.doc), encoding="utf-8-sig")
                view = gl.load(path)
                self.assertEqual(view.images, [b"img", b"", b"ABC"])
                np.testing.assert_array_equal(view.meshes[0].primitives[0].indices, [0, 1, 2, 2, 1, 3])
                raw = gd.load_buffers(self.doc, None, self.root)[0]
                self.assertEqual(raw.obj, self.binary)
                with self.assertRaises(gd.GltfError):
                    Gltf(path)  # binary-only reader stays binary-only

    def test_resource_errors_are_local_and_deterministic(self):
        (self.root / "part.bin").write_bytes(b"ab")
        for uri in ("absent.bin", "folder%00.bin", "bad%FF.bin", "part.bin?rev=2",
                    "data:application/octet-stream,hello", "data:;base64,...."):
            with self.subTest(uri=uri), self.assertRaises(gd.GltfError):
                gd.read_uri(uri, self.root)
        with self.assertRaisesRegex(gd.GltfError, "shorter"):
            gd.load_buffers({"buffers": [{"byteLength": 3, "uri": "part.bin"}]}, None, self.root)
        with self.assertRaisesRegex(gd.GltfError, "import limit"):
            gd.read_uri("part.bin", self.root, max_bytes=1)
        with patch.object(gd.base64, "b64decode", side_effect=AssertionError("decoded before size check")):
            with self.assertRaisesRegex(gd.GltfError, "oversized"):
                gd.read_uri(_uri(b"abcd"), self.root, max_bytes=3)

    def test_chunk_framing_and_read_limits(self):
        _glb(self.path, self.doc, self.binary, extra=_chunk(b"more", b"optional"))
        _, chunk = gd.read_container(self.path)
        self.assertEqual(chunk.obj, self.binary)
        with patch.object(gd, "MAX_JSON_BYTES", 20), self.assertRaisesRegex(gd.GltfError, "JSON exceeds"):
            gl.load(self.path)
        with patch.object(gd, "MAX_BUFFER_BYTES", 63), self.assertRaisesRegex(gd.GltfError, "BIN exceeds"):
            gl.load(self.path)
        _glb(self.path, self.doc, self.binary, extra=_chunk(b"BIN\0", b"abcd"))
        with self.assertRaisesRegex(gd.GltfError, "duplicate"):
            gl.load(self.path)
        self.path.write_bytes(self.path.read_bytes()[:-1])
        with self.assertRaisesRegex(gd.GltfError, "declared length"):
            gl.load(self.path)

    def test_aggregate_resource_and_image_limits(self):
        self.doc["buffers"].append({"byteLength": 3, "uri": _uri(b"abc")})
        with patch.object(gd, "MAX_BUFFER_BYTES", 66), self.assertRaisesRegex(gd.GltfError, "buffers exceed"):
            gl.load(self.save())
        self.doc["images"] = [{"bufferView": 1}, {"uri": _uri(b"abc")}]
        self.doc["textures"] = [{"source": 0}, {"source": 1}]
        self.doc["materials"] = [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 1}}}]
        self.save()
        model = Gltf(self.path)
        self.assertEqual(model.image_bytes(0), self.binary[48:])
        self.assertEqual(model.image_bytes(1), b"abc")
        self.assertEqual(gl.load(self.path).materials[0].base_colour_texture, 1)
        with patch.object(gl, "MAX_IMAGES_BYTES", 18), self.assertRaises(gd.GltfError):
            gl.load(self.path)
        with patch.object(gd, "MAX_IMAGE_BYTES", 2):
            for index in (0, 1):
                with self.assertRaises(gd.GltfError):
                    model.image_bytes(index)

    def test_structural_and_reference_validation_in_both_readers(self):
        for fields in ({"nodes": [None]}, {"nodes": [{"scale": [1, 2]}]}, {"nodes": [{"children": [0]}]},
                       {"nodes": [{"rotation": [1, 0, 0, float("nan")]}]},
                       {"nodes": [{"mesh": True}]}, {"scenes": [{"nodes": "0"}]},
                       {"textures": [{"source": -1}]}, {"materials": [{"pbrMetallicRoughness": {"baseColorFactor": [1]}}]},
                       {"meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "material": -1}]}]}):
            _glb(self.path, self.doc | fields, self.binary)
            for reader in (Gltf, gl.load):
                with self.subTest(fields=fields, reader=reader), self.assertRaises(gd.GltfError):
                    reader(self.path)

    def test_expanded_indices_and_winding(self):
        self.doc["nodes"] = [{"name": "root", "children": [1, 2]}, {"name": "left", "mesh": 0},
                             {"name": "right", "mesh": 0, "scale": [-1, 1, 1]}]
        prim = self.doc["meshes"][0]["primitives"][0]
        for mode, expected in ((5, [[0, 1, 2], [2, 1, 3]]), (6, [[0, 1, 2], [0, 2, 3]])):
            for indexed in (False, True):
                with self.subTest(mode=mode, indexed=indexed):
                    prim["mode"] = mode
                    if indexed:
                        prim["indices"] = 1
                    else:
                        prim.pop("indices", None)
                    view = gl.load(self.save()).meshes[0].primitives[0]
                    a, b = Gltf(self.path).primitives()
                    np.testing.assert_array_equal(view.indices.reshape(-1, 3), expected)
                    np.testing.assert_array_equal(a.idx, expected)
                    np.testing.assert_array_equal(b.idx, np.array(expected)[:, [0, 2, 1]])
                    self.assertEqual((a.path, b.path), (["root", "left"], ["root", "right"]))
                    self.assertEqual((a.idx.dtype, view.indices.dtype), (np.int64, np.uint32))

    def test_shared_vertices_and_incomplete_triangle_compatibility(self):
        self.doc["meshes"][0]["primitives"][0]["mode"] = 4
        self.binary = self.binary[:48] + struct.pack("<4I", 1, 3, 2, 0)
        with self.assertRaisesRegex(gd.GltfError, "multiple"):
            gl.load(self.save())
        p, = Gltf(self.path).primitives()
        np.testing.assert_array_equal(p.idx, [[0, 2, 1]])
        np.testing.assert_array_equal(p.pos, [[1, 0, 0], [0, 1, 0], [1, 1, 0]])

    def test_attribute_and_morph_validation(self):
        attrs = self.doc["meshes"][0]["primitives"][0]["attributes"]
        attrs["NORMAL"] = 1
        with self.assertRaises(gd.GltfError):
            Gltf(self.save()).primitives()
        with self.assertRaises(gd.GltfError):
            gl.load(self.path)
        del attrs["NORMAL"]
        self.doc["meshes"][0]["primitives"][0]["targets"] = [{"POSITION": 1}]
        with self.assertRaises(gd.GltfError):
            gl.load(self.save())
        self.doc["meshes"][0]["primitives"][0]["targets"] = [{"POSITION": 0}]
        p, = gl.load(self.save()).meshes[0].primitives
        self.assertIs(p.attributes["POSITION"], p.targets[0]["POSITION"])

    def test_index_range_and_nonfinite_data(self):
        for raw in (self.binary[:-4] + struct.pack("<I", 4), struct.pack("<f", float("inf")) + self.binary[4:]):
            _glb(self.path, self.doc, raw)
            with self.assertRaises(gd.GltfError):
                gl.load(self.path)
            with self.assertRaises(gd.GltfError):
                Gltf(self.path).primitives()

    def test_cubic_values_and_animation_dimensions(self):
        times = struct.pack("<2f", 0, 1)
        values = np.arange(18, dtype="<f4").tobytes()
        self.binary += times + values
        self.doc["buffers"][0]["byteLength"] = len(self.binary)
        self.doc["bufferViews"].extend([{"buffer": 0, "byteOffset": 64, "byteLength": 8},
                                        {"buffer": 0, "byteOffset": 72, "byteLength": len(values)}])
        self.doc["accessors"].extend([{"bufferView": 2, "componentType": 5126, "type": "SCALAR", "count": 2},
                                      {"bufferView": 3, "componentType": 5126, "type": "VEC3", "count": 6}])
        channel = {"sampler": 0, "target": {"node": 0, "path": "translation"}}
        self.doc["animations"] = [{"channels": [channel], "samplers": [
            {"input": 2, "output": 3, "interpolation": "CUBICSPLINE"}]}]
        ch, = gl.load(self.save()).animations[0].channels
        np.testing.assert_array_equal(ch.values, [[3, 4, 5], [12, 13, 14]])
        self.assertEqual(ch.values.dtype, np.float64)
        self.assertTrue(ch.values.flags.owndata)
        channel["target"]["node"] = -1
        with self.assertRaises(gd.GltfError):
            gl.load(self.save())
        channel["target"]["node"] = 0
        self.doc["accessors"][3]["count"] = 5
        with self.assertRaisesRegex(gd.GltfError, "dimensions"):
            gl.load(self.save())

    def test_cancellation_is_not_a_format_error(self):
        token = LoadToken()
        self.save()
        with self.assertRaises(LoadCancelled), load_scope(token):
            token.cancel()
            gl.load(self.path)
            self.fail("reader did not check cancellation")


class AccessorTests(unittest.TestCase):
    def test_axillary_skin_geometry_fits_separate_bounded_viewer_buffers(self):
        # Actual shipped model counts, without allocating its multi-GB geometry.
        budget = gd.GeometryBudget()
        budget.add(27_092_494 * 19 * 4, parts=5791, viewer_indices=20_758_495 * 3 * 4)
        with self.assertRaises(gd.GltfError):
            budget.add(0, viewer_indices=128 * 1024**2)
        for size, indices in ((2**31 + 1, 0), (0, 2**31 + 1)):
            with self.assertRaises(gd.GltfError):
                gd.GeometryBudget().add(size, viewer_indices=indices)

    def test_dense_packed_input_is_immutable_and_shared(self):
        doc, binary = _quad()
        acc = gd.Accessors(doc, [memoryview(binary)])
        pos = acc.get(0)
        self.assertTrue(np.shares_memory(pos, np.frombuffer(binary, np.uint8)))
        self.assertFalse(pos.flags.writeable)
        self.assertIs(acc.get(0), pos)
        self.assertEqual(acc.decoded_bytes, 48)
        doc["meshes"][0]["primitives"][0]["mode"] = 4
        doc["accessors"][1]["count"] = 3
        tri = gd.triangles(acc, doc["meshes"][0]["primitives"][0], 4, gd.GeometryBudget())
        self.assertTrue(np.shares_memory(tri, np.frombuffer(binary, np.uint8)))
        self.assertFalse(tri.flags.writeable)

    def test_strided_and_padded_matrix_data(self):
        doc, _ = _quad()
        raw = np.arange(16, dtype="<f4").tobytes()
        doc["bufferViews"][0].update(byteStride=16, byteLength=64)
        a = gd.Accessors(doc, [memoryview(raw)]).get(0)
        self.assertTrue(a.flags.c_contiguous)
        np.testing.assert_array_equal(a, np.arange(16).reshape(4, 4)[:, :3])
        doc["accessors"][0].update(type="MAT3", count=1, componentType=5121)
        doc["bufferViews"][0] = {"buffer": 0, "byteLength": 11}
        matrix = gd.Accessors(doc, [memoryview(bytes(range(11)))]).get(0, as_float=False)
        np.testing.assert_array_equal(matrix, [[0, 1, 2, 4, 5, 6, 8, 9, 10]])

    def test_sparse_patch_and_signed_normalization_are_isolated(self):
        raw = struct.pack("<4bBb", 0, 0, 127, -128, 1, -127)
        record = {"bufferView": 0, "componentType": 5120, "count": 4, "type": "SCALAR", "normalized": True}
        sparse = {"count": 1, "indices": {"bufferView": 1, "componentType": 5121}, "values": {"bufferView": 2}}
        doc = {"accessors": [record, record | {"sparse": sparse}],
               "bufferViews": [{"buffer": 0, "byteOffset": i, "byteLength": n} for i, n in [(0, 4), (4, 1), (5, 1)]]}
        acc = gd.Accessors(doc, [memoryview(raw)])
        np.testing.assert_array_equal(acc.get(1).ravel(), [0, -1, 1, -1])
        np.testing.assert_array_equal(acc.get(1, as_float=False).ravel(), [0, -127, 127, -128])
        np.testing.assert_array_equal(acc.get(0, as_float=False).ravel(), [0, 0, 127, -128])
        del record["bufferView"]
        doc["accessors"][1] = record | {"sparse": sparse}
        np.testing.assert_array_equal(gd.Accessors(doc, [memoryview(raw)]).get(1).ravel(), [0, -1, 0, 0])
        del sparse["values"]["bufferView"]
        with patch.object(np, "zeros", side_effect=AssertionError("allocated before sparse validation")):
            with self.assertRaises(gd.GltfError):
                gd.Accessors(doc, [memoryview(raw)]).get(1)

    def test_aggregate_array_limit_precedes_expansion(self):
        doc, binary = _quad()
        doc["accessors"].append({"type": "VEC3", "componentType": 5126, "count": 4})
        acc = gd.Accessors(doc, [memoryview(binary)])
        with patch.object(gd, "MAX_DECODED_BYTES", 64):
            first = acc.get(0)
            self.assertIs(acc.get(0), first)
            with patch.object(np, "zeros", side_effect=AssertionError("allocated before limit")):
                with self.assertRaisesRegex(gd.GltfError, "decoded"):
                    acc.get(2)
        with patch.object(gd, "MAX_GEOMETRY_BYTES", 20), patch.object(np, "empty", side_effect=AssertionError):
            with self.assertRaisesRegex(gd.GltfError, "triangle list"):
                gd.triangles(acc, doc["meshes"][0]["primitives"][0], 4, gd.GeometryBudget())


if __name__ == "__main__":
    unittest.main()
