"""A small reader for binary glTF (.glb) files: meshes flattened into world space, plus their materials and images.

Only what the viewer draws is read - positions, normals, the first UV set, vertex colours, base colour (metal/rough
or the older spec/gloss extension) and alpha mode. Skins and morph targets are ignored and the scene is taken at its
rest pose. Node transforms are applied, so the result is in the file's own Y-up world.
"""

import numpy as np

from .load_control import checkpoint
from .gltf_data import (Accessors, GeometryBudget, GltfError, _at, _finite, check_attribute,
                        load_buffers, read_container, scene_topology, triangles)


class Primitive:
    """One drawable piece: triangles of a single material, already in world space."""

    def __init__(self, node, path, pos, nrm, idx, uv, color, material):
        self.node = node              # index of the node that instanced the mesh
        self.path = path              # node names from the scene root down to that node
        self.pos = pos                # (n, 3) float32
        self.nrm = nrm                # (n, 3) float32 or None
        self.idx = idx                # (m, 3) int64
        self.uv = uv                  # (n, 2) float32 or None
        self.color = color            # (n, 4) float32 linear, or None
        self.material = material      # index into Gltf.materials, or None


class Material:
    def __init__(self, raw):
        self.name = raw.get("name", "")
        pbr = raw.get("pbrMetallicRoughness") or {}
        sg = (raw.get("extensions") or {}).get("KHR_materials_pbrSpecularGlossiness")
        if sg is not None:
            self.factor = list(sg.get("diffuseFactor", [1, 1, 1, 1]))
            tex = sg.get("diffuseTexture")
        else:
            self.factor = list(pbr.get("baseColorFactor", [1, 1, 1, 1]))
            tex = pbr.get("baseColorTexture")
        self.texture = tex.get("index") if tex else None
        self.texcoord = tex.get("texCoord", 0) if tex else 0
        self.alpha_mode = raw.get("alphaMode", "OPAQUE")
        trans = (raw.get("extensions") or {}).get("KHR_materials_transmission") or {}
        self.transmission = float(trans.get("transmissionFactor", 0.0))      # glass-like: light passes through
        self.alpha_cutoff = raw.get("alphaCutoff", 0.5)
        self.double_sided = bool(raw.get("doubleSided"))


def _node_matrix(node):
    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T
    t = np.array(node.get("translation", [0, 0, 0]), dtype=np.float64)
    x, y, z, w = node.get("rotation", [0, 0, 0, 1])
    s = np.array(node.get("scale", [1, 1, 1]), dtype=np.float64)
    r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    m = np.identity(4)
    m[:3, :3] = r * s
    m[:3, 3] = t
    return m


class Gltf:
    def __init__(self, path):
        from pathlib import Path
        self.json, self.bin = read_container(path, binary_only=True)
        self._roots, _parents = scene_topology(self.json)
        self._accessors = Accessors(self.json, load_buffers(self.json, self.bin, Path(path).parent))
        self.materials = [Material(m) for m in self.json.get("materials", [])]

    # ------------------------------------------------------------------ raw data
    def _view_bytes(self, view_index):
        return self._accessors.view_bytes(view_index)

    def accessor(self, index):
        return self._accessors.get(index, as_float=False, normalize=True)

    def image_bytes(self, texture_index):
        """Encoded bytes (PNG/JPEG/...) of a texture's image, or None."""
        tex = _at(self.json.get("textures", []), texture_index, "texture")
        src = tex.get("source")
        if src is None:
            ext = tex.get("extensions") or {}
            src = next((e.get("source") for e in ext.values() if isinstance(e, dict) and "source" in e), None)
        if src is None:
            return None
        img = _at(self.json.get("images", []), src, "texture image")
        return self._accessors.image_bytes(img)

    def sampler_repeats(self, texture_index):
        tex = _at(self.json.get("textures", []), texture_index, "texture")
        s = self.json.get("samplers", [])[tex["sampler"]] if "sampler" in tex else {}
        return s.get("wrapS", 10497) == 10497, s.get("wrapT", 10497) == 10497

    # ------------------------------------------------------------------ scene
    def scene_roots(self):
        return list(self._roots)

    def walk(self):
        """(node index, world matrix, [names from the root]) for every node in the default scene."""
        nodes = self.json.get("nodes", [])
        identity = np.identity(4)
        stack = [(n, identity, 0) for n in reversed(self.scene_roots())]
        path = []
        while stack:
            checkpoint()
            i, parent, depth = stack.pop()
            node = nodes[i]
            with np.errstate(over="ignore", invalid="ignore"):
                m = parent @ _node_matrix(node)
            if not np.isfinite(m).all():
                raise GltfError("non-finite world transform")
            del path[depth:]
            path.append(node.get("name", ""))
            yield i, m, path.copy()
            for c in reversed(node.get("children", [])):
                stack.append((c, m, depth + 1))

    def primitives(self, keep=None):
        """Every triangle primitive in world space. `keep(path)` can drop whole branches (e.g. animation frames)."""
        nodes = self.json.get("nodes", [])
        meshes = self.json.get("meshes", [])
        out = []
        budget = GeometryBudget()
        for i, m, path in self.walk():
            node = nodes[i]
            if "mesh" not in node or (keep is not None and not keep(path)):
                continue
            lin = m[:3, :3]
            try:
                det = np.linalg.det(lin)
                normal_m = np.linalg.inv(lin).T if abs(det) > 1e-12 else lin
            except np.linalg.LinAlgError as exc:
                raise GltfError("invalid mesh transform") from exc
            flip = det < 0
            for prim in meshes[node["mesh"]].get("primitives", []):
                mode = prim.get("mode", 4)
                if mode not in (4, 5, 6):
                    continue                      # points and lines have nothing to shade
                attrs = prim.get("attributes", {})
                if "POSITION" not in attrs:
                    continue
                pos = self.accessor(attrs["POSITION"])
                count = len(pos)
                check_attribute("POSITION", pos, count)
                tri = triangles(self._accessors, prim, count, budget, world=True, flip=flip)
                if tri is None:
                    continue

                mat = prim.get("material")
                texcoord = self.materials[mat].texcoord if mat is not None else 0
                uv_key = f"TEXCOORD_{texcoord}"
                nrm = self.accessor(attrs["NORMAL"]) if "NORMAL" in attrs else None
                uv = self.accessor(attrs[uv_key]) if uv_key in attrs else None
                color = self.accessor(attrs["COLOR_0"]) if "COLOR_0" in attrs else None
                for semantic, array in (("NORMAL", nrm), (uv_key, uv), ("COLOR_0", color)):
                    if array is not None:
                        check_attribute(semantic, array, count)

                # Compact shared vertex pools before conversion. Keep the public
                # primitive arrays independent of the read-only accessor cache.
                used = np.zeros(count, dtype=bool)
                used[tri] = True
                kept = np.count_nonzero(used)
                width = 3 + 3 * (nrm is not None) + 2 * (uv is not None) + 4 * (color is not None)
                budget.add(kept * width * 4 + len(path) * 8)
                if kept != count:
                    remap = np.cumsum(used, dtype=np.int64)
                    remap -= 1
                    tri = remap[tri]
                    del remap
                    pos = pos[used]
                    nrm = nrm[used] if nrm is not None else None
                    uv = uv[used] if uv is not None else None
                    color = color[used] if color is not None else None
                if uv is not None:
                    uv = uv.astype(np.float32, copy=kept == count)
                if color is not None:
                    if color.shape[1] == 3:
                        rgba = np.empty((kept, 4), np.float32)
                        rgba[:, :3], rgba[:, 3] = color, 1
                        color = rgba
                    else:
                        color = color.astype(np.float32, copy=kept == count)
                with np.errstate(over="ignore", invalid="ignore"):
                    world = pos @ lin.T
                    world += m[:3, 3]
                    wpos = world.astype(np.float32)
                    del world
                    if nrm is not None:
                        n = nrm @ normal_m.T
                        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
                        nrm = n.astype(np.float32)
                        del n
                if not _finite(wpos) or (nrm is not None and not _finite(nrm)):
                    raise GltfError("non-finite transformed mesh attributes")
                out.append(Primitive(i, path, wpos, nrm, tri, uv, color, mat))
        return out
