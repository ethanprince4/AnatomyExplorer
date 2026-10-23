"""CPU-only shader contract/lifetime checks. Never create a GL context."""
import os
from pathlib import Path
import re
import subprocess
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from app import shaders
from app.renderer import Renderer


def feature_source(source, static=False):
    """Resolve the one feature guard for source assertions (not a GLSL compiler)."""
    enabled, stack, lines = True, [], []
    for line in source.splitlines():
        directive = line.strip()
        if directive in ("#ifdef ATLAS_STATIC_IO", "#ifndef ATLAS_STATIC_IO"):
            condition = static if directive.startswith("#ifdef") else not static
            stack.append((enabled, condition))
            enabled = enabled and condition
        elif directive == "#else" and stack:
            parent, condition = stack[-1]
            enabled = parent and not condition
        elif directive == "#endif" and stack:
            enabled, _ = stack.pop()
        elif enabled:
            lines.append(line)
    if stack:
        raise AssertionError("Unbalanced feature guard")
    return "\n".join(lines)


class ShaderSourceTests(unittest.TestCase):
    def test_baseline_loader_does_not_read_current_renderer_or_shader_files(self):
        from tests.atlas_static_transparent_parity import load_renderer
        try:
            with patch.object(Path, "read_bytes", side_effect=AssertionError("Working-tree source read")):
                cls, hashes = load_renderer("baseline")
        except (FileNotFoundError, subprocess.CalledProcessError):
            self.skipTest("Baseline commit requires Git history (not a source-only/shallow checkout)")
        old = cls.__init__.__globals__["shaders"]
        self.assertIsNot(old, shaders)
        self.assertFalse(hasattr(old, "STATIC_TRANSPARENT_VS"))
        self.assertEqual(set(hashes), {"app/renderer.py", "app/shaders.py"})
        self.assertNotIn("ATLAS_STATIC_IO", old.GEOMETRY_VS)

    def test_pair_uses_shared_sources_with_only_a_define(self):
        define = "\n#define ATLAS_STATIC_IO 1"
        for generic, static in ((shaders.GEOMETRY_VS, shaders.STATIC_TRANSPARENT_VS),
                                (shaders.TRANSPARENT_FS, shaders.STATIC_TRANSPARENT_FS)):
            self.assertEqual(static.count(define), 1)
            self.assertEqual(static.replace(define, "", 1), generic)
            self.assertTrue(static.lstrip().startswith("#version 410 core" + define))

    def test_static_interface_keeps_smooth_material_and_alpha(self):
        vs = feature_source(shaders.STATIC_TRANSPARENT_VS, True)
        fs = feature_source(shaders.STATIC_TRANSPARENT_FS, True)
        for name, kind in (("v_color", "vec3"), ("v_surface", "vec3"), ("v_alpha", "float"),
                           ("v_wpos", "vec3"), ("v_nrm", "vec3")):
            self.assertRegex(vs, rf"(?m)^out {kind} {name};")
            self.assertRegex(fs, rf"(?m)^in {kind} {name};")
        for name in ("v_uv", "v_tint", "v_layer", "v_cut", "v_own", "v_tpos", "v_glow"):
            self.assertNotRegex(vs + fs, rf"(?:in|out) \w+ {name};")
        self.assertNotRegex(vs, r"in \w+ (?:in_uv|in_tint|in_layer|in_m[0-3]|in_phase);")
        self.assertNotIn("uniform int u_anim;", vs)
        self.assertNotIn("uniform int u_textured;", vs)
        self.assertIn("const int u_detail = 0;", fs)
        self.assertNotIn("vec4 tx = texel(", fs)
        self.assertIn("vec4 tx = vec4(1.0);", fs)

    def test_state_predicate_and_shading_order_are_shared(self):
        # Bridged ranges and whole-buffer fallback must still reject per vertex.
        generic = feature_source(shaders.GEOMETRY_VS)
        static = feature_source(shaders.STATIC_TRANSPARENT_VS, True)
        predicate = lambda s: s.split("void main() {", 1)[1].split("if (!keep)", 1)[0]
        self.assertEqual(predicate(generic), predicate(static))
        self.assertIn("if (ghost) alpha = min(alpha, u_ghost_alpha);", static)
        self.assertIn("bool transparent = alpha < 0.995;", static)
        tail = lambda s: s.split("    if ((v_flags & 64) == 0 && clipped(v_wpos)) discard;", 1)[1]
        self.assertEqual(tail(feature_source(shaders.TRANSPARENT_FS)),
                         tail(feature_source(shaders.STATIC_TRANSPARENT_FS, True)))

    def test_generic_retains_imported_alpha_animation_and_detail(self):
        vs = feature_source(shaders.GEOMETRY_VS)
        fs = feature_source(shaders.TRANSPARENT_FS)
        for text in ("if (u_anim == 1)", "v_cut = u_textured == 1 ? in_tint.a : 0.0;",
                     "v_tpos = in_pos;", "v_glow = g.y;"):
            self.assertIn(text, vs)
        self.assertIn("uniform int u_detail;", fs)
        self.assertIn("vec4 tx = texel(v_uv, v_layer, v_cut);", fs)
        self.assertIn("if (layer >= 0.0 && cut > 0.0 && t.a < cut) discard;", fs)


class FakeProgram(dict):
    def __init__(self, vs, fs):
        static = "#define ATLAS_STATIC_IO 1" in vs
        source = feature_source(vs + "\n" + fs, static)
        super().__init__((name, SimpleNamespace(value=None, write=Mock()))
                         for name in re.findall(r"(?:in|uniform) \w+ (\w+)", source))
        self.release = Mock()
        self.static = static


class RendererContractTests(unittest.TestCase):
    def fixture(self, *, features=None, disabled=False, failure=None):
        ds = SimpleNamespace(structures=[{"i_start": 0, "i_count": 3}],
                             materials=[dict(color=(.5, .4, .3), distinct=(.2, .3, .4),
                                             alpha=.5, category="other")], **(features or {}))
        ctx = Mock(version_code=410)
        programs, vaos = [], []

        def program(*, vertex_shader, fragment_shader):
            static = "#define ATLAS_STATIC_IO 1" in vertex_shader
            if static and failure == "compile":
                raise RuntimeError("synthetic specialization compile failure")
            prog = FakeProgram(vertex_shader, fragment_shader)
            programs.append(prog)
            return prog

        def vertex_array(prog, buffers, **kwargs):
            if prog.static and failure == "vao":
                raise RuntimeError("synthetic specialized VAO failure")
            vao = Mock(program=prog, buffers=buffers, **kwargs)
            vaos.append(vao)
            return vao

        ctx.program.side_effect = program
        ctx.vertex_array.side_effect = vertex_array
        ctx.buffer.side_effect = lambda *a, **k: Mock()
        ctx.texture.side_effect = lambda *a, **k: Mock()
        ctx.texture_array.side_effect = lambda *a, **k: Mock()
        with patch.dict(os.environ, {"ANATOMY_STATIC_TRANSPARENT": "0" if disabled else "1"}), \
                patch.object(Renderer, "_start_ranges"):
            r = Renderer(ctx, ds, bytes(28 * 3), np.arange(3, dtype="<u4").tobytes())
        return r, programs, vaos

    def test_vao_belongs_to_compiled_program_and_uploaded_buffers(self):
        r, _, _ = self.fixture()
        prog, vao = r._transparent_pair()
        self.assertIs(prog, r.p_transparent_static)
        self.assertIs(vao.program, prog)
        self.assertIs(vao.index_buffer, r.ibo)
        self.assertIs(vao.buffers[0][0], r.vbo)
        self.assertEqual(vao.buffers[0][1:], ("3f 3f u2 u2", "in_pos", "in_nrm", "in_obj", "in_mat"))
        self.assertIsNot(prog, r.p_transparent)
        self.assertEqual(Renderer._format_for({"in_pos", "in_mat"}), "3f 12x 2x u2")

    def test_unsupported_features_and_diagnostic_switch_compile_only_generic(self):
        for features in ({"textured": True, "aux_bytes": lambda: bytes(16 * 3)},
                         {"anim_bytes": lambda: bytes(68 * 3)}, {"detail_shading": True}):
            with self.subTest(features=features):
                r, programs, _ = self.fixture(features=features)
                self.assertIsNone(r.p_transparent_static)
                self.assertFalse(any(p.static for p in programs))
                self.assertEqual(r._transparent_pair(), (r.p_transparent, r.vao_transparent))
        r, programs, _ = self.fixture(disabled=True)
        self.assertFalse(any(p.static for p in programs))
        self.assertEqual(r._transparent_pair(), (r.p_transparent, r.vao_transparent))

    def test_actual_buffers_and_changed_modes_force_generic(self):
        for name, value in (("detail", 1), ("animated", True), ("textured", True),
                            ("aux", object()), ("anim", object())):
            with self.subTest(name=name):
                r, _, _ = self.fixture()
                setattr(r, name, value)
                self.assertEqual(r._transparent_pair(), (r.p_transparent, r.vao_transparent))
        for name, value in (("textured", True), ("anim_bytes", None), ("detail_shading", True)):
            with self.subTest(dataset_feature=name):
                r, _, _ = self.fixture()
                setattr(r.ds, name, value)
                self.assertEqual(r._transparent_pair(), (r.p_transparent, r.vao_transparent))

    def test_failed_compile_or_vao_keeps_generic_and_releases_partial_program(self):
        for failure in ("compile", "vao"):
            with self.subTest(failure=failure), self.assertLogs("anatomy.renderer", "WARNING"):
                r, programs, _ = self.fixture(failure=failure)
            self.assertEqual(r._transparent_pair(), (r.p_transparent, r.vao_transparent))
            self.assertIsNone(r.p_transparent_static)
            self.assertIsNone(r.vao_transparent_static)
            for prog in programs:
                if prog.static:
                    prog.release.assert_called_once()
                else:
                    prog.release.assert_not_called()

    def test_common_uniforms_reach_selected_program(self):
        r, _, _ = self.fixture()
        clip = ([(1., 0., 0., .25)] * 3, (True, False, False), 1)
        for prog in (r.p_transparent, r.p_transparent_static):
            r._set_geometry_uniforms(prog, np.eye(4), np.eye(4), (1., 2., 3.), (1., 0., 0.),
                                     (0., 1., 0.), {"ghost_alpha": .33, "color_mode": 1}, clip)
            r._set(prog, "u_pass", 1)
            for name, expected in (("u_state", 0), ("u_mats", 1), ("u_pass", 1), ("u_color_row", 1),
                                   ("u_ghost_alpha", .33), ("u_clip_mode", 1), ("u_clip_on", (1, 0, 0)),
                                   ("u_eye", (1., 2., 3.))):
                self.assertEqual(prog[name].value, expected)
            prog["u_viewproj"].write.assert_called_once()

    def test_release_owns_both_pairs_once_even_after_feature_fallback(self):
        r, programs, vaos = self.fixture()
        r.detail = 1
        r.release()
        r.release()
        for obj in programs + vaos:
            obj.release.assert_called_once()

    def test_render_dispatch_and_draw_stats_with_ranges_and_whole_buffer_fallback(self):
        from app.camera import OrbitCamera
        clip = ([(1., 0., 0., 0.)] * 3, (False, False, False), 0)
        for detail in (0, 1):
            for use_lists in (False, True):
                with self.subTest(detail=detail, use_lists=use_lists):
                    r, _, _ = self.fixture()
                    r.detail = detail
                    r.resize(32, 18)
                    lists = ({name: (np.array([0]), np.array([3]), 1) for name in r.PASSES}
                             if use_lists else None)
                    with patch.object(r, "_frame_lists", return_value=lists):
                        r.render(Mock(), OrbitCamera(), {"ssao": False}, clip)
                    selected = r.vao_transparent_static if not detail else r.vao_transparent
                    unused = r.vao_transparent if not detail else r.vao_transparent_static
                    selected.render.assert_called_once()
                    unused.render.assert_not_called()
                    self.assertEqual(selected.program["u_pass"].value, 1)
                    self.assertEqual(r.last_stats, {"opaque": (1, 1), "transparent": (1, 1)})


if __name__ == "__main__":
    unittest.main()
