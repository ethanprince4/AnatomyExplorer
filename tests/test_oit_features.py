"""CPU-only OIT specialization contracts. No adapter enumeration or GPU calls.

    python -B -m pytest tests/test_oit_features.py -q -p no:cacheprovider

The fake device records real encoder/pipeline/bundle calls, including the first
frame after a change. GPU parity is opt-in in tests/gpu/test_oit_features.py.
"""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from app.gpu import oit as O
from app.gpu.drawtable import byte_runs
from app.gpu.shading_uniforms import FIELD_BY_NAME, SIZE, pack_shading_uniforms


class Handle:
    def __init__(self, **desc):
        self.desc = desc
        self.size = desc.get("size", 16)

    def create_view(self):
        return Handle(texture=self)

    def destroy(self):
        pass


class Recorder:
    def __init__(self):
        self.pipeline = None
        self.draws, self.bundles = [], []

    def set_pipeline(self, pipeline):
        self.pipeline = pipeline

    def set_bind_group(self, *args):
        pass

    def set_index_buffer(self, *args):
        pass

    def draw(self, *args):
        self.draws.append((self.pipeline, "draw", args))

    def draw_indexed(self, *args):
        self.draws.append((self.pipeline, "indexed", args))

    def execute_bundles(self, bundles):
        self.bundles = list(bundles)

    def finish(self):
        return self

    def end(self):
        pass

    def begin_render_pass(self, **kwargs):
        self.pass_desc = kwargs
        return self


class Device:
    limits = {}

    def __init__(self):
        self.writes, self.pipelines = [], []
        self.queue = NS(write_buffer=lambda buf, off, data: self.writes.append((buf, off, bytes(data))),
                        write_texture=lambda *args: None)

    def create_render_pipeline(self, **desc):
        pipe = Handle(**desc)
        self.pipelines.append(pipe)
        return pipe

    def create_render_bundle_encoder(self, **desc):
        return Recorder()

    def __getattr__(self, name):
        if name.startswith("create_"):
            return lambda **desc: Handle(**desc)
        raise AttributeError(name)


def geometry(n=4, stage=0):
    page = NS(buffer=Handle(size=1024), index=0, index_byte_offset=0, index_bytes=96,
              offsets_words=lambda: np.zeros(16, np.uint32))
    return NS(stage=stage, pages=[page], page_of=np.zeros(n, np.int32),
              const_tail=np.zeros((n, 13), np.float32), vbase=np.zeros(n, np.int64),
              stream_base=np.full((n, 5), -1, np.int64), anim_base=np.arange(n))


def uniforms(mask=0, **extra):
    return {**{name: int(bool(mask & (1 << bit))) for bit, (_, name) in enumerate(O.FEATURE_FIELDS)}, **extra}


def packed(mask=0, **extra):
    return pack_shading_uniforms(uniforms(mask, **extra))


class Scene:
    def __init__(self, n=4):
        self.dev = Device()
        self.pas = O.OitPass(self.dev, flip_y=True)
        self.pas.set_geometry(geometry(n))
        self.looks = [packed(i) for i in range(16)]
        self.targets = {"samples": 4, "acc_ms_v": object(), "wgt_ms_v": object()}
        self.items, self.spec = object(), object()

    def frame(self, parts=(0, 1), looks=(0, 15), glob=None, samples=4, **changes):
        n = len(parts)
        self.targets["samples"] = samples
        args = dict(part=np.array(parts, np.int64), level=np.zeros(n, np.int64), first=np.arange(n) * 3,
                    count=np.full(n, 3), rows=np.zeros((n, O.DRAW_FLOATS), np.float32),
                    look=np.array(looks), tex=np.full(n, -1, np.int64), looks=self.looks,
                    glob=pack_shading_uniforms(glob or {}),
                    glob_runs=byte_runs([FIELD_BY_NAME[name] for name in (glob or {})]),
                    texture=lambda tx: object(), size=(128, 96), samples=samples, depth_view=object(),
                    targets=self.targets, items=self.items, spec=self.spec, vp_wgpu=np.eye(4), resolve=False)
        args.update(changes)
        rec = Recorder()
        self.pas.encode_parts(rec, **args)
        return rec


def pipe_mask(pipe):
    const = pipe.desc["fragment"]["constants"]
    return sum(1 << bit for bit, (name, _) in enumerate(O.FEATURE_FIELDS) if const[name])


def bundle_masks(rec):
    return [pipe_mask(b.pipeline) for b in rec.bundles]


def test_all_packed_masks_exact_predicates_and_row_padding():
    padded = np.zeros((16, SIZE + 256), np.uint8)
    for mask in range(16):
        padded[mask, :SIZE] = np.frombuffer(packed(mask), np.uint8)
    assert O.feature_masks(padded[:, :SIZE]).tolist() == list(range(16))
    assert O.feature_masks(np.frombuffer(packed(u_stripe=2, u_mottle=2, u_has_tex=2, u_detail_on=-1), np.uint8)).tolist() == [8]
    assert O.feature_masks(np.empty((0, SIZE), np.uint8)).tolist() == []
    assert O.feature_masks(np.frombuffer(packed(u_detail_on=2), np.uint8)).tolist() == [8]


def test_transitions_first_frame_replay_hidden_parts_and_return_to_old_pipeline():
    scene = Scene()
    first = scene.frame()
    assert bundle_masks(first) == [0, 15]
    k = scene.pas._kept
    pipelines = len(scene.dev.pipelines)
    writes = len(scene.dev.writes)
    run = k.run
    replay = scene.frame()
    assert k.run is run and replay.bundles == first.bundles
    assert len(scene.dev.writes) == writes and len(scene.dev.pipelines) == pipelines
    changed = scene.frame(looks=(1, 15))
    assert bundle_masks(changed) == [1, 15]
    assert changed.bundles[1] is first.bundles[1]
    scene.frame(parts=(1,), looks=(15,))
    assert bundle_masks(scene.frame(looks=(4, 15))) == [4, 15]
    again = scene.frame()
    assert again.bundles == first.bundles
    assert len(scene.pas._pipes) == 4


def test_effective_globals_override_look_bits_before_pipeline_selection():
    scene = Scene()
    assert bundle_masks(scene.frame(looks=(0, 0), glob={"u_has_tex": 1, "u_detail_on": -2})) == [12, 12]
    assert bundle_masks(scene.frame(looks=(15, 15), glob={"u_stripe": 2, "u_has_tex": 0})) == [10, 10]
    assert bundle_masks(scene.frame(looks=(15, 15), glob={"u_stripe": 1, "u_has_tex": 1})) == [15, 15]


def test_nonfeature_uniforms_and_animation_keep_bundles_and_pipeline():
    scene = Scene()
    original = scene.frame()
    scene.looks.append(packed(0, u_base=(.2, .4, .6), u_weight=.7, u_highlight=.45))
    rows = np.zeros((2, O.DRAW_FLOATS), np.float32)
    rows[:, 52:56] = (.4, 1., .2, 0.)  # morph, ghost, ghost alpha, zero source opacity
    changed = scene.frame(looks=(16, 15), rows=rows, glob={"u_campos": (1., 2., 3.)})
    assert changed.bundles == original.bundles
    assert len(scene.pas._pipes) == 2


@pytest.mark.parametrize("resource", ["samples", "items", "spec", "anim_tab", "module", "depth"])
def test_pipeline_and_resource_epoch_invalidate_bundles(resource):
    scene = Scene()
    original = scene.frame()
    kwargs = {}
    if resource == "samples":
        kwargs[resource] = 1
    elif resource == "module":
        scene.pas.module = object()
        scene.pas._pipes.clear()
    elif resource == "depth":
        scene.pas.depth_format = "depth24plus"
    else:
        kwargs[resource] = Handle() if resource == "anim_tab" else object()
    changed = scene.frame(**kwargs)
    assert all(a is not b for a, b in zip(changed.bundles, original.bundles))
    assert bundle_masks(changed) == [0, 15]


def test_sixteen_variants_are_cached_and_keep_blend_depth_and_msaa():
    scene = Scene()
    for _ in range(3):
        for mask in range(16):
            rec = scene.frame(looks=(mask, mask))
            assert bundle_masks(rec) == [mask, mask]
    assert len(scene.pas._pipes) == len(scene.dev.pipelines) == 16
    for pipe in scene.dev.pipelines:
        desc = pipe.desc
        assert desc["depth_stencil"] == {"format": "depth32float", "depth_write_enabled": False, "depth_compare": "less"}
        assert desc["multisample"] == {"count": 4}
        assert desc["primitive"] == {"topology": "triangle-list", "cull_mode": "none", "front_face": "cw"}
        for target in desc["fragment"]["targets"]:
            assert target["blend"] == {"color": {"src_factor": "one", "dst_factor": "one", "operation": "add"},
                                       "alpha": {"src_factor": "zero", "dst_factor": "one-minus-src-alpha", "operation": "add"}}


def test_bundle_cache_stays_bounded_under_many_texture_keys():
    scene = Scene()
    # Reuse one look and slot while simulating many texture-view identities; the
    # existing bundle cap must still apply after feature bits join its key.
    for texture_index in range(4120):
        scene.frame(parts=(0,), looks=(4,), tex=np.array([texture_index], np.int64))
    assert len(scene.pas._kept.bundles) <= 8 * scene.pas._kept.n_slots + 4096
    assert len(scene.pas._pipes) == 1


def test_slot_reset_and_geometry_stage_clear_old_bundles_and_pipelines():
    scene = Scene(2000)
    scene.frame(parts=tuple(range(300)), looks=(0,) * 300)
    old = scene.pas._kept
    scene.frame(parts=tuple(range(1000, 1010)), looks=(15,) * 10)
    assert old.n_slots == 10 and len(old.bundles) == 10
    for stage in (1, 2, 0):
        scene.pas.set_geometry(geometry(4, stage))
        assert scene.pas._kept is None and scene.pas._pipes == {}
        result = scene.frame()
        assert bundle_masks(result) == [0, 15]
        assert all(b.draws[0][1] == ("draw" if stage else "indexed") for b in result.bundles)


@pytest.mark.parametrize("stage", [0, 1, 2])
def test_generic_encode_uses_each_packed_draw_and_preserves_draw_order(stage):
    scene = Scene()
    scene.pas.set_geometry(geometry(4, stage))
    draws = [O.OitDraw(i, i * 3, 3, i, uniforms(mask, u_model=np.eye(4), u_nmat=np.eye(3),
                                             u_viewproj=np.eye(4), u_ghost=1, u_alpha_mul=0., u_weight=.2))
             for i, mask in enumerate((0, 4, 8, 15))]
    rec = Recorder()
    scene.pas.encode(rec, draws, size=(128, 96), samples=4, depth_view=object(), targets=scene.targets,
                     items=scene.items, spec=scene.spec, resolve=False)
    assert [pipe_mask(p) for p, _, _ in rec.draws] == [0, 4, 8, 15]
    assert [args[-1] for _, _, args in rec.draws] == list(range(4))
    assert all(mode == ("draw" if stage else "indexed") for _, mode, _ in rec.draws)


def test_custom_material_overrides_alpha_holes_and_stripe_mode_two():
    from app.viewer.renderer import Renderer, FrameState, Settings

    look = NS(base=(.5, .5, .5), alpha=.5, rough=.4, metal=0., f0=.04, sss=.1, emissive=(0., 0., 0.),
              use_vcol=False, alpha_cut=0., texture=0, facing=None, detail=(.1, 5., .2, 2.),
              stripe={"period": .1, "threshold": .3, "a_band_colour": (.2, .2, .2), "i_band_colour": (.8, .8, .8)},
              mottle={"scale": 2., "from_min": .2, "from_max": .8, "colour_a": (.1, .2, .3), "colour_b": (.5, .6, .7)})
    fake = NS(_texture=lambda i: NS(use=lambda unit: None))
    part = NS(look=look, item=0)
    def mask(fs, settings=None, batched=False):
        values = {}
        Renderer._set_look(fake, lambda k, v: values.__setitem__(k, v), part, settings or Settings(), fs, batched)
        return int(O.feature_masks(np.frombuffer(pack_shading_uniforms(values), np.uint8))[0])
    assert mask(FrameState()) == 15
    assert mask(FrameState(), Settings(stripes=False)) == 14
    custom = FrameState(override={0: (.9, .1, .2)}, selected=frozenset({0}), ghost=np.array([True]))
    assert mask(custom) == 8
    assert mask(custom, batched=True) == 15  # per-item flat override is resolved in the shader
    look.alpha_cut = .5
    assert mask(custom) == 12  # flat colour keeps alpha-tested texture holes


@pytest.mark.parametrize("stage", [0, 1, 2])
def test_derivatives_are_uniform_before_surface_and_discard(stage):
    head, tail = O.OitPass._code(stage)
    fs = head.split("fn fs_oit(", 1)[1]
    assert "if (FEAT_TEX) {\n        si.uv_dx = dpdxCoarse(i.uv);" in fs
    assert "if (FEAT_STRIPE) {\n        si.fib_dx = dpdxFine(i.fib);" in fs
    assert fs.index("dpdyFine") < fs.index("let s = surface") < fs.index("if (kill) { discard; }")
    assert "else if (su.u_stripe == 2)" in head
    assert "!FEAT_DETAIL || su.u_detail_on == 0" in head
    assert "textureLoad(r_accum" in tail
    assert "diagnostic(off" not in head and "early_depth_test" not in head


def test_gpu_harness_reference_is_original_and_uniform_replay_roundtrips():
    from tools.perf.gpu.oit_features import baseline_class, unpack_shade, metrics
    from app.gpu.shading_uniforms import FIELDS

    baseline, hashes = baseline_class()  # git/CPU only, no device request
    # Git blob uses LF; root's research snapshot hashes the CRLF working copy.
    assert hashes["app/gpu/oit.py"] == "31df1f504ce5a4dd7c316812e5fd318e739096a2d2eebf45bad68fc57c99a003"
    for stage in (0, 1, 2):
        old, old_tail = baseline._code(stage)
        new, new_tail = O.OitPass._code(stage)
        assert old_tail == new_tail
        # The only executable WGSL edits are the two uniform derivative guards.
        for feature, lines in (("TEX", ["si.uv_dx = dpdxCoarse(i.uv);", "si.uv_dy = dpdyCoarse(i.uv);"]),
                               ("STRIPE", ["si.fib_dx = dpdxFine(i.fib);", "si.fib_dy = dpdyFine(i.fib);"])):
            gated = "    if (FEAT_" + feature + ") {\n" + "".join("        " + ln + "\n" for ln in lines) + "    }"
            new = new.replace(gated, "\n".join("    " + ln for ln in lines))
        import re
        strip = lambda code: re.sub(r"\s+", "", re.sub(r"//[^\n]*", "", code))
        assert strip(old) == strip(new)
    values = {}
    for field in FIELDS:
        if not field.shape:
            values[field.name] = .25 if field.base == "f32" else -2
        else:
            shape = field.shape[::-1] if field.wgsl_type.startswith("mat") else field.shape
            values[field.name] = np.arange(np.prod(shape)).reshape(shape) * .125
    blob = pack_shading_uniforms(values)
    assert pack_shading_uniforms(unpack_shade(blob)) == blob
    a = np.zeros((2, 2, 3), np.uint8)
    b = a.copy()
    b[0, 0, 1] = 2
    assert metrics(a, b)["pixels_over_1"] == 1
    assert not metrics(a, b)["equal"]
