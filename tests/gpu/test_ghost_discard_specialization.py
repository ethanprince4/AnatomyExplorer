"""OIT discard specialization and re-use across clipping and alpha transitions."""
import numpy as np
import pytest

from app.gpu import oit
from tests.test_oit_features import Recorder, Scene, packed, uniforms


def discards(pipe):
    return pipe.desc["fragment"]["constants"]["OIT_DISCARD"]


def flags(frame):
    return [discards(bundle.pipeline) for bundle in frame.bundles]


@pytest.mark.parametrize("axis", range(3))
def test_active_plane_invalidates_only_clippable_draws(axis):
    scene = Scene()
    scene.looks.extend([packed(8), packed(8, u_noclip=1)])
    before = scene.frame(looks=(16, 17))
    assert flags(before) == [False, False]
    on = [0, 0, 0]
    on[axis] = 1
    cut = scene.frame(looks=(16, 17), glob={"u_clip_on": on, "u_clip_mode": 1})
    assert flags(cut) == [True, False]
    assert cut.bundles[1] is before.bundles[1]
    assert scene.frame(looks=(16, 17)).bundles == before.bundles


def test_effective_texture_alpha_cut_with_ghost_and_zero_opacity():
    scene = Scene()
    scene.looks.extend([packed(4, u_alpha_cut=.5), packed(0, u_alpha_cut=.5)])
    rows = np.zeros((2, oit.DRAW_FLOATS), np.float32)
    rows[:, 53:56] = (1., .1, 0.)
    rows[:, 59] = 1.
    args = dict(looks=(16, 17), rows=rows)
    before = scene.frame(**args)
    assert flags(before) == [True, False]
    assert flags(scene.frame(**args, glob={"u_alpha_cut": 0.})) == [False, False]
    assert flags(scene.frame(**args, glob={"u_has_tex": 1})) == [True, True]
    assert flags(scene.frame(**args, glob={"u_has_tex": 0, "u_clip_on": (0, 1, 0)})) == [True, True]
    assert scene.frame(**args).bundles == before.bundles


def test_direct_encode_checks_each_uniform_and_preserves_order():
    scene = Scene()
    encoder = Recorder()
    draws = [oit.OitDraw(i, i * 3, 3, i, uniforms(4, u_model=np.eye(4), u_nmat=np.eye(3),
                                                 u_viewproj=np.eye(4), u_alpha_cut=cut))
             for i, cut in enumerate((0., .01, -1., .5))]
    scene.pas.encode(encoder, draws, size=(128, 96), samples=4, depth_view=object(),
                     targets=scene.targets, items=scene.items, spec=scene.spec, resolve=False)
    assert [discards(pipe) for pipe, _, _ in encoder.draws] == [False, True, False, True]
    assert [args[-1] for _, _, args in encoder.draws] == list(range(4))
    assert discards(scene.pas.pipeline(4, 4))  # generic callers have no proof
