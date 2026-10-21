"""CPU-only post resource-cache contracts; no adapter or GPU commands are requested."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
try:
    from app.gpu import post as P
except ImportError:
    P = None


class Texture:
    def __init__(self, size=(64, 32, 1), mip_level_count=1, format="rgba16float", **_):
        self.size, self.mip_level_count, self.format = size, mip_level_count, format
        self.views = []
        self.destroyed = False

    def create_view(self, **descriptor):
        assert not self.destroyed
        view = SimpleNamespace(texture=self, descriptor=descriptor)
        self.views.append(view)
        return view

    def destroy(self):
        self.destroyed = True


class Device:
    features = ()

    def __init__(self):
        self.buffers, self.groups = [], []

    def create_sampler(self, **_):
        return object()

    def create_buffer_with_data(self, *, data, usage):
        buffer = SimpleNamespace(data=bytes(data), usage=usage)
        self.buffers.append(buffer)
        return buffer

    def create_bind_group(self, *, layout, entries):
        group = SimpleNamespace(layout=layout, entries=entries)
        self.groups.append(group)
        return group

    def create_texture(self, **descriptor):
        return Texture(**descriptor)


@unittest.skipIf(P is None, "wgpu unavailable")
class PostCacheTests(unittest.TestCase):
    def setUp(self):
        self.post = P.PostPasses(Device())


    def test_views_distinguish_texture_mip_layer_and_default(self):
        post = self.post
        tex = Texture(mip_level_count=4)
        default = post._tview(tex)
        mip0 = post._tview(tex, base_mip_level=0, mip_level_count=1)
        mip1 = post._tview(tex, base_mip_level=1, mip_level_count=1)
        layer0 = post._tview(tex, dimension="2d", base_array_layer=0, array_layer_count=1)
        layer1 = post._tview(tex, dimension="2d", base_array_layer=1, array_layer_count=1)
        assert len({id(v) for v in (default, mip0, mip1, layer0, layer1)}) == 5
        assert post._tview(tex, mip_level_count=1, base_mip_level=0) is mip0
        assert post._tview(tex) is default
        assert post._tview(Texture()) is not default
        assert post._tview(mip1) is mip1
        assert len(tex.views) == 5


    def test_view_eviction_preserves_hot_views_and_bind_groups(self):
        post = self.post
        limit = patch.object(P, "VIEW_KEEP", 2)
        limit.start()
        self.addCleanup(limit.stop)
        hot, cold, newcomer = Texture(), Texture(), Texture()
        group = post._group("pack", object(), b"", [hot])
        hot_view = post._tview(hot)
        cold_view = post._tview(cold)
        assert post._tview(hot) is hot_view  # refresh recency
        post._tview(newcomer)
        assert len(post._views) == 2
        assert post._tview(hot) is hot_view
        assert post._group("pack", group.layout, b"", [hot]) is group
        assert post._tview(cold) is not cold_view
        assert not any(t.destroyed for t in (hot, cold, newcomer))


    def test_uniform_churn_keeps_hot_groups_and_bounds_allocations(self):
        """Changing camera/hover bytes must not periodically flush the unchanged blur group."""
        post = self.post
        resources = [Texture(), Texture(), post.s_lin, post.s_near]
        blur_layout, backdrop_layout = object(), object()
        uniform = P.pack_blur((1 / 64, 0))
        hot = post._group("blur", blur_layout, uniform, resources)
        frames = P.GROUP_KEEP * 3
        for i in range(frames):
            assert post._group("blur", blur_layout, uniform, resources) is hot
            post._group("backdrop", backdrop_layout, P.pack_backdrop((i, 0, 0), (1, 1, 1)), [])
            assert len(post._groups) <= P.GROUP_KEEP
        assert len(post._groups) == P.GROUP_KEEP
        assert len(post.device.groups) == frames + 1
        assert len(post.device.buffers) == frames + 1
        assert [len(t.views) for t in resources[:2]] == [1, 1]


    def test_eviction_and_new_uniforms_do_not_mutate_encoded_groups(self):
        post = self.post
        limit = patch.object(P, "GROUP_KEEP", 2)
        limit.start()
        self.addCleanup(limit.stop)
        layout = object()
        a = P.pack_backdrop((0, 0, 0), (1, 1, 1))
        b = P.pack_backdrop((0, 0, 1), (1, 1, 1))
        encoded = [post._group("backdrop", layout, bytearray(a), [])]
        encoded.append(post._group("backdrop", layout, b, []))
        assert post._group("backdrop", layout, a, []) is encoded[0]
        post._group("backdrop", layout, P.pack_backdrop((1, 0, 0), (1, 1, 1)), [])
        # The second group was evicted; a queued pass still refers to its original bytes.
        rebuilt = post._group("backdrop", layout, b, [])
        assert rebuilt is not encoded[1]
        assert [g.entries[0]["resource"]["buffer"].data for g in encoded] == [a, b]
        assert rebuilt.entries[0]["resource"]["buffer"] is not encoded[1].entries[0]["resource"]["buffer"]


    def test_changed_source_or_sampler_gets_a_new_binding(self):
        post = self.post
        source, replacement = Texture(), Texture()
        layout = object()
        a = post._group("blit", layout, b"", [source, post.s_lin])
        b = post._group("blit", layout, b"", [replacement, post.s_lin])
        c = post._group("blit", layout, b"", [source, post.s_env])
        assert len({id(a), id(b), id(c)}) == 3
        assert a.entries[0]["resource"].texture is source
        assert b.entries[0]["resource"].texture is replacement
        assert c.entries[1]["resource"] is post.s_env


    def test_pack_depth_reuses_view_but_records_every_copy(self):
        post = self.post
        post._run = Mock()
        nd = Texture()
        encoder = object()
        depth = post.pack_depth(nd, encoder)
        assert post.pack_depth(nd, encoder) is depth
        assert len(depth.views) == 1
        assert post._run.call_count == 2
        assert post._run.call_args_list[0] == post._run.call_args_list[1]
        assert post._run.call_args.args == (
            "pack", depth.views[0], "r32float", nd.size[:2], b"", [nd], encoder)
        assert depth.views[0].descriptor == {"base_mip_level": 0, "mip_level_count": 1}
        replacement = Texture(format="r32float")
        assert post.pack_depth(nd, encoder, replacement) is replacement
        assert post._run.call_args.args[1].texture is replacement


    def test_mip_chain_shares_pack_view_and_records_every_level(self):
        post = self.post
        post.far_mips = True
        post._run = Mock()
        post._pipeline = Mock(return_value=(object(), object()))
        encoder = Mock()
        depth = post.pack_depth(Texture(size=(128, 64, 1)), encoder)
        post.build_depth_mips(depth, encoder)
        post.build_depth_mips(depth, encoder)
        _, _, views, groups = post._dmip[id(depth)]
        assert views[0] is post._run.call_args.args[1]
        assert len(depth.views) == depth.mip_level_count
        assert len(groups) == depth.mip_level_count - 1
        assert encoder.begin_render_pass.call_count == 2 * (depth.mip_level_count - 1)
        assert [c.kwargs["color_attachments"][0]["view"] for c in encoder.begin_render_pass.call_args_list] == (
            views[1:] * 2)
        assert [g.entries[0]["resource"] for g in groups] == views[:-1]


    def test_prefilter_reuses_only_the_matching_array_layer(self):
        post = self.post
        post._run = Mock()
        source, target = Texture(), Texture(size=(64, 32, 6))
        encoder = object()
        for layer in (0, 1, 0):
            post.run_prefilter(source, target, layer / 5, 64, encoder, layer=layer)
        calls = post._run.call_args_list
        assert calls[0] == calls[2]
        assert calls[0].args[1] is not calls[1].args[1]
        assert [v.descriptor for v in target.views] == [
            {"dimension": "2d", "base_array_layer": layer, "array_layer_count": 1} for layer in (0, 1)]
        assert calls[1].args[4] == P.pack_prefilter(1 / 5, 64)


    def test_forget_invalidates_all_bindings_and_destroys_only_old_scratch(self):
        post = self.post
        keep, old = (64, 32), (32, 16)
        retained, discarded = Texture(), Texture(size=(*old, 1))
        post._depth.update({keep: retained, old: discarded})
        post._dmip[id(discarded)] = (discarded, object(), [], [])
        old_view = post._tview(retained, base_mip_level=0, mip_level_count=1)
        layout = object()
        old_group = post._group("pack", layout, b"", [retained])
        post.forget(keep)
        assert not post._views and not post._groups and not post._dmip
        assert post._depth == {keep: retained}
        assert discarded.destroyed and not retained.destroyed
        assert post._tview(retained, base_mip_level=0, mip_level_count=1) is not old_view
        assert post._group("pack", layout, b"", [retained]) is not old_group
        post.forget()
        assert retained.destroyed and not post._depth
        assert not post._views and not post._groups


if __name__ == "__main__":
    unittest.main()
