"""Use the split pass's existing index as a coverage record for a single opaque pass."""
from __future__ import annotations

import wgpu

from .shade_split import CAP_MAX_ROWS, XW, ShadeSplit


def supported(gpu):
    """Limit the optimization to the measured adapter and API."""
    info = getattr(getattr(gpu, "adapter", None), "info", {}) or {}
    return (not getattr(gpu, "emulated", False) and getattr(gpu, "backend", None) == "Vulkan"
            and (info.get("vendor_id"), info.get("device_id")) == (0x8086, 0xA780))


def eligible(samples, page0, pages, total_pages, slots, clip, size):
    # Decoded IDs are 31-bit (drawtable.pick_bits). Split entries use
    # 14 bits per coordinate and bit 31 of the index marks mixed coverage.
    return (samples == 4 and page0 == 0 and pages == total_pages and pages > 0 and slots == [0] and not clip
            and max(size) <= 1 << 14 and XW * CAP_MAX_ROWS < 1 << 31)


class CoverageSplit(ShadeSplit):
    """Share allocation, encoding, counters, overflow and edge shading with ShadeSplit."""

    def __init__(self, r):
        super().__init__(r)
        self.available = supported(r.gpu)
        self.single = False

    def _pipes(self, samples, n_pages, page0, feat):
        if self.available and self.single and not self.skip:
            try:
                return self._coverage_pipes(samples, n_pages, page0, feat)
            except (wgpu.GPUValidationError, wgpu.GPUPipelineError, OSError) as exc:
                # No commands for the split have been recorded yet.
                self.available = False
                self.r._warn_once("coverage4", f"using general MSAA resolve ({exc})")
        return super()._pipes(samples, n_pages, page0, feat)

    def _coverage_pipes(self, samples, n_pages, page0, feat):
        from .renderer import ADD, _FEAT_NAMES, _MORPH_NAMES
        r = self.r
        key = ("coverage4", samples, n_pages, page0, feat)
        if key not in r._pipes:
            m = r._resolve_module(samples, n_pages, page0, coverage=True)
            b = self._bgls(samples)
            pages = r._bgl_pages(n_pages)
            constants = {n: float(bool(feat & bit)) for n, bit in _FEAT_NAMES + _MORPH_NAMES}
            dev = r.device
            r._pipes[key] = {
                "cls": dev.create_compute_pipeline(
                    layout=r._layout(r.bgl0_res, r.bgl_shade, b["cls"]),
                    compute={"module": m, "entry_point": "cs_cover4"}, label="coverage4"),
                "args": dev.create_compute_pipeline(
                    layout=r._layout(r.bgl_empty, r.bgl_empty, b["args"]),
                    compute={"module": m, "entry_point": "cs_x_args"}, label="split_args"),
                "shade": dev.create_compute_pipeline(
                    layout=r._layout(r.bgl0_res, r.bgl_shade, b["shade"], pages),
                    compute={"module": m, "entry_point": "cs_x_shade", "constants": constants},
                    label=f"split_shade{n_pages}@{page0}"),
                "frag": dev.create_render_pipeline(
                    layout=r._layout(r.bgl0_res, r.bgl_shade, b["frag"], pages),
                    vertex={"module": m, "entry_point": "vs_fsq"},
                    fragment={"module": m, "entry_point": "fs_cover4", "constants": constants,
                              "targets": [{"format": "rgba16float", "blend": {"color": ADD, "alpha": ADD}}]},
                    primitive={"topology": "triangle-list", "cull_mode": "none"}, label="shade_coverage4"),
            }
        return r._pipes[key]
