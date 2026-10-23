# HZB odd-edge correction — 2026-10-22

Adopted the executable body of frozen `logs/deep-research/cull-odd-edge/candidate.patch`,
removing the isolated-candidate wording. Floor-sized HZB mips now fold each odd
source tail into the final output texel, including the odd/odd corner. Interior
cells retain their dyadic 2×2 footprint. `cull_hzb.wgsl` changes are comments only.
Query coordinates, max reduction, MSAA level 0, settings, and other culling code
are unchanged. This correction is independent of the unresolved indexed Mac defect.

Existing root-owned evidence, inspected here (not rerun):

- [RTX 3080 / Vulkan](../../logs/deep-research/cull-odd-edge/rtx-tiny-02/gpu_results.json):
  16/16 cases passed, zero mip mismatches.
- [Apple M5 / Metal](../../logs/mac-test/hzb-odd-tiny.json): 16/16 cases passed,
  zero mip mismatches.
- Those frozen runs used actual 1×/4× depth → production level 0 → original/candidate
  reductions → actual occlusion query, reproducing the original false occlusions.
- [CPU coverage](../../logs/deep-research/cull-odd-edge/cpu_results_24.json):
  6,760,000 rectangle classes, zero candidate coverage failures (1,393,280 original
  coverage failures). Frozen harness/candidate hashes still match `FREEZE.json`.

The new `tests/gpu/test_hzb_edges.py` has no dependency on research logs. Its GPU
tests render real depth, run both production HZB shaders, compare every mip to
an independent direct-original-pixel oracle, and invoke verbatim production
`occluded()`/`corner()` functions. Nine fixtures per sample count cover bottom,
right, corner, interior single-sample holes, odd render dimensions, solid
occlusion, power-of-two dimensions, and both single-axis orientations. It uses
the existing `GpuUnavailable`/missing-import skip convention; shader errors and
wrong results fail. The solid control ensures culling is not simply disabled.

This implementation round passed Python compilation and two CPU tests, plus
executable-body equivalence with the frozen candidate, the level-0 comment-only
check, and comparison of source assembly/eight inherited fixtures/reference mips
with the frozen harness. That implementation-only round did not import `wgpu` or execute GPU tests.
Root subsequently ran `tests/gpu/test_hzb_edges.py HzbEdgesGPU`: **2 tests,
18 fixture subcases passed on each of RTX 3080 / Vulkan and Mac M5 / Metal**.
The [RTX log](evidence-20261022-metal/rtx-hzb-production-tests.log) and
[Mac log](evidence-20261022-metal/mac-hzb-production-tests.log) both record
`test_depth_1x ... ok`, `test_depth_4x ... ok`, and `OK`, with no skips.
Device attribution comes from root's run report; the terse logs have no adapter
metadata. Originals are `logs/jobs/rtx-hzb-production-tests.log` and
`logs/mac-test/hzb-production-tests.log`. Source and copy hashes are in the
[manifest](evidence-20261022-metal/manifest.json).
These tiny production-shader tests establish synthetic correctness only;
actual-model image acceptance and speed impact remain unknown.

Run from the repository root in PowerShell:

```powershell
# CPU-only checks (executed successfully)
& 'C:\Users\Ethan\Desktop\AnatomyExplorer\Workspace\runtime\python.exe' -B tests/gpu/test_hzb_edges.py HzbEdgesCPU -v
# Root-owned GPU regression: 2 tests, 18 fixture subcases; passed on both adapters
& 'C:\Users\Ethan\Desktop\AnatomyExplorer\Workspace\runtime\python.exe' -B tests/gpu/test_hzb_edges.py HzbEdgesGPU -v
```

SHA-256 of implementation/test files:

```text
74a740fc9a31fa930ffe3562d787fb0e7f1428c2a997a681090b5ba8bbe2bd33  app/gpu/wgsl/cull_hzbn.wgsl
0ade8e2d28865410ebe8be5b7b80f9e2ccf0fbc3efbf1a1de3db12b40b3e75ad  app/gpu/wgsl/cull_hzb.wgsl
1fcaa9c52b223fc9307b0602323d2df775d3187f97761f9e9cba4f66271e8f03  tests/gpu/test_hzb_edges.py
```

No speed gain is claimed. No actual-model image change from this fix has yet
been verified; these are synthetic correctness results, not model-image acceptance.
