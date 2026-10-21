# Viewer pure optimizations, 21 October 2026

Implemented five bounded reuse optimizations against `d5f522fa51d6919b6a3fe28a9e075b531320a92a`
on branch `codex/viewer-pure-optimizations`. All geometry, shaders, materials, resolution, sample counts,
existing LOD rules, visibility decisions and transparency algorithms are unchanged. Model assets were not edited.
The new work removes repeated command encoding, packing, uploads, texture-view allocation, background drawing,
and label-image scans. It does not lower quality settings.

The work is in `C:\Users\Ethan\.t3\worktrees\AnatomyExplorer\codex-viewer-pure-optimizations`.
The preexisting dirty Desktop checkout was preserved. `Open Current.cmd` currently launches the installed
4.0.13 supervisor; these source changes have not been installed, published or merged. The model viewer's
current source default is wgpu (`fast_renderer=True`), with OpenGL fallback. The whole-body atlas uses its
separate OpenGL renderer; its label optimization applies there.

## Recovered S2 backlog

The older coordinator is the 12 October 2026 session
`C:\Users\Ethan\.claude\projects\E--Full-Body-Handoff-10-11-26\c59e3e6a-10ca-46f7-83c5-b8cda98abbe6.jsonl`.
The newer integration coordinator is the 15 October session in the same directory,
`d81fbba3-7b6d-4a0e-9f83-9688a251c831.jsonl`.

The durable backlog is `E:\Full Body Handoff 10-11-26\pipeline\notes\viewer-speed-20261013.md`,
especially lines 105-148. The newer `pipeline\HANDOFF-S2-20261018.md` concerns integration and queue/code repairs.
The original benchmark folders moved during cleanup are no longer present, so historical numbers are not
treated as new measurements.

| Historical idea | Current disposition |
| --- | --- |
| L4: load saved GPU geometry pages instead of rebuilding | Already connected in baseline `_geometry_for_model`; retain existing loading and fallback. |
| Avoid occlusion-piece preparation before obvious fallback | Already handled in `app/renderer.py`: `_occ_hint` returns before `_pieces`. |
| Cut-plan caching | Implemented exact shading-input reuse and redundant input-upload suppression; camera-dependent planning remains live. |
| Screen-space pass overhead | Reuse unchanged backdrop pixels and descriptor-specific texture views. |
| CPU command overhead | Added wgpu visibility render bundles for repeated command lists. |
| Ghosting/x-ray and moving-frame depth-prepass replacement | Deferred: no demonstrated replacement preserves ordering, transparency and first-frame visibility across all cases. |
| Triangle reordering | Deferred: unmeasured gain, with primitive-pick and equal-depth ordering obligations. |
| Whole-body fast-renderer migration/back-face culling | Retained historical exclusion: open surfaces, inside views and cut faces make unproved changes unsuitable. |
| L5 disk budgets / L6 background preparation / L7 progress text | Outside measured rendering bottlenecks; no new loading or background-preparation policy. |

Existing AO depth mips, whole-body conservative occlusion and same-frame fallback, load-thread preparation,
state caches and resize cleanup are baseline work, not claimed as new improvements.

## Implementation and research

1. **Visibility command reuse, `app/gpu/renderer.py`.** One render bundle records the original draw order and
   bindings after a draw list of at least 16 entries repeats. Draw-list, pipeline and resource identity changes
   invalidate it. Camera, material, transform and animation buffers remain live. Classified cut commands keep
   their existing path. `ANATOMY_RENDER_BUNDLES=0` is a diagnostic bypass. The
   [WebGPU explainer](https://gpuweb.github.io/gpuweb/explainer/) describes bundles as a way to reduce repeated
   command/validation work; [wgpu's render-pass API](https://wgpu-py.readthedocs.io/en/latest/generated/wgpu.GPURenderPassEncoder.html)
   provides their replay operation. Actual-model timings below do not exercise bundles, so their gains must
   not be attributed to bundles.
2. **Exact cut-face reuse, `app/gpu/caps.py`.** Resolve material callbacks every frame, then reuse packed shading
   records only when field names, dtypes, shapes and bytes match. Five CPU-owned, GPU-read-only input buffers
   skip writes only when destination identity and bytes match. Growth, release and failed writes invalidate
   reuse. Camera classification, scissors, transforms and GPU compute outputs are always updated.
3. **Post-pass resource reuse, `app/gpu/post.py`.** Bounded LRU caches evict individual entries instead of
   clearing all hot entries. Texture views include their mip/layer descriptor in the key. Bindings retain
   immutable uniform bytes and resource references. [GPUTexture documentation](https://wgpu-py.readthedocs.io/en/stable/generated/wgpu.GPUTexture.html)
   explains views of texture storage; [GPUDevice documentation](https://wgpu-py.readthedocs.io/en/stable/generated/wgpu.GPUDevice.html)
   documents buffer creation. The allocation fixture reduced 20 depth views to one while preserving 20 copy
   passes, and 292 bind groups/uniform buffers to 289 across 288 changing-uniform iterations. These are
   allocation counts, not a standalone frame-time or GPU-bandwidth claim; LRU lookup has a CPU cost.
4. **Backdrop reuse, `app/gpu/renderer.py`.** Preserve the owned background texture while its identity and exact
   packed shader inputs match. Commit reuse only after successful submission. Exposure, tone mapping, colours,
   spotlight changes and target replacement still redraw. Profiling timestamps remain valid. This removes an
   unchanged full-screen pass without altering any output pixels.
5. **Atlas cut-label scan reuse, `app/viewport.py`.** Cache each member's eligibility within one fixed sampled
   image. Shared fallbacks avoid repeated counts; known-ineligible members avoid repeated pin searches.
   Thresholds, sampling, preferred order, ties, pin placement and label bounds are unchanged. NumPy documents
   the [count](https://numpy.org/doc/stable/reference/generated/numpy.count_nonzero.html) and
   [coordinate extraction](https://numpy.org/doc/stable/reference/generated/numpy.nonzero.html) operations removed
   by this local reuse. A whole-image histogram alternative was rejected because it regressed small label sets.

## Measured performance

NVIDIA RTX 3080, Vulkan, Windows, Python 3.12, wgpu 0.32.0. Offscreen 3840 x 2160, 4x MSAA, unchanged default
lighting/AO/quality. Each scene runs in its own fresh process. Three rounds alternate variant order, with
36 timed frames per round and six warm-up frames per variant. Both follow the same camera trajectory.
The baseline renderer, post and cap modules are loaded directly from the baseline Git revision.

`encode` is CPU wall time around `render()`. `completed` includes ordered GPU completion and the existing
`wait_idle` helper's synchronization overhead. It is not native-window presentation FPS or GPU timestamp time.
These are local measurements, not hardware-independent guarantees. Raw p95 values are retained; tails were
noisy, and the kidney cut-view p95 increased despite its lower median.

| Scene | Motion | Encode median ms, before -> after | Completed median ms, before -> after | Median completed reduction |
| --- | --- | ---: | ---: | ---: |
| Synthetic 1,024 parts | Orbit | 2.245 -> 2.116 | 9.473 -> 9.546 | -0.8% |
| Synthetic 1,024 parts | Cut orbit | 7.567 -> 7.593 | 12.828 -> 12.332 | 3.9% |
| Synthetic cap fixture | Orbit | 1.134 -> 1.127 | 3.692 -> 3.751 | -1.6% |
| Synthetic cap fixture | Cut orbit | 2.280 -> 2.143 | 5.397 -> 5.068 | 6.1% |
| Tongue papillae | Orbit | 1.447 -> 1.351 | 5.964 -> 5.818 | 2.4% |
| Tongue papillae | Cut orbit | 5.425 -> 5.068 | 12.080 -> 11.752 | 2.7% |
| Kidney nephron | Orbit | 1.299 -> 1.259 | 3.184 -> 2.885 | 9.4% |
| Kidney nephron | Cut orbit | 2.257 -> 2.207 | 6.929 -> 5.601 | 19.2% |

The synthetic plain orbit executed 84 bundle replays in 108 timed frames; changing draw lists use the normal
path. The tongue exercised existing culling (30 draw slots), with no bundle replay. The kidney had five draw
slots and no bundle replay. Its loaded model contains 7.85 million triangles, but this does not mean all those
triangles are drawn in these views. Both variants have identical recorded culling/draw-slot/LOD histories.
Every timed variant began with a warm backdrop: baseline draws 108 backdrop passes per mode, optimized draws zero.
Near-flat or slightly slower cases above are retained, not omitted.

The separate atlas CPU fixture checks the complete label-placement method at 1280 x 800, nine alternating
rounds of three calls. It also verifies exact full output on 150 seeded randomized fixtures.

| Synthetic label workload | Before ms | After ms | Speedup |
| --- | ---: | ---: | ---: |
| 128 pinned fallback members | 277.742 | 41.096 | 6.76x |
| Eight groups sharing fallback members | 321.557 | 57.356 | 5.61x |
| One unpinned label | 2.982 | 3.006 | Approximately unchanged |
| 32 unshared labels | 9.463 | 9.562 | Approximately unchanged |

These are CPU fixture measurements, not whole-body rendered-frame gains.

## Correctness and limits

- Main focused suite: **116 passed, 3 skipped, 48 subtests passed**. Skips were three OpenGL widget-context
  checks in `test_frame.py` in the combined offscreen process; GPU cap/frame/culling/OIT checks otherwise ran.
- The subsequently strengthened visibility-bundle subset passed **all six tests**. It compares first transition
  and first replay colour, IDs, flags, depth and packed triangles, renders after model replacement, and verifies
  actual bundle execution with live animated morph updates. Animation changes colour/depth immediately while
  reusing the same bundle. This adds one test to the five that were in the main run.
- Four isolated 4K scenes, eight display states and four frames per state: **128 exact comparisons** of colour,
  item IDs and flags, including the first changed frame and subsequent replay frames. States cover normal,
  selection, hide, ghost, alpha, cut, cut selection/hover and restoration.
- At 640 x 480, another **128 exact comparisons** additionally cover full depth and packed triangle images,
  with sampled original part/LOD/primitive mapping. Synthetic and cap fixtures share a process; each actual
  model is isolated. The original-triangle mapping is sampled, not checked at every pixel.
- Dedicated tests cover immutable uniforms across eviction before submission, live texture contents through
  reused views, cache invalidation, buffer recreation/failure, backdrop input/target changes, camera/resize/MSAA,
  transform updates and release. Independent Astra reviews found no actionable cache-lifetime or correctness defect.
- A preexisting multi-scene repeatability problem remains: two untouched baseline renderers, after the same
  preceding scenes, differed on a tongue cut-selection frame by three colour channels (one 8-bit step each)
  and 739 depth values (maximum 0.000003814697265625). IDs, flags and triangle mapping matched. The optimized
  comparison also exposed this sequence-dependent issue; isolated actual-model comparisons passed exactly.
  No tolerance was loosened to hide it. The baseline-control failure is preserved in the evidence directory.
- Native interactive window presentation, macOS/Metal, other GPUs and exhaustive multipage/compressed-culler
  fallback combinations were not validated here. Offscreen evidence does not establish universal parity.

## Reproduction and evidence

Run from the worktree with its normal dependencies. This machine's runtime is
`C:\Users\Ethan\Desktop\AnatomyExplorer\Workspace\runtime\python.exe`.

```powershell
$py = 'C:\Users\Ethan\Desktop\AnatomyExplorer\Workspace\runtime\python.exe'
foreach ($scene in @('synthetic1024', 'cut_fixture', 'tongue_papillae', 'kidney_nephron')) {
    & $py tools/perf/gpu/pure_optimizations.py --models $scene --size 3840 2160 --rounds 3 --frames 36 --images --out "logs/validated-4k/$scene"
    if ($LASTEXITCODE -ne 0) { throw "Comparison failed: $scene" }
}
& $py tools/perf/gpu/pure_optimizations.py --models tongue_papillae --size 640 480 --deep-parity --parity-only --out logs/deep-tongue
& $py tools/perf/atlas_cut_labels.py
```

Focused test command (pytest is installed under `logs/test-deps` on this machine):

```powershell
$env:PYTHONPATH = Join-Path (Get-Location) 'logs/test-deps'
$checks = @(
    'tests/gpu/test_backdrop_reuse.py', 'tests/gpu/test_visibility_bundles.py',
    'tests/gpu/test_post_cache.py', 'tests/gpu/test_post_cache_pixels.py',
    'tests/gpu/test_caps_reuse.py', 'tests/gpu/test_caps.py', 'tests/gpu/test_caps_skip.py',
    'tests/gpu/test_caps_cluster.py', 'tests/gpu/test_frame.py', 'tests/gpu/test_frame_cull.py',
    'tests/gpu/test_cut_classify.py', 'tests/gpu/test_oit.py', 'tests/test_draw_table_cache.py',
    'tests/test_post_scratch.py', 'tests/test_atlas_cut_label_counts.py', 'tests/test_atlas_picking.py',
    'tests/test_atlas_scissor_state.py', 'tests/test_radiology_reference_labels.py', 'tests/test_label_readback_cache.py'
)
& $py -m pytest -q -rs -p no:cacheprovider @checks
```

Use `--baseline-control` with `--models synthetic256,cut_fixture,tongue_papillae,kidney_nephron --size 640 480
--deep-parity --parity-only` to investigate the baseline repeatability issue. GPU jobs must run serially.

Raw final results, source SHA-256 hashes, quality settings, per-frame state comparisons and timing attribution:
[2026-10-21-evidence](2026-10-21-evidence/). Local before/after 4K captures are in
`logs/validated-4k/<scene>/`; they are not model assets. The cut tongue capture was also visually inspected.
