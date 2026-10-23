# Deeper viewer investigation, 21 October 2026

The accepted local implementation comprises worker page preparation (L4), material-feature OIT
specialization, the static atlas transparency shader, and the reviewed bounded 28-structure
**source-layout** ghost LOD policy. Native Metal resolve is integrated and its integrated GPU
check passed within the documented 1-LSB color allowance. Shared composite sampling is
integrated from the exact tested shader, with five CPU tests passing. The final combined Mac smoke on actual artery passed diagnostics; visual review
remains a separate requirement. These are local
worktree changes: **no release, publication, installation or installed-app update occurred**.
Reference revision: `594d09796f74228e54dcbcb313c616bc210c4df1`; captured source hashes identify
uncommitted tested builds.

Measured gains are workload-specific: the current atlas on Apple M5 improves from **16.293 to
11.849 ms** in ghost focus (about **61 to 84 FPS**) and **14.107 to 10.583 ms** in the cut case,
while normal view stays approximately **19.24 ms**. RTX actual-model OIT specialization reduces
moving-camera wall time by about **19.7% for nervous** and **7.4% for liver** in the tests below.
On the historical heavy atlas, source-layout bounded LOD measures **10.783 -> 9.109 ms fit**
and **10.824 -> 9.207 ms orbit**, approximately **18.4% / 17.6% more FPS** with the exact
gallery profile and unchanged static shader. These figures measure different changes and
workloads; they must not be added or generalized.

**The previous approximately 38-50% combined FPS claims are experimental and withdrawn from
normal-path/shipped acceptance.** Cache-fetch ordering passed the 128-pair default and
128-pair gallery reviews, but FAILED dense authored-opacity 0.7 and ghost-alpha 0.7 challenges
with coherent visible artifacts. Normal `Dataset` now retains source layout. Cache-fetch is
available only with the explicit unsafe research opt-in
`ANATOMY_ATLAS_LAYOUT_RESEARCH_UNSAFE_ORDER=1`; merely having a valid cache cannot enable it.
Source-layout bounded LOD remains guarded. Its exact gallery appearance predicate is accepted;
source-layout timing below is measured directly. The final independent gallery visual review
PASS covers the 96 captured source-order pairs and is not inferred from cache-fetch.

The current default atlas contains **12,694,665 loaded triangles, including findings**. It uses
source layout/full geometry under the present LOD schema, so it does not inherit the historical
91.187M-triangle atlas geometry gain. Its independent static shader is applicable.

## Quality standard and remaining acceptance

The user's standard is indistinguishable **visible quality at 3840 x 2160**, including
motion and zoom. Subpixel differences are allowed. Bit identity and image statistics are
diagnostics, not the visual acceptance standard. Derived buffers must preserve source anatomy;
cuts, focus, thin structures, transparency, selection and first-frame behavior matter.

The completed review covers **286 4K pairs**: 128 default combined, 128 gallery, and 30 dense
index challenges. Both bounded profiles PASS only their captured states; dense opacity FAILS.
Exact IDs/depth/picks do not excuse the visible shading defects. The reviewed gallery capture
used GUI-derived settings without launching a GUI. Live UI acceptance is separate.

The missing `bg_spot_strength` guard is now present, with only the exact reviewed gallery
palette admitted. Root reports the unsafe layout gate complete with 57 tests and the final CPU
suite at **222 passed / 117 subtests** (`logs/final-cpu-suite.log`). The final addendum is
**89 passed / 109 subtests** (`logs/final-cpu-addendum.log`); it overlaps the main suite, so these
counts must not be summed as unique tests. This documentation task
ran no renderer, GPU or CPU test suite. The source-gallery harness initially failed its GL-version
assumption; root corrected the harness to prefer 430/fall back to 410 and require chunks only
for indirect drawing, then reran `production-source-gallery-final2` successfully. That is not evidence of a
production-renderer failure. The final 96-pair source-gallery capture completed all eight scenarios: zero fallback
failures and all 96 ID/depth pairs exact. Its independent native visual review PASS found no
blocking faceting, missing branches, speckle or sampled transition defect. All 37 full-fallback
RGB pairs are exact. Continuous live motion remains outside this saved-capture review.

## Implemented production paths

| Path | Implemented behavior | Boundary |
| --- | --- | --- |
| L4 worker pages | Validate, bake/open and bounded-preread pages in the existing worker using published GPU facts; bounded aligned flushes yield between chunks. Upload stays on the graphics thread. | Missing/stale GPU facts retain the synchronous fallback; backend changes discard unused prepared mappings. Remaining GUI upload/first-frame stalls are real. |
| OIT material features | Specialize each effective material's enabled shader features in the production OIT renderer. | Enabled shading equations, contributing layers, geometry and MSAA are preserved. No neutral-blend exit or interpolated-lighting approximation is enabled. New feature combinations can compile synchronously. |
| Native Metal resolve | Integrated native resolve on the supported Metal path; integrated fixture accepted within 1-LSB final color. | Exact semantic checks; intermediate accumulation/weight need not be bit-identical. Synthetic timing is not actual-model or universal gain. |
| Shared composite sampling | Integrated the exact shared-only shader tested on RTX/M5; five CPU tests passed and final Mac actual-artery smoke passed diagnostics. | No specialization. Savings depend on active outlines; combined smoke is not a controlled A/B timing. |
| Static atlas transparency | Select an explicit static shader interface for supported untextured, nonanimated atlas geometry; retain the generic shader fallback. | Draw-range and loop fallback paths tested on current and heavy atlases. No new geometry reduction is implied by this shader alone. |
| Derived cache/fetch layout: research only | Normal `Dataset` uses source layout. An explicit unsafe research environment opt-in is required before any validated cache/fetch pair can be selected. | Dense opacity review failed. Cache validity and exact triangle content do not establish appearance equivalence. No default-path gain is claimed. |
| Bounded ghost LOD | Production loader/importer retains the reviewed 28 structures on source layout; unsafe reordered-layout research remains separate. Current-frame projection gate uses the reviewed 0.5-pixel budget and 0.8 coarsen factor. | Only the reviewed heavy atlas/sample and supported appearance. Close views, clipping, selected/hovered/focused anatomy and unsupported state return to full geometry as applicable. No runtime simplifier, broader structure population or looser level is claimed. |

The LOD tail is **41,992,524 bytes** and is appended to the GPU index buffer without constructing
a second full packed atlas index buffer on the CPU. The production combined timing harness,
however, deliberately holds two renderer buffer sets for baseline and candidate. Its peak process
working set was **11,338,416,128 bytes (11.338 GB decimal)**. That is a two-renderer benchmark peak,
**not normal application memory usage** and not GPU VRAM usage.

## Measured timing evidence

All RTX measurements here use the RTX 3080 at 3840 x 2160. Model-viewer tests retain 4x MSAA.
Runs are workload-specific. Completed-frame wall time includes the synchronization helper;
GPU timestamps are separately sampled and calibrated. Do not add GPU pass time to CPU submission
or waiting, and do not add individual optimization gains to predict a combined result.

### Accepted source-layout LOD: final gallery timing

The final production predicate run keeps **original source ordering**, disables cache-fetch,
and uses the same static shader for both variants. On the historical heavy atlas, 80 timing
frames (40 per scenario, no image captures in timed frames) give:

| Scenario | Full geometry | Bounded source-layout LOD | Approximate FPS |
| --- | ---: | ---: | ---: |
| Fit | 10.7831 ms | 9.10875 ms | 92.7 -> 109.8 (+18.4%) |
| Orbit | 10.8241 ms | 9.20690 ms | 92.4 -> 108.6 (+17.6%) |

This isolates the guarded LOD benefit in the exact gallery profile, not the static shader or
reordered layout. It does not imply a current-default-atlas gain or close-view LOD savings.
Evidence: `source-gallery-timing.json`. The final 96-pair capture completed all eight scenarios with zero fallback failures and
96/96 exact ID/depth pairs; its independent native visual verdict is PASS within those captured
conditions. See [the retained review](2026-10-21-deep-evidence/source-gallery-review.md). Retained numeric evidence:
`source-gallery-visual.json`; full captures remain in
`logs/deep-research/lod-expanded/production-source-gallery-visual-final`.

### Experimental combined historical atlas: not enabled normally

The production `Dataset`/`Renderer` comparison uses source layout + generic shader + full geometry
as baseline, versus cache/fetch layout + static shader + bounded LOD. It uses 60 frames per scenario,
120 rows total, with `capture_every=0`; readback-heavy visual-run timings are excluded.

| Scenario | Baseline completed frame | Combined completed frame | Approximate FPS |
| --- | ---: | ---: | ---: |
| Fit | 11.24645 ms | 7.97205 ms | 89 -> 125 |
| Orbit | 11.51875 ms | 8.43955 ms | 87 -> 118 |

In the fitted timing row, transparent triangles fall from **83,697,672 to 59,890,764**;
opaque/mask geometry remains full. This is a production-path combined measurement, not a sum
of prototype estimates. This measured cache-fetch combination is now research-only after the dense visual failure;
it does not quantify the surviving source-layout implementation. Evidence: `production-combined-timing.json` in the bundle.

### Integrated actual-model OIT

The integrated harness runs baseline / features / baseline. Completed-frame medians below are
from the **36-frame moving-camera sequence** at distance scale 0.35. GPU pass timestamps come
from separate repeated samples at the final view; their values need not equal the moving-camera
wall medians. This also explains why these numbers differ from the earlier fixed-view prototypes.

| Actual stage-0 model | Baseline wall, two runs | Specialized wall | Baseline OIT GPU pass, two runs | Specialized OIT GPU pass |
| --- | ---: | ---: | ---: | ---: |
| Nervous GLB, 40,325,768 triangles / 577 parts | 169.338 / 166.204 ms | 134.777 ms | 183.370 / 184.771 ms | 147.046 ms |
| Current library liver lobule, 44,183,704 triangles / 26 parts | 45.281 / 45.613 ms | 42.089 ms | 37.118 / 37.330 ms | 34.803 ms |

The wall-time improvements against the mean of the two baseline medians are about 19.7% and 7.4%.
These files are performance-only (`status: not_run` refers to parity checks, which were not run
in these captures; `render_ok: true`). They must not be described as actual-model exact-parity
certificates. Stage 0 already uses indexed drawing. Restoring indexed reuse for compressed OIT
would not explain these measurements. Evidence: `oit-integrated-nerv-timing.json` and
`oit-integrated-liver-timing.json`.

### Final L4 real-GPU/Qt result

Separate empty derived page stores, already-prepared liver geometry/clusters, a real Qt event
loop and the existing device's published limits were used. OS pages were not forcibly evicted.

| Path | Worker preparation | GUI set_model | First frame | Worker heartbeat max | Overall heartbeat max |
| --- | ---: | ---: | ---: | ---: | ---: |
| Synchronous miss | n/a | 4.286 s | 0.291 s | n/a | 4.583 s |
| Worker miss | 3.775 s | 0.260 s | 0.113 s | 23.4 ms | 0.375 s |
| Worker hit | 0.302 s | 0.469 s | 0.135 s | 10.5 ms | 0.606 s |

All three first-frame color hashes match exactly. An earlier 815.9 ms `mmap.flush` stall motivated
the bounded flush implementation: CPython 3.12 retains the GIL during that call. These final
measurements demonstrate reduced GUI blocking, not reduced total preparation work or a worst-case
OS latency guarantee. A separate CPU run had an unlocalized 128.9 ms outlier. Evidence:
`page-worker-final.json`. Earlier loading-stage decomposition remains in `liver-loading.json`;
it must not be substituted for end-to-end Qt timing.

## Validation evidence

### RTX OIT: 372 exact 4K comparisons

The original integrated sweep supplies 72 comparisons per compression stage (64 renderer + 8
direct), or **216 across stages 0/1/2**. The ordinary-translucency/opacity-transition extension
adds 52 per stage (28 renderer + 24 direct), or **156 more**, yielding **372 total**. These counts
include candidate comparisons and baseline-repeat controls; they are not 372 independent models.
The extension also records 78 exercise checks and 80 transition timing samples per stage.

All captured fields are exact in those runs: final color, IDs, flags, depth, transparency
accumulation/weight and sampled picks where applicable. Coverage includes first/replay transitions,
animated stage-0 texture data and direct pass replay. These are compact synthetic fixtures exercising
production renderer paths, not the large actual-model timing workload. First-use pipeline compilation
latency is recorded separately; warmed timing does not bound first-use stutter. Evidence:
`oit-integrated-stage{0,1,2}.json` and `oit-ordinary-stage{0,1,2}.json`.

### Static atlas shader: 144 paired frames

Current and historical-heavy atlases each have 54 DrawRanges pairs and 18 loop-fallback pairs,
for **144 paired 4K frames**. All draw statistics, IDs, depth and normals match exactly. The
current atlas has maximum RGB differences of 2/255 and the heavy atlas 1/255, with only a few
changed pixels per frame. This supports the static path's semantic parity without pretending
bit identity is the user's quality standard. Evidence: four `static-*-comparison.json` files.

### Layout and bounded LOD

The layout importer revalidated all 2,642 structures / 91,187,044 triangles and 45,714,588 complete
vertex records in the heavy dataset. Exact triangle content does not guarantee identical alpha
blending after triangle reordering. The earlier 52-frame layout comparison retained identical IDs
and depth; worst image MAE was 0.174/255 and peak channel difference 85. Those are diagnostic bounds,
not a visual verdict on every future camera.

The previous LOD-only review accepted the prepared 28-structure sample under its conservative gate:
128 native 4K pairs, eight scenarios, targeted native-pixel inspection, and exact close/selection/cut
fallbacks. Fourteen old-level transition diagnostics were distinguished from presented frames.
That review does not certify arbitrary opacity/background settings, close-range LOD (which falls back),
new structures or continuous-motion behavior. Retained evidence: `lod-visual-review.md`,
`lod-visual-summary.json` and `index-52-frame-comparison.json`.

The final combined review is retained as `combined-visual-review.md` and
`combined-visual-summary.json`. Default and gallery each have 128/128 exact depth/ID pairs and
zero fallback failures, but dense authored opacity 0.7 changes bowel shading and ghost alpha
0.7 changes a coherent highlight. Largest >8/255 clusters are 3,715 and 977 pixels respectively.
A smaller global MAE cannot override these visible defects. No safe opacity cutoff was established.
The source-layout fallback is the resolution adopted for normal use.

### Apple M5: current atlas production static shader

`m5-atlas.json` records an offscreen production-renderer A/B/A on the actual 12.695M-triangle
current atlas at 3840 x 2160, source layout, unchanged FXAA and GUI-derived gallery settings.
Baseline below is the mean of the two generic medians. No GUI overlays were rendered.

| Case | Generic baseline | Static interface | Approximate FPS |
| --- | ---: | ---: | ---: |
| Normal | 19.243 ms | 19.216 ms | 52 -> 52 |
| Ghost focus | 16.293 ms | 11.849 ms | 61 -> 84 |
| Torso close | 18.163 ms | 18.151 ms | 55 -> 55 |
| Cut union | 14.107 ms | 10.583 ms | 71 -> 94 |
| State stress | 15.254 ms | 11.369 ms | 66 -> 88 |

IDs, depth and draw statistics match. Four cases are color-exact; state stress changes three
pixels by at most 1/255. First use is distinct: the normal generic first frame took 202.292 ms,
versus its warmed 19.254 ms median. A warmed FPS figure does not bound startup/pipeline stutter.

### Current actual models: portability and remaining cost

The single-build production model tests use current oesophagus wall (678,785 triangles) and
muscular artery (1,357,110 triangles), 4K / 4x MSAA. M5 fitted views are about 18.75 ms and close
views 49-52 ms; RTX fitted views are 5.3-5.8 ms and close views 13.6-14.6 ms. These are baseline
workload observations, not old/new speedups or cross-device pixel-parity claims. The retained
compact records preserve asset hashes, actual adapter, first/replay checks and timing summaries.
Their status is `diagnostics_passed_visual_review_required`; diagnostics passing is not visual
acceptance. Loaded process RSS is not VRAM, file-read time is not cold disk time, and load excludes
GUI queueing and SciPy warmup. OS/driver caches were not forcibly cold.

### Integrated native Metal resolve and composite sampling

The integrated native result (`m5-native-integrated.json`) is `accepted_1lsb`, with exact
semantic checks and maximum final RGB difference 1/255, not bit-identical color. It contains
92 renderer records (46 native-feature comparisons + 46 baseline-repeat controls) and 32
direct records (16 native-feature + 16 baseline-repeat). The runtime records 78 native-pass
executions. Intermediate accumulation/weight can differ: exact semantics refers to IDs, flags,
depth and picks, not every floating-point buffer. Independent review was clean.
Synthetic baseline wall medians are **18.9436 / 18.8594 ms**, versus **17.4129 ms** native
(about 8% less completed-frame time). Earlier actual-model improvement was approximately 3%
according to root; final actual-model integrated measurements are not substituted by this fixture.

The composite experiment is exact on RTX and M5 across all 13 cases, first/replay captures and
three variants. Only the shared-sampling shader is now integrated (five CPU tests passed), SHA-256
`ed24d35c3b4a09e8ad31c9fa7fa5bb4f54d28cc5cee999c4707ccb861883e6bf`;
no specialization is included. M5 current muscular-artery medians with both outlines improve approximately
**21.78 -> 20.276 ms**, and ghost **26.40 -> 24.904 ms**; no-outline cost is essentially flat.
These prototype measurements used the previous resolve and do not measure the combined native
resolve plus composite integration. Final Mac native+shared smoke completed on the current muscular artery at 4K / 4x MSAA
(`m5-final-artery.json`, EXIT 0, diagnostics passed, assets unchanged). Warmed completed-frame
medians are fit 18.920 ms, orbit 18.887 ms, close 52.058 ms and ghost selection 23.598 ms. This
is a final-build smoke, not an A/B gain measurement. Root inspected the ghost/cut captures;
the generic `diagnostics_passed_visual_review_required` marker is not a new test failure and
does not itself confer comprehensive visual acceptance.
Do not add prototype savings to native resolve or atlas timings. AO research is parked.

## Reproduction commands and artifact boundaries

The following are reproduction commands for the root GPU owner, **not commands run by this report
update**. Use fresh output directories and serialize GPU work. No GPU, SSH, geometry preparation,
source-code edits, installed-app update or publication was performed by this documentation task.

```powershell
$py = 'C:\Users\Ethan\Desktop\AnatomyExplorer\Workspace\runtime\python.exe'
$ds = 'E:\Full Body Handoff 10-11-26\pipeline\out\male\app\anatomy'
$layout = Join-Path $PWD 'logs\atlas-layout-cache'
$lod = Join-Path $PWD 'logs\atlas-lod-cache'

# Historical UNSAFE research reproduction only; not the accepted normal path.
# Existing validated caches required; no preparation is hidden in these commands.
$env:ANATOMY_ATLAS_LAYOUT_RESEARCH_UNSAFE_ORDER = "1"
& $py tools/perf/atlas_lod_compare.py --allow-gpu `
  --manifest logs/deep-research/lod-expanded/sample/manifest.json `
  --layout cache-fetch --layout-cache $layout --lod-cache $lod --baseline-source `
  --frames 60 --scenarios fit orbit --capture-every 0 --out logs/repro-combined-timing
Remove-Item Env:ANATOMY_ATLAS_LAYOUT_RESEARCH_UNSAFE_ORDER
# Visual rerun: requires the same explicit unsafe opt-in; same command with --frames 16 --capture-every 1 and
# --scenarios fit orbit zoom selected cut posterior head-close thin-artery.

& $py tools/perf/gpu/oit_features.py --run-gpu --stages 0 --samples 4 `
  --model 'E:\Full Body Handoff 10-11-26\pipeline\out\male\nerv.glb' `
  --distance-scale 0.35 --frames 36 --perf-only --out logs/repro-oit-nerv
& $py tools/perf/gpu/oit_features.py --run-gpu --stages 0 --samples 4 `
  --model liver_lobule --catalog --distance-scale 0.35 --frames 36 `
  --perf-only --out logs/repro-oit-liver
& $py tools/perf/gpu/oit_features.py --run-gpu --stages 0 1 2 --samples 4 `
  --cases normal --parity-only --require-exact --out logs/repro-oit-normal
& $py tools/perf/gpu/oit_features.py --run-gpu --stages 0 1 2 --samples 4 `
  --cases new --parity-only --require-exact --out logs/repro-oit-ordinary
& $py tools/perf/gpu/page_loading.py --run-gpu --model liver_lobule `
  --cache-base logs/repro-pages-cache --out logs/repro-pages

# Static comparisons: repeat for current data/anatomy and $ds. For the loop
# fallback add --no-ranges --cases state_stress,alpha_boundary,ghost_fallthrough.
# Capture baseline/current into separate fresh folders.
& $py tests/atlas_static_transparent_parity.py --dataset $ds --variant baseline `
  --frames 6 --buffers --out logs/repro-static-baseline
& $py tests/atlas_static_transparent_parity.py --dataset $ds --variant current `
  --frames 6 --buffers --out logs/repro-static-current
& $py tests/atlas_static_transparent_parity.py `
  --compare logs/repro-static-baseline logs/repro-static-current --out logs/repro-static-diff
```

Layout preparation/import and identity rules are documented separately in
[atlas-layout-cache.md](atlas-layout-cache.md). Bounded LOD has the CPU-only
`tools/import_atlas_lod.py --dataset ... --manifest ... --cache ... --layout cache-fetch --layout-cache ...`
importer; this report task did not rerun it. Disable switches are `ANATOMY_ATLAS_LAYOUT=0`,
`ANATOMY_ATLAS_LOD=0` and `ANATOMY_STATIC_TRANSPARENT=0` for controlled baseline comparisons.

The OIT harness uses the pinned reference revision, or its verified exported reference folder
via `--reference`. The LOD comparison harness uses research camera/event helpers under `logs/`;
it does not load a prototype renderer or simplifier. Those helpers, source datasets, prepared
geometry caches and large native captures are **not bundled** here. Reproduction requires them;
the small evidence bundle is a durable result/provenance record, not a self-contained benchmark.

Focused CPU regression commands are provided for maintainers; no new test-run result is claimed
by this documentation-only update:

```powershell
& $py -m unittest tests.test_atlas_layout tests.test_atlas_lod tests.test_atlas_lod_focus `
  tests.test_atlas_static_transparent tests.test_oit_features -v
& $py -m unittest tests.gpu.test_page_prepare tests.gpu.test_page_flush `
  tests.gpu.test_viewport_page_cleanup -v
```

[The evidence manifest](2026-10-21-deep-evidence/manifest.json) records SHA-256 and byte sizes for
all retained evidence. Small raw JSON files are copied byte-identically. The six RTX OIT validation files retain
every field with whitespace compacted; larger new records use explicit compact field selection.
Original and retained SHA-256/byte counts and selection rules distinguish these treatments. The manifest is the authoritative
inventory; all retained hashes, sizes and original source hashes were checked locally. The
45 retained evidence files plus manifest occupy approximately 1.99 MB (decimal). No native image captures, meshes or cache buffers are copied. Review image links
refer to the original local evidence directories. This bundle is a result/provenance record,
not a self-contained benchmark or a release package.

## Research context and prototypes

The initial heavy-atlas ghost pass cost about 8.12 ms even at 4K versus 7.45 ms at 720p;
pipeline counters recorded 99.796M vertex and 4.130M fragment invocations. Conversely, nervous
close x-ray OIT fell from about 115.99 ms at 4K to 26.66 ms at 720p. These motivate separate
geometry/front-end and fragment-work investigations; they do not identify every hardware bottleneck.
Profiles and counters are retained alongside the current-atlas baseline.

The earlier fixed-view OIT prototypes measured nervous OIT 116.016 / 115.813 -> 91.239 ms and
liver 34.819 / 34.498 -> 30.828 ms. They motivated the implementation but are superseded by the
integrated timing table for production claims. Standalone static-interface profiling measured
8.206 -> 7.557 ms in the heavy ghost pass; no independent ordinary-GUI speed claim follows.

GPU-resident coalesced visibility submission remains a **prototype** (opaque frame 8.178 ->
7.820 ms; CPU submission savings overlap GPU work). Fragment material/state reconstruction
also remains experimental. Split vertex streams did not improve the expensive ghost pass;
neutral-blend exits did not establish a meaningful additional gain. Conservative subpixel
vertex-lighting reuse admitted only 0.065% of sampled nervous triangles / 0.0026% of projected
area; broader vertex lighting lacked a quality argument. None of these is represented as an
additional production optimization. Relevant prototype/rejection evidence remains in the bundle
without displacing the implemented results above.

## Primary research references

- [Khronos pipeline statistics](https://registry.khronos.org/OpenGL/extensions/ARB/ARB_pipeline_statistics_query.txt)
  defines the vertex and fragment invocation counters used above.
- [NVIDIA shader performance guidance](https://developer.nvidia.com/blog/advanced-api-performance-shaders/)
  motivates specialization, register-pressure investigation and neutral blending as an early-depth experiment.
- [meshoptimizer v1.3](https://github.com/zeux/meshoptimizer/tree/v1.3) supplies vertex-cache/fetch optimization
  and attribute-aware simplification; any adopted dependency needs its MIT license retained.
- [NVIDIA current-frame occlusion sample](https://github.com/nvpro-samples/gl_occlusion_culling)
  informs GPU command generation; this viewer additionally needs stable primitive ordering.
- [Deferred attribute interpolation](https://diglib.eg.org/items/f74abc84-78bd-4be9-a300-61820d92c204)
  informs sharing reconstruction across pixels.
- [Procedural-noise implementation](https://developer.nvidia.com/gpugems/gpugems2/part-iii-high-quality-rendering/chapter-26-implementing-improved-perlin-noise)
  informs the arithmetic-versus-lookup experiment; changing the surface pattern is not authorized.
