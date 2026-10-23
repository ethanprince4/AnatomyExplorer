# Viewer performance continuation, 22 October 2026

**This report promotes no new optimization.** The muscular-artery AO branch experiments show
no meaningful Apple M5 gain. New post/final program reuse passes the recorded M5
correctness gate and removes repeated creation calls; its warm startup observation
is about 3 ms, not the cold-first difference. Tiled compute has a small close-view
signal, with transition acceptance still unresolved. Ordered-layout comparisons
pass their recorded semantic checks; a completed saved-frame visual review now
gives a scoped PASS for 47 paired 4K comparisons, with coverage limits below.
RTX program reuse is exact at all three tested geometry stages. Triangle-winner
reuse is exact but flat and must not be integrated. Material-noise ablation is
deliberately image-changing. Existing culling behavior remains under investigation;
repeat-exact reset-cut results do not resolve its mismatch against plain drawing.
Recent RTX 3080 timings are unreliable for acceptance
because the GPU is shared with the user's workload. Tap guard is exact in the
captured comparisons; specialization has sparse color differences. Neither is
accepted for integration on this evidence.

This supplements, and does not replace, the
[21 October deep investigation](2026-10-21-deep-investigation.md) and its evidence.
The requirement remains unchanged viewed quality at **3840 x 2160**, with semantic
picking, clipping and transition correctness. Subpixel differences are permitted;
bit identity is a diagnostic, not a substitute for spatial and temporal review.

## Measured AO continuation

Existing actual muscular-artery runs use 3840 x 2160, 4x MSAA, full-resolution AO,
half-resolution GI and far mips. Each timing block contains 32 completed-wall
samples. Values below are block medians in milliseconds, in execution order:
baseline A0 / specialization / baseline A1 / tap guard / baseline A2. These are
whole-frame timings, not isolated AO timestamps. Parity/readback runs are separate.

| Device / case | A0 | Specialized | A1 | Tap guard | A2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| M5 fit | 19.555 | 19.025 | 18.835 | 18.788 | 18.751 |
| M5 orbit | 18.733 | 18.727 | 18.747 | 18.720 | 18.739 |
| M5 close | 51.956 | 51.937 | 51.947 | 51.950 | 51.949 |
| M5 ghost selection | 23.382 | 23.450 | 23.385 | 23.356 | 23.363 |
| RTX fit, contention-confounded | 6.016 | 5.463 | 5.828 | 5.626 | 5.644 |
| RTX orbit, contention-confounded | 5.814 | 10.739 | 9.969 | 11.251 | 9.191 |
| RTX close, contention-confounded | 13.649 | 13.372 | 13.764 | 14.938 | 14.944 |
| RTX ghost selection, contention-confounded | 6.798 | 6.728 | 6.897 | 6.498 | 6.855 |

M5 fit specialization lies between its neighboring baselines; tap guard does too.
The orbit/close differences are only hundredths of a millisecond, and specialization
slightly regresses ghost selection. These blocks establish no meaningful repeatable
gain. RTX orbit baseline drift alone spans approximately 5.81 to 9.97 ms; even
apparently favorable RTX rows cannot establish a candidate benefit under contention.
No FPS gains are combined across these experiments or the earlier report.

Parity comprises six cases (fit, orbit, close, ghost selection, cut and orthographic
fit), each captured first/replay, with 12 comparisons per candidate and 12 baseline
repeat controls on each device. Each file has 48 capture records, of which 36 carry
comparison metrics; these are not 48 independent comparisons.

| Diagnostic | Apple M5 | RTX 3080 |
| --- | --- | --- |
| Tap guard | All measured fields exact in 12/12 comparisons | All measured fields exact in 12/12 comparisons, subject to source-drift caveat below |
| Specialization final color | 12/12 nonexact; at most 125 changed pixels/frame, peak 4/255 | 6/12 nonexact; at most 24 changed pixels/frame, peak 1/255 |
| Specialization semantic fields | IDs, flags, depth, sampled picks and pick coordinates exact | Same fields exact |
| Baseline repeats | All measured fields exact in 12/12 controls | All measured fields exact in 12/12 controls |

Pass-chain checks match throughout. Specialization also changes intermediate data:
M5 peak raw full-AO / half-GI absolute differences are 0.0981445 / 0.0678711;
RTX full AO is exact and peak half-GI difference is 0.0136108. Sparse final-color
differences do not imply bit-identical intermediates or establish viewed equivalence.
This writer opened or generated no screenshots. The separate ordered-atlas review
below supplies a scoped visual verdict; it does not review these AO experiments.

The M5 parity file is `nonexact_do_not_promote`, with sources/assets unchanged.
RTX `rtx-artery-resume-b/results.json` is **`inputs_changed_do_not_promote`**:
`sources_unchanged=false`, `assets_unchanged=true`. Its exact tap-guard and semantic
metrics remain diagnostic observations, not a clean integration certificate.
Both performance files are `timing_only_quality_requires_prior_review`, with no
parity run and `exact=null`; their sources/assets remained unchanged during timing.
Each timing file's recorded prior-parity SHA-256 matches the corresponding supplied
parity file. This verifies the reference chain, not approval or build equivalence.

## Production baseline versus pending work

The prior report's accepted local production work remains the baseline: L4 worker
page preparation, material-feature OIT specialization, static atlas transparency,
the bounded 28-structure **source-layout** ghost LOD policy, integrated native Metal
resolve within its documented 1-LSB allowance, and shared-only composite sampling.
Their workload-specific gains and acceptance limits remain in that report. This
continuation neither reruns nor broadens that acceptance; local integration is
not publication or an installed-app update.

The following remain separate research work:

- **AO specialization/tap guard:** not promoted for the reasons above. The stricter
  exact probe gate is not a new user requirement; nonexact candidates would require
  meaningful timing benefit plus viewed-quality review before reconsideration.
- **Ordered layout:** new source-order canonical layout plus an optional cache tail,
  selected explicitly (`enabled=False` by default). The
  [prototype handoff](../../logs/deep-research/ordered-layout/HANDOFF.md) now reports 40
  passing CPU fixture tests; this note did not rerun them. Preparation, integration
  checks and source comparisons have advanced as detailed below. Saved-frame visual
  acceptance is scoped; continuous motion and performance acceptance remain pending.
  The earlier unsafe reordered layout's dense-opacity failure remains binding;
  canonical record/order validation does not approve rendering a reordered tail.
- **`newpostcache` / program reuse and warmup:** the actual-artery M5 post/final
  reuse result below supersedes the earlier absence of target-device evidence. The
  [warmup investigation](../../logs/deep-research/pipeline-warmup/HANDOFF.md) identifies
  immutable per-device program reuse and exact variant keys as candidates. CPU
  descriptor reuse does not prove first-presentation latency improvement or safe
  device/format/constants/history invalidation.
- **Compute and deeper AO work:** the
  [AO-chain handoff](../../logs/deep-research/ao-deeper/README.md) proposes cost
  isolation followed by integer-fragment/direct-compute/tiled-compute comparisons.
  Those diagnostics and fit/close comparisons have now run on M5, as detailed below.
  CPU checks and logical traffic estimates alone establish neither GPU benefit nor
  viewed equivalence.

## New M5 program-cache evidence

`logs/mac-test/program-cache-artery-v2.json` uses the actual muscular artery
(1,357,110 triangles, 14 parts), 3840 x 2160, 4x MSAA and geometry stage 0.
Four sequential fresh renderers share the same device: cache off twice, then on
twice. Nine cases each have two frames: fit, orbit, selection, ghost selection,
cut, repeated cut, hidden, shown and restore. All 72 frame checks pass. The first
renderer supplies 18 references; the other three supply **54 exact comparisons**
across color, IDs, flags, depth, sampled picks and pick coordinates. This is not
72 independent comparisons. Source hashes remained unchanged during the run.

The measured startup field is **`setup_to_first_frame_complete_ms`**:
off-renderer1 1657.63 ms, off-renderer2 107.78 ms, on-renderer1 107.26 ms and
on-renderer2 104.58 ms. Offscreen completion excludes image/ID/depth/pick readback
and does not measure GUI presentation or event-loop heartbeat. Off runs precede
on runs, so the cold-first difference is confounded by driver warming and cannot
be attributed to this cache. The warm off2-to-on2 difference is **3.20 ms**;
on1-to-on2 is **2.68 ms**. These are single sequential observations, not a repeated
controlled startup-speedup estimate or an FPS result.

The stronger evidence is eliminated work. Off-renderer2 creates 11 each of
post/final bind-group layouts, shader modules, pipeline layouts and render
pipelines. Their summed CPU creation wall time is 4.157 ms across the whole case
sequence, not just startup. On-renderer1 creates 8 layouts, 10 modules, 8 pipeline
layouts and 11 render pipelines. On-renderer2 creates **zero of all four**, records
44 cache hits and zero misses, with zero post/final creation wall time. The shared
cache holds 37 entries, zero pending, against a 256-entry bound. These instance
deltas come from `total_post_final`; the final `cache.counts` are cumulative and
must not be mistaken for on-renderer2 creation counts. Other program families
still create objects; this does not establish whole-renderer program reuse.

Root reports 27 prior CPU checks plus a new guard regression distinguishing a
static procedural method from animation; `tests/gpu/test_program_cache.py` now
contains 19 unittest methods. These are overlapping checks, not 46 independent
tests. This writer inspected the new method but did not rerun the suite. The
recorded M5 correctness gate passes; GUI latency, broader geometry/device/format
coverage and publication are not established by this experiment.

## Completed RTX program-cache correctness evidence

`logs/program-cache-rtx/stage{0,1,2}/results.json` records all three requested
geometry stages at 3840 x 2160 and 4x MSAA on RTX 3080/Vulkan. These use a
7,424-triangle fixture, animated at stage 0 and static at stages 1 and 2; they
are distinct from the actual-artery M5 result above. Each stage has 72 passing
frame checks and 54 exact comparisons across color, IDs, flags, depth, sampled
picks and pick coordinates: **216 checks and 162 comparisons** across the three
files. All acceptance fields pass and each records `source_unchanged=true`.

At each stage, on-renderer2 records 40 post/final cache hits, zero misses and
zero recreated bind-group layouts, shader modules, pipeline layouts or render
pipelines. The cache has 35 entries, zero pending and a 256-entry bound. This
supports reuse correctness for the recorded fixture/cases, not all program
families or unrestricted lifecycle acceptance. **No RTX FPS or startup-speedup
claim is made:** the user's concurrent GPU workload confounds timing acceptance.

## New AO cost and compute diagnostics

`m5-ablation.json` explicitly records `diagnostic_only=true`,
`quality_accepted=false`, and no picking/clipping/transition acceptance. Its
pass-skipping and neutral-output cases deliberately change the image. In close
view, neighboring-baseline marginal savings are about 3.03 ms for skipping the
horizontal blur, 3.01 ms for the vertical blur, 9.04 ms for neutral full AO and
9.10 ms for neutral half GI. Skipping both blur passes reports 8.27 ms, but that
bracket also drifts from 51.94 to 50.70 ms. These whole-frame differences cannot
be added or presented as isolated GPU pass times or quality-preserving gains.

`m5-compute-perf.json` has 32 first/replay capture records across fit and close,
including 28 comparisons. Every measured field is exact, including allocation
controls and repeats; chains match, values are finite, and no fallback occurs.
It has **zero transition records** and `full_acceptance_suite=false`.
Its 60 timing records each contain 16 completed-wall samples, in two blocks per
case. In the second close block, tiled compute is 49.121 ms versus adjacent
storage baselines of 50.660 and 50.642 ms, approximately a 3.0% wall-time reduction.
Production baselines in that block are 50.625-50.645 ms. Direct compute is worse
at 52.129 ms; indexed fragment is 50.650 ms. Fit remains flat around 18.7-18.9 ms.
The first close block's baseline shifts from about 51.9 to 50.7 ms before tiled
compute, so its early baseline must not inflate the apparent candidate benefit.

`m5-compute-first.json` remains **`semantic_or_chain_failure`** despite matching
pass chains: its 42 transition records include a failed cut in the production
baseline repeat as well as candidates. The repeat changes 4,977 ID values and
4,981 depth values. This prevents assigning the failure specifically to compute,
but also prevents transition acceptance. The later transition-free timing run
does not repair that gap. No compute variant is promoted on this evidence.

## Triangle-winner and material-noise investigations

`logs/mac-test/triangle-winner-v2.json` records actual muscular-artery M5 fit and
close cases at 4K/4x MSAA, geometry stage 0. Its **12 validation rows contain 144
exact array comparisons**, including baseline controls, across color, triangle
IDs, IDs, flags, normal/depth, opaque output, picks, pick coordinates and four
label arrays. These are not 144 independent frames or candidate comparisons.
Only the geometry pipeline uses `winner_reuse`; other shading paths stay baseline.

Performance is flat. The second fit A/B/A block is 18.755 / 18.737 / 18.738 ms;
the second close block is 50.591 / 50.666 / 50.603 ms. The earlier close baseline
falls from 51.948 to 50.659 ms, so its apparent saving is baseline drift, not a
repeatable winner-reuse gain. These are completed whole-frame wall medians,
12 samples per timing row. **Do not integrate triangle-winner reuse.** Exactness
in fit/close does not establish clipping, transition or wider workload acceptance.

`logs/mac-test/material-noise-ablation.json` replaces two tissue fBm fields with
0.5, deliberately changing stain and fibre phase. Its close-view baseline /
ablation / baseline medians are 50.759 / 47.647 / 50.662 ms (16 samples each),
giving a neighboring-baseline marginal saving of **3.064 ms**. Treat approximately
3.06 ms as a diagnostic upper bound from removing this work, not an achieved
quality-preserving optimization or isolated GPU pass time. It explicitly records
`diagnostic_only=true`, `quality_accepted=false`. AO/GI remain enabled and program
cache is off. Neither this result nor the triangle probe authorizes production
changes. Material investigation remains active; no later conclusion is assumed.

## Existing culling behavior: unresolved cut/reentry investigation

The production-only controls under `logs/mac-test/ao-resume/` isolate an existing
behavior problem, **not a demonstrated regression from a new optimization**.
`m5-first-cut-control-v2.json` has exact fresh-renderer first-cut comparisons but
fails same-renderer reentry: its cut changes 4,977 IDs and 4,981 depth values.
Pass chains match, so the recorded status is `semantic_or_chain_failure` because
of semantic disagreement. This distinction prevents labeling every first cut a
failure or attributing the issue to the compute candidate.

`m5-plain.json` (`CULL=plain`) and `m5-reset-cut.json` each record exact fresh and
reentry comparisons within their own runs. Each control contains 21 transition
records: seven references and 14 comparisons through fit, selection, ghost
selection, cut, hidden, shown and restore. Sources/assets are recorded unchanged.
**Repeatability does not establish equivalence between those controls.**
`reset-v-plain.json` step 3 (cut) changes **33,558 IDs**, 33,601 depth values and
26,338 flags; sampled picks and pick coordinates also differ. Hidden and shown
steps have further semantic differences. Reset-cut is therefore not a resolved
correctness fix, and plain drawing is a diagnostic control, not an accepted
replacement. Culler investigation remains active; later results require separate
evidence before changing this conclusion. Full compute transition acceptance
remains open.

## New source-ordered layout evidence

`logs/deep-research/ordered-layout/full-prepare.json` records successful source-order
preparation in approximately **107 seconds** (106.382 seconds inferred from the
receipt timestamp and completion mtime, not a dedicated stage timer). Canonical
VBO/IBO sizes are 1,280,008,464 / 1,094,244,528 bytes; the optional cache tail is
226,442,904 bytes across ten SIDs. With reserved LOD, optional bytes total
268,435,428. Its 7,445,950,464-byte working-set observation is one in-progress
sample including mappings, **not peak memory**. Buffer hashes and the exact
inverse-remap/ordered-corner witness result are retained as recorded provenance;
this writer did not reopen or hash those large buffers.

Root reports 40 layout CPU fixture tests, an initial 131 integration-related
checks plus two fix regressions, 18 current integration test methods, and 27
critical comparison-harness tests. These suites overlap and are not added into
a unique total. This documentation task did not rerun them.

The new `logs/ordered-check/source-v-canonical-v2`, `source-v-tail-v2`, and
`source-v-combined-v2` comparisons each have ten frames; the combined extended
comparison has 17. All four files record `semantic_status=PASS`, exact per-pixel
IDs/depth and no frame failures. All four still record
**`visual_acceptance=REVIEW_REQUIRED`** in the original machine results; the later
saved-frame review below supplies the scoped human-visible assessment. Peak color-channel differences are
respectively 1, 2, 32 and 32 on the 8-bit scale. The extended combined comparison
includes gallery/alternate palettes, cut/caps, selected/hover, focus and zoom;
its maximum changed-pixel fraction is 0.12808. Semantic success and aggregate
color metrics do not decide native spatial/temporal appearance acceptance.

Keep the earlier unsafe reordered-layout gate off. The new
`ANATOMY_ATLAS_ORDERED_LAYOUT` and `ANATOMY_ATLAS_ORDERED_TAIL` switches remain
explicit opt-ins (default 0); these results do not authorize enabling either by
default. Broader motion/runtime visual acceptance remains pending. No RTX FPS or performance
acceptance claim is made while the user's GPU workload is active.

The completed [saved-frame review](../../logs/ordered-check/visual-review/REVIEW.md)
reports **scoped PASS for all 47 paired 3840 x 2160 comparisons**: canonical,
cache-tail and combined each have ten, plus 17 extended combined pairs. The
review independently checked capture hashes, RGB metrics and all 47 ID/depth
pairs, and inspected full images plus unscaled native-pixel crops. It found no
material quality regression in those captures, including the immediate
.1 -> .7 -> .1 fallback sequence. This writer is retaining that review's verdict,
not claiming a new independent visual inspection.

Coverage limits remain binding. Continuous orbit/zoom motion and shimmer were
not assessed; only a fixed whole-body view and an extreme cerebellar zoom endpoint
were captured. Visible cap fill is **not established**: cut and caps images are
identical within each mode, supporting parity/full fallback but no visible cap-on
effect. No distinct hover outline is apparent, and focus retains the same camera.
All nine sampled picks are background (-1) in every non-zoom frame; zoom picks
all hit SID 2403. Authored .7 IDs are entirely background; typical ghost frames
cover only the protected SID in 3,765 pixels, with selection adding 209 pixels
of another ID. Exact arrays therefore do not validate picking the many transparent
thin structures visible in RGB. The review covers OpenGL 4.3 indirect captures,
not GL4.1/macOS, interactive desktop behavior, anatomy acceptance or performance.

## Next meaningful acceptance checks, owned by root

- [ ] Preserve a stable tested source snapshot and asset hashes. Reconcile the RTX
  parity source drift before any promotion; retain fresh outputs rather than
  replacing previous evidence.
- [ ] Leave RTX performance acceptance pending until the shared workload permits a
  controlled run. On M5 and RTX 3080 only, compare repeated neighboring A/B/A blocks
  on artery and oesophagus, identical quality/history, fit/orbit/close/ghost. Require
  benefit beyond baseline drift and check regressions; separate cold/first-use from
  warmed completed-wall measurements. Do not spend more runs on flat branch-only AO
  experiments without a new discriminator.
- [x] Retain the completed M5 marginal-cost diagnostics as image-changing evidence
  only; their savings are not additive GPU pass timings.
- [ ] Resolve the production-repeat cut failure before repeating full compute
  transition acceptance. Fit/close exactness and the small tiled close-view signal
  do not replace that check.
- [ ] For ordered layout, verify actual canonical draw integration, source-order
  transparency, caps/chunks, picks, appended LOD/cache-tail offsets and fallback on
  missing/invalid entries. Exercise dense authored/ghost opacity, selection, focus,
  clipping and first-frame transitions before admitting any optional tail policy.
- [x] Retain actual-artery M5 stage-0 post/final reuse counts and exact new-renderer
  comparisons, with the cold-driver and offscreen timing limits stated above.
- [x] Retain exact RTX program-cache results at all three stages without FPS claims;
  retain the 47-pair ordered-atlas scoped visual PASS and its coverage limits.
- [x] Retain exact-but-flat triangle-winner and image-changing material ablation
  evidence without integrating either; preserve unresolved culling cross-comparisons.
- [ ] For program reuse/newpostcache, measure constructor/probe/first presentation
  and GUI heartbeat separately from warmed frames. Check new view, A-to-B-to-A,
  resize, format/MSAA/constants changes, device generation, first cut, release and
  bounded resource lifetime. Hidden warmup must not alter presented GI history.
- [ ] Review native 4K spatial and temporal quality for each worthwhile candidate:
  thin structures, high-opacity overlap, close zoom, orbit, cuts, selection/hover,
  first/replay and transitions. Keep exact semantic checks; judge permitted subpixel
  differences by viewed quality rather than aggregate image error alone.

Root owns all GPU work and quota decisions. The updated stop rule is **below 2% or
above 40%**; the previously recorded root-supplied reading was 17%, not refreshed
or independently polled by this update. The hard stop is **2026-10-22 11:43:50 UTC**. Stop
immediately on root STOP and hand off the current evidence.

## Evidence and scope

[ao-summary.json](2026-10-22-evidence/ao-summary.json) is a small selected-field
extraction containing original file paths, SHA-256 and sizes, relevant implementation
hashes, metadata, all timing summaries/completion samples, and all parity metrics.
Its selection rule explicitly lists omitted fields. Sources are:

- `logs/mac-test/ao-resume/m5-perf.json` and `m5-parity.json`;
- `logs/deep-research/ao-probe/rtx-artery-perf-c/results.json` and
  `rtx-artery-resume-b/results.json`.

[continuation-update.json](2026-10-22-evidence/continuation-update.json) adds small
selected-field evidence for the program-cache run, AO ablation/compute runs,
ordered preparation and all four ordered comparisons described above. Every
source JSON is identified by path, byte size and SHA-256, checked against a second
read. It retains exact instance counts/times, all program frame wall/check
summaries, parity aggregates and nonexact record identities, all compute block
medians, ablation brackets and the full small ordered comparison results. Its
selection rule documents omitted fields. Recorded model/buffer hashes are
provenance, not a fresh independent asset verification. No images are copied.
The earlier `ao-summary.json` and the 21 October report remain byte-identical.

[continuation-completed-evidence.json](2026-10-22-evidence/continuation-completed-evidence.json)
adds the completed RTX stage-0/1/2 program-cache gates, triangle-winner exactness
and timing summaries, material-noise ablation bracket, production culling controls
and all reset-versus-plain array differences, plus the attributed ordered-atlas
review verdict and its verbatim limits. Its ten sources (nine JSON files and the
review Markdown) carry byte sizes and SHA-256 hashes verified by a second read.
Only relevant selected fields are retained; repeated traces, raw timing samples,
full source inventories, images and arrays are omitted. RTX timings are omitted
because contention prevents acceptance. Previously retained evidence JSON remains
unchanged. Active culler/material work may supply later evidence; no anticipated
result is included here.

[continuation-update-manifest.json](2026-10-22-evidence/continuation-update-manifest.json)
records the final report/evidence hashes and the unchanged prior-file hashes.
Only this continuation, the new selected evidence and its verification manifest
were written in this update. JSON extraction used
`C:\Users\Ethan\Desktop\AnatomyExplorer\Workspace\runtime\python.exe` without importing
the renderer. No GPU, SSH, heavy atlas reads, screenshots, source-asset changes,
subagents, quota polling, commits or publication were performed by this task.

## Last native checks before the stop guard

Mac program-cache stages 1 and 2 both passed exact semantic and color checks,
with zero recreated post/final programs in the second cached renderer. Warm
setup-to-first-frame was 93.76 versus 89.97 ms (stage 1), and 94.27 versus
90.46 ms (stage 2); cold-first observations are excluded from attribution.
The final combined CPU integration suite passed 109 tests; diff whitespace
validation passed.

Actual-viewer same-hash noise lookup stayed bit-exact at 4K/4x MSAA in the
captured close view. Scalar two-octave lookup regressed 50.649/50.621 ms
baselines to 52.142 ms. Packed two-octave lookup was flat at 50.605 ms
versus 50.649/50.609; packed four-octave lookup was also flat at 50.588 ms
versus 50.622/50.600. No noise lookup is promoted to production. Standalone
manual lookup matched all 61,440 queries in each shader stage; hardware
filtering was nonexact and was not integrated. These bounded tests do not
establish arbitrary-model or continuous-motion acceptance.

Additional raw evidence and hashes are retained in
`2026-10-22-evidence/late-native-evidence-manifest.json`.

The final culling discriminator (`ANATOMY_CUT_CLASSIFY=0` plus reset before every
encode) matches plain-path cut IDs/depth, but still differs on hidden/shown
frames. This is an unresolved production-path correctness investigation; no
culling fix or dependent blur promotion was made. See the quota handoff and
`logs/mac-test/ao-resume/reset-all-noclass-v-plain.json`.
