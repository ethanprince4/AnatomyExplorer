# Combined production / gallery-slate / dense index visual review

**Gallery-slate: PASS, bounded to the captured 28-structure profile and tested states.** Targeted, unscaled native-pixel inspection found no blocking new faceting, missing branch, cut discontinuity, highlight change, or LOD transition pop. This supports accepting the exact experimental gallery-slate appearance predicate while retaining the existing geometry, opacity, and immediate full-resolution fallback restrictions. It does not certify arbitrary custom backgrounds or a live GUI integration run.

**Default combined profile: PASS under the same captured-condition limitation.** The original source/generic/full versus production cache-fetch/static/bounded-LOD comparison does not reveal a blocking interaction defect in the inspected evidence.

**Dense index challenge: FAIL for unrestricted opacity acceptance.** Authored opacity 0.7 and ghost alpha 0.7 produce coherent, plainly visible shading changes in native crops. These are not covered by the bounded LOD profile's ghost-alpha-0.1 acceptance. Do not use either 128-pair pass to sign off the cache-fetch path across those opacity settings.

## Actionable visible findings

### DENSE-01: changed bowel shading at authored opacity 0.7

Capture `index-challenges/root-20261021-184631-621`, frame **019-authored_opacity**, yaw/pitch 0, fit 0.4, camera distance approximately 1.465042 m. The fetch-cache image has added or strengthened light/dark patches on the bowel surface compared with the baseline. The shape and location of the surface remain, but its shading is visibly different at native pixel scale. This is a regional appearance change, not merely an isolated high-error pixel.

- Inspect [native bowel patch](dense/019-authored_opacity-bowel-patch.png), source box **[2000,520,2160,680)**. The strongest signed 8x8 difference starts at **(2056,584)** and is **44.765625/255** in its most affected channel. The native pair was inspected before using this number as supporting evidence.
- Inspect [second bowel region](dense/019-authored_opacity-largest-cluster.png), source box **[1710,700,1900,880)**. The largest >8 cluster contains **3715 pixels**, bounding box **[1751,733,1864,840)**. The local light/dark patch change is visible without a difference image or magnification.
- [Wider context](dense/019-authored_opacity-energy.png) shows the affected surface in the surrounding anatomy. Global image MAE is only **0.139301**, illustrating why a global average cannot serve as acceptance.
- Frame 018 at opacity 0.3 shows a weaker precursor at the same bowel site; [native comparison](dense/018-authored_opacity-bowel-patch.png) is retained. The 0.7 case is the decisive rejection; this review does not establish a safe numeric opacity cutoff.

### DENSE-02: changed highlight at ghost alpha 0.7

Frame **024-ghost_alpha**, same camera. Inspect [native left-side surface comparison](dense/024-ghost_alpha-largest-cluster.png), source box **[1360,720,1560,920)**. The candidate changes a contiguous pale highlight/shading band on the diagonal translucent surface. The largest >8 cluster is **977 pixels**, box **[1422,723,1506,850)**; strongest signed 8x8 mean is **32.796875/255** at **(1440,808)**. This is visibly broader than a subpixel edge difference.

For both findings, baseline and candidate record identical camera, effective settings, clip state, selected IDs, state-texture SHA-256, and view/projection matrix. Depth, IDs, and probe picks remain exact. These checks rule out an obvious mismatched capture state; they do not explain the rendering cause or excuse the visible RGB regression. This reviewer did not isolate accumulation precision, draw order, or shader behavior as the cause.

**Action:** fix the appearance discrepancy or retain a source-equivalent rendering fallback for the affected/uncertified opacity states, then recapture these exact cases for native inspection. Preserve the narrow 0.1-ghost LOD policy. No production implementation or fallback changes were made by this reviewer.

## Evidence and provenance

All **286 pairs** were numerically localized on the CPU: 128 default combined, 128 gallery-slate, and 30 dense index frames, each **3840 x 2160**. The manual review is targeted native-pixel inspection, not a claim that every pixel of every complete frame was manually compared.

Sources, relative to `logs/deep-research/`:

- `lod-expanded/production-combined-visual/results.json` and its full/LOD PNGs.
- `lod-expanded/production-gallery-visual/results.json` and its full/LOD PNGs.
- `index-challenges/root-20261021-184631-621/{baseline,fetch-cache,comparison}`.
- Prior `lod-expanded/visual-review/REVIEW.md` and `index-reuse/root-diff-fetch-cache/comparison.json` were read as context; their earlier passes were not substituted for this combined review.

Both combined profiles use manifest SHA-256 `0fb4c6648c548a6660b7f3b012713cedee505d788884cdece2432834871fd8f7`, cache-fetch layout ID `0108cbe6e0c46ab921efd7a5e8cebeb060a6fdd58fe6b5f72ec1b699b4168742`, the historical heavy male atlas and its prepared 28 structures. Nominal prepared level is 0.25 px, runtime pixel budget 0.5, coarsen factor 0.8, ghost alpha 0.1, SSAO/FXAA enabled, render scale 1, captured on an RTX 3080. These are recorded settings, not a proof of a strict geometric error bound.

Gallery uses `custom_background=true`, top **#2a3138**, bottom **#1d2227**, spot **#3d4750**, spot strength **1.0**, and white selection **#ffffff**, identically for both variants. Its metadata records an **experimental predicate override**, `production_profile_enabled=false`, no app-source modifications by the runner, and execution of the actual `_apply_specimen_background` AST with the gallery palette. **No GUI was launched.** This is production-renderer evidence with GUI-derived settings; enabling the production predicate and validating the resulting live UI are separate root-owned work.

Result hashes, original runtime/harness hashes, exact settings, layout identity, and issue records are in [summary.json](summary.json). Per-frame image hashes and localization are in [combined-analysis.json](combined-analysis.json), [gallery-analysis.json](gallery-analysis.json), and [dense-analysis.json](dense-analysis.json). The production first-frame harness and challenge-protocol files matched their captured hashes when inspected.

## Native visual findings for the two bounded profiles

- **Worst selected anatomy:** default selected frame 14's max RGB **80** is at **(1955,696)**. Only two pixels exceed 32 in that frame; peak and wider unamplified crops preserve the highlighted bowel/liver contour and appearance. White-highlight gallery selected frames 8 and 14 likewise show no added contour, hole, or regional shading defect. The regular liver/bowel texture already present in the source is shared by the candidate.
- **Posterior close-up:** default frames 5/6's max **76** localizes to small intensity differences on the cerebellar surface, without lost folds or a new broad pattern in the native pair. Gallery's worst overall channel delta is **48**, posterior frame 6; its corresponding close native view also preserves the surface and white outline.
- **Head close-up and side layers:** the default max **69** is at **(2070,1256)** near the highlighted surface boundary. The largest clusters are instead on a translucent side layer: default frame 5 has 43 >8 pixels in **[1359,775,1370,791)**; gallery frame 5 has 49 in **[1359,774,1372,792)**. These regions and adjacent approach frames were inspected directly. There is a small local raster/intensity variation, without a conspicuous new patch, contour, or coarse surface breakup at native scale. This is materially different from the dense 0.7-opacity regions above.
- **Fit, orbit, and zoom:** native torso/abdomen and cranial crops preserve layering and outlines. Peak, largest-cluster, high-energy, and adjacent-frame regions were inspected. No broad brightness drift or new coherent flicker pattern was identified in the sampled progression. The gallery fitted full-body anatomy was also inspected without resizing, in [native body context](gallery/fit-000-body.png).
- **Thin arteries:** direct inspection includes faint far branches, the first refinement, close full-geometry branches, abrupt return, selection, selection clear, cut, and cut clear. No branch was visibly lost in the inspected views. Gallery makes these low-alpha branches faint against slate; the assessment used actual unamplified appearance. This is not a hidden-topology or branch-by-branch mesh certificate.
- **Cuts:** default and gallery first-cut cranial and torso boundaries remain continuous and aligned with source. Clearing the cut reactivates the bounded LOD policy immediately. No delayed visible repair was required.

Native evidence is retained in `combined/`, `sheets/`, and `gallery/`. `combined-locations.json` and `gallery-priority-locations.json` record automated crop coordinates. Additional explicitly named gallery crops cover first-selection anatomy, the torso cut, and the prior worst side-layer cluster. Not every generated crop was manually viewed; the manually inspected sheets, worst-region crops, and named context images are the basis for the findings above.

## Depth, IDs, and every first transition frame

Both 128-pair profiles report **128/128 exact depth buffers and 128/128 exact ID buffers**, zero changed values and zero maximum absolute error, **zero fallback failures**, and **zero baseline/candidate repeat-image deltas**. The dense set reports exact depth/IDs/probe picks on **30/30** frames, with finite buffers. These are separate correctness observations; RGB acceptance remains visual.

The harness reads each variant immediately after its first render at the changed state, alternating variant order. Only the initial state is warmed; repeats occur after first-frame capture. Initial fitted images therefore do not test cold startup. All **eight first-selection/first-cut events per profile** pass actual full-sample fallback and transparent/mask-count checks.

Every effective level transition is listed with RGB, depth/ID, and fallback evidence in [transitions.md](transitions.md) and `summary.json`: **22 transitions per profile, plus three closest-camera checks**, 50 records total. Transitions were derived from actual `chosen` levels, because `changed_level_sids` is empty for some first cuts even though all chosen levels become full.

| Scenario | First transition frames and actual presentation |
|---|---|
| Zoom | **4**: all 28 full on first render; stay full through 12. **13**: 28 LOD structures return. |
| Selected | **8**: all 28 full on first selection; remain full through 15. |
| Cut | **8**: all 28 full on first cut; remain full through 15. |
| Posterior / head-close | **2**: all full. **5**: closest-camera check, still full (distance about 0.463832 m). **8**: abrupt return, 28 LOD. **10**: first selection, all full. **11**: selection cleared, 28 LOD. **13**: first cut, all full. **14**: cut cleared, 28 LOD. |
| Thin-artery | Same **2,5,8,10,11,13,14** schedule, with only two visible sampled structures active in the LOD phases; closest distance about 0.220746 m. All chosen sample levels are full in the protected phases. |

Each listed first frame received targeted native inspection in both profiles. Full geometry does **not** imply exact final RGB here: layout/shader changes remain active. The small remaining protected-frame differences were inspected rather than rejected solely for nonzero pixels or excused solely by fallback success.

## Dense motion, alpha, selection, and cut coverage

All 16 fine-motion seam views were inspected as unscaled source/candidate pairs (`dense/seam-000-007.png`, `dense/seam-008-015.png`), supplemented by wider abdomen, peak, and signed-block crops. The original seam and nearby vessel branches remain present. A narrow edge-intensity difference recurs at exact front-facing views (0,4,8,12,15), around **[2006,979,2010,1069)**, with 238 >8 pixels in the first frame. It is coherent along the edge and should not be described as random isolated noise. In the native context it does not form a new displaced seam or missing feature; no separate blocking motion defect was identified. The source's own edge changes as the camera moves. These saved samples do not constitute realtime flicker measurement.

Authored opacity first frames **16-20** and ghost-alpha first frames **21-25** cover **0.05, 0.1, 0.3, 0.7, 1.0** in order. Every step's native seam was inspected, with broader abdomen and numerical worst-region views. The 0.05/0.1 views did not reveal a blocking regression; the 0.7 failures above prevent an overall dense pass. The alpha-1 returns show the narrow seam behavior described above.

Selection on/off at **26/27** preserves highlighted anatomy in the inspected native region. First cut **28** preserves the cut surface and local seam (the seam crop is color-exact); residual full-frame differences peak at 63 but native worst-region and abdomen inspections show no separate blocking cut defect. First cap/radiology slice **29** is entirely color-exact, with exact IDs, depth, and probe picks. The dense harness reuses its renderer/state and captures the first changed frame without settling draws.

## Numerical localization and limitations

[metrics.md](metrics.md) tabulates per-scenario maxima. Default combined worst image MAE is **0.046919**, gallery **0.044478**, both head-close frame 7. Maximum >8 clusters are 43 and 49 respectively; largest signed 8x8 mean differences are 6.640625 and 7.1875. These numbers guided inspection and are not pass thresholds. Dark empty background dilutes full-image averages, particularly for thin arteries.

Temporal residual is `(candidate-source)_t - (candidate-source)_(t-1)` at screen coordinates. Default/gallery worst temporal MAE is **0.080001 / 0.075870** (head-close frame 7); largest temporal clusters are **43 / 49**. Adjacent native head, orbit, zoom-transition, and dense seam/alpha samples were inspected. This metric is neither motion-compensated flicker nor a realtime presentation test; changing camera motion can move unchanged error to another pixel.

Acceptance is limited to these atlas bytes, 28 prepared structures/levels, conservative policy, exact appearance profiles, sampled camera trajectories, visibility/selection/cut states, resolution, and renderer. It does not justify coarser LOD, relaxed opacity gates, other palettes/settings, arbitrary atlases, close-range LOD savings (close frames use full geometry), continuous-motion proof, or unconditional bit identity. The gallery predicate was experimental at capture time, and no live GUI was operated by the reviewer.

No GPU, SSH, production edits, asset edits, geometry preparation, or subagents were used. All reviewer writes are under this directory. Performance was not assessed from readback-heavy visual captures; root's separate timing work remains separate evidence.
