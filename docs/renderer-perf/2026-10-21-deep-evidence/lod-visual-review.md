# Bounded 4K visual review: expanded 28-structure LOD sample

**Decision: PASS for the current prepared sample, tested cameras, and existing conservative fallback policy.** No blocking new faceting, branch disappearance, coherent specular speckle, transparency discontinuity, or visible LOD pop was identified in the inspected native-pixel evidence. Small localized raster/intensity differences remain, as permitted by the acceptance brief. This supports proceeding with production implementation of this bounded policy. It does not certify every atlas structure, camera, setting, or a different simplification level.

The independent clean timing run reports fitted 10.75175 -> 8.90935 ms (**17.14% less frame time**) and orbit 10.87710 -> 9.07205 ms (**16.59% less**). These are root's measurements from `../root-gpu-timing/results.json`; no GPU run was performed by this reviewer. Readback-heavy visual-run timings were not used as performance evidence.

## Evidence and scope

- Authoritative set: **128 native 3840 x 2160 full/LOD pairs**, 16 per scenario (frames 0-15). Fit, orbit, and zoom come from `../root-gpu-visual/`; selected, cut, posterior, head-close, and thin-artery come from the completed `../root-gpu-challenges/` rerun.
- CPU image analysis also covers the nine original selected pairs, for 137 analyzed pairs total. The original run's selected-frame-8 draw-count assertion is superseded by the rerun; it is not a geometry failure.
- Source manifest SHA-256: `0fb4c6648c548a6660b7f3b012713cedee505d788884cdece2432834871fd8f7`. The sample is the historical heavy atlas's prepared 28 structures, with original vertex attributes retained and LOD applied to the ghost/transparent path. This does not validate the separate current worktree atlas.
- Tested settings include ghost alpha 0.1, dark background, SSAO and FXAA enabled, 4K render scale 1, pixel budget 0.5, coarsen factor 0.8, and the existing nominal 0.25-pixel prepared levels. QEM error remains approximate.
- Analysis used existing PNGs, JSON, and the existing CPU image analyzer. No source edits, geometry preparation, GPU contexts, commits, or subagents. All reviewer outputs are under this directory.

## Measured localized differences

These are triage measurements, not numerical acceptance gates. Values are in 8-bit channel units (0-255). A pixel is counted above 8 when any channel's absolute difference exceeds 8. Clusters use 8-connectivity. Block means use aligned 8x8 tiles and report the maximum over channels; the signed metric takes absolute value after averaging.

| Scenario | Worst image MAE | Max channel | Most pixels >8 | Largest cluster >8 | Max absolute signed 8x8 mean | Max 8x8 mean absolute |
|---|---:|---:|---:|---:|---:|---:|
| Fit | 0.005259 | 32 | 400 | 6 | 1.90625 | 2.484375 |
| Orbit | 0.006357 | 61 | 742 | 19 | 3.59375 | 4.875 |
| Zoom | 0.014381 | 42 | 1394 | 10 | 3.046875 | 3.90625 |
| Selected | 0.005540 | 45 | 536 | 9 | 2.3125 | 3.46875 |
| Cut | 0.005540 | 45 | 536 | 9 | 2.3125 | 3.46875 |
| Posterior | 0.011517 | 41 | 1065 | 12 | 2.296875 | 3.671875 |
| Head-close | 0.011734 | 38 | 1164 | 20 | 3.75 | 4.09375 |
| Thin-artery | 0.000276 | 42 | 90 | 6 | 1.796875 | 2.625 |

Each column is its own maximum; maxima can occur in different frames. Selected/cut differences above are from their initial LOD phase. Frames 8-15 after selection/cut are all exact.

Empty background dilutes global MAE, particularly in the isolated-artery scene. The analyzer's foreground heuristic compares each pixel to that row's first pixel with a >2 threshold; this is not an anatomy mask. Maximum foreground MAE is 0.07292 fit, 0.08985 orbit/zoom, 0.14468 posterior, 0.15334 head-close, and 2.33545 thin-artery. The thin-artery value motivated direct inspection of its faint native-pixel branches, rather than acceptance based on its very small global average.

## Direct visual findings

Full 4K pairs were opened at original resolution for fit 0, orbit 13, zoom 3; posterior and head-close 1 and 5; thin-artery 1 and 5; selected and cut 8. These were supplemented by unscaled, unamplified side-by-side crops chosen from difference energy, largest clusters, largest block means, and channel peaks. The visual review is targeted; every pair was numerically analyzed, not every full frame manually inspected.

- **Fit/orbit head:** no new facial/cerebral faceting or a coherent added speckle pattern. Fit head and worst-energy crops, orbit-13 head and abdomen crops, and peak crops from orbit 11/13 were inspected. The orbit-13 maximum of 61 is localized near `(1894,259)` in the head/selection region; it does not correspond to a broad changed surface or lost feature in the native pair.
- **Largest clusters:** orbit-11's 19-pixel cluster lies in `[1771,734,1775,743)`; head-close-1's 20-pixel cluster lies in `[1701,1943,1706,1953)`. Native crops show small differences within transparent torso layers. The latter is near the bottom of the head-approach frame, not a cranial defect. No substantial new contour, coarse patch, or missing region is visible.
- **Zoom and posterior:** the strongest abdomen/torso crops preserve the visible layered structure. No obvious transparency seam, layer disappearance, or silhouette change was identified. Some coarse-looking source features are shared by full and LOD; they are not new LOD regressions.
- **Isolated artery:** inspected frame 1, abrupt return frame 8, selection-clear frame 11, cut-clear frame 14, the frame-2 transition diagnostic, and the close full-resolution pair. Tiny isolated intensity/coverage changes are present along the faint branches, without a visibly removed branch or broad new speckle pattern. This is acceptance of the captured low-alpha appearance, not a branch-by-branch topology certificate. Close vessels remain identical because LOD is already off.
- **Selection/cut:** first presented frame 8 is identical in both full and candidate images. The rerun confirms identical actual depth/ID buffers and matching transparent/mask counts with all sampled levels full. The original selected-frame-8 assertion compared opaque submitted triangle counts after different visibility-history states (34,795,657 vs 15,953,581); its image was exact and it is not a quality rejection.

Unscaled crops and exact locations are retained in `overview/`, `challenges/`, and `targeted/locations.json`. The targeted images explicitly label old-level diagnostics separately from presented LOD.

## Temporal and first-frame evidence

For delta_t = LOD_t - full_t, temporal residual is delta_t - delta_(t-1), computed on adjacent saved frames. It measures change in rendering error at screen coordinates. It is not motion-compensated flicker or a realtime playback test.

| Scenario | Max temporal MAE | Max temporal channel | Largest temporal cluster >8 | Max absolute signed temporal 8x8 mean |
|---|---:|---:|---:|---:|
| Fit | 0 | 0 | 0 | 0 |
| Orbit | 0.010829 | 62 | 20 | 3.5 |
| Zoom | 0.022315 | 42 | 12 | 3.140625 |
| Selected / cut | 0.009557 | 45 | 14 | 2.296875 |
| Posterior | 0.016424 | 42 | 12 | 2.296875 |
| Head-close | 0.016806 | 42 | 20 | 3.75 |
| Thin-artery | 0.000364 | 45 | 6 | 1.875 |

The largest temporal-cluster orbit crop and head peak crops were inspected across adjacent full/LOD frames. No coherent extra flicker pattern was identified. Baseline repeats and LOD repeats are exactly reproducible: maximum repeat difference 0 throughout both source runs.

Close-camera fallback is present on the **first render**, not recovered after a settling frame. The harness reads each mode immediately after its first render at the changed camera/state, alternates order, and performs repeats afterward; only the initial state is warmed. The corrected challenge run records exact depth and IDs on all 80 frames, with no fallback failures.

- Zoom is all-full and pixel-exact on frames 4-12; it coarsens again at 13.
- Posterior, head-close, and thin-artery all refine the 28 sampled structures to full at frame 2 and remain exact through frame 7. Their closest frame-5 camera distances are approximately 0.463832 m for head/posterior and 0.220746 m for arteries.
- Those three scenarios abruptly return to the far camera at frame 8. First selection at 10 and first cut at 13 are all-full and pixel-exact; clearing at 11/14 reinstates the bounded LOD policy.
- The eight first-selection/first-cut events across the corrected run all pass full-resolution, image, transparent/mask-count, and depth/ID checks.

All **14 same-camera previous-level diagnostics** were quantified. The largest diagnostic MAE is zoom frame 4 at 0.022838, channel maximum 43, 2102 pixels >8, largest cluster 10, signed 8x8 mean 2.140625. Its actual presented candidate is full and exact. Native diagnostic crops for zoom 4, head-close 2, and thin-artery 2 were inspected. These deliberately replay old geometry at the new camera and may violate the current gate; they are not failed acceptance frames. They did not reveal a broad switch discontinuity in the inspected crops.

## Decision boundaries and remaining coverage

Proceed with the current 28-structure sample and the tested immediate full-resolution fallback behavior. No additional human approval is required for this verdict. Preserve the existing conservative gate; these results do not justify loosening it or substituting a coarser candidate.

Remaining coverage is broader production scope: additional structures/atlases and candidate levels, arbitrary camera trajectories and off-axis framing, other opacity/background/render settings, and production interaction integration. These 16-frame sequences and targeted native crops do not provide a continuous-motion viewing certificate. Close-range LOD quality or savings were not demonstrated because the actual close frames use full geometry. Hidden anatomy, internal connected-branch topology, and all possible material/specular conditions were not inferred from the images.

Machine-readable results and source result hashes: `summary.json`. Full per-frame statistics, including block means and temporal residuals: `overview/analysis.json` and `challenges/analysis.json`.
