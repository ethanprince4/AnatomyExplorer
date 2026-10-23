# Final source-order gallery LOD review

**PASS, scoped to these 96 captured 4K pairs. No blocking visual regression found.**

The accepted comparison is original source index order, the same static transparent shader on both sides, full geometry versus bounded 28-structure nominal .25 LOD, using the exact production gallery-slate predicate. This does not accept unrestricted cache-fetch rendering, other palettes/opacities, coarser levels, other atlases, or continuous live motion. Prior combined review was read as context; its passes were not substituted for this review.

## Evidence checked

- All 96 rows (8 scenarios x 12 frames) report exact opaque IDs and depth, zero changed values, no fallback failures, and exact baseline/candidate repeats.
- All 37 full-fallback pairs are RGB-exact. All eight first-selection/first-cut events pass full-level selection and transparent/mask draw-count checks: selected/cut frame 6; posterior, head-close, and thin-artery frames 8/10.
- Zoom switches to full at frame 3 and back to LOD at 10. Posterior/head/thin challenges switch to full at 2, remain full at closest check 4, return to LOD at 6, select/full at 8, clear/LOD at 9, cut/full at 10, clear/LOD at 11. Thin-artery LOD phases use two visible sampled structures.
- All saved full/LOD PNGs were hashed. The 59 nonidentical pairs collapse to 31 unique PNG pairs; every unique differing pair is represented in the 34 CPU-localized entries in `triage.json`. Numerical localization is exhaustive over these unique differences; manual native-pixel inspection is targeted, not an every-pixel visual claim.
- The current renderer, shader, LOD policy, and both harness files match their capture-recorded hashes. The harness uses the normal production predicate, with no experimental predicate replacement. The production predicate pins the gallery colors, white selection, ghost alpha <= .1 and the existing settings gates. This capture uses ghost alpha .1, pixel budget .5, coarsen factor .8, SSAO/FXAA, render scale 1.

## Native visual findings

The largest 8-connected >8-channel-delta component is **19 pixels**, box **[2040,447,2045,453)** in zoom-002. The strongest signed 8x8 channel mean is **3.3125/255** at **(2040,448)**, in that same region. Unscaled, unamplified source/candidate crops preserve the ghosted contours and layering; the small raster/intensity difference does not become a visible new facet, hole, branch loss, or shading patch. See `zoom-002-cluster.png`, `zoom-002-block.png`, and `priority-native.png`.

Peak-channel difference over all frames is **42/255** (posterior frame 0/11); peak image MAE is **0.0103128/255** (zoom frame 2). Peak, next-largest cluster, head approach, sparse thin-artery, and LOD-return crops were inspected. The sparse artery differences remain extremely faint at actual presentation scale, with no visibly missing branch or newly conspicuous speckle. These numbers localize evidence; they are not acceptance thresholds.

First selection/cut native crops preserve the selected outlines and cut surfaces (`fallback-native.png`, corrected `head-events-native.png`, `thin-events-native.png`). Close head and thin-artery fallback crops preserve the same detailed surfaces/branches (`close-native.png`). Existing source surface texture is shared by the candidate. `peaks-native.png` additionally covers the overall peak, orbit head, and thin-artery peak regions. Individual updated zoom-002, zoom-010 and head-close-001 cluster crops were also viewed.

No blocking pop is apparent in the sampled LOD/fallback evidence. Screen-coordinate temporal residual peaks at 50/255, maximum mean 0.015987/255; it is not motion-compensated or a realtime flicker test. Continuous motion and live GUI acceptance remain outside this saved-capture review.

## Provenance and boundaries

Source: `../production-source-gallery-visual-final/results.json`.
SHA-256: `256d5610da4661720d2086e3ca724797b4cae3458ec8d860721f25b3c0532028`.
Manifest SHA-256: `0fb4c6648c548a6660b7f3b012713cedee505d788884cdece2432834871fd8f7`.

Only CPU review and small review/crop writes in this directory were performed. No production edits, GPU, SSH, heavy asset loading, subagents, commits, or new capture protocol. No performance conclusion is drawn from visual readback timings.
