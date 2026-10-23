# Viewer update 4.0.14

Release source: `release/viewer-v4.0.14`, based on origin/main `d5f522f` plus the validated `594d097` optimizations and the accepted viewer changes listed in `release-v4.0.14/source-files.json`.

Included: unchanged visibility/bundle and background reuse; cut-face and label CPU reuse; worker preparation of GPU pages and OpenGL fallback cleanup; shared immutable post programs; transparent-material shader specialization; native Metal MSAA transparency resolve; shared outline sampling; static atlas transparency specialization; conservative odd-edge depth-hierarchy correction.

Excluded: experimental atlas layouts and LOD/tails, the unresolved Metal indexed-entry workaround, and unsuccessful research prototypes. The shipped atlas keeps its original geometry, order and LOD behavior. The pre-existing indexed Metal issue is not claimed fixed.

Windows and macOS snapshots preserve the complete authenticated 4.0.13 anatomy/runtime inventory. Only the 19 selected source/shader files, release metadata and required Mac outer signature change. Two new Python modules are included. Windows adds 183,150 compressed bytes; macOS adds 3,164,814. Existing immutable Cloudflare packs are reused.

The user expressly requested publication using the prior test evidence without running further tests. No renderer tests or benchmarks were rerun for this release. Packaging authenticated every prior file, verified the full candidate inventory and pinned source bytes, retained the native executable sections, and signed/verified the Mac bundle. Public object verification and updater integrity checks are deployment operations, not new rendering acceptance claims.

The complete research worktree and Desktop checkout edits remain preserved. This separate release checkout contains the source matching the deployed snapshots. Local Windows activation uses the existing installed supervisor and managed updater, retaining rollback and study data.

Publication completed on Cloudflare for both platforms. The live stable pointer was read back with its expected hash and no-store policy. Windows activated `4.0.14-8f680a3dd0afc199` through the original installed supervisor and reported `trial:false`; its previous 4.0.13 copy remains available for rollback. The normal Layered Human window is open. See `release-v4.0.14/publication.json`.
