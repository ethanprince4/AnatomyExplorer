# v4.0.15: signed Windows build and direct installer (2026-10-29)

## What is live
- layeredhuman.com links Windows to
  `https://downloads.layeredhuman.com/installers/windows/v1/Install-Layered-Human-Windows.exe`
  (128,776 bytes, sha256 5d6b5b7bd3ebfdd773cac90445820275a05dd118b38d3f8b52008ff78562739a,
  Authenticode Valid, signer CN=Ethan Prince, Microsoft timestamp). Website deploy version b29f3ccc.
- The installer reads `updates/channels/stable.json` and `updates/installs/windows-x64.json`, installs
  whichever names the higher version (now 4.0.15), checks every chunk and file sha256, registers
  HKCU `...\Uninstall\LayeredHuman`, and makes Start Menu and Desktop `Layered Human.lnk`.
  Default folder: `%LOCALAPPDATA%\Programs\Layered Human`. Uninstaller: `Uninstall Layered Human.exe`.
  It replaces the old helper -> 4.0.11 seed -> 4.0.12 overlay -> updater chain.
- 4.0.15 Windows objects (packs, manifest a04e25c9... catalog / 74300d24... manifest) are public.
  `install-plan.json` lists every key.

## The 4.0.15 Windows build
4.0.14 bytes, with every unsigned native file (165) signed through Azure Artifact Signing
(account/profile LayeredHuman, `packaging/build_signed_snapshot.py`). 73 already-valid
third-party signatures (Python, Qt, Microsoft) are unchanged. AnatomyExplorer.exe is a copy of the signed
LayeredHuman.exe. Only 46.8 MB of new packs; 4.1 GB reused. Details in `signed-build.json`.

## Verified
- Headless install from live into a scratch folder: 2,218 files, 0 bad against the manifest; launcher Valid.
- Registered install (resumed from that verified folder): Apps entry Layered Human 4.0.15 by
  Ethan Prince, both shortcuts target LayeredHuman.exe, legacy files hidden, uninstaller signed.
  `check_runtime.py` on the installed exe: frozen, version 4.0.15, wgpu 0.32, moderngl 5.12.
- Quiet uninstall removed the folder, the key and both shortcuts; its temp copy deleted itself.

## Channel publication (both platforms, 2026-10-29)
- Mac 4.0.15 was built on the Mac (`build_viewer_snapshot.py`, empty patch list `{}` = metadata-only).
  It changes only Info.plist, Contents/MacOS/LayeredHuman (outer ad-hoc re-sign, sections unchanged),
  VERSION, UPDATE_CHANNEL.json and CodeResources. The new pack is 2,981,754 bytes; the rest is reused.
  `codesign --verify --deep --strict` passes. `check_runtime.py` shows darwin 4.0.15 with wgpu 0.32.
  Details in `macos-build.json`.
- `cloudflare_updates.py stage` on both manifests made the Windows catalog/manifest keys already live
  (a04e25c9 / 74300d24), so the Windows release did not change. `updates/channels/stable.json` is now
  v4.0.15 (Mac catalog a5a81ca9, Windows a04e25c9), no-store. The previous pointer is in `prior-channel.json`.
- Existing installs updated through the app's own updater: on Windows (this PC) prepare downloaded 46.8 MB,
  and the launch activated `4.0.15-74300d24336b98b4` (trial false); the running exe is Valid, signed.
  On the Mac (/Applications/Layered Human.app) prepare downloaded 3.0 MB, and the launch activated
  `4.0.15-a0487c40c310122d` (trial false). 4.0.14 is kept as previous on both for rollback.

## Not done
- Existing Windows installs keep their original outer launcher (`Programs\Anatomy Explorer\AnatomyExplorer.exe`
  from the 4.0.11 seed), which is unsigned; it only starts the signed version in the update store.
  It is never downloaded again, so SmartScreen does not apply. Only Mac has base replacement.
- The Mac download still uses the v4.0.12 cf-only-1 DMG chain; it now ends at 4.0.15 through the updater.
- Legacy names (AnatomyExplorer.exe, AnatomyExplorer-Windows-update.json) remain, hidden, because
  current updaters require them. Removing them needs an updater release plus a user-data move.
- Uninstall deletes `Layered Human.lnk` by name. If someone also has the old Inno install, its
  shortcut of that name is overwritten on install and gone after uninstall.
- SmartScreen may still warn on a newly signed file until reputation builds.
