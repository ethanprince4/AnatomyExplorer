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

## Not done
- `updates/channels/stable.json` is still 4.0.14: it names one version for both platforms, so existing
  installs stay on unsigned 4.0.14 until Mac 4.0.15 is built (ad-hoc, `build_viewer_snapshot.py`, on
  the Mac) and both platforms are staged with `cloudflare_updates.py stage`, reusing the Windows objects.
  The Mac was unreachable (ssh aeq-mac timed out).
- Mac download still uses the v4.0.12 cf-only-1 DMG chain.
- Legacy names (AnatomyExplorer.exe, AnatomyExplorer-Windows-update.json) remain, hidden, because
  current updaters require them. Removing them needs an updater release plus a user-data move.
- Uninstall deletes `Layered Human.lnk` by name. If someone also has the old Inno install, its
  shortcut of that name is overwritten on install and gone after uninstall.
- SmartScreen may still warn on a newly signed file until reputation builds.
