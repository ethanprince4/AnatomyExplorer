# Layered Human 4.1.1 · Stable · 12 December 2026

Windows x64 and Apple silicon share the [stable update feed](https://downloads.layeredhuman.com/updates/channels/stable.json). The existing Windows installer selects the newer stable release. No new installer is required.

## What changed

The atlas and 3D viewer use faster drawing paths on supported graphics hardware. The viewer compares the two paths on the current model and keeps the faster one. Cutaways and unsupported effects retain the standard renderer. Windows uses direct presentation on supported NVIDIA hardware, but keeps the copy path on integrated Intel graphics. The Mac uses the Metal renderer after the atlas cache is ready.

All 40 models are included. Compressed anatomy and model data, smaller histology images and fewer bundled runtime files reduce the space needed for one application version.

| Platform | 4.0.15 installed | 4.1.1 installed | Update from 4.0.15 |
| --- | ---: | ---: | ---: |
| Windows x64 | 5.01 GB | 1.17 GB | 888 MB |
| Apple silicon | 4.94 GB | 1.11 GB | 891 MB |

Sizes are decimal, measured from the application manifests. They exclude user data, generated caches and the previous version retained for rollback. Update sizes count downloaded chunks, not the full set of packs on the server.

## Installation and recovery

The Windows build has 134 valid native-file signatures. The Apple silicon build uses ad-hoc signing and passed deep, strict code-signature verification. Both fresh installations matched the released builds. Each platform activated the update through its earlier launcher, opened the atlas and individual models, and rolled back to 4.0.15 in an isolated profile without changing study data or settings.

- [Windows build](signed-build.json) · [Mac build](macos-build.json) · [Viewer measurements](viewer.json)
- [Publication plan](publication-plan.json) · [Verified uploads](publication.log)
- [Previous stable channel](prior-channel.json) · [Published stable channel](live-channel.json)
