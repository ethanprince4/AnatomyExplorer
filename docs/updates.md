# Desktop updates

Windows and Apple silicon Mac releases starting with 3.1.1 have incremental
updates. Earlier versions require one full updater-enabled installer/DMG. The
Windows installer keeps its AppId and usual install locations; Mac users drag
the new app into Applications once. That original installation stays available
as a fallback. Mac Intel builds are not distributed by this project.

### Moving an older installation to Cloudflare

On versions **3.1.1 through 4.0.11** the original updater checks GitHub's
moving “Latest” address. Instead of using that menu for the first step:

1. Quit the app. Run **Update to 4.0.12** from the [update page](https://layeredhuman.com/download/#update).
   Confirm the installed copy. For a custom installation, select its folder on
   Windows or its `.app` bundle on Mac. Open the same app again to activate 4.0.12.
2. In 4.0.12, open **Updates → Check for updates**. If the download hasn’t
   started, choose **Check and download now**. When it’s ready, choose
   **Restart to apply**. This update and all subsequent updates come from
   `https://downloads.layeredhuman.com`.

The utility reads a fixed 4.0.12 catalog for each platform from Cloudflare,
reuses verified files and stages the update for the original launcher's
normal activation and rollback. If interrupted, run it again. It does not
replace the base app or change study files. Already on **4.0.12 or later**?
Skip the utility and use the app's Updates menu.
See [branding and upgrade compatibility](branding.md).

The app checks and downloads quietly on every launch while you study, unless
you disable automatic updates. Recent checks from an earlier launch do not skip
this launch. Failed checks retry with bounded backoff; a successful check does
not keep checking in a loop. The Updates menu also allows manual checks and
returning to the previous version on the next launch.

After a downloaded update passes integrity checks, a nonmodal notification offers
**Restart to apply** and **Not now**. Not now keeps the current study session and
leaves the update for the next ordinary launch; the Updates dialog retains a
Restart to apply button. An explicit restart runs the normal study/settings save
path, waits for the old launcher to finish, and uses the existing managed
activation and rollback behavior. Offline checks leave the installed app running.

## Experimental model previews

Stable is the default. Version 3.1.2 adds an unchecked **Enable experimental
stuff (model previews)** option under **Updates > Check for updates**. This
preference belongs to this installation's update store, so opting in does not
opt in another copy of the app. An existing updater-enabled 3.1.1 installation
receives the stable 3.1.2 feature through its normal incremental update; it does
not need another installer.

This applies when the installed client can verify HTTPS. The published 3.1.1
Mac client has a reported certificate-chain failure on both a school network
and a phone hotspot. That affected copy cannot fetch its own repair; it may
need one manual installation of the fixed release. No certificate verification
should be disabled to work around the problem.

Turning the option on checks the Cloudflare experimental channel. Previews
are marked **Experimental model preview** in the window title and Updates
dialog. Their models may be incomplete or change substantially. Stable releases
and stable update checks never select preview feeds. If no compatible preview
exists, the app stays on its current version.

Turning the option off cancels a pending preview and prevents an in-flight
download from becoming pending. If a preview is already running, **Return to
stable on next launch** retains the current study session and arranges the
verified stable anchor for the next ordinary launch. Notes, progress, settings
and the original installed app remain untouched. The stable anchor is preserved
through multiple previews, including when the immutable original 3.1.1 launcher
performs cleanup. A separate fresh experimental installation also defaults to
the stable update channel; its newer bootstrap can download the current stable
release before returning on next launch. Its original preview bundle remains
the fallback until a stable copy is available.

Protocol 1's `VERSION` remains numeric for old launchers. The reserved preview
series uses cores `3.90.N` with exact release tags `v3.90.N-preview.N`; each preview
needs a new increasing `N`. The experimental channel never replaces the stable
download. Feeds bind `channel`, numeric `version` and the exact
`release_tag`. `UPDATE_CHANNEL.json` is embedded before signing, inventoried
and hash-verified with the package, so changing feed labels cannot disguise a
preview as stable. Returning from previews to a lower numeric stable core uses
the old launcher's explicit rollback mechanism, not an overwritten executable
or a relaxation of ordinary stable downgrade checks.

`tests/test_updater_channels.py` runs the captured original 3.1.1 updater through
3.1.1 → stable 3.1.2 → preview 3.90.1 → preview 3.90.2 → preview 3.90.3 → stable
3.1.2. It checks channel isolation, cancellation races, exact tag/digest trust,
retained anchors, failed startup, direct-preview stable return and study-data
preservation using disposable packages.

## Delivery and trust

`packaging/update_payload.py` inventories the actual frozen package. Each file
has a SHA-256 hash and independent 4 MiB chunks, each gzip-compressed and stored
in approximately 64 MiB release packs. A full feed is published with every
release so people may skip versions. The client reuses verified unchanged files
and same-offset blocks, requests only missing compressed byte ranges, and checks
both chunk and complete-file hashes. It refuses servers that ignore Range;
there is no automatic whole-installer fallback. Inserting bytes may shift many
chunks, and new runtimes, changed models or broad content edits can still be big.

The HTTPS opener explicitly uses the maintained certifi CA bundle shipped with
the app, with certificate and hostname verification required. It does not depend
on a developer Python installation, build-machine OpenSSL CA paths or a local
certificate-install command. Frozen package checks exercise the real release
channel, catalog, manifest and ranged Cloudflare downloads with nonexistent default CA paths;
separate local TLS tests reject untrusted certificates and incorrect hostnames.
No OS trust store or certificate policy is changed.

The active client's trust root is HTTPS to the fixed Cloudflare download origin.
A noncached channel identifies an immutable catalog by SHA-256 and size; that
catalog identifies the complete manifest and content-addressed packs. The
manifest binds version, platform, protocol, exact file paths, hashes and pack
ranges. Arbitrary origins, paths and redirects are rejected. No token is stored
or sent by the app. Downloads have bounded sizes
and bounded decompression. Paths reject traversal, Windows aliases, duplicate
case-folded names, mutable/personal folders and conflicting directory entries.
This is trusted distribution-account delivery, not a separate publisher
signature: compromise of the Cloudflare account/origin or local user account
remains a trust limit. Neither the one-time migration utility nor the active
updater uses GitHub to locate or retrieve application data.

The Windows installer and current app are signed by Ethan Prince. The Mac
build is not notarized. Mac
packs are generated *after* the existing build-time ad-hoc signing. Symlinks,
executable permissions and signed bytes are reconstructed exactly, and the
client requires `codesign --verify --deep --strict` before activation. It does
not re-sign bundles, clear quarantine, change Gatekeeper, or change system policy.
The update manifest is outside the `.app` to preserve its resource seal.

## Activation and recovery

Update versions live under the current user's AnatomyExplorer application-data
folder, in a store keyed to the original installation path. They do not write
Program Files or Applications, need no UAC, and do not touch `user/`, caches,
logs or Qt study/settings data. Unchanged shipped data may be hardlinked on the
same volume; code and runtime files are copied. The updater never writes into a
live version. It reserves conservative disk space for staging and rollback,
including filesystems where links are unavailable.

Partial downloads retain verified chunks/files for retry. A complete verified
stage is renamed to a new immutable version directory before an atomic pending
pointer is written. A stable launcher holds a per-install session lock until
the study process exits. A later ordinary launch or an explicit Restart to apply
activates the pending version after that lock is released. It starts a separate
PyInstaller process with a reset bootloader
environment, and keeps the previous version and original installation. If the
new process exits before showing its UI, or a trial is interrupted before the
ready marker, the launcher returns to the previous version. UI readiness is
not proof every feature is correct; the Updates menu also permits manual rollback.
Obsolete completed versions are removed after successful startup; the original,
current, previous and pending versions are retained. Incomplete staging is
retained for resume. Moving an original installation creates a separate store.

## Release checks

`python -m unittest discover -s tests -p 'test_updat*.py' -v` exercises first
install/no update/downgrade, file and chunk reuse, interrupted/corrupt downloads,
low disk, permission failure, manifest/path attacks, activation and rollback,
and data preservation. macOS CI additionally signs a real Mach-O fixture,
reconstructs its bundle and checks its signature and symlinks. Picking tests
cover backing/logical pixel mapping and failed driver reads on Windows/macOS;
the bundled `--pick-diagnostics --report <file>` runs actual GPU/input checks.
Windows tests and Mac CI must not be described as physical Mac trackpad testing.

Routine releases publish complete snapshots to Cloudflare while reusing
unchanged files and packs. Model-only changes also need a new numeric patch
version. They require neither a GitHub release nor a rebuilt installer. The
full-installer workflow is manual-only; pushing a version tag starts no build.
Keep the fixed 4.0.12 catalogs and their packs available on Cloudflare for
older installations. The historical GitHub assets are not an update channel.
[Cloudflare publication](CLOUDFLARE-UPDATES.md) documents publication and rollback.

The 4.0.12 bridge passed frozen runtime, historical-launcher activation, healthy
UI, repeat-update, rollback, saved-data preservation and Cloudflare HTTPS checks
on the owner's Windows computer and Apple silicon MacBook. Mac checks also
verified the final signatures, Cocoa native getters and GPU controls. No GitHub
Actions were used for that validation; these automated checks are not a claim
of physical trackpad or complete visual acceptance.

The Windows frozen-package development check (test baseline 3.0.99 to 3.1.0)
downloaded 11,029,300 bytes from a 1,590,697,952-byte compressed feed, reusing
2,354,599,653 bytes of a 2,366,877,631-byte bundle. This measured code/runtime
change used about 0.69% of the full feed; it is not a size guarantee for future
asset or runtime releases, or a test of upgrading historical updater-free copies.
The real package check starts the Qt UI, activates on next launch, verifies all
files, checks no-update and rollback, and preserves isolated notes/settings.
Release CI also installs the actual Windows installer into a disposable runner,
starts frozen Qt on both platforms, and reconstructs/verifies/rolls back the
actual signed macOS bundle. Physical Mac trackpad candidate validation remains
outstanding; the release owner authorized shipping after automated validation.
