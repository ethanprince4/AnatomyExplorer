"""Stage the one-time Cloudflare updater for an existing stable desktop install.

Build on each platform with PyInstaller --onefile --console --paths . from
this checkout. The normal launcher, not this utility, activates the update.
"""
import argparse
import os
from pathlib import Path
import sys

if not getattr(sys, "frozen", False):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.updater import (CloudflareSource, UpdateError, application_executable,
                         installed_metadata, manifest_channel, session_lock,
                         store_for, version_tuple)

# Frozen 4.0.12 release descriptors, independent of both moving release feeds.
BRIDGE = {
    "schema": 1, "channel": "stable", "version": "4.0.12", "release_tag": "v4.0.12",
    "platforms": {
        "windows-x64": {"sha256": "9d353b0dcbf8809ecff0cdccc8c1ddb3d0bc7586ff046e85428a7119c82b5204", "size": 8652},
        "macos-arm64": {"sha256": "fda1a4838fc2fa88e75f567ca9eeb6ea38dcc574e4381ef12e97c189f8017da1", "size": 8528},
    },
}


def choose_install():
    mac = sys.platform == "darwin"
    locations = ([Path("/Applications"), Path.home() / "Applications"] if mac else
                 [Path(os.environ["LOCALAPPDATA"]) / "Programs", Path(os.environ["ProgramFiles"])])
    installs = [folder / (name + (".app" if mac else ""))
                for folder in locations for name in ("Layered Human", "Anatomy Explorer")]
    found = [p for p in installs if application_executable(p, mac).is_file()]
    if len(found) == 1:
        return found[0]
    for i, path in enumerate(found, 1):
        print(f"  {i}. {path}")
    prompt = "Enter its number or " if found else "Enter "
    answer = input(prompt + ("the path to your .app: " if mac else "the application folder: ")).strip()
    if answer.isdecimal() and 1 <= int(answer) <= len(found):
        return found[int(answer) - 1]
    return Path(answer.strip('"\'').replace('\\ ', ' ') if mac else answer.strip('"')).expanduser()


def stage(base, confirm):
    base = base.resolve(strict=True)
    mac = sys.platform == "darwin"
    if not mac and base.is_file() and base.suffix.lower() == '.exe':
        base = base.parent
    if (base.suffix == ".app") != mac or not application_executable(base, mac).is_file():
        raise UpdateError("Select the original Layered Human or Anatomy Explorer installation.")
    store = store_for(base)
    if store.versions.parent.parent in base.parents:
        raise UpdateError("Select the original installation, not a copy in the updates folder.")
    with session_lock(store.root / "session.lock"):
        state = store.state()
        current = installed_metadata(store.active())
        print(f"\n{base}\nInstalled version: {current['version']}")
        if manifest_channel(current) != "stable" or store.policy()[0] != "stable":
            raise UpdateError("Return to the stable channel in the app before using this utility.")
        version = version_tuple(current["version"])
        if version >= version_tuple(BRIDGE["version"]):
            print("This copy already uses Cloudflare. Use Updates > Check for updates in the app.")
            return
        if version < (3, 1, 1):
            raise UpdateError("This version needs a fresh installer from layeredhuman.com/download/.")
        if state.get("pending") or state.get("trial") or state.get("rollback_requested"):
            raise UpdateError("An update or recovery is pending. Reopen the app to finish it first.")
        if confirm and input("Prepare the 4.0.12 update for this copy? [y/N] ").strip().lower() not in ("y", "yes"):
            print("Cancelled. No update was staged.")
            return
        print("Checking 4.0.12 on downloads.layeredhuman.com. Leave this window open.", flush=True)
        source = CloudflareSource()
        manifest = source.from_channel(BRIDGE)
        result = store.prepare(manifest, source, lambda text: print("\r" + text, end="", flush=True))
        if result["status"] != "ready":
            raise UpdateError("The selected version changed. Reopen the app and check its Updates menu.")
        print("\n4.0.12 is ready. Open your usual app to finish the first update.")
        print("Then choose Updates > Check for updates and Restart to apply for the current version.")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("install", type=Path, nargs="?", help="Original installed folder or .app")
    parser.add_argument("--yes", action="store_true", help="Confirm the specified installation")
    args = parser.parse_args()
    if args.yes and not args.install:
        parser.error("--yes requires an explicit installation path")
    print("Layered Human | Update to 4.0.12\nClose the app before updating. Your notes and progress stay in place.")
    try:
        stage(args.install or choose_install(), not args.yes)
    except (OSError, ValueError, UpdateError) as exc:
        print(f"\nCould not prepare the update: {exc}\nFor help, visit layeredhuman.com/download/.", file=sys.stderr)
        return 1
    finally:
        if not args.yes and sys.stdin.isatty():
            input("Press Return to close. ")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
