"""Publish one platform release for fresh installs before the shared channel moves.

updates/channels/<channel>.json names one version for both platforms, so a
Windows-only release cannot enter it. This stages the same immutable objects
stage_feed would (packs, canonical manifest, canonical catalog; identical keys
and bytes), uploads the missing ones, verifies them publicly, then writes the
mutable updates/installs/windows-x64.json pointer (no-store) that the direct
installer compares with the channel, installing whichever is newer. The
channel itself is never touched. A later two-platform stage_feed reuses every
object published here unchanged.

  python packaging/publish_windows_install.py stage FEED OUTPUT --known-packs KNOWN
  python packaging/publish_windows_install.py publish OUTPUT --wrangler .../wrangler.js
  python packaging/publish_windows_install.py installer EXE KEY --wrangler .../wrangler.js
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cloudflare_updates import (CHANNEL_CACHE, IMMUTABLE_CACHE, MAX_CATALOG, MAX_MANIFEST,
                                PublicObjects, PublicationError, WranglerUploader, _object,
                                _write_once, canonical_json, checked_manifest, known_packs,
                                read_json)
from app.updater import file_sha, manifest_names, sha

PLATFORM = "windows-x64"
POINTER = f"updates/installs/{PLATFORM}.json"
PLAN = "install-plan.json"


def stage(feed, output, known=None):
    feed, output = Path(feed).resolve(strict=True), Path(output).resolve()
    if output.exists():
        raise PublicationError("Use a fresh staging directory")
    path = next((feed / name for name in manifest_names(PLATFORM) if (feed / name).exists()), None)
    if path is None:
        raise PublicationError("Missing complete Windows manifest")
    data = checked_manifest(read_json(path), PLATFORM)
    identity = {key: data[key] for key in ("channel", "release_tag", "version")}
    known = known_packs(known)
    objects, packs = {}, {}
    for name, size in data["packs"].items():
        local = feed / name
        if local.exists():
            if local.is_symlink() or not local.is_file() or local.stat().st_size != size:
                raise PublicationError(f"Local pack size differs from manifest: {name}")
            item = {"sha256": file_sha(local), "size": size}
            if name in known and known[name] != item:
                raise PublicationError(f"Local pack differs from known pack: {name}")
            source = local
        else:
            item, source = known.get(name), None
            if item is None or item["size"] != size:
                raise PublicationError(f"Missing local or known pack: {name}")
        packs[name] = item
        key = f"updates/packs/{item['sha256']}.bin"
        if key not in objects or source is not None:
            objects[key] = _object(output, key, source=source, expected=item)
    prefix = f"updates/releases/{identity['release_tag']}/{PLATFORM}/"
    raw = canonical_json(data)
    if len(raw) > MAX_MANIFEST:
        raise PublicationError("Canonical manifest is too large")
    manifest = _object(output, prefix + sha(raw) + ".json", raw=raw)
    objects[manifest["key"]] = manifest
    raw = canonical_json({"schema": 1, **identity, "platform": PLATFORM,
                          "manifest": {key: manifest[key] for key in ("sha256", "size")},
                          "packs": packs})
    if len(raw) > MAX_CATALOG:
        raise PublicationError("Release catalog is too large")
    catalog = _object(output, prefix + sha(raw) + ".json", raw=raw)
    objects[catalog["key"]] = catalog
    pointer = _object(output, POINTER, raw=canonical_json({
        "schema": 1, **identity, "platform": PLATFORM,
        "catalog": {key: catalog[key] for key in ("sha256", "size")}}))
    plan = {"schema": 1, **identity, "immutable_objects": [objects[key] for key in sorted(objects)],
            "pointer_object": pointer}
    _write_once(output / PLAN, canonical_json(plan))
    return plan


def publish(output, uploader, remote=None):
    root = Path(output).resolve(strict=True)
    plan = read_json(root / PLAN)
    remote = remote or PublicObjects()
    for item in plan["immutable_objects"]:
        if not remote.probe(item, full="path" in item):
            if "path" not in item:
                raise PublicationError(f"Reused pack is not public: {item['key']}")
            uploader.put(item, root / item["path"], IMMUTABLE_CACHE)
            if not remote.probe(item, full=True):
                raise PublicationError(f"Uploaded object is not publicly available: {item['key']}")
            print("Uploaded and verified " + item["key"], flush=True)
        else:
            print("Already public " + item["key"], flush=True)
    pointer = plan["pointer_object"]
    uploader.put(pointer, root / pointer["path"], CHANNEL_CACHE)
    if not remote.probe(pointer, full=True, require_no_store=True):
        raise PublicationError("Published install pointer is not publicly available")
    print("Published and verified " + pointer["key"], flush=True)


def publish_file(path, key, uploader, remote=None):
    """Upload one immutable file (the installer) once; never overwrite different bytes."""
    path = Path(path).resolve(strict=True)
    item = {"key": key, "sha256": file_sha(path), "size": path.stat().st_size}
    remote = remote or PublicObjects()
    if remote.probe(item, full=True):
        print("Already public " + key)
        return item
    uploader.put(item, path, IMMUTABLE_CACHE)
    if not remote.probe(item, full=True):
        raise PublicationError(f"Uploaded file is not publicly available: {key}")
    print("Uploaded and verified " + key)
    return item


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    s = commands.add_parser("stage")
    s.add_argument("feed", type=Path)
    s.add_argument("output", type=Path)
    s.add_argument("--known-packs", type=Path)
    p = commands.add_parser("publish")
    p.add_argument("output", type=Path)
    p.add_argument("--wrangler", type=Path, required=True)
    p.add_argument("--bucket", default="layeredhuman-downloads")
    f = commands.add_parser("installer")
    f.add_argument("file", type=Path)
    f.add_argument("key")
    f.add_argument("--wrangler", type=Path, required=True)
    f.add_argument("--bucket", default="layeredhuman-downloads")
    args = parser.parse_args(argv)
    if args.command == "stage":
        plan = stage(args.feed, args.output, args.known_packs)
        print(json.dumps({"version": plan["version"], "objects": len(plan["immutable_objects"]),
                          "pointer": plan["pointer_object"]["key"]}, indent=2))
    elif args.command == "publish":
        publish(args.output, WranglerUploader(args.wrangler, args.bucket))
    else:
        if not args.key.startswith("installers/") or not args.key.endswith(".exe"):
            raise PublicationError("Installer keys live under installers/ and end in .exe")
        publish_file(args.file, args.key, WranglerUploader(args.wrangler, args.bucket))


if __name__ == "__main__":
    main()
