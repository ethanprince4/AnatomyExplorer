"""Build a native viewer snapshot from authenticated inventory and pinned sources.

Patch-list JSON is {"app/path.py": {"sha256": "...", "size": 123}, ...}.
Existing app Python and app/gpu/wgsl/*.wgsl files may be patched; only
app/gpu/gpu_facts.py and app/gpu/program_cache.py may be added. An empty list
({}) builds a metadata-only release. No discovery,
compilation, network access, publication, or local activation is performed.
The publish directory contains complete manifests and NEW packs only: prior
immutable remote packs must remain hosted. Root orchestrates publication.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform as host_platform
import plistlib
import stat
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_content_update import (authenticate_inputs, copy_inventory, is_native,
                                  read_json, replace_file, sign_outer_app,
                                  verify_baseline)
from app.macho_sections import section_identity
from app.updater import (HASH_RE, atomic_json, file_sha, manifest_names,
                         release_version, safe_path, version_tuple)
from update_payload import create_payload

NEW_FILES = {"app/gpu/gpu_facts.py", "app/gpu/program_cache.py"}
OUTER_SIGNATURE = "Contents/_CodeSignature/CodeResources"


def require_native(platform):
    machine = host_platform.machine().lower()
    if platform == "windows-x64" and sys.platform == "win32" and machine in {"amd64", "x86_64"}:
        return
    if platform == "macos-arm64" and sys.platform == "darwin" and machine in {"arm64", "aarch64"}:
        return
    raise ValueError(f"Build {platform} on its native OS and architecture")


def load_patches(path, source_root, previous):
    raw, mapping = read_json(path, 2 * 1024**2)
    # {} is a metadata-only release: new version, channel and outer signature, same sources.
    if not isinstance(mapping, dict):
        raise ValueError("Patch list must map source paths to SHA-256/size descriptors")
    source_root = Path(source_root).resolve(strict=True)
    if not source_root.is_dir():
        raise ValueError("Source root must be a directory")
    prefix = "Contents/Resources/" if previous["platform"] == "macos-arm64" else "_internal/"
    prior = {entry["path"]: entry for entry in previous["files"]}
    links = {entry["path"] for entry in previous.get("symlinks", [])}
    patches = {}
    for name, identity in mapping.items():
        if (not isinstance(name, str) or not name.startswith("app/")
                or not (name.endswith(".py") or
                        name.startswith("app/gpu/wgsl/") and name.endswith(".wgsl"))):
            raise ValueError("Patches must name app/*.py or app/gpu/wgsl/*.wgsl sources")
        # Apply portable component rules even on the Mac.
        safe_path("_internal/" + name, "windows-x64")
        target = safe_path(prefix + name, previous["platform"])
        if (not isinstance(identity, dict) or set(identity) != {"sha256", "size"}
                or not isinstance(identity["sha256"], str) or not HASH_RE.fullmatch(identity["sha256"])
                or type(identity["size"]) is not int or identity["size"] < 0):
            raise ValueError(f"Invalid pinned descriptor: {name}")
        if target in links or target not in prior and name not in NEW_FILES:
            raise ValueError(f"Only the two explicit new Python modules may be added: {name}")
        if target in prior and prior[target].get("mode", 0o644) != 0o644:
            raise ValueError(f"Viewer source must be nonexecutable: {name}")
        source = source_root / name
        if (any((source_root / parent).is_symlink() for parent in PurePosixPath(name).parents)
                or source.is_symlink() or not source.is_file()
                or not source.resolve().is_relative_to(source_root)
                or source.stat().st_size != identity["size"] or file_sha(source) != identity["sha256"]
                or is_native(source)):
            raise ValueError(f"Source differs from its pinned identity or is unsafe: {name}")
        patches[target] = {**identity, "source": source, "relative_source": name}
    paths = set(prior) | links | set(patches)
    folded = {name.casefold() for name in paths}
    if len(folded) != len(paths) or any(
            "/".join(name.split("/")[:i]) in folded
            for name in folded for i in range(1, len(name.split("/")))):
        raise ValueError("Patch paths collide with existing files or symlink ancestors")
    return patches, hashlib.sha256(raw).hexdigest()


def verify_tree(base, candidate, previous, patches, primary):
    """Check the entire physical inventory, including paths payload skips."""
    prior = {entry["path"]: entry for entry in previous["files"]}
    expected_links = {entry["path"]: entry["target"] for entry in previous.get("symlinks", [])}
    files, links = set(), {}
    for directory, dirs, names in os.walk(candidate, followlinks=False):
        for name in list(dirs):
            if (Path(directory) / name).is_symlink():
                dirs.remove(name)
                names.append(name)
        for name in names:
            path = Path(directory) / name
            relative = path.relative_to(candidate).as_posix()
            safe_path(relative, previous["platform"])
            if path.is_symlink():
                links[relative] = os.readlink(path)
                if (relative not in expected_links or
                        stat.S_IMODE(path.lstat().st_mode) !=
                        stat.S_IMODE((base / relative).lstat().st_mode)):
                    raise ValueError(f"Candidate symlink added or mode changed: {relative}")
                if not path.resolve(strict=True).is_relative_to(candidate.resolve()):
                    raise ValueError(f"Candidate symlink escapes bundle: {relative}")
            elif stat.S_ISREG(path.lstat().st_mode):
                files.add(relative)
                expected_mode = ((base / relative).stat().st_mode & 0o777
                                 if relative in prior else 0o644)
                actual_mode = path.stat().st_mode & 0o777
                if previous["platform"] == "windows-x64":
                    # Windows exposes writable regular files as 0666 even after
                    # chmod(0644); the payload contract records executable bits.
                    actual_mode = 0o755 if actual_mode & stat.S_IXUSR else 0o644
                    expected_mode = 0o755 if expected_mode & stat.S_IXUSR else 0o644
                if actual_mode != expected_mode:
                    raise ValueError(f"Candidate file mode changed: {relative}")
            else:
                raise ValueError(f"Candidate contains a special file: {relative}")
    expected = set(prior) | set(patches)
    if primary:
        expected.add(OUTER_SIGNATURE)
    if files != expected or links != expected_links:
        raise ValueError("Candidate full file/symlink inventory differs from the explicit snapshot")


def build_viewer_snapshot(bundle, previous_manifest, manifest_sha256, pack_catalog,
                          catalog_sha256, source_root, patch_list, output, version="4.0.14"):
    previous, trusted_packs = authenticate_inputs(
        previous_manifest, manifest_sha256, pack_catalog, catalog_sha256)
    platform = previous["platform"]
    require_native(platform)
    channel, tag = previous.get("channel", "stable"), "v" + version
    if (channel != "stable" or release_version(tag, channel) != version
            or version_tuple(version) <= version_tuple(previous["version"])):
        raise ValueError("Viewer snapshots require a newer stable version")
    base, output = Path(bundle).resolve(strict=True), Path(output).absolute()
    if not base.is_dir():
        raise ValueError("Baseline bundle must be a directory")
    if output.exists() or output.is_symlink():
        raise FileExistsError("Output must be a fresh absent directory")
    output = output.resolve()
    if output == base or base in output.parents:
        raise ValueError("Output must be outside the baseline bundle")
    patches, patch_sha = load_patches(patch_list, source_root, previous)
    native, ignored = verify_baseline(base, previous)
    if set(patches) & set(native):
        raise ValueError("Pinned source patches cannot replace native files")
    prior = {entry["path"]: entry for entry in previous["files"]}
    prefix = "Contents/Resources/" if platform == "macos-arm64" else "_internal/"
    metadata = {prefix + "VERSION": version.encode(), prefix + "UPDATE_CHANNEL.json":
                json.dumps({"channel": channel, "release_tag": tag}, separators=(",", ":")).encode()}
    required = ({"Contents/MacOS/LayeredHuman", "Contents/MacOS/AnatomyExplorer", "Contents/Info.plist"}
                if platform == "macos-arm64" else {"LayeredHuman.exe", "AnatomyExplorer.exe"})
    if not (required | set(metadata)).issubset(prior):
        raise ValueError("Baseline must declare both launcher aliases and release metadata")
    primary = None
    if platform == "macos-arm64":
        raw = (base / "Contents/Info.plist").read_bytes()
        info = plistlib.loads(raw)
        executable = info.get("CFBundleExecutable")
        if not isinstance(executable, str) or not executable or "/" in executable or "\\" in executable:
            raise ValueError("Invalid outer app executable identity")
        primary = safe_path("Contents/MacOS/" + executable, platform)
        if primary not in native:
            raise ValueError("Outer executable must be a declared native file")
        info.update(CFBundleVersion=version, CFBundleShortVersionString=version)
        metadata["Contents/Info.plist"] = plistlib.dumps(
            info, fmt=plistlib.FMT_BINARY if raw.startswith(b"bplist") else plistlib.FMT_XML)
        if OUTER_SIGNATURE in {entry["path"] for entry in previous.get("symlinks", [])}:
            raise ValueError("Outer signature must not be a symlink")
    output.mkdir(parents=True, exist_ok=False)
    candidate = output / "candidate" / base.name
    copy_inventory(base, candidate, previous, set())
    for name, item in patches.items():
        replace_file(candidate / name, source=item["source"], expected=item)
    for name, data in metadata.items():
        replace_file(candidate / name, data=data)
    if primary:
        sign_outer_app(base, candidate)
    verify_tree(base, candidate, previous, patches, primary)
    # Seal first, then hash/pack. Never insert Windows manifest sidecars into
    # the candidate: it retains exactly the declared full inventory.
    publish = output / "publish"
    manifest = create_payload(candidate, publish, version, platform, install_manifest=False,
                              channel=channel, release_tag=tag, previous_manifest=previous)
    actual = {entry["path"]: entry for entry in manifest["files"]}
    expected = set(prior) | set(patches) | ({OUTER_SIGNATURE} if primary else set())
    if (set(actual) != expected or
            {entry["path"]: entry["target"] for entry in manifest.get("symlinks", [])} !=
            {entry["path"]: entry["target"] for entry in previous.get("symlinks", [])}):
        raise ValueError("Payload full inventory differs from the declared snapshot")
    allowed = set(patches) | set(metadata) | ({primary, OUTER_SIGNATURE} if primary else set())
    changed = []
    for name, entry in actual.items():
        old = prior.get(name)
        if entry.get("mode", 0o644) != (old.get("mode", 0o644) if old else 0o644):
            raise ValueError(f"Payload mode changed: {name}")
        if old is None or any(entry[key] != old[key] for key in ("sha256", "size")):
            if name not in allowed:
                raise ValueError(f"Unselected file changed: {name}")
            changed.append(name)
        if name in patches and any(entry[key] != patches[name][key] for key in ("sha256", "size")):
            raise ValueError(f"Payload differs from pinned patch: {name}")
        if name in metadata and (entry["size"] != len(metadata[name]) or
                                 entry["sha256"] != hashlib.sha256(metadata[name]).hexdigest()):
            raise ValueError(f"Payload release metadata differs: {name}")
    if primary and actual[primary]["sha256"] != prior[primary]["sha256"]:
        if section_identity(base / primary) != section_identity(candidate / primary):
            raise ValueError("Outer signing changed native executable sections")
    catalog = {}
    for name, size in manifest["packs"].items():
        if name in trusted_packs:
            if size != trusted_packs[name]["size"]:
                raise ValueError(f"Reused pack size changed: {name}")
            catalog[name] = trusted_packs[name]
        else:
            catalog[name] = {"sha256": file_sha(publish / name), "size": size}
    public, _ = manifest_names(platform)
    atomic_json(publish / f"{platform}-pack-catalog.json", {
        "schema": 1, "platform": platform, "version": version, "channel": channel,
        "release_tag": tag, "manifest": {"sha256": file_sha(publish / public),
        "size": (publish / public).stat().st_size}, "packs": catalog})
    atomic_json(output / "known-packs.json", catalog)
    report = {
        "schema": 1, "platform": platform, "base_version": previous["version"],
        "version": version, "channel": channel, "release_tag": tag,
        "previous_manifest_sha256": manifest_sha256, "previous_catalog_sha256": catalog_sha256,
        "patch_list_sha256": patch_sha,
        "selected_patches": {item["relative_source"]: {key: item[key] for key in ("sha256", "size")}
                             for item in patches.values()},
        "changed_files": sorted(changed), "added_files": sorted(set(actual) - set(prior)),
        "removed_files": [], "complete_file_count": len(actual),
        "complete_symlink_count": len(manifest.get("symlinks", [])),
        "ignored_unlisted_bytecode_or_sidecars": ignored,
        "new_pack_bytes": sum(size for name, size in manifest["packs"].items() if name not in trusted_packs),
        "reused_pack_bytes": sum(size for name, size in manifest["packs"].items() if name in trusted_packs),
        "old_pack_bytes_materialized": False,
        "preserved_native_file_count": len(native) - bool(primary),
        "mac_signing": "outer-only before payload; executable section identity preserved" if primary else None,
        "candidate": str(candidate), "publish": str(publish),
        "runtime_tests": "Not performed", "publication": "Local artifacts only; reuse hosted immutable packs",
    }
    atomic_json(output / "viewer-build.json", report)
    return manifest, report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--previous-manifest", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--pack-catalog", type=Path, required=True)
    parser.add_argument("--catalog-sha256", required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--patch-list", type=Path, required=True)
    parser.add_argument("--version", default="4.0.14")
    args = parser.parse_args(argv)
    _, report = build_viewer_snapshot(
        args.bundle, args.previous_manifest, args.manifest_sha256, args.pack_catalog,
        args.catalog_sha256, args.source_root, args.patch_list, args.output, args.version)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
