"""Build a Windows snapshot whose unsigned native files carry an Authenticode signature.

The candidate is the authenticated previous inventory with new release metadata
(VERSION, UPDATE_CHANNEL.json) and every native (MZ) file that has no valid
signature signed through Azure Artifact Signing. Files that already carry a
valid third-party signature (Python, Qt, Microsoft) are left byte-identical.
LayeredHuman.exe is signed once and copied to the AnatomyExplorer.exe alias so
the two launchers stay byte-identical. Signing happens before hashing/packing,
so manifests and packs describe the signed bytes. No publication is performed.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_content_update import (authenticate_inputs, copy_inventory, replace_file,
                                  verify_baseline)
from build_viewer_snapshot import require_native
from app.updater import atomic_json, file_sha, manifest_names, release_version, version_tuple
from update_payload import create_payload

TIMESTAMP = "http://timestamp.acs.microsoft.com"
PRIMARY, ALIAS = "LayeredHuman.exe", "AnatomyExplorer.exe"
BATCH = 40


def signature_status(paths):
    """Authenticode status per path via PowerShell (Valid, NotSigned, ...)."""
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as handle:
        handle.write("\n".join(str(p) for p in paths) + "\n")
        listing = handle.name
    script = ("$ErrorActionPreference='Stop'; [Console]::OutputEncoding=[Text.Encoding]::UTF8; "
              f"Get-Content -LiteralPath '{listing}' -Encoding UTF8 | Where-Object {{ $_ }} | ForEach-Object {{ "
              "$s = Get-AuthenticodeSignature -LiteralPath $_; "
              "$subject = if ($s.SignerCertificate) { $s.SignerCertificate.Subject } else { '' }; "
              "\"$_`t$($s.Status)`t$subject\" }")
    try:
        result = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
                                capture_output=True, text=True, encoding="utf-8", check=True)
    finally:
        os.unlink(listing)
    status = {}
    for line in result.stdout.splitlines():
        if line.strip():
            path, state, subject = line.split("\t", 2)
            status[str(Path(path))] = (state, subject)
    if set(status) != {str(Path(p)) for p in paths}:
        raise RuntimeError("Signature survey did not cover every native file")
    return status


def sign(paths, signtool, dlib, metadata):
    for start in range(0, len(paths), BATCH):
        batch = [str(p) for p in paths[start:start + BATCH]]
        subprocess.run([str(signtool), "sign", "/q", "/fd", "SHA256", "/tr", TIMESTAMP, "/td", "SHA256",
                        "/dlib", str(dlib), "/dmdf", str(metadata), *batch], check=True)
        print(f"signed {min(start + BATCH, len(paths))}/{len(paths)}", flush=True)


def build_signed_snapshot(bundle, previous_manifest, manifest_sha256, pack_catalog, catalog_sha256,
                          output, version, signtool, dlib, metadata, expected_subject):
    previous, trusted_packs = authenticate_inputs(previous_manifest, manifest_sha256, pack_catalog, catalog_sha256)
    platform = previous["platform"]
    if platform != "windows-x64":
        raise ValueError("Authenticode snapshots are Windows-only")
    require_native(platform)
    channel, tag = previous.get("channel", "stable"), "v" + version
    if (channel != "stable" or release_version(tag, channel) != version
            or version_tuple(version) <= version_tuple(previous["version"])):
        raise ValueError("Signed snapshots require a newer stable version")
    base, output = Path(bundle).resolve(strict=True), Path(output).absolute()
    if output.exists():
        raise FileExistsError("Output must be a fresh absent directory")
    native, ignored = verify_baseline(base, previous)
    prior = {entry["path"]: entry for entry in previous["files"]}
    if prior[PRIMARY]["sha256"] != prior[ALIAS]["sha256"]:
        raise ValueError("Launcher aliases differ in the baseline")
    metadata_files = {"_internal/VERSION": version.encode(), "_internal/UPDATE_CHANNEL.json":
                      json.dumps({"channel": channel, "release_tag": tag}, separators=(",", ":")).encode()}
    if not set(metadata_files).issubset(prior):
        raise ValueError("Baseline must declare release metadata")

    output.mkdir(parents=True)
    candidate = output / "candidate" / base.name
    copy_inventory(base, candidate, previous, set())
    for name, data in metadata_files.items():
        replace_file(candidate / name, data=data)

    before = signature_status([candidate / name for name in sorted(native)])
    kept = {name: before[str(candidate / name)][1] for name in native if before[str(candidate / name)][0] == "Valid"}
    unsigned = sorted(name for name in native if name not in kept and name != ALIAS)
    odd = {name: before[str(candidate / name)][0] for name in unsigned if before[str(candidate / name)][0] != "NotSigned"}
    if odd:
        raise ValueError(f"Native files with a broken signature: {odd}")
    if PRIMARY not in unsigned:
        raise ValueError("The launcher is expected to be unsigned in the baseline")
    sign([candidate / name for name in unsigned], signtool, dlib, metadata)
    shutil.copyfile(candidate / PRIMARY, candidate / ALIAS)

    after = signature_status([candidate / name for name in sorted(native)])
    for name in native:
        state, subject = after[str(candidate / name)]
        if state != "Valid":
            raise RuntimeError(f"Signature not valid after signing: {name} ({state})")
        if name in kept and subject != kept[name]:
            raise RuntimeError(f"Third-party signature changed: {name}")
        if name not in kept and not subject.startswith(expected_subject):
            raise RuntimeError(f"Unexpected signer on {name}: {subject}")

    publish = output / "publish"
    manifest = create_payload(candidate, publish, version, platform, install_manifest=False,
                              channel=channel, release_tag=tag, previous_manifest=previous)
    actual = {entry["path"]: entry for entry in manifest["files"]}
    if set(actual) != set(prior) or manifest.get("symlinks"):
        raise ValueError("Payload inventory differs from the baseline inventory")
    allowed = set(unsigned) | {ALIAS} | set(metadata_files)
    changed = sorted(name for name, entry in actual.items()
                     if (entry["sha256"], entry["size"]) != (prior[name]["sha256"], prior[name]["size"]))
    if not set(changed).issubset(allowed) or set(changed) != allowed:
        raise ValueError("Changed files differ from the signed set plus release metadata")
    for name, entry in actual.items():
        if entry.get("mode", 0o644) != prior[name].get("mode", 0o644):
            raise ValueError(f"Payload mode changed: {name}")
    for name, data in metadata_files.items():
        if actual[name]["sha256"] != hashlib.sha256(data).hexdigest():
            raise ValueError(f"Payload release metadata differs: {name}")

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
        "schema": 1, "platform": platform, "version": version, "channel": channel, "release_tag": tag,
        "manifest": {"sha256": file_sha(publish / public), "size": (publish / public).stat().st_size},
        "packs": catalog})
    atomic_json(output / "known-packs.json", catalog)
    report = {
        "schema": 1, "platform": platform, "base_version": previous["version"], "version": version,
        "channel": channel, "release_tag": tag,
        "previous_manifest_sha256": manifest_sha256, "previous_catalog_sha256": catalog_sha256,
        "signed_files": unsigned, "alias_copied": ALIAS,
        "kept_third_party_signatures": dict(sorted(kept.items())),
        "changed_files": changed, "complete_file_count": len(actual),
        "ignored_unlisted_bytecode_or_sidecars": ignored,
        "new_pack_bytes": sum(size for name, size in manifest["packs"].items() if name not in trusted_packs),
        "reused_pack_bytes": sum(size for name, size in manifest["packs"].items() if name in trusted_packs),
        "candidate": str(candidate), "publish": str(publish),
        "publication": "Local artifacts only; reuse hosted immutable packs",
    }
    atomic_json(output / "signed-build.json", report)
    return manifest, report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--previous-manifest", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--pack-catalog", type=Path, required=True)
    parser.add_argument("--catalog-sha256", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--signtool", type=Path, required=True)
    parser.add_argument("--dlib", type=Path, required=True, help="Azure.CodeSigning.Dlib.dll")
    parser.add_argument("--metadata", type=Path, required=True, help="Artifact Signing metadata.json")
    parser.add_argument("--expected-subject", default="CN=Ethan Prince")
    args = parser.parse_args(argv)
    _, report = build_signed_snapshot(
        args.bundle, args.previous_manifest, args.manifest_sha256, args.pack_catalog, args.catalog_sha256,
        args.output, args.version, args.signtool, args.dlib, args.metadata, args.expected_subject)
    print(json.dumps({key: report[key] for key in ("version", "complete_file_count", "new_pack_bytes")}, indent=2))


if __name__ == "__main__":
    main()
