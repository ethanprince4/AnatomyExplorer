"""Stage an independent, byte-verified Windows app with optional filesystem compression.

    python packaging/compact_windows_bundle.py SOURCE NEW_FOLDER [--include-atlas]

SOURCE must be a trusted, complete Windows release with its update manifest.
Only new copies of large model GLBs and, on request, the two atlas buffers
are candidates for XPRESS16K. No in-place mode, installer or update activation.
Other systems and unsupported volumes retain ordinary files. The savings
belong to this filesystem only and do not travel in an installer or feed.
"""
import argparse
import ctypes
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.updater import (MAX_MANIFEST, UpdateError, UpdateStore, check_private_inventory,
                         legacy_manifest, manifest_names, validate_manifest)

ATLAS = {"_internal/data/anatomy/indices.bin", "_internal/data/anatomy/vertices.bin"}


def _eligible(entry, include_atlas):
    name = entry["path"]
    return ((include_atlas and name in ATLAS) or
            (name.startswith("_internal/data/local_model_library/") and
             name.lower().endswith(".glb") and entry["size"] >= 1 << 20))


def _stored_size(path):
    """Windows compressed stream size (ordinary files report their logical length)."""
    from ctypes import wintypes
    size = ctypes.WinDLL("kernel32", use_last_error=True).GetCompressedFileSizeW
    size.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(wintypes.DWORD)]
    size.restype = wintypes.DWORD
    high = wintypes.DWORD()
    ctypes.set_last_error(0)
    low = size(str(path), ctypes.byref(high))
    if low == 0xFFFFFFFF and ctypes.get_last_error():
        raise ctypes.WinError(ctypes.get_last_error())
    return (high.value << 32) | low


def _compact_copy(path):
    """Best effort on an exclusive new file. Verification by the caller is mandatory."""
    if sys.platform != "win32":
        return {"status": "unsupported platform"}
    info = path.lstat()
    if (info.st_nlink != 1 or not stat.S_ISREG(info.st_mode)
            or info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise UpdateError("Compression requires an independent regular file")
    if info.st_file_attributes & stat.FILE_ATTRIBUTE_COMPRESSED:
        return {"status": "inherited NTFS compression"}
    try:
        compact = Path(os.environ["SystemRoot"]) / "System32" / "compact.exe"
        before = _stored_size(path)
        result = subprocess.run([compact, "/C", "/EXE:XPRESS16K", "/Q", path],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                creationflags=subprocess.CREATE_NO_WINDOW)
        after = _stored_size(path)
    except (OSError, KeyError) as exc:
        return {"status": f"compression unavailable ({exc})"}
    return {"status": "compressed" if after < before else "no savings",
            "returncode": result.returncode, "before": before, "after": after,
            "saved": before - after}


def stage_bundle(source, output, *, include_atlas=False):
    """Copy just the trusted inventory. Leave incomplete output on errors, never overwrite."""
    source, output = Path(source).resolve(strict=True), Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output must be absent: {output}")
    output = output.resolve()
    if output.is_relative_to(source):
        raise ValueError("Output must be outside the source bundle")
    public, legacy = manifest_names("windows-x64")
    manifests = {}
    for name in (public, legacy):
        path = source / name
        if path.exists():
            if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_MANIFEST:
                raise UpdateError(f"Unsafe release manifest: {name}")
            manifests[name] = path.read_bytes()
    if not manifests:
        raise UpdateError("Expected a Windows release manifest")
    manifest = validate_manifest(json.loads(next(iter(manifests.values()))))
    if manifest["platform"] != "windows-x64":
        raise UpdateError("Only Windows bundles are supported")
    if len(manifests) == 2 and json.loads(manifests[legacy]) != legacy_manifest(manifest):
        raise UpdateError("Windows manifest aliases disagree")
    check_private_inventory(source, manifest)
    output.mkdir(parents=True, exist_ok=False)
    details = {}
    for entry in manifest["files"]:
        name = entry["path"]
        target = output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.parent.resolve() != target.parent:
            raise UpdateError("Unsafe staging destination")
        with (source / name).open("rb") as incoming, target.open("xb") as outgoing:
            shutil.copyfileobj(incoming, outgoing, 4 << 20)
        if _eligible(entry, include_atlas):
            details[name] = _compact_copy(target)
        if sys.platform != "win32":
            target.chmod(entry.get("mode", 0o644))

    # Use only the offline integrity checker. No store, settings or update state is created.
    check_private_inventory(output, manifest)
    UpdateStore(output, output).verify(output, manifest)
    for name, data in manifests.items():
        with (output / name).open("xb") as stream:
            stream.write(data)
    return {"version": manifest["version"], "verified_files": len(manifest["files"]),
            "manifest_files": len(manifests),
            "logical_bytes": sum(f["size"] for f in manifest["files"]) + sum(map(len, manifests.values())),
            "measured_stream_savings": sum(item.get("saved", 0) for item in details.values()),
            "candidates": details}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--include-atlas", action="store_true", help="Also compact the startup atlas buffers")
    args = parser.parse_args()
    print(json.dumps(stage_bundle(args.source, args.output, include_atlas=args.include_atlas), indent=2))


if __name__ == "__main__":
    main()
