"""Protocol 1 updater; also used by the stable launcher.

Active updates trust the fixed Cloudflare HTTPS origin, then content-addressed
catalog/manifest metadata and SHA-256 file/chunk hashes. This is same-origin TLS
trust, not detached release signing. GitHubSource remains for bridge compatibility.
Installation files and study data are never changed.
"""
import contextlib
import hashlib
import io
import json
import os
import posixpath
import re
import shutil
import stat
import subprocess
import sys
import time
import unicodedata
import urllib.request
import uuid
import zlib
from pathlib import Path
from urllib.parse import urlsplit

# Historic protocol-1 releases stay addressable independently of the release
# marked Latest. Ordinary checks use CloudflareSource, never GitHubSource.
LEGACY_REPO = "ethanprince4/AnatomyExplorer"
REPO = LEGACY_REPO
TRUSTED_REPOS = (LEGACY_REPO, "ethanprince4/LayeredHuman")
API = f"https://api.github.com/repos/{REPO}/releases/tags/v4.0.12"
RELEASES_API = f"https://api.github.com/repos/{REPO}/releases?per_page=100"
CHANNELS = {"stable", "experimental"}
# Reserved numeric cores keep protocol-1 immutable launchers compatible. They
# only accept numeric VERSION files and only activate a numerically newer app.
PREVIEW_TAG_RE = re.compile(r"v([0-9]+)\.90\.([1-9][0-9]*)-preview\.([1-9][0-9]*)")
# Immutable launchers still read these legacy protocol names.
MANIFEST = "AnatomyExplorer-Windows-update.json"
MAC_MANIFEST = "AnatomyExplorer-macOS-update.json"
PUBLIC_MANIFEST = "LayeredHuman-Windows-update.json"
PUBLIC_MAC_MANIFEST = "LayeredHuman-macOS-update.json"
LEGACY_MAC_BUNDLE = "Anatomy Explorer.app"
CHUNK_SIZE = 4 * 1024 * 1024
PACK_SIZE = 64 * 1024 * 1024
MAX_MANIFEST = 16 * 1024 * 1024
MAX_TOTAL = 20 * 1024**3
VERSION_RE = re.compile(r"[0-9]+\.[0-9]+\.[0-9]+")
ID_RE = re.compile(r"[0-9]+\.[0-9]+\.[0-9]+-[0-9a-f]{16}")
HASH_RE = re.compile(r"[0-9a-f]{64}")
PACK_RE = re.compile(r"AnatomyExplorer-(Windows|macOS)-pack-[0-9]{4}\.bin")
CLOUDFLARE_ORIGIN = "https://downloads.layeredhuman.com"
MAX_CHANNEL = 32 * 1024
MAX_CATALOG = 512 * 1024
MAX_STAGE_ENTRIES = 200000
MAX_STAGE_PRUNE = 4096
MAX_STATE = 64 * 1024
MAX_VERSION = 128
MAX_EMBEDDED_CHANNEL = 4096
MAX_FILES = 50000
MAX_PACKS = 1000
MAX_PACKED_CHUNK = CHUNK_SIZE + 65536
# At most one partial chunk per file plus MAX_TOTAL / CHUNK_SIZE full
# chunks. Allow the existing gzip overhead budget for every one of them.
MAX_TRANSFER = MAX_TOTAL + (MAX_FILES + MAX_TOTAL // CHUNK_SIZE) * (MAX_PACKED_CHUNK - CHUNK_SIZE)
_INVALID_PATH = re.compile(r'[\x00-\x1f\ud800-\udfff\\:<>"|?*]')
_DEVICE = re.compile(r"(?:CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(?:COM|LPT)[0-9¹²³]) *(?:\.|$)", re.I | re.ASCII)
_MUTABLE = {"user", "logs", "updates", "model-library", "__pycache__"}


class UpdateError(Exception):
    pass


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK_SIZE), b""):
            h.update(block)
    return h.hexdigest()


def version_tuple(value):
    if not isinstance(value, str) or len(value) > MAX_VERSION or not VERSION_RE.fullmatch(value):
        raise UpdateError("Unsupported release version")
    return tuple(map(int, value.split(".")))


def release_version(tag, channel="stable"):
    if not isinstance(channel, str) or channel not in CHANNELS or not isinstance(tag, str):
        raise UpdateError("Unsupported update channel or release tag")
    if channel == "experimental":
        match = PREVIEW_TAG_RE.fullmatch(tag)
        if not match or match[2] != match[3] or len(tag) > MAX_VERSION:
            raise UpdateError("Unsupported experimental release tag")
        return f"{match[1]}.90.{match[2]}"
    version = tag[1:] if tag.startswith("v") else tag
    if version_tuple(version)[1] == 90:
        raise UpdateError("Experimental version cannot enter the stable channel")
    return version


def manifest_channel(manifest):
    return manifest.get("channel", "stable")


def safe_path(value, platform="windows-x64"):
    if not isinstance(value, str) or len(value) > 220 or _INVALID_PATH.search(value):
        raise UpdateError("Invalid update path")
    parts = value.split("/")
    for part in parts:
        if not part or part[-1] in " ." or _DEVICE.match(part):
            raise UpdateError("Unsafe update path")
        if part.casefold() in _MUTABLE:
            raise UpdateError("Personal or mutable files must not be shipped")
    if platform == "macos-arm64":
        if parts[0] != "Contents" or len(parts) < 2:
            raise UpdateError("Update attempted to write outside the app bundle")
    elif parts[0] not in {"_internal", "LayeredHuman.exe", "AnatomyExplorer.exe", "LICENSE.txt", "THIRD_PARTY_LICENSES.md"}:
        raise UpdateError("Update attempted to write outside the application")
    if platform != "macos-arm64" and parts[0] != "_internal" and len(parts) != 1:
        raise UpdateError("Invalid application file")
    return value


def validate_manifest(data):
    if (not isinstance(data, dict) or type(data.get("schema")) is not int or data["schema"] != 1 or
            data.get("platform") not in ("windows-x64", "macos-arm64") or
            type(data.get("launcher")) is not int or data["launcher"] != 1):
        raise UpdateError("This update needs a newer installer")
    version_tuple(data.get("version"))
    channel = manifest_channel(data)
    if not isinstance(channel, str) or channel not in CHANNELS:
        raise UpdateError("Unsupported update channel")
    tag = data.get("release_tag")
    if channel == "experimental" or tag is not None:
        if release_version(tag, channel) != data["version"]:
            raise UpdateError("Update channel, release tag and version differ")
    elif version_tuple(data["version"])[1] == 90:
        raise UpdateError("Preview metadata is required for experimental versions")
    files, blobs, packs = data.get("files"), data.get("blobs"), data.get("packs")
    if not isinstance(files, list) or not 1 <= len(files) <= MAX_FILES or not isinstance(blobs, dict) or not isinstance(packs, dict):
        raise UpdateError("Invalid update manifest")
    if len(blobs) > 100000 or len(packs) > MAX_PACKS:
        raise UpdateError("Update manifest is too large")
    for name, size in packs.items():
        if not isinstance(name, str) or not PACK_RE.fullmatch(name) or type(size) is not int or not 0 < size <= PACK_SIZE + CHUNK_SIZE:
            raise UpdateError("Invalid update pack")
    for digest, b in blobs.items():
        if not isinstance(digest, str) or not HASH_RE.fullmatch(digest) or not isinstance(b, dict):
            raise UpdateError("Invalid chunk digest")
        if not isinstance(b.get("pack"), str) or b["pack"] not in packs or any(type(b.get(k)) is not int for k in ("offset", "size", "raw_size")):
            raise UpdateError("Invalid chunk location")
        if not 0 < b["raw_size"] <= CHUNK_SIZE or not 0 < b["size"] <= MAX_PACKED_CHUNK or b["offset"] < 0 or b["offset"] + b["size"] > packs[b["pack"]]:
            raise UpdateError("Invalid chunk bounds")
    # Track each parent once. Bound the implied directory tree as well as the
    # leaves, before creating any directories or allocating a stage inventory.
    mac = data["platform"] == "macos-arm64"
    names, directories = set(), set()

    def add_path(value):
        name = safe_path(value, data["platform"]).casefold()
        if mac:
            name = unicodedata.normalize("NFC", name)
        if name in names or name in directories:
            raise UpdateError("Invalid or duplicate update file")
        names.add(name)
        parent = posixpath.dirname(name)
        while parent and parent not in directories:
            if parent in names:
                raise UpdateError("Conflicting file paths")
            directories.add(parent)
            parent = posixpath.dirname(parent)
        if len(names) + len(directories) + 2 + int(mac) > MAX_STAGE_ENTRIES:
            raise UpdateError("Update inventory exceeds its entry limit")

    total = packed_total = 0
    for entry in files:
        if not isinstance(entry, dict):
            raise UpdateError("Invalid file entry")
        add_path(entry.get("path"))
        if type(entry.get("size")) is not int or not 0 <= entry["size"] <= MAX_TOTAL - total or not isinstance(entry.get("sha256"), str) or not HASH_RE.fullmatch(entry["sha256"]):
            raise UpdateError("Invalid or oversized update file")
        if type(entry.get("mode", 0o644)) is not int or entry.get("mode", 0o644) not in {0o644, 0o755}:
            raise UpdateError("Invalid file permissions")
        chunks = entry.get("chunks")
        if not isinstance(chunks, list) or len(chunks) != (entry["size"] + CHUNK_SIZE - 1) // CHUNK_SIZE:
            raise UpdateError("Invalid file chunks")
        remaining = entry["size"]
        for digest in chunks:
            if not isinstance(digest, str) or digest not in blobs:
                raise UpdateError("Missing update chunk")
            blob = blobs[digest]
            if blob["raw_size"] != min(CHUNK_SIZE, remaining):
                raise UpdateError("Invalid file chunks")
            remaining -= blob["raw_size"]
            packed_total += blob["size"]
        if packed_total > MAX_TRANSFER:
            raise UpdateError("Compressed update exceeds its transfer limit")
        total += entry["size"]
    required = {"contents/macos/anatomyexplorer", "contents/resources/version"} if data["platform"] == "macos-arm64" else {"anatomyexplorer.exe", "_internal/version"}
    if not required.issubset(names):
        raise UpdateError("Incomplete or oversized application")
    links = data.get("symlinks", [])
    if not isinstance(links, list) or len(links) > MAX_FILES or (links and not mac):
        raise UpdateError("Invalid bundle symlinks")
    for link in links:
        if not isinstance(link, dict):
            raise UpdateError("Invalid symlink")
        add_path(link.get("path"))
        name = link["path"]
        target = link.get("target")
        if not isinstance(target, str) or not target or len(target) > 220 or target.startswith("/") or _INVALID_PATH.search(target):
            raise UpdateError("Invalid symlink target")
        resolved = posixpath.normpath(posixpath.join(posixpath.dirname(name), target))
        safe_path(resolved, data["platform"])
    return data


def _lstat(path):
    try:
        return path.lstat()
    except FileNotFoundError:
        return None


def is_link(info):
    """Include Windows junctions and other reparse points, even dangling ones."""
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def _check_directory(path):
    info = _lstat(path)
    if info is not None and (is_link(info) or not stat.S_ISDIR(info.st_mode)):
        raise UpdateError("Unsafe update storage directory")


def read_update_file(path, limit):
    """Only read regular files. Bound the actual read even if a file grows."""
    info = path.lstat()
    if is_link(info) or not stat.S_ISREG(info.st_mode):
        raise UpdateError("Unsafe update metadata file")
    if info.st_size > limit:
        raise UpdateError("Update metadata file too large")
    with path.open("rb") as source:
        raw = source.read(info.st_size + 1)
    if len(raw) != info.st_size:
        raise UpdateError("Update metadata file changed while reading")
    return raw


def read_update_json(path, limit):
    return _update_json(read_update_file(path, limit))


def manifest_identity(manifest):
    # Keep the exact protocol-1 serialization used by immutable launchers.
    try:
        raw = json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    except (TypeError, ValueError, RecursionError) as exc:
        raise UpdateError("Invalid update metadata JSON") from exc
    if len(raw) > MAX_MANIFEST:
        raise UpdateError("Manifest too large")
    return manifest["version"] + "-" + sha(raw)[:16]


@contextlib.contextmanager
def _atomic_output(path):
    """A fresh sibling avoids truncating any existing link or abandoned part."""
    tmp = path.with_name(uuid.uuid4().hex + ".tmp")
    output = tmp.open("xb")
    try:
        with output:
            yield output
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with _atomic_output(path) as f:
        f.write(json.dumps(value, separators=(",", ":"), sort_keys=True).encode())
        f.flush()
        os.fsync(f.fileno())


def manifest_path(root):
    root = Path(root)
    return root.parent / MAC_MANIFEST if root.suffix == ".app" else root / MANIFEST


def manifest_names(platform):
    """Prefer the public name, accepting immutable protocol-1 feeds as well."""
    return ((PUBLIC_MAC_MANIFEST, MAC_MANIFEST) if platform == "macos-arm64"
            else (PUBLIC_MANIFEST, MANIFEST))


def installed_manifest_path(root):
    root = Path(root)
    directory = root.parent if root.suffix == ".app" else root
    names = manifest_names("macos-arm64" if root.suffix == ".app" else "windows-x64")
    return next((directory / name for name in names if _lstat(directory / name) is not None), manifest_path(root))


def legacy_manifest(manifest):
    """Old Windows validators allow only the original root executable name.

    Both binaries have identical bytes. The legacy feed omits the public alias;
    unchanged packs and hashes still let old launchers stage the complete app.
    """
    if manifest["platform"] != "windows-x64":
        return manifest
    return {**manifest, "files": [entry for entry in manifest["files"] if entry["path"] != "LayeredHuman.exe"]}


def write_manifests(root, manifest):
    root = Path(root)
    directory = root.parent if root.suffix == ".app" else root
    public, legacy = manifest_names(manifest["platform"])
    atomic_json(directory / public, manifest)
    atomic_json(directory / legacy, legacy_manifest(manifest))


def _check_private_sidecars(folder, manifest, *, staged):
    # Check newly written manifests before publishing a pointer. At activation
    # read_manifest has already checked the preferred sidecar. Old immutable
    # launchers write only the legacy one and still rely on it for rollback.
    public, legacy = manifest_names(manifest["platform"])
    if staged:
        if validate_manifest(read_update_json(folder / public, MAX_MANIFEST)) != manifest:
            raise UpdateError("Stored manifest differs from the prepared version")
    elif _lstat(folder / public) is None:
        return
    if validate_manifest(read_update_json(folder / legacy, MAX_MANIFEST)) != legacy_manifest(manifest):
        raise UpdateError("Stored manifest differs from the prepared version")


def application_executable(root, mac=False):
    root = Path(root)
    directory = root / "Contents/MacOS" if mac else root
    public, legacy = ("LayeredHuman", "AnatomyExplorer") if mac else ("LayeredHuman.exe", "AnatomyExplorer.exe")
    return directory / public if (directory / public).is_file() else directory / legacy


def _original_mac(root):
    return root.suffix == ".app" and not ID_RE.fullmatch(root.parent.name.removesuffix(".staging"))


def read_manifest(root):
    root = Path(root)
    if _original_mac(root):
        # Initial DMG install: inventory signed bytes locally, with no extra file
        # inserted into the signed bundle (that would break its resource seal).
        return local_inventory(root)
    return validate_manifest(read_update_json(installed_manifest_path(root), MAX_MANIFEST))


def set_staged_mode(path, mode):
    """Apply staging permissions without changing a shared live-version inode."""
    info = path.lstat()
    if is_link(info) or not stat.S_ISREG(info.st_mode):
        raise UpdateError("Unsafe staged file")
    if info.st_mode & 0o777 == mode:
        return
    if info.st_nlink > 1:
        # A resumed stage can contain hardlinks from an earlier prepare.
        with _atomic_output(path) as output, path.open("rb") as source:
            shutil.copyfileobj(source, output, CHUNK_SIZE)
    os.chmod(path, mode)


def installed_metadata(root):
    """Cheap display/channel identity; never a substitute for integrity checks.

    Original signed Mac bundles have VERSION/channel metadata, no external
    manifest. Version/channel reads must not inventory gigabytes; verify still checks the staged update.
    """
    root = Path(root)
    if not _original_mac(root):
        manifest = read_manifest(root)
        return {key: manifest[key] for key in ("version", "channel", "release_tag") if key in manifest}
    resources = root / "Contents/Resources"
    version = read_update_file(resources / "VERSION", MAX_VERSION).decode().strip()
    version_tuple(version)
    result = {"version": version, "channel": "stable"}
    channel_path = resources / "UPDATE_CHANNEL.json"
    if _lstat(channel_path) is not None:
        info = read_update_json(channel_path, MAX_EMBEDDED_CHANNEL)
        if not isinstance(info, dict) or release_version(info.get("release_tag"), info.get("channel")) != version:
            raise UpdateError("Installed channel metadata differs")
        result.update(channel=info["channel"], release_tag=info["release_tag"])
    return result


def local_inventory(root):
    """Local baseline only. Remote manifests always pass the full protocol validator."""
    files, total, visited = [], 0, 0
    metadata = installed_metadata(root)
    for directory, dirs, names in os.walk(root, followlinks=False, onerror=_walk_error):
        visited += len(dirs) + len(names)
        if visited > MAX_STAGE_ENTRIES:
            raise UpdateError("Local application inventory exceeds its entry limit")
        dirs[:] = [d for d in dirs if not is_link((Path(directory) / d).lstat())]
        for name in names:
            p = Path(directory) / name
            if p.is_symlink():
                continue
            info = p.lstat()
            total += info.st_size
            if is_link(info) or not stat.S_ISREG(info.st_mode) or len(files) >= MAX_FILES or total > MAX_TOTAL:
                raise UpdateError("Invalid or oversized local application inventory")
            files.append({"path": p.relative_to(root).as_posix(), "size": info.st_size, "sha256": file_sha(p)})
    return {"schema": 1, "platform": "macos-arm64", "files": files, **metadata}


def _walk_error(error):
    raise error


@contextlib.contextmanager
def lock(path):
    """Nonblocking cross-process lock. Windows releases it after a crash as well."""
    _check_directory(path.parent)
    path.parent.mkdir(parents=True, exist_ok=True)
    info = _lstat(path)
    if info is not None and (is_link(info) or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1):
        raise UpdateError("Unsafe update lock file")
    f = open(path, "a+b")
    try:
        if os.name == "nt":
            import msvcrt
            if f.tell() == 0:
                f.write(b"0")
                f.flush()
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        f.close()
        raise UpdateError("Another Layered Human operation is still running") from exc
    try:
        yield
    finally:
        f.close()


def trusted_url(url):
    try:
        if not isinstance(url, str) or "#" in url or re.search(r"[\x00-\x20\x7f\\]", url):
            raise ValueError("origin")
        u = urlsplit(url)
        if u.scheme != "https" or u.netloc.lower() not in {u.hostname, f"{u.hostname}:443"}:
            raise ValueError("origin")
    except ValueError as exc:
        raise UpdateError("Untrusted update download location") from exc
    if u.hostname not in {
        "api.github.com", "github.com", "release-assets.githubusercontent.com", "objects.githubusercontent.com",
        "github-releases.githubusercontent.com",
    }:
        raise UpdateError("Untrusted update download location")
    return url


class _BoundedRedirect(urllib.request.HTTPRedirectHandler):
    def http_error_302(self, req, fp, code, msg, headers):
        # urllib normally drains the whole redirect body with read(). Only
        # Location matters here, and urllib opens a new connection per hop.
        fp.close()
        return super().http_error_302(req, io.BytesIO(), code, msg, headers)

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


class SafeRedirect(_BoundedRedirect):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        trusted_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _read_response(response, limit, expected_range):
    headers = response.headers
    if hasattr(headers, "get_all"):
        for key in ("Content-Length", "Content-Range", "Content-Encoding"):
            if len(headers.get_all(key, [])) > 1:
                raise UpdateError("Ambiguous update response headers")
    if headers.get("Content-Encoding", "identity").lower() != "identity":
        raise UpdateError("Unexpected update response encoding")
    if expected_range is None:
        if response.status != 200:
            raise UpdateError("Unexpected update metadata response status")
    elif response.status != 206 or headers.get("Content-Range") != expected_range:
        raise UpdateError("Server does not support incremental downloads; the installed app is unchanged")
    length = headers.get("Content-Length")
    if length is not None:
        if (not re.fullmatch(r"[0-9]{1,16}", length) or int(length) > limit or
                (expected_range is not None and int(length) != limit)):
            raise UpdateError("Unexpected update response length")
    data = response.read(limit + 1)
    if len(data) > limit:
        raise UpdateError("Update response exceeds its expected size")
    if length is not None and len(data) != int(length):
        raise UpdateError("Interrupted update download; retry to resume")
    return data


class _RangeSource:
    def _reset_release(self):
        self.urls = {}
        self.pack_sizes = {}
        self._ranges = set()

    def _bind_packs(self, manifest, urls):
        self.urls = urls
        self.pack_sizes = dict(manifest["packs"])
        self._ranges = {(b["pack"], b["offset"], b["size"]) for b in manifest["blobs"].values()}

    def chunk(self, blob, total):
        if (not isinstance(blob, dict) or not isinstance(blob.get("pack"), str) or
                type(total) is not int or self.pack_sizes.get(blob["pack"]) != total or
                any(type(blob.get(key)) is not int for key in ("offset", "size")) or
                (blob["pack"], blob["offset"], blob["size"]) not in self._ranges):
            raise UpdateError("Invalid update chunk request")
        start, length = blob["offset"], blob["size"]
        end = start + length - 1
        raw = self.read(self.urls[blob["pack"]], length, {"Range": f"bytes={start}-{end}"},
                        f"bytes {start}-{end}/{total}")
        if len(raw) != length:
            raise UpdateError("Interrupted update download; retry to resume")
        return raw


class GitHubSource(_RangeSource):
    def __init__(self, platform=None, channel="stable"):
        if not isinstance(channel, str) or channel not in CHANNELS:
            raise UpdateError("Unsupported update channel")
        from .tls import https_context
        self.opener = urllib.request.build_opener(
            SafeRedirect(), urllib.request.HTTPSHandler(context=https_context()))
        self._reset_release()
        self.platform = platform or ("macos-arm64" if sys.platform == "darwin" else "windows-x64")
        self.channel = channel

    def read(self, url, limit, headers=None, expected_range=None):
        if type(limit) is not int or not 0 < limit <= MAX_MANIFEST:
            raise UpdateError("Invalid update response size limit")
        req = urllib.request.Request(trusted_url(url), headers={
            "User-Agent": "LayeredHuman-Updater/1", "Accept-Encoding": "identity", **(headers or {})})
        # Diagnostic API credentials must never follow a redirect to asset hosts.
        authorization = req.get_header("Authorization")
        if authorization:
            req.remove_header("Authorization")
            req.add_unredirected_header("Authorization", authorization)
        with self.opener.open(req, timeout=30) as response:
            trusted_url(response.url)
            return _read_response(response, limit, expected_range)

    def _reset_release(self):
        super()._reset_release()
        self.manifest_name = self.release_prefix = None

    def latest(self):
        self._reset_release()
        if self.channel == "stable":
            release = _update_json(self.read(API, 2 * 1024 * 1024))
            if not isinstance(release, dict) or release.get("draft") or release.get("prerelease"):
                raise UpdateError("Stable updates require a published stable release")
        else:
            releases = _update_json(self.read(RELEASES_API, 8 * 1024 * 1024))
            if not isinstance(releases, list):
                raise UpdateError("Invalid experimental release list")
            names = manifest_names(self.platform)
            candidates = []
            for item in releases:
                if not isinstance(item, dict) or item.get("draft") or item.get("prerelease") is not True:
                    continue
                try:
                    version = release_version(item.get("tag_name"), "experimental")
                except UpdateError:
                    continue  # unrelated prereleases are never experimental feeds
                if isinstance(item.get("assets"), list) and any(a.get("name") in names for a in item["assets"] if isinstance(a, dict)):
                    candidates.append((version_tuple(version), item))
            if not candidates:
                return None
            release = max(candidates, key=lambda candidate: candidate[0])[1]
        return self.from_release(release)

    def from_release(self, release):
        self._reset_release()
        if (not isinstance(release, dict) or release.get("draft") or
                type(release.get("prerelease", False)) is not bool or
                release.get("prerelease", False) != (self.channel == "experimental")):
            raise UpdateError("Release publication status differs from update channel")
        assets = {}
        if not isinstance(release.get("assets", []), list):
            raise UpdateError("Invalid release assets")
        for asset in release.get("assets", []):
            if not isinstance(asset, dict) or not isinstance(asset.get("name"), str) or asset["name"] in assets:
                raise UpdateError("Invalid or duplicate release asset")
            assets[asset["name"]] = asset
        name = next((name for name in manifest_names(self.platform) if name in assets), None)
        if name is None:
            return None  # Older release or Mac-only release. No installer fallback download.
        asset = assets[name]
        tag = release.get("tag_name", "")
        version = release_version(tag, self.channel)
        prefixes = [f"https://github.com/{repo}/releases/download/{tag}/" for repo in TRUSTED_REPOS]
        prefix = next((prefix for prefix in prefixes if asset.get("browser_download_url") == prefix + name), None)
        if prefix is None:
            raise UpdateError("Manifest is not from the trusted repository release")
        digest = asset.get("digest", "")
        if not isinstance(digest, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
            raise UpdateError("GitHub did not provide a manifest integrity digest")
        if type(asset.get("size")) is not int or not 0 < asset["size"] <= MAX_MANIFEST:
            raise UpdateError("Invalid release manifest size")
        raw = self.read(asset["browser_download_url"], asset["size"])
        if sha(raw) != digest[7:] or len(raw) != asset.get("size"):
            raise UpdateError("Release manifest integrity check failed")
        manifest = validate_manifest(_update_json(raw))
        if (manifest["version"] != version or manifest["platform"] != self.platform or
                manifest_channel(manifest) != self.channel or
                (manifest.get("release_tag") is not None and manifest["release_tag"] != tag)):
            raise UpdateError("Release, manifest or update channel differs")
        for name, size in manifest["packs"].items():
            a = assets.get(name, {})
            if type(a.get("size")) is not int or a["size"] != size or a.get("browser_download_url") != prefix + name:
                raise UpdateError("Missing or untrusted release pack")
        self._bind_packs(manifest, {name: prefix + name for name in manifest["packs"]})
        self.manifest_name, self.release_prefix = asset["name"], prefix
        return manifest


def cloudflare_url(url):
    """Only canonical updater routes on the compiled-in HTTPS origin are read."""
    try:
        if not isinstance(url, str):
            raise ValueError("origin")
        parsed = urlsplit(url)
        if (parsed.scheme != "https" or parsed.hostname != "downloads.layeredhuman.com" or
                parsed.netloc.lower() not in {"downloads.layeredhuman.com", "downloads.layeredhuman.com:443"} or
                parsed.port not in (None, 443) or parsed.username is not None or
                parsed.password is not None or parsed.query or parsed.fragment or
                "?" in url or "#" in url or any(ord(char) <= 32 or ord(char) == 127 for char in url)):
            raise ValueError("origin")
        path = parsed.path
        if re.fullmatch(r"/updates/channels/(stable|experimental)\.json", path):
            return url
        if re.fullmatch(r"/updates/packs/[0-9a-f]{64}\.bin", path):
            return url
        match = re.fullmatch(r"/updates/releases/([^/]+)/(windows-x64|macos-arm64)/[0-9a-f]{64}\.json", path)
        if match:
            tag = match[1]
            release_version(tag, "experimental" if "-preview." in tag else "stable")
            return url
    except (TypeError, ValueError) as exc:
        raise UpdateError("Untrusted Cloudflare update download location") from exc
    raise UpdateError("Untrusted Cloudflare update download location")


class CloudflareRedirect(_BoundedRedirect):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        cloudflare_url(newurl)
        # A content-addressed request must keep its identity at every hop. There
        # is no CDN-host exception or metadata-supplied redirect destination.
        if urlsplit(newurl).path != urlsplit(req.full_url).path:
            raise UpdateError("Cloudflare update redirect changed the requested path")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _update_json(raw):
    def invalid_number(value):
        raise UpdateError("Invalid update metadata number")

    def unique_fields(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise UpdateError("Duplicate update metadata field")
            value[key] = item
        return value

    try:
        return json.loads(raw, object_pairs_hook=unique_fields, parse_constant=invalid_number)
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise UpdateError("Invalid update metadata JSON") from exc


def _object_descriptor(value, maximum):
    if (not isinstance(value, dict) or set(value) != {"sha256", "size"} or
            not isinstance(value["sha256"], str) or not HASH_RE.fullmatch(value["sha256"]) or
            type(value["size"]) is not int or not 0 < value["size"] <= maximum):
        raise UpdateError("Invalid content-addressed update object")
    return value


class CloudflareSource(_RangeSource):
    """Protocol-1 payloads discovered only through the fixed Cloudflare channel.

    Catalog and manifest bytes are authenticated by hashes obtained over verified
    HTTPS. Pack URLs are derived from catalog hashes; only bounded byte ranges
    are fetched and the existing manifest's raw chunk hashes verify their bytes.
    """
    def __init__(self, platform=None, channel="stable"):
        if not isinstance(channel, str) or channel not in CHANNELS:
            raise UpdateError("Unsupported update channel")
        self.platform = platform or ("macos-arm64" if sys.platform == "darwin" else "windows-x64")
        if self.platform not in ("windows-x64", "macos-arm64"):
            raise UpdateError("Unsupported update platform")
        from .tls import https_context
        self.opener = urllib.request.build_opener(
            CloudflareRedirect(), urllib.request.HTTPSHandler(context=https_context()))
        self.channel = channel
        self.channel_url = f"{CLOUDFLARE_ORIGIN}/updates/channels/{channel}.json"
        self._reset_release()

    def _reset_release(self):
        super()._reset_release()
        self.catalog_url = self.manifest_url = None
        self.manifest_digest = self.manifest_size = None

    def read(self, url, limit, headers=None, expected_range=None):
        if type(limit) is not int or not 0 < limit <= MAX_MANIFEST:
            raise UpdateError("Invalid update response size limit")
        req = urllib.request.Request(cloudflare_url(url), headers={
            "User-Agent": "LayeredHuman-Updater/1", "Accept-Encoding": "identity", **(headers or {})})
        with self.opener.open(req, timeout=30) as response:
            cloudflare_url(response.url)
            if urlsplit(response.url).path != urlsplit(url).path:
                raise UpdateError("Cloudflare update response changed the requested path")
            return _read_response(response, limit, expected_range)

    def latest(self):
        self._reset_release()
        return self.from_channel(_update_json(self.read(self.channel_url, MAX_CHANNEL)))

    def from_channel(self, channel):
        """Resolve a live or pinned channel through the same catalog and pack checks."""
        self._reset_release()
        if (not isinstance(channel, dict) or type(channel.get("schema")) is not int or
                channel["schema"] != 1 or channel.get("channel") != self.channel or
                not isinstance(channel.get("platforms"), dict)):
            raise UpdateError("Invalid Cloudflare update channel")
        if not channel["platforms"]:
            if set(channel) != {"schema", "channel", "platforms"}:
                raise UpdateError("Invalid empty Cloudflare update channel")
            return None
        if set(channel) != {"schema", "channel", "release_tag", "version", "platforms"}:
            raise UpdateError("Invalid Cloudflare update channel fields")
        tag, version = channel["release_tag"], channel["version"]
        if release_version(tag, self.channel) != version:
            raise UpdateError("Update channel, release tag and version differ")
        for platform, descriptor in channel["platforms"].items():
            if platform not in {"windows-x64", "macos-arm64"}:
                raise UpdateError("Unsupported update platform")
            _object_descriptor(descriptor, MAX_CATALOG)
        selected = channel["platforms"].get(self.platform)
        if selected is None:
            return None
        prefix = f"{CLOUDFLARE_ORIGIN}/updates/releases/{tag}/{self.platform}/"
        self.catalog_url = prefix + selected["sha256"] + ".json"
        raw = self.read(self.catalog_url, selected["size"])
        if len(raw) != selected["size"] or sha(raw) != selected["sha256"]:
            raise UpdateError("Release catalog integrity check failed")
        catalog = _update_json(raw)
        if (not isinstance(catalog, dict) or set(catalog) != {
                "schema", "channel", "platform", "release_tag", "version", "manifest", "packs"} or
                type(catalog.get("schema")) is not int or catalog["schema"] != 1 or
                catalog["channel"] != self.channel or catalog["platform"] != self.platform or
                catalog["release_tag"] != tag or catalog["version"] != version or
                not isinstance(catalog["packs"], dict) or len(catalog["packs"]) > MAX_PACKS):
            raise UpdateError("Release catalog identity or fields differ")
        descriptor = _object_descriptor(catalog["manifest"], MAX_MANIFEST)
        for name, pack in catalog["packs"].items():
            if not PACK_RE.fullmatch(name):
                raise UpdateError("Invalid catalog pack name")
            _object_descriptor(pack, PACK_SIZE + CHUNK_SIZE)
        self.manifest_url = prefix + descriptor["sha256"] + ".json"
        raw = self.read(self.manifest_url, descriptor["size"])
        if len(raw) != descriptor["size"] or sha(raw) != descriptor["sha256"]:
            raise UpdateError("Release manifest integrity check failed")
        manifest = validate_manifest(_update_json(raw))
        if (manifest["version"] != version or manifest["platform"] != self.platform or
                manifest_channel(manifest) != self.channel or manifest.get("release_tag") != tag):
            raise UpdateError("Release, manifest or update channel differs")
        if manifest["packs"] != {name: pack["size"] for name, pack in catalog["packs"].items()}:
            raise UpdateError("Release catalog and manifest packs differ")
        self._bind_packs(manifest, {name: f"{CLOUDFLARE_ORIGIN}/updates/packs/{pack['sha256']}.bin"
                                    for name, pack in catalog["packs"].items()})
        self.manifest_digest, self.manifest_size = descriptor["sha256"], descriptor["size"]
        return manifest


def unpack_chunk(raw, size, digest):
    if type(size) is not int or not 0 < size <= CHUNK_SIZE or not 0 < len(raw) <= MAX_PACKED_CHUNK:
        raise UpdateError("Invalid chunk bounds")
    try:
        dec = zlib.decompressobj(31)  # gzip, bounded output; reject bombs/trailing data
        data = dec.decompress(raw, size + 1)
        if len(data) != size or not dec.eof or dec.unused_data or dec.unconsumed_tail or sha(data) != digest:
            raise UpdateError("Downloaded chunk failed integrity verification")
        return data
    except zlib.error as exc:
        raise UpdateError("Corrupt compressed update chunk") from exc


def _reusable_block(prior_file, index, path, size, digest):
    if prior_file:
        prior_file.seek(index * CHUNK_SIZE)
        block = prior_file.read(size)
        if len(block) == size and sha(block) == digest:
            return block
        del block
    info = _lstat(path)
    if info is not None:
        if is_link(info) or not stat.S_ISREG(info.st_mode):
            raise UpdateError("Unsafe update chunk cache entry")
        if info.st_size == size:
            block = read_update_file(path, size)
            if sha(block) == digest:
                return block
    return None


def _resume_credit(stage, cache, manifest, shortage):
    """Count only verified bytes already present in an inventoried stage/cache.

    The original estimate budgets a new file and a raw cache copy per byte.
    Stop as soon as the shortfall is covered. A normal roomy update never
    needs this extra scan. Assembly and final verification still check bytes.
    """
    credit = 0
    for entry in manifest["files"]:
        path = stage / entry["path"]
        info = _lstat(path)
        if (info is not None and stat.S_ISREG(info.st_mode) and not is_link(info) and
                info.st_size == entry["size"] and file_sha(path) == entry["sha256"]):
            credit += 2 * entry["size"]
            if (manifest["platform"] == "macos-arm64" and info.st_nlink > 1 and
                    info.st_mode & 0o777 != entry.get("mode", 0o644)):
                credit -= entry["size"]  # set_staged_mode needs a private copy
        else:
            for digest in entry["chunks"]:
                size = manifest["blobs"][digest]["raw_size"]
                if _reusable_block(None, 0, cache / digest, size, digest) is not None:
                    credit += size
        if credit >= shortage:
            break
    return credit


def _clean_chunk_cache(cache):
    """Best effort. Never descend into a tree or delete unrelated files."""
    with contextlib.suppress(OSError, UpdateError):
        _check_directory(cache)
        with os.scandir(cache) as entries:
            for index, entry in enumerate(entries):
                if index >= MAX_STAGE_ENTRIES:
                    return
                if not re.fullmatch(r"[0-9a-f]{64}(?:\.part)?|[0-9a-f]{32}\.tmp", entry.name):
                    continue
                info = entry.stat(follow_symlinks=False)
                if stat.S_ISREG(info.st_mode) and not is_link(info):
                    os.unlink(entry.path)
        cache.rmdir()


def check_private_inventory(root, manifest, prune=False, allow_runtime_cache=False, *, bundle_only=False):
    """Bounded inventory for a private stage/version, never the running app.

    Resumed stages may contain abandoned temporary files. Remove only regular
    extras inside this private directory; never follow a symlink or junction.
    Existing completed versions may have Python's ordinary runtime bytecode.
    """
    root = Path(root)
    mac = manifest["platform"] == "macos-arm64"
    directory = root.parent if mac and not bundle_only else root
    _check_directory(directory)
    _check_directory(root)
    prefix = root.name + "/" if directory != root else ""
    expected_files = {prefix + entry["path"] for entry in manifest["files"]}
    if not bundle_only:
        expected_files.update(manifest_names(manifest["platform"]))
    expected_links = {prefix + entry["path"] for entry in manifest.get("symlinks", [])}
    expected_dirs = set()
    for name in expected_files | expected_links:
        parent = posixpath.dirname(name)
        while parent and parent not in expected_dirs:
            expected_dirs.add(parent)
            if len(expected_dirs) > MAX_STAGE_ENTRIES:
                raise UpdateError("Private update inventory exceeds its entry limit")
            parent = posixpath.dirname(parent)
    stack, extras, visited = [(directory, "")], [], 0
    while stack:
        current, prefix = stack.pop()
        with os.scandir(current) as entries:
            for entry in entries:
                visited += 1
                if visited > MAX_STAGE_ENTRIES:
                    raise UpdateError("Private update inventory exceeds its entry limit")
                name = prefix + entry.name
                info = entry.stat(follow_symlinks=False)
                if is_link(info):
                    if name not in expected_links or not entry.is_symlink():
                        raise UpdateError("Unexpected link in private update inventory")
                    continue
                is_dir = stat.S_ISDIR(info.st_mode)
                runtime_cache = False
                if allow_runtime_cache and "/__pycache__" in name:
                    parent = name.split("/__pycache__", 1)[0]
                    runtime_cache = (parent in expected_dirs and
                                     (is_dir and name == parent + "/__pycache__" or
                                      not is_dir and name.startswith(parent + "/__pycache__/") and
                                      name.count("/") == parent.count("/") + 2 and name.endswith(".pyc")))
                expected = name in (expected_dirs if is_dir else expected_files) or runtime_cache
                if not expected:
                    if not prune:
                        raise UpdateError("Unexpected file in private update inventory")
                    extras.append((Path(entry.path), is_dir))
                    if len(extras) > MAX_STAGE_PRUNE:
                        raise UpdateError("Private update inventory has too many unexpected entries")
                if is_dir:
                    stack.append((entry.path, name + "/"))
                elif not stat.S_ISREG(info.st_mode):
                    raise UpdateError("Unexpected special file in private update inventory")
    # Walk completely before removing entries, and remove deepest paths first.
    for path, is_dir in reversed(extras):
        if is_dir:
            path.rmdir()
        else:
            path.unlink()


class UpdateStore:
    def __init__(self, base, store):
        _check_directory(Path(store))
        self.base, self.root = Path(base).resolve(), Path(store).resolve()
        self.versions = self.root / "versions"
        self.state_file = self.root / "state.json"
        self.mac = self.base.suffix == ".app"

    def _read_state(self):
        """A missing state is a first launch. Unreadable state cannot authorize cleanup."""
        _check_directory(self.root)
        try:
            state = read_update_json(self.state_file, MAX_STATE)
        except FileNotFoundError:
            return {}
        if (not isinstance(state, dict) or state.get("channel", "stable") not in ("stable", "experimental") or
                type(state.get("channel_generation", 0)) is not int or state.get("channel_generation", 0) < 0 or
                any(type(state.get(k, False)) is not bool for k in ("trial", "rollback_requested", "return_to_stable"))):
            raise UpdateError("Invalid update state")
        for key in ("current", "previous", "pending", "failed", "stable_anchor"):
            ident = state.get(key)
            if ident is not None and (not isinstance(ident, str) or len(ident) > MAX_VERSION + 17 or not ID_RE.fullmatch(ident)):
                raise UpdateError("Invalid update version identifier")
        return state

    def state(self):
        try:
            return self._read_state()
        except (OSError, ValueError, UpdateError):
            return {}  # A damaged preference file must not block the original app.

    def policy(self):
        state = self.state()
        return state.get("channel", "stable"), state.get("channel_generation", 0)

    def set_channel(self, channel):
        """Per-install opt-in; changing policy cancels even an in-flight download.

        Stable return uses protocol-1 rollback, so old immutable launchers can
        activate a lower numeric stable version without replacing the base app.
        """
        if not isinstance(channel, str) or channel not in CHANNELS:
            raise UpdateError("Unsupported update channel")
        with lock(self.root / "state.lock"):
            state = self._read_state()
            if state.get("channel", "stable") == channel:
                return state
            active_channel = manifest_channel(installed_metadata(self.path(state.get("current"))))
            if channel == "experimental":
                if active_channel == "stable":
                    state["stable_anchor"] = state.get("current")
                elif "stable_anchor" not in state and manifest_channel(installed_metadata(self.base)) != "experimental":
                    raise UpdateError("A retained stable version is needed before enabling previews")
                if state.pop("return_to_stable", False):
                    state.pop("rollback_requested", None)
            elif active_channel == "experimental":
                if "stable_anchor" not in state and manifest_channel(installed_metadata(self.base)) == "experimental":
                    # Fresh separate preview install: its new bootstrap can stage
                    # a lower numeric stable app, rather than rolling to a
                    # nonexistent stable copy. No current process is replaced.
                    state.pop("return_to_stable", None)
                    state.pop("rollback_requested", None)
                elif "stable_anchor" not in state or manifest_channel(installed_metadata(self.path(state["stable_anchor"]))) != "stable":
                    raise UpdateError("The retained stable version is unavailable; the running preview is unchanged")
                else:
                    state.update(previous=state["stable_anchor"], rollback_requested=True, return_to_stable=True)
            state.update(channel=channel, channel_generation=state.get("channel_generation", 0) + 1)
            state.pop("pending", None)
            state.pop("failed", None)
            atomic_json(self.state_file, state)
            return state

    def protect_stable_anchor(self):
        """Pin the anchor BEFORE readiness lets a protocol-1 launcher clean up.

        Old activate() overwrites previous on every preview launch. Pinning it
        here keeps the stable app in the old launcher's own three-entry keep set.
        A failed preview can always roll back to that stable app.
        """
        with lock(self.root / "state.lock"):
            state = self.state()
            if manifest_channel(installed_metadata(self.path(state.get("current")))) != "experimental":
                return
            anchor = state.get("stable_anchor")
            if "stable_anchor" not in state and manifest_channel(installed_metadata(self.base)) == "experimental":
                return  # A fresh preview install has its untouched preview base.
            if "stable_anchor" not in state or manifest_channel(installed_metadata(self.path(anchor))) != "stable":
                raise UpdateError("Preview stable recovery anchor is unavailable")
            if state.get("previous") != anchor:
                state["previous"] = anchor
                atomic_json(self.state_file, state)

    def path(self, ident):
        if ident is None:
            return self.base
        if not isinstance(ident, str) or len(ident) > MAX_VERSION + 17 or not ID_RE.fullmatch(ident):
            raise UpdateError("Unsafe version identifier")
        path = self.versions / ident
        _check_directory(self.root)
        _check_directory(self.versions)
        _check_directory(path)
        # Private staged folder: immutable Mac launchers require the old name.
        if self.mac:
            path = path / LEGACY_MAC_BUNDLE
            _check_directory(path)
        return path

    def active(self):
        return self.path(self.state().get("current"))

    def direct_stable_return(self, installed, target):
        # This path only exists in new preview original installers. Immutable
        # stable protocol-1 launchers use their retained stable anchor instead.
        return (self.policy()[0] == "stable" and manifest_channel(installed) == "experimental" and
                manifest_channel(target) == "stable" and manifest_channel(installed_metadata(self.base)) == "experimental")

    def _private_manifest(self, root):
        folder = root.parent if self.mac else root
        if root != self.path(folder.name):
            raise UpdateError("Unsafe version directory")
        stored = read_manifest(root)
        if manifest_identity(stored) != folder.name:
            raise UpdateError("Stored manifest differs from the prepared version")
        if stored["platform"] != ("macos-arm64" if self.mac else "windows-x64"):
            raise UpdateError("Update platform differs from this installation")
        check_private_inventory(root, stored, allow_runtime_cache=True)
        _check_private_sidecars(folder, stored, staged=False)
        return stored

    def verify(self, root, manifest=None):
        root = Path(root)
        folder = root.parent if self.mac else root
        if folder.parent == self.versions and ID_RE.fullmatch(folder.name):
            stored = self._private_manifest(root)
            if manifest is not None and manifest != stored:
                raise UpdateError("Stored manifest differs from the prepared version")
            manifest = stored
        elif manifest is not None:
            validate_manifest(manifest)
        else:
            manifest = read_manifest(root)
        if manifest["platform"] != ("macos-arm64" if self.mac else "windows-x64"):
            raise UpdateError("Update platform differs from this installation")
        resolved = root.resolve()
        files = manifest["files"]
        # An original Windows install may have lost its public sidecar. The
        # launcher still prefers the public alias. Verify it against the legacy
        # binary's digest if it is absent from the inventory.
        if (not self.mac and root == self.base and (root / "LayeredHuman.exe").is_file() and
                not any(e["path"] == "LayeredHuman.exe" for e in files)):
            legacy = next(e for e in files if e["path"] == "AnatomyExplorer.exe")
            files = [*files, dict(legacy, path="LayeredHuman.exe")]
        for e in files:
            p = root / e["path"]
            info = _lstat(p)
            if (info is None or is_link(info) or not stat.S_ISREG(info.st_mode) or info.st_size != e["size"] or
                    not p.resolve().is_relative_to(resolved) or file_sha(p) != e["sha256"]):
                raise UpdateError(f"Application integrity check failed: {e['path']}")
        version_file = "Contents/Resources/VERSION" if self.mac else "_internal/VERSION"
        if read_update_file(root / version_file, MAX_VERSION).decode().strip() != manifest["version"]:
            raise UpdateError("Installed version metadata differs")
        metadata_path = root / ("Contents/Resources/UPDATE_CHANNEL.json" if self.mac else "_internal/UPDATE_CHANNEL.json")
        if _lstat(metadata_path) is not None:
            metadata = read_update_json(metadata_path, MAX_EMBEDDED_CHANNEL)
            if (not isinstance(metadata, dict) or metadata.get("channel") != manifest_channel(manifest) or
                    metadata.get("release_tag") != manifest.get("release_tag")):
                raise UpdateError("Installed channel metadata differs")
        elif manifest_channel(manifest) == "experimental":
            raise UpdateError("Experimental bundle channel metadata is missing")
        for link in manifest.get("symlinks", []):
            p = root / link["path"]
            try:
                target = p.resolve(strict=True)
            except (OSError, RuntimeError) as exc:
                raise UpdateError("Bundle symlink verification failed") from exc
            if not p.is_symlink() or os.readlink(p) != link["target"] or not target.is_relative_to(resolved):
                raise UpdateError("Bundle symlink verification failed")
        if self.mac and sys.platform == "darwin":
            result = subprocess.run(["/usr/bin/codesign", "--verify", "--deep", "--strict", str(root)], capture_output=True)
            if result.returncode:
                raise UpdateError("macOS bundle signature verification failed")
        return manifest

    def _publish_pending(self, identity, token, current, downloaded, reused):
        with lock(self.root / "state.lock"):
            state = self._read_state()
            if ((state.get("channel", "stable"), state.get("channel_generation", 0)) != token or
                    state.get("rollback_requested") or state.get("current") != current):
                return {"status": "cancelled", "downloaded": downloaded, "reused": reused}
            state["pending"] = identity
            state.pop("failed", None)
            atomic_json(self.state_file, state)
        return {"status": "ready", "version": identity.split("-")[0], "downloaded": downloaded, "reused": reused}

    def prepare(self, manifest, source, progress=lambda message: None, policy_token=None):
        """Resume chunks, reuse verified local files/blocks, then publish a pending pointer.

        No live version is overwritten. Hardlinks are used only for unchanged data
        assets; executable/code/runtime files are copied into each immutable version.
        """
        validate_manifest(manifest)
        expected_platform = "macos-arm64" if self.mac else "windows-x64"
        if manifest["platform"] != expected_platform:
            raise UpdateError("Update platform differs from this installation")
        with lock(self.root / "prepare.lock"):
            state = self._read_state()
            token = state.get("channel", "stable"), state.get("channel_generation", 0)
            if (policy_token is not None and policy_token != token) or manifest_channel(manifest) != token[0]:
                raise UpdateError("Update channel changed; this download cannot activate")
            if getattr(source, "channel", token[0]) != token[0]:
                raise UpdateError("Download source differs from selected update channel")
            current_id = state.get("current")
            current = self.path(current_id)
            installed = installed_metadata(current)
            if state.get("rollback_requested"):
                return {"status": "returning", "downloaded": 0, "reused": 0,
                        "return_to_stable": bool(state.get("return_to_stable"))}
            if (token[0] == "experimental" and "stable_anchor" not in state and
                    manifest_channel(installed_metadata(self.base)) != "experimental"):
                raise UpdateError("Experimental updates require an explicit opt-in and stable recovery anchor")
            if (version_tuple(manifest["version"]) <= version_tuple(installed["version"]) and
                    not self.direct_stable_return(installed, manifest)):
                return {"status": "current", "downloaded": 0, "reused": 0}
            identity = manifest_identity(manifest)
            final = self.path(identity)
            stage_folder = self.versions / (identity + ".staging")
            stage = stage_folder / LEGACY_MAC_BUNDLE if self.mac else stage_folder
            cache = self.root / "chunks"
            total = sum(e["size"] for e in manifest["files"])
            # A previous attempt may have finished publication of the directory
            # but lost the state write. Recheck the exact copy before reusing it.
            if final.exists():
                self.verify(final, manifest)
                result = self._publish_pending(identity, token, current_id, 0, total)
                _clean_chunk_cache(cache)
                return result
            for directory in (cache, stage_folder, stage):
                _check_directory(directory)
            self.versions.mkdir(exist_ok=True)
            cache.mkdir(exist_ok=True)
            # Reserve a full copy plus raw chunks, even without hardlinks.
            # A retry may already have spent much of that space on this stage.
            reserve = 256 * 1024**2
            free = shutil.disk_usage(self.root).free
            shortage = total * 2 + reserve - free
            if shortage > 0 and (free < reserve or not stage.is_dir()):
                raise UpdateError("Not enough disk space to stage and roll back this update")
            downloaded = reused = 0
            stage.mkdir(parents=True, exist_ok=True)
            stage_root, current_root = stage.resolve(), current.resolve()
            try:
                check_private_inventory(stage, manifest, prune=True)
                if shortage > 0 and _resume_credit(stage, cache, manifest, shortage) < shortage:
                    raise UpdateError("Not enough disk space to stage and roll back this update")
                for index, e in enumerate(manifest["files"]):
                    progress(f"Preparing {index + 1}/{len(manifest['files'])}")
                    # Cached and unchanged files can account for the entire
                    # update. Check cancellation even without a source request.
                    if (index % 32 == 0 or e["size"] >= CHUNK_SIZE) and self.policy() != token:
                        return {"status": "cancelled", "downloaded": downloaded, "reused": reused}
                    dest, prior = stage / e["path"], current / e["path"]
                    if not dest.resolve().is_relative_to(stage_root):
                        raise UpdateError("Unsafe staging path")
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    if dest.is_file() and dest.stat().st_size == e["size"] and file_sha(dest) == e["sha256"]:
                        if self.mac:
                            set_staged_mode(dest, e.get("mode", 0o644))
                        reused += e["size"]
                        continue
                    dest.unlink(missing_ok=True)
                    try:
                        prior_info = _lstat(prior)
                    except NotADirectoryError:
                        # An older release can have a file where this one has a directory.
                        prior_info = None
                    usable = (prior_info is not None and stat.S_ISREG(prior_info.st_mode) and
                              not is_link(prior_info) and prior.resolve().is_relative_to(current_root))
                    if usable and prior_info.st_size == e["size"] and file_sha(prior) == e["sha256"]:
                        if e["path"].startswith(("_internal/data/", "_internal/models/", "Contents/Resources/data/", "Contents/Resources/models/")) and (not self.mac or prior.stat().st_mode & 0o777 == e.get("mode", 0o644)):
                            try:
                                os.link(prior, dest)
                            except OSError:
                                shutil.copyfile(prior, dest)
                        else:
                            shutil.copyfile(prior, dest)
                        reused += e["size"]
                        if self.mac:
                            set_staged_mode(dest, e.get("mode", 0o644))
                        continue
                    # Reuse same-offset blocks in an otherwise changed large file.
                    prior_file = open(prior, "rb") if usable else None
                    file_digest = hashlib.sha256()
                    try:
                        with open(dest, "xb") as out:
                            for chunk_index, digest in enumerate(e["chunks"]):
                                b = manifest["blobs"][digest]
                                cp = cache / digest
                                block = _reusable_block(prior_file, chunk_index, cp, b["raw_size"], digest)
                                if block is None:
                                    if self.policy() != token:
                                        return {"status": "cancelled", "downloaded": downloaded, "reused": reused}
                                    packed = source.chunk(b, manifest["packs"][b["pack"]])
                                    if len(packed) != b["size"]:
                                        raise UpdateError("Interrupted update download; retry to resume")
                                    block = unpack_chunk(packed, b["raw_size"], digest)
                                    downloaded += len(packed)
                                    del packed
                                    with _atomic_output(cp) as tmp:
                                        tmp.write(block)
                                else:
                                    reused += len(block)
                                file_digest.update(block)
                                out.write(block)
                                del block
                            out.flush()
                            os.fsync(out.fileno())
                    finally:
                        if prior_file:
                            prior_file.close()
                    # The final verify() still reopens and hashes every staged
                    # file. Avoid an additional full disk pass during assembly.
                    if file_digest.hexdigest() != e["sha256"]:
                        raise UpdateError("Completed file failed integrity verification")
                    if self.mac:
                        set_staged_mode(dest, e.get("mode", 0o644))
                if self.policy() != token:
                    return {"status": "cancelled", "downloaded": downloaded, "reused": reused}
                for link in manifest.get("symlinks", []):
                    p = stage / link["path"]
                    if not p.parent.resolve().is_relative_to(stage_root):
                        raise UpdateError("Unsafe bundle symlink destination")
                    p.parent.mkdir(parents=True, exist_ok=True)
                    if p.is_symlink():
                        p.unlink()
                    if p.exists():
                        raise UpdateError("Bundle symlink conflicts with a file")
                    p.symlink_to(link["target"])
                write_manifests(stage, manifest)
                check_private_inventory(stage, manifest)
                _check_private_sidecars(stage_folder, manifest, staged=True)
                self.verify(stage, manifest)
                os.replace(stage_folder, final.parent if self.mac else final)
                result = self._publish_pending(identity, token, current_id, downloaded, reused)
                # All chunks are recoverable from the staged version once complete.
                _clean_chunk_cache(cache)
                return result
            except (OSError, ValueError, UpdateError):
                # Keep verified blocks and partial files for retry, never activate them.
                raise

    def activate(self):
        """Called under the session lock, before starting any study process."""
        with lock(self.root / "state.lock"):
            state = self.state()
            pending = state.get("pending")
            if pending:
                manifest = self.verify(self.path(pending))
                if manifest_channel(manifest) != state.get("channel", "stable"):
                    state.pop("pending", None)
                    atomic_json(self.state_file, state)
                    return self.active()
                installed = installed_metadata(self.active())
                if (version_tuple(manifest["version"]) <= version_tuple(installed["version"]) and
                        not self.direct_stable_return(installed, manifest)):
                    state.pop("pending", None)
                else:
                    state.update(previous=state.get("current"), current=pending, trial=True)
                    state.pop("pending", None)
                atomic_json(self.state_file, state)
            return self.active()

    def rollback(self):
        with lock(self.root / "state.lock"):
            state = self._read_state()
            if state.get("current") is None:
                return False
            previous = state.get("previous")
            try:
                if previous == state["current"]:
                    raise UpdateError("Invalid rollback target")
                target = self.verify(self.path(previous))
                if state.get("return_to_stable") and manifest_channel(target) != "stable":
                    raise UpdateError("The retained version is not stable")
            except (OSError, ValueError, UpdateError):
                if previous is None:
                    raise
                # A missing or damaged retained copy must not strand a failed
                # trial. Never publish either fallback before verifying it.
                target = self.verify(self.base)
                if state.get("return_to_stable") and manifest_channel(target) != "stable":
                    raise UpdateError("The original version is not stable")
                if state.get("stable_anchor") == previous and manifest_channel(target) == "stable":
                    state["stable_anchor"] = None
                previous = None
            state.update(current=previous, previous=None, failed=state.get("current"), trial=False)
            state.pop("pending", None)
            state.pop("rollback_requested", None)
            state.pop("return_to_stable", None)
            atomic_json(self.state_file, state)
            return True

    def adopt_newer_base(self):
        """Run a reinstalled original app instead of an older update made for the one it replaced.

        Updates are kept per install location, so dragging a newer release over the app leaves state pointing at
        the version it had updated to before, and that older copy kept launching. When the original now has the
        same channel and at least the active version, the updates are set aside and the original runs; a staged
        version newer than it stays pending."""
        with lock(self.root / "state.lock"):
            state = self.state()
            current = state.get("current")
            if current is None or state.get("trial") or state.get("rollback_requested") or state.get("return_to_stable"):
                return False
            base, active = installed_metadata(self.base), installed_metadata(self.path(current))
            if (manifest_channel(base) != manifest_channel(active) or
                    version_tuple(base["version"]) < version_tuple(active["version"])):
                return False
            state.update(current=None, previous=None)
            atomic_json(self.state_file, state)
            return True

    def replaceable_base(self):
        """The version that could replace the original Mac app, or None.

        Updates run from the update store, so Finder keeps showing the original app in /Applications with its
        old version and icon. Once an update has run healthily, it can be copied over the original instead."""
        if not self.mac or "/AppTranslocation/" in str(self.base):
            return None
        state = self.state()
        current = state.get("current")
        if (current is None or state.get("trial") or state.get("rollback_requested") or
                state.get("return_to_stable") or not os.access(self.base.parent, os.W_OK)):
            return None
        try:
            base, active = installed_metadata(self.base), installed_metadata(self.path(current))
        except (OSError, ValueError, UpdateError):
            return None
        if (manifest_channel(base) != manifest_channel(active) or
                version_tuple(active["version"]) <= version_tuple(base["version"])):
            return None
        return active["version"]

    def replace_base(self, progress=lambda message: None):
        """Copy the running update over the original Mac app, verified, then run the original again.

        The copy is checked file by file against the update's manifest (and its signature on macOS) before the
        swap. The original is set aside, not deleted: its launcher may still be running, so it is removed by the
        next cleanup. Returns the version now installed."""
        version = self.replaceable_base()
        if version is None:
            raise UpdateError("The app in Applications cannot be replaced from here")
        with lock(self.root / "prepare.lock"):
            state = self._read_state()
            if version != self.replaceable_base():
                raise UpdateError("The selected update changed before replacement")
            active = self.path(state["current"])
            manifest = self._private_manifest(active)
            parent = self.base.parent
            staging = parent / f".{self.base.name}.{uuid.uuid4().hex[:12]}.staging"
            staging.mkdir()
            try:
                progress(f"Copying version {version}…")
                shutil.copytree(active, staging, symlinks=True, dirs_exist_ok=True)
                progress("Checking the copy…")
                check_private_inventory(staging, manifest, allow_runtime_cache=True, bundle_only=True)
                self.verify(staging, manifest)
                retired = self.root / "retired"
                _check_directory(retired)
                retired.mkdir(parents=True, exist_ok=True)
                with lock(self.root / "state.lock"):
                    if self._read_state() != state:
                        raise UpdateError("The selected update changed during replacement")
                    old = retired / f"{uuid.uuid4().hex[:12]}.app"
                    try:
                        os.rename(self.base, old)
                    except OSError:            # another volume: set it aside next to the app
                        old = parent / f".{self.base.name}.{uuid.uuid4().hex[:12]}.replaced"
                        os.rename(self.base, old)
                    try:
                        os.rename(staging, self.base)
                    except OSError:
                        os.rename(old, self.base)
                        raise
                    state.update(current=None, previous=None)
                    # If this write fails, the verified updated app and previous
                    # pointer are both still usable. adopt_newer_base retries.
                    atomic_json(self.state_file, state)
            finally:
                if staging.exists():
                    shutil.rmtree(staging, ignore_errors=True)
            with contextlib.suppress(OSError):
                os.utime(self.base)        # Finder and Launch Services pick up the new icon and version
            if sys.platform == "darwin":
                lsregister = Path("/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework"
                                  "/Support/lsregister")
                if lsregister.exists():
                    subprocess.run([str(lsregister), "-f", str(self.base)], capture_output=True)
        return version

    def healthy(self):
        with lock(self.root / "state.lock"):
            state = self._read_state()
            state["trial"] = False
            atomic_json(self.state_file, state)

    def request_rollback(self):
        with lock(self.root / "state.lock"):
            state = self._read_state()
            if state.get("current") is None:
                raise UpdateError("The original installed version is already active")
            state["rollback_requested"] = True
            # Rollback is an update-policy decision too. Invalidate in-flight
            # preparation and already-queued ready results without changing
            # the user's selected channel or active/previous versions.
            state["channel_generation"] = state.get("channel_generation", 0) + 1
            state.pop("pending", None)
            atomic_json(self.state_file, state)

    def cleanup(self):
        """Only obsolete complete versions; never the base, active, previous or stage."""
        try:
            with lock(self.root / "prepare.lock"):
                state = self._read_state()
                keep = {state.get(k) for k in ("current", "previous", "pending", "stable_anchor")}
                retired = self.root / "retired"
                _check_directory(retired)
                _check_directory(self.versions)
                if retired.is_dir():
                    shutil.rmtree(retired, ignore_errors=True)   # originals replaced by an update (replace_base)
                if not self.versions.exists():
                    return
                with os.scandir(self.versions) as directories:
                    for index, entry in enumerate(directories):
                        if index >= MAX_STAGE_ENTRIES:
                            return
                        if ID_RE.fullmatch(entry.name) and entry.name not in keep:
                            info = entry.stat(follow_symlinks=False)
                            if stat.S_ISDIR(info.st_mode) and not is_link(info):
                                shutil.rmtree(entry.path, ignore_errors=True)
        except (UpdateError, OSError, ValueError):
            return  # a preparing version may be complete but not yet published


def store_for(base=None):
    default = Path(sys.executable).parents[2] if sys.platform == "darwin" else Path(sys.executable).parent
    base = Path(base or os.environ.get("AE_INSTALL_BASE") or default).resolve()
    # Separate update stores for separate installs; user/ and Qt settings keep their original locations.
    key = sha(str(base).casefold().encode())[:16]
    local = Path.home() / "Library/Application Support" if sys.platform == "darwin" else Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    return UpdateStore(base, local / "AnatomyExplorer" / "updates" / key)


def mark_ready():
    token = os.environ.get("AE_READY_FILE")
    if token:
        store_for().protect_stable_anchor()
        with Path(token).open("x", encoding="ascii") as marker:
            marker.write("ready")


@contextlib.contextmanager
def session_lock(path, wait_seconds=0):
    """Normal launches remain nonblocking; explicit restart may wait briefly."""
    if not 0 <= wait_seconds <= 120:
        raise ValueError("Restart lock wait must be between 0 and 120 seconds")
    deadline = time.monotonic() + wait_seconds
    with contextlib.ExitStack() as stack:
        while True:
            try:
                stack.enter_context(lock(path))
                break
            except UpdateError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(min(0.1, max(0.0, deadline - time.monotonic())))
        yield


def launch_managed(arguments, *, base=None, wait_seconds=0):
    """Stable installer executable supervises updated children, retaining the original.

    The session lock lasts until *all* windows in that app process close. A downloaded
    version is activated only on a subsequent normal launch, never during a study.
    """
    base = Path(base) if base is not None else (
        Path(sys.executable).parents[2] if sys.platform == "darwin" else Path(sys.executable).parent)
    store = store_for(base)
    store.root.mkdir(parents=True, exist_ok=True)
    with session_lock(store.root / "session.lock", wait_seconds):
        # A prior trial that never reached the UI is also rolled back after a power loss.
        if store.state().get("trial") or store.state().get("rollback_requested"):
            store.rollback()
        try:
            store.adopt_newer_base()
        except (OSError, ValueError, KeyError, UpdateError):
            pass  # an unreadable version label must never stop the app from opening
        try:
            selected = store.activate()
        except (OSError, ValueError, UpdateError) as exc:
            with lock(store.root / "state.lock"):
                state = store.state()
                state["failed"] = state.pop("pending", None)
                state["last_error"] = str(exc)
                atomic_json(store.state_file, state)
            selected = store.active()
        for attempt in range(2):
            ready = store.root / (uuid.uuid4().hex + ".ready")
            env = dict(os.environ, AE_INSTALL_BASE=str(store.base), AE_READY_FILE=str(ready), PYINSTALLER_RESET_ENVIRONMENT="1")
            executable = application_executable(selected, store.mac)
            try:
                child = subprocess.Popen([str(executable), "--ae-managed", *arguments], env=env)
            except OSError:
                if selected == store.base or attempt == 1:
                    raise
                store.rollback()
                selected = store.active()
                continue
            try:
                confirmed = False
                while child.poll() is None:
                    if not confirmed and ready.exists():
                        confirmed = True
                        try:
                            store.healthy()
                            store.cleanup()
                        except (OSError, UpdateError):
                            pass  # bookkeeping must never spawn over a live study process
                    time.sleep(0.25)
                if ready.exists() and not confirmed:
                    confirmed = True
                    try:
                        store.healthy()
                        store.cleanup()
                    except (OSError, UpdateError):
                        pass
                if confirmed or selected == store.base or attempt == 1:
                    return child.returncode
            finally:
                try:
                    ready.unlink(missing_ok=True)
                except OSError:
                    pass
            store.rollback()
            selected = store.active()
        return 1
