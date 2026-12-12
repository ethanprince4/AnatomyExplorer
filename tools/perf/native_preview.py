"""Build or smoke-test a side-by-side Windows preview. Run heavy steps on the compute PC."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LAB = ROOT.with_name(ROOT.name + "-Lab") / "preview"
LAUNCHER = HERE / "preview_launcher.py"
SPEC = ROOT / "packaging/LayeredHuman.spec"
NAME = "LayeredHumanPreview"


def destination(label):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,31}", label) or Path(label).is_reserved():
        raise ValueError("Use a short build name containing only letters, numbers, _ and -")
    job = LAB / label
    if job.resolve() != job:
        raise ValueError("Preview output must not be redirected")
    return job


def preview_spec(recipe, job):
    """Adapt a private copy. Refuse to use stock paths if the recipe changes."""
    substitutions = [
        ('ROOT = Path(SPECPATH).resolve().parent', f'ROOT = Path({str(ROOT)!r})', 1),
        ('STAGE = ROOT / "packaging" / "build" / "stage"', f'STAGE = Path({str(job / "stage")!r})', 1),
        ('str(ROOT / "packaging" / "launcher.py")', repr(str(LAUNCHER)), 1),
        ('name="LayeredHuman"', f'name="{NAME}"', 2),
        ('datas=data_files(),', 'datas=preview_inputs(data_files(), STAGE),', 1),
    ]
    for old, new, count in substitutions:
        if recipe.count(old) != count:
            raise ValueError(f"Review changed packaging recipe before rebuilding: {old}")
        recipe = recipe.replace(old, new)
    return (f"import sys\nsys.path.insert(0, {str(HERE)!r})\n"
            "from native_preview import preview_inputs\n" + recipe)


def digest(path):
    with path.open("rb") as stream:
        if stream.read(48).startswith(b"version https://git-lfs.github.com/spec/"):
            raise ValueError(f"Missing original Git LFS asset: {path}")
        stream.seek(0)
        return hashlib.file_digest(stream, "sha256").hexdigest()


def preview_inputs(files, stage):
    """Run inside the private spec while temporary model metadata still exists."""
    expected = {}
    for source, folder in files:
        path = Path(source)
        relative = Path(folder) / path.name
        if relative.parts[0] not in ("app", "data"):
            continue
        if ".." in relative.parts or relative.as_posix() in expected:
            raise ValueError(f"Unsafe or duplicate preview input: {relative}")
        expected[relative.as_posix()] = digest(path)
    for path in (ROOT / "app").rglob("*.py"):
        expected[path.relative_to(ROOT).as_posix()] = digest(path)
    (stage / "preview-inputs.json").write_text(json.dumps(expected, indent=2), encoding="utf-8")
    return files


def verify(job):
    folder = job / NAME
    internal = folder / "_internal"
    expected = json.loads((job / "stage/preview-inputs.json").read_text("utf-8"))
    for name, checksum in expected.items():
        path = internal / name
        if path.resolve() != path or not path.is_relative_to(internal) or digest(path) != checksum:
            raise RuntimeError(f"Frozen input differs: {name}")
    from app.dataset_identity import read_manifest
    atlas = read_manifest(internal / "data/anatomy", verify_content=True)
    library = json.loads((internal / "data/local_model_library/library.json").read_text("utf-8"))
    if not library["models"] or (internal / "data/user").exists():
        raise RuntimeError("Missing library or unexpected personal data in preview")
    receipt = dict(executable_sha256=digest(folder / f"{NAME}.exe"), atlas=atlas["content_id"],
                   models=len(library["models"]), inputs=len(expected), launcher_sha256=digest(LAUNCHER))
    (folder / "preview.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2), folder / f"{NAME}.exe", sep="\n")


def build(job):
    if job.name.casefold() == "source":
        raise ValueError("source is reserved for the unfrozen launcher")
    job.mkdir(parents=True, exist_ok=False)
    spec = job / "preview.spec"
    spec.write_text(preview_spec(SPEC.read_text("utf-8"), job), encoding="utf-8")
    if __package__:
        from .preview_launcher import isolate
    else:
        from preview_launcher import isolate
    isolate(job / "build-profile")
    sys.path[:0] = [str(ROOT), str(ROOT / "packaging")]
    import prebuild
    prebuild.STAGE = job / "stage"
    prebuild.anatomy()
    system = Path(os.environ["SystemRoot"])
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYINSTALLER_CONFIG_DIR=str(job / "pyi"),
               AE_BUNDLE_MODEL_LIBRARY=str(ROOT / "data/local_model_library"),
               APP_VERSION="4.0.15", APP_CHANNEL="stable", APP_RELEASE_TAG="v4.0.15",
               PATH=os.pathsep.join(map(str, [Path(sys.executable).parent, sys.base_prefix,
                                              system / "System32", system])))
    subprocess.run([sys.executable, "-B", "-m", "PyInstaller", "--distpath", str(job),
                    "--workpath", str(job / "work"), str(spec)], check=True, env=env, cwd=ROOT)
    verify(job)


def smoke(job):
    # Invoke through the Lab GPU lock. A fresh, unpredictable profile avoids stale evidence.
    source = job.name.casefold() == "source"
    base = job if source else job / NAME
    command = [sys.executable, "-I", "-B", str(LAUNCHER)]
    if not source:
        exe = base / f"{NAME}.exe"
        receipt = json.loads((base / "preview.json").read_text("utf-8"))
        if digest(exe) != receipt["executable_sha256"]:
            raise RuntimeError("Unexpected preview executable")
        command = [str(exe)]
    token = secrets.token_hex(8)
    profile = base / "smoke" / token
    print("Smoke evidence:", profile, flush=True)
    subprocess.run([*command, "--preview-smoke", token], cwd=ROOT, timeout=90, check=True,
                   env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    report = json.loads((profile / "render.json").read_text("utf-8"))
    if (report["frozen"] == source or Path(report["executable"]).resolve() != Path(command[0]).resolve()
            or not Path(report["user_dir"]).is_relative_to(profile)
            or not Path(report["settings"]).is_relative_to(profile)
            or not Path(report["settings"]).is_file()
            or not all((profile / name).is_file() for name in ("atlas.png", "orbit.png"))
            or (not source and report["models"] != receipt["models"])
            or (profile / "local/AnatomyExplorer/updates").exists()
            or (profile / "local/AnatomyExplorer/logs/errors.log").exists()):
        raise RuntimeError(f"Preview process, profile or application error. Inspect {profile}")
    print(json.dumps(report, indent=2))


def main():
    sys.dont_write_bytecode = True
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "smoke"))
    parser.add_argument("label", help="New build name, or source for unfrozen smoke")
    args = parser.parse_args()
    if sys.platform != "win32":
        parser.error("Use the matching Windows Python environment")
    job = destination(args.label)
    if args.action == "build":
        build(job)
    else:
        smoke(job)


if __name__ == "__main__":
    main()
