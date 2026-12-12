"""Independent shader sources for the historical contract and optional release comparisons."""
from functools import lru_cache
import hashlib
import importlib
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]


def _package(name, path):
    module = ModuleType(name)
    module.__path__ = [str(path)]
    sys.modules[name] = module
    return module


@lru_cache(maxsize=1)
def release_app():
    """Import the reference checkout under its own package, including draw ranges and state."""
    root = Path(os.environ["ATLAS_BASE_ROOT"]).resolve()
    if root == ROOT or not (root / "app" / "renderer.py").is_file():
        raise ValueError("ATLAS_BASE_ROOT must point to a separate source checkout")
    name = "_atlas_release"
    package = _package(name, root / "app")
    importlib.import_module(name + ".renderer")
    return package


def load_renderer(revision):
    """Read both historical modules from Git, never the working tree's renderer or shaders."""
    if not (ROOT / ".git").exists():
        raise FileNotFoundError("Historical shader comparison requires Git history")

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT)

    if revision == "baseline":
        # The release used for other comparisons already has the transparent specialization.
        commits = git("log", "--format=%H", "-SSTATIC_TRANSPARENT_VS", "--", "app/shaders.py").splitlines()
        if not commits:
            raise FileNotFoundError("No transparent specialization in the available history")
        revision = commits[-1].decode("ascii") + "^"
    files = {p: git("show", f"{revision}:{p}") for p in ("app/shaders.py", "app/renderer.py")}
    hashes = {p: hashlib.sha256(data).hexdigest() for p, data in files.items()}
    package = _package("_atlas_historical", ROOT / "app")
    for path, data in files.items():
        name = Path(path).stem
        module = ModuleType(f"{package.__name__}.{name}")
        module.__file__ = f"{revision}:{path}"
        module.__package__ = package.__name__
        setattr(package, name, module)
        sys.modules[module.__name__] = module
        exec(compile(data, module.__file__, "exec"), module.__dict__)
    return package.renderer.Renderer, hashes
