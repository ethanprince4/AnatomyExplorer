# PyInstaller spec for the installed app: a windowed one-folder build (plus a .app bundle on macOS).
# Run through packaging/build.py, which builds the caches this ships first (packaging/prebuild.py).
import os
import json
import re
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_submodules

ROOT = Path(SPECPATH).resolve().parent
STAGE = ROOT / "packaging" / "build" / "stage"
VERSION = os.environ.get("APP_VERSION", "0.0.0")
CHANNEL = os.environ.get("APP_CHANNEL", "stable")
RELEASE_TAG = os.environ.get("APP_RELEASE_TAG", f"v{VERSION}")
APP_NAME = "Layered Human Experimental" if CHANNEL == "experimental" else "Layered Human"
sys.path.insert(0, str(ROOT / "packaging"))
from release_storage import ci_links_enabled
LINK_MODEL_DATA = ci_links_enabled()
DEFERRED_SEED = []

# Everything the app reads at run time. Personal data (data/user), the raw Z-Anatomy source and scratch output are
# never shipped; data/anatomy's surface-sample and depth caches come from the stage (see prebuild.py).
# Legacy models/ assets are collected only for builds without a post-only release library.
DATA_DIRS = ["data/anatomy", "data/content", "data/findings", "data/histology", "data/radiology",
             "data/micro_cache", "data/models", "models", "app/resources", "app/ui/resources", "app/gpu/wgsl",
             "app/variants/anatomy_runtime_adapters", "app/variants/anatomy_variants"]
SKIP_DIRS = {"__pycache__", ".git", "model-library"}
# .icns: the macOS icon source; nothing reads it at run time (the Mac BUNDLE icon is made from icon.png)
SKIP_SUFFIXES = {".pyc", ".tmp", ".part", ".stackdump", ".icns"}
STAGED = {"data/anatomy/samples.npz", "data/anatomy/depth.npz", "data/anatomy/dataset-manifest.json"}
# folders of which only these files are read at run time (models/ also holds the modellers' review notes)
ONLY_SUFFIXES = {"models": {".glb", ".json"}, "app/variants/anatomy_runtime_adapters": {".json"},
                 "app/variants/anatomy_variants": {".json"}}
# The reviewed adapter allowlist/teaching JSON travels in the verified updater
# payload. Locally computed generations and preferences remain external and are
# never collected from AE_MODEL_VARIANTS_DIR or the per-user variant store.


def data_files():
    out = []
    # Read-only release seed; accepted user files live outside this bundle.
    sys.path.insert(0, str(ROOT / "packaging"))
    from model_library_seed import seed_files
    seed = os.environ.get("AE_BUNDLE_MODEL_LIBRARY")
    if not seed and (ROOT / "data/local_model_library/library.json").is_file():
        seed = ROOT / "data/local_model_library"
    if seed:
        # Ordinary COLLECT/BUNDLE already copies its inputs into a self-contained
        # app. Stage only generated metadata and files that need a public rename.
        selected = seed_files(seed, STAGE / "release-seeds", link_assets=LINK_MODEL_DATA,
                              direct_assets=True)
        if LINK_MODEL_DATA:
            # COLLECT/BUNDLE otherwise copy the entire multi-GB library again.
            # Install the same immutable files after their normal code collection.
            DEFERRED_SEED.extend(selected)
        else:
            out.extend(selected)
    for rel in DATA_DIRS:
        if seed and rel in {"data/micro_cache", "data/models", "models"}:
            continue  # The post-only seed contains every selected model and companion.
        only = ONLY_SUFFIXES.get(rel)
        for dirpath, dirnames, filenames in os.walk(ROOT / rel):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
            for name in filenames:
                src = Path(dirpath) / name
                key = src.relative_to(ROOT).as_posix()
                if src.suffix in SKIP_SUFFIXES or name.endswith(".tmp.npz") or key in STAGED:
                    continue
                if only is not None and src.suffix.lower() not in only:
                    continue
                if src.suffix.lower() == ".glb" and src.stat().st_size < 1024:
                    raise SystemExit(f"{key} is a Git LFS pointer, not the model: run git lfs pull first")
                out.append((str(src), str(Path(key).parent)))
    for key in sorted(STAGED):
        src = STAGE / key
        if not src.exists():
            raise SystemExit(f"{src} is missing: run packaging/prebuild.py first")
        out.append((str(src), str(Path(key).parent)))
    return out + notice_files()


# Wheels whose code ends up in the bundle; their own licence files are copied to licenses/<name>/ (Qt/PySide6
# wheels carry none, so their LGPL/GPL texts come from packaging/licenses; the wgpu wheel carries only wgpu-py's
# BSD-2-Clause text, so wgpu-native's MIT/Apache-2.0 texts also come from packaging/licenses).
BUNDLED_DISTS = ["numpy", "scipy", "moderngl", "glcontext", "pillow", "packaging", "pyinstaller", "certifi", "wgpu",
                 "zstandard"]


def notice_files():
    """LICENSE, THIRD_PARTY_LICENSES.md and a VERSION file at the bundle root (app/ui/about.py reads them), and
    the licence texts of the bundled libraries under licenses/. data/anatomy/LICENSE ships with data/anatomy."""
    from importlib.metadata import PackageNotFoundError, distribution
    out = [(str(ROOT / "LICENSE"), "."), (str(ROOT / "THIRD_PARTY_LICENSES.md"), ".")]
    out += [(str(p), "licenses") for p in sorted((ROOT / "packaging" / "licenses").glob("*.txt"))]
    for name in BUNDLED_DISTS:
        try:
            dist = distribution(name)
        except PackageNotFoundError:
            continue
        for f in dist.files or []:
            path = str(f)
            if ".dist-info/" in path and any(k in Path(path).name.upper() for k in ("LICEN", "COPYING", "NOTICE")):
                sub = Path(path.split(".dist-info/", 1)[1]).parent
                sub = Path(*sub.parts[1:]) if sub.parts[:1] == ("licenses",) else sub
                out.append((str(f.locate()), (Path("licenses") / name / sub).as_posix()))
    for cand in (Path(sys.base_prefix) / "LICENSE.txt",
                 Path(sys.base_prefix) / "lib" / f"python{sys.version_info[0]}.{sys.version_info[1]}" / "LICENSE.txt"):
        if cand.exists():
            out.append((str(cand), "licenses/python"))
            break
    STAGE.mkdir(parents=True, exist_ok=True)
    (STAGE / "VERSION").write_text(VERSION, encoding="utf-8")
    out.append((str(STAGE / "VERSION"), "."))
    (STAGE / "UPDATE_CHANNEL.json").write_text(
        json.dumps({"channel": CHANNEL, "release_tag": RELEASE_TAG}), encoding="utf-8")
    out.append((str(STAGE / "UPDATE_CHANNEL.json"), "."))
    if sys.platform == "darwin":
        for src in sorted((ROOT / "packaging/qt-cocoa").rglob("*")):
            if src.is_file() and src.name != "libqcocoa.dylib":
                relative = src.relative_to(ROOT / "packaging/qt-cocoa")
                out.append((str(src), (Path("licenses/qt-cocoa") / relative.parent).as_posix()))
    return out


a = Analysis(
    [str(ROOT / "packaging" / "launcher.py")],
    pathex=[str(ROOT), str(ROOT / "packaging/diagnostics/mac_ax")],
    datas=data_files(),
    # registry.py finds registry_extra_*.py by listing its folder, so the whole package is collected
    hiddenimports=collect_submodules("app") + collect_submodules("glcontext")
                  + ["tree_ax_repro", "mac_native_probe", "runtime_binary"],
    # the app has no web view and no QML (the model viewer is its own renderer): leaving these out
    # keeps Chromium (Qt WebEngine) and the QML runtime out of the installers
    excludes=["tkinter", "matplotlib", "IPython", "PyQt5", "PyQt6", "pytest",
              "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtWebEngineQuick",
              "PySide6.QtWebChannel", "PySide6.QtWebSockets", "PySide6.QtQuick", "PySide6.QtQuickWidgets",
              "PySide6.QtQuickControls2", "PySide6.QtQml", "PySide6.QtPositioning", "PySide6.QtMultimedia",
              "PySide6.QtPdf", "PySide6.QtPdfWidgets",
              # No networking through Qt (the updater uses Python's ssl). QtOpenGLWidgets needs the Qt OpenGL
              # library, which the binary scan still collects, but never the QtOpenGL Python binding (8.7 MB).
              "PySide6.QtNetwork", "PySide6.QtOpenGL",
              # Imported only by the microanatomy builders in app/micro. The installed app never runs a builder: it
              # opens the shipped model library and cached parts. At run time it needs scipy.ndimage and
              # scipy.spatial (with linalg, sparse and special under them), and Pillow for PNG/JPEG textures.
              "skimage", "shapely", "networkx", "imageio", "tifffile", "lazy_loader",
              "scipy.optimize", "scipy.interpolate", "scipy.stats", "scipy.signal", "scipy.integrate", "scipy.fft",
              "scipy.fftpack", "scipy.io", "scipy.odr", "scipy.cluster", "scipy.datasets", "scipy.misc",
              "scipy.differentiate", "PIL._avif", "PIL.AvifImagePlugin", "PIL.ImageTk", "PIL._imagingtk",
              # build and test tooling that libraries reference but the app never imports (numpy.f2py stays:
              # scipy's array-API layer runs "from numpy import *", which imports every name in numpy.__all__)
              "setuptools", "pkg_resources", "psutil"],
    # the app package ships as plain .py files: the micro-model cache is keyed on a digest of app/micro's sources,
    # and registry.py globs its own folder, so both behave exactly as they do from source
    module_collection_mode={"app": "py"},
    noarchive=False,
)

# A safety net for the excludes above: no Qt library, plugin or resource of a module the app does not use ends up in
# the bundle even if some other package drags it in (Qt WebEngine alone is Chromium, a few hundred MB).
UNUSED_QT = re.compile(
    r"^(lib)?Qt6?(3D\w*|Charts\w*|DataVisualization\w*|Graphs\w*|Location|Multimedia\w*|Quick\w*|Qml\w*|"
    r"Sensors\w*|SpatialAudio|TextToSpeech|RemoteObjects\w*|Scxml\w*|Positioning\w*|"
    r"StateMachine\w*|VirtualKeyboard\w*|WebView\w*|WebEngine\w*|WebChannel\w*|Labs\w*|Pdf\w*|SerialPort|Sql|"
    r"WebSockets|Wayland\w*|WlShellIntegration|Network\w*)"
    r"(\.|_debug\.|$)")
# Chromium's helper process, its resource packs and its translations
WEBENGINE_FILES = re.compile(r"^(QtWebEngineProcess(\.exe|\.app)?|qtwebengine\w*\.pak|icudtl\.dat|v8_context_snapshot\w*\.bin|"
                             r"qtwebengine_locales|qtwebengine_devtools_resources\w*\.pak)$")


# Parts of the PySide6 wheel the app never loads: Qt's own translations (the app installs no QTranslator), the
# Direct2D platform plugin (Windows runs on qwindows; qoffscreen and qminimal stay for tests), the network plugins
# (no QtNetwork), the TUIO touch-over-UDP input plugin (the only user of the Qt network library) and image formats
# nothing the app shows is stored in. opengl32sw.dll stays: Qt falls back to it when a PC has no working OpenGL
# driver.
UNUSED_QT_FILES = re.compile(r"^PySide6/(Qt/)?(translations/|plugins/(tls|networkinformation|generic)/|"
                             r"plugins/platforms/(lib)?qdirect2d\.|plugins/imageformats/(lib)?q(tiff|wbmp|tga|icns)\.)")


def unused(dest):
    parts = Path(dest).parts
    if len(parts) > 2 and parts[0] == "PySide6" and parts[1] == "Qt" and parts[2] == "qml":
        return True
    if "qmltooling" in parts:
        return True
    if any(WEBENGINE_FILES.match(p) for p in parts):
        return True
    if UNUSED_QT_FILES.match(Path(dest).as_posix()):
        return True
    # plugins that only work with the libraries dropped here
    if re.match(r"^(lib)?(qtvirtualkeyboardplugin|qpdf|qtposition_nmea)(\.|$)", parts[-1]):
        return True
    return any(UNUSED_QT.match(p) for p in parts)


a.binaries = [e for e in a.binaries if not unused(e[0])]
a.datas = [e for e in a.datas if not unused(e[0])]
pyz = PYZ(a.pure)

icon = str(ROOT / "app" / "resources" / ("icon.ico" if sys.platform == "win32" else "icon.png"))
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="LayeredHuman",
    console=bool(os.environ.get("AE_CONSOLE_BUILD")),
    icon=icon,
    upx=False,
    target_arch="arm64" if sys.platform == "darwin" else None,
    codesign_identity=None,
)
if sys.platform == "darwin":
    app = BUNDLE(
        # BUNDLE accepts EXE + TOCs directly. Building an unused COLLECT first
        # allocated a second full application folder on the Mac runner.
        exe, a.binaries, a.datas,
        name=APP_NAME + ".app",
        icon=icon,
        # Retain the installed identity while CFBundleDisplayName and the .app
        # filename use Layered Human.
        bundle_identifier="io.github.ethanprince4.anatomyexplorer" + (".experimental" if CHANNEL == "experimental" else ""),
        version=VERSION,
        info_plist={
            "CFBundleDisplayName": APP_NAME,
            "CFBundleShortVersionString": VERSION,
            "CFBundleVersion": VERSION,
            "NSHighResolutionCapable": True,
            "LSMinimumSystemVersion": "13.0",
            "LSApplicationCategoryType": "public.app-category.medical",
            "NSRequiresAquaSystemAppearance": False,
        },
    )
else:
    coll = COLLECT(exe, a.binaries, a.datas, name="LayeredHuman", upx=False)

if DEFERRED_SEED:
    from model_library_seed import install_seed_files
    frozen_root = Path(app.name) / "Contents/Resources" if sys.platform == "darwin" else Path(coll.name) / "_internal"
    install_seed_files(DEFERRED_SEED, frozen_root)
    # build.py signs the final Mac app after adding these data and launcher aliases.
