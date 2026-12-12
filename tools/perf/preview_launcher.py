"""Local Windows developer entry point. Also used directly by the preview EXE."""
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import traceback


def preview_base():
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    root = Path(__file__).resolve().parents[2]
    return root.with_name(root.name + "-Lab") / "preview" / "source"


def profile_path(base, args):
    if not args:
        return base / "profile"
    if len(args) == 2 and args[0] == "--preview-smoke" and re.fullmatch("[a-f0-9]{16}", args[1]):
        return base / "smoke" / args[1]
    raise ValueError("Only normal launch and the developer smoke check are supported")


def isolate(profile):
    """Run before importing app, Qt or NumPy. Never inherit a managed session."""
    for key in list(os.environ):
        if key.startswith("AE_") or key in {
            "ANATOMY_PREPARED_CACHE", "ANATOMY_CLUSTER_CACHE", "ANATOMY_PAGE_CACHE",
            "ANATOMY_CAMERA_FEED",
        }:
            del os.environ[key]
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"
    for key, rel in (("LOCALAPPDATA", "local"), ("APPDATA", "roaming"), ("USERPROFILE", "home"),
                     ("HOME", "home"), ("TEMP", "tmp"), ("TMP", "tmp"), ("TMPDIR", "tmp")):
        directory = profile / rel
        if directory.resolve() != directory:
            raise RuntimeError(f"Unexpected redirected preview directory: {directory}")
        directory.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(directory)
    tempfile.tempdir = str(profile / "tmp")


def configure_paths(config, profile):
    if not config.FROZEN:
        # Retain source dataset stamps. Only redirect writes, before consumer imports.
        config.USER_BASE = config._user_base()
        config.USER_DIR = config.USER_BASE / "user"
        config.LOG_DIR = config.USER_BASE / "logs"

        def cache_candidates(path):
            mine = config.USER_BASE / "cache" / Path(path).relative_to(config.ROOT)
            return [mine, path], mine

        config.cache_candidates = cache_candidates
    for directory in (config.USER_BASE, config.USER_DIR, config.LOG_DIR, profile / "settings",
                      profile / "system-settings"):
        if directory.resolve() != directory or not directory.is_relative_to(profile):
            raise RuntimeError(f"Unexpected preview profile path: {directory}")
    if not (config.ROOT / "data/local_model_library/library.json").is_file():
        raise FileNotFoundError("Full post-refine model library required for the preview")


def check_frame(window, profile):
    """Exercise the normal native window, real atlas FBO and orbit, then close."""
    import numpy as np
    from PySide6.QtCore import QSettings, QTimer
    from PySide6.QtGui import QImage
    from PySide6.QtWidgets import QApplication
    from app import config

    def capture():
        view = window.viewport
        image = view.grabFramebuffer().convertToFormat(QImage.Format.Format_RGBA8888)
        if image.isNull() or not view.isValid() or not view.renderer.frame_ok:
            raise RuntimeError("Native atlas did not render")
        pixels = np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), image.width(), 4)
        return image, pixels[::4, ::4, :3].astype(np.int16)

    def probe():
        try:
            view = window.viewport
            if not (view.isValid() and view.renderer is not None and view.renderer.frame_ok):
                QTimer.singleShot(200, probe)
                return
            first, before = capture()
            view.camera.orbit(28, 7)
            second, after = capture()
            changed = float((np.abs(before - after).max(axis=2) > 8).mean())
            if changed < 0.001:
                raise RuntimeError(f"Orbit changed too few sampled pixels: {changed}")
            for image, name in ((first, "atlas.png"), (second, "orbit.png")):
                if not image.save(str(profile / name)):
                    raise OSError(f"Could not save {name}")
            settings = window.qsettings
            settings.sync()
            ini = Path(settings.fileName()).resolve()
            if (settings.format() != QSettings.IniFormat or not ini.is_relative_to(profile)
                    or settings.status() != QSettings.Status.NoError or hasattr(window, "update_controller")):
                raise RuntimeError("Preview settings or updater isolation failed")
            library = config.ROOT / "data/local_model_library/library.json"
            expected = json.loads(library.read_text("utf-8-sig"))["models"]
            catalog = window.content.micro_models
            if not expected or window.content.model_catalog_error or catalog.warnings or set(catalog) != set(expected):
                raise RuntimeError(f"Incomplete model catalog: {window.content.model_catalog_error}, "
                                   f"{catalog.warnings}, {set(catalog) ^ set(expected)}")
            import wgpu
            from wgpu.backends import wgpu_native  # noqa: F401 - require the native model viewer DLL
            report = dict(frozen=config.FROZEN, executable=sys.executable, settings=str(ini),
                          user_dir=str(config.USER_DIR), models=len(catalog), renderer=view.gl_info,
                          width=first.width(), height=first.height(), orbit_changed_fraction=changed,
                          wgpu_import=wgpu.__version__)
            (profile / "render.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            window.close()
        except Exception:
            traceback.print_exc()
            QApplication.exit(1)

    QTimer.singleShot(750, probe)


def main():
    sys.dont_write_bytecode = True
    if sys.platform != "win32":
        raise SystemExit("This preview uses Windows profile isolation")
    smoke = bool(sys.argv[1:])
    profile = profile_path(preview_base(), sys.argv[1:])
    if profile.resolve() != profile:
        raise RuntimeError("Preview profile must not be redirected")
    if smoke:
        profile.mkdir(parents=True, exist_ok=False)
    isolate(profile)
    os.chdir(profile)
    if smoke or sys.stderr is None:
        sys.stderr = sys.__stderr__ = open(profile / "launcher.log", "a", encoding="utf-8", buffering=1)
    if sys.stdout is None:
        sys.stdout = sys.stderr
    if not getattr(sys, "frozen", False):
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from app import config
    configure_paths(config, profile)
    from PySide6.QtCore import QSettings
    QSettings.setDefaultFormat(QSettings.IniFormat)
    QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(profile / "settings"))
    QSettings.setPath(QSettings.IniFormat, QSettings.SystemScope, str(profile / "system-settings"))

    from app.micro import cache
    cache.CACHE_DIR = config.USER_BASE / "cache" / "micro_cache"
    from app.ui import updates
    from app.__main__ import main as start

    def offline(window):
        # Keep the frozen menu in place without a store, network worker or timers.
        if config.FROZEN:
            menu = window.menuBar().addMenu("&Updates")
            menu.addAction("Check for updates…").setEnabled(False)
        if smoke:
            check_frame(window, profile)

    updates.attach_updates = offline
    sys.argv[1:] = ["--no-restore"] if smoke else []
    return start()


if __name__ == "__main__":
    sys.exit(main())
