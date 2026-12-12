"""Offline, real-client Qt regression captures. Run each capture under the GPU lock.

    python tools/perf/native_parity.py capture --tree BEFORE --out run/before --adapter intel
    python tools/perf/native_parity.py capture --tree AFTER  --out run/after  --adapter intel
    python tools/perf/native_parity.py compare run/before run/after --out run/diff

Use fresh output directories outside both checkouts. Capture requires a graphical
session with working native QOpenGLWidget support. WA_DontShowOnScreen keeps the
window off the desktop. No screen reads, global input, installer, updater, splash,
user profile, or substitute model. The comparison is CPU-only and exact.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import faulthandler
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import traceback


SCHEMA = 1
ROOMS = ("atlas", "lessons", "models", "radiology", "histology", "practice")
PAGES = ("atlas", "atlas_selected", "atlas_depth", "search", "atlas_focus",
         "lessons", "radiology", "histology", "practice", "models",
         "closeup", "closeup_selected", "closeup_labels", "atlas_compact")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def changes(before, after):
    """Keep added/removed IDs separate from changed properties at existing IDs."""
    return {
        "removed": sorted(before.keys() - after.keys()),
        "added": sorted(after.keys() - before.keys()),
        "changed": {k: {"before": before[k], "after": after[k]}
                    for k in sorted(before.keys() & after.keys()) if before[k] != after[k]},
    }


def compare_png(before, after, diff):
    """Whole native client pixels, including all UI and overlays. Never resize or mask."""
    from PIL import Image, ImageChops
    import numpy as np

    with Image.open(before) as a, Image.open(after) as b:
        require(a.mode == b.mode == "RGB", "Expected the original RGB client captures")
        if a.size != b.size:
            return {"equal": False, "sizes": [list(a.size), list(b.size)], "error": "size mismatch"}
        delta = ImageChops.difference(a, b)
        bbox = delta.getbbox()
        if bbox:
            delta.save(diff)
        values = np.asarray(delta)
        peak = values.max(axis=2)
        count = int(np.count_nonzero(peak))
        return {"equal": count == 0, "pixels": int(peak.size), "changed_pixels": count,
                "changed_fraction": count / peak.size, "over_1": int((peak > 1).sum()),
                "over_8": int((peak > 8).sum()), "max_channel_delta": int(peak.max()),
                "mean_abs_rgb": float(values.mean()), "bbox_xyxy_exclusive": bbox,
                "absolute_diff_png": diff.name if bbox else None}


def load_capture(folder):
    data = json.loads((folder / "capture.json").read_text(encoding="utf-8"))
    require(data["schema"] == SCHEMA and data["complete"] and not data.get("errors"),
            f"Incomplete or incompatible capture in {folder}")
    require(set(data["pages"]) == set(PAGES), f"Missing or unexpected pages in {folder}")
    return data


def compare(before, after, out):
    a, b = load_capture(before), load_capture(after)
    setup = changes(a["environment"], b["environment"])
    report = {"schema": SCHEMA, "before": a["source"], "after": b["source"],
              "environment": setup, "equal": not any(setup.values()), "pages": {}}
    out.mkdir(parents=True, exist_ok=False)
    for name in PAGES:
        left, right = a["pages"][name], b["pages"][name]
        layout = changes(left["layout"], right["layout"])
        behavior = changes(left["state"], right["state"])
        pixels = compare_png(before / f"{name}.png", after / f"{name}.png", out / f"{name}.png")
        stable = left["stable"] and right["stable"]
        same = pixels["equal"] and not any(layout.values()) and not any(behavior.values()) and stable
        report["equal"] &= same
        report["pages"][name] = {"equal": same, "pixels": pixels, "layout": layout,
                                 "state": behavior, "both_stable": stable}
        print(name, "changed pixels", pixels.get("changed_pixels", "size mismatch"),
              "widget differences", sum(map(len, layout.values())),
              "state differences", sum(map(len, behavior.values())), "stable", stable)
    write_json(out / "comparison.json", report)
    print("Equal" if report["equal"] else "Review differences", out / "comparison.json")
    return 0 if report["equal"] else 1


def isolated_environment(scratch, adapter, renderer):
    env = {k: v for k, v in os.environ.items()
           if not k.upper().startswith(("AE_", "ANATOMY_", "WGPU_", "QT_", "QML_", "PYTHON"))}
    for key in ("HOME", "USERPROFILE", "LOCALAPPDATA", "APPDATA", "TEMP", "TMP", "TMPDIR",
                "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME"):
        env[key] = str(scratch)
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        env[key] = "1"
    env["AE_LOCAL_MODEL_LIBRARY"] = str(scratch / "model-library")
    env["AE_MODEL_VARIANTS_DIR"] = str(scratch / "variants")
    if sys.platform == "win32" and os.environ.get("QT_OPENGL") == "desktop":
        env["QT_OPENGL"] = "desktop"
    env["PYTHONHASHSEED"] = "0"
    env["PYTHONIOENCODING"] = "utf-8"
    if adapter:
        env["ANATOMY_WGPU_ADAPTER"] = adapter
    if renderer == "opengl":
        env["ANATOMY_RENDERER"] = "opengl"
    return env


def _guard_path(raw):
    path = Path(raw).resolve()
    # Windows can return an extended DOS path during concurrent directory creation.
    # Normalize drive-letter aliases only, leaving UNC and device namespaces intact.
    if path.drive.startswith("\\\\?\\") and len(path.drive) == 6 and path.drive.endswith(":"):
        return Path(os.path.normpath(str(path)[4:]))
    return path


def guard_io(scratch, out, denied):
    """A second line of defense covering Python I/O, in addition to redirecting app state.

    This is a regression check on trusted local app code, not an OS sandbox.
    """
    scratch, out = _guard_path(scratch), _guard_path(out)

    def audit(event, args):
        if event in ("winreg.CreateKey", "winreg.DeleteKey", "winreg.SetValue", "winreg.DeleteValue",
                     "socket.connect", "socket.getaddrinfo", "socket.gethostbyname", "socket.sendto",
                     "socket.sendmsg", "webbrowser.open", "os.startfile"):
            denied.append(event)
            raise PermissionError(event)
        if event == "open" and args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND):
            paths = args[:1]
        elif event in ("os.mkdir", "os.remove", "os.rmdir", "os.chmod", "os.utime"):
            paths = args[:1]
        elif event == "os.rename":
            paths = args[:2]
        else:
            return
        for raw in paths:
            if isinstance(raw, int) or os.fsdecode(raw) == os.devnull:
                continue
            path = _guard_path(os.fsdecode(raw))
            if not (path.is_relative_to(scratch) or path.is_relative_to(out)):
                denied.append(f"{event} {path}")
                raise PermissionError(denied[-1])
    sys.addaudithook(audit)


def capture(args):
    tree, out = args.tree.resolve(), args.out.resolve()
    for rel in ("app/__main__.py", "app/main_window.py", "data/anatomy/anatomy.json",
                "data/local_model_library/library.json"):
        require((tree / rel).is_file(), f"Missing source or seed asset {tree / rel}")
    require(not out.is_relative_to(tree), "Choose an output folder outside the source tree")
    require(args.timeout > 0, "--timeout must be positive")
    require(args.renderer == "wgpu" or not (args.adapter or args.vulkan_only),
            "--adapter and --vulkan-only apply to wgpu only")
    parent = args.scratch.resolve(strict=True) if args.scratch else out
    require(not parent.is_relative_to(tree), "Choose a scratch folder outside the source tree")
    out.mkdir(parents=True, exist_ok=False)
    # A fresh interpreter is essential. Qt caches resources, and several app
    # modules bind profile paths at import time. The parent also reaps scratch
    # files after a failed, timed out, or crashed native child.
    with tempfile.TemporaryDirectory(prefix="native-parity-", dir=parent, ignore_cleanup_errors=True) as tmp:
        scratch = Path(tmp)
        cmd = [sys.executable, "-s", "-P", "-B", "-u", str(Path(__file__).resolve()), "_worker",
               "--tree", str(tree), "--out", str(out), "--model", args.model,
               "--adapter", args.adapter, "--renderer", args.renderer,
               "--scratch", str(parent), "--timeout", str(args.timeout)]
        if args.vulkan_only:
            cmd.append("--vulkan-only")
        if args.require_hardware:
            cmd.append("--require-hardware")
        result = subprocess.run(cmd, cwd=scratch, env=isolated_environment(scratch, args.adapter, args.renderer),
                                timeout=args.timeout)
        require(result.returncode == 0, f"Capture process exited with {result.returncode}. See {out}")
    data = load_capture(out)
    return 0 if all(page["stable"] for page in data["pages"].values()) else 1


def configure_profile(scratch):
    import app.config as config
    from PySide6.QtCore import QSettings

    config.USER_BASE = scratch
    config.USER_DIR = scratch / "user"
    config.LOG_DIR = scratch / "logs"

    def cache_candidates(path):
        mine = scratch / "cache" / Path(path).relative_to(config.ROOT)
        return [mine, path], mine

    config.cache_candidates = cache_candidates
    # The depth and section index workers share this cache directory.
    cache_candidates(config.DATA_DIR)[1].mkdir(parents=True, exist_ok=True)
    QSettings.setDefaultFormat(QSettings.IniFormat)
    for scope, folder in [(QSettings.UserScope, "settings"), (QSettings.SystemScope, "system")]:
        QSettings.setPath(QSettings.IniFormat, scope, str(scratch / folder))
    prefs = QSettings(QSettings.IniFormat, QSettings.UserScope, config.ORG_NAME, config.SETTINGS_APP_NAME)
    require(Path(prefs.fileName()).resolve().is_relative_to(scratch), "Non-isolated preferences")
    prefs.setValue("updates/automatic", False)
    prefs.sync()
    require(prefs.status() == QSettings.NoError, "Failed to isolate update preferences")
    return config


def widget_layout(window):
    """Visible widget hierarchy with stable sibling IDs and window-relative logical bounds."""
    from PySide6.QtCore import QPoint
    from PySide6.QtWidgets import QWidget, QAbstractButton, QLabel, QLineEdit, QAbstractSlider

    result = {}

    def visit(widget, key):
        origin = widget.mapTo(window, QPoint(0, 0))
        item = {"bounds_xywh": [origin.x(), origin.y(), widget.width(), widget.height()],
                "class": type(widget).__name__, "object": widget.objectName(),
                "accessible": widget.accessibleName(), "enabled": widget.isEnabled()}
        if isinstance(widget, (QAbstractButton, QLabel, QLineEdit)):
            item["text"] = widget.text()
        if isinstance(widget, QAbstractButton) and widget.isCheckable():
            item["checked"] = widget.isChecked()
        if isinstance(widget, QAbstractSlider):
            item["value"] = widget.value()
        result[key] = item
        counts = Counter()
        for child in widget.children():
            if not isinstance(child, QWidget) or child.isWindow() or not child.isVisible():
                continue
            tag = type(child).__name__ + "#" + child.objectName().replace("/", "%2F")
            counts[tag] += 1
            visit(child, f"{key}/{tag}[{counts[tag]}]")

    visit(window, "MainWindow")
    return result


def scene_ready(view):
    error = getattr(view, "graphics_error", "") or getattr(view, "present_error", "")
    require(not error, error)
    if not (view.isVisible() and view.renderer and view.renderer.frame_ok
            and getattr(view, "interactive_ready", True) and not view.camera.animating):
        return False
    # A model's first successful render need not be the presented frame.
    if getattr(view, "present_mode", None) == "async":
        return (not view._dirty and not view._pending() and view._frame > 0
                and view._shown_frame == view._frame - 1
                and getattr(view, "_blitted_frame", view._shown_frame) == view._shown_frame)
    return True


def scene_state(view):
    state, camera = view.state, view.camera
    mask = state.visible_mask()
    return {"selected": list(map(int, state.selected)), "visible_count": int(mask.sum()),
            "visible_mask_sha256": hashlib.sha256(mask.tobytes()).hexdigest(),
            "xray": state.ghost_focus is not None, "labels": bool(view.labels_on),
            "depth": float(state.depth_cut), "renderer": type(view.renderer).__name__,
            "physical_size": list(view._physical_size()),
            "camera": [float(x) for x in (*camera.target, camera.distance, camera.yaw, camera.pitch)]}


def repeat_delta(previous, image):
    """Compare RGB888 client pixels, ignoring only the padding at the end of each row."""
    import numpy as np

    def rgb(q):
        rows = np.frombuffer(q.constBits(), dtype=np.uint8).reshape(q.height(), q.bytesPerLine())
        return rows[:, :q.width() * 3].reshape(q.height(), q.width(), 3)

    require(previous.size() == image.size(), "Client dimensions changed between grabs")
    delta = np.abs(rgb(image).astype(np.int16) - rgb(previous)).max(axis=2)
    return {"changed_pixels": int(np.count_nonzero(delta)), "max_channel_delta": int(delta.max())}


def check_gl_hardware(description):
    software = ("llvmpipe", "softpipe", "software", "gdi generic", "swiftshader")
    require(not any(word in description.lower() for word in software),
            f"Unexpected software rendering: {description}")


class Session:
    def __init__(self, app, window, args, report, errors):
        self.app, self.w, self.args = app, window, args
        self.report, self.errors = report, errors
        self.atlas = window.viewport
        self.nav = window.studio_header.navigation

    def check(self):
        require(not self.errors, str(self.errors))
        require(not self.w.windowHandle().isExposed(), "Native window unexpectedly exposed")
        require(self.app.activeModalWidget() is None, "Unexpected modal dialog")

    def wait(self, what, ready, timeout=15):
        from PySide6.QtCore import QEventLoop

        deadline = time.monotonic() + timeout
        next_paint = time.monotonic() + .25
        while True:
            self.app.processEvents(QEventLoop.AllEvents, 20)
            self.check()
            if ready():
                return
            if time.monotonic() >= deadline:
                print("Timeout diagnostics", what, "valid", self.atlas.isValid(), "visible", self.atlas.isVisible(),
                      "renderer", self.atlas.renderer, "camera", self.atlas.camera.animating,
                      "depth", self.w.state.depth is not None, "section", self.w.section_index.ready,
                      "relations", self.w.relations.ready, "gauge", self.w.atlas_depth.isEnabled())
                raise RuntimeError(f"Timed out waiting for {what}")
            # An unexposed top level may suppress update() paints. Ask Qt to paint
            # the live widget only if it is still awaiting a frame. Never invoke
            # a renderer directly, snap a camera or modify the presentation mode.
            if time.monotonic() >= next_paint:
                current = self.w.center.currentWidget()
                view = getattr(current, "gl_widget", None)
                if view is not None and view.isVisible() and not scene_ready(view):
                    view.grab()
                next_paint = time.monotonic() + .25
            # Release the GIL so the app's real CPU model loader and indices run.
            time.sleep(0.012)

    def snapshot(self, name, room, view=None, **details):
        from PySide6.QtGui import QImage

        def settled():
            return (not self.w._place_timer.isActive() and not self.w._layout_pending
                    and (view is None or scene_ready(view)))

        print("Capturing", name, flush=True)
        self.wait(name, settled)
        previous = None
        repeats = []
        max_grabs = 5
        for grab_count in range(1, max_grabs + 1):
            image = self.w.grab().toImage().convertToFormat(QImage.Format_RGB888)
            self.check()
            require(not image.isNull(), f"Null client image for {name}")
            equal = previous is not None and image == previous
            if previous is not None:
                repeats.append({"changed_pixels": 0, "max_channel_delta": 0} if equal
                               else repeat_delta(previous, image))
            stable = equal and settled()
            if stable or grab_count == max_grabs:
                if not equal:
                    require(previous.save(str(self.args.out / f"{name}.previous.png")), "Could not save control")
                break
            previous = image
            wake = time.monotonic() + 0.09
            self.wait(name, lambda: time.monotonic() >= wake and settled())
        require(image.save(str(self.args.out / f"{name}.png")), f"Could not save {name}")
        active = [key for key in ROOMS if self.nav[key].isChecked()]
        require(active == [room], f"Wrong rail selection in {name}: {active}")
        state = {"room": room, "center": type(self.w.center.currentWidget()).__name__,
                 "compact": self.w._compact_layout, "search": self.w.studio_header.search.text(),
                 "actions": {key: [a.isEnabled(), a.isChecked(), [k.toString() for k in a.shortcuts()]]
                             for key, a in self.w.cmds.actions.items()}, **details}
        if view is not None:
            state.update(scene_state(view), frame_ok=bool(view.renderer.frame_ok),
                         present_mode=getattr(view, "present_mode", "OpenGL"), ready=bool(scene_ready(view)))
            require(state["ready"], f"Unsettled view at capture: {name}")
        self.report["pages"][name] = {"stable": stable, "grab_count": grab_count, "repeats": repeats,
                                      "state": state, "layout": widget_layout(self.w),
                                      "pixels_wh": [image.width(), image.height()]}
        if not stable:
            print("Unstable repeated captures", name, repeats)
        if name == "models":
            # Preserve the completed UI route if model device discovery then stalls.
            write_json(self.args.out / "first10.json", self.report)

    def click_room(self, key, destination):
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest

        button = self.nav[key]
        require(button.isVisible() and button.isEnabled(), f"Unavailable rail button {key}")
        QTest.mouseClick(button, Qt.LeftButton)
        self.wait(key, lambda: destination is not None and destination.isVisible())

    def action(self, key):
        action = self.w.cmds.actions[key]
        require(action.isEnabled(), f"Disabled action {key}")
        action.trigger()
        self.check()

    def pick_and_hide(self, view, page, room):
        from PySide6.QtCore import QPoint, QPointF, Qt
        from PySide6.QtTest import QTest

        # Fixed view-local probes, independent of the screen or cursor. A changed
        # hit or a different first non-empty probe is a behavioral difference.
        probes = []
        for x, y in ((.5, .4), (.5, .5), (.5, .3), (.4, .5), (.6, .5), (.5, .6), (.01, .01)):
            point = QPoint(int(view.width() * x), int(view.height() * y))
            probes.append([point.x(), point.y(), int(view.pick_at(QPointF(point)))])
        hit = next((p for p in probes[:-1] if p[2] >= 0), None)
        require(hit, f"No 3D hit for {page}: {probes}")
        x, y, sid = hit
        original = view.state.visible_mask().copy()
        QTest.mouseClick(view, Qt.LeftButton, Qt.NoModifier, QPoint(x, y))
        self.wait(page, lambda: sid in view.state.selected)
        self.snapshot(page, room, view, probes_xy_id=probes, clicked=hit)
        self.action("hide")
        require(not view.state.visible_mask()[sid], f"Hide left {sid} visible")
        self.action("undo")
        require((view.state.visible_mask() == original).all(), f"Undo failed on {page}")
        self.report["pages"][page]["state"]["hide_and_undo"] = True

    def run(self):
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest
        from app.ui.search_panel import ROLE_ENTRY
        from app.ui.wall_search import ids

        w, atlas = self.w, self.atlas
        require(not w._startup_notices, str(w._startup_notices))
        self.wait("atlas, depth and background indices",
                  lambda: (atlas.isValid() and scene_ready(atlas) and w.state.depth is not None
                           and w.section_index.ready and w.relations.ready and w.atlas_depth.isEnabled()), 45)
        self.report["environment"].update(atlas_graphics=atlas.gl_info, qt_opengl=os.environ.get("QT_OPENGL"))
        if self.args.require_hardware:
            check_gl_hardware(atlas.gl_info)
        print("Atlas graphics", atlas.gl_info, flush=True)
        self.snapshot("atlas", "atlas", atlas)
        self.pick_and_hide(atlas, "atlas_selected", "atlas")
        w.atlas_depth.setValue(400)
        self.wait("40% depth", lambda: w.state.depth_cut == .4 and w.view_panel.depth_slider.value() == 400)
        require(int(w.state.visible_mask().sum()) < self.report["pages"]["atlas"]["state"]["visible_count"],
                "Depth gauge did not remove any structures")
        self.snapshot("atlas_depth", "atlas", atlas)
        self.click_room("atlas", w.anatomy_tab)
        require(w.state.depth_cut == 0 and not w.state.selected, "Atlas reset failed")
        field = w.studio_header.search
        QTest.keyClicks(field, "femur")
        self.wait("search results", lambda: w.search.shown > 0 and w.search.list.isVisible())
        results = [w.search.list.item(i).data(ROLE_ENTRY) for i in range(w.search.shown)]
        row = next(i for i, entry in enumerate(results) if entry.kind in ("structure", "group")
                   and ids(entry, w.ds))
        expected = set(ids(results[row], w.ds))
        w.search.list.setCurrentRow(row)
        self.snapshot("search", "atlas", atlas, results=[[e.kind, e.title] for e in results])
        QTest.keyClick(field, Qt.Key_Return)
        self.wait("search activation", lambda: not field.text() and set(w.state.selected) == expected)
        require(w.state.ghost_focus is not None, "Search did not enable X-ray focus")
        self.snapshot("atlas_focus", "atlas", atlas)
        for key, destination in (("lessons", w.lessons_panel), ("radiology", w.radiology_browser),
                                 ("histology", w.histology_panel), ("practice", w.practice_home),
                                 ("models", w.catalog)):
            self.click_room(key, destination)
            self.snapshot(key, key)

        model = self.args.model
        require(w.catalog.select_model(model), f"Missing local model {model}")
        require(w.catalog.open_button.isEnabled(), f"Cannot open model {model}")
        ready = []
        w.catalog.open_button.click()
        w.when_model_ready(model, ready.append)
        self.wait(f"{model} graphics-ready callback", lambda: bool(ready), 70)
        pending = w._loading_models.get(model)
        require(ready[0] is not None, pending.note.text() if pending else f"Failed to open {model}")
        require(w.active_model_view() is ready[0] and ready[0].entry.id == model, "Wrong model opened")
        require(not ready[0].studio.loading_cover.isVisible(), "Loading cover remained over the model")
        view = ready[0].gl_widget
        gpu = getattr(view, "gpu", None)
        actual = "wgpu" if gpu is not None else "opengl"
        require(actual == self.args.renderer, f"Unexpected {actual} fallback: {view.renderer_note}")
        self.report["environment"].update(model_graphics=view.gl_info, renderer=actual,
                                          adapter=getattr(gpu, "name", ""), backend=getattr(gpu, "backend", ""))
        if gpu is not None:
            self.report["environment"]["adapter_info"] = dict(gpu.adapter.info)
            if self.args.vulkan_only:
                require(gpu.backend == "Vulkan", f"Expected Vulkan, got {gpu.info}")
            if self.args.require_hardware:
                require(gpu.adapter_type != "CPU" and not gpu.emulated, f"Expected hardware, got {gpu.info}")
        elif self.args.require_hardware:
            check_gl_hardware(view.gl_info)
        self.snapshot("closeup", "models", view, model_id=model, variant=ready[0].entry.variant,
                      loading_cover_visible=ready[0].studio.loading_cover.isVisible())
        self.pick_and_hide(view, "closeup_selected", "models")
        before = bool(view.labels_on)
        self.action("landmarks")
        self.wait("model label toggle", lambda: bool(view.labels_on) != before)
        self.snapshot("closeup_labels", "models", view, label_count=len(view.label_items))
        self.click_room("atlas", w.anatomy_tab)
        w.resize(1080, 760)
        self.wait("compact layout", lambda: w._compact_layout)
        self.snapshot("atlas_compact", "atlas", atlas)


def source_id(tree, pattern="*.py"):
    # Git HEAD alone cannot identify an uncommitted optimization pass, and a
    # copy on the compute host may have no Git metadata.
    digest = hashlib.sha256()
    for path in sorted((tree / "app").rglob(pattern)):
        digest.update(path.relative_to(tree).as_posix().encode("utf-8") + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def source_hashes(tree):
    return {"app_python_sha256": source_id(tree), "app_wgsl_sha256": source_id(tree, "*.wgsl"),
            "harness_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def worker(args):
    scratch = Path.cwd().resolve()
    require(scratch.parent == args.scratch and scratch.name.startswith("native-parity-")
            and Path(os.environ["LOCALAPPDATA"]).resolve() == scratch, "Run the capture subcommand")
    errors = []
    guard_io(scratch, args.out, errors)
    sys.path.insert(0, str(args.tree))
    sys.excepthook = lambda *exc: errors.append("".join(traceback.format_exception(*exc)))
    hashes = source_hashes(args.tree)
    report = {"schema": SCHEMA, "complete": False, "pages": {}, "errors": errors,
              "source": {"tree": str(args.tree), "utc": datetime.now(timezone.utc).isoformat(),
                         **hashes},
              "environment": {"python": sys.version, "platform": sys.platform, "model": args.model,
                              "requested_adapter": args.adapter, "requested_renderer": args.renderer}}
    # Capture a stalled worker's stack before the coordinator enforces its timeout.
    faulthandler.dump_traceback_later(max(1, args.timeout - 4))
    try:
        if args.vulkan_only:
            from wgpu.backends.wgpu_native.extras import set_instance_extras
            set_instance_extras(backends=["Vulkan"])
            report["environment"]["wgpu_instance"] = "Vulkan"
        from PySide6.QtCore import QEvent, Qt, qVersion
        from PySide6.QtGui import QIcon
        from PySide6.QtWidgets import QApplication
        from app.__main__ import configure_qt

        configure_qt()
        config = configure_profile(scratch)
        require(config.ROOT.resolve() == args.tree, f"Imported unexpected tree {config.ROOT}")
        app = QApplication(["native-parity"])
        app.setApplicationName(config.APP_NAME)
        app.setOrganizationName(config.ORG_NAME)
        app.setWindowIcon(QIcon(str(config.ROOT / "app/resources/icon.png")))
        from app.ui.theme import apply_theme
        apply_theme(app, mode="gallery-slate")
        from app.data import Dataset
        from app.main_window import MainWindow

        w = MainWindow(Dataset(config.DATA_DIR), restore=False)
        try:
            require(Path(w.qsettings.fileName()).resolve().is_relative_to(scratch), "Non-isolated QSettings")
            w.setAttribute(Qt.WA_DontShowOnScreen)
            w.setAttribute(Qt.WA_ShowWithoutActivating)
            w.resize(1440, 900)
            w.show()
            report["environment"].update(qt=qVersion(), qpa=app.platformName(), dpr=w.devicePixelRatioF(),
                                         logical_dpi=w.logicalDpiX(), theme="gallery-slate")
            Session(app, w, args, report, errors).run()
        finally:
            w.close()
            w.deleteLater()
            app.sendPostedEvents(None, QEvent.DeferredDelete)
            app.processEvents()
        require(not errors, str(errors))
        require(source_hashes(args.tree) == hashes, "Harness, application or shaders changed during capture")
        require(tuple(report["pages"]) == PAGES, "Incomplete scenario")
        report["complete"] = True
    except Exception:
        errors.append(traceback.format_exc())
        print(errors[-1], file=sys.stderr)
        return 2
    finally:
        faulthandler.cancel_dump_traceback_later()
        write_json(args.out / "capture.json", report)
    print("Captured", len(report["pages"]), "pages", args.out)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="operation", required=True, metavar="{capture,compare}")
    for name in ("capture", "_worker"):
        p = sub.add_parser(name)
        p.add_argument("--tree", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--model", default="whole_heart")
        p.add_argument("--renderer", choices=("wgpu", "opengl"), default="wgpu")
        p.add_argument("--adapter", default="", help="wgpu adapter substring, e.g. intel")
        p.add_argument("--scratch", type=Path, help="Parent for temporary worker profiles (default: output)")
        p.add_argument("--vulkan-only", action="store_true", help="Limit WGPU discovery to Vulkan")
        p.add_argument("--require-hardware", action="store_true", help="Reject software GL or CPU/emulated WGPU")
        p.add_argument("--timeout", type=int, default=150, help="whole capture timeout in seconds")
    p = sub.add_parser("compare")
    p.add_argument("before", type=Path)
    p.add_argument("after", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.operation == "compare":
            return compare(args.before, args.after, args.out)
        return capture(args) if args.operation == "capture" else worker(args)
    except (RuntimeError, ValueError, KeyError, OSError, subprocess.TimeoutExpired) as exc:
        print(f"Parity error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
