import math
import os
import re
import sys
import time

import moderngl
import numpy as np
from PySide6.QtCore import QEvent, QPoint, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QInputDevice, QPainter, QPainterPath, QPen
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import QWidget

from .camera import OrbitCamera
from .renderer import Renderer
from .state import MAX_STRUCTURES
from .ui import theme

VIEWS = {
    "anterior": (0.0, 0.0),
    "posterior": (math.pi, 0.0),
    "right": (-math.pi / 2, 0.0),
    "left": (math.pi / 2, 0.0),
    "superior": (0.0, math.radians(89.0)),
    "inferior": (0.0, -math.radians(89.0)),
}

_BOX_BITS = np.array([(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)], dtype=bool)


def _clip_key(clip):
    planes, enabled, mode = clip
    return tuple(planes), tuple(enabled), mode


def _label_frame_key(view, visible):
    """Geometry behind a label probe, including the logical-to-buffer mapping.

    Hover and decoration do not move opaque pixels. Ghost selection, opacity,
    clipping, and the slice pass can change them without changing visibility.
    """
    state, renderer = view.state, view.renderer
    ghost = getattr(state, "ghost_focus", None)
    settings = getattr(view, "settings", {})
    clip = _clip_key(view.clip_uniforms()) if hasattr(view, "clip_uniforms") else None
    return (id(renderer), renderer.last_vp.tobytes(), tuple(renderer.size), view.width(), view.height(),
            visible.tobytes(), clip, getattr(view, "radiology_slice", False),
            settings.get("ghost_alpha"), settings.get("color_mode"), getattr(renderer, "anim_t", None),
            None if ghost is None else (ghost.tobytes(), tuple(state.selected)),
            tuple(np.asarray(a).tobytes() if a is not None else None for a in
                  (getattr(state, "system_alpha", None), getattr(state, "part_alpha", None),
                   getattr(view.ds, "noclip_mask", None))))


def _probe_pixels(x, y, width, height, size):
    """Batch version of _gl_xy. Keep both floors before the bottom-up flip."""
    rw, rh = size
    pixels = np.empty((len(x), 2), dtype=np.int64)
    pixels[:, 0] = np.floor(x * rw / max(width, 1))
    pixels[:, 1] = rh - 1 - np.floor(y * rh / max(height, 1))
    return pixels


def _group_key(groups):
    """Track edits to ordered membership and pins without formatting arrays."""
    if groups is None:
        return None
    return tuple((g[0], tuple(g[1]), tuple(g[3]) if len(g) > 3 and g[3] is not None else None)
                 for g in groups)


def _id_regions(ids):
    """Index tight (row, column) slices by zero-based structure ID in one pass.

    For small images, direct masks are inexpensive and avoid constructing a
    potentially sparse index. Don't allocate by an unbounded readback value.
    """
    if ids.size < 256 * 256:
        return None
    largest = int(ids.max())
    if not 0 < largest <= MAX_STRUCTURES:
        return {} if largest <= 0 else None
    from scipy.ndimage import find_objects
    return {sid: region for sid, region in enumerate(find_objects(ids, max_label=largest))
            if region is not None}


def _region_union(regions):
    """Half-open extent in image coordinates, or None for no occupied pixels."""
    if not regions:
        return None
    return (min(x.start for y, x in regions), min(y.start for y, x in regions),
            max(x.stop for y, x in regions), max(y.stop for y, x in regions))


def _image_bounds(ids, regions):
    if regions is not None:
        return _region_union(regions.values())
    yy, xx = np.nonzero(ids > 0)
    if len(xx):
        return int(xx.min()), int(yy.min()), int(xx.max()) + 1, int(yy.max()) + 1
    return None


class TrackpadInput:
    """Wheel events and touchpad gestures, shared by the atlas viewport and the model viewer.

    A notched mouse wheel zooms, exactly as it always has. A laptop trackpad is told apart from it and mapped the
    way 3D apps usually do: two-finger swipe orbits (or pans - Settings), Shift + swipe does the other one, pinch
    zooms toward the cursor, the macOS rotate gesture turns the model about the vertical axis and smart zoom (a
    two-finger double tap) frames the selection, then goes home on the next one.

    How each platform reports a trackpad:
    - macOS: every trackpad scroll carries a phase (begin / update / end / momentum); a mouse wheel never does.
      Pinch, rotate and smart zoom arrive as QNativeGestureEvents.
    - Linux (X11, Wayland): trackpad scrolls come with a pixelDelta, wheels without; pinch is a native gesture.
    - Windows precision touchpads: small angleDelta steps that are not multiples of the wheel's 120, and a pinch
      becomes Ctrl + wheel. A high-resolution wheel mouse can look the same, hence the Mouse / Trackpad override.

    The owner provides camera, settings, update(), devicePixelRatioF() and height(), and may define
    gesture_zoom_point(pos) -> world point or None and gesture_home()."""

    LATCH = 0.3          # s: an event this soon after a trackpad one belongs to the same gesture
    PIVOT_HOLD = 0.3     # s: a pinch keeps zooming toward the point it started on

    def __init__(self, owner):
        self.owner = owner
        self._last_pad = -1.0
        self._pivot = None
        self._pivot_time = -1.0
        self.framed = False          # smart zoom toggles between the framed selection and home

    # ------------------------------------------------------------------ classification
    def is_trackpad(self, e):
        mode = str(self.owner.settings.get("trackpad_mode", "Auto"))
        if mode == "Mouse":
            return False
        if mode == "Trackpad":
            return True
        now = time.perf_counter()
        pad = self._looks_like_trackpad(e)
        if not pad and now - self._last_pad < self.LATCH:
            pad = True                   # a precision touchpad can send an exact 120 in mid-swipe
        if pad:
            self._last_pad = now
        return pad

    @staticmethod
    def _looks_like_trackpad(e):
        if e.phase() != Qt.NoScrollPhase:
            return True                  # macOS trackpads (and Magic Mouse), Wayland touchpads
        dev = e.device()
        if dev is not None and dev.type() == QInputDevice.DeviceType.TouchPad:
            return True
        if sys.platform == "darwin":
            return False                 # macOS gives a plain wheel a pixelDelta too
        if not e.pixelDelta().isNull():
            return True
        if sys.platform == "win32":
            a = e.angleDelta()
            return a.x() % 120 != 0 or a.y() % 120 != 0
        return False

    # ------------------------------------------------------------------ wheel
    def wheel(self, e):
        s = self.owner.settings
        if not self.is_trackpad(e):
            self._mouse_wheel(e)
            return
        if e.phase() == Qt.ScrollMomentum:
            # the glide after the fingers lift: nice for scrolling a page, but in a 3D view it keeps turning the
            # model after you stopped, which makes it hard to stop on the view you wanted
            return
        if e.modifiers() & Qt.ControlModifier:
            self._pinch_wheel(e)             # Windows turns a pinch into Ctrl + wheel
            return
        d = e.pixelDelta()
        if d.isNull():
            a = e.angleDelta()
            d = QPointF(a.x() * 0.5, a.y() * 0.5)      # 120 = one wheel notch, about 60 px of scrolling
        else:
            d = QPointF(d)
        if d.x() == 0 and d.y() == 0:
            return
        k = float(s.get("trackpad_swipe_sensitivity", 1.0))
        if s.get("trackpad_invert"):
            k = -k
        pan = str(s.get("trackpad_swipe", "Orbit")) == "Pan"
        if e.modifiers() & Qt.ShiftModifier:
            pan = not pan
        c = self.owner.camera
        if pan:
            dpr = self.owner.devicePixelRatioF()
            kp = float(s.get("pan_sensitivity", 1.0)) * k
            c.pan(d.x() * dpr * kp, d.y() * dpr * kp, self.owner.height() * dpr)
        else:
            ko = float(s.get("orbit_sensitivity", 0.35)) * k
            c.orbit(d.x() * ko, d.y() * ko)
        self.framed = False
        self.owner.update()

    def _mouse_wheel(self, e):
        s = self.owner.settings
        steps = e.angleDelta().y() / 120.0
        if steps == 0:
            return
        if s.get("invert_zoom"):
            steps = -steps
        factor = 0.87 ** (steps * float(s.get("zoom_sensitivity", 1.0)))
        point = self._zoom_point(e.position(), hold=False)
        self.owner.camera.dolly(factor, point)
        self.framed = False
        self.owner.update()

    def _pinch_wheel(self, e):
        a = e.angleDelta()
        steps = (a.y() or a.x()) / 120.0
        if steps:
            self.zoom(0.87 ** (steps * float(self.owner.settings.get("trackpad_pinch_sensitivity", 1.0))),
                      e.position())

    # ------------------------------------------------------------------ gestures
    def zoom(self, factor, pos):
        self.owner.camera.dolly(factor, self._zoom_point(pos, hold=True))
        self.framed = False
        self.owner.update()

    def _zoom_point(self, pos, hold):
        if not self.owner.settings.get("zoom_to_cursor", True):
            return None
        fn = getattr(self.owner, "gesture_zoom_point", None)
        if fn is None:
            return None
        if not hold:
            return fn(pos)
        now = time.perf_counter()
        if now - self._pivot_time > self.PIVOT_HOLD:
            self._pivot = fn(pos)            # one pick per pinch, not one per frame
        self._pivot_time = now
        return self._pivot

    def native(self, e):
        """Handle a QNativeGestureEvent; returns True when it was used."""
        g = e.gestureType()
        s = self.owner.settings
        if g == Qt.ZoomNativeGesture:
            # value is the change in magnification since the last event: +0.01 is 1 % bigger
            v = float(e.value()) * float(s.get("trackpad_pinch_sensitivity", 1.0))
            if v:
                self.zoom(math.exp(-v), e.position())
            return True
        if g == Qt.RotateNativeGesture:
            v = float(e.value())               # degrees, anticlockwise positive
            if v:
                self.owner.camera.orbit(-v * float(s.get("trackpad_swipe_sensitivity", 1.0)), 0.0)
                self.framed = False
                self.owner.update()
            return True
        if g == Qt.SmartZoomNativeGesture:
            fn = getattr(self.owner, "gesture_home", None)
            if fn is not None:
                fn(self)
            return True
        if g in (Qt.BeginNativeGesture, Qt.EndNativeGesture):
            self._pivot_time = -1.0
            return True
        return False


class Overlay(QWidget):
    def __init__(self, viewport):
        super().__init__(viewport)
        self.vp = viewport
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WA_NoSystemBackground)
        self.setAttribute(Qt.WA_TranslucentBackground)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.TextAntialiasing)
        try:
            self.vp.paint_overlay(p)
        finally:
            p.end()


class AtlasViewportCore:
    """The whole-body atlas view apart from drawing: camera, input, picking, labels, sections, overlay painting.

    Mixed in front of the widget that draws: Viewport (OpenGL, below) or app.gpu.atlas_viewport.WgpuAtlasViewport
    (wgpu, GpuWidget). Each supplies the renderer (``_attach_renderer``) and the frame target (``_frame_target``);
    make_atlas_viewport chooses between them."""
    _scene_paints_overlay = False      # OpenGL needs a separate child update after paintGL

    structureClicked = Signal(int, object)
    structureDoubleClicked = Signal(int)
    labelsOpenChanged = Signal(bool)
    labelsModeChanged = Signal(bool)
    searchMarkerHovered = Signal(int)
    hoverChanged = Signal(int)
    contextMenuRequested = Signal(int, QPoint)
    frameTimed = Signal(float)
    glReady = Signal()
    historyRequested = Signal(int)
    measureChanged = Signal(str)

    def __init__(self, ds, state, settings, parent=None):
        super().__init__(parent)
        self.ds = ds
        self.state = state
        self.settings = settings
        self.camera = OrbitCamera(settings.get("fov", 32.0))
        self.renderer = None
        self.ctx = None
        self._fbo = None
        self._fbo_id = None
        self._state_dirty = True
        self._pick_frame_key = None
        self.clip_on = [False, False, False]
        self.clip_pos = [0.0, 0.0, 0.9]
        self.clip_flip = [False, False, False]
        self.clip_mode = 0
        self.radiology_slice = False
        self._radiology_label_groups = None
        self._section_label_names = {}
        self.clip_axes = [(1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0)]
        self._press = None
        self._last = None
        self._button = None
        self._moved = False
        self._pivot_pending = False
        self._last_hover_pick = 0.0
        self.hover_pos = None
        self.landmark_hosts = []
        self.focus_landmark = None
        self._lm_cache = []
        self._landmark_depths = None
        self._atlas_layout = None
        self._atlas_hits = None
        self._landmark_focus_last = None
        self._label_specimen_bounds = None
        self._structure_labels = []
        self._structure_label_dot_rects = []
        self._structure_label_rects = []
        self._structure_label_open = set()
        self._structure_label_hover = None
        self._structure_label_focus = None
        self._structure_label_signature = ()
        self._structure_label_number_ids = ()
        self._structure_label_selected = set()
        self._structure_label_all_requested = False
        self._structure_label_metadata = {}
        self._radiology_labels_on = False
        self._lesson_labels_on = None  # temporary lesson choice; None restores ordinary atlas preference
        self._labels_all_open_last = False
        self._on_body_search_entries = []
        self.on_body_search_markers = []  # [(rank, sid, x, y, title)] from actual ID-buffer hits
        self._on_body_search_rects = []
        self._on_body_search_key = None
        self._on_body_search_active = (None, None)
        self.section = None            # SectionIndex, attached by the main window
        self.section_anchors = []      # [(sid, anchor_xyz, weight)] on the current cut face
        self._reference_anchors = []   # the same for a radiology case's labels on an uncut (projection) view
        self._reference_key = None
        self._reference_timer = QTimer(self)
        self._reference_timer.setSingleShot(True)
        self._reference_timer.timeout.connect(self.update)
        self._section_geometry = None
        self.last_section_frame = None
        self._section_rects = []       # screen rectangles of the drawn labels, for clicking
        self.measure_mode = False
        self.measure_scale = 1.0       # metres per model unit (micro models set their own)
        self.measure_points = []       # world points of the current measurement chain
        self.sectionChanged = None     # callback(list) so a panel can list what the cut passes through
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setAccessibleName("Anatomy atlas")
        self.setAccessibleDescription("Visible anatomy labels are numbered circles. Tab moves between circles; Space toggles a caption; Escape closes captions.")
        self.setMinimumSize(320, 240)
        self.overlay = Overlay(self)
        self._overlay_drawn = False
        self.auto_rotate = False
        self.touch = TrackpadInput(self)
        self.home_view = None          # what "home" means when it is not reset_view (a micro model's framing)
        self._last_frame_time = time.perf_counter()
        state.render_changed.connect(self._on_state)
        self.reset_view(animate=False)

    # ------------------------------------------------------------------ renderer lifecycle
    def _attach_renderer(self, renderer, geometry, info):
        """Start drawing with ``renderer``, made from ``geometry`` (vertices, indices), described by ``info``."""
        self._section_geometry = geometry      # kept: sections and label anchors reuse it
        self.renderer = renderer
        # Qt can recreate the context after reparenting the widget.
        self._fbo = self._pick_frame_key = None
        self._state_dirty = True
        self._landmark_depths = self._atlas_hits = self._cut_label_pixels = None
        self._reference_key = self._on_body_search_key = None
        self.gl_info = info

    def _physical_size(self):
        dpr = self.devicePixelRatioF()
        return round(self.width() * dpr), round(self.height() * dpr)

    def _render_size(self):
        """The rendered frame: the widget's pixels times the render_scale setting."""
        w, h = self._physical_size()
        scale = float(self.settings.get("render_scale", 1.0))
        return max(int(w * scale), 2), max(int(h * scale), 2)

    def _frame_key(self, size=None, clip=None):
        """Inputs to the ID/depth buffers, including changes awaiting Qt's next paint."""
        size = self._render_size() if size is None else size
        clip = self.clip_uniforms() if clip is None else clip
        # OrbitCamera's complete pose is cheaper to snapshot than rebuilding
        # its basis, view and projection. Copy mutable inputs by value.
        c = self.camera
        return (size, tuple(c.target), c.distance, c.yaw, c.pitch, c.fov,
                _clip_key(clip), self.radiology_slice,
                getattr(self.renderer, "anim_t", None), repr(self.settings))

    def paintGL(self):
        if self.renderer is None:
            return
        t0 = time.perf_counter()
        dt = min(t0 - self._last_frame_time, 0.1)
        self._last_frame_time = t0
        animating = self.camera.update()
        if self.auto_rotate and self._press is None:
            self.camera.yaw += math.radians(float(self.settings.get("auto_rotate_speed", 20.0))) * dt
            animating = True
        w, h = self._physical_size()
        size = self._render_size()
        self.renderer.resize(*size)
        self.renderer.screen_size = (w, h)
        if self._state_dirty:
            self.renderer.update_state(self.state.build_texture())
            self._state_dirty = False
        target = self._frame_target(w, h)
        from .ui.wall_background import viewport_background
        clip = self.clip_uniforms()
        self.renderer.render(target, self.camera, viewport_background(self, self.settings), clip,
                             hover_id=self.state.hovered, has_selection=bool(self.state.selected),
                             radiology_slice=self.radiology_slice)
        self._pick_frame_key = self._frame_key(size, clip) if self.renderer.frame_ok else None
        self._update_landmarks()
        self._update_reference_anchors()
        self._update_structure_labels()
        if getattr(self, '_caption_fit_pending', False) and not self.camera.animating:
            self._caption_fit_pending = False
            from .ui.label_rails import reserve_caption_space
            reserve_caption_space(self)
        self._update_on_body_search()
        self.frameTimed.emit((time.perf_counter() - t0) * 1000.0)
        if not self._scene_paints_overlay and (self._overlay_drawn or self._overlay_visible()):
            self.overlay.update()
        if animating:
            self.update()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.overlay.setGeometry(self.rect())

    def _on_state(self):
        self._state_dirty = True
        self.update()

    # ------------------------------------------------------------------ clipping
    def set_radiology_section_labels(self, groups=None):
        """Temporary authored names/IDs for this case; never alter preferences.

        Each group is (display_text, structure_ids, surface_anchor[, at]). One physically intersecting,
        visible representative anchors each name; a group with ``at`` (a point on its structures) is drawn there
        when that point is visible, so several groups can name places on one structure. Rendering remains
        independent.
        None restores ordinary atlas labels; an empty list deliberately hides them.
        """
        self._radiology_label_groups = groups
        self._reference_timer.stop()
        self._radiology_labels_on = bool(groups)
        self._reference_anchors = []
        self._reference_key = None
        self._label_specimen_bounds = None
        self._structure_label_signature = ()
        self._structure_label_number_ids = ()
        self._structure_label_open.clear()
        self._structure_label_all_requested = False
        self._structure_label_focus = None
        self._structure_label_hover = None
        self._section_label_names = {}
        self.refresh_section()
        self.labelsModeChanged.emit(self.labels_on)
        self._publish_labels_open_state()
        self.update()

    def set_radiology_slice(self, enabled: bool) -> None:
        """Render a single section plane without anatomy surfaces behind it."""
        self.radiology_slice = bool(enabled)
        if not enabled:
            had_labels = self._radiology_label_groups is not None
            self._radiology_label_groups = None
            self._section_label_names = {}
            if had_labels:
                self.refresh_section()
                self.labelsModeChanged.emit(self.labels_on)
        self.update()

    def scene_bounds(self):
        return self.ds.scene_bbox[0], self.ds.scene_bbox[1]

    def clip_uniforms(self):
        planes = []
        for i, normal in enumerate(self.clip_axes):
            sign = -1.0 if self.clip_flip[i] else 1.0
            n = tuple(sign * float(x) for x in normal)
            # The point on each plane has just one nonzero coordinate.
            planes.append((*n, -n[self.CLIP_AXIS[i]] * float(self.clip_pos[i])))
        return planes, self.clip_on, self.clip_mode

    # ------------------------------------------------------------------ camera helpers
    def aspect(self):
        return max(self.width(), 1) / max(self.height(), 1)

    def duration(self):
        return float(self.settings.get("camera_duration", 0.55))

    def reset_view(self, animate=True):
        bmin, bmax = self.scene_bounds()
        center = (bmin + bmax) / 2
        radius = float(np.linalg.norm(bmax - bmin) / 2)
        # The atlas is drawn behind floating navigation and tools. Home framing
        # must leave their top/bottom clearance even on a short laptop display.
        usable_height = max(.5, (self.height() - 144) / max(1, self.height()))
        dist = self.camera.fit_distance(radius * 0.95 / usable_height,
                                        self.aspect() if self.width() > 10 else 1.6)
        if animate:
            self.camera.animate_to(center, dist, 0.0, 0.0, self.duration())
        else:
            self.camera.target, self.camera.distance, self.camera.yaw, self.camera.pitch = center, dist, 0.0, 0.0
        self.update()

    def set_view(self, name):
        yaw, pitch = VIEWS[name]
        self.camera.animate_to(self.camera.target, self.camera.distance, yaw, pitch, self.duration())
        self.update()

    def frame_structures(self, sids, duration=None, view=None):
        """Frame a set of structures, optionally swinging to a named view in the same move."""
        b = self.ds.bounds_of(sids)
        if b is None:
            return
        yaw, pitch = VIEWS[view] if view in VIEWS else (None, None)
        aspect = self.aspect() * (.60 if self.lesson_label_mode_active else 1.0)
        self.camera.frame_bounds(b[0], b[1], aspect, yaw=yaw, pitch=pitch,
                                 duration=self.duration() if duration is None else duration)
        self.update()

    def frame_point(self, point, radius):
        self.camera.animate_to(np.asarray(point), self.camera.fit_distance(radius, self.aspect()),
                               self.camera.yaw, self.camera.pitch, self.duration())
        self.update()

    def frame_section(self, view=None):
        """Frame actual cut intersections rather than the full lengths of their meshes."""
        if not self.radiology_slice or sum(self.clip_on) != 1:
            return False
        from .section import plane_bounds
        if self._section_geometry is None:
            self._section_geometry = self.ds.load_geometry()
        plane = self.clip_uniforms()[0][self.clip_on.index(True)]
        started = time.perf_counter()
        bounds = plane_bounds(self.ds, *self._section_geometry, self.state.visible_mask(), plane)
        if bounds is None:
            self.last_section_frame = {"contributors": [], "seconds": time.perf_counter() - started}
            return False
        lo, hi, contributors = bounds
        self.last_section_frame = {"bounds": [lo.tolist(), hi.tolist()], "contributors": contributors,
                                   "seconds": time.perf_counter() - started}
        yaw, pitch = VIEWS[view] if view in VIEWS else (None, None)
        self.camera.frame_plane_bounds(lo, hi, self.aspect()*.54, yaw, pitch, self.duration())
        self.update()
        return True

    def radiology_reference_ids(self, sids):
        """Visible reference surfaces that actually meet this physical section.

        Projection views retain their visible anatomical links. Section links
        use indexed triangles, never only whole-structure bounding boxes or
        approximate sample points. This does not imply patient registration.
        """
        visible = self.state.visible_mask()
        ids = list(dict.fromkeys(int(s) for s in sids if 0 <= int(s) < len(visible) and visible[int(s)]))
        if not self.radiology_slice or sum(self.clip_on) != 1 or not ids:
            return ids
        from .section import plane_bounds
        if self._section_geometry is None:
            self._section_geometry = self.ds.load_geometry()
        # Match the float32 plane actually uploaded to GLSL, including a
        # coplanar float32 surface; do not silently move the requested section.
        plane = tuple(np.asarray(self.clip_uniforms()[0][self.clip_on.index(True)],
                                 dtype=np.float32).astype(np.float64))
        key = (id(self._section_geometry), plane)
        if getattr(self, '_radiology_reference_key', None) != key:
            self._radiology_reference_key = key
            self._radiology_reference_members = {}
        membership = self._radiology_reference_members
        missing = [s for s in ids if s not in membership]
        if missing:
            mask = np.zeros(len(visible), dtype=bool)
            mask[missing] = True
            result = plane_bounds(self.ds, *self._section_geometry, mask, plane)
            contributors = set(result[2]) if result is not None else set()
            membership.update({s: s in contributors for s in missing})
        return [s for s in ids if membership[s]]

    def key_orbit(self, dx, dy):
        step = float(self.settings.get("key_orbit_step", 15.0))
        c = self.camera
        c.animate_to(c.target, c.distance, c.yaw - math.radians(dx * step),
                     max(-math.radians(89.5), min(math.radians(89.5), c.pitch + math.radians(dy * step))),
                     min(self.duration(), 0.25))
        self.update()

    def key_zoom(self, direction):
        c = self.camera
        c.animate_to(c.target, max(0.005, c.distance * (0.8 ** direction)), c.yaw, c.pitch, min(self.duration(), 0.2))
        self.update()

    def toggle_auto_rotate(self):
        self.auto_rotate = not self.auto_rotate
        self._last_frame_time = time.perf_counter()
        self.update()
        return self.auto_rotate

    # ------------------------------------------------------------------ picking
    def _gl_xy(self, pos):
        # Qt events use logical, top-left coordinates; the ID buffer uses its
        # actual (possibly reduced/fractional-DPI) dimensions and bottom-left.
        # Scale each axis independently and flip AFTER choosing the pixel row.
        w, h = self.renderer.size if self.renderer else self._physical_size()
        return (math.floor(pos.x() * w / max(self.width(), 1)),
                h - 1 - math.floor(pos.y() * h / max(self.height(), 1)))

    def _ensure_pick_frame(self):
        # A click/pinch may arrive before a queued repaint after an orbit,
        # hide, resize or scale change. Never read those previous ID/depth pixels.
        renderer = getattr(self, "renderer", None)
        if (self._state_dirty or self._pick_frame_key != self._frame_key()
                or (renderer is not None and not renderer.frame_ok)):
            self.paintGL()

    def pick_at(self, pos):
        if self.renderer is None:
            return -1
        self.makeCurrent()
        try:
            self._ensure_pick_frame()
            x, y = self._gl_xy(pos)
            sid = self.renderer.pick(x, y)
        finally:
            self.doneCurrent()
        return sid if 0 <= sid < self.ds.n and self.state.visible_mask()[sid] else -1

    def set_on_body_search(self, entries):
        """Show ranked SearchIndex entries as numbered markers on their actually visible anatomy.

        `entries` is the list of SearchEntry objects emitted by SearchPanel.resultsChanged. Groups
        are expanded through the dataset's real hierarchy. A marker is only kept if an ID-buffer
        probe hits that exact structure, so hidden, covered, or off-screen results have no false pin.
        """
        self._on_body_search_entries = list(entries or ())
        self._on_body_search_key = None
        self._on_body_search_active = (None, None)
        if not entries:
            self.on_body_search_markers = []
            self._on_body_search_rects = []
        self.update()

    def set_search_active(self, rank, target=None):
        self._on_body_search_active = (rank, target)
        self.overlay.update()

    def _update_on_body_search(self):
        entries = self._on_body_search_entries
        if not entries or self.renderer is None or not self.renderer.frame_ok:
            self.on_body_search_markers = []
            self._on_body_search_key = None
            return
        visible = self.state.visible_mask()
        resolved = []
        rank = 1
        for entry in entries:
            if getattr(entry, 'kind', '') not in ('structure', 'group', 'landmark'):
                continue
            entry_rank = rank
            rank += 1
            sids = list(getattr(entry, "sids", None) or ())
            node = getattr(entry, "node", None)
            if not sids and node in self.ds.nodes and self.ds.nodes[node].get("kind") == "group":
                sids = self.ds.node_structures(node)
            sids = [int(sid) for sid in sids if isinstance(sid, (int, np.integer)) and
                    0 <= int(sid) < self.ds.n and visible[int(sid)]]
            if not sids:
                continue
            title = str(getattr(entry, "title", self.ds.structures[sids[0]]["name"]))
            resolved.extend((entry_rank, sid, title) for sid in dict.fromkeys(sids[:4]))
            if rank > 12:
                break
        key = (_label_frame_key(self, visible), tuple(resolved))
        if key == self._on_body_search_key:
            return
        self._on_body_search_key = key
        if not resolved:
            self.on_body_search_markers = []
            return

        w, h = self.width(), self.height()
        # Project the same nine vectors per result together, using matrix-vector
        # products like project(). Corners behind the eye do not bound the grid.
        sids = np.array([sid for _, sid, _ in resolved])
        points = np.ones((len(sids), 9, 4))
        points[:, 0, :3] = self.ds.centroid[sids]
        points[:, 1:, :3] = np.where(_BOX_BITS, self.ds.bbox_max[sids, None], self.ds.bbox_min[sids, None])
        clip = (self.renderer.last_vp @ points[..., None])[..., 0]
        front = clip[..., 3] > 1e-6
        ndc = clip[..., :2] / np.maximum(clip[..., 3:4], 1e-6)
        sx = (ndc[..., 0] * .5 + .5) * w
        sy = (1 - (ndc[..., 1] * .5 + .5)) * h
        valid = front[:, 1:]
        x0 = np.maximum(1., sx[:, 1:].min(axis=1, where=valid, initial=np.inf))
        x1 = np.minimum(w - 1., sx[:, 1:].max(axis=1, where=valid, initial=-np.inf))
        y0 = np.maximum(1., sy[:, 1:].min(axis=1, where=valid, initial=np.inf))
        y1 = np.minimum(h - 1., sy[:, 1:].max(axis=1, where=valid, initial=-np.inf))
        owners = np.flatnonzero(front[:, 0] & (x0 < x1) & (y0 < y1))
        # Preserve owner, row, column order and the first hit on distance ties.
        xs = np.tile(np.linspace(x0[owners], x1[owners], 5, axis=1), (1, 5)).ravel()
        ys = np.repeat(np.linspace(y0[owners], y1[owners], 5, axis=1), 5, axis=1).ravel()
        hits = self.renderer.pick_many(_probe_pixels(xs, ys, w, h, self.renderer.size))
        if len(xs) and not any(hit >= 0 for hit in hits):
            self._on_body_search_key = None
        best = {}
        for i in np.flatnonzero(np.repeat(sids[owners], 25) == hits):
            owner = int(owners[i // 25])
            x, y, cx, cy = float(xs[i]), float(ys[i]), sx[owner, 0], sy[owner, 0]
            distance = (x - cx) ** 2 + (y - cy) ** 2
            if owner not in best or distance < best[owner][0]:
                best[owner] = (distance, x, y)
        self.on_body_search_markers = [
            (resolved[owner][0], resolved[owner][1], xy[1], xy[2], resolved[owner][2])
            for owner, xy in sorted(best.items())]
        separated=[]
        for marker in self.on_body_search_markers:
            if not any(marker[0]==old[0] and math.hypot(marker[2]-old[2],marker[3]-old[3])<28
                       for old in separated):
                separated.append(marker)
        self.on_body_search_markers=separated

    def world_at(self, pos):
        if self.renderer is None:
            return None
        self.makeCurrent()
        try:
            self._ensure_pick_frame()
            x, y = self._gl_xy(pos)
            return self.renderer.world_at(x, y)
        finally:
            self.doneCurrent()

    # ------------------------------------------------------------------ input
    BUTTONS = {"Left": Qt.LeftButton, "Right": Qt.RightButton, "Middle": Qt.MiddleButton}

    def section_label_at(self, pos):
        for rect, sid in self._section_rects:
            if rect.contains(pos):
                return sid
        return None

    def mousePressEvent(self, e):
        if e.button() in (Qt.BackButton, Qt.ForwardButton):
            self.historyRequested.emit(-1 if e.button() == Qt.BackButton else 1)
            return
        if e.button() == Qt.LeftButton:
            sid = self.on_body_search_at(e.position())
            if sid is not None:
                self.structureClicked.emit(int(sid), e.modifiers())
                return
            sid = self._structure_label_dot_at(e.position())
            if sid is not None:
                self._structure_label_all_requested = False
                if sid in self._structure_label_open:
                    self._structure_label_open.discard(sid)
                else:
                    self._structure_label_open.add(sid)
                self._publish_labels_open_state()
                self._structure_label_focus = sid
                self.setFocus(Qt.MouseFocusReason)
                self.overlay.update()
                return
            sid = self._structure_label_caption_at(e.position())
            if sid is not None:
                self.structureClicked.emit(int(self._structure_label_metadata.get(sid, (sid,))[0]), e.modifiers())
                return
            sid = self.section_label_at(e.position())
            if sid is not None:                       # clicking a section label picks that structure
                self.structureClicked.emit(int(sid), e.modifiers())
                return
            if self.measure_mode:
                hit = self.world_at(e.position())
                if hit is not None:
                    if len(self.measure_points) >= 2 and e.modifiers() & Qt.ShiftModifier:
                        pass                          # Shift keeps adding to the chain
                    elif len(self.measure_points) >= 2:
                        self.measure_points = []
                    self.measure_points.append(np.asarray(hit, dtype=np.float64))
                    self.measureChanged.emit(self.measure_text())
                    self.overlay.update()
                return
        self._press = e.position()
        self._last = e.position()
        self._button = e.button()
        self._moved = False
        self._pivot_pending = bool(self.settings.get("orbit_around_cursor")) and \
            self._button == self.BUTTONS.get(self.settings.get("orbit_button", "Left"))
        self.setFocus()

    def _repivot(self, pos):
        hit = self.world_at(pos)
        if hit is None:
            return
        c = self.camera
        c.update()
        eye = c.eye()
        offset = eye - hit
        dist = float(np.linalg.norm(offset))
        if dist < 1e-4:
            return
        c._anim = None
        c.target = hit
        c.distance = dist
        c.pitch = math.asin(max(-1.0, min(1.0, offset[1] / dist)))
        c.yaw = math.atan2(offset[0], offset[2])

    def mouseMoveEvent(self, e):
        pos = e.position()
        self.hover_pos = pos
        if self._press is not None:
            d = pos - self._last
            self._last = pos
            if (pos - self._press).manhattanLength() > 3:
                self._moved = True
            if not self._moved:
                return
            orbit_btn = self.BUTTONS.get(self.settings.get("orbit_button", "Left"), Qt.LeftButton)
            pan_btn = self.BUTTONS.get(self.settings.get("pan_button", "Right"), Qt.RightButton)
            shift = bool(e.modifiers() & Qt.ShiftModifier)
            if self._button == pan_btn or (shift and self._button == orbit_btn) or \
                    (self._button == Qt.MiddleButton and orbit_btn != Qt.MiddleButton):
                dpr = self.devicePixelRatioF()
                k = float(self.settings.get("pan_sensitivity", 1.0))
                self.camera.pan(d.x() * dpr * k, d.y() * dpr * k, self._physical_size()[1])
            elif self._button == orbit_btn:
                if self._pivot_pending:
                    self._pivot_pending = False
                    self._repivot(self._press)
                k = float(self.settings.get("orbit_sensitivity", 0.35))
                sx = -1 if self.settings.get("invert_orbit_x") else 1
                sy = -1 if self.settings.get("invert_orbit_y") else 1
                self.camera.orbit(d.x() * k * sx, d.y() * k * sy)
            if self.state.hovered != -1:
                self.state.set_hovered(-1)
                self.hoverChanged.emit(-1)
            self.update()
            return
        label_hover = self._structure_label_dot_at(pos)
        search_sid = self.on_body_search_at(pos)
        if search_sid is not None:
            rank = next((rank for rank,sid,*_ in self.on_body_search_markers if sid==search_sid),None)
            if rank is not None and rank != self._on_body_search_active[0]:
                self.searchMarkerHovered.emit(rank)
        label_changed = label_hover != self._structure_label_hover
        self._structure_label_hover = label_hover
        had_tooltip = self._hover_visible()
        now = time.perf_counter()
        if now - self._last_hover_pick > 0.03:
            self._last_hover_pick = now
            sid = self.pick_at(pos)
            if sid != self.state.hovered:
                self.state.set_hovered(sid)
                self.hoverChanged.emit(sid)
        if label_changed or had_tooltip or self._hover_visible():
            self.overlay.update()

    def mouseReleaseEvent(self, e):
        if self._press is None:
            # Dots, captions, search pins and measurements handle the press
            # themselves. They already invalidate the affected layer.
            return
        if not self._moved:
            sid = self.pick_at(e.position())
            if self._button == Qt.LeftButton:
                self.structureClicked.emit(sid, e.modifiers())
            elif self._button == Qt.RightButton:
                self.contextMenuRequested.emit(sid, e.globalPosition().toPoint())
        self._press = None
        self._moved = False
        # A pending last drag frame will still run. Only rotation and the
        # depth test suspended during landmark drags need a new GL frame.
        if self.auto_rotate or self._lm_cache:
            self.update()
        elif self._hover_visible():
            self.overlay.update()

    def mouseDoubleClickEvent(self, e):
        if e.button() == Qt.LeftButton:
            self.structureDoubleClicked.emit(self.pick_at(e.position()))

    def wheelEvent(self, e):
        self.touch.wheel(e)

    def event(self, e):
        if e.type() == QEvent.NativeGesture and self.touch.native(e):
            e.accept()
            return True
        return super().event(e)

    def gesture_zoom_point(self, pos):
        return self.world_at(pos)

    def gesture_home(self, touch):
        """Smart zoom: frame the selection, and go home on the next one (or straight home with nothing selected)."""
        if self.state.selected and not touch.framed:
            self.frame_structures(list(self.state.selected))
            touch.framed = True
        else:
            (self.home_view or self.reset_view)()
            touch.framed = False

    def leaveEvent(self, e):
        self.hover_pos = None
        self._structure_label_hover = None
        if self.state.hovered != -1:
            self.state.set_hovered(-1)
            self.hoverChanged.emit(-1)
        self.overlay.update()

    def focusNextPrevChild(self, next):
        if self.labels_on and self._structure_label_signature:
            return False
        return super().focusNextPrevChild(next)

    def keyPressEvent(self, e):
        ids = list(self._structure_label_number_ids or self._structure_label_signature)
        if e.key() == Qt.Key_Escape and (self._structure_label_open or self._structure_label_all_requested):
            self._structure_label_open.clear()
            self._structure_label_all_requested = False
            self._structure_label_focus = None
            self._structure_label_hover = None
            self._publish_labels_open_state()
            self.overlay.update()
            e.accept()
            return
        if ids and e.key() in (Qt.Key_Tab, Qt.Key_Backtab):
            reverse = e.key() == Qt.Key_Backtab or bool(e.modifiers() & Qt.ShiftModifier)
            if self._structure_label_focus not in ids:
                self._structure_label_focus = ids[-1] if reverse else ids[0]
            else:
                step = -1 if reverse else 1
                self._structure_label_focus = ids[(ids.index(self._structure_label_focus) + step) % len(ids)]
            self.setFocus(Qt.TabFocusReason)
            self.overlay.update()
            e.accept()
            return
        if (ids and self._structure_label_focus in ids and
                e.key() in (Qt.Key_Space, Qt.Key_Return, Qt.Key_Enter)):
            sid = self._structure_label_focus
            self._structure_label_all_requested = False
            if sid in self._structure_label_open:
                self._structure_label_open.discard(sid)
            else:
                self._structure_label_open.add(sid)
            self._publish_labels_open_state()
            self.overlay.update()
            e.accept()
            return
        super().keyPressEvent(e)

    # ------------------------------------------------------------------ overlay
    def project(self, world):
        if self.renderer is None:
            return None
        clip = self.renderer.last_vp @ np.array([world[0], world[1], world[2], 1.0])
        if clip[3] <= 1e-6:
            return None
        ndc = clip[:3] / clip[3]
        return ((ndc[0] * 0.5 + 0.5) * self.width(), (1 - (ndc[1] * 0.5 + 0.5)) * self.height(), ndc[2] * 0.5 + 0.5)

    def _update_landmarks(self):
        items = []
        if (self.settings.get("show_landmarks", True) and (self.landmark_hosts or self.focus_landmark is not None)
                and self.labels_on and not self._on_body_search_entries
                and self._radiology_label_groups is None and not any(self.clip_on) and self.renderer.frame_ok):
            idxs = []
            for sid in self.landmark_hosts:
                idxs.extend(self.ds.landmarks_of.get(sid, ()))
            if self.focus_landmark is not None and self.focus_landmark not in idxs:
                idxs.append(self.focus_landmark)
            idxs = idxs[:int(self.settings.get('max_landmarks', 60))]
            vis = self.state.visible_mask()
            near, far = self.camera.near_far()
            probes = []
            for i in idxs:
                lm = self.ds.landmarks[i]
                if not vis[lm["sid"]]:
                    continue
                pr = self.project(lm["anchor"])
                if pr is None or not (0 <= pr[0] < self.width() and 0 <= pr[1] < self.height()):
                    continue
                probes.append((i, pr))
            depths = []
            if probes and self._press is None:
                pixels = tuple(self._gl_xy(QPointF(pr[0], pr[1])) for _, pr in probes)
                key = (_label_frame_key(self, vis), pixels)
                if self._landmark_depths is not None and self._landmark_depths[0] == key:
                    depths = self._landmark_depths[1]
                else:
                    depths = self.renderer.depths_at(pixels)
                    # A failed read must get a fresh opportunity on the next frame.
                    self._landmark_depths = (key, depths) if depths and None not in depths else None

            def lin(d):
                z = d * 2 - 1
                return 2 * near * far / (far + near - z * (far - near))

            prev = {i: occ for i, _, occ in self._lm_cache}
            for k, (i, pr) in enumerate(probes):
                if depths:
                    sd = depths[k]
                    occluded = sd is not None and sd < 1.0 and lin(pr[2]) - lin(sd) > 0.004 + 0.012 * self.camera.distance
                else:
                    occluded = prev.get(i, False)
                items.append((i, pr, occluded))
        self._lm_cache = items

    @property
    def labels_on(self):
        """Current room's label choice, with ordinary atlas preference underneath."""
        if self._radiology_label_groups is not None:
            return self._radiology_labels_on
        if self.lesson_label_mode_active:
            return bool(self._lesson_labels_on)
        return bool(self.settings.get("show_structure_labels", False))

    @labels_on.setter
    def labels_on(self, enabled):
        self.set_labels_on(enabled)

    @property
    def lesson_label_mode_active(self):
        return self._lesson_labels_on is not None

    def set_lesson_label_mode(self, active):
        """Start an atlas lesson with labels on; restore its ordinary choice on exit.

        Repeated header updates preserve a user's temporary lesson toggle. This
        room state never writes the stored show_structure_labels preference.
        """
        active = bool(active)
        if active == self.lesson_label_mode_active:
            return
        self._lesson_labels_on = True if active else None
        self._structure_labels = []
        self._structure_label_signature = ()
        self._structure_label_number_ids = ()
        self._structure_label_open.clear()
        self._structure_label_all_requested = False
        self._structure_label_dot_rects = []
        self._structure_label_rects = []
        self._structure_label_focus = self._structure_label_hover = None
        self._structure_label_selected = set()
        self._landmark_focus_last = None
        self._publish_labels_open_state()
        self.labelsModeChanged.emit(self.labels_on)
        self.update()
        self.overlay.update()

    def set_labels_on(self, enabled):
        """Set the atlas label mode; the dock pair uses the same API as model-view labels."""
        enabled = bool(enabled)
        if enabled == self.labels_on:
            return
        if self._radiology_label_groups is not None:
            self._radiology_labels_on = enabled
        elif self.lesson_label_mode_active:
            self._lesson_labels_on = enabled
        else:
            self.settings["show_structure_labels"] = enabled
        self._structure_label_signature = ()
        if not enabled:
            self._structure_label_open.clear()
            self._structure_label_all_requested = False
            self._structure_label_dot_rects = []
            self._structure_label_rects = []
        self._publish_labels_open_state()
        self.labelsModeChanged.emit(self.labels_on)
        self.update()
        self.overlay.update()

    def show_all_labels(self, enabled=True):
        """Open or close captions for all currently projected, actually visible structures."""
        if enabled and not self._structure_label_all_requested:
            self._caption_fit_pending = True
            self.update()
        elif not enabled:
            self._caption_fit_pending = False
        self._structure_label_all_requested = bool(enabled)
        if enabled:
            ids = self._structure_label_number_ids or tuple(sid for sid, *_ in self._structure_labels)
            self._structure_label_open.update(ids)
        else:
            self._structure_label_open.clear()
            self._structure_label_focus = None
            self._structure_label_hover = None
        self._publish_labels_open_state()
        self.overlay.update()

    def labels_all_open(self):
        if not self.labels_on:
            return False
        ids = set(self._structure_label_number_ids or
                  (sid for sid, *_ in self._structure_labels))
        return bool(ids) and ids.issubset(self._structure_label_open)

    def _publish_labels_open_state(self):
        """Notify the dock only when the current label set changes Show all/Hide all state."""
        current = self.labels_all_open()
        if current == self._labels_all_open_last:
            return
        self._labels_all_open_last = current
        self.labelsOpenChanged.emit(current)

    def _structure_label_dot_at(self, pos):
        for rect, sid in reversed(self._structure_label_dot_rects):
            if rect.contains(pos):
                return sid
        return None

    def _structure_label_caption_at(self, pos):
        for rect, sid in reversed(self._structure_label_rects):
            if rect.contains(pos):
                return sid
        return None

    def _sync_structure_label_set(self):
        signature = tuple(sorted((key for key, *_ in self._structure_labels), key=str))
        changed = signature != self._structure_label_signature
        if changed:
            self._structure_label_signature = signature
            self._structure_label_number_ids = ()
            self._structure_label_open.intersection_update(signature)
        selected = set(int(sid) for sid in self.state.selected)
        newly_selected = selected if changed else selected - self._structure_label_selected
        self._structure_label_open.update(key for key in signature
            if self._structure_label_metadata.get(key, (key,))[0] in newly_selected
            and not (isinstance(key, tuple) and key[0] == "landmark"))
        if self._structure_label_all_requested:
            self._structure_label_open.update(signature)
        focus_key = ("landmark", self.focus_landmark)
        if self.focus_landmark != self._landmark_focus_last and focus_key in signature:
            self._structure_label_open.add(focus_key)
        self._landmark_focus_last = self.focus_landmark
        self._structure_label_selected = selected
        self._publish_labels_open_state()

    def _update_structure_labels(self):
        self._structure_labels = []
        self._structure_label_metadata = {}
        if not self.labels_on or self._on_body_search_entries or not self.renderer.frame_ok:
            return
        if self.active_section() is not None:
            self._update_cut_pixel_labels()
            self._sync_structure_label_set()
            return
        if self._radiology_label_groups is not None:
            for index, (sid, anchor, _weight, text) in enumerate(self._reference_anchors):
                point = self.project(anchor)
                if point is None or not (0 <= point[0] < self.width() and 0 <= point[1] < self.height()):
                    continue
                text = text or self.ds.structures[sid]["name"]
                match = re.match(r"^(\d+)\s{2,}(.+)$", text)
                text, number = (match.group(2), int(match.group(1))) if match else (text, None)
                key = ("section", int(sid), text, index)
                self._structure_labels.append((key, float(point[0]), float(point[1])))
                self._structure_label_metadata[key] = (int(sid), text, number)
            self._sync_structure_label_set()
            return
        mask = self.state.visible_mask()
        scope = getattr(self, '_lesson_label_scope', None) if self.lesson_label_mode_active else None
        layout_key = (mask.tobytes(), tuple(self.state.selected), frozenset(scope) if scope else None)
        if self._atlas_layout is None or self._atlas_layout[0] != layout_key:
            # Only visibility, lesson scope and selection affect the world-space
            # priority order and bounds. Keep a single layout across camera moves.
            visible = np.flatnonzero(mask)
            if scope:
                visible = visible[np.isin(visible, tuple(scope))]
            if len(visible):
                lo, hi = self.ds.bbox_min[visible], self.ds.bbox_max[visible]
                sizes = np.linalg.norm(hi - lo, axis=1)
                picked = np.isin(visible, np.asarray(self.state.selected, dtype=np.int64))
                visible = visible[np.lexsort((-sizes, ~picked))]
                points = np.column_stack((self.ds.centroid[visible], np.ones(len(visible))))
                low, high = lo.min(axis=0), hi.max(axis=0)
                corners = [(x, y, z) for x in (low[0], high[0]) for y in (low[1], high[1])
                           for z in (low[2], high[2])]
                self._atlas_layout = layout_key, visible, points, corners
            else:
                self._atlas_layout = layout_key, visible, None, None
        _, visible, points, corners = self._atlas_layout
        if not len(visible):
            self._structure_label_signature = ()
            self._structure_label_number_ids = ()
            self._structure_label_open.clear()
            self._publish_labels_open_state()
            return
        limit = max(0, int(self.settings.get("max_landmarks", 60)))
        key = (_label_frame_key(self, mask), layout_key, limit)
        if self._atlas_hits is not None and self._atlas_hits[0] == key:
            self._structure_labels = list(self._atlas_hits[1])
            self._label_specimen_bounds = self._atlas_hits[2]
        else:
            # Only the first 3 * limit on-screen points are ever probed.
            # Try a prefix in priority order, expanding to all if zoomed in.
            count = len(points)
            prefix = min(count, max(256, limit * 4))
            for end in (prefix, count):
                clip = points[:end] @ self.renderer.last_vp.T
                ndc = clip[:, :3] / np.maximum(clip[:, 3:4], 1e-6)
                on_screen = (clip[:, 3] > 1e-6) & np.all(np.abs(ndc) <= 1, axis=1)
                indices = np.flatnonzero(on_screen)[:limit * 3]
                if len(indices) == limit * 3 or end == count:
                    break
            w, h = self.width(), self.height()
            x = (ndc[indices, 0] * .5 + .5) * w
            y = (1 - (ndc[indices, 1] * .5 + .5)) * h
            found = self.renderer.pick_many(_probe_pixels(x, y, w, h, self.renderer.size))
            matches = np.flatnonzero(visible[indices] == found)[:limit]
            self._structure_labels = [(int(visible[indices[i]]), x[i], y[i]) for i in matches]
            # The entire specimen determines the rail positions, even when
            # only a handful of structures have a visible centroid.
            projected = [point for corner in corners if (point := self.project(corner)) is not None]
            if projected:
                xs, ys, _ = zip(*projected)
                self._label_specimen_bounds = min(xs), min(ys), max(xs), max(ys)
            # pick_many returns all misses on a failed read. Don't persist that
            # ambiguous result, or reuse a previous view's bounds behind the eye.
            self._atlas_hits = ((key, tuple(self._structure_labels), self._label_specimen_bounds)
                                if projected and (not len(indices) or any(hit >= 0 for hit in found)) else None)

        # Landmarks are annotation occurrences, not a second card renderer.
        # Hidden anchors stay hidden unless the user explicitly focused one.
        for index, point, occluded in self._lm_cache:
            if occluded and index != self.focus_landmark:
                continue
            landmark = self.ds.landmarks[index]
            if scope and int(landmark['sid']) not in scope:
                continue
            key = ("landmark", index)
            self._structure_labels.append((key, float(point[0]), float(point[1])))
            self._structure_label_metadata[key] = (int(landmark["sid"]), landmark["name"], None)
        self._sync_structure_label_set()

    def _update_cut_pixel_labels(self):
        """Name tissue at an actual rendered cut pixel, never a slab centroid.

        Surface-sample averages can land in a hole or in a different organ, and
        can admit a small gland that the clipping plane removed altogether.
        The renderer's ID image is the authority for what is physically shown.
        """
        scope = getattr(self, '_lesson_label_scope', None) if self.lesson_label_mode_active else None
        key = (_label_frame_key(self, self.state.visible_mask()), _group_key(self._radiology_label_groups),
               tuple(sid for sid, *_ in self.section_anchors), frozenset(scope) if scope else None)
        cached=getattr(self,'_cut_label_pixels',None)
        if cached is not None and cached[0]==key:
            self._structure_labels=list(cached[1]);self._structure_label_metadata=dict(cached[2])
            self._label_specimen_bounds=cached[3]
            return
        from scipy.ndimage import distance_transform_edt, label
        rw,rh=self.renderer.size
        step=max(1,int(min(rw,rh)/650))
        ids=self.renderer.read_id_image(1)
        if ids is None:return
        # GL readback starts at the bottom; Qt overlay coordinates start at the top.
        ids=ids[::-1, :][::step, ::step]
        regions = _id_regions(ids)
        bounds = _image_bounds(ids, regions)
        self._label_specimen_bounds = None
        if bounds:
            left, top, right, bottom = bounds
            self._label_specimen_bounds = (left*step/rw*self.width(), top*step/rh*self.height(),
                                           right*step/rw*self.width(), bottom*step/rh*self.height())
        if self._radiology_label_groups is not None:
            entries=[(g[0],g[1],g[3] if len(g)>3 else None) for g in self._radiology_label_groups]
        else:
            entries=[(self.ds.structures[sid]['name'],[sid],None) for sid,*_ in self.section_anchors]
            if scope:entries=[entry for entry in entries if entry[1][0] in scope]
        # Authored groups often share fallback members. Reuse each member's
        # eligibility while placing labels from this fixed sampled image.
        member_eligible = {}
        full = (slice(0, ids.shape[0]), slice(0, ids.shape[1]))

        def region_for(member):
            return full if regions is None or member < 0 else regions.get(member)

        def has_pixels(member):
            member=int(member)
            if member not in member_eligible:
                area = region_for(member)
                member_eligible[member] = area is not None and np.count_nonzero(ids[area] == member+1) >= 3
            return member_eligible[member]
        for index,(text,members,pin) in enumerate(entries):
            # Respect an authored preferred anatomical member before its fallbacks.
            sid=next((int(s) for s in members if has_pixels(s)),None)
            if sid is None:continue
            at=self.project(pin) if pin is not None else None
            if at is not None:
                px=int(at[0]/max(1,self.width())*rw/step);py=int(at[1]/max(1,self.height())*rh/step)
            else:px=py=-1
            if 0<=py<ids.shape[0] and 0<=px<ids.shape[1] and int(ids[py,px])-1 in members:
                sid=int(ids[py,px])-1
            elif at is not None:
                # Keep an authored pin near its anatomical location if it falls
                # in a lumen or between sampled pixels. Do not relocate it to
                # an unrelated end of the first fallback vessel.
                nearest=[]
                for member in members:
                    member=int(member)
                    if not member_eligible.get(member,True):continue
                    area = region_for(member)
                    if area is None:
                        member_eligible[member] = False
                        continue
                    my, mx = np.nonzero(ids[area] == member+1)
                    member_eligible[member]=len(mx)>=3
                    if len(mx)>=3:
                        nearest.append((float(np.min((mx+area[1].start-px)**2 +
                                                     (my+area[0].start-py)**2)),member))
                if nearest:sid=min(nearest)[1]
            if 0<=py<ids.shape[0] and 0<=px<ids.shape[1] and ids[py,px]==sid+1:
                y,x=py,px
            else:
                area = region_for(sid)
                if area is full:
                    mask = ids == sid+1
                    my, mx = np.nonzero(mask)
                    x0, x1 = int(mx.min()), int(mx.max())+1
                    y0, y1 = int(my.min()), int(my.max())+1
                    patch = mask[y0:y1, x0:x1]
                else:
                    y0, y1 = area[0].start, area[0].stop
                    x0, x1 = area[1].start, area[1].stop
                    patch = ids[area] == sid+1
                components,count=label(patch)
                if count>1:patch=components==(np.argmax(np.bincount(components.ravel())[1:])+1)
                distance=distance_transform_edt(np.pad(patch,1))[1:-1,1:-1]
                gy,gx=np.ogrid[y0:y1,x0:x1]
                if at is not None:
                    distance=np.where(patch,1/(1+np.sqrt((gx-px)**2+(gy-py)**2))+.002*distance,0)
                # Two authored numbers can refer to different points on one
                # fallback organ; retain independently clickable markers.
                screen_x, screen_y = gx*step/rw*self.width(), gy*step/rh*self.height()
                for _,old_x,old_y in self._structure_labels:
                    if (screen_x[0, 0] - old_x >= 24 or old_x - screen_x[0, -1] >= 24 or
                            screen_y[0, 0] - old_y >= 24 or old_y - screen_y[-1, 0] >= 24):
                        continue
                    distance[((screen_x-old_x)**2+(screen_y-old_y)**2)<24**2]=0
                if not distance.any():distance=distance_transform_edt(np.pad(patch,1))[1:-1,1:-1]
                y,x=np.unravel_index(int(np.argmax(distance)),distance.shape)
                y+=y0;x+=x0
            match=re.match(r'^(\d+)\s{2,}(.+)$',text)
            caption,number=(match.group(2),int(match.group(1))) if match else (text,None)
            occurrence=('section',sid,caption,index)
            self._structure_labels.append((occurrence,float((x*step+.5)/rw*self.width()),float((y*step+.5)/rh*self.height())))
            self._structure_label_metadata[occurrence]=(sid,caption,number)
        self._cut_label_pixels=(key,list(self._structure_labels),dict(self._structure_label_metadata),self._label_specimen_bounds)

    def _paint_structure_labels(self, p):
        """The shared Dock pair circles and rails, including radiology cut faces."""
        from .ui.label_rails import paint_label_rails
        self._structure_label_dot_rects = []
        self._structure_label_rects = []
        if not self.labels_on or self._on_body_search_entries:
            return
        rows, numbers = [], {}
        for key, x, y in self._structure_labels:
            sid, text, number = self._structure_label_metadata.get(key,
                (key, self.ds.structures[key]["name"] if isinstance(key, int) else "", None))
            rows.append((key, sid, x, y, text))
            if number is not None:
                numbers[key] = number
        font = QFont(self.font())
        font.setPointSizeF(float(self.settings.get("label_size", 8.6)))
        zones = None
        if self.lesson_label_mode_active or self._radiology_label_groups is not None:
            wall = max(120, self.width()*.23)
            top = 104 if self._radiology_label_groups is not None else 32
            zones = {-1:(20,top,wall,max(1,self.height()-top-80)),
                      1:(self.width()-wall-20,top,wall,max(1,self.height()-top-80))}
        self._structure_label_number_ids, self._structure_label_dot_rects, self._structure_label_rects = paint_label_rails(
            p, (self.width(), self.height()), font, rows, self._structure_label_number_ids,
            self._structure_label_open, set(int(sid) for sid in self.state.selected),
            self._structure_label_hover, self._structure_label_focus if self.hasFocus() else None, numbers,
            specimen_bounds=self._label_specimen_bounds,
            insets=getattr(self, "label_stage_insets", (16, 24, 16, 24)), caption_zones=zones)

    def on_body_search_at(self, pos):
        for rect, sid in reversed(self._on_body_search_rects):
            if rect.contains(pos):
                return sid
        return None

    def _paint_on_body_search(self, p):
        self._on_body_search_rects = []
        if not self._on_body_search_entries or not self.on_body_search_markers:
            return
        p.save()
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.TextAntialiasing)
        font = QFont(self.font())
        font.setPointSizeF(max(8.0, float(self.settings.get("label_size", 8.6))))
        font.setBold(True)
        p.setFont(font)
        active_rank, target = self._on_body_search_active
        grouped = {}
        for rank, sid, x, y, title in self.on_body_search_markers:
            grouped.setdefault((rank, sid), (x, y, title))
        for (rank, sid), (x, y, _title) in grouped.items():
            center = QPointF(x, y)
            selected = sid in self.state.selected
            p.setPen(QPen(theme.qc(theme.palette()['leader']), 1.0))
            p.setBrush(theme.qc(theme.ACCENT if selected else theme.CANVAS))
            p.drawEllipse(center, 9.0, 9.0)
            p.setPen(theme.qc(theme.ON_ACCENT if selected else theme.TEXT))
            p.drawText(QRectF(x - 9, y - 9, 18, 18), Qt.AlignCenter, str(rank))
            if rank == active_rank:
                p.setPen(QPen(theme.qc(theme.TEXT),1.0));p.setBrush(Qt.NoBrush)
                p.drawEllipse(center,12.0,12.0)
            self._on_body_search_rects.append((QRectF(x - 15, y - 15, 30, 30), sid))
        if active_rank and target is not None:
            anchors=[(x,y) for (rank,_sid),(x,y,_title) in grouped.items() if rank==active_rank]
            if anchors:
                x,y=min(anchors,key=lambda xy:(xy[0]-target.x())**2+(xy[1]-target.y())**2)
                dx,dy=target.x()-x,target.y()-y
                distance=max(1,math.hypot(dx,dy))
                p.setPen(QPen(theme.qc(theme.palette()['leader']),1.0))
                p.drawLine(QPointF(x+dx*13/distance,y+dy*13/distance),
                           QPointF(target.x()-dx*13/distance,target.y()-dy*13/distance))
        p.restore()

    # ------------------------------------------------------------------ labelled cross-section
    CLIP_AXIS = (0, 2, 1)              # sagittal -> x, coronal -> z, transverse -> y

    def active_section(self):
        """(clip index, world axis, position) of the plane to label, or None."""
        for i in range(3):
            if self.clip_on[i]:
                return i, self.CLIP_AXIS[i], float(self.clip_pos[i])
        return None

    def _radiology_surface_anchor(self, sid, axis, value, fallback):
        """Put a wall label on an exact triangle/plane intersection, not its lumen."""
        if self._section_geometry is None:
            self._section_geometry = self.ds.load_geometry()
        key = (id(self._section_geometry), axis, value)
        if getattr(self, "_radiology_anchor_key", None) != key:
            self._radiology_anchor_key = key
            self._radiology_anchors = {}
        if sid not in self._radiology_anchors:
            vertices, indices = self._section_geometry
            dtype = np.dtype([("pos", "<f4", 3), ("nrm", "<f4", 3),
                              ("obj", "<u2"), ("mat", "<u2")])
            positions = np.frombuffer(vertices, dtype=dtype)["pos"]
            triangles = np.frombuffer(indices, dtype="<u4")
            part = self.ds.structures[sid]
            points = positions[triangles[part["i_start"]:part["i_start"] + part["i_count"]].reshape(-1, 3)].astype(np.float64)
            distance = points[:, :, axis] - value
            intersections = []
            for a, b in ((0, 1), (1, 2), (2, 0)):
                da, db = distance[:, a], distance[:, b]
                crossed = ((da < 0) & (db > 0)) | ((da > 0) & (db < 0))
                if crossed.any():
                    t = da[crossed] / (da[crossed] - db[crossed])
                    intersections.append(points[crossed, a] + t[:, None] * (points[crossed, b] - points[crossed, a]))
            anchor = np.asarray(fallback, dtype=float)
            if intersections:
                cut = np.concatenate(intersections)
                anchor = cut[np.argmin(np.sum((cut - cut.mean(axis=0)) ** 2, axis=1))]
                anchor[axis] = value
            self._radiology_anchors[sid] = anchor
        return self._radiology_anchors[sid]

    def refresh_section(self):
        """Recompute what the active cross-section cuts through. Cheap enough to follow the slider."""
        plane = self.active_section()
        if plane is None or self.section is None or not self.settings.get("section_labels", True):
            changed = bool(self.section_anchors)
            self.section_anchors = []
            if changed and self.sectionChanged:
                self.sectionChanged([])
            return
        if not self.section.ready:
            self.section.start()
            return
        _, axis, value = plane
        limit = int(self.settings.get("max_section_labels", 22))
        self._section_label_names = {}
        self._section_texts = []          # a radiology case's name per anchor (pinned labels can share a structure)
        if self._radiology_label_groups is None:
            self.section_anchors = self.section.cut(axis, value, self.state.visible_mask(), limit=limit)
        else:
            visible = self.state.visible_mask()
            groups = [(g[0], self.radiology_reference_ids(g[1]), g[2], g[3] if len(g) > 3 else None)
                      for g in self._radiology_label_groups]
            mask = np.zeros(self.ds.n, dtype=bool)
            for _text, ids, _surface, _at in groups:
                mask[ids] = True
            anchors = self.section.cut(axis, value, visible & mask, limit=self.ds.n)
            by_sid = {sid: (sid, anchor, weight) for sid, anchor, weight in anchors}
            self.section_anchors = []
            for text, ids, surface, at in groups:
                candidates = [by_sid[sid] for sid in ids if sid in by_sid]
                if candidates:
                    item = max(candidates, key=lambda x: x[2])
                    if at is not None:                 # pinned: its point, laid onto this cut
                        point = np.asarray(at, dtype=float).copy()
                        point[axis] = value
                        self.section_anchors.append((item[0], point, item[2]))
                        self._section_texts.append(text)
                        self._section_label_names.setdefault(item[0], text)
                        continue
                    if surface:
                        item = (item[0], self._radiology_surface_anchor(item[0], axis, value, item[1]), item[2])
                    if item[0] not in self._section_label_names:
                        self.section_anchors.append(item)
                        self._section_texts.append(text)
                        self._section_label_names[item[0]] = text
        if self.sectionChanged:
            self.sectionChanged(self.section_anchors)

    def _update_reference_anchors(self):
        """A radiology case's labels on an uncut view: each name points at the pixel deepest inside the largest
        visible patch of its structures, so a label never points at anatomy that is hidden or behind another."""
        groups = self._radiology_label_groups
        if not groups or self.active_section() is not None or not self.renderer.frame_ok:
            if self._reference_anchors:
                self._reference_anchors = []
            if self._reference_timer.isActive():
                self._reference_timer.stop()
            self._reference_key = None
            return
        key = (_label_frame_key(self, self.state.visible_mask()), _group_key(groups), tuple(self.state.selected))
        if key == self._reference_key:
            if self._reference_timer.isActive():
                self._reference_timer.stop()
                self._reference_pending = key
            return
        # Retain a single wake-up for the latest pose. A singleShot per frame
        # would itself keep requesting new GL frames while the view settles.
        now = time.perf_counter()
        if key != getattr(self, "_reference_pending", None):
            self._reference_pending, self._reference_pending_at = key, now
            self._reference_timer.start(170)
            return
        if now - self._reference_pending_at < 0.15:
            if not self._reference_timer.isActive():
                self._reference_timer.start(170)
            return
        self._reference_timer.stop()
        rw, rh = self.renderer.size
        step = max(1, int(round(min(rw, rh) / 480)))
        ids = self.renderer.read_id_image(step)
        self._reference_key = key if ids is not None else None
        if ids is not None:
            regions = _id_regions(ids)
            bounds = _image_bounds(ids, regions)
            if bounds:
                x0, y0, x1, y1 = bounds
                self._label_specimen_bounds = (float(x0 * step) / rw * self.width(),
                    float(max(0, rh-y1*step)) / rh * self.height(),
                    float(min(rw, x1 * step)) / rw * self.width(),
                    float(rh-y0*step) / rh * self.height())
        anchors, names = [], {}
        if ids is not None:
            from scipy.ndimage import distance_transform_edt, label
            for group in groups:
                text, sids = group[0], group[1]
                if len(group) > 3:
                    # pinned: drawn at its point when one of its structures is what shows there; a covered point
                    # falls back to the structure's largest visible patch below, like an unpinned label
                    sid = self._visible_pin(group[3], sids, ids, step)
                    if sid is None:
                        # see-through structures never reach the id image; a pin on one names it even when an
                        # earlier label already claimed that structure
                        sid = self._see_through_member(sids, group[3], ids, step)
                    if sid is not None:
                        anchors.append((sid, np.asarray(group[3], dtype=float), 1.0, text))
                        names.setdefault(sid, text)
                        continue
                members = np.asarray([s + 1 for s in sids if s not in names], dtype=np.int32)
                if not len(members):
                    continue
                # Include one real background pixel around the union wherever
                # available. This preserves the full-image distance transform,
                # including along borders where no exterior pixels exist.
                x0 = y0 = 0
                if regions is None:
                    mask = np.isin(ids, members)
                else:
                    bounds = _region_union([regions[s-1] for s in members if s-1 in regions])
                    mask = None
                    if bounds:
                        left, bottom, right, top = bounds
                        x0, y0 = max(0, left-1), max(0, bottom-1)
                        mask = np.isin(ids[y0:top+1, x0:right+1], members)
                if mask is None or not mask.any():
                    # see-through anatomy (a translucent finding, or a structure x-ray mode ghosts) never reaches
                    # the opaque id pass: name it at its pin or its centre when that is on screen and uncovered
                    sid = self._see_through_member(members - 1, group[3] if len(group) > 3 else None, ids, step)
                    if sid is not None:
                        point = group[3] if len(group) > 3 else self.ds.centroid[sid]
                        anchors.append((sid, np.asarray(point, dtype=float).copy(), 1.0, text))
                        names[sid] = text
                    continue
                parts, count = label(mask)
                if count > 1:
                    mask = parts == (np.argmax(np.bincount(parts.ravel())[1:]) + 1)
                depth = distance_transform_edt(mask)
                y, x = np.unravel_index(int(np.argmax(depth)), depth.shape)
                y, x = y + y0, x + x0
                sid = int(ids[y, x]) - 1
                point = self.renderer.world_at(x * step + step // 2, y * step + step // 2)
                if point is None or sid in names:
                    continue
                anchors.append((sid, np.asarray(point, dtype=float), float(mask.sum()), text))
                names[sid] = text
        self._reference_anchors = anchors
        self._reference_names = names

    def _see_through_member(self, sids, at, ids, step):
        """The first of ``sids`` that is visible, drawn see-through and in view, or None. See-through is a finding
        whose material is translucent, or a structure x-ray mode ghosts (it never reaches the opaque id image). A
        ghosted structure whose point sits behind a nearer solid surface is skipped; a translucent finding is not."""
        visible = self.state.visible_mask()
        ghost = self.state.ghost_focus
        for sid in (int(s) for s in sids):
            if not visible[sid]:
                continue
            s = self.ds.structures[sid]
            finding = s.get("system") == "findings"
            if finding and float(self.ds.materials[s["material"]].get("alpha", 1.0)) < 1.0:
                glass = True
            elif ghost is not None and not ghost[sid]:
                glass = False
            else:
                continue
            point = self.ds.centroid[sid] if at is None else np.asarray(at, dtype=float)
            clip = self.renderer.last_vp @ np.append(point, 1.0)
            if not (clip[3] > 1e-6 and np.all(np.abs(clip[:3] / clip[3]) <= 1.0)):
                continue
            if glass or not self._covered_by_solid(clip, ids, step):
                return sid
        return None

    def _covered_by_solid(self, clip, ids, step):
        """True when a solid surface lies nearer than the clip-space point ``clip`` at its pixel of the id image
        (rows run bottom-up)."""
        rw, rh = self.renderer.size
        col = int((clip[0] / clip[3] * 0.5 + 0.5) * rw) // step
        row = int((clip[1] / clip[3] * 0.5 + 0.5) * rh) // step
        if not (0 <= row < ids.shape[0] and 0 <= col < ids.shape[1]) or int(ids[row, col]) == 0:
            return False
        solid = self.renderer.world_at(col * step + step // 2, row * step + step // 2)
        if solid is None:
            return False
        sc = self.renderer.last_vp @ np.append(np.asarray(solid, dtype=float), 1.0)
        return bool(sc[3] > 1e-6 and sc[2] / sc[3] < clip[2] / clip[3] - 0.002)

    def _visible_pin(self, at, sids, ids, step):
        """The structure of ``sids`` seen at the pixel of point ``at`` (or right beside it) in the id image whose
        rows run bottom-up, or None when the point is off screen or something else covers it."""
        clip = self.renderer.last_vp @ np.array([at[0], at[1], at[2], 1.0])
        if clip[3] <= 1e-6:
            return None
        rw, rh = self.renderer.size
        col = int((clip[0] / clip[3] * 0.5 + 0.5) * rw) // step
        row = int((clip[1] / clip[3] * 0.5 + 0.5) * rh) // step
        if not (0 <= row < ids.shape[0] and 0 <= col < ids.shape[1]):
            return None
        near = ids[max(row - 1, 0):row + 2, max(col - 1, 0):col + 2].ravel()
        wanted = set(int(s) + 1 for s in sids)
        hits = [int(v) for v in near if int(v) in wanted]
        if not hits:
            return None
        here = int(ids[row, col])
        return (here if here in wanted else hits[0]) - 1

    def _paint_section_labels(self, p, dark):
        # Exact section/reference anchors now feed the interactive numbered layer.
        self._section_rects = []

    # ------------------------------------------------------------------ measuring
    def set_measure(self, on):
        self.measure_mode = bool(on)
        if not on:
            self.measure_points = []
        self.setCursor(Qt.CrossCursor if on else Qt.ArrowCursor)
        self.measureChanged.emit(self.measure_text())
        self.overlay.update()

    def clear_measure(self):
        self.measure_points = []
        self.measureChanged.emit(self.measure_text())
        self.overlay.update()

    def _length_text(self, units):
        if not self.measure_scale:                  # a model with no known real size: relative lengths only
            return f"{units * 50:.1f} % of the model's width"
        mm = units * self.measure_scale * 1000.0
        if mm < 1.0:
            return f"{mm * 1000:.0f} µm"
        return f"{mm:.1f} mm" if mm < 100 else f"{mm / 10:.1f} cm"

    def measure_text(self):
        pts = self.measure_points
        if not self.measure_mode:
            return ""
        if len(pts) < 2:
            return "Measuring: click two points on the model. Shift+click adds another leg; Esc clears."
        total = sum(float(np.linalg.norm(pts[i + 1] - pts[i])) for i in range(len(pts) - 1))
        direct = float(np.linalg.norm(pts[-1] - pts[0]))
        out = f"{self._length_text(total)}"
        if len(pts) > 2:
            out += f" along {len(pts) - 1} legs · {self._length_text(direct)} straight line"
            a, b, c = pts[-3], pts[-2], pts[-1]
            v1, v2 = a - b, c - b
            n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
            if n1 > 1e-9 and n2 > 1e-9:
                ang = math.degrees(math.acos(float(np.clip(np.dot(v1, v2) / (n1 * n2), -1, 1))))
                out += f" · angle {ang:.0f}°"
        return out

    def _paint_measure(self, p, dark):
        pts = self.measure_points
        if not pts:
            return
        screen = [self.project(q) for q in pts]
        if any(s is None for s in screen):
            return
        accent = QColor(255, 196, 84)
        p.setPen(QPen(accent, 1.6))
        for i in range(len(screen) - 1):
            a, b = screen[i], screen[i + 1]
            p.drawLine(QPointF(a[0], a[1]), QPointF(b[0], b[1]))
        p.setBrush(accent)
        p.setPen(Qt.NoPen)
        for sc in screen:
            p.drawEllipse(QPointF(sc[0], sc[1]), 4.0, 4.0)
        font = QFont(self.font())
        font.setPointSizeF(float(self.settings.get("label_size", 8.6)) + 0.6)
        font.setBold(True)
        p.setFont(font)
        fm = QFontMetricsF(font)
        for i in range(len(screen) - 1):
            a, b = screen[i], screen[i + 1]
            text = self._length_text(float(np.linalg.norm(pts[i + 1] - pts[i])))
            mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
            rect = QRectF(mx - fm.horizontalAdvance(text) / 2 - 6, my - fm.height() / 2 - 12,
                          fm.horizontalAdvance(text) + 12, fm.height() + 4)
            p.setPen(QPen(accent, 1.0))
            p.setBrush(QColor("#f2f6f8"))
            p.drawRoundedRect(rect, 8, 8)
            p.setPen(QColor("#263b47"))
            p.drawText(rect, Qt.AlignCenter, text)

    def _hover_visible(self):
        return (self.state.hovered >= 0 and self.hover_pos is not None and self._press is None
                and self.settings.get("show_hover_tooltip", True))

    def _overlay_visible(self):
        return bool(self._structure_labels or self.on_body_search_markers or self.measure_points
                    or self.settings.get("show_gizmo", False) or self._hover_visible())

    def paint_overlay(self, p: QPainter):
        self._overlay_drawn = self._overlay_visible()
        dark = self.settings.get("dark_background", True)
        self._paint_section_labels(p, dark)
        self._paint_structure_labels(p)
        self._paint_on_body_search(p)
        self._paint_measure(p, dark)
        if self.settings.get("show_gizmo", False):
            self._paint_gizmo(p, dark)
        self._paint_hover(p)

    def _paint_gizmo(self, p, dark):
        right, up, back = self.camera.basis()
        cx, cy, r = 52.0, self.height() - 52.0, 32.0
        axes = [((1, 0, 0), "L", QColor(232, 93, 93)), ((-1, 0, 0), "R", QColor(232, 93, 93)),
                ((0, 1, 0), "S", QColor(120, 200, 110)), ((0, -1, 0), "I", QColor(120, 200, 110)),
                ((0, 0, 1), "A", QColor(90, 160, 240)), ((0, 0, -1), "P", QColor(90, 160, 240))]
        items = []
        for v, label, col in axes:
            v = np.array(v, dtype=float)
            sx, sy, sz = np.dot(v, right), np.dot(v, up), np.dot(v, back)
            items.append((sz, cx + sx * r, cy - sy * r, label, col, v.sum() > 0))
        items.sort(key=lambda t: t[0])
        p.setPen(QPen(theme.qc(theme.BORDER, 90), 1.0) if dark else Qt.NoPen)
        p.setBrush(QColor(11, 16, 22, 180) if dark else QColor(255, 255, 255, 180))
        p.drawEllipse(QPointF(cx, cy), r + 14, r + 14)
        font = QFont(self.font())
        font.setPointSizeF(8.0)
        font.setBold(True)
        p.setFont(font)
        for sz, x, y, label, col, positive in items:
            c = QColor(col)
            c.setAlpha(255 if sz > -0.2 else 130)
            p.setPen(QPen(c, 2.0))
            p.drawLine(QPointF(cx, cy), QPointF(x, y))
            p.setPen(Qt.NoPen)
            p.setBrush(c)
            rad = 9.0
            p.drawEllipse(QPointF(x, y), rad, rad)
            p.setPen(QColor(15, 15, 15))
            p.drawText(QRectF(x - rad, y - rad, rad * 2, rad * 2), Qt.AlignCenter, label)

    def _paint_hover(self, p):
        sid = self.state.hovered
        if not self._hover_visible():
            return
        s = self.ds.structures[sid]
        text = s["name"] + (f" ({s['side'].lower()})" if s["side"] else "")
        sub = self.ds.systems[self.ds.system_of[sid]]["name"]
        font = QFont(self.font())
        font.setPointSizeF(9.5)
        font.setBold(True)
        small = QFont(self.font())
        small.setPointSizeF(8.0)
        fm, fm2 = QFontMetricsF(font), QFontMetricsF(small)
        w = max(fm.horizontalAdvance(text), fm2.horizontalAdvance(sub)) + 22
        h = fm.height() + fm2.height() + 10
        x = self.hover_pos.x() + 16
        y = self.hover_pos.y() + 18
        if x + w > self.width() - 4:
            x = self.hover_pos.x() - w - 12
        if y + h > self.height() - 4:
            y = self.hover_pos.y() - h - 12
        rect = QRectF(x, y, w, h)
        path = QPainterPath()
        path.addRoundedRect(rect, 8, 8)
        p.save()
        p.setBrush(Qt.NoBrush)
        p.fillPath(path, QColor("#f2f6f8"))
        p.setPen(QPen(QColor("#8096a5"), 1.0))
        p.drawPath(path)
        col = self.ds.systems[self.ds.system_of[sid]]["color"]
        p.fillRect(QRectF(x, y + 5, 3, h - 10), QColor.fromRgbF(*col))
        p.setPen(QColor("#263b47"))
        p.setFont(font)
        p.drawText(QRectF(x + 11, y + 4, w, fm.height()), Qt.AlignLeft | Qt.AlignVCenter, text)
        p.setPen(QColor("#526570"))
        p.setFont(small)
        p.drawText(QRectF(x + 11, y + 5 + fm.height(), w, fm2.height()), Qt.AlignLeft | Qt.AlignVCenter, sub)
        p.restore()


class Viewport(AtlasViewportCore, QOpenGLWidget):
    """The atlas view on OpenGL: moderngl in a QOpenGLWidget (app/renderer.py)."""

    def initializeGL(self):
        self.ctx = moderngl.create_context()
        vertices, indices = self.ds.load_geometry()
        renderer = Renderer(self.ctx, self.ds, vertices, indices, cap_depth=getattr(self.ds, "cap_depth", False))
        self._attach_renderer(renderer, (vertices, indices),
                              f"{self.ctx.info['GL_RENDERER']} · OpenGL {self.ctx.info['GL_VERSION'].split(' ')[0]}")
        self.glReady.emit()

    def _frame_target(self, w, h):
        fbo_id = self.defaultFramebufferObject()
        # detect_framebuffer records the widget size at that moment (it is a small one on the first paint), so it is
        # detected again when the size changes.
        if self._fbo is None or (fbo_id, w, h) != self._fbo_id:
            self._fbo = self.ctx.detect_framebuffer(fbo_id)
            self._fbo_id = (fbo_id, w, h)
        return self._fbo


def atlas_backend(settings):
    """"opengl", "wgpu" or "auto" for the atlas view: ANATOMY_ATLAS_RENDERER, then the atlas_renderer setting, else
    "auto" prefers wgpu on macOS, integrated graphics and discrete Windows GPUs with direct presentation.
    Discrete GPUs without that path stay on OpenGL. A missing cluster cache or renderer failure also falls
    back to OpenGL (app/gpu/atlas_viewport.try_create)."""
    for value in (os.environ.get("ANATOMY_ATLAS_RENDERER"), settings.get("atlas_renderer")):
        value = str(value or "").strip().lower()
        if value in ("opengl", "wgpu", "auto"):
            return value
    return "auto"


def make_atlas_viewport(ds, state, settings):
    """The atlas view: WgpuAtlasViewport when atlas_backend chooses wgpu and it starts (the adapter, the cluster cache and
    a first frame work), else the OpenGL Viewport. The view carries renderer_label, renderer_note (why the fast renderer
    did not start; empty when OpenGL was the choice) and atlas_lod_cold (the cluster cache is still to be built:
    app/__main__.py builds it in the background after start-up, for the next launch)."""
    note, cold = "", False
    backend = atlas_backend(settings)
    if backend != "opengl":
        try:
            from .gpu.atlas_viewport import try_create
        except ImportError as exc:
            view, note = None, str(exc)
        else:
            view, note, cold = try_create(ds, state, settings, auto=backend == "auto")
        if view is not None:
            view.renderer_label, view.renderer_note, view.atlas_lod_cold = "Fast renderer", "", False
            return view
    view = Viewport(ds, state, settings)
    view.renderer_label, view.renderer_note, view.atlas_lod_cold = "Standard renderer", note, cold
    return view
