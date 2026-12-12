"""A 3D model in a tab of its own: the model viewer.

Every model opens here - the in-house GLB models (the heart, the cardiac muscle block, the kidney with its
nephron), the procedural microanatomy models. The view is app/viewer/viewport.py; this
widget adds the parts list, the model's own views and states, the cut-away and cross-sections, labels, tissue
opacity, separated parts, the animation controls and the Details panel, and gives lessons and practice the same
hooks the old microanatomy view did (``part_ids``, ``focus_parts``, ``set_practice``).
"""
import html
import logging
import os
import re
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
from PySide6.QtCore import QTimer, Qt, QUrl, Signal
from PySide6.QtGui import QActionGroup
from PySide6.QtWidgets import (QCheckBox, QComboBox, QHBoxLayout, QLabel, QLineEdit, QMenu, QPushButton, QSlider,
                               QScrollArea, QSplitter, QGridLayout, QToolButton, QVBoxLayout, QWidget, QWidgetAction)

from ..actions import key_text
from ..config import DEFAULT_SETTINGS
from ..state import SceneState
from ..terminology import american_text
from ..viewer.dataset import ModelDataset
from ..viewer.part_guide import load_part_guide
from ..viewer.viewport import SECTION_NAMES, ModelViewport
from . import theme
from .flow import FlowLayout
from .outline import Outline, OutlineItem
from .search_panel import normalized
from .model_presentation import chooser_views, structure_family_title, view_title

ROLE = Qt.UserRole + 1
_LOG = logging.getLogger(__name__)
_wgpu_fallback_logged = False


def tissue_opacity(model, model_id, percent=100):
    """Viewer multipliers, leaving source materials and geometry untouched.

    The released cardiac NPZ stores its endomysial sleeves as opaque parts and
    does not flag them as bulk tissue. Give that enclosing tissue a translucent
    opening state while retaining any alpha authored by other model versions.
    """
    layers = np.array([bool(getattr(item, "bulk", False)) for item in model.items], dtype=bool)
    alpha = np.ones(len(model.items), dtype=np.float32)
    if model_id == "cardiac_muscle":
        for index, item in enumerate(model.items):
            if (str(getattr(item, "group", "")).casefold() == "endomysium"
                    or str(getattr(item, "key", "")).casefold().startswith("endomysium__")):
                layers[index] = True
                authored = any(getattr(part.look, "translucent", False)
                               or getattr(part.look, "alpha", 1.0) < 0.999
                               for part in getattr(item, "parts", ()))
                if not authored:
                    alpha[index] = 0.24
    alpha[layers] *= percent / 100.0
    return layers, alpha


def renderer_backend(settings):
    """"opengl" or "wgpu". The ANATOMY_RENDERER environment variable wins, then an explicit renderer_backend entry,
    then the fast_renderer setting (Settings > Display; on by default, see config.DEFAULT_SETTINGS)."""
    for value in (os.environ.get("ANATOMY_RENDERER"), settings.get("renderer_backend")):
        value = str(value or "").strip().lower()
        if value in ("opengl", "wgpu"):
            return value
    fast = settings.get("fast_renderer")
    if fast is None:
        fast = DEFAULT_SETTINGS["fast_renderer"]
    return "wgpu" if fast else "opengl"


def make_viewport(model, state, settings, entry, parent):
    """The 3D view for a model. With the wgpu backend chosen, the device, renderer and a first small frame are tried
    here, before the caller wires the widget up; on any failure the OpenGL viewport is built instead and the reason is
    logged once. With the default setting this is exactly ModelViewport(...). The view carries renderer_label and
    renderer_note (why the fast renderer did not start, when it was asked for) for the status-bar readout."""
    global _wgpu_fallback_logged
    note = ""
    if renderer_backend(settings) == "wgpu":
        view = None
        try:
            from ..gpu.viewport import WgpuModelViewport
            view = WgpuModelViewport(model, state, settings, entry, parent=parent)
            view.probe()
            view.renderer_label, view.renderer_note = "Fast renderer", ""
            return view
        except Exception as exc:                       # noqa: BLE001 - any wgpu problem means "use OpenGL"
            if view is not None:
                view.dispose()
            note = str(exc) or type(exc).__name__
            if not _wgpu_fallback_logged:
                _wgpu_fallback_logged = True
                _LOG.warning("wgpu renderer unavailable, using OpenGL: %s", exc)
    if getattr(model, "_gpu_page_attempt", None) is not None:
        # A failed wgpu start or a backend switch can leave the worker's mappings unconsumed.
        from ..gpu.prep import discard_pages
        discard_pages(model)
    view = ModelViewport(model, state, settings, entry, parent=parent)
    view.renderer_label, view.renderer_note = "Standard renderer", note
    return view


def frame_rate(stamps, gap=0.25):
    """Frames per second over the latest unbroken run of frame times (seconds, oldest first); None when fewer than
    three frames follow each other within ``gap``, as when the view redraws once."""
    run = list(stamps[-1:])
    for t in reversed(stamps[:-1]):
        if run[-1] - t > gap:
            break
        run.append(t)
    if len(run) < 3 or run[0] <= run[-1]:
        return None
    return (len(run) - 1) / (run[0] - run[-1])


def perf_readout(view, draw_ms, fps):
    """(text, tooltip) of the status-bar readout for a model's 3D view: which renderer draws it, the frame rate while
    the picture is changing (the draw time otherwise) and the triangles sent for the last frame."""
    label, note = view.renderer_label, view.renderer_note
    drawn = getattr(view.renderer, "drawn_tris", None)
    parts = [f"{label} (fast renderer did not start)" if note else label,
             f"{fps:.0f} fps" if fps else f"draw {draw_ms:.1f} ms"]
    if drawn is not None:
        parts.append(f"{drawn:,} triangles drawn")
    w, h = view._render_size()
    rs = getattr(view, "rsettings", None)       # model views: MSAA; the atlas view: FXAA on a render-scaled frame
    aa = (f"{rs.msaa}x anti-aliasing" if rs is not None
          else "FXAA anti-aliasing" if view.settings.get("fxaa", True) else "no anti-aliasing")
    tip = [getattr(view, "gl_info", "") or label,
           f"{w} × {h} pixels, {aa}",
           f"Draw work on the processor: {draw_ms:.1f} ms a frame",
           "Frame rate is measured while the picture is changing and keeps its last reading while idle.",
           "Triangles drawn: solid parts sent to the graphics card for the last frame, after off-screen parts are "
           "skipped and distant parts use reduced detail."]
    if note:
        tip.append(f"The fast renderer did not start: {note}")
    return " · ".join(parts), "\n".join(tip)


FAMILY_MIN = 6       # copies of one structure that share a parts row; fewer stay as their own rows ("zone 1-3")


PLURALS = {"cell": "cells", "nucleus": "nuclei", "granule": "granules", "border": "borders", "chorda": "chordae",
           "disc": "discs", "capillary": "capillaries", "zone": "zones", "cardiomyocyte": "cardiomyocytes",
           "vesicle": "vesicles", "fibre": "fibres", "tributary": "tributaries"}


def family_title(pattern):
    """A family's row title: its name pattern without the numbers, its last word plural where that is a known noun
    ("Lining cell # nucleus" -> "Lining cell nuclei"), so the count beside it never reads as a cell number."""
    text = re.sub(r"\s*#\s*", " ", pattern.replace("_", " "))
    text = re.sub(r"\s+", " ", re.sub(r"\(\s*\)", "", text)).strip(" -–,")
    head, _, last = text.rpartition(" ")
    plural = PLURALS.get(last.casefold())
    if plural:
        text = f"{head} {plural}".strip() if head else plural
    return text[:1].upper() + text[1:]


def structure_families(names):
    """The rows for one group's parts, in first-seen order, as (title, [positions], counted):
    - a kind of structure whose names differ only by numbers ("Lining cell 12", "Lining cell 13", ...) once it has
      FAMILY_MIN copies, titled without the numbers and shown with its count;
    - parts sharing one name (a structure and the cover that closes its cut face), titled by that name, uncounted;
    - else (None, [position], False) for a part of its own."""
    numbered = [re.sub(r"\d+", "#", name) for name in names]
    by_pattern, by_name = {}, {}
    for n, (name, key) in enumerate(zip(names, numbered)):
        by_pattern.setdefault(key, []).append(n)
        by_name.setdefault(name, []).append(n)
    rows, seen = [], set()
    for n, (name, key) in enumerate(zip(names, numbered)):
        if "#" in key and len(by_pattern[key]) >= FAMILY_MIN:
            if ("#", key) not in seen:
                seen.add(("#", key))
                rows.append((family_title(key), by_pattern[key], True))
        elif len(by_name[name]) > 1:
            if ("=", name) not in seen:
                seen.add(("=", name))
                rows.append((name, by_name[name], False))
        else:
            rows.append((None, [n], False))
    return rows


def esc(s):
    return html.escape(str(s or ""), quote=True)


def brief(text, limit=260):
    """A long summary cut to its first sentences for the side panel, where the parts list needs the room."""
    if len(text) <= limit:
        return text
    cut = text.rfind(". ", 0, limit)
    return text[:cut + 1] if cut > 40 else text[:limit - 1].rstrip() + "…"


def model_intro(entry):
    """Keep source/build notes in Details while the scene header describes what to explore."""
    summary = str(getattr(entry, "summary", "") or "")
    if getattr(entry, "id", None) == "kidney_nephron" and any(
        phrase in summary.casefold()
        for phrase in ("teaching bundle", "preserved gross", "independent section", "normalization")
    ):
        return "Explore the kidney’s gross anatomy, renal vessels and nephron structures."
    return brief(summary, 150)


def catalogue_overview_name(model):
    """Prefer a whole-scene camera over a saved specialty opening in the catalogue.

    Keep the author's camera and visibility record intact. Models with a broad
    opening under another name (a folded wall or an anterior eye) retain it.
    Explicit lesson, practice and reference views do not use this resolver.
    """
    cameras = getattr(model, "cameras", {})
    names = [name for name in getattr(model, "camera_order", ()) if name in cameras]
    names.extend(name for name in cameras if name not in names)
    start = getattr(model, "sidecar", {}).get("start_view")
    overviews = []
    for name in names:
        title = re.sub(r"^\d+\s*[.:\-]?\s*", "", name).casefold().strip()
        if ":" not in title and (title in {"overview", "whole model", "whole block", "whole node", "home"}
                                or title.endswith(" overview") or title.startswith("family overview")):
            overviews.append(name)
    if start in overviews:
        return start
    return next(iter(overviews), start if start in cameras else next(iter(names), None))


def install_catalogue_home(model, model_id, *, cutaway=False):
    """Add a whole teaching-display view without changing any authored preset.

    Detached insets belong in the catalogue opening. Restoration covers still
    leave their teaching windows open; the kidney's separately registered
    source export remains available in its own named views. The heart keeps
    its explicitly requested Overview mask.
    """
    overview = catalogue_overview_name(model)
    if not getattr(model, "sidecar", {}).get("local_library") or model_id == "whole_heart":
        return overview
    if overview is None:
        return None
    record = deepcopy(model.cameras[overview])
    opening_angles = {
        "female_reproductive": (45.0, 18.0),
        "skeletal_muscle": (65.0, 18.0),
        "stomach_wall": (15.0, 18.0),
    }
    if model_id in opening_angles:
        # Face the exposed teaching surfaces while retaining the full model.
        yaw, pitch = np.radians(opening_angles[model_id])
        target = np.asarray(record["target"], dtype=float)
        distance = np.linalg.norm(np.asarray(record["position"], dtype=float) - target)
        direction = np.array([np.cos(pitch)*np.sin(yaw), np.sin(pitch), np.cos(pitch)*np.cos(yaw)])
        record["position"] = (target + distance*direction).tolist()
        record["up"] = [0, 1, 0]
    authored_hidden = set(record.get("hidden") or ())
    hidden = []
    for item in model.items:
        key = str(item.key)
        name = key.casefold()
        cover = key in authored_hidden and any(text in name for text in
            ("restoration cover", "dissection cover", "anterior cover:", "wall cover", "cytoplasmic caps"))
        source_export = model_id == "kidney_nephron" and key.startswith("Source section /")
        if cover or source_export:
            hidden.append(key)
    # These specimens already expose their teaching anatomy in the geometry.
    # An additional corner cut removes useful detail from their opening view.
    cutaway = cutaway and model_id not in {"skeletal_muscle", "stomach_wall", "duodenum"}
    record.update(hidden=hidden, cut_on=bool(cutaway), group="Overview",
                  note="The full teaching model, including its separate detail displays.")
    record.pop("state", None)
    name = "Full teaching model"
    model.cameras[name] = record
    model.camera_order = [name] + [key for key in model.camera_order if key != name]
    return name


def catalogue_inset_indices(model, model_id):
    """Detached displays that must survive the main specimen's corner cut.

    These are authored, already opened teaching specimens. A cut at the main
    specimen's origin can otherwise discard an entire off-origin display.
    """
    groups = {
        "spleen": ("Filtering detail",),
        "tooth": ("Adult tooth types", "Coronal dentin-pulp histology"),
        "thin_skin": ("cellular field", "unilocular cell field"),
        "thick_skin": ("cellular detail", "Epidermal detail"),
        "kidney_nephron": ("Nephron /",),
        "male_reproductive": ("(inset,",),
        "female_reproductive": ("Magnified:", "Mammary gland (breast)"),
        "ear": ("Inset:",),
        "jejunum": ("Representative epithelial field", "Retained villus fields"),
        "colon_wall": ("Cell detail",),
        "pancreas": ("Teaching ",),
        "neuron": ("Node detail", "Synapse:"),
    }.get(model_id, ())
    return {item.index for item in model.items if any(text in item.group for text in groups)}


def describe_view(name, rec, model_id=None):
    """A reader's name for a stored camera: its own note or name, else the direction it looks from."""
    if rec.get("note") and len(name) > 3:
        return view_title(model_id, name, rec)
    if len(name) > 3:
        return view_title(model_id, name, rec)
    pos, tgt = np.asarray(rec["position"], float), np.asarray(rec["target"], float)
    d = pos - tgt
    d /= max(np.linalg.norm(d), 1e-12)
    words = []
    for axis, pos_word, neg_word in ((2, "front", "back"), (1, "above", "below"), (0, "left", "right")):
        if abs(d[axis]) > 0.35:
            words.append(pos_word if d[axis] > 0 else neg_word)
    what = ", ".join(words) if words else "oblique"
    return f"{name} · from the {what}" + (" (flat projection)" if rec.get("type") == "ORTHO" else "")


class ModelView(QWidget):
    openHistology = Signal(str, int)
    openMicro = Signal(str)                    # another model
    lessonsRequested = Signal(str)             # explicitly authored lessons for this model
    atlasRequested = Signal(list)              # atlas structure names to show
    variantRequested = Signal(str)             # one independently selected version
    componentRequested = Signal(str)           # separate space in the same selected version

    def __init__(self, entry, content, settings, parent=None, *, prepared=None):
        super().__init__(parent)
        self.entry = entry
        self.setAccessibleName(f"3D model: {entry.name}")
        self._filter_expanded = None
        self.model = entry                     # lessons and practice ask view.model.name
        self.content = content
        if getattr(getattr(entry, "micro", None), "labels_on_open", False):
            settings = dict(settings, show_landmarks=True,
                            max_landmarks=max(60, int(settings.get("max_landmarks", 60))))
        self.settings = settings
        self.info = None
        t0 = time.perf_counter()
        self.vmodel = entry.load() if prepared is None else prepared.model
        self.vmodel.label_by_family = entry.id == "cardiac_muscle"
        self.load_seconds = time.perf_counter() - t0 if prepared is None else prepared.seconds
        self.mds = ModelDataset(self.vmodel)
        self.state = SceneState(self.mds, settings)
        self.gl_widget = make_viewport(self.vmodel, self.state, settings, entry, self)
        self.gl_widget.home_view = self.reset_view
        self.click_hook = None        # Practice mode: callable(item) -> True when it took the click
        self.rclick_hook = None       # Practice mode: callable(item), a right click in the 3D view
        m = self.vmodel
        cut = getattr(m, "cutaway", None)
        if cut is not None:
            from ..viewer.procedural import cutaway_planes
            self.gl_widget.cut_planes = cutaway_planes(cut)
            self.gl_widget.cut_on = False
        self._catalogue_home_view = install_catalogue_home(m, entry.id,
            cutaway=self.gl_widget.cut_planes is not None)
        self._authored_item_clips = tuple(getattr(item, "clip", True) for item in m.items)
        self._catalogue_inset_ids = catalogue_inset_indices(m, entry.id) if m.sidecar.get('local_library') else set()
        self._view_names = chooser_views(entry.id, m.camera_order)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        side = self._side()
        reveal = QWidget()
        reveal.setObjectName("studioRevealControls")
        reveal.setLayout(self._bar())
        self.section_bar = self._section_bar()
        sections = QWidget()
        section_layout = QVBoxLayout(sections)
        section_layout.setContentsMargins(0, 0, 0, 0)
        for action in self.section_actions:
            toggle = QCheckBox(action.text())
            toggle.setChecked(action.isChecked())
            toggle.toggled.connect(action.setChecked)
            action.toggled.connect(toggle.setChecked)
            section_layout.addWidget(toggle)
        section_layout.addWidget(self.section_bar)
        clear = QPushButton("Clear sections")
        clear.clicked.connect(self.clear_sections)
        section_layout.addWidget(clear)
        section_layout.addStretch()
        from .model_teaching import ModelTeachingControls
        self.teaching_controls = ModelTeachingControls(self)
        from .studio_scene import StudioScene
        self.studio = StudioScene(self.gl_widget, side, self._compact_reveal(reveal), sections, self.teaching_controls, self)
        self.studio.set_subject(entry.name, model_intro(entry), getattr(entry,"kind_name","3D models"),len(self.vmodel.items))
        self.splitter = self.studio  # Retain the public layout owner; renderer stays unchanged.
        lay.addWidget(self.studio)
        self.studio.select.clicked.connect(lambda: self.gl_widget.set_measure(False))
        self.studio.measure.toggled.connect(self.gl_widget.set_measure)
        self.studio.measure.toggled.connect(lambda on:self.studio.select.setChecked(not on))
        self.studio.isolateRequested.connect(self.isolate_selection)
        self.studio.detailsRequested.connect(self._open_selected_details)
        self.gl_widget.measureChanged.connect(self._studio_measure_changed)
        self.studio.labels.setChecked(self.labels.isChecked())
        self.studio.labels.toggled.connect(self.labels.setChecked)
        self.labels.toggled.connect(self.studio.labels.setChecked)
        self.studio.label_pair.labelsToggled.connect(self._toggle_labels)
        self.labels.toggled.connect(self.studio.label_pair.set_labels_on)
        self.studio.label_pair.showAllClicked.connect(self._toggle_label_captions)
        self.studio.label_pair.set_labels_on(bool(getattr(self.gl_widget, "labels_on", self.labels.isChecked())))
        all_open = getattr(self.gl_widget, "labels_all_open", None)
        self.studio.label_pair.set_all_open(bool(all_open()) if callable(all_open) else False)
        labels_open_changed = getattr(self.gl_widget, "labelsOpenChanged", None)
        if labels_open_changed is not None:
            labels_open_changed.connect(self.studio.label_pair.set_all_open)
            labels_open_changed.connect(self.studio.set_annotation_mode)
        self.studio.set_annotation_mode(bool(all_open()) if callable(all_open) else False)
        self.studio.show_all.clicked.connect(self.show_all)
        self.studio.reset.clicked.connect(self.reset_view)
        self.studio.xray.clicked.connect(self.toggle_xray)
        self.studio.isolate.clicked.connect(self.isolate_selection)
        self.studio.hide_selected.clicked.connect(self.hide_selection)
        self.studio.section.setMenu(self.section_btn.menu())
        self.studio.hideRequested.connect(self.hide_selection)
        self.studio.set_stored_views(self._view_names,self.vmodel.cameras,self.set_named_view,entry.id)
        self.studio.simplify_model_controls()
        self.selection_buttons=[self.studio.selection_isolate,self.studio.selection_hide]
        if self.cut is not None:
            self.studio.cutaway.setChecked(self.cut.isChecked())
            self.studio.cutaway.toggled.connect(self.cut.setChecked)
            self.cut.toggled.connect(self.studio.cutaway.setChecked)
            self.studio.cutaway.show()
        # Section adjustment belongs to the dock popup, alongside its plane
        # actions, instead of reopening a second instrument on the right wall.
        menu=self.section_btn.menu()
        self.section_position_action=QWidgetAction(menu)
        self.section_position_action.setDefaultWidget(self.section_bar)
        self.section_position_action.setVisible(False)
        menu.insertAction(menu.actions()[-2],self.section_position_action)

        g = self.gl_widget
        g.structureClicked.connect(self._clicked)
        g.structureDoubleClicked.connect(self._double_clicked)
        g.contextMenuRequested.connect(self._context_menu)
        g.animChanged.connect(self._anim_changed)
        g.viewChanged.connect(self._view_changed)
        self.state.visibility_changed.connect(self._sync_tree)
        self.state.selection_changed.connect(self._show_selection)
        self._sync_tree()
        self.reset_view(animate=False)
        self.runtime_session = None
        self.runtime_opening_done = True
        self.runtime_opening_error = ""
        if getattr(entry, "descriptor", None) is not None:
            from ..variants.anatomy_runtime_adapters import bind_view
            local = bool(getattr(getattr(entry, "store", None), "is_local", False))
            try:
                if not local or getattr(self.vmodel, "runtime_hooks_available", True):
                    self.runtime_session = bind_view(self)
                    self.teaching_controls.set_session(self.runtime_session)
                    self.runtime_opening_done = False
                    # Home reset, then authored opening, then lesson/practice on_ready.
                    self._runtime_opening()
            except Exception as exc:
                if not local:
                    raise
                self.runtime_session = None
                self.teaching_controls.setToolTip('Some teaching controls are unavailable for this saved model: '+str(exc))
                self.vmodel.runtime_warnings = list(getattr(self.vmodel, 'runtime_warnings', []))+[str(exc)]

        self.state.clear_selection()
        self._show_selection()

        # The GL widget stays visible beneath a sibling cover while it uploads
        # geometry and warms its first frame. Never publish a half-ready view.
        if hasattr(g,'interactiveReady'):
            g.interactiveReady.connect(self._graphics_ready)
            g.graphicsFailed.connect(self._graphics_failed)
            self.studio.set_loading(not getattr(g,'interactive_ready',False),getattr(g,'graphics_error',''))

    def _graphics_ready(self):
        if not getattr(self, '_initial_home_framed', False):
            self._initial_home_framed = True
            if not (self.studio._lesson_mode or self.studio._reference_mode or self.studio._practice):
                # Constructor-time sizes precede the real window layout, and
                # runtime opening presets may replace that early camera fit.
                self.studio.arrange()
                self._frame_home_composition(False)
                self.gl_widget.camera.snap()
                self.gl_widget.invalidate_labels()
        self.studio.set_loading(False)

    def _graphics_failed(self,message):
        self.studio.set_loading(True,error=message)

    def _fully_visible(self, *, authored_start=False, start_view=None, catalogue_home=False):
        state=self.state
        self._set_catalogue_clipping(catalogue_home)
        # Some review GLBs author an opening camera whose hidden list is part
        # of the intended starting composition. Preserve that mask only when
        # the sidecar explicitly opts in and the named camera actually owns a
        # hidden list. Procedural recipe masks apply only when resetting to
        # their authored start view; lesson focus can still clear all filters.
        sidecar = getattr(self.vmodel, "sidecar", {}) or {}
        start_view = start_view or sidecar.get("start_view")
        if authored_start and not start_view and "V1" in getattr(self.vmodel,"cameras",{}):start_view="V1"
        start_record = (getattr(self.vmodel, "cameras", {}) or {}).get(start_view, {})
        preserve_start_visibility = (
            getattr(self.vmodel, "kind", None) == "glb"
            and sidecar.get("preserve_start_visibility") is True
            and isinstance(start_record, dict)
            and "hidden" in start_record
        )
        # Both procedural and imported models carry authored material alpha.
        # Reset removes viewer overrides without flattening those materials.
        state.opaque_materials=False
        procedural_start=(authored_start and getattr(self.vmodel,"kind",None)=="procedural"
                          and isinstance(start_record,dict) and "hidden" in start_record)
        if catalogue_home or procedural_start:
            hidden=set(start_record.get("hidden") or ())
            state.hidden[:]=[getattr(item,"key",None) in hidden for item in self.vmodel.items]
        elif not preserve_start_visibility:
            state.hidden[:]=False
        state.forced[:]=False;state.isolated=None;state.ghost_focus=None
        state.system_on[:]=True;state.subsystem_on[:]=True;state.region_on[:]=True
        state.system_alpha[:]=1.0
        _,state.part_alpha=tissue_opacity(self.vmodel,getattr(getattr(self,'entry',None),'id',''))
        state.depth_cut=0.0;state.depth_band=0.0
        self.gl_widget.cut_on=bool(catalogue_home and self.gl_widget.cut_planes is not None
                                  and start_record.get("cut_on", True))
        if getattr(self,'cut',None) is not None:self.cut.setChecked(self.gl_widget.cut_on)
        if getattr(self,'opacity',None) is not None:self.opacity.setValue(100)
        self.clear_sections()
        state._vis_dirty()

    def _compact_reveal(self, advanced):
        body = QWidget()
        layout = QVBoxLayout(body)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(16)
        body.setObjectName('studioRevealBody')
        self.reveal_sliders={}
        explode_title = self.explode.accessibleName() or "Separate layers"   # "Separate parts" for authored models
        for title, original in (("Tissue opacity", self.opacity), (explode_title, self.explode)):
            control=QWidget();control_layout=QVBoxLayout(control);control_layout.setContentsMargins(0,0,0,0);control_layout.setSpacing(3)
            heading=QHBoxLayout();heading.setContentsMargins(0,0,0,0)
            label = QLabel(title)
            label.setObjectName('studioRevealLabel');heading.addWidget(label);heading.addStretch()
            readout=QLabel();readout.setObjectName('studioRevealReadout');heading.addWidget(readout)
            control_layout.addLayout(heading)
            slider = QSlider(Qt.Horizontal)
            slider.setObjectName('studioRevealSlider')
            slider.setAccessibleName(title)
            slider.setMinimumHeight(28)
            slider.setTickPosition(QSlider.TicksBelow);slider.setTickInterval(25)
            if original is not None:
                slider.setRange(original.minimum(), original.maximum())
                slider.setValue(original.value())
                slider.valueChanged.connect(original.setValue)
                original.valueChanged.connect(slider.setValue)
            else:
                slider.setEnabled(False)
                slider.setToolTip("This model has no tissue-opacity layers.")
            def update_readout(value, label=readout, opacity=title=='Tissue opacity'):
                label.setText(f'{value}%' if opacity or value else 'assembled')
                label.setProperty('assembled',not opacity and value==0)
                label.style().unpolish(label);label.style().polish(label)
            slider.valueChanged.connect(update_readout);update_readout(slider.value())
            self.reveal_sliders['opacity' if title=='Tissue opacity' else 'explode']=slider
            control_layout.addWidget(slider);layout.addWidget(control)
            # An unavailable control must not report "0%" beside opaque anatomy.
            if original is None:
                control.hide()
        row = QHBoxLayout()
        cut = QCheckBox("Cut-away")
        cut.setEnabled(self.cut is not None)
        if self.cut is not None:
            cut.setChecked(self.cut.isChecked())
            cut.toggled.connect(self.cut.setChecked)
            self.cut.toggled.connect(cut.setChecked)
        row.addWidget(cut)
        if self.teased is not None:
            teased = QCheckBox("Teased")
            teased.setToolTip(self.teased.toolTip())
            teased.setChecked(self.teased.isChecked())
            teased.toggled.connect(self.teased.setChecked)
            self.teased.toggled.connect(teased.setChecked)
            self.teased.hide()
            row.addWidget(teased)
        reset = QPushButton("Reset")
        def reset_reveal():
            if self.opacity is not None:self.opacity.setValue(100)
            self.explode.setValue(0)
            if self.cut is not None:self.cut.setChecked(False)
        reset.clicked.connect(reset_reveal)
        row.addStretch();layout.addLayout(row)
        reset.setObjectName('studioRevealReset');reset.setMaximumWidth(100)
        layout.addWidget(reset,0,Qt.AlignLeft)
        # The compact row mirrors these, so "More controls" must not show them a second time.
        for original in (self.opacity, self.explode):
            if original is not None and original.parentWidget() is not None:
                original.parentWidget().hide()
        if self.cut is not None:
            self.cut.hide()
        more = QPushButton("More controls")
        more.setCheckable(True)
        more.setObjectName('studioRevealMore');more.setMaximumWidth(150)
        layout.addWidget(more,0,Qt.AlignLeft)
        advanced.hide()
        layout.addWidget(advanced)
        def expanded(on):
            advanced.setVisible(on);body.setProperty('expanded',on)
            layout.invalidate()
            body.updateGeometry()
            if hasattr(self,'studio'):self.studio.arrange()
        more.toggled.connect(expanded)
        from PySide6.QtWidgets import QFrame
        rule=QFrame();rule.setObjectName('studioViewerRule');rule.setFixedHeight(1);layout.addWidget(rule)
        heading=QLabel('Section');heading.setObjectName('studioViewerHeading');layout.addWidget(heading)
        planes=QHBoxLayout();planes.setSpacing(18)
        for action in self.section_actions:
            button=QToolButton();button.setObjectName('studioSectionPlane');button.setDefaultAction(action)
            button.setToolButtonStyle(Qt.ToolButtonTextOnly);planes.addWidget(button)
        planes.addStretch();layout.addLayout(planes)
        return body

    def _open_selected_details(self):
        self._show_selection()
        for key in ('reveal', 'section'):
            self.studio.tools[key].setChecked(False)
        dock = getattr(self.window(), 'right_dock', None)
        if dock is not None:dock.show();dock.raise_()
        elif self.info is not None:self.info.show();self.info.raise_()

    def _studio_measure_changed(self, text):
        button = self.studio.measure
        button.blockSignals(True)
        button.setChecked(self.gl_widget.measure_mode)
        button.blockSignals(False)
        self.studio.select.setChecked(not self.gl_widget.measure_mode)
        button.setToolTip(text or "Click two points to measure. Shift-click adds another leg.")

    def _runtime_opening(self):
        try:
            self.runtime_session.opening()
        except Exception as exc:
            self.runtime_opening_error = str(exc)
        finally:
            if getattr(self, "studio", None) is not None and self._catalogue_overview_context():
                self.reset_view(animate=False)
            else:
                self._fully_visible(authored_start=True)
            self.state.clear_selection()
            self._show_selection()
            self.runtime_opening_done = True

    # ------------------------------------------------------------------ side panel
    def _side(self):
        e, m = self.entry, self.vmodel
        side = QWidget()
        side.setMinimumWidth(0)
        side.setAccessibleName("Model overview and parts")
        sl = QVBoxLayout(side)
        sl.setContentsMargins(0, 0, 0, 0)
        sl.setSpacing(6)
        intro_body = QWidget()
        intro_layout = QVBoxLayout(intro_body)
        intro_layout.setContentsMargins(0, 0, 0, 0)
        intro_layout.setSpacing(2)
        intro_layout.setAlignment(Qt.AlignTop)
        intro_scroll = QScrollArea()
        intro_scroll.setWidgetResizable(True)
        intro_scroll.setFrameShape(QScrollArea.NoFrame)
        intro_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        intro_scroll.setMinimumHeight(0)
        intro_scroll.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        intro_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        intro_scroll.setAccessibleName("Model description")
        intro_scroll.setWidget(intro_body)
        from .variant_choice import VariantChoice
        self.variant_choice = VariantChoice(self)
        self.variant_choice.set_entry(e)
        self.variant_choice.requested.connect(self.variantRequested)
        self.variant_choice.componentRequested.connect(self.componentRequested)
        summ = QLabel(e.summary.strip())
        summ.setTextFormat(Qt.PlainText)
        summ.setWordWrap(True)
        summ.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        if summ.text() != e.summary:
            summ.setToolTip(f"<p>{esc(e.summary)}</p>")      # the whole summary is in Details too
        summ.setStyleSheet(theme.text_css(theme.TEXT_2))
        intro_layout.addWidget(summ)
        if e.scale_note:
            note = QLabel(e.scale_note.strip())
            note.setTextFormat(Qt.PlainText)
            note.setWordWrap(True)
            note.setAlignment(Qt.AlignTop | Qt.AlignLeft)
            note.setStyleSheet(theme.text_css(theme.MUTED, theme.FS_SMALL))
            intro_layout.addWidget(note)
        if e.credit_html:
            c = QLabel(e.credit_html)
            c.setWordWrap(True)
            c.setAlignment(Qt.AlignTop | Qt.AlignLeft)
            c.setOpenExternalLinks(True)
            c.setTextInteractionFlags(Qt.TextBrowserInteraction)
            c.setStyleSheet(theme.text_css(theme.MUTED, theme.FS_SMALL))
            intro_layout.addWidget(c)
        sl.addWidget(intro_scroll)
        intro_scroll.hide()  # Model provenance and long notes remain in Details.
        sl.addWidget(self.variant_choice)
        self.filter = QLineEdit()
        self.filter.setPlaceholderText("Filter parts or groups…")
        self.filter.setAccessibleName("Filter model parts")
        self.filter.setClearButtonEnabled(True)
        self.filter.setObjectName('studioPartsFilter')
        from .studio_style import icon
        self.filter.addAction(icon('search'),QLineEdit.LeadingPosition)
        self.filter.textChanged.connect(self._filter_tree)
        sl.addWidget(self.filter)
        self.parts_status = QLabel()
        self.parts_status.setWordWrap(True)
        self.parts_status.setStyleSheet(theme.text_css(theme.MUTED, theme.FS_SMALL))
        sl.addWidget(self.parts_status)
        self.parts_status.hide()
        self.tree = Outline()
        self.tree.setProperty('wallLettering', True)
        self.tree.viewport().setAutoFillBackground(False)
        self.tree.setStyleSheet('Outline, Outline QWidget {background:transparent;border:0;}')
        self.tree.setAccessibleName("Model parts and visibility")
        self.tree.setMinimumHeight(0)
        self.tree.setIndentation(18)
        self.tree.setRowHeight(31)
        self.tree.setFont(theme.font_for('body_small'))
        self.tree.itemChanged.connect(self._item_changed)
        self.tree.itemClicked.connect(self._item_clicked)
        self.tree.itemActivated.connect(self._item_activated)
        self.tree.itemExpanded.connect(self._parts_layout_changed)
        self.tree.itemCollapsed.connect(self._parts_layout_changed)
        sl.addWidget(self.tree, 1)
        self.selection_status = QLabel("Select a part to read its details.")
        self.selection_status.setWordWrap(True)
        self.selection_status.setStyleSheet(theme.text_css(theme.TEXT_2, theme.FS_SMALL))
        sl.addWidget(self.selection_status)
        self.selection_status.hide()
        self.selection_buttons = []
        self.lessons_button = QPushButton("Related lessons")
        self.lessons_button.setAccessibleName("Browse authored lessons for this model")
        self.lessons_button.clicked.connect(lambda: self.lessonsRequested.emit(self.entry.id))
        self.lessons_button.hide()
        sl.addWidget(self.lessons_button)
        self._build_tree()
        self._filter_tree("")
        self.side = side
        return side

    def _parts_layout_changed(self, *_):
        if hasattr(self, "studio"):
            self.studio.arrange()

    def _build_tree(self):
        """Parts under plain categories (the model's guide, else its group keys' own "A / B" paths). A group of one
        part is that part's row; a larger group is a row of its parts. Copies of one structure that differ only by a
        number ("Lining cell 12", "Lining cell 12 nucleus") share one row per kind, so a group of 176 cells and nuclei
        lists as three rows; a group that is all one kind is that row. Categories start collapsed."""
        self._sync = True
        self._search_text = {}             # id(row) -> normalised search text, filled lazily by _filter_tree
        self._sids_memo = {}               # id(row) -> its part ids (the tree is fixed once built)
        self._sync_plan = None             # flat part ids + offsets per group row, built on first _sync_tree
        self.part_items = {}
        self.group_items = {}
        self.category_items = []
        self.family_rows = set()
        self.family_items = {}             # family id -> its row
        self.family_sids = {}              # family id -> part ids
        self.family_titles = {}            # frozenset of part ids -> title, for the selection label
        self.same_structure = {}           # part id -> every part id of its structure (meshes sharing a name)
        self.guide = load_part_guide(self.entry.id, set(getattr(self.content, "tissues", {}) or {}))
        for group in self.vmodel.groups:
            group.title = american_text(self.guide.titles.get(group.key, group.title))
        self.flat_parts = (len(self.vmodel.groups) == 1 and
                           self.vmodel.groups[0].title.casefold() == "parts")
        categories = {}

        def checkable(row, title, tip=""):
            row.setText(0, american_text(title))
            row.setData(0, Qt.AccessibleTextRole, american_text(title))
            if tip:
                row.setToolTip(0, tip[:300])
            row.setCheckable(True)
            return row

        def heading(row, title, role):
            checkable(row, title, title)
            row.setBold(True)
            row.setData(0, ROLE, role)
            row.setExpanded(False)
            return row

        def category(path):
            if not path:
                return self.tree.invisibleRootItem()
            if path not in categories:
                row = heading(OutlineItem(category(path[:-1])), path[-1], ("category", path))
                row.setExpanded(False)
                categories[path] = row
                self.category_items.append(row)
            return categories[path]

        def part_row(parent, i, path=()):
            part = self.vmodel.items[i]
            name = part.name
            # "Source section / Renal fascia" under the Source section category reads as "Renal fascia"
            while " / " in name and name.split(" / ", 1)[0].casefold() in {p.casefold() for p in path}:
                name = name.split(" / ", 1)[1]
            row = checkable(OutlineItem(parent), name, self._part_description(part))
            row.setData(0, ROLE, ("part", i))
            self.part_items[i] = row

        def family_row(parent, title, sids, counted):
            fid = len(self.family_sids)
            row = checkable(OutlineItem(parent), title, self._part_description(self.vmodel.items[sids[0]]))
            if counted:
                row.setText(1, str(len(sids)))
                row.setData(0, Qt.AccessibleTextRole, f"{title}, {len(sids)} parts")
            # Each row groups the represented parts for both tree checks and 3D picks.
            for i in sids:
                self.same_structure[i] = list(sids)
            row.setData(0, ROLE, ("family", fid))
            self.family_items[fid] = row
            self.family_sids[fid] = list(sids)
            self.family_titles[frozenset(sids)] = title
            for i in sids:
                self.part_items[i] = row

        rank = {key: n for n, key in enumerate(self.guide.order)}
        for g in sorted(self.vmodel.groups, key=lambda g: rank.get(g.key, len(rank))):
            if self.flat_parts:
                for i in g.items:
                    part_row(self.tree, i)
                continue
            path, title = self.guide.path(g.key, g.title)
            parent = category(path)
            kinds = structure_families([self.vmodel.items[i].name for i in g.items])
            family = structure_family_title(self.entry.id, g.key)
            if family:
                kinds = [(family, list(range(len(g.items))), False)]
            if len(g.items) > 1 and len(kinds) == 1 and kinds[0][0] is not None and not kinds[0][2]:
                family_row(parent, kinds[0][0], list(g.items), False)      # one structure, several meshes
            elif self.entry.id == "cardiac_muscle" or (len(g.items) > 1 and len(kinds) == 1 and
                                                       kinds[0][0] is not None):
                # Repeated fibres, nuclei and connective tissue are one named
                # structure family in the UI, while retaining every mesh.
                gi = heading(OutlineItem(parent), title, ("group", g.key))
                gi.setText(1, str(len(g.items)))
                self.family_titles[frozenset(g.items)] = title
                self.family_rows.add(g.key)
                self.group_items[g.key] = gi
                for i in g.items:
                    self.part_items[i] = gi
            elif len(g.items) == 1:
                part_row(parent, g.items[0], path)
            else:
                if path and title.casefold() == path[-1].casefold():
                    gi = parent                    # "Villi" under a "Villi" category: no second heading
                else:
                    gi = heading(OutlineItem(parent), title, ("group", g.key))
                    self.group_items[g.key] = gi
                for kind_title, members, counted in kinds:
                    sids = [g.items[n] for n in members]
                    if kind_title is None:
                        part_row(gi, sids[0], path)
                    else:
                        family_row(gi, kind_title, sids, counted)
        self._sync = False

    def _part_description(self, part):
        return self.guide.description(part)

    def _structure_name(self, part):
        """Where a part sits, for the Details crumb: its categories and its structure's title."""
        path, title = self.guide.path(part.group, part.group)
        return " › ".join([*path, title])

    def set_lessons_available(self, count):
        count = max(0, int(count))
        self.lessons_button.setText(f"Related lessons ({count})")
        self.lessons_button.setVisible(count > 0)

    def _filter_tree(self, text):
        terms = normalized(text).split()
        rows = [*self.category_items, *self.group_items.values()]
        if terms and self._filter_expanded is None:
            self._filter_expanded = {id(row) for row in rows if row.isExpanded()}

        def visit(row, context):
            """Show the rows matching every term (a part also matches by its group and categories); returns how
            many parts stay listed."""
            kind, val = row.data(0, ROLE)
            if kind == "part":
                text = self._search_text.get(id(row))
                if text is None:
                    part = self.vmodel.items[val]
                    text = self._search_text[id(row)] = normalized(f"{part.name} {part.key} {context}")
                show = all(term in text for term in terms)
                row.setHidden(not show)
                return int(show)
            label = f"{context} {val if kind == 'group' else ''} {row.text(0)}"
            if kind == "family" or (kind == "group" and val in self.family_rows):
                sids = self._sids_cached(row)
                searchable = self._search_text.get(id(row))
                if searchable is None:
                    searchable = self._search_text[id(row)] = normalized(
                        label + " " + " ".join(self.vmodel.items[i].name for i in sids))
                show = all(term in searchable for term in terms)
                row.setHidden(not show)
                return len(sids) if show else 0
            shown = sum(visit(row.child(index), label) for index in range(row.childCount()))
            row.setHidden(not shown)
            if terms and shown:
                row.setExpanded(True)
            return shown

        root = self.tree.invisibleRootItem()
        matches = sum(visit(root.child(index), "") for index in range(root.childCount()))
        if not terms and self._filter_expanded is not None:
            for row in rows:
                row.setExpanded(id(row) in self._filter_expanded)
            self._filter_expanded = None
        self.parts_status.setText("Check to show or hide" if matches else
                                  "No matching parts. Clear the filter to see the full model.")
        self._parts_layout_changed()

    def _sids_cached(self, item):
        """_sids_of, remembered per row (rows and their parts do not change after _build_tree)."""
        sids = self._sids_memo.get(id(item))
        if sids is None:
            sids = self._sids_memo[id(item)] = self._sids_of(item)
        return sids

    def _sids_of(self, item):
        kind, val = item.data(0, ROLE)
        if kind == "part":
            return [val]
        if kind == "family":
            return list(self.family_sids.get(val, ()))
        if kind == "group":
            g = next((g for g in self.vmodel.groups if g.key == val), None)
            return list(g.items) if g else []
        return [sid for index in range(item.childCount()) for sid in self._sids_of(item.child(index))]

    def _item_changed(self, item, col):
        if self._sync:
            return
        if item.checkState(0) == Qt.PartiallyChecked:
            return
        self.state.set_hidden(self._sids_of(item), item.checkState(0) == Qt.Unchecked)

    def _item_clicked(self, item, col):
        if self.click_hook is not None:
            return
        self.state.select(self._sids_of(item))
        self.gl_widget.update()

    def _item_double_clicked(self, item, col):
        if self.click_hook is None:
            self.gl_widget.frame_structures(self._sids_of(item))

    def _item_activated(self, item, col):
        if self.click_hook is None:
            self.state.select(self._sids_of(item))
            self._item_double_clicked(item, col)

    def _build_sync_plan(self):
        """Group rows with their part ids as one flat index array plus start/end offsets, so a visibility change
        counts the visible parts of every row in one vectorised pass."""
        rows = [*self.family_items.values(), *self.group_items.values(), *self.category_items]
        lists = [self._sids_cached(gi) for gi in rows]
        lens = np.array([len(x) for x in lists], dtype=np.int64)
        ends = np.cumsum(lens)
        flat = np.fromiter((sid for x in lists for sid in x), dtype=np.int64, count=int(ends[-1]) if len(ends) else 0)
        parts = [(sid, it) for sid, it in self.part_items.items() if it.data(0, ROLE)[0] == "part"]
        self._sync_plan = (rows, flat, ends - lens, ends, lens,
                           np.array([sid for sid, _ in parts], dtype=np.int64), [it for _, it in parts])

    def _sync_tree(self):
        vis = np.asarray(self.state.visible_mask())
        if self._sync_plan is None:
            self._build_sync_plan()
        rows, flat, starts, ends, lens, part_ids, part_rows = self._sync_plan
        self._sync = True
        for it, on in zip(part_rows, vis[part_ids].tolist()):      # not a structure family's shared row
            it.setCheckState(0, Qt.Checked if on else Qt.Unchecked)
        csum = np.concatenate(([0], np.cumsum(vis[flat], dtype=np.int64)))
        counts = (csum[ends] - csum[starts]).tolist()
        for gi, n, total in zip(rows, counts, lens.tolist()):
            gi.setCheckState(0, Qt.Checked if n == total else Qt.Unchecked if n == 0 else Qt.PartiallyChecked)
        self._sync = False
        self._update_selection_controls()

    def _update_selection_controls(self):
        selected = list(self.state.selected)
        family = self._selected_family(selected)
        label = (family if family else self.vmodel.items[selected[0]].name if len(selected) == 1 else
                 f"{len(selected)} parts selected" if selected else "No part selected")
        self.selection_status.setText(label if selected else "Select a structure to read its details.")
        for button in self.selection_buttons:
            button.setEnabled(bool(selected) and self.click_hook is None)
        if hasattr(self,'studio'):
            enabled=bool(selected) and self.click_hook is None
            self.studio.isolate.setEnabled(enabled)
            self.studio.selection_isolate.setEnabled(enabled)
            self.studio.selection_details.setEnabled(enabled)
            can_hide=enabled and self._can_hide(selected)
            for button in (self.studio.hide_selected,self.studio.selection_hide):
                button.setEnabled(can_hide)
                button.setToolTip('Show all before hiding the isolated selection' if enabled and not can_hide
                                  else 'Hide the selected structure (H)')
        if not selected:
            self.tree.clearSelection()
        else:
            current = self.tree.currentItem()
            if current is None or set(self._sids_of(current)) != set(selected):
                item = self.part_items.get(selected[0])
                if item is not None:
                    previous = self.tree.blockSignals(True)
                    self.tree.setCurrentItem(item)
                    self.tree.blockSignals(previous)

    def _current_or_selected(self):
        if self.state.selected:
            return list(self.state.selected)
        return []

    def _selected_family(self, selected):
        """The title of a structure family when the selection is exactly that family's parts."""
        if not selected:
            return None
        if self.entry.id != "cardiac_muscle":
            return getattr(self, "family_titles", {}).get(frozenset(selected))
        groups = {self.vmodel.items[i].group for i in selected}
        return next(iter(groups)) if len(groups) == 1 else None

    def _selection_sids(self, sid):
        group = self.vmodel.group_of(sid)
        if self.entry.id == "cardiac_muscle" and group is not None:
            return list(group.items)
        return list(getattr(self, "same_structure", {}).get(sid, [sid]))

    def _isolate_current(self):
        sids = self._current_or_selected()
        if sids:
            self.state.isolate(sids)

    def _hide_current(self):
        self.hide_selection()

    # ------------------------------------------------------------------ top bar
    def _bar(self):
        m = self.vmodel
        g = self.gl_widget
        bar = FlowLayout(spacing=6)
        bar.setContentsMargins(8, 6, 8, 6)

        def labelled(text, widget):
            box = QWidget()
            hl = QHBoxLayout(box)
            hl.setContentsMargins(6, 0, 0, 0)
            hl.setSpacing(6)
            label = QLabel(text)
            label.setBuddy(widget)
            widget.setAccessibleName(text)
            hl.addWidget(label)
            hl.addWidget(widget)
            return box

        # the model's own stored views: named stage views as buttons, a camera set in a menu
        self.view_buttons = {}
        self.view_choice = None
        if self._view_names:
            named = all(len(n) > 3 for n in self._view_names)
            if named and len(self._view_names) <= 3 and all(len(n) <= 22 for n in self._view_names):
                for n in self._view_names:
                    b = QPushButton(view_title(self.entry.id, n, m.cameras[n]))
                    b.setCheckable(True)
                    rec = m.cameras[n]
                    b.setToolTip(american_text(rec.get("note", n)) + "  (Page Down / Page Up step through the views)")
                    b.clicked.connect(lambda _=False, v=n: self.set_named_view(v))
                    bar.addWidget(b)
                    self.view_buttons[n] = b
            else:
                self.view_choice = QComboBox()
                self.view_choice.setAccessibleName("Stored model view")
                self.view_choice.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
                self.view_choice.setMinimumContentsLength(16)
                self.view_choice.addItem("Choose a stored view", None)
                for name in self._view_names:
                    self.view_choice.addItem(describe_view(name, m.cameras[name], self.entry.id), name)
                    self.view_choice.setItemData(self.view_choice.count() - 1,
                                                 american_text(m.cameras[name].get("note", name)), Qt.ToolTipRole)
                self.view_choice.activated.connect(lambda index: self.set_named_view(self.view_choice.itemData(index))
                                                   if self.view_choice.itemData(index) is not None else None)
                bar.addWidget(labelled("View", self.view_choice))
        if m.has_teased:
            self.teased = QCheckBox("Teased")
            names = [n for n, st in m.states.items() if st["offsets"]]
            self.teased.setToolTip(american_text(m.states[names[0]].get("description") or "Open the model's teased state") + " (T)")
            self.teased.toggled.connect(lambda on: g.show_state(names[0] if on else "assembled"))
            bar.addWidget(self.teased)
        else:
            self.teased = None
        self.cut = None
        if g.cut_planes is not None:
            self.cut = QCheckBox("Cut-away")
            self.cut.setChecked(g.cut_on)
            self.cut.setToolTip("Cut a corner out of the model to show its inside in section")
            self.cut.toggled.connect(self._toggle_cut)
            bar.addWidget(self.cut)
        sec = QToolButton()
        sec.setText("Section")
        sec.setToolTip(f"Sagittal, coronal and transverse cross-sections through the model ({key_text('Ctrl+Alt+1')}/2/3)")
        sec.setPopupMode(QToolButton.InstantPopup)
        smenu = QMenu(sec)
        self.section_actions = []
        for i, name in enumerate(SECTION_NAMES):
            a = smenu.addAction(name)
            a.setCheckable(True)
            a.toggled.connect(lambda on, k=i: self.set_section(k, on))
            self.section_actions.append(a)
        smenu.addSeparator()
        smenu.addAction("Clear cross-sections", self.clear_sections)
        sec.setMenu(smenu)
        self.section_btn = sec
        bar.addWidget(sec)
        self.labels = QCheckBox("Labels")
        self.labels.setToolTip("Name every visible part (L)")
        self.labels.toggled.connect(self._toggle_labels)
        self.labels.setChecked(bool(getattr(getattr(self.entry, "micro", None), "labels_on_open", False)))
        bar.addWidget(self.labels)
        self.opacity = None
        if tissue_opacity(m,self.entry.id)[0].any():
            self.opacity = QSlider(Qt.Horizontal)
            self.opacity.setRange(8, 100)
            self.opacity.setFixedWidth(110)
            self.opacity.valueChanged.connect(self._opacity)
            # Apply the default to tissue layers before the first frame.
            self.opacity.setValue(100)
            self.opacity.setToolTip("Adjust tissue layers relative to the model's starting transparency.")
            bar.addWidget(labelled("Tissue opacity", self.opacity))
        self.explode = QSlider(Qt.Horizontal)
        self.explode.setRange(0, 100)
        self.explode.setFixedWidth(120)
        self.explode.valueChanged.connect(lambda v: (g.set_explode(v / 100.0), g.update()))
        bar.addWidget(labelled("Separate layers" if m.kind == "procedural" or getattr(m, "_native_layer_explode", False) else "Separate parts", self.explode))
        for text, fn, tip in (("X-ray others", self.toggle_xray, "Everything but the selection goes see-through (X)"),
                              ("Isolate", self.isolate_selection, "Show only the selection (I)"),
                              ("Show all", self.show_all, "Show every part (Shift+H)"),
                              ("Reset view", self.reset_view, "Back to the model's home view (Home)")):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(fn)
            bar.addWidget(b)
        if g.anim_kind() is not None:
            self._anim_controls(bar, labelled)
        else:
            self.play = None
        bar.add_right(self._display_menu())
        if self.entry.histology or self.entry.related:
            more = QToolButton()
            more.setText("Related")
            more.setPopupMode(QToolButton.InstantPopup)
            menu = QMenu(more)
            for tid in self.entry.histology:
                t = self.content.tissues.get(tid)
                if t and t.get("images"):
                    menu.addAction(f"Histology · {t['name']}", lambda x=tid: self.openHistology.emit(x, 0))
            for mid in self.entry.related:
                other = self.content.micro_models.get(mid)
                if other and mid != self.entry.id:
                    menu.addAction(f"Model · {other.name}", lambda x=mid: self.openMicro.emit(x))
            more.setMenu(menu)
            bar.add_right(more)
        return bar

    def _display_menu(self):
        g = self.gl_widget
        b = QToolButton()
        b.setText("Display")
        b.setToolTip("Orientation axes, shadows, striations, lighting, exposure and projection of this view")
        b.setPopupMode(QToolButton.InstantPopup)
        menu = QMenu(b)
        rs = g.rsettings

        def toggle(text, attr, tip="", target=rs):
            a = menu.addAction(text)
            a.setCheckable(True)
            a.setChecked(bool(getattr(target, attr)))
            a.setToolTip(tip)
            a.toggled.connect(lambda on: (setattr(target, attr, on), g.update()))
            return a

        toggle("Shadows", "shadows", "Off when a model opens; enable for this view if wanted.")
        toggle("Orientation axes", "orientation_axes_on",
               "Show axes in the lower-left corner: X red, Y green, Z blue. "
               "Anatomically oriented models show L/R, S/I and A/P instead.", target=g)
        if any(p.look.stripe for p in self.vmodel.parts):
            toggle("Striations", "stripes")
        toggle("Tone mapping (Khronos PBR Neutral)", "tonemap")
        menu.addSeparator()
        lm = menu.addMenu("Lighting")
        grp = QActionGroup(self)
        studios = [("Even (flat ambient)", 0.0), ("Soft studio", 0.3), ("Bright studio", 0.7)]
        if all(abs(v - rs.studio) > 1e-6 for _t, v in studios):
            studios.insert(0, ("This model's default", rs.studio))
        for text, val in studios:
            a = lm.addAction(text, lambda v=val: (setattr(rs, "studio", v), g.update()))
            a.setCheckable(True)
            a.setChecked(abs(val - rs.studio) < 1e-6)
            grp.addAction(a)
        em = menu.addMenu("Exposure")
        grp2 = QActionGroup(self)
        for ev in sorted({-1.0, -0.5, 0.0, 0.5, 1.0, round(rs.exposure, 2)}):
            a = em.addAction(f"{ev:+.2g} EV" + ("  (default)" if abs(ev - rs.exposure) < 1e-6 else ""),
                             lambda v=ev: (setattr(rs, "exposure", v), g.update()))
            a.setCheckable(True)
            a.setChecked(abs(ev - rs.exposure) < 1e-6)
            grp2.addAction(a)
        menu.addSeparator()
        self.ortho_action = menu.addAction("Flat (orthographic) projection")
        self.ortho_action.setCheckable(True)
        self.ortho_action.setToolTip("P")
        self.ortho_action.toggled.connect(self._set_ortho)
        b.setMenu(menu)
        return b

    def _set_ortho(self, on):
        if self.gl_widget.camera.ortho != on:
            self.gl_widget.toggle_projection()

    def toggle_projection(self):
        self.ortho_action.setChecked(not self.gl_widget.camera.ortho)

    # ------------------------------------------------------------------ sections
    def _section_bar(self):
        w = QWidget()
        w.setObjectName("sectionBar")
        w.setStyleSheet(f"QWidget#sectionBar {{ background:{theme.SURFACE}; border-bottom:1px solid {theme.BORDER_SUBTLE}; }}")
        lay = FlowLayout(w, spacing=8)
        lay.setContentsMargins(10, 6, 10, 6)
        self.section_rows = []
        for i, name in enumerate(SECTION_NAMES):
            box = QWidget()
            hl = QHBoxLayout(box)
            hl.setContentsMargins(0, 0, 12, 0)
            hl.addWidget(QLabel(name))
            s = QSlider(Qt.Horizontal)
            s.setRange(0, 1000)
            s.setValue(500)
            s.setMinimumWidth(90)
            s.setMaximumWidth(150)
            s.setAccessibleName(f"{name} cross-section position")
            s.valueChanged.connect(lambda v, k=i: self._section_moved(k))
            hl.addWidget(s, 1)
            f = QCheckBox("Flip")
            f.setAccessibleName(f"Flip {name} cut direction")
            f.toggled.connect(lambda _on, k=i: self._section_moved(k))
            hl.addWidget(f)
            box.hide()
            lay.addWidget(box)
            self.section_rows.append((box, s, f))
        w.hide()
        return w

    def _axis_range(self, k):
        lo, hi = self.vmodel.bounds_min, self.vmodel.bounds_max
        a = [0, 2, 1][k]
        return float(lo[a]), float(hi[a])

    def set_section(self, k, on):
        g = self.gl_widget
        box, s, f = self.section_rows[k]
        if on:
            self._set_catalogue_clipping(False)
            if not f.isChecked() and k in (1, 2):
                f.blockSignals(True)
                f.setChecked(True)          # coronal from the front, transverse from above, as the atlas cuts
                f.blockSignals(False)
            lo, hi = self._axis_range(k)
            g.sections[k] = [lo + (hi - lo) * s.value() / 1000.0, f.isChecked()]
        else:
            g.sections[k] = None
        a = self.section_actions[k]
        if a.isChecked() != on:
            a.blockSignals(True)
            a.setChecked(on)
            a.blockSignals(False)
        box.setVisible(on)
        self.section_bar.setVisible(any(x is not None for x in g.sections))
        if hasattr(self,'section_position_action'):
            self.section_position_action.setVisible(any(x is not None for x in g.sections))
        self._mark_section()
        if hasattr(self, "studio"):
            if on:self.studio.show_card("section", True)
            self.studio.arrange()
        g.invalidate_labels()

    def toggle_section(self, k):
        self.set_section(k, self.gl_widget.sections[k] is None)

    def clear_sections(self):
        for k in range(3):
            self.set_section(k, False)

    def _section_moved(self, k):
        g = self.gl_widget
        if g.sections[k] is None:
            return
        _box, s, f = self.section_rows[k]
        lo, hi = self._axis_range(k)
        g.sections[k] = [lo + (hi - lo) * s.value() / 1000.0, f.isChecked()]
        g.invalidate_labels()

    def _mark_section(self):
        on = any(x is not None for x in self.gl_widget.sections)
        b = self.section_btn
        if bool(b.property("active")) != on:
            b.setProperty("active", on)
            b.style().unpolish(b)
            b.style().polish(b)

    def _toggle_cut(self, on):
        self.gl_widget.cut_on = on
        self.gl_widget.invalidate_labels()

    # ------------------------------------------------------------------ animation
    def _anim_controls(self, bar, labelled):
        g = self.gl_widget
        kind = g.anim_kind()
        anim = getattr(self.vmodel, "animation", None)
        self.play = QPushButton("Play")
        self.play.setCheckable(True)
        self.play.setToolTip(f"Play the {american_text(anim.title if anim else self.vmodel.clip.name).lower()} (Space)")
        self.play.toggled.connect(self._play_toggled)
        bar.addWidget(self.play)
        self.speed = QComboBox()
        self.speed.setAccessibleName("Animation playback speed")
        speeds = anim.speeds if anim is not None else (1.0, 0.5, 0.25)
        for sp in speeds:
            self.speed.addItem("real time" if sp == 1.0 else f"{sp:g}× (slowed)", sp)
        self.speed.setToolTip("Playback speed - the cycle is slowed, not the physiology")
        self.speed.currentIndexChanged.connect(lambda i: setattr(g, "speed", self.speed.itemData(i)))
        g.speed = speeds[0]
        bar.addWidget(self.speed)
        self.scrub = QSlider(Qt.Horizontal)
        self.scrub.setRange(0, 1000)
        self.scrub.setFixedWidth(150)
        self.scrub.setToolTip("Scrub through the cycle (pauses playback)")
        self.scrub.valueChanged.connect(self._scrubbed)
        bar.addWidget(labelled("Cycle" if kind == "procedural" else "Clip", self.scrub))
        self.phase_label = QLabel("")
        self.phase_label.setMinimumWidth(190)
        self.phase_label.setStyleSheet(f"color:{theme.SUCCESS};")
        bar.addWidget(self.phase_label)
        self._anim_changed(g.anim_fraction())

    def _play_toggled(self, on):
        self.play.setText("Pause" if on else "Play")
        self.gl_widget.set_playing(on)

    def toggle_play(self):
        if self.play is not None:
            self.play.setChecked(not self.play.isChecked())

    def _scrubbed(self, value):
        if self.play.isChecked():
            self.play.setChecked(False)
        self.gl_widget.set_anim_fraction(value / 1000.0)

    def _anim_changed(self, f):
        if getattr(self, "play", None) is None:
            return
        if not self.scrub.isSliderDown():
            self.scrub.blockSignals(True)
            self.scrub.setValue(int(round(f * 1000)) % 1001)
            self.scrub.blockSignals(False)
        anim = getattr(self.vmodel, "animation", None)
        self.phase_label.setText(american_text(anim.phase_label(f)) if anim is not None else "")

    def hideEvent(self, e):
        # nothing animates behind another tab
        if getattr(self, "play", None) is not None and self.play.isChecked():
            self.play.setChecked(False)
        super().hideEvent(e)

    # ------------------------------------------------------------------ views and states
    def configure_reference_scene(self, *, title=None, description=""):
        """Remember an already configured case scene and use comparison instruments.

        The caller first sets its case visibility, camera and labels. Subsequent
        Home/Show all commands return to that case, never the full library model.
        """
        self._set_catalogue_clipping(False)
        g=self.gl_widget;camera=g.camera
        if getattr(camera,'animating',False) and callable(getattr(camera,'snap',None)):camera.snap()
        self._reference_baseline={
            'state':deepcopy(self.state._snapshot()),
            'alpha':deepcopy(getattr(self.state,'part_alpha',None)),
            'opaque':bool(getattr(self.state,'opaque_materials',False)),
            'camera':{key:deepcopy(getattr(camera,key)) for key in
                ('target','distance','yaw','pitch','fov','ortho','ortho_width') if hasattr(camera,key)},
            'viewport':{key:deepcopy(getattr(g,key)) for key in
                ('sections','cut_on','cut_planes','explode','reveal_state','reveal_amount','reveal_target') if hasattr(g,key)},
            'view':getattr(self,'_current_view',None),
        }
        self.state._undo=[]
        self.studio.set_reference_mode(True)
        self.setAccessibleName(f"Anatomical reference: {title or self.entry.name}")
        self._show_selection()
        if description:
            self.studio.set_selection(title or self.entry.name,description)
            self.studio.selection_actions.hide()

    def show_all_reference_parts(self):
        """Restore only anatomy included in the case, retaining the current camera."""
        saved=getattr(self,'_reference_baseline',None)
        if saved is None:return False
        self.state.restore(deepcopy(saved['state']))
        self.state.part_alpha=deepcopy(saved['alpha'])
        self.state.opaque_materials=saved['opaque']
        self.state.clear_selection()
        self.gl_widget.invalidate_labels();self.gl_widget.update()
        return True

    def reset_reference_scene(self):
        """Restore the case's camera and display state as well as its anatomy."""
        saved=getattr(self,'_reference_baseline',None)
        if saved is None:return False
        g=self.gl_widget;camera=g.camera
        camera._anim=None
        for key,value in saved['camera'].items():setattr(camera,key,deepcopy(value))
        for key,value in saved['viewport'].items():
            if key=='explode' and callable(getattr(g,'set_explode',None)):g.set_explode(value)
            else:setattr(g,key,deepcopy(value))
        self.show_all_reference_parts()
        self._view_changed(saved['view'])
        self.state._undo=[]
        g.update()
        return True

    def _catalogue_overview_context(self):
        studio = getattr(self, "studio", None)
        return studio is not None and not any(getattr(studio, name, False)
                                              for name in ("_lesson_mode", "_reference_mode", "_practice"))

    def _set_catalogue_clipping(self, on):
        originals = getattr(self, "_authored_item_clips", ())
        insets = getattr(self, "_catalogue_inset_ids", ())
        for item, original in zip(self.vmodel.items, originals):
            item.clip = bool(original and not (on and item.index in insets))

    def reset_view(self, animate=True):
        if getattr(self,'_reference_baseline',None) is not None:
            return self.reset_reference_scene()
        catalogue = self._catalogue_overview_context()
        overview = (self._catalogue_home_view or catalogue_overview_name(self.vmodel)) if catalogue else None
        if overview:
            self.gl_widget.set_named_view(overview, animate=animate, visibility=True)
        else:
            self.gl_widget.reset_view(animate=animate)
        standalone = catalogue and bool(getattr(self.vmodel, "sidecar", {}).get("local_library"))
        self._fully_visible(authored_start=True, start_view=overview, catalogue_home=standalone)
        if standalone:
            self.explode.setValue(0)
        self._frame_home_composition(animate)

    def _frame_home_composition(self, animate=True):
        """Fit the current home-view visibility to the viewport with room for its fixed overlays.

        The home record supplies direction and visibility. This only adjusts its target and framing;
        choosing a named/detail camera continues to use the authored record unchanged.
        """
        if getattr(getattr(self,'studio',None),'_lesson_mode',False):return
        g = self.gl_widget
        camera = getattr(g, "camera", None)
        bounds = getattr(g, "scene_bounds", None)
        if camera is None or not callable(bounds):
            return
        lo, hi = bounds()
        lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
        if not np.all(np.isfinite(lo)) or not np.all(np.isfinite(hi)):
            return
        # reset_view may be animating toward an authored start record. Resolve that destination before
        # fitting the visible composition, so the final angle remains authored and only the framing changes.
        if getattr(camera, "animating", False):
            camera.snap()
        radius = max(float(np.linalg.norm(hi - lo)) / 2.0, float(getattr(camera, "min_distance", 0.0)) * 0.5)
        aspect = g.aspect()
        distance = camera.fit_distance(radius * 1.15, aspect)
        ortho_width = camera.ortho_fit_width(lo, hi, aspect, camera.yaw, camera.pitch, radius) * 1.15
        target = (lo + hi) / 2.0
        insets = getattr(g, 'label_stage_insets', None)
        if insets is not None and g.width() > 0 and g.height() > 0:
            # Use the actual instrument-free rectangle rather than a fixed
            # full-window margin. Wide specimens otherwise sit under the tree
            # and Reveal controls even though they fit inside the viewport.
            left, top, right, bottom = insets
            width, height = g.width(), g.height()
            if getattr(getattr(self, 'studio', None), '_annotation_mode', False):
                for side_key, (x, _y, zone_width, _height) in getattr(g, 'label_caption_zones', {}).items():
                    if side_key < 0:
                        left = max(left, x+zone_width+24)
                    else:
                        right = max(right, width-x+24)
            rx = max(.15, (width-left-right)/width) / 1.08
            ry = max(.15, (height-top-bottom)/height) / 1.08
            sx, sy = (left-right)/width, (bottom-top)/height
            side, up, back = camera.basis()
            corners = np.array([[x,y,z] for x in (lo[0],hi[0])
                                for y in (lo[1],hi[1]) for z in (lo[2],hi[2])]) - target
            cx, cy, cz = corners @ side, corners @ up, corners @ back
            tx, ty = camera.half_tans(aspect)
            if camera.ortho:
                ortho_width = max(2*np.abs(cx).max()/(min(aspect,1)*rx),
                                  2*np.abs(cy).max()*max(aspect,1)/ry,
                                  camera.min_distance)
                hx, hy = ortho_width/2*min(aspect,1), ortho_width/2/max(aspect,1)
                distance = ortho_width/(2*max(tx,ty))
            else:
                distance = max(float(np.max(cz+np.abs(cx/tx+sx*cz)/rx)),
                               float(np.max(cz+np.abs(cy/ty+sy*cz)/ry)), camera.min_distance)
                hx, hy = distance*tx, distance*ty
                ortho_width = 2*distance*max(tx,ty)
            target = target-side*sx*hx-up*sy*hy
        camera.animate_to(target, distance, camera.yaw, camera.pitch,
                          g.duration() if animate else 0.0, ortho_width=ortho_width)
        g.update()

    def set_named_view(self, name):
        if name == "Full teaching model" and name == self._catalogue_home_view and self._catalogue_overview_context():
            self.reset_view()
            return
        self.gl_widget.set_named_view(name)

    def step_view(self, step):
        names = self._view_names
        if not names:
            return
        cur = getattr(self, "_current_view", None)
        i = names.index(cur) if cur in names else (-1 if step > 0 else 0)
        self.set_named_view(names[(i + step) % len(names)])

    def _view_changed(self, name):
        self._set_catalogue_clipping(self._catalogue_overview_context()
                                    and name == self._catalogue_home_view)
        self._current_view = name
        if hasattr(self,'studio'):
            index=self._view_names.index(name)+1 if name in self._view_names else None
            title = view_title(self.entry.id, name, self.vmodel.cameras.get(name))
            self.studio.set_current_view(name, f'{title} · View {index} of {len(self._view_names)}' if index else '')
        choice = getattr(self, "view_choice", None)
        if choice is not None:
            choice.setCurrentIndex(max(0, choice.findData(name)))
            choice.setToolTip(choice.currentText())
        for n, b in self.view_buttons.items():
            b.setChecked(n == name)
        if "cut_on" in self.vmodel.cameras.get(name, {}):
            if self.cut is not None:
                previous = self.cut.blockSignals(True)
                self.cut.setChecked(self.gl_widget.cut_on)
                self.cut.blockSignals(previous)
                self.studio.cutaway.setChecked(self.gl_widget.cut_on)
            for k, section in enumerate(self.gl_widget.sections):
                self.set_section(k, section is not None)

    def toggle_state(self):
        if self.teased is not None:
            self.teased.setChecked(not self.teased.isChecked())

    # ------------------------------------------------------------------ view controls (the atlas's commands)
    def _toggle_labels(self, on):
        set_labels_on = getattr(self.gl_widget, "set_labels_on", None)
        if callable(set_labels_on):
            set_labels_on(on)
        if hasattr(self, "studio"):
            self.studio.label_pair.set_labels_on(on)
            if not on:self.studio.set_annotation_mode(False)

    def _toggle_label_captions(self):
        show_all = getattr(self.gl_widget, "show_all_labels", None)
        all_open = getattr(self.gl_widget, "labels_all_open", None)
        if callable(show_all) and callable(all_open):
            show_all(not all_open())
            self.studio.label_pair.set_all_open(all_open())
            self.studio.set_annotation_mode(all_open())

    def toggle_labels(self):
        self.labels.setChecked(not self.labels.isChecked())

    def _opacity(self, value):
        _,self.state.part_alpha=tissue_opacity(self.vmodel,self.entry.id,value)
        self.state.render_changed.emit()

    def toggle_xray(self):
        if self.state.ghost_focus is not None:
            self.state.clear_ghost()
        elif self.state.selected:
            self.state.set_ghost_focus(self.state.selected)
        return self.state.ghost_focus is not None

    def isolate_selection(self):
        if self.state.selected:
            self.state.isolate(self.state.selected)
            self.gl_widget.frame_structures(self.state.selected)

    def _can_hide(self,sids):
        if not sids:return False
        if self.state.isolated is None:return True
        remaining=self.state.visible_mask().copy()
        remaining[list(sids)]=False
        return bool(remaining.any())

    def hide_selection(self):
        selected=list(self.state.selected)
        if self._can_hide(selected):
            self.state.set_hidden(selected, True)
            self._show_selection()

    def show_all(self):
        if getattr(self,'_reference_baseline',None) is not None:
            return self.show_all_reference_parts()
        st = self.state
        st.push_undo()
        st.hidden[:] = False
        st.forced[:] = False
        st.isolated = None
        st.ghost_focus = None
        st.system_on[:] = True
        st._vis_dirty()

    def undo(self):
        self.state.undo()

    def frame_selection(self):
        if self.state.selected:
            self.gl_widget.frame_structures(self.state.selected)
        else:
            self.gl_widget.frame_visible()

    def escape(self):
        """Esc: the measurement, then the x-ray, then the selection - as in the atlas."""
        g = self.gl_widget
        if g.measure_points:
            g.clear_measure()
            return True
        if self.state.ghost_focus is not None:
            self.state.clear_ghost()
            return True
        if self.state.selected:
            self.state.clear_selection()
            self._show_selection()
            return True
        return False

    # ------------------------------------------------------------------ selection & details
    def _clicked(self, sid, modifiers):
        if self.click_hook is not None and self.click_hook(sid):
            return
        if sid < 0:
            if self.state.clear_selection():
                self._show_selection()
            return
        self.state.select(self._selection_sids(sid), add=bool(modifiers & Qt.ControlModifier))
        it = self.part_items.get(sid)
        if it:
            if it.isHidden():
                self.filter.clear()
            parent = it.parent()
            while parent is not None:          # every level above it, so the row can be seen
                parent.setExpanded(True)
                parent = parent.parent()
            self.tree.blockSignals(True)
            self.tree.setCurrentItem(it)
            self.tree.blockSignals(False)
            self.tree.scrollToItem(it)
        if self.settings.get("click_action") == "Select and focus" and self.state.selected:
            self.gl_widget.frame_structures(self.state.selected)
        self._show_selection()

    def _double_clicked(self, sid):
        if sid < 0 or self.click_hook is not None:
            return
        action = self.settings.get("double_click_action", "Focus")
        sids = self._selection_sids(sid)
        self.state.select(sids)
        if action == "Isolate":
            self.state.isolate(sids)
        elif action == "X-ray focus":
            self.state.set_ghost_focus(sids)
        self.gl_widget.frame_structures(sids)
        self._show_selection()

    def _context_menu(self, sid, global_pos):
        if self.rclick_hook is not None:
            self.rclick_hook(sid)
            return
        m = QMenu(self)
        if sid >= 0:
            if sid not in self.state.selected:
                self._clicked(sid, Qt.NoModifier)
            it = self.vmodel.items[sid]
            title = m.addAction(it.name)
            title.setEnabled(False)
            m.addSeparator()
            m.addAction("Frame", lambda: self.gl_widget.frame_structures(self.state.selected))
            m.addAction("X-ray others", self.toggle_xray)
            m.addAction("Isolate", self.isolate_selection)
            m.addAction("Hide", self.hide_selection).setEnabled(self._can_hide(list(self.state.selected)))
            g = self.vmodel.group_of(sid)
            if g is not None and len(g.items) > 1:
                action=m.addAction(f"Hide all {g.title.lower()}", lambda: self.state.set_hidden(g.items, True)
                                   if self._can_hide(list(g.items)) else None)
                action.setEnabled(self._can_hide(list(g.items)))
                m.addAction(f"Select all {g.title.lower()}", lambda: (self.state.select(g.items), self._show_selection()))
            if it.atlas:
                m.addAction("Show in the atlas", lambda: self.atlasRequested.emit(list(it.atlas)))
            m.addSeparator()
            from PySide6.QtGui import QGuiApplication
            m.addAction("Copy name", lambda: QGuiApplication.clipboard().setText(it.name))
        else:
            m.addAction("Show all", self.show_all)
            m.addAction("Undo visibility change", self.undo)
            m.addAction("Reset view", self.reset_view)
        m.exec(global_pos)

    def figure_caption(self):
        """(title, caption parts, credit line) for File -> Export labelled figure: what this view shows."""
        m, st, g = self.vmodel, self.state, self.gl_widget
        sel = [m.items[i].name for i in st.selected]
        title = sel[0] if len(sel) == 1 else (f"{len(sel)} parts" if sel else self.entry.name)
        bits = [self.entry.name] if sel else []
        if g.section_items:
            names = [m.items[i].name for i, _a in g.section_items]
            planes = [SECTION_NAMES[k] for k, s in enumerate(g.sections) if s is not None]
            where = (" and ".join(planes) + " section" if planes else "Cut-away") + " through: "
            bits.append(where + ", ".join(names))
        elif sel:
            bits.append(", ".join(sorted(set(sel))))
        bits.append(f"{int(st.visible_mask().sum()):,} of {len(m.items):,} parts visible")
        e = self.entry
        if e.kind == "procedural":
            credit = "Layered Human · procedural model made for the app"
        elif e.id.startswith("file:"):
            credit = f"Layered Human · {getattr(e, 'path', e.name)}"
        else:
            credit = "Layered Human · 3D model made for the app"
        return title, bits, credit

    # ------------------------------------------------------------------ lessons & practice
    def part_ids(self, names):
        """Item indices for part names from a lesson or practice item (exact names, groups and the model's
        aliases, case-insensitive), and the names that matched nothing."""
        return self.entry.resolve(self.vmodel, names)

    def show_lesson_parts(self, names, *, view_name=None):
        """Reset a lesson step, then retain an authored view's camera and cover masks."""
        self._lesson_view_serial = getattr(self, "_lesson_view_serial", 0) + 1
        self.state.clear_selection()
        self._fully_visible()
        if view_name:
            if view_name not in self.vmodel.cameras:
                return [f"view '{view_name}'"]
            self.gl_widget.set_named_view(view_name, animate=False)
            sids, missing = self.part_ids(names)
            if sids:
                # A named view already exposes the subject. Selecting a chamber
                # must not restore its deliberately hidden anterior wall.
                self.state.select(sids)
                self.state.set_ghost_focus(sids)
            self._show_selection()
            return missing
        if not names:
            self.reset_view()
            return []
        if self.entry.id == "cardiac_muscle":
            # A selected cell family should not make the remaining tissue disappear
            # or zoom the lesson into one tiny junction.
            sids, missing = self.part_ids(names)
            self.reset_view()
            self.state.select(sids)
            self._show_selection()
            return missing
        return self.focus_parts(names)

    def focus_parts(self, names):
        """A lesson step's "micro_focus": select these parts, x-ray the rest, label and frame them.
        Returns the names that are not parts of this model."""
        sids, missing = self.part_ids(names)
        if sids:
            self.state.opaque_materials=False
            self.state.set_hidden(sids, False)
            self.state.select(sids)
            self.state.set_ghost_focus(sids)
            self._show_selection()
            # after reset_view, which a freshly opened model queues for its first frame
            serial = getattr(self, "_lesson_view_serial", 0)
            QTimer.singleShot(250, self, lambda: self.gl_widget.frame_structures(sids)
                              if serial == getattr(self, "_lesson_view_serial", 0) else None)
        return missing

    def set_practice(self, click=None, rclick=None):
        """Practice mode takes the clicks, and the parts list and labels are put away: they would give the answer."""
        on = click is not None
        self._lesson_view_serial = getattr(self, "_lesson_view_serial", 0) + 1
        if on and self.click_hook is None:
            camera = self.gl_widget.camera
            self._practice_restore = {
                "state": self.state._snapshot(), "selected": list(self.state.selected),
                "colors": dict(self.state.custom_colors), "undo": list(self.state._undo),
                "labels": self.labels.isChecked(), "side": not self.side.isHidden(),
                "camera": {key: getattr(camera, key).copy() if isinstance(getattr(camera, key), np.ndarray)
                           else getattr(camera, key)
                           for key in ("target", "distance", "yaw", "pitch", "fov", "ortho", "ortho_width")},
                "view": getattr(self, "_current_view", None),
            }
        self.click_hook, self.rclick_hook = click, rclick
        self.studio._practice = on
        self.side.setVisible(not on)
        self.gl_widget.names_hidden = (lambda: True) if on else (lambda: False)
        if on:
            self.labels.setChecked(False)
            self.show_all()
            self.state.clear_selection()
            self.reset_view()
        elif getattr(self, "_practice_restore", None) is not None:
            saved = self._practice_restore
            self._practice_restore = None
            self.state.custom_colors = saved["colors"]
            self.state.restore(saved["state"])
            self.state.select(saved["selected"])
            self.state._undo = saved["undo"]
            self.labels.setChecked(saved["labels"])
            self.side.setVisible(saved["side"])
            camera = self.gl_widget.camera
            camera._anim = None
            for key, value in saved["camera"].items():
                setattr(camera, key, value)
            self._view_changed(saved["view"])
            self.gl_widget.update()
        self.studio.set_practice(on)
        self.gl_widget.invalidate_labels()

    def _refresh_labels(self):
        self.gl_widget.invalidate_labels()

    def on_activated(self, info):
        self.info = info
        self._show_selection()

    def _notes_html(self, clinical, tissues):
        """Clinical notes and histology thumbnails, as Details shows them."""
        html_out = ""
        clinical = "".join(f"<p><b>{esc(t)}</b><br>{esc(x)}</p>" for t, x in dict.fromkeys(map(tuple, clinical)))
        if clinical:
            html_out += f"<p class='overline'>CLINICAL CORRELATIONS</p>{clinical}"
        hist = []
        for tid in dict.fromkeys(tissues):
            t = self.content.tissues.get(tid)
            if not t or not t.get("images"):
                continue
            thumbs = "".join(
                f'<td style="padding:2px"><a href="histo:{esc(tid)}|{i}"><img src="'
                f'{QUrl.fromLocalFile(str(self.content.thumb_path(img))).toString()}" width="96" height="72"></a></td>'
                for i, img in enumerate(t["images"][:3]))
            hist.append(f'<p><b><a href="histo:{esc(tid)}|0">{esc(t["name"])}</a></b></p>'
                        f'<table cellspacing="0" cellpadding="0"><tr>{thumbs}</tr></table>')
        if hist:
            html_out += "<p class='overline'>HISTOLOGY</p>" + "".join(hist)
        return html_out

    def _structure_notes(self, groups):
        """The clinical notes and tissues the part guide gives these structures, and nothing of the whole model's."""
        guides = [self.guide.group(key) for key in sorted(groups)]
        return self._notes_html([note for g in guides for note in g.clinical],
                                [tissue for g in guides for tissue in g.histology])

    def _show_selection(self):
        if hasattr(self, "selection_status"):
            self._update_selection_controls()
        self.gl_widget.invalidate_labels()
        if hasattr(self,"studio"):
            selected = list(self.state.selected)
            self.studio.selection_actions.setVisible(bool(selected) or not self.studio._reference_mode)
            if self.click_hook is not None or not selected:self.studio.set_selection("")
            elif self._selected_family(selected):
                item=self.vmodel.items[selected[0]]
                self.studio.set_selection(self._selected_family(selected),self._part_description(item) or "Selected model structure")
            elif len(selected)==1:
                item=self.vmodel.items[selected[0]]
                self.studio.set_selection(item.name,self._part_description(item) or "Selected model structure")
            else:self.studio.set_selection(f"{len(selected)} parts selected", "Isolate these structures or open their details.")
        if not self.info or self.click_hook is not None:
            return
        sel = list(self.state.selected)
        e, m = self.entry, self.vmodel
        related = " · ".join(f'<a href="micro:{esc(r)}">{esc(self.content.micro_models[r].name)}</a>'
                             for r in e.related if r in self.content.micro_models and r != e.id)
        # The whole model's clinical notes and tissues belong to its overview. A selected structure shows only its
        # own (from the model's part guide), so the adrenal capsule of the kidney never reads about nephritis.
        tail = self._notes_html(e.clinical, e.histology)
        if related:
            tail += f"<p class='overline'>RELATED MODELS</p><p>{related}</p>"
        if e.credit_html:
            tail += f"<p class='muted'>{e.credit_html}</p>"
        overview = (f"<p class='overline'>THE WHOLE MODEL</p><p><a href=\"modeloverview:{esc(e.id)}\">About the "
                    f"{esc(e.name)} model</a> – its overview, clinical notes and histology.</p>")
        family = self._selected_family(sel)
        if family:
            descriptions = list(dict.fromkeys(self._part_description(m.items[i]) for i in sel
                                              if self._part_description(m.items[i])))
            description = descriptions[0] if descriptions else "No written description is included for this structure."
            notes = self._structure_notes({m.items[i].group for i in sel})
            body = (f"<div class='crumb'>{esc(e.name)} › {esc(family)}</div>"
                    f"<p class='summary'>{esc(description)}</p>{notes}{overview}")
            self.info.show_html(f"<h1>{esc(family)}</h1>", body)
        elif len(sel) == 1:
            it = m.items[sel[0]]
            g = m.group_of(it.index)
            siblings = [m.items[i].name for i in (g.items if g else []) if i != it.index]
            atlas = ""
            if it.atlas:
                atlas = (f"<p><a href=\"atlas:{esc('|'.join(it.atlas))}\">Show {esc(it.name.lower())} in the "
                         f"atlas</a></p>")
            desc = self._part_description(it) or "No written description is included for this part."
            size = ""
            if m.metres_per_unit and it.parts and not m.sidecar.get("mixed_schematic_scale"):
                b = m.item_bounds([it.index])
                if b is not None:
                    ext = sorted((b[1] - b[0]) * m.metres_per_unit, reverse=True)
                    size = f"<p class='muted'>About {self.gl_widget._format_length(ext[0])} across</p>"
            more = ""
            if siblings:
                shown = siblings[:24]
                extra = f" and {len(siblings) - len(shown)} more" if len(siblings) > len(shown) else ""
                more = (f"<p class='overline'>ALSO IN {esc(self.guide.path(it.group, it.group)[1].upper())}</p>"
                        f"<p class='muted'>{esc(' · '.join(shown))}{esc(extra)}</p>")
            body = (f"<div class='crumb'>{esc(e.name)} › {esc(self._structure_name(it))}</div>"
                    f"<p class='summary'>{esc(desc)}</p>{size}{atlas}{self._structure_notes({it.group})}{more}"
                    f"{overview}")
            self.info.show_html(f"<h1>{esc(it.name)}</h1>", body)
        elif len(sel) > 1:
            rows=[]
            for index in sel:
                item=m.items[index]
                href=QUrl('modelpart:'+e.id+'|'+str(index)).toString()
                description=self._part_description(item) or 'No written description is included for this part.'
                rows.append(f'<p><a href="{esc(href)}"><b>{esc(item.name)}</b></a><br>{esc(brief(description,320))}</p>')
            body=(f"<div class='crumb'>{esc(e.name)}</div>"
                  "<p class='summary'>Choose a part below to open its individual details.</p>"+''.join(rows)+overview)
            self.info.show_html(f"<h1>{len(sel)} selected parts</h1>",body)
        else:
            groups = []
            for gr in m.groups:
                if e.id == "cardiac_muscle":
                    groups.append(f"<p><b>{esc(gr.title)}</b></p>")
                    continue
                names = " · ".join(esc(m.items[i].name) for i in gr.items[:12])
                if len(gr.items) > 12:
                    names += f" · … ({len(gr.items)} in all)"
                groups.append(f"<p><b>{esc(gr.title)}</b><br><span class='muted'>{names}</span></p>")
            hint = ("Click any part in 3D or in the list to read about it. Use the cut-away, a section, "
                    "Separate parts and X-ray to see inside." if m.kind != "glb" else
                    "Click any part in 3D or in the list to read about it. Hide parts (H) or use a section to "
                    "look inside; Labels names everything in view.")
            body = (f"<p class='summary'>{esc(e.summary)}</p><p class='muted'>{hint}</p>"
                    f"<p class='overline'>PARTS</p>{''.join(groups)}{tail}")
            self.info.show_html(f"<h1>{esc(e.name)}</h1>", body)
