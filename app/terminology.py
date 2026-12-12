"""English display spelling without changing authored identifiers or source assets."""
import re


# Match the British root, including common compounds. A bare substring replace
# would corrupt already-American gastroesophageal and tracheoesophageal.
_BRITISH = re.compile(r"(?<![a-z])(?P<prefix>trans|mega|juxta|para|peri|retro|gastro|tracheo|cardio|broncho|pharyngo|endo)?o+esophag",
                      re.IGNORECASE)
# HTML/SVG attributes and links carry stable targets, even when their visible
# labels use American English. Leave those spans byte-for-byte intact.
_PROTECTED = re.compile(r"(<[^>]*>|(?:[a-z][a-z0-9+.-]*:(?://)?|www\.)[^\s<>]+|"
                        r"(?:[a-z]:[\\/]|(?:\.{1,2}|data|models|app)[\\/])[^\s<>]+|"
                        r"\b[\w.-]+\.(?:glb|gltf|npz|json|svg|png|jpg|jpeg|webp|md|pdf)\b)", re.IGNORECASE)
_DISPLAY_FIELDS = frozenset({
    "name", "base", "title", "summary", "text", "note", "description", "caption",
    "q", "a", "prompt", "answer", "answers", "options", "choices", "explanation", "why", "hint",
    "clinical", "action", "blood_supply", "innervation", "objectives", "takeaways",
    "tags", "reading", "features", "unit", "scale_note", "atlas_note", "label",
    "focus", "show", "ghost_focus", "frame_on", "structure", "structures", "atlas",
    "subsystem", "collections", "micro_focus", "items", "contains",
})
_IDENTITY_FIELDS = frozenset({
    "id", "key", "latin", "file", "path", "url", "source", "href", "link",
    "model", "model_id", "diagram", "view", "camera", "state", "group", "groups",
    "histology", "related", "prereq", "practice_from", "see_also", "def",
})


def _replace(match):
    prefix = match.group("prefix") or ""
    word = match.group()[len(prefix):]
    result = word.lstrip("oO")
    return prefix + (result[:1].upper() + result[1:] if word[0].isupper() else result)


def american_text(text):
    """Use esophagus/esophageal (and derivatives) in English text only."""
    # Even prefixed and doubled-o matches contain this literal. Most atlas
    # labels and full paragraphs can skip both regular expressions entirely.
    if (not isinstance(text, str) or len(text) < 8 or "oesophag" not in text.casefold()
            or not _BRITISH.search(text)):
        return text
    spans = _PROTECTED.split(text)
    return "".join(span if i % 2 else _BRITISH.sub(_replace, span) for i, span in enumerate(spans))


def canonical_name(text):
    """One lookup/search form for American and legacy British human names."""
    folded = str(text or "").strip().casefold()
    return _BRITISH.sub(_replace, folded) if "oesophag" in folded else folded


class NameAliases(dict):
    """Lookup English names in either spelling while retaining saved dict keys."""

    _aliases = None

    def __init__(self, /, *args, **kwargs):
        self._aliases = None
        dict.__init__(self, *args, **kwargs)

    def __getstate__(self):
        # copy.copy restores instance attributes before replaying dict items.
        # A shared index would let a draft change the original's saved spelling.
        return {key: value for key, value in vars(self).items() if key != "_aliases"}

    def _authored_key(self, key):
        if not self or dict.__contains__(self, key):
            return key
        if isinstance(key, str) and key.startswith(("card:", "micro:")):
            return key
        # Notes and review history are probed for many absent structures. Index
        # stored keys only, retaining the first spelling on a normalized tie.
        if self._aliases is None:
            self._aliases = {canonical_name(stored): stored for stored in reversed(self)}
        return self._aliases.get(canonical_name(key), key)

    def __contains__(self, key):
        return dict.__contains__(self, self._authored_key(key))

    def __getitem__(self, key):
        return dict.__getitem__(self, self._authored_key(key))

    def get(self, key, default=None):
        return dict.get(self, self._authored_key(key), default)

    def __setitem__(self, key, value):
        key = self._authored_key(key)
        dict.__setitem__(self, key, value)
        if self._aliases is not None:
            self._aliases.setdefault(canonical_name(key), key)

    def setdefault(self, key, default=None):
        key = self._authored_key(key)
        value = dict.setdefault(self, key, default)
        if self._aliases is not None:
            self._aliases.setdefault(canonical_name(key), key)
        return value

    def pop(self, key, *default):
        key = self._authored_key(key)
        self._aliases = None
        return dict.pop(self, key, *default)

    # Native dict mutators bypass __setitem__. A deletion can also expose
    # another spelling of the same name, so rebuild lazily on the next miss.
    def __delitem__(self, key):
        self._aliases = None
        dict.__delitem__(self, key)

    def clear(self):
        self._aliases = None
        dict.clear(self)

    def popitem(self):
        self._aliases = None
        return dict.popitem(self)

    def update(self, /, *args, **kwargs):
        try:
            dict.update(self, *args, **kwargs)
        finally:
            self._aliases = None

    def __ior__(self, other):
        self.update(other)
        return self


def display_content(value, *, text=False):
    """Copy known English fields; preserve dictionary keys, IDs, links and Latin.

    This is for teaching-content schemas, not geometry or control documents.
    Unknown string fields stay authored unless nested inside an English field.
    """
    return _display_copy(value, text)


def _display_copy(value, text):
    # Most leaves in the atlas are plain strings or numeric geometry metadata.
    # Bypass recursive container dispatch for these, but keep *all* mutable
    # non-identity containers independent of their authored inputs.
    if isinstance(value, str):
        return american_text(value) if text else value
    if isinstance(value, dict):
        copied = {}
        for key, item in value.items():
            if key not in _IDENTITY_FIELDS:
                if isinstance(item, str):
                    if text or key in _DISPLAY_FIELDS:
                        item = american_text(item)
                elif isinstance(item, (dict, list, tuple)):
                    item = _display_copy(item, text or key in _DISPLAY_FIELDS)
            copied[key] = item
        return copied
    if isinstance(value, list):
        if not text:
            return [_display_copy(item, False) if isinstance(item, (dict, list, tuple)) else item for item in value]
        return [_display_copy(item, text) for item in value]
    if isinstance(value, tuple):
        return tuple(_display_copy(item, text) for item in value)
    return value
