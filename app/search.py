import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from operator import itemgetter

from .terminology import canonical_name


_SEPARATORS = re.compile(r"[^a-z0-9]+")
_KIND_BONUS = {"structure": 3, "group": 2, "landmark": 0, "clinical": 1, "tissue": 1, "micro": 1,
               "lesson": 2, "radiology": 2}


def normalize(text):
    text = unicodedata.normalize("NFKD", text or "")
    if not text.isascii():
        text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return _SEPARATORS.sub(" ", canonical_name(text)).strip()


@dataclass
class SearchEntry:
    kind: str                # "structure", "group", "landmark"
    title: str
    subtitle: str
    sids: list
    system: str = None
    landmark: int = None
    node: str = None
    alt: str = ""
    norm: str = field(default="", repr=False)
    norm_alt: str = field(default="", repr=False)
    words: tuple = field(default=(), repr=False)


SYNONYMS = {
    "thigh bone": "femur", "shin bone": "tibia", "kneecap": "patella", "collarbone": "clavicle",
    "shoulder blade": "scapula", "breastbone": "sternum", "jaw": "mandible", "voice box": "larynx",
    "windpipe": "trachea", "gullet": "esophagus", "oesophagus": "esophagus", "tailbone": "coccyx",
    "biceps": "biceps brachii", "triceps": "triceps brachii", "quads": "quadriceps femoris",
    "hamstrings": "biceps femoris", "lats": "latissimus dorsi", "pecs": "pectoralis major",
    "traps": "trapezius", "delts": "deltoid", "calf": "gastrocnemius", "achilles": "calcaneal tendon",
    "funny bone": "ulnar nerve", "atlas": "atlas c1", "axis": "axis c2", "ear drum": "tympanic membrane",
}


EPONYM = re.compile(r"\b((?:[A-Z][a-zé'\-]+[ -]){1,3}(?:syndrome|sign|signs|fracture|disease|palsy|triad|test|"
                    r"lesion|lesions|hernia|contracture|neuralgia|angina|aphasia|malformation|haematoma|"
                    r"tenosynovitis|thyroiditis|node|nodule|tumour|phenomenon|manoeuvre|procedure|ulcer))\b")


class SearchIndex:
    def __init__(self, dataset):
        self.ds = dataset
        self.entries = []
        seen = {}
        sysname = {s["key"]: s["name"] for s in dataset.systems}
        for s in dataset.structures:
            key = (s["base"], s["system"], s["role"], s["name"])
            if key in seen:
                seen[key].sids.append(s["id"])
                continue
            sub = s["subsystem"] or ""
            subtitle = sysname[s["system"]] + (f" · {sub}" if sub else "")
            if s["system"] == "attachments" and "on" in s:
                subtitle = f"Muscle attachment on {dataset.structures[s['on']]['base']}"
            e = SearchEntry("structure", s["name"], subtitle, [s["id"]], s["system"], alt=s.get("latin") or "")
            seen[key] = e
            self.entries.append(e)
        for nid, node in dataset.nodes.items():
            if node["kind"] == "group" and node["count"] > 1:
                e = SearchEntry("group", node["name"], f"Group · {node['count']} structures · {sysname[node['system']]}",
                                None, node["system"], node=nid, alt=node.get("latin") or "")
                self.entries.append(e)
        lm_seen = {}
        for i, lm in enumerate(dataset.landmarks):
            host = dataset.structures[lm["sid"]]
            key = (lm["name"], host["base"])
            if key in lm_seen:
                lm_seen[key].sids.append(lm["sid"])
                continue
            e = SearchEntry("landmark", lm["name"], f"Landmark on {host['base']}", [lm["sid"]], host["system"],
                            landmark=i, alt=lm.get("latin") or "")
            lm_seen[key] = e
            self.entries.append(e)
        self._prepare(self.entries)

    @staticmethod
    def _prepare(entries):
        for e in entries:
            e.norm = normalize(e.title)
            e.norm_alt = normalize(e.alt)
            e.words = tuple(e.norm.split())

    def add_content(self, content):
        """Index clinical correlations, histology tissues and 3D models from a ContentIndex."""
        ds = self.ds
        by_base = {}
        for s in ds.structures:
            if not s.get("role"):
                by_base.setdefault(canonical_name(s["base"]), []).append(s["id"])
        group_of = {canonical_name(n["name"]): nid for nid, n in ds.nodes.items() if n["kind"] != "structure"}
        added = []
        for entry in content.clinical:
            sids = []
            for t in entry["targets"]:
                key = canonical_name(t)
                if key in by_base:
                    sids += by_base[key]
                elif key in group_of:
                    sids += ds.node_structures(group_of[key])
            if not sids:
                continue
            system = ds.structures[sids[0]]["system"]
            # named signs, syndromes and fractures in the text ("Colles fracture", "Horner syndrome") are searchable
            terms = EPONYM.findall(entry["text"])
            alt = " · ".join(dict.fromkeys(terms)) or " ".join(entry.get("tags", []))
            added.append(SearchEntry("clinical", entry["title"], "Clinical · " + ", ".join(entry["targets"][:3]),
                                     list(dict.fromkeys(sids)), system, alt=alt))
        for t in content.tissues.values():
            if t.get("images"):
                added.append(SearchEntry("tissue", t["name"], "Histology · " + " › ".join(t["path"]), [], None,
                                         node=t["id"]))
        for m in content.micro_models.values():
            kind = getattr(m, "kind_name", "3D model")
            added.append(SearchEntry("micro", m.name, kind[:1].upper() + kind[1:], [], None, node=m.id))
        self._prepare(added)
        self.entries.extend(added)

    def add_lessons(self, lessons):
        """So that searching offers the guided lesson as well as structures."""
        """So that searching 'carpal tunnel' offers the guided lesson as well as the structures."""
        added = []
        for lesson in lessons:
            keywords = " ".join(n for step in lesson.steps for n in step.get("focus", []) + step.get("show", []))
            added.append(SearchEntry("lesson", lesson.title,
                                     f"Lesson · {lesson.system_name} · {lesson.region_name} · {len(lesson)} steps",
                                     [], None, node=lesson.id,
                                     alt=" ".join([lesson.summary, keywords] + lesson.tags + lesson.objectives)))
        self._prepare(added)
        self.entries.extend(added)

    def replace_models(self, catalog):
        """Refresh bounded model metadata without duplicating other indexed content."""
        self.entries[:] = [entry for entry in self.entries if entry.kind != "micro"]
        added = [SearchEntry("micro", model.name, model.kind_name, [], None, node=model.id)
                 for model in catalog.values()]
        self._prepare(added)
        self.entries.extend(added)

    def add_radiology(self, cases):
        """So that searching 'chest x-ray', 'scaphoid' or 'CT head' offers the matching case."""
        added = []
        for case in cases:
            terms = [lab.text for lab in case.labels] + [n for lab in case.labels for n in lab.structures]
            # Optional label text must not prevent the whole application opening.
            # Keep valid structure names searchable without altering authored data.
            keywords = " ".join(dict.fromkeys(term for term in terms if isinstance(term, str) and term.strip()))
            added.append(SearchEntry("radiology", case.title,
                                     f"Radiology · {case.modality} · {case.region}", [], None,
                                     node=case.id, alt=f"{case.modality} {case.summary} {keywords}"))
        self._prepare(added)
        self.entries.extend(added)

    def search(self, query, limit=150):
        q = normalize(query)
        if not q:
            return []
        q = SYNONYMS.get(q, q)
        # All three matching rules require the longest query word somewhere in
        # the same field. Reject misses in str.__contains__ before scoring.
        words = dict.fromkeys(q.split())
        needle = max(words, key=len)
        prefixes = [(word, " " + word) for word in words]
        results = []
        for e in self.entries:
            score = self._score(e.norm, q, prefixes) if needle in e.norm else 0
            if score < 96 and needle in e.norm_alt:
                score = max(score, self._score(e.norm_alt, q, prefixes) - 4)
            if not score:
                continue
            score += _KIND_BONUS[e.kind]
            if e.system == "attachments":
                score -= 6
            elif e.system == "reference":
                score -= 3
            score -= min(len(e.norm), 80) * 0.05
            results.append((score, e))
        if not results and len(q) >= 4:
            results = self._fuzzy(q)
        results.sort(key=itemgetter(0), reverse=True)
        return [e for _, e in results[:limit]]

    @staticmethod
    def _score(norm, q, prefixes):
        if norm == q:
            return 100
        if norm.startswith(q):
            return 90
        if q == prefixes[0][0]:
            # The caller has already found this single word in the field.
            return 75 if prefixes[0][1] in norm else 65
        # Normalization leaves only single spaces between words. Check those
        # boundaries directly, including for long lesson and radiology text.
        for word, boundary in prefixes:
            if not norm.startswith(word) and boundary not in norm:
                return 65 if q in norm else 0
        return 80 if norm.startswith(prefixes[0][0]) else 75

    def _fuzzy(self, q):
        """Score each distinct title or title word at most once per miss."""
        # ratio = 2 * matched / (n + m). To reach .78, 100 * matched
        # must be >= 39 * (n + m). Neither the shorter length nor the
        # character multiset intersection can be smaller than matched.
        n = len(q)
        shortest, longest = (39 * n + 60) // 61, 61 * n // 39
        counts = Counter(q).items()
        ratios = {}
        results = []
        for e in self.entries:
            best = 0
            for term in (*e.words, e.norm):
                if not shortest <= len(term) <= longest:
                    continue
                ratio = ratios.get(term)
                if ratio is None:
                    allowed_missing = (61 * n - 39 * len(term)) // 100
                    for c, count in counts:
                        missing = count - term.count(c)
                        if missing > 0:
                            allowed_missing -= missing
                            if allowed_missing < 0:
                                ratio = 0
                                break
                    else:
                        # Keep the original matcher orientation and autojunk rules.
                        ratio = SequenceMatcher(None, q, term).ratio()
                    ratios[term] = ratio
                if ratio > best:
                    best = ratio
            if best >= 0.78:
                results.append((best * 40, e))
        return results
