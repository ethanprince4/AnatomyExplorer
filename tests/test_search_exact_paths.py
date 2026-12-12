"""Small regressions for ranked atlas queries, spelling and content ownership."""
from difflib import SequenceMatcher
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from app.search import SearchEntry, SearchIndex, normalize
from app.terminology import NameAliases, american_text, canonical_name, display_content


def index_of(*entries):
    index = SearchIndex(SimpleNamespace(systems=[], structures=[], landmarks=[], nodes={}))
    index._prepare(entries)
    index.entries.extend(entries)
    return index


def structure(name, **fields):
    return SearchEntry("structure", name, "", [], **fields)


class RankedSearchTests(unittest.TestCase):
    def test_prefixes_substrings_alternates_and_repeated_words(self):
        entries = [structure(name) for name in (
            "Zarc Proximal", "Arcus Process", "Arc Proximal", "Process Arc", "Arc Pro",
            "Zarcus Proximal", "Arcus")]
        entries.append(structure("Radius", alt="Arc Pro"))
        index = index_of(*entries)
        self.assertEqual(index.search("Árc—PRO"), [entries[i] for i in (4, 7, 2, 1, 3, 0)])
        self.assertEqual(index.search("arc arc")[0], entries[6])
        self.assertNotIn(entries[0], index.search("arc arc"))
        self.assertEqual(index.search("arc", limit=-1), index.search("arc")[:-1])
        self.assertEqual(index.search("arc", limit=0), [])
        self.assertEqual(index.search("\N{COMBINING ACUTE ACCENT}—\t"), [])

    def test_encounter_order_penalties_and_no_fuzzy_if_any_direct_match(self):
        entries = [structure("Carpal", system=s, node=str(i))
                   for i, s in enumerate(("attachments", "reference", "skeletal", "muscular"))]
        index = index_of(*entries)
        self.assertEqual(index.search("carpal"), [entries[i] for i in (2, 3, 1, 0)])
        with patch("app.search.SequenceMatcher", wraps=SequenceMatcher) as matcher:
            self.assertEqual(index.search("carpl"), entries)
            matcher.assert_called_once_with(None, "carpl", "carpal")
        index.replace_models({"model": SimpleNamespace(name="Carpl", kind_name="Model", id="m")})
        self.assertEqual([e.node for e in index.search("carpl")], ["m"])
        index.replace_models({"model": SimpleNamespace(name="Other", kind_name="Model", id="m")})
        self.assertEqual(index.search("carpl"), entries)

    def test_exact_fuzzy_threshold_length_and_multiset_boundaries(self):
        short = "a" * 39
        index = index_of(structure(short), structure(short[:-1]), structure("zzzz"))
        self.assertEqual(index.search(short + "b" * 22), index.entries[:1])
        index = index_of(structure(short + "b" * 11), structure(short[:-1] + "b" * 12))
        self.assertEqual(index.search(short + "c" * 11), index.entries[:1])
        with patch("app.search.SequenceMatcher", side_effect=AssertionError("impossible score")):
            self.assertEqual(index.search("b" * 50), [])
            self.assertEqual(index.search("z" * 400), [])

    def test_title_words_only_for_fuzzy_and_synonyms_before_scoring(self):
        title = structure("Left femur")
        alt = structure("Unrelated", alt="Femur")
        index = index_of(alt, title)
        self.assertEqual(index.search("thigh-bone"), [alt, title])
        self.assertEqual(index.search("femurr"), [title])
        self.assertEqual(normalize("  Oe\u0301sophagus / Ｃ１, Straße "), "esophagus c1 strasse")


class SpellingPathTests(unittest.TestCase):
    def test_compounds_and_protected_spans(self):
        markup = '<a href="https://example.org/oesophagus">Oesophagus</a> data/oesophagus.svg'
        self.assertEqual(american_text(markup), markup.replace(">Oesophagus<", ">Esophagus<"))
        for spelling in ("gastrooesophageal", "gastroesophageal", "GASTROOESOPHAGEAL"):
            self.assertEqual(canonical_name(spelling), "gastroesophageal")
        self.assertEqual(american_text("ParaOesophageal and oeſophageal"), "ParaEsophageal and eſophageal")
        self.assertEqual(canonical_name("  Oeſophagus  "), "esophagus")
        self.assertIsNone(american_text(None))

    def test_nested_display_fields_copy_mutable_containers_and_protect_identity(self):
        raw = {"unknown": ["oesophagus", {"text": "oesophagus", "extra": [[1, 2, 3]]}],
               "clinical": [("Oesophagus", {"latin": "Oesophagus", "other": "oesophagus"})],
               "state": {"text": "oesophagus"}}
        shown = display_content(raw)
        self.assertIs(shown["state"], raw["state"])
        self.assertEqual(shown["unknown"], ["oesophagus", {"text": "esophagus", "extra": [[1, 2, 3]]}])
        self.assertEqual(shown["clinical"], [("Esophagus", {"latin": "Oesophagus", "other": "esophagus"})])
        shown["unknown"][1]["extra"][0].append(4)
        self.assertEqual(raw["unknown"][1]["extra"], [[1, 2, 3]])
        self.assertEqual(raw["clinical"][0][0], "Oesophagus")

    def test_alias_ties_bulk_updates_deletion_and_protected_keys(self):
        names = NameAliases({"Oesophagus": 1, "Esophagus": 2, "card:Oesophagus": 3})
        self.assertEqual(names["esophagus"], 1)
        self.assertEqual(names["Esophagus"], 2)
        self.assertNotIn("card:Esophagus", names)
        names["oesophagus"] = 4
        self.assertEqual(names.pop("ESOPHAGUS"), 4)
        self.assertEqual(names.setdefault("OESOPHAGUS", 5), 2)
        del names["Esophagus"]
        self.assertNotIn("esophagus", names)
        names.update({"Oesophagus": 6})
        self.assertEqual(names.get("esophagus"), 6)
        names |= {"Gastrooesophageal": 7}
        self.assertEqual(names["gastroesophageal"], 7)
        names.popitem()
        self.assertNotIn("gastroesophageal", names)
        names.clear()
        self.assertNotIn("esophagus", names)


if __name__ == "__main__":
    unittest.main()
