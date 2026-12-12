"""A working copy of notes must never choose keys for another dictionary."""
from copy import copy
import unittest

from app.terminology import NameAliases


class AliasCopyTests(unittest.TestCase):
    def test_shallow_copy_does_not_share_authored_spellings(self):
        notes = NameAliases({"Oesophagus": ["first"]})
        self.assertEqual(notes.get("esophagus"), ["first"])  # warm the lookup
        draft = copy(notes)
        self.assertIs(draft["ESOPHAGUS"], notes["Oesophagus"])
        draft["Radius"] = "draft"
        notes["RADIUS"] = "saved"
        notes.setdefault("Ulna", "saved")
        draft.setdefault("ULNA", "draft")
        self.assertEqual(list(notes), ["Oesophagus", "RADIUS", "Ulna"])
        self.assertEqual(list(draft), ["Oesophagus", "Radius", "ULNA"])
