"""Hidden native widgets and tiny search fixtures. No atlas, renderer or model loads."""
import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from app.search import SearchEntry, SearchIndex
from app.ui.search_panel import ModelCatalogPanel, ROLE_ENTRY, SearchPanel
from app.ui.wall_search import fold


class NavigationPathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_filter_counts_before_cap_and_enter_flushes_latest_debounce(self):
        ds = SimpleNamespace(systems=[], structures=[], nodes={}, landmarks=[], n=0)
        index = SearchIndex(ds)
        index.entries = [SearchEntry("structure", "Radius", "Arm", [i]) for i in range(151)]
        models = [SearchEntry("micro", "Radius model " + letter, "Model", [], node=letter) for letter in "AB"]
        index.entries.extend(models)
        index._prepare(index.entries)
        panel = SearchPanel(ds, index)
        self.addCleanup(panel.deleteLater)
        opened = []
        panel.activated.connect(opened.append)
        panel.edit.setText("radius")
        panel._timer.stop()
        panel._run()
        self.assertEqual(panel.shown, 150)
        self.assertIn("150 of 153", panel.info.text())
        first = panel.list.item(0)
        panel.kind_filter.setCurrentIndex(panel.kind_filter.findData("micro"))
        self.assertTrue(first.isHidden())
        panel.edit.setText("no match")
        panel.edit.setText("radius")
        QTest.keyClick(panel.edit, Qt.Key_Down)
        self.assertFalse(panel._timer.isActive())
        self.assertEqual(panel.shown, 2)
        self.assertIs(first, panel.list.item(0))
        self.assertIs(first.data(ROLE_ENTRY), models[0])
        self.assertEqual(first.data(Qt.AccessibleTextRole), "Radius model A. 3D model · Model")
        QTest.keyClick(panel.edit, Qt.Key_Return)
        self.assertEqual(opened, models[1:])
        panel.kind_filter.setCurrentIndex(0)
        QTest.keyClick(panel.edit, Qt.Key_Escape)
        self.assertFalse(panel._timer.isActive())
        panel._activate_current()
        self.assertEqual(opened, models[1:])
        self.assertEqual(panel.shown, 0)
        self.assertTrue(all(panel.list.item(i).isHidden() for i in range(panel.list.count())))

    def test_fold_keeps_first_parent_and_resolves_each_group_once(self):
        groups = {"b": [2, 1, 0], "a": [1, 0], "alias": [0, 1, 2], "attachment": [3]}
        resolver = Mock(side_effect=groups.__getitem__)
        ds = SimpleNamespace(nodes=groups, node_structures=resolver,
                             structures=[{"base": name} for name in ("Muscle", "B", "C", "muscle")])
        child = SearchEntry("structure", "Part", "", [1])
        outer = SearchEntry("group", "Outer", "", None, "muscular", node="b")
        inner = SearchEntry("group", "Inner", "", None, "muscular", node="a")
        duplicate = SearchEntry("group", "Outer", "", None, "muscular", node="alias")
        attachment = SearchEntry("group", "Origin", "", None, "attachments", node="attachment")
        self.assertEqual(fold([child, outer, inner, duplicate, attachment], ds), [outer])
        self.assertEqual(resolver.call_count, len(groups))
        # A lower-ranked outer parent must not replace the first matching
        # parent when resolving a child. Each row folds just one level.
        self.assertEqual(fold([child, inner, outer], ds), [inner, outer])

    def test_same_id_catalog_metadata_changes_are_immediate(self):
        model = SimpleNamespace(name="Múscle", summary="Limb", kind="glb", kind_name="3D model",
                                id="m", targets={"structures": ["Oesophagus"]}, histology=[],
                                credit_html="", scale_note="")
        content = SimpleNamespace(micro_models={"m": model}, tissues={})
        panel = ModelCatalogPanel(content)
        self.addCleanup(panel.deleteLater)
        panel.edit.setText("muscle esophagus")
        self.assertEqual(panel.shown, 1)
        model.targets["structures"][0] = "Heart"
        panel._run()
        self.assertEqual(panel.shown, 0)
        panel.edit.setText("heart")
        self.assertEqual(panel.shown, 1)
        content.micro_models = {"m": SimpleNamespace(**{**vars(model), "targets": {}, "name": "Kidney"})}
        panel._run()
        self.assertEqual(panel.shown, 0)
        panel.edit.setText("kidney")
        self.assertIs(panel.list.currentItem().data(ROLE_ENTRY), content.micro_models["m"])


if __name__ == "__main__":
    unittest.main()
