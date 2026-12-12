"""Exercise the hidden window with the shell suite's isolated settings and metadata."""
import unittest
from unittest.mock import patch

from PySide6.QtCore import QCoreApplication, QEvent

from tests.test_main_window_shell_ui import Dataset, MainWindow, ModelLoader, QAPP, config
from app.ui.nav import NavTabWidget


class InitialStudyPagesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = Dataset(config.DATA_DIR)

    def _open(self):
        self.enterContext(patch.object(Dataset, "load_geometry", side_effect=AssertionError("geometry")))
        self.enterContext(patch.object(ModelLoader, "request", side_effect=AssertionError("model")))
        self.enterContext(patch("app.viewer.catalog.load_catalog", return_value={}))
        self.added = []
        add_tab = NavTabWidget.addTab

        def record(tabs, page, label):
            self.added.append(label)
            return add_tab(tabs, page, label)

        with patch.object(NavTabWidget, "addTab", record):
            window = MainWindow(self.dataset, restore=False)
        self.addCleanup(self._dispose, window)
        return window

    @staticmethod
    def _dispose(window):
        window.close()
        window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        QAPP.processEvents()

    def test_study_pages_are_ready_in_collection_without_temporary_explore_tabs(self):
        window = self._open()
        tabs = window.tabs
        self.assertEqual([tabs.tabText(i) for i in range(tabs.count())], ["Systems", "Regions", "Tree", "View"])
        self.assertIs(tabs.currentWidget(), window.systems)
        pages = window.collection_workspace.pages
        expected = [window.catalog, window.histology_panel, window.radiology_browser, window.lessons_panel]
        self.assertEqual([pages.widget(i) for i in range(pages.count())], expected)
        self.assertIs(pages.currentWidget(), window.catalog)
        self.assertTrue({"Histology", "Radiology", "Lessons"}.isdisjoint(self.added))
        for page in expected[1:]:
            window._show_nav_page(page)
            self.assertIs(pages.currentWidget(), page)

    def test_unavailable_optional_pages_keep_the_catalog_and_notice(self):
        with patch("app.ui.histology.HistologyBrowser", side_effect=ImportError("missing histology")), \
                patch("app.radiology.load_cases", side_effect=OSError("missing cases")), \
                patch("app.lessons.load_lessons", side_effect=ValueError("invalid lesson")):
            window = self._open()
        self.assertIsNone(window.histology_panel)
        self.assertIsNone(window.radiology_browser)
        self.assertIsNone(window.lessons_panel)
        self.assertEqual(window.collection_workspace.pages.count(), 1)
        self.assertIs(window.collection_workspace.pages.currentWidget(), window.catalog)
        self.assertEqual(window._startup_notices, ["Radiology could not be opened: missing cases"])

    def test_late_lesson_index_failure_preserves_the_existing_explore_fallback(self):
        with patch("app.main_window.SearchIndex.add_lessons", side_effect=ValueError("invalid index")):
            window = self._open()
        self.assertIsNone(window.lessons_panel)
        tabs = window.tabs
        self.assertEqual([tabs.tabText(i) for i in range(tabs.count())],
                         ["Systems", "Regions", "Tree", "Lessons", "View"])
        self.assertTrue(tabs.choose("Lessons"))
        self.assertTrue(tabs.currentWidget().lessons)
        self.assertEqual(window.collection_workspace.pages.count(), 3)
