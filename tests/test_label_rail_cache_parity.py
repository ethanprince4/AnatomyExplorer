"""Remote Qt image checks for the shared atlas and model-view caption caches."""
import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtGui import QFont, QImage, QPainter
from PySide6.QtWidgets import QApplication

from app.ui import label_rails


APP = QApplication.instance() or QApplication([])


class RailCacheTests(unittest.TestCase):
    def setUp(self):
        label_rails._clear_caption_cache()
        self.addCleanup(label_rails._clear_caption_cache)

    def paint(self, font_size=11, dx=0., selected=(), narrow=False):
        image = QImage(1000, 600, QImage.Format_ARGB32_Premultiplied)
        image.setDevicePixelRatio(1.25)
        image.fill(0)
        painter = QPainter(image)
        try:
            rows = [(0, 0, 314.25 + dx, 162.5, "Subclavian artery, left"),
                    (1, 1, 518.75 + dx, 248.75, "Posterior interosseous nerve")]
            width = 129 if narrow else 227
            rects = label_rails.paint_label_rails(
                painter, (800, 480), QFont("Fira Sans", font_size), rows, (1, 0), {1, 0}, set(selected),
                specimen_bounds=(275. + dx, 30., 545. + dx, 430.),
                caption_zones={-1: (8, 50, width, 360), 1: (792-width, 50, width, 360)})
        finally:
            painter.end()
        return image, rects

    def test_repeated_paint_reuses_exact_outlines_and_hit_rectangles(self):
        a = self.paint()
        self.assertEqual(len(a[1][2]), 2)
        b = self.paint()
        self.assertEqual(a, b)
        self.assertEqual(label_rails._caption_path.cache_info().hits, 2)
        self.assertEqual(label_rails._caption_lines.cache_info().hits, 2)

    def test_warm_cache_cannot_change_font_weight_wrap_or_fractional_position(self):
        for args in (dict(font_size=15), dict(selected=(0,)), dict(dx=2.125), dict(narrow=True)):
            with self.subTest(args=args):
                self.paint()
                warm = self.paint(**args)
                label_rails._clear_caption_cache()
                cold = self.paint(**args)
                self.assertEqual(warm, cold)
