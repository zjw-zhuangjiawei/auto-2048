import unittest

from PIL import Image

from auto_2048 import panel
from auto_2048.board import SIZE
from auto_2048.grid import Box


def cells(top: int = 100) -> tuple[tuple[Box, ...], ...]:
    return tuple(tuple(Box(10 * column, top + 10 * row, 8, 8) for column in range(SIZE)) for row in range(SIZE))


class Panel(unittest.TestCase):
    def test_crops_down_to_the_board_edge(self):
        image = Image.new("RGB", (60, 400), (10, 20, 30))
        self.assertEqual(panel._panel(image, cells(top=100)).shape, (100, 60))

    def test_without_a_grid_the_whole_frame_is_returned(self):
        image = Image.new("RGB", (60, 400), (10, 20, 30))
        self.assertEqual(panel._panel(image, None).shape, (400, 60))

    def test_the_score_is_none_when_no_button_is_on_screen(self):
        # No OCR engine is touched: without buttons there is nothing to read.
        image = Image.new("RGB", (60, 400), (10, 20, 30))
        with unittest.mock.patch.object(panel, "labels", return_value=[]):
            self.assertIsNone(panel.score(image, cells()))


if __name__ == "__main__":
    unittest.main()
