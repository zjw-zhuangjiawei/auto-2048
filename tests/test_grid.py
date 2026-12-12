import unittest

from PIL import Image, ImageDraw

from auto_2048 import grid
from auto_2048.board import SIZE, Board

CELL, GAP, MARGIN = 100, 20, 40
SPAN = SIZE * CELL + (SIZE + 1) * GAP
WIDTH = SPAN + 2 * MARGIN

PAGE = (69, 168, 168)
GAP_COLOUR = (213, 255, 254)
EMPTY_COLOUR = (205, 245, 244)
TILE_COLOURS = {2: (146, 245, 244), 8: (0, 167, 244)}


def frame(values: list[list[int]], gap_colour: tuple[int, int, int] = GAP_COLOUR) -> Image.Image:
    """A page with the 4x4 board painted on it, in the colours of `TILE_COLOURS`."""
    image = Image.new("RGB", (WIDTH, WIDTH + 400), PAGE)
    draw = ImageDraw.Draw(image)
    draw.rectangle((MARGIN, MARGIN, MARGIN + SPAN - 1, MARGIN + SPAN - 1), fill=gap_colour)
    for row in range(SIZE):
        for column in range(SIZE):
            left, top, right, bottom = cell_rect(row, column)
            value = values[row][column]
            draw.rectangle((left, top, right - 1, bottom - 1), fill=TILE_COLOURS.get(value, EMPTY_COLOUR))
            if value:  # a tile carries a glyph; pixels far from the tile colour are what mark it
                draw.rectangle((left + 30, top + 30, left + 70, top + 70), fill=(255, 255, 255))
    return image


def cell_rect(row: int, column: int) -> tuple[int, int, int, int]:
    left = MARGIN + GAP * (column + 1) + CELL * column
    top = MARGIN + GAP * (row + 1) + CELL * row
    return left, top, left + CELL, top + CELL


class GridTestCase(unittest.TestCase):
    def setUp(self):
        grid.PALETTE.update({colour: value for value, colour in TILE_COLOURS.items()})
        grid.GRID, grid.GRID_GAP = None, None

    def tearDown(self):
        grid.PALETTE.clear()
        grid.GRID, grid.GRID_GAP = None, None


class FindCells(GridTestCase):
    def test_finds_the_painted_cells(self):
        cells = grid.find_cells(frame([[0] * SIZE] * SIZE))
        self.assertEqual((len(cells), len(cells[0])), (SIZE, SIZE))
        for row in range(SIZE):
            for column in range(SIZE):
                left, top, _, _ = cell_rect(row, column)
                with self.subTest(row=row, column=column):
                    self.assertEqual(cells[row][column], grid.Box(left, top, CELL, CELL))

    def test_a_screen_without_a_board_raises(self):
        with self.assertRaises(RuntimeError):
            grid.find_cells(Image.new("RGB", (WIDTH, WIDTH), PAGE))


class ReadBoard(GridTestCase):
    def test_an_empty_board_reads_as_empty(self):
        self.assertEqual(grid.read_board(frame([[0] * SIZE] * SIZE)), Board.empty())

    def test_tiles_are_read_from_their_colour(self):
        values = [[0, 0, 0, 0], [0, 8, 0, 0], [0, 0, 0, 0], [0, 2, 0, 0]]
        self.assertEqual(grid.read_board(frame(values)), Board(values))

    def test_the_located_grid_is_reused(self):
        image = frame([[0] * SIZE] * SIZE)
        grid.read_board(image)
        found = grid.GRID
        grid.read_board(image)
        self.assertIs(grid.GRID, found)

    def test_a_screen_with_another_gap_colour_is_located_again(self):
        grid.read_board(frame([[0] * SIZE] * SIZE))
        self.assertEqual(grid.GRID_GAP, GAP_COLOUR)
        grid.read_board(frame([[0] * SIZE] * SIZE, gap_colour=(1, 2, 3)))
        self.assertEqual(grid.GRID_GAP, (1, 2, 3))


class Annotate(GridTestCase):
    def test_marks_the_cells_without_touching_the_frame(self):
        image = frame([[0] * SIZE] * SIZE)
        before = image.tobytes()
        marked = grid.annotate(image, grid.find_cells(image), Board.empty().rows)
        self.assertEqual(marked.size, image.size)
        self.assertNotEqual(marked.tobytes(), before)
        self.assertEqual(image.tobytes(), before)


class Contrast(GridTestCase):
    def test_an_empty_cell_is_flat_and_a_tile_is_not(self):
        cells = grid.find_cells(frame([[0] * SIZE] * SIZE))
        self.assertEqual(grid.contrast(frame([[0] * SIZE] * SIZE), cells[0][0]), 0)
        tile = frame([[8, 0, 0, 0]] + [[0] * SIZE] * (SIZE - 1))
        self.assertGreater(grid.contrast(tile, cells[0][0]), grid.TILE_MIN_DEV)


if __name__ == "__main__":
    unittest.main()
