import random
import unittest

from auto_2048 import solver
from auto_2048.board import DIRECTIONS, SIZE, Board

try:
    from auto_2048._rust import Expectimax, Nneonneo
except ImportError:  # pragma: no cover - the extension is optional
    raise unittest.SkipTest("the Rust module is not built") from None


def spawn(board: Board, rng: random.Random) -> Board:
    """A 2 (or, one time in ten, a 4) on one empty cell — a test board builder."""
    row, col = rng.choice([(r, c) for r in range(SIZE) for c in range(SIZE) if not board[r, c]])
    rows = [
        [rng.choice((2, 2, 2, 4)) if (r, c) == (row, col) else value for c, value in enumerate(cells)]
        for r, cells in enumerate(board.rows)
    ]
    return Board(rows)


class Slides(unittest.TestCase):
    """The Rust move tables against the Python board's own move."""

    def assert_same_move(self, board: Board) -> None:
        engine = Nneonneo()
        values = [value for row in board.rows for value in row]
        for direction in DIRECTIONS:
            with self.subTest(board=str(board), direction=direction):
                expected = board.move(direction)[0]
                self.assertEqual(engine.slide(values, direction), [value for row in expected.rows for value in row])

    def test_sparse_boards_match(self):
        rng = random.Random(0)
        for _ in range(200):
            board = spawn(spawn(Board.empty(), rng), rng)
            for _ in range(rng.randrange(1, 6)):
                board = spawn(board, rng)
            self.assert_same_move(board)

    def test_dense_boards_match(self):
        rng = random.Random(1)
        ranks = (1, 1, 2, 2, 3, 5, 11)
        for _ in range(200):
            rows = [[2 ** rng.choice(ranks) if rng.random() < 0.9 else 0 for _ in range(4)] for _ in range(4)]
            self.assert_same_move(Board(rows))


class ExpectimaxParity(unittest.TestCase):
    """The compiled search against the Python one it was ported from."""

    BOARDS = (
        Board(((2, 0, 0, 2), (4, 8, 0, 0), (0, 0, 16, 0), (2, 4, 8, 16))),
        Board(((2, 4, 8, 16), (4, 8, 16, 32), (8, 16, 32, 64), (16, 32, 64, 0))),
        Board(((2, 2, 2, 2), (4, 4, 4, 4), (8, 8, 8, 8), (16, 16, 16, 16))),
    )

    def test_the_leaf_is_the_same_score(self):
        python, rust = solver.Expectimax(), Expectimax()
        for board in self.BOARDS:
            with self.subTest(board=str(board)):
                values = [value for row in board.rows for value in row]
                self.assertAlmostEqual(python.leaf(board), rust.heuristic(values), places=6)

    def test_the_same_move_is_chosen(self):
        for depth, nodes in ((1, 2000), (3, 2000), (6, 50)):
            python = solver.Expectimax(depth=depth, nodes=nodes)
            rust = solver.RustExpectimax(depth=depth, nodes=nodes)
            for board in self.BOARDS:
                with self.subTest(depth=depth, nodes=nodes, board=str(board)):
                    self.assertEqual(python.choose(board), rust.choose(board))

    def test_the_knobs_are_validated(self):
        with self.assertRaises(ValueError):
            Expectimax(depth=0)
        with self.assertRaises(ValueError):
            Expectimax(nodes=0)


class Choosing(unittest.TestCase):
    def test_a_dead_board_has_no_move(self):
        self.assertIsNone(Nneonneo().choose([0] * 16))

    def test_a_move_is_a_direction(self):
        values = [2, 2, 0, 0] + [0] * 12
        self.assertIn(Nneonneo(depth=2).choose(values), DIRECTIONS)

    def test_the_score_is_the_tiles_summed(self):
        # nneonneo's table: a 2^rank tile is worth (rank - 1) * 2^rank.
        self.assertEqual(Nneonneo().score([2, 4, 8, 0] + [0] * 12), 0 + 4 + 16)

    def test_a_board_is_sixteen_tiles(self):
        with self.assertRaises(ValueError):
            Nneonneo().choose([2] * 15)

    def test_a_tile_is_a_power_of_two(self):
        with self.assertRaises(ValueError):
            Nneonneo().choose([3] + [0] * 15)

    def test_a_depth_has_to_be_positive(self):
        with self.assertRaises(ValueError):
            Nneonneo(depth=0)


class Registry(unittest.TestCase):
    def test_nneonneo_is_offered(self):
        self.assertIn("nneonneo", solver.SOLVERS)

    def test_it_returns_a_legal_move(self):
        position = Board([[2, 4, 0, 0], [0] * SIZE, [0] * SIZE, [0] * SIZE])
        self.assertIn(solver.SOLVERS["nneonneo"](depth=2).choose(position), position.moves())


if __name__ == "__main__":
    unittest.main()
