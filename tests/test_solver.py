import tempfile
import unittest
import zlib
from pathlib import Path
from unittest import mock

from auto_2048 import solver, weights
from auto_2048.board import SIZE, Board
from auto_2048.solver import (
    SOLVERS,
    Expectimax,
    RustNtuple,
    _empties,
    _empty_cells,
    _monotonicity,
    _smoothness,
    _spawn,
)

SAMPLE = Board([[2, 0, 0, 2], [0, 4, 0, 0], [8, 0, 16, 0], [0, 0, 0, 32]])
CROWDED = Board([[2, 4, 2, 4], [4, 2, 4, 2], [2, 4, 2, 4], [4, 2, 4, 0]])
AFTER = Board([[2, 2, 0, 0], [0] * SIZE, [0] * SIZE, [0] * SIZE])
SEEN = Board([[2, 2, 2, 0], [0] * SIZE, [0] * SIZE, [0] * SIZE])
# A board the reload test does not touch: its afterstate still has a TD error.
FRESH = Board([[4, 4, 0, 0], [0] * SIZE, [0] * SIZE, [0] * SIZE])

FOLDER: tempfile.TemporaryDirectory[str]
WEIGHTS: Path


def board(*rows: list[int]) -> Board:
    return Board([list(row) for row in rows])


def setUpModule() -> None:
    """One weights file for the whole module: the tables are 805 MB to deflate."""
    global FOLDER, WEIGHTS
    FOLDER = tempfile.TemporaryDirectory()
    WEIGHTS = Path(FOLDER.name, "weights.bin")
    WEIGHTS.write_bytes(zlib.compress(bytes(weights.WEIGHTS_BYTES), 1))


def tearDownModule() -> None:
    FOLDER.cleanup()


class Pieces(unittest.TestCase):
    def test_spawn_puts_one_tile_back(self):
        self.assertEqual(_spawn(SAMPLE, 1, 2, 2).rows[1][2], 2)

    def test_empty_cells(self):
        self.assertEqual(_empties(SAMPLE), 10)
        self.assertEqual(_empty_cells(SAMPLE)[0], (0, 1))

    def test_ordered_beats_jagged(self):
        ordered = board([2, 4, 8, 16], [0] * SIZE, [0] * SIZE, [0] * SIZE)
        jagged = board([2, 16, 4, 8], [0] * SIZE, [0] * SIZE, [0] * SIZE)
        self.assertEqual(_monotonicity(ordered), 0)
        self.assertLess(_monotonicity(ordered), _monotonicity(jagged))
        self.assertLess(_smoothness(ordered), _smoothness(jagged))


class Choose(unittest.TestCase):
    def test_every_solver_is_registered(self):
        self.assertTrue({"expectimax"} <= set(SOLVERS))  # ntuple: only with weights

    def test_no_move_on_a_dead_board(self):
        for name, policy in SOLVERS.items():
            with self.subTest(solver=name):
                self.assertIsNone(policy().choose(Board.empty()))

    def test_expectimax_returns_a_legal_move(self):
        for label, policy, position in (
            ("sample, depth 1", Expectimax(depth=1), SAMPLE),
            ("sample, one node", Expectimax(nodes=1), SAMPLE),
            ("crowded, default", Expectimax(), CROWDED),
        ):
            with self.subTest(case=label):
                self.assertIn(policy.choose(position), position.moves())

    def test_expectimax_needs_a_depth(self):
        with self.assertRaises(ValueError):
            Expectimax(depth=0)

    @unittest.skipIf(solver._rust is None, "the extension is not built")
    def test_ntuple_plays_with_trained_weights(self):
        self.assertIn(RustNtuple(path=WEIGHTS, nodes=50).choose(SAMPLE), SAMPLE.moves())


class Registry(unittest.TestCase):
    def tearDown(self):
        solver.register()  # whatever the test left behind, put the real one back

    def test_ntuple_appears_only_once_there_are_weights(self):
        with mock.patch.object(weights, "DEFAULT_WEIGHTS", Path("/nonexistent/weights.bin")):
            solver.register()
            self.assertNotIn("ntuple", solver.SOLVERS)
        with mock.patch.object(weights, "DEFAULT_WEIGHTS", WEIGHTS):
            solver.register()
            self.assertIn("ntuple", solver.SOLVERS)

    def test_every_solver_takes_the_same_knobs(self):
        # One caller builds any solver, so the constructor is one contract.
        for name in list(SOLVERS):
            with self.subTest(solver=name):
                self.assertIsNotNone(SOLVERS[name](depth=2, nodes=50))


@unittest.skipIf(solver._rust is None, "the extension is not built")
class Incremental(unittest.TestCase):
    """The N-tuple policy takes one TD(0) sample from every move it really makes."""

    def setUp(self):
        self.solver = RustNtuple(path=WEIGHTS)

    def test_an_observed_move_moves_the_weights(self):
        before = self.solver.value(FRESH)
        self.solver.observe(FRESH, SEEN)
        self.assertNotEqual(self.solver.value(FRESH), before)
        self.assertEqual(self.solver.engine.learned, 1)

    def test_a_saved_file_reloads_the_same_tables(self):
        self.solver.observe(AFTER, SEEN)
        self.solver.save()
        self.assertEqual(RustNtuple(path=WEIGHTS).value(AFTER), self.solver.value(AFTER))


if __name__ == "__main__":
    unittest.main()
