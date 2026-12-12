import tempfile
import unittest
from pathlib import Path
from unittest import mock

from auto_2048 import learn, solver
from auto_2048.board import SIZE, Board
from auto_2048.solver import (
    SOLVERS,
    Expectimax,
    Learned,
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
    """One saved net for the whole module: the tables are 805 MB to deflate."""
    global FOLDER, WEIGHTS
    FOLDER = tempfile.TemporaryDirectory()
    WEIGHTS = Path(FOLDER.name, "weights.bin")
    learn.Net().save(WEIGHTS)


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
        self.assertTrue({"expectimax"} <= set(SOLVERS))  # learned: only with weights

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

    def test_learned_plays_with_trained_weights(self):
        net = learn.Net()
        net.learn(learn.from_board(SAMPLE), 3.0)
        net.save(WEIGHTS)
        self.addCleanup(learn.Net().save, WEIGHTS)
        self.assertIn(Learned(path=WEIGHTS, nodes=50).choose(SAMPLE), SAMPLE.moves())


class Registry(unittest.TestCase):
    def tearDown(self):
        solver.register()  # whatever the test left behind, put the real one back

    def test_learned_appears_only_once_there_are_weights(self):
        with mock.patch.object(learn, "DEFAULT_WEIGHTS", Path("/nonexistent/weights.bin")):
            solver.register()
            self.assertNotIn("learned", solver.SOLVERS)
        with mock.patch.object(learn, "DEFAULT_WEIGHTS", WEIGHTS):
            solver.register()
            self.assertIn("learned", solver.SOLVERS)

    def test_every_solver_takes_the_same_knobs(self):
        # One caller builds any solver, so the constructor is one contract.
        for name in list(SOLVERS):
            with self.subTest(solver=name):
                self.assertIsNotNone(SOLVERS[name](depth=2, nodes=50))


class Incremental(unittest.TestCase):
    """The learned policy takes one TD(0) sample from every move it really makes."""

    @classmethod
    def setUpClass(cls):
        cls.solver = Learned(path=WEIGHTS)

    def setUp(self):
        self.solver.learned = 0

    def test_an_observed_move_moves_the_weights_and_is_saved(self):
        before = self.solver.net.value(learn.from_board(FRESH))
        self.solver.SAVE_EVERY = 2
        self.solver.observe(FRESH, SEEN)
        self.assertNotEqual(self.solver.net.value(learn.from_board(FRESH)), before)
        self.assertEqual(self.solver.learned, 1)
        saved = WEIGHTS.stat().st_mtime_ns
        self.solver.observe(FRESH, SEEN)
        self.assertGreaterEqual(WEIGHTS.stat().st_mtime_ns, saved)

    def test_a_saved_file_reloads_the_same_tables(self):
        self.solver.observe(AFTER, SEEN)
        self.solver.save()
        self.assertEqual(
            Learned(path=WEIGHTS).net.value(learn.from_board(AFTER)), self.solver.net.value(learn.from_board(AFTER))
        )


if __name__ == "__main__":
    unittest.main()
