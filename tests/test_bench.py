import random
import unittest

from auto_2048 import bench
from auto_2048.board import Board, Direction
from auto_2048.solver import Solver


class First(Solver):
    """A stand-in solver: the first legal direction, so the loop is what gets tested."""

    def choose(self, board: Board) -> Direction | None:
        return next(iter(board.moves()), None)


class Stuck(Solver):
    """No move, ever."""

    def choose(self, board: Board) -> Direction | None:
        return None


class Spawning(unittest.TestCase):
    def test_a_spawn_adds_one_tile_and_leaves_the_rest_alone(self):
        spawned = bench.spawn(Board.empty(), random.Random(0))
        self.assertIn([value for row in spawned.rows for value in row if value], ([2], [4]))

    def test_a_spawn_uses_the_one_empty_cell(self):
        board = Board([[2, 4, 8, 16], [2, 4, 8, 16], [2, 4, 8, 16], [2, 4, 8, 0]])
        spawned = bench.spawn(board, random.Random(0))
        self.assertIn(spawned[3, 3], (2, 4))
        self.assertEqual(spawned.rows[:3], board.rows[:3])

    def test_a_full_board_cannot_spawn(self):
        full = Board([[2] * 4 for _ in range(4)])
        with self.assertRaises(IndexError):
            bench.spawn(full, random.Random(0))


class Playing(unittest.TestCase):
    def test_a_game_ends_with_no_move_left(self):
        result = bench.play(First(), random.Random(0))
        self.assertGreaterEqual(result.moves, 1)
        self.assertGreaterEqual(result.tile, 4)  # two 2s merge before the board sticks

    def test_no_move_at_all_is_an_empty_game(self):
        result = bench.play(Stuck(), random.Random(0))
        self.assertEqual((result.score, result.moves), (0, 0))

    def test_match_plays_the_games_it_is_asked_for(self):
        self.assertEqual(len(bench.match(First(), 3, seed=1)), 3)


class Reporting(unittest.TestCase):
    def test_the_report_has_the_numbers(self):
        line = bench.report("expectimax", [bench.Result(100, 512, 10), bench.Result(300, 2048, 20)], 6.0)
        self.assertIn("median 200", line)
        self.assertIn("mean 200", line)
        self.assertIn("best 2048", line)
        self.assertIn("2048 1/2", line)
        self.assertIn("3.0s/game", line)


if __name__ == "__main__":
    unittest.main()
