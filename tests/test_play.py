import unittest
from unittest import mock

from auto_2048 import play
from auto_2048.board import SIZE, Board


def board(*rows: list[int]) -> Board:
    return Board([list(row) for row in rows])


class Fixed:
    """A solver that always answers the same direction."""

    def __init__(self, direction: str) -> None:
        self.direction = direction

    def choose(self, board: Board) -> str | None:
        return self.direction


SLID = board([4, 0, 0, 0], [0] * SIZE, [0] * SIZE, [0] * SIZE)
START = board([2, 2, 0, 0], [0] * SIZE, [0] * SIZE, [0] * SIZE)


class Spawned(unittest.TestCase):
    def test_one_new_tile_is_the_spawn(self):
        self.assertEqual(play.spawned(SLID, board([4, 2, 0, 0], [0] * SIZE, [0] * SIZE, [0] * SIZE)), 2)
        self.assertEqual(play.spawned(SLID, board([4, 0, 0, 4], [0] * SIZE, [0] * SIZE, [0] * SIZE)), 4)

    def test_no_change_is_no_spawn(self):
        self.assertIsNone(play.spawned(SLID, SLID))

    def test_two_changes_is_a_bad_read(self):
        seen = board([4, 2, 0, 0], [0] * SIZE, [0] * SIZE, [0, 0, 2, 0])
        self.assertIsNone(play.spawned(SLID, seen))

    def test_a_tile_in_place_of_the_merge_is_no_spawn(self):
        self.assertIsNone(play.spawned(SLID, board([8, 0, 0, 0], [0] * SIZE, [0] * SIZE, [0] * SIZE)))


class Learner:
    """A solver that records what it was told to learn from."""

    def __init__(self) -> None:
        self.seen: list[tuple[Board, Board]] = []

    def choose(self, board: Board) -> str:
        return "left"

    def observe(self, after: Board, seen: Board) -> None:
        self.seen.append((after, seen))


class Step(unittest.TestCase):
    def step(self, seen: Board, solver: Fixed | None = None, screen: int | None = None) -> play.Game:
        game = play.Game(START)
        with (
            mock.patch.object(play, "swipe"),
            mock.patch.object(play, "read_board", return_value=seen),
            mock.patch.object(play, "screen_score", return_value=screen),
        ):
            self.assertEqual(game.step(solver or Fixed("left")), "left")
        return game

    def test_a_good_move_scores_and_counts_the_spawn(self):
        game = self.step(board([4, 2, 0, 0], [0] * SIZE, [0] * SIZE, [0] * SIZE))
        self.assertEqual((game.moves, game.score, game.spawns, game.mismatch), (1, 4, {2: 1, 4: 0}, False))
        self.assertEqual(game.board, board([4, 2, 0, 0], [0] * SIZE, [0] * SIZE, [0] * SIZE))

    def test_a_bad_read_is_flagged_but_still_scored(self):
        game = self.step(board([4, 0, 2, 0], [0, 0, 0, 2], [0] * SIZE, [0] * SIZE))
        self.assertTrue(game.mismatch)
        self.assertEqual(game.score, 4)

    def test_a_broken_read_takes_the_score_from_the_screen(self):
        # The merges stopped being the score the moment a frame was wrong.
        game = self.step(board([4, 0, 2, 0], [0, 0, 0, 2], [0] * SIZE, [0] * SIZE), screen=120)
        self.assertTrue(game.mismatch)
        self.assertEqual(game.score, 120)

    def test_a_good_read_keeps_the_inferred_score(self):
        with mock.patch.object(play, "screen_score") as screen_score:
            self.step(board([4, 2, 0, 0], [0] * SIZE, [0] * SIZE, [0] * SIZE))
        screen_score.assert_not_called()

    def test_a_swipe_that_never_landed_mismatches(self):
        game = self.step(START)
        self.assertEqual((game.moves, game.score, game.mismatch), (1, 0, True))

    def test_a_clean_move_is_learned_from(self):
        learner = Learner()
        self.step(board([4, 2, 0, 0], [0] * SIZE, [0] * SIZE, [0] * SIZE), learner)
        self.assertEqual(len(learner.seen), 1)
        after, seen = learner.seen[0]
        self.assertEqual(after, board([4, 0, 0, 0], [0] * SIZE, [0] * SIZE, [0] * SIZE))
        self.assertEqual(seen, board([4, 2, 0, 0], [0] * SIZE, [0] * SIZE, [0] * SIZE))

    def test_a_broken_read_is_not_learned_from(self):
        learner = Learner()
        self.step(board([4, 0, 2, 0], [0, 0, 0, 2], [0] * SIZE, [0] * SIZE), learner)
        self.assertEqual(learner.seen, [])

    def test_a_board_that_cannot_move_is_over(self):
        packed = board([2, 4, 2, 4], [4, 2, 4, 2], [2, 4, 2, 4], [4, 2, 4, 2])
        self.assertTrue(play.Game(packed, score=0).over)
        self.assertFalse(play.Game(START, score=0).over)

    def test_a_given_board_is_not_read_from_the_screen(self):
        with mock.patch.object(play, "screen_score") as screen_score:
            game = play.Game(START, score=12)
        screen_score.assert_not_called()
        self.assertEqual(game.score, 12)

    def test_the_swipe_uses_the_game_s_own_duration(self):
        game = play.Game(START, score=0, swipe_ms=250)
        with (
            mock.patch.object(play, "swipe") as swipe,
            mock.patch.object(play, "read_board", return_value=START),
            mock.patch.object(play, "screen_score", return_value=None),
        ):
            game.step(Fixed("left"))
        swipe.assert_called_once_with("left", 250)

    def test_the_read_waits_the_game_s_own_settle_time(self):
        game = play.Game(START, score=0, settle_ms=200)
        with (
            mock.patch.object(play, "swipe"),
            mock.patch.object(play, "read_board", return_value=START) as read_board,
            mock.patch.object(play, "screen_score", return_value=None),
        ):
            game.step(Fixed("left"))
        read_board.assert_called_once_with(wait_ms=200)


if __name__ == "__main__":
    unittest.main()
