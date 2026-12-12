import unittest

from auto_2048.board import EMPTY, SIZE, Board


class BoardRows(unittest.TestCase):
    def test_rows_are_ints_and_indexable(self):
        board = Board([[2, 0, 4, 0], [0, 8, 0, 0], [0, 0, 16, 0], [0, 0, 0, 32]])
        self.assertEqual(board[0, 0], 2)
        self.assertEqual(board[3, 3], 32)
        self.assertEqual(board[1, 2], 0)

    def test_same_rows_compare_and_hash_alike(self):
        board = Board([[2, 0, 0, 0]] * SIZE)
        self.assertEqual(board, Board(board.rows))
        self.assertEqual(hash(board), hash(Board(board.rows)))

    def test_empty_board_is_all_empty(self):
        self.assertEqual(Board.empty().rows, ((EMPTY,) * SIZE,) * SIZE)

    def test_rejects_a_wrong_shape(self):
        for bad in ([[0] * 4], [[0] * 5] * 4, [[0] * 4] * 3):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                Board(bad)

    def test_rejects_negative_values(self):
        with self.assertRaises(ValueError):
            Board([[-2] * 4] * 4)


class Moves(unittest.TestCase):
    def setUp(self):
        self.board = Board([[2, 2, 4, 4], [2, 4, 4, 0], [0, 0, 8, 8], [2, 0, 2, 4]])

    def test_left(self):
        self.assertEqual(
            self.board.move("left"),
            (Board([[4, 8, 0, 0], [2, 8, 0, 0], [16, 0, 0, 0], [4, 4, 0, 0]]), 40),
        )

    def test_right(self):
        self.assertEqual(
            self.board.move("right"),
            (Board([[0, 0, 4, 8], [0, 0, 2, 8], [0, 0, 0, 16], [0, 0, 4, 4]]), 40),
        )

    def test_up(self):
        self.assertEqual(
            self.board.move("up"),
            (Board([[4, 2, 8, 4], [2, 4, 8, 8], [0, 0, 2, 4], [0, 0, 0, 0]]), 12),
        )

    def test_down(self):
        self.assertEqual(
            self.board.move("down"),
            (Board([[0, 0, 0, 0], [0, 0, 8, 4], [2, 2, 8, 8], [4, 4, 2, 4]]), 12),
        )

    def test_each_tile_merges_once(self):
        twice = Board([[2, 2, 2, 2], [0] * 4, [0] * 4, [0] * 4])
        self.assertEqual(
            twice.move("left"),
            (Board([[4, 4, 0, 0], [0] * 4, [0] * 4, [0] * 4]), 8),
        )

    def test_a_move_that_changes_nothing_returns_the_same_board(self):
        one = Board([[0, 0, 0, 2], [0, 0, 0, 2], [0, 0, 0, 2], [0, 0, 0, 2]])
        after, gained = one.move("left")
        self.assertEqual((after, gained), (Board([[2, 0, 0, 0]] * 4), 0))

    def test_moves_lists_only_what_changes_the_board(self):
        self.assertEqual(set(self.board.moves()), {"left", "right", "up", "down"})

    def test_a_packed_board_has_no_moves(self):
        full = Board([[2, 4, 2, 4], [4, 2, 4, 2], [2, 4, 2, 4], [4, 2, 4, 2]])
        self.assertEqual(full.moves(), {})
        self.assertEqual(Board.empty().moves(), {})


if __name__ == "__main__":
    unittest.main()
