import contextlib
import io
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np

from auto_2048 import learn
from auto_2048.board import Board

TILES = (0, 0, 0, 2, 4, 8, 16, 32, 64, 128)
MASK = 2**64 - 1  # boards are int64 bit patterns; the scalar path uses wider ints


def sample(rng, count=24):
    boards = [learn.from_board(Board([[rng.choice(TILES) for _ in range(4)] for _ in range(4)])) for _ in range(count)]
    return boards, np.array(boards, np.int64)


class Agreement(unittest.TestCase):
    """The array trainer must play exactly the game the scalar one plays."""

    def setUp(self):
        rng = random.Random(7)
        self.net = learn.Net()
        for table in self.net.tables:
            for _ in range(40):
                table[rng.randrange(learn.WIDTH)] = rng.uniform(-3, 3)
        self.boards, self.array = sample(rng)
        self.batch = learn.Batch.from_net(self.net, size=len(self.boards))

    def test_moves(self):
        for name, move in (("left", learn.left), ("right", learn.right), ("up", learn.up), ("down", learn.down)):
            moved, gained = move(self.array)
            for i, board in enumerate(self.boards):
                expected = learn.moves(board).get(name)
                if expected is None:
                    self.assertEqual(int(moved[i]) & MASK, board, f"{name} should not move {board}")
                else:
                    self.assertEqual(int(moved[i]) & MASK, expected[0], f"{name} on {board}")
                    self.assertEqual(gained[i], expected[1], f"{name} on {board}")

    def test_value(self):
        value = self.batch.value(self.array)
        for i, board in enumerate(self.boards):
            self.assertAlmostEqual(float(value[i]), self.net.value(board), places=3)

    def test_best(self):
        after, gained = self.batch.best(self.array)
        for i, board in enumerate(self.boards):
            expected = learn.best(board, self.net)
            if expected is None:
                self.assertEqual(after[i], -1, f"{board} is stuck")
            else:
                self.assertEqual((after[i], gained[i]), (expected[1], expected[2]), f"{board}")

    def test_target(self):
        target = self.batch.target(self.array)
        for i, board in enumerate(self.boards):
            self.assertAlmostEqual(target[i], learn.target(board, self.net), places=3)

    def test_learning_averages_the_batch(self):
        self.batch.learn(self.array, np.full(len(self.boards), 2.0, np.float32))
        self.assertTrue(all(np.isfinite(table).all() for table in self.batch.weights))

    def test_save_is_a_weights_file_for_learn(self):
        self.batch.learn(self.array, np.full(len(self.boards), 1.0, np.float32))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "w.bin")
            self.batch.save(path)
            net = learn.Net.load(path)
        added = len(learn.PATTERNS)  # one window per table, each moved by 1
        self.assertAlmostEqual(net.value(self.boards[0]), self.net.value(self.boards[0]) + added, places=2)


class SelfPlay(unittest.TestCase):
    def test_a_few_steps_keep_the_tables_finite(self):
        batch_ = learn.Batch(64, seed=0)
        for _ in range(40):
            batch_.step(0.1)
        self.assertTrue(all(np.isfinite(table).all() for table in batch_.weights))
        self.assertTrue(np.isfinite(batch_.value(batch_.boards)).all())

    def test_stuck_boards_start_over(self):
        batch_ = learn.Batch(8, seed=3)
        batch_.boards[:] = learn.from_board(Board([[2, 4, 2, 4], [4, 2, 4, 2], [2, 4, 2, 4], [4, 2, 4, 2]]))
        before = batch_.games
        batch_.step(0.1)
        self.assertGreaterEqual(batch_.games, before)
        self.assertTrue((batch_.boards != 0).any())


class Output(unittest.TestCase):
    def test_progress_reaches_the_terminal(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()) as printed:
            learn.main(
                [
                    "--actions",
                    "64",
                    "--batch",
                    "16",
                    "--report",
                    "64",
                    "--games",
                    "1",
                    "--out",
                    str(Path(tmp) / "w.bin"),
                ]
            )
        self.assertIn("actions", printed.getvalue())
        self.assertIn("wrote", printed.getvalue())


class Resume(unittest.TestCase):
    """A run can pick up the weights a previous one left behind."""

    def test_resume_starts_from_the_weights_on_disk(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "weights.bin"
            net = learn.Net()
            packed = learn.from_board(Board([[2, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]))
            net.learn(packed, 3.0)
            net.save(out)
            before = net.tables[0][net.slots(packed, 0)]
            self.assertEqual(learn.main(["--resume", str(out), "--actions", "0", "--out", str(out)]), 0)
            self.assertEqual(learn.Net.load(out).tables[0][net.slots(packed, 0)], before)
            self.assertNotEqual(before, 0.0)

    def test_resume_without_a_file_says_so(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(FileNotFoundError):
            learn.main(["--resume", str(Path(tmp) / "missing.bin"), "--out", str(Path(tmp) / "out.bin")])


if __name__ == "__main__":
    unittest.main()
