import hashlib
import random
import tempfile
import unittest
from pathlib import Path

from auto_2048 import learn
from auto_2048.board import DIRECTIONS, Board

SAMPLE = Board([[2, 4, 8, 16], [0, 0, 0, 8], [0, 0, 0, 4], [0, 0, 0, 2]])


class Moves(unittest.TestCase):
    """The fast int board must agree with `Board.move` everywhere."""

    def setUp(self):
        self.rng = random.Random(11)

    def test_matches_the_board_class(self):
        for _ in range(200):
            rows = [[self.rng.choice([0, 0, 0, 2, 2, 4, 8, 16, 32]) for _ in range(4)] for _ in range(4)]
            board = Board(rows)
            packed = learn.from_board(board)
            self.assertEqual(learn.to_board(packed), board)
            for direction in DIRECTIONS:
                after, gained = board.move(direction)
                moved = learn.moves(packed).get(direction)
                if after == board:
                    self.assertIsNone(moved, f"{direction} should not move {rows}")
                else:
                    self.assertEqual(learn.to_board(moved[0]), after, f"{direction} on {rows}")
                    self.assertEqual(moved[1], gained, f"{direction} on {rows}")


class Download(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.published = Path(self.folder.name, "published.bin")
        learn.Net().save(self.published)

    def test_a_published_file_lands_where_the_solver_looks(self):
        target = Path(self.folder.name, "sub", "weights.bin")
        size = learn.download(path=target, url=self.published.as_uri())
        self.assertEqual(size, self.published.stat().st_size)
        self.assertEqual(learn.Net.load(target).value(learn.from_board(SAMPLE)), 0.0)

    def test_something_that_is_not_a_weights_file_is_refused(self):
        not_weights = Path(self.folder.name, "page.html")
        not_weights.write_text("<html>404</html>")
        with self.assertRaises(RuntimeError):
            learn.download(path=Path(self.folder.name, "w.bin"), url=not_weights.as_uri())

    def test_a_missing_url_is_a_readable_error(self):
        with self.assertRaises(RuntimeError):
            learn.download(path=Path(self.folder.name, "w.bin"), url=(Path(self.folder.name, "nope")).as_uri())

    def test_a_published_checksum_is_checked(self):
        url = self.published.as_uri()
        Path(self.folder.name, "published.bin.sha256").write_text(f"{'0' * 64}  weights.bin\n")
        with self.assertRaises(RuntimeError):
            learn.download(path=Path(self.folder.name, "w.bin"), url=url)

    def test_a_matching_checksum_is_accepted(self):
        url = self.published.as_uri()
        digest = hashlib.sha256(self.published.read_bytes()).hexdigest()
        Path(self.folder.name, "published.bin.sha256").write_text(f"{digest}  weights.bin\n")
        self.assertEqual(learn.download(path=Path(self.folder.name, "w.bin"), url=url), self.published.stat().st_size)


class ReleaseTags(unittest.TestCase):
    FEED = b"""<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry><link rel="alternate" href="https://github.com/o/r/releases/tag/v0.2.0"/></entry>
      <entry><link rel="alternate" href="https://github.com/o/r/releases/tag/weights-2026-12-12.1615"/></entry>
      <entry><link rel="self" href="https://github.com/o/r/releases.atom"/></entry>
    </feed>"""

    def test_the_feed_gives_the_tags_newest_first(self):
        self.assertEqual(learn.feed_tags(self.FEED), ["v0.2.0", "weights-2026-12-12.1615"])

    def test_the_newest_weights_tag_wins(self):
        tags = ["v0.2.0", "weights-2026-12-12.1615", "weights-2026-11-01.0900"]
        self.assertEqual(learn.newest_weights_tag(tags), "weights-2026-12-12.1615")

    def test_no_weights_release_is_a_readable_error(self):
        with self.assertRaises(RuntimeError):
            learn.newest_weights_tag(["v0.1.0"])

    def test_the_url_carries_the_tag(self):
        self.assertIn(
            "/releases/download/weights-2026-12-12.1602/weights.bin", learn.weights_url("weights-2026-12-12.1602")
        )


class Pieces(unittest.TestCase):
    def test_an_empty_board_is_worth_nothing(self):
        self.assertEqual(learn.Net().value(0), 0.0)

    def test_patterns_are_six_distinct_cells(self):
        for pattern in learn.PATTERNS:
            self.assertEqual(len(set(pattern)), 6)
            self.assertTrue(all(0 <= r < 4 and 0 <= c < 4 for r, c in pattern))

    def test_spawn_puts_a_tile_down(self):
        self.assertEqual(learn.spawn(0, 4 * 5, 4), 2 << 4 * 5)

    def test_empties(self):
        packed = learn.from_board(SAMPLE)
        self.assertEqual(len(learn.empties(packed)), 9)

    def test_target_of_a_full_board_skips_the_spawn(self):
        full = learn.from_board(Board([[2, 4, 2, 4], [4, 2, 4, 2], [2, 4, 2, 4], [4, 2, 4, 2]]))
        self.assertIsInstance(learn.target(full, learn.Net()), float)

    def test_save_and_load_round_trip(self):
        net = learn.Net()
        net.learn(learn.from_board(SAMPLE), 5.0)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "w.bin")
            net.save(path)
            loaded = learn.Net.load(path)
        self.assertEqual(loaded.value(learn.from_board(SAMPLE)), net.value(learn.from_board(SAMPLE)))
        self.assertEqual(loaded.tables[0][loaded.slots(learn.from_board(SAMPLE), 0)], 5.0)

    def test_training_moves_a_weight(self):
        net, board = learn.Net(), learn.from_board(SAMPLE)
        before = [table[net.slots(board, i)] for i, table in enumerate(net.tables)]
        net.learn(board, 1.0)
        after = [table[net.slots(board, i)] for i, table in enumerate(net.tables)]
        self.assertTrue(all(b - a == 1.0 for a, b in zip(before, after, strict=True)))


if __name__ == "__main__":
    unittest.main()
