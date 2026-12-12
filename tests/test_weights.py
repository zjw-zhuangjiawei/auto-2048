"""The release the weights ship in: tags, the file, and the checksum."""

import hashlib
import tempfile
import unittest
import zlib
from pathlib import Path

from auto_2048 import weights


class Download(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.published = Path(self.folder.name, "published.bin")
        # What the release carries: zlib'd f32 tables, the size the network wants.
        self.published.write_bytes(zlib.compress(bytes(weights.WEIGHTS_BYTES), 1))

    def test_a_published_file_lands_where_the_solver_looks(self):
        target = Path(self.folder.name, "sub", "weights.bin")
        size = weights.download(path=target, url=self.published.as_uri())
        self.assertEqual(size, self.published.stat().st_size)
        self.assertTrue(target.exists())

    def test_something_that_is_not_a_weights_file_is_refused(self):
        not_weights = Path(self.folder.name, "page.html")
        not_weights.write_text("<html>404</html>")
        with self.assertRaises(RuntimeError):
            weights.download(path=Path(self.folder.name, "w.bin"), url=not_weights.as_uri())

    def test_a_file_of_the_wrong_size_is_refused(self):
        short = Path(self.folder.name, "short.bin")
        short.write_bytes(zlib.compress(bytes(1024), 1))
        with self.assertRaises(RuntimeError):
            weights.download(path=Path(self.folder.name, "w.bin"), url=short.as_uri())

    def test_a_missing_url_is_a_readable_error(self):
        with self.assertRaises(RuntimeError):
            weights.download(path=Path(self.folder.name, "w.bin"), url=(Path(self.folder.name, "nope")).as_uri())

    def test_a_published_checksum_is_checked(self):
        url = self.published.as_uri()
        Path(self.folder.name, "published.bin.sha256").write_text(f"{'0' * 64}  weights.bin\n")
        with self.assertRaises(RuntimeError):
            weights.download(path=Path(self.folder.name, "w.bin"), url=url)

    def test_a_matching_checksum_is_accepted(self):
        url = self.published.as_uri()
        digest = hashlib.sha256(self.published.read_bytes()).hexdigest()
        Path(self.folder.name, "published.bin.sha256").write_text(f"{digest}  weights.bin\n")
        self.assertEqual(weights.download(path=Path(self.folder.name, "w.bin"), url=url), self.published.stat().st_size)


class ReleaseTags(unittest.TestCase):
    FEED = b"""<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry><link rel="alternate" href="https://github.com/o/r/releases/tag/v0.2.0"/></entry>
      <entry><link rel="alternate" href="https://github.com/o/r/releases/tag/weights-2026-12-12.1615"/></entry>
      <entry><link rel="self" href="https://github.com/o/r/releases.atom"/></entry>
    </feed>"""

    def test_the_feed_gives_the_tags_newest_first(self):
        self.assertEqual(weights.feed_tags(self.FEED), ["v0.2.0", "weights-2026-12-12.1615"])

    def test_the_newest_weights_tag_wins(self):
        tags = ["v0.2.0", "weights-2026-12-12.1615", "weights-2026-11-01.0900"]
        self.assertEqual(weights.newest_weights_tag(tags), "weights-2026-12-12.1615")

    def test_no_weights_release_is_a_readable_error(self):
        with self.assertRaises(RuntimeError):
            weights.newest_weights_tag(["v0.1.0"])

    def test_the_url_carries_the_tag(self):
        self.assertIn(
            "/releases/download/weights-2026-12-12.1602/weights.bin", weights.weights_url("weights-2026-12-12.1602")
        )


if __name__ == "__main__":
    unittest.main()
