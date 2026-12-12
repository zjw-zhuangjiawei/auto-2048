import logging
import tempfile
import unittest
from pathlib import Path

from auto_2048 import log


class Levels(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.file = Path(self.folder.name, "auto-2048.log")
        self.addCleanup(log.setup, "info", self.file)

    def lines(self) -> list[str]:
        return self.file.read_text().splitlines()

    def test_info_keeps_debug_and_trace_out_of_the_file(self):
        log.setup("info", self.file)
        logger = logging.getLogger("auto_2048.test")
        logger.debug("invisible")
        log.trace(logger, "invisible too")
        logger.info("visible")
        self.assertEqual(len(self.lines()), 1)
        self.assertIn("visible", self.lines()[0])

    def test_debug_and_trace_both_land_when_the_level_is_trace(self):
        log.setup("trace", self.file)
        logger = logging.getLogger("auto_2048.test")
        logger.debug("debug line")
        log.trace(logger, "trace line")
        self.assertEqual([line.split()[2] for line in self.lines()], ["DEBUG", "TRACE"])

    def test_the_file_is_replaced_not_appended_to(self):
        log.setup("info", self.file)
        log.setup("info", self.file)
        logging.getLogger("auto_2048.test").info("once")
        self.assertEqual(len(self.lines()), 1)


if __name__ == "__main__":
    unittest.main()
