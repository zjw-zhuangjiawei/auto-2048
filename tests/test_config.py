import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from auto_2048 import config


class Store(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.file = Path(self.folder.name, "config.toml")

    def test_a_missing_file_is_the_defaults(self):
        loaded = config.load(self.file)
        self.assertEqual(loaded.solver, "expectimax")
        self.assertEqual(loaded.swipe_ms, 120)
        self.assertEqual(loaded.of("expectimax").nodes, 2000)

    def test_settings_round_trip(self):
        saved = config.Config(
            solver="learned",
            swipe_ms=200,
            settle_ms=150,
            search={"learned": config.Search(depth=4, nodes=800)},
        )
        config.save(saved, self.file)
        self.assertEqual(config.load(self.file), saved)

    def test_the_weights_url_round_trips(self):
        saved = config.Config(weights_url="https://example.invalid/w.bin")
        config.save(saved, self.file)
        self.assertEqual(config.load(self.file).weights_url, "https://example.invalid/w.bin")

    def test_no_weights_url_is_written_when_it_is_empty(self):
        config.save(config.Config(), self.file)
        self.assertNotIn("weights_url", self.file.read_text())

    def test_each_solver_keeps_its_own_numbers(self):
        saved = config.Config(
            search={"expectimax": config.Search(depth=8, nodes=2000), "learned": config.Search(depth=2, nodes=300)}
        )
        config.save(saved, self.file)
        loaded = config.load(self.file)
        self.assertEqual(loaded.of("learned").depth, 2)
        self.assertEqual(loaded.of("expectimax").nodes, 2000)
        self.assertEqual(loaded.of("unknown").depth, 8)  # a solver never saved

    def test_a_key_this_version_no_longer_has_is_ignored(self):
        # `serial` used to be here; a file from then must still load.
        self.file.write_text('solver = "learned"\nserial = "10.0.0.1:5555"\n')
        loaded = config.load(self.file)
        self.assertEqual(loaded.solver, "learned")
        self.assertFalse(hasattr(loaded, "serial"))

    def test_a_broken_file_falls_back_to_the_defaults(self):
        self.file.write_text("this is not toml")
        self.assertEqual(config.load(self.file), config.Config())

    def test_the_path_is_argument_then_environment_then_the_default(self):
        with mock.patch.dict(os.environ, {"AUTO_2048_CONFIG": "/tmp/from-env.toml"}):
            self.assertEqual(config.path("/tmp/from-arg.toml"), Path("/tmp/from-arg.toml"))
            self.assertEqual(config.path(), Path("/tmp/from-env.toml"))
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(config.path(), config.DEFAULT_PATH)


if __name__ == "__main__":
    unittest.main()
