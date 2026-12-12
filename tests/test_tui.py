import pathlib
import re
import tempfile
import time
import unittest
from unittest import mock

from textual.content import Content
from textual.style import Style
from textual.widgets import Input

from auto_2048 import tui
from auto_2048.board import SIZE, Board
from auto_2048.play import Game
from auto_2048.tui import TILE_STYLES, TOP_TILE, board_text, stats_text

# A markup colour name Textual resolves as RGB instead of the terminal's palette.
RGB_ONLY = re.compile(
    r"\[(?:(?:bold|underline|reverse|dim|italic)\s+)*(black|red|green|yellow|blue|magenta|cyan|white|bright_\w+)\b"
)


def board(*rows: list[int]) -> Board:
    return Board([list(row) for row in rows])


def player() -> tui.Player:
    """An app whose settings file lives in a throwaway directory."""
    return tui.Player(pathlib.Path(tempfile.mkdtemp(), "config.toml"))


def one_device():
    """Patch the device list to the one phone, so the loop starts without adb."""
    return mock.patch.object(tui.adb, "devices", return_value=[tui.adb.Device("test", "device")])


class BoardText(unittest.TestCase):
    def test_every_tile_style_names_a_terminal_colour(self):
        # A name Textual does not know raises here instead of silently drawing plain text.
        for style in (*TILE_STYLES.values(), TOP_TILE):
            with self.subTest(style=style):
                self.assertNotEqual(str(Style.parse(style)), "")

    def test_the_markup_carries_the_colours(self):
        content = Content.from_markup(board_text(board([2, 4, 8, 16], *([[0] * SIZE] * (SIZE - 1)))))
        self.assertNotIn("[", content.plain)
        spans = {content.plain[span.start : span.end]: span.style for span in content.spans if span.style}
        self.assertEqual(len({str(spans[f"{value:>{tui.CELL}}"]) for value in (2, 4, 8, 16)}), 4)


class StatsText(unittest.TestCase):
    def test_the_labels_line_up_and_the_rate_follows_the_clock(self):
        game = Game(board([2, 0, 0, 0], *([[0] * SIZE] * (SIZE - 1))), score=1234)
        game.moves = 60
        text = Content.from_markup(stats_text(game, time.monotonic() - 60))
        rows = text.plain.splitlines()
        self.assertEqual([row[:7] for row in rows], ["SCORE  ", "MOVES  ", "SPAWN  ", "RATE   "])
        self.assertIn("1,234", rows[0])
        self.assertIn("60 moves/min", rows[3])


class Markup(unittest.TestCase):
    def test_every_colour_name_is_a_terminal_colour(self):
        # `[yellow]` is RGB(255,255,0) on Textual's side, not the terminal's yellow.
        self.assertEqual(RGB_ONLY.findall(pathlib.Path(tui.__file__).read_text()), [])


START = board([2, 0, 0, 0], *([[0] * SIZE] * (SIZE - 1)))


class Unreadable(unittest.IsolatedAsyncioTestCase):
    """A screen the reader cannot make sense of stops the loop, and `r` retries."""

    async def test_a_board_that_cannot_be_read_is_reported_and_waits(self):
        app = player()
        with (
            mock.patch.object(tui.adb, "use"),
            one_device(),
            mock.patch.object(tui, "Game", side_effect=RuntimeError("no board on screen")),
        ):
            async with app.run_test() as pilot:
                await pilot.pause(0.3)
                self.assertEqual(app.failed, "cannot read the board: no board on screen")
                self.assertTrue(app.paused)
                with mock.patch.object(tui, "Game", return_value=Game(START, score=7)):
                    app.action_recognize()
                    await pilot.pause(0.4)
                self.assertIsNone(app.failed)
                self.assertEqual(app.game.score, 7)

    async def test_new_game_only_shows_at_game_over(self):
        app = player()
        packed = board([2, 4, 2, 4], [4, 2, 4, 2], [2, 4, 2, 4], [4, 2, 4, 2])
        with mock.patch.object(tui.adb, "use"), one_device():
            async with app.run_test() as pilot:
                await pilot.pause()
                self.assertFalse(app.check_action("restart", ()))
                self.assertTrue(app.check_action("toggle", ()))
                app.game = Game(packed, score=0)
                self.assertTrue(app.check_action("restart", ()))

    async def test_the_settings_keep_a_bad_number_out(self):
        app = player()
        with mock.patch.object(tui.adb, "use"), one_device():
            async with app.run_test() as pilot:
                app.action_settings()
                await pilot.pause()
                screen = app.screen
                self.assertIsInstance(screen, tui.SettingsScreen)
                screen.query_one("#swipe", Input).value = "5"
                screen._save()
                await pilot.pause()
                self.assertIs(app.screen, screen)  # refused: nothing was saved
                screen.query_one("#swipe", Input).value = "300"
                screen.query_one("#nodes", Input).value = "5000"
                screen._save()
                await pilot.pause(0.2)
                self.assertEqual((app.swipe_ms, app.settle_ms, app.nodes), (300, 120, 5000))


if __name__ == "__main__":
    unittest.main()
