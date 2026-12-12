"""Learn the evaluation function instead of hand-writing it.

Follows Wang & Matsuzaki, "Refining evaluation functions for game 2048 by
extended temporal difference learning" (IEEE Trans. Games 2026), method TDA-full:
the function scores *afterstates* (the board after our move, before the game
spawns a tile), and a training target averages the best one-ply value over every
tile the game could spawn — enumerating them instead of sampling one, which cuts
the variance that stalls plain TD-afterstate.

The function is an N-tuple network: twelve windows of six cells, each with its own
table of weights indexed by the tiles under that window.  Training is self-play:

    uv run python -m auto_2048.learn --actions 20000000 --out weights.bin

Boards inside this module are one int: 16 nibbles holding log2 tile values,
cell (r, c) at bit 4 * (4*r + c).  That keeps a value lookup to a few shifts; the
`Board` class stays the readable type for the rest of the package.
"""

import argparse
import hashlib
import json
import random
import time
import zlib
from array import array
from collections.abc import Sequence
from pathlib import Path
from urllib.request import urlopen
from xml.etree.ElementTree import fromstring

import platformdirs

from auto_2048 import log
from auto_2048.board import SIZE, Board, Direction
from auto_2048.config import APP

# Twelve windows over the board, six 2x3 and six 3x2, in row-major cell order.
PATTERNS = tuple(
    tuple((r + dr, c + dc) for dr in range(h) for dc in range(w))
    for h, w in ((2, 3), (3, 2))
    for r in range(SIZE - h + 1)
    for c in range(SIZE - w + 1)
)
DEFAULT_WEIGHTS = Path(platformdirs.user_data_dir(APP)) / "weights.bin"
REPO = "zjw-zhuangjiawei/auto-2048"
ATOM = f"https://github.com/{REPO}/releases.atom"
TAG_LINK = "/releases/tag/"
ATOM_NS = "http://www.w3.org/2005/Atom"
# The weights live in their own tag namespace, so a new network does not need a
# code release: `weights-2026-12-12.1602` and its date order the releases.
WEIGHTS_TAG = "weights-"
SLOTS = 16
WIDTH = SLOTS**6
SHIFTS = tuple(tuple(4 * (4 * r + c) for r, c in pattern) for pattern in PATTERNS)


def _row_tables() -> tuple[array[int], array[int], array[int]]:
    """For every 16-bit row: the row after sliding left, its gain, its reversal."""
    slid, gain, flip = array("H", bytes(2 * 65536)), array("I", bytes(4 * 65536)), array("H", bytes(2 * 65536))
    for row in range(65536):
        cells = [(row >> (4 * i)) & 15 for i in range(SIZE)]
        flip[row] = cells[0] << 12 | cells[1] << 8 | cells[2] << 4 | cells[3]
        merged, points, i = [], 0, 0
        cells = [v for v in cells if v]
        while i < len(cells):
            if i + 1 < len(cells) and cells[i] == cells[i + 1]:
                merged.append(cells[i] + 1)
                points += 1 << cells[i] + 1
                i += 2
            else:
                merged.append(cells[i])
                i += 1
        merged += [0] * (SIZE - len(merged))
        slid[row] = merged[0] | merged[1] << 4 | merged[2] << 8 | merged[3] << 12
        gain[row] = points
    return slid, gain, flip


SLID, GAIN, FLIP = _row_tables()


def moves(board: int) -> dict[Direction, tuple[int, int]]:
    """Every direction that changes the board, with the points it scores."""
    out: dict[Direction, tuple[int, int]] = {}

    def rows_toward_left(mirror: bool) -> tuple[int, int]:
        moved = points = 0
        for r in range(SIZE):
            row = (board >> 16 * r) & 0xFFFF
            if mirror:
                row = FLIP[row]
            slid = SLID[row]
            moved |= (FLIP[slid] if mirror else slid) << 16 * r
            points += GAIN[row]
        return moved, points

    def columns(down: bool) -> tuple[int, int]:
        moved = points = 0
        for c in range(SIZE):
            column = sum(((board >> (16 * r + 4 * c)) & 15) << 4 * r for r in range(SIZE))
            if down:
                column = FLIP[column]
            slid = SLID[column]
            if down:
                slid = FLIP[slid]
            for r in range(SIZE):
                moved |= ((slid >> 4 * r) & 15) << (16 * r + 4 * c)
            points += GAIN[column]
        return moved, points

    slid: tuple[tuple[Direction, tuple[int, int]], ...] = (
        ("left", rows_toward_left(False)),
        ("right", rows_toward_left(True)),
        ("up", columns(False)),
        ("down", columns(True)),
    )
    for direction, (moved, points) in slid:
        if moved != board:
            out[direction] = (moved, points)
    return out


def empties(board: int) -> list[int]:
    """The bit positions of the empty cells."""
    return [4 * i for i in range(SIZE * SIZE) if not (board >> 4 * i) & 15]


def spawn(board: int, shift: int, tile: int) -> int:
    """The board with `tile` in the cell at `shift` bits."""
    return board | (tile.bit_length() - 1) << shift


def from_board(board: Board) -> int:
    """A `Board` as the int this module searches."""
    packed = 0
    for r in range(SIZE):
        for c in range(SIZE):
            tile = board.rows[r][c]
            if tile:
                packed |= (tile.bit_length() - 1) << 4 * (4 * r + c)
    return packed


def to_board(packed: int) -> Board:
    """The int as a `Board`, for tests and for the rest of the package."""
    rows = []
    for r in range(SIZE):
        row = []
        for c in range(SIZE):
            log2 = packed >> 4 * (4 * r + c) & 15
            row.append(1 << log2 if log2 else 0)
        rows.append(row)
    return Board(rows)


class Net:
    """The value of an afterstate: the sum of the weights of its twelve windows."""

    def __init__(self, tables: list[array[float]] | None = None) -> None:
        self.tables: list[array[float]] = (
            tables if tables is not None else [array("f", bytes(4 * WIDTH)) for _ in PATTERNS]
        )

    def slots(self, board: int, pattern: int) -> int:
        """One table's index: the six tiles under the pattern, four bits each."""
        i = 0
        for shift in SHIFTS[pattern]:
            i = i << 4 | (board >> shift) & 15
        return i

    def value(self, board: int) -> float:
        """The board's score; a sum, so a table is one lookup per window."""
        total = 0.0
        for pattern, table in enumerate(self.tables):
            total += table[self.slots(board, pattern)]
        return total

    def learn(self, board: int, delta: float) -> None:
        """Move every window's weight for this board by the TD error."""
        for pattern, table in enumerate(self.tables):
            table[self.slots(board, pattern)] += delta

    def save(self, path: Path) -> None:
        """Pickle-free: the tables, zlib'd, next to a small JSON header."""
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = b"".join(table.tobytes() for table in self.tables)
        staged = path.with_name(path.name + ".tmp")
        # Level 1 rather than 6: the tables are mostly zeros and a save lands every
        # few hundred moves, so the time matters more than the last few MB.
        staged.write_bytes(zlib.compress(raw, 1))
        staged.replace(path)  # a reader never sees half a file
        path.with_suffix(".json").write_text(json.dumps({"slots": SLOTS, "patterns": PATTERNS}))

    @classmethod
    def load(cls, path: Path) -> Net:
        raw = zlib.decompress(path.read_bytes())
        return cls([array("f", raw[i * 4 * WIDTH : (i + 1) * 4 * WIDTH]) for i in range(len(PATTERNS))])


def feed_tags(feed: bytes) -> list[str]:
    """The release tags an Atom feed lists, newest first."""
    entries = fromstring(feed)
    tags = []
    for link in entries.iter(f"{{{ATOM_NS}}}link"):
        href = link.get("href", "")
        if TAG_LINK in href:
            tags.append(href.split(TAG_LINK, 1)[1])
    return tags


def latest_tag() -> str:
    """The tag of the newest weights release, read from the releases feed.

    The REST API answers 403 for anyone sharing an IP with sixty other
    unauthenticated callers; the feed has no such limit and needs no token.
    """
    try:
        with urlopen(ATOM, timeout=60) as response:
            return newest_weights_tag(feed_tags(response.read()))
    except (OSError, ValueError) as exc:  # a malformed feed is a ValueError
        raise RuntimeError(f"could not read {ATOM}: {exc}") from exc


def newest_weights_tag(tags: list[str]) -> str:
    """The first `weights-*` tag, the feed being newest first."""
    found = [tag for tag in tags if tag.startswith(WEIGHTS_TAG)]
    if not found:
        raise RuntimeError(f"{REPO} has no {WEIGHTS_TAG}* release")
    return found[0]


def weights_url(tag: str | None = None) -> str:
    """The download URL of one weights release, the newest by default."""
    return f"https://github.com/{REPO}/releases/download/{tag or latest_tag()}/weights.bin"


def published_sha256(url: str) -> str | None:
    """The checksum a release publishes beside a file, when it publishes one."""
    try:
        with urlopen(url + ".sha256", timeout=60) as response:
            return response.read().split()[0].decode()
    except OSError, ValueError, IndexError:
        return None


def download(path: Path | None = None, url: str | None = None) -> int:
    """Fetch the published weights into `path`; returns the bytes written."""
    url = url or weights_url()
    target = Path(path or DEFAULT_WEIGHTS)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urlopen(url, timeout=60) as response:
            data = response.read()
    except (OSError, ValueError) as exc:  # HTTPError and URLError are both OSErrors
        raise RuntimeError(f"could not download {url}: {exc}") from exc
    expected = published_sha256(url)
    if expected is not None and hashlib.sha256(data).hexdigest() != expected:
        raise RuntimeError(f"{url} does not match the published sha256")
    try:
        raw = zlib.decompress(data)
    except zlib.error as exc:
        raise RuntimeError(f"{url} is not a weights file") from exc
    if len(raw) != len(PATTERNS) * 4 * WIDTH:
        raise RuntimeError(f"{url} is not a weights file")
    staged = target.with_name(target.name + ".tmp")
    staged.write_bytes(data)
    staged.replace(target)  # a reader never sees half a file
    return len(data)


def best(board: int, net: Net) -> tuple[Direction, int, int] | None:
    """The move with the best reward plus afterstate value, or None if stuck."""
    choice: tuple[float, Direction, int, int] | None = None
    for direction, (after, gained) in moves(board).items():
        score = gained + net.value(after)
        if choice is None or score > choice[0]:
            choice = (score, direction, after, gained)
    return None if choice is None else choice[1:]


def target(after: int, net: Net) -> float:
    """TDA-full: the value we train `after` toward.

    The average, over every tile the game can spawn, of the best reward plus
    value of the afterstate that the resulting position leads to.
    """
    if not (cells := empties(after)):
        move = best(after, net)  # a full board: no spawn, the next move is forced
        return 0.0 if move is None else move[2] + net.value(move[1])
    share = 1.0 / len(cells)
    total = 0.0
    for shift in cells:
        for tile, chance in ((2, 0.9), (4, 0.1)):
            move = best(spawn(after, shift, tile), net)
            total += chance * share * (0.0 if move is None else move[2] + net.value(move[1]))
    return total


def play(net: Net, alpha: float, rng: random.Random, actions: int) -> int:
    """Self-play greedily, learning from every afterstate; returns games played."""
    played = games = 0
    board = _start(rng)
    while played < actions:
        move = best(board, net)
        if move is None:
            games += 1
            board = _start(rng)
            continue
        _, after, _gained = move
        net.learn(after, alpha * (target(after, net) - net.value(after)))
        board = spawn(after, rng.choice(empties(after)), _tile(rng))
        played += 1
    return games


def _start(rng: random.Random) -> int:
    """A fresh board, sometimes seeded, so later stages of the game get played too."""
    board = 0
    for _ in range(rng.randrange(1, 9)):  # the game never starts on an empty board
        board = spawn(board, rng.randrange(SIZE * SIZE) * 4, _tile(rng))
    return board


def _tile(rng: random.Random) -> int:
    return 2 if rng.random() < 0.9 else 4


def evaluate(net: Net, rng: random.Random, games: int) -> tuple[float, int]:
    """Mean score and best tile over greedy games — the paper's yardstick."""
    total = best_tile = 0
    for _ in range(games):
        board, score = _start(rng), 0
        while (move := best(board, net)) is not None:
            board, score = move[1], score + move[2]
            board = spawn(board, rng.choice(empties(board)), _tile(rng))
        total += score
        best_tile = max(best_tile, max(max(row) for row in to_board(board).rows))
    return total / games, best_tile


class Options(argparse.Namespace):
    """What `python -m auto_2048.learn` asks for."""

    actions: int
    alpha: float
    seed: int
    report: int
    games: int
    out: Path


def main(argv: Sequence[str] | None = None) -> int:
    log.setup()
    parser = argparse.ArgumentParser(description="Train the 2048 evaluation function.")
    parser.add_argument("--actions", type=int, default=2_000_000, help="self-play moves to learn from")
    parser.add_argument("--alpha", type=float, default=0.1, help="TD step size")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--report", type=int, default=500_000, help="actions between reports")
    parser.add_argument("--games", type=int, default=3, help="greedy games per report")
    parser.add_argument("--out", type=Path, default=DEFAULT_WEIGHTS)
    args = Options()
    parser.parse_args(argv, namespace=args)

    rng = random.Random(args.seed)
    net = Net()
    started, done = time.perf_counter(), 0
    while done < args.actions:
        step = min(args.report, args.actions - done)
        games = play(net, args.alpha, rng, step)
        done += step
        score, tile = evaluate(net, rng, args.games)
        net.save(args.out)
        print(
            f"{done:>10,} actions  {done / (time.perf_counter() - started):7,.0f}/s  "
            f"greedy {score:8,.0f}  tile {tile:>5}  {games:>3} episodes",
            flush=True,
        )
    net.save(args.out)
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.0f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
