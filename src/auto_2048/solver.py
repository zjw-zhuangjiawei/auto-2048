"""Move selection.  Every solver answers one question: which way to swipe?

`Expectimax` searches our moves and the game's spawns; `Nneonneo` is his bitboard
search; `RustNtuple` is the same expectimax with the leaves scored by a trained
N-tuple network.  They share nothing but the `Solver` interface.

`RustExpectimax` and `RustNtuple` are the search compiled, and the names
`expectimax` and `ntuple` build them when the extension is there.  The network
lives in the extension too (`rust/src/network.rs`); Python has no copy of it.
"""

import logging
import time
from collections.abc import Callable
from itertools import pairwise
from pathlib import Path

from auto_2048 import weights
from auto_2048.board import DIRECTIONS, EMPTY, SIZE, Board, Direction

try:  # the extension is optional: scripts/build-rust.sh builds it
    from auto_2048 import _rust
except ImportError:  # a pure-Python install still plays, just with the other solvers
    _rust = None

logger = logging.getLogger(__name__)

# Weights of the position score used at the leaves of the search, in the order
# (empty cells, monotonicity, smoothness, biggest tile).  The three penalties
# are measured in log2 tile values, so these numbers are comparable.
WEIGHTS = (270.0, 100.0, 60.0, 1.0)
DEAD_END = 1e6
DEFAULT_DEPTH = 8
DEFAULT_NODES = 2_000


class Solver:
    """A policy.  `choose` returns None when no direction changes the board.

    Every solver is built from the same two knobs: `depth` bounds the search and
    `nodes` its budget in chance nodes, either left at None for the default.  A
    solver that does not search by budget — the Rust one runs to a depth — takes
    `nodes` and ignores it, so one caller can build any registered solver.
    """

    name = "solver"

    def choose(self, board: Board) -> Direction | None:
        raise NotImplementedError


class _OutOfNodes(Exception):
    """The node budget ran out in the middle of a ply."""


class Expectimax(Solver):
    """Search our moves and the game's spawns, as deep as a node budget allows.

    The budget bounds the search instead of the depth: a board with many empty
    cells has a wide chance node, so a fixed depth can be an order of magnitude
    slower on an empty board than on a full one.  Iterative deepening
    keeps the deepest *complete* ply, and a transposition table keeps the value of
    a board that different orders of moves both reach.
    """

    name = "expectimax"

    def __init__(
        self,
        depth: int | None = None,
        nodes: int | None = None,
        leaf: Callable[[Board], float] | None = None,
    ) -> None:
        self.depth = DEFAULT_DEPTH if depth is None else depth
        self.nodes = DEFAULT_NODES if nodes is None else nodes
        if self.depth < 1:
            raise ValueError("depth must be >= 1")
        if self.nodes < 1:
            raise ValueError("nodes must be >= 1")
        self.leaf = leaf or _heuristic
        self._left = 0
        self._table: dict[tuple[tuple[tuple[int, ...], ...], int], float] = {}

    def choose(self, board: Board) -> Direction | None:
        """The deepest move the budget buys, searching one whole ply at a time."""
        best: Direction | None = None
        reached = 0
        started = time.perf_counter()
        self._left, self._table = self.nodes, {}
        for depth in range(1, self.depth + 1):
            try:
                best = self._root(board, depth)
                reached = depth
            except _OutOfNodes:
                break
        if best is None:  # not even one ply fit in the budget: take any legal move
            return next(iter(board.moves()), None)
        logger.debug(
            "%s: %s after %d plies, %d of %d nodes, %.0f ms",
            self.name,
            best,
            reached,
            self.nodes - self._left,
            self.nodes,
            (time.perf_counter() - started) * 1000,
        )
        return best

    def _root(self, board: Board, depth: int) -> Direction:
        """The best of our moves at `depth`; raises when the budget runs out."""
        best, best_value = None, None
        for direction in DIRECTIONS:
            after, gained = board.move(direction)
            if after == board:
                continue
            value = gained + self._expect(after, depth - 1)
            if best_value is None or value > best_value:
                best, best_value = direction, value
        if best is None:
            raise _OutOfNodes  # only a board with no moves at all
        return best

    def _expect(self, board: Board, depth: int) -> float:
        """Chance node: each empty cell gets a 2 (nine times in ten) or a 4."""
        key = (board.rows, depth)
        if key in self._table:
            return self._table[key]
        self._left -= 1
        if self._left < 0:
            raise _OutOfNodes
        cells = _empty_cells(board)
        if cells:
            share = 1.0 / len(cells)
            total = 0.0
            for r, c in cells:
                for value, chance in ((2, 0.9), (4, 0.1)):
                    total += chance * share * self._max(_spawn(board, r, c, value), depth)
        else:
            total = self._max(board, depth)
        self._table[key] = total
        return total

    def _max(self, board: Board, depth: int) -> float:
        """Our turn: the best move, or a dead end when nothing moves."""
        if depth == 0:
            return self.leaf(board)
        moves = board.moves()
        if not moves:
            return -DEAD_END
        return max(gained + self._expect(after, depth - 1) for after, gained in moves.values())


def _values(board: Board) -> list[int]:
    """A board as the flat list of tiles the extension reads."""
    return [value for row in board.rows for value in row]


def _empty_cells(board: Board) -> list[tuple[int, int]]:
    return [(r, c) for r in range(SIZE) for c in range(SIZE) if board.rows[r][c] == EMPTY]


def _empties(board: Board) -> int:
    return sum(row.count(EMPTY) for row in board.rows)


def _max_tile(board: Board) -> int:
    return max(max(row) for row in board.rows)


def _spawn(board: Board, r: int, c: int, value: int) -> Board:
    rows = [list(row) for row in board.rows]
    rows[r][c] = value
    return Board._from(tuple(tuple(row) for row in rows))


def _log2(value: int) -> int:
    return value.bit_length() - 1


def _monotonicity(board: Board) -> float:
    """How much each line fights one direction: 0 when it is perfectly ordered."""
    penalty = 0.0
    lines = list(board.rows)
    lines += [tuple(board.rows[r][c] for r in range(SIZE)) for c in range(SIZE)]
    for line in lines:
        logs = [_log2(v) for v in line if v != EMPTY]
        if len(logs) < 2:
            continue
        falls = sum(max(0, a - b) for a, b in pairwise(logs))
        rises = sum(max(0, b - a) for a, b in pairwise(logs))
        penalty += min(falls, rises)  # the better of the line's two directions
    return penalty


def _smoothness(board: Board) -> float:
    """How fast neighbouring tiles differ: 0 when they are alike."""
    penalty = 0.0
    for r in range(SIZE):
        for c in range(SIZE):
            value = board.rows[r][c]
            if value == EMPTY:
                continue
            for dr, dc in ((0, 1), (1, 0)):
                rr, cc = r + dr, c + dc
                if rr < SIZE and cc < SIZE and board.rows[rr][cc] != EMPTY:
                    penalty += abs(_log2(value) - _log2(board.rows[rr][cc]))
    return penalty


def _heuristic(board: Board) -> float:
    empty, mono, smooth, tile = WEIGHTS
    return (
        empty * _empties(board)
        - mono * _monotonicity(board)
        - smooth * _smoothness(board)
        + tile * _log2(_max_tile(board))
    )


class RustExpectimax(Solver):
    """`Expectimax`, compiled: the same budget, leaf and tie-break, in Rust.

    `Expectimax` stays the reference the extension is tested against, and this is
    what the registry builds under the name `expectimax`.
    """

    name = "expectimax"

    def __init__(self, depth: int | None = None, nodes: int | None = None) -> None:
        if _rust is None:
            raise ImportError("the Rust search is not built: run scripts/build-rust.sh")
        self.engine = _rust.Expectimax(depth=depth, nodes=nodes)

    def choose(self, board: Board) -> Direction | None:
        return self.engine.choose(_values(board))


class RustNtuple(Solver):
    """Expectimax with the leaves scored by the trained network, in Rust.

    The weights live in the extension, so the moves the game really makes are
    learned there too, and a save is the same `weights.bin`.  One sample per real
    move cannot be averaged over, so it learns a tenth as fast as the trainer.
    """

    name = "ntuple"

    def __init__(self, depth: int | None = None, nodes: int | None = None, path: Path | None = None) -> None:
        if _rust is None:
            raise ImportError("the Rust search is not built: run scripts/build-rust.sh")
        self.path = Path(path or weights.DEFAULT_WEIGHTS)
        self.engine = _rust.Ntuple(str(self.path), depth=depth, nodes=nodes)

    def value(self, board: Board) -> float:
        """What the network thinks of a board: twelve window lookups."""
        return self.engine.value(_values(board))

    def choose(self, board: Board) -> Direction | None:
        return self.engine.choose(_values(board))

    def observe(self, after: Board, seen: Board) -> None:
        self.engine.observe(_values(after), _values(seen))

    def save(self) -> None:
        self.engine.save()


class Nneonneo(Solver):
    """The ported bitboard expectimax: nneonneo/2048-ai's search, in Rust.

    A board is 64 bits and a slide is four table lookups, so this searches
    hundreds of times more positions than the Python search in the same second.
    The evaluation is his too: the four rows and four columns each score a line
    through a 65536-entry table, and the depth grows with the distinct tiles on
    the board.
    """

    name = "nneonneo"

    def __init__(self, depth: int | None = None, nodes: int | None = None) -> None:
        """`nodes` is ignored: the ported search runs to a depth, not to a budget."""
        if _rust is None:
            raise ImportError("the Rust search is not built: run scripts/build-rust.sh")
        self.engine = _rust.Nneonneo(depth=depth)

    def choose(self, board: Board) -> Direction | None:
        return self.engine.choose(_values(board))


SOLVERS: dict[str, Callable[..., Solver]] = {}


def register() -> None:
    """(Re)build the registry: `ntuple` needs weights, `nneonneo` a built extension."""
    SOLVERS.clear()
    SOLVERS["expectimax"] = RustExpectimax if _rust is not None else Expectimax
    if _rust is not None:
        SOLVERS["nneonneo"] = Nneonneo
        if weights.DEFAULT_WEIGHTS.exists():  # trained weights ship separately
            SOLVERS["ntuple"] = RustNtuple


register()
