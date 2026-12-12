"""4x4 board state and its moves. 0 means an empty cell."""

from collections.abc import Callable, Iterable
from typing import Literal

SIZE = 4
EMPTY = 0

# The four ways a move can go, as the game itself names them.
Direction = Literal["left", "right", "up", "down"]

# How to read a line and where to write it back, for each direction: a line is
# taken from the edge the tiles move toward, so index 0 is the far edge.
_LINES: dict[Direction, Callable[[int, int], tuple[int, int]]] = {
    "left": lambda i, j: (i, j),
    "right": lambda i, j: (i, SIZE - 1 - j),
    "up": lambda i, j: (j, i),
    "down": lambda i, j: (SIZE - 1 - j, i),
}
DIRECTIONS: tuple[Direction, ...] = ("left", "right", "up", "down")


class Board:
    """An immutable 4x4 grid of tile values; 0 is an empty cell."""

    __slots__ = ("rows",)

    # Always SIZE rows of SIZE ints, however the constructor was called.
    rows: tuple[tuple[int, ...], ...]

    def __init__(self, rows: Iterable[Iterable[int]]) -> None:
        grid = tuple(tuple(int(v) for v in row) for row in rows)
        if len(grid) != SIZE or any(len(r) != SIZE for r in grid):
            raise ValueError(f"board must be {SIZE}x{SIZE}")
        if any(v < 0 for r in grid for v in r):
            raise ValueError("tile values must be >= 0")
        self.rows = grid

    @classmethod
    def _from(cls, rows: tuple[tuple[int, ...], ...]) -> Board:
        """A board whose rows are known good: only moves and spawns build these."""
        board = cls.__new__(cls)
        board.rows = rows
        return board

    @classmethod
    def empty(cls) -> Board:
        """A board with no tiles on it."""
        return cls([[EMPTY] * SIZE for _ in range(SIZE)])

    def move(self, direction: Direction) -> tuple[Board, int]:
        """Slide and merge one way; returns the new board and the points gained.

        The same board comes back when the move changes nothing.
        """
        index = _LINES[direction]
        rows = [[EMPTY] * SIZE for _ in range(SIZE)]
        gained = 0
        for i in range(SIZE):
            cells = [index(i, j) for j in range(SIZE)]
            line, points = _slide([self.rows[r][c] for r, c in cells])
            gained += points
            for j, value in enumerate(line):
                r, c = index(i, j)
                rows[r][c] = value
        return Board._from(tuple(tuple(row) for row in rows)), gained

    def moves(self) -> dict[Direction, tuple[Board, int]]:
        """Every direction that changes the board, i.e. the legal moves."""
        moves: dict[Direction, tuple[Board, int]] = {}
        for direction in DIRECTIONS:
            after, gained = self.move(direction)
            if after != self:
                moves[direction] = (after, gained)
        return moves

    def __getitem__(self, pos: tuple[int, int]) -> int:
        r, c = pos
        return self.rows[r][c]

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Board) and self.rows == other.rows

    def __hash__(self) -> int:
        return hash(self.rows)

    def __repr__(self) -> str:
        return f"Board({list(self.rows)})"

    def __str__(self) -> str:
        width = max(len(str(v)) for r in self.rows for v in r)
        return "\n".join(" ".join("." if v == EMPTY else str(v).rjust(width) for v in r) for r in self.rows)


def _slide(line: list[int]) -> tuple[tuple[int, ...], int]:
    """Compact `line` toward index 0, merging equal neighbours once each."""
    values = [v for v in line if v != EMPTY]
    out: list[int] = []
    gained = 0
    i = 0
    while i < len(values):
        if i + 1 < len(values) and values[i] == values[i + 1]:
            merged = values[i] * 2
            out.append(merged)
            gained += merged
            i += 2
        else:
            out.append(values[i])
            i += 1
    return tuple(out + [EMPTY] * (SIZE - len(out))), gained
