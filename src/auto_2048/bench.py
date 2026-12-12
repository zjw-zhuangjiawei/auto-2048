"""Play games with no phone: the same rules, a solver, and a score.

Tuning a solver takes hundreds of games and a phone game takes minutes, so the
game also runs in memory, at whatever speed the solver allows.
"""

import argparse
import inspect
import logging
import multiprocessing
import random
import statistics
import time
from collections import Counter
from dataclasses import dataclass

from auto_2048 import log
from auto_2048.board import EMPTY, SIZE, Board
from auto_2048.solver import SOLVERS, Solver

logger = logging.getLogger("auto_2048.bench")

FOUR = 0.1  # the game spawns a 4 one time in ten
OPENING = 2  # the game starts with two tiles


@dataclass(frozen=True)
class Result:
    """One finished game."""

    score: int
    tile: int
    moves: int


def spawn(board: Board, rng: random.Random) -> Board:
    """Put a 2 (nine times in ten) or a 4 into a random empty cell."""
    empties = [(row, col) for row in range(SIZE) for col in range(SIZE) if not board[row, col]]
    row, col = rng.choice(empties)
    tile = 4 if rng.random() < FOUR else 2
    rows = tuple(
        tuple(tile if (r, c) == (row, col) else value for c, value in enumerate(cells))
        for r, cells in enumerate(board.rows)
    )
    return Board._from(rows)


def start(rng: random.Random) -> Board:
    """A fresh game: the two tiles it opens with."""
    board = Board.empty()
    for _ in range(OPENING):
        board = spawn(board, rng)
    return board


def play(solver: Solver, rng: random.Random) -> Result:
    """One whole game, until no direction changes the board."""
    board, score, moves = start(rng), 0, 0
    while (direction := solver.choose(board)) is not None:
        board, gained = board.move(direction)
        score += gained
        moves += 1
        if any(EMPTY in cells for cells in board.rows):
            board = spawn(board, rng)
    return Result(score, max(map(max, board.rows)), moves)


def match(solver: Solver, games: int, seed: int = 0) -> list[Result]:
    """`games` games off one random stream."""
    rng = random.Random(seed)
    return [play(solver, rng) for _ in range(games)]


def report(name: str, results: list[Result], seconds: float) -> str:
    """One line: where the scores landed, and what it cost."""
    scores = [result.score for result in results]
    tiles = Counter(result.tile for result in results)
    reached = sum(count for tile, count in tiles.items() if tile >= 2048)
    return (
        f"{name}  {len(results)} games  median {statistics.median(scores):,.0f}  "
        f"mean {statistics.mean(scores):,.0f}  best {max(tiles)}  "
        f"2048 {reached}/{len(results)}  {seconds / len(results):.1f}s/game"
    )


def build(name: str, depth: int | None = None, nodes: int | None = None) -> Solver:
    """The registered solver `name`, with its budget overridden when given.

    Only the knobs the solver takes are passed: the Rust search has no node
    budget, so `--nodes` is the Python solvers' alone.
    """
    given: dict[str, int | None] = {"depth": depth, "nodes": nodes}
    takes = inspect.signature(SOLVERS[name]).parameters
    return SOLVERS[name](**{key: value for key, value in given.items() if key in takes and value is not None})


def _games(job: tuple[str, int | None, int | None, int, int]) -> list[Result]:
    """One process's share: build the solver here, then play."""
    name, depth, nodes, seed, count = job
    return match(build(name, depth, nodes), count, seed)


class Options(argparse.Namespace):
    """The parsed command line."""

    solver: str
    games: int
    seed: int
    jobs: int
    depth: int | None
    nodes: int | None


def main(argv: list[str] | None = None) -> None:
    log.setup(name="bench", stream=True)
    parser = argparse.ArgumentParser(prog="auto_2048.bench", description="Play games in memory to score a solver.")
    parser.add_argument("--solver", choices=sorted(SOLVERS), default="expectimax", help="which solver to score")
    parser.add_argument("--games", type=int, default=10, help="how many games to play")
    parser.add_argument("--seed", type=int, default=0, help="the random stream the games share")
    parser.add_argument("--jobs", type=int, default=1, help="how many processes play at once")
    parser.add_argument("--depth", type=int, default=None, help="override the solver's depth")
    parser.add_argument("--nodes", type=int, default=None, help="override the solver's node budget")
    args = parser.parse_args(argv, namespace=Options())

    jobs = max(1, min(args.jobs, args.games))
    shares = [args.games // jobs + (1 if index < args.games % jobs else 0) for index in range(jobs)]
    work = [(args.solver, args.depth, args.nodes, args.seed + index, count) for index, count in enumerate(shares)]
    started = time.perf_counter()
    if jobs == 1:
        results = _games(work[0])
    else:
        with multiprocessing.Pool(jobs) as pool:
            results = [result for part in pool.map(_games, work) for result in part]
    logger.info("%s", report(args.solver, results, time.perf_counter() - started))


if __name__ == "__main__":
    main()
