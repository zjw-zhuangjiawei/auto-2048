//! The Python expectimax, in Rust: the same budget, leaf and tie-break.
//!
//! `Expectimax` in `solver.py` stays the reference — `Learned` subclasses it —
//! and this is the same search compiled, so a move costs a fraction of a second
//! instead of hundreds of milliseconds.  The board is a u64 of log2 ranks, and
//! the same move tables slide it.

use std::collections::HashMap;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::{CELLS, execute, pack, tile_sum};

// The leaf's four terms, in the order (empty cells, monotonicity, smoothness,
// biggest tile) — `solver.WEIGHTS`, measured in log2 tile values.
const WEIGHTS: (f64, f64, f64, f64) = (270.0, 100.0, 60.0, 1.0);
const DEAD_END: f64 = 1e6;
// The Python search's own order, `board.DIRECTIONS`: ties go to the earlier one.
const ORDER: [usize; 4] = [2, 3, 0, 1]; // left, right, up, down
const DEFAULT_DEPTH: u8 = 8;
const DEFAULT_NODES: u32 = 2_000;

fn rank(board: u64, cell: usize) -> u32 {
    ((board >> (4 * cell)) & 0xF) as u32
}

fn empties(board: u64) -> u32 {
    (0..CELLS).filter(|cell| rank(board, *cell) == 0).count() as u32
}

fn top(board: u64) -> u32 {
    (0..CELLS).map(|cell| rank(board, cell)).max().unwrap_or(0)
}

/// How much each line fights one direction: 0 when it is perfectly ordered.
fn monotonicity(board: u64) -> f64 {
    let mut penalty = 0.0;
    for i in 0..4 {
        let mut line = [0u32; 4];
        for j in 0..4 {
            line[j] = rank(board, 4 * i + j);
        }
        penalty += line_penalty(&line);
        for j in 0..4 {
            line[j] = rank(board, 4 * j + i);
        }
        penalty += line_penalty(&line);
    }
    penalty
}

/// One line's penalty: the smaller of its two directions' total fall.
fn line_penalty(line: &[u32; 4]) -> f64 {
    let logs: Vec<f64> = line.iter().filter(|r| **r != 0).map(|r| f64::from(*r)).collect();
    if logs.len() < 2 {
        return 0.0;
    }
    let mut falls = 0.0;
    let mut rises = 0.0;
    for pair in logs.windows(2) {
        falls += (pair[0] - pair[1]).max(0.0);
        rises += (pair[1] - pair[0]).max(0.0);
    }
    falls.min(rises)
}

/// How fast neighbouring tiles differ: 0 when they are alike.
fn smoothness(board: u64) -> f64 {
    let mut penalty = 0.0;
    for r in 0..4 {
        for c in 0..4 {
            let value = rank(board, 4 * r + c);
            if value == 0 {
                continue;
            }
            for (dr, dc) in [(0usize, 1usize), (1, 0)] {
                let (rr, cc) = (r + dr, c + dc);
                if rr < 4 && cc < 4 {
                    let other = rank(board, 4 * rr + cc);
                    if other != 0 {
                        penalty += (f64::from(value) - f64::from(other)).abs();
                    }
                }
            }
        }
    }
    penalty
}

fn leaf(board: u64) -> f64 {
    let (empty, mono, smooth, tile) = WEIGHTS;
    empty * f64::from(empties(board)) - mono * monotonicity(board) - smooth * smoothness(board)
        + tile * f64::from(top(board))
}

/// The points a slide earns: a merge keeps the sum of the tiles on the board.
fn gain(before: u64, after: u64) -> f64 {
    tile_sum(after) as f64 - tile_sum(before) as f64
}

struct OutOfNodes;

struct Search {
    left: i64,
    table: HashMap<(u64, u8), f64>,
}

impl Search {
    /// The game's turn: each empty cell gets a 2 (nine times in ten) or a 4.
    fn expect(&mut self, board: u64, depth: u8) -> Result<f64, OutOfNodes> {
        if let Some(&value) = self.table.get(&(board, depth)) {
            return Ok(value);
        }
        self.left -= 1;
        if self.left < 0 {
            return Err(OutOfNodes);
        }
        let cells: Vec<usize> = (0..CELLS).filter(|cell| rank(board, *cell) == 0).collect();
        let total = if cells.is_empty() {
            self.best(board, depth)?
        } else {
            let share = 1.0 / cells.len() as f64;
            let mut total = 0.0;
            for cell in cells {
                let shift = 4 * cell;
                for (spawn, chance) in [(1u64, 0.9), (2u64, 0.1)] {
                    total += chance * share * self.best(board | (spawn << shift), depth)?;
                }
            }
            total
        };
        self.table.insert((board, depth), total);
        Ok(total)
    }

    /// Our turn: the best move, or a dead end when nothing moves.
    fn best(&mut self, board: u64, depth: u8) -> Result<f64, OutOfNodes> {
        if depth == 0 {
            return Ok(leaf(board));
        }
        let mut best: Option<f64> = None;
        for direction in ORDER {
            let slid = execute(direction, board);
            if slid == board {
                continue;
            }
            let value = gain(board, slid) + self.expect(slid, depth - 1)?;
            best = Some(match best {
                Some(known) if known >= value => known,
                _ => value,
            });
        }
        Ok(best.unwrap_or(-DEAD_END))
    }

    /// The best of our moves at `depth`, ties going to the earlier direction.
    fn root(&mut self, board: u64, depth: u8) -> Result<usize, OutOfNodes> {
        let mut best: Option<(usize, f64)> = None;
        for direction in ORDER {
            let slid = execute(direction, board);
            if slid == board {
                continue;
            }
            let value = gain(board, slid) + self.expect(slid, depth - 1)?;
            if best.is_none_or(|(_, known)| value > known) {
                best = Some((direction, value));
            }
        }
        best.map(|(direction, _)| direction).ok_or(OutOfNodes)
    }
}

/// `solver.Expectimax`, compiled: iterative deepening against a node budget.
#[pyclass]
struct Expectimax {
    depth: u8,
    nodes: u32,
}

#[pymethods]
impl Expectimax {
    #[new]
    #[pyo3(signature = (depth=None, nodes=None))]
    fn new(depth: Option<u8>, nodes: Option<u32>) -> PyResult<Self> {
        let depth = depth.unwrap_or(DEFAULT_DEPTH);
        let nodes = nodes.unwrap_or(DEFAULT_NODES);
        if depth == 0 {
            return Err(PyValueError::new_err("depth must be >= 1"));
        }
        if nodes == 0 {
            return Err(PyValueError::new_err("nodes must be >= 1"));
        }
        Ok(Self { depth, nodes })
    }

    /// The deepest move the budget buys, searching one whole ply at a time.
    fn choose(&mut self, values: Vec<u32>) -> PyResult<Option<&'static str>> {
        let board = pack(&values)?;
        let mut search = Search { left: i64::from(self.nodes), table: HashMap::new() };
        let mut best = None;
        for depth in 1..=self.depth {
            match search.root(board, depth) {
                Ok(direction) => best = Some(direction),
                Err(OutOfNodes) => break,
            }
        }
        let Some(direction) = best.or_else(|| ORDER.into_iter().find(|d| execute(*d, board) != board)) else {
            return Ok(None);
        };
        Ok(Some(["up", "down", "left", "right"][direction]))
    }

    /// The leaf's score for a board, for comparing against the Python search.
    fn heuristic(&self, values: Vec<u32>) -> PyResult<f64> {
        Ok(leaf(pack(&values)?))
    }
}

pub fn add(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Expectimax>()
}
