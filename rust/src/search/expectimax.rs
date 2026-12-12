//! The hand-written expectimax from `solver.py`, ported: iterative deepening
//! against a node budget, a leaf of four terms, and a tie going to the earlier
//! direction in `board.DIRECTIONS` order.

use std::collections::HashMap;

use crate::board::{count_empty, execute, max_rank, move_gain, rank, CELLS};
use crate::search::{Chooser, Leaf};

// The leaf's four terms, in the order (empty cells, monotonicity, smoothness,
// biggest tile) — `solver.WEIGHTS`, measured in log2 tile values.
const WEIGHTS: (f64, f64, f64, f64) = (270.0, 100.0, 60.0, 1.0);
const DEAD_END: f64 = 1e6;
const DEFAULT_DEPTH: u8 = 8;
const DEFAULT_NODES: u32 = 2_000;
// The Python search's own order, `board.DIRECTIONS`: ties go to the earlier one.
pub(crate) const ORDER: [usize; 4] = [2, 3, 0, 1]; // left, right, up, down

/// How much each line fights one direction, 0 when it is perfectly ordered.
fn monotonicity(board: u64) -> f64 {
    let mut penalty = 0.0;
    let mut line = [0u32; 4];
    for i in 0..4 {
        for (j, cell) in line.iter_mut().enumerate() {
            *cell = rank(board, 4 * i + j);
        }
        penalty += line_penalty(&line);
        for (j, cell) in line.iter_mut().enumerate() {
            *cell = rank(board, 4 * j + i);
        }
        penalty += line_penalty(&line);
    }
    penalty
}

/// One line's penalty: the smaller of its two directions' total fall.
fn line_penalty(line: &[u32; 4]) -> f64 {
    let mut logs = [0f64; 4];
    let mut count = 0;
    for &value in line.iter().filter(|value| **value != 0) {
        logs[count] = f64::from(value);
        count += 1;
    }
    if count < 2 {
        return 0.0;
    }
    let mut falls = 0.0;
    let mut rises = 0.0;
    for pair in logs[..count].windows(2) {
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

/// The leaf's score: empty cells and the biggest tile reward, the rest punish.
pub fn leaf(board: u64) -> f64 {
    let (empty, mono, smooth, tile) = WEIGHTS;
    empty * f64::from(count_empty(board)) - mono * monotonicity(board) - smooth * smoothness(board)
        + tile * f64::from(max_rank(board))
}

/// The points a slide earns: every merged tile is its own value.
fn gain(direction: usize, board: u64) -> f64 {
    move_gain(direction, board) as f64
}

/// The hand-written leaf, as one a search can borrow.
pub struct Hand;

impl Leaf for Hand {
    fn value(&self, board: u64) -> f64 {
        leaf(board)
    }
}

static HAND: Hand = Hand;

pub(crate) struct OutOfNodes;

/// The search is generic over its leaf so the compiler inlines it: a leaf is
/// one lookup per node, and a trait object would cost a call there.
pub(crate) struct Search<'a, L: Leaf> {
    pub(crate) leaf: &'a L,
    pub(crate) left: i64,
    pub(crate) table: HashMap<(u64, u8), f64>,
}

impl<L: Leaf> Search<'_, L> {
    /// The game's turn: each empty cell gets a 2 (nine times in ten) or a 4.
    pub(crate) fn expect(&mut self, board: u64, depth: u8) -> Result<f64, OutOfNodes> {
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
    pub(crate) fn best(&mut self, board: u64, depth: u8) -> Result<f64, OutOfNodes> {
        if depth == 0 {
            return Ok(self.leaf.value(board));
        }
        let mut best: Option<f64> = None;
        for direction in ORDER {
            let slid = execute(direction, board);
            if slid == board {
                continue;
            }
            let value = gain(direction, board) + self.expect(slid, depth - 1)?;
            best = Some(match best {
                Some(known) if known >= value => known,
                _ => value,
            });
        }
        Ok(best.unwrap_or(-DEAD_END))
    }

    /// The best of our moves at `depth`, ties going to the earlier direction.
    pub(crate) fn root(&mut self, board: u64, depth: u8) -> Result<usize, OutOfNodes> {
        let mut best: Option<(usize, f64)> = None;
        for direction in ORDER {
            let slid = execute(direction, board);
            if slid == board {
                continue;
            }
            let value = gain(direction, board) + self.expect(slid, depth - 1)?;
            if best.is_none_or(|(_, known)| value > known) {
                best = Some((direction, value));
            }
        }
        best.map(|(direction, _)| direction).ok_or(OutOfNodes)
    }
}

/// The search as the bench and the Python side drive it.
pub struct Expectimax {
    depth: u8,
    nodes: u32,
}

impl Expectimax {
    pub fn new(depth: Option<u8>, nodes: Option<u32>) -> Result<Self, String> {
        let depth = depth.unwrap_or(DEFAULT_DEPTH);
        let nodes = nodes.unwrap_or(DEFAULT_NODES);
        if depth == 0 {
            return Err("depth must be >= 1".to_string());
        }
        if nodes == 0 {
            return Err("nodes must be >= 1".to_string());
        }
        Ok(Self { depth, nodes })
    }

    /// The deepest move the budget buys, searching one whole ply at a time.
    pub fn choose(&mut self, board: u64) -> Option<usize> {
        let mut search = Search {
            leaf: &HAND,
            left: i64::from(self.nodes),
            table: HashMap::new(),
        };
        let mut best = None;
        for depth in 1..=self.depth {
            match search.root(board, depth) {
                Ok(direction) => best = Some(direction),
                Err(OutOfNodes) => break,
            }
        }
        best.or_else(|| {
            ORDER
                .into_iter()
                .find(|direction| execute(*direction, board) != board)
        })
    }
}

impl Chooser for Expectimax {
    fn choose(&mut self, board: u64) -> Option<usize> {
        Expectimax::choose(self, board)
    }
}
