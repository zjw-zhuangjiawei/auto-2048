//! nneonneo/2048-ai's expectimax, ported: a heuristic per line, summed over
//! the four rows and the four columns, and a transposition table keyed by the
//! board with the depth it was searched to.

use std::collections::HashMap;
use std::sync::OnceLock;

use crate::board::{count_distinct, count_empty, execute, rank, transpose, CELLS, ROW_MASK};
use crate::search::Chooser;

const CPROB_THRESH: f32 = 0.0001;
const CACHE_DEPTH_LIMIT: u8 = 15;

// The heuristic's shape: a per-line score, summed over the four rows and the
// four columns.  These are nneonneo's constants, tuned so that his search
// reaches 32768 tiles; they are measured in log2 tile values.
const SCORE_LOST_PENALTY: f32 = 200_000.0;
const SCORE_MONOTONICITY_POWER: f32 = 4.0;
const SCORE_MONOTONICITY_WEIGHT: f32 = 47.0;
const SCORE_SUM_POWER: f32 = 3.5;
const SCORE_SUM_WEIGHT: f32 = 11.0;
const SCORE_MERGES_WEIGHT: f32 = 700.0;
const SCORE_EMPTY_WEIGHT: f32 = 270.0;

/// The line tables: `heur` scores a line, `score` is the points its merges are
/// worth.  Both are built once, from the same 65536 rows as the move tables.
struct LineTables {
    heur: Vec<f32>,
    score: Vec<f32>,
}

fn line_tables() -> &'static LineTables {
    static TABLES: OnceLock<LineTables> = OnceLock::new();
    TABLES.get_or_init(build_line_tables)
}

fn build_line_tables() -> LineTables {
    let mut heur = vec![0f32; 65536];
    let mut score = vec![0f32; 65536];
    for row in 0..65536u32 {
        let line = [
            (row & 0xF) as u8,
            ((row >> 4) & 0xF) as u8,
            ((row >> 8) & 0xF) as u8,
            ((row >> 12) & 0xF) as u8,
        ];
        score[row as usize] = line
            .iter()
            .filter(|rank| **rank >= 2)
            .map(|rank| (*rank as f32 - 1.0) * (1u32 << rank) as f32)
            .sum();
        heur[row as usize] = line_heur(&line);
    }
    LineTables { heur, score }
}

/// One line's heuristic: reward empty cells and mergeable pairs, punish a
/// spread-out line and a big sum.
fn line_heur(line: &[u8; 4]) -> f32 {
    let mut sum = 0.0f32;
    let mut empty = 0i32;
    let mut merges = 0i32;
    let mut prev = 0u8;
    let mut run = 0i32;
    for &rank in line {
        sum += (rank as f32).powf(SCORE_SUM_POWER);
        if rank == 0 {
            empty += 1;
        } else {
            if prev == rank {
                run += 1;
            } else if run > 0 {
                merges += 1 + run;
                run = 0;
            }
            prev = rank;
        }
    }
    if run > 0 {
        merges += 1 + run;
    }
    let mut mono_left = 0.0f32;
    let mut mono_right = 0.0f32;
    for i in 1..4 {
        let (left, right) = (line[i - 1] as f32, line[i] as f32);
        if line[i - 1] > line[i] {
            mono_left += left.powf(SCORE_MONOTONICITY_POWER) - right.powf(SCORE_MONOTONICITY_POWER);
        } else {
            mono_right +=
                right.powf(SCORE_MONOTONICITY_POWER) - left.powf(SCORE_MONOTONICITY_POWER);
        }
    }
    SCORE_LOST_PENALTY + SCORE_EMPTY_WEIGHT * empty as f32 + SCORE_MERGES_WEIGHT * merges as f32
        - SCORE_MONOTONICITY_WEIGHT * mono_left.min(mono_right)
        - SCORE_SUM_WEIGHT * sum
}

fn sum_of(board: u64, table: &[f32]) -> f32 {
    table[(board & ROW_MASK) as usize]
        + table[((board >> 16) & ROW_MASK) as usize]
        + table[((board >> 32) & ROW_MASK) as usize]
        + table[((board >> 48) & ROW_MASK) as usize]
}

/// What the search thinks of a board, without searching.
pub fn heuristic(board: u64) -> f32 {
    let table = &line_tables().heur;
    sum_of(board, table) + sum_of(transpose(board), table)
}

/// The game's score for the tiles on a board.
pub fn score(board: u64) -> f32 {
    sum_of(board, &line_tables().score)
}

struct Search {
    trans: HashMap<u64, (u8, f32)>,
    depth_limit: u8,
    depth: u8,
    evaluated: u64,
}

impl Search {
    fn new(depth_limit: u8) -> Self {
        Self {
            trans: HashMap::new(),
            depth_limit,
            depth: 0,
            evaluated: 0,
        }
    }

    /// The game's turn: every empty cell gets a 2 (nine times in ten) or a 4,
    /// and the values average over those spawns.
    fn chance(&mut self, board: u64, cprob: f32) -> f32 {
        if cprob < CPROB_THRESH || self.depth >= self.depth_limit {
            return heuristic(board);
        }
        if self.depth < CACHE_DEPTH_LIMIT {
            if let Some(&(depth, value)) = self.trans.get(&board) {
                if depth <= self.depth {
                    return value;
                }
            }
        }
        self.evaluated += 1;
        let open = count_empty(board);
        let cprob = cprob / open as f32;
        let mut total = 0.0f32;
        for cell in 0..CELLS {
            if rank(board, cell) == 0 {
                let shift = 4 * cell;
                total += 0.9 * self.move_node(board | (1u64 << shift), cprob * 0.9);
                total += 0.1 * self.move_node(board | (2u64 << shift), cprob * 0.1);
            }
        }
        total /= open as f32;
        if self.depth < CACHE_DEPTH_LIMIT {
            self.trans.insert(board, (self.depth, total));
        }
        total
    }

    /// Our turn: the best of the four slides.
    fn move_node(&mut self, board: u64, cprob: f32) -> f32 {
        self.depth += 1;
        let mut best = 0.0f32;
        for direction in 0..4 {
            let slid = execute(direction, board);
            if slid != board {
                best = best.max(self.chance(slid, cprob));
            }
        }
        self.depth -= 1;
        best
    }

    fn choose(&mut self, board: u64) -> Option<usize> {
        let mut best = 0.0f32;
        let mut choice = None;
        for direction in 0..4 {
            let slid = execute(direction, board);
            if slid == board {
                continue;
            }
            let value = self.chance(slid, 1.0) + 1e-6;
            if value > best {
                best = value;
                choice = Some(direction);
            }
        }
        choice
    }
}

/// The search as the bench and the Python side drive it.
pub struct Nneonneo {
    depth: Option<u8>,
    evaluated: u64,
}

impl Nneonneo {
    pub fn new(depth: Option<u8>) -> Result<Self, String> {
        if depth == Some(0) {
            return Err("depth must be >= 1".to_string());
        }
        Ok(Self {
            depth,
            evaluated: 0,
        })
    }

    /// The deepest search the board's distinct tiles allow, at least three.
    pub fn depth_for(board: u64) -> u8 {
        count_distinct(board).saturating_sub(2).max(3)
    }

    pub fn choose(&mut self, board: u64) -> Option<usize> {
        let depth = self.depth.unwrap_or_else(|| Self::depth_for(board));
        let mut search = Search::new(depth);
        let choice = search.choose(board);
        self.evaluated = search.evaluated;
        choice
    }

    /// How many chance nodes the last `choose` expanded.
    pub fn evaluated(&self) -> u64 {
        self.evaluated
    }
}

impl Chooser for Nneonneo {
    fn choose(&mut self, board: u64) -> Option<usize> {
        Nneonneo::choose(self, board)
    }
}
