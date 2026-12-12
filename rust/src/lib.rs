//! Fast 2048 searches for the Python side.
//!
//! `Bitboard` is nneonneo/2048-ai's expectimax, ported: another algorithm gets
//! its own class here and its own name in the Python registry.
//!
//! A board is 64 bits, four per cell, holding log2(tile) with 0 for an empty
//! cell.  Every row and column of four cells indexes a 65536-entry table that
//! says what the row becomes after a slide, so a move is four table lookups
//! instead of a loop, and the same tables score a board: sum of the four rows
//! plus the sum of the four columns, with the transposed board read through the
//! same table.

use std::collections::HashMap;
use std::sync::OnceLock;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

mod expectimax;

const ROW_MASK: u64 = 0xFFFF;
pub(crate) const CELLS: usize = 16;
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

struct Tables {
    left: Vec<u64>,
    right: Vec<u64>,
    heur: Vec<f32>,
    score: Vec<f32>,
    value: Vec<u32>,
}

fn tables() -> &'static Tables {
    static TABLES: OnceLock<Tables> = OnceLock::new();
    TABLES.get_or_init(build_tables)
}

fn build_tables() -> Tables {
    let mut left = vec![0u64; 65536];
    let mut right = vec![0u64; 65536];
    let mut heur = vec![0f32; 65536];
    let mut score = vec![0f32; 65536];
    let mut value = vec![0u32; 65536];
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
        value[row as usize] = line.iter().filter(|rank| **rank != 0).map(|rank| 1u32 << rank).sum();
        heur[row as usize] = line_heur(&line);
        left[row as usize] = slide(&line, true) as u64;
        right[row as usize] = slide(&line, false) as u64;
    }
    Tables { left, right, heur, score, value }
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
            mono_right += right.powf(SCORE_MONOTONICITY_POWER) - left.powf(SCORE_MONOTONICITY_POWER);
        }
    }
    SCORE_LOST_PENALTY + SCORE_EMPTY_WEIGHT * empty as f32 + SCORE_MERGES_WEIGHT * merges as f32
        - SCORE_MONOTONICITY_WEIGHT * mono_left.min(mono_right)
        - SCORE_SUM_WEIGHT * sum
}

/// A line after a slide, as four nibbles: equal neighbours merge once, and a
/// merged tile never merges again in the same slide.
fn slide(line: &[u8; 4], to_left: bool) -> u16 {
    let mut cells = *line;
    if !to_left {
        cells.reverse();
    }
    // The tiles close the gap first, then neighbours merge: [2, _, 2, _] is 4,
    // not two 2s, because the slide brings them together.
    let mut packed = [0u8; 4];
    let mut count = 0;
    for &cell in &cells {
        if cell != 0 {
            packed[count] = cell;
            count += 1;
        }
    }
    let mut out = [0u8; 4];
    let mut at = 0;
    let mut i = 0;
    while i < count {
        if i + 1 < count && packed[i] == packed[i + 1] {
            out[at] = packed[i] + 1;
            at += 1;
            i += 2;
        } else {
            out[at] = packed[i];
            at += 1;
            i += 1;
        }
    }
    if !to_left {
        out.reverse();
    }
    u16::from(out[0]) | (u16::from(out[1]) << 4) | (u16::from(out[2]) << 8) | (u16::from(out[3]) << 12)
}

/// The board with its rows and columns swapped, in 20 operations.
fn transpose(board: u64) -> u64 {
    let a1 = board & 0xF0F0_0F0F_F0F0_0F0F;
    let a2 = board & 0x0000_F0F0_0000_F0F0;
    let a3 = board & 0x0F0F_0000_0F0F_0000;
    let a = a1 | (a2 << 12) | (a3 >> 12);
    let b1 = a & 0xFF00_FF00_00FF_00FF;
    let b2 = a & 0x00FF_00FF_0000_0000;
    let b3 = a & 0x0000_0000_FF00_FF00;
    b1 | (b2 >> 24) | (b3 << 24)
}

fn slide_rows(board: u64, to_left: bool) -> u64 {
    let table = if to_left { &tables().left } else { &tables().right };
    let mut out = board;
    for row in 0..4 {
        let cells = (board >> (16 * row)) & ROW_MASK;
        out ^= (cells ^ table[cells as usize]) << (16 * row);
    }
    out
}

/// The board after `direction` (0 up, 1 down, 2 left, 3 right).
pub(crate) fn execute(direction: usize, board: u64) -> u64 {
    match direction {
        0 => transpose(slide_rows(transpose(board), true)),
        1 => transpose(slide_rows(transpose(board), false)),
        2 => slide_rows(board, true),
        _ => slide_rows(board, false),
    }
}

fn count_empty(board: u64) -> u32 {
    (0..CELLS).filter(|i| (board >> (4 * i)) & 0xF == 0).count() as u32
}

fn count_distinct(board: u64) -> u8 {
    let mut seen = 0u32;
    for i in 0..CELLS {
        let rank = ((board >> (4 * i)) & 0xF) as u32;
        if rank != 0 {
            seen |= 1 << rank;
        }
    }
    seen.count_ones() as u8
}

fn score_helper(board: u64, table: &[f32]) -> f32 {
    table[(board & ROW_MASK) as usize]
        + table[((board >> 16) & ROW_MASK) as usize]
        + table[((board >> 32) & ROW_MASK) as usize]
        + table[((board >> 48) & ROW_MASK) as usize]
}

fn heuristic(board: u64) -> f32 {
    score_helper(board, &tables().heur) + score_helper(transpose(board), &tables().heur)
}

struct Search {
    trans: HashMap<u64, (u8, f32)>,
    depth_limit: u8,
    depth: u8,
    evaluated: u64,
}

impl Search {
    fn new(depth_limit: u8) -> Self {
        Self { trans: HashMap::new(), depth_limit, depth: 0, evaluated: 0 }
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
            let shift = 4 * cell;
            if (board >> shift) & 0xF == 0 {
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

/// The sum of the tiles on the board, which a merge leaves unchanged.
pub(crate) fn tile_sum(board: u64) -> u64 {
    let table = &tables().value;
    u64::from(
        table[(board & ROW_MASK) as usize]
            + table[((board >> 16) & ROW_MASK) as usize]
            + table[((board >> 32) & ROW_MASK) as usize]
            + table[((board >> 48) & ROW_MASK) as usize],
    )
}

pub(crate) fn pack(values: &[u32]) -> PyResult<u64> {
    if values.len() != CELLS {
        return Err(PyValueError::new_err(format!("a board is {CELLS} tiles, got {}", values.len())));
    }
    let mut board = 0u64;
    for (cell, &tile) in values.iter().enumerate() {
        let rank = match tile {
            0 => 0,
            _ if tile.is_power_of_two() && tile < 1 << 16 => tile.trailing_zeros() as u64,
            _ => return Err(PyValueError::new_err(format!("{tile} is not a 2048 tile"))),
        };
        board |= rank << (4 * cell);
    }
    Ok(board)
}

/// nneonneo's search, as the Python side drives it.
#[pyclass]
struct Nneonneo {
    depth: Option<u8>,
    evaluated: u64,
}

#[pymethods]
impl Nneonneo {
    #[new]
    #[pyo3(signature = (depth=None))]
    fn new(depth: Option<u8>) -> PyResult<Self> {
        if depth == Some(0) {
            return Err(PyValueError::new_err("depth must be >= 1"));
        }
        Ok(Self { depth, evaluated: 0 })
    }

    /// The best direction for `values` (`up`, `down`, `left`, `right`), or
    /// None when no slide changes the board.
    fn choose(&mut self, values: Vec<u32>) -> PyResult<Option<&'static str>> {
        let board = pack(&values)?;
        let depth = self.depth.unwrap_or_else(|| count_distinct(board).saturating_sub(2).max(3));
        let mut search = Search::new(depth);
        let choice = search.choose(board);
        self.evaluated = search.evaluated;
        Ok(choice.map(|direction| ["up", "down", "left", "right"][direction]))
    }

    /// The board after one slide, as tiles: the move tables, checked against
    /// the Python board's own move.
    fn slide(&self, values: Vec<u32>, direction: &str) -> PyResult<Vec<u32>> {
        let board = pack(&values)?;
        let index = match direction {
            "up" => 0,
            "down" => 1,
            "left" => 2,
            "right" => 3,
            _ => return Err(PyValueError::new_err(format!("{direction} is not a direction"))),
        };
        let slid = execute(index, board);
        Ok((0..CELLS)
            .map(|cell| {
                let rank = (slid >> (4 * cell)) & 0xF;
                if rank == 0 { 0 } else { 1u32 << rank }
            })
            .collect())
    }

    /// What the search thinks of this board, without searching.
    fn heuristic(&self, values: Vec<u32>) -> PyResult<f32> {
        Ok(heuristic(pack(&values)?))
    }

    /// The game's score for this board, from the tiles on it.
    fn score(&self, values: Vec<u32>) -> PyResult<f32> {
        Ok(score_helper(pack(&values)?, &tables().score))
    }

    /// How many chance nodes the last `choose` expanded.
    #[getter]
    fn evaluated(&self) -> u64 {
        self.evaluated
    }
}

#[pymodule]
fn _rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Nneonneo>()?;
    expectimax::add(m)?;
    Ok(())
}
