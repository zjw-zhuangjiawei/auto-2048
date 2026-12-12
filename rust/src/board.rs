//! The board: 64 bits, four per cell, holding log2(tile) with 0 for an empty
//! cell.
//!
//! Every row of four cells indexes a 65536-entry table that says what the row
//! becomes after a slide, so a move is four table lookups instead of a loop.
//! The same table sums a row's tiles, which is what a merge's score is.

use std::sync::OnceLock;

pub const CELLS: usize = 16;
pub const ROW_MASK: u64 = 0xFFFF;
/// Direction indices, in `board.DIRECTIONS` order on the Python side.
pub const NAMES: [&str; 4] = ["up", "down", "left", "right"];

pub struct Tables {
    pub left: Vec<u64>,
    pub right: Vec<u64>,
    pub value: Vec<u32>,
    pub gain: Vec<u32>,
}

pub fn tables() -> &'static Tables {
    static TABLES: OnceLock<Tables> = OnceLock::new();
    TABLES.get_or_init(build_tables)
}

fn build_tables() -> Tables {
    let mut left = vec![0u64; 65536];
    let mut right = vec![0u64; 65536];
    let mut value = vec![0u32; 65536];
    let mut gain = vec![0u32; 65536];
    for row in 0..65536u32 {
        let line = [
            (row & 0xF) as u8,
            ((row >> 4) & 0xF) as u8,
            ((row >> 8) & 0xF) as u8,
            ((row >> 12) & 0xF) as u8,
        ];
        value[row as usize] = line
            .iter()
            .filter(|rank| **rank != 0)
            .map(|rank| 1u32 << rank)
            .sum();
        gain[row as usize] = line_gain(&line);
        left[row as usize] = slide(&line, true) as u64;
        right[row as usize] = slide(&line, false) as u64;
    }
    Tables {
        left,
        right,
        value,
        gain,
    }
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
    u16::from(out[0])
        | (u16::from(out[1]) << 4)
        | (u16::from(out[2]) << 8)
        | (u16::from(out[3]) << 12)
}

/// The points a line's merges earn: every merged tile is its own value.
fn line_gain(line: &[u8; 4]) -> u32 {
    let packed: Vec<u8> = line.iter().copied().filter(|rank| *rank != 0).collect();
    let mut gain = 0;
    let mut i = 0;
    while i + 1 < packed.len() {
        if packed[i] == packed[i + 1] {
            gain += 1 << (packed[i] + 1);
            i += 2;
        } else {
            i += 1;
        }
    }
    gain
}

/// The points a slide earns: merging is the only thing that scores.
pub fn move_gain(direction: usize, board: u64) -> u64 {
    let table = &tables().gain;
    let board = if direction < 2 {
        transpose(board)
    } else {
        board
    };
    u64::from(
        table[(board & ROW_MASK) as usize]
            + table[((board >> 16) & ROW_MASK) as usize]
            + table[((board >> 32) & ROW_MASK) as usize]
            + table[((board >> 48) & ROW_MASK) as usize],
    )
}

/// The board with its rows and columns swapped, in 20 operations.
pub fn transpose(board: u64) -> u64 {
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
    let table = if to_left {
        &tables().left
    } else {
        &tables().right
    };
    let mut out = board;
    for row in 0..4 {
        let cells = (board >> (16 * row)) & ROW_MASK;
        out ^= (cells ^ table[cells as usize]) << (16 * row);
    }
    out
}

/// The board after `direction` (0 up, 1 down, 2 left, 3 right).
pub fn execute(direction: usize, board: u64) -> u64 {
    match direction {
        0 => transpose(slide_rows(transpose(board), true)),
        1 => transpose(slide_rows(transpose(board), false)),
        2 => slide_rows(board, true),
        _ => slide_rows(board, false),
    }
}

/// The sum of the tiles on the board, which a merge leaves unchanged.
pub fn tile_sum(board: u64) -> u64 {
    let table = &tables().value;
    u64::from(
        table[(board & ROW_MASK) as usize]
            + table[((board >> 16) & ROW_MASK) as usize]
            + table[((board >> 32) & ROW_MASK) as usize]
            + table[((board >> 48) & ROW_MASK) as usize],
    )
}

pub fn rank(board: u64, cell: usize) -> u32 {
    ((board >> (4 * cell)) & 0xF) as u32
}

pub fn count_empty(board: u64) -> u32 {
    (0..CELLS).filter(|cell| rank(board, *cell) == 0).count() as u32
}

pub fn max_rank(board: u64) -> u32 {
    (0..CELLS).map(|cell| rank(board, cell)).max().unwrap_or(0)
}

pub fn count_distinct(board: u64) -> u8 {
    let mut seen = 0u32;
    for cell in 0..CELLS {
        seen |= 1 << rank(board, cell);
    }
    (seen >> 1).count_ones() as u8
}

/// The board from sixteen tiles, rejecting anything that is not one.
pub fn pack(values: &[u32]) -> Result<u64, String> {
    if values.len() != CELLS {
        return Err(format!("a board is {CELLS} tiles, got {}", values.len()));
    }
    let mut board = 0u64;
    for (cell, &tile) in values.iter().enumerate() {
        let rank = match tile {
            0 => 0,
            _ if tile.is_power_of_two() && tile < 1 << 16 => tile.trailing_zeros() as u64,
            _ => return Err(format!("{tile} is not a 2048 tile")),
        };
        board |= rank << (4 * cell);
    }
    Ok(board)
}

/// The sixteen tiles of a board, for the Python side.
pub fn unpack(board: u64) -> Vec<u32> {
    (0..CELLS)
        .map(|cell| match rank(board, cell) {
            0 => 0,
            rank => 1u32 << rank,
        })
        .collect()
}
