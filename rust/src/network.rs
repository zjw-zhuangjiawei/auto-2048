//! The N-tuple network: twelve six-cell windows, each with its own table of
//! weights, and the value of an afterstate is the sum of the twelve weights its
//! windows index.
//!
//! Six cells of four bits is 16^6 slots per table, so a table is 64 MB of f32
//! and the twelve of them are what `weights.bin` holds, zlib'd.

use std::collections::HashMap;
use std::fs;
use std::io::{Read, Write};
use std::path::Path;

use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use flate2::Compression;

pub const SLOTS: usize = 16;
/// One table's length: six cells, four bits each.
pub const WIDTH: usize = SLOTS * SLOTS * SLOTS * SLOTS * SLOTS * SLOTS;
pub const PATTERN_COUNT: usize = 12;

/// The windows, as cell indices: every 2x3 and every 3x2 placement.
pub fn patterns() -> &'static [[u8; 6]; PATTERN_COUNT] {
    static PATTERNS: std::sync::OnceLock<[[u8; 6]; PATTERN_COUNT]> = std::sync::OnceLock::new();
    PATTERNS.get_or_init(|| {
        let mut patterns = [[0u8; 6]; PATTERN_COUNT];
        let mut at = 0;
        for (height, width) in [(2usize, 3usize), (3, 2)] {
            for r in 0..4 - height + 1 {
                for c in 0..4 - width + 1 {
                    let mut cell = 0;
                    for dr in 0..height {
                        for dc in 0..width {
                            patterns[at][cell] = ((r + dr) * 4 + (c + dc)) as u8;
                            cell += 1;
                        }
                    }
                    at += 1;
                }
            }
        }
        patterns
    })
}

/// Where each window's cells sit in a packed board, in bits.
pub fn shifts() -> &'static [[u8; 6]; PATTERN_COUNT] {
    static SHIFTS: std::sync::OnceLock<[[u8; 6]; PATTERN_COUNT]> = std::sync::OnceLock::new();
    SHIFTS.get_or_init(|| {
        let mut shifts = [[0u8; 6]; PATTERN_COUNT];
        for (pattern, cells) in patterns().iter().enumerate() {
            for (cell, at) in cells.iter().enumerate() {
                shifts[pattern][cell] = 4 * at;
            }
        }
        shifts
    })
}

/// One table's index, without a network: the six tiles under the window, four
/// bits each, the first cell the high nibble.
fn slot(board: u64, pattern: usize) -> usize {
    let mut index = 0usize;
    for shift in shifts()[pattern] {
        index = index << 4 | ((board >> shift) & 15) as usize;
    }
    index
}

pub struct NtupleNetwork {
    tables: Vec<Vec<f32>>,
}

impl NtupleNetwork {
    /// Twelve tables of zeros: the starting network, 805 MB of it.
    pub fn new() -> Self {
        Self {
            tables: (0..PATTERN_COUNT).map(|_| vec![0.0f32; WIDTH]).collect(),
        }
    }

    pub fn from_tables(tables: Vec<Vec<f32>>) -> Result<Self, String> {
        if tables.len() != PATTERN_COUNT || tables.iter().any(|table| table.len() != WIDTH) {
            return Err(format!(
                "a network is {PATTERN_COUNT} tables of {WIDTH} weights"
            ));
        }
        Ok(Self { tables })
    }

    pub fn table(&self, pattern: usize) -> &[f32] {
        &self.tables[pattern]
    }

    /// One table's index: the six tiles under the window, four bits each, the
    /// first cell the high nibble.
    pub fn slot(&self, board: u64, pattern: usize) -> usize {
        slot(board, pattern)
    }

    /// The board's value: a sum, so a table is one lookup per window.
    pub fn value(&self, board: u64) -> f32 {
        let mut total = 0.0f32;
        for (pattern, table) in self.tables.iter().enumerate() {
            total += table[self.slot(board, pattern)];
        }
        total
    }

    /// Move every window's weight by the mean TD error of the batch.
    ///
    /// Boards in a batch share many windows, and a plain scatter-add would apply
    /// the step once per board, so a common window would jump by a hundred times
    /// the step size and the tables diverge.  Averaging the deltas keeps the step
    /// a step.
    pub fn learn(&mut self, boards: &[u64], deltas: &[f32]) {
        debug_assert_eq!(boards.len(), deltas.len());
        let mut sums: HashMap<usize, (f64, u32)> = HashMap::with_capacity(boards.len());
        for (pattern, table) in self.tables.iter_mut().enumerate() {
            sums.clear();
            for (&board, &delta) in boards.iter().zip(deltas) {
                let slot = slot(board, pattern);
                let entry = sums.entry(slot).or_insert((0.0, 0));
                entry.0 += f64::from(delta);
                entry.1 += 1;
            }
            for (slot, (sum, count)) in &sums {
                table[*slot] += (sum / f64::from(*count)) as f32;
            }
        }
    }

    /// The tables, zlib'd, next to a small JSON header — the format `learn.py`
    /// writes and reads.
    pub fn save(&self, path: &Path, level: u32) -> Result<(), String> {
        let mut raw = Vec::with_capacity(PATTERN_COUNT * WIDTH * 4);
        for table in &self.tables {
            for weight in table {
                raw.extend_from_slice(&weight.to_le_bytes());
            }
        }
        let mut encoder = ZlibEncoder::new(Vec::new(), Compression::new(level));
        encoder.write_all(&raw).map_err(|error| error.to_string())?;
        let packed = encoder.finish().map_err(|error| error.to_string())?;
        let staged = path.with_file_name(format!(
            "{}.tmp",
            path.file_name().unwrap_or_default().to_string_lossy()
        ));
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|error| error.to_string())?;
        }
        fs::write(&staged, packed).map_err(|error| error.to_string())?;
        fs::rename(&staged, path).map_err(|error| error.to_string())?;
        fs::write(path.with_extension("json"), header()).map_err(|error| error.to_string())?;
        Ok(())
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let packed = fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
        let mut raw = Vec::with_capacity(PATTERN_COUNT * WIDTH * 4);
        ZlibDecoder::new(&packed[..])
            .read_to_end(&mut raw)
            .map_err(|error| format!("{}: {error}", path.display()))?;
        if raw.len() != PATTERN_COUNT * WIDTH * 4 {
            return Err(format!("{} is not a weights file", path.display()));
        }
        let tables = (0..PATTERN_COUNT)
            .map(|pattern| {
                let start = pattern * WIDTH * 4;
                raw[start..start + WIDTH * 4]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|chunk| f32::from_le_bytes(*chunk))
                    .collect()
            })
            .collect();
        Ok(Self { tables })
    }
}

/// The move worth the most: its points plus its afterstate's value, a tie going
/// to the earlier direction in `learn.MOVES` order (left, right, up, down).
pub fn best(network: &NtupleNetwork, board: u64) -> Option<(u64, u64)> {
    let mut best: Option<(f32, u64, u64)> = None;
    for direction in [2usize, 3, 0, 1] {
        let slid = crate::board::execute(direction, board);
        if slid == board {
            continue;
        }
        let points = crate::board::move_gain(direction, board);
        let worth = points as f32 + network.value(slid);
        if best.is_none_or(|(known, _, _)| worth > known) {
            best = Some((worth, slid, points));
        }
    }
    best.map(|(_, after, points)| (after, points))
}

/// TDA-full: the average, over every tile the game can spawn, of the best reward
/// plus value of the afterstate the resulting position leads to.
pub fn target(network: &NtupleNetwork, board: u64) -> f32 {
    let empty = crate::board::count_empty(board) as usize;
    if empty == 0 {
        // A full board: no spawn, the next move is forced.
        return best(network, board)
            .map_or(0.0, |(after, points)| points as f32 + network.value(after));
    }
    let share = 1.0 / empty as f32;
    let mut total = 0.0;
    for cell in 0..crate::board::CELLS {
        if crate::board::rank(board, cell) != 0 {
            continue;
        }
        for (tile, chance) in [(1u64, 0.9f32), (2, 0.1)] {
            let spawned = board | tile << (4 * cell);
            let worth = best(network, spawned)
                .map_or(0.0, |(after, points)| points as f32 + network.value(after));
            total += chance * share * worth;
        }
    }
    total
}

impl Default for NtupleNetwork {
    fn default() -> Self {
        Self::new()
    }
}

/// The JSON sidecar `learn.py` writes beside the tables.
fn header() -> String {
    let patterns: Vec<String> = patterns()
        .iter()
        .map(|cells| {
            let cells: Vec<String> = cells
                .iter()
                .map(|cell| format!("[{}, {}]", cell / 4, cell % 4))
                .collect();
            format!("[{}]", cells.join(", "))
        })
        .collect();
    format!(
        "{{\"slots\": {SLOTS}, \"patterns\": [{}]}}",
        patterns.join(", ")
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::pack;

    #[test]
    fn the_windows_cover_every_2x3_and_3x2() {
        let patterns = patterns();
        assert_eq!(patterns.len(), PATTERN_COUNT);
        assert_eq!(patterns[0], [0, 1, 2, 4, 5, 6]);
        assert_eq!(patterns[6], [0, 1, 4, 5, 8, 9]);
        let mut cells: Vec<u8> = patterns.iter().flatten().copied().collect();
        cells.sort_unstable();
        cells.dedup();
        assert_eq!(cells.len(), 16, "every cell is in some window");
    }

    #[test]
    fn a_value_is_the_sum_of_its_windows() {
        let mut network = NtupleNetwork::new();
        let board = pack(&[2, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]).unwrap();
        assert_eq!(network.value(board), 0.0);
        // One weight per window, set to the window's own slot number.
        for (pattern, table) in network.tables.iter_mut().enumerate() {
            table[slot(board, pattern)] = pattern as f32;
        }
        assert_eq!(network.value(board), (0..12).sum::<i32>() as f32);
    }

    #[test]
    fn learning_averages_a_shared_window() {
        let mut network = NtupleNetwork::new();
        let board = pack(&[2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]).unwrap();
        network.learn(&[board, board], &[1.0, 3.0]);
        // Both boards hit the same window, so the step is the mean, not the sum.
        assert_eq!(network.value(board), 12.0 * 2.0);
    }
}
