//! The searches.  Each is a plain Rust type; `pyext` wraps them for Python.

pub mod expectimax;
pub mod nneonneo;
pub mod ntuple;

use crate::board::execute;

/// What a search reads at the bottom of its tree: a board's worth, in points.
///
/// A type parameter rather than a trait object: the leaf is the innermost call
/// and the compiler inlines it there.
pub trait Leaf {
    fn value(&self, board: u64) -> f64;
}

/// What a search has to answer: the best direction, or none when stuck.
pub trait Chooser {
    fn choose(&mut self, board: u64) -> Option<usize>;
}

/// Whether a board can move at all.
pub fn can_move(board: u64) -> bool {
    (0..4).any(|direction| execute(direction, board) != board)
}
