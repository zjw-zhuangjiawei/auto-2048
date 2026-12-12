//! Fast 2048 searches, in Rust.
//!
//! `board` is the 64-bit board and its move tables; `search` holds the two
//! expectimax implementations; `game` plays a headless game for the `bench`
//! command; `pyext` is the `_rust` extension the Python side imports, built by
//! maturin with `--features python`.
//!
//! ```text
//! cargo run --release -- bench --solver nneonneo --games 20 --jobs 8
//! ```

pub mod board;
pub mod game;
pub mod network;
pub mod search;
pub mod train;

#[cfg(feature = "python")]
mod pyext;
