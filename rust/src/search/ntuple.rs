//! Expectimax whose leaves are an N-tuple network: the deepest search of the
//! three, because a leaf is twelve lookups rather than a board scan.
//!
//! It also learns: every move the game really makes is one TD(0) sample, taken
//! against the board the game actually spawned, and the weights are saved every
//! few hundred moves.

use std::path::{Path, PathBuf};

use crate::board::execute;
use crate::network::{target, NtupleNetwork};
use crate::search::expectimax::{Search, ORDER};
use crate::search::{Chooser, Leaf};

const DEFAULT_DEPTH: u8 = 8;
const DEFAULT_NODES: u32 = 2_000;
/// A tenth of the offline trainer's rate: one sample per move cannot be
/// averaged over, and a bad step would be visible at once.
const ALPHA: f32 = 0.01;
const SAVE_EVERY: u64 = 200;

impl Leaf for NtupleNetwork {
    fn value(&self, board: u64) -> f64 {
        f64::from(NtupleNetwork::value(self, board))
    }
}

pub struct Ntuple {
    network: NtupleNetwork,
    path: PathBuf,
    learned: u64,
    depth: u8,
    nodes: u32,
}

impl Ntuple {
    /// A search over the weights in `weights`, the file `learn.py` writes.
    pub fn load(weights: &Path, depth: Option<u8>, nodes: Option<u32>) -> Result<Self, String> {
        Self::from_network(
            NtupleNetwork::load(weights)?,
            weights.to_path_buf(),
            depth,
            nodes,
        )
    }

    pub fn from_network(
        network: NtupleNetwork,
        path: PathBuf,
        depth: Option<u8>,
        nodes: Option<u32>,
    ) -> Result<Self, String> {
        let depth = depth.unwrap_or(DEFAULT_DEPTH);
        let nodes = nodes.unwrap_or(DEFAULT_NODES);
        if depth == 0 {
            return Err("depth must be >= 1".to_string());
        }
        if nodes == 0 {
            return Err("nodes must be >= 1".to_string());
        }
        Ok(Self {
            network,
            path,
            learned: 0,
            depth,
            nodes,
        })
    }

    pub fn network(&self) -> &NtupleNetwork {
        &self.network
    }

    pub fn learned(&self) -> u64 {
        self.learned
    }

    /// The afterstate's value: the twelve windows' weights, summed.
    pub fn value(&self, board: u64) -> f32 {
        self.network.value(board)
    }

    /// The deepest move the budget buys, searching one whole ply at a time.
    pub fn choose(&mut self, board: u64) -> Option<usize> {
        let (depth, nodes) = (self.depth, self.nodes);
        let mut search = Search {
            leaf: &self.network,
            left: i64::from(nodes),
            table: std::collections::HashMap::new(),
        };
        let mut choice = None;
        for ply in 1..=depth {
            match search.root(board, ply) {
                Ok(direction) => choice = Some(direction),
                Err(_) => break,
            }
        }
        choice.or_else(|| {
            ORDER
                .into_iter()
                .find(|direction| execute(*direction, board) != board)
        })
    }

    /// One real move: the afterstate we chose, and the board it led to.
    pub fn observe(&mut self, after: u64, seen: u64) {
        let delta = ALPHA * (target(&self.network, seen) - self.network.value(after));
        self.network.learn(&[after], &[delta]);
        self.learned += 1;
        if self.learned.is_multiple_of(SAVE_EVERY) {
            let _ = self.save();
        }
    }

    /// Write the weights now, so a crash costs at most `SAVE_EVERY` moves.
    pub fn save(&self) -> Result<(), String> {
        self.network.save(&self.path, 1)
    }
}

impl Chooser for Ntuple {
    fn choose(&mut self, board: u64) -> Option<usize> {
        Ntuple::choose(self, board)
    }
}
