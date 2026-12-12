//! The offline trainer: a batch of greedy games that share one network, each
//! move a TD(0) sample, the target the average over the tiles the game can spawn.
//!
//! `learn.py` is the reference for what the numbers mean; this is the same
//! arithmetic without numpy, so a step is one pass over the batch.

use std::path::Path;
use std::time::Instant;

use crate::board::{count_empty, rank, CELLS};
use crate::network::{best, target, NtupleNetwork};
use fastrand::Rng;

const DEFAULT_BATCH: usize = 1024;

pub struct Trainer {
    network: NtupleNetwork,
    batch: usize,
    boards: Vec<u64>,
    scores: Vec<u64>,
    games: u64,
    rng: Rng,
    afters: Vec<u64>,
    gains: Vec<u64>,
    live: Vec<usize>,
    stepped: Vec<u64>,
    deltas: Vec<f32>,
}

impl Trainer {
    pub fn new(network: NtupleNetwork, batch: Option<usize>, seed: u64) -> Result<Self, String> {
        let batch = batch.unwrap_or(DEFAULT_BATCH);
        if batch == 0 {
            return Err("batch must be at least 1".to_string());
        }
        let mut trainer = Self {
            network,
            batch,
            boards: vec![0; batch],
            scores: vec![0; batch],
            games: 0,
            rng: Rng::with_seed(seed),
            afters: vec![0; batch],
            gains: vec![0; batch],
            live: Vec::with_capacity(batch),
            stepped: Vec::with_capacity(batch),
            deltas: Vec::with_capacity(batch),
        };
        for index in 0..batch {
            trainer.start(index);
        }
        Ok(trainer)
    }

    pub fn network(&self) -> &NtupleNetwork {
        &self.network
    }

    pub fn games(&self) -> u64 {
        self.games
    }

    /// A fresh board: one to eight tiles, later stages too.
    fn start(&mut self, index: usize) {
        let mut board = 0;
        for _ in 0..self.rng.usize(..8) + 1 {
            board = self.spawn(board);
        }
        self.boards[index] = board;
        self.scores[index] = 0;
    }

    /// A tile in a random empty cell: a 2 nine times in ten, a 4 the rest.
    fn spawn(&mut self, board: u64) -> u64 {
        let empty = count_empty(board) as usize;
        if empty == 0 {
            return board;
        }
        let mut pick = self.rng.usize(..empty);
        let mut cell = 0;
        for index in 0..CELLS {
            if rank(board, index) == 0 {
                if pick == 0 {
                    cell = index;
                    break;
                }
                pick -= 1;
            }
        }
        let tile = if self.rng.usize(..10) == 0 { 2 } else { 1 };
        board | tile << (4 * cell)
    }

    /// One move for the whole batch; returns how many actions it was worth.
    pub fn step(&mut self, alpha: f32) -> usize {
        self.live.clear();
        for index in 0..self.batch {
            match best(&self.network, self.boards[index]) {
                Some((after, points)) => {
                    self.afters[index] = after;
                    self.gains[index] = points;
                    self.live.push(index);
                }
                None => {
                    // A game with no move left is over; a fresh one takes its place.
                    self.games += 1;
                    self.start(index);
                }
            }
        }

        self.stepped.clear();
        self.deltas.clear();
        for &index in &self.live {
            let after = self.afters[index];
            self.stepped.push(after);
            self.deltas
                .push(alpha * (target(&self.network, after) - self.network.value(after)));
        }
        self.network.learn(&self.stepped, &self.deltas);

        for at in 0..self.live.len() {
            let index = self.live[at];
            self.scores[index] += self.gains[index];
            self.boards[index] = self.spawn(self.afters[index]);
        }
        for index in 0..self.batch {
            if count_empty(self.boards[index]) == 0 {
                self.games += 1;
                self.start(index);
            }
        }
        self.live.len()
    }

    /// Mean score and biggest tile over greedy games, for the log.
    pub fn evaluate(&mut self, games: usize) -> (f64, u32) {
        let mut total = 0.0;
        let mut highest = 0;
        for _ in 0..games.max(1) {
            let mut board = 0;
            for _ in 0..self.rng.usize(..8) + 1 {
                board = self.spawn(board);
            }
            let mut score = 0u64;
            while let Some((after, points)) = best(&self.network, board) {
                score += points;
                board = self.spawn(after);
            }
            total += score as f64;
            for cell in 0..CELLS {
                highest = highest.max(rank(board, cell));
            }
        }
        (total / games.max(1) as f64, 1u32 << highest.max(1))
    }

    /// Train until `actions` moves have been learned from, reporting as it goes.
    pub fn run(
        &mut self,
        actions: u64,
        alpha: f32,
        report: u64,
        out: Option<&Path>,
        games: usize,
    ) -> u64 {
        let mut done = 0u64;
        let mut calls = 0u64;
        let started = Instant::now();
        while done < actions {
            done += self.step(alpha) as u64;
            if done >= (calls + 1) * report {
                calls += 1;
                let (score, tile) = self.evaluate(games);
                if let Some(path) = out {
                    if let Err(error) = self.network.save(path, 6) {
                        eprintln!("{error}");
                    }
                }
                println!(
                    "{done:>13} actions {:>7.0}/s greedy {score:.0} tile {tile} {} games",
                    done as f64 / started.elapsed().as_secs_f64(),
                    self.games
                );
            }
        }
        if let Some(path) = out {
            if let Err(error) = self.network.save(path, 6) {
                eprintln!("{error}");
            }
        }
        done
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::pack;

    fn trainer() -> Trainer {
        Trainer::new(NtupleNetwork::new(), Some(4), 7).unwrap()
    }

    #[test]
    fn a_game_starts_with_one_to_eight_tiles() {
        let trainer = trainer();
        for board in &trainer.boards {
            let tiles = 16 - count_empty(*board);
            assert!((1..=8).contains(&tiles), "{tiles} tiles");
        }
    }

    #[test]
    fn a_step_moves_every_board_and_learns_something() {
        let mut trainer = trainer();
        let before = trainer.boards.clone();
        assert_eq!(trainer.step(0.1), 4);
        assert_ne!(trainer.boards, before);
        assert!(trainer.network().value(before[0]).is_finite());
    }

    #[test]
    fn a_tie_goes_to_the_first_direction() {
        // Left and right both score the pair; `learn.MOVES` puts left first.
        let network = NtupleNetwork::new();
        let board = pack(&[2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]).unwrap();
        let (after, points) = best(&network, board).unwrap();
        assert_eq!(points, 4);
        assert_eq!(
            after,
            pack(&[4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]).unwrap()
        );
    }

    #[test]
    fn the_target_of_a_full_board_has_no_spawn() {
        // No empty cell, so the target is the best move's value, not an average.
        let network = NtupleNetwork::new();
        let full = pack(&[2, 4, 2, 4, 4, 2, 4, 2, 2, 4, 2, 4, 4, 2, 4, 2]).unwrap();
        assert_eq!(target(&network, full), 0.0, "no merge, no points, no value");
    }

    #[test]
    fn evaluating_returns_a_score_and_a_tile() {
        let mut trainer = trainer();
        let (score, tile) = trainer.evaluate(2);
        assert!(score > 0.0);
        assert!(tile >= 2);
    }
}
