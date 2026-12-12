//! A headless game of 2048: the same rules the phone plays, no screen.

use crate::board::{count_empty, execute, move_gain, rank, CELLS};
use fastrand::Rng;

pub struct Game {
    pub board: u64,
    pub score: u64,
    pub moves: u64,
}

impl Game {
    /// A new game, which starts with two tiles.
    pub fn new(rng: &mut Rng) -> Self {
        let mut game = Self {
            board: 0,
            score: 0,
            moves: 0,
        };
        game.spawn(rng);
        game.spawn(rng);
        game
    }

    /// Put a 2 (nine times in ten) or a 4 on an empty cell.
    pub fn spawn(&mut self, rng: &mut Rng) {
        let open = count_empty(self.board);
        if open == 0 {
            return;
        }
        let mut cell = rng.usize(..open as usize);
        for index in 0..CELLS {
            if rank(self.board, index) != 0 {
                continue;
            }
            if cell == 0 {
                let tile = if rng.usize(..10) == 0 { 2u64 } else { 1 };
                self.board |= tile << (4 * index);
                return;
            }
            cell -= 1;
        }
    }

    /// Slide, take the points, and let the game spawn if the board moved.
    pub fn step(&mut self, direction: usize, rng: &mut Rng) -> bool {
        let after = execute(direction, self.board);
        if after == self.board {
            return false;
        }
        self.score += move_gain(direction, self.board);
        self.board = after;
        self.moves += 1;
        self.spawn(rng);
        true
    }

    pub fn over(&self) -> bool {
        (0..4).all(|direction| execute(direction, self.board) == self.board)
    }

    /// The biggest tile, as a value rather than a log2 rank.
    pub fn best(&self) -> u32 {
        1u32 << crate::board::max_rank(self.board)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::{pack, tile_sum, unpack};

    #[test]
    fn tile_sum_counts_the_tiles() {
        let board = pack(&[2, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]).unwrap();
        assert_eq!(tile_sum(board), 6);
        let merged = pack(&[4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]).unwrap();
        assert_eq!(tile_sum(merged), 4);
    }

    #[test]
    fn a_slide_scores_what_it_merges() {
        let board = pack(&[2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]).unwrap();
        let mut game = Game {
            board,
            score: 0,
            moves: 0,
        };
        let mut rng = Rng::with_seed(0);
        assert!(game.step(2, &mut rng));
        assert_eq!(game.score, 4);
        assert_eq!(unpack(game.board)[0], 4);
        assert_eq!(
            unpack(game.board)[1..]
                .iter()
                .filter(|tile| **tile != 0)
                .count(),
            1
        );
    }
}
