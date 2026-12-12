//! The command line: `bench` plays games off-screen and prints the scores.

use std::path::PathBuf;
use std::process::ExitCode;
use std::thread;
use std::time::Instant;

use clap::{Args, Parser, Subcommand, ValueEnum};

use auto_2048_rust::game::Game;
use auto_2048_rust::network::NtupleNetwork;
use auto_2048_rust::search::{expectimax, nneonneo, ntuple, Chooser};
use auto_2048_rust::train::Trainer;
use fastrand::Rng;

/// Fast 2048 searches, played off-screen.
#[derive(Parser)]
#[command(name = "auto-2048-rs", version, about)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Play games off-screen and print what the solver scored.
    Bench(Bench),
    /// Train an N-tuple network by greedy self-play.
    Train(Train),
}

#[derive(Clone, Args)]
struct Train {
    /// How many moves to learn from.
    #[arg(long, default_value_t = 100_000_000)]
    actions: u64,
    /// The learning rate.
    #[arg(long, default_value_t = 0.1)]
    alpha: f32,
    /// Games trained together, one step per game.
    #[arg(long, default_value_t = 1024)]
    batch: usize,
    /// Report, and save, every this many actions.
    #[arg(long, default_value_t = 5_000_000)]
    report: u64,
    /// Where the weights land.
    #[arg(long)]
    out: Option<PathBuf>,
    /// Start from these weights.
    #[arg(long)]
    resume: Option<PathBuf>,
    /// Greedy games behind each report.
    #[arg(long, default_value_t = 3)]
    games: usize,
    /// Seed for the spawns.
    #[arg(long, default_value_t = 0)]
    seed: u64,
}

#[derive(Clone, Copy, ValueEnum)]
enum Solver {
    /// nneonneo's bitboard search: deepest in the same second.
    Nneonneo,
    /// The hand-written search, the one the phone plays by default.
    Expectimax,
    /// Expectimax scored by a trained N-tuple network.
    Ntuple,
}

#[derive(Clone, Args)]
struct Bench {
    /// Which search to drive.
    #[arg(long, value_enum, default_value_t = Solver::Nneonneo)]
    solver: Solver,
    /// How many games to play.
    #[arg(long, default_value_t = 20)]
    games: usize,
    /// Threads to play them on, one per core by default.
    #[arg(long)]
    jobs: Option<usize>,
    /// Search depth.
    #[arg(long)]
    depth: Option<u8>,
    /// Node budget, for `expectimax` and `ntuple`.
    #[arg(long)]
    nodes: Option<u32>,
    /// The weights `ntuple` plays with.
    #[arg(long)]
    weights: Option<PathBuf>,
    /// Seed for the spawns.
    #[arg(long, default_value_t = 0)]
    seed: u64,
}

fn main() -> ExitCode {
    match Cli::parse().command {
        Command::Bench(bench) => finish(run(bench)),
        Command::Train(train) => finish(train_command(train)),
    }
}

fn finish(result: Result<(), String>) -> ExitCode {
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("{message}");
            ExitCode::from(1)
        }
    }
}

fn train_command(plan: Train) -> Result<(), String> {
    if plan.actions == 0 {
        return Err("--actions must be at least 1".to_string());
    }
    if plan.report == 0 {
        return Err("--report must be at least 1".to_string());
    }
    let network = match &plan.resume {
        Some(path) => NtupleNetwork::load(path)?,
        None => NtupleNetwork::new(),
    };
    let mut trainer = Trainer::new(network, Some(plan.batch), plan.seed)?;
    trainer.run(
        plan.actions,
        plan.alpha,
        plan.report,
        plan.out.as_deref(),
        plan.games,
    );
    Ok(())
}

fn run(plan: Bench) -> Result<(), String> {
    if plan.games == 0 {
        return Err("--games must be at least 1".to_string());
    }
    let jobs = match plan.jobs {
        Some(jobs) => jobs,
        None => thread::available_parallelism().map_or(1, |cores| cores.get()),
    };
    // The network is 805 MB; one copy, one thread, rather than one per core.
    let jobs = if matches!(plan.solver, Solver::Ntuple) {
        1
    } else {
        jobs
    };
    let name = match plan.solver {
        Solver::Nneonneo => "nneonneo",
        Solver::Expectimax => "expectimax",
        Solver::Ntuple => "ntuple",
    };
    let (games, seed) = (plan.games, plan.seed);
    let start = Instant::now();
    let mut handles = Vec::with_capacity(jobs);
    for job in 0..jobs {
        let plan = plan.clone();
        handles.push(thread::spawn(move || {
            let mut solver = solver(&plan)?;
            let mut played = Vec::new();
            for index in (job..games).step_by(jobs) {
                played.push(play(&mut *solver, seed.wrapping_add(index as u64)));
            }
            Ok::<_, String>(played)
        }));
    }
    let mut results = Vec::with_capacity(games);
    for handle in handles {
        results.extend(handle.join().map_err(|_| "a bench thread panicked")??);
    }
    let seconds = start.elapsed().as_secs_f64();
    let mut scores: Vec<u64> = results.iter().map(|(score, _)| *score).collect();
    scores.sort_unstable();
    let mean = scores.iter().sum::<u64>() as f64 / scores.len() as f64;
    let median = match scores.len() % 2 {
        0 => (scores[scores.len() / 2 - 1] + scores[scores.len() / 2]) as f64 / 2.0,
        _ => scores[scores.len() / 2] as f64,
    };
    let best = results.iter().map(|(_, best)| *best).max().unwrap_or(0);
    let reached = results.iter().filter(|(_, best)| *best >= 2048).count();
    println!(
        "{name}  {} games  median {}  mean {}  best {best}  2048 {reached}/{}  {:.1}s/game",
        results.len(),
        commas(median as u64),
        commas(mean as u64),
        results.len(),
        seconds / results.len() as f64,
    );
    Ok(())
}

fn solver(plan: &Bench) -> Result<Box<dyn Chooser + Send>, String> {
    match plan.solver {
        Solver::Nneonneo => Ok(Box::new(nneonneo::Nneonneo::new(plan.depth)?)),
        Solver::Expectimax => Ok(Box::new(expectimax::Expectimax::new(
            plan.depth, plan.nodes,
        )?)),
        Solver::Ntuple => {
            let path = plan
                .weights
                .as_deref()
                .ok_or("--weights is needed for ntuple")?;
            Ok(Box::new(ntuple::Ntuple::load(
                path, plan.depth, plan.nodes,
            )?))
        }
    }
}

/// One game to the end, or until the solver has nothing to play.
fn play(solver: &mut dyn Chooser, seed: u64) -> (u64, u32) {
    let mut rng = Rng::with_seed(seed);
    let mut game = Game::new(&mut rng);
    while !game.over() {
        match solver.choose(game.board) {
            Some(direction) if game.step(direction, &mut rng) => {}
            _ => break,
        }
    }
    (game.score, game.best())
}

/// A number with thousands separators, as the Python bench prints them.
fn commas(number: u64) -> String {
    let digits = number.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (index, digit) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index).is_multiple_of(3) {
            out.push(',');
        }
        out.push(digit);
    }
    out
}
