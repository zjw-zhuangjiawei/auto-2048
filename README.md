# auto-2048

[![CI](https://img.shields.io/github/actions/workflow/status/zjw-zhuangjiawei/auto-2048/ci.yml?style=flat-square&branch=main)](https://github.com/zjw-zhuangjiawei/auto-2048/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.14-blue?style=flat-square)](pyproject.toml)
[![License](https://img.shields.io/badge/license-MIT-green?style=flat-square)](LICENSE)
[![Textual](https://img.shields.io/badge/TUI-Textual-5e5ce6?style=flat-square)](https://textual.textualize.io/)
[![uv](https://img.shields.io/badge/managed%20by-uv-de5fe9?style=flat-square)](https://docs.astral.sh/uv/)

A terminal app that plays 2048 on your Android phone.

![A game played to 2048, the ten seconds before the tile appears and the five after](assets/2048.gif)

```
uv run auto-2048
```

The board is drawn as a grid on the left, with the score, the move count, the
spawn counts and the moves-per-minute on the right above a log of one move per
line (`431 ← +32 score 7292 max 512`).

## Install

- `adb` on `PATH` and a phone with the game installed — built for
  `com.Apinsky.Lite2048` 1.1.02 on Android 17 — reachable over USB or wireless
  debugging.
- Python 3.14 and [`uv`](https://docs.astral.sh/uv/).
- A Rust toolchain, because `uv sync` builds the search extension.

```
git clone <this repo> && cd auto-2048
uv sync
uv run auto-2048
```

Wheels for Linux, macOS and Windows are attached to the releases, so an
installed copy needs no toolchain.

The device has to be awake and unlocked: the board is read from the same screen
you see. The first run asks which device to drive (`d` changes it later, and a
network device can be paired from there).

## Keys

| key | |
| --- | --- |
| `space` | pause or resume |
| `s` | swap the solver |
| `d` | pick or connect a device |
| `w` | download the published weights |
| `r` | read the board again |
| `t` | settings: swipe ms, settle ms, search depth, node budget |
| `y` | start a new game |
| `q` | quit |

If a frame cannot be read, the loop stops with `● cannot read the board` and
waits for `r` instead of swiping on a stale guess.

## Solvers

`expectimax` — the default — searches ahead with a hand-written evaluation. The
search is the Rust port of `solver.Expectimax`, which stays in Python as the
reference: same budget, leaf and tie-break, a millisecond a move instead of two
hundred.

`ntuple` runs the same search with a trained N-tuple network scoring the leaves,
and it keeps learning from the moves it plays: every move is one training
sample, and the weights are saved as it goes, so it gets a little better each
game. It is only offered once there are weights to load. Press `w` to fetch the
newest pretrained network into `~/.local/share/auto-2048/weights.bin` (the
platform's data directory elsewhere) and `ntuple` appears. `s` swaps between the
solvers.

The network, its search and its trainer are Rust — Python has no copy of the
network, only the release that ships it. To train your own:

```
cargo run --release --manifest-path rust/Cargo.toml -- train \
    --actions 100000000 --batch 1024 --out ~/.local/share/auto-2048/weights.bin
```

which writes the same file; `--resume PATH` continues from weights you already
have, and `--report N` says how often to score and save.

Weights ship as `weights-<date>` releases with a `.sha256`; `w` fetches the
newest one.

`nneonneo` — [his bitboard search](https://github.com/nneonneo/2048-ai), ported
to Rust — goes deeper than `ntuple` in the same second: a board is
64 bits, a slide is four table lookups, and the leaves are scored by his
four-rows-plus-four-columns evaluation. `uv sync` builds it; after editing
`rust/`, rebuild it in place with

```
./scripts/build-rust.sh        # Windows: .\scripts\build-rust.ps1
```

Both are `uv run maturin develop --release` in a trench coat.

and `nneonneo` appears in `s`.

## Measuring a solver

A phone game takes minutes and tuning wants hundreds, so the game also runs in
memory, with the same rules and the same solvers — all of it in Rust:

```
cargo run --release --manifest-path rust/Cargo.toml -- bench --solver nneonneo --games 20
```

It plays the games in parallel and prints the median and mean score, the best
tile, how often it reached 2048, and the seconds a game took. `--depth` and
`--nodes` override the solver's own budget, which is what a tuning run varies;
`--solver ntuple --weights PATH` scores a trained network, one thread, because
the network is 805 MB.

## Settings

The app remembers the solver, the swipe and settle times, the weights URL and,
per solver, the search depth and node budget. They live where the platform keeps
per-user configuration:

| Platform | Path |
| --- | --- |
| Linux | `~/.config/auto-2048/config.toml` |
| macOS | `~/Library/Application Support/auto-2048/config.toml` |
| Windows | `%APPDATA%\auto-2048\config.toml` |

The path can be moved with `--config PATH` or `$AUTO_2048_CONFIG`:

```
uv run auto-2048 --config /tmp/phone.toml
```

`weights_url` pins `w` to one file instead of the newest release — paste a
release asset URL to reproduce an older network.

```toml
solver = "expectimax"
swipe_ms = 120
settle_ms = 120

[search.expectimax]
depth = 8
nodes = 2000

[search.ntuple]
depth = 8
nodes = 2000
```

The file is written when a setting changes, not on exit, and a missing or broken
file is just the defaults. It holds choices only: the device is picked each run
(the app drives the only attached one, and asks when there are several).

## Logging

Nothing is printed to the terminal — the app owns it — so everything goes to a
log file in the platform's cache directory: `~/.cache/auto-2048/auto-2048.log` on
Linux, `~/Library/Caches/auto-2048/` on macOS, `%LOCALAPPDATA%\auto-2048\` on
Windows. A training run prints its progress to the terminal instead, so the two
can run at the same time.

`AUTO_2048_LOG` picks the level (`trace`, `debug`, `info`, `warn`, `error`;
default `info`) and `AUTO_2048_LOG_FILE` moves the file:

```
AUTO_2048_LOG=debug uv run auto-2048
```

`debug` records what each turn cost — `screenshot 1216x2640 in 260 ms`,
`board read in 11 ms`, `ntuple: left after 8 plies, 1998 of 2000 nodes, 340 ms`
— which is where to look when a move feels slow. The Rust searches do not log.

## If it does not work

- **`no device`** — `adb devices` should list the phone; over the network, pair
  it first (the `d` screen takes `host:port` and an optional pairing code).
- **`cannot read the board`** — the phone is locked, asleep, or showing something
  else. Wake it, bring the game to the front, press `r`.
- **The board is read but the score looks wrong** — the score is the sum of the
  merges the moves produce; a broken read makes it re-read the screen instead.
  A log at `debug` says which turn disagreed.
