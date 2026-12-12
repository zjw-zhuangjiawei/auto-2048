#!/bin/sh
# Rebuild the Rust extension into the venv after editing rust/.  maturin knows
# the platform's extension suffix and where uv put the venv, so there is nothing
# to copy and no per-platform branch here; `uv sync` already builds it once.
exec uv run maturin develop --release "$@"
