# Rebuild the Rust extension into the venv after editing rust/, on Windows.
# One command, like the shell script: maturin knows the .pyd suffix and the venv.
uv run maturin develop --release @args
exit $LASTEXITCODE
