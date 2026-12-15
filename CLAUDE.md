# gramscii-network

The computers of a private network pool their local models: each runs `agent.py`, which measures the device, reads
the others, computes the same plan as every other device (`placement.py`) and serves through llama-server.
README.md is the full description of the behaviour; keep it the truth.

## Rules

- **English everywhere in the repository**: code, comments, README, commit messages, release notes.
- **The README follows every change of behaviour**, in its own plain style: what a device does, with figures where
  they were measured. Its test list (Development) names what each new test covers; its code table names every file.
- **A version is in four places**: `pyproject.toml`, `web/Cargo.toml`, `web/Cargo.lock` (the
  `gramscii-network-web` entry) and README.md (the version line and the install URL); `uv lock` updates `uv.lock`.
- **`PROTOCOL` in `peers.py` goes up** whenever the state a device gives, a catalogue entry's rules or the plan
  change: devices of different protocols do not believe each other. Bump the minor version with it.
- **Everything from another device is checked before use** (`peers.checked`, `catalogue.imported`,
  `manifest.verified`); a refusal reaches the log only through `reports.Once`, never as a traceback. Every
  `web.Application` takes the `reports.contained` middleware.
- **Never `monkeypatch` `time.monotonic` through a module** (`backend.time` is the `time` module): it stops
  asyncio's clock and the suite hangs. Change the state being timed instead.

## Checks before calling a change done

```bash
uv run pytest -q                 # ~85 s; real agents on loopback, a stand-in llama-server (tests/conftest.py)
uvx ruff check src tests && uvx ruff format --check src tests
cd web && cargo test             # the phone's pairing against the values the Python tests hold
```

The stand-in llama-server has no context and no memory: a change about slots, context or loading is also tried
against the real `llama-server` on the PATH, on a small GGUF, before release.

## Release

`web/build.sh` (needs `~/.rustup/toolchains/stable-aarch64-apple-darwin/bin` and `~/.cargo/bin` on the PATH), then
`uv build`, a commit titled `Gramscii Network X.Y.Z: <what changed>`, the tag `vX.Y.Z`, push, and
`gh release create vX.Y.Z dist/gramscii_network-X.Y.Z*` with notes in the README's style, ending with the install
line.
