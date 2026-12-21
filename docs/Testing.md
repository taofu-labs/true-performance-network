# Testing

## Fast unit suite

```bash
uv sync
uv run python -m pytest
```

(Use `python -m pytest`, not bare `pytest` — on machines with a pyenv/global
`pytest` shim on `PATH`, `uv run pytest` can resolve that shim instead of the
workspace `.venv`'s pytest.)

Everything under `*/tests/` runs against mocks/fakes — no network, no chain,
no Docker. Bittensor is faked at the `common.chain` seam (`get_subtensor`,
`get_wallet`, etc.) or via constructor injection on `Validator`
(`subtensor=`, `metagraph=`, `wallet=`). The benchmark coordinator is a
scripted fake in each test file.

## End-to-end competition flow

`src/validator/tests/test_e2e_flow.py` drives one competition through the real
leader API and evaluation loop, with only the chain and the benchmark
coordinator faked. It needs no Docker, no network and no GPU, and runs in the
default suite.

```bash
uv run python -m pytest src/validator/tests/test_e2e_flow.py -v
```

Covered: an admin creates the competition and sets a seed king (weights burn);
two signed submissions, one taking the hill and one short of the required
improvement (weights go to the king); a new version closing the old one and
starting an empty hill that the next submission takes.

## Real chain integration (manual)

The localnet setup in `docker/localnet/` + `scripts/setup-localnet.sh` +
`scripts/dev.sh` (see `docs/Contributor.md`) is the way to exercise real
chain behavior end to end — registration, signed submissions, weight-setting — against a
fast-runtime subtensor. This is not wired into the default pytest suite;
run it manually when you need to validate real chain interaction, not as
part of routine test runs.

### Mocked benchmark runs on localnet

Miners own their run ids in the live flow — the validator only polls them — so
`MockCoordinator` (the default `BENCHMARK_BACKEND=mock`) serves only the runs
you give it and reports any other id as `unknown run_id`. To drive a full localnet competition with benchmarks mocked
and everything else real, pre-register the ids in a JSON file and point
`MOCK_RUNS_FILE` at it:

```json
{
  "r1001": {
    "repo": "owner/model-GGUF",
    "revision": "<immutable commit sha>",
    "file": "model-q4.gguf",
    "file_sha256": "<64 hex>",
    "benchmark": "mmlu",
    "score": 0.82,
    "measured_memory_bytes": 512000000
  }
}
```

```bash
MOCK_RUNS_FILE=./mock_runs.json TPN_DOTENV_PATH=.env.localnet \
  uv run --package validator python src/validator/main.py
```

Optional per run: `"status": "running"` (never completes, for the unfinished-run
rejection) and `comparison`, `base_repo`, `dataset` (passed through as a KL
comparison run reports them).

`repo`, `revision` and `file` must match what the miner submits, or the run is
rejected exactly as a real mismatch would be. An id absent from the file still
fails, so verification is never weakened. Only `MockCoordinator` reads this —
`BENCHMARK_BACKEND=http` ignores it.

## Coordinator payload shapes

The validator reads benchmark scores, the KL divergence and the measured GPU
memory out of coordinator `/status` bodies, so the parser is pinned against a
real captured payload in `src/validator/tests/fixtures/comparison_status.json`
rather than a hand-written shape. That capture predates the server's `vram`
block, so the memory parsing is covered by a clearly-labelled synthetic case
(`test_parses_the_vram_block_a_comparison_reports`) built from the server's
own projection code. Re-capture the fixture from a current run when
convenient, and the synthetic case can go.
