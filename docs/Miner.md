# Miner Operations

## Prerequisites

- Bittensor wallet
- HuggingFace account; `tpn upload` asks for a write token if you are not logged in
- Benchmark service account with credits, an API key and a stored HuggingFace token

## Install CLI

Installs `uv` if not present, then installs the `tpn` CLI tool:

```bash
./install_cli.sh
```

Verify:
```bash
tpn --help
```

## Workflow

### 1. Register on subnet

```bash
tpn register --coldkey <coldkey> --hotkey default
```

### 2. List competitions

```bash
tpn competitions
tpn competitions --all   # include inactive
```

### 3. Upload model to HuggingFace

Uploads your `.gguf` file to a private HF repo and saves upload metadata locally
(repo, file, immutable revision, sha256).

Keep one `.gguf` per repo, or give each file a quantization tag in its name
(`…-IQ4_XS.gguf`, `…-IQ4_XS-mix.gguf`): the benchmark service refuses an untagged
file in a repo with several.

```bash
tpn upload ./my-model.gguf \
  --repo my-model-q4 \
  --coldkey <coldkey> \
  --competition <competition-id>
```

### 4. Run the benchmarks

You run your own benchmarks before submitting, and pay for them yourself.

First, set up the benchmark service: log in to its web GUI and add credits.
Then, on the Tokens page:

1. Create an API key. API keys can spend credits but cannot buy them, so top up
   in the GUI first.
2. Store a HuggingFace token that can read your repo. `tpn upload` creates a
   private repo, so the service needs this to benchmark it. A classic read token
   works; a fine-grained token must include the repo.
3. Copy the stored token's id from the token list. You pass this id, not the
   `hf_...` value.

```bash
export BENCHMARK_API_KEY=bapi_...
export BENCHMARK_HF_TOKEN_ID=<stored token id>

tpn benchmark --wallet <coldkey> --competition <competition-id>
```

This quotes everything the competition requires (every benchmark plus the
**KL check**), shows the total against your available credit and, once you
confirm, orders each run against exactly the repo, revision and `.gguf` file you
uploaded in step 3. Run ids are saved to your competition config as each one
succeeds, ready for `tpn submit`.

The quote table labels each run so you can see what you are paying for:

```
┏━━━━━━━┳━━━━━━━━━━━┳━━━━━━━┳━━━━━━━┓
┃ Run   ┃ Kind      ┃ Price ┃ Notes ┃
┡━━━━━━━╇━━━━━━━━━━━╇━━━━━━━╇━━━━━━━┩
│ mmlu  │ benchmark │ $3.20 │ —     │
│ gsm8k │ benchmark │ $3.20 │ —     │
│ kl    │ KL check  │ $5.16 │ —     │
└───────┴───────────┴───────┴───────┘

Total: $11.56  Available credit: $100.00
```

A run identical to one you already paid for (same model, benchmark and
settings) reuses that result for free; the quote marks it `cached result`.

The command returns as soon as each run has an id; it does not wait for the
benchmarks to finish.

| Flag | Effect |
|---|---|
| `--hf-token-id <id>` | Stored HF token the service reads your private repo with (`$BENCHMARK_HF_TOKEN_ID`) |
| `--only mmlu,gsm8k` | Run just these (`--only kl` runs the KL check alone) |
| `--rerun` | Re-run benchmarks that already have a saved run id |
| `--yes` | Skip the price confirmation prompt |
| `--force-price` | Order at the current price without quoting first |

If a quote fails with "…was not found on Hugging Face, or it is private", the
token id is missing or the token cannot read the repo.

Every benchmark runs with the competition's pinned Workbench preset version,
and only runs ordered with that preset id and version are accepted.
`tpn benchmark` always orders with it.

Re-running one benchmark is cheap: `tpn benchmark --only <name> --rerun`
replaces just that run id and leaves the others alone. Runs of the same model
from an earlier competition stay valid when it pins the same preset id and
version.

Every run must have **completed** before you submit: a run still in progress
gets the submission rejected. Check progress in the benchmark service GUI.

Driving the benchmark service directly is also fine: `tpn submit --runs`
accepts run ids from any source, as long as each benchmark run used the
competition's preset (`"preset": {"id": ..., "version": ...}` in the request)
and nothing that changes its settings, and the KL run is a `fidelity-v1`
comparison with `"reference": "transformers"` against the competition's
`model_repo` on its platform corpus (`kl_corpus_id`).

#### The KL check

Every competition has a **KL check**: one of your runs is a *comparison* rather
than a benchmark: it measures how far your quantization
moved the model's output distribution away from the competition's base model, on
a private corpus whose text is never published.

That divergence is priced as:

```
kl_norm = exp(−KL_p99)
```

A Q4_K_M typically lands around 0.146 nats at P99 → ×0.865. A Q2_K around
1.30 → ×0.27. In a `gpu_memory_ceiling` competition it multiplies your weakest
benchmark score; in a `memory_gated` competition it must reach the competition's
`min_kl_score`. Either way, a tiny model that drifts far from the base does not
win on size alone.

A missing or unverifiable KL run gets the submission rejected. `tpn benchmark`
includes the KL run by default and `tpn submit` asks for it if it is missing.

#### Memory

You do not report your model's memory usage. The benchmark service loads your
model in the KL run and reads llama.cpp's buffer sizes, and the validator scores
**weights + KV cache** on the GPU from that run. A competition with a memory cap
enforces it against that figure. The KV cache is set by the runner (context
length, f16), so only your weights change it.

The runner's compute buffer is left out: it is sized by the runner (batch ×
vocabulary logits), not by your quantization. Tensors llama.cpp keeps in host
RAM (such as Gemma's per-layer token embeddings) are not GPU weights and do not
count. A KL run without the weights/KV breakdown cannot be scored.

This is **GPU memory at full offload**, which is not the same quantity as a
host-RAM figure measured on CPU — don't carry a threshold over from one to the
other.

### 5. Submit

Signs your submission with your hotkey and sends it to the leader validator. The
competition must be live.

```bash
tpn submit --wallet <coldkey> --competition <competition-id> --hf-token hf_...
```

`tpn benchmark` already saved your run ids, so this normally needs no extra
input. To supply them yourself:

```bash
tpn submit -w <coldkey> -c <competition-id> \
  --runs '[{"b":"ifeval","r":"r1234"},{"b":"kl","r":"r1235"}]'
```

A run id is either the service's short id (`r1234`) or the full UUID.

**Private repo:** pass a HuggingFace **read** token with `--hf-token` (or set
`TPN_HF_TOKEN`). The leader uses it to check your file is readable and, if you
take the hill, to copy it into the TPN org. It is dropped as soon as your
submission is decided and never shown by the API. Never pass a write token.
A public repo needs no token.

The leader checks your hotkey is registered, the competition is live, every run
the competition needs is named and the file is readable, then queues the
submission. Evaluation happens in submission order: see
[Overview](Overview.md#what-happens-to-a-submission). You can have one pending
submission at a time, and the same file can only be submitted once per version.

Use `--dry-run` to inspect the payload without sending it.

### 6. Check status

```bash
tpn status --wallet <coldkey>
tpn status --wallet <coldkey> --competition <competition-id>
```

## Local state

The CLI stores per-wallet submission state in:

- Linux/macOS: `~/.tpn/<coldkey>/<hotkey>/<competition-id>.json`
- Windows: `%APPDATA%/tpn/<coldkey>/<hotkey>/<competition-id>.json`

Created on `register`. Each competition file holds the uploaded repo, filename, SHA256, benchmark run ids and your last submission id. Used by `benchmark`, `submit` and `status` to resume without re-entering data. Your HF token is never written there.

## Command reference

```
tpn register           Register hotkey on subnet
tpn collateral-status  Show locked miner collateral for a hotkey (optional)
tpn competitions       List competitions (--refresh/-r to bypass the 10 min cache)
tpn upload             Upload GGUF to HuggingFace
tpn benchmark          Run the competition's benchmarks + KL check (needs BENCHMARK_API_KEY)
tpn submit             Sign and send your submission to the leader
tpn status             Show your last submission's status
tpn version            Print CLI version
```

## Overriding defaults

For local development or non-standard setups, all commands accept these global flags before the subcommand:

| Flag | Default | Description |
|---|---|---|
| `--network` | `finney` | Chain endpoint |
| `--netuid` | `65` | Subnet UID |
| `--wallet-path` | `~/.bittensor/wallets` | Override wallet directory |
| `--leader-url` | `https://val0.trueperformancenetwork.com` | Override leader validator API (serves competition configs) |
| `--block-time` | `12.0` | Seconds per block, for time estimates (use `0.25` for localnet) |

`tpn benchmark` additionally takes `--billing-url` (`$BENCHMARK_BILLING_URL`,
default `https://bench.trueperformancenetwork.com/api/v1`), `--api-key`
(`$BENCHMARK_API_KEY`) and `--hf-token-id` (`$BENCHMARK_HF_TOKEN_ID`) after the
subcommand.

Example:
```bash
uv run --package cli tpn \
  --network ws://localhost:9946 \
  --netuid 2 \
  --block-time 0.25 \
  --leader-url http://localhost:9200 \
  --wallet-path ./wallets \
  submit -w charlie -c tpn-localnet
```
