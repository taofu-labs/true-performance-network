# Running a Validator

## Prerequisites

- Linux host with sudo access
- `git`, `curl`, build tools, Python 3.12, Node/npm, `uv`, PM2, and `btcli`
- Bittensor wallet present on the host, normally under `~/.bittensor/wallets`
- Validator hotkey registered on the TPN subnet (see `btcli subnets register`)
- Only the primary scoring validator should use `VALIDATOR_MODE=leader`
- Every additional validator should use `VALIDATOR_MODE=follower`

## Follower hardware

Follower validators do not download models or benchmark submissions. They read
the live competitions' kings from the primary validator and set weights on chain.

Minimum:

- 2 vCPU
- 4 GB RAM
- 20-40 GB disk
- Stable outbound network

Comfortable:

- 4 vCPU
- 8 GB RAM
- 50+ GB disk

No GPU is required, and Docker is not required in either mode: miners run
their own benchmarks on the benchmark service, and the validator only verifies
the resulting run ids.

## Install dependencies

Ubuntu/Debian follower example:

```bash
sudo apt-get update
sudo apt-get install -y \
  git curl ca-certificates build-essential pkg-config libssl-dev \
  python3 python3-dev python3-venv python3-pip \
  nodejs npm

curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

uv python install 3.12
sudo npm install -g pm2
sudo env PATH="$PATH:/usr/bin:/usr/local/bin:/bin" pm2 startup systemd -u "$USER" --hp "$HOME"
```

Install `btcli` if it is not already on `PATH`:

```bash
mkdir -p "$HOME/.local/bin"
python3 -m venv "$HOME/.local/share/truepn/bittensor-venv"
"$HOME/.local/share/truepn/bittensor-venv/bin/python" -m pip install --upgrade pip wheel setuptools
"$HOME/.local/share/truepn/bittensor-venv/bin/python" -m pip install --upgrade bittensor bittensor-cli
ln -sf "$HOME/.local/share/truepn/bittensor-venv/bin/btcli" "$HOME/.local/bin/btcli"
```

## Prepare repo

Clone the repo, then sync the workspace:

```bash
git clone https://github.com/taofu-labs/true-performance-network.git
cd true-performance-network
uv sync
```

Create the validator env file:

```bash
cp .env.example .env
```

For a normal follower validator on mainnet, set:

```dotenv
VALIDATOR_MODE=follower
LEADER_VALIDATOR_URL=https://val0.trueperformancenetwork.com
NETWORK=finney
NETUID=65
WALLET_COLDKEY=<coldkey>
WALLET_HOTKEY=<hotkey>
```

For a testnet follower, use:

```dotenv
VALIDATOR_MODE=follower
LEADER_VALIDATOR_URL=https://tval0.trueperformancenetwork.com
NETWORK=test
NETUID=533
WALLET_COLDKEY=<coldkey>
WALLET_HOTKEY=<hotkey>
```

If your wallet directory is not the Bittensor default, also set:

```dotenv
WALLET_PATH=/path/to/wallets
```

Do not set `VALIDATOR_MODE=leader` unless you are operating the primary scoring
validator. Running multiple leaders can produce conflicting kings.

## Optional env vars

| Variable | Default | Description |
|---|---|---|
| `NETWORK` | `finney` | Chain endpoint or `ws://...` |
| `NETUID` | `0` | Subnet UID: `65` on mainnet, `533` on testnet. Always set it |
| `WALLET_PATH` | (bittensor default) | Override wallet directory |
| `LAUNCH_HEALTH` | `False` | Set `True` to enable health endpoint on port 9100 |
| `BENCHMARK_BACKEND` | `mock` | `http` for real coordinator calls; `mock` for offline runs |
| `COORDINATOR_BASE_URL` | `https://bench.trueperformancenetwork.com/api/coordinator` | Benchmark coordinator API. The `/api/coordinator` suffix is required — the bare host serves the Workbench frontend, whose SPA catch-all answers every API path with HTML and a 404 |
| `COORDINATOR_API_KEY` | (unset) | Required when `BENCHMARK_BACKEND=http`. Needs ADMIN scope; a billing token (`bapi_…`) is rejected by design |
| `LEADER_API_HOST`, `VALIDATOR_HEALTH_HOST` | `127.0.0.1` | Listen address. Keep loopback behind a local TLS proxy; `0.0.0.0` only if the proxy is elsewhere |
| `SUBMIT_RATE_PER_MINUTE` | `5` | Leader only. Signed submissions per hotkey per minute (per-IP limits go in the proxy) |
| `HF_KING_ORG`, `HF_KING_TOKEN` | (unset) | Leader only. HF org new kings are copied into, and a token with write access to it. Set both or neither; unset = no copies |

### Coordinator token scope (leader only)

Miners run their own benchmarks and submit the resulting run ids to the leader.
The leader reads those runs back to check each one actually benchmarked the
model the miner submitted — same repo, same revision, same file.

The coordinator only lets a run be read by the token that created it or by an
**admin**-scoped token, so on the leader `COORDINATOR_API_KEY` must carry
`admin` scope. Admin scope is service-wide — it can also cancel and retry any
user's runs — so treat this key as a privileged credential.

### King copies (leader only)

When a submission takes the hill, the leader downloads its `.gguf` once and
copies it, with a model card, into `HF_KING_ORG` as a private repo named
`<competition>-v<version>-w<n>`, the version's n-th winner. It is made public after the
competition's `king_private_blocks`. This needs disk for one model at a time and
the bandwidth to move it twice.

The model card comes from the coordinator's `POST /admin/model-cards`, built from the
king's verified runs and published (its chart images become public on the
benchmark service right away). If that call fails, the copy gets a plain card with
the scores instead; the copy itself never fails over its card.

Followers never call the coordinator or HuggingFace; they read the live kings
from the leader's `GET /v1/follower/kings`. See `src/validator/README.md` for
the API and primary-validator settings.

## Running

**Production (pm2, with autoupdate):**

```bash
./scripts/start_autoupdater_pm2.sh
pm2 save
```

Starts the validator as a pm2 daemon. Checks for updates every 15 minutes, restarts automatically on new releases.

Pass extra args after `--`:
```bash
./scripts/start_autoupdater_pm2.sh -- --no_autoupdate
./scripts/start_autoupdater_pm2.sh -- --clean
```

## Health endpoint

When `LAUNCH_HEALTH=True`, the validator exposes:

```
GET http://127.0.0.1:9100/health
```

Returns `{"status": "healthy", "timestamp": ...}`. Host and port: `VALIDATOR_HEALTH_HOST`, `VALIDATOR_HEALTH_PORT`.

## Local state

The validator stores persistent state in:

- Linux/macOS: `~/.tpn/validator-storage/`
- Windows: `%APPDATA%/tpn/validator-storage/`

On the primary validator this is the competitions, submissions, run
verifications and king history. A database from the commit/reveal era is moved
aside to `validator.v1.db` on first start. Wipe with the `--clean` flag on startup.

## pm2 management

```bash
pm2 status
pm2 logs tpn_validator
pm2 stop tpn_validator
pm2 restart tpn_validator
pm2 delete tpn_validator
```