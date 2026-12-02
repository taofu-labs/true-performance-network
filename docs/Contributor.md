# Contributor Guide

## Prerequisites

- Python 3.12+
- [`uv`](https://docs.astral.sh/uv/)
- Docker + Docker Compose
- [`btcli`](https://docs.bittensor.com/btcli) on PATH

## Local blockchain setup

Start a fast-runtime subtensor localnet, create dev wallets, register
subnet and participants:

```bash
./scripts/dev.sh
```

This does in order:
1. Starts subtensor via `docker/localnet/docker-compose.yml`
2. Runs `scripts/setup-localnet.sh` — creates wallets (alice/bob/charlie/dave), creates subnet on netuid 2, registers validator (bob) and miners (charlie, dave), starts emissions. Registration is MEV-shielded with a 2 s window on fast blocks, so the script checks the metagraph after each attempt and retries
3. Starts the validator with `TPN_DOTENV_PATH=.env.localnet --clean`, waits for its health endpoint (port 9100)
4. Seeds the reference competition via `scripts/push_competition.py`, then leaves the validator running

Dev wallets are stored in `./wallets/` (not `~/.bittensor/wallets`).

| Wallet | Role | Dev URI |
|---|---|---|
| `alice` | Subnet owner | `//Alice` |
| `bob` | Validator | `//Bob` |
| `charlie` | Miner | `//Charlie` |
| `dave` | Second miner (to dethrone charlie) | `//Dave` |

Chain endpoint: `ws://localhost:9946`  
Netuid: `2`

## Validator env for localnet

`.env.localnet` is gitignored — create it locally:

```bash
# .env.localnet
BITTENSOR=True
NETUID=2
NETWORK=ws://localhost:9946
WALLET_COLDKEY=bob
WALLET_HOTKEY=default
WALLET_PATH=./wallets
VALIDATOR_MODE=leader

# Throwaway value for the local chain only. On a real validator generate one:
#   python -c "import secrets; print(secrets.token_urlsafe(32))"
ADMIN_API_KEY=localnet-dev-key

# BENCHMARK_BACKEND defaults to mock, which is what you want on localnet.
# See docs/Testing.md for feeding it miner-supplied run ids.
```

Start validator manually against localnet:

```bash
TPN_DOTENV_PATH=.env.localnet uv run --package validator python src/validator/main.py --clean
```

Create the reference competition (one-time, or after `--clean`) — this is what
`dev.sh` runs automatically. `--start-in 10` makes it go live 10 blocks from now:

```bash
ADMIN_API_KEY=localnet-dev-key uv run scripts/push_competition.py \
  --leader-url http://localhost:9200 --start-in 10 \
  competitions/localnet/tpn-localnet.json
```

## CLI against localnet

```bash
# List localnet competitions
uv run --package cli tpn \
  --network ws://localhost:9946 \
  --netuid 2 \
  --leader-url http://localhost:9200 \
  competitions

# Register miner
uv run --package cli tpn \
  --network ws://localhost:9946 \
  --netuid 2 \
  --wallet-path ./wallets \
  register --wallet charlie

# Submit (signed by charlie's hotkey, sent to the leader)
uv run --package cli tpn \
  --leader-url http://localhost:9200 \
  --wallet-path ./wallets \
  submit -w charlie -c tpn-localnet
```

## Local competitions

Competition config lives in the leader validator's SQLite store, not in this repo,
served over `GET /v1/competitions` and written via the bearer-token-gated
`POST /v1/competitions` (see `src/validator/README.md`).
`competitions/localnet/tpn-localnet.json` is only the spec `dev.sh` pushes; the
validator never reads this directory.
Its `settings_fingerprint` values are placeholders: replace them with the
fingerprints of runs made with its preset, or every localnet run is rejected.

A spec cannot be edited in place. To change a competition's parameters, add its next
version; `--close-previous` closes the live version where the new one starts, and the
new version starts with an empty hill:

```bash
ADMIN_API_KEY=localnet-dev-key uv run scripts/push_competition.py \
  --leader-url http://localhost:9200 --start-in 10 --new-version --close-previous \
  competitions/localnet/tpn-localnet.json
```

The CLI's spec cache (`leader_config_client.py`, 10 min TTL) means changes may
take a few minutes to show up unless you pass `--refresh` (CLI `competitions` command).

## Project structure

```
competitions/          Localnet competition spec (pushed with scripts/push_competition.py)
docker/                Docker configs (localnet subtensor)
scripts/               Operational scripts (autoupdater, dev setup)
shared/common/         Chain, models, settings shared by all packages
shared/competition/    Scoring and KOTH rule, coordinator client, HF checks and king copies
src/cli/               Miner CLI (tpn)
src/validator/         Validator
install_cli.sh         Installs uv + the tpn CLI
wallets/               Dev wallets (git-ignored)
```


## Sync dependencies

```bash
uv sync
```

## Testing

See `docs/Testing.md` for the unit test suite and how it relates to this
localnet setup.
