import os

from common.settings import BITTENSOR

WEIGHT_SUBMIT_INTERVAL: int = int(os.getenv("WEIGHT_SUBMIT_INTERVAL", 10 if not BITTENSOR else 60 * 21))
VALIDATOR_LOOP_INTERVAL: int = int(os.getenv("VALIDATOR_LOOP_INTERVAL", 10 if not BITTENSOR else 60))

# Health settings
LAUNCH_HEALTH = os.getenv("LAUNCH_HEALTH") == "True"
VALIDATOR_HEALTH_HOST = os.getenv("VALIDATOR_HEALTH_HOST", "127.0.0.1")
VALIDATOR_HEALTH_PORT = int(os.getenv("VALIDATOR_HEALTH_PORT", 9100))
VALIDATOR_HEALTH_ENDPOINT = os.getenv("VALIDATOR_HEALTH_ENDPOINT", "/health")

WALLET_COLDKEY = os.getenv("WALLET_COLDKEY", "test")
WALLET_HOTKEY = os.getenv("WALLET_HOTKEY", "m1")
WALLET_PATH = os.getenv("WALLET_PATH", None)  # None = use bittensor default (~/.bittensor/wallets)

# Leader API (mode=leader only) — serves read-only scoring state to followers/dashboards
# Loopback by default: the API speaks plain HTTP and belongs behind a TLS reverse proxy.
LEADER_API_HOST = os.getenv("LEADER_API_HOST", "127.0.0.1")
LEADER_API_PORT = int(os.getenv("LEADER_API_PORT", 9200))

# Follower client (mode=follower only) — URL of the leader validator's read API
LEADER_VALIDATOR_URL = os.getenv("LEADER_VALIDATOR_URL", "")

# Admin API (mode=leader only) — bearer token gating POST /v1/competitions.
# Unset = write endpoint refuses all requests (503), not open (401 only on bad/missing token).
ADMIN_API_KEY: str | None = os.getenv("ADMIN_API_KEY") or None

# Admin page (mode=leader only) — ss58 addresses allowed to create competitions from
# the browser page at /admin by signing with a wallet extension. Comma-separated.
# Unset = page and signed create endpoint are disabled (404 / 503).
ADMIN_SIGNERS: set[str] = {s.strip() for s in os.getenv("ADMIN_SIGNERS", "").split(",") if s.strip()}

# Signed submissions accepted per hotkey per minute (mode=leader only). Counted after the
# signature check, before the HF call. Per-IP limits belong in the reverse proxy.
SUBMIT_RATE_PER_MINUTE = int(os.getenv("SUBMIT_RATE_PER_MINUTE", 5))

# King copies (mode=leader only) — each new king's model is copied into this HF org,
# private for the competition's king_private_blocks, then published. The token needs
# write access to the org. Unset = no copies (localnet / tests).
HF_KING_ORG: str | None = os.getenv("HF_KING_ORG") or None
HF_KING_TOKEN: str | None = os.getenv("HF_KING_TOKEN") or None
if bool(HF_KING_ORG) != bool(HF_KING_TOKEN):
    raise ValueError("HF_KING_ORG and HF_KING_TOKEN must be set together")
