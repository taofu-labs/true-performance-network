"""
Chain interaction helpers for TPN.
Used by both the CLI (miner) and the validator.

bittensor is imported lazily (inside functions) to prevent its arg-parser
from hijacking sys.argv when the CLI loads.
"""
from __future__ import annotations
from typing import TYPE_CHECKING, Optional
from loguru import logger
import tenacity

from common import settings as common_settings

if TYPE_CHECKING:
    from bittensor import Subtensor
    from bittensor import Wallet


def _log_subtensor_retry(retry_state):
    logger.warning(f"Retry attempt {retry_state.attempt_number} connecting to subtensor")


@tenacity.retry(
    stop=tenacity.stop_after_attempt(3),
    wait=tenacity.wait_exponential(multiplier=1, min=4, max=60),
    before_sleep=_log_subtensor_retry,
)
def get_subtensor(network: Optional[str] = None) -> "Subtensor":
    """
    Return a Subtensor instance.
    Uses network arg if provided, else common_settings.NETWORK.
    Raises if BITTENSOR=False in settings.
    """
    if not common_settings.BITTENSOR:
        raise Exception("BITTENSOR=False — subtensor disabled")
    from bittensor import Subtensor
    target = network or common_settings.NETWORK
    logger.info(f"Connecting to subtensor: {target}")
    return Subtensor(network=target)


def current_block(subtensor: "Subtensor") -> int:
    """
    Return the current chain block.
    bittensor's `Subtensor.block` is a callable on <11.0.1 and a plain int
    property on >=11.0.1 — this works with either.
    """
    block = subtensor.block
    return block() if callable(block) else block


def get_wallet(
    coldkey: str,
    hotkey: str,
    wallet_path: Optional[str] = None,
) -> "Wallet":
    """Return a Wallet instance for the given coldkey/hotkey."""
    from bittensor import Wallet
    kwargs = {"name": coldkey, "hotkey": hotkey}
    if wallet_path:
        kwargs["path"] = wallet_path
    return Wallet(**kwargs)
