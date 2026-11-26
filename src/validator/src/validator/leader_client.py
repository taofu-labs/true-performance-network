"""
Follower validator's HTTP client for the leader validator's read API.
"""
from typing import List

import requests

from common.urls import validate_base_url


class LeaderClient:
    def __init__(self, base_url: str, timeout: int = 30):
        if not base_url:
            raise ValueError("LeaderClient requires a base_url (LEADER_VALIDATOR_URL)")
        self._base = validate_base_url(base_url, setting_name="LEADER_VALIDATOR_URL")
        self._timeout = timeout

    def get_kings(self) -> List[dict]:
        """The leader's live competitions and their kings:
        [{competition_id, version, emission_weight, king_hotkey}]."""
        resp = requests.get(f"{self._base}/v1/follower/kings", timeout=self._timeout)
        resp.raise_for_status()
        return resp.json()["kings"]
