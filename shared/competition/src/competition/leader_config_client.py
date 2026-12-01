"""
Fetches competition specs from a leader validator's public HTTP API.
"""
import time
from typing import Dict, List, Optional
import requests
from loguru import logger

from common.models.competition import CompetitionSpec
from common.urls import validate_base_url

_CACHE_TTL = 600
# Hard ceiling on serving a stale cache when the leader is unreachable: past it
# the CLI shows nothing rather than specs that may have changed hours ago.
_CACHE_MAX_STALE = 3600

_cache: Dict[str, Dict[str, CompetitionSpec]] = {}
_cache_time: Dict[str, float] = {}


def get_all_competitions(
    base_url: str,
    force_refresh: bool = False,
) -> List[CompetitionSpec]:
    """Fetch all competitions from the leader. Results cached per base_url."""
    age = time.time() - _cache_time.get(base_url, 0.0)
    if not force_refresh and _cache.get(base_url) and age < _CACHE_TTL:
        return list(_cache[base_url].values())

    specs = _fetch_all(base_url)
    if specs is None:
        cached = _cache.get(base_url)
        if cached and age < _CACHE_MAX_STALE:
            logger.warning(f"Competition fetch failed, using cached competition list ({age:.0f}s old)")
            return list(cached.values())
        if cached:
            logger.error(f"Competition fetch failed and cache is {age:.0f}s stale — serving no competitions")
        return []

    new_cache = {(spec.id, spec.version): spec for spec in specs}
    _cache[base_url] = new_cache
    _cache_time[base_url] = time.time()
    logger.info(f"Loaded {len(new_cache)} competitions")
    return list(new_cache.values())


def get_active_competitions(
    base_url: str,
    current_block: int,
    force_refresh: bool = False,
) -> List[CompetitionSpec]:
    """Return every competition version live at the given block."""
    competitions = get_all_competitions(base_url=base_url, force_refresh=force_refresh)
    return [c for c in competitions if c.is_live(current_block)]


def get_competition_by_id(
    base_url: str,
    competition_id: str,
    current_block: Optional[int] = None,
) -> Optional[CompetitionSpec]:
    """The version live at current_block, else the latest version, using cache if
    available. A queued next version must not shadow the one miners submit to."""
    versions = [c for c in get_all_competitions(base_url=base_url) if c.id == competition_id]
    live = [c for c in versions if current_block is not None and c.is_live(current_block)]
    return max(live or versions, key=lambda c: c.version, default=None)


def _fetch_all(base_url: str) -> Optional[List[CompetitionSpec]]:
    validated = validate_base_url(base_url, setting_name="leader URL")
    try:
        resp = requests.get(f"{validated}/v1/competitions", timeout=10)
        resp.raise_for_status()
        items = resp.json().get("competitions", [])
    except Exception as e:
        logger.error(f"Failed to fetch competitions from {validated}: {e}")
        return None
    specs = []
    for item in items:  # one bad spec must not hide the rest
        try:
            specs.append(CompetitionSpec.model_validate(item))
        except ValueError as e:
            logger.warning(f"Skipping competition {item.get('id')!r} v{item.get('version')}: {e}")
    return specs
