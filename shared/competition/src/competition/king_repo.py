"""Copy a new king's model into our HF org, private, and publish it later.

The copy preserves the king even if the miner deletes or re-privates their repo.
"""
import hashlib
import tempfile
from pathlib import Path
from typing import Optional

from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

from competition.model_store import is_access_error


class KingRepoAccessError(Exception):
    """The miner's model can't be read (gone, revoked token, wrong hash): reject.
    Any other exception from copy_king is transient: retry."""


def dest_repo(org: str, competition_id: str, version: int, winner_number: int) -> str:
    """winner_number counts this version's miner kings from 1; the seed is not one."""
    return f"{org}/tpn-{competition_id}-v{version}-w{winner_number}"


def copy_king(
    source_repo: str, filename: str, revision: str, file_sha256: str, source_token: Optional[str],
    dest: str, model_card: str, token: str,
) -> None:
    """Download the submitted file at its revision and upload it, with the model
    card, as one commit to a new private repo."""
    with tempfile.TemporaryDirectory() as tmp:
        try:
            # token=False without a miner token: our own login must not read a private repo.
            path = Path(hf_hub_download(source_repo, filename, revision=revision,
                                        token=source_token or False, local_dir=tmp))
        except Exception as e:
            if is_access_error(e):
                raise KingRepoAccessError(f"cannot read {source_repo}/{filename}: {e}") from e
            raise

        digest = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != file_sha256:
            raise KingRepoAccessError(f"downloaded file sha256 {digest.hexdigest()[:12]} != submitted {file_sha256[:12]}")

        api = HfApi(token=token)
        api.create_repo(dest, private=True, exist_ok=True)
        api.create_commit(dest, operations=[
            CommitOperationAdd(path_in_repo=filename, path_or_fileobj=str(path)),
            CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=model_card.encode()),
        ], commit_message=f"King copy of {source_repo}@{revision[:12]}")


def publish(dest: str, token: str) -> None:
    HfApi(token=token).update_repo_settings(dest, private=False)
