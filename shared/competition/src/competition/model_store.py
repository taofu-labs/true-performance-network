"""HuggingFace repo access check."""
import re

from huggingface_hub import file_exists
from huggingface_hub.errors import (
    EntryNotFoundError,
    GatedRepoError,
    HfHubHTTPError,
    RepositoryNotFoundError,
    RevisionNotFoundError,
)

# username/repo-name — alphanumeric, hyphens, underscores and dots. Dots are
# common in real repo names (Qwen2.5, Llama-3.1, Phi-3.5), so excluding them
# rejected most modern models as "not publicly accessible".
_REPO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")


def _validate_repo_id(repo_id: str) -> bool:
    """Reject repo IDs that don't look like 'owner/name'.

    Allowing dots means path traversal has to be excluded explicitly: the
    leading-character class stops a segment starting with '.', and this rules
    out '..' anywhere in the id.
    """
    if ".." in repo_id:
        return False
    return bool(_REPO_ID_RE.match(repo_id))


def is_access_error(e: Exception) -> bool:
    """The repo, revision or file is gone or not readable with this token. Anything
    else from HF (timeouts, 5xx) is an outage."""
    if isinstance(e, (RepositoryNotFoundError, GatedRepoError, EntryNotFoundError, RevisionNotFoundError)):
        return True
    return isinstance(e, HfHubHTTPError) and e.response is not None and e.response.status_code in (401, 403)


def check_file_readable(repo_id: str, filename: str, revision: str, token: str | None = None) -> bool:
    """True if `filename` exists in the repo at `revision`, read with `token` only.
    Raises on an HF outage, so the caller can say so instead of blaming the repo.

    token=False when none is given, so the leader's own HF login never makes a
    private repo look readable.
    """
    if not _validate_repo_id(repo_id):
        return False
    try:
        return file_exists(repo_id, filename, revision=revision, token=token or False)
    except Exception as e:
        if is_access_error(e):
            return False
        raise
