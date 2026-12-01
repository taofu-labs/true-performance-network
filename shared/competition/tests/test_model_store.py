"""
Repo-id validation.

The regex gates `check_file_readable`, so anything it rejects is reported to the
miner as "not readable" — a misleading message for a valid repo. It originally
excluded dots, which rejected most modern model repos.
"""
import pytest

from competition import model_store
from competition.model_store import _validate_repo_id


@pytest.mark.parametrize("repo_id", [
    "user/repo-name_2",
    # Dots are ordinary in real repo names. Excluding them silently failed
    # every miner submitting a current-generation model.
    "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
    "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
])
def test_accepts_real_repo_ids(repo_id):
    assert _validate_repo_id(repo_id) is True


@pytest.mark.parametrize("repo_id", [
    "",
    "user",                 # no owner/name split
    "user/re/po",           # too many segments
    "user/repo extra",      # whitespace
])
def test_rejects_malformed_repo_ids(repo_id):
    assert _validate_repo_id(repo_id) is False


@pytest.mark.parametrize("repo_id", [
    "../evil",
    "user/../etc",
    ".hidden/repo",    # a segment may not start with a dot
    # These two pass the character class — only the explicit ".." check
    # rejects them, so they are what keeps that guard honest.
    "a../b",
    "user/repo..x",
])
def test_rejects_path_traversal(repo_id):
    """Allowing dots must not open a traversal hole — the repo id reaches
    HuggingFace URLs and container-side paths."""
    assert _validate_repo_id(repo_id) is False


def test_check_file_readable_never_falls_back_to_the_leaders_own_login(monkeypatch):
    tokens = []
    monkeypatch.setattr(model_store, "file_exists", lambda repo, f, revision, token: tokens.append(token) or True)
    assert model_store.check_file_readable("user/repo", "m.gguf", "b" * 40)
    assert model_store.check_file_readable("user/repo", "m.gguf", "b" * 40, "hf_x")
    assert not model_store.check_file_readable("../x", "m.gguf", "b" * 40, "hf_x")
    assert tokens == [False, "hf_x"]


def test_check_file_readable_tells_a_missing_file_from_an_outage(monkeypatch):
    import requests
    from huggingface_hub.errors import HfHubHTTPError, RepositoryNotFoundError

    def raise_(e):
        def f(*a, **k):
            raise e
        return f
    response = requests.Response()
    response.status_code = 503
    monkeypatch.setattr(model_store, "file_exists", raise_(RepositoryNotFoundError("gone", response=response)))
    assert not model_store.check_file_readable("user/repo", "m.gguf", "b" * 40)
    monkeypatch.setattr(model_store, "file_exists", raise_(HfHubHTTPError("down", response=response)))
    with pytest.raises(HfHubHTTPError):
        model_store.check_file_readable("user/repo", "m.gguf", "b" * 40)
