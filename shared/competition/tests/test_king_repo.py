import hashlib
from pathlib import Path

import httpx
import pytest
from huggingface_hub.errors import HfHubHTTPError, RepositoryNotFoundError

from competition import king_repo

CONTENT = b"gguf bytes"
SHA = hashlib.sha256(CONTENT).hexdigest()


def response(status):
    return httpx.Response(status, request=httpx.Request("GET", "https://huggingface.co"))


class FakeApi:
    calls = []

    def __init__(self, token):
        self.token = token

    def create_repo(self, repo_id, private, exist_ok):
        self.calls.append(("create_repo", repo_id, private))

    def create_commit(self, repo_id, operations, commit_message):
        self.calls.append(("commit", repo_id, [op.path_in_repo for op in operations]))

    def update_repo_settings(self, repo_id, private):
        self.calls.append(("settings", repo_id, private))


@pytest.fixture
def hub(monkeypatch):
    FakeApi.calls = []
    downloads = []

    def fake_download(repo, filename, revision, token, local_dir):
        downloads.append(token)
        path = Path(local_dir) / filename
        path.write_bytes(CONTENT)
        return str(path)
    monkeypatch.setattr(king_repo, "HfApi", FakeApi)
    monkeypatch.setattr(king_repo, "hf_hub_download", fake_download)
    return downloads


def copy(sha=SHA, token=None):
    king_repo.copy_king("miner/model", "m.gguf", "b" * 40, sha, token, "org/c1-v1-s3", "# card", "write")


def test_copy_lands_private_in_one_commit_with_the_card(hub):
    copy(token="hf_read")
    assert hub == ["hf_read"]
    assert FakeApi.calls == [("create_repo", "org/c1-v1-s3", True), ("commit", "org/c1-v1-s3", ["m.gguf", "README.md"])]
    king_repo.publish("org/c1-v1-s3", "write")
    assert FakeApi.calls[-1] == ("settings", "org/c1-v1-s3", False)


def test_without_a_miner_token_the_download_never_uses_our_login(hub):
    copy()
    assert hub == [False]


def test_a_file_that_is_not_what_was_submitted_is_an_access_error(hub):
    with pytest.raises(king_repo.KingRepoAccessError, match="sha256"):
        copy(sha="0" * 64)
    assert FakeApi.calls == []


@pytest.mark.parametrize("error,access", [
    (RepositoryNotFoundError("gone", response=response(404)), True),
    (HfHubHTTPError("revoked", response=response(401)), True),
    (HfHubHTTPError("hub down", response=response(503)), False),
])
def test_access_errors_reject_and_the_rest_retry(monkeypatch, error, access):
    def fail(*a, **k):
        raise error
    monkeypatch.setattr(king_repo, "hf_hub_download", fail)
    with pytest.raises(king_repo.KingRepoAccessError if access else HfHubHTTPError):
        copy()
