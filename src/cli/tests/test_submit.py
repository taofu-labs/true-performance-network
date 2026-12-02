import json

import pytest
import requests
from bittensor import http_auth, sp_core
from typer.testing import CliRunner

import cli.commands.submit as submit_mod
import cli.utils.config as config_mod
from cli.app import app
from common.models.competition import CompetitionSpec
from competition import leader_config_client

runner = CliRunner()

LEADER_URL = "https://fake-leader"
LEADER = sp_core.Keypair.create_from_mnemonic(sp_core.Keypair.generate_mnemonic(12), sp_core.CRYPTO_SR25519)
MINER = sp_core.Keypair.create_from_mnemonic(sp_core.Keypair.generate_mnemonic(12), sp_core.CRYPTO_SR25519)
UPLOAD = {"repository": "user/repo", "file": "model.gguf", "file_sha256": "a" * 64,
          "huggingface_revision": "b" * 40, "runs": [{"b": "mmlu", "r": "r1234"}]}


class FakeResponse:
    def __init__(self, payload, status_code=200):
        self._payload, self.status_code, self.text = payload, status_code, json.dumps(payload)

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


class FakeWallet:
    hotkey = MINER


@pytest.fixture
def leader(monkeypatch, tmp_path):
    """A leader at block 5 with one competition; records POSTs."""
    state = {"spec": {"id": "comp-a", "name": "comp-a", "start_block": 0, "preset": {"id": "comp", "version": 1}, 
                      "benchmarks": [{"name": "mmlu", "min_score": 0.5}]},
             "reply": FakeResponse({"submission_id": 7, "submitted_block": 5}, 202), "posts": []}

    def fake_get(url, timeout):
        if url.endswith("/v1/head"):
            return FakeResponse({"block": 5, "receiver": LEADER.ss58_address})
        return FakeResponse({"competitions": [state["spec"]]})

    def fake_post(url, data, headers, timeout):
        state["posts"].append((url, data, headers))
        return state["reply"]

    leader_config_client._cache.clear()
    leader_config_client._cache_time.clear()
    monkeypatch.setattr(requests, "get", fake_get)
    monkeypatch.setattr(requests, "post", fake_post)
    monkeypatch.setattr(submit_mod, "get_wallet", lambda coldkey, hotkey, wallet_path: FakeWallet())
    monkeypatch.setattr(config_mod, "tpn_home", lambda: tmp_path / ".tpn")
    config_mod.save_competition_config("alice", "default", "comp-a", dict(UPLOAD))
    return state


def invoke(*extra, input="y\n"):
    return runner.invoke(app, ["--leader-url", LEADER_URL, "submit", "-w", "alice", "-c", "comp-a", *extra],
                         input=input)


def test_a_token_is_never_sent_to_a_plain_http_leader(leader):
    result = runner.invoke(app, ["--leader-url", "http://fake-leader", "submit", "-w", "alice", "-c", "comp-a",
                                 "--hf-token", "hf_read"], input="y\n")
    assert result.exit_code == 1 and "plain http" in result.stdout
    assert leader["posts"] == []


def test_submit_signs_for_the_leader_and_sends_the_token(leader):
    result = invoke("--hf-token", "hf_read")
    assert result.exit_code == 0, result.stdout
    assert "Submission 7 queued" in result.stdout

    [(url, body, headers)] = leader["posts"]
    assert url == f"{LEADER_URL}/v1/submissions"
    caller = http_auth.verify(headers, body, method="POST", path="/v1/submissions",
                              self_hotkey_ss58=LEADER.ss58_address)
    assert caller.hotkey_ss58 == MINER.ss58_address
    sent = json.loads(body)
    assert (sent["version"], sent["hf_token"], sent["runs"]) == (1, "hf_read", [{"b": "mmlu", "r": "r1234"}])

    saved = config_mod.load_competition_config("alice", "default", "comp-a")
    assert saved["submission_id"] == 7 and "hf_read" not in json.dumps(saved)


def test_dry_run_sends_nothing(leader):
    result = invoke("--dry-run")
    assert result.exit_code == 0 and "Dry run" in result.stdout
    assert leader["posts"] == []


def test_refuses_a_competition_that_is_not_live(leader):
    leader["spec"]["start_block"] = 100
    result = invoke()
    assert result.exit_code == 1 and "not live" in result.stdout


def test_prints_the_leaders_rejection(leader):
    leader["reply"] = FakeResponse({"error": "this file was already submitted"}, 409)
    result = invoke()
    assert result.exit_code == 1 and "already submitted" in result.stdout


def test_missing_upload_fields_exit_before_sending(leader):
    config_mod.save_competition_config("alice", "default", "comp-a", {})
    result = invoke("--dry-run")
    assert result.exit_code == 1 and "Missing upload data" in result.stdout


# ── Run resolution ───────────────────────────────────────────────────────────

def kl_spec(**overrides) -> CompetitionSpec:
    return CompetitionSpec(**{"id": "comp-a", "name": "comp-a", "start_block": 0, "preset": {"id": "comp", "version": 1}, 
                              "benchmarks": [{"name": "mmlu", "min_score": 0.5}],
                              "kl_corpus_id": "corpus-000002", "model_repo": "a/b", **overrides})


def test_runs_flag_overrides_saved_runs_and_a_missing_kl_run_is_prompted(monkeypatch):
    monkeypatch.setattr(submit_mod.typer, "prompt", lambda *a, **k: "r2")
    runs = submit_mod._resolve_runs('[{"b": "mmlu", "r": "r9"}]', {"runs": [{"b": "mmlu", "r": "r1"}]}, kl_spec())
    assert {r.b: r.r for r in runs} == {"mmlu": "r9", "kl": "r2"}


@pytest.mark.parametrize("flag,prompted", [
    ('[{"b": "mmlu", "r": "not a run id"}]', "r2"),  # malformed
    ('{"b": "mmlu"}', "r2"),                          # not a list
    ('[{"b": "mmlu", "r": "r1"}]', ""),               # KL run declined
])
def test_resolve_runs_refuses(monkeypatch, flag, prompted):
    monkeypatch.setattr(submit_mod.typer, "prompt", lambda *a, **k: prompted)
    assert submit_mod._resolve_runs(flag, {}, kl_spec()) is None
