import json
import time

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from bittensor import http_auth, sp_core

from common.models.competition import CompetitionSpec
from common.models.submission import MinerSubmission
from competition.benchmark_client import RunStatus, RunStatusCode
from validator import api as api_module
from validator import settings as validator_settings
from validator import store
from validator.api import MAX_REQUEST_BODY_BYTES, LeaderApiMixin, creation_errors


def _keypair():
    return sp_core.Keypair.create_from_mnemonic(sp_core.Keypair.generate_mnemonic(12), sp_core.CRYPTO_SR25519)


LEADER, ADMIN, MINER, STRANGER = _keypair(), _keypair(), _keypair(), _keypair()
BLOCK = 500
AUTH = {"Authorization": "Bearer secret-key"}


class FakeSubtensor:
    def block(self):
        return BLOCK


class FakeMetagraph:
    hotkeys = [LEADER.ss58_address, MINER.ss58_address]


class FakeValidator(LeaderApiMixin):
    def __init__(self, conn):
        self._db = conn
        self.subtensor = FakeSubtensor()
        self.metagraph = FakeMetagraph()
        self.hotkey = LEADER.ss58_address

    async def get_validator_status(self):
        return {"available": True}

    def _get_coordinator(self):
        return SeedCoordinator()


class SeedCoordinator:
    """Run "r<score*1000>" scores that; the team's runs bind to team/seed."""

    def poll(self, run_id):
        return RunStatus(
            run_id=run_id, status=RunStatusCode.COMPLETED, scores={"mmlu": int(run_id[1:]) / 1000},
            repo="team/seed", revision="b" * 40, model_files=["m.gguf"], benchmarks=["mmlu"],
            measured_memory_bytes=900 * 1024,
            settings_fingerprints={"mmlu": "0123456789abcdef"},
        )


def make_app(conn):
    app = web.Application(client_max_size=MAX_REQUEST_BODY_BYTES)
    FakeValidator(conn).routes(app)
    return app


def make_spec_json(comp_id="comp1", **overrides):
    return {"id": comp_id, "name": "Test", "start_block": 0, "preset": {"id": "comp", "version": 1}, 
            "benchmarks": [{"name": "mmlu", "min_score": 0.5, "settings_fingerprint": "0123456789abcdef"}], **overrides}


@pytest.fixture
def conn(tmp_path):
    return store.init_db(tmp_path / "validator.db")


@pytest.fixture
def admin_key(monkeypatch):
    monkeypatch.setattr(validator_settings, "ADMIN_API_KEY", "secret-key")


@pytest.fixture
def admin_signers(monkeypatch):
    monkeypatch.setattr(validator_settings, "ADMIN_SIGNERS", {ADMIN.ss58_address})


@pytest.fixture
def readable(monkeypatch):
    calls = []

    def fake(repo, file, revision, token=None):
        calls.append(token)
        return token != "bad-token" and repo != "team/private"
    monkeypatch.setattr(api_module, "check_file_readable", fake)
    return calls


def signed(payload, keypair, path, receiver=None):
    body = json.dumps(payload).encode()
    headers = http_auth.sign(keypair, method="POST", path=path, body=body,
                             receiver_ss58=receiver or LEADER.ss58_address)
    return body, {**headers, "Content-Type": "application/json"}


# ── Competitions (bearer admin) ──────────────────────────────────────────────

@pytest.mark.asyncio
@pytest.mark.parametrize("key,headers,status", [
    ("secret-key", {}, 401),
    ("secret-key", {"Authorization": "Bearer wrong"}, 401),
    (None, AUTH, 503),
])
async def test_admin_writes_fail_closed(conn, monkeypatch, key, headers, status):
    monkeypatch.setattr(validator_settings, "ADMIN_API_KEY", key)
    async with TestClient(TestServer(make_app(conn))) as client:
        assert (await client.post("/v1/competitions", json=make_spec_json(), headers=headers)).status == status


@pytest.mark.asyncio
async def test_lists_live_versions_and_reads_one_version(conn):
    for spec in (make_spec_json("closed", end_block=100), make_spec_json("live"),
                 make_spec_json("live", version=2, start_block=1000)):
        store.insert_competition(conn, CompetitionSpec(**spec))
    async with TestClient(TestServer(make_app(conn))) as client:
        live = await (await client.get("/v1/competitions", params={"active": "true"})).json()
        assert [(c["id"], c["version"]) for c in live["competitions"]] == [("live", 1)]
        assert (await (await client.get("/v1/competitions/live")).json())["version"] == 2
        assert (await (await client.get("/v1/competitions/live?version=1")).json())["version"] == 1
        assert (await client.get("/v1/competitions/live?version=x")).status == 400
        assert (await client.get("/v1/competitions", params={"active": "true", "block": "-1"})).status == 400


@pytest.mark.asyncio
async def test_create_then_add_a_version_that_closes_the_previous(conn, admin_key):
    async with TestClient(TestServer(make_app(conn))) as client:
        assert (await client.post("/v1/competitions", json={"id": "bad"}, headers=AUTH)).status == 422
        too_big = make_spec_json(start_block=600, description="x" * (MAX_REQUEST_BODY_BYTES + 1))
        assert (await client.post("/v1/competitions", json=too_big, headers=AUTH)).status == 413
        assert (await client.post("/v1/competitions", json=make_spec_json(), headers=AUTH)).status == 422  # not future
        assert (await client.post("/v1/competitions", json=make_spec_json(start_block=600), headers=AUTH)).status == 201
        assert (await client.post("/v1/competitions", json=make_spec_json(start_block=700), headers=AUTH)).status == 409

        versions = "/v1/competitions/comp1/versions"
        assert (await client.post("/v1/competitions/nope/versions", json={"spec": {}}, headers=AUTH)).status == 404
        v2 = {"spec": make_spec_json(start_block=800)}
        assert (await client.post(versions, json=v2, headers=AUTH)).status == 409          # v1 still live
        early = {"spec": make_spec_json(start_block=550), "close_previous": True}
        assert (await client.post(versions, json=early, headers=AUTH)).status == 409       # before v1 starts
        resp = await client.post(versions, json={**v2, "close_previous": True}, headers=AUTH)
        assert resp.status == 201 and (await resp.json())["version"] == 2

    assert store.get_competition(conn, "comp1", 1)["end_block"] == 800
    assert store.get_competition(conn, "comp1", 2)["end_block"] is None


@pytest.mark.asyncio
async def test_close_only_moves_the_end_earlier_and_never_into_the_past(conn, admin_key):
    store.insert_competition(conn, CompetitionSpec(**make_spec_json()))
    close = "/v1/competitions/comp1/close"
    async with TestClient(TestServer(make_app(conn))) as client:
        assert (await client.post(close, json={"end_block": "soon"}, headers=AUTH)).status == 400
        assert (await client.post(close, json={"end_block": 450}, headers=AUTH)).status == 422
        assert (await client.post(close, json={"end_block": 700}, headers=AUTH)).status == 200
        assert (await client.post(close, json={"end_block": 800}, headers=AUTH)).status == 409
        assert (await client.post(close, json={"end_block": 650}, headers=AUTH)).status == 200
    assert store.get_competition(conn, "comp1")["end_block"] == 650


@pytest.mark.asyncio
async def test_delete_refuses_a_version_with_submissions_unless_forced(conn, admin_key, readable):
    store.insert_competition(conn, CompetitionSpec(**make_spec_json()))
    async with TestClient(TestServer(make_app(conn))) as client:
        assert (await client.delete("/v1/competitions/nope", headers=AUTH)).status == 404
        sid = (await (await submit(client, hf_token="hf_read")).json())["submission_id"]
        assert (await client.delete("/v1/competitions/comp1", headers=AUTH)).status == 409
        resp = await client.delete("/v1/competitions/comp1?force=true", headers=AUTH)
        assert (await resp.json())["forced"] is True
        assert (await client.get("/v1/competitions/comp1")).status == 404
    assert store.get_submission(conn, sid)["status"] == "rejected"  # nothing would ever evaluate it
    assert store.get_hf_token(conn, sid) is None
    assert store.max_version(conn, "comp1") == 1  # a recreated comp1 is v2: v1's rows stay v1's


@pytest.mark.asyncio
async def test_pause_and_resume_one_version(conn, admin_key):
    store.insert_competition(conn, CompetitionSpec(**make_spec_json()))
    store.insert_competition(conn, CompetitionSpec(**make_spec_json(version=2)))
    async with TestClient(TestServer(make_app(conn))) as client:
        body = await (await client.post("/v1/competitions/comp1/pause?version=1", headers=AUTH)).json()
        assert body["paused"] and body["paused_at"] and body["version"] == 1
        assert store.paused_at(conn, "comp1", 2) is None
        body = await (await client.post("/v1/competitions/comp1/resume?version=1", headers=AUTH)).json()
        assert body["paused_at"] is None


# ── Submissions (miner-signed) ───────────────────────────────────────────────

def submission_json(sha="a", **overrides):
    return {"competition_id": "comp1", "version": 1, "runs": [{"b": "mmlu", "r": "r1"}],
            "repository": "user/repo", "file": "m.gguf", "file_sha256": sha * 64,
            "huggingface_revision": "b" * 40, **overrides}


async def submit(client, keypair=MINER, **overrides):
    body, headers = signed(submission_json(**overrides), keypair, "/v1/submissions")
    return await client.post("/v1/submissions", data=body, headers=headers)


@pytest.mark.asyncio
async def test_the_block_is_read_once_per_cache_window(conn):
    v = FakeValidator(conn)
    reads = []
    v.subtensor = type("Chain", (), {"block": property(lambda self: reads.append(1) or BLOCK)})()
    assert [await v._block_or_503() for _ in range(5)] == [BLOCK] * 5
    assert len(reads) == 1
    v.block_cache_seconds = 0
    await v._block_or_503()
    assert len(reads) == 2


@pytest.mark.asyncio
async def test_head_names_the_receiver_to_sign_for(conn):
    async with TestClient(TestServer(make_app(conn))) as client:
        body = await (await client.get("/v1/head")).json()
        assert body["block"] == BLOCK and body["receiver"] == LEADER.ss58_address


@pytest.mark.asyncio
async def test_submission_is_queued_at_the_current_block_and_hides_the_token(conn, readable):
    store.insert_competition(conn, CompetitionSpec(**make_spec_json()))
    async with TestClient(TestServer(make_app(conn))) as client:
        resp = await submit(client, hf_token="hf_secret")
        assert resp.status == 202, await resp.text()
        body = await resp.json()
        assert body["submitted_block"] == BLOCK

        row = await (await client.get(f"/v1/submissions/{body['submission_id']}")).json()
        assert (row["hotkey"], row["status"], row["submitted_block"]) == (MINER.ss58_address, "pending", BLOCK)
        assert "hf_secret" not in json.dumps(row)
        assert (await client.get("/v1/submissions/999")).status == 404
    assert readable == ["hf_secret"]


@pytest.mark.asyncio
async def test_a_rejected_submission_shows_hotkey_and_repo_but_not_its_runs(conn, readable):
    store.insert_competition(conn, CompetitionSpec(**make_spec_json()))
    async with TestClient(TestServer(make_app(conn))) as client:
        sid = (await (await submit(client, runs=[{"b": "mmlu", "r": "r777"}])).json())["submission_id"]
        store.record_benchmark_verification(conn, sid, "mmlu", "r777", "user/repo", "b" * 40, "failed", 0.0, "r777 bad")
        store.set_submission_result(conn, sid, "rejected", "mmlu: run r777 failed")
        row = await (await client.get(f"/v1/submissions/{sid}")).json()
        state = await (await client.get("/v1/state/competitions/comp1")).json()
    assert "r777" not in json.dumps(row) + json.dumps(state)
    assert (row["hotkey"], json.loads(row["submission_json"])["repository"]) == (MINER.ss58_address, "user/repo")
    assert row["failure_reason"] == "mmlu: run <run> failed"


@pytest.mark.asyncio
async def test_signer_under_another_prefix_is_stored_as_its_metagraph_address(conn, readable):
    store.insert_competition(conn, CompetitionSpec(**make_spec_json()))
    class OtherPrefix:
        ss58_address = sp_core.ss58_encode(MINER.public_key, 0)
        public_key, crypto_type, sign = MINER.public_key, MINER.crypto_type, MINER.sign
    assert OtherPrefix.ss58_address != MINER.ss58_address
    async with TestClient(TestServer(make_app(conn))) as client:
        resp = await submit(client, OtherPrefix())
        assert resp.status == 202, await resp.text()
        sid = (await resp.json())["submission_id"]
    assert store.get_submission(conn, sid)["hotkey"] == MINER.ss58_address


@pytest.mark.asyncio
@pytest.mark.parametrize("spec,overrides,status", [
    ({}, {"version": 2}, 404),                                     # no such version
    ({"start_block": 600}, {}, 409),                               # not live yet
    ({"end_block": 400}, {}, 409),                                 # closed
    ({"kl_corpus_id": "c1", "model_repo": "a/b"}, {}, 422),        # KL run missing
    ({}, {"hf_token": "bad-token"}, 422),                          # repo not readable
    ({}, {"file_sha256": "x"}, 422),                               # malformed payload
])
async def test_submission_rejections(conn, readable, spec, overrides, status):
    store.insert_competition(conn, CompetitionSpec(**make_spec_json(**spec)))
    async with TestClient(TestServer(make_app(conn))) as client:
        resp = await submit(client, **overrides)
        assert resp.status == status, await resp.text()
    assert store.submissions_for_competition(conn, "comp1", 1) == []


@pytest.mark.asyncio
async def test_one_pending_per_hotkey_and_earliest_file_wins(conn, readable, monkeypatch):
    store.insert_competition(conn, CompetitionSpec(**make_spec_json()))
    monkeypatch.setattr(FakeMetagraph, "hotkeys", [MINER.ss58_address, STRANGER.ss58_address])
    async with TestClient(TestServer(make_app(conn))) as client:
        assert (await submit(client, sha="a")).status == 202
        assert (await submit(client, sha="b")).status == 409
        assert (await submit(client, STRANGER, sha="a")).status == 409
    assert len(readable) == 1  # refused before HF is asked


@pytest.mark.asyncio
async def test_submission_auth(conn, readable):
    store.insert_competition(conn, CompetitionSpec(**make_spec_json()))
    async with TestClient(TestServer(make_app(conn))) as client:
        assert (await client.post("/v1/submissions", json=submission_json())).status == 401
        assert (await submit(client, STRANGER)).status == 403

        body, headers = signed(submission_json(), MINER, "/v1/submissions")
        tampered = json.dumps(submission_json(sha="c")).encode()
        assert (await client.post("/v1/submissions", data=tampered, headers=headers)).status == 401
        assert (await client.post("/v1/submissions", data=body, headers=headers)).status == 202
        assert (await client.post("/v1/submissions", data=body, headers=headers)).status == 401  # replay

        body, headers = signed(submission_json(sha="d"), MINER, "/v1/submissions", receiver=STRANGER.ss58_address)
        assert (await client.post("/v1/submissions", data=body, headers=headers)).status == 401
    assert readable == [None]


@pytest.mark.asyncio
async def test_state_shows_versions_kings_and_submissions(conn, readable):
    store.insert_competition(conn, CompetitionSpec(**make_spec_json()))
    store.insert_competition(conn, CompetitionSpec(**make_spec_json(version=2, start_block=1000)))
    async with TestClient(TestServer(make_app(conn))) as client:
        await submit(client)
        assert (await client.get("/v1/state/competitions/nope")).status == 404
        body = await (await client.get("/v1/state/competitions/comp1?version=1")).json()
    assert body["versions"] == [1, 2] and body["kings"] == [] and len(body["submissions"]) == 1


@pytest.mark.asyncio
async def test_state_pages_submissions_newest_first(conn):
    store.insert_competition(conn, CompetitionSpec(**make_spec_json()))
    ids = [store.insert_submission(conn, MinerSubmission(**submission_json(sha=c)), "hk", 500) for c in "abc"]
    async with TestClient(TestServer(make_app(conn))) as client:
        first = await (await client.get("/v1/state/competitions/comp1?limit=2")).json()
        rest = await (await client.get(f"/v1/state/competitions/comp1?limit=2&before={first['next_before']}")).json()
        assert (await client.get("/v1/state/competitions/comp1?limit=x")).status == 400
    assert [s["id"] for s in first["submissions"]] == ids[:0:-1]
    assert [s["id"] for s in rest["submissions"]] == ids[:1] and rest["next_before"] is None


@pytest.mark.asyncio
async def test_a_hotkey_is_rate_limited_and_old_signatures_are_refused(conn, readable, monkeypatch):
    monkeypatch.setattr(validator_settings, "SUBMIT_RATE_PER_MINUTE", 2)
    store.insert_competition(conn, CompetitionSpec(**make_spec_json()))
    async with TestClient(TestServer(make_app(conn))) as client:
        body = json.dumps(submission_json()).encode()
        stale = http_auth.sign(MINER, method="POST", path="/v1/submissions", body=body,
                               receiver_ss58=LEADER.ss58_address, nonce_ns=time.time_ns() - 120 * 10**9)
        resp = await client.post("/v1/submissions", data=body, headers={**stale, "Content-Type": "application/json"})
        assert resp.status == 401  # 120 s old: past the 60 s submission window
        assert (await submit(client, file="missing.gguf", repository="team/private")).status == 422
        assert (await submit(client)).status == 202  # refused attempts count too: this is the 2nd
        resp = await submit(client, sha="c")
        assert resp.status == 429 and int(resp.headers["Retry-After"]) > 0


# ── Seed king (in the spec) ──────────────────────────────────────────────────

def seeded_spec(score=0.6, repository="team/seed", **overrides):
    seed = {"repository": repository, "file": "m.gguf", "file_sha256": f"{int(score * 1000):064x}",
            "huggingface_revision": "b" * 40, "runs": [{"b": "mmlu", "r": f"r{int(score * 1000)}"}]}
    return make_spec_json(start_block=600, seed_king=seed, **overrides)


@pytest.mark.asyncio
async def test_seed_king_is_verified_at_creation_and_crowned_without_a_copy(conn, admin_key, readable):
    async with TestClient(TestServer(make_app(conn))) as client:
        resp = await client.post("/v1/competitions", json=seeded_spec(0.4), headers=AUTH)
        assert resp.status == 422 and "below benchmark floors" in (await resp.json())["error"]
        resp = await client.post("/v1/competitions", json=seeded_spec(repository="team/private"), headers=AUTH)
        assert resp.status == 422 and "public" in (await resp.json())["error"]
        assert store.list_competitions(conn) == []

        assert (await client.post("/v1/competitions", json=seeded_spec(), headers=AUTH)).status == 201
        assert (await client.get("/v1/competitions/comp1")).status == 200
    [king] = store.kings_for_competition(conn, "comp1", 1)
    assert (king["hotkey"], king["final_score"], king["submitted_block"], king["copy_repo"]) == (None, -900.0, 600, None)
    assert store.get_competition(conn, "comp1")["seed_king"]["repository"] == "team/seed"


@pytest.mark.asyncio
async def test_missing_fingerprints_are_taken_from_the_seed_kings_runs(conn, admin_key, readable):
    async with TestClient(TestServer(make_app(conn))) as client:
        spec = seeded_spec(benchmarks=[{"name": "mmlu", "min_score": 0.5}])
        assert (await client.post("/v1/competitions", json=spec, headers=AUTH)).status == 201
    assert store.get_competition(conn, "comp1")["benchmarks"][0]["settings_fingerprint"] == "0123456789abcdef"


@pytest.mark.asyncio
async def test_a_seed_king_with_a_payout_hotkey_is_paid_under_its_metagraph_address(conn, admin_key, readable):
    def with_hotkey(hotkey):
        spec = seeded_spec()
        spec["seed_king"]["hotkey"] = hotkey
        return spec
    polkadot_form = sp_core.ss58_encode(MINER.public_key, 0)
    async with TestClient(TestServer(make_app(conn))) as client:
        resp = await client.post("/v1/competitions", json=with_hotkey("not-a-key"), headers=AUTH)
        assert resp.status == 422 and "ss58" in (await resp.json())["error"]
        assert (await client.post("/v1/competitions", json=with_hotkey(polkadot_form), headers=AUTH)).status == 201
    assert [k["king_hotkey"] for k in store.live_kings(conn, 600)] == [MINER.ss58_address]


@pytest.mark.asyncio
async def test_a_seed_is_replaced_by_deleting_and_recreating_the_version(conn, admin_key, readable):
    async with TestClient(TestServer(make_app(conn))) as client:
        assert (await client.post("/v1/competitions", json=seeded_spec(0.6), headers=AUTH)).status == 201
        assert (await client.delete("/v1/competitions/comp1", headers=AUTH)).status == 200  # a seed is not state
        assert (await client.post("/v1/competitions", json=seeded_spec(0.7), headers=AUTH)).status == 201
    assert [k["final_score"] for k in store.kings_for_competition(conn, "comp1", 1)] == [-900.0]
    assert len(store.submissions_for_competition(conn, "comp1", 1)) == 1


# ── Admin page (wallet-signed create) ────────────────────────────────────────

def future_spec(comp_id="new1", **overrides):
    return make_spec_json(comp_id, start_block=600, **overrides)


async def signed_create(client, spec, keypair=ADMIN):
    body, headers = signed(spec, keypair, "/v1/admin/competitions")
    return await client.post("/v1/admin/competitions", data=body, headers=headers)


@pytest.mark.asyncio
async def test_admin_page_hidden_without_signers(conn, monkeypatch):
    monkeypatch.setattr(validator_settings, "ADMIN_SIGNERS", set())
    async with TestClient(TestServer(make_app(conn))) as client:
        assert (await client.get("/admin")).status == 404
        assert (await signed_create(client, future_spec())).status == 503


@pytest.mark.asyncio
async def test_admin_page_served_with_signers(conn, admin_signers):
    async with TestClient(TestServer(make_app(conn))) as client:
        resp = await client.get("/admin")
        assert resp.status == 200 and resp.headers["X-Frame-Options"] == "DENY"


@pytest.mark.asyncio
async def test_signed_create_never_overwrites(conn, admin_signers):
    async with TestClient(TestServer(make_app(conn))) as client:
        assert (await signed_create(client, future_spec(name="Original"))).status == 201
        assert (await signed_create(client, future_spec(name="Replacement"))).status == 409
    assert store.get_competition(conn, "new1")["name"] == "Original"


@pytest.mark.asyncio
async def test_browser_wrapped_signature_accepted(conn, admin_signers):
    """Sign like a wallet extension's signRaw does: over <Bytes>payload</Bytes>."""
    body = json.dumps(future_spec()).encode()
    nonce = time.time_ns()
    payload = http_auth.build_payload(
        scheme="sr25519", method="POST", path="/v1/admin/competitions", body=body,
        nonce_ns=nonce, sender_ss58=ADMIN.ss58_address, receiver_ss58=LEADER.ss58_address,
    )
    headers = {
        "Content-Type": "application/json",
        http_auth.HEADER_VERSION: "1",
        http_auth.HEADER_HOTKEY: ADMIN.ss58_address,
        http_auth.HEADER_RECEIVER: LEADER.ss58_address,
        http_auth.HEADER_NONCE: str(nonce),
        http_auth.HEADER_SIGNATURE: "0x" + bytes(ADMIN.sign(b"<Bytes>" + payload + b"</Bytes>")).hex(),
    }
    async with TestClient(TestServer(make_app(conn))) as client:
        resp = await client.post("/v1/admin/competitions", data=body, headers=headers)
        assert resp.status == 201, await resp.text()


@pytest.mark.asyncio
async def test_unlisted_signer_is_refused_before_its_nonce_is_stored(conn, admin_signers):
    async with TestClient(TestServer(make_app(conn))) as client:
        body, headers = signed(future_spec(), STRANGER, "/v1/admin/competitions")
        assert (await client.post("/v1/admin/competitions", data=body, headers=headers)).status == 403
    assert (STRANGER.ss58_address, int(headers[http_auth.HEADER_NONCE])) not in api_module._signed_nonces._seen


@pytest.mark.asyncio
async def test_signed_create_accepts_signer_under_other_ss58_prefix(conn, monkeypatch):
    monkeypatch.setattr(validator_settings, "ADMIN_SIGNERS", {sp_core.ss58_encode(ADMIN.public_key, 0)})
    async with TestClient(TestServer(make_app(conn))) as client:
        assert (await signed_create(client, future_spec())).status == 201


@pytest.mark.asyncio
@pytest.mark.parametrize("overrides", [
    {"start_block": 400},                                    # already started
    {"end_block": 550},                                      # ends before it starts
    {"id": "../bad"},
    {"id": "a--b"},                                          # HF rejects '--' in the king copy's repo name
    {"id": "x" * 65},
    {"benchmarks": [{"name": "mmlu", "min_score": 0.1}, {"name": "mmlu", "min_score": 0.2}]},
    {"benchmarks": [{"name": "mmlu", "min_score": 2}]},
    {"benchmarks": [{"name": "mmlu", "min_score": 0}]},       # no fingerprint and no seed king
    {"emission_weight": float("nan")},
    {"competition_type": "gpu_memory_ceiling", "max_gpu_memory_kb": -1},
    {"kl_corpus_id": "c1", "model_repo": "a/b"},             # KL on memory_gated without a gate
])
async def test_signed_create_rejects_bad_specs(conn, admin_signers, overrides):
    async with TestClient(TestServer(make_app(conn))) as client:
        resp = await signed_create(client, {**future_spec(), **overrides})
        assert resp.status == 422, await resp.text()
    assert store.list_competitions(conn) == []


def test_kl_gate_on_memory_gated_is_accepted():
    spec = CompetitionSpec(**future_spec(kl_corpus_id="c1", model_repo="a/b", min_kl_score=0.8))
    assert creation_errors(spec, BLOCK) == []
