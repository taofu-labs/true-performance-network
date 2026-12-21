"""One competition's life through the real leader API and loop: seed king,
signed submissions, crowning, weights, a new version resetting the hill."""
import json
import tempfile
from pathlib import Path

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from bittensor import http_auth, sp_core

from common import settings as common_settings
from common.models.competition import CompetitionSpec
from competition.benchmark_client import RunStatus, RunStatusCode
from kl_run import KL_RUN, KL_RUN_ID, KL_SPEC, kl_status
from validator import api as api_module
from validator import settings as validator_settings
from validator import store
from validator.validator import Validator


def _keypair():
    return sp_core.Keypair.create_from_mnemonic(sp_core.Keypair.generate_mnemonic(12), sp_core.CRYPTO_SR25519)


LEADER, OWNER, ALICE, BOB = _keypair(), _keypair(), _keypair(), _keypair()
AUTH = {"Authorization": "Bearer k"}


class Chain:
    """Subtensor and metagraph in one: uid 0 is the owner (burn), then miners."""
    block_now = 500
    hotkeys = [OWNER.ss58_address, ALICE.ss58_address, BOB.ss58_address]

    def block(self):
        return self.block_now


class Coordinator:
    """Run "r<score*1000>" scores that."""

    def poll(self, run_id):
        if run_id == KL_RUN_ID:
            return kl_status("miner/model", ["m.gguf"])
        return RunStatus(
            run_id=run_id, status=RunStatusCode.COMPLETED, scores={"mmlu": int(run_id[1:]) / 1000},
            repo="miner/model", revision="b" * 40, model_files=["m.gguf"], benchmarks=["mmlu"],
            benchmark_preset=("comp", 1),
        )


class Wallet:
    class hotkey:
        ss58_address = LEADER.ss58_address


@pytest.fixture
def leader(monkeypatch):
    monkeypatch.setattr(common_settings, "BITTENSOR", False)
    monkeypatch.setattr(common_settings, "VALIDATOR_MODE", "leader", raising=False)
    monkeypatch.setattr(validator_settings, "ADMIN_API_KEY", "k")
    monkeypatch.setattr(api_module, "check_file_readable", lambda *a: True)
    db_path = Path(tempfile.mkstemp(suffix=".db")[1])
    monkeypatch.setattr(store, "validator_db_path", lambda: db_path)
    chain = Chain()
    v = Validator(wallet=Wallet(), subtensor=chain, metagraph=chain)
    v._coordinator = Coordinator()
    v.block_cache_seconds = 0  # the test moves the chain between calls
    return v


def spec(**overrides):
    return {"id": "comp1", "name": "c", "start_block": 600,
            "competition_type": "gpu_memory_ceiling", "max_gpu_memory_kb": 10 ** 6, **KL_SPEC,
            "preset": {"id": "comp", "version": 1}, "benchmarks": [{"name": "mmlu", "min_score": 0.5}], **overrides}


def payload(run_id, version=1):
    return {"competition_id": "comp1", "version": version, "runs": [{"b": "mmlu", "r": run_id}, KL_RUN],
            "repository": "miner/model", "file": "m.gguf", "file_sha256": f"{run_id[1:]:0>64}",
            "huggingface_revision": "b" * 40}


async def submit(client, keypair, run_id, version=1):
    body = json.dumps(payload(run_id, version)).encode()
    headers = http_auth.sign(keypair, method="POST", path="/v1/submissions", body=body,
                             receiver_ss58=LEADER.ss58_address)
    resp = await client.post("/v1/submissions", data=body, headers={**headers, "Content-Type": "application/json"})
    assert resp.status == 202, await resp.text()
    return (await resp.json())["submission_id"]


async def weights(v):
    sent = []

    async def capture(weights):
        sent.append(weights)
    v.set_weights = capture
    await v._compute_and_set_aggregate_weights(v.subtensor.block_now)
    return sent[0]


@pytest.mark.asyncio
async def test_competition_lifecycle(leader):
    app = web.Application()
    leader.routes(app)
    async with TestClient(TestServer(app)) as client:
        seed = {k: v for k, v in payload("r600").items() if k not in ("competition_id", "version")}
        assert (await client.post("/v1/competitions", json=spec(seed_king=seed), headers=AUTH)).status == 201

        leader.subtensor.block_now = 1000  # live: the seed holds the hill, its share burns
        assert await weights(leader) == {0: 1.0}

        alice = await submit(client, ALICE, "r700")   # +16.7% over the seed
        bob = await submit(client, BOB, "r705")       # +0.7% over Alice: not enough
        await leader.evaluate_pending(CompetitionSpec.model_validate(store.get_competition(leader._db, "comp1")), current_block=1000)
        assert store.get_submission(leader._db, alice)["status"] == "king"
        assert store.get_submission(leader._db, bob)["status"] == "evaluated"
        assert await weights(leader) == {1: 1.0}

        kings = await (await client.get("/v1/follower/kings")).json()
        assert kings["kings"] == [{"competition_id": "comp1", "version": 1, "emission_weight": 1.0,
                                   "king_hotkey": ALICE.ss58_address}]

        # v2 replaces v1: v1 closes where v2 starts, v2's hill starts empty, Bob takes it.
        new_version = {"spec": spec(start_block=1100), "close_previous": True}
        assert (await client.post("/v1/competitions/comp1/versions", json=new_version, headers=AUTH)).status == 201
        leader.subtensor.block_now = 1200
        assert await weights(leader) == {0: 1.0}
        await submit(client, BOB, "r600", version=2)
        await leader.evaluate_pending(CompetitionSpec.model_validate(store.get_competition(leader._db, "comp1")), current_block=1200)
        assert await weights(leader) == {2: 1.0}
