import asyncio
import time
import tempfile
from pathlib import Path

import pytest

from common import settings as common_settings
from common.models.competition import CompetitionSpec
from common.models.submission import BenchmarkRun, MinerSubmission
from competition.benchmark_client import RunStatus, RunStatusCode
from kl_run import KL_RUN, KL_RUN_ID, KL_SPEC, kl_status
from validator import settings as validator_settings
from validator import store
from validator.validator import Validator


class FakeWallet:
    def __init__(self, ss58="5FakeHotkey"):
        class _Hotkey:
            ss58_address = ss58
        self.hotkey = _Hotkey()


class FakeValidatorNeuron:
    def __init__(self, uid, alpha_stake):
        self.uid = uid

        class _Stake:
            alpha = alpha_stake
        self.total_stake = _Stake()


class FakeMetagraph:
    def __init__(self, hotkeys, uids, stake, weights, validator_permit):
        self.hotkeys = hotkeys
        self.validators = [
            FakeValidatorNeuron(uid, s)
            for uid, s, permit in zip(uids, stake, validator_permit)
            if permit
        ]
        self._weight_rows = {uid: dict(zip(uids, row)) for uid, row in zip(uids, weights)}


class FakeWeightsNamespace:
    def __init__(self, rows):
        self._rows = rows

    def weights(self, netuid):
        return self._rows


class FakeSubnetsNamespace:
    def __init__(self, metagraph):
        self._metagraph = metagraph

    def metagraph(self, netuid):
        return self._metagraph


class FakeSubtensor:
    def __init__(self, metagraph=None):
        self._metagraph = metagraph
        self.subnets = FakeSubnetsNamespace(metagraph)
        self.weights = FakeWeightsNamespace(metagraph._weight_rows if metagraph else {})

    def block(self):
        return 123


def make_validator(monkeypatch, metagraph=None, mode="leader"):
    monkeypatch.setattr(common_settings, "BITTENSOR", False)
    monkeypatch.setattr(common_settings, "VALIDATOR_MODE", mode, raising=False)
    # Each test gets its own DB file — store.init_db() caches connections by
    # path at module scope, so without this every test in this file would
    # share (and pollute) the same on-disk validator.db.
    db_path = Path(tempfile.mkstemp(suffix=".db")[1])
    monkeypatch.setattr(store, "validator_db_path", lambda: db_path)
    return Validator(
        wallet=FakeWallet(),
        subtensor=FakeSubtensor(metagraph=metagraph),
        metagraph=metagraph,
    )



def test_copy_weights_from_chain_stake_weighted_average(monkeypatch):
    metagraph = FakeMetagraph(
        hotkeys=["hk0", "hk1"],
        uids=[0, 1],
        stake=[1.0, 3.0],
        weights=[[0.5, 0.5], [0.2, 0.8]],
        validator_permit=[True, True],
    )
    v = make_validator(monkeypatch, metagraph=metagraph)
    result = v.copy_weights_from_chain()
    # validator 0 (stake 1, weight 0.25) row [0.5, 0.5]; validator 1 (stake 3, weight 0.75) row [0.2, 0.8]
    assert result[0] == pytest.approx(0.25 * 0.5 + 0.75 * 0.2)
    assert result[1] == pytest.approx(0.25 * 0.5 + 0.75 * 0.8)



@pytest.mark.asyncio
async def test_set_weights_skips_when_bittensor_disabled(monkeypatch):
    v = make_validator(monkeypatch)
    monkeypatch.setattr(common_settings, "BITTENSOR", False)
    await v.set_weights(weights={0: 1.0})  # must not raise, no wallet/subtensor calls needed



# ── King of the hill ─────────────────────────────────────────────────────────

DECAY = 72 * 3600 // 12


def make_spec(**overrides):
    return CompetitionSpec(**{"id": "comp1", "name": "comp1", "start_block": 0, "preset": {"id": "comp", "version": 1}, 
                              "benchmarks": [{"name": "mmlu", "min_score": 0.5}],
                              "competition_type": "gpu_memory_ceiling", "max_gpu_memory_kb": 10 ** 6, **KL_SPEC, **overrides})


class ScriptedCoordinator:
    """Each run id names its score: "r<score*1000>", e.g. r600 scores 0.6."""
    down = False

    def poll(self, run_id):
        if self.down:
            raise ConnectionError("coordinator down")
        if run_id == KL_RUN_ID:
            return kl_status("user/repo", ["m.gguf"])
        return RunStatus(
            run_id=run_id, status=RunStatusCode.COMPLETED, scores={"mmlu": int(run_id[1:]) / 1000},
            repo="user/repo", revision="b" * 40, model_files=["m.gguf"], benchmarks=["mmlu"],
            benchmark_preset=("comp", 1),
        )


@pytest.fixture
def leader(monkeypatch):
    v = make_validator(monkeypatch)
    v._coordinator = ScriptedCoordinator()
    store.insert_competition(v._db, make_spec())
    return v


def queue(v, score, block, hotkey="hk1", hf_token=None):
    submission = MinerSubmission(
        competition_id="comp1", version=1, runs=[BenchmarkRun(b="mmlu", r=f"r{int(score * 1000)}"), BenchmarkRun(**KL_RUN)],
        repository="user/repo", file="m.gguf", file_sha256=f"{int(score * 1000):064x}",
        huggingface_revision="b" * 40, hf_token=hf_token,
    )
    return store.insert_submission(v._db, submission, hotkey, submitted_block=block)


def outcome(v, sid):
    row = store.get_submission(v._db, sid)
    return row["status"], row["failure_reason"]


@pytest.mark.asyncio
async def test_hill_is_taken_in_submission_order_against_the_decaying_bar(leader):
    first = queue(leader, 0.50, block=10, hotkey="hk1")
    second = queue(leader, 0.60, block=20, hotkey="hk2")          # +20%: needs only the 1% floor
    too_soon = queue(leader, 0.70, block=20, hotkey="hk3")        # +16.7% < the 20% lead just set
    later = queue(leader, 0.67, block=20 + DECAY // 2, hotkey="hk4")  # bar decayed to 10%: +11.7%

    await leader.evaluate_pending(make_spec(), current_block=10 ** 6)

    assert outcome(leader, first) == ("king", None)
    assert outcome(leader, second) == ("king", None)
    assert outcome(leader, too_soon) == ("evaluated", "needed 20.00% over the king, got 16.67%")
    assert outcome(leader, later) == ("king", None)
    kings = store.kings_for_competition(leader._db, "comp1", 1)
    assert [k["hotkey"] for k in kings] == ["hk1", "hk2", "hk4"]
    assert store.get_submission(leader._db, too_soon)["verified_scores"] == {"mmlu": 0.7, "kl": 1.0}


@pytest.mark.asyncio
async def test_a_rejected_submission_does_not_block_the_queue(leader):
    below_floor = queue(leader, 0.40, block=10)
    good = queue(leader, 0.60, block=20, hotkey="hk2")
    await leader.evaluate_pending(make_spec(), current_block=100)
    assert outcome(leader, below_floor)[0] == "rejected"
    assert outcome(leader, good) == ("king", None)
    assert {r["benchmark_name"]: r["score"] for r in store.benchmark_results_for_submission(leader._db, below_floor)}["mmlu"] == 0.4


@pytest.mark.asyncio
async def test_a_coordinator_outage_stops_the_queue_without_rejecting(leader):
    first, second = queue(leader, 0.6, block=10), queue(leader, 0.7, block=20, hotkey="hk2")
    leader._coordinator.down = True
    await leader.evaluate_pending(make_spec(), current_block=100)
    assert outcome(leader, first) == outcome(leader, second) == ("pending", None)


@pytest.mark.asyncio
async def test_the_seed_king_is_the_model_to_beat(leader):
    seed = MinerSubmission(
        competition_id="comp1", version=1, runs=[BenchmarkRun(b="mmlu", r="r600")], repository="team/seed",
        file="m.gguf", file_sha256="f" * 64, huggingface_revision="b" * 40,
    )
    store.insert_seed_king(leader._db, seed, None, start_block=0, final_score=0.6, measured_memory_kb=900,
                           verified_scores={"mmlu": 0.6})
    tied, small, enough = queue(leader, 0.600, block=5), queue(leader, 0.605, block=6, hotkey="hk2"), \
        queue(leader, 0.606, block=7, hotkey="hk3")
    await leader.evaluate_pending(make_spec(), current_block=100)
    assert [outcome(leader, s)[0] for s in (tied, small, enough)] == ["evaluated", "evaluated", "king"]


@pytest.mark.asyncio
async def test_leader_loop_evaluates_live_versions_unless_paused(monkeypatch, leader):
    sid = queue(leader, 0.6, block=10)
    store.set_paused(leader._db, "comp1", 1, True)
    await _run_one_leader_tick(monkeypatch, leader, make_spec(), current_block=100)
    assert outcome(leader, sid) == ("pending", None)

    store.set_paused(leader._db, "comp1", 1, False)
    await _run_one_leader_tick(monkeypatch, leader, make_spec(), current_block=100)
    assert outcome(leader, sid) == ("king", None)


def test_a_closed_version_is_still_evaluated_but_a_future_one_is_not(leader):
    store.update_competition(leader._db, make_spec(end_block=150))
    store.insert_competition(leader._db, make_spec(version=2, start_block=300))
    assert [(s.version, s.end_block) for s in leader._started_specs(200)] == [(1, 150)]


@pytest.fixture
def hf(monkeypatch):
    """Copies on, HF faked: records copies and publishes, can be made to fail."""
    from competition import king_repo
    monkeypatch.setattr(validator_settings, "HF_KING_ORG", "tpn")
    monkeypatch.setattr(validator_settings, "HF_KING_TOKEN", "write")
    hub = {"copies": [], "cards": [], "published": [], "fail": None}

    def copy_king(repo, file, revision, sha, token, dest, card, write_token):
        if hub["fail"]:
            raise hub["fail"]
        hub["copies"].append((dest, token))
        hub["cards"].append(card)
    monkeypatch.setattr(king_repo, "copy_king", copy_king)
    monkeypatch.setattr(king_repo, "publish", lambda dest, token: hub["published"].append(dest))
    return hub


@pytest.mark.asyncio
async def test_a_new_king_is_copied_private_then_published_after_its_window(leader, hf, monkeypatch):
    queue(leader, 0.6, block=10, hf_token="hf_read")
    monkeypatch.setattr("validator.validator.get_current_block", lambda _: 150)  # the copy took 50 blocks
    await leader.evaluate_pending(make_spec(), current_block=100)
    assert hf["copies"] == [("tpn/tpn-comp1-v1-w1", "hf_read")]
    [king] = store.kings_for_competition(leader._db, "comp1", 1)
    assert (king["crowned_block"], king["publish_at_block"]) == (150, 150 + make_spec().king_private_blocks)

    second = queue(leader, 0.9, block=200, hotkey="hk2")  # dethroned before its window ends: still published
    monkeypatch.setattr("validator.validator.get_current_block", lambda _: 200)
    await leader.evaluate_pending(make_spec(), current_block=200)
    assert hf["copies"][-1][0] == "tpn/tpn-comp1-v1-w2"
    await leader.publish_due_kings(king["publish_at_block"] - 1)
    assert hf["published"] == []
    await leader.publish_due_kings(king["publish_at_block"])
    await leader.publish_due_kings(king["publish_at_block"] + 1)
    assert hf["published"] == ["tpn/tpn-comp1-v1-w1"]
    assert store.get_hf_token(leader._db, second) is None


@pytest.mark.asyncio
async def test_a_king_copy_gets_the_coordinators_card_or_the_template_when_it_fails(leader, hf):
    asked = []

    def card(run_ids, overrides):
        asked.append((run_ids, overrides))
        if len(asked) > 1:
            raise ConnectionError("coordinator down")
        return "# coordinator card"
    leader._coordinator.model_card = card

    queue(leader, 0.6, block=10)
    await leader.evaluate_pending(make_spec(model_repo="org/base"), current_block=100)
    [(run_ids, overrides)] = asked
    assert run_ids == ["r600", KL_RUN_ID]
    assert (overrides["name"], overrides["repo"], overrides["base_model"]) == (
        "tpn-comp1-v1-w1", "tpn/tpn-comp1-v1-w1", "org/base")
    assert "generated by True Performance Network" in overrides["description"]
    assert "hk1" not in overrides["description"]
    assert "Scored KL" in overrides["description"]
    assert hf["cards"] == ["# coordinator card"]

    queue(leader, 0.9, block=20, hotkey="hk2")
    await leader.evaluate_pending(make_spec(), current_block=200)
    assert hf["copies"][-1][0] == "tpn/tpn-comp1-v1-w2"
    assert "# comp1 v1 king" in hf["cards"][-1] and "hk2" not in hf["cards"][-1]


@pytest.mark.asyncio
async def test_an_unreadable_would_be_king_is_rejected_and_an_hf_outage_waits(leader, hf):
    from competition.king_repo import KingRepoAccessError
    gone, waiting = queue(leader, 0.6, block=10), queue(leader, 0.7, block=20, hotkey="hk2")
    hf["fail"] = KingRepoAccessError("repo gone")
    await leader.evaluate_pending(make_spec(), current_block=100)
    assert outcome(leader, gone) == outcome(leader, waiting) == ("rejected", "repo gone")

    pending = queue(leader, 0.8, block=30, hotkey="hk3", hf_token="hf_read")
    hf["fail"] = ConnectionError("hub down")
    for _ in range(2):
        await leader.evaluate_pending(make_spec(), current_block=100)
    assert outcome(leader, pending) == ("pending", None)
    await leader.evaluate_pending(make_spec(), current_block=100)
    assert outcome(leader, pending) == ("rejected", "copying the model failed 3 times")
    assert store.get_hf_token(leader._db, pending) is None
    assert store.kings_for_competition(leader._db, "comp1", 1) == []


# ── Weights ──────────────────────────────────────────────────────────────────

def metagraph_of(*hotkeys):
    n = len(hotkeys)
    return FakeMetagraph(hotkeys=list(hotkeys), uids=list(range(n)), stake=[1.0] * n,
                         weights=[[0.0] * n] * n, validator_permit=[False] * n)


def crown_king(v, competition_id, hotkey):
    submission = MinerSubmission(
        competition_id=competition_id, version=1, runs=[BenchmarkRun(b="mmlu", r="r1")], repository="u/r",
        file="m.gguf", file_sha256="a" * 64, huggingface_revision="b" * 40,
    )
    sid = store.insert_submission(v._db, submission, hotkey, submitted_block=1)
    store.crown(v._db, sid, 1, 0.6, 900)


def capture_weights(monkeypatch, v):
    sent = []

    async def fake_set_weights(weights):
        sent.append(weights)
    monkeypatch.setattr(v, "set_weights", fake_set_weights)
    return sent


@pytest.mark.asyncio
async def test_leader_pays_live_kings_and_burns_the_rest(monkeypatch):
    v = make_validator(monkeypatch, metagraph=metagraph_of("owner", "hk1", "hk2", "hk3"))
    for spec in (make_spec(id="a", emission_weight=0.5), make_spec(id="seeded", emission_weight=0.2),
                 make_spec(id="empty", emission_weight=0.1), make_spec(id="closed", end_block=50)):
        store.insert_competition(v._db, spec)
    crown_king(v, "a", "hk1")
    crown_king(v, "seeded", None)
    crown_king(v, "closed", "hk2")
    sent = capture_weights(monkeypatch, v)

    await v._compute_and_set_aggregate_weights(current_block=100)
    assert sent == [{1: 0.5, 0: pytest.approx(0.5)}]


@pytest.mark.asyncio
async def test_no_live_competition_burns_everything(monkeypatch):
    v = make_validator(monkeypatch, metagraph=metagraph_of("owner", "hk1"))
    store.insert_competition(v._db, make_spec(id="closed", end_block=50))
    crown_king(v, "closed", "hk1")
    store.insert_competition(v._db, make_spec(id="future", start_block=1000))
    sent = capture_weights(monkeypatch, v)
    await v._compute_and_set_aggregate_weights(current_block=100)
    assert sent == [{0: pytest.approx(1.0)}]


@pytest.mark.asyncio
async def test_follower_pays_the_kings_the_leader_reports(monkeypatch):
    monkeypatch.setattr(validator_settings, "LEADER_VALIDATOR_URL", "http://leader.local")
    v = make_validator(monkeypatch, metagraph=metagraph_of("owner", "hk1"), mode="follower")
    monkeypatch.setattr(v._leader_client, "get_kings", lambda: [
        {"competition_id": "a", "version": 2, "emission_weight": 0.6, "king_hotkey": "hk1"},
    ])
    sent = capture_weights(monkeypatch, v)
    await v._compute_and_set_aggregate_weights(current_block=100)
    assert sent == [{1: 0.6, 0: pytest.approx(0.4)}]


async def _run_one_leader_tick(monkeypatch, v, spec, current_block):
    """Drive exactly one _leader_loop iteration.

    The loop is infinite and always sleeps in its finally block, so the sleep
    is what we hijack to break out after the first pass.
    """
    monkeypatch.setattr("validator.validator.get_current_block", lambda subtensor: current_block)
    monkeypatch.setattr(v, "_started_specs", lambda block: [spec])

    async def stop_after_first_tick(_seconds):
        raise asyncio.CancelledError

    monkeypatch.setattr(asyncio, "sleep", stop_after_first_tick)
    with pytest.raises(asyncio.CancelledError):
        await v._leader_loop()



def test_serve_axon_publishes_placeholder_and_swallows_errors(monkeypatch):
    import bittensor as bt

    v = make_validator(monkeypatch)
    monkeypatch.setattr(common_settings, "BITTENSOR", True)
    calls = []

    class Result:
        success = True
        message = "Success"

    def record(intent, wallet):
        calls.append(intent)
        return Result()
    v.subtensor.execute = record
    v.serve_axon()
    assert isinstance(calls[0], bt.ServeAxon)
    assert calls[0].ip == "0.0.0.0"
    assert calls[0].netuid == int(common_settings.NETUID)

    def boom(intent, wallet):
        raise RuntimeError("rate limited")
    v.subtensor.execute = boom
    v.serve_axon()  # must not raise

    Result.success = False
    v.subtensor.execute = lambda intent, wallet: Result()
    v.serve_axon()  # chain rejection logs, doesn't raise


@pytest.mark.asyncio
async def test_a_dropped_weights_extrinsic_is_retried_once(monkeypatch):
    import bittensor as bt

    v = make_validator(monkeypatch, metagraph=FakeMetagraph(hotkeys=["hk0"], uids=[0], stake=[1.0],
                                                             weights=[[1.0]], validator_permit=[True]))
    monkeypatch.setattr(common_settings, "BITTENSOR", True)
    real_sleep = asyncio.sleep
    monkeypatch.setattr(asyncio, "sleep", lambda s: real_sleep(0))
    outcomes = [bt.ChainError("Extrinsic invalid: {'invalid': None}"), "ok",
                bt.ChainError("Invalid Transaction: Custom error: 15")]
    calls = []

    def fake_set_weights(*args, **kwargs):
        calls.append(args)
        out = outcomes.pop(0)
        if isinstance(out, Exception):
            raise out
        return type("R", (), {"success": True})()
    monkeypatch.setattr(bt, "set_weights", fake_set_weights)
    await v.set_weights({0: 1.0})
    assert len(calls) == 2
    await v.set_weights({0: 1.0})  # a rate-limit refusal is not retried
    assert len(calls) == 3


@pytest.mark.asyncio
async def test_a_follower_copies_chain_weights_while_the_leader_is_down(monkeypatch):
    import requests

    monkeypatch.setattr(validator_settings, "LEADER_VALIDATOR_URL", "http://leader")
    v = make_validator(monkeypatch, mode="follower")

    class DownLeader:
        def get_kings(self):
            raise requests.ConnectionError("refused")
    v._leader_client = DownLeader()
    monkeypatch.setattr("validator.validator.get_current_block", lambda subtensor: 100)
    monkeypatch.setattr(v, "copy_weights_from_chain", lambda: {3: 1.0})
    sent = capture_weights(monkeypatch, v)

    async def stop_after_first_tick(_seconds):
        raise asyncio.CancelledError
    monkeypatch.setattr(asyncio, "sleep", stop_after_first_tick)
    with pytest.raises(asyncio.CancelledError):
        await v.weight_loop()
    assert sent == [{3: 1.0}]


@pytest.mark.asyncio
async def test_a_slow_weight_push_does_not_stall_the_event_loop(monkeypatch):
    import bittensor as bt

    v = make_validator(monkeypatch, metagraph=FakeMetagraph(hotkeys=["hk0"], uids=[0], stake=[1.0],
                                                             weights=[[1.0]], validator_permit=[True]))
    monkeypatch.setattr(common_settings, "BITTENSOR", True)
    monkeypatch.setattr(bt, "set_weights", lambda *a, **k: time.sleep(0.3) or type("R", (), {"success": True})())
    ticks = []

    async def ticker():
        while True:
            ticks.append(1)
            await asyncio.sleep(0.01)
    task = asyncio.create_task(ticker())
    await v.set_weights({0: 1.0})
    task.cancel()
    assert len(ticks) > 10  # the API and the other loops kept running during finalization
