import json
import pathlib

import pytest

from common.models.competition import BenchmarkPreset, BenchmarkTask, CompetitionSpec
from common.models.submission import BenchmarkRun, MinerSubmission
from competition.benchmark_client import RunStatus, RunStatusCode, _extract_model_identity
from validator import scorer, store


PRESET = BenchmarkPreset(id="comp", version=1)


def make_spec(**overrides) -> CompetitionSpec:
    fields = dict(
        id="comp1", name="comp1", start_block=0, preset={"id": "comp", "version": 1},
        benchmarks=[BenchmarkTask(name="mmlu", min_score=0.5)],
    )
    fields.update(overrides)
    return CompetitionSpec(**fields)


def make_submission(**overrides) -> MinerSubmission:
    fields = dict(
        competition_id="comp1",
        version=1,
        runs=[BenchmarkRun(b="mmlu", r="r100")],
        repository="user/repo",
        file="model.gguf",
        file_sha256="a" * 64,
        huggingface_revision="b" * 40,
    )
    fields.update(overrides)
    return MinerSubmission(**fields)


def make_status(**overrides) -> RunStatus:
    """A run that verifies cleanly against make_submission()."""
    fields = dict(
        run_id="r100",
        status=RunStatusCode.COMPLETED,
        scores={"mmlu": 0.8},
        repo="user/repo",
        revision="b" * 40,
        model_files=["model.gguf"],
        file_hashes={"model.gguf": ("sha256", "a" * 64)},
        benchmarks=["mmlu"],
        item_status={"mmlu": "completed"},
        measured_memory_bytes=900 * 1024,
        benchmark_preset=("comp", 1),
    )
    fields.update(overrides)
    return RunStatus(**fields)


class StubCoordinator:
    """Returns a canned status per run id; records what was polled."""

    def __init__(self, by_run_id: dict):
        self._by_run_id = by_run_id
        self.polled = []

    def poll(self, run_id):
        self.polled.append(run_id)
        status = self._by_run_id.get(run_id)
        if status is None:
            raise RuntimeError(f"unknown run {run_id}")
        return status


# ---------------------------------------------------------------------------
# verify_run — binding a miner-supplied run to the committed model
#
# This is the security core of the rework: without it a run id proves nothing,
# and a miner can benchmark a strong model while committing a weak one.
# ---------------------------------------------------------------------------

def test_verify_run_accepts_matching_run():
    result = scorer.verify_run(make_submission(), "mmlu", "r100", make_status(), PRESET)
    assert result.ok is True
    assert result.score == 0.8
    assert result.reason == ""


def test_verify_run_rejects_repo_mismatch():
    """The headline attack: benchmark one repo, commit another."""
    status = make_status(repo="attacker/strong-model")
    result = scorer.verify_run(make_submission(), "mmlu", "r100", status, PRESET)
    assert result.ok is False
    assert result.score == 0.0
    assert "repo mismatch" in result.reason
    # The repo the run actually used is recorded, so the rejection is legible
    # without re-querying the coordinator.
    assert result.repo == "attacker/strong-model"


def test_verify_run_repo_comparison_is_case_insensitive():
    """HF repo ids are case-insensitive; a case difference is not an attack."""
    status = make_status(repo="User/Repo")
    assert scorer.verify_run(make_submission(), "mmlu", "r100", status, PRESET).ok is True


def test_verify_run_rejects_revision_mismatch():
    """Same repo, different commit — the miner benchmarked another version."""
    status = make_status(revision="c" * 40)
    result = scorer.verify_run(make_submission(), "mmlu", "r100", status, PRESET)
    assert result.ok is False
    assert "revision mismatch" in result.reason


def test_verify_run_rejects_when_committed_file_not_in_run():
    """Same repo and revision, but the run loaded a different .gguf — the
    second form of the substitution attack, within one repo."""
    status = make_status(model_files=["other-model.gguf"], file_hashes={})
    result = scorer.verify_run(make_submission(), "mmlu", "r100", status, PRESET)
    assert result.ok is False
    assert "not among run's model files" in result.reason
    assert "other-model.gguf" in result.reason


def test_verify_run_rejects_sha256_mismatch():
    status = make_status(file_hashes={"model.gguf": ("sha256", "f" * 64)})
    result = scorer.verify_run(make_submission(), "mmlu", "r100", status, PRESET)
    assert result.ok is False
    assert "file hash mismatch" in result.reason


def test_verify_run_skips_hash_check_for_non_sha256_algorithms():
    """HF serves a true content sha256 only for LFS files; `xet` and
    `git_blob` values are not comparable to the miner's file_sha256. Repo +
    revision + path already pin the content (and a king's copy rehashes the
    real file), so a non-sha256 algorithm must skip the check, not fail the run."""
    for algorithm in ("xet", "git_blob"):
        status = make_status(file_hashes={"model.gguf": (algorithm, "not-a-sha256")})
        result = scorer.verify_run(make_submission(), "mmlu", "r100", status, PRESET)
        assert result.ok is True, f"{algorithm} should skip the hash check"



def test_verify_run_rejects_when_benchmark_not_covered_by_run():
    """A valid run for the wrong benchmark cannot be reused for this one."""
    status = make_status(benchmarks=["gsm8k"], item_status={"gsm8k": "completed"})
    result = scorer.verify_run(make_submission(), "mmlu", "r100", status, PRESET)
    assert result.ok is False
    assert "does not cover benchmark" in result.reason


def test_verify_run_rejects_failed_benchmark_item_in_suite():
    """A partially completed suite is terminal overall, but a child that
    failed must not be scored from whatever the parent reported."""
    status = make_status(
        benchmarks=["mmlu", "gsm8k"],
        item_status={"mmlu": "failed", "gsm8k": "completed"},
    )
    result = scorer.verify_run(make_submission(), "mmlu", "r100", status, PRESET)
    assert result.ok is False
    assert "did not complete in run" in result.reason


@pytest.mark.parametrize("preset, shown", [
    (("other", 1), "other@1"),
    (("comp", 2), "comp@2"),
    (("comp", None), "comp@None"),
    (None, "no preset"),
])
def test_verify_run_rejects_a_run_not_ordered_with_the_competitions_preset_version(preset, shown):
    result = scorer.verify_run(make_submission(), "mmlu", "r100", make_status(benchmark_preset=preset), PRESET)
    assert result.ok is False and result.score == 0.0
    assert f"run used {shown}, not the competition's preset comp@1" in result.reason


def test_verify_run_rejects_a_fluid_practice_run():
    result = scorer.verify_run(make_submission(), "mmlu", "r100", make_status(fluid_practice=True), PRESET)
    assert result.ok is False and "practice" in result.reason


def test_verify_run_rejects_failed_run():
    status = make_status(status=RunStatusCode.FAILED, failure_reason="out of memory")
    result = scorer.verify_run(make_submission(), "mmlu", "r100", status, PRESET)
    assert result.ok is False
    assert "out of memory" in result.reason


def test_verify_run_rejects_still_running_run():
    """Runs must be complete when the submission is evaluated."""
    status = make_status(status=RunStatusCode.RUNNING, scores={})
    result = scorer.verify_run(make_submission(), "mmlu", "r100", status, PRESET)
    assert result.ok is False
    assert "not complete" in result.reason


def test_verify_run_rejects_run_without_model_identity():
    """A coordinator response with no model_source cannot be bound to
    anything, so it must not be trusted by default."""
    status = make_status(repo=None)
    result = scorer.verify_run(make_submission(), "mmlu", "r100", status, PRESET)
    assert result.ok is False
    assert "no model identity" in result.reason


def test_verify_run_rejects_completed_run_missing_the_score():
    status = make_status(scores={})
    result = scorer.verify_run(make_submission(), "mmlu", "r100", status, PRESET)
    assert result.ok is False
    assert "no score" in result.reason


# ---------------------------------------------------------------------------
# verify_candidate_runs
# ---------------------------------------------------------------------------

def test_verify_candidate_runs_covers_every_spec_benchmark():
    spec = make_spec(benchmarks=[
        BenchmarkTask(name="mmlu", min_score=0.5),
        BenchmarkTask(name="gsm8k", min_score=0.5),
    ])
    submission = make_submission(runs=[
        BenchmarkRun(b="mmlu", r="r100"),
        BenchmarkRun(b="gsm8k", r="r200"),
    ])
    coordinator = StubCoordinator({
        "r100": make_status(),
        "r200": make_status(run_id="r200", scores={"gsm8k": 0.6},
                            benchmarks=["gsm8k"], item_status={"gsm8k": "completed"}),
    })

    results = scorer.verify_candidate_runs(submission, spec, coordinator)
    assert {r.benchmark for r in results} == {"mmlu", "gsm8k"}
    assert all(r.ok for r in results)


def test_verify_candidate_runs_scores_zero_for_missing_run_id():
    """A benchmark the miner submitted no run for scores 0.0 — floors decide
    whether that is survivable, per decision 6."""
    spec = make_spec(benchmarks=[
        BenchmarkTask(name="mmlu", min_score=0.5),
        BenchmarkTask(name="gsm8k", min_score=0.5),
    ])
    submission = make_submission(runs=[BenchmarkRun(b="mmlu", r="r100")])
    coordinator = StubCoordinator({"r100": make_status()})

    results = {r.benchmark: r for r in scorer.verify_candidate_runs(submission, spec, coordinator)}
    assert results["gsm8k"].ok is False
    assert results["gsm8k"].score == 0.0
    assert "no run id submitted" in results["gsm8k"].reason
    assert coordinator.polled == ["r100"]  # no wasted call for the missing one


def test_verify_candidate_runs_ignores_runs_for_benchmarks_not_in_spec():
    """A miner submitting extra run ids cannot add benchmarks to the
    competition — only the spec's benchmarks are ever scored."""
    submission = make_submission(runs=[
        BenchmarkRun(b="mmlu", r="r100"),
        BenchmarkRun(b="not_in_spec", r="r999"),
    ])
    coordinator = StubCoordinator({"r100": make_status()})

    results = scorer.verify_candidate_runs(submission, make_spec(), coordinator)
    assert [r.benchmark for r in results] == ["mmlu"]
    assert "r999" not in coordinator.polled


def test_verify_candidate_runs_marks_an_unreachable_coordinator_transient():
    [result] = scorer.verify_candidate_runs(make_submission(), make_spec(), StubCoordinator({}))
    assert result.transient and not result.ok


@pytest.mark.parametrize("code, transient", [(404, False), (400, False), (403, True), (502, True)])
def test_an_unknown_run_id_rejects_but_our_key_or_an_outage_retries(code, transient):
    import requests

    class Coordinator:
        def poll(self, run_id):
            response = requests.Response()
            response.status_code = code
            raise requests.HTTPError(f"{code}", response=response)
    [result] = scorer.verify_candidate_runs(make_submission(), make_spec(), Coordinator())
    assert result.transient is transient and not result.ok


# ---------------------------------------------------------------------------
# evaluate_submission — gates
# ---------------------------------------------------------------------------

def evaluate(spec=None, kl=None, **status_overrides) -> scorer.Evaluation:
    """mmlu run r100 plus KL run r1351 (x0.8646), the KL run reporting 900 KB."""
    coordinator = StubCoordinator({
        "r100": make_status(**status_overrides),
        "r1351": make_kl_status(**{"measured_memory_bytes": 900 * 1024, **(kl or {})}),
    })
    submission = make_submission(runs=[BenchmarkRun(b="mmlu", r="r100"), BenchmarkRun(b="kl", r="r1351")])
    return scorer.evaluate_submission(submission, spec or make_spec(**KL_SPEC_FIELDS), coordinator)


def test_evaluate_scores_a_passing_submission():
    ev = evaluate()
    assert (ev.ok, ev.measured_memory_kb, ev.final_score) == (True, 900, -900.0)
    ceiling = evaluate(make_spec(competition_type="gpu_memory_ceiling", max_gpu_memory_kb=1000, **KL_SPEC_FIELDS))
    assert ceiling.ok and ceiling.final_score == pytest.approx(0.8 * 0.8646, abs=1e-4)


def test_memory_is_the_kl_runs_figure_never_a_benchmark_runs():
    """Benchmark runs load at their own context (ruler_32k's KV cache dwarfs
    ifeval's); only the KL run measures every candidate the same way."""
    spec = make_spec(competition_type="gpu_memory_ceiling", max_gpu_memory_kb=1000, **KL_SPEC_FIELDS)
    ev = evaluate(spec, measured_memory_bytes=50_000 * 1024)  # benchmark run far over the cap
    assert ev.ok and ev.measured_memory_kb == 900
    ev = evaluate(spec, measured_memory_bytes=1 * 1024, kl={"measured_memory_bytes": 5_000 * 1024})
    assert not ev.ok and "over memory cap: 5000KB" in ev.reason  # a light benchmark run cannot pull it under


@pytest.mark.parametrize("spec_overrides,status_overrides,kl_overrides,reason", [
    ({}, {"repo": "someone/else"}, {}, "repo mismatch"),
    ({}, {"status": RunStatusCode.RUNNING, "scores": {}}, {}, "not complete"),
    ({}, {"scores": {"mmlu": 0.4}}, {}, "below benchmark floors"),
    ({}, {}, {"measured_memory_bytes": None}, "no measured GPU memory"),
    ({"competition_type": "gpu_memory_ceiling", "max_gpu_memory_kb": 800}, {}, {}, "over memory cap"),
])
def test_evaluate_rejects(spec_overrides, status_overrides, kl_overrides, reason):
    ev = evaluate(make_spec(**KL_SPEC_FIELDS, **spec_overrides), kl=kl_overrides, **status_overrides)
    assert not ev.ok and not ev.retry and reason in ev.reason


def test_a_stored_spec_without_kl_rejects_instead_of_scoring_on_benchmark_memory():
    """creation_errors now requires kl_corpus_id, but older stored specs still load."""
    ev = evaluate(make_spec())
    assert not ev.ok and "no verified KL run reported" in ev.reason


def test_memory_gated_kl_gate():
    spec = make_spec(min_kl_score=0.9, **KL_SPEC_FIELDS)
    submission = make_submission(runs=[BenchmarkRun(b="mmlu", r="r100"), BenchmarkRun(b="kl", r="r1351")])
    coordinator = StubCoordinator({"r100": make_status(), "r1351": make_kl_status()})  # kl_norm 0.8646
    ev = scorer.evaluate_submission(submission, spec, coordinator)
    assert not ev.ok and "KL score 0.8646 below 0.9" in ev.reason
    ev = scorer.evaluate_submission(submission, spec.model_copy(update={"min_kl_score": 0.8}), coordinator)
    assert ev.ok and ev.measured_memory_kb == 1_700_000_000 // 1024  # the KL run's figure


def test_evaluate_asks_for_a_retry_when_the_coordinator_is_down():
    ev = scorer.evaluate_submission(make_submission(), make_spec(), StubCoordinator({}))
    assert ev.retry and not ev.ok


def test_record_runs_keeps_the_rejection_reason_and_the_repo_the_run_really_used(tmp_path):
    conn = store.init_db(tmp_path / "v.db")
    sid = store.insert_submission(conn, make_submission(), "hk1", submitted_block=0)
    ev = evaluate(repo="someone/else")
    scorer.record_runs(conn, sid, make_submission(), ev.runs)
    [row] = [r for r in store.benchmark_results_for_submission(conn, sid) if r["benchmark_name"] == "mmlu"]
    assert (row["status"], row["repository"]) == ("failed", "someone/else") and "repo mismatch" in row["message"]


# ── KL comparison run verification ────────────────────────────────────────────
# Payload shapes come from a real fidelity-v1 run on the live coordinator
# (run 01f61c34, corpus-000002, Q4_K_M: P99 0.1455 nats -> x0.8646).

KL_SPEC_FIELDS = dict(model_repo="Qwen/Qwen2.5-0.5B-Instruct", kl_corpus_id="corpus-000002")


def make_kl_status(**overrides) -> RunStatus:
    fields = dict(
        run_id="r1351", status=RunStatusCode.COMPLETED,
        repo="user/repo", revision="b" * 40,
        model_files=["model.gguf"], file_hashes={"model.gguf": ("sha256", "a" * 64)},
        base_repo="Qwen/Qwen2.5-0.5B-Instruct",
        dataset={"kind": "platform", "corpus_id": "corpus-000002"},
        comparison={
            "protocol": "fidelity-v1", "outcome": "complete", "reference": "transformers",
            "pairings": {scorer.KL_PAIRING: {"kl": {"mean": 0.0247, "quantiles": {"0.99": 0.1455}}}},
        },
        measured_memory_bytes=1_700_000_000,
    )
    fields.update(overrides)
    return RunStatus(**fields)


def verify_kl(**overrides) -> scorer.RunVerification:
    return scorer.verify_kl_run(
        make_submission(), make_spec(**KL_SPEC_FIELDS), "r1351", make_kl_status(**overrides),
    )


def test_kl_run_verifies_and_returns_the_multiplier():
    result = verify_kl()
    assert result.ok and result.benchmark == "kl"
    assert result.score == pytest.approx(0.8646, abs=1e-4)
    assert result.kl_p99 == 0.1455


def test_kl_rejects_a_verifier_protocol_run():
    assert not verify_kl(comparison={"protocol": "verifier-v1", "score": 99}).ok


def test_kl_rejects_a_benchmark_run_with_no_comparison():
    assert not verify_kl(comparison=None).ok


def test_kl_rejects_an_invalid_candidate():
    comparison = dict(make_kl_status().comparison, outcome="candidate_invalid")
    assert not verify_kl(comparison=comparison).ok


def test_kl_rejects_a_gguf_reference_with_no_base_to_pin():
    comparison = dict(make_kl_status().comparison, reference="gguf")
    assert not verify_kl(comparison=comparison).ok


def test_kl_rejects_a_run_against_the_wrong_base():
    assert not verify_kl(base_repo="attacker/deliberately-weak").ok


def test_kl_rejects_a_miner_uploaded_dataset():
    assert not verify_kl(dataset={"kind": "upload", "dataset_id": "ds_1"}).ok


def test_kl_rejects_the_wrong_platform_corpus():
    assert not verify_kl(dataset={"kind": "platform", "corpus_id": "corpus-000099"}).ok


def test_kl_rejects_a_comparison_of_a_different_model():
    assert not verify_kl(repo="someone/else").ok
    assert not verify_kl(revision="f" * 40).ok
    assert not verify_kl(model_files=["other.gguf"]).ok
    assert not verify_kl(file_hashes={"model.gguf": ("sha256", "f" * 64)}).ok


def test_kl_skips_the_hash_check_for_non_sha256_algorithms():
    assert verify_kl(file_hashes={"model.gguf": ("xet", "zz")}).ok


def test_kl_rejects_a_missing_p99_rather_than_reading_it_as_zero():
    comparison = dict(
        make_kl_status().comparison,
        pairings={scorer.KL_PAIRING: {"kl": {"mean": 0.0247, "quantiles": {"0.9": 0.05}}}},
    )
    result = verify_kl(comparison=comparison)
    assert not result.ok and result.score == 0.0


def test_kl_rejects_the_wrong_pairing():
    comparison = dict(
        make_kl_status().comparison,
        pairings={"original_to_candidate": {"kl": {"quantiles": {"0.99": 0.1455}}}},
    )
    assert not verify_kl(comparison=comparison).ok


def test_kl_rejects_a_run_that_is_not_finished():
    assert not verify_kl(status=RunStatusCode.RUNNING).ok
    assert not verify_kl(status=RunStatusCode.FAILED, failure_reason="pod died").ok


def test_every_kl_rejection_scores_zero_with_a_reason():
    for overrides in (
        {"comparison": None}, {"base_repo": "x/y"}, {"repo": "x/y"},
        {"dataset": {"kind": "upload", "dataset_id": "d"}}, {"status": RunStatusCode.RUNNING},
    ):
        result = verify_kl(**overrides)
        assert not result.ok and result.score == 0.0 and result.reason


def test_kl_run_is_skipped_when_the_competition_configures_no_corpus():
    results = scorer.verify_candidate_runs(
        make_submission(), make_spec(), StubCoordinator({"r100": make_status()}),
    )
    assert [r.benchmark for r in results] == ["mmlu"]


def test_missing_kl_run_id_is_reported_when_a_corpus_is_configured():
    results = scorer.verify_candidate_runs(
        make_submission(), make_spec(**KL_SPEC_FIELDS), StubCoordinator({"r100": make_status()}),
    )
    kl = [r for r in results if r.benchmark == "kl"]
    assert len(kl) == 1 and not kl[0].ok and kl[0].score == 0.0


# ── Live coordinator payload ──────────────────────────────────────────────────

def _live_status() -> dict:
    path = pathlib.Path(__file__).parent / "fixtures" / "comparison_status.json"
    return json.loads(path.read_text())


def test_parses_a_real_comparison_status_payload():
    """Guards the nesting against coordinator drift: a comparison run carries no
    model_source.model, so the candidate must be read from .candidate.model."""
    identity = _extract_model_identity(_live_status())
    assert identity["repo"] == "bartowski/Qwen2.5-0.5B-Instruct-GGUF"
    assert identity["revision"] == "41ba88dbac95fed2528c92514c131d73eb5a174b"
    assert identity["model_files"] == ["Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"]
    assert identity["file_hashes"]["Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"][0] == "sha256"
    assert identity["base_repo"] == "Qwen/Qwen2.5-0.5B-Instruct"
    assert identity["dataset"]["corpus_id"] == "corpus-000002"
    assert identity["comparison"]["protocol"] == "fidelity-v1"


def test_verifies_a_real_comparison_run_end_to_end():
    data = _live_status()
    status = RunStatus(
        run_id=data["run_id"], status=RunStatusCode.COMPLETED, **_extract_model_identity(data),
    )
    candidate = data["model_source"]["candidate"]["model"]
    submission = make_submission(
        repository=candidate["repo"], file=candidate["files"][0]["path"],
        file_sha256=candidate["files"][0]["hash"]["value"],
        huggingface_revision=candidate["sha"],
        runs=[BenchmarkRun(b="kl", r=data["short_id"])],
    )
    spec = make_spec(
        model_repo=data["model_source"]["base"]["model"]["repo"],
        kl_corpus_id=data["model_source"]["dataset"]["corpus_id"],
    )

    # This capture predates the coordinator's `vram` block (benchmark server
    # 4.59.0), so it has no measured memory and is therefore unscoreable — which
    # is exactly the right outcome: the cap cannot be enforced without a figure.
    result = scorer.verify_kl_run(submission, spec, data["short_id"], status)
    assert result.ok is False
    assert "no measured GPU memory" in result.reason

    # With the measurement present, the same run verifies and prices the KL.
    identity = _extract_model_identity(data)
    assert identity["measured_memory_bytes"] is None  # no vram block in this capture
    measured = RunStatus(
        run_id=data["run_id"], status=RunStatusCode.COMPLETED,
        **{**identity, "measured_memory_bytes": 1_700_000_000},
    )
    priced = scorer.verify_kl_run(submission, spec, data["short_id"], measured)
    assert priced.ok, priced.reason
    assert priced.score == pytest.approx(0.864555, abs=1e-6)
    assert priced.measured_memory_kb == 1_700_000_000 // 1024

    # The same run against a competition on a different base earns nothing.
    other_base = spec.model_copy(update={"model_repo": "meta-llama/Llama-3.1-8B"})
    assert scorer.verify_kl_run(submission, other_base, data["short_id"], measured).score == 0.0


def test_parses_the_vram_block_a_comparison_reports():
    """Synthetic, not a capture: the fixture run predates benchmark server
    4.59.0. Shape copied from a production llama_cpp_log run (tpn-011 seed,
    run 33776a37) — the candidate's role is the committed model, and
    `estimated` is theory from the quote, never a measurement. The scored
    figure is weights + KV cache; the runner's compute buffer is left out."""
    data = _live_status()
    data["comparison"]["models"]["candidate"]["vram"] = {
        "estimated": {"total_bytes": 999_999_999, "weights_bytes": 888_888_888,
                      "kv_cache_bytes": 77_777_777},
        "measured": {
            "basis": "weights_kv_max_compute", "phase": "after_load",
            "scope": "all_visible_gpus", "method": "llama_cpp_log",
            "runtime": "llama_cpp", "gpu_count": 1, "vocab_size": 262144,
            "total_bytes": 5_563_073_167, "per_gpu_bytes": [5_563_073_167],
            "ubatch_tokens": 2048, "weights_bytes": 2_996_075_233,
            "context_tokens": 2048, "kv_cache_bytes": 159_383_552,
            "buffer_sum_bytes": 5_563_073_167, "compute_buffer_bytes": 2_407_614_382,
            "compute_buffer_max_bytes": 2_407_614_382,
        },
    }
    data["comparison"]["models"]["base"]["vram"] = {
        "estimated": None,
        "measured": {
            "runtime": "transformers", "method": "torch_mem_get_info_delta",
            "total_bytes": 9_000_000_000,
        },
    }
    identity = _extract_model_identity(data)
    assert identity["measured_memory_bytes"] == 2_996_075_233 + 159_383_552

    # The older whole-GPU delta has no breakdown, so it cannot be scored.
    data["comparison"]["models"]["candidate"]["vram"]["measured"] = {
        "phase": "after_load", "runtime": "llama_cpp",
        "method": "torch_mem_get_info_delta", "total_bytes": 1_700_000_000,
    }
    assert _extract_model_identity(data)["measured_memory_bytes"] is None
