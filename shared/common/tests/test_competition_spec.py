"""CompetitionSpec's own validators: they run on every path that loads a spec."""
import pytest
from pydantic import ValidationError

from common.models.competition import (
    KL_RUN_NAME,
    BenchmarkTask,
    CompetitionSpec,
    CompetitionType,
)


def make_spec(**overrides) -> CompetitionSpec:
    fields = dict(
        id="c1", name="c1", start_block=0,
        preset={"id": "comp", "version": 1},
        benchmarks=[BenchmarkTask(name="mmlu", min_score=0.5)],
    )
    fields.update(overrides)
    return CompetitionSpec(**fields)


# ── KL base pin ──────────────────────────────────────────────────────────────

def test_kl_corpus_requires_a_base_repo():
    with pytest.raises(ValidationError, match="model_repo"):
        make_spec(
            kl_corpus_id="corpus-000002",
            competition_type=CompetitionType.GPU_MEMORY_CEILING,
            max_gpu_memory_kb=1000,
        )


def test_kl_corpus_with_a_base_repo_is_accepted():
    spec = make_spec(
        kl_corpus_id="corpus-000002",
        model_repo="Qwen/Qwen2.5-0.5B-Instruct",
        competition_type=CompetitionType.GPU_MEMORY_CEILING,
        max_gpu_memory_kb=1000,
    )
    assert spec.kl_corpus_id == "corpus-000002"
    assert spec.model_repo == "Qwen/Qwen2.5-0.5B-Instruct"


# ── Other validators ─────────────────────────────────────────────────────────

def test_kl_is_reserved_and_cannot_name_a_benchmark():
    with pytest.raises(ValidationError, match=KL_RUN_NAME):
        make_spec(benchmarks=[BenchmarkTask(name=KL_RUN_NAME, min_score=0.5)])


def test_gpu_memory_ceiling_requires_a_cap():
    with pytest.raises(ValidationError, match="max_gpu_memory_kb"):
        make_spec(competition_type=CompetitionType.GPU_MEMORY_CEILING)


def test_memory_gated_needs_no_cap():
    assert make_spec(competition_type=CompetitionType.MEMORY_GATED).max_gpu_memory_kb is None


# ── King of the hill fields ──────────────────────────────────────────────────

def test_defaults_are_version_one_open_ended_with_a_one_percent_floor():
    spec = make_spec()
    assert spec.version == 1 and spec.end_block is None
    assert spec.min_improvement == 0.01
    assert spec.improvement_decay_blocks == 72 * 3600 // 12


def test_commit_reveal_spec_is_refused():
    with pytest.raises(ValidationError, match="schema_version"):
        make_spec(schema_version=1, commit_end_block=10, scoring_end_block=20)


@pytest.mark.parametrize("block,live", [(99, False), (100, True), (199, True), (200, False)])
def test_is_live_between_start_and_end(block, live):
    assert make_spec(start_block=100, end_block=200).is_live(block) is live


def test_is_live_without_end_block_never_closes():
    assert make_spec(start_block=100).is_live(10 ** 9)


@pytest.mark.parametrize("overrides,match", [
    ({"start_block": 100, "end_block": 100}, "end_block"),
    ({"version": 0}, "version"),
    ({"min_improvement": 1.0}, "min_improvement"),
    ({"improvement_decay_blocks": 0}, "improvement_decay_blocks"),
    ({"king_private_blocks": -1}, "king_private_blocks"),
    ({"emission_weight": 0}, "emission_weight"),
])
def test_bad_numbers_are_refused(overrides, match):
    with pytest.raises(ValidationError, match=match):
        make_spec(**overrides)


def test_kl_gate_needs_a_kl_run():
    with pytest.raises(ValidationError, match="kl_corpus_id"):
        make_spec(min_kl_score=0.8)
    with pytest.raises(ValidationError, match="min_kl_score"):
        make_spec(min_kl_score=1.5, kl_corpus_id="corpus-1", model_repo="a/b")
    assert make_spec(min_kl_score=0.8, kl_corpus_id="corpus-1", model_repo="a/b").min_kl_score == 0.8


@pytest.mark.parametrize("raw", [
    "https://huggingface.co/Qwen/Qwen3.5-4B",
    "https://huggingface.co/Qwen/Qwen3.5-4B/",
    " huggingface.co/Qwen/Qwen3.5-4B ",
    "Qwen/Qwen3.5-4B",
])
def test_model_repo_url_normalized_to_repo_id(raw):
    assert make_spec(model_repo=raw).model_repo == "Qwen/Qwen3.5-4B"
