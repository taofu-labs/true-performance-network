import pytest

from common.models.competition import KL_RUN_NAME, BenchmarkTask, CompetitionSpec, CompetitionType
from competition.scoring import (
    Standing,
    aggregate_competition_weights,
    benchmark_min,
    dethrones,
    final_score,
    kl_norm,
    passes_floors,
    passes_memory_cap,
    required_improvement,
)

TASKS = [BenchmarkTask(name="mmlu", min_score=0.5), BenchmarkTask(name="gsm8k", min_score=0.3)]
DECAY = 72 * 3600 // 12


def make_spec(id="c", **overrides) -> CompetitionSpec:
    return CompetitionSpec(**{"id": id, "name": id, "start_block": 0, "preset": {"id": "comp", "version": 1}, "benchmarks": TASKS, **overrides})


def make_ceiling_spec(**overrides) -> CompetitionSpec:
    return make_spec(competition_type=CompetitionType.GPU_MEMORY_CEILING, max_gpu_memory_kb=1000, **overrides)


# ── Weights across competitions ──────────────────────────────────────────────

def test_aggregate_pays_each_king_its_share_and_sums_per_hotkey():
    assert aggregate_competition_weights([(0.5, "hk1"), (0.5, "hk2")], {"hk1", "hk2"}) == {"hk1": 0.5, "hk2": 0.5}
    assert aggregate_competition_weights([(0.5, "hk1"), (0.5, "hk1")], {"hk1"}) == {"hk1": 1.0}


def test_aggregate_drops_seed_and_unregistered_kings_without_redistributing():
    assert aggregate_competition_weights([(0.5, None), (0.3, "gone"), (0.2, "hk1")], {"hk1"}) == {"hk1": 0.2}


def test_aggregate_normalizes_down_over_100_percent():
    result = aggregate_competition_weights([(0.5, f"hk{i}") for i in range(3)], {"hk0", "hk1", "hk2"})
    assert result == pytest.approx({f"hk{i}": 1 / 3 for i in range(3)})
    # An empty hill's share still counts: its neighbour's king doesn't grow into it.
    assert aggregate_competition_weights([(1.0, "hk0"), (1.0, None)], {"hk0"}) == {"hk0": 0.5}


# ── Gates and final score ────────────────────────────────────────────────────

def test_benchmark_min_takes_the_weakest_and_missing_counts_zero():
    assert benchmark_min({"mmlu": 0.9, "gsm8k": 0.2}, TASKS) == 0.2
    assert benchmark_min({"mmlu": 0.8}, TASKS) == 0.0


def test_passes_floors_reports_failed_and_missing_benchmarks():
    assert passes_floors({"mmlu": 0.6, "gsm8k": 0.4}, TASKS) == (True, [])
    assert passes_floors({"mmlu": 0.4, "gsm8k": 0.4}, TASKS) == (False, ["mmlu"])
    assert passes_floors({"mmlu": 0.6}, TASKS) == (False, ["gsm8k"])


def test_memory_cap_only_applies_to_ceiling():
    assert passes_memory_cap(10 ** 9, make_spec())
    assert passes_memory_cap(1000, make_ceiling_spec())
    assert not passes_memory_cap(1001, make_ceiling_spec())


def test_final_score_per_type():
    scores = {"mmlu": 0.9, "gsm8k": 0.6, KL_RUN_NAME: 0.5}
    assert final_score(scores, 500, make_ceiling_spec()) == pytest.approx(0.30)
    assert final_score({"mmlu": 0.9, "gsm8k": 0.6}, 500, make_ceiling_spec()) == 0.6
    assert final_score(scores, 500, make_spec()) == -500.0  # KL is a gate there, not a multiplier


# KL anchors: measured P99 on control_to_candidate (nats).

def test_kl_norm_anchors():
    assert kl_norm(0.0) == 1.0
    assert kl_norm(0.011) > 0.98                              # Q8_0
    assert kl_norm(0.14554) == pytest.approx(0.8646, abs=1e-4)  # Q4_K_M
    assert kl_norm(1.30) < 0.30                               # Q2_K


@pytest.mark.parametrize("bad", [-1.0, float("nan"), float("inf")])
def test_kl_norm_rejects_impossible_values(bad):
    assert kl_norm(bad) == 0.0


# ── King of the hill ─────────────────────────────────────────────────────────

def score_at(score: float, block: int) -> Standing:
    return Standing(final_score=score, measured_memory_kb=900, submitted_block=block)


def memory_at(kb: int, block: int) -> Standing:
    return Standing(final_score=-float(kb), measured_memory_kb=kb, submitted_block=block)


PREV, KING = score_at(0.50, 0), score_at(0.60, 1000)  # king led by 20%


@pytest.mark.parametrize("elapsed,required", [
    (0, 0.20),
    (DECAY // 2, 0.10),
    (DECAY, 0.01),
    (DECAY * 5, 0.01),
])
def test_required_improvement_decays_linearly_to_the_floor(elapsed, required):
    assert required_improvement(KING, PREV, KING.submitted_block + elapsed, make_ceiling_spec()) == pytest.approx(required)


def test_a_king_without_predecessor_needs_only_the_floor():
    assert required_improvement(KING, None, KING.submitted_block, make_ceiling_spec()) == 0.01


def test_dethrones_against_the_threshold_at_the_challengers_block():
    spec = make_ceiling_spec()
    half = KING.submitted_block + DECAY // 2
    assert dethrones(score_at(0.661, half), KING, PREV, spec)
    assert not dethrones(score_at(0.659, half), KING, PREV, spec)
    assert not dethrones(score_at(0.659, KING.submitted_block), KING, PREV, spec)


def test_empty_hill_crowns_and_a_tie_never_dethrones():
    spec = make_ceiling_spec(min_improvement=0.0)
    assert dethrones(score_at(0.01, 0), None, None, spec)
    assert not dethrones(score_at(0.60, 10 ** 6), KING, None, spec)


def test_memory_gated_takes_the_hill_on_lower_memory_with_the_same_rule():
    spec = make_spec()
    prev, king = memory_at(1000, 0), memory_at(800, 1000)  # king saved 20%
    assert dethrones(memory_at(639, 1000), king, prev, spec)
    assert not dethrones(memory_at(650, 1000), king, prev, spec)
    assert dethrones(memory_at(791, 1000 + DECAY), king, prev, spec)
    assert not dethrones(memory_at(800, 1000 + DECAY), king, prev, spec)
