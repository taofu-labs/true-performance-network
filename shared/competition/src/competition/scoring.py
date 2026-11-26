import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from common.models.competition import KL_RUN_NAME, BenchmarkTask, CompetitionSpec, CompetitionType


def kl_norm(kl: float) -> float:
    """
    Turn a KL divergence in nats into a fidelity multiplier in (0, 1].

    Measured P99 on control_to_candidate: Q4_K_M 0.1455 nats -> 0.865,
    Q2_K 1.30 -> 0.27.

    ponytail: no scale constant; add a tunable tau on the spec if the curve
    needs to be steeper.
    """
    if not math.isfinite(kl) or kl < 0.0:
        return 0.0
    return math.exp(-kl)


def benchmark_min(scores: Dict[str, float], tasks: List[BenchmarkTask]) -> float:
    """
    Lowest score across the competition's benchmarks — a model is only as good
    as its weakest one, so a strong result on one benchmark cannot buy rank for
    a weak result on another. Tasks missing from scores count as 0.
    """
    if not tasks:
        return 0.0
    return min(scores.get(t.name, 0.0) for t in tasks)


def final_score(
    scores: Dict[str, float],
    measured_memory_kb: int,
    spec: CompetitionSpec,
) -> float:
    """
    Score a submission per the competition's type. Higher is always better.

    - GPU_MEMORY_CEILING: weakest benchmark x the KL multiplier, which rides in
      `scores` under KL_RUN_NAME (benchmark_min never reads it as a benchmark).
    - MEMORY_GATED: negated measured memory. KL is a gate there (min_kl_score),
      not a multiplier.
    """
    if spec.competition_type == CompetitionType.GPU_MEMORY_CEILING:
        return benchmark_min(scores, spec.benchmarks) * scores.get(KL_RUN_NAME, 1.0)
    return -float(measured_memory_kb)


def passes_floors(
    scores: Dict[str, float],
    tasks: List[BenchmarkTask],
) -> Tuple[bool, List[str]]:
    """Returns (passes, list_of_failed_task_names)."""
    failures = [t.name for t in tasks if scores.get(t.name, 0.0) < t.min_score]
    return len(failures) == 0, failures


def passes_memory_cap(measured_memory_kb: int, spec: CompetitionSpec) -> bool:
    """GPU_MEMORY_CEILING only: measured memory must not exceed the spec's cap."""
    if spec.competition_type != CompetitionType.GPU_MEMORY_CEILING:
        return True
    return measured_memory_kb <= spec.max_gpu_memory_kb


# ── King of the hill ──────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Standing:
    """One verified, gate-passing submission. Gates guarantee final_score > 0
    (ceiling) and measured_memory_kb > 0, so improvement() never divides by 0."""
    final_score: float
    measured_memory_kb: int
    submitted_block: int


def improvement(new: Standing, old: Standing, spec: CompetitionSpec) -> float:
    """Relative improvement of `new` over `old`; positive when `new` is better
    (less memory for MEMORY_GATED, a higher score for GPU_MEMORY_CEILING)."""
    if spec.competition_type == CompetitionType.MEMORY_GATED:
        return (old.measured_memory_kb - new.measured_memory_kb) / old.measured_memory_kb
    return (new.final_score - old.final_score) / old.final_score


def required_improvement(
    king: Standing,
    previous_king: Optional[Standing],
    block_now: int,
    spec: CompetitionSpec,
) -> float:
    """
    max(min_improvement, lead * (1 - (block_now - king.submitted_block) / decay_blocks)),
    where lead is the king's improvement over its predecessor. A king without
    one (the seed or the first king) only has to be beaten by the floor.
    """
    if previous_king is None:
        return spec.min_improvement
    lead = improvement(king, previous_king, spec)
    elapsed = max(0, block_now - king.submitted_block)
    decay = max(0.0, 1.0 - elapsed / spec.improvement_decay_blocks)
    return max(spec.min_improvement, lead * decay)


def dethrones(
    challenger: Standing,
    king: Optional[Standing],
    previous_king: Optional[Standing],
    spec: CompetitionSpec,
) -> bool:
    """Measured at the challenger's submitted_block, so evaluation latency never
    changes the outcome. An empty hill crowns anyone; a tie never dethrones."""
    if king is None:
        return True
    gain = improvement(challenger, king, spec)
    return gain > 0 and gain >= required_improvement(king, previous_king, challenger.submitted_block, spec)


def aggregate_competition_weights(
    kings: List[Tuple[float, Optional[str]]],
    registered_hotkeys: set,
) -> Dict[str, float]:
    """
    Sum each live competition's emission_weight onto its king's hotkey.

    kings: (emission_weight, king_hotkey) per live competition. A None or
      unregistered king gets nothing and its share is not redistributed: the
      caller burns whatever is left.

    A hotkey king of several competitions gets the sum. If the live shares
    total over 1.0, every value is scaled down by 1/total, burned shares counted,
    so one hill's king never gains from another hill being empty. Never scales up.
    """
    totals: Dict[str, float] = {}
    for share, hotkey in kings:
        if hotkey in registered_hotkeys:
            totals[hotkey] = totals.get(hotkey, 0.0) + share

    grand_total = sum(share for share, _ in kings)
    if grand_total > 1.0:
        totals = {hk: w / grand_total for hk, w in totals.items()}
    return totals

