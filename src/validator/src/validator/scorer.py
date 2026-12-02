"""
Scorer for TPN — nothing is downloaded or run in the validator process.

Miners run their own benchmarks and KL comparison on the coordinator and submit
the resulting run ids. This module verifies those runs really measured the
submitted model, and reads every number it scores on out of them: benchmark
scores, the KL fidelity multiplier, and the GPU memory the candidate took to
load.
"""
import sqlite3
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from common.models.competition import KL_RUN_NAME, CompetitionSpec, CompetitionType
from common.models.submission import MinerSubmission
from competition.benchmark_client import Coordinator, RunStatus, RunStatusCode
from competition.scoring import final_score, kl_norm, passes_floors, passes_memory_cap
from validator import store


# ---------------------------------------------------------------------------
# Run-id verification
#
# A miner-supplied run id proves nothing on its own — the miner could benchmark
# a strong model and submit a weak one. Every run is bound back to the submitted
# artifact before its score is accepted.
# ---------------------------------------------------------------------------

@dataclass
class RunVerification:
    benchmark: str
    run_id: str
    ok: bool
    score: float = 0.0
    reason: str = ""
    repo: str = ""
    revision: str = ""
    # GPU memory the coordinator measured for this run's candidate, in KB. Only
    # the KL run carries it (it loads the submitted model against the base);
    # 0 means the run reported none.
    measured_memory_kb: int = 0
    kl_p99: Optional[float] = None
    # The coordinator could not be asked; retry later rather than reject.
    transient: bool = False


def _identity_error(status: RunStatus, submission: MinerSubmission, what: str) -> Optional[str]:
    """Why the run did not measure exactly the submitted repo, revision and file, or None."""
    if not status.repo:
        return f"coordinator returned no model identity for {what}"
    if status.repo.lower() != submission.repository.lower():
        return f"repo mismatch: {what} measured {status.repo}, submission names {submission.repository}"
    if (status.revision or "").lower() != submission.huggingface_revision.lower():
        return (f"revision mismatch: {what} used {(status.revision or '')[:12]}, "
                f"submission names {submission.huggingface_revision[:12]}")
    # The submitted file must be one the run loaded, or a miner measures one file and submits another.
    if submission.file not in status.model_files:
        present = ", ".join(status.model_files) or "none"
        return f"submitted file '{submission.file}' not among {what}'s model files ({present})"
    # HF only exposes a true content sha256 for LFS files; `xet` and `git_blob` hashes are not
    # comparable to file_sha256, and repo+revision+path already pins the content, so skip those.
    algorithm, value = status.file_hashes.get(submission.file, (None, None))
    if algorithm == "sha256" and value and value.lower() != submission.file_sha256:
        return f"file hash mismatch: {what} has {value[:12]}, submission names {submission.file_sha256[:12]}"
    return None


def verify_run(
    submission: MinerSubmission,
    benchmark_name: str,
    run_id: str,
    status: RunStatus,
    settings_fingerprint: Optional[str],
) -> RunVerification:
    """
    Check a coordinator run really benchmarked the model this submission names.
    """
    fail = lambda reason: RunVerification(
        benchmark=benchmark_name, run_id=run_id, ok=False, reason=reason,
        repo=status.repo or "", revision=status.revision or "",
    )

    if status.status == RunStatusCode.FAILED:
        return fail(f"run failed: {status.failure_reason or 'unknown'}")

    if status.status != RunStatusCode.COMPLETED:
        return fail(f"run not complete (status={status.status})")

    identity = _identity_error(status, submission, "run")
    if identity:
        return fail(identity)

    if benchmark_name not in status.benchmarks:
        covered = ", ".join(status.benchmarks) or "none"
        return fail(f"run does not cover benchmark '{benchmark_name}' (covers: {covered})")

    # Suite runs report per-benchmark outcomes; a partially completed suite can
    # carry a failed child alongside successful ones.
    item = status.item_status.get(benchmark_name)
    if item and item != "completed":
        return fail(f"benchmark '{benchmark_name}' did not complete in run (status={item})")

    got = status.settings_fingerprints.get(benchmark_name)
    if not settings_fingerprint or got != settings_fingerprint:
        return fail(
            f"run settings {got or 'unknown'} are not the competition's {settings_fingerprint}: "
            "run it with `tpn benchmark`"
        )

    if status.fluid_practice:
        return fail("run is a Fluid practice run, which cannot rank")

    if benchmark_name not in status.scores:
        return fail(f"run returned no score for '{benchmark_name}'")

    return RunVerification(
        benchmark=benchmark_name,
        run_id=run_id,
        ok=True,
        score=status.scores[benchmark_name],
        repo=status.repo or "",
        revision=status.revision or "",
        # Suite-level: one model load serves every benchmark in the run. Absent
        # on older runs, which is why the KL run is the authoritative source.
        measured_memory_kb=(status.measured_memory_bytes or 0) // 1024,
    )


# `control_to_candidate` compares against an F16 control converted from the same
# base on the same pod, so both sides run llama.cpp and engine noise cancels,
# leaving quantization damage alone. `original_to_candidate` conflates the two:
# measured control noise is 0.004 nats at P99. P99 rather than the mean prices
# tail damage: a Q4_K_M means 0.025 nats but reaches 0.146 at P99.
KL_PAIRING = "control_to_candidate"
KL_QUANTILE = "0.99"


def verify_kl_run(
    submission: MinerSubmission,
    spec: CompetitionSpec,
    run_id: str,
    status: RunStatus,
) -> RunVerification:
    """
    Check a comparison run measured the submitted model against the
    competition's base on the competition's platform corpus, and return its KL
    fidelity multiplier as `score`. An unverifiable run must never read as
    perfect fidelity.
    """
    fail = lambda reason: RunVerification(
        benchmark=KL_RUN_NAME, run_id=run_id, ok=False, reason=reason,
        repo=status.repo or "", revision=status.revision or "",
    )

    if status.status == RunStatusCode.FAILED:
        return fail(f"KL run failed: {status.failure_reason or 'unknown'}")

    if status.status != RunStatusCode.COMPLETED:
        return fail(f"KL run not complete (status={status.status})")

    comparison = status.comparison
    if not isinstance(comparison, dict):
        return fail("run carries no comparison result — not a comparison run")

    # A verifier run reports one 0-100 score over a private sharded suite, not
    # pairings over the competition's corpus.
    if comparison.get("protocol") != "fidelity-v1":
        return fail(f"wrong comparison protocol {comparison.get('protocol')!r}, need fidelity-v1")

    if comparison.get("outcome") != "complete":
        return fail(f"comparison outcome {comparison.get('outcome')!r}, need complete")

    # A gguf reference never loads the HF base: no base-side pairing, nothing to
    # pin model_repo against.
    if comparison.get("reference") != "transformers":
        return fail(f"comparison reference {comparison.get('reference')!r}, need transformers")

    # Never optional (CompetitionSpec requires model_repo with kl_corpus_id): an
    # unpinned base lets the miner choose what they are measured against.
    if not status.base_repo:
        return fail("coordinator returned no base model identity for KL run")
    if status.base_repo.lower() != spec.model_repo.lower():
        return fail(
            f"base mismatch: KL run compared against {status.base_repo}, "
            f"competition requires {spec.model_repo}"
        )

    # A miner-uploaded dataset is text they chose.
    dataset = status.dataset or {}
    if dataset.get("kind") != "platform":
        return fail(f"KL run used a {dataset.get('kind')!r} dataset, need the platform corpus")
    if dataset.get("corpus_id") != spec.kl_corpus_id:
        return fail(
            f"corpus mismatch: KL run used {dataset.get('corpus_id')!r}, "
            f"competition requires {spec.kl_corpus_id!r}"
        )

    # Same binding as a benchmark run: without it a miner submits a comparison
    # of some other, better-behaved model.
    identity = _identity_error(status, submission, "KL run")
    if identity:
        return fail(identity)

    pairing = (comparison.get("pairings") or {}).get(KL_PAIRING)
    if not isinstance(pairing, dict):
        return fail(f"comparison has no '{KL_PAIRING}' pairing")

    # The DTO filters `quantiles` on presence, so the key can be absent — that is
    # unverifiable, not zero divergence.
    quantile = ((pairing.get("kl") or {}).get("quantiles") or {}).get(KL_QUANTILE)
    if not isinstance(quantile, (int, float)) or isinstance(quantile, bool):
        return fail(f"comparison has no P{KL_QUANTILE} KL for '{KL_PAIRING}'")

    # The competition's memory cap is enforced against this figure, so a run
    # that reports none cannot be scored — the cap would silently pass.
    measured_bytes = status.measured_memory_bytes
    if not measured_bytes or measured_bytes <= 0:
        return fail("KL run reported no measured GPU memory for the candidate")

    multiplier = kl_norm(float(quantile))
    return RunVerification(
        benchmark=KL_RUN_NAME,
        run_id=run_id,
        ok=True,
        score=multiplier,
        kl_p99=float(quantile),
        reason=(
            f"KL P{KL_QUANTILE}={quantile:.6g} nats on {KL_PAIRING} -> x{multiplier:.4f}"
            f", {measured_bytes // 1024:,} KB GPU"
        ),
        repo=status.repo or "",
        revision=status.revision or "",
        measured_memory_kb=measured_bytes // 1024,
    )


def verify_candidate_runs(
    submission: MinerSubmission,
    spec: CompetitionSpec,
    coordinator: Coordinator,
) -> List[RunVerification]:
    """Verify one run per competition benchmark, plus the KL comparison run when
    the competition configures one."""
    run_ids = submission.run_ids
    results: List[RunVerification] = []
    for task in spec.benchmarks:
        results.append(_verify_one(
            task.name, run_ids.get(task.name), coordinator,
            lambda run_id, status, task=task: verify_run(submission, task.name, run_id, status, task.settings_fingerprint),
        ))
    if spec.kl_corpus_id:
        results.append(_verify_one(
            KL_RUN_NAME, run_ids.get(KL_RUN_NAME), coordinator,
            lambda run_id, status: verify_kl_run(submission, spec, run_id, status),
        ))
    return results


def _verify_one(name, run_id, coordinator, verify) -> RunVerification:
    if not run_id:
        return RunVerification(benchmark=name, run_id="", ok=False, reason=f"no run id submitted for '{name}'")
    try:
        status = coordinator.poll(run_id)
    except Exception as e:
        # 404/400/422: the miner's run id doesn't exist, which must reject, or one bogus id
        # stalls the queue. 401/403 and 5xx are our key or an outage: retry.
        code = getattr(getattr(e, "response", None), "status_code", None)
        return RunVerification(benchmark=name, run_id=run_id, ok=False, transient=code not in (400, 404, 422),
                               reason=f"coordinator poll failed: {e}")
    return verify(run_id, status)


def measured_memory_kb(results: List[RunVerification]) -> int:
    """
    The GPU memory figure to score on: the largest any *verified* run reported.

    The KL run is the authoritative one — it loads the submitted model against
    the competition's base. Benchmark runs carry a suite-level figure too, so a
    competition without a KL check still gets a number. Taking the maximum means
    a candidate is held to its heaviest observed load, never its lightest.
    """
    return max((r.measured_memory_kb for r in results if r.ok), default=0)


@dataclass
class Evaluation:
    """Outcome of one submission against its competition's gates."""
    runs: List[RunVerification]
    ok: bool = False
    retry: bool = False  # coordinator unreachable: leave pending, keep queue order
    reason: str = ""
    scores: Dict[str, float] = field(default_factory=dict)
    measured_memory_kb: int = 0
    final_score: float = 0.0


def evaluate_submission(
    submission: MinerSubmission, spec: CompetitionSpec, coordinator: Coordinator,
) -> Evaluation:
    """Verify every run and apply the gates. Every number comes from the coordinator."""
    runs = verify_candidate_runs(submission, spec, coordinator)
    ev = Evaluation(runs=runs, scores={r.benchmark: r.score for r in runs},
                    measured_memory_kb=measured_memory_kb(runs))

    if any(r.transient for r in runs):
        ev.retry, ev.reason = True, next(r.reason for r in runs if r.transient)
        return ev
    failed = [f"{r.benchmark}: {r.reason}" for r in runs if not r.ok]
    if failed:
        ev.reason = "unverified runs — " + "; ".join(failed)
        return ev

    passed, below = passes_floors(ev.scores, spec.benchmarks)
    if not passed:
        ev.reason = f"below benchmark floors: {below}"
        return ev
    # 0 would pass any cap and make memory improvements divide by zero.
    if not ev.measured_memory_kb:
        ev.reason = "no verified run reported the candidate's GPU memory"
        return ev
    if not passes_memory_cap(ev.measured_memory_kb, spec):
        ev.reason = f"over memory cap: {ev.measured_memory_kb}KB > {spec.max_gpu_memory_kb}KB"
        return ev
    if spec.min_kl_score is not None and ev.scores.get(KL_RUN_NAME, 0.0) < spec.min_kl_score:
        ev.reason = f"KL score {ev.scores.get(KL_RUN_NAME, 0.0):.4f} below {spec.min_kl_score}"
        return ev

    ev.final_score = final_score(ev.scores, ev.measured_memory_kb, spec)
    if spec.competition_type == CompetitionType.GPU_MEMORY_CEILING and ev.final_score <= 0.0:
        ev.reason = "scored 0"
        return ev
    ev.ok = True
    return ev


def record_runs(conn: sqlite3.Connection, submission_id: int, submission: MinerSubmission,
                runs: List[RunVerification]) -> None:
    for r in runs:
        store.record_benchmark_verification(
            conn, submission_id, r.benchmark, r.run_id,
            r.repo or submission.repository, r.revision or submission.huggingface_revision,
            "completed" if r.ok else "failed", r.score, r.reason,
        )
