"""
Coordinator client for the LLM Benchmark Coordinator API.

Usage:
    from competition.benchmark_client import make_coordinator

    coordinator = make_coordinator()
    status = coordinator.poll(run_id)   # RunStatus; miners create runs via billing_client

Select backend via env:
    BENCHMARK_BACKEND=mock   (default) — serves the runs in MOCK_RUNS_FILE, no network
    BENCHMARK_BACKEND=http   — real HTTP calls to COORDINATOR_BASE_URL
"""
import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Protocol, Tuple, runtime_checkable

import requests
import tenacity
from loguru import logger

# ---------------------------------------------------------------------------
# Retry policy — coordinator backpressure (429) and transient 5xx/network
# errors should be retried, not treated as participant failure. Terminal
# client errors (auth, malformed request, unknown benchmark, invalid model
# payload — any other 4xx) are NOT retried.
# ---------------------------------------------------------------------------

_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}

SUBMIT_RETRY_COUNT = int(os.getenv("REQUEST_RETRY_COUNT", 3))
SUBMIT_RETRY_BASE_DELAY = float(os.getenv("COORDINATOR_RETRY_BASE_DELAY", 2.0))
SUBMIT_RETRY_MAX_DELAY = float(os.getenv("COORDINATOR_RETRY_MAX_DELAY", 60.0))


def _is_retryable_error(exc: BaseException) -> bool:
    if isinstance(exc, requests.HTTPError):
        resp = exc.response
        return resp is not None and resp.status_code in _RETRYABLE_STATUS_CODES
    return isinstance(exc, (requests.Timeout, requests.ConnectionError))


def _retry_after_wait(retry_state: "tenacity.RetryCallState") -> float:
    """Honor a Retry-After header on 429s; otherwise exponential backoff."""
    exc = retry_state.outcome.exception() if retry_state.outcome else None
    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        retry_after = exc.response.headers.get("Retry-After")
        if retry_after is not None:
            try:
                return min(float(retry_after), SUBMIT_RETRY_MAX_DELAY)
            except ValueError:
                pass
    return min(
        SUBMIT_RETRY_BASE_DELAY * (2 ** (retry_state.attempt_number - 1)),
        SUBMIT_RETRY_MAX_DELAY,
    )


def _log_coordinator_retry(retry_state: "tenacity.RetryCallState") -> None:
    exc = retry_state.outcome.exception() if retry_state.outcome else None
    logger.warning(f"Coordinator request retry attempt {retry_state.attempt_number} after: {exc}")


def coordinator_retry(func):
    return tenacity.retry(
        stop=tenacity.stop_after_attempt(SUBMIT_RETRY_COUNT),
        wait=_retry_after_wait,
        retry=tenacity.retry_if_exception(_is_retryable_error),
        before_sleep=_log_coordinator_retry,
        reraise=True,
    )(func)


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

class RunStatusCode:
    QUEUED      = "queued"
    RUNNING     = "running"   # any in-progress phase
    COMPLETED   = "completed"
    FAILED      = "failed"

# Coordinator in-progress statuses (not terminal)
_IN_PROGRESS = {
    "requested", "quoted", "queued", "provisioning",
    "worker_booting", "downloading_model", "hashing_model",
    "preflight", "benchmarking", "collecting_results",
}


@dataclass
class RunStatus:
    run_id: str
    status: str           # RunStatusCode constant
    scores: Dict[str, float] = field(default_factory=dict)
    failure_reason: Optional[str] = None
    phase: Optional[str] = None
    percent_complete: Optional[float] = None
    last_log_at: Optional[str] = None
    message: Optional[str] = None
    estimated_seconds_remaining: Optional[float] = None

    # Model identity of the run, from the coordinator's `model_source`. Used to
    # verify that a miner-supplied run actually benchmarked the model they
    # submitted — without these a run id proves nothing.
    repo: Optional[str] = None
    revision: Optional[str] = None
    model_files: List[str] = field(default_factory=list)
    # file path -> (hash algorithm, hash value). Only `sha256` entries are
    # comparable to a miner's self-reported file_sha256; HF also serves
    # `xet` and `git_blob` hashes for non-LFS files.
    file_hashes: Dict[str, tuple] = field(default_factory=dict)
    # Benchmarks this run covers, and each one's own terminal status — a suite
    # run can be `partially_completed` with some children failed.
    benchmarks: List[str] = field(default_factory=list)
    item_status: Dict[str, str] = field(default_factory=dict)
    # The named preset the run was ordered with, as (id, version), from the
    # coordinator's top-level `benchmark_preset`. None for a custom run, and for
    # comparison runs, which are never ordered from a preset.
    benchmark_preset: Optional[Tuple[str, Optional[int]]] = None
    fluid_practice: bool = False

    # Comparison (KL) runs only; None for benchmark runs.
    comparison: Optional[dict] = None
    dataset: Optional[dict] = None
    # The base the candidate was compared *to*. Read from model_source, not from
    # the DTO's `models` block, which carries runtime descriptors and no repo id.
    base_repo: Optional[str] = None

    # GPU bytes of the KL run's candidate weights + KV cache, from the
    # coordinator's `comparison.models.candidate.vram.measured`. The figure a
    # competition's memory cap is enforced against. None on benchmark runs, and
    # when the candidate reported no weights/KV breakdown.
    measured_memory_bytes: Optional[int] = None

    # Repo visibility as the coordinator saw it. A winning model has to be
    # downloadable by anyone, and the run itself is the only evidence the
    # validator has, since it never contacts the Hub.
    repo_private: bool = False
    repo_gated: bool = False


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------

@runtime_checkable
class Coordinator(Protocol):
    def poll(self, run_id: str) -> RunStatus:
        """Return current run status."""
        ...


# ---------------------------------------------------------------------------
# Mock implementation (default)
# ---------------------------------------------------------------------------

class MockCoordinator:
    """
    Offline coordinator for local runs. Miners own their run ids and the
    validator only polls, so it serves exactly the runs in MOCK_RUNS_FILE:

        {"r1001": {"repo": "user/repo", "revision": "<sha>",
                   "file": "model.gguf", "file_sha256": "<64 hex>",
                   "benchmark": "mmlu", "score": 0.82,
                   "measured_memory_bytes": 512000000}}

    Optional per run: "status": "running" (never completes), and "comparison",
    "base_repo", "dataset" passed through as a comparison (KL) run reports them.
    Any other id polls as FAILED, so verification is never weakened.
    """

    def __init__(self):
        self._runs: Dict[str, dict] = {}
        path = os.getenv("MOCK_RUNS_FILE", "")
        if not path:
            return
        try:
            with open(path) as f:
                self._runs = json.load(f)
        except Exception as e:
            logger.warning(f"[mock] could not read MOCK_RUNS_FILE={path}: {e}")
            return
        logger.info(f"[mock] seeded {len(self._runs)} run id(s) from {path}")

    def poll(self, run_id: str) -> RunStatus:
        spec = self._runs.get(run_id)
        if spec is None:
            return RunStatus(run_id=run_id, status=RunStatusCode.FAILED, failure_reason="unknown run_id")
        benchmark, file, sha = spec.get("benchmark", "mmlu"), spec.get("file", ""), spec.get("file_sha256", "")
        running = spec.get("status") == "running"
        return RunStatus(
            run_id=run_id,
            status=RunStatusCode.RUNNING if running else RunStatusCode.COMPLETED,
            scores={} if running or spec.get("score") is None else {benchmark: spec["score"]},
            repo=spec.get("repo", ""),
            revision=spec.get("revision", ""),
            model_files=[file] if file else [],
            file_hashes={file: ("sha256", sha)} if file and sha else {},
            benchmarks=[benchmark],
            item_status={benchmark: spec.get("item_status", "completed")},
            measured_memory_bytes=spec.get("measured_memory_bytes"),
            comparison=spec.get("comparison"),
            base_repo=spec.get("base_repo"),
            dataset=spec.get("dataset"),
        )


# ---------------------------------------------------------------------------
# HTTP implementation
# ---------------------------------------------------------------------------

class HttpCoordinator:
    """Real HTTP calls to the coordinator API."""

    def __init__(self, base_url: str, api_key: str, timeout: int = 30):
        self._base = base_url.rstrip("/")
        self._session = requests.Session()
        self._session.headers.update({
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        })
        self._timeout = timeout

    def model_card(self, run_ids: List[str], overrides: dict) -> str:
        resp = self._session.post(
            f"{self._base}/admin/model-cards",
            json={"run_ids": run_ids, "overrides": overrides, "publish": True},
            headers={"Accept": "application/json"},
            timeout=max(self._timeout, 60),
        )
        resp.raise_for_status()
        return resp.json()["markdown"]

    @coordinator_retry
    def poll(self, run_id: str) -> RunStatus:
        resp = self._session.get(f"{self._base}/status/{run_id}", timeout=self._timeout)
        resp.raise_for_status()
        data = resp.json()

        raw_status = data.get("status", "")
        benchmark = data.get("benchmark")
        progress = data.get("progress") or {}
        progress_fields = dict(
            phase=data.get("phase"),
            percent_complete=data.get("percent_complete"),
            last_log_at=progress.get("last_log_at"),
            message=progress.get("message"),
            estimated_seconds_remaining=progress.get("estimated_seconds_remaining"),
            **_extract_model_identity(data),
        )

        if raw_status in ("completed", "cache_hit"):
            scores = _extract_scores(data.get("result"), benchmark) or _extract_scores(data.get("result_summary"), benchmark)
            scores = scores or _extract_item_scores(data)
            return RunStatus(run_id=run_id, status=RunStatusCode.COMPLETED, scores=scores, **progress_fields)

        # A suite run where some children succeeded and others failed. The run
        # is terminal, so it is reported COMPLETED with only the scores that
        # exist — per-benchmark verification decides what each child is worth.
        if raw_status == "partially_completed":
            scores = _extract_scores(data.get("result"), benchmark) or _extract_item_scores(data)
            return RunStatus(run_id=run_id, status=RunStatusCode.COMPLETED, scores=scores, **progress_fields)

        if raw_status in ("failed", "cancelled", "cleanup_failed"):
            return RunStatus(
                run_id=run_id,
                status=RunStatusCode.FAILED,
                failure_reason=data.get("failure_reason") or f"run ended in terminal status {raw_status!r}",
                **progress_fields,
            )

        if raw_status in _IN_PROGRESS:
            return RunStatus(run_id=run_id, status=RunStatusCode.RUNNING, **progress_fields)

        # Unknown status — treat as still running
        logger.warning(f"[http] unknown status {raw_status!r} for {run_id}")
        return RunStatus(run_id=run_id, status=RunStatusCode.RUNNING, **progress_fields)


def _extract_model_identity(data: dict) -> dict:
    """
    Pull the run's model identity out of a /status body.

    `model_source.model` carries the repo, the resolved immutable revision and
    every benchmark-affecting file with its content hash. This is what binds a
    miner-supplied run id to the model they actually submitted.

    A comparison run pins a pair instead, so it has no `model` slot: the
    identity reported is the candidate's, the side the submission names.
    """
    model_source = data.get("model_source") or {}
    model = model_source.get("model") or (model_source.get("candidate") or {}).get("model") or {}
    files = model.get("files") or []

    model_files: List[str] = []
    file_hashes: Dict[str, tuple] = {}
    for entry in files:
        path = entry.get("path")
        if not path:
            continue
        model_files.append(path)
        digest = entry.get("hash") or {}
        algorithm, value = digest.get("algorithm"), digest.get("value")
        if algorithm and value:
            file_hashes[path] = (algorithm, value)

    items = data.get("benchmark_items") or []
    item_status = {
        item["benchmark"]: item.get("status", "")
        for item in items
        if item.get("benchmark")
    }

    benchmarks = data.get("benchmarks") or ([data["benchmark"]] if data.get("benchmark") else [])
    quote = data.get("quote") or {}

    return dict(
        repo=model.get("repo"),
        # `sha` is the resolved immutable commit; `revision` may be a ref like "main".
        revision=model.get("sha") or model.get("revision"),
        model_files=model_files,
        file_hashes=file_hashes,
        benchmarks=list(benchmarks),
        item_status=item_status,
        benchmark_preset=_benchmark_preset(data),
        fluid_practice=(quote.get("fluid_epoch") or {}).get("ranking_eligible") is False,
        comparison=data.get("comparison"),
        dataset=model_source.get("dataset"),
        base_repo=((model_source.get("base") or {}).get("model") or {}).get("repo"),
        measured_memory_bytes=_measured_memory_bytes(data),
        repo_private=bool(model.get("private")),
        repo_gated=bool(model.get("gated")),
    )


def _benchmark_preset(data: dict) -> Optional[Tuple[str, Optional[int]]]:
    """
    The run's preset as (id, version), from the coordinator's top-level
    `benchmark_preset` ({id, version, name} or null). The name is a label that
    can change between versions, so it is not kept.
    """
    stamp = data.get("benchmark_preset")
    if not isinstance(stamp, dict) or not isinstance(stamp.get("id"), str):
        return None
    version = stamp.get("version")
    return stamp["id"], version if isinstance(version, int) and not isinstance(version, bool) else None


def _measured_memory_bytes(data: dict) -> Optional[int]:
    """
    GPU bytes the KL run's candidate holds for the model itself: weights + KV
    cache, from the coordinator's `comparison.models.candidate.vram.measured`
    (`weights_bytes` + `kv_cache_bytes`, read off llama.cpp's buffer log).

    The compute buffer in `total_bytes` is left out on purpose: it is set by the
    runner (ubatch x vocab logits, ~2.4 GB on a 262k vocab), not by the
    quantization, so it would only shift every candidate's figure by the same
    runner-dependent amount. A measurement without the breakdown (the older
    `torch_mem_get_info_delta` method) has no weights figure and is unscoreable.

    Only the candidate's block counts: the base's is another model, and the
    run-level `result`/`result_summary` blocks are not tied to a role, so no
    fallback. Benchmark runs are ignored on purpose, since each loads at its own
    context and the cap must be checked against one. `estimated` is theory from
    the quote — only a real measurement may decide a memory cap.
    """
    candidate = ((data.get("comparison") or {}).get("models") or {}).get("candidate") or {}
    measured = (candidate.get("vram") or {}).get("measured") or {}
    weights, kv = measured.get("weights_bytes"), measured.get("kv_cache_bytes")
    if all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in (weights, kv)):
        return weights + kv
    return None


def _extract_item_scores(data: dict) -> Dict[str, float]:
    """Per-benchmark scores from a suite run's `benchmark_items[]`."""
    scores: Dict[str, float] = {}
    for item in data.get("benchmark_items") or []:
        name = item.get("benchmark")
        if not name or item.get("status") != "completed":
            continue
        extracted = _extract_scores(item.get("result"), name)
        if name in extracted:
            scores[name] = extracted[name]
    return scores


def _extract_scores(result: Optional[dict], benchmark: Optional[str]) -> Dict[str, float]:
    """
    Coordinator result shape varies by engine/benchmark and by which field was
    populated (`result` vs. `/status`'s single-benchmark `result_summary` fallback).
    Try, in order:
    {"results": {"mmlu": {"acc,none": 0.7}}}  (lm_eval `result`)
    {"mmlu": 0.7}                              (flat `result`, keyed by benchmark name)
    {"score": 0.7, "prompt_tokens": ..., ...}  (`result_summary` — single benchmark,
                                                 `score` must be mapped to `benchmark`
                                                 explicitly, not grabbed as a flat dict —
                                                 the other numeric keys are token/sample
                                                 counts, not scores)
    """
    if not result:
        return {}

    # lm_eval nested: result["results"][task]["acc,none"] or ["acc"]
    if "results" in result and isinstance(result["results"], dict):
        scores = {}
        for task, metrics in result["results"].items():
            if isinstance(metrics, dict):
                score = metrics.get("acc,none") or metrics.get("acc") or metrics.get("score")
                if score is not None:
                    # Strip lm_eval suffixes to get plain benchmark name
                    plain = task.split(",")[0].split("|")[0]
                    scores[plain] = float(score)
        if scores:
            return scores

    # result_summary shape: single benchmark's score, plus token/sample counts
    # that must NOT be mistaken for per-benchmark scores.
    if "score" in result and any(k in result for k in ("metrics", "prompt_tokens", "completion_tokens", "total_tokens", "samples")):
        if benchmark and result.get("score") is not None:
            return {benchmark: float(result["score"])}
        return {}

    # Flat dict keyed by benchmark name
    flat = {k: float(v) for k, v in result.items() if isinstance(v, (int, float))}
    if flat:
        return flat

    return {}


# ---------------------------------------------------------------------------
# Model card
# ---------------------------------------------------------------------------

def king_description(
    competition: str, version: int, filename: str, measured_memory_kb: int,
    kl_p99: Optional[float] = None, kl_score: Optional[float] = None,
) -> str:
    lines = [
        f"King of the TPN competition **{competition}** (version {version}), "
        "generated by True Performance Network.\n",
        f"- File: `{filename}`",
        f"- Measured GPU memory: {measured_memory_kb:,} KB",
    ]
    if kl_p99 is not None:
        lines.append(
            f"- Scored KL: {kl_p99:.4g} nats at P99, F16 control vs candidate on the competition's "
            f"private corpus (KL score {kl_score:.4f}). The Fidelity section's mean KL is a different measurement."
        )
    return "\n".join(lines)


def king_card_overrides(dest: str, description: str, base_model: Optional[str]) -> dict:
    return {
        "name": dest.split("/")[-1],
        "repo": dest,
        "description": description,
        "tags": ["gguf", "tao-performance-network"],
        **({"base_model": base_model} if base_model else {}),
    }


def model_card(competition: str, version: int, description: str, scores: Dict[str, float]) -> str:
    """README for a king's copy when the coordinator cannot make one."""
    rows = "\n".join(f"| {name} | {score:.4f} |" for name, score in sorted(scores.items()))
    return f"""---
tags: [gguf, tao-performance-network]
---
# {competition} v{version} king

{description}

| Benchmark | Score |
|---|---|
{rows}
"""


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def make_coordinator() -> Coordinator:
    backend = os.getenv("BENCHMARK_BACKEND", "mock").lower()
    if backend == "http":
        # common.settings owns the default: it carries the required
        # /api/coordinator prefix, without which the bare host's SPA catch-all
        # answers every API path with HTML and a 404.
        from common import settings as common_settings

        base_url = common_settings.COORDINATOR_BASE_URL
        api_key = os.getenv("COORDINATOR_API_KEY", "")
        if not api_key:
            raise RuntimeError("COORDINATOR_API_KEY required for BENCHMARK_BACKEND=http")
        logger.info(f"Coordinator: HTTP -> {base_url}")
        return HttpCoordinator(base_url=base_url, api_key=api_key)

    logger.info("Coordinator: mock (set BENCHMARK_BACKEND=http for real runs)")
    return MockCoordinator()
