import json
import requests
import pytest

from competition.benchmark_client import (
    HttpCoordinator,
    MockCoordinator,
    RunStatusCode,
    _extract_model_identity,
    _extract_scores,
    make_coordinator,
)


def test_mock_coordinator_serves_only_the_seeded_runs(monkeypatch, tmp_path):
    runs = tmp_path / "runs.json"
    runs.write_text(json.dumps({
        "r1": {"repo": "user/repo", "revision": "b" * 40, "file": "m.gguf", "file_sha256": "c" * 64,
               "benchmark": "mmlu", "score": 0.7, "measured_memory_bytes": 1024},
        "r2": {"repo": "user/repo", "revision": "b" * 40, "file": "m.gguf", "status": "running"},
    }))
    monkeypatch.setenv("MOCK_RUNS_FILE", str(runs))
    c = MockCoordinator()
    done = c.poll("r1")
    assert done.status == RunStatusCode.COMPLETED and done.scores == {"mmlu": 0.7}
    assert (done.repo, done.model_files, done.file_hashes) == ("user/repo", ["m.gguf"], {"m.gguf": ("sha256", "c" * 64)})
    assert c.poll("r2").status == RunStatusCode.RUNNING
    assert c.poll("r404").status == RunStatusCode.FAILED


def test_extract_scores_lm_eval_nested_shape():
    result = {"results": {"mmlu": {"acc,none": 0.71}}}
    assert _extract_scores(result, "mmlu") == {"mmlu": 0.71}


def test_extract_scores_result_summary_maps_score_to_benchmark_name():
    result = {"score": 0.42, "prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150, "samples": 20}
    assert _extract_scores(result, "gsm8k") == {"gsm8k": 0.42}


def test_extract_scores_flat_dict_keyed_by_benchmark():
    assert _extract_scores({"mmlu": 0.7, "gsm8k": 0.3}, "mmlu") == {"mmlu": 0.7, "gsm8k": 0.3}


def test_extract_scores_empty_result_returns_empty():
    assert _extract_scores(None, "mmlu") == {}
    assert _extract_scores({}, "mmlu") == {}


def test_make_coordinator_defaults_to_mock(monkeypatch):
    monkeypatch.delenv("BENCHMARK_BACKEND", raising=False)
    assert isinstance(make_coordinator(), MockCoordinator)


def test_make_coordinator_http_requires_api_key(monkeypatch):
    monkeypatch.setenv("BENCHMARK_BACKEND", "http")
    monkeypatch.delenv("COORDINATOR_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        make_coordinator()


def test_make_coordinator_http_with_api_key(monkeypatch):
    monkeypatch.setenv("BENCHMARK_BACKEND", "http")
    monkeypatch.setenv("COORDINATOR_API_KEY", "test-key")
    coordinator = make_coordinator()
    assert isinstance(coordinator, HttpCoordinator)


class _FakeResp:
    def __init__(self, payload, ok=True):
        self._payload = payload
        self.ok = ok

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


def test_http_coordinator_poll_cache_hit_is_completed():
    http = HttpCoordinator(base_url="http://example.invalid", api_key="k")
    http._session.get = lambda *a, **k: _FakeResp({"status": "cache_hit", "result": {"gsm8k": 0.9}})
    status = http.poll("run1")
    assert status.status == RunStatusCode.COMPLETED
    assert status.scores == {"gsm8k": 0.9}


def test_http_coordinator_model_card_publishes_and_returns_the_markdown():
    http = HttpCoordinator(base_url="http://example.invalid", api_key="k")
    sent = {}

    def post(url, **kwargs):
        sent.update(url=url, **kwargs)
        return _FakeResp({"markdown": "# card", "published": True})
    http._session.post = post

    assert http.model_card(["r1", "r2"], {"name": "x"}) == "# card"
    assert sent["url"] == "http://example.invalid/admin/model-cards"
    assert sent["json"] == {"run_ids": ["r1", "r2"], "overrides": {"name": "x"}, "publish": True}
    assert sent["headers"] == {"Accept": "application/json"}


def test_http_coordinator_poll_cancelled_is_failed():
    http = HttpCoordinator(base_url="http://example.invalid", api_key="k")
    http._session.get = lambda *a, **k: _FakeResp({"status": "cancelled"})
    status = http.poll("run1")
    assert status.status == RunStatusCode.FAILED


def test_http_coordinator_poll_in_progress_status_is_running():
    http = HttpCoordinator(base_url="http://example.invalid", api_key="k")
    http._session.get = lambda *a, **k: _FakeResp({"status": "benchmarking"})
    status = http.poll("run1")
    assert status.status == RunStatusCode.RUNNING


def test_http_coordinator_poll_in_progress_carries_phase_and_progress():
    http = HttpCoordinator(base_url="http://example.invalid", api_key="k")
    http._session.get = lambda *a, **k: _FakeResp({
        "status": "benchmarking",
        "phase": "lm_eval_running",
        "percent_complete": 62,
        "progress": {
            "message": "lm-eval progress: 40 of 100.",
            "last_log_at": "2026-08-11T00:00:00Z",
            "estimated_seconds_remaining": 1200,
        },
    })
    status = http.poll("run1")
    assert status.phase == "lm_eval_running"
    assert status.percent_complete == 62
    assert status.message == "lm-eval progress: 40 of 100."
    assert status.last_log_at == "2026-08-11T00:00:00Z"
    assert status.estimated_seconds_remaining == 1200


def test_http_coordinator_poll_attributes_score_via_response_benchmark_field():
    http = HttpCoordinator(base_url="http://example.invalid", api_key="k")
    http._session.get = lambda *a, **k: _FakeResp({
        "status": "completed",
        "benchmark": "gsm8k",
        "result_summary": {"score": 0.55, "prompt_tokens": 10, "samples": 5},
    })
    status = http.poll("run1")
    assert status.status == RunStatusCode.COMPLETED
    assert status.scores == {"gsm8k": 0.55}


class _FakeErrorResp:
    """Mimics a requests.Response for building an HTTPError with status_code/headers."""
    def __init__(self, status_code, headers=None):
        self.status_code = status_code
        self.headers = headers or {}
        self.text = ""

    def json(self):
        return {}


def _http_error(status_code, headers=None):
    return requests.HTTPError(response=_FakeErrorResp(status_code, headers))


def test_http_coordinator_poll_does_not_retry_an_unknown_run(monkeypatch):
    """A 404 is the miner's bad run id: it must surface at once, not after backoff."""
    http = HttpCoordinator(base_url="http://example.invalid", api_key="k")
    calls = {"n": 0}

    def fake_get(*a, **k):
        calls["n"] += 1
        raise _http_error(404)

    monkeypatch.setattr(http._session, "get", fake_get)
    with pytest.raises(requests.HTTPError):
        http.poll("r1")
    assert calls["n"] == 1


def test_http_coordinator_poll_retries_503_then_succeeds(monkeypatch):
    http = HttpCoordinator(base_url="http://example.invalid", api_key="k")
    monkeypatch.setattr("competition.benchmark_client.SUBMIT_RETRY_BASE_DELAY", 0.0)
    monkeypatch.setattr("time.sleep", lambda s: None)

    calls = {"n": 0}

    def fake_get(*a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            raise _http_error(503)
        return _FakeResp({"status": "completed", "result": {"mmlu": 0.8}})

    monkeypatch.setattr(http._session, "get", fake_get)
    status = http.poll("run1")
    assert status.status == RunStatusCode.COMPLETED
    assert calls["n"] == 2


# ---------------------------------------------------------------------------
# Model identity extraction
#
# These fields are what bind a miner-supplied run id to the model they
# submitted. Without them a run id proves nothing.
# ---------------------------------------------------------------------------

def _status_body(**overrides):
    body = {
        "run_id": "abc", "short_id": "r1234", "status": "completed",
        "benchmark": "mmlu", "benchmarks": ["mmlu"],
        "model_source": {"model": {
            "repo": "user/repo",
            "revision": "main",
            "sha": "b" * 40,
            "files": [
                {"path": "model.gguf", "role": "model",
                 "hash": {"algorithm": "sha256", "value": "a" * 64}, "size": 10},
                {"path": "tokenizer.json", "role": "tokenizer",
                 "hash": {"algorithm": "git_blob", "value": "deadbeef"}, "size": 1},
            ],
        }},
        "benchmark_items": [
            {"benchmark": "mmlu", "status": "completed",
             "result": {"results": {"mmlu": {"acc,none": 0.71}}}},
        ],
        "result": {"results": {"mmlu": {"acc,none": 0.71}}},
    }
    body.update(overrides)
    return body


def test_extract_model_identity_prefers_resolved_sha_over_ref():
    """`revision` may be a mutable ref like "main"; `sha` is the immutable
    commit the coordinator resolved it to. Only the latter pins content."""
    identity = _extract_model_identity(_status_body())
    assert identity["revision"] == "b" * 40


def test_extract_model_identity_collects_files_and_hash_algorithms():
    identity = _extract_model_identity(_status_body())
    assert identity["model_files"] == ["model.gguf", "tokenizer.json"]
    assert identity["file_hashes"]["model.gguf"] == ("sha256", "a" * 64)
    # Non-LFS files carry a git_blob hash, which is not a content sha256 —
    # the algorithm must be preserved so verification can skip comparing it.
    assert identity["file_hashes"]["tokenizer.json"] == ("git_blob", "deadbeef")


def test_extract_model_identity_skips_files_without_a_usable_hash():
    body = _status_body()
    body["model_source"]["model"]["files"] = [
        {"path": "model.gguf", "role": "model", "hash": {}},
        {"path": "no-path-entry", "role": "model"},
        {"role": "model", "hash": {"algorithm": "sha256", "value": "c" * 64}},  # no path
    ]
    identity = _extract_model_identity(body)
    assert identity["model_files"] == ["model.gguf", "no-path-entry"]
    assert identity["file_hashes"] == {}


def test_extract_model_identity_tolerates_missing_model_source():
    """A response without model_source must yield empty identity rather than
    raising — verification then rejects it for having no identity."""
    identity = _extract_model_identity({"status": "completed"})
    assert identity["repo"] is None
    assert identity["model_files"] == []
    assert identity["benchmarks"] == []


def test_http_poll_populates_verification_fields():
    http = HttpCoordinator(base_url="http://example.invalid", api_key="k")
    http._session.get = lambda *a, **k: _FakeResp(_status_body())

    status = http.poll("r1234")
    assert status.status == RunStatusCode.COMPLETED
    assert status.repo == "user/repo"
    assert status.revision == "b" * 40
    assert "model.gguf" in status.model_files
    assert status.benchmarks == ["mmlu"]
    assert status.scores == {"mmlu": 0.71}


def test_http_poll_reads_parallel_lane_suite_scores_from_items():
    http = HttpCoordinator(base_url="http://example.invalid", api_key="k")
    item = lambda name, score: {"benchmark": name, "status": "completed",
                                "result": {"score": score, "metrics": {}, "samples": 10, "benchmark": name}}
    http._session.get = lambda *a, **k: _FakeResp(_status_body(
        benchmark="fluid_knowledge", benchmarks=["fluid_knowledge", "ifeval"],
        result={"execution_policy": "parallel_lanes", "execution_lane_count": 2, "benchmark_count": 2,
                "succeeded_count": 2, "failed_count": 0, "benchmarks": [], "vram": None},
        benchmark_items=[item("fluid_knowledge", 0.6886), item("ifeval", 0.8550)],
    ))

    assert http.poll("r3510").scores == {"fluid_knowledge": 0.6886, "ifeval": 0.8550}


def test_http_poll_partially_completed_is_terminal_with_partial_scores():
    """A suite where some children succeeded and others failed is terminal.
    Treating it as still-running would hang verification until the cutoff."""
    http = HttpCoordinator(base_url="http://example.invalid", api_key="k")
    http._session.get = lambda *a, **k: _FakeResp(_status_body(
        status="partially_completed",
        benchmarks=["mmlu", "gsm8k"],
        result=None,
        benchmark_items=[
            {"benchmark": "mmlu", "status": "completed",
             "result": {"results": {"mmlu": {"acc,none": 0.71}}}},
            {"benchmark": "gsm8k", "status": "failed", "result": None},
        ],
    ))

    status = http.poll("r1234")
    assert status.status == RunStatusCode.COMPLETED
    assert status.scores == {"mmlu": 0.71}
    assert status.item_status == {"mmlu": "completed", "gsm8k": "failed"}


def test_extract_model_identity_reads_fluid_practice():
    from competition.benchmark_client import _extract_model_identity
    data = {"benchmark": "fluid_knowledge", "quote": {
        "fluid_epoch": {"epoch_id": "epoch-000001-r7", "ranking_eligible": False},
    }}
    assert _extract_model_identity(data)["fluid_practice"] is True
    plain = _extract_model_identity({"benchmark": "mmlu", "result": {"mmlu": 0.7}})
    assert plain["fluid_practice"] is False

@pytest.mark.parametrize("stamp, expected", [
    ({"id": "tpn-comp", "version": 1, "name": "TPN competition"}, ("tpn-comp", 1)),
    ({"id": "tpn-comp", "version": None, "name": None}, ("tpn-comp", None)),
    (None, None),
    ("tpn-comp", None),
])
def test_extract_model_identity_reads_the_runs_benchmark_preset(stamp, expected):
    from competition.benchmark_client import _extract_model_identity
    identity = _extract_model_identity({"benchmark": "mmlu", "benchmark_preset": stamp})
    assert identity["benchmark_preset"] == expected


def test_king_description_states_the_scored_kl_only_when_there_is_one():
    from competition.benchmark_client import king_description
    args = ("c1", 1, "m.gguf", 900)
    assert "Scored KL" not in king_description(*args)
    assert "- Scored KL: 0.1455 nats at P99" in king_description(*args, 0.1455, 0.8646)
    assert "(KL score 0.8646)" in king_description(*args, 0.1455, 0.8646)
