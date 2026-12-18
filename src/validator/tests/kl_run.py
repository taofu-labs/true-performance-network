"""The KL comparison run every competition needs: it is the only source of the
candidate's measured GPU memory. P99 0 nats -> multiplier 1.0, so benchmark
scores read unchanged in tests that are not about KL."""
from competition.benchmark_client import RunStatus, RunStatusCode

KL_RUN_ID = "11111111-1111-4111-8111-111111111111"
KL_RUN = {"b": "kl", "r": KL_RUN_ID}
KL_SPEC = {"model_repo": "org/base", "kl_corpus_id": "corpus-000002"}


def kl_status(repo: str, model_files: list, memory_bytes: int = 900 * 1024, **overrides) -> RunStatus:
    fields = dict(
        run_id=KL_RUN_ID, status=RunStatusCode.COMPLETED,
        repo=repo, revision="b" * 40, model_files=model_files,
        base_repo=KL_SPEC["model_repo"],
        dataset={"kind": "platform", "corpus_id": KL_SPEC["kl_corpus_id"]},
        comparison={
            "protocol": "fidelity-v1", "outcome": "complete", "reference": "transformers",
            "pairings": {"control_to_candidate": {"kl": {"quantiles": {"0.99": 0.0}}}},
        },
        measured_memory_bytes=memory_bytes,
    )
    fields.update(overrides)
    return RunStatus(**fields)
