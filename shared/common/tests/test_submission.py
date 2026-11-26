import json

import pytest
from pydantic import ValidationError

from common.models.submission import BenchmarkRun, MinerSubmission


def make_submission(**overrides) -> MinerSubmission:
    fields = dict(
        competition_id="comp1", version=1, runs=[BenchmarkRun(b="mmlu", r="r1234")],
        repository="user/repo", file="model.gguf", file_sha256="a" * 64,
        huggingface_revision="b" * 40,
    )
    fields.update(overrides)
    return MinerSubmission(**fields)


@pytest.mark.parametrize("bad", [
    "", "r0", "r01234", "1234", "notarunid", "r12 34", "../../etc/passwd", "4f4e3548-32b9-2120",
])
def test_rejects_malformed_run_ids(bad):
    with pytest.raises(ValidationError):
        BenchmarkRun(b="mmlu", r=bad)


def test_accepts_a_uuid_run_id():
    assert BenchmarkRun(b="mmlu", r="4f4e3548-32b9-2120-a1b2-0123456789ab")


def test_hf_token_never_serializes():
    submission = make_submission(hf_token="hf_secret")
    assert submission.hf_token == "hf_secret"
    assert "hf_secret" not in submission.model_dump_json()
    assert "hf_secret" not in repr(submission)
    assert "hf_token" not in json.loads(submission.model_dump_json())


def test_run_ids_later_duplicate_wins():
    runs = [BenchmarkRun(b="mmlu", r="r1"), BenchmarkRun(b="gsm8k", r="r2"), BenchmarkRun(b="mmlu", r="r3")]
    assert make_submission(runs=runs).run_ids == {"mmlu": "r3", "gsm8k": "r2"}


@pytest.mark.parametrize("field,bad", [
    ("repository", "https://huggingface.co/user/repo"),
    ("file_sha256", "a" * 63),
    ("huggingface_revision", "xyz"),
])
def test_rejects_malformed_fields(field, bad):
    with pytest.raises(ValidationError, match=field):
        make_submission(**{field: bad})


def test_normalises_hash_case():
    submission = make_submission(file_sha256="A" * 64, huggingface_revision="B" * 40)
    assert (submission.file_sha256, submission.huggingface_revision) == ("a" * 64, "b" * 40)
