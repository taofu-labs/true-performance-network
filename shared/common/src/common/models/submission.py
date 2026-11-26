import re
from typing import Dict, List, Optional
from pydantic import BaseModel, Field, field_validator


# Coordinator run ids are either a short id ("r1234") or a full UUID. Both are
# accepted by the coordinator's /status/:run_id route.
_RUN_ID_RE = re.compile(r"^(r[1-9][0-9]{0,18}|[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})$")


class BenchmarkRun(BaseModel):
    """Coordinator run the miner submits for one benchmark."""
    b: str  # benchmark name
    r: str  # coordinator run id (short id or UUID)

    @field_validator("r")
    @classmethod
    def run_id_must_be_well_formed(cls, v: str) -> str:
        if not _RUN_ID_RE.match(v):
            raise ValueError("run id must be a coordinator short id (r123) or a UUID")
        return v


class SubmittedModel(BaseModel):
    """A model on HF and the coordinator runs that benchmarked it."""
    runs: List[BenchmarkRun]
    repository: str  # bare HF repo ID: "user/repo"
    file: str
    file_sha256: str
    huggingface_revision: str  # immutable HF commit SHA the model was uploaded at

    @field_validator("repository")
    @classmethod
    def repository_must_not_be_url(cls, v: str) -> str:
        if v.startswith("https://") or v.startswith("http://"):
            raise ValueError("repository must be a bare HF repo ID (e.g. user/repo), not a URL")
        return v

    @field_validator("huggingface_revision")
    @classmethod
    def revision_must_be_git_sha(cls, v: str) -> str:
        # HF commit oids are 40-char git SHA-1; accept 7-64 hex to tolerate short/variant forms.
        if not (7 <= len(v) <= 64) or not all(c in "0123456789abcdefABCDEF" for c in v):
            raise ValueError("huggingface_revision must be a hex commit SHA (7-64 chars)")
        return v.lower()

    @field_validator("file_sha256")
    @classmethod
    def sha256_must_be_hex64(cls, v: str) -> str:
        if len(v) != 64 or not all(c in "0123456789abcdefABCDEF" for c in v):
            raise ValueError("file_sha256 must be 64 hex characters")
        return v.lower()

    @property
    def run_ids(self) -> Dict[str, str]:
        """{benchmark_name: coordinator_run_id}. Later duplicates win."""
        return {run.b: run.r for run in self.runs}


class MinerSubmission(SubmittedModel):
    """What a miner submits to the leader for one competition version."""
    competition_id: str
    version: int
    # Read access to a private repo. Never serialized: the store keeps it in its
    # own column and drops it once it is no longer needed.
    hf_token: Optional[str] = Field(default=None, exclude=True, repr=False)
