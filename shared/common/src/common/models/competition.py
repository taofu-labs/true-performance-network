from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field, field_validator, model_validator

from common.models.submission import SubmittedModel


class SeedKing(SubmittedModel):
    # Paid this version's share while the seed holds the hill. None, or not
    # registered on the subnet = the share burns to uid 0.
    hotkey: Optional[str] = None

    @field_validator("hotkey")
    @classmethod
    def normalize_hotkey(cls, v: Optional[str]) -> Optional[str]:
        """Store it as the metagraph shows it (prefix 42): weights match on that string."""
        if not v or not v.strip():
            return None
        from bittensor import sp_core
        try:
            return sp_core.ss58_encode(sp_core.ss58_decode(v.strip()))
        except ValueError:
            raise ValueError(f"seed_king.hotkey {v!r} is not an ss58 address") from None


class CompetitionType(str, Enum):
    # Gates: every benchmark >= min_score and kl_norm >= min_kl_score. The hill
    # is taken on lower measured memory.
    MEMORY_GATED = "memory_gated"
    # Gate: measured memory <= max_gpu_memory_kb. The hill is taken on a higher
    # benchmark composite (weakest benchmark x KL multiplier).
    GPU_MEMORY_CEILING = "gpu_memory_ceiling"


# Reserved run name: miners submit the KL run as {"b": "kl", "r": "r1234"}, so it
# arrives through MinerSubmission.run_ids without a payload spec bump.
KL_RUN_NAME = "kl"


class BenchmarkPreset(BaseModel):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{0,47}$")
    version: int = Field(ge=1)


class BenchmarkTask(BaseModel):
    name: str
    min_score: float
    settings_fingerprint: Optional[str] = Field(default=None, pattern=r"^[0-9a-f]{16}$")


# Version 1 was commit/reveal; such a row must fail to load, not run with its
# old fields ignored.
SPEC_SCHEMA_VERSION = 3


class CompetitionSpec(BaseModel):
    schema_version: int = SPEC_SCHEMA_VERSION
    # Lineage id: stays the same across versions. (id, version) names one spec.
    id: str
    version: int = 1
    name: str
    description: Optional[str] = None
    model_repo: Optional[str] = None  # HF repo ID of the base model miners should optimize
    # Platform corpus the KL run must measure on. Its text is never exposed (the
    # catalog publishes rounded counts only), so miners cannot tune against it.
    # None disables KL scoring.
    kl_corpus_id: Optional[str] = None

    # Live from start_block until end_block (exclusive). No end_block = open-ended;
    # an admin closes the competition by setting one.
    start_block: int
    end_block: Optional[int] = None

    preset: BenchmarkPreset
    benchmarks: List[BenchmarkTask]

    emission_weight: float = 1.0  # this competition's fixed share of total network weight (0,1]

    competition_type: CompetitionType = CompetitionType.MEMORY_GATED
    # GPU_MEMORY_CEILING only: cap on the GPU memory (KB, full offload) the
    # coordinator measures while loading the candidate.
    max_gpu_memory_kb: Optional[int] = None
    # MEMORY_GATED only: lowest kl_norm a candidate may have. None = no KL gate.
    min_kl_score: Optional[float] = None

    # King of the hill: see competition.scoring.required_improvement.
    min_improvement: float = 0.01
    improvement_decay_blocks: int = 72 * 3600 // 12  # 72 h of 12 s blocks
    # Blocks a new king's copy stays private in our HF org before it is published.
    king_private_blocks: int = 7200

    # The team's model to beat: verified like any submission when this version is
    # created, must be in a public repo, and is never copied. Its share goes to
    # seed_king.hotkey, or burns without one.
    seed_king: Optional[SeedKing] = None

    @field_validator("schema_version")
    @classmethod
    def schema_version_must_be_current(cls, v: int) -> int:
        if v != SPEC_SCHEMA_VERSION:
            raise ValueError(
                f"competition spec schema_version {v} is not supported (need {SPEC_SCHEMA_VERSION})"
            )
        return v

    @field_validator("model_repo")
    @classmethod
    def normalize_model_repo(cls, v: Optional[str]) -> Optional[str]:
        """Accept a pasted HF URL: the coordinator reports the base as `org/model`,
        so a stored URL would fail every KL base check."""
        if v is None:
            return None
        v = v.strip().removesuffix("/")
        for prefix in ("https://huggingface.co/", "http://huggingface.co/", "huggingface.co/"):
            if v.lower().startswith(prefix):
                v = v[len(prefix):]
                break
        return v or None

    @model_validator(mode="after")
    def validate_kl_run_name_not_a_benchmark(self):
        """A benchmark named `kl` would collide with the multiplier in verified_scores."""
        if any(t.name == KL_RUN_NAME for t in self.benchmarks):
            raise ValueError(f"'{KL_RUN_NAME}' is reserved for the KL comparison run and cannot name a benchmark")
        return self

    @model_validator(mode="after")
    def validate_kl_corpus_has_a_base(self):
        """Without a pinned base the miner picks what they're compared against,
        e.g. a weak model their quant barely diverges from."""
        if self.kl_corpus_id and not self.model_repo:
            raise ValueError(
                "kl_corpus_id requires model_repo: it is the base the KL run compares against"
            )
        return self

    @model_validator(mode="after")
    def validate_max_gpu_memory_kb(self):
        if self.competition_type == CompetitionType.GPU_MEMORY_CEILING and not self.max_gpu_memory_kb:
            raise ValueError("max_gpu_memory_kb is required when competition_type is gpu_memory_ceiling")
        return self

    @model_validator(mode="after")
    def validate_kl_gate_has_a_kl_run(self):
        if self.min_kl_score is None:
            return self
        if not self.kl_corpus_id:
            raise ValueError("min_kl_score requires kl_corpus_id: without it there is no KL run to gate on")
        if not (0 < self.min_kl_score <= 1.0):
            raise ValueError(f"min_kl_score must be in (0, 1], got {self.min_kl_score}")
        return self

    @model_validator(mode="after")
    def validate_numbers(self):
        if not (0 < self.emission_weight <= 1.0):
            raise ValueError(f"emission_weight must be in (0, 1], got {self.emission_weight}")
        if self.version < 1:
            raise ValueError(f"version must be >= 1, got {self.version}")
        if self.end_block is not None and self.end_block <= self.start_block:
            raise ValueError("end_block must be after start_block")
        if not (0 <= self.min_improvement < 1):
            raise ValueError(f"min_improvement must be in [0, 1), got {self.min_improvement}")
        if self.improvement_decay_blocks <= 0:
            raise ValueError("improvement_decay_blocks must be positive")
        if self.king_private_blocks < 0:
            raise ValueError("king_private_blocks must be >= 0")
        return self

    @property
    def run_names(self) -> List[str]:
        """Runs a submission must name: every benchmark, plus the KL run if configured."""
        return [t.name for t in self.benchmarks] + ([KL_RUN_NAME] if self.kl_corpus_id else [])

    def is_live(self, current_block: int) -> bool:
        """Accepting submissions and paying its king."""
        return self.start_block <= current_block and (
            self.end_block is None or current_block < self.end_block
        )
