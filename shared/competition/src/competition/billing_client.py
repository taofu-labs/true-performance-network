"""
Miner-side client for the benchmark service's billing API.

Miners run their own benchmarks and submit the resulting coordinator run ids to
the leader validator. This client drives the quote -> submit -> poll flow with a billing API
key (`bapi_...`), issued from the benchmark service's Tokens page.

Billing keys are scoped to `/api/v1` only: they cannot call the coordinator
directly, and they cannot buy credits. Top up through the web GUI first.

    client = BillingClient(base_url, api_key)
    quote = client.quote(request)             # price + confirmation token
    order = client.submit(request, quote)     # spends credit, returns order id
    status = client.order_status(order_id)    # run_id lands here once queued
"""
import os
import re
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import requests
from loguru import logger

from common.urls import validate_base_url

DEFAULT_BILLING_URL = os.getenv("BENCHMARK_BILLING_URL", "https://bench.trueperformancenetwork.com/api/v1")

# Order statuses that will never progress further.
_TERMINAL_ORDER_STATUSES = {"completed", "failed", "cancelled", "refunded"}


class BillingError(Exception):
    """A billing API call failed. `code` is the service's machine-readable error code."""

    def __init__(self, message: str, code: str = "", status_code: int = 0, detail: Optional[dict] = None):
        super().__init__(message)
        self.code = code
        self.status_code = status_code
        self.detail = detail or {}


@dataclass
class Quote:
    charged_cents: int
    payable_cents: int
    available_credit_cents: int
    missing_credit_cents: int
    currency: str
    review_required: bool
    confirmation_token: Optional[str]
    estimated_runtime_seconds: Optional[float] = None
    reuse_eligible: bool = False
    settings_fingerprints: Dict[str, str] = field(default_factory=dict)
    skipped_settings: Dict[str, List[str]] = field(default_factory=dict)


@dataclass
class Order:
    id: str
    status: str
    charged_cents: int = 0
    requires_admin_review: bool = False
    # Present once the coordinator has accepted the work. This is the value the
    # miner submits — not the order id.
    run_id: Optional[str] = None
    short_id: Optional[str] = None
    run_status: Optional[str] = None
    failure_reason: Optional[str] = None

    @property
    def run_ref(self) -> Optional[str]:
        """Run id to submit. Prefers the short id (r123)."""
        return self.short_id or self.run_id

    @property
    def is_terminal(self) -> bool:
        return self.status in _TERMINAL_ORDER_STATUSES


class BillingClient:
    def __init__(self, base_url: str = "", api_key: str = "", timeout: int = 60):
        base = base_url or DEFAULT_BILLING_URL
        self._base = validate_base_url(base, setting_name="BENCHMARK_BILLING_URL")
        if not api_key:
            raise BillingError("A benchmark API key is required (BENCHMARK_API_KEY).", code="missing_api_key")
        self._session = requests.Session()
        self._session.headers.update({
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        })
        self._timeout = timeout

    def _call(self, method: str, path: str, **kwargs) -> dict:
        url = f"{self._base}{path}"
        try:
            resp = self._session.request(method, url, timeout=self._timeout, **kwargs)
        except requests.RequestException as e:
            raise BillingError(f"cannot reach benchmark service: {e}", code="unreachable") from e

        if resp.status_code >= 400:
            try:
                error = resp.json().get("error") or {}
            except ValueError:
                error = {}
            raise BillingError(
                error.get("message") or f"HTTP {resp.status_code}",
                code=error.get("code", ""),
                status_code=resp.status_code,
                detail=error.get("details") or {},
            )
        try:
            return resp.json()
        except ValueError as e:
            raise BillingError("benchmark service returned a non-JSON response", code="bad_response") from e

    # ── Quote / submit / poll ─────────────────────────────────────────────

    def quote(
        self,
        request: dict,
        huggingface_token_id: Optional[str] = None,
        path: str = "/benchmarks/quote",
    ) -> Quote:
        """Price one request. `path` selects the service: comparisons quote on
        /comparisons/quote and answer with the same billing_price shape."""
        body: dict = {"request": request}
        if huggingface_token_id:
            body["huggingface_token_id"] = huggingface_token_id
        data = self._call("POST", path, json=body)
        price = data.get("billing_price") or {}
        coordinator_quote = data.get("quote") or {}
        settings = [entry for entry in data.get("benchmark_settings") or [] if entry.get("benchmark")]
        return Quote(
            charged_cents=int(price.get("charged_cents") or 0),
            payable_cents=int(price.get("payable_cents") or 0),
            available_credit_cents=int(price.get("available_credit_cents") or 0),
            missing_credit_cents=int(price.get("missing_credit_cents") or 0),
            currency=price.get("currency") or "usd",
            review_required=bool(price.get("review_required")),
            confirmation_token=data.get("quote_confirmation_token"),
            estimated_runtime_seconds=coordinator_quote.get("estimated_runtime_seconds"),
            reuse_eligible=bool((data.get("reuse") or {}).get("eligible")),
            settings_fingerprints={
                e["benchmark"].split(":")[0]: e["settings_fingerprint"] for e in settings if e.get("settings_fingerprint")
            },
            skipped_settings={
                e["benchmark"].split(":")[0]: [
                    f"{skip.get('key')}: {skip.get('message') or skip.get('reason')}"
                    for skip in (e.get("preset_fit") or {}).get("skipped") or []
                ]
                for e in settings
            },
        )

    def submit(
        self,
        request: dict,
        quote: Optional[Quote] = None,
        huggingface_token_id: Optional[str] = None,
        path: str = "/benchmarks",
    ) -> Order:
        """
        Place a benchmark order, spending prepaid credit.

        Passing the quote echoes its signed confirmation token and asserts the
        price the miner was shown. Without one, `force` accepts whatever the
        service currently charges — API keys only, and still rate limited.
        """
        body: dict = {"request": request}
        if huggingface_token_id:
            body["huggingface_token_id"] = huggingface_token_id
        if quote and quote.confirmation_token:
            body["quote_confirmation_token"] = quote.confirmation_token
            body["expected_charged_cents"] = quote.charged_cents
        else:
            body["force"] = True

        data = self._call("POST", path, json=body)
        order = data.get("order") or {}
        return Order(
            id=order.get("id", ""),
            status=order.get("status", ""),
            charged_cents=int(order.get("charged_cents") or 0),
            requires_admin_review=bool(order.get("requires_admin_review")),
        )

    def order_status(self, order_id: str) -> Order:
        data = self._call("GET", f"/orders/{order_id}/status")
        order = data.get("order") or {}
        run = data.get("coordinator_status") or {}
        return Order(
            id=order.get("id", order_id),
            status=order.get("status", ""),
            charged_cents=int(order.get("charged_cents") or 0),
            requires_admin_review=bool(order.get("requires_admin_review")),
            run_id=run.get("run_id"),
            short_id=run.get("short_id"),
            run_status=run.get("status"),
            failure_reason=run.get("failure_reason") or order.get("failure_classification"),
        )

    def wait_for_run_id(self, order_id: str, timeout: int = 600, poll_interval: int = 10) -> Order:
        """
        Poll an order until the coordinator assigns it a run id.

        The run id appears as soon as the work is queued — long before the
        benchmark finishes — so this returns quickly and does not wait for a
        score. An order that reaches a terminal state without a run id failed.
        """
        deadline = time.monotonic() + timeout
        # The coordinator usually assigns a run id within a second or two of
        # accepting the order, so back off gently rather than paying the full
        # interval on the common case.
        delay = 1.0
        while True:
            order = self.order_status(order_id)
            if order.run_ref:
                return order
            if order.is_terminal:
                raise BillingError(
                    f"order {order_id} ended as '{order.status}' without a run id"
                    + (f": {order.failure_reason}" if order.failure_reason else ""),
                    code="order_without_run",
                )
            if time.monotonic() >= deadline:
                raise BillingError(
                    f"order {order_id} has no run id after {timeout}s (status={order.status})",
                    code="timeout",
                )
            logger.debug(f"order {order_id} status={order.status} — waiting for run id")
            time.sleep(delay)
            delay = min(delay * 2, poll_interval)


def build_request(repository: str, revision: str, file: str, benchmark: str, preset: dict) -> dict:
    """
    Build a benchmark request pinned to exactly the artifact a miner submits.

    The leader verifies the run's repo, revision and file against the
    submission, and its settings fingerprint against the competition's. The
    preset owns every setting, so the request names nothing else.
    """
    return {
        "huggingface_repo": repository,
        "huggingface_revision": revision,
        "model_format": "gguf",
        "model_files": [file],
        **({"quantization": quantization} if (quantization := gguf_quantization(file)) else {}),
        "benchmark": benchmark,
        "preset": {"id": preset["id"], "version": preset["version"]},
    }


COMPARISON_QUOTE_PATH = "/comparisons/quote"
COMPARISON_SUBMIT_PATH = "/comparisons"

# Quantization tag in a GGUF filename, e.g. Model-Q4_K_M.gguf, Model-IQ3_XXS.gguf.
_GGUF_QUANTIZATION = re.compile(
    r"-((?:I?Q\d[0-9_A-Z]*)|F16|F32|BF16|MXFP4|NVFP4)\.gguf$", re.IGNORECASE
)


def gguf_quantization(file: str) -> Optional[str]:
    """
    Quantization tag of a GGUF filename, or None when it carries no tag.

    A repo holding several GGUF variants needs this to disambiguate which one
    model_files selects; a single-variant repo, or one whose quantization the
    service cannot read from metadata, rejects an explicit value instead.
    """
    match = _GGUF_QUANTIZATION.search(file)
    return match.group(1).upper() if match else None


def build_comparison_request(
    repository: str,
    revision: str,
    file: str,
    base_repo: str,
    corpus_id: str,
) -> dict:
    """
    Build the KL comparison request for a competition's pinned base and corpus.

    `reference: transformers` is required, not a default: a gguf reference never
    loads the HF base, so it produces no base-side pairing and the validator
    cannot check the run was measured against the competition's base.
    """
    quantization = gguf_quantization(file)
    return {
        "protocol": "fidelity-v1",
        "workload": "standard",
        "reference": "transformers",
        "base": {"huggingface_repo": base_repo},
        "candidate": {
            "huggingface_repo": repository,
            "huggingface_revision": revision,
            "model_files": [file],
            **({"quantization": quantization} if quantization else {}),
        },
        "dataset": {"kind": "platform", "corpus_id": corpus_id},
    }
