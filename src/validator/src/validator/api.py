"""
Leader validator's HTTP API.

  /v1/follower/kings — live competitions and their kings; followers set weights on it.
  /v1/head, /v1/submissions — miners POST submissions signed by their hotkey
                       (bittensor btauth/1 headers, receiver = this leader's hotkey).
  /v1/state/*        — full detail (versions, king history, submissions) for dashboards.
  /v1/competitions/* — competition config. GET is public read. Writes (create, new
                       version, close, pause, delete) require
                       Authorization: Bearer <ADMIN_API_KEY>.
  /admin, /v1/admin/* — browser page for creating competitions, signed by a wallet
                       extension and only accepted from ss58 addresses in ADMIN_SIGNERS.
                       Create-only: it can never overwrite, delete or pause anything.

Everything except the admin writes is public. Submissions can carry an HF token and
admin writes a bearer token, so the API MUST be served over HTTPS in any real deployment.
"""
import asyncio
import hmac
import json
import re
import time
from collections import defaultdict, deque
from pathlib import Path

from aiohttp import web
from bittensor import http_auth, sp_core
from loguru import logger
from pydantic import ValidationError

from common.chain import current_block as get_current_block
from common.models.competition import CompetitionSpec, CompetitionType
from common.models.submission import MinerSubmission
from competition.model_store import check_file_readable
from validator.scorer import evaluate_submission, record_runs
from validator import store
from validator import settings as validator_settings


MAX_REQUEST_BODY_BYTES = 256 * 1024

# The admin page waits on a human approving in a wallet extension; the CLI signs
# right before sending, so submissions get a much shorter replay window.
SIGNED_MAX_AGE_SECONDS = 300
SUBMIT_MAX_AGE_SECONDS = 60
SIGNED_ALLOWED_SKEW_SECONDS = 30
_signed_nonces = http_auth.InMemoryNonceStore(
    retention=SIGNED_MAX_AGE_SECONDS + SIGNED_ALLOWED_SKEW_SECONDS
)
STATE_PAGE_DEFAULT, STATE_PAGE_MAX = 100, 500

ADMIN_PAGE = Path(__file__).with_name("admin_page.html")
ADMIN_PAGE_HEADERS = {
    "Cache-Control": "no-store",
    "X-Frame-Options": "DENY",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": "frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
}
SIGNER = web.RequestKey("signer", str)
COMPETITION_ID = re.compile(r"^[a-zA-Z0-9]([a-zA-Z0-9._-]*[a-zA-Z0-9])?$")


def _require_admin_auth(handler):
    """Gate a handler behind Authorization: Bearer <ADMIN_API_KEY>.

    Fails closed: an unset ADMIN_API_KEY returns 503 (endpoint not configured)
    rather than silently accepting all requests. Constant-time compare on the
    token to avoid a timing side-channel on the secret.
    """
    async def wrapped(request: web.Request) -> web.Response:
        expected = validator_settings.ADMIN_API_KEY
        if not expected:
            return web.json_response({"error": "admin API not configured"}, status=503)
        given = request.headers.get("Authorization", "")
        token = given[len("Bearer "):] if given.startswith("Bearer ") else ""
        if not token or not hmac.compare_digest(token, expected):
            return web.json_response({"error": "unauthorized"}, status=401)
        return await handler(request)
    return wrapped


async def _verify_signer(
    request: web.Request, receiver_ss58: str, allowed: set[bytes], denied: str,
    max_age: float = SIGNED_MAX_AGE_SECONDS,
) -> tuple[bytes | None, web.Response | None]:
    """Check a btauth/1 signature from a key in `allowed` (raw public keys).

    The signature covers method, path, body hash, timestamp nonce and this leader's
    hotkey (so a signature for one validator can't be replayed on another). Browser
    wallets sign `<Bytes>payload</Bytes>`; bittensor's verifier accepts both forms.
    Returns (signer public key, None) or (None, error response).
    """
    # Reject unlisted senders before verifying, so strangers' valid signatures
    # can't fill the nonce store. Re-checked below against the verified sender.
    try:
        claimed = sp_core.ss58_decode(request.headers.get(http_auth.HEADER_HOTKEY, ""))
    except ValueError:
        return None, web.json_response({"error": "signature rejected: missing or invalid signer"}, status=401)
    if claimed not in allowed:
        return None, web.json_response({"error": denied}, status=403)
    try:
        caller = http_auth.verify(
            request.headers, await request.read(),
            method=request.method, path=request.path_qs,
            self_hotkey_ss58=receiver_ss58,
            max_age=max_age, allowed_skew=SIGNED_ALLOWED_SKEW_SECONDS,
            nonce_store=_signed_nonces,
        )
    except http_auth.AuthError as e:
        return None, web.json_response({"error": f"signature rejected: {e}"}, status=401)
    signer = sp_core.ss58_decode(caller.hotkey_ss58)
    if signer not in allowed:
        return None, web.json_response({"error": denied}, status=403)
    return signer, None


def _require_admin_signer(handler, receiver_ss58: str):
    """Gate a handler behind a signature from an ADMIN_SIGNERS address. Fails closed:
    empty ADMIN_SIGNERS returns 503."""
    async def wrapped(request: web.Request) -> web.Response:
        if not validator_settings.ADMIN_SIGNERS:
            return web.json_response({"error": "admin signers not configured"}, status=503)
        # Compare public keys: wallets may show the same key under another ss58 prefix.
        allowed = {sp_core.ss58_decode(a) for a in validator_settings.ADMIN_SIGNERS}
        signer, error = await _verify_signer(
            request, receiver_ss58, allowed, "signer is not allowed to create competitions"
        )
        if error:
            return error
        request[SIGNER] = sp_core.ss58_encode(signer)
        return await handler(request)
    return wrapped


def creation_errors(spec: CompetitionSpec, current_block: int) -> list[str]:
    """Checks a new competition must pass on top of CompetitionSpec's own validation.

    Kept out of CompetitionSpec so already-stored specs keep loading unchanged.
    """
    errors = []
    # The id names the king copies' HF repos (tpn-{id}-v{n}-w{n}): HF allows 96 chars, no '--' or '..'.
    if not COMPETITION_ID.match(spec.id) or len(spec.id) > 64 or "--" in spec.id or ".." in spec.id:
        errors.append("id must be up to 64 letters, numbers, dots, underscores or single hyphens")
    if spec.start_block <= current_block:
        errors.append(f"start_block {spec.start_block} is not in the future (current block {current_block})")
    if spec.max_gpu_memory_kb is not None and spec.max_gpu_memory_kb <= 0:
        errors.append("max_gpu_memory_kb must be positive")
    names = [b.name for b in spec.benchmarks]
    if not names or len(set(names)) != len(names):
        errors.append("need at least one benchmark, names must be unique")
    for b in spec.benchmarks:
        if not 0 <= b.min_score <= 1:
            errors.append(f"{b.name}: min_score must be between 0 and 1")
        if not b.settings_fingerprint:
            errors.append(f"{b.name}: settings_fingerprint is required (or a seed_king run to take it from)")
    if (spec.kl_corpus_id and spec.competition_type == CompetitionType.MEMORY_GATED
            and spec.min_kl_score is None):
        errors.append("kl_corpus_id on memory_gated does nothing without min_kl_score")
    return errors


def seed_fingerprints(spec: CompetitionSpec, coordinator) -> CompetitionSpec:
    runs = spec.seed_king.run_ids
    tasks = []
    for task in spec.benchmarks:
        if not task.settings_fingerprint and task.name in runs:
            found = coordinator.poll(runs[task.name]).settings_fingerprints.get(task.name)
            task = task.model_copy(update={"settings_fingerprint": found})
        tasks.append(task)
    return spec.model_copy(update={"benchmarks": tasks})


def _public_submission(row: dict, benchmarks: list[dict] | None = None) -> dict:
    """A rejected submission's run ids stay private: they are paid for and reusable
    with the same model. Only the hotkey, repo and outcome are shown."""
    out = {**row} if benchmarks is None else {**row, "benchmarks": benchmarks}
    if row["status"] != "rejected":
        return out
    payload = json.loads(row["submission_json"])
    run_ids = [r["r"] for r in payload.pop("runs", []) if r.get("r")]
    out["submission_json"] = json.dumps(payload)
    if out.get("failure_reason"):
        for run_id in run_ids:
            out["failure_reason"] = out["failure_reason"].replace(run_id, "<run>")
    if benchmarks is not None:
        out["benchmarks"] = [{"benchmark_name": b["benchmark_name"], "status": b["status"]} for b in benchmarks]
    return out


class LeaderApiMixin:
    leader_api_runner: web.AppRunner | None = None
    leader_api_site: web.TCPSite | None = None
    block_cache_seconds = 1.0
    _block_cache: tuple[float, int] | None = None

    def routes(self, app: web.Application) -> None:
        app.router.add_get("/v1/head", self._h_head)
        app.router.add_get("/v1/follower/kings", self._h_follower_kings)
        app.router.add_post("/v1/submissions", self._h_submit)
        app.router.add_get("/v1/submissions/{submission_id}", self._h_get_submission)
        app.router.add_get("/v1/state/competitions/{competition_id}", self._h_state_competition)
        app.router.add_get("/v1/state/status", self._h_state_status)
        app.router.add_get("/v1/competitions", self._h_list_competitions)
        app.router.add_get("/v1/competitions/{competition_id}", self._h_get_competition)
        app.router.add_post("/v1/competitions", _require_admin_auth(self._h_create_competition))
        app.router.add_post(
            "/v1/competitions/{competition_id}/versions", _require_admin_auth(self._h_add_version)
        )
        app.router.add_post(
            "/v1/competitions/{competition_id}/close", _require_admin_auth(self._h_close_competition)
        )
        app.router.add_delete(
            "/v1/competitions/{competition_id}", _require_admin_auth(self._h_delete_competition)
        )
        app.router.add_post(
            "/v1/competitions/{competition_id}/pause", _require_admin_auth(self._h_pause_competition)
        )
        app.router.add_post(
            "/v1/competitions/{competition_id}/resume", _require_admin_auth(self._h_resume_competition)
        )
        app.router.add_get("/admin", self._h_admin_page)
        app.router.add_post(
            "/v1/admin/competitions", _require_admin_signer(self._h_create_competition, self.hotkey)
        )

    async def _start_leader_api(self):
        app = web.Application(client_max_size=MAX_REQUEST_BODY_BYTES)
        self.routes(app)
        self.leader_api_runner = web.AppRunner(app)
        await self.leader_api_runner.setup()

        self.leader_api_site = web.TCPSite(
            self.leader_api_runner, validator_settings.LEADER_API_HOST, validator_settings.LEADER_API_PORT
        )
        await self.leader_api_site.start()
        logger.info(
            f"Leader API started on http://{validator_settings.LEADER_API_HOST}:{validator_settings.LEADER_API_PORT}"
        )

    async def _block_or_503(self) -> int | web.Response:
        """The current block, read off the event loop and shared for block_cache_seconds,
        so a request flood costs one chain read a second and never stalls the API."""
        cached = self._block_cache
        if cached and time.monotonic() - cached[0] < self.block_cache_seconds:
            return cached[1]
        try:
            block = await asyncio.to_thread(get_current_block, self.subtensor)
        except Exception as e:
            return web.json_response({"error": f"cannot read current block: {e}"}, status=503)
        self._block_cache = (time.monotonic(), block)
        return block

    def _version_param(self, request: web.Request) -> int | None:
        """?version=N, or None for the latest. A typo must not fall through to latest."""
        version = request.query.get("version")
        if version is None:
            return None
        if not version.isdigit():
            raise web.HTTPBadRequest(text=f"version must be a positive integer, got {version!r}")
        return int(version)

    # ── /v1/head, /v1/submissions ────────────────────────────────────────

    async def _h_head(self, request: web.Request) -> web.Response:
        """What a client needs to sign (receiver) and to convert dates to blocks."""
        block = await self._block_or_503()
        if isinstance(block, web.Response):
            return block
        return web.json_response({"block": block, "time_ms": int(time.time() * 1000), "receiver": self.hotkey})

    async def _h_follower_kings(self, request: web.Request) -> web.Response:
        """What followers set weights on: every live version and its king."""
        block = await self._block_or_503()
        if isinstance(block, web.Response):
            return block
        return web.json_response({"block": block, "kings": store.live_kings(self._db, block)})

    async def _h_submit(self, request: web.Request) -> web.Response:
        if self.metagraph is None:
            return web.json_response({"error": "metagraph not loaded"}, status=503)
        # Keyed on public key so a signer under another ss58 prefix maps back to
        # the metagraph's address, which is what weights are set against.
        registered = {sp_core.ss58_decode(h): h for h in self.metagraph.hotkeys}
        signer, error = await _verify_signer(
            request, self.hotkey, set(registered), "hotkey is not registered on this subnet",
            max_age=SUBMIT_MAX_AGE_SECONDS,
        )
        if error:
            return error
        hotkey = registered[signer]
        wait = self._rate_limited(hotkey)
        if wait:
            return web.json_response({"error": f"too many submissions from this hotkey, retry in {wait}s"},
                                     status=429, headers={"Retry-After": str(wait)})

        try:
            submission = MinerSubmission.model_validate_json(await request.read())
        except ValidationError as e:
            return web.json_response({"error": f"invalid submission: {e}"}, status=422)

        block = await self._block_or_503()
        if isinstance(block, web.Response):
            return block
        row = store.get_competition(self._db, submission.competition_id, submission.version)
        if row is None:
            return web.json_response({"error": "competition version not found"}, status=404)
        spec = CompetitionSpec.model_validate(row)
        if not spec.is_live(block):
            return web.json_response({"error": f"{spec.id} v{spec.version} is not live at block {block}"}, status=409)
        missing = [n for n in spec.run_names if n not in submission.run_ids]
        if missing:
            return web.json_response({"error": f"missing runs: {', '.join(missing)}"}, status=422)

        # Checked before the HF call so a busy hotkey can't make the leader call HF,
        # and again after it: no await from there to the insert, so concurrent
        # requests can't both pass.
        duplicate = self._duplicate_error(spec, hotkey, submission.file_sha256)
        if duplicate:
            return duplicate
        try:
            readable = await asyncio.to_thread(
                check_file_readable, submission.repository, submission.file,
                submission.huggingface_revision, submission.hf_token,
            )
        except Exception as e:
            return web.json_response({"error": f"HuggingFace unreachable, try again: {e}"}, status=503)
        if not readable:
            return web.json_response(
                {"error": f"{submission.file} is not readable in {submission.repository} at that revision"
                          + ("" if submission.hf_token else " (private repo? send an hf_token)")},
                status=422,
            )
        # Re-read: the HF check can take several blocks, and submission order is block order.
        block = await self._block_or_503()
        if isinstance(block, web.Response):
            return block
        duplicate = self._duplicate_error(spec, hotkey, submission.file_sha256)
        if duplicate:
            return duplicate
        # And re-read the spec: an admin may have closed it during the HF check.
        spec = CompetitionSpec.model_validate(store.get_competition(self._db, spec.id, spec.version))
        if not spec.is_live(block):
            return web.json_response({"error": f"{spec.id} v{spec.version} closed at block {spec.end_block}"}, status=409)
        submission_id = store.insert_submission(self._db, submission, hotkey, block)
        logger.info(f"Submission {submission_id} for {spec.id} v{spec.version} from {hotkey[:8]} at block {block}")
        return web.json_response({"submission_id": submission_id, "submitted_block": block}, status=202)

    def _rate_limited(self, hotkey: str) -> int:
        """Seconds until this hotkey may submit again (0 = now, and the attempt is counted).
        Every signed attempt counts, refused ones too: each can cost an HF call."""
        # ponytail: in-memory sliding window, reset on restart; bounded by the metagraph's hotkeys.
        times = self.__dict__.setdefault("_submit_times", defaultdict(deque))[hotkey]
        now = time.monotonic()
        while times and now - times[0] >= 60:
            times.popleft()
        if len(times) >= validator_settings.SUBMIT_RATE_PER_MINUTE:
            return int(60 - (now - times[0])) + 1
        times.append(now)
        return 0

    def _duplicate_error(self, spec: CompetitionSpec, hotkey: str, file_sha256: str) -> web.Response | None:
        if store.has_pending(self._db, spec.id, spec.version, hotkey):
            return web.json_response({"error": "this hotkey already has a pending submission"}, status=409)
        if store.sha256_taken(self._db, spec.id, spec.version, file_sha256):
            return web.json_response({"error": "this file was already submitted"}, status=409)
        return None

    async def _h_get_submission(self, request: web.Request) -> web.Response:
        submission_id = request.match_info["submission_id"]
        row = store.get_submission(self._db, int(submission_id)) if submission_id.isdigit() else None
        if row is None:
            return web.json_response({"error": "submission not found"}, status=404)
        return web.json_response(_public_submission(row, store.benchmark_results_for_submission(self._db, row["id"])))

    # ── /v1/state/* ────────────────────────────────────────────────────

    async def _h_state_competition(self, request: web.Request) -> web.Response:
        """One version's state. Submissions newest first, a page at a time:
        ?limit=N (default 100, max 500) and ?before=<submission id> for the next page."""
        competition_id = request.match_info["competition_id"]
        spec = store.get_competition(self._db, competition_id, self._version_param(request))
        if spec is None:
            return web.json_response({"error": "competition not found"}, status=404)
        limit, before = request.query.get("limit", str(STATE_PAGE_DEFAULT)), request.query.get("before")
        if not limit.isdigit() or (before is not None and not before.isdigit()):
            return web.json_response({"error": "limit and before must be non-negative integers"}, status=400)
        limit = min(max(int(limit), 1), STATE_PAGE_MAX)
        version = spec["version"]
        submissions = [_public_submission(r) for r in store.recent_submissions(
            self._db, competition_id, version, limit, int(before) if before else None)]
        return web.json_response({
            "competition": spec,
            "versions": [s["version"] for s in store.list_competitions(self._db) if s["id"] == competition_id],
            "paused_at": store.paused_at(self._db, competition_id, version),
            "kings": store.kings_for_competition(self._db, competition_id, version),
            "submissions": submissions,
            "next_before": submissions[-1]["id"] if len(submissions) == limit else None,
        })

    async def _h_state_status(self, request: web.Request) -> web.Response:
        return web.json_response(await self.get_validator_status())

    # ── /v1/competitions/* ───────────────────────────────────────────────

    async def _h_list_competitions(self, request: web.Request) -> web.Response:
        specs = store.list_competitions(self._db)
        if request.query.get("active") == "true":
            block_param = request.query.get("block")
            if block_param is not None:
                if not block_param.isdigit():
                    return web.json_response(
                        {"error": f"block must be a non-negative integer, got {block_param!r}"}, status=400
                    )
                current_block = int(block_param)
            else:
                current_block = await self._block_or_503()
                if isinstance(current_block, web.Response):
                    return current_block
            specs = [s for s in specs if CompetitionSpec.model_validate(s).is_live(current_block)]
        return web.json_response({"competitions": specs})

    async def _h_get_competition(self, request: web.Request) -> web.Response:
        spec = store.get_competition(self._db, request.match_info["competition_id"], self._version_param(request))
        if spec is None:
            return web.json_response({"error": "competition not found"}, status=404)
        return web.json_response(spec)

    async def _json_body(self, request: web.Request) -> dict | web.Response:
        try:
            data = await request.json()
        except web.HTTPRequestEntityTooLarge:
            return web.json_response({"error": f"request body exceeds {MAX_REQUEST_BODY_BYTES} bytes"}, status=413)
        except Exception:
            return web.json_response({"error": "invalid JSON body"}, status=400)
        if not isinstance(data, dict):
            return web.json_response({"error": "body must be a JSON object"}, status=400)
        return data

    async def _add_version(self, data: dict, current_block: int, close_previous: bool = False) -> web.Response:
        """Store the next version of a competition (v1 if the id is new). A previous
        version still live at the new start_block is closed there if close_previous,
        otherwise refused, so at most one version is ever live. A seed king in the
        spec is verified first; nothing is stored if it fails."""
        competition_id = str(data.get("id", ""))
        latest = store.get_competition(self._db, competition_id)
        try:
            # Never reuse a deleted version's number: its submissions and kings stay behind.
            spec = CompetitionSpec.model_validate({**data, "version": store.max_version(self._db, competition_id) + 1})
        except ValueError as e:
            return web.json_response({"error": f"invalid competition spec: {e}"}, status=422)
        if spec.seed_king and any(not t.settings_fingerprint for t in spec.benchmarks):
            try:
                spec = await asyncio.to_thread(seed_fingerprints, spec, self._get_coordinator())
            except Exception as e:
                return web.json_response({"error": f"seed_king: coordinator unreachable: {e}"}, status=503)
        errors = creation_errors(spec, current_block)
        if errors:
            return web.json_response({"error": "; ".join(errors)}, status=422)

        previous = CompetitionSpec.model_validate(latest) if latest else None
        close = previous is not None and (previous.end_block is None or previous.end_block > spec.start_block)
        if close and not close_previous:
            return web.json_response(
                {"error": f"v{previous.version} is still live at block {spec.start_block}; "
                          "close it first or pass close_previous"}, status=409)
        if close and spec.start_block <= previous.start_block:
            return web.json_response(
                {"error": f"v{spec.version} must start after v{previous.version} (block {previous.start_block})"},
                status=409)

        seed, ev = None, None
        if spec.seed_king:
            seed = MinerSubmission(competition_id=spec.id, version=spec.version, **spec.seed_king.model_dump(exclude={"hotkey"}))
            try:
                readable = await asyncio.to_thread(check_file_readable, seed.repository, seed.file,
                                                   seed.huggingface_revision)
            except Exception as e:
                return web.json_response({"error": f"seed_king: HuggingFace unreachable: {e}"}, status=503)
            if not readable:
                return web.json_response({"error": "seed_king: file is not readable in a public repo "
                                                   "at that revision"}, status=422)
            ev = await asyncio.to_thread(evaluate_submission, seed, spec, self._get_coordinator())
            if ev.retry:
                return web.json_response({"error": f"seed_king: {ev.reason}"}, status=503)
            if not ev.ok:
                return web.json_response({"error": f"seed_king: {ev.reason}", "scores": ev.scores}, status=422)

        if not store.insert_competition(self._db, spec):
            return web.json_response({"error": f"{spec.id} v{spec.version} was created concurrently"}, status=409)
        if close:
            store.update_competition(self._db, previous.model_copy(update={"end_block": spec.start_block}))
            logger.warning(f"Competition {spec.id} v{previous.version} closes at block {spec.start_block}")
        if seed:
            submission_id = store.insert_seed_king(self._db, seed, spec.seed_king.hotkey, spec.start_block,
                                                   ev.final_score, ev.measured_memory_kb, ev.scores)
            record_runs(self._db, submission_id, seed, ev.runs)
        logger.warning(f"Competition {spec.id} v{spec.version} created, live from block {spec.start_block}")
        return web.json_response(spec.model_dump(mode="json"), status=201)

    async def _h_create_competition(self, request: web.Request) -> web.Response:
        """Create a new competition (v1). Bearer admin API and the signed admin page."""
        data = await self._json_body(request)
        if isinstance(data, web.Response):
            return data
        if store.get_competition(self._db, str(data.get("id", ""))) is not None:
            return web.json_response({"error": f"competition {data['id']!r} already exists"}, status=409)
        block = await self._block_or_503()
        if isinstance(block, web.Response):
            return block
        response = await self._add_version(data, block)
        if response.status == 201 and SIGNER in request:
            logger.warning(f"Competition {data['id']} created via admin page, signed by {request[SIGNER]}")
        return response

    async def _h_add_version(self, request: web.Request) -> web.Response:
        """Body: {"spec": {...}, "close_previous": bool}. The version number is assigned.
        A new version starts a new hill, with its own seed_king if the spec has one."""
        competition_id = request.match_info["competition_id"]
        data = await self._json_body(request)
        if isinstance(data, web.Response):
            return data
        if store.get_competition(self._db, competition_id) is None:
            return web.json_response({"error": "competition not found"}, status=404)
        if not isinstance(data.get("spec"), dict):
            return web.json_response({"error": "body needs a spec object"}, status=400)
        block = await self._block_or_503()
        if isinstance(block, web.Response):
            return block
        return await self._add_version({**data["spec"], "id": competition_id}, block,
                                       data.get("close_previous") is True)

    async def _h_close_competition(self, request: web.Request) -> web.Response:
        """Body: {"end_block": N}. Closes a version (latest by default) at N, which may
        not be in the past and can only move an existing end earlier."""
        competition_id = request.match_info["competition_id"]
        row = store.get_competition(self._db, competition_id, self._version_param(request))
        if row is None:
            return web.json_response({"error": "competition not found"}, status=404)
        data = await self._json_body(request)
        if isinstance(data, web.Response):
            return data
        end_block = data.get("end_block")
        if not isinstance(end_block, int) or isinstance(end_block, bool):
            return web.json_response({"error": "end_block must be an integer"}, status=400)
        block = await self._block_or_503()
        if isinstance(block, web.Response):
            return block
        if end_block < block:
            return web.json_response({"error": f"end_block {end_block} is in the past (block {block})"}, status=422)
        if row["end_block"] is not None and end_block > row["end_block"]:
            return web.json_response({"error": f"already closes at {row['end_block']}; it can only move earlier"},
                                     status=409)
        try:
            spec = CompetitionSpec.model_validate({**row, "end_block": end_block})
        except ValueError as e:
            return web.json_response({"error": str(e)}, status=422)
        store.update_competition(self._db, spec)
        logger.warning(f"Competition {spec.id} v{spec.version} closes at block {end_block} via admin API")
        return web.json_response(spec.model_dump(mode="json"))

    async def _h_delete_competition(self, request: web.Request) -> web.Response:
        """Remove one version (latest by default). 409 if it has submissions, unless ?force=true."""
        competition_id = request.match_info["competition_id"]
        spec = store.get_competition(self._db, competition_id, self._version_param(request))
        if spec is None:
            return web.json_response({"error": "competition not found"}, status=404)
        version = spec["version"]
        force = request.query.get("force") == "true"
        if not force and store.competition_has_state(self._db, competition_id, version):
            return web.json_response(
                {"error": "competition has submissions; refusing to delete",
                 "hint": "retry with ?force=true to delete the spec anyway (submissions are left in place)"},
                status=409,
            )
        store.delete_competition(self._db, competition_id, version)
        logger.warning(f"Competition {competition_id} v{version} deleted via admin API (force={force})")
        return web.json_response({"deleted": competition_id, "version": version, "forced": force})

    async def _h_pause_competition(self, request: web.Request) -> web.Response:
        return await self._set_competition_paused(request, paused=True)

    async def _h_resume_competition(self, request: web.Request) -> web.Response:
        return await self._set_competition_paused(request, paused=False)

    async def _set_competition_paused(self, request: web.Request, paused: bool) -> web.Response:
        """Set or clear one version's pause flag (latest by default). Idempotent."""
        competition_id = request.match_info["competition_id"]
        spec = store.get_competition(self._db, competition_id, self._version_param(request))
        if spec is None:
            return web.json_response({"error": "competition not found"}, status=404)
        version = spec["version"]
        store.set_paused(self._db, competition_id, version, paused)
        logger.warning(f"Competition {competition_id} v{version} {'paused' if paused else 'resumed'} via admin API")
        return web.json_response({
            "competition_id": competition_id, "version": version, "paused": paused,
            "paused_at": store.paused_at(self._db, competition_id, version),
        })

    # ── /admin ───────────────────────────────────────────────────────────

    async def _h_admin_page(self, request: web.Request) -> web.Response:
        if not validator_settings.ADMIN_SIGNERS:
            raise web.HTTPNotFound()
        return web.Response(
            text=ADMIN_PAGE.read_text(), content_type="text/html", headers=ADMIN_PAGE_HEADERS
        )
