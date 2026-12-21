# TPN Validator

Two validator modes, controlled by `VALIDATOR_MODE` (`.env`):

- **leader** — accepts signed miner submissions, verifies their benchmark and KL run
  ids against the coordinator, evaluates them one at a time in submission order
  against the current king (see [Overview](../../docs/Overview.md#taking-the-hill)),
  copies each new king into the TPN HF org, sets weights, and serves the HTTP API.
  It runs no inference; it downloads a model only to copy a new king.
- **follower** — reads the live kings from the leader's API and sets the same weights.

Both modes pay each live competition's `emission_weight` to its king, burn the rest
to uid 0, and fall back to stake-weighted consensus weights from chain when no
competition is live (or, for a follower, when the leader is unreachable).

## Persistence

All leader state (competitions and their versions, submissions, run verifications,
king history) lives in one SQLite file:

```
~/.tpn/validator-storage/validator.db      # POSIX
%APPDATA%/tpn/validator-storage/validator.db  # Windows
```

A commit/reveal-era database is moved aside to `validator.v1.db` on first start.
`python main.py --clean` wipes the database before starting.

## Configuration

```
VALIDATOR_MODE=leader              # "leader" | "follower"
```

### Leader mode

```
LEADER_API_HOST=127.0.0.1         # default; the proxy reaches it on loopback
LEADER_API_PORT=9200
SUBMIT_RATE_PER_MINUTE=5           # signed submissions per hotkey per minute
ADMIN_API_KEY=                     # enables the admin write endpoints
ADMIN_SIGNERS=                     # ss58 addresses allowed to use the /admin page
HF_KING_ORG=                       # HF org new kings are copied into (with HF_KING_TOKEN)
HF_KING_TOKEN=                     # write token for HF_KING_ORG
```

Run the leader's API behind a reverse proxy (HTTPS): submissions can carry HF
tokens and admin calls a bearer token. Everything except the admin writes is public.
The API and health server listen on `127.0.0.1` by default; set `LEADER_API_HOST` /
`VALIDATOR_HEALTH_HOST` to `0.0.0.0` only when the proxy runs on another host or container.

Rate limits are split between the two: the leader limits submissions per signed
hotkey (a proxy can't see it), and the proxy should limit requests per client IP,
which the leader can't see behind it. A reasonable start is 10 req/s per IP with a
burst of 20 on `/v1/*`, and 1 req/s on `POST /v1/submissions` and `/v1/admin/*`.
The leader's database (pending submissions' HF tokens) is created owner-only (0600).
Generate the key once with `python -c "import secrets; print(secrets.token_urlsafe(32))"`.
Leaving `ADMIN_API_KEY` unset disables the admin writes (503), it does not make them public.

### Follower mode

```
LEADER_VALIDATOR_URL=https://val0.trueperformancenetwork.com   # required
```

## Leader API

### Miners

`GET /v1/head` → `{"block", "time_ms", "receiver"}`. `receiver` is the leader's
hotkey, which a signed request must name.

`POST /v1/submissions` — a `MinerSubmission` (plus optional `hf_token`) signed with
bittensor `btauth/1` headers by the miner's hotkey, receiver = the leader, signed at
most 60 s before it arrives (the `/admin` page gets 300 s). Refused with 429 and
`Retry-After` past `SUBMIT_RATE_PER_MINUTE` signed attempts per hotkey per minute,
refused ones included. Otherwise refused synchronously when the hotkey is not registered (403), the version does not exist
(404) or is not live (409), a required run is missing or the file is not readable at
that revision with the given token (422), the hotkey already has a pending
submission, or the same sha256 was already submitted to this version (409); 503 when
HuggingFace can't be reached. `submitted_block` is read just before the insert.
→ `202 {"submission_id", "submitted_block"}`.

`GET /v1/submissions/{id}` — status (`pending`, `rejected`, `evaluated`, `king`),
`failure_reason`, scores and per-run verification results. Never the token. A rejected
submission shows only hotkey, repo and reason: its run ids are hidden, here and in
`/v1/state`.

### Followers and dashboards

`GET /v1/follower/kings` → `{"block", "kings": [{"competition_id", "version",
"emission_weight", "king_hotkey"}]}` for every live version. `king_hotkey` is
the seed king's `hotkey`, or `null` for a seed king without one or an empty hill: a
`null` share burns.

`GET /v1/state/competitions/{id}[?version=N][&limit=N][&before=ID]` — the spec, all
version numbers, `paused_at`, the king history and that version's submissions, newest
first: `limit` per page (default 100, max 500), next page with `before=<next_before>`.

`GET /v1/state/status` — validator status.

`GET /v1/competitions[?active=true[&block=N]]`, `GET /v1/competitions/{id}[?version=N]`
— specs. `active=true` lists live versions only.

### Admin (`Authorization: Bearer <ADMIN_API_KEY>`)

`POST /v1/competitions` — create a new competition (version 1). `start_block` must
be in the future; the id is up to 64 letters, digits, `.`, `_` or single `-` (it
names the king copies' HF repos). `kl_corpus_id` and `model_repo` are required: the
KL run is the only source of a candidate's measured memory. 409 if the id exists. Version numbers are never
reused, even after a forced delete.

Every spec pins a Workbench `preset` (`{"id", "version"}`). A benchmark run is accepted
only if it was ordered with that preset id and version (`benchmark_preset` in the
coordinator's `/status`). The preset owns every score-affecting setting, so a coordinator
deploy that changes a default does not invalidate runs; a new preset version does.

A spec may carry a `seed_king`: the team's model to beat, in the same shape as a
submission (`repository`, `file`, `file_sha256`, `huggingface_revision`, `runs`),
plus an optional payout `hotkey` (any ss58 prefix, stored as the metagraph shows it).
It is verified when the version is created, exactly like a miner submission (its
repo may still be private; make it public right after); otherwise nothing is
stored (422, or 503 if the coordinator is unreachable). It becomes the version's
first king, dated `start_block`, and is never copied. Until a miner takes the hill its
share is paid to `hotkey`, or burned without one or while that hotkey is unregistered. To change it
before go-live, delete the version and create it again.

`POST /v1/competitions/{id}/versions` — body `{"spec": {...}, "close_previous": bool}`.
Adds the next version (the number is assigned) with a new hill: empty, or its own `seed_king`. If the previous
version would still be live at the new `start_block`, `close_previous: true` closes it
there; otherwise 409. At most one version of a competition is ever live.

`POST /v1/competitions/{id}/close[?version=N]` — body `{"end_block": N}`. Closes a
version at `N`, which may not be in the past and can only move an existing end earlier.

`POST /v1/competitions/{id}/pause`, `/resume` `[?version=N]` — stop and restart
evaluation of one version. Submissions keep queuing while paused and weights keep
being paid. Idempotent.

`DELETE /v1/competitions/{id}[?version=N][&force=true]` — remove one version's spec.
409 when miners have submitted to it, unless `force=true` (their submissions are left
in place). The seed king goes with the spec.

### Admin page

`GET /admin` serves a page for creating competitions, signed with a wallet extension by
an address in `ADMIN_SIGNERS` (`POST /v1/admin/competitions`). Create-only: it cannot
overwrite, close or delete anything. Disabled (404 / 503) when `ADMIN_SIGNERS` is empty.
`scripts/admin_page_dev.py` runs it locally without a chain.
