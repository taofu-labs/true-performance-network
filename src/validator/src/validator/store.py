"""
SQLite-backed persistent storage for validator state.

All data stored in ~/.tpn/validator-storage/validator.db (POSIX) or
%APPDATA%/tpn/validator-storage/validator.db (Windows).
"""
from __future__ import annotations

import functools
import json
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional

from loguru import logger

if TYPE_CHECKING:
    from common.models.competition import CompetitionSpec
    from common.models.submission import MinerSubmission


def tpn_home() -> Path:
    """Platform-aware base dir: ~/.tpn on POSIX, %APPDATA%/tpn on Windows."""
    if os.name == "nt":
        return Path(os.environ.get("APPDATA", Path.home())) / "tpn"
    return Path.home() / ".tpn"


def validator_storage_dir() -> Path:
    """Returns ~/.tpn/validator-storage/, creating it if necessary. Owner-only: the
    DB holds pending submissions' HF tokens."""
    d = tpn_home() / "validator-storage"
    d.mkdir(parents=True, exist_ok=True)
    d.chmod(0o700)
    return d


def validator_db_path() -> Path:
    return validator_storage_dir() / "validator.db"


def _sidecars(path: Path) -> List[Path]:
    return [path, path.with_name(path.name + "-wal"), path.with_name(path.name + "-shm")]


def clear_validator_db() -> None:
    """Delete the validator.db file (and any WAL/SHM sidecars)."""
    for p in _sidecars(validator_db_path()):
        p.unlink(missing_ok=True)


_SCHEMA = """
CREATE TABLE IF NOT EXISTS competitions (
    id TEXT NOT NULL,
    version INTEGER NOT NULL,
    spec_json TEXT NOT NULL,
    paused_at REAL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    PRIMARY KEY (id, version)
);

CREATE TABLE IF NOT EXISTS submissions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    competition_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    hotkey TEXT,
    is_seed INTEGER NOT NULL DEFAULT 0,
    file_sha256 TEXT NOT NULL,
    submission_json TEXT NOT NULL,
    hf_token TEXT,
    submitted_block INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    failure_reason TEXT,
    final_score REAL,
    measured_memory_kb INTEGER,
    verified_scores_json TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS kings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    competition_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    submission_id INTEGER NOT NULL REFERENCES submissions(id),
    hotkey TEXT,
    final_score REAL NOT NULL,
    measured_memory_kb INTEGER NOT NULL,
    submitted_block INTEGER NOT NULL,
    crowned_block INTEGER NOT NULL,
    copy_repo TEXT,
    publish_at_block INTEGER,
    published_at REAL
);

CREATE TABLE IF NOT EXISTS benchmark_results (
    submission_id INTEGER NOT NULL REFERENCES submissions(id),
    benchmark_name TEXT NOT NULL,
    coordinator_run_id TEXT NOT NULL,
    status TEXT NOT NULL,
    score REAL,
    repository TEXT NOT NULL,
    revision TEXT NOT NULL,
    message TEXT,
    updated_at REAL NOT NULL,
    PRIMARY KEY (submission_id, benchmark_name)
);

CREATE INDEX IF NOT EXISTS idx_submissions_queue ON submissions(competition_id, version, status, submitted_block);
CREATE INDEX IF NOT EXISTS idx_kings_competition ON kings(competition_id, version);
"""

# Present only in a commit/reveal database.
_V1_TABLES = {"revealed_candidates", "scored_competitions"}

# Columns safe to hand to the API: everything but the miner's HF token.
_SUBMISSION_COLUMNS = (
    "id, competition_id, version, hotkey, is_seed, file_sha256, submission_json, "
    "submitted_block, status, failure_reason, final_score, measured_memory_kb, "
    "verified_scores_json, created_at, updated_at"
)

_connections: Dict[str, sqlite3.Connection] = {}

# One process-wide lock guarding the shared Connection: the event loop and the
# asyncio.to_thread workers both call into the store, and a Connection opened
# check_same_thread=False is not safe to use from two threads at once.
_LOCK = threading.RLock()


def _locked(fn):
    """Serialize a store function against the shared Connection."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with _LOCK:
            return fn(*args, **kwargs)
    return wrapper


def _archive_v1_db(db_path: Path) -> None:
    """Move a commit/reveal database aside so a fresh one is created in its place."""
    if not db_path.exists():
        return
    conn = sqlite3.connect(db_path)
    try:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    finally:
        conn.close()
    if not tables & _V1_TABLES:
        return
    archive = db_path.with_name(db_path.stem + ".v1" + db_path.suffix)
    for src, dst in zip(_sidecars(db_path), _sidecars(archive)):
        if src.exists():
            src.rename(dst)
    logger.warning(f"Archived commit/reveal database to {archive}; starting a fresh one")


@_locked
def init_db(path: Optional[Path] = None) -> sqlite3.Connection:
    """
    Open (creating if needed) the validator SQLite DB with WAL mode.

    Returns the same Connection object for repeated calls with the same path
    within a process.
    """
    db_path = path or validator_db_path()
    key = str(db_path)
    if key in _connections:
        return _connections[key]

    _archive_v1_db(db_path)
    conn = sqlite3.connect(db_path, check_same_thread=False)
    # Owner-only, wherever the DB lives; SQLite gives its -wal/-shm files the same mode.
    Path(db_path).chmod(0o600)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=5000")
    conn.executescript(_SCHEMA)
    conn.commit()
    _connections[key] = conn
    return conn


# ── Competitions ─────────────────────────────────────────────────────────────

@_locked
def insert_competition(conn: sqlite3.Connection, spec: "CompetitionSpec") -> bool:
    """Insert a new competition version. Returns False, changing nothing, if it exists."""
    now = time.time()
    cur = conn.execute(
        """INSERT INTO competitions (id, version, spec_json, created_at, updated_at)
           VALUES (?, ?, ?, ?, ?) ON CONFLICT(id, version) DO NOTHING""",
        (spec.id, spec.version, spec.model_dump_json(), now, now),
    )
    conn.commit()
    return cur.rowcount > 0


@_locked
def update_competition(conn: sqlite3.Connection, spec: "CompetitionSpec") -> bool:
    """Replace an existing version's spec (e.g. to set end_block). False if absent."""
    cur = conn.execute(
        "UPDATE competitions SET spec_json = ?, updated_at = ? WHERE id = ? AND version = ?",
        (spec.model_dump_json(), time.time(), spec.id, spec.version),
    )
    conn.commit()
    return cur.rowcount > 0


@_locked
def get_competition(conn: sqlite3.Connection, competition_id: str, version: Optional[int] = None) -> Optional[dict]:
    """One version's spec, or the latest version when `version` is None."""
    if version is None:
        row = conn.execute(
            "SELECT spec_json FROM competitions WHERE id = ? ORDER BY version DESC LIMIT 1",
            (competition_id,),
        ).fetchone()
    else:
        row = conn.execute(
            "SELECT spec_json FROM competitions WHERE id = ? AND version = ?",
            (competition_id, version),
        ).fetchone()
    return json.loads(row["spec_json"]) if row else None


@_locked
def list_competitions(conn: sqlite3.Connection) -> List[dict]:
    rows = conn.execute("SELECT spec_json FROM competitions ORDER BY id, version").fetchall()
    return [json.loads(r["spec_json"]) for r in rows]


@_locked
def max_version(conn: sqlite3.Connection, competition_id: str) -> int:
    """Highest version ever used by this id, deleted specs included (0 if none)."""
    row = conn.execute(
        """SELECT MAX(v) FROM (SELECT MAX(version) AS v FROM competitions WHERE id = ?
             UNION ALL SELECT MAX(version) FROM submissions WHERE competition_id = ?)""",
        (competition_id, competition_id),
    ).fetchone()
    return row[0] or 0


@_locked
def delete_competition(conn: sqlite3.Connection, competition_id: str, version: int) -> bool:
    """Remove a version's spec and its seed king. Miner submissions are left in place;
    pending ones are rejected, since nothing will evaluate them, and their tokens dropped."""
    key = (competition_id, version)
    seed = "SELECT id FROM submissions WHERE competition_id = ? AND version = ? AND is_seed = 1"
    with conn:
        conn.execute(
            """UPDATE submissions SET status = 'rejected', failure_reason = 'competition version deleted',
                 hf_token = NULL, updated_at = ? WHERE competition_id = ? AND version = ? AND status = 'pending'""",
            (time.time(), *key),
        )
        conn.execute(f"DELETE FROM benchmark_results WHERE submission_id IN ({seed})", key)
        conn.execute(f"DELETE FROM kings WHERE submission_id IN ({seed})", key)
        conn.execute("DELETE FROM submissions WHERE competition_id = ? AND version = ? AND is_seed = 1", key)
        cur = conn.execute("DELETE FROM competitions WHERE id = ? AND version = ?", key)
    return cur.rowcount > 0


@_locked
def competition_has_state(conn: sqlite3.Connection, competition_id: str, version: int) -> bool:
    """True once a miner submitted to this version."""
    row = conn.execute(
        "SELECT 1 FROM submissions WHERE competition_id = ? AND version = ? AND is_seed = 0 LIMIT 1",
        (competition_id, version),
    ).fetchone()
    return row is not None


@_locked
def set_paused(conn: sqlite3.Connection, competition_id: str, version: int, paused: bool) -> None:
    conn.execute(
        "UPDATE competitions SET paused_at = ? WHERE id = ? AND version = ?",
        (time.time() if paused else None, competition_id, version),
    )
    conn.commit()


@_locked
def paused_at(conn: sqlite3.Connection, competition_id: str, version: int) -> Optional[float]:
    row = conn.execute(
        "SELECT paused_at FROM competitions WHERE id = ? AND version = ?", (competition_id, version)
    ).fetchone()
    return row["paused_at"] if row else None


# ── Submissions ──────────────────────────────────────────────────────────────

def _submission_row(row: sqlite3.Row) -> dict:
    d = dict(row)
    d["is_seed"] = bool(d["is_seed"])
    d["verified_scores"] = json.loads(d.pop("verified_scores_json") or "null")
    return d


@_locked
def insert_submission(
    conn: sqlite3.Connection,
    submission: "MinerSubmission",
    hotkey: Optional[str],
    submitted_block: int,
    is_seed: bool = False,
) -> int:
    """Queue a submission as pending. The HF token is kept out of submission_json."""
    now = time.time()
    cur = conn.execute(
        """INSERT INTO submissions
           (competition_id, version, hotkey, is_seed, file_sha256, submission_json, hf_token,
            submitted_block, created_at, updated_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (submission.competition_id, submission.version, hotkey, int(is_seed),
         submission.file_sha256, submission.model_dump_json(), submission.hf_token,
         submitted_block, now, now),
    )
    conn.commit()
    return cur.lastrowid


@_locked
def get_submission(conn: sqlite3.Connection, submission_id: int) -> Optional[dict]:
    row = conn.execute(f"SELECT {_SUBMISSION_COLUMNS} FROM submissions WHERE id = ?", (submission_id,)).fetchone()
    return _submission_row(row) if row else None


@_locked
def get_hf_token(conn: sqlite3.Connection, submission_id: int) -> Optional[str]:
    row = conn.execute("SELECT hf_token FROM submissions WHERE id = ?", (submission_id,)).fetchone()
    return row["hf_token"] if row else None


@_locked
def submissions_for_competition(
    conn: sqlite3.Connection, competition_id: str, version: int, status: Optional[str] = None,
) -> List[dict]:
    """In evaluation order: submitted_block, then arrival."""
    query = f"SELECT {_SUBMISSION_COLUMNS} FROM submissions WHERE competition_id = ? AND version = ?"
    params: list = [competition_id, version]
    if status is not None:
        query += " AND status = ?"
        params.append(status)
    rows = conn.execute(query + " ORDER BY submitted_block, id", params).fetchall()
    return [_submission_row(r) for r in rows]


@_locked
def recent_submissions(
    conn: sqlite3.Connection, competition_id: str, version: int, limit: int, before: Optional[int] = None,
) -> List[dict]:
    """Newest first, at most `limit`, ids below `before` (for the next page)."""
    query = f"SELECT {_SUBMISSION_COLUMNS} FROM submissions WHERE competition_id = ? AND version = ?"
    params: list = [competition_id, version]
    if before is not None:
        query += " AND id < ?"
        params.append(before)
    rows = conn.execute(query + " ORDER BY id DESC LIMIT ?", [*params, limit]).fetchall()
    return [_submission_row(r) for r in rows]


@_locked
def has_pending(conn: sqlite3.Connection, competition_id: str, version: int, hotkey: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM submissions WHERE competition_id = ? AND version = ? AND hotkey = ? AND status = 'pending'",
        (competition_id, version, hotkey),
    ).fetchone()
    return row is not None


@_locked
def sha256_taken(conn: sqlite3.Connection, competition_id: str, version: int, file_sha256: str) -> bool:
    """True if this file was already submitted to this version and not rejected."""
    row = conn.execute(
        """SELECT 1 FROM submissions
           WHERE competition_id = ? AND version = ? AND file_sha256 = ? AND status != 'rejected'""",
        (competition_id, version, file_sha256),
    ).fetchone()
    return row is not None


@_locked
def set_submission_result(
    conn: sqlite3.Connection,
    submission_id: int,
    status: str,
    failure_reason: Optional[str] = None,
    final_score: Optional[float] = None,
    measured_memory_kb: Optional[int] = None,
    verified_scores: Optional[Dict[str, float]] = None,
) -> None:
    """Record an evaluation outcome. The HF token is dropped once it is no longer pending."""
    conn.execute(
        """UPDATE submissions SET status = ?, failure_reason = ?, final_score = ?,
             measured_memory_kb = ?, verified_scores_json = ?, updated_at = ?,
             hf_token = CASE WHEN ? = 'pending' THEN hf_token END
           WHERE id = ?""",
        (status, failure_reason, final_score, measured_memory_kb,
         json.dumps(verified_scores) if verified_scores is not None else None,
         time.time(), status, submission_id),
    )
    conn.commit()


@_locked
def record_benchmark_verification(
    conn: sqlite3.Connection,
    submission_id: int,
    benchmark_name: str,
    run_id: str,
    repository: str,
    revision: str,
    status: str,
    score: float,
    message: str = "",
) -> None:
    """Outcome of verifying one miner-supplied coordinator run. `repository` and
    `revision` are what the run actually used, so a mismatch is legible."""
    conn.execute(
        """INSERT INTO benchmark_results
           (submission_id, benchmark_name, coordinator_run_id, status, score,
            repository, revision, message, updated_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
           ON CONFLICT(submission_id, benchmark_name) DO UPDATE SET
             coordinator_run_id = excluded.coordinator_run_id, status = excluded.status,
             score = excluded.score, repository = excluded.repository,
             revision = excluded.revision, message = excluded.message,
             updated_at = excluded.updated_at""",
        (submission_id, benchmark_name, run_id, status, score, repository, revision, message, time.time()),
    )
    conn.commit()


@_locked
def benchmark_results_for_submission(conn: sqlite3.Connection, submission_id: int) -> List[dict]:
    rows = conn.execute(
        "SELECT * FROM benchmark_results WHERE submission_id = ? ORDER BY benchmark_name", (submission_id,)
    ).fetchall()
    return [dict(r) for r in rows]


# ── Kings ────────────────────────────────────────────────────────────────────

@_locked
def crown(
    conn: sqlite3.Connection,
    submission_id: int,
    crowned_block: int,
    final_score: float,
    measured_memory_kb: int,
    verified_scores: Optional[Dict[str, float]] = None,
    copy_repo: Optional[str] = None,
    publish_at_block: Optional[int] = None,
) -> None:
    """Record a submission's result and make it king in one transaction, so a crash
    can't leave a winner marked evaluated but never crowned."""
    sub = conn.execute(
        "SELECT * FROM submissions WHERE id = ?", (submission_id,)
    ).fetchone()
    with conn:
        conn.execute(
            """INSERT INTO kings (competition_id, version, submission_id, hotkey, final_score,
                 measured_memory_kb, submitted_block, crowned_block, copy_repo, publish_at_block)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (sub["competition_id"], sub["version"], submission_id, sub["hotkey"], final_score,
             measured_memory_kb, sub["submitted_block"], crowned_block, copy_repo, publish_at_block),
        )
        conn.execute(
            """UPDATE submissions SET status = 'king', failure_reason = NULL, final_score = ?,
                 measured_memory_kb = ?, verified_scores_json = ?, hf_token = NULL, updated_at = ?
               WHERE id = ?""",
            (final_score, measured_memory_kb,
             json.dumps(verified_scores) if verified_scores is not None else None, time.time(), submission_id),
        )


@_locked
def kings_for_competition(conn: sqlite3.Connection, competition_id: str, version: int) -> List[dict]:
    """Every king of this version, oldest first: [-1] is the current king, [-2] its predecessor."""
    rows = conn.execute(
        "SELECT * FROM kings WHERE competition_id = ? AND version = ? ORDER BY id",
        (competition_id, version),
    ).fetchall()
    return [dict(r) for r in rows]


@_locked
def insert_seed_king(
    conn: sqlite3.Connection,
    submission: "MinerSubmission",
    hotkey: Optional[str],
    start_block: int,
    final_score: float,
    measured_memory_kb: int,
    verified_scores: Dict[str, float],
) -> int:
    """Crown the spec's seed model as the version's first king. Its standing dates
    from start_block, so the decay starts at go-live. Never copied: no copy_repo.
    `hotkey` is who its share is paid to; None burns it."""
    submission_id = insert_submission(conn, submission, hotkey, start_block, is_seed=True)
    crown(conn, submission_id, start_block, final_score, measured_memory_kb, verified_scores)
    return submission_id


@_locked
def kings_due_for_publish(conn: sqlite3.Connection, block: int) -> List[dict]:
    rows = conn.execute(
        """SELECT * FROM kings WHERE copy_repo IS NOT NULL AND published_at IS NULL
             AND publish_at_block <= ? ORDER BY id""", (block,),
    ).fetchall()
    return [dict(r) for r in rows]


@_locked
def mark_published(conn: sqlite3.Connection, king_id: int) -> None:
    conn.execute("UPDATE kings SET published_at = ? WHERE id = ?", (time.time(), king_id))
    conn.commit()


def live_kings(conn: sqlite3.Connection, block: int) -> List[dict]:
    """The current king of every live version: what weights are paid on. A seed
    king without a payout hotkey or an empty hill has king_hotkey None: its share burns."""
    from common.models.competition import CompetitionSpec

    kings = []
    for row in list_competitions(conn):
        spec = CompetitionSpec.model_validate(row)
        if not spec.is_live(block):
            continue
        history = kings_for_competition(conn, spec.id, spec.version)
        kings.append({
            "competition_id": spec.id, "version": spec.version, "emission_weight": spec.emission_weight,
            "king_hotkey": history[-1]["hotkey"] if history else None,
        })
    return kings
