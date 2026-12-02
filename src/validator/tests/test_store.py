import sqlite3
import threading

from common.models.competition import CompetitionSpec
from common.models.submission import BenchmarkRun, MinerSubmission
from validator import store


def make_conn(tmp_path):
    return store.init_db(tmp_path / "validator.db")


def make_spec(version=1, **overrides) -> CompetitionSpec:
    return CompetitionSpec(**{
        "id": "comp1", "version": version, "name": "c", "start_block": 0, "preset": {"id": "comp", "version": 1}, 
        "benchmarks": [{"name": "mmlu", "min_score": 0.5}], **overrides,
    })


def make_submission(sha="a", **overrides) -> MinerSubmission:
    return MinerSubmission(**{
        "competition_id": "comp1", "version": 1, "runs": [BenchmarkRun(b="mmlu", r="r1")],
        "repository": "user/repo", "file": "m.gguf", "file_sha256": sha * 64,
        "huggingface_revision": "b" * 40, **overrides,
    })


def test_init_db_returns_same_connection_for_same_path(tmp_path):
    assert store.init_db(tmp_path / "v.db") is store.init_db(tmp_path / "v.db")


def test_commit_reveal_db_is_archived_not_reused(tmp_path):
    path = tmp_path / "validator.db"
    old = sqlite3.connect(path)
    old.execute("CREATE TABLE revealed_candidates (x)")
    old.commit()
    old.close()

    conn = store.init_db(path)

    assert (tmp_path / "validator.v1.db").exists()
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert "revealed_candidates" not in tables and "submissions" in tables


def test_competition_versions_are_separate_rows(tmp_path):
    conn = make_conn(tmp_path)
    assert store.insert_competition(conn, make_spec(1))
    assert not store.insert_competition(conn, make_spec(1))
    assert store.insert_competition(conn, make_spec(2))

    assert store.get_competition(conn, "comp1")["version"] == 2
    assert store.get_competition(conn, "comp1", 1)["version"] == 1
    assert len(store.list_competitions(conn)) == 2

    assert store.update_competition(conn, make_spec(1, end_block=50))
    assert store.get_competition(conn, "comp1", 1)["end_block"] == 50


def test_pause_is_per_version(tmp_path):
    conn = make_conn(tmp_path)
    store.insert_competition(conn, make_spec(1))
    store.insert_competition(conn, make_spec(2))
    store.set_paused(conn, "comp1", 1, True)
    assert store.paused_at(conn, "comp1", 1) is not None
    assert store.paused_at(conn, "comp1", 2) is None
    store.set_paused(conn, "comp1", 1, False)
    assert store.paused_at(conn, "comp1", 1) is None


def test_hf_token_stays_out_of_rows_and_is_dropped_on_rejection(tmp_path):
    conn = make_conn(tmp_path)
    sid = store.insert_submission(conn, make_submission(hf_token="hf_secret"), "hk1", submitted_block=10)

    row = store.get_submission(conn, sid)
    assert "hf_token" not in row and "hf_secret" not in str(row)
    assert store.get_hf_token(conn, sid) == "hf_secret"

    store.set_submission_result(conn, sid, "rejected", failure_reason="floors")
    assert store.get_hf_token(conn, sid) is None


def test_queue_order_pending_and_sha_dedup(tmp_path):
    conn = make_conn(tmp_path)
    late = store.insert_submission(conn, make_submission("a"), "hk1", submitted_block=20)
    early = store.insert_submission(conn, make_submission("b"), "hk2", submitted_block=10)

    pending = store.submissions_for_competition(conn, "comp1", 1, status="pending")
    assert [s["id"] for s in pending] == [early, late]
    assert store.has_pending(conn, "comp1", 1, "hk1")
    assert store.sha256_taken(conn, "comp1", 1, "a" * 64)

    store.set_submission_result(conn, late, "rejected")
    assert not store.has_pending(conn, "comp1", 1, "hk1")
    assert not store.sha256_taken(conn, "comp1", 1, "a" * 64)  # a rejected file may be resubmitted


def test_crown_builds_king_history_and_drops_the_token(tmp_path):
    conn = make_conn(tmp_path)
    first = store.insert_submission(conn, make_submission("a"), None, submitted_block=0, is_seed=True)
    store.set_submission_result(conn, first, "evaluated", final_score=0.5, measured_memory_kb=900, verified_scores={"mmlu": 0.5})
    store.crown(conn, first, crowned_block=100)

    second = store.insert_submission(conn, make_submission("b", hf_token="t"), "hk1", submitted_block=150)
    store.set_submission_result(conn, second, "evaluated", final_score=0.6, measured_memory_kb=800)
    store.crown(conn, second, crowned_block=160, copy_repo="org/tpn-comp1-v1-w1", publish_at_block=7360)

    kings = store.kings_for_competition(conn, "comp1", 1)
    assert [(k["hotkey"], k["final_score"], k["measured_memory_kb"], k["submitted_block"]) for k in kings] == [
        (None, 0.5, 900, 0), ("hk1", 0.6, 800, 150),
    ]
    assert kings[-1]["copy_repo"] == "org/tpn-comp1-v1-w1"
    assert store.get_submission(conn, second)["status"] == "king"
    assert store.get_submission(conn, first)["is_seed"] is True
    assert store.get_hf_token(conn, second) is None


def test_benchmark_verification_upserts_per_submission(tmp_path):
    conn = make_conn(tmp_path)
    sid = store.insert_submission(conn, make_submission(), "hk1", submitted_block=0)
    store.record_benchmark_verification(conn, sid, "mmlu", "r1", "user/repo", "b" * 40, "failed", 0.0, "not complete")
    store.record_benchmark_verification(conn, sid, "mmlu", "r1", "user/repo", "b" * 40, "completed", 0.7)
    rows = store.benchmark_results_for_submission(conn, sid)
    assert [(r["status"], r["score"], r["message"]) for r in rows] == [("completed", 0.7, "")]


def test_concurrent_writers_share_one_connection_safely(tmp_path):
    conn = make_conn(tmp_path)
    errors = []

    def writer(hotkey):
        try:
            for i in range(100):
                sid = store.insert_submission(conn, make_submission(), hotkey, submitted_block=i)
                store.set_submission_result(conn, sid, "evaluated")
                store.submissions_for_competition(conn, "comp1", 1)
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=writer, args=(hk,)) for hk in ("a", "b")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    rows = store.submissions_for_competition(conn, "comp1", 1)
    assert len(rows) == 200 and all(r["status"] == "evaluated" for r in rows)


def test_the_db_and_its_wal_are_owner_only(tmp_path):
    conn = store.init_db(tmp_path / "v.db")
    conn.execute("INSERT INTO competitions (id, version, spec_json, created_at, updated_at) VALUES ('c', 1, '{}', 0, 0)")
    conn.commit()
    for name in ("v.db", "v.db-wal"):
        assert (tmp_path / name).stat().st_mode & 0o777 == 0o600
