import pytest

from competition import leader_config_client as client


@pytest.fixture(autouse=True)
def clear_cache():
    client._cache.clear()
    client._cache_time.clear()
    yield
    client._cache.clear()
    client._cache_time.clear()


class FakeResponse:
    def __init__(self, payload, status=200):
        self._payload = payload
        self.status_code = status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise Exception(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


def make_spec(comp_id="comp-a", **overrides):
    fields = {
        "id": comp_id,
        "name": "Test",
        "start_block": 0,
        "preset": {"id": "comp", "version": 1},
        "benchmarks": [{"name": "mmlu", "min_score": 0.5}],
    }
    fields.update(overrides)
    return fields


def test_get_all_competitions(monkeypatch):
    monkeypatch.setattr(
        client.requests, "get",
        lambda url, timeout: FakeResponse({"competitions": [make_spec("comp-a")]}),
    )
    specs = client.get_all_competitions("http://leader")
    assert [s.id for s in specs] == ["comp-a"]


def test_get_all_competitions_uses_cache(monkeypatch):
    calls = []

    def fake_get(url, timeout):
        calls.append(url)
        return FakeResponse({"competitions": [make_spec("comp-a")]})

    monkeypatch.setattr(client.requests, "get", fake_get)
    client.get_all_competitions("http://leader")
    client.get_all_competitions("http://leader")
    assert len(calls) == 1


def test_get_active_competitions_filters_by_block(monkeypatch):
    monkeypatch.setattr(
        client.requests, "get",
        lambda url, timeout: FakeResponse({"competitions": [
            make_spec("open", start_block=0, end_block=20),
            make_spec("far-future", start_block=1000),
        ]}),
    )
    assert len(client.get_active_competitions("http://leader", current_block=5)) == 1
    assert len(client.get_active_competitions("http://leader", current_block=5, force_refresh=True)) == 1


def test_stale_cache_used_when_refetch_fails(monkeypatch):
    monkeypatch.setattr(
        client.requests, "get",
        lambda url, timeout: FakeResponse({"competitions": [make_spec("comp-a")]}),
    )
    specs = client.get_all_competitions("http://leader")
    assert len(specs) == 1

    def raise_error(url, timeout):
        raise ConnectionError("down")

    monkeypatch.setattr(client.requests, "get", raise_error)
    stale = client.get_all_competitions("http://leader", force_refresh=True)
    assert len(stale) == 1


def test_the_live_version_wins_over_a_queued_next_one_and_bad_specs_are_skipped(monkeypatch):
    specs = [make_spec(version=1), make_spec(version=2, start_block=500), {"id": "broken"}]
    monkeypatch.setattr(client.requests, "get", lambda url, timeout: FakeResponse({"competitions": specs}))
    assert client.get_competition_by_id("http://leader", "comp-a", current_block=100).version == 1
    assert client.get_competition_by_id("http://leader", "comp-a").version == 2
    assert client.get_competition_by_id("http://leader", "comp-missing") is None


def test_stale_cache_dropped_past_max_stale(monkeypatch):
    monkeypatch.setattr(
        client.requests, "get",
        lambda url, timeout: FakeResponse({"competitions": [make_spec("comp-a")]}),
    )
    assert len(client.get_all_competitions("http://leader")) == 1

    def raise_error(url, timeout):
        raise ConnectionError("down")

    monkeypatch.setattr(client.requests, "get", raise_error)
    client._cache_time["http://leader"] -= client._CACHE_MAX_STALE + 1
    assert client.get_all_competitions("http://leader") == []


def test_versions_of_one_competition_do_not_overwrite_each_other(monkeypatch):
    monkeypatch.setattr(
        client.requests, "get",
        lambda url, timeout: FakeResponse({"competitions": [
            make_spec("comp-v", version=1, end_block=100),
            make_spec("comp-v", version=2, start_block=100),
        ]}),
    )
    assert len(client.get_all_competitions("http://leader-versions", force_refresh=True)) == 2
    assert client.get_competition_by_id("http://leader-versions", "comp-v").version == 2
    assert [c.version for c in client.get_active_competitions("http://leader-versions", 150)] == [2]
