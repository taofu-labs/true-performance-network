import pytest
import requests

from validator.leader_client import LeaderClient


class FakeResponse:
    def __init__(self, payload=None, error=None):
        self._payload, self._error = payload, error

    def raise_for_status(self):
        if self._error:
            raise self._error

    def json(self):
        return self._payload


def test_requires_base_url():
    with pytest.raises(ValueError):
        LeaderClient("")


def test_get_kings(monkeypatch):
    kings = [{"competition_id": "c1", "version": 1, "emission_weight": 1.0, "king_hotkey": "hk1"}]
    urls = []
    monkeypatch.setattr(requests, "get", lambda url, timeout: urls.append(url) or FakeResponse({"block": 5, "kings": kings}))
    assert LeaderClient("http://leader.local:9200").get_kings() == kings
    assert urls == ["http://leader.local:9200/v1/follower/kings"]


def test_get_kings_raises_on_http_error(monkeypatch):
    monkeypatch.setattr(requests, "get", lambda url, timeout: FakeResponse(error=requests.HTTPError("500")))
    with pytest.raises(requests.HTTPError):
        LeaderClient("http://leader.local:9200").get_kings()
