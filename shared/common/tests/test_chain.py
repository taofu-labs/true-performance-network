import tenacity

from common import chain, settings as common_settings


def test_current_block_calls_when_callable():
    class OldSubtensor:
        def block(self):
            return 123
    assert chain.current_block(OldSubtensor()) == 123


def test_current_block_reads_when_property():
    class NewSubtensor:
        block = 456
    assert chain.current_block(NewSubtensor()) == 456


def test_get_subtensor_raises_when_bittensor_disabled(monkeypatch):
    monkeypatch.setattr(common_settings, "BITTENSOR", False)
    monkeypatch.setattr(chain.get_subtensor.retry, "stop", tenacity.stop_after_attempt(1))
    try:
        chain.get_subtensor()
        assert False, "expected an exception"
    except tenacity.RetryError as e:
        assert "BITTENSOR=False" in str(e.last_attempt.exception())
