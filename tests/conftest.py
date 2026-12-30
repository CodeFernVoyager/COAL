import pytest


@pytest.fixture(autouse=True)
def small_steps(monkeypatch):
    """The cache starts small, so that every test with a longer answer makes it grow."""
    from coal import block, window
    monkeypatch.setattr(block.Store, "STEP", 9)
    monkeypatch.setattr(window.Store, "STEP", 9)
