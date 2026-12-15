import pytest

from backend import tracking


@pytest.fixture(autouse=True)
def tracks_dir(monkeypatch, tmp_path):
    """Finished tracking jobs are saved to disk; keep the tests' ones out of the real folder."""
    monkeypatch.setattr(tracking, "TRACKS_DIR", tmp_path / "tracks")
    return tmp_path / "tracks"


@pytest.fixture(autouse=True)
def no_rate_limit_carryover(monkeypatch):
    from backend import api
    monkeypatch.setattr(api, "_hits", {})
