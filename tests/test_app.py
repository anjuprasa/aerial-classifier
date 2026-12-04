"""Smoke test for the Streamlit app UI (needs streamlit; skipped otherwise)."""
import pytest
pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

import config


def test_app_starts_without_crashing():
    at = AppTest.from_file(str(config.ROOT / "app" / "streamlit_app.py"), default_timeout=60).run()
    assert not at.exception
    if not config.BEST_MODEL_PATH.exists() and not config.YOLO_BEST_WEIGHTS.exists():
        assert any("No trained models" in e.value for e in at.error)   # friendly message, not a stack trace
