"""Shared fixtures. Everything here uses the fictional demo pipeline only."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import main  # noqa: E402,F401  (sets telemetry opt-outs before Gradio / Hugging Face are imported)


@pytest.fixture(scope="session")
def demo_engine():
    from utils.demo import build_demo_engine

    return build_demo_engine()
