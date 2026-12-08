"""Shared fixtures for the policy inference tests.

Run from the repository root:

    uv run --project libs/prebuilt pytest workspace/policy_inference/tests
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import pytest

WORKSPACE = Path(__file__).resolve().parents[2]
if os.fspath(WORKSPACE) not in sys.path:
    sys.path.insert(0, os.fspath(WORKSPACE))


@pytest.fixture(scope="session")
def cedar() -> str:
    """Path to the real Cedar CLI; enforcement tests do not use a stand-in."""
    path = shutil.which("cedar")
    if path is None:
        pytest.skip("the Cedar CLI is not on PATH")
    return path


@pytest.fixture
def real_tmp(tmp_path: Path) -> Path:
    """A temporary directory with symlinks already resolved."""
    return Path(os.path.realpath(tmp_path))
