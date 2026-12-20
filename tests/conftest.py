"""Pytest configuration separating Set 1 (verification) from Set 2 (benchmarks)."""

from __future__ import annotations

import pytest


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Skip heavy performance benchmarks unless explicitly selected with -m benchmark."""
    markexpr = (config.option.markexpr or "").strip()
    if "benchmark" in markexpr:
        return
    skip_bench = pytest.mark.skip(
        reason="performance benchmark suite; run with -m benchmark or python -m benchmarks.suite"
    )
    for item in items:
        if "benchmark" in item.keywords:
            item.add_marker(skip_bench)
