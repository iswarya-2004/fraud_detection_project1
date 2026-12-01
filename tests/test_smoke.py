"""Smoke test: proves the package is installed and importable."""

import fraud


def test_package_exposes_version() -> None:
    assert isinstance(fraud.__version__, str)
    assert fraud.__version__
