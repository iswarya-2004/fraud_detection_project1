import hashlib
from pathlib import Path

import pytest

from fraud.data.load import sha256_file, verify_checksums


def test_sha256_matches_hashlib(tmp_path: Path) -> None:
    f = tmp_path / "x.csv"
    f.write_bytes(b"a,b\n1,2\n" * 1000)
    assert sha256_file(f, chunk_size=7) == hashlib.sha256(f.read_bytes()).hexdigest()


def test_verify_passes_for_matching_file(tmp_path: Path) -> None:
    f = tmp_path / "ok.csv"
    f.write_text("a\n1\n")
    verify_checksums(tmp_path, {"ok.csv": sha256_file(f)})


def test_verify_fails_on_changed_file(tmp_path: Path) -> None:
    f = tmp_path / "data.csv"
    f.write_text("a\n1\n")
    with pytest.raises(RuntimeError, match="mismatch"):
        verify_checksums(tmp_path, {"data.csv": "0" * 64})


def test_verify_fails_on_missing_file(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="missing"):
        verify_checksums(tmp_path, {"absent.csv": "0" * 64})
