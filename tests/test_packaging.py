from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess


ROOT = Path(__file__).resolve().parents[1]


def _cargo() -> str:
    configured = os.environ.get("CARGO")
    if configured:
        return configured
    discovered = shutil.which("cargo")
    if discovered:
        return discovered
    rustup_default = Path.home() / ".cargo" / "bin" / "cargo"
    if rustup_default.is_file():
        return str(rustup_default)
    raise AssertionError("cargo is required to validate the release package")


def test_release_artifacts_exclude_cargo_build_output() -> None:
    package = subprocess.run(
        [_cargo(), "package", "--list", "--allow-dirty"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()

    assert "Cargo.toml" in package
    assert "python/mnemos_hot/__init__.py" in package
    assert "src/lib.rs" in package
    assert not any(path == "target" or path.startswith("target/") for path in package)


def test_git_archives_exclude_cargo_build_output() -> None:
    attribute = subprocess.run(
        ["git", "check-attr", "export-ignore", "--", "target"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()

    assert attribute == "target: export-ignore: set"
