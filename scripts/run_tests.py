"""测试与覆盖率跑批 CLI：``python scripts/run_tests.py``。"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "tests",
        "-q",
        "--cov=src",
        "--cov-report=term-missing",
        "--cov-report=json:Acceptance/coverage.json",
        "-p",
        "no:cacheprovider",
    ]
    completed = subprocess.run(cmd, cwd=ROOT)
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
