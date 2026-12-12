"""Plain-assert test runner: python -m tests.run_tests [name-filter]

Discovers tests/test_*.py, runs every top-level test_* function, prints a
summary, exits non-zero on any failure. No pytest needed (pytest also runs
these files unchanged if you prefer it).
"""

from __future__ import annotations

import importlib
import importlib.util
import logging
import os
import sys
import time
import traceback
from pathlib import Path


def main(argv: list[str]) -> int:
    pattern = argv[0] if argv else ""
    if not os.environ.get("TOKENDIET_TEST_LOGS"):
        logging.disable(logging.CRITICAL)  # tests trigger errors on purpose; set TOKENDIET_TEST_LOGS=1 to see logs
    here = Path(__file__).parent
    passed, failed = 0, []
    started = time.perf_counter()
    skipped: list[str] = []
    for path in sorted(here.glob("test_*.py")):
        # A module-level `REQUIRES = [...]` line is read before import, so a test module
        # for an optional extra is skipped instead of failing when the extra isn't installed.
        requires = _declared_requires(path)
        missing = [r for r in requires if importlib.util.find_spec(r) is None]
        if missing:
            skipped.append(path.stem)
            print(f"skip {path.stem} (needs {', '.join(missing)}; install the matching extra)")
            continue
        module = importlib.import_module(f"tests.{path.stem}")
        for name in sorted(n for n in dir(module) if n.startswith("test_")):
            fn = getattr(module, name)
            if not callable(fn) or pattern not in f"{path.stem}.{name}":
                continue
            t0 = time.perf_counter()
            try:
                fn()
            except Exception:
                failed.append(f"{path.stem}.{name}")
                print(f"FAIL {path.stem}.{name}\n{traceback.format_exc()}")
            else:
                passed += 1
                print(f"ok   {path.stem}.{name} ({(time.perf_counter() - t0) * 1000:.0f}ms)")
    summary = f"\n{passed} passed, {len(failed)} failed"
    if skipped:
        summary += f", {len(skipped)} module(s) skipped"
    print(f"{summary} in {time.perf_counter() - started:.1f}s")
    return 1 if failed else 0


def _declared_requires(path: Path) -> list[str]:
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("REQUIRES = "):
            return [p.strip().strip("\"'") for p in line.split("=", 1)[1].strip(" []").split(",") if p.strip()]
    return []


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
