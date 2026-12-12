from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path


from tokendiet.log_distiller.runner import CommandDenied, check_command, run

PY = Path(sys.executable).name  # python / python3


def _denied(cmd: str, cwd: Path, contains: str, extra=()):
    try:
        check_command(cmd, cwd, extra)
    except CommandDenied as exc:
        assert contains in str(exc), str(exc)
        return
    raise AssertionError(f"allowed {cmd!r}")


def test_guardrails_deny():
    with tempfile.TemporaryDirectory() as tmp:
        cwd = Path(tmp).resolve()
        _denied("rm -rf /", cwd, "not on the run_and_distill allowlist")
        _denied("curl https://example.com", cwd, "allowlist")
        _denied("pytest | tee out.log", cwd, "shell syntax")
        _denied("pytest && rm x", cwd, "shell syntax")
        _denied("npm install left-pad", cwd, "only allowed with")
        _denied(f"{PY} -c 'import os'", cwd, "only allowed with")
        _denied("go run main.go", cwd, "only allowed with")
        _denied("docker run alpine", cwd, "only allowed with")
        _denied("../outside/gradlew build", cwd, "inside cwd")
        _denied("./gradlew build", cwd, "not found")
        _denied("", cwd, "empty")
        _denied("pytest 'unterminated", cwd, "cannot parse")


def test_guardrails_allow():
    with tempfile.TemporaryDirectory() as tmp:
        cwd = Path(tmp).resolve()
        argv = check_command(f"{PY} -m pytest -q", cwd)
        assert Path(argv[0]).is_file() and argv[1:] == ["-m", "pytest", "-q"]
        wrapper = cwd / "gradlew"
        wrapper.write_text("#!/bin/sh\necho ok\n")
        wrapper.chmod(0o755)
        assert check_command("./gradlew test --info", cwd)[0] == str(wrapper)
        if os.name == "posix":
            assert check_command("sleep 1", cwd, extra_allow=("sleep",))[1:] == ["1"]


def test_run_real_pytest_and_timeout():
    with tempfile.TemporaryDirectory() as tmp:
        cwd = Path(tmp).resolve()
        (cwd / "test_x.py").write_text("def test_a():\n    assert 2 + 2 == 5\n")
        res = run([sys.executable, "-c", "import sys; print('ERROR: boom'); sys.exit(4)"], cwd, 30)
        assert res.exit_code == 4 and "ERROR: boom" in res.output and not res.timed_out
        if os.name == "posix":
            res = run(["/bin/sh", "-c", "sleep 30"], cwd, 1)
            assert res.timed_out and res.exit_code is None and res.duration_ms < 10_000
            assert "killed after 1s timeout" in res.output
