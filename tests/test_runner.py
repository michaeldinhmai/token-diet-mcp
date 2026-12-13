from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path


from tokendiet.log_distiller.runner import CommandDenied, check_command, find_venv, run, venv_bin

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


def test_python_script_inside_cwd_is_allowed():
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as other:
        cwd = Path(tmp).resolve()
        (cwd / "tests").mkdir()
        (cwd / "tests" / "run_all.py").write_text("print('ok')\n")
        (Path(other) / "evil.py").write_text("print('no')\n")
        argv = check_command(f"{PY} tests/run_all.py alerts", cwd)
        assert argv[1:] == ["tests/run_all.py", "alerts"], argv
        res = run(argv, cwd, 30)
        assert res.exit_code == 0 and "ok" in res.output
        check_command(f"{PY} {cwd / 'tests' / 'run_all.py'}", cwd)  # absolute path inside cwd
        _denied(f"{PY} {Path(other) / 'evil.py'}", cwd, "only allowed with")       # outside cwd
        _denied(f"{PY} ../evil.py", cwd, "only allowed with")
        _denied(f"{PY} tests/missing.py", cwd, "only allowed with")
        _denied(f"{PY} -c print(1)", cwd, "only allowed with")
        _denied(f"{PY} -i tests/run_all.py", cwd, "only allowed with")             # flags before script
        _denied(f"{PY} tests", cwd, "only allowed with")                           # not a .py file
        _denied(f"{PY} -m pip install x", cwd, "or a .py script inside cwd")
        if os.name == "posix":
            (cwd / "link.py").symlink_to(Path(other) / "evil.py")
            _denied(f"{PY} link.py", cwd, "only allowed with")                     # symlink escaping cwd


def _fake_venv(root: Path, name: str = ".venv") -> Path:
    """A directory that looks like a venv to find_venv, with an executable python stub."""
    venv = root / name
    bindir = venv_bin(venv)
    bindir.mkdir(parents=True)
    (venv / "pyvenv.cfg").write_text("home = /usr/bin\n")
    exe = bindir / ("python.exe" if os.name == "nt" else "python")
    if os.name == "nt":
        exe.write_bytes(b"")  # only looked up, never run
    else:
        exe.write_text(f"#!/bin/sh\nexec {sys.executable} \"$@\"\n")
        exe.chmod(0o755)
    return venv


def test_project_venv_python_wins_over_path():
    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp).resolve()
        (repo / ".git").mkdir()
        (repo / "tests").mkdir()
        (repo / "tests" / "run_all.py").write_text(
            "import os, sys\nprint('VENV=' + os.environ.get('VIRTUAL_ENV', ''))\n")
        assert find_venv(repo) is None
        assert check_command(f"{PY} -m pytest", repo)[0] == shutil_which(PY)  # no venv: PATH

        venv = _fake_venv(repo)
        assert find_venv(repo) == repo / ".venv"
        assert find_venv(repo / "tests") == repo / ".venv"  # found from a subdirectory
        for name in ("python", "python3", "py"):
            argv = check_command(f"{name} tests/run_all.py", repo)
            assert Path(argv[0]).parent == venv_bin(venv), (name, argv)
        if os.name == "posix":  # the stub interpreter is a shell script
            res = run(check_command("python tests/run_all.py", repo), repo, 30)
            assert res.exit_code == 0 and f"VENV={venv}" in res.output, res.output

    with tempfile.TemporaryDirectory() as tmp:
        outer = Path(tmp).resolve()
        _fake_venv(outer)
        repo = outer / "repo"
        (repo / ".git").mkdir(parents=True)
        assert find_venv(repo) is None  # never looks past the git root
        (outer / "plain").mkdir()
        (outer / "plain" / "env").mkdir()  # an "env" dir without pyvenv.cfg isn't a venv
        assert find_venv(outer / "plain") == outer / ".venv"


def shutil_which(name: str) -> str | None:
    import shutil
    return shutil.which(name)
