"""Execute untrusted model-generated Python against tests in a resource-limited subprocess.

Isolation provided: separate process (``python -I``: isolated mode, no user site-packages,
no CWD on sys.path), fresh temporary working directory, minimal environment, wall-clock
timeout with process-group kill, and POSIX rlimits (CPU seconds, address space, file size,
open files, no core dumps).

NOT a security boundary against malicious code (no network or syscall isolation). For RL or
large-scale evaluation, run this inside a disposable container (Docker with
``--network none``, gVisor, or Firejail). HumanEval's authors give the same warning.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ExecutionResult:
    status: str  # passed | failed | timeout | error
    returncode: int | None
    stdout: str
    stderr: str
    duration_s: float

    @property
    def passed(self) -> bool:
        return self.status == "passed"


def _limits(cpu_s: int, mem_mb: int) -> None:  # runs in the child before exec
    import resource

    os.setsid()
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s + 1))
    resource.setrlimit(resource.RLIMIT_AS, (mem_mb * 2**20, mem_mb * 2**20))
    resource.setrlimit(resource.RLIMIT_FSIZE, (10 * 2**20, 10 * 2**20))
    resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def run_python(
    program: str, timeout_s: float = 5.0, memory_mb: int = 1024, python: str = sys.executable
) -> ExecutionResult:
    with tempfile.TemporaryDirectory(prefix="orion_sandbox_") as tmp:
        path = Path(tmp) / "prog.py"
        path.write_text(program, encoding="utf-8")
        env = {"PATH": "/usr/bin:/bin", "PYTHONHASHSEED": "0", "HOME": tmp, "TMPDIR": tmp}
        if os.name == "nt":  # the Windows CPython runtime needs SYSTEMROOT (crypto, sockets)
            env.update(SYSTEMROOT=os.environ.get("SYSTEMROOT", r"C:\Windows"), TEMP=tmp, TMP=tmp)
        t0 = time.monotonic()
        preexec = (lambda: _limits(int(timeout_s) + 1, memory_mb)) if os.name == "posix" else None
        proc = subprocess.Popen(
            [python, "-I", "-B", str(path)],
            cwd=tmp,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            preexec_fn=preexec,  # noqa: PLW1509
        )
        try:
            out, err = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            if os.name == "posix":
                os.killpg(proc.pid, signal.SIGKILL)
            else:
                proc.kill()
            out, err = proc.communicate()
            return ExecutionResult("timeout", None, out[-2000:], err[-2000:], time.monotonic() - t0)
        dt = time.monotonic() - t0
        status = "passed" if proc.returncode == 0 else ("failed" if "AssertionError" in err else "error")
        return ExecutionResult(status, proc.returncode, out[-2000:], err[-2000:], dt)


def check_solution(
    solution: str, tests: str, entry_point: str | None = None, timeout_s: float = 5.0
) -> ExecutionResult:
    """HumanEval style: ``solution`` + ``tests`` (+ ``check(entry_point)`` when given)."""
    program = solution + "\n\n" + tests + "\n"
    if entry_point:
        program += f"\ncheck({entry_point})\n"
    return run_python(program, timeout_s)
