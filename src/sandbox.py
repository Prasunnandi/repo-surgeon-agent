"""Isolated container & ephemeral workspace sandbox runner for PR verification."""

from __future__ import annotations

import ast
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class SandboxConfig:
    """Resource, timeout, and container hardening configuration."""

    image: str = os.getenv("SANDBOX_IMAGE", "python:3.12-slim")
    timeout_sec: int = int(os.getenv("SANDBOX_TIMEOUT_SEC", "30"))
    mem_limit: str = "512m"
    nano_cpus: int = 1_000_000_000
    network_mode: str = "none"
    read_only_root: bool = True
    prefer_docker: bool = True
    docker_host: Optional[str] = os.getenv("DOCKER_HOST")


@dataclass
class SandboxExecutionResult:
    """Structured outcome from sandbox syntax gate and test execution."""

    backend: str
    passed: bool
    exit_code: int
    syntax_valid: bool
    syntax_errors: List[str] = field(default_factory=list)
    tests_run: int = 0
    tests_passed: int = 0
    tests_failed: int = 0
    pass_rate: float = 0.0
    duration_ms: float = 0.0
    timed_out: bool = False
    stdout: str = ""
    stderr: str = ""
    container_spec: Dict[str, Any] = field(default_factory=dict)


def parse_test_counts(output: str, exit_code: int) -> Tuple[int, int, int]:
    """Extracts (tests_run, tests_passed, tests_failed) from unittest or pytest output."""
    # unittest format: "Ran 12 tests in 0.015s" followed by "OK" or "FAILED (failures=1, errors=2)"
    m_uni = re.search(r"Ran\s+(\d+)\s+tests?\s+in\s+", output)
    if m_uni:
        total = int(m_uni.group(1))
        failures = 0
        errors = 0
        m_fail = re.search(r"failures=(\d+)", output)
        m_err = re.search(r"errors=(\d+)", output)
        if m_fail:
            failures = int(m_fail.group(1))
        if m_err:
            errors = int(m_err.group(1))
        failed = min(total, failures + errors)
        if exit_code != 0 and failed == 0 and total > 0:
            failed = 1
        return total, max(0, total - failed), failed

    # pytest format: "5 passed, 1 failed, 1 error in 0.12s"
    passed_m = re.search(r"(\d+)\s+passed", output)
    failed_m = re.search(r"(\d+)\s+failed", output)
    error_m = re.search(r"(\d+)\s+errors?", output)
    if passed_m or failed_m or error_m:
        p = int(passed_m.group(1)) if passed_m else 0
        f = int(failed_m.group(1)) if failed_m else 0
        e = int(error_m.group(1)) if error_m else 0
        tot = p + f + e
        return tot, p, f + e

    # Fallback by exit code
    if exit_code == 0:
        return 1, 1, 0
    return 1, 0, 1


def _validate_rel_path(rel_path: str) -> Path:
    clean = rel_path.replace("\\", "/").lstrip("/")
    p = Path(clean)
    if p.is_absolute() or ".." in p.parts or clean == "":
        raise ValueError(f"Unsafe repository file path rejected by sandbox: {rel_path!r}")
    return p


class SandboxRunner:
    """Executes repository syntax checks and test suites inside an isolated sandbox."""

    def __init__(self, config: Optional[SandboxConfig] = None) -> None:
        self.config = config or SandboxConfig()
        self._docker_client = self._probe_docker()

    def _probe_docker(self) -> Optional[Any]:
        if not self.config.prefer_docker:
            return None
        try:
            import docker  # type: ignore

            client = (
                docker.DockerClient(base_url=self.config.docker_host)
                if self.config.docker_host
                else docker.from_env()
            )
            client.ping()
            return client
        except Exception:
            return None

    @property
    def active_backend(self) -> str:
        return "docker_sdk" if self._docker_client is not None else "local_ephemeral_subprocess"

    def _build_container_spec(self, cmd_tokens: List[str], workspace_dir: str) -> Dict[str, Any]:
        return {
            "image": self.config.image,
            "command": cmd_tokens,
            "working_dir": "/workspace",
            "network_mode": self.config.network_mode,
            "read_only": self.config.read_only_root,
            "mem_limit": self.config.mem_limit,
            "nano_cpus": self.config.nano_cpus,
            "cap_drop": ["ALL"],
            "security_opt": ["no-new-privileges:true"],
            "tmpfs": {"/tmp": "rw,noexec,nosuid,size=64m"},
            "volumes": {workspace_dir: {"bind": "/workspace", "mode": "rw"}},
        }

    def _resolve_command(self, workspace_root: Path, test_command: str) -> List[str]:
        if not test_command or test_command.strip() == "auto":
            has_tests_dir = (workspace_root / "tests").is_dir()
            start_dir = "tests" if has_tests_dir else "."
            return [sys.executable, "-m", "unittest", "discover", "-s", start_dir, "-p", "test*.py", "-v"]
        tokens = shlex.split(test_command, posix=True)
        if not tokens:
            return [sys.executable, "-m", "unittest", "discover", "-s", ".", "-p", "test*.py", "-v"]
        if tokens[0] in ("python", "python3"):
            tokens[0] = sys.executable
        return tokens

    def verify_repository(
        self,
        files: Dict[str, str],
        test_command: str = "auto",
    ) -> SandboxExecutionResult:
        """Materializes files into an isolated workspace, runs AST syntax gate + test suite."""
        t0 = time.perf_counter()
        syntax_errors: List[str] = []
        for fpath, content in sorted(files.items()):
            _validate_rel_path(fpath)
            if fpath.endswith(".py"):
                try:
                    ast.parse(content, filename=fpath)
                except SyntaxError as exc:
                    syntax_errors.append(f"{fpath}:{exc.lineno}:{exc.offset}: {exc.msg}")

        if syntax_errors:
            elapsed = (time.perf_counter() - t0) * 1000.0
            return SandboxExecutionResult(
                backend=self.active_backend,
                passed=False,
                exit_code=2,
                syntax_valid=False,
                syntax_errors=syntax_errors,
                tests_run=0,
                tests_passed=0,
                tests_failed=len(syntax_errors),
                pass_rate=0.0,
                duration_ms=round(elapsed, 2),
                stderr="\n".join(syntax_errors),
                container_spec=self._build_container_spec(["python", "-m", "py_compile"], "/workspace"),
            )

        with tempfile.TemporaryDirectory(prefix="repo_surgeon_sbx_") as tmp_dir:
            root = Path(tmp_dir)
            for rel_path, content in files.items():
                safe_rel = _validate_rel_path(rel_path)
                target = root / safe_rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content, encoding="utf-8")

            cmd_tokens = self._resolve_command(root, test_command)
            c_spec = self._build_container_spec(cmd_tokens, tmp_dir)

            if self._docker_client is not None:
                return self._run_in_docker(root, cmd_tokens, c_spec, t0)
            return self._run_in_subprocess(root, cmd_tokens, c_spec, t0)

    def _run_in_docker(
        self,
        root: Path,
        cmd_tokens: List[str],
        c_spec: Dict[str, Any],
        t0: float,
    ) -> SandboxExecutionResult:
        container_cmd = ["python" if tok == sys.executable else tok for tok in cmd_tokens]
        container = None
        try:
            container = self._docker_client.containers.run(
                image=c_spec["image"],
                command=container_cmd,
                working_dir="/workspace",
                network_mode=c_spec["network_mode"],
                read_only=c_spec["read_only"],
                mem_limit=c_spec["mem_limit"],
                nano_cpus=c_spec["nano_cpus"],
                cap_drop=c_spec["cap_drop"],
                security_opt=c_spec["security_opt"],
                tmpfs=c_spec["tmpfs"],
                volumes={str(root): {"bind": "/workspace", "mode": "rw"}},
                environment={"PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": "/workspace"},
                detach=True,
            )
            wait_res = container.wait(timeout=self.config.timeout_sec)
            exit_code = int(wait_res.get("StatusCode", 1))
            stdout = container.logs(stdout=True, stderr=False).decode("utf-8", errors="replace")
            stderr = container.logs(stdout=False, stderr=True).decode("utf-8", errors="replace")
            timed_out = False
        except Exception as exc:
            exit_code = 124
            stdout = ""
            stderr = f"Docker sandbox error/timeout: {exc}"
            timed_out = "timed out" in str(exc).lower()
        finally:
            if container is not None:
                try:
                    container.remove(force=True)
                except Exception:
                    pass

        elapsed = (time.perf_counter() - t0) * 1000.0
        combined = f"{stdout}\n{stderr}"
        t_run, t_pass, t_fail = parse_test_counts(combined, exit_code)
        pass_rate = (t_pass / t_run) if t_run > 0 else 0.0
        return SandboxExecutionResult(
            backend="docker_sdk",
            passed=(exit_code == 0 and not timed_out),
            exit_code=exit_code,
            syntax_valid=True,
            tests_run=t_run,
            tests_passed=t_pass,
            tests_failed=t_fail,
            pass_rate=round(pass_rate, 4),
            duration_ms=round(elapsed, 2),
            timed_out=timed_out,
            stdout=stdout,
            stderr=stderr,
            container_spec=c_spec,
        )

    def _run_in_subprocess(
        self,
        root: Path,
        cmd_tokens: List[str],
        c_spec: Dict[str, Any],
        t0: float,
    ) -> SandboxExecutionResult:
        env: Dict[str, str] = {
            "TEMP": str(root),
            "TMP": str(root),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "0",
            "PYTHONUTF8": "1",
            "PYTHONIOENCODING": "utf-8",
            "PYTHONPATH": str(root),
        }
        for key in (
            "PATH",
            "SYSTEMROOT",
            "SYSTEMDRIVE",
            "APPDATA",
            "LOCALAPPDATA",
            "USERPROFILE",
            "HOME",
            "VIRTUAL_ENV",
            "CONDA_PREFIX",
        ):
            if key in os.environ:
                env[key] = os.environ[key]
        timed_out = False
        try:
            proc = subprocess.run(
                cmd_tokens,
                cwd=str(root),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.config.timeout_sec,
            )
            exit_code = proc.returncode
            stdout = proc.stdout
            stderr = proc.stderr
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            exit_code = 124
            stdout = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
            stderr = f"Sandbox execution timed out after {self.config.timeout_sec}s"

        elapsed = (time.perf_counter() - t0) * 1000.0
        combined = f"{stdout}\n{stderr}"
        t_run, t_pass, t_fail = parse_test_counts(combined, exit_code)
        pass_rate = (t_pass / t_run) if t_run > 0 else 0.0
        return SandboxExecutionResult(
            backend="local_ephemeral_subprocess",
            passed=(exit_code == 0 and not timed_out),
            exit_code=exit_code,
            syntax_valid=True,
            tests_run=t_run,
            tests_passed=t_pass,
            tests_failed=t_fail,
            pass_rate=round(pass_rate, 4),
            duration_ms=round(elapsed, 2),
            timed_out=timed_out,
            stdout=stdout,
            stderr=stderr,
            container_spec=c_spec,
        )
