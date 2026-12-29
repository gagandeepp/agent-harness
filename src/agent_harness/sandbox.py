"""Where the agent's shell commands and the gates run."""

import subprocess
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from pathlib import Path

from agent_harness import HarnessError

COMMAND_TIMEOUT = 900  # seconds
TIMED_OUT = 124  # the exit code of a command that ran out of time, as `timeout` reports it


class LocalSandbox:
    """Runs commands directly on the host. No isolation: only for repos and models you trust."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def setup(self, command: str | None) -> None:
        if command:
            _check_setup(command, *self.run(command))

    def run(self, command: str) -> tuple[int, str]:
        try:
            done = subprocess.run(
                ["sh", "-c", command],
                cwd=self.root,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
                timeout=COMMAND_TIMEOUT,
            )
        except subprocess.TimeoutExpired:
            return TIMED_OUT, f"timed out after {COMMAND_TIMEOUT}s"
        return done.returncode, done.stdout

    def paused(self) -> AbstractContextManager[None]:
        return nullcontext()  # nothing to protect: commands already run on the host

    def close(self) -> None:
        pass


class DockerSandbox:
    """One container per run with the workspace mounted at /work.

    .git is mounted read-only so nothing run inside can plant hooks or config that the
    harness's own git commands would later execute on the host. The network is cut after
    setup, so dependencies must be installed by the setup command.
    """

    def __init__(self, root: Path, image: str) -> None:
        self.container = _docker(
            "run", "-d", "--rm",
            # A runaway test or fork bomb should hit the container's ceiling, not the host's.
            "--memory", "4g", "--pids-limit", "512",
            "-v", f"{root}:/work",
            "-v", f"{root / '.git'}:/work/.git:ro",
            "-w", "/work",
            image, "sleep", "infinity",
        ).strip()

    def setup(self, command: str | None) -> None:
        if command:
            _check_setup(command, *self.run(command))
        _docker("network", "disconnect", "bridge", self.container)

    def run(self, command: str) -> tuple[int, str]:
        # `timeout` runs inside the container: killing the docker client would leave the process alive.
        done = subprocess.run(
            ["docker", "exec", self.container, "timeout", str(COMMAND_TIMEOUT), "sh", "-c", command],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        )
        return done.returncode, done.stdout

    @contextmanager
    def paused(self) -> Iterator[None]:
        """Freeze the container while the harness itself touches files in the checkout.

        Otherwise a process the agent left running could swap a path for a link that leads out of
        the checkout, after the harness has checked the path and before it uses it.
        """
        _docker("pause", self.container)
        try:
            yield
        finally:
            _docker("unpause", self.container)

    def close(self) -> None:
        subprocess.run(["docker", "rm", "-f", self.container], capture_output=True)


Sandbox = LocalSandbox | DockerSandbox


def _docker(*args: str) -> str:
    try:
        done = subprocess.run(["docker", *args], capture_output=True, text=True)
    except FileNotFoundError:
        raise HarnessError("docker is not installed; install it, or pass --no-sandbox") from None
    if done.returncode:
        raise HarnessError(f"docker {args[0]} failed:\n{done.stderr.strip()}")
    return done.stdout


def _check_setup(command: str, code: int, output: str) -> None:
    if code:
        raise HarnessError(f"setup command `{command}` exited {code}:\n{output[-4000:]}")
