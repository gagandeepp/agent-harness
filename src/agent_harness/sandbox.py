"""Where the agent's shell commands and the gates run."""

import errno
import io
import os
import subprocess
import tempfile
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager, nullcontext
from pathlib import Path
from typing import IO, Any

from agent_harness import HarnessError

COMMAND_TIMEOUT = 900  # seconds
TIMED_OUT = 124  # the exit code of a command that ran out of time, as `timeout` reports it
KILL_ATTEMPTS = 5
KILL_PAUSE = 0.1  # seconds, times the attempt number
DEADLINE_SLACK = 10  # seconds UserSandbox waits past a deadline for the user's side to enforce it
OUTPUT_KEPT = 64 * 1024  # bytes UserSandbox reads from each end of a command's output; more than the agent is shown


class LocalSandbox:
    """Runs commands directly on the host. No isolation: only for repos and models you trust."""

    run_note = "There is no network access."
    git_env: Mapping[str, str] = {}  # git follows the checkout's own .git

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

    run_note = "There is no network access."
    git_env: Mapping[str, str] = {}  # git follows the checkout's own .git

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


class UserSandbox:
    """Runs commands as a second, unprivileged user, for where a container cannot be started.

    Needs a sudo rule that lets this process run commands as `user` without a password, and a
    user that is the sandbox's alone. What this does not do:

    - `env` is passed on the command line, so other users of the machine and sudo's log can see
      it. Put nothing secret in it.
    - The network stays on.
    - `paused()` freezes nothing: it relies on no process of the user outliving a command. That
      holds only if the user has no way to start work later (cron, `at`, systemd user timers).
      The machine must not offer those to the user.
    - `/proc` must show this process the other user's processes (no `hidepid`), because that is
      how the sandbox checks that nothing is left running.
    - You name `git_dir`, the checkout's git dir; the built-in tools that run git use it.
      It must be a full git dir, and not inside the checkout unless it is its `.git`, where the
      file tools do not go. The constructor also refuses it unless all of this holds:
      nothing in it is writable by the user; the user owns nothing in it; it holds no symbolic
      link; and the user owns no folder above it, and can write one only if it is sticky. The
      user must be able to read the git dir and the folders above it: the check works by
      looking as that user, and refuses when it cannot look.
    - The user must not be able to replace the checkout's folder either, by renaming it or a
      folder above it: the file tools would follow a link put in its place. It may write and own
      the checkout itself. The constructor refuses a checkout it could move.
    - That check covers the git dir itself, not places its files point to. A git dir that borrows
      objects (`objects/info/alternates`), or whose config includes other files or names a hooks
      folder, must point only at places the user cannot write.
    - `workspace.py` and `verify.py` follow the checkout's own `.git` instead, so do not use them
      on a checkout this user can write. The CLI never does: it offers only `LocalSandbox` and
      `DockerSandbox`.

    It needs `sudo`, `ps`, `find`, `timeout` and `/bin/kill` on the machine.
    """

    run_note = "Anything still running when the command ends is killed."

    def __init__(self, root: Path, user: str, env: Mapping[str, str], git_dir: Path) -> None:
        self.root = root
        self.user = user
        self.env = dict(env)
        git_dir = git_dir.resolve()
        self.git_env = {"GIT_DIR": str(git_dir), "GIT_WORK_TREE": str(root.resolve())}
        probe = _need(subprocess.run, [*self._as_user(), "true"], capture_output=True, text=True)
        if probe.returncode:
            raise HarnessError(f"cannot run commands as {user}: {probe.stderr.strip()}")
        self._check_git_dir(git_dir)
        if reason := movable(root.resolve(), user, self._find):
            # `confine` resolves the root on every call, so a link in its place would be followed.
            raise HarnessError(f"{reason}; the sandbox user must not be able to replace the checkout")
        self._kill_all()  # an earlier run may have been stopped before it could clean up

    def setup(self, command: str | None) -> None:
        if command:
            _check_setup(command, *self.run(command))

    def run(self, command: str) -> tuple[int, str]:
        pairs = [f"{key}={value}" for key, value in self.env.items()]
        # A file, not a pipe: a process the command left running would hold a pipe open.
        with tempfile.TemporaryFile() as output:
            # /dev/stdout and /dev/stderr open this file anew, which checks its mode against the user.
            # It has no name, so the mode lets nobody else reach it.
            os.fchmod(output.fileno(), 0o666)
            started = time.monotonic()
            # The user's own `timeout` enforces the deadline: this process may not be allowed to signal sudo's.
            process = _need(
                subprocess.Popen,
                [*self._as_user(), "env", "-i", *pairs, "timeout", str(COMMAND_TIMEOUT), "sh", "-c", command],
                cwd=self.root,
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                process.wait(timeout=COMMAND_TIMEOUT + DEADLINE_SLACK)
                expired = False
            except subprocess.TimeoutExpired:
                expired = True
            finally:
                elapsed = time.monotonic() - started
                self._kill_all()
            if expired:
                try:
                    process.wait(timeout=DEADLINE_SLACK)
                except subprocess.TimeoutExpired:
                    raise HarnessError(f"a command run as {self.user} did not end when it was killed") from None
            code, text = TIMED_OUT if expired else process.returncode, _both_ends(output)
            # The command's own `timeout` exits 124 too, so the status alone does not say it was our deadline.
            if expired or code == TIMED_OUT and elapsed >= COMMAND_TIMEOUT:
                newline = "\n" if text and not text.endswith("\n") else ""
                text = f"{text}{newline}timed out after {COMMAND_TIMEOUT}s"
            return code, text

    def paused(self) -> AbstractContextManager[None]:
        return nullcontext()  # nothing to freeze: no process of the user outlives its command

    def close(self) -> None:
        self._kill_all()

    def _as_user(self) -> list[str]:
        return ["sudo", "-n", "-u", self.user, "--"]

    def _check_git_dir(self, git_dir: Path) -> None:
        # A linked worktree's git dir (it has `commondir`) keeps its config and hooks elsewhere.
        if not git_dir.is_dir() or (git_dir / "commondir").exists():
            raise HarnessError(f"{git_dir} must be a full git dir: a directory, and not a linked worktree's")
        root = self.root.resolve()
        if git_dir.is_relative_to(root) and git_dir != root / ".git":
            # `confine` keeps the file tools, which run as the harness, out of `.git` only.
            raise HarnessError(f"{git_dir} is inside the checkout, where the file tools could write it")
        if reason := replaceable(git_dir, self.user, self._find):
            raise HarnessError(f"{reason}; the sandbox user must not be able to change or replace the git dir")

    def _find(self, *args: str) -> str:
        # From "/": find fails if it cannot return to where it started, and the user may not enter the harness's folder.
        done = _need(subprocess.run, [*self._as_user(), "find", *args], cwd="/", capture_output=True, text=True)
        if done.returncode:
            raise HarnessError(f"cannot check what {self.user} can write: {done.stderr.strip()}")
        return done.stdout

    def _kill_all(self) -> None:
        for attempt in range(1, KILL_ATTEMPTS + 1):
            # -1 is every process of whoever runs kill, so it must only ever run through sudo.
            _need(subprocess.run, [*self._as_user(), "/bin/kill", "-KILL", "--", "-1"], capture_output=True)
            if not self._still_running():  # a process can fork while it is being killed
                return
            if attempt < KILL_ATTEMPTS:
                time.sleep(KILL_PAUSE * attempt)
        raise HarnessError(f"could not kill the processes of user {self.user}")

    def _still_running(self) -> bool:
        """Whether any thread of the user is alive.

        Threads, not processes: a process whose main thread has ended is listed as dead while its other
        threads run on. Dead ones (Z, X) do not count: where nothing reaps orphans they stay listed for good.
        """
        done = _need(subprocess.run, ["ps", "-L", "-u", self.user, "-o", "s="], capture_output=True, text=True)
        # ps exits 1, saying nothing, when the user has no processes.
        if done.stderr or done.returncode not in (0, 1):
            raise HarnessError(f"cannot list the processes of {self.user}: {done.stderr.strip()}")
        return any(state not in ("Z", "X") for state in done.stdout.split())


Sandbox = LocalSandbox | DockerSandbox | UserSandbox


def _docker(*args: str) -> str:
    try:
        done = subprocess.run(["docker", *args], capture_output=True, text=True)
    except FileNotFoundError:
        raise HarnessError("docker is not installed; install it, or pass --no-sandbox") from None
    if done.returncode:
        raise HarnessError(f"docker {args[0]} failed:\n{done.stderr.strip()}")
    return done.stdout


def replaceable(git_dir: Path, user: str, find: Callable[..., str]) -> str:
    """Why `user` could change or replace `git_dir`, or "" if it cannot.

    `find(*args)` runs `find` as that user and returns what it printed.
    """
    for test, reason in (
        (("-writable",), "{user} can write {hit}"),
        (("-user", user), "{user} owns {hit}"),  # an owner can give itself the write bit
        (("-type", "l"), "{hit} is a link, which may lead somewhere {user} can write"),
    ):
        if hits := find(str(git_dir), *test, "-print", "-quit").splitlines():
            return reason.format(user=user, hit=hits[0])
    return movable(git_dir, user, find)


def movable(path: Path, user: str, find: Callable[..., str]) -> str:
    """Why `user` could rename `path`, or a folder above it, and put something else there, or "" if it cannot.

    What `user` may do inside `path` does not count. `find` is as for `replaceable`.
    """
    only = ("-maxdepth", "0")
    child = path
    for folder in path.parents:
        if find(str(folder), *only, "-user", user, "-print"):
            return f"{user} owns {folder}, so it can replace {child}"
        if find(str(folder), *only, "-writable", "-print"):
            if not find(str(folder), *only, "-perm", "-1000", "-print"):
                return f"{user} can write {folder}, so it can replace {child}"
            # In a sticky folder only an entry's owner, or the folder's, may rename or delete it.
            if find(str(child), *only, "-user", user, "-print"):
                return f"{user} owns {child} and can write {folder}, so it can replace {child}"
        child = folder
    return ""


def _need(start: Callable[..., Any], argv: list[str], **options: Any) -> Any:
    """`subprocess.run` or `Popen` for a program UserSandbox cannot do without."""
    try:
        return start(argv, **options)
    except OSError as error:
        # The command is too long and nothing was started: the model can recover by sending a shorter one.
        if error.errno == errno.E2BIG:
            raise
        # Anything else must not reach the model as a failed command: the user's processes may still be running.
        missing = isinstance(error, FileNotFoundError) and error.filename == argv[0]
        problem = "is not installed" if missing else f"could not be run: {error}"
        raise HarnessError(f"{argv[0]} {problem}; UserSandbox needs it") from None


def _both_ends(file: IO[bytes]) -> str:
    """What is in `file`, without its middle if it is long: a command can make it huge at no cost to itself."""
    size = file.seek(0, os.SEEK_END)
    file.seek(0)
    if size <= 2 * OUTPUT_KEPT:
        return _decode(file.read(size))
    head = file.read(OUTPUT_KEPT)
    file.seek(size - OUTPUT_KEPT)
    gap = f"\n... [{size - 2 * OUTPUT_KEPT} bytes left out] ...\n"
    return _decode(head) + gap + _decode(file.read(OUTPUT_KEPT))


def _decode(data: bytes) -> str:
    # As `text=True` reads it in the other sandboxes, line endings included.
    return io.TextIOWrapper(io.BytesIO(data), errors="replace").read()


def _check_setup(command: str, code: int, output: str) -> None:
    if code:
        raise HarnessError(f"setup command `{command}` exited {code}:\n{output[-4000:]}")
