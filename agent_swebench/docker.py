"""The task container: pull the image, start it, and always remove it.

Removal is guaranteed three ways, because the exam kills the agent at the time limit:
1. `Container` is a context manager and `remove()` runs in `finally` (the CLI turns
   SIGTERM into SystemExit, so this runs on a timeout kill too);
2. `remove()` goes by the container's name, so even a container whose `docker run`
   was interrupted before it returned an id is found and removed;
3. the container only runs `sleep <lifetime>` and is started with `--rm`: if the agent
   is SIGKILLed before it can clean up, the container stops and deletes itself.
"""
from __future__ import annotations

import re
import subprocess
from typing import List, Optional

PULL_TIMEOUT = 600.0   # seconds; never more than the time the agent has left
RUN_TIMEOUT = 120.0
REMOVE_TIMEOUT = 30.0


class DockerError(RuntimeError):
    pass


def container_name(task_id: str, suffix: str) -> str:
    """A valid, recognisable container name for a task."""
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "-", task_id).strip("-.") or "task"
    return f"agent-smith-{safe[:80]}-{suffix}"


def image_platform(image: str) -> Optional[str]:
    """SWE-bench images are x86_64 only; name the platform so arm64 hosts emulate it."""
    return "linux/amd64" if "x86_64" in image else None


def _docker(args: List[str], timeout: float) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(["docker", *args], capture_output=True, text=True,
                              errors="replace", timeout=timeout, stdin=subprocess.DEVNULL)
    except FileNotFoundError:
        raise DockerError("the docker command is not installed") from None
    except subprocess.TimeoutExpired:
        raise DockerError(f"`docker {args[0]}` did not finish within {timeout:.0f}s") from None


def _failure(what: str, proc: subprocess.CompletedProcess) -> DockerError:
    detail = (proc.stderr or proc.stdout).strip().splitlines()
    return DockerError(f"{what} failed: {detail[-1] if detail else f'exit code {proc.returncode}'}")


class Container:
    """One long-lived container for one task; tools reach it with `docker exec`."""

    def __init__(self, image: str, name: str, *, lifetime: int, workdir: str = "/testbed") -> None:
        self.image = image
        self.name = name
        self.lifetime = lifetime
        self.workdir = workdir
        self.platform = image_platform(image)
        self.id: Optional[str] = None
        self.started = False

    def ensure_image(self, timeout: float = PULL_TIMEOUT) -> bool:
        """Pull the image unless it is already there. True if it had to be pulled."""
        if _docker(["image", "inspect", self.image], timeout=60).returncode == 0:
            return False
        platform = ["--platform", self.platform] if self.platform else []
        proc = _docker(["pull", *platform, self.image], timeout=max(min(timeout, PULL_TIMEOUT), 1.0))
        if proc.returncode != 0:
            raise _failure(f"docker pull {self.image}", proc)
        return True

    def start(self) -> str:
        platform = ["--platform", self.platform] if self.platform else []
        self.started = True  # from here on remove() must try, even if `docker run` is interrupted
        proc = _docker(
            ["run", "-d", "--rm", "--name", self.name, "--label", "agent-smith=1", *platform,
             "-w", self.workdir, "--entrypoint", "sleep", self.image, str(self.lifetime)],
            timeout=RUN_TIMEOUT,
        )
        if proc.returncode != 0:
            raise _failure(f"docker run {self.image}", proc)
        self.id = proc.stdout.strip()
        return self.id

    def remove(self) -> None:
        """Remove the container (idempotent; never raises: it runs during shutdown)."""
        if not self.started:
            return
        try:
            proc = _docker(["rm", "-f", self.name], timeout=REMOVE_TIMEOUT)
        except DockerError:
            return
        if proc.returncode == 0 or "No such container" in proc.stderr:
            self.started = False

    def __enter__(self) -> "Container":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.remove()
