"""The job runner: one detached process per workspace that controls launched runs.

`docs/adr/files-only-state-and-job-runner.md` ("Runner mechanics") and
`docs/adr/run-records-and-external-effects.md` (decisions 3, 4, 7) decide the
rules. Everything the runner acts on is a file: launch requests, their claims,
realizations, and status. The runner holds no state of its own, so a new one
continues from the files after any crash.

This module covers local Docker training. RunPod and render runs keep their
in-process path until they move behind the runner.
"""

from __future__ import annotations

import json
import os
import secrets as token
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from kura import __version__
from kura.executors.common import StaleRunnerEpoch, _EARLIEST, record_time, status_runner_epoch, _is_secret, _run_operation_lock, _OperationBusy, run_finished, request_confirmed_at, early_step_pace, ATTENTION_EXIT_CODE, EXIT_CODE_FOR_STATE, QUIET_RUN_NOTICE_SEC, quiet_run_notice, run_quiet_since
from kura.fsio import FileLockBusy, atomic_write_json, file_lock
from kura.records import record

RUNNER_DIR = Path(".kura") / "runner"
REQUESTS_DIR = "requests"
POLL_SEC = 2.0
# A follower that keeps failing is started again only after this long, doubling.
RESPAWN_BACKOFF_SEC = (10.0, 600.0)
# How often a local run's follower checks the stores it writes to against the reserve. On WSL each
# check starts PowerShell, so not at every poll (docs/adr/local-disk-protection.md).
DISK_WATCH_SEC = 30.0


def _now() -> str:
    return datetime.now().astimezone().isoformat()


# Runner files ---------------------------------------------------------------

def runner_dir(workspace: Path) -> Path:
    return workspace / RUNNER_DIR


def _lock_path(workspace: Path) -> Path:
    return runner_dir(workspace) / "runner.lock"


def runner_info(workspace: Path) -> dict[str, Any] | None:
    try:
        value = json.loads((runner_dir(workspace) / "runner.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def runner_alive(workspace: Path) -> bool:
    """Whether a runner holds the workspace lock; the OS releases it when the runner dies."""
    try:
        with file_lock(_lock_path(workspace), blocking=False):
            return False
    except FileLockBusy:
        return True


def current_epoch(workspace: Path) -> int:
    """The epoch a writer records: the live runner's, or 0 when no runner ever started."""
    info = runner_info(workspace)
    epoch = info.get("epoch") if info else None
    return epoch if isinstance(epoch, int) else 0


def highest_epoch(workspace: Path) -> int:
    """The highest epoch any runner recorded: in runner.json, a claim, or a run's status.

    A new runner takes one more, so deleting runner.json never makes an epoch go back.
    """
    found = [current_epoch(workspace)]
    for run_dir in (workspace / "runs").glob("*") if (workspace / "runs").is_dir() else []:
        found.append(status_runner_epoch(_status(run_dir)))
        for claim in requests_dir(run_dir).glob("*.claim.json") if requests_dir(run_dir).is_dir() else []:
            epoch = _read_json(claim).get("epoch")
            found.append(epoch if isinstance(epoch, int) else 0)
    return max(found)


def _stopped_mark(workspace: Path) -> Path:
    return runner_dir(workspace) / "stopped"


def stopped_on_purpose(workspace: Path) -> bool:
    return _stopped_mark(workspace).exists()


def _record_runner_end(workspace: Path, epoch: int, ended: str) -> None:
    """Add why the runner of `epoch` ended to its runner.json: `idle` or `stopped`."""
    info = runner_info(workspace)
    if info is not None and info.get("epoch") == epoch:
        atomic_write_json(runner_dir(workspace) / "runner.json", record("runner", {**info, "ended": ended, "ended_at": _now()}))


def runner_state(workspace: Path) -> tuple[str, str]:
    """Whether a runner follows the workspace's runs, and if not, why not, with what starts one."""
    if runner_alive(workspace):
        return "running", "a runner follows this workspace's runs"
    if stopped_on_purpose(workspace):
        return "stopped_on_purpose", "stopped by `kura runner stop`; `kura runner start` or the next launch starts it again"
    info = runner_info(workspace)
    if info is None:
        return "never_started", "no runner has started in this workspace; the first launch starts one"
    if info.get("ended") == "idle":
        return "idle", "the runner exited because it had nothing left to control; the next launch starts it"
    if info.get("ended") == "stopped":
        return "stopped_by_signal", (
            "the runner was ended by a signal without `kura runner stop` (for example at logout or shutdown); "
            "`kura runner start`, the next launch, or following a run starts it again"
        )
    return "ended_unexpectedly", (
        "the runner ended without recording why (a crash, a kill, or an older Kura); see .kura/runner/runner.log. "
        "`kura runner start` starts it again"
    )


# Starting -------------------------------------------------------------------

def runner_environment(environ: dict[str, str] | None = None) -> dict[str, str]:
    """The starting environment without any name Kura treats as a secret.

    A runner launch reads secrets from Kura's secrets files only, so a token
    exported in one shell never outlives that shell inside the runner.
    """
    from kura.secrets import known_names

    source = dict(os.environ if environ is None else environ)
    named = set(known_names())
    return {key: value for key, value in source.items() if not _is_secret(key) and key not in named}


def env_only_secrets(environ: dict[str, str] | None = None) -> list[str]:
    """Secret names set in this shell but in no secrets file: a runner launch will not see them."""
    from kura.secrets import sources

    source = os.environ if environ is None else environ
    recorded = sources()
    return sorted(name for name, origin in recorded.items() if origin == "environment" and name in source)


def _spawn_runner(workspace: Path) -> subprocess.Popen:
    directory = runner_dir(workspace)
    directory.mkdir(parents=True, exist_ok=True)
    log = (directory / "runner.log").open("ab")
    kwargs: dict[str, Any] = {}
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        kwargs["start_new_session"] = True
    try:
        return subprocess.Popen(
            [sys.executable, "-m", "kura", "runner", "_serve"],
            cwd=workspace, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
            env=runner_environment(), close_fds=True, **kwargs,
        )
    finally:
        log.close()


def await_runner(workspace: Path, *, timeout_sec: float = 15.0, sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic) -> bool:
    """Wait until a runner just started holds the lock, so a follower does not mistake a slow start for a death."""
    deadline = clock() + timeout_sec
    while clock() < deadline:
        if runner_alive(workspace):
            return True
        sleep(0.2)
    return runner_alive(workspace)


def ensure_runner(workspace: Path, *, launching: bool = False, spawn: Callable[[Path], Any] = _spawn_runner) -> bool:
    """Start a runner unless one holds the lock; returns whether one was started.

    A launching command clears a deliberate `kura runner stop`; other commands
    respect it.
    """
    if launching:
        _stopped_mark(workspace).unlink(missing_ok=True)
    elif stopped_on_purpose(workspace):
        return False
    if runner_alive(workspace):
        return False
    spawn(workspace)
    return True


def stop_runner(workspace: Path) -> dict[str, Any]:
    """Mark the runner stopped on purpose and end it; containers keep running."""
    directory = runner_dir(workspace)
    directory.mkdir(parents=True, exist_ok=True)
    atomic_write_json(_stopped_mark(workspace), record("runner_stopped", {"at": _now()}))
    info = runner_info(workspace) or {}
    pid = info.get("pid")
    if runner_alive(workspace) and isinstance(pid, int):
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    return {"stopped": True, "pid": pid}


def logout_stops_runner() -> str | None:
    """A warning when this Linux host ends a user's processes at logout and the user is not exempt."""
    if not sys.platform.startswith("linux"):
        return None
    kill = "no"
    for path in [Path("/etc/systemd/logind.conf"), *sorted(Path("/etc/systemd/logind.conf.d").glob("*.conf"))]:
        try:
            for line in path.read_text(encoding="utf-8").splitlines():
                key, _, value = line.strip().partition("=")
                if key.strip() == "KillUserProcesses":
                    kill = value.strip().lower()
        except OSError:
            continue
    if kill not in {"yes", "true", "1"}:
        return None
    import getpass

    try:
        user = os.environ.get("USER") or os.environ.get("LOGNAME") or getpass.getuser()
    except (KeyError, OSError):
        user = "<your user name>"
    try:
        linger = subprocess.run(["loginctl", "show-user", user, "-p", "Linger", "--value"], capture_output=True, text=True, timeout=5, check=False).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        linger = ""
    if linger == "yes":
        return None
    return ("this host ends your processes when you log out (KillUserProcesses=yes), which stops the job runner; "
            f"run `loginctl enable-linger {user}` so runs continue after you disconnect")


# Requests and claims ------------------------------------------------------------

def requests_dir(run_dir: Path) -> Path:
    return run_dir / REQUESTS_DIR


def _request_id() -> str:
    return datetime.now().astimezone().strftime("%Y%m%d-%H%M%S-%f") + "-" + token.token_hex(2)


def _sibling(request: Path, suffix: str) -> Path:
    return request.with_name(request.name.removesuffix(".launch.json") + suffix)


def request_outcome(request: Path) -> dict[str, Any] | None:
    """The record that settled a request without a realization, if any."""
    for suffix in (".launch-failed.json", ".not-launched.json"):
        try:
            return json.loads(_sibling(request, suffix).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
    return None


def launch_requests(run_dir: Path) -> list[Path]:
    directory = requests_dir(run_dir)
    return sorted(directory.glob("*.launch.json")) if directory.is_dir() else []


def pending_requests(run_dir: Path) -> list[Path]:
    return [path for path in launch_requests(run_dir) if not _sibling(path, ".claim.json").exists()]


def _written_order(request: Path) -> tuple[datetime, str]:
    """Where a request falls in the order requests were written: by the time it records
    (`written_at`). Ids are local clock times, which repeat or run backwards when the clock is
    set back, so an id decides only between equal times and for a request with no readable time."""
    return record_time(_read_json(request).get("written_at")) or _EARLIEST, request.name


def latest_request(run_dir: Path) -> Path | None:
    """The request written last."""
    requests = launch_requests(run_dir)
    return max(requests, key=_written_order) if requests else None


def write_launch_request(run_dir: Path, *, executor: str, image: str | None = None, notify: Any = None, out: Any = None,
                         extra: dict[str, Any] | None = None, confirmed_at: str | None = None) -> Path:
    """Write a launch request after the approval the run needs; at most one is pending.

    `confirmed_at` is when the launch's confirmation (`confirm_launch`) was taken: every
    training launch and every render, locally and on RunPod. A pending request written by
    another Kura version is replaced, after saying so.
    """
    with file_lock(run_dir / ".locks" / "launch-request.lock", blocking=False):
        for pending in pending_requests(run_dir):
            version = _read_json(pending).get("kura_version")
            if version == __version__:
                raise ValueError(f"run {run_dir.name} already has a launch request waiting for the runner")
            print(f"replacing launch request {pending.name}, written by Kura {version}", file=out or sys.stderr)
            pending.replace(_sibling(pending, ".superseded.json"))
        path = requests_dir(run_dir) / f"{_request_id()}.launch.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(path, record("launch_request", {
            "run_id": run_dir.name, "executor": executor, "image": image, "notify": notify,
            **({"confirmed_at": confirmed_at} if confirmed_at else {}), **(extra or {}),
            "kura_version": __version__, "written_at": _now(),
        }))
        return path


def claim_request(request: Path, epoch: int) -> bool:
    """Take a request by creating its claim exclusively; a claimed request is never launched again."""
    claim = _sibling(request, ".claim.json")
    try:
        fd = os.open(claim, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(record("claim", {"request": request.name, "epoch": epoch, "at": _now(), "pid": os.getpid()}), handle)
        handle.flush()
        os.fsync(handle.fileno())
    return True


def _first_attempt(request: Path) -> bool:
    """Mark that a follower is about to launch this request; false if one already tried."""
    try:
        fd = os.open(_sibling(request, ".attempt.json"), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(record("launch_attempt", {"request": request.name, "at": _now(), "pid": os.getpid()}), handle)
        handle.flush()
        os.fsync(handle.fileno())
    return True


def foreign_requests(workspace: Path) -> list[str]:
    """Pending requests written by another Kura version; they wait for a runner of that version."""
    found = []
    for run_dir in sorted((workspace / "runs").glob("*")) if (workspace / "runs").is_dir() else []:
        for request in pending_requests(run_dir):
            version = _read_json(request).get("kura_version")
            if version != __version__:
                found.append(f"{run_dir.name}/{request.name} (Kura {version})")
    return found


def _record_request_outcome(request: Path, suffix: str, kind: str, **facts: Any) -> None:
    atomic_write_json(_sibling(request, suffix), record(kind, {"request": request.name, "at": _now(), **facts}))


# Stop requests ----------------------------------------------------------------------

def stop_request(run_dir: Path) -> Path | None:
    """The stop request for the run's latest launch request, if one was written."""
    request = latest_request(run_dir)
    path = _sibling(request, ".stop.json") if request is not None else None
    return path if path is not None and path.exists() else None


def write_stop_request(run_dir: Path, *, reason: str | None = None) -> Path | None:
    """Ask whoever follows the run's latest launch to stop it; None when there is no launch request.

    `reason` says why when Kura itself stops the run (the disk watch); a user's stop has none."""
    request = latest_request(run_dir)
    if request is None:
        return None
    path = _sibling(request, ".stop.json")
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError:
        return path
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(record("stop_request", {"request": request.name, "at": _now(), **({"reason": reason} if reason else {})}), handle)
        handle.flush()
        os.fsync(handle.fileno())
    return path


def cancel_pending(workspace: Path, run_dir: Path) -> bool:
    """Settle a pending request as not launched when no runner is there to see a stop request."""
    cancelled = False
    for request in pending_requests(run_dir):
        if claim_request(request, current_epoch(workspace)):
            _record_request_outcome(request, ".not-launched.json", "not_launched", error="stopped by `kura run stop` before it launched")
            cancelled = True
    return cancelled


def stop_done(run_dir: Path) -> bool:
    request = latest_request(run_dir)
    return request is not None and _sibling(request, ".stop-done.json").exists()


def stop_waiting(run_dir: Path) -> bool:
    """Whether a stop request for the run's latest launch is on disk and no follower has carried it out."""
    request = latest_request(run_dir)
    return request is not None and _stop_waiting(request)


def follower_present(workspace: Path, run_dir: Path) -> bool:
    """Whether a runner or a surviving follower will see a stop request for this run."""
    return _held(run_dir) or (runner_alive(workspace) and (run_unfinished(run_dir) or bool(pending_requests(run_dir))))


# Which runs the runner controls ------------------------------------------------------

def _status(run_dir: Path) -> dict[str, Any]:
    try:
        value = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def controlling_request(run_dir: Path) -> Path | None:
    """The claimed request behind the run's latest launch, when the runner controls it."""
    request = latest_request(run_dir)
    if request is None or not _sibling(request, ".claim.json").exists() or request_outcome(request) is not None:
        return None
    return request


def run_unfinished(run_dir: Path) -> bool:
    """A runner-controlled run that still needs a follower."""
    request = controlling_request(run_dir)
    if request is None:
        return False
    status = _status(run_dir)
    reference = status.get("last_realization")
    realization = _realization(run_dir, reference)
    if realization is None or realization.get("controlled_by", {}).get("request") != request.name:
        # Claimed, but its launch is not recorded yet: the follower settles it.
        return True
    return not run_finished(status) or _pod_left_running(run_dir, status)


def pod_may_still_bill(run_dir: Path, status: dict[str, Any]) -> str | None:
    """Why a run may still have a RunPod Pod that bills, or None: its recorded Pod was never stopped
    (`_pod_left_running`), or a launch stopped before recording whether it created one (an unresolved
    create intent is then the only record of the Pod's name). Cleanup asks here before it offers or
    deletes a run's data (docs/adr/reclaimable-data.md)."""
    from kura.executors.common import unresolved_create_intents

    if unresolved_create_intents(run_dir, "runpod"):
        return f"a launch stopped before recording whether it created a Pod; run `kura run reconcile {run_dir.name}` first, which finds it by name"
    from kura.executors.runpod import pods_left

    if left := pods_left(run_dir, status):
        return f"its {'Pods' if len(left) > 1 else 'Pod'} {', '.join(left)} may still exist and bill; run `kura run stop {run_dir.name}` first"
    return None


def _pod_left_running(run_dir: Path, status: dict[str, Any]) -> bool:
    """A finished run whose Pods still bill; a follower deletes them, since no Pod is kept for a person."""
    from kura.executors.runpod import pods_left

    return bool(pods_left(run_dir, status))


def _realization(run_dir: Path, reference: Any) -> dict[str, Any] | None:
    if not isinstance(reference, str):
        return None
    try:
        value = json.loads((run_dir / reference).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def runner_controlled(run_dir: Path) -> bool:
    realization = _realization(run_dir, _status(run_dir).get("last_realization"))
    return bool(realization and isinstance(realization.get("controlled_by"), dict))


# Serving ---------------------------------------------------------------------------

def _spawn_child(workspace: Path, run_id: str, request: Path) -> subprocess.Popen:
    log_path = workspace / "runs" / run_id / "logs" / "runner.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = log_path.open("ab")
    try:
        return subprocess.Popen(
            [sys.executable, "-m", "kura", "runner", "_work", run_id, request.name],
            cwd=workspace, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
            # The runner loaded the secrets when it started; a follower reads them again, so a
            # token set or rotated since then reaches the run it starts.
            env=runner_environment(), close_fds=True,
        )
    finally:
        log.close()


def _log(message: str) -> None:
    """A line in the runner's log; many carry an exception's text, so secrets are removed here."""
    from kura.secrets import redact_text

    print(f"{_now()} {redact_text(message)}", flush=True)


def serve(
    workspace: Path,
    *,
    poll_sec: float = POLL_SEC,
    spawn_child: Callable[[Path, str, Path], Any] = _spawn_child,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> int:
    """Hold the workspace lock, claim requests, and keep one follower per unfinished run."""
    try:
        with file_lock(_lock_path(workspace), blocking=False):
            return _serve_locked(workspace, poll_sec=poll_sec, spawn_child=spawn_child, sleep=sleep, clock=clock)
    except FileLockBusy:
        _log("another runner already serves this workspace")
        return 0


def _serve_locked(workspace: Path, *, poll_sec: float, spawn_child: Callable[[Path, str, Path], Any],
                  sleep: Callable[[float], None], clock: Callable[[], float]) -> int:
    epoch = highest_epoch(workspace) + 1
    previous_epoch = os.environ.get("KURA_RUNNER_EPOCH")
    # Followers inherit the epoch, so their status writes are fenced against a newer runner.
    os.environ["KURA_RUNNER_EPOCH"] = str(epoch)
    try:
        return _serve_epoch(workspace, epoch, poll_sec=poll_sec, spawn_child=spawn_child, sleep=sleep, clock=clock)
    finally:
        if previous_epoch is None:
            os.environ.pop("KURA_RUNNER_EPOCH", None)
        else:
            os.environ["KURA_RUNNER_EPOCH"] = previous_epoch


def _serve_epoch(workspace: Path, epoch: int, *, poll_sec: float, spawn_child: Callable[[Path, str, Path], Any],
                 sleep: Callable[[float], None], clock: Callable[[], float]) -> int:
    atomic_write_json(runner_dir(workspace) / "runner.json", record("runner", {
        "pid": os.getpid(), "kura_version": __version__, "python": sys.executable, "prefix": sys.prefix,
        "epoch": epoch, "started_at": _now(),
    }))
    _log(f"runner epoch {epoch} started (Kura {__version__})")
    children: dict[str, Any] = {}
    backoff: dict[str, tuple[float, float]] = {}
    stopping = False
    # The wait reason last logged for each request; logged again only when it changes.
    said_waits: dict[Path, str] = {}

    def request_stop(*_args: Any) -> None:
        nonlocal stopping
        stopping = True

    if threading_main():
        signal.signal(signal.SIGTERM, request_stop)
    while True:
        for run_id, child in list(children.items()):
            code = child.poll()
            if code is None:
                continue
            del children[run_id]
            if code:
                wait, _ = backoff.get(run_id, (0.0, RESPAWN_BACKOFF_SEC[0] / 2))
                delay = min(max(RESPAWN_BACKOFF_SEC[0], wait * 2 if wait else RESPAWN_BACKOFF_SEC[0]), RESPAWN_BACKOFF_SEC[1])
                backoff[run_id] = (delay, clock() + delay)
                _log(f"{run_id}: follower exited with {code}; next attempt in {delay:.0f}s (see runs/{run_id}/logs/runner.log)")
            else:
                backoff.pop(run_id, None)
        if stopping:
            _log(f"runner epoch {epoch} stopped on request; runs continue and the next runner follows them")
            _record_runner_end(workspace, epoch, "stopped")
            return 0
        busy = False
        run_dirs = sorted((workspace / "runs").glob("*")) if (workspace / "runs").is_dir() else []
        # Requests are taken in the order they were written, across runs.
        pending = sorted((request for run_dir in run_dirs for request in pending_requests(run_dir)), key=_written_order)
        for request in pending:
            if _read_json(request).get("kura_version") != __version__:
                # Left pending for a runner of that version; `kura runner status` names it.
                continue
            busy = True
            if _sibling(request, ".stop.json").exists():
                if claim_request(request, epoch):
                    _record_request_outcome(request, ".not-launched.json", "not_launched", error="stopped by `kura run stop` before it launched")
                continue
            wait = local_slot_wait(workspace) if _request_executor(request) == "docker" else None
            if wait is None:
                said_waits.pop(request, None)
            else:
                # Local training waits its turn; RunPod requests start at once. Said once per reason.
                if said_waits.get(request) != wait:
                    _log(f"{request.parent.parent.name}: {request.name} waits: {wait}")
                    said_waits[request] = wait
                continue
            if claim_request(request, epoch):
                _log(f"{request.parent.parent.name}: claimed {request.name}")
        for run_dir in run_dirs:
            run_id = run_dir.name
            if run_id in children or not run_unfinished(run_dir):
                continue
            busy = True
            if _held(run_dir):
                # A follower that outlived an earlier runner still holds the run.
                continue
            _, not_before = backoff.get(run_id, (0.0, 0.0))
            if clock() < not_before:
                continue
            request = controlling_request(run_dir)
            if request is None:
                continue
            children[run_id] = spawn_child(workspace, run_id, request)
        if not busy and not children:
            _log(f"runner epoch {epoch} has nothing left to control; exiting")
            _record_runner_end(workspace, epoch, "idle")
            return 0
        sleep(poll_sec)


def _request_executor(request: Path | None) -> str | None:
    return _read_json(request).get("executor") if request is not None else None


def _active_local_runs(workspace: Path) -> int:
    """Claimed local Docker launches that are not finished: the slots in use. RunPod runs take none."""
    return sum(
        1 for run_dir in (workspace / "runs").glob("*")
        if _request_executor(controlling_request(run_dir)) == "docker" and run_unfinished(run_dir)
    )


def local_slot_wait(workspace: Path) -> str | None:
    """Why a new local training request waits, or None when a slot is free: every slot is
    taken (runner.local_slots), or workspace.yaml is not valid, which holds every local
    request until it is fixed."""
    from kura.workspace import workspace_config
    from kura.yamlio import YAMLError

    try:
        config = workspace_config(workspace)
    except (OSError, YAMLError, ValueError) as exc:
        return f"workspace.yaml is not valid, so local launches wait until it is fixed ({exc})"
    slots = (config.get("runner") or {}).get("local_slots", 1)
    if _active_local_runs(workspace) >= slots:
        return f"every local training slot is in use (runner.local_slots: {slots})"
    return None


def threading_main() -> bool:
    import threading

    return threading.current_thread() is threading.main_thread()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


# Working ---------------------------------------------------------------------------

def work(workspace: Path, run_id: str, request_name: str, *, sleep: Callable[[float], None] = time.sleep, poll_sec: float = 5.0,
         clock: Callable[[], float] = time.monotonic) -> int:
    """Launch a claimed request or follow its launch, holding the run's controller lock for life."""
    run_dir = workspace / "runs" / run_id
    request = requests_dir(run_dir) / request_name
    try:
        with _run_operation_lock(run_dir, "controller", blocking=False):
            if not os.environ.get("KURA_RUNNER_EPOCH"):
                os.environ["KURA_RUNNER_EPOCH"] = str(_read_json(_sibling(request, ".claim.json")).get("epoch", 0))
            return _work_locked(workspace, run_dir, request, sleep=sleep, poll_sec=poll_sec, clock=clock)
    except _OperationBusy:
        _log(f"{run_id}: another follower holds the run")
        return 0
    except StaleRunnerEpoch as exc:
        _log(f"{run_id}: a newer runner controls this run ({exc}); stopping this follower")
        return 0


def _work_locked(workspace: Path, run_dir: Path, request: Path, *, sleep: Callable[[float], None], poll_sec: float,
                 clock: Callable[[], float]) -> int:
    if _request_executor(request) == "runpod":
        return _work_runpod(workspace, run_dir, request)
    if _request_executor(request) == "render-local":
        return _work_render_local(workspace, run_dir, request)
    if _request_executor(request) == "render-runpod":
        return _work_render_runpod(workspace, run_dir, request)
    return _work_docker(workspace, run_dir, request, sleep=sleep, poll_sec=poll_sec, clock=clock)


def _work_docker(workspace: Path, run_dir: Path, request: Path, *, sleep: Callable[[float], None], poll_sec: float,
                 clock: Callable[[], float]) -> int:
    from kura.executors.common import unresolved_create_intents
    from kura.executors.docker import DOCKER_LAUNCH_LOCK, reconcile_docker, resolve_docker_create_intents

    if request_outcome(request) is not None:
        return 0
    controlled_by = {"request": request.name, "epoch": int(os.environ.get("KURA_RUNNER_EPOCH", "0") or 0)}
    if unresolved_create_intents(run_dir, "docker"):
        # A launch crashed between its intent and its record; discovery settles it.
        with file_lock(run_dir / ".locks" / DOCKER_LAUNCH_LOCK, blocking=False):
            for line in resolve_docker_create_intents(run_dir):
                _log(f"{run_dir.name}: {line}")
    realization = _realization(run_dir, _status(run_dir).get("last_realization"))
    launched = realization is not None and realization.get("controlled_by", {}).get("request") == request.name
    if not launched and _sibling(request, ".stop.json").exists():
        _record_request_outcome(request, ".not-launched.json", "not_launched", error="stopped by `kura run stop` before it launched")
        return 0
    if not launched:
        if not _first_attempt(request):
            # An earlier follower took this request and died before recording any
            # launch: nothing outside the workspace exists, so it is not launched.
            if not any(_read_json(path).get("realization", {}).get("controlled_by", {}).get("request") == request.name
                       for path in (run_dir / "realizations").glob("*.create-intent.json")):
                _record_request_outcome(request, ".not-launched.json", "not_launched",
                                        error=f"the runner stopped before launching; start a new run from its settings with `kura run new --from {run_dir.name} --slug <words>`")
                return 0
        if any(_read_json(path).get("realization", {}).get("controlled_by", {}).get("request") == request.name
               for path in (run_dir / "realizations").glob("*.create-intent.json")):
            # Its intent was settled as a failed launch; nothing runs for this request.
            _record_request_outcome(request, ".launch-failed.json", "launch_failed", error="the container never started; see the run's realizations")
            return 1
        details = _read_json(request)
        from kura.run_commands.launch import launch_run

        _log(f"{run_dir.name}: launching {request.name}")
        code = launch_run(run_dir.name, executor="docker", dry_run=False, image=details.get("image"), controlled_by=controlled_by)
        if code:
            _record_request_outcome(request, ".launch-failed.json", "launch_failed", exit_code=code,
                                    error=f"the launch was refused or failed; see runs/{run_dir.name}/logs/runner.log")
            return 0
    failures = 0
    next_disk_check = clock()
    unmeasured_said: set[str] = set()
    docker_data: dict[str, Path | None] = {}
    while True:
        if _stop_waiting(request):
            _carry_out_stop(run_dir, request)
        try:
            # Automatic observations are recorded only when the container's state changes.
            status = reconcile_docker(run_dir, source="automatic")
            failures = 0
        except (OSError, ValueError) as exc:
            failures += 1
            _log(f"{run_dir.name}: could not observe the container ({exc}); retrying")
            # The run's recorded state stands in: Docker often stops answering exactly when the disk fills,
            # so the watch goes on, and the backoff never outlasts one watch interval.
            status = None
        if status is not None and run_finished(status):
            _log(f"{run_dir.name}: finished as {status.get('state')}")
            _notify_finished(run_dir, request, status)
            return 0
        state = (status if status is not None else _status(run_dir)).get("state")
        if state == "running" and clock() >= next_disk_check:
            next_disk_check = clock() + DISK_WATCH_SEC
            if _disk_watch(workspace, run_dir, request, unmeasured_said, docker_data, docker_answered=status is not None):
                continue  # the stop it asked for is carried out at once
        sleep(poll_sec if status is not None else min(poll_sec * 2 ** min(failures, 6), DISK_WATCH_SEC))


def _disk_watch(workspace: Path, run_dir: Path, request: Path, said: set[str], docker_data: dict[str, Path | None],
                *, docker_answered: bool = True) -> bool:
    """Ask for the run's stop, with the reason, when a store it writes to is below the reserve.

    The stop request holds the reason before `docker stop` runs (run-records ADR, decision 1);
    a stop already asked for keeps its own record. Settings that cannot be read or are not valid
    (workspace.yaml is checked as every command checks it), or a probe that fails, stop nothing:
    the watch tries again at its next check. `said` keeps a store whose backing could not be
    measured, or the same reason it could not check, from being logged at every check. `docker_data`
    keeps where Docker keeps its data, asked once per follower: `docker_data_location` runs
    `docker info`, too slow for every check. It is asked only once Docker has answered
    (`docker_answered`); until then the other stores are watched without it."""
    from kura.executors.docker import docker_data_location
    from kura.run_commands.plan import docker_data_unwatched_text, local_reserve_problem
    from kura.storage import RECLAIM_POINTER
    from kura.workspace import workspace_config
    from kura.yamlio import YAMLError, load_yaml

    if _sibling(request, ".stop.json").exists():
        return False
    try:
        if "root" not in docker_data and docker_answered:
            docker_data["root"], unseen = docker_data_location()
            if docker_data["root"] is None:
                _log(f"{run_dir.name}: {docker_data_unwatched_text(unseen)}")
        config = workspace_config(workspace)
        run = load_yaml(run_dir / "resolved" / "manifest.lock.yaml") or {}
        problem, unmeasured = local_reserve_problem(workspace, run if isinstance(run, dict) else {}, config, docker_data.get("root"))
    except (OSError, ValueError, YAMLError) as exc:
        message = f"{run_dir.name}: the disk watch could not check free space ({exc}); trying again"
        if message not in said:
            said.add(message)
            _log(message)
        return False
    for path in unmeasured:
        if path not in said:
            said.add(path)
            _log(f"{run_dir.name}: the Windows drive behind {path} could not be measured; "
                 "the disk watch judges that store by Linux free space (set storage.host_drive in workspace.yaml)")
    if problem is None:
        return False
    reason = (f"stopped by the disk watch: {problem}. Saves and training states written so far are kept; free space, "
              f"then, if the run kept training state, continue it with "
              f"`kura run resume {run_dir.name} --additional-steps <steps>` (or `--to-step <step>`). {RECLAIM_POINTER}")
    write_stop_request(run_dir, reason=reason)
    _log(f"{run_dir.name}: {reason}")
    return True


# Render followers ---------------------------------------------------------------------

def _work_render_local(workspace: Path, run_dir: Path, request: Path) -> int:
    """Render once against the user's ComfyUI; a render cut short is recorded, never continued."""
    import http.client

    from kura.executors.common import StopRequested, set_stop_check
    from kura.render import launch_render, remove_leftover_stages

    if not _first_attempt(request):
        status = _status(run_dir)
        realization = _realization(run_dir, status.get("last_realization"))
        if status.get("state") == "running":
            # An earlier follower died mid-render: keep its images, remove its staged files.
            _record_render_interrupted(workspace, run_dir, request, status)
        elif realization is None or realization.get("controlled_by", {}).get("request") != request.name:
            _record_request_outcome(request, ".not-launched.json", "not_launched", error="the runner stopped before the render began; launch it again")
        _acknowledge_stop(run_dir, request)
        return 0
    if _sibling(request, ".stop.json").exists():
        _record_request_outcome(request, ".not-launched.json", "not_launched", error="stopped by `kura run stop` before it launched")
        return 0
    controlled_by = {"request": request.name, "epoch": int(os.environ.get("KURA_RUNNER_EPOCH", "0") or 0)}
    set_stop_check(lambda: _sibling(request, ".stop.json").exists())
    try:
        launch_render(workspace, run_dir, executor_name="local", controlled_by=controlled_by)
    except StopRequested:
        _record_request_outcome(request, ".stop-done.json", "stop_done")
        _log(f"{run_dir.name}: render stopped on request")
    except (OSError, ValueError, http.client.HTTPException) as exc:
        _record_request_outcome(request, ".launch-failed.json", "launch_failed", error=str(exc))
        _notify_text(_read_json(request), f"Kura render failed: {run_dir.name}",
                     f"Render {run_dir.name} could not start: {exc}. The run is still compiled; launch it again once ComfyUI is ready.")
        return 0
    finally:
        set_stop_check(None)
        remove_leftover_stages(workspace, run_dir)
    _notify_finished(run_dir, request, _status(run_dir))
    return 0


def _record_render_interrupted(workspace: Path, run_dir: Path, request: Path, status: dict[str, Any], *, executor: str = "local") -> None:
    from kura.render import remove_leftover_stages, write_realization

    at = _now()
    # The realization is the record; status follows it in the same step.
    write_realization(run_dir, status_changes={"state": "interrupted", "ended": at, "exit_code": None, "current_case_id": None}, controlled_by={"request": request.name, "epoch": int(os.environ.get("KURA_RUNNER_EPOCH", "0") or 0)}, executor=executor, generator="comfyui", state="interrupted",
                      completed_case_count=status.get("last_step"), case_count=status.get("total_steps"),
                      error="the runner's follower stopped mid-render; images written so far are kept")
    if executor == "local":
        removed = remove_leftover_stages(workspace, run_dir)
        _log(f"{run_dir.name}: render interrupted; removed {len(removed)} staged file(s)")
    else:
        _log(f"{run_dir.name}: render interrupted")
    _notify_text(_read_json(request), f"Kura render interrupted: {run_dir.name}",
                 f"Render {run_dir.name} stopped mid-way; images written so far are kept. Create a new render run to finish it.")


def _work_render_runpod(workspace: Path, run_dir: Path, request: Path) -> int:
    """Render once on a Pod whose billing the writer confirmed; a render cut short is recorded, its Pod deleted."""
    from kura.executors.common import set_stop_check
    from kura.run_commands.plan import max_lease_seconds
    from kura.run_commands.render_runpod import launch_render_runpod

    details = _read_json(request)
    if not request_confirmed_at(details):
        _record_request_outcome(request, ".launch-failed.json", "launch_failed", error="the request carries no billing confirmation; nothing was created")
        return 0
    if not _first_attempt(request):
        # An earlier follower died: its Pod holds nothing worth keeping, so it goes, and the render is not continued.
        if not _delete_pod(run_dir, why="the render ended"):
            _pod_delete_failed(run_dir, request, details, f"Render {run_dir.name} has ended, but its Pod")
            return 1
        status = _status(run_dir)
        realization = _realization(run_dir, status.get("last_realization"))
        if realization is None or realization.get("controlled_by", {}).get("request") != request.name:
            _record_request_outcome(request, ".not-launched.json", "not_launched", error="the runner stopped before the render began; launch it again")
        elif not run_finished(status):
            _record_render_interrupted(workspace, run_dir, request, status, executor="runpod")
        _acknowledge_stop(run_dir, request)
        return 0
    if _sibling(request, ".stop.json").exists():
        _record_request_outcome(request, ".not-launched.json", "not_launched", error="stopped by `kura run stop` before it launched")
        return 0
    controlled_by = {"request": request.name, "epoch": int(os.environ.get("KURA_RUNNER_EPOCH", "0") or 0),
                     "confirmed_at": request_confirmed_at(details)}
    options = details.get("options") or {}
    set_stop_check(lambda: _sibling(request, ".stop.json").exists())
    try:
        # It notifies on completion and failure itself, on the request's channels or Kura's defaults.
        launch_render_runpod(
            run_dir.name, dry_run=False, image=details.get("remote_image"), notify_channels=details.get("notify"), yes=True,
            max_lease_sec=max_lease_seconds(options.get("max_lease_sec")), controlled_by=controlled_by,
            runpod_config_override=details.get("runpod_config"),
        )
    finally:
        set_stop_check(None)
    # A create cut short leaves an intent; the Pod it may have made is found by name and deleted.
    if not _delete_pod(run_dir, why="the render ended"):
        _pod_delete_failed(run_dir, request, details, f"Render {run_dir.name} has ended, but its Pod")
        return 1
    status = _status(run_dir)
    realization = _realization(run_dir, status.get("last_realization"))
    if realization is None or realization.get("controlled_by", {}).get("request") != request.name:
        _record_request_outcome(request, ".launch-failed.json", "launch_failed", error=f"the render did not start; see runs/{run_dir.name}/logs/runner.log")
    _acknowledge_stop(run_dir, request)
    return 0


def _acknowledge_stop(run_dir: Path, request: Path) -> None:
    """A render that has ended carried out any stop asked of it; `kura run stop` waits for this record."""
    if _stop_waiting(request):
        _record_request_outcome(request, ".stop-done.json", "stop_done")
        _log(f"{run_dir.name}: render stopped on request")


# RunPod followers ---------------------------------------------------------------------


def _settle_unconfirmed_creates(run_dir: Path) -> None:
    """Find by name any Pod a launch cut short may have created, so it can be deleted or followed."""
    from kura.executors.runpod import RUNPOD_LAUNCH_LOCK, resolve_runpod_create_intents, unresolved_create_intents

    if unresolved_create_intents(run_dir, "runpod"):
        with file_lock(run_dir / ".locks" / RUNPOD_LAUNCH_LOCK, blocking=False):
            for line in resolve_runpod_create_intents(run_dir):
                _log(f"{run_dir.name}: {line}")


def _delete_pod(run_dir: Path, *, why: str) -> bool:
    """Delete the run's Pod if one still runs, after settling an unconfirmed create.

    False when RunPod could not be asked; the next follower tries again.
    """
    try:
        _delete_pods_left(run_dir, why=why)
    except (OSError, ValueError) as exc:
        _log(f"{run_dir.name}: could not delete the Pod ({exc}); the next follower tries again")
        return False
    return True


def _delete_pods_left(run_dir: Path, *, why: str) -> None:
    """Settle unconfirmed creates, then delete every Pod the run still has; raises when RunPod could
    not be asked, so nothing counts as deleted while a create is unconfirmed or a delete failed."""
    from kura.executors.runpod import pods_left, stop_runpod

    _settle_unconfirmed_creates(run_dir)
    if pods_left(run_dir, _status(run_dir)):
        stop_runpod(run_dir)
        _log(f"{run_dir.name}: deleted the Pod ({why})")


def _work_runpod(workspace: Path, run_dir: Path, request: Path) -> int:
    """Launch or continue a confirmed RunPod launch; billing was confirmed by the writer.

    One attempt runs in one order: settle unconfirmed creates, carry out a stop request that is
    waiting, then launch or continue (`_continue_runpod` looks at the Pod once before it follows).
    The stop comes before any look at the Pod, so a Pod the stop itself deleted is never recorded as
    one that vanished. Every step, the stop included, runs inside the one `try` that owns the
    refused-key notice, and a step that fails ends the attempt: a stop is carried out only by an
    attempt whose earlier steps succeeded, so never while a create is unconfirmed."""
    from kura.executors.common import StopRequested, set_stop_check, unresolved_create_intents

    details = _read_json(request)
    if not request_confirmed_at(details):
        _record_request_outcome(request, ".launch-failed.json", "launch_failed", error="the request carries no billing confirmation; nothing was created")
        return 0
    set_stop_check(lambda: _sibling(request, ".stop.json").exists())
    launched = stopped_a_step = False
    code: int | None = None
    try:
        try:
            _settle_unconfirmed_creates(run_dir)
            realization = _launched_realization(run_dir, request, _status(run_dir))
            launched = realization is not None
            if realization is None:
                if _sibling(request, ".stop.json").exists():
                    _record_request_outcome(request, ".not-launched.json", "not_launched", error="stopped by `kura run stop` before it launched")
                    _end_unlaunched_wait(run_dir, "interrupted", "stopped by `kura run stop` while it waited for capacity; no Pod was created")
                    return 0
                # No Pod exists for this request (none recorded yet, or its capacity wait goes on), so the confirmed launch continues (run-records ADR).
                code = _remote(run_dir, request, details, reattach=False)
            elif not _stop_waiting(request):
                code = _continue_runpod(run_dir, request, details, realization)
        except StopRequested:
            stopped_a_step = True
        if stopped_a_step or _stop_waiting(request):
            # A stop asked before this attempt, or one that ended a step inside the launch (a wait, a hold).
            _stop_runpod_on_request(run_dir, request)
            return 0
    except (OSError, ValueError) as exc:
        _log(f"{run_dir.name}: {exc}")
        code = 1
        from kura.executors.runpod import runpod_key_refused

        # A Pod may exist (one is recorded, or a create is unconfirmed) and the runner cannot ask about it.
        if (launched or unresolved_create_intents(run_dir, "runpod")) and runpod_key_refused(exc):
            # Retried uncounted; this one notice names the cause, not a failed collection. An
            # unconfirmed create keeps its failure code, which waits for the lookup by name.
            _key_refused(run_dir, request, details)
            code = None if launched else 1
        if stopped_a_step or _stop_waiting(request):
            # The stop is tried again by the next attempt, after the runner's backoff, not every poll.
            return 1
    finally:
        set_stop_check(None)
    return _settle_runpod_attempt(run_dir, request, details, code)


def _stop_waiting(request: Path) -> bool:
    """A stop request for this launch that no follower has carried out yet."""
    return _sibling(request, ".stop.json").exists() and not _sibling(request, ".stop-done.json").exists()


def _launched_realization(run_dir: Path, request: Path, status: dict[str, Any]) -> dict[str, Any] | None:
    """The realization this RunPod request's launch recorded, or None while it has not launched: no
    launch recorded yet, or the run is still in its capacity wait (`in_capacity_wait`), where no Pod
    exists and the confirmed launch continues the wait (run-records ADR, decision 3)."""
    from kura.executors.common import in_capacity_wait

    realization = _realization(run_dir, status.get("last_realization"))
    if realization is None or (realization.get("controlled_by") or {}).get("request") != request.name or in_capacity_wait(status):
        return None
    return realization


def _remote(run_dir: Path, request: Path, details: dict[str, Any], *, reattach: bool) -> int:
    from kura.run_commands.launch import _run_remote_locked
    from kura.run_commands.plan import max_lease_seconds

    options = dict(details.get("options") or {})
    options["max_lease"] = max_lease_seconds(options.get("max_lease"))
    controlled_by = {"request": request.name, "epoch": int(os.environ.get("KURA_RUNNER_EPOCH", "0") or 0),
                     "confirmed_at": request_confirmed_at(details)}
    return _run_remote_locked(
        run_dir.name, yes=True, reattach=reattach, controlled_by=controlled_by,
        runpod_config_override=details.get("runpod_config"), **options,
    )


def _continue_runpod(run_dir: Path, request: Path, details: dict[str, Any], realization: dict[str, Any]) -> int | None:
    """Pick up a launch an earlier follower started, from its records."""
    from kura.executors.common import end_run, remote_job_started
    from kura.executors.runpod import pod_may_exist, reconcile_runpod
    from kura.run_commands.runpod_ssh import remote_job_pid

    status = _status(run_dir)
    realization_id = str(realization.get("id"))
    if run_finished(status):
        return _delete_finished_runs_pod(run_dir, request, details, status)
    if not pod_may_exist(status):
        # The Pod is gone or was never created; nothing is left to follow.
        end_run(run_dir, "interrupted", reason="the follower found the Pod gone or never created")
        return 0
    # What to do with the Pod is decided here, once, before anything asks the Pod itself: a Pod
    # RunPod reports gone is recorded, so it is not followed, asked for its job, or retried, and one
    # RunPod no longer runs ends the run as recorded.
    current = reconcile_runpod(run_dir, source="explicit")
    if current.get("pod_missing_at"):
        status = end_run(run_dir, "interrupted", reason="the Pod no longer exists; outputs not collected before it went are gone")
        _notify_finished(run_dir, request, status, detail="Its Pod no longer exists; outputs not collected before it went are gone.")
        return 0
    if run_finished(current):
        return _delete_finished_runs_pod(run_dir, request, details, current)
    if remote_job_started(run_dir, realization_id):
        return _remote(run_dir, request, details, reattach=True)
    intent = _read_json(run_dir / "realizations" / f"{realization_id}.remote-job-intent.json")
    if intent:
        pid = remote_job_pid(run_dir, str(intent.get("pid_path")))  # raises when the Pod cannot be asked
        if pid is not None:
            atomic_write_json(run_dir / "realizations" / f"{realization_id}.remote-job.json", record("remote_job", {
                "realization_id": realization_id, "started_at": _now(), "pid": pid, "pid_path": intent.get("pid_path"),
                "intent": f"{realization_id}.remote-job-intent.json", "recovered": True,
            }))
            return _remote(run_dir, request, details, reattach=True)
    # The job never started, so nothing on the Pod can be collected (run-records ADR).
    return _delete_unstarted_pod(run_dir, request, details)


def _delete_finished_runs_pod(run_dir: Path, request: Path, details: dict[str, Any], status: dict[str, Any]) -> int | None:
    """Delete the Pods a finished run left; None when the delete failed and is retried uncounted.

    Collected or never started: either way nothing on the Pod is still needed, so a failed
    delete never rewrites how the run ended."""
    if not _pod_left_running(run_dir, status):
        return 0
    if _delete_pod(run_dir, why="the finished run left it running"):
        return 0
    return _pod_delete_failed(run_dir, request, details, f"Run {run_dir.name} has finished, but its Pod")


# Every follower reads the secrets files when it starts, so the next try uses a key set since.
_KEY_HINT = ("If RunPod refuses the key, set a working one with `kura secrets set RUNPOD_API_KEY` in your own "
             "terminal; the runner's next try reads it.")


def _notify_once(request: Path, suffix: str, kind: str, send: Callable[[], None]) -> None:
    """Send a notice unless the marker beside the request says it was sent, then write the marker.

    Sent first: a marker that cannot be written (a full disk) means the notice may come again,
    never that it is lost. An older Kura's counter in the same file means "sent" too."""
    marker = _sibling(request, suffix)
    if marker.exists():
        return
    send()
    try:
        atomic_write_json(marker, record(kind, {"at": _now()}))
    except OSError as exc:
        _log(f"{request.parent.parent.name}: could not record that a notice was sent ({exc})")


def _retry_uncounted(request: Path, details: dict[str, Any], suffix: str, kind: str, subject: str, body: str) -> None:
    """Notify on the first failed try of a step the runner retries with its backoff until it succeeds
    or the Pod is gone; None tells the runner to retry it. Nothing hands a RunPod run to a person
    (runpod-unattended-completion ADR)."""
    _notify_once(request, suffix, kind, lambda: _notify_text(details, subject, body))
    return None


def _pod_delete_failed(run_dir: Path, request: Path, details: dict[str, Any], what: str) -> None:
    """A failed delete of a Pod nothing on which is needed; the delete accepts "already gone", so retrying it is safe."""
    return _retry_uncounted(
        request, details, ".delete-failures.json", "pod_delete_failures", f"Kura run's Pod could not be deleted: {run_dir.name}",
        f"{what} could not be deleted yet, so it may still be billing. The runner keeps trying; "
        f"runs/{run_dir.name}/logs/runner.log says why it failed. {_KEY_HINT} You can also delete the Pod in the RunPod console.")


def _collection_failed(run_dir: Path, request: Path, details: dict[str, Any]) -> None:
    """A failed collection of a job that has exited; the Pod's lease bounds the retries."""
    run_id = run_dir.name
    return _retry_uncounted(
        request, details, ".collection-failures.json", "collection_failures", f"Kura run's outputs could not be collected yet: {run_id}",
        f"Run {run_id}'s job has exited, but its outputs could not be collected yet; runs/{run_id}/logs/runner.log says why. "
        "The runner keeps trying while the Pod exists, and the Pod deletes itself, with anything not collected, at its "
        f"unattended wait or lease (`kura run lease {run_id} <duration>` extends it). {_KEY_HINT} "
        f"You can also collect by hand with `kura run download {run_id} --force`.")


def _key_refused(run_dir: Path, request: Path, details: dict[str, Any]) -> None:
    """RunPod refused the runner's key, so it cannot learn whether the Pod still runs or is gone."""
    run_id = run_dir.name
    return _retry_uncounted(
        request, details, ".key-refusals.json", "runpod_key_refusals", f"Kura run's RunPod key is refused: {run_id}",
        f"RunPod refused the RUNPOD_API_KEY in your secrets files (or it is not set), so the runner cannot follow or "
        f"collect run {run_id}; runs/{run_id}/logs/runner.log says why. The runner keeps trying. The Pod still deletes "
        "itself, with anything not collected, at its unattended wait or lease. Set a working key with "
        "`kura secrets set RUNPOD_API_KEY` in your own terminal; the runner's next try reads it and continues the run.")


def _delete_unstarted_pod(run_dir: Path, request: Path, details: dict[str, Any]) -> int | None:
    """Delete a Pod whose job never started; None when the delete failed and is retried uncounted."""
    from kura.executors.common import end_run

    if not _delete_pod(run_dir, why="its job never started"):
        return _pod_delete_failed(run_dir, request, details, f"Run {run_dir.name} never started its job, and its Pod")
    status = end_run(run_dir, "interrupted", reason="the Pod's job never started, so the follower deleted the Pod")
    _notify_finished(run_dir, request, status, detail=(
        "Its Pod was deleted because its job never started; nothing was lost. "
        f"Start it again as a new run with `kura run new --from {run_dir.name} --slug <words>`."))
    return 0


def _settle_runpod_attempt(run_dir: Path, request: Path, details: dict[str, Any], code: int | None) -> int:
    """What a finished attempt leaves for the runner: 0 when the request needs no more followers, 1 to retry
    with the runner's backoff.

    A launch that recorded no Pod for this request failed at once, as on Docker: no Pod exists, so
    nothing is billed or lost (one cut short after its create intent waits for the lookup by name).
    Anything else is retried, uncounted, until the run is finished and its Pods are gone: a failure
    while the job runs, a failed delete, and a failed collection of a job that exited, which
    notifies once. A Pod that is gone ends the run in `_continue_runpod`.
    """
    from kura.executors.common import unresolved_create_intents

    status = _status(run_dir)
    launched = _launched_realization(run_dir, request, status) is not None
    if not launched and code:
        if unresolved_create_intents(run_dir, "runpod"):
            return 1
        _record_request_outcome(request, ".launch-failed.json", "launch_failed", exit_code=code,
                                error=f"the launch failed before it recorded a Pod; see runs/{run_dir.name}/logs/runner.log")
        _end_unlaunched_wait(run_dir, "launch_failed", "the continued capacity wait failed before it created a Pod")
        return 0
    if run_finished(status):
        _notify_if_pod_run_finished(run_dir, request, status)
        return 1 if _pod_left_running(run_dir, status) else 0
    if code and isinstance(status.get("remote_exit_code"), int):
        _collection_failed(run_dir, request, details)
    return 1


def _end_unlaunched_wait(run_dir: Path, state: str, reason: str) -> None:
    """End the capacity wait a request settled without a launch leaves behind; nothing else would, and
    status would keep saying the run waits for a GPU no follower looks for."""
    from kura.executors.common import end_run, in_capacity_wait

    if in_capacity_wait(_status(run_dir)):
        end_run(run_dir, state, reason=reason)


def _stop_runpod_on_request(run_dir: Path, request: Path) -> None:
    """Delete the Pods a `kura run stop` asked for and record the stop as carried out; raises when a
    delete or a lookup failed, so the attempt's one failure handler sees it and the stop is retried."""
    _delete_pods_left(run_dir, why="`kura run stop`")
    _record_request_outcome(request, ".stop-done.json", "stop_done")
    _log(f"{run_dir.name}: stopped on request")
    _notify_if_pod_run_finished(run_dir, request, _status(run_dir))


def _notify_if_pod_run_finished(run_dir: Path, request: Path, status: dict[str, Any]) -> None:
    """Notify a finished RunPod run whose launch created a Pod. A launch that created none ends
    `launch_failed` without a notice, as on Docker; `_notify_finished` sends any one run's notice once."""
    realization = _launched_realization(run_dir, request, status)
    if run_finished(status) and realization is not None and isinstance(realization.get("pod"), dict):
        _notify_finished(run_dir, request, status)


def _notify_channels(details: dict[str, Any]) -> Any:
    """The one channel rule for every runner notice: the request's channels, else Kura's defaults
    (`KURA_NOTIFY`, else the channels this host can use). `kura run execute` names none, so a training
    run notifies where the README says a finish notice goes."""
    return details.get("notify") or (details.get("options") or {}).get("notify_channels") or None


def _notify_text(details: dict[str, Any], subject: str, body: str) -> None:
    """Notify on `_notify_channels`; a notification never fails the run."""
    channels = _notify_channels(details)
    from kura.notifications import notify

    try:
        notify(channels, subject=subject, body=body, priority="4")
    except Exception as exc:  # a notification never fails the run
        _log(f"notification failed: {exc}")


def _carry_out_stop(run_dir: Path, request: Path) -> None:
    """Stop the run's container the way `kura run stop` does, and record that the request was carried out."""
    from kura.executors.docker import stop_docker

    try:
        # A stop the disk watch asked for carries its reason into the stop record.
        stop_docker(run_dir, reason=_read_json(_sibling(request, ".stop.json")).get("reason"))
    except (OSError, ValueError) as exc:
        _log(f"{run_dir.name}: could not stop the container ({exc}); trying again")
        return
    _record_request_outcome(request, ".stop-done.json", "stop_done")
    _log(f"{run_dir.name}: stopped on request")


def _notify_finished(run_dir: Path, request: Path, status: dict[str, Any], *, detail: str | None = None) -> None:
    """Notify once that a run finished, on `_notify_channels`: the one owner for Docker and RunPod
    training and local renders. A marker beside the request keeps every later follower quiet."""
    channels = _notify_channels(_read_json(request))
    from kura.notifications import notify

    state = status.get("state")
    # Docker and RunPod training both notify here; a RunPod render notifies from its own launch,
    # so only a local render reaches here as a render.
    noun = "render" if _request_executor(request) == "render-local" else "run"
    why = f" It was {status['stop_reason']}." if status.get("stop_reason") else ""
    problem = f" {status['publication_error']}." if status.get("publication_error") else ""
    body = f"{noun.capitalize()} {run_dir.name} finished as {state}.{why}{problem}" + (f" {detail}" if detail else "")

    def send() -> None:
        try:
            notify(channels, subject=f"Kura {noun} {state}: {run_dir.name}", body=body, priority="3")
        except Exception as exc:  # a notification never fails the run
            _log(f"{run_dir.name}: notification failed: {exc}")

    _notify_once(request, ".finished-notified.json", "finished_notified", send)


# Following from a command -----------------------------------------------------------

EXIT_FOR_STATE = EXIT_CODE_FOR_STATE


# A followed run's progress line is printed at most this often, and when its state changes.
PROGRESS_EVERY_SEC = 30
# How much of the log a run that did not complete shows when following ends.
FAILED_LOG_LINES = 40
# Following a training run returns for attention when its steps take this many times the median
# pace of its early steps for this long. Step 1 (loading, compiling) is left out of that pace.
SLOWDOWN_FACTOR = 5
SLOWDOWN_SEC = 5 * 60
EARLY_STEPS = range(2, 12)
# The executors of training runs; a render is followed without the attention checks.
TRAINING_EXECUTORS = ("docker", "runpod")


def _slowdown(run_dir: Path, status: dict[str, Any], early: dict[str, float]) -> tuple[float, float] | None:
    """(this step's seconds, the early median) when a running run's steps take SLOWDOWN_FACTOR
    times the pace its trainer printed for EARLY_STEPS (read once from its log into `early`)."""
    step, pace = status.get("last_step"), status.get("seconds_per_iter")
    if status.get("state") != "running" or not isinstance(step, int) or step < EARLY_STEPS.stop \
            or not isinstance(pace, (int, float)) or pace <= 0:
        return None
    if "base" not in early:
        base = early_step_pace(run_dir, EARLY_STEPS)
        if base is None:
            return None
        early["base"] = base
    return (float(pace), early["base"]) if pace >= SLOWDOWN_FACTOR * early["base"] else None


def _return_for_attention(run_dir: Path, reason: str, out: Any) -> int:
    print(
        f"needs attention: {reason}. The run keeps going; following stops here so you can decide: "
        f"`kura run stop {run_dir.name}` stops it, `kura run execute {run_dir.name}` follows it again.",
        file=out,
    )
    return ATTENTION_EXIT_CODE


def follow(workspace: Path, run_dir: Path, request: Path, *, poll_sec: float = 2.0, sleep: Callable[[float], None] = time.sleep,
           out: Any = None, ensure: Callable[..., bool] = ensure_runner, clock: Callable[[], float] = time.monotonic,
           started_at: datetime | None = None) -> int:
    """Follow a runner-controlled run read-only until it is finished; return its exit code.

    Finished means the run's status is finished and no follower still holds the
    run, so the post-run steps of the same reconcile are done too. The trainer's
    own output stays in logs/stdout.log; following prints a progress line, and
    the end of the log when the run did not complete.

    A training run that goes quiet for the quiet-run time of what this follower
    watched (from `started_at`, now by default), or whose steps take
    SLOWDOWN_FACTOR times its early pace for SLOWDOWN_SEC, ends following with
    ATTENTION_EXIT_CODE and leaves the run as it is: an agent host that wakes
    only when a command returns then gets to decide.
    """
    out = out or sys.stderr
    started_at = started_at or datetime.now().astimezone()
    training = _request_executor(request) in TRAINING_EXECUTORS
    early: dict[str, float] = {}
    slow_since: float | None = None
    restarts = 0
    said_wait: str | None = None
    quiet_said = False
    said_state: Any = None
    said_line: str | None = None
    said_at = float("-inf")
    # The log keeps earlier attempts; only what this attempt adds is shown if it fails.
    log_start_line = _log_line_count(run_dir / "logs" / "stdout.log")
    # The follower's own messages (capacity wait, transfer, download, stop) are part of what the user sees.
    runner_log = run_dir / "logs" / "runner.log"
    runner_offset = runner_log.stat().st_size if runner_log.exists() else 0
    while True:
        outcome = request_outcome(request)
        if outcome is not None:
            print(f"the runner did not launch this run: {outcome.get('error') or outcome.get('kind')}", file=out)
            return 1
        runner_offset = _stream_log(runner_log, runner_offset)
        local_pending = _request_executor(request) == "docker" and request in pending_requests(run_dir)
        wait = local_slot_wait(workspace) if local_pending and runner_alive(workspace) else None
        if wait is not None and wait != said_wait:
            print(f"waiting to launch: {wait}", file=out)
        said_wait = wait
        status = _status(run_dir)
        # Said once per quiet spell; progress resets it. A training run returns for attention instead, below.
        quiet = quiet_run_notice(run_quiet_since(run_dir, status, not_before=started_at if training else None))
        if quiet and not quiet_said and not training:
            print(quiet, file=out)
        quiet_said = quiet is not None
        if status.get("state") != said_state or clock() - said_at >= PROGRESS_EVERY_SEC:
            from kura.monitor import collect_run_summary, progress_line

            line = progress_line(collect_run_summary(workspace, run_dir.name, loss_tail=1))
            if line != said_line:
                print(line, file=out)
                said_line = line
            said_state, said_at = status.get("state"), clock()
        if training and quiet:
            print(quiet, file=out)
            return _return_for_attention(run_dir, f"no new output for {QUIET_RUN_NOTICE_SEC // 60} minutes or more", out)
        slow = _slowdown(run_dir, status, early) if training else None
        slow_since = (slow_since if slow_since is not None else clock()) if slow else None
        if slow and clock() - slow_since >= SLOWDOWN_SEC:
            pace, base = slow
            return _return_for_attention(run_dir, (
                f"steps take {pace:.2f} s per step, {pace / base:.1f} times the {base:.2f} s of steps "
                f"{EARLY_STEPS.start}-{EARLY_STEPS.stop - 1}, for {SLOWDOWN_SEC // 60} minutes "
                "(another process may be using the GPU, or its memory may be spilling)"
            ), out)
        realization = _realization(run_dir, status.get("last_realization"))
        launched = realization is not None and realization.get("controlled_by", {}).get("request") == request.name
        if launched and run_finished(status) and not _held(run_dir):
            state = str(status.get("state"))
            if state != "completed":
                _print_log_end(run_dir, out, after_line=log_start_line)
            if status.get("stop_reason"):
                print(f"the run was {status['stop_reason']}", file=out)
            return EXIT_FOR_STATE.get(state, 2)
        if not runner_alive(workspace) and (not launched or not run_finished(status)):
            if stopped_on_purpose(workspace):
                print("the runner was stopped on purpose; the run waits until `kura runner start`", file=out)
                return 2
            if restarts >= 2:
                print("the runner stopped twice while this run was unfinished; see .kura/runner/runner.log, then run `kura run execute` again", file=out)
                return 2
            restarts += 1
            print("the runner is not running; starting it again", file=out)
            if ensure(workspace):
                await_runner(workspace, sleep=sleep)
        sleep(poll_sec)


def _log_line_count(path: Path) -> int:
    from kura.log_tail import line_count

    try:
        return line_count(path)
    except OSError:
        return 0


def _print_log_end(run_dir: Path, out: Any, *, after_line: int) -> None:
    from kura.log_tail import tail

    log_path = run_dir / "logs" / "stdout.log"
    try:
        lines, first, total, _ = tail(log_path, max_lines=FAILED_LOG_LINES)
    except OSError:
        return
    skip = max(0, after_line + 1 - first)
    lines, first = lines[skip:], first + skip
    if lines:
        print(f"last lines of runs/{run_dir.name}/logs/stdout.log ({first}-{total} of {total}):", file=out)
        print("\n".join(lines), file=out)


def await_claim(workspace: Path, run_dir: Path, request: Path, *, timeout_sec: float = 30.0, poll_sec: float = 0.5,
                sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic) -> bool:
    """Watch until a runner claims the request, starting one again if the lock is released first."""
    deadline = clock() + timeout_sec
    restarted = False
    while clock() < deadline:
        if _sibling(request, ".claim.json").exists():
            return True
        wait = local_slot_wait(workspace) if _request_executor(request) == "docker" and runner_alive(workspace) else None
        if wait is not None:
            print(f"the request waits to launch: {wait}", file=sys.stderr)
            return True
        if not runner_alive(workspace) and not restarted:
            restarted = True
            ensure_runner(workspace, launching=True)
        sleep(poll_sec)
    return _sibling(request, ".claim.json").exists()


def _held(run_dir: Path) -> bool:
    try:
        with _run_operation_lock(run_dir, "controller", blocking=False):
            return False
    except _OperationBusy:
        return True


def _stream_log(path: Path, offset: int) -> int:
    try:
        size = path.stat().st_size
    except OSError:
        return offset
    if size < offset:
        offset = 0
    if size == offset:
        return offset
    with path.open("rb") as handle:
        handle.seek(offset)
        data = handle.read(size - offset)
    # The run's log goes to stderr, so stdout keeps only the result.
    sys.stderr.write(data.decode("utf-8", errors="replace"))
    sys.stderr.flush()
    return size
