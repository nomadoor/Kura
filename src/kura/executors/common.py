"""Shared executor helpers and state materialization."""

from __future__ import annotations

import contextlib
import copy
import json
import os
import re
import shlex
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

from kura.secrets import is_secret_name, redact as _redact_secrets, redact_text as _redact_secret_text
from kura.yamlio import YAMLError, load_yaml
from kura.fsio import FileLockBusy, append_line_durably, atomic_write_json, file_lock
from kura.records import names_realization, realization_reference, record, without_record_fields
from kura.run_envelope import final_step, resume_intent
from kura.training_artifacts import is_training_state_output, logical_step, read_resume_lock, resume_steps


CONTAINER_WORKSPACE = "/workspace"


LOW_AVAILABLE_MEMORY_BYTES = 4 * 1024**3


# Every state a run's status can hold; each set below is a decision over these.
RUN_STATES = frozenset({
    "draft", "compiled", "queued", "staged", "launching", "running", "publishing",
    "completed", "failed", "interrupted", "unknown", "launch_failed", "recovery_required",
    "stopped",  # written by older Kura versions only
})


def in_capacity_wait(status: dict[str, Any]) -> bool:
    """Whether the run is waiting for RunPod capacity: its confirmed launch has created no Pod and
    goes on waiting, also after the follower that waited stopped (the runner continues the wait)."""
    return status.get("state") == "queued" and isinstance(status.get("capacity_wait"), dict)


def can_start(status: dict[str, Any]) -> bool:
    """Whether a launch may stage and start this run: a run starts once, from `compiled`, or
    continues its own capacity wait (`in_capacity_wait`)."""
    return status.get("state") == "compiled" or in_capacity_wait(status)


def start_refusal(run_id: str, status: dict[str, Any], *, action: str) -> str:
    """Why `can_start` refused this run; an ended run starts again only as a new run from its settings."""
    state = status.get("state")
    if state in TERMINAL_STATES and state != "recovery_required":
        message = (
            f"run {run_id} ended {state}, and a run starts only once; start a new run from its settings "
            f"with `kura run new --from {run_id} --slug <words>`"
        )
        if state == "unknown":
            # An exited RunPod Pod reads as unknown while it still exists and bills for its disk.
            message += (
                f"; its Pod or container may still exist, so first refresh it with `kura run reconcile {run_id}` "
                f"or end it with `kura run stop {run_id}`"
            )
        return message
    return f"run must be compiled before {action}"

# Finished runs whose artifacts `kura cleanup` may offer; unknown and recovery_required wait for a person.
CLEANUP_ELIGIBLE_STATES = frozenset({"completed", "failed", "interrupted", "launch_failed"})

# Runs that ended without success, counted together in run listings.
UNSUCCESSFUL_STATES = frozenset({"failed", "launch_failed", "interrupted"})

# The exit code a command reports for a run that ended in this state; any other state reports 2.
EXIT_CODE_FOR_STATE = {"completed": 0, "failed": 1, "launch_failed": 1, "interrupted": 130}
# The exit code `kura run execute` reports when it stops following a training run that needs a
# look (quiet, or suddenly much slower); the run itself keeps going.
ATTENTION_EXIT_CODE = 3


OBSERVABLE_STATES = frozenset({"running"})


def request_confirmed_at(details: dict[str, Any]) -> str | None:
    """When the confirmation of a launch request, or of the realization it started, was taken. A
    request an older Kura wrote recorded only a RunPod billing confirmation, as
    `billing_confirmed_at`, beside a `confirmed: true` that meant nothing."""
    value = details.get("confirmed_at") or details.get("billing_confirmed_at")
    return value if isinstance(value, str) and value else None


def confirm_launch(question: str, *, yes: bool, refusal: str, cancelled: str, show: Callable[[], Any] = lambda: None) -> Any:
    """The one confirmation a launch takes before Kura writes its request, for a training run and
    a render, locally and on RunPod: `y` at a terminal, or `yes` (`--yes`), which is given only
    after the user approved the plan. Without a terminal and without `yes` it refuses before `show` runs. `show`
    prints what is confirmed (a RunPod launch's price); its result is returned. A refusal or a
    cancellation raises ValueError with the text given."""
    if not sys.stdin.isatty() and not yes:
        raise ValueError(refusal)
    shown = show()
    if yes:
        return shown
    print(f"{question} [y/N] ", end="", file=sys.stderr, flush=True)
    try:
        response = sys.stdin.readline()
    except KeyboardInterrupt as exc:
        raise ValueError(cancelled) from exc
    if response.strip().lower() != "y":
        raise ValueError(cancelled)
    return shown


# A RunPod Pod deletes itself this long after it starts unless the launch sets another maximum lease.
DEFAULT_MAX_LEASE_SEC = 12 * 3600


# A run that shows no progress this long is worth a look; status, the follower, and the monitor all say so at this age.
QUIET_RUN_NOTICE_SEC = 15 * 60


def run_quiet_since(run_dir: Path, status: dict[str, Any], *, not_before: datetime | None = None) -> datetime | None:
    """When a running run last showed progress; None unless it is running.

    Progress is new output in its log or metrics, the launch of its current
    realization (a relaunch starts with the previous log still in place), or a
    launch phase it records (a RunPod upload). A status write is not progress:
    the RunPod controller rewrites status on every sync, and appends only new
    remote output to the local log. A reader that counts only what it has
    watched, as a follower that started later does, passes `not_before`.
    """
    if status.get("state") not in OBSERVABLE_STATES:
        return None
    paths = [run_dir / "logs" / "stdout.log", run_dir / "metrics" / "metrics.jsonl"]
    reference = status.get("last_realization")
    if isinstance(reference, str) and reference:
        realization = run_dir / reference
        paths += [realization, realization.with_name(f"{realization.stem}.phases.jsonl")]
    times = [not_before.timestamp()] if not_before is not None else []
    for path in paths:
        try:
            times.append(path.stat().st_mtime)
        except OSError:
            continue
    return datetime.fromtimestamp(max(times)).astimezone() if times else None


def quiet_run_notice(since: datetime | None) -> str | None:
    """What to tell a reader about a run that has shown no progress for long enough to matter."""
    if since is None:
        return None
    minutes = int((datetime.now().astimezone() - since).total_seconds() // 60)
    if minutes * 60 < QUIET_RUN_NOTICE_SEC:
        return None
    return (f"no new output for {minutes} minutes: the run may be hung, or in a long step that prints nothing. "
            "Read the end of logs/stdout.log; `kura run stop` stops it if it is stuck.")


# Nothing more happens to a run in these on its own; an observation or a stop never overwrites them.
TERMINAL_STATES = frozenset({"completed", "failed", "stopped", "interrupted", "unknown", "launch_failed", "recovery_required"})


AI_TOOLKIT_PROGRESS_RE = re.compile(r"(?P<step>\d+)\s*/\s*(?P<total>\d+).*?loss:\s*(?P<loss>[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?)", re.IGNORECASE)


MUSUBI_PROGRESS_RE = re.compile(r"steps:\s+\d+%\|.*?\|\s*(?P<step>\d+)\s*/\s*(?P<total>\d+).*?avr_loss=", re.IGNORECASE)


ITERATION_SPEED_RE = re.compile(r"(?P<value>[+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*(?P<unit>s/it|it/s)\b", re.IGNORECASE)


class _OperationBusy(FileLockBusy):
    """A normal controller-side scheduling collision."""


@contextlib.contextmanager
def _run_operation_lock(run_dir: Path, name: str, *, blocking: bool = True):
    """Serialize controller-side mutations without creating another truth store."""

    lock_dir = run_dir / ".locks"
    lock_dir.mkdir(exist_ok=True)
    with contextlib.ExitStack() as stack:
        try:
            stack.enter_context(file_lock(lock_dir / f"{name}.lock", blocking=blocking))
        except FileLockBusy as exc:
            raise _OperationBusy(f"another {name} operation is already active for run {run_dir.name}") from exc
        yield


def _now() -> str:
    return datetime.now().astimezone().isoformat()


def host_time(value: Any) -> str | None:
    """A time another clock reported (Docker, a Pod), in the host's zone as Kura writes its own;
    None when the value is not such a time. Accepts `Z` and fractions finer than microseconds."""
    if not isinstance(value, str):
        return None
    match = re.fullmatch(r"(.*T\d\d:\d\d:\d\d)(\.\d+)?(Z|[+-]\d\d:\d\d)", value.strip())
    if match is None:
        return None
    zone = "+00:00" if match.group(3) == "Z" else match.group(3)
    try:
        return datetime.fromisoformat(f"{match.group(1)}{(match.group(2) or '')[:7]}{zone}").astimezone().isoformat()
    except (ValueError, OverflowError):
        return None


def _realization_id() -> str:
    return datetime.now().astimezone().strftime("%Y%m%d-%H%M%S-%f")


class StopRequested(KeyboardInterrupt):
    """A stop request reached a runner follower; handled like Ctrl-C at a safe point."""


_stop_check: Callable[[], bool] | None = None


def set_stop_check(check: Callable[[], bool] | None) -> None:
    """Let a runner follower see its run's stop request at the safe points below."""
    global _stop_check
    _stop_check = check


def check_stop() -> None:
    """Raise StopRequested if a stop was requested; called only between steps, never mid-create."""
    if _stop_check is not None and _stop_check():
        raise StopRequested()


def sleep_checking_stop(seconds: float, *, step: float = 2.0) -> None:
    """Sleep, looking for a stop request every `step` seconds."""
    import time

    if _stop_check is None:
        time.sleep(seconds)
        return
    deadline = time.monotonic() + max(seconds, 0)
    while True:
        check_stop()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(min(step, remaining))


# A launch writes `<realization id>.create-intent.json` before it creates a Pod
# or a container, so a crash between the two leaves something to discover.
CREATE_INTENT_SUFFIX = ".create-intent.json"
# A capacity wait appends its rounds to `<realization id>.capacity-wait.jsonl`.
CAPACITY_WAIT_SUFFIX = ".capacity-wait.jsonl"


def unresolved_create_intents(run_dir: Path, executor: str | None = None) -> list[Path]:
    """Create intents whose outcome is not settled: Pods or containers that may exist unrecorded.

    Decided from the records, never from the state status shows. An intent is
    unsettled while it has no realization, or while it is the newest launch
    and status does not name its realization: a launch that stopped between
    writing the realization and updating status (in whatever state status was
    left, `launching` or a capacity wait's `queued`). That intent is settled
    from the realization without looking for anything again. An older launch's
    realization is settled for good; status moved on to a newer launch.
    """
    directory = run_dir / "realizations"
    if not directory.is_dir():
        return []
    try:
        status = _load_status(run_dir)
    except (OSError, json.JSONDecodeError):
        status = {}
    newest = latest_launch_id(directory)
    intents = []
    for path in sorted(directory.glob(f"*{CREATE_INTENT_SUFFIX}")):
        realization_id = path.name[: -len(CREATE_INTENT_SUFFIX)]
        if not (directory / f"{realization_id}.json").exists() or (
            realization_id == newest and not names_realization(status.get("last_realization"), realization_id)
        ):
            intents.append(path)
    return intents if executor is None else [path for path in intents if create_intent_executor(path) == executor]


def point_status_at_launch(latest: dict[str, Any], realization_id: str, realization: dict[str, Any]) -> None:
    """Point status at the realization a launch recorded, on every executor: what a launch that
    started or failed writes, and what settling a launch that stopped before status followed it
    writes. Status says only what the realization says, so it agrees with its projection."""
    container = realization.get("container") if isinstance(realization.get("container"), dict) else {}
    pod = realization.get("pod") if isinstance(realization.get("pod"), dict) else {}
    # An earlier launch's container, Pod, stop, progress, exit and collection are not this one's.
    # How an earlier Pod stopped, kept, would make this launch's Pod look stopped to every billing check.
    # Dropping an earlier pod_id forgets no billing Pod: a run launches again only once that launch
    # settled (launches refuse an unresolved create intent or an unstopped recovered Pod).
    for key in PER_LAUNCH_STATUS_FIELDS:
        latest.pop(key, None)
    latest.update({
        "state": realization.get("state"), "last_realization": realization_reference(realization_id),
        "started": realization.get("launched_at"), "ended": realization.get("attempted_at"), "exit_code": None,
        # A RunPod realization names no host; the run runs on its Pod.
        "host": "runpod" if realization.get("executor") == "runpod" else realization.get("host"),
    })
    if container.get("id"):
        latest.update({"container_id": container["id"], "container_name": container.get("name")})
    if pod.get("id"):
        latest["pod_id"] = pod["id"]
    if "ai_toolkit_models" in realization:
        latest["ai_toolkit_models"] = realization["ai_toolkit_models"]
    # The launch ended any capacity wait, unless it recorded that the wait goes on (a create cut short
    # in the wait that made no Pod).
    if realization.get("state") != "queued":
        latest.pop("capacity_wait", None)


def settle_status_from_realization(run_dir: Path, realization_path: Path) -> dict[str, Any]:
    """Bring status up to a realization a launch wrote just before it stopped."""
    realization = json.loads(realization_path.read_text(encoding="utf-8"))
    return _mutate_run_status(run_dir, lambda latest: point_status_at_launch(latest, realization_path.stem, realization))


def create_intent_executor(path: Path) -> str:
    """The executor a create intent belongs to; intents from before Docker had them are RunPod's."""
    try:
        intent = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return "runpod"
    executor = intent.get("executor") if isinstance(intent, dict) else None
    return executor if isinstance(executor, str) else "runpod"


# States in which something is still happening to the run.
UNFINISHED_STATES = frozenset({"queued", "staged", "launching", "running", "publishing"})
# The unfinished states before training starts: the run waits for, or is being put on, a machine.
STARTING_STATES = frozenset({"queued", "staged", "launching"})


def run_finished(status: dict[str, Any]) -> bool:
    """Whether nothing more will happen to the run without a new decision.

    A run is finished once its execution ended and publication is no longer
    pending: completed, failed, interrupted, launch_failed, recovery_required,
    or unknown (its container is gone).
    """
    return status.get("state") not in UNFINISHED_STATES and status.get("publication_state") != "pending"


def end_run(run_dir: Path, state: str, *, reason: str, error: str | None = None, keep_exit_code: bool = False,
            facts: dict[str, Any] | None = None, unless_finished: bool = False) -> dict[str, Any]:
    """Record why a run ended without its own outcome (a follower's decision), then project it into status.

    The record is written under the status lock, after the epoch fence and before
    status changes, so status never holds a fact no record has and a replaced
    follower writes neither. `unless_finished` leaves a run someone else already
    ended untouched.
    """
    reserved = {"state", "ended", "exit_code", "error"} & set(facts or {})
    if reserved:
        raise ValueError(f"end_run facts may not set {sorted(reserved)}")
    at = _now()

    def mutate(latest: dict[str, Any]) -> None:
        if unless_finished and run_finished(latest):
            return
        reference = latest.get("last_realization")
        realization_id = Path(reference).stem if isinstance(reference, str) else "unrecorded"
        path = run_dir / "realizations" / f"{realization_id}.ended-{_realization_id()}.json"
        path.parent.mkdir(exist_ok=True)
        epoch = _runner_child_epoch()
        _write_json(path, record("run_end", {
            "realization_id": realization_id, "state": state, "at": at, "reason": reason,
            **({"error": error} if error else {}), **({"epoch": epoch} if epoch is not None else {}), **(facts or {}),
        }))
        latest.update({"state": state, "ended": at, **({} if keep_exit_code else {"exit_code": None}), **(facts or {})})
        if "current_case_id" in latest:
            latest["current_case_id"] = None
        if error:
            latest["error"] = error

    return _mutate_run_status(run_dir, mutate)


def write_stop_record(
    run_dir: Path, realization_id: str, *, executor: str, targets: list[dict[str, Any]],
    requested_at: str, stopped_at: str | None, outcome: str, error: str | None = None, reason: str | None = None,
) -> Path:
    """Record what a stop did, before status reflects it.

    `targets` names every Pod or container the stop acted on and what happened
    to it; `outcome` is `stopped` or `failed`. `reason` says why when Kura
    itself stopped the run (the disk watch); a user's stop has none.
    """
    path = run_dir / "realizations" / f"{realization_id}.stop-{_realization_id()}.json"
    path.parent.mkdir(exist_ok=True)
    _write_json(path, record("stop", {
        "realization_id": realization_id, "executor": executor, "requested_at": requested_at,
        "stopped_at": stopped_at, "outcome": outcome, "targets": targets, **({"error": error} if error else {}),
        **({"reason": reason} if reason else {}),
    }))
    return path


def write_create_unconfirmed(run_dir: Path, realization_id: str, *, error: str) -> Path:
    """Record that a create was sent but never confirmed.

    The intent stays unresolved on purpose: only discovery settles it, so
    `kura run reconcile` and `kura run stop` can still find what was created.
    """
    path = run_dir / "realizations" / f"{realization_id}.create-unconfirmed.json"
    _write_json(path, record("create_unconfirmed", {"realization_id": realization_id, "at": _now(), "error": error}))
    return path


def remote_job_record(run_dir: Path, realization_id: str) -> dict[str, Any] | None:
    """The record of a remote job Kura started for this realization, if any."""
    path = run_dir / "realizations" / f"{realization_id}.remote-job.json"
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def remote_job_started(run_dir: Path, realization_id: str) -> bool:
    """Whether Kura started this realization's remote job, by record, or by phase for older runs."""
    return remote_job_record(run_dir, realization_id) is not None or any(
        phase.get("phase") == "remote_job_started" for phase in launch_phases(run_dir, realization_id)
    )


def append_capacity_wait(run_dir: Path, realization_id: str, line: dict[str, Any]) -> None:
    """Append one capacity-wait fact; the last line says where the wait stands."""
    path = run_dir / "realizations" / f"{realization_id}{CAPACITY_WAIT_SUFFIX}"
    path.parent.mkdir(exist_ok=True)
    append_line_durably(path, json.dumps(_redact_secrets(line), ensure_ascii=False, sort_keys=True) + "\n")


def is_realization_record(path: Path) -> bool:
    """Whether a file in `realizations/` is a realization itself.

    Observations, publications, and phases are named `<id>.<kind>...`,
    staging records `stage-<id>.json`, and the exit records a Pod writes
    `remote-exit-<time>.json`; only `<id>.json` describes a launch.
    """
    return path.suffix == ".json" and "." not in path.stem and not path.stem.startswith(("stage", "remote-exit-"))


def latest_launch_id(directory: Path) -> str | None:
    """The newest launch in a run's `realizations/`: a realization, a create intent, or a capacity wait.

    Ordered by the time its records state (`launch_started_at`); ids are local
    clock times, which repeat or run backwards when the clock is set back (a
    daylight-saving fall-back), so an id decides only between equal times.
    """
    ids = {path.stem for path in directory.glob("*.json") if is_realization_record(path)}
    ids |= {path.name[: -len(CREATE_INTENT_SUFFIX)] for path in directory.glob(f"*{CREATE_INTENT_SUFFIX}")}
    ids |= {path.name[: -len(CAPACITY_WAIT_SUFFIX)] for path in directory.glob(f"*{CAPACITY_WAIT_SUFFIX}")}
    return max(ids, key=lambda rid: (launch_started_at(directory, rid), rid)) if ids else None


_EARLIEST = datetime.min.replace(tzinfo=timezone.utc)


def record_time(value: Any) -> datetime | None:
    """A time a record states (ISO 8601), as an aware datetime; one without an offset is local
    time. None when the value is not a readable time."""
    if not isinstance(value, str):
        return None
    try:
        moment = datetime.fromisoformat(value)
    except ValueError:
        return None
    return moment if moment.tzinfo else moment.astimezone()


def launch_started_at(directory: Path, realization_id: str) -> datetime:
    """When a launch started, as its records state it: the create intent's `requested_at`, else the
    realization's `launched_at`, `attempted_at`, or a render's `timestamp`, else the capacity wait's
    `started_at`. A launch with no readable time falls back to its id read as local time."""
    readable = record_time

    def record(name: str) -> dict[str, Any]:
        try:
            value = json.loads((directory / name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return value if isinstance(value, dict) else {}

    intent = record(f"{realization_id}{CREATE_INTENT_SUFFIX}")
    realization = record(f"{realization_id}.json")
    candidates = [intent.get("requested_at"), *(realization.get(key) for key in ("launched_at", "attempted_at", "timestamp"))]
    try:
        first = (directory / f"{realization_id}{CAPACITY_WAIT_SUFFIX}").read_text(encoding="utf-8").partition("\n")[0]
        wait = json.loads(first) if first.strip() else {}
        candidates.append(wait.get("started_at") if isinstance(wait, dict) else None)
    except (OSError, ValueError):
        pass
    for value in candidates:
        if (moment := readable(value)) is not None:
            return moment
    try:
        return datetime.strptime(realization_id, "%Y%m%d-%H%M%S-%f").astimezone()
    except ValueError:
        return _EARLIEST


# Launch timing is diagnostic: each realization gets an append-only
# `<id>.phases.jsonl`, one line per boundary the controller observes, plus an
# `upload_progress` line (bytes sent) when an upload to a Pod grows. A lost
# line costs a measurement, never the run, so writes only warn on failure.
LAUNCH_PHASE_SEGMENTS: tuple[tuple[str, str, str], ...] = (
    ("startup", "pod_create_requested", "ssh_ready"),
    ("startup", "container_start_requested", "container_started"),
    ("upload", "ssh_ready", "remote_job_started"),
    # The trainer loads (and, when missing, downloads) its models before the first step, so that time is here, not in startup.
    ("training (incl. model load and any download)", "remote_job_started", "remote_exit_observed"),
    ("training (incl. model load and any download)", "container_started", "container_exited"),
    ("download", "download_started", "download_finished"),
    ("stop", "pod_stop_requested", "pod_stopped"),
)


def record_launch_phase(run_dir: Path, realization_id: str, phase: str, *, at: str | None = None, **facts: Any) -> None:
    record = {"phase": phase, "at": at or _now(), **{key: value for key, value in facts.items() if value is not None}}
    path = run_dir / "realizations" / f"{realization_id}.phases.jsonl"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        append_line_durably(path, json.dumps(record, ensure_ascii=False) + "\n")
    except OSError as exc:
        print(f"warning: could not record launch timing {phase} for run {run_dir.name}: {_redact_secret_text(str(exc))}", file=sys.stderr)


def launch_phases(run_dir: Path, realization_id: str) -> list[dict[str, Any]]:
    path = run_dir / "realizations" / f"{realization_id}.phases.jsonl"
    try:
        lines = path.read_text(encoding="utf-8").split("\n")
    except OSError:
        return []
    phases: list[dict[str, Any]] = []
    for line in lines:
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(item, dict) and isinstance(item.get("phase"), str) and isinstance(item.get("at"), str):
            phases.append(item)
    return phases


def format_seconds(total: float) -> str:
    total = max(int(total), 0)
    hours, remainder = divmod(total, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m {seconds:02d}s"
    return f"{seconds}s"


def format_launch_phases(phases: list[dict[str, Any]]) -> str | None:
    """Summarize recorded boundaries as `segment duration` pairs, first observation wins."""
    first: dict[str, datetime] = {}
    for item in phases:
        try:
            first.setdefault(item["phase"], datetime.fromisoformat(item["at"]))
            # RunPod's container start, reported with SSH readiness, separates
            # allocation plus image pull from container boot.
            if item["phase"] == "ssh_ready" and isinstance(item.get("container_started_at"), str):
                first.setdefault("container_booted", datetime.fromisoformat(item["container_started_at"].replace("Z", "+00:00")))
        except (KeyError, TypeError, ValueError):
            continue
    def span(start: str, end: str) -> str:
        return format_seconds((first[end] - first[start]).total_seconds())

    parts = []
    for label, start, end in LAUNCH_PHASE_SEGMENTS:
        if start in first and end in first:
            part = f"{label} {span(start, end)}"
            if (start, end) == ("pod_create_requested", "ssh_ready") and "container_booted" in first:
                part += f" (allocate+pull {span(start, 'container_booted')}, boot {span('container_booted', end)})"
            parts.append(part)
    return " · ".join(parts) or None


def run_events(run_dir: Path) -> list[dict[str, Any]]:
    """Read events.jsonl by physical LF lines, skipping only a malformed line.

    Events are written with ensure_ascii=False, so a Unicode line separator can
    appear inside a string; splitting on it would drop real events.
    """
    path = run_dir / "logs" / "events.jsonl"
    if not path.is_file():
        return []
    events: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").split("\n"):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(item, dict):
            events.append(item)
    return events


def _event_exists(run_dir: Path, *, event: str, realization_id: str, record: str) -> bool:
    return any(
        item.get("event") == event
        and item.get("realization_id") == realization_id
        and item.get("record") == record
        for item in run_events(run_dir)
    )


def dataset_input_drift_warning(status: str) -> str | None:
    """The reproducibility warning a post-training input observation projects."""
    if status == "changed":
        return (
            "inputs changed between compile and post-training observation; "
            "the exact change time is unknown"
        )
    if status == "uncheckable":
        return "post-training input verification was unavailable; reproducibility is not confirmed"
    return None


def append_run_event(run_dir: Path, event: dict[str, Any], *, best_effort: bool = False) -> bool:
    path = run_dir / "logs" / "events.jsonl"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        append_line_durably(path, json.dumps(_redact_secrets(event), ensure_ascii=False) + "\n")
    except OSError as exc:
        if not best_effort:
            raise
        print(f"warning: could not append convenience event log for run {run_dir.name}: {_redact_secret_text(str(exc))}", file=sys.stderr)
        return False
    return True


def _is_secret(name: str) -> bool:
    return is_secret_name(name)


_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def kura_env_exports(env: dict[str, str]) -> str:
    """Shell `export` lines that set `env` in an SSH session, which does not inherit the Pod's env.

    The script travels as an SSH argument or on stdin, so a secret never goes
    into one (secrets reach the Pod only through the session's secret file).
    """
    lines = []
    for name in sorted(env):
        if not isinstance(name, str) or not _ENV_NAME.fullmatch(name) or not isinstance(env[name], str):
            raise ValueError(f"not an environment variable name and text value for a remote script: {name!r}")
        if _is_secret(name):
            raise ValueError(f"refusing to write secret {name} into a remote script")
        lines.append(f"export {name}={shlex.quote(env[name])}")
    return "\n".join(lines)


def kura_container_env(*, workspace_path: str, run_id: str, realization_id: str | None = None) -> dict[str, str]:
    """The variables Kura owns inside every container it starts, on every executor.

    They override a command's own env: the Hugging Face cache must stay in the
    workspace, and Kura's scripts read the run's identity from them.
    """
    root = workspace_path.rstrip("/")
    env = {
        "KURA_LOG_PATH": f"{root}/runs/{run_id}/logs/stdout.log",
        "PYTHONUNBUFFERED": "1",
        "HF_HOME": f"{root}/cache/huggingface",
        "HF_HUB_CACHE": f"{root}/cache/huggingface/hub",
        "KURA_WORKSPACE": root,
        "KURA_RUN_ID": run_id,
    }
    if realization_id is not None:
        env["KURA_REALIZATION_ID"] = realization_id
    return env


def _write_json(path: Path, value: dict[str, Any]) -> None:
    """Write a run record; `record()` built it, so it holds no secret."""
    atomic_write_json(path, value)


def _safe_env(env: dict[str, str]) -> dict[str, str]:
    return {key: "***" if _is_secret(key) else _redact_secret_text(value) for key, value in env.items()}


def _safe_command(command: list[str]) -> list[str]:
    safe = list(command)
    for index, value in enumerate(safe[:-1]):
        if value == "--env" and "=" in safe[index + 1]:
            key, _ = safe[index + 1].split("=", 1)
            if _is_secret(key):
                safe[index + 1] = f"{key}=***"
    return safe


def _status_path(run_dir: Path) -> Path:
    return run_dir / "status.json"


def _load_status(run_dir: Path) -> dict[str, Any]:
    return json.loads(_status_path(run_dir).read_text(encoding="utf-8"))


def _write_status(run_dir: Path, status: dict[str, Any]) -> None:
    _write_json(_status_path(run_dir), record("run_status", status))


def _mutate_run_status(run_dir: Path, mutate: Callable[[dict[str, Any]], None], *, blocking: bool = True) -> dict[str, Any]:
    """Apply a status change to the latest snapshot under an advisory lock."""

    with _run_operation_lock(run_dir, "status", blocking=blocking):
        status = _load_status(run_dir)
        original = copy.deepcopy(status)
        recorded_epoch = status_runner_epoch(status)
        runner_epoch = _runner_child_epoch()
        if runner_epoch is not None and runner_epoch < recorded_epoch:
            # A newer runner took over this run; a replaced follower stops instead of
            # overwriting its facts.
            raise StaleRunnerEpoch(f"status of {run_dir.name} belongs to runner epoch {recorded_epoch}; this follower has epoch {runner_epoch}")
        mutate(status)
        # Command-line writers are serialized by the run locks and keep the epoch they found.
        epoch = runner_epoch if runner_epoch is not None else max(recorded_epoch, _workspace_epoch(run_dir))
        # `runner_epoch` replaces the old `epoch` key, which readers took for a training epoch.
        status.pop("epoch", None)
        if epoch:
            status["runner_epoch"] = epoch
        redacted = record("run_status", status)
        # Adding the record fields alone is no new fact, so it never rewrites the file.
        if without_record_fields(redacted) != without_record_fields(original):
            atomic_write_json(_status_path(run_dir), redacted)
            _shadow_projection(run_dir, redacted)
        return redacted


def _last_shadow_differences(log: Path) -> Any:
    try:
        with log.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            handle.seek(max(0, handle.tell() - 64 * 1024))
            lines = handle.read().decode("utf-8", errors="replace").splitlines()
        return json.loads(lines[-1]).get("differences") if lines else None
    except (OSError, ValueError, AttributeError):
        return None


def _shadow_projection(run_dir: Path, written: dict[str, Any]) -> None:
    """Compare the written status with the one its records imply, and log any difference.

    Shadow mode for status as a projection (run-records ADR, decision 5); it never
    changes the write and never fails it. `KURA_STATUS_SHADOW=0` turns it off.
    """
    if os.environ.get("KURA_STATUS_SHADOW") == "0":
        return
    try:
        from kura.status_projection import shadow_differences

        differences = shadow_differences(run_dir, written)
        log = run_dir / "logs" / "status-shadow.jsonl"
        if differences and _last_shadow_differences(log) != json.loads(json.dumps(differences, default=str)):
            # A difference that persists is logged once, not on every progress write.
            line = json.dumps({"at": _now(), "differences": differences}, ensure_ascii=False, default=str) + "\n"
            log.parent.mkdir(parents=True, exist_ok=True)
            with log.open("a", encoding="utf-8") as handle:
                handle.write(line)
            collect = os.environ.get("KURA_STATUS_SHADOW_COLLECT")
            if collect:
                import inspect

                caller = next((f"{frame.filename.rsplit('/', 1)[-1]}:{frame.lineno}:{frame.function}" for frame in inspect.stack()[2:6]
                               if not frame.filename.endswith("common.py")), "")
                with open(collect, "a", encoding="utf-8") as handle:
                    handle.write(json.dumps({"caller": caller, "differences": differences}, default=str) + "\n")
    except Exception:  # shadow mode never affects the run
        pass


class StaleRunnerEpoch(RuntimeError):
    """A follower of a replaced runner tried to write a run a newer runner controls."""


def status_runner_epoch(status: dict[str, Any]) -> int:
    """The runner epoch a status was written under, or 0.

    Status writes `runner_epoch`; a status written before it was named so holds `epoch`.
    The higher of the two counts, so an older Kura that adds `epoch` beside a stale
    `runner_epoch` still fences this one.
    """
    values = [status.get(key) for key in ("runner_epoch", "epoch")]
    return max([value for value in values if isinstance(value, int) and not isinstance(value, bool)], default=0)


def _runner_child_epoch() -> int | None:
    """The epoch of the runner this process follows a run for, if it is a runner follower."""
    value = os.environ.get("KURA_RUNNER_EPOCH")
    return int(value) if value and value.isdigit() else None


def _workspace_epoch(run_dir: Path) -> int:
    """The workspace's current runner epoch, or 0 when no runner ever started."""
    try:
        info = json.loads((run_dir.parent.parent / ".kura" / "runner" / "runner.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return 0
    epoch = info.get("epoch") if isinstance(info, dict) else None
    return epoch if isinstance(epoch, int) else 0


def _write_observation(run_dir: Path, realization_id: str, observation: dict[str, Any]) -> Path:
    """Append an immutable lifecycle observation without rewriting its launch record."""
    path = run_dir / "realizations" / f"{realization_id}.observed-{_realization_id()}.json"
    _write_json(path, record("observation", observation))
    return path


def _read_text_tail(path: Path, *, max_bytes: int = 256 * 1024) -> str:
    with path.open("rb") as handle:
        handle.seek(0, os.SEEK_END)
        size = handle.tell()
        handle.seek(max(0, size - max_bytes))
        return handle.read().decode("utf-8", errors="replace")


def _progress_records(text: str) -> Iterator[tuple[int, int, float | None]]:
    """(step, total, seconds per step or None) of each training progress record in trainer output."""
    # Progress bars commonly rewrite one terminal line with carriage returns.
    # Scan those records independently so a large tail cannot turn the
    # non-greedy progress patterns into a quadratic search.
    for line in re.split(r"[\r\n]+", text):
        found: tuple[int, int] | None = None
        for pattern in (AI_TOOLKIT_PROGRESS_RE, MUSUBI_PROGRESS_RE):
            match = pattern.search(line)
            if match:
                found = (int(match.group("step")), int(match.group("total")))
        if found is None:
            # Model downloads and latent caching print their own speeds; only a training step's counts.
            continue
        seconds_per_iter: float | None = None
        for match in ITERATION_SPEED_RE.finditer(line):
            value = float(match.group("value"))
            if value <= 0:
                continue
            seconds_per_iter = value if match.group("unit").lower() == "s/it" else 1 / value
        yield found[0], found[1], seconds_per_iter


def _stdout_progress(run_dir: Path, log: Path | None = None) -> tuple[int | None, int | None, float | None]:
    try:
        text = _read_text_tail(log or run_dir / "logs" / "stdout.log")
    except OSError:
        return None, None, None
    step: int | None = None
    total: int | None = None
    seconds_per_iter: float | None = None
    for step, total, pace in _progress_records(text):
        seconds_per_iter = pace if pace is not None else seconds_per_iter
    return step, total, seconds_per_iter


def early_step_pace(run_dir: Path, steps: range) -> float | None:
    """The median seconds per step a training run's trainer printed for `steps`, read from the
    start of its log; None until it has printed them all. Reads only as far as those steps."""
    paces: dict[int, float] = {}
    tail = ""
    try:
        with (run_dir / "logs" / "stdout.log").open("r", encoding="utf-8", errors="replace", newline="") as handle:
            while chunk := handle.read(1024 * 1024):
                # Progress bars end records with \r as often as \n; a record may span two chunks.
                buffer = tail + chunk
                cut = max(buffer.rfind("\n"), buffer.rfind("\r"))
                text, tail = (buffer[:cut], buffer[cut + 1:]) if cut >= 0 else ("", buffer)
                for step, _, pace in _progress_records(text):
                    if step in steps and pace is not None:
                        paces[step] = pace
                    elif step >= steps.stop and len(paces) == len(steps):
                        return statistics.median(paces.values())
    except OSError:
        return None
    for step, _, pace in _progress_records(tail):
        if step in steps and pace is not None:
            paces[step] = pace
    return statistics.median(paces.values()) if len(paces) == len(steps) else None


PROGRESS_FIELDS = ("last_step", "total_steps", "seconds_per_iter", "current_run_step", "current_run_total_steps")
# Status fields that describe one launch, on every executor: its container or Pod, how it stopped,
# its progress, and its Pod's exit and collection. A new launch starts without them. `capacity_wait`
# is not one: a create refused inside the wait keeps the wait going.
PER_LAUNCH_STATUS_FIELDS = (
    "container_id", "container_name", "pod_id", "last_observation", "pod_stopped_at", "pod_missing_at", "stop_reason",
    "remote_state", "remote_exit_code", "remote_ended", "remote_exit", "last_remote_exit_observation", "downloaded_run",
    "ai_toolkit_models", *PROGRESS_FIELDS,
)


def _last_line(path: Path, *, max_bytes: int = 4096) -> str | None:
    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - max_bytes))
            lines = handle.read().decode("utf-8", errors="replace").splitlines()
    except OSError:
        return None
    return lines[-1] if lines else None


def _record_progress(run_dir: Path, status: dict[str, Any]) -> None:
    """Append a progress observation when training progress changed.

    Status keeps the latest numbers for fast reading; this record is where they
    come from. Only changes are appended, so a long run's file stays small.
    """
    reference = status.get("last_realization")
    if not isinstance(reference, str):
        return
    progress = {key: status[key] for key in PROGRESS_FIELDS if status.get(key) is not None}
    if not progress:
        return
    path = run_dir / "realizations" / f"{Path(reference).stem}.progress.jsonl"
    last = _last_line(path)
    if last:
        try:
            previous = json.loads(last)
        except json.JSONDecodeError:
            previous = {}
        if isinstance(previous, dict) and {key: previous.get(key) for key in PROGRESS_FIELDS} == {key: progress.get(key) for key in PROGRESS_FIELDS}:
            return
    try:
        append_line_durably(path, json.dumps(record("progress", {"at": _now(), **progress}), ensure_ascii=False, sort_keys=True) + "\n")
    except OSError as exc:
        # Progress is shown, not acted on; losing one observation never fails a run.
        print(f"warning: could not record training progress: {exc}", file=sys.stderr)


def settle_finished_training(
    run_dir: Path,
    realization_id: str,
    *,
    state: str,
    states_root: Path | None = None,
    output_candidates: list[str] | None = None,
    output_baseline: dict[str, dict[str, int]] | None = None,
    log: Path | None = None,
    collection_errors: tuple[str, ...] = (),
) -> Callable[[dict[str, Any]], None]:
    """Settle a finished training run the same way on every executor, once its executor has
    brought the run's files local: publish its training states and outputs, write the records
    that say so, and return the change to make to its status.

    `state` is how the trainer ended (completed, failed, interrupted, unknown). `states_root`
    holds the trainer's state directories when they are not in the run's outputs (a RunPod
    snapshot); `output_candidates` are the output paths the executor brought home, else every
    file in outputs/ (`output_baseline` excludes files that were there before the launch);
    `log` is the trainer's whole log when the run's own is a mirror; `collection_errors` are
    reasons the executor could not bring every file home.

    Every reason the publication could not complete is recorded in one publication-attempt
    record; a completed trainer whose publication is blocked needs a person
    (`recovery_required`), any other run keeps its state with publication `blocked`. Status
    lists only outputs that were published; the step counts come from the log for every state.
    """
    from kura.artifact_publication import (
        existing_publication, output_contract, publish_outputs, record_publication_failure, record_unverified_publication,
    )
    from kura.training_artifacts import (
        MISSING_STATE_PUBLICATION_ERROR, missing_training_state_error, publish_completed_training_states,
        realization_training_states, training_state_capture_required,
    )

    workspace = run_dir.parent.parent
    completed = state == "completed"
    realization_ref = realization_reference(realization_id)
    state_error: str | None = None
    published: list[dict[str, Any]] = []
    try:
        capture_required = training_state_capture_required(run_dir)
    except (OSError, ValueError) as exc:
        # A run with no compiled manifest keeps no state; one whose manifest cannot be read is
        # held to keeping it, and the error says why it could not.
        capture_required = (run_dir / "resolved" / "manifest.lock.yaml").is_file()
        state_error = _redact_secret_text(str(exc)) if capture_required else None
    if capture_required and state_error is None:
        try:
            published = publish_completed_training_states(workspace, run_dir, outputs_root=states_root, allow_final_state=completed)
        except (OSError, ValueError) as exc:
            state_error = _redact_secret_text(str(exc))
    if capture_required and not published and state_error is None:
        published = realization_training_states(workspace, run_dir.name, realization_ref)
    missing_state = None if state_error else missing_training_state_error(capture_required and not published, trainer_completed=completed)
    errors = [*collection_errors, *([state_error] if state_error else []), *([MISSING_STATE_PUBLICATION_ERROR] if missing_state else [])]
    contract: dict[str, Any] | None = None
    publication_manifest: str | None = None
    outputs: list[str] = []
    if completed:
        try:
            contract = output_contract(run_dir)
            if contract is not None:
                reused = existing_publication(run_dir, realization_id)
                publication_manifest, outputs = reused if reused is not None else publish_outputs(
                    run_dir, realization_id, contract, baseline=output_baseline, candidate_paths=output_candidates,
                )
        except (OSError, ValueError) as exc:
            errors.append(_redact_secret_text(str(exc)))
            publication_manifest, outputs = None, []
    blocked = bool(errors)
    if completed and contract is None and not blocked:
        # Written once; a later settlement lists what the record says, so status and record agree.
        recorded = record_unverified_publication(
            run_dir, realization_id, output_candidates if output_candidates is not None else _local_outputs(run_dir),
        )
        outputs = list(json.loads((run_dir / recorded).read_text(encoding="utf-8")).get("outputs") or [])
    attempt = record_publication_failure(run_dir, realization_id, "; ".join(errors)) if blocked else None

    def apply(status: dict[str, Any]) -> None:
        if attempt:
            status["last_publication_attempt"] = attempt
        if published:
            status["recoverable_training_states"] = [
                {
                    "artifact_id": item["id"],
                    "manifest_sha256": item["manifest_sha256"],
                    "observed_step": item["observed_step"],
                    "restoration_level": item["restoration_contract"]["level"],
                }
                for item in published
            ]
        if state_error or missing_state:
            status["training_state_sync_error"] = state_error or missing_state
        else:
            # A collection that obtained (or never needed) state supersedes an earlier sync's error.
            status.pop("training_state_sync_error", None)
        if blocked:
            status["publication_error"] = "; ".join(errors)
        else:
            status.pop("publication_error", None)
        if publication_manifest:
            status["publication_manifest"] = publication_manifest
        status["outputs"] = outputs
        if completed:
            status["state"] = "recovery_required" if blocked else "completed"
            status["publication_state"] = "blocked" if blocked else "completed" if contract else "legacy-unverified"
        else:
            status["publication_state"] = "blocked" if blocked else "not-required"
        _apply_stdout_progress(run_dir, status, state=state, log=log)

    return apply


def _local_outputs(run_dir: Path) -> list[str]:
    """The run's output files on local disk, outside its training-state directories."""
    outputs_dir = run_dir / "outputs"
    if not outputs_dir.is_dir():
        return []
    return [
        path.relative_to(run_dir).as_posix()
        for path in sorted(outputs_dir.rglob("*"))
        if path.is_file() and not path.is_symlink() and not is_training_state_output(path.relative_to(outputs_dir), run_dir.name)
    ]


def _configured_final_step(run_dir: Path) -> tuple[int | None, int | None]:
    """The step a finished run ends at by its frozen recipe (`final_step`) and, for a Resume,
    the source step it started from. An unreadable manifest or invalid continuation gives neither."""
    try:
        run = load_yaml(run_dir / "resolved" / "manifest.lock.yaml")
    except (OSError, YAMLError):
        return None, None
    if not isinstance(run, dict):
        return None, None
    try:
        total = final_step(run)
        continuation = resume_intent(run)
    except ValueError:
        return None, None
    return total, (continuation["source"]["observed_step"] if continuation is not None else None)


def _apply_stdout_progress(run_dir: Path, status: dict[str, Any], *, state: str, log: Path | None = None) -> None:
    """Set the step counts in status, as every executor does: from the trainer's log, and only for
    a completed run whose log shows no training step, from its frozen recipe (a Resume: its
    target). A log that stopped short of the total is what the trainer did, so it is never raised
    to the total. `log` is the trainer's whole log when it is somewhere else than the run's own
    `logs/stdout.log` (a RunPod snapshot, whose copy here is only mirrored while it trains)."""
    step, total, seconds_per_iter = _stdout_progress(run_dir, log)
    lock = read_resume_lock(run_dir)
    steps = resume_steps({}, lock=lock) if lock is not None else None
    if steps is not None and isinstance(step, int):
        step = logical_step(step, steps)
        status["current_run_step"] = min(max(0, step - steps["source_step"]), steps["additional_steps"])
        status["current_run_total_steps"] = steps["additional_steps"]
        total = steps["target_step"]
    elif steps is not None and state == "completed":
        status["current_run_step"] = status["current_run_total_steps"] = steps["additional_steps"]
        step = total = steps["target_step"]
    elif state == "completed" and step is None:
        total, configured_source = _configured_final_step(run_dir)
        step = total
        if isinstance(total, int) and isinstance(configured_source, int):
            # A Resume whose source lock is absent still reports the steps this run added.
            status["current_run_step"] = status["current_run_total_steps"] = total - configured_source
    if total is not None:
        existing_total = status.get("total_steps")
        status["total_steps"] = max(existing_total, total) if isinstance(existing_total, int) else total
    if step is not None:
        existing_step = status.get("last_step")
        status["last_step"] = max(existing_step, step) if isinstance(existing_step, int) else step
    if seconds_per_iter is not None:
        status["seconds_per_iter"] = seconds_per_iter
    _record_progress(run_dir, status)
