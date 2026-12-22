"""When a training run's steps suddenly take much longer, and when they are back to normal.

Judged by the clock, from the progress its follower recorded: the trainer's own number is
smoothed, and its first steps may be slow for a passing reason (another program on the GPU).
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, NamedTuple

from kura.fsio import atomic_write_json, read_json_object
from kura.records import record

# The pace is judged over the last SLOWDOWN_SEC, leaving out the longest reading (a sample, a save,
# or a sleeping computer) and needing SLOWDOWN_READINGS others. It is slow at SLOWDOWN_FACTOR times
# the run's best pace so far, and normal again at NORMAL_FACTOR times. On the 29 longer runs recorded
# from 2026-10-08 to 2026-12-23 this found the 4 that had slowed down, and nothing in the other 25.
SLOWDOWN_FACTOR = 5
NORMAL_FACTOR = 2
SLOWDOWN_SEC = 5 * 60
SLOWDOWN_READINGS = 3
# Judged this often, so that a long run's record stays quick to read.
JUDGE_EVERY_SEC = 30
# The best pace is the quickest stretch of at least this many steps and seconds.
BEST_STEPS = 20
BEST_SEC = 60


class PaceTurn(NamedTuple):
    slow: bool  # False: back to normal
    at: datetime
    step: int
    pace: float  # seconds per step over the stretch it was judged by
    best: float

    def text(self) -> str:
        when = f"at {self.at.astimezone():%H:%M} (step {self.step})"
        if self.slow:
            return (f"steps slowed down {when}: {self.pace:.2f} s each over the last {SLOWDOWN_SEC // 60} minutes, {self.pace / self.best:.1f} times this run's best "
                    f"({self.best:.2f} s); another process may be using the GPU, or its memory may be spilling")
        return f"steps are back to normal speed {when}"


def _progress_path(run_dir: Path, status: dict[str, Any], suffix: str) -> Path | None:
    reference = status.get("last_realization")
    if not isinstance(reference, str) or not reference:
        return None
    return run_dir / "realizations" / f"{Path(reference).stem}.{suffix}"


def pace_turns(run_dir: Path, status: dict[str, Any]) -> list[PaceTurn]:
    """Each time the current launch's steps became slow or normal again, oldest first. Each turn
    depends only on what was recorded before it, so later progress never changes an earlier one."""
    path = _progress_path(run_dir, status, "progress.jsonl")
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines() if path else []
    except OSError:
        return []
    readings: list[tuple[float, int]] = []
    for line in lines:
        try:
            value = json.loads(line)
            at, step = datetime.fromisoformat(value["at"]).timestamp(), value["last_step"]
        except (ValueError, KeyError, TypeError):
            continue
        # The first reading of each step: a later one of the same step would hide part of its time.
        if isinstance(step, int) and (not readings or (step > readings[-1][1] and at > readings[-1][0])):
            readings.append((at, step))

    turns: list[PaceTurn] = []
    best: float | None = None
    slow = False
    judged = float("-inf")
    start = 0
    for index in range(1, len(readings)):
        at, step = readings[index]
        if best is not None and at - judged >= JUDGE_EVERY_SEC:
            judged = at
            pace = _recent_pace(readings, index)
            if pace is not None and (pace > NORMAL_FACTOR * best if slow else pace >= SLOWDOWN_FACTOR * best) != slow:
                slow = not slow
                turns.append(PaceTurn(slow, datetime.fromtimestamp(at).astimezone(), step, pace, best))
        while step - readings[start + 1][1] >= BEST_STEPS and at - readings[start + 1][0] >= BEST_SEC:
            start += 1
        if step - readings[start][1] >= BEST_STEPS and at - readings[start][0] >= BEST_SEC:
            stretch = (at - readings[start][0]) / (step - readings[start][1])
            best = stretch if best is None else min(best, stretch)
    return turns


def _recent_pace(readings: list[tuple[float, int]], end: int) -> float | None:
    """Seconds per step over the last SLOWDOWN_SEC up to `end`, without the longest reading."""
    longest = (0.0, 0)
    for index in range(end - 1, -1, -1):
        seconds, steps = readings[index + 1][0] - readings[index][0], readings[index + 1][1] - readings[index][1]
        longest = max(longest, (seconds, steps))
        rest = readings[end][0] - readings[index][0] - longest[0]
        if rest >= SLOWDOWN_SEC and end - index > SLOWDOWN_READINGS:
            return rest / (readings[end][1] - readings[index][1] - longest[1])
    return None


# Told in this process, for when the record of it cannot be written (a full disk).
_TOLD: dict[Path, int] = {}


def turns_told(run_dir: Path, status: dict[str, Any], whom: str) -> int:
    """How many of the current launch's turns `whom` ("follower" or "user") was told of."""
    path = _progress_path(run_dir, status, f"pace-told-{whom}.json")
    told = (read_json_object(path) or {}).get("turns") if path else None
    return max(told if isinstance(told, int) else 0, _TOLD.get(path, 0) if path else 0)


def record_told(run_dir: Path, status: dict[str, Any], whom: str, turns: int) -> None:
    path = _progress_path(run_dir, status, f"pace-told-{whom}.json")
    if path is None:
        return
    _TOLD[path] = turns
    try:
        atomic_write_json(path, record("pace_told", {"at": datetime.now().astimezone().isoformat(), "turns": turns}))
    except OSError as exc:  # the next process tells it again
        print(f"[kura] could not record that a change of pace was told: {exc}", file=sys.stderr, flush=True)


def notify_pace(run_dir: Path, status: dict[str, Any], channels: Any) -> None:
    """Send the user the latest change of pace once; the runner's follower calls this while the
    run goes on, whether or not anyone follows it. A failed notice never fails the run."""
    turns = pace_turns(run_dir, status)
    if len(turns) <= turns_told(run_dir, status, "user"):
        return
    turn = turns[-1]
    from kura.notifications import notify

    subject = f"Kura run {'slowed down' if turn.slow else 'back to normal speed'}: {run_dir.name}"
    ending = f". The run keeps going; `kura run stop {run_dir.name}` stops it." if turn.slow else "."
    print(f"[kura] {turn.text()}", file=sys.stderr, flush=True)
    try:
        notify(channels, subject=subject, body=f"{run_dir.name}: {turn.text()}{ending}", priority="4" if turn.slow else "3")
    except Exception as exc:  # a notification never fails the run
        print(f"[kura] notification failed: {exc}", file=sys.stderr, flush=True)
    record_told(run_dir, status, "user", len(turns))
