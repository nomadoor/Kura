"""A training run whose steps suddenly take much longer is told to its follower and its user, and so is its recovery."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

from kura import runner
from kura.executors.common import ATTENTION_EXIT_CODE
from kura.fsio import file_lock
from kura.pace import notify_pace, pace_turns

RUNNING = {"state": "running", "last_realization": "realizations/r1.json"}
NORMAL = [5.0] * 60
SLOW = [100.0] * 5


def _run_dir(root: Path, *, executor: str = "docker") -> tuple[Path, Path]:
    run_dir = root / "runs" / "example"
    (run_dir / "logs").mkdir(parents=True)
    (run_dir / "realizations").mkdir()
    (run_dir / "run.yaml").write_text("id: example\ntype: train\nrecipe: {steps: 200}\n", encoding="utf-8")
    (run_dir / "logs" / "stdout.log").write_text("", encoding="utf-8")
    request = runner.write_launch_request(run_dir, executor=executor)
    runner.claim_request(request, 1)
    (run_dir / "realizations" / "r1.json").write_text(json.dumps({"controlled_by": {"request": request.name, "epoch": 1}}), encoding="utf-8")
    (run_dir / "status.json").write_text(json.dumps(RUNNING), encoding="utf-8")
    return run_dir, request


def _progress(run_dir: Path, paces: list[float]) -> None:
    """Record steps 1, 2, ... that took these seconds each."""
    at = datetime(2026, 12, 23, 2, 0).astimezone()
    lines = []
    for step, pace in enumerate(paces, start=1):
        at += timedelta(seconds=pace)
        lines.append(json.dumps({"at": at.isoformat(), "last_step": step}) + "\n")
    (run_dir / "realizations" / "r1.progress.jsonl").write_text("".join(lines), encoding="utf-8")


class PaceTurnTests(unittest.TestCase):
    def _turns(self, paces: list[float]) -> list[bool]:
        with tempfile.TemporaryDirectory() as directory:
            run_dir, _ = _run_dir(Path(directory))
            _progress(run_dir, paces)
            return [turn.slow for turn in pace_turns(run_dir, RUNNING)]

    def test_a_slowdown_and_a_recovery_that_last_are_turns(self) -> None:
        self.assertEqual(self._turns(NORMAL + SLOW), [True])
        self.assertEqual(self._turns(NORMAL + SLOW + [5.0] * 70), [True, False])

    def test_what_passes_by_itself_is_no_turn(self) -> None:
        for name, paces in (
            ("steady", NORMAL * 2),
            ("four times slower", NORMAL + [20.0] * 30),
            ("one long sample or sleep", NORMAL + [3600.0] + NORMAL),
            ("slow for under five minutes", NORMAL + [50.0] * 5 + NORMAL),
            ("slow from the start, then faster", [100.0] * 30 + NORMAL),
            ("a long sample every 50 steps", ([5.0] * 49 + [400.0]) * 6),
            ("too few steps to know the pace", [5.0] * 5 + [100.0] * 10),
        ):
            with self.subTest(name):
                self.assertEqual(self._turns(paces), [])

    def test_a_slow_start_does_not_hide_a_later_slowdown(self) -> None:
        # Steps 2-11 at 15 s (another program on the GPU), then 5.7 s, then 60 s: 4 times the
        # start, 10 times the run's own pace (the run of 2026-12-23).
        self.assertEqual(self._turns([15.0] * 15 + [5.7] * 60 + [60.0] * 8), [True])

    def test_recovery_is_seen_between_regular_samples(self) -> None:
        for pace, sample, every in ((5.0, 60.0, 50), (2.0, 40.0, 100), (1.0, 60.0, 250)):
            with self.subTest(pace=pace):
                normal = ([pace] * (every - 1) + [sample]) * (1500 // every)
                self.assertEqual(self._turns(normal + [pace * 20] * 40 + normal + [pace * 20] * 400), [True, False, True])

    def test_a_steady_slowdown_is_seen_through_coarse_polls(self) -> None:
        # A RunPod log is read every 21 s, so a 30 s step shows as a reading of 21 or 42 s.
        with tempfile.TemporaryDirectory() as directory:
            run_dir, _ = _run_dir(Path(directory))
            ends, now = [], 0.0
            for pace in [5.0] * 100 + [30.0] * 40:
                now += pace
                ends.append(now)
            base = datetime(2026, 12, 23, 2, 0).astimezone()
            polls = [(21.0 * n, sum(end <= 21.0 * n for end in ends)) for n in range(1, int(now // 21))]
            (run_dir / "realizations" / "r1.progress.jsonl").write_text(
                "".join(json.dumps({"at": (base + timedelta(seconds=at)).isoformat(), "last_step": step}) + "\n" for at, step in polls), encoding="utf-8")
            self.assertEqual([turn.slow for turn in pace_turns(run_dir, RUNNING)], [True])

    def test_a_missing_or_torn_record_is_not_a_turn(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            run_dir, _ = _run_dir(Path(directory))
            self.assertEqual(pace_turns(run_dir, RUNNING), [])
            self.assertEqual(pace_turns(run_dir, {"state": "running"}), [])
            _progress(run_dir, NORMAL + SLOW)
            with (run_dir / "realizations" / "r1.progress.jsonl").open("a", encoding="utf-8") as handle:
                handle.write('{"at": "2026-')
            self.assertEqual(len(pace_turns(run_dir, RUNNING)), 1)


class FollowPaceTests(unittest.TestCase):
    def _follow(self, run_dir: Path, request: Path, later: list[list[float] | None]) -> tuple[int, str]:
        """Follow, with each poll 31 seconds and recording the next progress; None ends the run."""
        clock = {"now": 0.0}
        steps = iter(later)

        def sleep(_seconds: float) -> None:
            clock["now"] += 31
            paces = next(steps)
            if paces is None:
                (run_dir / "status.json").write_text(json.dumps({**RUNNING, "state": "completed", "publication_state": "not-required"}), encoding="utf-8")
            else:
                _progress(run_dir, paces)

        out = io.StringIO()
        root = run_dir.parent.parent
        with file_lock(root / ".kura" / "runner" / "runner.lock", blocking=False):
            code = runner.follow(root, run_dir, request, sleep=sleep, out=out, clock=lambda: clock["now"])
        return code, out.getvalue()

    def test_following_returns_when_slow_and_again_only_on_recovery_or_the_end(self) -> None:
        for executor in ("docker", "runpod"):
            with self.subTest(executor=executor), tempfile.TemporaryDirectory() as directory:
                run_dir, request = _run_dir(Path(directory), executor=executor)
                _progress(run_dir, NORMAL)
                code, text = self._follow(run_dir, request, [NORMAL + SLOW])
                self.assertEqual(code, ATTENTION_EXIT_CODE)
                self.assertIn("100.00 s each", text)
                self.assertIn("20.0 times", text)
                self.assertIn("kura run stop example", text)
                code, text = self._follow(run_dir, request, [NORMAL + SLOW * 5, NORMAL + SLOW * 5 + NORMAL * 2])
                self.assertEqual(code, ATTENTION_EXIT_CODE)
                self.assertIn("steps are back to normal speed", text)
                code, text = self._follow(run_dir, request, [None])
                self.assertEqual(code, 0)
                self.assertNotIn("needs attention", text)

    def test_a_follower_that_starts_late_is_told_at_once(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            run_dir, request = _run_dir(Path(directory))
            _progress(run_dir, NORMAL + SLOW)
            self.assertEqual(self._follow(run_dir, request, [])[0], ATTENTION_EXIT_CODE)

    def test_a_render_is_not_judged_by_its_pace(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            run_dir, request = _run_dir(Path(directory), executor="render-local")
            _progress(run_dir, NORMAL + SLOW)
            self.assertEqual(self._follow(run_dir, request, [None])[0], 0)


class NotifyPaceTests(unittest.TestCase):
    def test_the_user_is_told_of_each_turn_once_even_when_the_notice_fails(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            run_dir, _ = _run_dir(Path(directory))
            with patch("kura.notifications.notify", side_effect=[None, RuntimeError("offline")]) as notify:
                _progress(run_dir, NORMAL)
                notify_pace(run_dir, RUNNING, ["ntfy"])
                notify.assert_not_called()
                _progress(run_dir, NORMAL + SLOW)
                notify_pace(run_dir, RUNNING, ["ntfy"])
                notify_pace(run_dir, RUNNING, ["ntfy"])
                self.assertEqual(notify.call_count, 1)
                self.assertEqual(notify.call_args.args, (["ntfy"],))
                self.assertIn("slowed down", notify.call_args.kwargs["subject"])
                _progress(run_dir, NORMAL + SLOW + NORMAL * 2)
                notify_pace(run_dir, RUNNING, None)
                notify_pace(run_dir, RUNNING, None)
                self.assertEqual(notify.call_count, 2)
                self.assertIn("back to normal", notify.call_args.kwargs["subject"])

    def test_a_record_that_cannot_be_written_does_not_repeat_the_notice(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            run_dir, _ = _run_dir(Path(directory))
            _progress(run_dir, NORMAL + SLOW)
            with patch("kura.notifications.notify") as notify, patch("kura.pace.atomic_write_json", side_effect=OSError("disk full")):
                notify_pace(run_dir, RUNNING, None)
                notify_pace(run_dir, RUNNING, None)
            self.assertEqual(notify.call_count, 1)

    def test_the_runner_tells_the_user_while_nobody_follows(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            run_dir, request = _run_dir(Path(directory))
            _progress(run_dir, NORMAL + SLOW)
            seen = [RUNNING, {**RUNNING, "state": "completed", "publication_state": "completed"}]
            with patch("kura.executors.docker.reconcile_docker", side_effect=seen), patch.object(runner, "_disk_watch", return_value=False), \
                 patch("kura.notifications.notify") as notify:
                self.assertEqual(runner.work(run_dir.parent.parent, "example", request.name, sleep=lambda _s: None), 0)
            self.assertEqual([call.kwargs["subject"].split(":")[0] for call in notify.call_args_list],
                             ["Kura run slowed down", "Kura run completed"])


if __name__ == "__main__":
    unittest.main()
