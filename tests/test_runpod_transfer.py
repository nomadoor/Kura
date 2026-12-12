"""A transfer to or from a Pod ends on a dead link or a stop request, never on elapsed time.

The owner is `runpod_ssh._run_transfer`; ssh keepalives (`_ssh_transport_options`) end a
connection whose Pod stopped answering. Training and render uploads both go through it.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from kura.executors.common import StopRequested, launch_phases, record_launch_phase, set_stop_check
from kura.run_commands import runpod_ssh, render_runpod

DETAILS = {"ip": "127.0.0.1", "port": 22, "key": "/tmp/key"}


class TransportOptionsTest(unittest.TestCase):
    def test_every_ssh_and_scp_ends_a_connection_the_pod_stopped_answering(self) -> None:
        for command in (runpod_ssh._ssh_base(DETAILS), runpod_ssh._scp_base(DETAILS)):
            for option in ("BatchMode=yes", "ConnectTimeout=20", "ServerAliveInterval=15", "ServerAliveCountMax=20"):
                self.assertEqual(command.count(option), 1, (option, command))

    def test_the_persistent_master_ends_on_the_same_limits_its_transfers_use(self) -> None:
        # Multiplexed transfers ride the master, so its keepalive is theirs.
        with patch.object(runpod_ssh, "_ssh_control_path", return_value="/tmp/kura-mux-test"), \
             patch.object(runpod_ssh.subprocess, "run", return_value=subprocess.CompletedProcess(["ssh"], 1, "", "")) as run:
            runpod_ssh._start_ssh_master(DETAILS)
        master = run.call_args_list[-1].args[0]
        self.assertIn("ControlMaster=yes", master)
        for option in runpod_ssh.SSH_CONNECTION_LIMITS[1::2]:
            self.assertEqual(master.count(option), 1, (option, master))


class RunTransferTest(unittest.TestCase):
    def tearDown(self) -> None:
        set_stop_check(None)

    def test_a_transfer_runs_past_any_elapsed_limit_and_returns_its_output(self) -> None:
        # The poll is shorter than the command, so the loop runs several rounds without ending it.
        result = runpod_ssh._run_transfer(
            [sys.executable, "-c", "import time, sys; time.sleep(1.0); print('done'); print('note', file=sys.stderr)"],
            capture_output=True, text=True, poll_sec=0.1,
        )
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stdout.strip(), "done")
        self.assertEqual(result.stderr.strip(), "note")

    def test_a_stop_request_kills_a_transfer_in_progress(self) -> None:
        stop = threading.Event()
        set_stop_check(stop.is_set)
        threading.Timer(0.3, stop.set).start()
        started = time.monotonic()
        with self.assertRaises(StopRequested):
            runpod_ssh._run_transfer([sys.executable, "-c", "import time; time.sleep(30)"], to_pod=True, poll_sec=0.1)
        self.assertLess(time.monotonic() - started, 10)

    def test_a_stop_that_arrives_during_the_last_poll_still_ends_the_upload(self) -> None:
        # The upload finishes before any poll; the stop asked meanwhile must end it before the job starts.
        stop = threading.Event()
        set_stop_check(stop.is_set)
        script = "import time; time.sleep(0.3)"
        threading.Timer(0.1, stop.set).start()
        with self.assertRaises(StopRequested):
            runpod_ssh._run_transfer([sys.executable, "-c", script], to_pod=True, poll_sec=5)

    def test_a_stop_request_lets_a_copy_from_the_pod_finish(self) -> None:
        # A stop deletes the Pod; the copy in progress may hold the only outputs the stop would keep.
        set_stop_check(lambda: True)
        result = runpod_ssh._run_transfer([sys.executable, "-c", "import time; time.sleep(0.5)"], poll_sec=0.1)
        self.assertEqual(result.returncode, 0)

    def test_a_child_that_outlives_the_transfer_cannot_hold_its_output_open(self) -> None:
        # scp's own ssh child can outlive a killed scp; the output must still be readable at once.
        script = (
            "import subprocess, sys; "
            "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
            "print('parent done')"
        )
        started = time.monotonic()
        result = runpod_ssh._run_transfer([sys.executable, "-c", script], capture_output=True, text=True, poll_sec=0.1)
        self.assertLess(time.monotonic() - started, 10)
        self.assertEqual(result.stdout.strip(), "parent done")

    def test_each_poll_calls_the_progress_callback(self) -> None:
        polls: list[float] = []
        runpod_ssh._run_transfer([sys.executable, "-c", "import time; time.sleep(0.6)"], poll_sec=0.1, on_poll=lambda: polls.append(1))
        self.assertGreaterEqual(len(polls), 2)


class CallSitesTest(unittest.TestCase):
    """Every byte-moving command reaches the one owner; none carries an elapsed timeout."""

    def test_render_upload_goes_through_the_transfer_owner(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "workflow.json"
            source.write_text("{}", encoding="utf-8")
            with patch.object(runpod_ssh, "_run_transfer", return_value=subprocess.CompletedProcess(["scp"], 0, "", "")) as transfer:
                render_runpod._scp_to_runpod(DETAILS, source, "/workspace/workflow.json")
        command = transfer.call_args.args[0]
        self.assertEqual(command[0], "scp")
        self.assertIn("BatchMode=yes", command)
        self.assertIn("ConnectTimeout=20", command)
        self.assertTrue(transfer.call_args.kwargs["to_pod"])
        self.assertNotIn("timeout", transfer.call_args.kwargs)

    def test_render_upload_failure_names_scp(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "workflow.json"
            source.write_text("{}", encoding="utf-8")
            with patch.object(runpod_ssh, "_run_transfer", return_value=subprocess.CompletedProcess(["scp"], 255, "", "Connection to 127.0.0.1 timed out")):
                with self.assertRaisesRegex(ValueError, "scp upload failed with exit code 255"):
                    render_runpod._scp_to_runpod(DETAILS, source, "/workspace/workflow.json")

    def test_training_upload_goes_through_the_transfer_owner_and_records_progress(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            run_dir = _training_run(Path(directory))
            transfers: list[list[str]] = []

            def fake_transfer(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
                transfers.append(command)
                self.assertTrue(kwargs.get("to_pod"))
                on_poll = kwargs.get("on_poll")
                if callable(on_poll):
                    on_poll()
                return subprocess.CompletedProcess(command, 0, "", "")

            def fake_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
                command_text = " ".join(map(str, args[0])) if isinstance(args[0], list) else str(args[0])
                if "cat /tmp/kura-lease-deadline" in command_text:
                    return subprocess.CompletedProcess(args[0], 0, "1900000000\n", "")
                if "stat -c %s" in command_text:
                    return subprocess.CompletedProcess(args[0], 0, "4\n", "")
                if "nohup sh" in command_text:
                    return subprocess.CompletedProcess(args[0], 0, "1234\n", "")
                if "remote-exit-*.json" in command_text:
                    return subprocess.CompletedProcess(args[0], 0, json.dumps({"event": "remote_exit", "exit_code": 0}), "")
                if "__KURA_LOG_SIZE__" in command_text:
                    return subprocess.CompletedProcess(args[0], 0, b"\n__KURA_LOG_SIZE__:0\n", b"")
                return subprocess.CompletedProcess(args[0], 0, "", "")

            with patch.object(runpod_ssh, "_runpod_ssh_details", return_value=DETAILS), \
                 patch.object(runpod_ssh, "_try_sync_runpod_checkpoints", return_value=True), \
                 patch.object(runpod_ssh, "_run_transfer", side_effect=fake_transfer), \
                 patch.object(runpod_ssh, "UPLOAD_PROGRESS_INTERVAL_SEC", 0), \
                 patch("kura.cli.subprocess.run", side_effect=fake_run):
                self.assertEqual(runpod_ssh._runpod_run_over_ssh(run_dir, ssh_timeout_sec=1, job_timeout_sec=1), 0)

            self.assertEqual([command[0] for command in transfers], ["scp"])
            phases = [item for item in launch_phases(run_dir, "r1") if item["phase"].startswith("upload")]
            self.assertEqual([item["phase"] for item in phases], ["upload_started", "upload_progress", "upload_finished"])
            self.assertEqual(phases[1]["bytes"], 4)

    def test_output_pull_goes_through_the_transfer_owner_and_holds_the_pod_for_collection(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            run_dir = workspace / "runs" / "example"
            run_dir.mkdir(parents=True)
            (run_dir / "status.json").write_text(json.dumps({"state": "running"}), encoding="utf-8")
            (workspace / "workspace.yaml").write_text("safety: {}\n", encoding="utf-8")
            payload = _fake_safetensors()
            item = {"name": "model-step00000250.safetensors", "path": "/workspace/model.safetensors", "step": 250, "size": len(payload), "mtime_ns": 10}
            order: list[str] = []

            def fake_transfer(command: list[str], **_: object) -> subprocess.CompletedProcess[str]:
                order.append("transfer")
                Path(command[-1]).write_bytes(payload)
                return subprocess.CompletedProcess(command, 0, "", "")

            def fake_refresh(details: dict, run_id: str):
                order.append("refreshing")
                return lambda: order.append("released")

            with patch.object(runpod_ssh, "_workspace_config", return_value={"safety": {}, "docker": {"min_free_gb": 3}}), \
                 patch.object(runpod_ssh, "ensure_free_bytes"), \
                 patch.object(runpod_ssh, "_run_transfer", side_effect=fake_transfer), \
                 patch.object(runpod_ssh, "_mark_runpod_outputs_collecting", side_effect=lambda details, run_id: order.append("marked")), \
                 patch.object(runpod_ssh, "_keep_collecting_mark_fresh", side_effect=fake_refresh), \
                 patch.object(runpod_ssh, "_runpod_remote_outputs", return_value=[dict(item)]):
                runpod_ssh._pull_remote_output_items(run_dir, DETAILS, workspace="/workspace", items=[item])
            # The Pod's unattended timer sees a fresh collecting mark for the whole copy.
            self.assertEqual(order, ["marked", "refreshing", "transfer", "released"])


class UploadActivityTest(unittest.TestCase):
    def test_an_unfinished_upload_shows_what_it_has_sent(self) -> None:
        from kura.monitor import upload_activity

        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory) / "runs" / "example"
            (run_dir / "realizations").mkdir(parents=True)
            status = {"state": "running", "last_realization": "realizations/r1.json"}
            self.assertIsNone(upload_activity(run_dir, status))
            record_launch_phase(run_dir, "r1", "upload_started", bytes=3 * 1024**3)
            self.assertEqual(upload_activity(run_dir, status), "uploading 0B of 3.0GB")
            record_launch_phase(run_dir, "r1", "upload_progress", bytes=1024**3)
            self.assertEqual(upload_activity(run_dir, status), "uploading 1.0GB of 3.0GB")
            self.assertIsNone(upload_activity(run_dir, {**status, "state": "interrupted"}))
            record_launch_phase(run_dir, "r1", "remote_job_started")
            self.assertIsNone(upload_activity(run_dir, status))

    def test_the_progress_sampler_records_only_bytes_that_grew(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory) / "runs" / "example"
            (run_dir / "realizations").mkdir(parents=True)
            answers = iter([
                subprocess.CompletedProcess(["ssh"], 0, "10\n", ""),
                subprocess.CompletedProcess(["ssh"], 0, "10\n", ""),
                subprocess.CompletedProcess(["ssh"], 255, "", "Connection reset"),
                subprocess.CompletedProcess(["ssh"], 0, "25\n", ""),
            ])
            with patch.object(runpod_ssh, "UPLOAD_PROGRESS_INTERVAL_SEC", 0), \
                 patch.object(runpod_ssh, "_run_bounded", side_effect=lambda *a, **k: next(answers)):
                sample = runpod_ssh._upload_progress_sampler(DETAILS, "/workspace/a.tar", run_dir=run_dir, realization_id="r1", already_sent=100)
                for _ in range(4):
                    sample()
            recorded = [item["bytes"] for item in launch_phases(run_dir, "r1") if item["phase"] == "upload_progress"]
            # A failed probe is unknown, not a stall; a size that did not grow adds nothing.
            self.assertEqual(recorded, [110, 125])


class PlanTest(unittest.TestCase):
    def test_the_plan_says_how_long_the_upload_bills(self) -> None:
        from kura.run_commands.plan import format_run_plan

        output = format_run_plan({
            "id": "example", "type": "train",
            "backend": {"name": "ai-toolkit", "config": {}},
            "model": {}, "compute": {}, "datasets": [],
            "dataset_input": {
                "status": "current", "verification": "content-hash-at-compile",
                "selection": [], "changes": [], "runtime_checks": [], "views": [],
                "projection_rules": [],
                "runpod_transfer": {"payload_bytes": 1000, "tar_bytes": 3 * 10**9, "local_stage_free_bytes": 1, "remote_peak_bytes": 1},
            },
        })
        self.assertIn("upload_time", output)
        self.assertIn("8m 00s at 50 Mbps, 40m 00s at 10 Mbps; the Pod bills at its GPU price while it uploads", output)


def _training_run(root: Path) -> Path:
    run_dir = root / "runs" / "example"
    (run_dir / "realizations").mkdir(parents=True)
    (run_dir / "logs").mkdir()
    (run_dir / "resolved").mkdir()
    (run_dir / "resolved" / "manifest.lock.yaml").write_text("backend:\n  name: ai-toolkit\n", encoding="utf-8")
    (run_dir / "resolved" / "backend-command.lock.json").write_text(json.dumps({
        "backend": "ai-toolkit", "cwd": "/opt/tool", "argv": ["python", "train.py"], "env": {},
        "adapter_source": {"kind": "test", "value": "test"},
    }), encoding="utf-8")
    (run_dir / "transfer").mkdir()
    (run_dir / "transfer" / "bundle.tar.gz").write_bytes(b"bundle")
    (run_dir / "realizations" / "stage.json").write_text(json.dumps({"storage_mode": "upload", "archive": "transfer/bundle.tar.gz", "archive_name": "bundle.tar.gz"}), encoding="utf-8")
    (run_dir / "realizations" / "r1.json").write_text(json.dumps({"id": "r1", "executor": "runpod", "request": {"env": {"KURA_WORKSPACE": "/workspace"}}, "container_cwd": "/opt/tool", "backend_command": ["python", "train.py"]}), encoding="utf-8")
    (run_dir / "status.json").write_text(json.dumps({"pod_id": "pod-1", "last_stage": "realizations/stage.json", "last_realization": "realizations/r1.json"}), encoding="utf-8")
    return run_dir


def _fake_safetensors() -> bytes:
    header = json.dumps({"weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
    return len(header).to_bytes(8, "little") + header + b"\0\0\0\0"


if __name__ == "__main__":
    unittest.main()
