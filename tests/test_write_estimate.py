"""One bounded write estimate (docs/adr/local-disk-protection.md, decision 3): `run_write_estimate`
sizes the downloads Kura makes and bounds the run's own weights-sized files by its rank, for the
local launch, the RunPod container-disk check, and the plan."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import kura.run_commands.plan as plan
from kura.run_envelope import validate_train_run_fields, without_retired_train_run_keys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tests.test_resume_steps import ai_toolkit_run, musubi_run, sd_scripts_run  # noqa: E402
from tests.backend_fixtures import HF_MODEL_INFO_OFFLINE

MIB = 1024**2
GIB = 1024**3


def _roomy(real_probe, free_bytes: int = 1024**5):
    def probe(paths, config=None):
        return {name: replace(status, linux_free_bytes=free_bytes, host_free_bytes=free_bytes, effective_free_bytes=free_bytes,
                              confidence="exact") for name, status in real_probe(paths, config).items()}
    return probe


# The local launch preflight asks where Docker keeps its data; these tests answer it by name
# instead of through whatever their `subprocess.run` patch returns for `docker info`.
_DOCKER_DATA_OFF = patch("kura.run_commands.plan.docker_data_location", return_value=(None, "not measured in tests"))


def setUpModule() -> None:
    _DOCKER_DATA_OFF.start()
    HF_MODEL_INFO_OFFLINE.start()


def tearDownModule() -> None:
    HF_MODEL_INFO_OFFLINE.stop()
    _DOCKER_DATA_OFF.stop()


class BoundTests(unittest.TestCase):
    def test_the_bound_holds_every_file_the_acceptance_runs_wrote(self) -> None:
        # Measured over the 13 acceptance runs of 2026-10-17 (SDXL, Anima, Z-Image, FLUX.2 Klein 4B,
        # MOSS-Image, Iris-3B on sd-scripts, Musubi Tuner, and AI-Toolkit): checkpoints 44-163 MiB at
        # rank 16 and 267 MiB at rank 32 (Z-Image on Musubi Tuner), at most 10.2 MiB per rank;
        # training-state folders 133-403 MiB, held here to the smallest rank, 16.
        for kind, rank, measured_mib in (("checkpoint", 16, 44), ("checkpoint", 16, 163), ("checkpoint", 32, 267),
                                         ("state", 16, 133), ("state", 16, 403)):
            files = 1 if kind == "checkpoint" else plan.STATE_WEIGHT_FILES
            with self.subTest(kind=kind, measured_mib=measured_mib):
                self.assertGreaterEqual(files * rank * plan.WEIGHTS_BYTES_PER_RANK, measured_mib * MIB)

    def test_each_backend_counts_its_checkpoints_trainer_states_and_kura_copies(self) -> None:
        def bound(build, *, executor="docker", **config):
            run = build()
            run["backend"]["config"].pop("save_every_n_steps", None)
            run["backend"]["config"].update(config)
            return plan.own_write_bound(run, executor=executor)

        # Musubi Tuner, cadence 50 over 1000 steps, two kept generations: 21 checkpoints at once
        # (no pruning while it trains); the trainer keeps the states of the last cadence plus the
        # one being written and its final state (3); Kura keeps two copies and stages one (3).
        musubi = bound(musubi_run, save_every_n_steps=50)
        self.assertEqual((musubi["checkpoints"], musubi["trainer_states"], musubi["kura_state_copies"]), (21, 3, 3))
        self.assertEqual(musubi["weights_files"], 21 + 5 * (3 + 3))
        # FLUX.2 Klein Base 4B has a measured size: 6 MiB per rank.
        self.assertEqual(musubi["bytes"], musubi["weights_files"] * 4 * 6 * MIB)
        # sd-scripts with no cadence writes its final file and its final state only.
        sd = bound(sd_scripts_run)
        self.assertEqual((sd["checkpoints"], sd["trainer_states"], sd["kura_state_copies"], sd["rank"]), (1, 1, 3, 8))
        # AI-Toolkit: Kura's hook keeps two state folders and stages a third, and the trainer
        # writes its own optimizer.pt beside its checkpoints: 4 states.
        aitk = bound(ai_toolkit_run)
        self.assertEqual((aitk["checkpoints"], aitk["trainer_states"], aitk["kura_state_copies"]), (1, 4, 3))
        self.assertTrue(aitk["trainer_default_saves_not_counted"])
        # On RunPod Kura's copies are made after the download, on the local machine, not on the Pod.
        self.assertEqual(bound(musubi_run, executor="runpod", save_every_n_steps=50)["kura_state_copies"], 0)

    def test_one_kept_generation_and_no_training_state_count_less(self) -> None:
        one = musubi_run()
        one["backend"]["config"]["save_every_n_steps"] = 50
        one["recovery"] = {"training_state": {"keep_generations": 1}}
        counted = plan.own_write_bound(one, executor="docker")
        self.assertEqual((counted["trainer_states"], counted["kura_state_copies"]), (2, 2))
        off = musubi_run()
        off["recovery"] = {"training_state": {"enabled": False}}
        counted = plan.own_write_bound(off, executor="docker")
        self.assertEqual((counted["trainer_states"], counted["kura_state_copies"]), (0, 0))

    def test_the_estimate_counts_states_at_the_cadence_and_window_the_trainer_is_given(self) -> None:
        # One owner (`managed_state_cadence`) answers the command builders and the estimate.
        import re

        import kura.training_artifacts as training_artifacts
        from kura.backends.musubi_command import command_musubi_tuner
        from kura.backends.sd_scripts import command_sd_scripts

        for label, build, command in (("musubi-tuner", musubi_run, command_musubi_tuner), ("sd-scripts", sd_scripts_run, command_sd_scripts)):
            for cadence in (None, 50):
                for keep in (1, 2):
                    with self.subTest(backend=label, cadence=cadence, keep=keep):
                        run = build()
                        run["backend"]["config"].pop("save_every_n_steps", None)
                        if cadence is not None:
                            run["backend"]["config"]["save_every_n_steps"] = cadence
                        run["recovery"] = {"training_state": {"enabled": True, "keep_generations": keep}}
                        calls = []
                        owner = training_artifacts.managed_state_cadence

                        def spy(*args, owner=owner, calls=calls, **kwargs):
                            answer = owner(*args, **kwargs)
                            calls.append(answer)
                            return answer

                        with patch.object(plan, "managed_state_cadence", side_effect=spy), \
                                patch.object(training_artifacts, "managed_state_cadence", side_effect=spy):
                            plan.own_write_bound(run, executor="docker")
                            argv = " ".join(command(run)["argv"])
                        self.assertEqual(len(calls), 2)
                        self.assertEqual(calls[0], calls[1])
                        given_cadence, window = calls[0]
                        self.assertEqual(re.search(r"--save_last_n_steps_state (\d+)", argv).group(1), str(window))
                        # Musubi names its default cadence (the recipe's steps) itself; sd-scripts is given none.
                        named = re.search(r"--save_every_n_steps (\d+)", argv)
                        self.assertEqual(int(named.group(1)) if named else None, given_cadence)

    def test_a_run_without_a_rank_is_not_bounded_and_says_so(self) -> None:
        run = sd_scripts_run()
        run["backend"]["config"].pop("network_dim")
        counted = plan.own_write_bound(run, executor="docker")
        self.assertEqual((counted["rank"], counted["bytes"]), (None, 0))
        local = plan.own_write_text(counted, executor="docker")
        self.assertIn("not bounded", local)
        self.assertIn("network_dim", local)
        self.assertIn("disk watch", local)
        # A Pod has no disk watch: the RunPod line says to leave room instead.
        remote = plan.own_write_text(plan.own_write_bound(run, executor="runpod"), executor="runpod")
        self.assertIn("not bounded", remote)
        self.assertIn("leave room in runpod.container_disk_gb", remote)
        self.assertNotIn("disk watch", remote)


class MeasuredSizeTests(unittest.TestCase):
    """A model a recorded run measured is bounded at its measured fp32 size per rank, rounded up to a
    whole MiB; any other model keeps `rank × 64 MiB`."""

    @staticmethod
    def _zimage(rank: int = 32):
        run = musubi_run()
        config = run["backend"]["config"]
        config.pop("model_version")
        config.update({"architecture": "zimage", "network_dim": rank, "save_every_n_steps": 50})
        run["recipe"]["steps"] = 100
        return run

    def test_the_measured_size_holds_the_files_the_measuring_runs_wrote(self) -> None:
        # (run, rank, the fp32 LoRA in a training state, its optimizer.bin, the saved checkpoint)
        zimage = self._zimage()
        klein = musubi_run()
        klein["backend"]["config"]["network_dim"] = 32
        for label, run, state_model, optimizer, checkpoint in (
            ("zimage", zimage, 280_241_816, 142_770_613, 140_160_116),
            ("flux2 klein-base-4b", klein, 184_840_232, 94_041_035, 92_436_184),
        ):
            with self.subTest(run=label):
                bound = plan.own_write_bound(run, executor="docker")
                self.assertGreaterEqual(bound["per_file_bytes"], state_model)
                self.assertGreaterEqual(bound["per_file_bytes"], checkpoint)
                self.assertGreaterEqual(plan.STATE_WEIGHT_FILES * bound["per_file_bytes"], state_model + optimizer)
                self.assertLess(bound["per_file_bytes"], 32 * plan.WEIGHTS_BYTES_PER_RANK)

    def test_a_measured_model_is_bounded_near_what_it_writes(self) -> None:
        # The 0.7.0 acceptance run: Z-Image at rank 32, 100 steps, a save every 50. It wrote 3
        # checkpoints and 3 trainer states locally, and Kura copied 2: about 2.5 GB at once. A state
        # counts 5 files, so a Prodigy state (5 fp32 files) is held too.
        bound = plan.own_write_bound(self._zimage(), executor="docker")
        self.assertEqual((bound["checkpoints"], bound["trainer_states"], bound["kura_state_copies"]), (3, 3, 3))
        self.assertEqual(bound["per_file_bytes"], 32 * 9 * MIB)
        self.assertEqual(bound["bytes"], 33 * 32 * 9 * MIB)
        self.assertGreaterEqual(bound["bytes"], 3 * 140_160_116 + 5 * 5 * 280_241_816)
        self.assertLess(bound["bytes"], 10 * GIB)
        self.assertEqual(
            plan.own_write_text(bound, executor="docker"),
            "own writes at most 9.3 GiB: 33 weights-sized files of up to 288.0 MiB (rank 32 × 9 MiB, measured for "
            "musubi-tuner architecture=zimage): 3 checkpoint files, and 6 training states at 5 files each "
            "(3 the trainer keeps, 3 Kura copies)",
        )
        remote = plan.own_write_bound(self._zimage(), executor="runpod")
        self.assertTrue(plan.own_write_text(remote, executor="runpod").endswith(
            ": 3 checkpoint files, and 3 training states at 5 files each (3 the trainer keeps)"))

    def test_a_model_without_a_measurement_keeps_the_rank_bound(self) -> None:
        for model_version in ("klein-base-9b", "klein-4b"):
            run = musubi_run()
            run["backend"]["config"]["model_version"] = model_version
            with self.subTest(model_version=model_version):
                bound = plan.own_write_bound(run, executor="docker")
                self.assertEqual(bound["per_file_bytes"], 4 * plan.WEIGHTS_BYTES_PER_RANK)
                self.assertIn("rank 4 × 64 MiB, no measurement for this model", plan.own_write_text(bound, executor="docker"))


class OneOwnerTests(unittest.TestCase):
    def test_the_local_launch_the_runpod_check_and_the_plan_read_the_one_estimate(self) -> None:
        run = musubi_run()
        run["safety"] = {"allow_storage_risk": True}
        seen = []
        real = plan.run_write_estimate

        def spy(*args, **kwargs):
            seen.append(kwargs["executor"])
            return real(*args, **kwargs)

        with tempfile.TemporaryDirectory() as directory, patch.object(plan, "run_write_estimate", side_effect=spy), \
                patch.object(plan, "_runpod_input_transfer_estimate", return_value=None), \
                patch("kura.run_commands.plan.subprocess.run", return_value=subprocess.CompletedProcess([], 0, "")), \
                patch.object(plan, "probe_storages", side_effect=_roomy(plan.probe_storages)):
            workspace = Path(directory).resolve()
            local = plan._local_launch_disk_preflight(workspace, run, {}, download_estimate={"bytes": 5 * GIB})
            remote = plan._runpod_launch_disk_preflight(run, {"container_disk_gb": 500}, {"bytes": 5 * GIB})
        self.assertEqual(seen, ["docker", "runpod"])
        own = plan.own_write_bound(run, executor="docker")["bytes"]
        self.assertEqual(local["paths"]["workspace"]["estimated_write_bytes"], own)
        self.assertEqual(local["paths"]["hf_cache"]["estimated_write_bytes"], 5 * GIB)
        self.assertEqual(remote["estimated_write_bytes"], 5 * GIB + plan.own_write_bound(run, executor="runpod")["bytes"])


class LaunchCheckTests(unittest.TestCase):
    def test_the_local_launch_refuses_when_free_space_minus_the_estimate_is_below_the_reserve(self) -> None:
        run = musubi_run()
        run["backend"]["config"]["save_every_n_steps"] = 50
        run["safety"] = {"allow_storage_risk": True}
        own = plan.own_write_bound(run, executor="docker")["bytes"]
        with tempfile.TemporaryDirectory() as directory, \
                patch("kura.run_commands.plan.subprocess.run", return_value=subprocess.CompletedProcess([], 0, "")):
            workspace = Path(directory).resolve()
            with patch.object(plan, "probe_storages", side_effect=_roomy(plan.probe_storages, 20 * GIB + own - 1)):
                with self.assertRaisesRegex(ValueError, "requires at least"):
                    plan._local_launch_disk_preflight(workspace, run, {}, download_estimate={"bytes": 0})
            with patch.object(plan, "probe_storages", side_effect=_roomy(plan.probe_storages, 20 * GIB + own)):
                plan._local_launch_disk_preflight(workspace, run, {}, download_estimate={"bytes": 0})

    def test_runpod_refuses_only_when_measured_writes_alone_exceed_the_container_disk(self) -> None:
        run = musubi_run()
        # A model without a measured size, so the bound is rank × 64 MiB.
        run["backend"]["config"].update({"save_every_n_steps": 50, "network_dim": 64, "model_version": "klein-base-9b"})
        with patch.object(plan, "_runpod_input_transfer_estimate", return_value={"remote_peak_bytes": 2 * GIB}):
            # The bound alone is far above 30 GiB: shown, not refused.
            payload = plan._runpod_launch_disk_preflight(run, {"container_disk_gb": 30}, {"bytes": 10 * GIB})
            report = plan._runpod_disk_preflight_report(run, {"container_disk_gb": 30}, {"bytes": 10 * GIB})
            with self.assertRaisesRegex(ValueError, "container_disk_gb=30 .* measured .* 31 GiB"):
                plan._runpod_launch_disk_preflight(run, {"container_disk_gb": 30}, {"bytes": 29 * GIB})
        self.assertGreater(payload["estimated_write_bytes"], 30 * GIB)
        self.assertEqual(report[0]["severity"], "warning")
        self.assertIn("weights-sized files", report[0]["fact"])


class RetiredKeyTests(unittest.TestCase):
    def test_the_declared_estimates_are_refused_naming_what_replaces_them(self) -> None:
        for key in ("checkpoint_estimate_gb", "disk_cache_estimate_gb", "model_download_estimate_gb"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, f"safety.{key} is retired.*disk watch"):
                validate_train_run_fields({"safety": {key: 2}})
        self.assertEqual(without_retired_train_run_keys({"safety": {"checkpoint_estimate_gb": 2, "disk_cache_estimate_gb": 1,
                                                                    "model_download_estimate_gb": 9, "allow_storage_risk": True}}),
                         {"safety": {"allow_storage_risk": True}})
        # The older sd-scripts spelling is dropped on copy too, no longer moved under safety.
        self.assertEqual(without_retired_train_run_keys({"backend": {"name": "sd-scripts", "config": {"disk_cache_estimate_gb": 1}}}),
                         {"backend": {"name": "sd-scripts", "config": {}}})

    def test_a_manifest_frozen_with_the_retired_estimates_plans_and_launches(self) -> None:
        # A run an older Kura compiled keeps the declared estimates in its frozen manifest; they are
        # read past, so it plans and launches with the bound a run without them has.
        import os

        import yaml

        from tests.test_resume_steps import _plan_workspace, _plannable_musubi_run

        run = _plannable_musubi_run()
        frozen = {**run, "safety": {"checkpoint_estimate_gb": 2, "disk_cache_estimate_gb": 1, "model_download_estimate_gb": 9,
                                    "allow_storage_risk": True}}
        frozen["backend"] = {**run["backend"], "config": {**run["backend"]["config"], "disk_cache_estimate_gb": 1}}
        current = {**run, "safety": {"allow_storage_risk": True}}
        with tempfile.TemporaryDirectory() as directory, \
                patch("kura.run_commands.plan._hf_file_size_probe", return_value={"status": "ok", "size_bytes": 200}), \
                patch.object(plan, "_runpod_input_transfer_estimate", return_value=None), \
                patch("kura.run_commands.plan.subprocess.run", return_value=subprocess.CompletedProcess([], 0, "")), \
                patch.object(plan, "probe_storages", side_effect=_roomy(plan.probe_storages)):
            root = Path(directory).resolve()
            _plan_workspace(root)
            run_dir = root / "runs" / "derived"
            (run_dir / "resolved").mkdir(parents=True)
            (run_dir / "run.yaml").write_text(yaml.safe_dump(current), encoding="utf-8")
            (run_dir / "resolved" / "manifest.lock.yaml").write_text(yaml.safe_dump(frozen), encoding="utf-8")
            previous = Path.cwd()
            os.chdir(root)
            try:
                payload = plan.plan_run("derived")
                plan.format_run_plan(payload)
                launched = [plan._local_launch_disk_preflight(root, item, {}, download_estimate={"bytes": 0})
                            for item in (frozen, current)]
                remote = [plan._runpod_launch_disk_preflight(item, {"container_disk_gb": 500}, {"bytes": 0}) for item in (frozen, current)]
            finally:
                os.chdir(previous)
        self.assertTrue(payload["compiled"])
        self.assertEqual(payload["source"], "runs/derived/resolved/manifest.lock.yaml")
        self.assertEqual(launched[0]["estimates"], launched[1]["estimates"])
        self.assertEqual(remote[0]["estimated_write_bytes"], remote[1]["estimated_write_bytes"])
        self.assertFalse(any("estimate_gb" in str(item.get("fact")) for item in payload.get("preflight", [])))

    def test_an_ai_toolkit_rank_written_in_native_config_bounds_the_writes(self) -> None:
        run = ai_toolkit_run()
        run["backend"]["config"].pop("network_dim")
        run["backend"]["config"].pop("network_alpha")
        run["backend"]["config"]["native_config"] = {"network": {"linear": 32, "linear_alpha": 32}}
        counted = plan.own_write_bound(run, executor="docker")
        self.assertEqual(counted["rank"], 32)
        self.assertEqual(counted["per_file_bytes"], 32 * 64 * MIB)
        self.assertEqual(counted["bytes"], counted["weights_files"] * 32 * 64 * MIB)

    def test_the_runpod_plan_shows_the_lines_the_docker_plan_shows(self) -> None:
        # Only the disk verdict differs: the local free-space check, or the container disk.
        executor_lines = {"disk", "runpod-disk"}
        for label, build in (("ai-toolkit", ai_toolkit_run), ("musubi-tuner", musubi_run), ("sd-scripts", sd_scripts_run)):
            with self.subTest(backend=label), tempfile.TemporaryDirectory() as directory, \
                    patch.object(plan, "_runpod_input_transfer_estimate", return_value=None):
                workspace = Path(directory).resolve()
                lines = {}
                for executor in ("docker", "runpod"):
                    records = plan.collect_run_preflight(build(), workspace, config={"runpod": {"container_disk_gb": 500}},
                                                         executor=executor, download_estimate={"bytes": 0})
                    lines[executor] = sorted((item["check"], item["severity"]) for item in records if item["check"] not in executor_lines)
                self.assertTrue(lines["docker"])
                self.assertEqual(lines["docker"], lines["runpod"])

    def test_the_trainer_downloads_and_disk_cache_are_shown_not_counted(self) -> None:
        report = plan._model_download_preflight_report(ai_toolkit_run(), {"bytes": 0}, plan._plan_requirements(ai_toolkit_run(), {"bytes": 0}), executor="docker", local_cache=Path("/c"))
        fact = report[0]["fact"]
        self.assertIn("not counted", fact)
        self.assertIn("disk watch", fact)
        self.assertNotIn("estimate_gb", fact)
        cache = plan._disk_cache_preflight_report(musubi_run())
        self.assertEqual(cache[0]["severity"], "info")
        self.assertIn("not counted", cache[0]["fact"])
        self.assertNotIn("estimate_gb", cache[0]["fact"])


if __name__ == "__main__":
    unittest.main()
