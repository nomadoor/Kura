from __future__ import annotations

import ast
import functools
import importlib
from dataclasses import replace
import io
import json
import os
import sys
import tempfile
import textwrap
import threading
from pathlib import Path
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from kura.container_scripts import script_source
from kura.backends import BACKENDS, BackendSurface
from kura.backends.ai_toolkit import AI_TOOLKIT_VIDEO_SUFFIXES
from kura.backends.musubi_datasets import MUSUBI_AUDIO_SUFFIXES, MUSUBI_IMAGE_SUFFIXES, MUSUBI_VIDEO_SUFFIXES
from kura.media_types import frozen_suffixes
import kura.provenance as provenance
from kura.provenance import adapter_source_identity
from tests.platform_support import POSIX_PATHS, posix_only


def _unregistered_display(run):
    return {}


MUSUBI_MEDIA_ENV = {
    "KURA_MUSUBI_IMAGE_SUFFIXES": frozen_suffixes(MUSUBI_IMAGE_SUFFIXES),
    "KURA_MUSUBI_VIDEO_SUFFIXES": frozen_suffixes(MUSUBI_VIDEO_SUFFIXES),
    "KURA_MUSUBI_AUDIO_SUFFIXES": frozen_suffixes(MUSUBI_AUDIO_SUFFIXES),
}


class ContainerScriptTests(unittest.TestCase):
    def test_sd_scripts_image_applies_the_managed_symlink_patch(self) -> None:
        root = Path(__file__).resolve().parents[1]
        self.assertTrue((root / "docker/sd-scripts/patches/0001-preserve-safetensors-symlink-name.patch").is_file())
        dockerfile = (root / "docker/sd-scripts/Dockerfile").read_text(encoding="utf-8")
        self.assertIn("git apply --check", dockerfile)
        self.assertIn('io.kura.patch.symlink-safetensors="preserve-input-filename-v2"', dockerfile)

    def test_sd_scripts_image_continues_the_logical_step_on_resume(self) -> None:
        # The training-state contract says sd-scripts counts logical steps on Resume; the
        # image build applies the patch that makes it so, and fails if it does not apply.
        root = Path(__file__).resolve().parents[1]
        name = "0002-resume-continues-the-logical-step.patch"
        patch_text = (root / "docker/sd-scripts/patches" / name).read_text(encoding="utf-8")
        self.assertIn("-            global_step = initial_step\n", patch_text)
        self.assertIn("+            global_step = initial_step // args.gradient_accumulation_steps\n", patch_text)
        self.assertIn("+            range(args.max_train_steps), initial=global_step,", patch_text)
        dockerfile = (root / "docker/sd-scripts/Dockerfile").read_text(encoding="utf-8")
        self.assertIn(f"git apply --check /tmp/kura-sd-scripts-patches/{name}", dockerfile)
        self.assertIn(f"git apply /tmp/kura-sd-scripts-patches/{name}", dockerfile)
        self.assertIn('io.kura.patch.resume-step="logical-global-step-v1"', dockerfile)

    def test_sd_scripts_image_loads_a_flux_dit_whose_file_lists_other_components_first(self) -> None:
        # The FLUX.1 LoRA path loads an all-in-one checkpoint whose DiT keys carry the
        # model.diffusion_model. prefix after text_encoders.* keys; the image build applies the
        # patch that strips the prefix from every key, in the FLUX.1 and Chroma loaders.
        root = Path(__file__).resolve().parents[1]
        name = "0003-strip-the-flux-prefix-from-every-key.patch"
        patch_text = (root / "docker/sd-scripts/patches" / name).read_text(encoding="utf-8")
        self.assertEqual(patch_text.count("-                break  # the model doesn't have annoying prefix\n"), 2)
        hunks = patch_text.split("\n@@ ")[1:]
        self.assertEqual(len(hunks), 2)
        for hunk in hunks:
            # Run the patched loop on a state dict in an all-in-one file's own key order.
            lines = [line[1:] for line in hunk.splitlines()[1:] if line[:1] in (" ", "+")]
            start = next(i for i, line in enumerate(lines) if line.strip().startswith("for key in list(sd.keys())"))
            end = next(i for i in range(start + 1, len(lines)) if not lines[i].strip())
            loop = textwrap.dedent("\n".join(lines[start:end]))
            sd = {"text_encoders.clip_l.logit_scale": 1, "vae.decoder.conv_in.bias": 2, "model.diffusion_model.img_in.weight": 3}
            exec(loop, {}, {"sd": sd})
            self.assertEqual(sd, {"text_encoders.clip_l.logit_scale": 1, "vae.decoder.conv_in.bias": 2, "img_in.weight": 3})
        dockerfile = (root / "docker/sd-scripts/Dockerfile").read_text(encoding="utf-8")
        self.assertIn(f"git apply --check /tmp/kura-sd-scripts-patches/{name}", dockerfile)
        self.assertIn(f"git apply /tmp/kura-sd-scripts-patches/{name}", dockerfile)
        self.assertIn('io.kura.patch.flux-prefix="every-key-v1"', dockerfile)

    def test_musubi_image_continues_the_logical_step_on_resume(self) -> None:
        # The training-state contract says Musubi Tuner counts logical steps on Resume; the
        # image build applies the patch that makes it so, and fails if it does not apply.
        root = Path(__file__).resolve().parents[1]
        name = "0001-resume-continues-the-logical-step.patch"
        patch_text = (root / "docker/musubi-tuner/patches" / name).read_text(encoding="utf-8")
        self.assertIn("-        progress_bar = tqdm(range(args.max_train_steps), smoothing=0,", patch_text)
        self.assertIn('+            global_step = getattr(lr_scheduler, "scheduler", lr_scheduler).last_epoch // accelerator.num_processes\n', patch_text)
        self.assertIn("+            num_train_epochs = math.ceil(max(args.max_train_steps - global_step, 0) / num_update_steps_per_epoch)\n", patch_text)
        self.assertIn("+            range(args.max_train_steps), initial=global_step,", patch_text)
        dockerfile = (root / "docker/musubi-tuner/Dockerfile").read_text(encoding="utf-8")
        self.assertIn(f"git apply --check /tmp/kura-musubi-tuner-patches/{name}", dockerfile)
        self.assertIn(f"git apply /tmp/kura-musubi-tuner-patches/{name}", dockerfile)
        self.assertIn('io.kura.patch.resume-step="logical-global-step-v1"', dockerfile)

    def test_ai_toolkit_image_decides_names_and_records_step_saves_by_completed_updates(self) -> None:
        # The state runner refuses a step save whose name is not the updates it holds; the
        # image build applies the patch that names it so, and fails if it does not apply.
        root = Path(__file__).resolve().parents[1]
        name = "0001-save-by-completed-updates.patch"
        patch_text = (root / "docker/ai-toolkit/patches" / name).read_text(encoding="utf-8")
        self.assertIn("-                        self.save(self.step_num)\n", patch_text)
        self.assertIn("+                        self.save(self.step_num + 1)\n", patch_text)
        # The save is decided on completed updates, kept on the first iteration, and records them.
        self.assertIn("+                is_save_step = self.save_config.save_every and (self.step_num + 1) % self.save_config.save_every == 0\n", patch_text)
        self.assertIn("+                if not is_first_step or is_save_step:\n", patch_text)
        self.assertIn('+            self.meta["training_info"]["step"] = step\n', patch_text)
        dockerfile = (root / "docker/ai-toolkit/Dockerfile").read_text(encoding="utf-8")
        self.assertIn(f"git apply --check /tmp/kura-ai-toolkit-patches/{name}", dockerfile)
        self.assertIn(f"git apply /tmp/kura-ai-toolkit-patches/{name}", dockerfile)
        self.assertIn('io.kura.patch.save-step="completed-updates-v1"', dockerfile)

    def test_ai_toolkit_image_fails_on_a_training_step_out_of_memory(self) -> None:
        # Upstream discards a batch that runs out of GPU memory and keeps going, while the loop
        # step still advances, so the run would claim updates it did not make. The image build
        # applies the patch that raises instead, and fails if it does not apply.
        root = Path(__file__).resolve().parents[1]
        name = "0002-fail-on-training-step-oom.patch"
        patch_text = (root / "docker/ai-toolkit/patches" / name).read_text(encoding="utf-8")
        self.assertIn("-                self.num_consecutive_oom += 1\n", patch_text)
        self.assertIn('-                    raise RuntimeError("OOM during training step 3 times in a row, aborting training")\n', patch_text)
        self.assertIn("+                raise RuntimeError(\n", patch_text)
        self.assertIn("+                ) from oom_error\n", patch_text)
        # Both OOM branches bind the error the raise chains to.
        self.assertIn("+            except torch.cuda.OutOfMemoryError as e:\n", patch_text)
        self.assertEqual(patch_text.count("+                oom_error = e\n") + patch_text.count("+                    oom_error = e\n"), 2)
        dockerfile = (root / "docker/ai-toolkit/Dockerfile").read_text(encoding="utf-8")
        self.assertIn(f"COPY docker/ai-toolkit/patches/{name} /tmp/kura-ai-toolkit-patches/{name}", dockerfile)
        self.assertIn(f"git apply --check /tmp/kura-ai-toolkit-patches/{name}", dockerfile)
        self.assertIn(f"git apply /tmp/kura-ai-toolkit-patches/{name}", dockerfile)
        self.assertIn('io.kura.patch.training-step-oom="fail-v1"', dockerfile)

    def test_ai_toolkit_image_samples_sigmoid_timesteps_around_an_authored_logit_mean(self) -> None:
        # Upstream's sigmoid timesteps are a logit-normal with mean 0 and std 1 only. The image
        # build applies the patch that takes train.timestep_logit_mean and timestep_logit_std, keeps
        # upstream's draw unchanged at the defaults, and refuses them with any other timestep_type
        # instead of ignoring them; the build fails if the patch does not apply.
        root = Path(__file__).resolve().parents[1]
        name = "0003-sigmoid-timestep-logit-mean.patch"
        patch_text = (root / "docker/ai-toolkit/patches" / name).read_text(encoding="utf-8")
        # The noise level 1 - t is sigmoid(mean + std * z) for z ~ N(0, 1); at mean 0 and std 1
        # t is sigmoid(z), upstream's own line.
        self.assertIn("-            t = torch.sigmoid(torch.randn((num_timesteps,), device=device))\n", patch_text)
        self.assertIn("+            t = torch.sigmoid(logit_std * torch.randn((num_timesteps,), device=device) - logit_mean)\n", patch_text)
        self.assertIn("+        self.timestep_logit_mean = float(kwargs.get('timestep_logit_mean', 0.0))\n", patch_text)
        self.assertIn("+        self.timestep_logit_std = float(kwargs.get('timestep_logit_std', 1.0))\n", patch_text)
        self.assertIn("+        if not self.timestep_logit_std > 0.0:\n", patch_text)
        # Every place that would not read them refuses them.
        self.assertIn("+            self.timestep_type != 'sigmoid'\n", patch_text)
        self.assertIn("+            or self.noise_scheduler != 'flowmatch'\n", patch_text)
        self.assertIn("+            or self.linear_timesteps\n", patch_text)
        self.assertIn("+        if self.fixed_train_sigmas is not None and (logit_mean, logit_std) != (0.0, 1.0):\n", patch_text)
        # Both callers in a sd_trainer run pass them, and only when authored.
        self.assertEqual(patch_text.count("+                        **self.train_config.timestep_logit_kwargs(),\n"), 1)
        self.assertEqual(patch_text.count("+                **train_config.timestep_logit_kwargs(),\n"), 1)
        self.assertIn("+        if (self.timestep_logit_mean, self.timestep_logit_std) == (0.0, 1.0):\n", patch_text)
        dockerfile = (root / "docker/ai-toolkit/Dockerfile").read_text(encoding="utf-8")
        self.assertIn(f"COPY docker/ai-toolkit/patches/{name} /tmp/kura-ai-toolkit-patches/{name}", dockerfile)
        self.assertIn(f"git apply --check /tmp/kura-ai-toolkit-patches/{name}", dockerfile)
        self.assertIn(f"git apply /tmp/kura-ai-toolkit-patches/{name}", dockerfile)
        self.assertIn('io.kura.patch.sigmoid-timestep="logit-mean-std-v1"', dockerfile)

    def test_sd_scripts_probe_fails_closed_for_each_checkpoint_loader(self) -> None:
        namespace = {"__name__": "__test__"}
        exec(script_source("sd_scripts_probe.py"), namespace)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            library = root / "library"
            library.mkdir()
            model_io = library / "model_io.py"
            sdxl = library / "sdxl_train_util.py"
            model_io.write_text("safe", encoding="utf-8")
            sdxl.write_text("safe", encoding="utf-8")
            self.assertEqual(namespace["symlink_compatibility"](root), {"sd_checkpoint_symlink_safe": True, "sdxl_checkpoint_symlink_safe": True})
            sdxl.write_text("os.readlink(name_or_path)", encoding="utf-8")
            self.assertFalse(namespace["symlink_compatibility"](root)["sdxl_checkpoint_symlink_safe"])
            model_io.write_text("os.path.realpath(name_or_path)", encoding="utf-8")
            self.assertFalse(namespace["symlink_compatibility"](root)["sd_checkpoint_symlink_safe"])

    def test_adapter_identity_ignores_unrelated_registry_changes(self) -> None:
        baseline = {name: adapter_source_identity(name)["value"] for name in ("ai-toolkit", "musubi-tuner")}
        original = Path.read_bytes

        def changed_registry(path):
            payload = original(path)
            return payload + (b"\n# unrelated registry entry\n" if path.name == "registry.py" else b"")

        with patch.object(Path, "read_bytes", changed_registry):
            changed = {name: adapter_source_identity(name)["value"] for name in baseline}

        self.assertEqual(baseline, changed)

    def test_adapter_identity_tracks_only_imported_shared_helper(self) -> None:
        ai_baseline = adapter_source_identity("ai-toolkit")["value"]
        musubi_baseline = adapter_source_identity("musubi-tuner")["value"]
        original = Path.read_bytes

        def changed_truthy(path):
            payload = original(path)
            if path.name == "shared.py":
                return payload.replace(b"def _truthy(value: Any)", b"def _truthy(value: Any)  ")
            return payload

        with patch.object(Path, "read_bytes", changed_truthy):
            self.assertEqual(ai_baseline, adapter_source_identity("ai-toolkit")["value"])
            self.assertNotEqual(musubi_baseline, adapter_source_identity("musubi-tuner")["value"])

    def test_adapter_identity_tracks_core_media_registry(self) -> None:
        baseline = {
            name: adapter_source_identity(name)["value"]
            for name in ("ai-toolkit", "musubi-tuner", "sd-scripts")
        }
        changed = {
            name: self._identity_with_source(name, "media_types.py", b"KNOWN_IMAGE_SUFFIXES = frozenset({", b"KNOWN_IMAGE_SUFFIXES = frozenset({ ")
            for name in baseline
        }

        for name in baseline:
            self.assertNotEqual(baseline[name], changed[name], name)

    def test_adapter_identity_tracks_backend_loader_suffix_sets(self) -> None:
        cases = (
            ("ai-toolkit", "ai_toolkit.py", b"AI_TOOLKIT_VIDEO_SUFFIXES"),
            ("musubi-tuner", "musubi_datasets.py", b"MUSUBI_VIDEO_SUFFIXES"),
            ("sd-scripts", "sd_scripts_datasets.py", b"SD_SCRIPTS_IMAGE_SUFFIXES"),
        )
        for backend, filename, marker in cases:
            with self.subTest(backend=backend):
                baseline = adapter_source_identity(backend)["value"]
                changed = self._identity_with_source(backend, filename, b"\n" + marker + b" = ", b"\n" + marker + b" =  ")
                self.assertNotEqual(baseline, changed)

    def test_adapter_identity_tracks_declared_surface(self) -> None:
        baseline = adapter_source_identity("ai-toolkit")
        adapter = BACKENDS["ai-toolkit"]
        changed_surface = BackendSurface(
            fields=adapter.surface.fields | {"future_field"},
            escape_hatches=adapter.surface.escape_hatches,
        )
        with patch.dict(BACKENDS, {"ai-toolkit": replace(adapter, surface=changed_surface)}):
            changed = adapter_source_identity("ai-toolkit")

        self.assertEqual(baseline["scope"], "selected-adapter-v3")
        self.assertNotEqual(baseline["value"], changed["value"])

    def test_musubi_adapter_identity_includes_embedded_runtime_helpers(self) -> None:
        baseline = adapter_source_identity("musubi-tuner")["value"]
        original = Path.read_bytes

        def changed_helper(path):
            payload = original(path)
            return payload + (b"changed" if path.name == "hf_download.py" else b"")

        with patch.object(Path, "read_bytes", changed_helper):
            changed = adapter_source_identity("musubi-tuner")["value"]

        self.assertNotEqual(baseline, changed)

    def test_musubi_adapter_identity_includes_video_frame_preflight(self) -> None:
        baseline = adapter_source_identity("musubi-tuner")["value"]
        original = Path.read_bytes

        def changed_helper(path):
            payload = original(path)
            return payload + (b"changed" if path.name == "musubi_dataset_assert.py" else b"")

        with patch.object(Path, "read_bytes", changed_helper):
            changed = adapter_source_identity("musubi-tuner")["value"]

        self.assertNotEqual(baseline, changed)

    def test_ai_toolkit_adapter_identity_includes_video_audio_preflight(self) -> None:
        baseline = adapter_source_identity("ai-toolkit")["value"]
        original = Path.read_bytes

        def changed_helper(path):
            payload = original(path)
            return payload + (b"changed" if path.name == "ai_toolkit_video_assert.py" else b"")

        with patch.object(Path, "read_bytes", changed_helper):
            changed = adapter_source_identity("ai-toolkit")["value"]

        self.assertNotEqual(baseline, changed)

    def test_ai_toolkit_adapter_identity_includes_dataset_profiles(self) -> None:
        baseline = adapter_source_identity("ai-toolkit")["value"]
        original = Path.read_bytes

        def changed_helper(path):
            payload = original(path)
            return payload + (b"changed" if path.name == "dataset_profiles.py" else b"")

        with patch.object(Path, "read_bytes", changed_helper):
            changed = adapter_source_identity("ai-toolkit")["value"]

        self.assertNotEqual(baseline, changed)

    def _identity_with_source(self, backend: str, filename: str, old: bytes, new: bytes) -> str:
        return self._identity_with_sources(backend, {filename: (old, new)})

    def _identity_with_sources(self, backend: str, edits: dict[str, tuple[bytes, bytes]]) -> str:
        original = Path.read_bytes

        def changed(path):
            payload = original(path)
            for filename, (old, new) in edits.items():
                if path.as_posix().endswith("/" + filename):
                    if old not in payload:
                        raise AssertionError(f"{old!r} is not in {filename}")
                    return payload.replace(old, new, 1)
            return payload

        with patch.object(Path, "read_bytes", changed):
            return adapter_source_identity(backend)["value"]

    def test_adapter_identity_follows_imports_into_shared_kura_modules(self) -> None:
        cases = (
            ("training_artifacts.py", b"def training_state_managed(", b"def  training_state_managed("),
            ("secrets.py", b"def is_secret_name(", b"def  is_secret_name("),
            ("container_scripts/__init__.py", b"def script_source(", b"def  script_source("),
            ("training_state_verify.py", b"", b"# changed\n"),
        )
        for backend in BACKENDS:
            baseline = adapter_source_identity(backend)["value"]
            for filename, old, new in cases:
                with self.subTest(backend=backend, filename=filename):
                    self.assertNotEqual(baseline, self._identity_with_source(backend, filename, old, new))

    def test_adapter_identity_ignores_code_no_adapter_reaches(self) -> None:
        cases = (
            ("musubi_probe.py", b"", b"# changed\n"),
            ("sd_scripts_probe.py", b"", b"# changed\n"),
            ("dataset_handoff.py", b"def inspect_dataset_sources(", b"def  inspect_dataset_sources("),
        )
        for backend in BACKENDS:
            baseline = adapter_source_identity(backend)["value"]
            for filename, old, new in cases:
                with self.subTest(backend=backend, filename=filename):
                    self.assertEqual(baseline, self._identity_with_source(backend, filename, old, new))

    def test_adapter_identity_refuses_imports_it_cannot_follow(self) -> None:
        state_body = b"    if frozen and not"
        aliased_script = b"from kura.container_scripts import script_source\nfrom kura.container_scripts import script_source as load_script\n"
        cases = (
            ("module import", "training_artifacts.py", state_body, b"    import kura.fsio\n" + state_body, r"training_artifacts\.py:\d+"),
            ("relative import", "training_artifacts.py", state_body, b"    from .fsio import atomic_write_text\n" + state_body, r"training_artifacts\.py:\d+"),
            ("backends submodule", "training_artifacts.py", state_body, b"    from kura.backends import shared\n" + state_body, r"training_artifacts\.py:\d+"),
            ("backends re-export", "training_artifacts.py", state_body, b"    from kura.backends import compile_sd_scripts\n" + state_body, r"training_artifacts\.py:\d+"),
            ("non-literal script", "ai_toolkit.py", b'script_source("ai_toolkit_state.py")', b"script_source(spec)", r"ai_toolkit\.py:\d+"),
            ("non-literal data file", "ai_toolkit_baseline.py", b'with_name("ai_toolkit_baseline.json")', b"with_name(BASELINE_NAME)", r"ai_toolkit_baseline\.py:\d+"),
        )
        for label, filename, old, new, location in cases:
            with self.subTest(label):
                with self.assertRaisesRegex(ValueError, location):
                    self._identity_with_source("ai-toolkit", filename, old, new)
        original = Path.read_bytes

        def aliased(path):
            payload = original(path)
            if not path.as_posix().endswith("/backends/ai_toolkit.py"):
                return payload
            payload = payload.replace(b"from kura.container_scripts import script_source\n", aliased_script, 1)
            return payload.replace(b'script_source("ai_toolkit_state.py")', b"load_script(spec)", 1)

        with patch.object(Path, "read_bytes", aliased):
            with self.assertRaisesRegex(ValueError, r"ai_toolkit\.py:\d+"):
                adapter_source_identity("ai-toolkit")

    def test_adapter_identity_refuses_registered_callables_it_cannot_walk(self) -> None:
        adapter = BACKENDS["ai-toolkit"]
        cases = (
            ("lambda", replace(adapter, display=lambda run: {})),
            ("partial", replace(adapter, display=functools.partial(_unregistered_display))),
            ("unreached function", replace(adapter, display=_unregistered_display)),
        )
        for label, changed in cases:
            with self.subTest(label):
                with patch.dict(BACKENDS, {"ai-toolkit": changed}):
                    with self.assertRaisesRegex(ValueError, "display"):
                        adapter_source_identity("ai-toolkit")

    def test_adapter_identity_follows_a_re_export_to_its_definition(self) -> None:
        baseline = adapter_source_identity("ai-toolkit")["value"]
        changed = self._identity_with_source(
            "ai-toolkit", "training_artifacts.py", b"    if frozen and not",
            b"    from kura.backends.musubi_models import _truthy\n    if frozen and not",
        )
        self.assertNotEqual(baseline, changed)

    def test_adapter_identity_hashes_top_level_statements_that_bind_no_plain_name(self) -> None:
        baseline = adapter_source_identity("ai-toolkit")["value"]
        marker = b"\nAI_TOOLKIT_VIDEO_SUFFIXES = "
        for label, statement in (
            ("subscript", b"\nAI_TOOLKIT_PINNED_MODEL_ARCHS['zzz'] = 1\n"),
            ("attribute", b"\nAI_TOOLKIT_VIDEO_SUFFIXES.zzz = 1\n"),
            ("tuple", b"\nZZZ_A, ZZZ_B = 1, 2\n"),
        ):
            with self.subTest(label):
                self.assertNotEqual(baseline, self._identity_with_source("ai-toolkit", "ai_toolkit.py", marker, statement + marker))

    def test_adapter_identity_covers_the_dataset_freeze_path(self) -> None:
        # How items.jsonl lines are split and which caption is chosen changes
        # what every trainer receives, so every adapter's identity covers it.
        cases = (
            ("dataset_handoff.py", b"def freeze_dataset_handoff(", b"def  freeze_dataset_handoff("),
            ("dataset_jsonl.py", b"def items_jsonl_rows(", b"def  items_jsonl_rows("),
        )
        for backend in BACKENDS:
            _, reached = provenance._adapter_source_parts(backend)
            self.assertIn(("kura.dataset_handoff", "freeze_dataset_handoff"), reached)
            self.assertIn(("kura.dataset_jsonl", "items_jsonl_rows"), reached)
            baseline = adapter_source_identity(backend)["value"]
            for filename, old, new in cases:
                with self.subTest(backend=backend, filename=filename):
                    self.assertNotEqual(baseline, self._identity_with_source(backend, filename, old, new))

    def test_adapter_identity_follows_script_source_through_a_re_export(self) -> None:
        re_export = ("backends/common.py", (b"from __future__ import annotations\n", b"from __future__ import annotations\n\nfrom kura.container_scripts import script_source\n"))
        imported = (b"from kura.container_scripts import script_source\n", b"from kura.backends.common import script_source\n")
        call = b'script_source("ai_toolkit_state.py")'
        original = Path.read_bytes

        def with_changed_script(path):
            payload = original(path)
            return payload + (b"# changed\n" if path.name == "ai_toolkit_state.py" else b"")

        edits = dict([re_export, ("backends/ai_toolkit.py", imported)])
        baseline = self._identity_with_sources("ai-toolkit", edits)
        with patch.object(Path, "read_bytes", with_changed_script):
            changed = self._identity_with_sources("ai-toolkit", edits)
        self.assertNotEqual(baseline, changed)

        for label, use in (
            ("non-literal call", b"script_source(spec)"),
            ("bare reference", b'getattr(script_source, "__call__")("ai_toolkit_state.py")'),
        ):
            with self.subTest(label):
                source = original(provenance._PACKAGE_ROOT / "backends" / "ai_toolkit.py")
                edited = source.replace(imported[0], imported[1], 1).replace(call, use, 1)
                with self.assertRaisesRegex(ValueError, r"ai_toolkit\.py:\d+"):
                    self._identity_with_sources("ai-toolkit", {re_export[0]: re_export[1], "backends/ai_toolkit.py": (source, edited)})

    def test_adapter_identity_refuses_a_bare_script_source_reference(self) -> None:
        with self.assertRaisesRegex(ValueError, r"ai_toolkit\.py:\d+"):
            self._identity_with_source(
                "ai-toolkit", "ai_toolkit.py", b'script_source("ai_toolkit_state.py")',
                b'getattr(script_source, "__call__")("ai_toolkit_state.py")',
            )

    def test_adapter_identity_refuses_other_uses_of_module_file(self) -> None:
        for label, new in (
            ("parent join", b'Path(__file__).parent / "ai_toolkit_baseline.json"'),
            ("bare", b'Path(str(__file__)).with_name("ai_toolkit_baseline.json")'),
        ):
            with self.subTest(label):
                with self.assertRaisesRegex(ValueError, r"ai_toolkit_baseline\.py:\d+"):
                    self._identity_with_source(
                        "ai-toolkit", "ai_toolkit_baseline.py", b'Path(__file__).with_name("ai_toolkit_baseline.json")', new,
                    )

    def test_adapter_identity_says_a_registry_definition_must_move_out_of_the_registry(self) -> None:
        state_body = b"    if frozen and not"
        with self.assertRaisesRegex(ValueError, r"training_artifacts\.py:\d+.*move BackendSurface out of kura\.backends\.registry"):
            self._identity_with_source(
                "ai-toolkit", "training_artifacts.py", state_body,
                b"    from kura.backends.registry import BackendSurface\n" + state_body,
            )
        with self.assertRaisesRegex(ValueError, "import compile_sd_scripts from the module that defines it"):
            self._identity_with_source(
                "ai-toolkit", "training_artifacts.py", state_body,
                b"    from kura.backends import compile_sd_scripts\n" + state_body,
            )

    def test_sd_scripts_adapter_identity_includes_anima_runtime_publisher(self) -> None:
        baseline = adapter_source_identity("sd-scripts")["value"]
        original = Path.read_bytes

        def changed_helper(path):
            payload = original(path)
            return payload + (b"changed" if path.name == "sd_scripts_publish_anima.py" else b"")

        with patch.object(Path, "read_bytes", changed_helper):
            changed = adapter_source_identity("sd-scripts")["value"]

        self.assertNotEqual(baseline, changed)

    def test_accelerate_adapter_identities_include_the_training_state_runner(self) -> None:
        original = Path.read_bytes

        def changed_helper(path):
            payload = original(path)
            return payload + (b"changed" if path.name == "accelerate_state.py" else b"")

        for backend in ("sd-scripts", "musubi-tuner"):
            with self.subTest(backend=backend):
                baseline = adapter_source_identity(backend)["value"]
                with patch.object(Path, "read_bytes", changed_helper):
                    changed = adapter_source_identity(backend)["value"]
                self.assertNotEqual(baseline, changed)

    def test_container_scripts_compile(self) -> None:
        for name in (
            "hf_download.py",
            "ai_toolkit_video_assert.py",
            "safetensors_validator.py",
            "prune_checkpoints.py",
            "musubi_probe.py",
            "musubi_dataset_assert.py",
            "sd_scripts_publish_anima.py",
        ):
            with self.subTest(name=name):
                compile(script_source(name), name, "exec")

    def test_ai_toolkit_audio_preflight_uses_pinned_file_item_loader(self) -> None:
        namespace = {"__name__": "__test__"}
        exec(script_source("ai_toolkit_video_assert.py"), namespace)
        calls = []

        class FakeDatasetConfig:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        class FakeAudio:
            @staticmethod
            def numel():
                return 4

        class FakeFileItem:
            def __init__(self, **kwargs):
                calls.append(("init", kwargs))
                self.audio_tensor = None

            def load_and_process_video(self, transform):
                calls.append(("load", transform))
                self.audio_tensor = FakeAudio()

        class FakeToTensor:
            pass

        class FakeRescale:
            pass

        class FakeCompose:
            def __init__(self, steps):
                self.steps = steps

        config_module = ModuleType("toolkit.config_modules")
        config_module.DatasetConfig = FakeDatasetConfig
        data_module = ModuleType("toolkit.data_transfer_object.data_loader")
        data_module.FileItemDTO = FakeFileItem
        loader_module = ModuleType("toolkit.data_loader")
        loader_module.RescaleTransform = FakeRescale
        torchvision_module = ModuleType("torchvision")
        transforms_module = ModuleType("torchvision.transforms")
        transforms_module.Compose = FakeCompose
        transforms_module.ToTensor = FakeToTensor
        torchvision_module.transforms = transforms_module
        with patch.dict(sys.modules, {
            "toolkit": ModuleType("toolkit"),
            "toolkit.config_modules": config_module,
            "toolkit.data_loader": loader_module,
            "toolkit.data_transfer_object": ModuleType("toolkit.data_transfer_object"),
            "toolkit.data_transfer_object.data_loader": data_module,
            "torchvision": torchvision_module,
            "torchvision.transforms": transforms_module,
        }):
            namespace["_probe_with_pinned_loader"](
                Path("/workspace/view/clip.mp4"),
                {"num_frames": 49, "fps": 24, "do_audio": True},
            )

        # The pinned loader cannot stack frames without its dataset's tensor
        # transform (observed in a real container: "expected Tensor ... got Image").
        transform = calls[1][1]
        self.assertIsInstance(transform, FakeCompose)
        self.assertEqual([type(step) for step in transform.steps], [FakeToTensor, FakeRescale])
        self.assertEqual(calls[0][1]["scale_to_width"], 64)

    def test_ai_toolkit_audio_preflight_records_and_rejects_missing_audio(self) -> None:
        namespace = {"__name__": "__test__"}
        exec(script_source("ai_toolkit_video_assert.py"), namespace)

        class FakeDatasetConfig:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        class FakeFileItem:
            def __init__(self, **_kwargs):
                self.audio_tensor = None

            def load_and_process_video(self, _transform):
                self.audio_tensor = None

        config_module = ModuleType("toolkit.config_modules")
        config_module.DatasetConfig = FakeDatasetConfig
        data_module = ModuleType("toolkit.data_transfer_object.data_loader")
        data_module.FileItemDTO = FakeFileItem
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            view = workspace / "runs" / "video" / "cache" / "dataset-view" / "ai-toolkit" / "tiny"
            view.mkdir(parents=True)
            (view / "clip.mp4").write_bytes(b"video")
            config = workspace / "runs" / "video" / "resolved" / "ai-toolkit.yaml"
            config.parent.mkdir(parents=True)
            config.write_text(
                "config:\n  process:\n    - datasets:\n"
                f"        - folder_path: {view}\n"
                "          num_frames: 49\n          fps: 24\n          do_audio: true\n",
                encoding="utf-8",
            )
            resolved = workspace / "runs" / "video" / "resolved"
            (resolved / "dataset-input.lock.json").write_text(json.dumps({
                "semantic": {"datasets": [{"dataset": "clips", "samples": [
                    {"id": "clip-sample"},
                ]}]},
                "views": [{"links": [{
                    "path": str((view / "clip.mp4").relative_to(workspace)),
                    "target": "/workspace/datasets/clips/clip.mp4",
                    "input_id": "opaque-input",
                    "dataset": "clips",
                    "sample": "clip-sample",
                }]}],
            }), encoding="utf-8")
            environment = {
                "KURA_WORKSPACE": str(workspace),
                "KURA_RUN_ID": "video",
                "KURA_REALIZATION_ID": "r1",
                "KURA_AI_TOOLKIT_VIDEO_SUFFIXES": frozen_suffixes(AI_TOOLKIT_VIDEO_SUFFIXES),
            }
            loader_module = ModuleType("toolkit.data_loader")
            loader_module.RescaleTransform = object
            transforms_module = ModuleType("torchvision.transforms")
            transforms_module.Compose = lambda steps: steps
            transforms_module.ToTensor = object
            torchvision_module = ModuleType("torchvision")
            torchvision_module.transforms = transforms_module
            with patch.dict(sys.modules, {
                "toolkit": ModuleType("toolkit"),
                "toolkit.config_modules": config_module,
                "toolkit.data_loader": loader_module,
                "toolkit.data_transfer_object": ModuleType("toolkit.data_transfer_object"),
                "toolkit.data_transfer_object.data_loader": data_module,
                "torchvision": torchvision_module,
                "torchvision.transforms": transforms_module,
            }), patch.dict(os.environ, environment), patch.object(
                sys, "argv", ["ai_toolkit_video_assert.py", str(config)],
            ):
                with self.assertRaisesRegex(SystemExit, "produced no usable audio tensor"):
                    namespace["main"]()

            record = json.loads(
                (workspace / "runs" / "video" / "realizations" / "r1.ai-toolkit-video-preflight.json")
                .read_text(encoding="utf-8")
            )
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["videos"][0]["status"], "unusable")
        self.assertEqual(record["videos"][0]["sample_id"], "clip-sample")
        self.assertEqual(record["videos"][0]["source"], "/workspace/datasets/clips/clip.mp4")

    def test_musubi_dataset_assert_counts_video_inputs(self) -> None:
        namespace = {"__name__": "__test__"}
        exec(script_source("musubi_dataset_assert.py"), namespace)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "sample.mp4").write_bytes(b"video")
            (root / "caption.txt").write_text("caption", encoding="utf-8")

            count = namespace["media_count"](
                root,
                MUSUBI_VIDEO_SUFFIXES,
                "video_directory",
            )

        self.assertEqual(count, 1)

    def test_musubi_video_preflight_lists_all_short_videos_and_records_measurements(self) -> None:
        namespace = {"__name__": "__test__"}
        exec(script_source("musubi_dataset_assert.py"), namespace)
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            view = workspace / "runs" / "video-run" / "cache" / "dataset-view" / "musubi" / "tiny"
            view.mkdir(parents=True)
            first = view / "first.mp4"
            second = view / "second.mp4"
            source = workspace / "datasets" / "clips"
            source.mkdir(parents=True)
            first_source = source / "one.mp4"
            second_source = source / "two.mp4"
            first_source.write_bytes(b"first")
            second_source.write_bytes(b"second")
            first.symlink_to(first_source)
            second.symlink_to(second_source)
            config = workspace / "dataset.toml"
            config.write_text(
                '[[datasets]]\nvideo_directory = "' + view.as_posix() + '"\n'
                'target_frames = [1, 25]\nsource_fps = 30.0\n',
                encoding="utf-8",
            )
            counts = {str(first): 12, str(second): 8}
            resolved = workspace / "runs" / "video-run" / "resolved"
            resolved.mkdir(parents=True)
            (resolved / "dataset-input.lock.json").write_text(json.dumps({
                "semantic": {"datasets": [{"dataset": "clips", "samples": [
                    {"id": "sample-one"}, {"id": "sample-two"},
                ]}]},
                "views": [{"links": [
                    {"path": str(first.relative_to(workspace)), "target": "/workspace/datasets/clips/one.mp4", "input_id": "opaque-one", "dataset": "clips", "sample": "sample-one"},
                    {"path": str(second.relative_to(workspace)), "target": "/workspace/datasets/clips/two.mp4", "input_id": "opaque-two", "dataset": "clips", "sample": "sample-two"},
                ]}],
            }), encoding="utf-8")
            media_utils = ModuleType("musubi_tuner.dataset.media_utils")
            calls: list[tuple[str, int, float | None, float | None]] = []

            def fake_load_video(path, start_frame, end_frame, **kwargs):
                calls.append((path, end_frame, kwargs.get("source_fps"), kwargs.get("target_fps")))
                return [object()] * counts[path]

            media_utils.load_video = fake_load_video  # type: ignore[attr-defined]
            modules = {
                "musubi_tuner": ModuleType("musubi_tuner"),
                "musubi_tuner.dataset": ModuleType("musubi_tuner.dataset"),
                "musubi_tuner.dataset.media_utils": media_utils,
            }
            env = {
                **MUSUBI_MEDIA_ENV,
                "KURA_WORKSPACE": str(workspace),
                "KURA_RUN_ID": "video-run",
                "KURA_REALIZATION_ID": "realization-1",
                "KURA_MUSUBI_ARCHITECTURE": "wan",
                "KURA_MUSUBI_TARGET_FPS": "16.0",
                "KURA_MUSUBI_FPS_RESAMPLE_MODE": "source-fps-when-declared",
                "KURA_MUSUBI_PROFILES": "wan-video",
            }
            with (
                patch.dict(sys.modules, modules),
                patch.dict(os.environ, env, clear=True),
                patch.object(sys, "argv", ["musubi_dataset_assert.py", str(config)]),
                self.assertRaises(SystemExit) as raised,
            ):
                namespace["main"]()

            message = str(raised.exception)
            self.assertIn("first.mp4: 12 converted frames", message)
            self.assertIn("second.mp4: 8 converted frames", message)
            self.assertIn("sample sample-one", message)
            self.assertIn("/workspace/datasets/clips/one.mp4", message)
            self.assertEqual(calls, [(str(first), 25, 30.0, 16.0), (str(second), 25, 30.0, 16.0)])
            record = json.loads(
                (workspace / "runs" / "video-run" / "realizations" / "realization-1.musubi-video-preflight.json").read_text(encoding="utf-8")
            )
            self.assertEqual(record["status"], "failed")
            self.assertEqual([item["effective_frames"] for item in record["videos"]], [12, 8])
            self.assertEqual(record["videos"][0]["sample_id"], "sample-one")
            self.assertEqual(record["videos"][0]["source"], "/workspace/datasets/clips/one.mp4")
            self.assertEqual(record["architecture"], "wan")
            self.assertEqual(record["target_fps"], 16.0)

    def test_musubi_video_preflight_records_success_without_resampling_when_source_fps_is_absent(self) -> None:
        namespace = {"__name__": "__test__"}
        exec(script_source("musubi_dataset_assert.py"), namespace)
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            view = workspace / "videos"
            view.mkdir()
            video = view / "enough.mp4"
            video.write_bytes(b"video")
            config = workspace / "dataset.toml"
            config.write_text(
                '[[datasets]]\nvideo_directory = "' + view.as_posix() + '"\n'
                'target_frames = [1, 25]\n',
                encoding="utf-8",
            )
            media_utils = ModuleType("musubi_tuner.dataset.media_utils")
            calls = []

            def fake_load_video(path, start_frame, end_frame, **kwargs):
                calls.append((path, start_frame, end_frame, kwargs))
                return [object()] * 25

            media_utils.load_video = fake_load_video  # type: ignore[attr-defined]
            modules = {
                "musubi_tuner": ModuleType("musubi_tuner"),
                "musubi_tuner.dataset": ModuleType("musubi_tuner.dataset"),
                "musubi_tuner.dataset.media_utils": media_utils,
            }
            env = {
                **MUSUBI_MEDIA_ENV,
                "KURA_WORKSPACE": str(workspace),
                "KURA_RUN_ID": "video-run",
                "KURA_REALIZATION_ID": "realization-2",
                "KURA_MUSUBI_ARCHITECTURE": "wan",
                "KURA_MUSUBI_TARGET_FPS": "16.0",
                "KURA_MUSUBI_FPS_RESAMPLE_MODE": "source-fps-when-declared",
                "KURA_MUSUBI_PROFILES": "wan-video",
            }
            output = io.StringIO()
            with (
                patch.dict(sys.modules, modules),
                patch.dict(os.environ, env, clear=True),
                patch.object(sys, "argv", ["musubi_dataset_assert.py", str(config)]),
                patch("sys.stdout", output),
            ):
                namespace["main"]()

            self.assertEqual(calls[0][1:3], (0, 25))
            self.assertIsNone(calls[0][3]["source_fps"])
            self.assertIsNone(calls[0][3]["target_fps"])
            self.assertEqual(calls[0][3]["bucket_reso"], (64, 64))
            record = json.loads(
                (workspace / "runs" / "video-run" / "realizations" / "realization-2.musubi-video-preflight.json").read_text(encoding="utf-8")
            )
            self.assertEqual(record["status"], "passed")
            self.assertEqual(record["videos"][0]["effective_frames"], 25)

    def test_musubi_framepack_full_preflight_rounds_and_rejects_short_video(self) -> None:
        namespace = {"__name__": "__test__"}
        exec(script_source("musubi_dataset_assert.py"), namespace)
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            video = workspace / "short.mp4"
            video.write_bytes(b"video")
            video_jsonl = workspace / "items.jsonl"
            video_jsonl.write_text(
                json.dumps({"video_path": str(video), "caption": "caption"}) + "\n",
                encoding="utf-8",
            )
            config = workspace / "dataset.toml"
            config.write_text(
                '[[datasets]]\nvideo_jsonl_file = "' + video_jsonl.as_posix() + '"\n'
                'target_frames = [37]\nframe_extraction = "full"\nmax_frames = 129\n'
                'fp_latent_window_size = 9\n',
                encoding="utf-8",
            )
            media_utils = ModuleType("musubi_tuner.dataset.media_utils")
            media_utils.load_video = lambda *_args, **_kwargs: [object()] * 36  # type: ignore[attr-defined]
            architectures = ModuleType("musubi_tuner.dataset.architectures")
            observed_architectures = []

            def round_down_frame_count(count, architecture, stride):
                observed_architectures.append(architecture)
                return 1 + ((count - 1) // stride) * stride

            architectures.round_down_frame_count = round_down_frame_count  # type: ignore[attr-defined]
            modules = {
                "musubi_tuner": ModuleType("musubi_tuner"),
                "musubi_tuner.dataset": ModuleType("musubi_tuner.dataset"),
                "musubi_tuner.dataset.media_utils": media_utils,
                "musubi_tuner.dataset.architectures": architectures,
            }
            env = {
                **MUSUBI_MEDIA_ENV,
                "KURA_WORKSPACE": str(workspace),
                "KURA_RUN_ID": "video-run",
                "KURA_REALIZATION_ID": "framepack-full",
                "KURA_MUSUBI_ARCHITECTURE": "framepack",
                "KURA_MUSUBI_NATIVE_DATASET_ARCHITECTURE": "fp",
                "KURA_MUSUBI_TARGET_FPS": "30.0",
                "KURA_MUSUBI_FPS_RESAMPLE_MODE": "source-fps-when-declared",
                "KURA_MUSUBI_PROFILES": "framepack-video",
            }
            with (
                patch.dict(sys.modules, modules),
                patch.dict(os.environ, env, clear=True),
                patch.object(sys, "argv", ["musubi_dataset_assert.py", str(config)]),
                self.assertRaisesRegex(SystemExit, r"(?s)shorter than FramePack's full-window minimum.*33 converted frames"),
            ):
                namespace["main"]()
            self.assertEqual(observed_architectures, ["fp"])

    def test_musubi_h3_video_preflight_uses_the_pinned_timestamp_resampling_path(self) -> None:
        namespace = {"__name__": "__test__"}
        exec(script_source("musubi_dataset_assert.py"), namespace)
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            video = workspace / "clip.mp4"
            video.write_bytes(b"video")
            jsonl = workspace / "items.jsonl"
            jsonl.write_text(json.dumps({"video_path": str(video), "caption": "caption"}) + "\n", encoding="utf-8")
            config = workspace / "dataset.toml"
            config.write_text(
                '[[datasets]]\nvideo_jsonl_file = "' + jsonl.as_posix() + '"\n'
                'target_frames = [124]\n',
                encoding="utf-8",
            )
            media_utils = ModuleType("musubi_tuner.dataset.media_utils")
            calls = []

            def fake_load_video(path, start_frame, end_frame, **kwargs):
                calls.append((path, start_frame, end_frame, kwargs))
                return [object()] * 124

            media_utils.load_video = fake_load_video  # type: ignore[attr-defined]
            modules = {
                "musubi_tuner": ModuleType("musubi_tuner"),
                "musubi_tuner.dataset": ModuleType("musubi_tuner.dataset"),
                "musubi_tuner.dataset.media_utils": media_utils,
            }
            env = {
                **MUSUBI_MEDIA_ENV,
                "KURA_WORKSPACE": str(workspace),
                "KURA_RUN_ID": "video-run",
                "KURA_REALIZATION_ID": "h3-realization",
                "KURA_MUSUBI_ARCHITECTURE": "minimax_h3",
                "KURA_MUSUBI_TARGET_FPS": "24.0",
                "KURA_MUSUBI_FPS_RESAMPLE_MODE": "timestamps",
                "KURA_MUSUBI_PROFILES": "h3-video-t2va",
            }
            with (
                patch.dict(sys.modules, modules),
                patch.dict(os.environ, env, clear=True),
                patch.object(sys, "argv", ["musubi_dataset_assert.py", str(config)]),
            ):
                namespace["main"]()

            self.assertEqual(calls[0][1:3], (0, 124))
            self.assertEqual(calls[0][3]["target_fps"], 24.0)
            self.assertEqual(calls[0][3]["fps_resample_mode"], "timestamps")
            self.assertNotIn("source_fps", calls[0][3])
            self.assertEqual(calls[0][3]["bucket_reso"], (64, 64))

    def test_musubi_audio_sidecar_lookup_scans_each_directory_once(self) -> None:
        namespace = {"__name__": "__test__"}
        exec(script_source("musubi_dataset_assert.py"), namespace)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for index in range(20):
                (root / f"clip{index}.mp4").write_bytes(b"video")
            (root / "clip3.wav").write_bytes(b"audio")
            (root / "clip3.txt").write_text("caption", encoding="utf-8")
            lookup = namespace["audio_sidecar_index"](frozenset({".wav"}))
            original = Path.iterdir
            scans: list[Path] = []

            def counting_iterdir(path: Path):
                scans.append(path)
                return original(path)

            with patch.object(Path, "iterdir", counting_iterdir):
                found = {index: lookup(root / f"clip{index}.mp4") for index in range(20)}

            self.assertEqual(scans, [root])
            self.assertEqual(found[3], [root / "clip3.wav"])
            self.assertTrue(all(found[index] == [] for index in found if index != 3))

    def test_musubi_h3_preflight_rejects_an_implicit_sidecar_beside_the_symlink_target(self) -> None:
        namespace = {"__name__": "__test__"}
        exec(script_source("musubi_dataset_assert.py"), namespace)
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            source = workspace / "datasets" / "clips"
            source.mkdir(parents=True)
            source_video = source / "clip.mp4"
            source_video.write_bytes(b"video")
            (source / "clip.wav").write_bytes(b"audio")
            view = workspace / "view"
            view.mkdir()
            view_video = view / "000000-hash.mp4"
            view_video.symlink_to(source_video)
            jsonl = view / "items.jsonl"
            jsonl.write_text(json.dumps({"video_path": str(view_video), "caption": "caption"}) + "\n", encoding="utf-8")
            config = workspace / "dataset.toml"
            config.write_text(
                '[[datasets]]\nvideo_jsonl_file = "' + jsonl.as_posix() + '"\n'
                'target_frames = [124]\n',
                encoding="utf-8",
            )
            media_utils = ModuleType("musubi_tuner.dataset.media_utils")
            media_utils.load_video = lambda *_args, **_kwargs: [object()] * 124  # type: ignore[attr-defined]
            modules = {
                "musubi_tuner": ModuleType("musubi_tuner"),
                "musubi_tuner.dataset": ModuleType("musubi_tuner.dataset"),
                "musubi_tuner.dataset.media_utils": media_utils,
            }
            env = {
                **MUSUBI_MEDIA_ENV,
                "KURA_WORKSPACE": str(workspace),
                "KURA_RUN_ID": "video-run",
                "KURA_REALIZATION_ID": "h3-sidecar",
                "KURA_MUSUBI_ARCHITECTURE": "minimax_h3",
                "KURA_MUSUBI_TARGET_FPS": "24.0",
                "KURA_MUSUBI_FPS_RESAMPLE_MODE": "timestamps",
                "KURA_MUSUBI_PROFILES": "h3-video-t2va",
            }
            with (
                patch.dict(sys.modules, modules),
                patch.dict(os.environ, env, clear=True),
                patch.object(sys, "argv", ["musubi_dataset_assert.py", str(config)]),
                self.assertRaisesRegex(SystemExit, "implicit same-stem audio sidecar.*clip.wav"),
            ):
                namespace["main"]()

            record = json.loads(
                (workspace / "runs" / "video-run" / "realizations" / "h3-sidecar.musubi-video-preflight.json").read_text(encoding="utf-8")
            )
            self.assertEqual(record["status"], "failed")
            self.assertIn("clip.wav", record["errors"][0]["error"])

    def test_musubi_dataset_assert_counts_symlinked_image_view(self) -> None:
        namespace = {"__name__": "__test__"}
        exec(script_source("musubi_dataset_assert.py"), namespace)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.png"
            source.write_bytes(b"image")
            view = root / "view"
            view.mkdir()
            (view / "000000-deadbeef.png").symlink_to(source)
            config = root / "dataset.toml"
            config.write_text(
                '[[datasets]]\nimage_directory = "' + view.as_posix() + '"\n',
                encoding="utf-8",
            )
            output = io.StringIO()

            with patch.dict(os.environ, MUSUBI_MEDIA_ENV, clear=True), patch.object(
                sys, "argv", ["musubi_dataset_assert.py", str(config)],
            ), patch("sys.stdout", output):
                namespace["main"]()

        self.assertIn('"images": 1', output.getvalue())

    def test_musubi_dataset_assert_dispatches_video_jsonl_and_defers_unknown_sources(self) -> None:
        namespace = {"__name__": "__test__"}
        exec(script_source("musubi_dataset_assert.py"), namespace)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video_jsonl = root / "videos.jsonl"
            video = root / "selected.mp4"
            video.write_bytes(b"video")
            video_jsonl.write_text(json.dumps({"video_path": str(video), "caption": "caption"}) + "\n", encoding="utf-8")
            config = root / "dataset.toml"
            config.write_text(
                '[[datasets]]\nvideo_jsonl_file = "' + video_jsonl.as_posix() + '"\n'
                'target_frames = [1, 25]\n'
                '[[datasets]]\nfuture_native_source = "opaque"\n',
                encoding="utf-8",
            )
            media_utils = ModuleType("musubi_tuner.dataset.media_utils")
            calls = []

            def fake_load_video(path, start_frame, end_frame, **kwargs):
                calls.append(path)
                return [object()] * 25

            media_utils.load_video = fake_load_video  # type: ignore[attr-defined]
            modules = {
                "musubi_tuner": ModuleType("musubi_tuner"),
                "musubi_tuner.dataset": ModuleType("musubi_tuner.dataset"),
                "musubi_tuner.dataset.media_utils": media_utils,
            }
            env = {
                **MUSUBI_MEDIA_ENV,
                "KURA_WORKSPACE": str(root),
                "KURA_RUN_ID": "video-run",
                "KURA_REALIZATION_ID": "jsonl-realization",
                "KURA_MUSUBI_ARCHITECTURE": "wan",
                "KURA_MUSUBI_TARGET_FPS": "16.0",
                "KURA_MUSUBI_FPS_RESAMPLE_MODE": "source-fps-when-declared",
                "KURA_MUSUBI_PROFILES": "wan-video",
            }
            with patch.dict(sys.modules, modules), patch.dict(os.environ, env, clear=True), patch.object(
                sys, "argv", ["musubi_dataset_assert.py", str(config)],
            ):
                namespace["main"]()
            self.assertEqual(calls, [str(video)])

    def test_musubi_fun_control_preflight_measures_the_jsonl_control_before_training(self) -> None:
        namespace = {"__name__": "__test__"}
        exec(script_source("musubi_dataset_assert.py"), namespace)
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            source = workspace / "datasets" / "clips"
            source.mkdir(parents=True)
            target_source = source / "target.mp4"
            control_source = source / "control.mp4"
            target_source.write_bytes(b"target")
            control_source.write_bytes(b"control")
            view = workspace / "view"
            view.mkdir()
            target = view / "target.mp4"
            control = view / "control.mp4"
            target.symlink_to(target_source)
            control.symlink_to(control_source)
            jsonl = view / "items.jsonl"
            jsonl.write_text(json.dumps({
                "video_path": str(target),
                "control_path": str(control),
                "caption": "caption",
            }) + "\n", encoding="utf-8")
            config = workspace / "dataset.toml"
            config.write_text(
                '[[datasets]]\nvideo_jsonl_file = "' + jsonl.as_posix() + '"\n'
                'target_frames = [1, 25]\n',
                encoding="utf-8",
            )
            resolved = workspace / "runs" / "video-run" / "resolved"
            resolved.mkdir(parents=True)
            (resolved / "dataset-input.lock.json").write_text(json.dumps({
                "semantic": {"datasets": [{"dataset": "clips", "samples": [{"id": "pair"}]}]},
                "views": [{"links": [
                    {
                        "path": str(target.relative_to(workspace)),
                        "target": "/workspace/datasets/clips/target.mp4",
                        "input_id": "opaque-target",
                        "dataset": "clips",
                        "sample": "pair",
                    },
                    {
                        "path": str(control.relative_to(workspace)),
                        "target": "/workspace/datasets/clips/control.mp4",
                        "input_id": "opaque-control",
                        "dataset": "clips",
                        "sample": "pair",
                    },
                ]}],
            }), encoding="utf-8")
            media_utils = ModuleType("musubi_tuner.dataset.media_utils")
            calls = []

            def fake_load_video(path, start_frame, end_frame, **kwargs):
                calls.append((path, start_frame, end_frame, kwargs))
                return [object()] * (25 if path == str(target) else 12)

            media_utils.load_video = fake_load_video  # type: ignore[attr-defined]
            modules = {
                "musubi_tuner": ModuleType("musubi_tuner"),
                "musubi_tuner.dataset": ModuleType("musubi_tuner.dataset"),
                "musubi_tuner.dataset.media_utils": media_utils,
            }
            env = {
                **MUSUBI_MEDIA_ENV,
                "KURA_WORKSPACE": str(workspace),
                "KURA_RUN_ID": "video-run",
                "KURA_REALIZATION_ID": "fun-control",
                "KURA_MUSUBI_ARCHITECTURE": "wan",
                "KURA_MUSUBI_TARGET_FPS": "16.0",
                "KURA_MUSUBI_FPS_RESAMPLE_MODE": "source-fps-when-declared",
                "KURA_MUSUBI_PROFILES": "wan-fun-control-video",
            }
            with (
                patch.dict(sys.modules, modules),
                patch.dict(os.environ, env, clear=True),
                patch.object(sys, "argv", ["musubi_dataset_assert.py", str(config)]),
            ):
                namespace["main"]()

            self.assertEqual([call[0] for call in calls], [str(target), str(control)])
            record = json.loads(
                (workspace / "runs" / "video-run" / "realizations" / "fun-control.musubi-video-preflight.json").read_text(encoding="utf-8")
            )
            self.assertEqual(record["status"], "passed")
            self.assertEqual(record["videos"][0]["control"]["video"], str(control))
            self.assertEqual(record["videos"][0]["control"]["source"], "/workspace/datasets/clips/control.mp4")
            self.assertEqual(record["videos"][0]["control"]["sample_id"], "pair")
            self.assertEqual(record["videos"][0]["control"]["loaded_frames"], 12)
            self.assertTrue(record["videos"][0]["control"]["passed"])

    def test_hf_download_child_script_compiles(self) -> None:
        module = importlib.import_module("kura.container_scripts.hf_download")

        compile(module.CHILD, "hf_download.CHILD", "exec")

    @posix_only(POSIX_PATHS)
    def test_hf_download_preflight_measures_remote_metadata_and_disk(self) -> None:
        namespace = {"__name__": "__test__"}
        exec(script_source("hf_download.py"), namespace)
        fake_hub = SimpleNamespace(
            try_to_load_from_cache=lambda *args, **kwargs: None,
            hf_hub_url=lambda **kwargs: "https://huggingface.invalid/file",
            get_hf_file_metadata=lambda *args, **kwargs: SimpleNamespace(size=1234),
        )
        item = {
            "key": "dit",
            "repo_id": "owner/model",
            "filename": "weights.safetensors",
            "link_path": "/workspace/cache/models/owner--model/dit/weights.safetensors",
        }
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory) / "hf"
            cache = home / "hub"
            mapping = json.dumps([{"container": str(cache), "workspace": "/workspace/cache/huggingface"}])
            usage = SimpleNamespace(total=10_000, used=1_000, free=9_000)
            with (
                patch.dict(os.environ, {"HF_HOME": str(home), "HF_HUB_CACHE": str(cache), "KURA_WORKSPACE_PATH_MAPS": mapping}, clear=True),
                patch.dict(sys.modules, {"huggingface_hub": fake_hub}),
                patch.object(namespace["shutil"], "disk_usage", return_value=usage),
            ):
                namespace["DOWNLOAD_RESERVE_BYTES"] = 100
                namespace["preflight_downloads"]([item])
        self.assertEqual(item["_size_bytes"], 1234)

    def test_hf_download_progress_is_scoped_and_capped_to_the_item(self) -> None:
        namespace = {"__name__": "__test__"}
        exec(script_source("hf_download.py"), namespace)

        self.assertEqual(namespace["progress_bytes"](1050, 1000, 200), 50)
        self.assertEqual(namespace["progress_bytes"](1400, 1000, 200), 200)
        self.assertEqual(namespace["progress_bytes"](900, 1000, 200), 0)

    @posix_only(POSIX_PATHS)
    def test_hf_download_progress_uses_the_hub_cache_layout(self) -> None:
        namespace = {"__name__": "__test__"}
        exec(script_source("hf_download.py"), namespace)
        item = {"repo_id": "owner/model"}

        directories = namespace["repo_cache_dirs"]("/cache/hf", item)

        self.assertEqual(
            directories,
            [
                "/cache/hf/models--owner--model",
                "/cache/hf/.locks/models--owner--model",
            ],
        )

    def test_hf_download_starts_all_model_parts_in_parallel(self) -> None:
        namespace = {"__name__": "__test__"}
        exec(script_source("hf_download.py"), namespace)
        items = [{"key": "dit"}, {"key": "vae"}, {"key": "text_encoder"}]
        seen: list[str] = []
        barrier = threading.Barrier(len(items))
        namespace["preflight_downloads"] = lambda values: None

        def observe_parallel_start(item):
            seen.append(item["key"])
            barrier.wait(timeout=2)

        namespace["run_one"] = observe_parallel_start

        with patch.object(sys, "argv", ["hf_download.py", json.dumps(items)]):
            namespace["main"]()

        self.assertCountEqual(seen, ["dit", "vae", "text_encoder"])

    def test_hf_download_caps_internal_part_concurrency(self) -> None:
        namespace = {"__name__": "__test__"}
        exec(script_source("hf_download.py"), namespace)
        observed = {}

        class ImmediateFuture:
            def result(self):
                return None

        class RecordingExecutor:
            def __init__(self, max_workers):
                observed["max_workers"] = max_workers

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def submit(self, function, item):
                function(item)
                return ImmediateFuture()

        namespace["ThreadPoolExecutor"] = RecordingExecutor
        namespace["preflight_downloads"] = lambda values: None
        namespace["run_one"] = lambda item: None
        items = [{"key": str(index)} for index in range(7)]

        with patch.object(sys, "argv", ["hf_download.py", json.dumps(items)]):
            namespace["main"]()

        self.assertEqual(observed["max_workers"], 4)

    @posix_only(POSIX_PATHS)
    def test_hf_download_retry_preserves_shared_incomplete_files(self) -> None:
        namespace = {"__name__": "__test__"}
        exec(script_source("hf_download.py"), namespace)

        class FinishedProcess:
            def __init__(self, returncode, output):
                self.returncode = returncode
                self.stdout = io.StringIO(output)

            def poll(self):
                return self.returncode

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            home = root / "hf"
            cache = home / "hub"
            repo = cache / "models--owner--model" / "blobs"
            repo.mkdir(parents=True)
            incomplete = repo / "shared.incomplete"
            incomplete.write_bytes(b"partial")
            target = repo / "complete"
            target.write_bytes(b"complete")
            link = root / "models" / "weights.safetensors"
            item = {"key": "dit", "repo_id": "owner/model", "filename": "weights.safetensors", "link_path": str(link), "_size_bytes": 8}
            mapping = json.dumps([{"container": str(cache), "workspace": "/workspace/cache/huggingface/hub"}])
            processes = [FinishedProcess(1, "temporary failure\n"), FinishedProcess(0, str(target) + "\n")]

            with (
                patch.dict(os.environ, {"HF_HOME": str(home), "HF_HUB_CACHE": str(cache), "KURA_WORKSPACE_PATH_MAPS": mapping}, clear=True),
                patch.object(namespace["subprocess"], "Popen", side_effect=processes),
                patch.object(namespace["time"], "sleep", return_value=None),
            ):
                namespace["stable_link_target"] = lambda path, link_path: path
                namespace["run_one"](item)

            self.assertEqual(incomplete.read_bytes(), b"partial")
            self.assertTrue(link.is_symlink())

    @posix_only(POSIX_PATHS)
    def test_hf_download_notices_a_finished_child_without_a_full_poll_interval(self) -> None:
        namespace = {"__name__": "__test__"}
        exec(script_source("hf_download.py"), namespace)

        class CachedHit:
            returncode = 0

            def __init__(self, output):
                self.stdout = io.StringIO(output)
                self.polls = 0

            def poll(self):
                self.polls += 1
                return None if self.polls == 1 else 0

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            home = root / "hf"
            cache = home / "hub"
            target = cache / "models--owner--model" / "blobs" / "complete"
            target.parent.mkdir(parents=True)
            target.write_bytes(b"complete")
            item = {"key": "dit", "repo_id": "owner/model", "filename": "weights.safetensors", "link_path": str(root / "models" / "weights.safetensors"), "_size_bytes": 8}
            mapping = json.dumps([{"container": str(cache), "workspace": "/workspace/cache/huggingface/hub"}])
            slept: list[float] = []
            with (
                patch.dict(os.environ, {"HF_HOME": str(home), "HF_HUB_CACHE": str(cache), "KURA_WORKSPACE_PATH_MAPS": mapping, "KURA_HF_DOWNLOAD_POLL_SEC": "15"}, clear=True),
                patch.object(namespace["subprocess"], "Popen", return_value=CachedHit(str(target) + "\n")),
                patch.object(namespace["time"], "sleep", side_effect=slept.append),
            ):
                namespace["stable_link_target"] = lambda path, link_path: path
                namespace["run_one"](item)

        self.assertLess(sum(slept), 1.0)

    def test_hf_download_hardlink_mode_preserves_named_safetensors_path(self) -> None:
        namespace = {"__name__": "__test__"}
        exec(script_source("hf_download.py"), namespace)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            blob = root / "cache" / "blobs" / "extensionless"
            blob.parent.mkdir(parents=True)
            blob.write_bytes(b"weights")
            snapshot = root / "cache" / "snapshots" / "model.safetensors"
            snapshot.parent.mkdir(parents=True)
            snapshot.symlink_to(blob)
            published = root / "models" / "model.safetensors"
            published.parent.mkdir(parents=True)

            namespace["publish_download"](
                str(snapshot),
                str(published),
                {"link_mode": "hardlink"},
            )

            self.assertFalse(published.is_symlink())
            self.assertTrue(published.samefile(blob))
            self.assertEqual(published.resolve().suffix, ".safetensors")

    @posix_only(POSIX_PATHS)
    def test_hf_download_preflight_rejects_insufficient_disk_before_download(self) -> None:
        namespace = {"__name__": "__test__"}
        exec(script_source("hf_download.py"), namespace)
        fake_hub = SimpleNamespace(
            try_to_load_from_cache=lambda *args, **kwargs: None,
            hf_hub_url=lambda **kwargs: "https://huggingface.invalid/file",
            get_hf_file_metadata=lambda *args, **kwargs: SimpleNamespace(size=1234),
        )
        item = {
            "key": "dit",
            "repo_id": "owner/model",
            "filename": "weights.safetensors",
            "link_path": "/workspace/cache/models/owner--model/dit/weights.safetensors",
        }
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory) / "hf"
            cache = home / "hub"
            mapping = json.dumps([{"container": str(cache), "workspace": "/workspace/cache/huggingface"}])
            usage = SimpleNamespace(total=1_000, used=900, free=100)
            with (
                patch.dict(os.environ, {"HF_HOME": str(home), "HF_HUB_CACHE": str(cache), "KURA_WORKSPACE_PATH_MAPS": mapping}, clear=True),
                patch.dict(sys.modules, {"huggingface_hub": fake_hub}),
                patch.object(namespace["shutil"], "disk_usage", return_value=usage),
            ):
                namespace["DOWNLOAD_RESERVE_BYTES"] = 10
                with self.assertRaisesRegex(SystemExit, "insufficient disk"):
                    namespace["preflight_downloads"]([item])

    @posix_only(POSIX_PATHS)
    def test_hf_download_preflight_names_the_user_actions_only_for_an_authentication_failure(self) -> None:
        def refusal(status_code: int) -> str:
            namespace = {"__name__": "__test__"}
            exec(script_source("hf_download.py"), namespace)
            error = RuntimeError("refused")
            error.response = SimpleNamespace(status_code=status_code)  # type: ignore[attr-defined]

            def metadata(*args: object, **kwargs: object) -> None:
                raise error

            fake_hub = SimpleNamespace(
                try_to_load_from_cache=lambda *args, **kwargs: None,
                hf_hub_url=lambda **kwargs: "https://huggingface.invalid/file",
                get_hf_file_metadata=metadata,
            )
            item = {
                "key": "dit",
                "repo_id": "owner/model",
                "filename": "weights.safetensors",
                "link_path": "/workspace/cache/models/owner--model/dit/weights.safetensors",
            }
            with tempfile.TemporaryDirectory() as directory:
                home = Path(directory) / "hf"
                cache = home / "hub"
                mapping = json.dumps([{"container": str(cache), "workspace": "/workspace/cache/huggingface"}])
                with (
                    patch.dict(os.environ, {"HF_HOME": str(home), "HF_HUB_CACHE": str(cache), "KURA_WORKSPACE_PATH_MAPS": mapping}, clear=True),
                    patch.dict(sys.modules, {"huggingface_hub": fake_hub}),
                    self.assertRaises(SystemExit) as caught,
                ):
                    namespace["preflight_downloads"]([item])
            return str(caught.exception.code)

        auth = refusal(401)
        self.assertIn("authentication failure for dit:weights.safetensors", auth)
        self.assertIn("accept its license", auth)
        self.assertIn("`kura secrets set HF_TOKEN` in their own terminal", auth)
        missing = refusal(404)
        self.assertIn("missing-artifact failure", missing)
        self.assertNotIn("HF_TOKEN", missing)

    def test_hf_download_preflight_classifies_auth_and_missing_artifact(self) -> None:
        namespace = {"__name__": "__test__"}
        exec(script_source("hf_download.py"), namespace)

        auth = RuntimeError("denied")
        auth.response = SimpleNamespace(status_code=403)  # type: ignore[attr-defined]
        missing = RuntimeError("missing")
        missing.response = SimpleNamespace(status_code=404)  # type: ignore[attr-defined]

        self.assertEqual(namespace["metadata_failure_kind"](auth), "authentication")
        self.assertEqual(namespace["metadata_failure_kind"](missing), "missing-artifact")

    def test_hf_download_preflight_classifies_connection_errors_by_class_name(self) -> None:
        namespace = {"__name__": "__test__"}
        exec(script_source("hf_download.py"), namespace)

        # huggingface_hub 0.x raises requests' ConnectionError; 1.x lets httpx's
        # ConnectError and ConnectTimeout through.
        for class_name in ("ConnectionError", "ConnectError", "ConnectTimeout", "ReadTimeout"):
            exc = type(class_name, (Exception,), {})("unreachable")
            self.assertEqual(namespace["metadata_failure_kind"](exc), "connectivity", class_name)
        self.assertEqual(namespace["metadata_failure_kind"](ValueError("bad metadata")), "metadata")

    def test_loader_rejects_unknown_script(self) -> None:
        with self.assertRaises(FileNotFoundError):
            script_source("missing.py")


class AiToolkitModelsListingTests(unittest.TestCase):
    def test_listing_leaves_out_dot_entries_and_records_size_and_mtime(self) -> None:
        from kura.container_scripts.ai_toolkit_models import write_models_record

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "ai-toolkit-models"
            (root / "moss" / "text_encoders").mkdir(parents=True)
            (root / "moss" / "text_encoders" / "te.safetensors").write_bytes(b"12345")
            (root / "top.safetensors").write_bytes(b"1")
            (root / ".cache" / "huggingface").mkdir(parents=True)
            (root / ".cache" / "huggingface" / "lock").write_bytes(b"x")
            (root / ".moss_image_download").mkdir()
            (root / ".moss_image_download" / "partial").write_bytes(b"x")
            (root / "moss" / ".hidden").write_bytes(b"x")
            os.utime(root / "top.safetensors", (1_700_000_000, 1_700_000_000))
            record_path = Path(directory) / "realizations" / "r1.ai-toolkit-models.json"

            self.assertTrue(write_models_record(str(root), str(record_path), models_path="/workspace/cache/huggingface/ai-toolkit-models", realization_id="r1"))
            record = json.loads(record_path.read_text(encoding="utf-8"))
            self.assertEqual(record["kind"], "ai_toolkit_models")
            self.assertEqual(record["realization_id"], "r1")
            self.assertEqual(record["models_path"], "/workspace/cache/huggingface/ai-toolkit-models")
            self.assertEqual(record["loaded_candidate"], "not-reported-by-trainer")
            self.assertEqual([item["path"] for item in record["files"]], ["top.safetensors", "moss/text_encoders/te.safetensors"])
            self.assertEqual(record["files"][1]["size_bytes"], 5)
            from datetime import datetime
            self.assertEqual(datetime.fromisoformat(record["files"][0]["mtime"]).timestamp(), 1_700_000_000)

            # The record is append-only: a second listing keeps the first.
            (root / "later.safetensors").write_bytes(b"1")
            self.assertFalse(write_models_record(str(root), str(record_path), models_path="x", realization_id="r1"))
            self.assertEqual(json.loads(record_path.read_text(encoding="utf-8")), record)

    def test_the_pod_runs_the_same_listing_as_source(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "models"
            root.mkdir()
            (root / "a.safetensors").write_bytes(b"ab")
            record_path = Path(directory) / "r2.ai-toolkit-models.json"
            namespace = {"__name__": "__kura_pod__"}
            exec(script_source("ai_toolkit_models.py"), namespace)
            with patch.object(sys, "argv", ["-", str(root), str(record_path), "r2"]), patch("sys.stdout", new_callable=io.StringIO):
                namespace["main"]()
            record = json.loads(record_path.read_text(encoding="utf-8"))
            self.assertEqual([(item["path"], item["size_bytes"]) for item in record["files"]], [("a.safetensors", 2)])

    def test_models_root_is_the_declared_models_path(self) -> None:
        from kura.container_scripts.ai_toolkit_models import models_root

        self.assertEqual(models_root([{"role": "model-cache", "path": "/workspace/x", "env": "MODELS_PATH"}]), "/workspace/x")
        self.assertIsNone(models_root([{"role": "backend-cache", "path": "/workspace/y", "env": "KURA_MUSUBI_CACHE"}]))
        self.assertIsNone(models_root(None))


if __name__ == "__main__":
    unittest.main()
