from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import yaml

import kura.render as render_module
from kura.monitor import collect_run_summaries
from kura.render import authored_cases, compile_render, launch_render


WORKFLOW = {
    "3": {"inputs": {"seed": 0}},
    "6": {"inputs": {"text": ""}},
    "7": {"inputs": {"text": ""}},
    "12": {"inputs": {"lora_name": "old.safetensors"}},
    "17": {"inputs": {"strength": 0.0}},
    "18": {"inputs": {"cfg": 1.0}},
    "19": {"inputs": {"image": "placeholder.png"}},
}

PATCHES = {
    "prompt": {"node": "6", "field": "inputs.text"},
    "negative_prompt": {"node": "7", "field": "inputs.text"},
    "seed": {"node": "3", "field": "inputs.seed"},
    "lora": {"node": "12", "field": "inputs.lora_name"},
    "strength": {"node": "17", "field": "inputs.strength"},
    "cfg": {"node": "18", "field": "inputs.cfg"},
}


def _digest(payload: bytes) -> str:
    return "sha256:" + hashlib.sha256(payload).hexdigest()


def _checkpoint(step: int) -> dict[str, Any]:
    return {
        "id": f"step-{step:04d}",
        "path": f"runs/train-1/outputs/model-step{step:08d}.safetensors",
        "hash": None,
    }


def _case(case_id: str, *, step: int | None, prompt: str, seed: int, strength: float, cfg: float) -> dict[str, Any]:
    row: dict[str, Any] = {
        "id": case_id,
        "values": {
            "prompt": prompt,
            "negative_prompt": "text, watermark",
            "seed": seed,
            "strength": strength,
            "cfg": cfg,
        },
        "meta": {
            "step": step,
            "prompt_role": case_id.split("-")[-1],
            "authored_by": "test",
        },
    }
    if step is not None:
        row["checkpoint"] = _checkpoint(step)
    return row


def _workspace(
    root: Path,
    *,
    cases: list[dict[str, Any]] | None,
    prompt_items: list[dict[str, Any]] | None = None,
    shared_checkpoint: dict[str, Any] | None = None,
    patches: dict[str, Any] | None = None,
) -> Path:
    run_dir = root / "runs" / "render-1"
    train_outputs = root / "runs" / "train-1" / "outputs"
    for path in (run_dir / "resolved", train_outputs, root / "workflows", root / "cases", root / "promptsets"):
        path.mkdir(parents=True, exist_ok=True)
    (train_outputs.parent / "run.yaml").write_text("id: train-1\ntype: train\n", encoding="utf-8")
    (root / "workspace.yaml").write_text(
        yaml.safe_dump({
            "comfyui": {
                "lora_dir": str(root / "comfyui" / "models" / "loras"),
                "input_dir": str(root / "comfyui" / "input"),
            },
        }),
        encoding="utf-8",
    )
    (root / "workflows" / "wf.json").write_text(json.dumps(WORKFLOW), encoding="utf-8")
    inputs: dict[str, Any] = {
        "train_run": "train-1",
        "workflow": {"path": "workflows/wf.json", "digest": None},
    }
    if cases is not None:
        cases_path = root / "cases" / "render.jsonl"
        cases_path.write_text("".join(json.dumps(row) + "\n" for row in cases), encoding="utf-8")
        inputs["cases"] = {"path": "cases/render.jsonl", "digest": None}
    if prompt_items is not None:
        promptset_path = root / "promptsets" / "prompts.jsonl"
        promptset_path.write_text("".join(json.dumps(row) + "\n" for row in prompt_items), encoding="utf-8")
        inputs["promptset"] = {"path": "promptsets/prompts.jsonl", "digest": None}
    if shared_checkpoint is not None:
        inputs["checkpoint"] = shared_checkpoint
    run = {
        "schema_version": 1,
        "id": "render-1",
        "type": "render",
        "inputs": inputs,
        "generator": {"name": "comfyui", "endpoint": ""},
        "executor": {"name": "local"},
        "workflow_patches": patches if patches is not None else PATCHES,
        "render": {"output_dir": "samples/images", "timeout_sec": 5, "default_seed": None},
    }
    (run_dir / "run.yaml").write_text(yaml.safe_dump(run, sort_keys=False), encoding="utf-8")
    (run_dir / "status.json").write_text(json.dumps({"state": "draft"}), encoding="utf-8")
    return run_dir


def _write_checkpoint(root: Path, checkpoint: dict[str, Any], payload: bytes) -> None:
    path = root / checkpoint["path"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def _resolved_cases(run_dir: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in (run_dir / "resolved" / "cases.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


class RenderCasesCompileTests(unittest.TestCase):
    def test_a_new_promptset_render_is_refused_at_compile(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_dir = _workspace(
                root,
                cases=None,
                prompt_items=[{"id": "legacy", "prompt": "legacy", "seeds": [1], "strength": 1.0, "cfg": 4.0}],
            )
            with self.assertRaisesRegex(ValueError, "inputs.promptset is replaced by inputs.cases"):
                compile_render(root, run_dir)
            self.assertFalse((run_dir / "resolved" / "cases.jsonl").exists())

    def test_a_missing_input_file_is_named_with_the_path_looked_for(self) -> None:
        for name, path in (("workflow", "workflows/wf.json"), ("cases", "cases/render.jsonl")):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                run_dir = _workspace(root, cases=[_case("a", step=None, prompt="first", seed=1, strength=1.0, cfg=4.0)])
                (root / path).unlink()
                with self.assertRaises(ValueError) as raised:
                    compile_render(root, run_dir)
                message = str(raised.exception)
                self.assertIn(f"render inputs.{name}.path: {path} does not exist", message)
                self.assertIn("relative to the workspace", message)
                other = "cases" if name == "workflow" else "workflow"
                self.assertNotIn(f"inputs.{other}.path", message)

    def test_checkpoint_id_must_identify_one_artifact_across_cases(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [
                _case("a", step=200, prompt="first", seed=1, strength=1.0, cfg=4.0),
                _case("b", step=400, prompt="second", seed=2, strength=1.0, cfg=4.0),
            ]
            rows[1]["checkpoint"]["id"] = rows[0]["checkpoint"]["id"]
            run_dir = _workspace(root, cases=rows)
            _write_checkpoint(root, rows[0]["checkpoint"], b"first")
            _write_checkpoint(root, rows[1]["checkpoint"], b"second")

            with self.assertRaisesRegex(ValueError, "one checkpoint id must map to one path and hash"):
                compile_render(root, run_dir)

    def test_compile_freezes_closed_cases_and_checkpoint_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            authored_cases = [
                _case("step0200-reconstruction", step=200, prompt="learned outfit", seed=42, strength=1.0, cfg=4.0),
                _case("step0400-transfer", step=400, prompt="everyday clothes", seed=43, strength=0.8, cfg=6.0),
            ]
            run_dir = _workspace(root, cases=authored_cases)
            _write_checkpoint(root, authored_cases[0]["checkpoint"], b"weights-200")
            _write_checkpoint(root, authored_cases[1]["checkpoint"], b"weights-400")
            authored_run = (run_dir / "run.yaml").read_bytes()
            authored_jsonl = (root / "cases" / "render.jsonl").read_bytes()

            compile_render(root, run_dir)

            self.assertEqual((run_dir / "run.yaml").read_bytes(), authored_run)
            self.assertEqual((root / "cases" / "render.jsonl").read_bytes(), authored_jsonl)
            cases = _resolved_cases(run_dir)
            self.assertEqual([row["index"] for row in cases], [1, 2])
            self.assertEqual([row["id"] for row in cases], ["step0200-reconstruction", "step0400-transfer"])
            self.assertEqual(cases[0]["values"], authored_cases[0]["values"])
            self.assertEqual(cases[0]["meta"], authored_cases[0]["meta"])
            self.assertEqual(cases[0]["checkpoint"]["path"], authored_cases[0]["checkpoint"]["path"])
            self.assertEqual(cases[0]["checkpoint"]["hash"], _digest(b"weights-200"))
            self.assertEqual(cases[1]["checkpoint"]["hash"], _digest(b"weights-400"))
            manifest = yaml.safe_load((run_dir / "resolved" / "manifest.lock.yaml").read_text(encoding="utf-8"))
            self.assertEqual(manifest["inputs"]["cases"]["digest"], _digest(authored_jsonl))

    def test_cases_can_use_a_shared_checkpoint_or_be_checkpointless(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [
                _case("a", step=None, prompt="first", seed=1, strength=1.0, cfg=4.0),
                _case("b", step=None, prompt="second", seed=2, strength=0.8, cfg=5.0),
            ]
            shared = _checkpoint(1800)
            run_dir = _workspace(root, cases=rows, shared_checkpoint=shared)
            _write_checkpoint(root, shared, b"shared")
            compile_render(root, run_dir)
            resolved = _resolved_cases(run_dir)
            self.assertEqual([row["checkpoint"]["path"] for row in resolved], [shared["path"], shared["path"]])
            self.assertEqual({row["checkpoint"]["hash"] for row in resolved}, {_digest(b"shared")})

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_dir = _workspace(root, cases=rows, shared_checkpoint=None, patches={key: value for key, value in PATCHES.items() if key != "lora"})
            compile_render(root, run_dir)
            self.assertTrue(all("checkpoint" not in row for row in _resolved_cases(run_dir)))

    def test_a_checkpoint_shared_by_cases_is_hashed_once_and_streamed(self) -> None:
        # A checkpoint is often gigabytes: read it in pieces, once per compile, however many cases use it.
        import kura.render as render

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [_case(name, step=None, prompt=name, seed=index, strength=1.0, cfg=4.0) for index, name in enumerate("abc")]
            shared = _checkpoint(1800)
            run_dir = _workspace(root, cases=rows, shared_checkpoint=shared)
            _write_checkpoint(root, shared, b"shared")
            original_read_bytes = Path.read_bytes

            def read_bytes(path: Path) -> bytes:
                if path.suffix == ".safetensors":
                    raise AssertionError("read the whole checkpoint")
                return original_read_bytes(path)

            with patch("kura.render.digest", wraps=render.digest) as hashed, patch.object(Path, "read_bytes", read_bytes):
                compile_render(root, run_dir)
            self.assertEqual(sum(1 for call in hashed.call_args_list if Path(call.args[0]).name == Path(shared["path"]).name), 1)
            self.assertEqual({row["checkpoint"]["hash"] for row in _resolved_cases(run_dir)}, {_digest(b"shared")})

    def test_sidecar_lora_insert_allows_baseline_and_lora_cases_in_one_queue(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            baseline = _case("baseline", step=None, prompt="same", seed=42, strength=1.0, cfg=4.0)
            lora = _case("lora", step=1800, prompt="same", seed=42, strength=1.0, cfg=4.0)
            patches = {key: value for key, value in PATCHES.items() if key != "lora"}
            run_dir = _workspace(root, cases=[baseline, lora], patches=patches)
            (root / "workflows" / "wf.kura.yaml").write_text(
                "lora_insert:\n  kind: model_only\n  model_node: '12'\n",
                encoding="utf-8",
            )
            _write_checkpoint(root, lora["checkpoint"], b"lora")

            compile_render(root, run_dir)

            resolved = _resolved_cases(run_dir)
            self.assertNotIn("checkpoint", resolved[0])
            self.assertEqual(resolved[1]["checkpoint"]["hash"], _digest(b"lora"))

    def _lora_strength_workspace(self, root: Path, *, sidecar: bool = True) -> Path:
        lora = _case("lora", step=1800, prompt="same", seed=42, strength=1.0, cfg=4.0)
        patches = {key: value for key, value in PATCHES.items() if key != "lora"}
        run_dir = _workspace(root, cases=[lora], patches=patches)
        if sidecar:
            (root / "workflows" / "wf.kura.yaml").write_text("lora_insert:\n  kind: model_only\n  model_node: '12'\n", encoding="utf-8")
        _write_checkpoint(root, lora["checkpoint"], b"lora")
        return run_dir

    @staticmethod
    def _give_lora_node_strengths(root: Path, value: Any) -> None:
        path = next((root / "workflows").glob("*.json"))
        workflow = json.loads(path.read_text(encoding="utf-8"))
        workflow["12"]["inputs"].update({"strength_model": value, "strength_clip": value})
        path.write_text(json.dumps(workflow), encoding="utf-8")

    @staticmethod
    def _edit_run(run_dir: Path, change) -> None:
        run = yaml.safe_load((run_dir / "run.yaml").read_text(encoding="utf-8"))
        change(run)
        (run_dir / "run.yaml").write_text(yaml.safe_dump(run), encoding="utf-8")

    def test_render_lora_strength_sets_the_inserted_loras_strength(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_dir = self._lora_strength_workspace(root)
            self._edit_run(run_dir, lambda run: run.setdefault("render", {}).update({"lora_strength": 1.0}))
            compile_render(root, run_dir)
            frozen = yaml.safe_load((run_dir / "resolved" / "manifest.lock.yaml").read_text(encoding="utf-8"))
            self.assertEqual(frozen["lora_insert"]["strength_model"], 1.0)
            patched = render_module.insert_lora_loader({"12": {"class_type": "UNETLoader", "inputs": {}}}, frozen["lora_insert"], "x.safetensors")
            inserted = [node for node in patched.values() if node.get("class_type") == "LoraLoaderModelOnly"]
            self.assertEqual(inserted[0]["inputs"]["strength_model"], 1.0)

    def test_a_bound_lora_renders_at_0_8_unless_the_run_sets_a_strength(self) -> None:
        for authored, expected in ((None, 0.8), (1.0, 1.0)):
            with self.subTest(authored=authored), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                case = _case("lora", step=1800, prompt="same", seed=42, strength=1.0, cfg=4.0)
                run_dir = _workspace(root, cases=[case])
                _write_checkpoint(root, case["checkpoint"], b"lora")
                self._give_lora_node_strengths(root, 1.3)
                if authored is not None:
                    self._edit_run(run_dir, lambda run: run.setdefault("render", {}).update({"lora_strength": authored}))
                compile_render(root, run_dir)
                frozen = yaml.safe_load((run_dir / "resolved" / "manifest.lock.yaml").read_text(encoding="utf-8"))
                self.assertEqual(frozen["render"]["lora_strength"], expected)

    def test_a_strength_that_cannot_reach_a_linked_input_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            case = _case("lora", step=1800, prompt="same", seed=42, strength=1.0, cfg=4.0)
            run_dir = _workspace(root, cases=[case])
            _write_checkpoint(root, case["checkpoint"], b"lora")
            self._give_lora_node_strengths(root, ["99", 0])
            self._edit_run(run_dir, lambda run: run.setdefault("render", {}).update({"lora_strength": 1.0}))
            with self.assertRaisesRegex(ValueError, "cannot reach"):
                compile_render(root, run_dir)

    def test_a_compiled_fact_in_run_yaml_is_refused_not_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_dir = self._lora_strength_workspace(root)
            self._edit_run(run_dir, lambda run: run.update({"lora_insert": {"kind": "model_only", "model_node": "12", "strength_model": 1.0}}))
            with self.assertRaisesRegex(ValueError, "render.lora_strength"):
                compile_render(root, run_dir)
            self.assertFalse((run_dir / "resolved" / "manifest.lock.yaml").exists())

    def test_unknown_render_settings_and_a_strength_without_an_inserted_lora_are_refused(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_dir = self._lora_strength_workspace(root)
            self._edit_run(run_dir, lambda run: run.setdefault("render", {}).update({"strength": 1.0}))
            with self.assertRaisesRegex(ValueError, "render.strength is not a render run setting"):
                compile_render(root, run_dir)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_dir = self._lora_strength_workspace(root, sidecar=False)
            self._edit_run(run_dir, lambda run: run.setdefault("render", {}).update({"lora_strength": 1.0}))
            with self.assertRaisesRegex(ValueError, "neither inserts"):
                compile_render(root, run_dir)

    def test_compile_requires_one_case_source_and_a_closed_cases_descriptor(self) -> None:
        malformed = (
            (None, "requires inputs.cases"),
            ("cases/render.jsonl", "mapping"),
            ({"path": None, "digest": None}, "path"),
            ({"path": 7, "digest": None}, "path"),
            ({"path": "", "digest": None}, "path"),
            ({"path": "   ", "digest": None}, "path"),
            ({"path": "cases/render.jsonl", "digest": None, "ignored": True}, "ignored"),
            ({"path": "cases/render.jsonl", "digest": 7}, "digest"),
        )
        for descriptor, expected in malformed:
            with self.subTest(descriptor=descriptor), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                run_dir = _workspace(
                    root,
                    cases=[_case("a", step=None, prompt="first", seed=1, strength=1.0, cfg=4.0)],
                    patches={key: value for key, value in PATCHES.items() if key != "lora"},
                )
                run_path = run_dir / "run.yaml"
                run = yaml.safe_load(run_path.read_text(encoding="utf-8"))
                if descriptor is None:
                    run["inputs"].pop("cases")
                else:
                    run["inputs"]["cases"] = descriptor
                run_path.write_text(yaml.safe_dump(run, sort_keys=False), encoding="utf-8")
                with self.assertRaises(ValueError) as caught:
                    compile_render(root, run_dir)
                self.assertIn(expected, str(caught.exception).lower())
                self.assertFalse((run_dir / "resolved" / "cases.jsonl").exists())

    def test_case_checkpoint_and_nonempty_shared_checkpoint_are_ambiguous(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shared = _checkpoint(1800)
            row = _case("a", step=200, prompt="first", seed=1, strength=1.0, cfg=4.0)
            run_dir = _workspace(root, cases=[row], shared_checkpoint=shared)
            with self.assertRaises(ValueError) as caught:
                compile_render(root, run_dir)
            self.assertIn("checkpoint", str(caught.exception).lower())
            self.assertIn("case", str(caught.exception).lower())

    def test_an_empty_shared_checkpoint_is_refused_instead_of_meaning_none(self) -> None:
        for placeholder in ({}, {"path": ""}, {"path": "", "hash": None}):
            with self.subTest(placeholder=placeholder), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                row = _case("a", step=200, prompt="first", seed=1, strength=1.0, cfg=4.0)
                run_dir = _workspace(root, cases=[row], shared_checkpoint=placeholder)
                _write_checkpoint(root, row["checkpoint"], b"weights")
                with self.assertRaisesRegex(ValueError, "inputs.checkpoint.path must be a non-empty path"):
                    compile_render(root, run_dir)

    def test_a_render_evaluates_the_checkpoint_its_record_names(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row = _case("a", step=200, prompt="first", seed=1, strength=1.0, cfg=4.0)
            row["checkpoint"]["hash"] = "sha256:" + "0" * 64
            run_dir = _workspace(root, cases=[row])
            _write_checkpoint(root, row["checkpoint"], b"weights")
            with self.assertRaisesRegex(ValueError, "checkpoint hash .* does not match"):
                compile_render(root, run_dir)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row = _case("a", step=200, prompt="first", seed=1, strength=1.0, cfg=4.0)
            run_dir = _workspace(root, cases=[row])
            with self.assertRaisesRegex(ValueError, "is not a file"):
                compile_render(root, run_dir)

    def test_a_checkpoint_kura_cannot_stage_is_refused_not_passed_as_a_lora_name(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row = _case("a", step=200, prompt="first", seed=1, strength=1.0, cfg=4.0)
            run_dir = _workspace(root, cases=[row])
            _write_checkpoint(root, row["checkpoint"], b"weights")
            (root / "workspace.yaml").write_text("comfyui:\n  input_dir: comfyui/input\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "set comfyui.lora_dir"):
                compile_render(root, run_dir)

    def test_a_base_model_checkpoint_binding_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row = _case("a", step=200, prompt="first", seed=1, strength=1.0, cfg=4.0)
            run_dir = _workspace(root, cases=[row])
            _write_checkpoint(root, row["checkpoint"], b"weights")
            run = yaml.safe_load((run_dir / "run.yaml").read_text(encoding="utf-8"))
            run["workflow_patches"]["checkpoint"] = {"node": "4", "field": "inputs.ckpt_name"}
            (run_dir / "run.yaml").write_text(yaml.safe_dump(run), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "choose the base model in the workflow itself"):
                compile_render(root, run_dir)

    def test_stage_cleanup_never_leaves_its_base_for_an_old_manifest(self) -> None:
        from kura.render import remove_leftover_stages

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_dir = root / "runs" / "render-1"
            (run_dir / "resolved").mkdir(parents=True)
            outside = root / "shared" / "render-1-keep.safetensors"
            outside.parent.mkdir()
            outside.write_bytes(b"x")
            (root / "loras").mkdir()
            (run_dir / "resolved" / "manifest.lock.yaml").write_text(
                "comfyui:\n  lora_dir: loras\n  lora_stage_subdir: ../shared\n", encoding="utf-8")
            remove_leftover_stages(root, run_dir)
            self.assertTrue(outside.exists())

    def test_stage_settings_an_older_kura_froze_are_read_as_it_read_them(self) -> None:
        from kura.render import _lora_stage_plan, _model_patch_stage_plan, remove_leftover_stages

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_dir = root / "runs" / "render-1"
            (run_dir / "resolved").mkdir(parents=True)
            checkpoint = root / "runs" / "train-1" / "lora.safetensors"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b"weights")
            record = {"id": "c", "path": "runs/train-1/lora.safetensors"}
            frozen = {
                "workflow_patches": {"lora": {"node": "12", "field": "inputs.lora_name"}, "model_patch": {"node": "9", "field": "inputs.name"}},
                "comfyui": {
                    "lora_dir": "loras", "lora_stage_subdir": None, "lora_stage_cleanup": "Keep", "lora_stage_mode": "copy",
                    "model_patches_dir": "patches", "model_patch_stage_subdir": "", "model_patch_stage_cleanup": "Remove_After_Render",
                    "model_patch_stage_mode": "copy",
                },
            }
            lora = _lora_stage_plan(root, run_dir, frozen, record)
            self.assertEqual((lora["lora_name"].split("/")[0], lora["cleanup"]), ("Kura_tmp", "keep"))
            patch_plan = _model_patch_stage_plan(root, run_dir, frozen, record)
            self.assertEqual((patch_plan["model_patch_name"].split("/")[0], patch_plan["cleanup"]), ("Kura_tmp", "remove_after_render"))
            kept = root / "loras" / "Kura_tmp" / "render-1-a.safetensors"
            kept.parent.mkdir(parents=True)
            kept.write_bytes(b"x")
            (run_dir / "resolved" / "manifest.lock.yaml").write_text(
                "comfyui:\n  lora_dir: loras\n  lora_stage_subdir: null\n  lora_stage_cleanup: Keep\n", encoding="utf-8")
            remove_leftover_stages(root, run_dir)
            self.assertTrue(kept.exists())
            (run_dir / "resolved" / "manifest.lock.yaml").write_text(
                "comfyui:\n  lora_dir: loras\n  lora_stage_subdir: null\n", encoding="utf-8")
            remove_leftover_stages(root, run_dir)
            self.assertFalse(kept.exists())

    def test_a_render_an_older_kura_froze_with_lora_stage_off_is_refused_not_staged(self) -> None:
        from kura.render import _lora_stage_plan

        frozen = {"workflow_patches": {"lora": {"node": "12", "field": "inputs.lora_name"}}, "render": {"lora_stage": False}, "comfyui": {"lora_dir": "loras"}}
        with self.assertRaisesRegex(ValueError, "render.lora_stage off.*create a new render run"):
            _lora_stage_plan(Path("."), Path("runs/render-1"), frozen, {"id": "c", "path": "runs/train-1/lora.safetensors"})

    def test_render_lora_stage_is_not_a_setting(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row = _case("a", step=200, prompt="first", seed=1, strength=1.0, cfg=4.0)
            run_dir = _workspace(root, cases=[row])
            run = yaml.safe_load((run_dir / "run.yaml").read_text(encoding="utf-8"))
            run.setdefault("render", {})["lora_stage"] = "off"
            (run_dir / "run.yaml").write_text(yaml.safe_dump(run), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "render.lora_stage is not a render run setting"):
                compile_render(root, run_dir)

    def test_compile_refuses_an_empty_workspace_setting(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row = _case("a", step=200, prompt="first", seed=1, strength=1.0, cfg=4.0)
            run_dir = _workspace(root, cases=[row])
            (root / "workspace.yaml").write_text("comfyui:\n  lora_dir: ''\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "comfyui.lora_dir is empty; delete the line"):
                compile_render(root, run_dir)

    def test_compile_rejects_malformed_case_rows_before_freezing(self) -> None:
        good_values = {"prompt": "x", "negative_prompt": "", "seed": 1, "strength": 1.0, "cfg": 4.0}
        malformed = (
            ({"id": "a", "values": good_values, "ignored": True}, "ignored"),
            ({"values": good_values}, "id"),
            ({"id": "../a", "values": good_values}, "safe"),
            ({"id": "a"}, "values"),
            ({"id": "a", "values": []}, "mapping"),
            ({"id": "a", "values": good_values, "meta": []}, "meta"),
            ({"id": "a", "values": good_values, "checkpoint": "model.safetensors"}, "checkpoint"),
            ({"id": "a", "values": good_values, "checkpoint": {"path": "x", "hash": None, "ignored": True}}, "ignored"),
        )
        for row, expected in malformed:
            with self.subTest(row=row), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                run_dir = _workspace(root, cases=[row])
                with self.assertRaises(ValueError) as caught:
                    compile_render(root, run_dir)
                self.assertIn(expected, str(caught.exception).lower())
                self.assertFalse((run_dir / "resolved" / "cases.jsonl").exists())

    def test_authored_case_id_errors_name_the_cases_surface(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cases.jsonl"
            path.write_text(json.dumps({"values": {}}) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, r"cases:1: id is required"):
                authored_cases(path)

            path.write_text(json.dumps({"id": "../bad", "values": {}}) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, r"cases:1: id must be a single safe file name"):
                authored_cases(path)

    def test_compile_rejects_duplicate_ids_and_unknown_values(self) -> None:
        scenarios = (
            ([
                _case("same", step=None, prompt="x", seed=1, strength=1.0, cfg=4.0),
                _case("same", step=None, prompt="y", seed=2, strength=1.0, cfg=4.0),
            ], PATCHES, "duplicate"),
            ([{"id": "a", "values": {"prompt": "x", "seed": 1, "strength": 1.0, "cfg": 4.0, "unknown": 7}}], PATCHES, "unknown"),
        )
        for rows, patches, expected in scenarios:
            with self.subTest(expected=expected), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                run_dir = _workspace(root, cases=rows, patches=patches)
                with self.assertRaises(ValueError) as caught:
                    compile_render(root, run_dir)
                self.assertIn(expected, str(caught.exception).lower())

    def test_compile_requires_every_authored_value_to_have_a_workflow_binding(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row = _case("a", step=None, prompt="x", seed=1, strength=1.0, cfg=4.0)
            patches = {key: value for key, value in PATCHES.items() if key != "cfg"}
            run_dir = _workspace(root, cases=[row], patches=patches)
            with self.assertRaises(ValueError) as caught:
                compile_render(root, run_dir)
            self.assertIn("cfg", str(caught.exception))
            self.assertFalse((run_dir / "resolved" / "cases.jsonl").exists())

    def test_compile_rejects_unknown_workflow_fixed_names_first(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_dir = _workspace(
                root,
                cases=[_case("a", step=None, prompt="x", seed=1, strength=1.0, cfg=4.0)],
            )
            run_path = run_dir / "run.yaml"
            run = yaml.safe_load(run_path.read_text(encoding="utf-8"))
            run["render"]["workflow_fixed"] = ["width"]
            run_path.write_text(yaml.safe_dump(run, sort_keys=False), encoding="utf-8")

            with self.assertRaisesRegex(
                ValueError,
                r"workflow_fixed only accepts .*remove: width",
            ):
                compile_render(root, run_dir)

    def test_compile_normalizes_null_workflow_patches(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_dir = _workspace(root, cases=[{"id": "fixed", "values": {}}], patches={})
            run_path = run_dir / "run.yaml"
            run = yaml.safe_load(run_path.read_text(encoding="utf-8"))
            run["workflow_patches"] = None
            run["render"]["workflow_fixed"] = ["prompt", "negative_prompt", "seed"]
            run_path.write_text(yaml.safe_dump(run, sort_keys=False), encoding="utf-8")

            compile_render(root, run_dir)

            manifest = yaml.safe_load(
                (run_dir / "resolved" / "manifest.lock.yaml").read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["workflow_patches"], {})

    def test_compile_rejects_non_mapping_falsy_workflow_patches(self) -> None:
        for patches in ([], False, 0, ""):
            with self.subTest(patches=patches), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                run_dir = _workspace(root, cases=[{"id": "fixed", "values": {}}], patches={})
                run_path = run_dir / "run.yaml"
                run = yaml.safe_load(run_path.read_text(encoding="utf-8"))
                run["workflow_patches"] = patches
                run["render"]["workflow_fixed"] = ["prompt", "negative_prompt", "seed"]
                run_path.write_text(yaml.safe_dump(run, sort_keys=False), encoding="utf-8")

                with self.assertRaisesRegex(
                    ValueError,
                    r"workflow_patches must be a mapping",
                ):
                    compile_render(root, run_dir)
                self.assertFalse((run_dir / "resolved" / "cases.jsonl").exists())


class RenderCasesLaunchTests(unittest.TestCase):
    def test_launch_uses_resolved_cases_and_records_case_and_applied_values(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            authored = [
                _case("step0200-reconstruction", step=200, prompt="learned outfit", seed=42, strength=1.0, cfg=4.0),
                _case("step0400-transfer", step=400, prompt="everyday clothes", seed=43, strength=0.8, cfg=6.0),
            ]
            run_dir = _workspace(root, cases=authored)
            for index, row in enumerate(authored):
                _write_checkpoint(root, row["checkpoint"], f"weights-{index}".encode())
            compile_render(root, run_dir)
            frozen = _resolved_cases(run_dir)
            (root / "cases" / "render.jsonl").write_text(
                json.dumps(_case("changed", step=None, prompt="must not render", seed=999, strength=9.0, cfg=9.0)) + "\n",
                encoding="utf-8",
            )
            queued: list[dict[str, Any]] = []
            progress_seen_before_second: list[dict[str, Any]] = []
            lora_dir = root / "comfyui" / "models" / "loras"

            class FakeClient:
                def __init__(self, endpoint: str, timeout: int) -> None:
                    pass

                def lora_names(self) -> set[str]:
                    return {f"Kura_tmp/{path.name}" for path in (lora_dir / "Kura_tmp").glob("*")}

                def queue(self, workflow: dict[str, Any]) -> str:
                    if queued:
                        progress_seen_before_second.append(json.loads((run_dir / "status.json").read_text(encoding="utf-8")))
                    queued.append(workflow)
                    return f"prompt-{len(queued)}"

                def wait(self, prompt_id: str) -> list[dict[str, Any]]:
                    if prompt_id == "prompt-1":
                        return [
                            {"filename": "first.png", "subfolder": "", "type": "output"},
                            {"filename": "second.png", "subfolder": "", "type": "output"},
                        ]
                    return [{"filename": "only.png", "subfolder": "", "type": "output"}]

                def download(self, image: dict[str, Any]) -> bytes:
                    return b"png"

            with patch("kura.render.ComfyUIClient", FakeClient):
                self.assertEqual(launch_render(root, run_dir, endpoint_override="http://127.0.0.1:8188"), 0)

            self.assertEqual(len(queued), 2)
            self.assertEqual([workflow["6"]["inputs"]["text"] for workflow in queued], ["learned outfit", "everyday clothes"])
            self.assertEqual([workflow["3"]["inputs"]["seed"] for workflow in queued], [42, 43])
            self.assertEqual([workflow["17"]["inputs"]["strength"] for workflow in queued], [1.0, 0.8])
            self.assertEqual([workflow["18"]["inputs"]["cfg"] for workflow in queued], [4.0, 6.0])
            self.assertEqual(progress_seen_before_second[0]["last_step"], 1)
            self.assertEqual(progress_seen_before_second[0]["total_steps"], 2)
            self.assertEqual(progress_seen_before_second[0]["current_case_id"], "step0400-transfer")

            records = [json.loads(line) for line in (run_dir / "samples" / "images.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(records), 3)
            self.assertEqual([record["case"]["id"] for record in records], ["step0200-reconstruction", "step0200-reconstruction", "step0400-transfer"])
            self.assertEqual(records[0]["case"], frozen[0])
            self.assertEqual(records[1]["case"], frozen[0])
            self.assertEqual(records[2]["case"], frozen[1])
            self.assertEqual(records[0]["case"]["values"], authored[0]["values"])
            self.assertEqual(
                {key: records[0]["applied_values"][key] for key in ("prompt", "negative_prompt", "seed", "strength", "cfg")},
                authored[0]["values"],
            )
            self.assertTrue(records[0]["applied_values"]["lora"].startswith("Kura_tmp/"))
            final_status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
            self.assertEqual((final_status["last_step"], final_status["total_steps"]), (2, 2))
            self.assertIsNone(final_status["current_case_id"])
            realization = json.loads((run_dir / final_status["last_realization"]).read_text(encoding="utf-8"))
            self.assertEqual(realization["completed_case_count"], 2)
            self.assertEqual(len(realization["checkpoints"]), 2)
            self.assertEqual(
                [item["hash"] for item in realization["checkpoints"]],
                [_digest(b"weights-0"), _digest(b"weights-1")],
            )
            self.assertTrue(all(item["comfyui_lora_name"].startswith("Kura_tmp/") for item in realization["checkpoints"]))
            self.assertTrue(all(item["lora_stage"] for item in realization["checkpoints"]))

    def test_applied_values_distinguish_frozen_and_staged_image_names(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row = _case("controlled", step=None, prompt="first", seed=1, strength=1.0, cfg=4.0)
            row["values"]["control_image"] = "a/control.png"
            patches = {
                **{key: value for key, value in PATCHES.items() if key != "lora"},
                "control_image": {"node": "19", "field": "inputs.image", "type": "image"},
            }
            run_dir = _workspace(root, cases=[row], patches=patches)
            source = root / "cases" / "a" / "control.png"
            source.parent.mkdir()
            source.write_bytes(b"control")
            compile_render(root, run_dir)
            frozen = _resolved_cases(run_dir)[0]
            self.assertEqual(frozen["values"]["control_image"], "resolved/images/control_image/controlled.png")
            input_dir = root / "comfyui" / "input"
            staged_during_queue: list[bool] = []

            class FakeClient:
                def __init__(self, endpoint: str, timeout: int) -> None:
                    pass

                def queue(self, workflow: dict[str, Any]) -> str:
                    staged_name = workflow["19"]["inputs"]["image"]
                    staged_during_queue.append((input_dir / staged_name).is_file())
                    return "prompt-1"

                def wait(self, prompt_id: str) -> list[dict[str, Any]]:
                    return [{"filename": "out.png", "subfolder": "", "type": "output"}]

                def download(self, image: dict[str, Any]) -> bytes:
                    return b"png"

            with patch("kura.render.ComfyUIClient", FakeClient):
                self.assertEqual(launch_render(root, run_dir, endpoint_override="http://127.0.0.1:8188"), 0)
            record = json.loads((run_dir / "samples" / "images.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(record["case"], frozen)
            self.assertEqual(record["case"]["values"]["control_image"], "resolved/images/control_image/controlled.png")
            self.assertTrue(record["applied_values"]["control_image"].startswith("Kura_tmp/"))
            self.assertEqual(staged_during_queue, [True])
            self.assertEqual(list((input_dir / "Kura_tmp").glob("*")), [])

    @staticmethod
    def _launch_on_a_fake_pod(root: Path, run_dir: Path) -> int:
        """launch_render_runpod as written, with the Pod, SSH, and uploads replaced; launch_render runs for real."""
        from kura.run_commands.render_runpod import launch_render_runpod

        class FakeTunnel:
            def terminate(self) -> None:
                pass

            def wait(self, timeout: int) -> int:
                return 0

            def kill(self) -> None:
                pass

        config = yaml.safe_load((root / "workspace.yaml").read_text(encoding="utf-8"))
        config.update({"images": {"comfyui": "remote/comfy"}, "runpod": {"storage_mode": "upload", "gpu_type_ids": ["NVIDIA RTX A5000"]}})
        (root / "workspace.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
        details = {"pod_id": "pod-1", "ip": "127.0.0.1", "port": 22, "key": "/tmp/key"}
        module = "kura.run_commands.render_runpod"
        previous = Path.cwd()
        try:
            os.chdir(root)
            with patch(f"{module}.launch_runpod_session"), patch(f"{module}._runpod_ssh_details", return_value=details), \
                    patch(f"{module}.subprocess.run", return_value=subprocess.CompletedProcess(["ssh"], 0, "", "")), \
                    patch(f"{module}._scp_to_runpod"), patch(f"{module}._start_runpod_comfyui"), \
                    patch(f"{module}._free_local_port", return_value=18888), patch(f"{module}.subprocess.Popen", return_value=FakeTunnel()), \
                    patch(f"{module}._wait_http_ready"), patch(f"{module}._sync_runpod_remote_stdout"), patch(f"{module}.stop_runpod"), \
                    patch(f"{module}.record_pod_lease_deadline"), patch(f"{module}._notify"):
                return launch_render_runpod(run_dir.name, dry_run=False, yes=True)
        finally:
            os.chdir(previous)

    def _render_baseline_and_lora(self, root: Path, executor: str, *, shared: bool = False) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        """Render through the executor's own launch path; return each queued workflow with its image record."""
        patches = {key: value for key, value in PATCHES.items() if key != "lora"}
        if shared:
            # One checkpoint for the whole run (inputs.checkpoint), which needs no id.
            checkpoint = {"path": "runs/train-1/outputs/model.safetensors", "hash": None}
            only = _case("only", step=None, prompt="same", seed=42, strength=1.0, cfg=4.0)
            run_dir = _workspace(root, cases=[only], shared_checkpoint=checkpoint, patches=patches)
            _write_checkpoint(root, checkpoint, b"lora")
        else:
            baseline = _case("baseline", step=None, prompt="same", seed=42, strength=1.0, cfg=4.0)
            lora = _case("lora", step=1800, prompt="same", seed=42, strength=1.0, cfg=4.0)
            run_dir = _workspace(root, cases=[baseline, lora], patches=patches)
            _write_checkpoint(root, lora["checkpoint"], b"lora")
        (root / "workflows" / "wf.kura.yaml").write_text("lora_insert:\n  kind: model_only\n  model_node: '12'\n", encoding="utf-8")
        run_config = yaml.safe_load((run_dir / "run.yaml").read_text(encoding="utf-8"))
        run_config["executor"] = {"name": executor}
        (run_dir / "run.yaml").write_text(yaml.safe_dump(run_config, sort_keys=False), encoding="utf-8")
        compile_render(root, run_dir)
        queued: list[dict[str, Any]] = []
        lora_dir = root / "comfyui" / "models" / "loras"

        class FakeClient:
            def __init__(self, endpoint: str, timeout: int) -> None:
                pass

            def lora_names(self) -> set[str]:
                return {f"Kura_tmp/{path.name}" for path in (lora_dir / "Kura_tmp").glob("*")}

            def queue(self, workflow: dict[str, Any]) -> str:
                queued.append(workflow)
                return f"prompt-{len(queued)}"

            def wait(self, prompt_id: str) -> list[dict[str, Any]]:
                return [{"filename": f"{prompt_id}.png", "subfolder": "", "type": "output"}]

            def download(self, image: dict[str, Any]) -> bytes:
                return b"png"

        with patch("kura.render.ComfyUIClient", FakeClient):
            if executor == "runpod":
                code = self._launch_on_a_fake_pod(root, run_dir)
            else:
                code = launch_render(root, run_dir, endpoint_override="http://127.0.0.1:8188")
        self.assertEqual(code, 0)
        records = [json.loads(line) for line in (run_dir / "samples" / "images.jsonl").read_text(encoding="utf-8").splitlines()]
        return list(zip(queued, records))

    def test_a_baseline_case_renders_without_the_lora_on_every_executor(self) -> None:
        for executor in ("local", "runpod"):
            with self.subTest(executor=executor), tempfile.TemporaryDirectory() as directory:
                (baseline, baseline_record), (lora, lora_record) = self._render_baseline_and_lora(Path(directory), executor)
                loaders = lambda workflow: [node for node in workflow.values() if node.get("class_type") == "LoraLoaderModelOnly"]
                self.assertEqual(loaders(baseline), [])
                self.assertEqual(baseline_record["checkpoint_application"], {"kind": "none"})
                self.assertIsNone(baseline_record["comfyui_lora_name"])
                self.assertEqual(len(loaders(lora)), 1)
                self.assertEqual(lora_record["checkpoint_application"]["kind"], "lora_insert")
                self.assertTrue(lora_record["comfyui_lora_name"].startswith("Kura_tmp/"))

    def test_a_comfyui_node_error_is_recorded_as_the_failure_on_every_executor(self) -> None:
        history = {"prompt-1": _comfyui_error_history("execution_error")}

        class NodeErrorClient:
            """ComfyUI's HTTP answers only; wait() is Kura's own."""

            wait = render_module.ComfyUIClient.wait

            def __init__(self, endpoint: str, timeout: int) -> None:
                self.timeout = timeout

            def _json(self, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
                if path == "/history/prompt-1":
                    return history
                raise AssertionError(f"unexpected ComfyUI request: {path}")

            def lora_names(self) -> set[str]:
                return set()

            def queue(self, workflow: dict[str, Any]) -> str:
                return "prompt-1"

        for executor in ("local", "runpod"):
            with self.subTest(executor=executor), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                patches = {key: value for key, value in PATCHES.items() if key != "lora"}
                run_dir = _workspace(root, cases=[_case("broken", step=None, prompt="same", seed=42, strength=1.0, cfg=4.0)], patches=patches)
                run_config = yaml.safe_load((run_dir / "run.yaml").read_text(encoding="utf-8"))
                run_config["executor"] = {"name": executor}
                (run_dir / "run.yaml").write_text(yaml.safe_dump(run_config, sort_keys=False), encoding="utf-8")
                compile_render(root, run_dir)
                with patch("kura.render.ComfyUIClient", NodeErrorClient):
                    if executor == "runpod":
                        code = self._launch_on_a_fake_pod(root, run_dir)
                    else:
                        code = launch_render(root, run_dir, endpoint_override="http://127.0.0.1:8188")
                self.assertEqual(code, 1)
                stdout = (run_dir / "logs" / "stdout.log").read_text(encoding="utf-8")
                self.assertIn("RuntimeError: ComfyUI failed at node '3' (KSampler): RuntimeError: mat1 and mat2 shapes cannot be multiplied", stdout)
                [failure] = [record for record in (json.loads(path.read_text(encoding="utf-8")) for path in (run_dir / "realizations").glob("*.json"))
                             if record.get("state") == "failed"]
                self.assertEqual(failure["failed_case_id"], "broken")
                self.assertIn("ComfyUI failed at node '3' (KSampler): RuntimeError: mat1 and mat2 shapes cannot be multiplied", failure["error"])
                self.assertNotIn("completed without returning any images", failure["error"])
                self.assertNotIn("Traceback", failure["error"])
                self.assertNotIn("a private prompt", failure["error"])

    def test_a_shared_checkpoint_without_an_id_still_gets_its_lora_on_runpod(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            [(workflow, record)] = self._render_baseline_and_lora(Path(directory), "runpod", shared=True)
            self.assertEqual(len([node for node in workflow.values() if node.get("class_type") == "LoraLoaderModelOnly"]), 1)
            self.assertTrue(record["comfyui_lora_name"].startswith("Kura_tmp/"))

    def test_runpod_uses_remote_image_names_without_local_staging(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row = _case("controlled", step=None, prompt="first", seed=1, strength=1.0, cfg=4.0)
            row["values"]["control_image"] = "a/control.png"
            patches = {
                **{key: value for key, value in PATCHES.items() if key != "lora"},
                "control_image": {"node": "19", "field": "inputs.image", "type": "image"},
            }
            run_dir = _workspace(root, cases=[row], patches=patches)
            run_config = yaml.safe_load((run_dir / "run.yaml").read_text(encoding="utf-8"))
            run_config["executor"] = {"name": "runpod"}
            (run_dir / "run.yaml").write_text(yaml.safe_dump(run_config, sort_keys=False), encoding="utf-8")
            source = root / "cases" / "a" / "control.png"
            source.parent.mkdir()
            source.write_bytes(b"control")
            compile_render(root, run_dir)
            frozen_name = "resolved/images/control_image/controlled.png"
            remote_name = "Kura_tmp/render-1-control.png"
            queued: list[dict[str, Any]] = []

            class FakeClient:
                def __init__(self, endpoint: str, timeout: int) -> None:
                    pass

                def queue(self, workflow: dict[str, Any]) -> str:
                    queued.append(workflow)
                    return "prompt-1"

                def wait(self, prompt_id: str) -> list[dict[str, Any]]:
                    return [{"filename": "out.png", "subfolder": "", "type": "output"}]

                def download(self, image: dict[str, Any]) -> bytes:
                    return b"png"

            with patch("kura.render.ComfyUIClient", FakeClient):
                self.assertEqual(
                    launch_render(
                        root,
                        run_dir,
                        endpoint_override="http://127.0.0.1:8188",
                        executor_name="runpod",
                        image_name_overrides={frozen_name: remote_name},
                    ),
                    0,
                )
            self.assertEqual(queued[0]["19"]["inputs"]["image"], remote_name)
            record = json.loads((run_dir / "samples" / "images.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(record["patch_inputs"]["control_image"], frozen_name)
            self.assertEqual(record["applied_values"]["control_image"], remote_name)

    def test_runpod_compile_freezes_the_comfyui_image_as_a_training_compile_does(self) -> None:
        from kura.images import PINNED_IMAGES

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row = _case("plain", step=None, prompt="first", seed=1, strength=1.0, cfg=4.0)
            run_dir = _workspace(root, cases=[row], patches={key: value for key, value in PATCHES.items() if key != "lora"})
            run_config = yaml.safe_load((run_dir / "run.yaml").read_text(encoding="utf-8"))
            run_config["executor"] = {"name": "runpod"}
            (run_dir / "run.yaml").write_text(yaml.safe_dump(run_config, sort_keys=False), encoding="utf-8")
            compile_render(root, run_dir)
            env_lock = yaml.safe_load((run_dir / "resolved" / "env.lock").read_text(encoding="utf-8"))
            self.assertEqual((env_lock["selected_image"], env_lock["image_origin"]), (PINNED_IMAGES["comfyui"], "pinned"))

    def test_runpod_compile_refuses_a_model_patch_binding_before_any_pod(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row = _case("a", step=200, prompt="first", seed=1, strength=1.0, cfg=4.0)
            run_dir = _workspace(root, cases=[row], patches={**PATCHES, "model_patch": {"node": "19", "field": "inputs.image"}})
            _write_checkpoint(root, row["checkpoint"], b"weights")
            run_config = yaml.safe_load((run_dir / "run.yaml").read_text(encoding="utf-8"))
            run_config["executor"] = {"name": "runpod"}
            (run_dir / "run.yaml").write_text(yaml.safe_dump(run_config, sort_keys=False), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "model patch staging is not supported for the runpod executor"):
                compile_render(root, run_dir)
            self.assertFalse((run_dir / "resolved" / "manifest.lock.yaml").exists())

    def test_runpod_rejects_incomplete_image_mapping_before_running(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row = _case("controlled", step=None, prompt="first", seed=1, strength=1.0, cfg=4.0)
            row["values"]["control_image"] = "a/control.png"
            patches = {
                **{key: value for key, value in PATCHES.items() if key != "lora"},
                "control_image": {"node": "19", "field": "inputs.image", "type": "image"},
            }
            run_dir = _workspace(root, cases=[row], patches=patches)
            run_config = yaml.safe_load((run_dir / "run.yaml").read_text(encoding="utf-8"))
            run_config["executor"] = {"name": "runpod"}
            (run_dir / "run.yaml").write_text(yaml.safe_dump(run_config, sort_keys=False), encoding="utf-8")
            source = root / "cases" / "a" / "control.png"
            source.parent.mkdir()
            source.write_bytes(b"control")
            compile_render(root, run_dir)

            with self.assertRaisesRegex(ValueError, "remote image mapping"):
                launch_render(
                    root,
                    run_dir,
                    endpoint_override="http://127.0.0.1:8188",
                    executor_name="runpod",
                    image_name_overrides={},
                )
            state = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
            self.assertEqual(state["state"], "compiled")

    def test_failure_preserves_logical_progress_after_completed_cases(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [
                _case("a", step=None, prompt="first", seed=1, strength=1.0, cfg=4.0),
                _case("b", step=None, prompt="second", seed=2, strength=1.0, cfg=4.0),
            ]
            patches = {key: value for key, value in PATCHES.items() if key != "lora"}
            run_dir = _workspace(root, cases=rows, patches=patches)
            compile_render(root, run_dir)

            class FailingClient:
                def __init__(self, endpoint: str, timeout: int) -> None:
                    pass

                def queue(self, workflow: dict[str, Any]) -> str:
                    return "first" if workflow["6"]["inputs"]["text"] == "first" else "second"

                def wait(self, prompt_id: str) -> list[dict[str, Any]]:
                    if prompt_id == "second":
                        raise RuntimeError("case failed")
                    return [
                        {"filename": "one.png", "subfolder": "", "type": "output"},
                        {"filename": "two.png", "subfolder": "", "type": "output"},
                    ]

                def download(self, image: dict[str, Any]) -> bytes:
                    return b"png"

            with patch("kura.render.ComfyUIClient", FailingClient):
                self.assertEqual(launch_render(root, run_dir, endpoint_override="http://127.0.0.1:8188"), 1)
            status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
            self.assertEqual(status["state"], "failed")
            self.assertEqual((status["last_step"], status["total_steps"], status["current_case_id"]), (1, 2, "b"))
            realization = json.loads((run_dir / status["last_realization"]).read_text(encoding="utf-8"))
            self.assertEqual(realization["completed_case_count"], 1)
            self.assertEqual(realization["failed_case_id"], "b")
            self.assertEqual(realization["generated_image_count"], 2)

    def test_a_failed_status_write_leaves_the_status_and_its_pod_in_place(self) -> None:
        # The failure is recorded first; status is a projection of records. Overwriting it
        # without the lock dropped pod_id, and a RunPod render's Pod was then never deleted.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row = _case("broken", step=None, prompt="first", seed=1, strength=1.0, cfg=4.0)
            patches = {key: value for key, value in PATCHES.items() if key != "lora"}
            run_dir = _workspace(root, cases=[row], patches=patches)
            compile_render(root, run_dir)
            seeded = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
            (run_dir / "status.json").write_text(json.dumps({**seeded, "pod_id": "pod-1"}), encoding="utf-8")

            class FailingClient:
                def __init__(self, endpoint: str, timeout: int) -> None:
                    pass

                def queue(self, workflow: dict[str, Any]) -> str:
                    raise RuntimeError("queue failed")

            real_status = render_module.status

            def status_with_broken_failed_update(path: Path, **changes: Any) -> None:
                if changes.get("state") == "failed":
                    raise OSError("disk full")
                real_status(path, **changes)

            with (
                patch("kura.render.ComfyUIClient", FailingClient),
                patch("kura.render.status", side_effect=status_with_broken_failed_update),
            ):
                self.assertEqual(launch_render(root, run_dir, endpoint_override="http://127.0.0.1:8188"), 1)

            status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
            self.assertEqual(status["pod_id"], "pod-1")
            self.assertNotEqual(status.get("state"), "failed")
            self.assertIn("failed to persist render failure status", (run_dir / "logs" / "stdout.log").read_text(encoding="utf-8"))
            [failure] = [json.loads(path.read_text(encoding="utf-8")) for path in (run_dir / "realizations").glob("*.json")
                         if json.loads(path.read_text(encoding="utf-8")).get("failed_case_id") == "broken"]
            self.assertEqual(failure["state"], "failed")

    def test_failure_logs_when_failed_realization_cannot_be_written(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row = _case("broken", step=None, prompt="first", seed=1, strength=1.0, cfg=4.0)
            patches = {key: value for key, value in PATCHES.items() if key != "lora"}
            run_dir = _workspace(root, cases=[row], patches=patches)
            compile_render(root, run_dir)

            class FailingClient:
                def __init__(self, endpoint: str, timeout: int) -> None:
                    pass

                def queue(self, workflow: dict[str, Any]) -> str:
                    raise RuntimeError("queue failed")

            with (
                patch("kura.render.ComfyUIClient", FailingClient),
                patch("kura.render._write_realization_file", side_effect=RuntimeError("realization broke")),
            ):
                self.assertEqual(launch_render(root, run_dir, endpoint_override="http://127.0.0.1:8188"), 1)

            stdout = (run_dir / "logs" / "stdout.log").read_text(encoding="utf-8")
            self.assertIn(
                "warning: failed to persist render failure realization: RuntimeError: realization broke",
                stdout,
            )

    def test_a_promptset_render_an_older_kura_compiled_still_launches_with_its_output_names(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = _checkpoint(1800)
            run_dir = _workspace(
                root,
                cases=[
                    {"id": f"legacy_seed{seed}", "values": {"prompt": "hello", "negative_prompt": "", "seed": seed, "strength": 1.0, "cfg": 4.0}}
                    for seed in (42, 43)
                ],
                shared_checkpoint=checkpoint,
            )
            _write_checkpoint(root, checkpoint, b"legacy")
            compile_render(root, run_dir)
            # What an older Kura froze for one promptset item with two seeds.
            resolved = run_dir / "resolved"
            rows = [{**row, "source_id": "legacy"} for row in _resolved_cases(run_dir)]
            (resolved / "cases.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            manifest = yaml.safe_load((resolved / "manifest.lock.yaml").read_text(encoding="utf-8"))
            manifest["inputs"]["promptset"] = manifest["inputs"].pop("cases")
            (resolved / "manifest.lock.yaml").write_text(yaml.safe_dump(manifest), encoding="utf-8")
            frozen = _resolved_cases(run_dir)
            self.assertEqual([row["index"] for row in frozen], [1, 2])
            self.assertEqual([row["values"]["seed"] for row in frozen], [42, 43])
            self.assertEqual({row["checkpoint"]["hash"] for row in frozen}, {_digest(b"legacy")})

            class FakeClient:
                def __init__(self, endpoint: str, timeout: int) -> None:
                    pass

                def queue(self, workflow: dict[str, Any]) -> str:
                    return f"prompt-{workflow['3']['inputs']['seed']}"

                def wait(self, prompt_id: str) -> list[dict[str, Any]]:
                    return [{"filename": "out.png", "subfolder": "", "type": "output"}]

                def download(self, image: dict[str, Any]) -> bytes:
                    return b"png"

            with patch("kura.render.ComfyUIClient", FakeClient):
                self.assertEqual(
                    launch_render(root, run_dir, endpoint_override="http://127.0.0.1:8188", manage_lora_stage=False),
                    0,
                )
            records = [json.loads(line) for line in (run_dir / "samples" / "images.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual([record["file"] for record in records], ["samples/images/legacy_seed42_0.png", "samples/images/legacy_seed43_0.png"])
            self.assertEqual([record["case"] for record in records], frozen)
            status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
            realization = json.loads((run_dir / status["last_realization"]).read_text(encoding="utf-8"))
            self.assertEqual(realization["checkpoint_hash"], _digest(b"legacy"))
            self.assertIn("comfyui_lora_name", realization)
            self.assertIn("lora_stage", realization)
            self.assertEqual(realization["promptset_digest"], realization["cases_digest"])
            stdout = (run_dir / "logs" / "stdout.log").read_text(encoding="utf-8")
            self.assertEqual(stdout.count("queued legacy seed="), 2)
            self.assertNotIn("queued case=", stdout)


def _comfyui_error_history(event: str, *, exception_message: str = "mat1 and mat2 shapes cannot be multiplied") -> dict[str, Any]:
    """A /history entry as ComfyUI's PromptQueue.task_done writes it for a failed prompt."""
    details: dict[str, Any] = {"prompt_id": "prompt-1", "node_id": "3", "node_type": "KSampler", "executed": ["6", "7"], "timestamp": 1}
    if event == "execution_error":
        details.update({
            "exception_message": exception_message,
            "exception_type": "RuntimeError",
            "traceback": ["Traceback (most recent call last):\n", '  File "/home/user/ComfyUI/execution.py"\n'],
            "current_inputs": {"text": ["a private prompt"]},
            "current_outputs": ["6", "7"],
        })
    return {
        "prompt": [0, "prompt-1", {}, {}, []],
        "outputs": {},
        "status": {"status_str": "error", "completed": False, "messages": [["execution_start", {"prompt_id": "prompt-1", "timestamp": 0}], [event, details]]},
        "meta": {},
    }


class ComfyUIHistoryTests(unittest.TestCase):
    """ComfyUIClient.wait reads what ComfyUI wrote to /history for Kura's prompt."""

    @staticmethod
    def _client(entry: dict[str, Any]) -> render_module.ComfyUIClient:
        client = render_module.ComfyUIClient("http://127.0.0.1:8188", 5)
        client._json = lambda path, payload=None: {"prompt-1": entry}  # type: ignore[method-assign]
        return client

    def test_a_failed_node_raises_with_comfyuis_own_error(self) -> None:
        with self.assertRaises(RuntimeError) as raised:
            self._client(_comfyui_error_history("execution_error")).wait("prompt-1")
        message = str(raised.exception)
        self.assertEqual(message, "ComfyUI failed at node '3' (KSampler): RuntimeError: mat1 and mat2 shapes cannot be multiplied")

    def test_the_error_leaves_out_traceback_and_inputs(self) -> None:
        with self.assertRaises(RuntimeError) as raised:
            self._client(_comfyui_error_history("execution_error")).wait("prompt-1")
        self.assertNotIn("Traceback", str(raised.exception))
        self.assertNotIn("/home/user", str(raised.exception))
        self.assertNotIn("a private prompt", str(raised.exception))

    def test_a_long_exception_message_is_cut(self) -> None:
        with self.assertRaises(RuntimeError) as raised:
            self._client(_comfyui_error_history("execution_error", exception_message="x" * 5000)).wait("prompt-1")
        self.assertLess(len(str(raised.exception)), 1200)

    def test_a_prompt_interrupted_in_comfyui_says_so(self) -> None:
        with self.assertRaises(RuntimeError) as raised:
            self._client(_comfyui_error_history("execution_interrupted")).wait("prompt-1")
        self.assertEqual(str(raised.exception), "ComfyUI interrupted the prompt at node '3' (KSampler)")

    def test_an_error_without_a_node_message_still_fails(self) -> None:
        entry = {"outputs": {}, "status": {"status_str": "error", "completed": False, "messages": []}}
        with self.assertRaisesRegex(RuntimeError, "^ComfyUI failed the prompt without saying which node$"):
            self._client(entry).wait("prompt-1")

    def test_a_successful_prompt_returns_its_images(self) -> None:
        entry = {"outputs": {"9": {"images": [{"filename": "a.png", "subfolder": "", "type": "output"}]}}, "status": {"status_str": "success", "completed": True, "messages": []}}
        self.assertEqual(self._client(entry).wait("prompt-1"), [{"filename": "a.png", "subfolder": "", "type": "output"}])

    def test_an_entry_without_status_keeps_the_old_reading(self) -> None:
        self.assertEqual(self._client({"outputs": {}}).wait("prompt-1"), [])


class RenderCasesMonitorTests(unittest.TestCase):
    def test_monitor_shows_one_render_run_with_logical_case_progress(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_dir = root / "runs" / "render-1"
            (run_dir / "resolved").mkdir(parents=True)
            (run_dir / "run.yaml").write_text(
                yaml.safe_dump({"id": "render-1", "type": "render", "executor": {"name": "local"}}),
                encoding="utf-8",
            )
            (run_dir / "resolved" / "manifest.lock.yaml").write_text(
                yaml.safe_dump({"id": "render-1", "type": "render", "executor": {"name": "local"}}),
                encoding="utf-8",
            )
            (run_dir / "resolved" / "cases.jsonl").write_text(
                "".join(json.dumps({"id": f"case-{index}", "index": index, "values": {"prompt": str(index)}}) + "\n" for index in range(3)),
                encoding="utf-8",
            )
            (run_dir / "status.json").write_text(
                json.dumps({"state": "running", "last_step": 1, "total_steps": 3, "current_case_id": "case-1"}),
                encoding="utf-8",
            )

            summaries = collect_run_summaries(root)
            self.assertEqual(len(summaries), 1)
            self.assertEqual(summaries[0].id, "render-1")
            self.assertEqual((summaries[0].progress.step, summaries[0].progress.total), (1, 3))
            self.assertEqual(summaries[0].progress.current_case_id, "case-1")


if __name__ == "__main__":
    unittest.main()
