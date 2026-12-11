"""A model the trainer downloads itself from a gated Hugging Face repository is checked before
launch: without access the run is refused before a container or a Pod starts, with the same
fact a Kura-downloaded gated file gets. A selector that is not a readable repository is never
refused, because the trainer may resolve it to something else."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from kura.run_commands import plan


def _run(base: str, *, adapter: str | None = None) -> dict:
    config: dict = {"model_arch": "sdxl"}
    if adapter is not None:
        config["assistant_lora_path"] = adapter
    return {"type": "train", "backend": {"name": "ai-toolkit", "config": config}, "model": {"base": base}}


def _report(run: dict, executor: str = "runpod") -> list[dict]:
    return plan._model_download_preflight_report(
        run, {"bytes": 0}, plan._plan_requirements(run, {"bytes": 0}), executor=executor, local_cache=Path("/c"),
    )


GATED = {"status": "ok", "gated": True}
UNGATED = {"status": "ok", "gated": False}


class GatedModelAccessTests(unittest.TestCase):
    def test_gated_without_access_is_refused_with_the_shared_fact(self) -> None:
        for executor in ("docker", "runpod"):
            with self.subTest(executor=executor), \
                    patch.object(plan, "_hf_model_info_probe", return_value=GATED), \
                    patch.object(plan, "_hf_auth_check", return_value={"status": "auth_error", "detail": "HTTP 401"}) as head:
                records = _report(_run("owner/gated-model"), executor)
            errors = [item for item in records if item["severity"] == "error"]
            self.assertEqual([item["check"] for item in errors], ["model-access"])
            expected = plan._probe_failure_fact({"artifact": "owner/gated-model", "status": "auth_error", "detail": "HTTP 401"})
            self.assertEqual(errors[0]["fact"], expected)
            # The repository is checked, not one file: README.md and LICENSE.md stay readable without access.
            head.assert_called_once_with("owner/gated-model")

    def test_the_refusal_stops_the_launch_preflight(self) -> None:
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(plan, "docker_data_location", return_value=(None, "not measured in tests")), \
                patch.object(plan, "_hf_model_info_probe", return_value=GATED), \
                patch.object(plan, "_hf_auth_check", return_value={"status": "auth_error", "detail": "HTTP 403"}):
            records = plan.collect_run_preflight(_run("owner/gated-model"), Path(directory), config={}, executor="runpod", download_estimate={"bytes": 0})
            with self.assertRaisesRegex(ValueError, "model-access: Hugging Face refused access to owner/gated-model"):
                plan.enforce_preflight_errors(records)

    def test_gated_with_access_passes(self) -> None:
        with patch.object(plan, "_hf_model_info_probe", return_value=GATED), \
                patch.object(plan, "_hf_auth_check", return_value={"status": "ok", "detail": None}):
            records = _report(_run("owner/gated-model"))
        self.assertNotIn("error", {item["severity"] for item in records})

    def test_a_selector_that_is_not_a_readable_repository_is_not_refused(self) -> None:
        for status in ("not_found", "auth_error", "unreachable", "http_error"):
            with self.subTest(status=status), \
                    patch.object(plan, "_hf_model_info_probe", return_value={"status": status, "detail": "x"}), \
                    patch.object(plan, "_hf_auth_check") as head:
                records = _report(_run("owner/elsewhere"))
            self.assertNotIn("error", {item["severity"] for item in records})
            head.assert_not_called()

    def test_an_ungated_repository_gets_no_file_probe(self) -> None:
        with patch.object(plan, "_hf_model_info_probe", return_value=UNGATED) as info, \
                patch.object(plan, "_hf_auth_check") as head:
            records = _report(_run("owner/open-model"))
        info.assert_called_once_with("owner/open-model")
        head.assert_not_called()
        self.assertNotIn("error", {item["severity"] for item in records})

    def test_a_hub_training_adapter_probes_its_own_file(self) -> None:
        def info(repo_id: str) -> dict:
            return GATED if repo_id == "owner/adapter" else UNGATED

        with patch.object(plan, "_hf_model_info_probe", side_effect=info), \
                patch.object(plan, "_hf_auth_check", return_value={"status": "auth_error", "detail": "HTTP 401"}) as head:
            records = _report(_run("owner/open-model", adapter="owner/adapter/sub/a.safetensors"))
        head.assert_called_once_with("owner/adapter")
        self.assertIn("owner/adapter:sub/a.safetensors", next(item["fact"] for item in records if item["check"] == "model-access"))

    def test_local_paths_and_bare_names_are_not_probed(self) -> None:
        with patch.object(plan, "_hf_model_info_probe") as info:
            _report(_run("/models/sdxl"))
            _report(_run("example"))
        info.assert_not_called()


class ModelInfoProbeTests(unittest.TestCase):
    def test_reads_gated_with_the_token_on_the_first_request_only(self) -> None:
        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self) -> bytes:
                return b'{"gated": "auto", "siblings": [{"rfilename": "README.md"}, {"rfilename": "model_index.json"}]}'

        seen = []

        def opened(request, timeout):
            seen.append(request)
            return Response()

        with patch.object(plan, "declared_secret", return_value="hf_secret"), \
                patch.object(plan.urllib.request, "urlopen", side_effect=opened):
            result = plan._hf_model_info_probe("owner/gated-model")
        self.assertEqual(result, {"status": "ok", "gated": True})
        self.assertEqual(seen[0].full_url, "https://huggingface.co/api/models/owner/gated-model")
        self.assertEqual(seen[0].unredirected_hdrs.get("Authorization"), "Bearer hf_secret")
        self.assertNotIn("Authorization", seen[0].headers)

    def test_an_ungated_repository_reads_false(self) -> None:
        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self) -> bytes:
                return b'{"gated": false, "siblings": []}'

        with patch.object(plan.urllib.request, "urlopen", return_value=Response()):
            self.assertFalse(plan._hf_model_info_probe("owner/open")["gated"])


    def test_auth_check_reads_the_repository_endpoint_with_the_token(self) -> None:
        seen = []

        def refused(request, timeout):
            seen.append(request)
            raise plan.urllib.error.HTTPError(request.full_url, 401, "restricted", {}, None)

        with patch.object(plan, "declared_secret", return_value="hf_secret"), \
                patch.object(plan.urllib.request, "urlopen", side_effect=refused):
            result = plan._hf_auth_check("owner/gated-model")
        self.assertEqual(result, {"status": "auth_error", "detail": "HTTP 401"})
        self.assertEqual(seen[0].full_url, "https://huggingface.co/api/models/owner/gated-model/auth-check")
        self.assertEqual(seen[0].unredirected_hdrs.get("Authorization"), "Bearer hf_secret")


if __name__ == "__main__":
    unittest.main()
