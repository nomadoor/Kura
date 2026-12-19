"""RunPod executor."""

from __future__ import annotations

import http.client
import json
import os
import shlex
import sys
import tarfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

from kura import __version__
from kura.yamlio import YAMLError, load_yaml
from kura.fsio import atomic_write_bytes
from kura.images import runpod_min_cuda_version
from kura.install_source import kura_provenance
from kura.dataset_handoff import inspect_dataset_sources, load_frozen_dataset_handoff, handoff_was_frozen
from kura.dataset_transfer import build_transfer_inventory, estimate_transfer, pin_transfer_manifest, write_transfer_archive, write_transfer_manifest
from kura.provenance import image_reference_identity
from kura.training_artifacts import resume_artifact_directory
from kura.runtime_io import validated_write_roots
from kura.container_scripts.ai_toolkit_models import RECORD_SUFFIX as AI_TOOLKIT_MODELS_RECORD_SUFFIX
from kura.secrets import MissingSecret, bearer_request, container_secrets_record, declared_secret, runpod_ssh_key, undeclared_secret_refusal
from kura.storage import ensure_free_bytes
from kura.executors.common import DEFAULT_MAX_LEASE_SEC, kura_container_env, CONTAINER_WORKSPACE, sleep_checking_stop, CREATE_INTENT_SUFFIX, TERMINAL_STATES, append_capacity_wait, point_status_at_launch, settle_status_from_realization, unresolved_create_intents, write_create_unconfirmed, write_stop_record, _event_exists, append_run_event, dataset_input_drift_warning, _is_secret, _load_status, _apply_stdout_progress, _mutate_run_status, _now, _realization_id, _redact_secret_text, _run_operation_lock, _safe_env, _write_json, _write_observation, record_launch_phase, format_seconds
from kura.executors.common import confirm_launch, create_intent_executor, is_realization_record, request_confirmed_at, host_time, in_capacity_wait
from kura.container_scripts import script_source
from kura.records import record as as_record
from kura.workspace import RUNPOD_STORAGE_MODES, runpod_settings_problem


# Defines kura_pod_self_delete for every Pod-side guard (unattended wait and
# maximum lease, training and render Pods).
POD_SELF_DELETE_FUNCTION = script_source("pod_self_delete.sh")


class RunPodAPIError(ValueError):
    """A RunPod HTTP error with its status preserved for retry policy."""

    def __init__(self, message: str, *, status_code: int):
        super().__init__(message)
        self.status_code = status_code


# Held by every RunPod launch and by settling its create intents, so two never act on one Pod create.
RUNPOD_LAUNCH_LOCK = "runpod-launch.lock"


def runpod_key_refused(exc: BaseException) -> bool:
    """Whether a failure means RunPod will not accept the RunPod API key Kura holds: RunPod
    answered 401 or 403, or RUNPOD_API_KEY is not set. Retrying cannot clear it until the key is fixed."""
    if isinstance(exc, RunPodAPIError):
        return exc.status_code in (401, 403)
    return isinstance(exc, MissingSecret) and exc.name == "RUNPOD_API_KEY"


def _runpod_graphql(query: str, variables: dict[str, Any], api_key: str, *, timeout: float = 30.0) -> dict[str, Any]:
    body = json.dumps({"query": query, "variables": variables}).encode("utf-8")
    request = bearer_request(
        "https://api.runpod.io/graphql", api_key, data=body, method="POST",
        headers={"Content-Type": "application/json", "User-Agent": f"Kura/{__version__}"},
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8")
    except HTTPError as exc:
        detail = _redact_secret_text(exc.read().decode("utf-8", errors="replace"))
        raise RunPodAPIError(f"RunPod GraphQL failed ({exc.code}): {detail}", status_code=exc.code) from exc
    except URLError as exc:
        raise ValueError(f"RunPod API is unreachable: {exc.reason}") from exc
    except (OSError, http.client.HTTPException) as exc:
        # A read that times out or breaks after the request was sent; the
        # request may still have taken effect.
        raise ValueError(f"RunPod API is unreachable: {exc}") from exc
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("RunPod API returned invalid JSON") from exc
    if not isinstance(value, dict):
        raise ValueError("RunPod GraphQL returned an unexpected response")
    errors = value.get("errors")
    if isinstance(errors, list) and errors:
        messages = [str(item.get("message")) for item in errors if isinstance(item, dict) and item.get("message")]
        raise RunPodAPIError(
            "RunPod GraphQL failed: " + _redact_secret_text("; ".join(messages) or str(errors)),
            status_code=400,
        )
    data = value.get("data")
    if not isinstance(data, dict):
        raise ValueError("RunPod GraphQL response did not contain data")
    return data


# The container disk a Pod gets when `runpod.container_disk_gb` is unset; the plan's RunPod
# disk preflight reads the same value.
DEFAULT_CONTAINER_DISK_GB = 150


def _runpod_graphql_create_input(payload: dict[str, Any]) -> dict[str, Any]:
    gpu_type_ids = payload.get("gpuTypeIds")
    if not isinstance(gpu_type_ids, list) or len(gpu_type_ids) != 1 or not isinstance(gpu_type_ids[0], str):
        raise ValueError("RunPod GraphQL Pod creation requires exactly one gpuTypeIds entry")
    result: dict[str, Any] = {
        "gpuTypeId": gpu_type_ids[0],
        "gpuCount": payload.get("gpuCount", 1),
        "containerDiskInGb": payload.get("containerDiskInGb", DEFAULT_CONTAINER_DISK_GB),
        # Every Pod is disposable: inputs arrive and outputs leave over SSH, then the Pod is
        # deleted. A volume would hold the only copy of the outputs once the Pod stops, and
        # Kura cannot collect from a stopped Pod, so it would only bill.
        "volumeInGb": 0,
        "startSsh": True,
    }
    for source, target in (
        ("name", "name"),
        ("cloudType", "cloudType"),
        ("imageName", "imageName"),
        ("supportPublicIp", "supportPublicIp"),
        ("minCudaVersion", "minCudaVersion"),
    ):
        if payload.get(source) is not None:
            result[target] = payload[source]
    ports = payload.get("ports")
    if isinstance(ports, list):
        result["ports"] = ",".join(str(item) for item in ports)
    env = payload.get("env")
    if isinstance(env, dict):
        result["env"] = [{"key": str(key), "value": str(value)} for key, value in sorted(env.items())]
    start_command = payload.get("dockerStartCmd")
    if isinstance(start_command, list) and all(isinstance(item, str) for item in start_command):
        result["dockerArgs"] = shlex.join(start_command)
    data_center_ids = payload.get("dataCenterIds")
    if isinstance(data_center_ids, list) and data_center_ids:
        if len(data_center_ids) != 1:
            raise ValueError("RunPod GraphQL Pod creation requires at most one dataCenterIds entry per attempt")
        result["dataCenterId"] = str(data_center_ids[0])
    country_codes = payload.get("countryCodes")
    if isinstance(country_codes, list) and country_codes:
        if len(country_codes) != 1:
            raise ValueError("RunPod GraphQL Pod creation requires at most one countryCodes entry per attempt")
        result["countryCode"] = str(country_codes[0])
    return result


def _runpod_request(method: str, path: str, api_key: str, payload: dict[str, Any] | None = None, *, timeout: float = 30.0) -> dict[str, Any]:
    if method == "POST" and path == "/pods" and isinstance(payload, dict):
        query = """
        mutation createPod($input: PodFindAndDeployOnDemandInput!) {
          podFindAndDeployOnDemand(input: $input) {
            id name imageName desiredStatus costPerHr containerDiskInGb volumeInGb
            volumeMountPath gpuCount memoryInGb vcpuCount ports lastStatusChange env
            machine { id dataCenterId gpuDisplayName location }
          }
        }
        """
        data = _runpod_graphql(query, {"input": _runpod_graphql_create_input(payload)}, api_key, timeout=timeout)
        pod = data.get("podFindAndDeployOnDemand")
        if not isinstance(pod, dict):
            raise ValueError("RunPod GraphQL create response did not contain a Pod")
        return pod
    if path.startswith("/pods/"):
        pod_id = path.removeprefix("/pods/")
        if not pod_id or "/" in pod_id:
            raise ValueError(f"unsupported RunPod API path: {path}")
        if method == "GET":
            query = """
            query getPod($podId: String!) {
              pod(input: {podId: $podId}) {
                id name imageName desiredStatus costPerHr containerDiskInGb volumeInGb
                volumeMountPath gpuCount memoryInGb vcpuCount ports lastStatusChange
                machine { id dataCenterId gpuDisplayName location }
              }
            }
            """
            data = _runpod_graphql(query, {"podId": pod_id}, api_key, timeout=timeout)
            pod = data.get("pod")
            if not isinstance(pod, dict):
                raise RunPodAPIError("RunPod Pod not found", status_code=404)
            return pod
        if method == "DELETE":
            query = """
            mutation terminatePod($podId: String!) {
              podTerminate(input: {podId: $podId})
            }
            """
            _runpod_graphql(query, {"podId": pod_id}, api_key, timeout=timeout)
            return {}
    raise ValueError(f"unsupported RunPod API operation: {method} {path}")


def _runpod_pod_or_none(pod_id: str, api_key: str, *, timeout: float = 30.0) -> dict[str, Any] | None:
    """The Pod as RunPod reports it, or None when RunPod says it does not exist.

    The one rule for "the Pod is gone", used by every caller: the Pod's lookup
    answered not found (status 404). Any other failure raises and means "not
    known", never gone. If a transient not-found ever ends a run early, the
    Pod's own maximum lease still bounds its billing.
    """
    try:
        return _runpod_request("GET", f"/pods/{pod_id}", api_key, timeout=timeout)
    except RunPodAPIError as exc:
        if exc.status_code == 404:
            return None
        raise


def runpod_pod_runtime(pod_id: str, api_key: str, *, timeout: float = 30.0) -> dict[str, Any] | None:
    """The Pod with its port mappings, for reaching it over SSH; None when RunPod returned no Pod.

    Its own query, so the lookup every "is the Pod gone" decision reads
    (`_runpod_pod_or_none`) never depends on these fields; whether a None means gone is
    for that owner to say.
    """
    query = """
    query getPodRuntime($podId: String!) {
      pod(input: {podId: $podId}) {
        id desiredStatus
        runtime { uptimeInSeconds ports { ip isIpPublic privatePort publicPort type } }
      }
    }
    """
    pod = _runpod_graphql(query, {"podId": pod_id}, api_key, timeout=timeout).get("pod")
    return pod if isinstance(pod, dict) else None


def runpod_ssh_endpoint(pod: dict[str, Any]) -> tuple[str, int] | None:
    """Where Kura reaches a Pod over SSH: the public address RunPod maps the Pod's 22/tcp to.

    None while the Pod has no such mapping yet (no `runtime` while it starts, or a host
    without a public IP).
    """
    runtime = pod.get("runtime")
    ports = runtime.get("ports") if isinstance(runtime, dict) else None
    for port in ports if isinstance(ports, list) else []:
        if (isinstance(port, dict) and port.get("privatePort") == 22 and port.get("type") == "tcp" and port.get("isIpPublic") is True
                and isinstance(port.get("ip"), str) and port["ip"] and isinstance(port.get("publicPort"), int)):
            return port["ip"], port["publicPort"]
    return None


def runpod_gpu_availability(config: dict[str, Any], gpu_type_ids: list[str], *, min_cuda_version: str | None = None) -> dict[str, Any]:
    """Measure current RunPod stock and price for an ordered GPU candidate list.

    `min_cuda_version` limits the measurement to hosts a Pod for the image could land on.
    """

    settings = _runpod_settings(config)
    try:
        api_key = runpod_api_key("needed to list RunPod GPUs")
    except MissingSecret as exc:
        return {"status": "unavailable", "reason": str(exc), "candidates": []}
    aliases: list[str] = []
    cuda_filter = f", minCudaVersion: {json.dumps(min_cuda_version)}" if min_cuda_version else ""
    for index, gpu_type_id in enumerate(gpu_type_ids):
        cloud_fields = []
        for cloud_type in settings["cloud_types"]:
            secure = "true" if cloud_type == "SECURE" else "false"
            cloud_fields.append(
                f'{cloud_type.lower()}: lowestPrice(input: {{gpuCount: {settings["gpu_count"]}, secureCloud: {secure}{cuda_filter}}}) '
                "{ stockStatus uninterruptablePrice availableGpuCounts }"
            )
        aliases.append(
            f'g{index}: gpuTypes(input: {{id: {json.dumps(gpu_type_id)}}}) '
            "{ id displayName memoryInGb " + " ".join(cloud_fields) + " }"
        )
    query = "query KuraGpuAvailability { " + " ".join(aliases) + " }"
    try:
        data = _runpod_graphql(query, {}, api_key, timeout=20)
    except RunPodAPIError as exc:
        # A GraphQL error list arrives as status 400: a request problem, like any other 4xx but these.
        code = exc.status_code
        kind = "auth" if runpod_key_refused(exc) else "rate_limit" if code == 429 else "transient" if code >= 500 else "request"
        return {"status": "unavailable", "error_kind": kind, "reason": str(exc), "candidates": []}
    except ValueError as exc:
        # Unreachable, a broken reply, or one without data: worth trying again.
        return {"status": "unavailable", "error_kind": "transient", "reason": _redact_secret_text(str(exc)), "candidates": []}
    candidates: list[dict[str, Any]] = []
    for index, requested_id in enumerate(gpu_type_ids):
        matches = data.get(f"g{index}")
        item = matches[0] if isinstance(matches, list) and matches and isinstance(matches[0], dict) else {}
        clouds = []
        for cloud_type in settings["cloud_types"]:
            price = item.get(cloud_type.lower()) if isinstance(item.get(cloud_type.lower()), dict) else {}
            stock = price.get("stockStatus")
            counts_raw = price.get("availableGpuCounts")
            counts = counts_raw if isinstance(counts_raw, list) else []
            requested_count_available = settings["gpu_count"] in counts if isinstance(counts_raw, list) else True
            clouds.append(
                {
                    "cloud_type": cloud_type,
                    "stock_status": stock or "None",
                    "available": str(stock).lower() in {"high", "medium", "low"} and requested_count_available,
                    "price_per_hour": price.get("uninterruptablePrice"),
                    "available_gpu_counts": counts,
                }
            )
        candidates.append(
            {
                "gpu_type_id": item.get("id") or requested_id,
                "display_name": item.get("displayName") or requested_id,
                "memory_gb": item.get("memoryInGb"),
                "clouds": clouds,
            }
        )
    return {"status": "ok", "checked_at": _now(), "gpu_count": settings["gpu_count"], "candidates": candidates}


def _format_lease_limit(max_lease_sec: int) -> str:
    if max_lease_sec % 3600 == 0:
        return f"{max_lease_sec // 3600}h"
    if max_lease_sec % 60 == 0:
        return f"{max_lease_sec // 60}m"
    return f"{max_lease_sec}s"


def _cost_ceiling(hourly: float | None, lease_sec: int, *, basis: str, unpriced: list[str], reason: str | None) -> dict[str, Any]:
    """The arithmetic and fields of every cost ceiling Kura shows; `format_cost_ceiling` words it."""
    return {
        "max_lease": _format_lease_limit(lease_sec),
        "max_lease_sec": lease_sec,
        "hourly_price": hourly,
        "max_cost": hourly * lease_sec / 3600 if hourly is not None else None,
        "basis": basis,
        "unpriced": unpriced,
        "reason": reason,
    }


def runpod_cost_ceiling(measurement: dict[str, Any], gpu_type_ids: list[str], *, max_lease_sec: int) -> dict[str, Any]:
    """The most a Pod's GPU time can bill before the lease it is created with deletes it.

    The highest current hourly quote among the requested GPU types (in the measured cloud types)
    for the whole lease. The quote is for the configured GPU count as RunPod returns it: measured
    2026-10-11, `lowestPrice(input: {gpuCount: N})` for an A40 on SECURE was $0.59/h for one GPU
    and $1.18/h for two, so it is already the total and is not multiplied again. A requested
    choice with no current price (RunPod gives none without stock) is listed in `unpriced` and is
    not covered; with no price at all the ceiling is unknown. The ceiling holds for the lease the
    Pod is created with and rises if `kura run lease` extends it (`pod_cost_ceiling`). The plan,
    a render's dry run, and the billed launch confirmation all show this. It covers GPU charges
    only: RunPod bills the container disk separately, and Kura does not copy that rate.
    """
    if measurement.get("status") != "ok":
        reason = measurement.get("reason")
        reason = _redact_secret_text(reason) if isinstance(reason, str) and reason else "RunPod prices are unavailable"
        return _cost_ceiling(None, max_lease_sec, basis="", unpriced=[], reason=reason)
    if not gpu_type_ids:
        return _cost_ceiling(None, max_lease_sec, basis="", unpriced=[], reason="no RunPod GPU type is requested")
    measured = measurement.get("candidates") if isinstance(measurement.get("candidates"), list) else []
    by_id = {item.get("gpu_type_id"): item for item in measured if isinstance(item, dict)}
    prices: list[float] = []
    unpriced: list[str] = []
    for gpu_type_id in gpu_type_ids:
        clouds = by_id.get(gpu_type_id, {}).get("clouds")
        clouds = [cloud for cloud in clouds if isinstance(cloud, dict)] if isinstance(clouds, list) else []
        if not clouds:
            unpriced.append(f"{gpu_type_id} has no current price (not measured)")
        for cloud in clouds:
            price = cloud.get("price_per_hour")
            if isinstance(price, (int, float)) and not isinstance(price, bool) and price >= 0:
                prices.append(float(price))
                continue
            stock = cloud.get("stock_status")
            stock_text = "no stock" if stock in (None, "", "None") else f"stock {stock}"
            unpriced.append(f"{gpu_type_id} {cloud.get('cloud_type')} has no current price ({stock_text})")
    return _cost_ceiling(max(prices) if prices else None, max_lease_sec, basis="the highest current quote",
                         unpriced=unpriced, reason=None if prices else "; ".join(unpriced))


def pod_cost_ceiling(cost_per_h: Any, *, lease_sec: int) -> dict[str, Any]:
    """The most a running Pod can bill from now until a lease of `lease_sec` deletes it, at its own price."""
    priced = isinstance(cost_per_h, (int, float)) and not isinstance(cost_per_h, bool) and cost_per_h >= 0
    return _cost_ceiling(float(cost_per_h) if priced else None, lease_sec, basis="the Pod's price", unpriced=[],
                         reason=None if priced else "the Pod's hourly price was not recorded")


def pod_gpu_cost(realization: dict[str, Any], status: dict[str, Any], *, now: datetime | None = None) -> dict[str, Any]:
    """What the run's current Pod cost in GPU time, from recorded facts only: the hourly price RunPod
    gave when it created the Pod (the launch realization's `pod.cost_per_h`) times its time from that
    launch (`launched_at`, the earliest record of the Pod) to its recorded stop (`pod_stopped_at`). With
    no stop recorded it counts up to when the Pod was found gone (`pod_missing_at`, an upper bound:
    the Pod stopped at some point before), else up to now (`so far`: it may still bill). `kura run
    status`, the execute completion lines, and the monitor read it. Only the Pod status names (the run's
    latest launch) is counted. Empty when status names no Pod or another one; `unknown` names a fact that was not recorded."""
    pod = realization.get("pod") if isinstance(realization.get("pod"), dict) else {}
    # Only the Pod status names: while a relaunch waits, status still points at the previous launch's
    # realization, whose Pod was deleted.
    if not status.get("pod_id") or status.get("pod_id") != pod.get("id"):
        return {}
    price = pod.get("cost_per_h")
    if not isinstance(price, (int, float)) or isinstance(price, bool) or price < 0:
        return {"unknown": "the Pod's hourly price was not recorded"}
    started = _parse_time(realization.get("launched_at"))
    if started is None:
        return {"cost_per_h": float(price), "unknown": "the Pod's launch time was not recorded"}
    stopped, missing = _parse_time(status.get("pod_stopped_at")), _parse_time(status.get("pod_missing_at"))
    end, until = (stopped, "stopped") if stopped else (missing, "found gone") if missing else (now or datetime.now().astimezone(), "so far")
    seconds = max((end - started).total_seconds(), 0.0)
    return {"cost_per_h": float(price), "seconds": seconds, "cost_usd": seconds / 3600.0 * float(price), "until": until}


def run_pod_gpu_cost(run_dir: Path, status: dict[str, Any]) -> dict[str, Any]:
    """`pod_gpu_cost` for a run, reading the launch realization its status names."""
    ref = status.get("last_realization")
    try:
        loaded = json.loads((run_dir / ref).read_text(encoding="utf-8")) if isinstance(ref, str) and ref else {}
    except (OSError, json.JSONDecodeError):
        loaded = {}
    return pod_gpu_cost(loaded if isinstance(loaded, dict) else {}, status)


def format_pod_gpu_cost(cost: dict[str, Any]) -> str:
    """A Pod's GPU cost as the status and completion lines say it: approximate, GPU only, this launch."""
    if "unknown" in cost:
        return f"unknown: {cost['unknown']}"
    amount = "under $0.01" if cost["cost_usd"] < 0.005 else f"{'at most' if cost['until'] == 'found gone' else 'about'} ${cost['cost_usd']:.2f}"
    span = format_seconds(cost["seconds"])
    span = {"stopped": span, "found gone": f"at most {span}, until the Pod was found gone; its stop was not recorded",
            "so far": f"{span} so far; the Pod may still bill"}[cost["until"]]
    return (f"{amount} for {span}, at ${cost['cost_per_h']:.2f}/h (approximate: the GPU's hourly price times the time "
            "from the Pod's launch; storage and network are not included; earlier launches of this run are not counted)")


def _parse_time(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else parsed.astimezone()


def format_cost_ceiling(ceiling: dict[str, Any]) -> str:
    """One line for a cost ceiling. "about": a quote may change before billing starts."""
    if ceiling.get("max_cost") is None:
        return f"unknown: {ceiling.get('reason') or 'no hourly price'}"
    unpriced = ceiling.get("unpriced") or []
    scope = " for the GPUs with a current price" if unpriced else ""
    text = (f"at most about ${ceiling['max_cost']:.2f}{scope} "
            f"({ceiling['max_lease']} at ${ceiling['hourly_price']:.3f}/hr, {ceiling['basis']})")
    if unpriced:
        text += f"; {', '.join(unpriced)}, and landing there is not covered"
    return text + "; disk storage is billed separately"


def _confirm_runpod_launch(
    config: dict[str, Any],
    settings: dict[str, Any],
    *,
    yes: bool,
    max_lease_sec: int,
    wait_for_capacity_sec: int = 0,
    unattended_wait: str | None = None,
    min_cuda_version: str | None = None,
    confirmed_at: str | None = None,
) -> dict[str, Any] | None:
    """Require one authorization before a billable Pod-creation attempt sequence; the stock and price
    shown, or None when the request's writer already confirmed (`confirmed_at`)."""

    if confirmed_at:
        # The command that wrote the launch request showed the price and took the confirmation, so
        # nothing is measured again here; a capacity wait measures stock in its own rounds.
        # A confirmation an older Kura recorded in UTC is shown in local time, as Kura writes its own.
        print(f"Creating the RunPod Pod confirmed at {host_time(confirmed_at) or confirmed_at}", file=sys.stderr)
        return None
    return confirm_launch(
        "Create the RunPod Pod?", yes=yes, cancelled="RunPod launch cancelled; no Pod was created",
        refusal=("RunPod Pod creation requires confirmation in non-interactive mode; "
                 "use --yes only when the user has explicitly instructed this billed launch"),
        show=lambda: _show_runpod_launch(config, settings, max_lease_sec=max_lease_sec, wait_for_capacity_sec=wait_for_capacity_sec,
                                         unattended_wait=unattended_wait, min_cuda_version=min_cuda_version),
    )


def _show_runpod_launch(config: dict[str, Any], settings: dict[str, Any], *, max_lease_sec: int, wait_for_capacity_sec: int,
                        unattended_wait: str | None, min_cuda_version: str | None) -> dict[str, Any]:
    """Print what a RunPod launch will bill (stock, price, lease, cost ceiling); the measurement."""
    measurement = runpod_gpu_availability(config, settings["gpu_type_ids"], min_cuda_version=min_cuda_version)
    candidates = measurement.get("candidates") if measurement.get("status") == "ok" else None
    measured_by_id = {
        candidate.get("gpu_type_id"): candidate
        for candidate in candidates or []
        if isinstance(candidate, dict) and isinstance(candidate.get("gpu_type_id"), str)
    }
    print("RunPod Pod creation will start billing:", file=sys.stderr)
    for gpu_type_id in settings["gpu_type_ids"]:
        candidate = measured_by_id.get(gpu_type_id, {})
        display_name = candidate.get("display_name") if isinstance(candidate.get("display_name"), str) else gpu_type_id
        print(f"  GPU: {display_name} x{settings['gpu_count']}", file=sys.stderr)
        prices: list[str] = []
        for cloud in candidate.get("clouds", []) if isinstance(candidate, dict) else []:
            if not isinstance(cloud, dict) or cloud.get("cloud_type") not in settings["cloud_types"]:
                continue
            price = cloud.get("price_per_hour")
            if isinstance(price, (int, float)) and not isinstance(price, bool):
                prices.append(f"{cloud['cloud_type']} ${price:.3f}/hr")
        print(f"  Hourly price: {'; '.join(prices) if prices else 'unavailable'}", file=sys.stderr)
    if measurement.get("status") != "ok":
        reason = measurement.get("reason")
        if isinstance(reason, str) and reason:
            print(f"  Price lookup: {_redact_secret_text(reason)}", file=sys.stderr)
    if min_cuda_version:
        print(f"  Host CUDA: {min_cuda_version} or newer", file=sys.stderr)
    ceiling = runpod_cost_ceiling(measurement, settings["gpu_type_ids"], max_lease_sec=max_lease_sec)
    print(f"  Maximum lease: {ceiling['max_lease']} after the Pod's container starts; then the Pod deletes itself, collected or not", file=sys.stderr)
    print("  Before its container starts (while RunPod downloads the image) the Pod already bills, outside the lease and the "
          "cost ceiling; Kura's job runner deletes a Pod whose job never starts", file=sys.stderr)
    print(f"  Cost ceiling: {format_cost_ceiling(ceiling)}", file=sys.stderr)
    if unattended_wait:
        print(f"  Unattended wait: {unattended_wait}", file=sys.stderr)
    if wait_for_capacity_sec > 0:
        print(
            f"  Capacity wait: up to {_format_lease_limit(wait_for_capacity_sec)}; "
            "hourly prices may change while waiting",
            file=sys.stderr,
        )
    return measurement


def runpod_api_key(purpose: str) -> str:
    """The RunPod API key, or a MissingSecret that tells the user how to set it."""
    api_key = declared_secret("RUNPOD_API_KEY")
    if not api_key:
        raise MissingSecret("RUNPOD_API_KEY", purpose)
    return api_key


def _require_upload_storage(config: dict[str, Any]) -> None:
    """Refuse to stage or create a Pod under a removed runpod.storage_mode.

    workspace.yaml is checked when it loads; a runner launch request carries the settings
    confirmed when it was written, which may predate the removal. Only staging and Pod
    creation call this: stopping, reconciling, and settling a Pod never refuse on it.
    """
    if config.get("storage_mode", "upload") not in RUNPOD_STORAGE_MODES:
        raise ValueError(
            f"runpod.storage_mode must be 'upload', not {config.get('storage_mode')!r}: the other modes were removed, "
            "because a Pod Kura cannot reach over SSH is never collected; run `kura workspace migrate`, "
            "then start a new run with `kura run new --from <run-id>` if this was a runner launch request"
        )


def _runpod_settings(config: dict[str, Any]) -> dict[str, Any]:
    required = ("gpu_type_ids",)
    missing = [name for name in required if not config.get(name)]
    if missing:
        raise ValueError("runpod requires " + ", ".join(missing))
    gpu_types = config["gpu_type_ids"]
    if not isinstance(gpu_types, list) or not all(isinstance(value, str) and value for value in gpu_types):
        raise ValueError("runpod.gpu_type_ids must be a non-empty list of GPU type IDs")
    ports = config.get("ports")
    if ports is not None:
        if not isinstance(ports, list) or not all(isinstance(port, str) for port in ports):
            raise ValueError("runpod.ports must be a list of strings like '8675/http' or '22/tcp'")
        invalid_ports = []
        for port in ports:
            parts = port.rsplit("/", 1)
            if len(parts) != 2 or parts[1] not in ("http", "tcp"):
                invalid_ports.append(port)
        if invalid_ports:
            raise ValueError("runpod.ports only supports /http and /tcp entries; remove unsupported ports: " + ", ".join(invalid_ports))
    data_center_ids = config.get("data_center_ids")
    if data_center_ids is not None and (not isinstance(data_center_ids, list) or not all(isinstance(value, str) and value for value in data_center_ids)):
        raise ValueError("runpod.data_center_ids must be a list of data center IDs")
    country_codes = config.get("country_codes")
    if country_codes is not None and (not isinstance(country_codes, list) or not all(isinstance(value, str) and value for value in country_codes)):
        raise ValueError("runpod.country_codes must be a list of country codes")
    data_center_priority = config.get("data_center_priority")
    if data_center_priority is not None and data_center_priority not in ("availability", "custom"):
        raise ValueError("runpod.data_center_priority must be availability or custom")
    gpu_type_priority = config.get("gpu_type_priority")
    if gpu_type_priority is not None and gpu_type_priority not in ("availability", "custom"):
        raise ValueError("runpod.gpu_type_priority must be availability or custom")
    problem = runpod_settings_problem(config)
    if problem:
        raise ValueError(problem)
    cloud_types = config.get("cloud_types", ["COMMUNITY", "SECURE"])
    if not isinstance(cloud_types, list) or not cloud_types or not all(value in ("SECURE", "COMMUNITY") for value in cloud_types) or len(set(cloud_types)) != len(cloud_types):
        raise ValueError("runpod.cloud_types must list SECURE and/or COMMUNITY, each once; omit it for both")
    return {
        "gpu_type_ids": gpu_types,
        "gpu_count": config.get("gpu_count", 1),
        "container_disk_gb": config.get("container_disk_gb", DEFAULT_CONTAINER_DISK_GB),
        "workspace_path": config.get("workspace_path", CONTAINER_WORKSPACE),
        "ports": ports,
        "cloud_types": cloud_types,
        "support_public_ip": config.get("support_public_ip"),
        "interruptible": False,
        "data_center_ids": data_center_ids,
        "data_center_priority": data_center_priority,
        "gpu_type_priority": gpu_type_priority,
        "country_codes": country_codes,
    }


def _runpod_gpu_attempts(gpu_type_ids: list[str]) -> list[list[str]]:
    """Return ordered GPU attempts for deterministic fallback."""

    return [[gpu_type_id] for gpu_type_id in gpu_type_ids]


def _runpod_location_attempts(settings: dict[str, Any]) -> list[dict[str, list[str]]]:
    """Expand location filters into GraphQL-compatible single-location attempts."""

    data_centers = settings.get("data_center_ids") or [None]
    countries = settings.get("country_codes") or [None]
    attempts: list[dict[str, list[str]]] = []
    for data_center in data_centers:
        for country in countries:
            attempt: dict[str, list[str]] = {}
            if data_center is not None:
                attempt["dataCenterIds"] = [str(data_center)]
            if country is not None:
                attempt["countryCodes"] = [str(country)]
            attempts.append(attempt)
    return attempts


def _is_runpod_capacity_error(exc: ValueError) -> bool:
    """Return whether a Pod-create failure says the requested GPU is unavailable."""

    text = str(exc).lower()
    markers = (
        "out of capacity",
        "gpu capacity",
        "compute capacity",
        "out of stock",
        "no gpu",
        "no available",
        "none available",
        "no longer any instances",
        "gpu unavailable",
        "gpu is unavailable",
    )
    if any(marker in text for marker in markers):
        return True
    requested_compute = "requested" in text and ("gpu" in text or "instance" in text)
    return requested_compute and ("not available" in text or "unavailable" in text)


def _is_runpod_transient_error(exc: ValueError) -> bool:
    if isinstance(exc, RunPodAPIError):
        return exc.status_code == 429 or exc.status_code >= 500
    text = str(exc).lower()
    return "runpod api is unreachable" in text or any(f"({code})" in text for code in (429, 500, 502, 503, 504))


def unstopped_recovered_pod(run_dir: Path) -> str | None:
    """The ids of the Pods a recovery recorded that nothing has deleted yet (`pods_left`).

    Such a Pod still bills, and a new launch would replace the realization that
    names it, so launching waits until `kura run stop` has deleted it.
    """
    status = _load_status(run_dir)
    reference = status.get("last_realization")
    if not isinstance(reference, str):
        return None
    try:
        realization = json.loads((run_dir / reference).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not (isinstance(realization, dict) and realization.get("recovered_from_intent")):
        return None
    return ", ".join(pods_left(run_dir, status)) or None


def runpod_pods(api_key: str, *, timeout: float = 30.0) -> list[dict[str, Any]]:
    """Every Pod in the RunPod account."""
    query = """
    query myPods {
      myself {
        pods {
          id name imageName desiredStatus costPerHr lastStatusChange
          machine { id dataCenterId gpuDisplayName location }
          runtime { uptimeInSeconds }
        }
      }
    }
    """
    data = _runpod_graphql(query, {}, api_key, timeout=timeout)
    myself = data.get("myself") if isinstance(data.get("myself"), dict) else {}
    pods = myself.get("pods") if isinstance(myself.get("pods"), list) else None
    if pods is None:
        raise ValueError("RunPod did not return the account's Pods")
    return [pod for pod in pods if isinstance(pod, dict)]


def _runpod_pods_named(api_key: str, name: str, *, timeout: float = 30.0) -> list[dict[str, Any]]:
    return [pod for pod in runpod_pods(api_key, timeout=timeout) if pod.get("name") == name and isinstance(pod.get("id"), str)]


def runpod_network_volumes(api_key: str, *, timeout: float = 30.0) -> list[dict[str, Any]]:
    """Every Network Volume in the RunPod account."""
    data = _runpod_graphql("query myVolumes { myself { networkVolumes { id name } } }", {}, api_key, timeout=timeout)
    myself = data.get("myself") if isinstance(data.get("myself"), dict) else {}
    volumes = myself.get("networkVolumes")
    if not isinstance(volumes, list):
        raise ValueError("RunPod did not return the account's Network Volumes")
    return [volume for volume in volumes if isinstance(volume, dict)]


def _discover_pods(api_key: str, name: str, *, settle_sec: float = 5.0) -> list[dict[str, Any]]:
    """Pods carrying `name`, looking twice so a create still settling is seen."""
    found = _runpod_pods_named(api_key, name)
    if not found and settle_sec > 0:
        time.sleep(settle_sec)
        found = _runpod_pods_named(api_key, name)
    return found


def _write_create_intent(run_dir: Path, realization_id: str, *, pod_name: str, request: dict[str, Any], image: str, logs_path: str, purpose: str | None = None, controlled_by: dict[str, Any] | None = None) -> None:
    """Record that Kura is about to create a Pod, before the request is sent."""
    requested_at = _now()
    path = run_dir / "realizations" / f"{realization_id}{CREATE_INTENT_SUFFIX}"
    path.parent.mkdir(exist_ok=True)
    _write_json(path, as_record("pod_create_intent", {
        "realization_id": realization_id, "executor": "runpod",
        "pod_name": pod_name, "requested_at": requested_at, "remote_image": image, "logs_path": logs_path,
        "request": request, **({"purpose": purpose} if purpose else {}),
        **({"controlled_by": controlled_by} if controlled_by else {}),
    }))
    record_launch_phase(run_dir, realization_id, "pod_create_requested", at=requested_at)

    def mutate(latest: dict[str, Any]) -> None:
        latest.update({"state": "launching", "host": "runpod", "started": None, "ended": None, "exit_code": None})
        # A previous realization's Pod, exit, and collection must never be mistaken for this one's.
        for key in PER_LAUNCH_STATUS_FIELDS:
            latest.pop(key, None)

    _mutate_run_status(run_dir, mutate)


# Status fields that describe one launch's Pod; a new launch starts without them.
PER_LAUNCH_STATUS_FIELDS = (
    "pod_id", "last_observation", "pod_stopped_at", "pod_missing_at",
    "remote_state", "remote_exit_code", "remote_ended", "remote_exit", "last_remote_exit_observation", "downloaded_run",
)


def confirm_runpod_billing(
    config: dict[str, Any], image: str, *, yes: bool, max_lease_sec: int,
    wait_for_capacity_sec: int = 0, unattended_wait: str | None = None,
) -> dict[str, Any]:
    """Show the launch's cost and take the user's confirmation without creating anything.

    The job runner launches later from the same settings; a confirmation is the
    writer's, never the runner's.
    """
    settings = _runpod_settings(config)
    min_cuda = runpod_min_cuda_version(image)
    return _confirm_runpod_launch(
        config, settings, yes=yes, max_lease_sec=max_lease_sec, wait_for_capacity_sec=wait_for_capacity_sec,
        unattended_wait=unattended_wait, min_cuda_version=min_cuda,
    )


def _hand_over_unconfirmed_create(run_dir: Path, realization_id: str, pod_name: str, error: str) -> ValueError:
    at = _now()
    write_create_unconfirmed(run_dir, realization_id, error=error)

    def mutate(latest: dict[str, Any]) -> None:
        latest.update({"state": "interrupted", "ended": at, "exit_code": None})
        latest.pop("capacity_wait", None)

    _mutate_run_status(run_dir, mutate)
    append_run_event(run_dir, {"event": "runpod_create_unconfirmed", "timestamp": at, "executor": "runpod", "realization_id": realization_id, "pod_name": pod_name, "error": error})
    return ValueError(
        f"RunPod did not confirm whether it created Pod {pod_name} ({error}). Kura does not retry a create it cannot "
        f"confirm, because a retry could start a second billed Pod. Run `kura run reconcile {run_dir.name}`: it looks "
        "for the Pod by name, records what it finds, and tells you whether to stop it before a new run starts."
    )


def _pod_made_by_failed_create(run_dir: Path, realization_id: str, api_key: str, pod_name: str, exc: ValueError) -> dict[str, Any] | None:
    """Whether a failed create made a Pod after all: the one Pod by its name, None when it made none,
    or the run handed over to the user when the answer is not known.

    The reply's HTTP status is read before its text. RunPod refused the request,
    so no Pod exists and nothing is looked up, when it answered 401 or 403 (the
    key), 429 (the rate limit), or below 500 with a capacity text. Everything
    else (a server error whatever its text, no reply, a reply Kura cannot read)
    does not say whether RunPod created the Pod, so it is looked up by name
    before anything is created again. A complete listing without the name means
    nothing was created and the next candidate may be tried.
    """
    status_code = exc.status_code if isinstance(exc, RunPodAPIError) else None
    if runpod_key_refused(exc) or status_code == 429:
        return None
    if status_code is not None and status_code < 500 and _is_runpod_capacity_error(exc):
        return None
    error = _redact_secret_text(str(exc))
    try:
        found = _discover_pods(api_key, pod_name)
    except ValueError as lookup:
        raise _hand_over_unconfirmed_create(run_dir, realization_id, pod_name, f"{error}; looking it up also failed: {_redact_secret_text(str(lookup))}") from exc
    if len(found) > 1:
        raise _hand_over_unconfirmed_create(run_dir, realization_id, pod_name, f"{error}; RunPod lists {len(found)} Pods by that name") from exc
    return found[0] if found else None


def resolve_runpod_create_intents(run_dir: Path) -> list[str]:
    """Settle every unresolved create intent: from its realization when the launch recorded one
    (no secret, no lookup), otherwise by discovery only.

    Never creates or deletes a Pod. A Pod found is recorded as interrupted with
    its id, so `kura run stop` deletes it; finding none records the launch as
    failed, unless the run was waiting for capacity (`in_capacity_wait`): that
    intent came from a refused create in the wait, so the run stays in its wait
    and the confirmed launch continues it, as it does when no intent was written.
    Returns one line per settled intent for the user.
    """
    intents = unresolved_create_intents(run_dir, "runpod")
    if not intents:
        return []
    api_key: str | None = None  # only discovery needs it; settling from a realization reads no secret
    lines = []
    for intent_path in intents:
        intent = json.loads(intent_path.read_text(encoding="utf-8"))
        realization_id = intent_path.name[: -len(CREATE_INTENT_SUFFIX)]
        if (intent_path.parent / f"{realization_id}.json").exists():
            settle_status_from_realization(run_dir, intent_path.parent / f"{realization_id}.json")
            lines.append(f"the launch recorded {realization_id}.json but stopped before status followed it; status now does")
            continue
        pod_name = _intent_pod_name(run_dir, realization_id, intent)
        if api_key is None:
            api_key = runpod_api_key("needed to look for a Pod a crashed launch may have created")
        pods = _discover_pods(api_key, pod_name)
        at = _now()
        realization_path = run_dir / "realizations" / f"{realization_id}.json"
        base = {
            "id": realization_id, "executor": "runpod", "recovered_from_intent": intent_path.name,
            "remote_image": intent.get("remote_image"), "request": intent.get("request"), "logs_path": intent.get("logs_path"),
            **({"controlled_by": intent["controlled_by"]} if isinstance(intent.get("controlled_by"), dict) else {}),
            **({"purpose": intent["purpose"]} if isinstance(intent.get("purpose"), str) else {}), **kura_provenance(),
        }
        if not pods and in_capacity_wait(_load_status(run_dir)):
            realization = {**base, "state": "queued", "pod": None}
            lines.append(f"no Pod named {pod_name} exists, so nothing is billing; the run was waiting for capacity, so its capacity wait "
                         f"continues when the job runner next follows it (`kura run execute {run_dir.name}`)")
        elif not pods:
            realization = {**base, "state": "launch_failed", "attempted_at": intent.get("requested_at"), "pod": None,
                           "error": f"RunPod has no Pod named {pod_name}: it was never created, or it was already deleted"}
            lines.append(f"no Pod named {pod_name} exists, so nothing is billing; the launch is recorded as failed (a render run needs compiling again before its next launch)")
        else:
            pods = sorted(pods, key=lambda pod: -((pod.get("runtime") or {}).get("uptimeInSeconds") or 0))
            realization = {**base, "state": "interrupted", "launched_at": intent.get("requested_at"), "pod": _runpod_pod_snapshot(pods[0]),
                           "error": "the launch stopped before Kura recorded this Pod; its job was not started by Kura"}
            if len(pods) > 1:
                realization["duplicate_pod_ids"] = [pod["id"] for pod in pods[1:]]
            ids = ", ".join(pod["id"] for pod in pods)
            lines.append(f"found Pod {ids} named {pod_name}; it is recorded as interrupted and still billing: run `kura run stop {run_dir.name}` to delete it")
        _write_json(realization_path, as_record("realization", realization))

        # Status follows the realization through the one launch writer, as its projection does.
        _mutate_run_status(run_dir, lambda latest, realization=realization, realization_id=realization_id: point_status_at_launch(latest, realization_id, realization))
        append_run_event(run_dir, {"event": "runpod_create_intent_resolved", "timestamp": at, "executor": "runpod", "realization_id": realization_id,
                                   "pod_name": pod_name, "pod_ids": [pod["id"] for pod in pods]})
    return lines


def _runpod_training_env(
    spec_env: dict[str, str], *, workspace_path: str, run_id: str, realization_id: str,
) -> dict[str, str]:
    return {**spec_env, **kura_container_env(workspace_path=workspace_path, run_id=run_id, realization_id=realization_id)}


def _runpod_session_env(*, workspace_path: str, run_id: str) -> dict[str, str]:
    return kura_container_env(workspace_path=workspace_path, run_id=run_id)


def _local_reserve_bytes(run_dir: Path, config: dict[str, Any]) -> int:
    # Imported here: kura.run_commands.plan imports this module.
    from kura.run_commands.plan import local_reserve_bytes

    return local_reserve_bytes(run_dir, config)


def _stage_selected_files(*, workspace: Path, run_dir: Path, run: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    """Stage exactly the files a manifest-v2 run's frozen handoff selected."""
    inventory = build_transfer_inventory(workspace, run_dir, run)
    estimate = estimate_transfer(inventory)
    transfer_dir = run_dir / "transfer"
    transfer_dir.mkdir(exist_ok=True)
    ensure_free_bytes(transfer_dir, _local_reserve_bytes(run_dir, config) + estimate["local_stage_free_bytes"], context="RunPod stage", config=config)
    archive_name = f"kura-upload-{run_dir.name}.tar"
    archive_path = transfer_dir / archive_name
    manifest_path = transfer_dir / f"kura-upload-{run_dir.name}.manifest.json"
    proof = write_transfer_archive(workspace, run_dir, inventory, archive_path)
    write_transfer_manifest(manifest_path, proof)
    record = {
        "timestamp": _now(),
        "executor": "runpod",
        "storage_mode": "upload",
        "transfer": "selected-files",
        "archive": str(archive_path.relative_to(run_dir)),
        "archive_name": archive_name,
        "manifest": str(manifest_path.relative_to(run_dir)),
        "total_bytes": proof["payload_bytes"],
        "remote_peak_bytes": proof["tar_bytes"] + proof["payload_bytes"],
        **proof,
    }
    stage_path = run_dir / "realizations" / f"stage-{_realization_id()}.json"
    stage_path.parent.mkdir(exist_ok=True)
    _write_json(stage_path, as_record("stage", record))
    _mutate_run_status(run_dir, lambda latest: latest.update({"last_stage": str(stage_path.relative_to(run_dir))}))
    append_run_event(run_dir, {
        "event": "run_staged",
        **{key: value for key, value in record.items() if key != "entries"},
        "files": len(record["entries"]),
    })
    return {**record, "stage_record": str(stage_path.relative_to(run_dir))}


def stage_runpod(*, workspace: Path, run_dir: Path, dataset_ids: list[str] | None = None, dataset_id: str | None = None, config: dict[str, Any]) -> dict[str, Any]:
    """Explicitly upload the compiled inputs needed by a RunPod Pod; `config` is the workspace configuration."""
    # Artifact lookups return resolved paths; staged names are relative to the
    # same resolved workspace even when it is reached through a symlink.
    workspace = workspace.resolve()
    run_dir = run_dir.resolve()
    runpod_config = config.get("runpod") if isinstance(config.get("runpod"), dict) else {}
    _require_upload_storage(runpod_config)
    try:
        run = load_yaml(run_dir / "resolved" / "manifest.lock.yaml")
    except (OSError, YAMLError) as exc:
        raise ValueError("cannot stage invalid resolved manifest") from exc
    if not isinstance(run, dict):
        raise ValueError("cannot stage invalid resolved manifest")
    if (run_dir / "resolved" / "dataset-projection.lock.json").is_file():
        return _stage_selected_files(workspace=workspace, run_dir=run_dir, run=run, config=config)
    raw_ids = dataset_ids or ([dataset_id] if dataset_id else [])
    ids = list(dict.fromkeys(item for item in raw_ids if item))
    dependency = resume_artifact_directory(workspace, run)
    sources = [run_dir / "run.yaml", run_dir / "resolved", *(workspace / "datasets" / item for item in ids)]
    if dependency is not None:
        sources.append(dependency)
    files: list[tuple[Path, str]] = []
    for source in sources:
        if not source.exists():
            raise ValueError(f"cannot stage missing path: {source}")
        if source.is_file():
            files.append((source, str(source.relative_to(workspace))))
            continue
        for path in sorted(source.rglob("*")):
            relative = path.relative_to(source)
            if "_latent_cache" in relative.parts or path.name == ".aitk_size.json" or path.name.endswith(":Zone.Identifier"):
                continue
            if path.is_file() and not path.is_symlink():
                if not os.access(path, os.R_OK):
                    raise ValueError(f"cannot stage unreadable file: {path}")
                files.append((path, str(path.relative_to(workspace))))
    if not files:
        raise ValueError("nothing to stage")
    total_bytes = sum(path.stat().st_size for path, _ in files)
    staged_at = _now()
    transfer_dir = run_dir / "transfer"
    transfer_dir.mkdir(exist_ok=True)
    # Compressed, the archive is at most about the payload (model weights barely compress).
    ensure_free_bytes(transfer_dir, _local_reserve_bytes(run_dir, config) + total_bytes, context="RunPod stage", config=config)
    archive_name = f"kura-upload-{run_dir.name}.tar.gz"
    archive_path = transfer_dir / archive_name
    with tarfile.open(archive_path, "w:gz") as archive:
        for path, key in files:
            archive.add(path, arcname=key)
    storage_label = {"storage_mode": "upload", "archive": str(archive_path.relative_to(run_dir)), "archive_name": archive_name}
    record = {"timestamp": staged_at, "executor": "runpod", **storage_label, "files": [key for _, key in files], "total_bytes": total_bytes}
    stage_path = run_dir / "realizations" / f"stage-{_realization_id()}.json"
    stage_path.parent.mkdir(exist_ok=True)
    _write_json(stage_path, as_record("stage", record))
    _mutate_run_status(run_dir, lambda latest: latest.update({"last_stage": str(stage_path.relative_to(run_dir))}))
    append_run_event(run_dir, {"event": "run_staged", **record})
    return {**record, "stage_record": str(stage_path.relative_to(run_dir))}


_POSTFLIGHT_STATUSES = frozenset({"matched", "changed", "uncheckable"})


def _read_json_object(path: Path) -> dict[str, Any]:
    """Read a record written outside this process; anything but a JSON object is a ValueError."""
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"record {path.name} is unreadable: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"record {path.name} is not a JSON object")
    return value


def _remote_postflight(path: Path) -> tuple[str, str, str]:
    """The Pod's postflight verdicts, or ``uncheckable`` for anything missing or malformed."""
    try:
        record = _read_json_object(path)
    except ValueError:
        return "uncheckable", "uncheckable", "uncheckable"

    def verdict(key: str, allowed: frozenset[str]) -> str:
        value = record.get(key)
        return value if isinstance(value, str) and value in allowed else "uncheckable"

    sources = verdict("source_stat_verification", frozenset({"matched", "changed"}))
    links = verdict("view_link_verification", frozenset({"matched", "changed"}))
    derived = (
        "uncheckable" if "uncheckable" in {sources, links}
        else "changed" if "changed" in {sources, links}
        else "matched"
    )
    # The overall verdict must agree with its parts; anything else is untrusted.
    status = derived if verdict("status", frozenset({"matched", "changed"})) == derived else "uncheckable"
    return status, sources, links


def _announce_postflight(run_dir: Path, realization_id: str, ref: str, record: dict[str, Any]) -> None:
    """Append the postflight event once for ``ref``."""
    # A projection proves the event exists only when it says the event was
    # recorded; otherwise scan, which also backfills an event whose append
    # failed earlier or was lost in a crash before the projection.
    announced = _load_status(run_dir).get("dataset_input_postflight")
    proven = isinstance(announced, dict) and announced.get("record") == ref and announced.get("event_recorded") is True
    if not proven and not _event_exists(
        run_dir, event="dataset_input_postflight", realization_id=realization_id, record=ref,
    ):
        append_run_event(run_dir, {
            "event": "dataset_input_postflight",
            "timestamp": record["observed_at"],
            "realization_id": realization_id,
            "record": ref,
            "status": record["status"],
        })


def _postflight_projection(ref: str, record: dict[str, Any]) -> dict[str, Any]:
    warning = dataset_input_drift_warning(record["status"])
    return {
        "status": record["status"],
        "record": ref,
        # A Pod is discarded with its disposable view; nothing is left to clean.
        "view_cleanup": "not-required",
        **({"warning": warning} if warning else {}),
    }


def finalize_runpod_dataset_handoff(
    run_dir: Path, downloaded_run: Path, realization_id: str,
) -> tuple[str, dict[str, Any]] | None:
    """Bring the Pod's input records home and write the post-training input record.

    Pod-owned remote records are copied into ``realizations/`` without
    overwriting a record that already exists. The local source stat check is combined with
    the Pod's own postflight. Records read from outside are validated here;
    any problem is raised as ``ValueError`` or ``OSError`` for
    ``project_runpod_dataset_handoff`` to record as uncheckable. Returns the
    record reference and content; announcing it is the caller's separate step.
    """
    if not handoff_was_frozen(run_dir):
        return None
    local = run_dir / "realizations"
    local.mkdir(exist_ok=True)
    remote = downloaded_run / "realizations"
    conflicts: list[str] = []
    # Only names the Pod writes come home. A snapshot file named like a
    # controller-owned record (this postflight, the realization, a stage) must
    # not appear locally and be trusted as the controller's own.
    pod_owned = {
        f"{realization_id}.runpod-input.json",
        f"{realization_id}.runpod-input-postflight.json",
        f"{realization_id}.ai-toolkit-video-preflight.json",
        f"{realization_id}.musubi-video-preflight.json",
    }
    for record in sorted(remote.glob("*.json")) if remote.is_dir() else []:
        if record.name not in pod_owned and not record.name.startswith("remote-exit-"):
            continue
        target = local / record.name
        if not target.exists():
            # Whole or not at all: a truncated copy would later read as a conflicting record.
            atomic_write_bytes(target, record.read_bytes())
        elif target.read_bytes() != record.read_bytes():
            conflicts.append(record.name)
    postflight_ref = f"realizations/{realization_id}.dataset-input-postflight.json"
    postflight_path = run_dir / postflight_ref
    if postflight_path.is_file():
        postflight = _read_json_object(postflight_path)
        if (
            postflight.get("schema_version") != 1
            or postflight.get("realization_id") != realization_id
            or not isinstance(postflight.get("observed_at"), str)
            or postflight.get("status") not in _POSTFLIGHT_STATUSES
        ):
            raise ValueError("existing dataset input postflight record is malformed")
    else:
        workspace = run_dir.parent.parent
        try:
            lock, _ = load_frozen_dataset_handoff(run_dir / "resolved")
            source_changes = inspect_dataset_sources(workspace, lock)
            local_status = "changed" if source_changes else "matched"
        except (OSError, ValueError) as exc:
            source_changes, local_status = [_redact_secret_text(str(exc))], "uncheckable"
        remote_path = local / f"{realization_id}.runpod-input-postflight.json"
        remote_status, remote_sources, remote_links = _remote_postflight(remote_path)
        statuses = {local_status, remote_status}
        status = "uncheckable" if "uncheckable" in statuses else "changed" if "changed" in statuses else "matched"
        postflight = {
            "schema_version": 1,
            "realization_id": realization_id,
            "observed_at": _now(),
            "status": status,
            "source_stat_verification": local_status,
            "source_changes": source_changes,
            "remote_record": f"realizations/{remote_path.name}",
            "remote_source_stat_verification": remote_sources,
            "remote_view_link_verification": remote_links,
            **({"record_conflicts": conflicts} if conflicts else {}),
        }
        _write_json(postflight_path, as_record("dataset_input_postflight", postflight))
    return postflight_ref, postflight


def bring_home_ai_toolkit_models(run_dir: Path, downloaded_run: Path, realization_id: str) -> None:
    """Copy the Pod's AI-Toolkit model listing into ``realizations/``; never raises.

    Any AI-Toolkit command that declares MODELS_PATH gets one, with or without
    a frozen dataset handoff, so this is apart from the handoff records. Only
    this realization's name comes home, and a record already present is kept;
    it is written whole or not at all, so an interrupted copy leaves no
    truncated record for a later collection to keep. A lost listing costs a
    record, never the download.
    """
    name = f"{realization_id}{AI_TOOLKIT_MODELS_RECORD_SUFFIX}"
    remote = downloaded_run / "realizations" / name
    target = run_dir / "realizations" / name
    try:
        if remote.is_file() and not target.exists():
            atomic_write_bytes(target, remote.read_bytes())
    except OSError:
        return


def project_runpod_dataset_handoff(run_dir: Path, downloaded_run: Path, realization_id: str) -> dict[str, Any] | None:
    """Project post-training input drift for a download; never raises.

    Drift is a warning, so recording it must never block the download that
    lets the Pod be stopped. A failure becomes its own append-only
    ``uncheckable`` record and event; status alone carries it only when even
    that record cannot be written.
    """
    detail: str | None = None
    try:
        finalized = finalize_runpod_dataset_handoff(run_dir, downloaded_run, realization_id)
        if finalized is None:
            return None
        ref, record = finalized
    except (OSError, ValueError) as exc:
        detail = _redact_secret_text(str(exc))
        ref = f"realizations/{realization_id}.dataset-input-postflight-uncheckable-{_realization_id()}.json"
        record = {
            "schema_version": 1,
            "realization_id": realization_id,
            "observed_at": _now(),
            "status": "uncheckable",
            "error": detail,
        }
        try:
            _write_json(run_dir / ref, as_record("dataset_input_postflight", record))
        except OSError as write_error:
            return {
                "status": "uncheckable",
                "view_cleanup": "not-required",
                "warning": dataset_input_drift_warning("uncheckable"),
                "error": f"{detail}; the uncheckable record could not be written: {_redact_secret_text(str(write_error))}",
            }
    # The record exists from here on; status always refers to it, and a missing
    # event is noted rather than hiding the record.
    projection = _postflight_projection(ref, record)
    errors = [detail] if detail else []
    try:
        _announce_postflight(run_dir, realization_id, ref, record)
        projection["event_recorded"] = True
    except (OSError, ValueError) as event_error:
        projection["event_recorded"] = False
        errors.append(f"the postflight event could not be appended: {_redact_secret_text(str(event_error))}")
    if errors:
        projection["error"] = "; ".join(errors)
    return projection


def _runpod_state(pod: dict[str, Any]) -> str:
    """The run state a Pod's desired status implies; the Pod API has no process exit code, so none is invented."""
    desired = pod.get("desiredStatus")
    if desired == "RUNNING":
        return "running"
    if desired == "TERMINATED":
        return "interrupted"
    return "unknown"


def _runpod_pod_snapshot(pod: dict[str, Any]) -> dict[str, Any]:
    # Only fields Kura's Pod queries select. Older records also carry `last_started_at`, `public_ip`,
    # and `port_mappings`; readers keep accepting them.
    machine = pod.get("machine") if isinstance(pod.get("machine"), dict) else {}
    return {
        "id": pod.get("id"),
        "name": pod.get("name"),
        "desired_status": pod.get("desiredStatus"),
        "last_status_change": pod.get("lastStatusChange"),
        "cost_per_h": pod.get("costPerHr"),
        "machine": {
            "id": machine.get("id"),
            "data_center_id": machine.get("dataCenterId"),
            "gpu_display_name": machine.get("gpuDisplayName"),
            "memory_gb": pod.get("memoryInGb"),
            "vcpu_count": pod.get("vcpuCount"),
        },
    }


# Kura reaches every Pod it creates over SSH: inputs arrive, the job runs, and outputs leave that way.
SSH_PORT = "22/tcp"


def pod_ports(ports: Any) -> list[str]:
    """The ports a Pod Kura creates opens: the configured ones in their order, with `22/tcp` added
    when they leave it out, since Kura can neither collect nor stop the job of a Pod it cannot reach."""
    listed = [port for port in ports if isinstance(port, str)] if isinstance(ports, list) else []
    return listed if SSH_PORT in listed else [*listed, SSH_PORT]


# The env name a Pod reads Kura's SSH public key from; a public key, never a secret.
SSH_PUBLIC_KEY_ENV = "KURA_SSH_PUBLIC_KEY"


def _pod_ssh_setup_shell() -> str:
    """Start sshd on a Pod and let in Kura's own key, for every Pod Kura creates.

    `authorized_keys` holds Kura's key (`KURA_SSH_PUBLIC_KEY`, sent by `_pod_create_request`)
    and, when present, the account keys RunPod puts in `PUBLIC_KEY`, so a person keeps the
    manual access RunPod gives them.
    """
    return r'''
if ! command -v sshd >/dev/null 2>&1; then
  apt-get update >> "$KURA_LOG_PATH" 2>&1
  DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends openssh-server >> "$KURA_LOG_PATH" 2>&1
fi
mkdir -p /run/sshd /root/.ssh
chmod 700 /root/.ssh
printf '%s\n' "${KURA_SSH_PUBLIC_KEY:-}" "${PUBLIC_KEY:-}" | grep '^ssh-' > /root/.ssh/authorized_keys || true
chmod 600 /root/.ssh/authorized_keys
/usr/sbin/sshd >> "$KURA_LOG_PATH" 2>&1 || true
'''.strip()


def _pod_create_request(
    run_dir: Path, realization_id: str, settings: dict[str, Any], *, image: str, env: dict[str, str], start_script: str, max_lease_sec: int,
) -> dict[str, Any]:
    """The one Pod create request every launch sends; each attempt adds its GPU, cloud, and location.

    Training and render pass what really differs: the image, the env, and the script the Pod runs
    after the maximum lease is armed. The volume is fixed at 0 where the request is sent
    (`_runpod_graphql_create_input`).
    """
    secret_keys = [key for key in env if _is_secret(key)]
    if secret_keys:
        raise ValueError(undeclared_secret_refusal("RunPod pod env", secret_keys))
    # Every Pod lets in Kura's own key, so reaching it needs nothing set up in the RunPod account.
    env = {**env, SSH_PUBLIC_KEY_ENV: runpod_ssh_key()[1].read_text(encoding="utf-8").strip()}
    request: dict[str, Any] = {
        "name": _intent_pod_name(run_dir, realization_id, {}),
        "gpuCount": settings["gpu_count"],
        "containerDiskInGb": settings["container_disk_gb"],
        "interruptible": settings["interruptible"],
        "env": env,
        "minCudaVersion": runpod_min_cuda_version(image),
        "imageName": image,
        "dockerStartCmd": ["sh", "-lc", _pod_start_script(start_script, max_lease_sec=max_lease_sec, log_path=env["KURA_LOG_PATH"])],
        "ports": pod_ports(settings.get("ports")),
    }
    if settings.get("support_public_ip") is not None:
        request["supportPublicIp"] = bool(settings["support_public_ip"])
    return request


def _recorded_request(request: dict[str, Any], settings: dict[str, Any]) -> dict[str, Any]:
    """A create request as records hold it: secrets hidden, with the candidates it was chosen from."""
    return {
        **request, "env": _safe_env(request["env"]),
        "gpuTypeCandidates": settings["gpu_type_ids"], "gpuTypePriority": settings.get("gpu_type_priority"),
        "cloudTypeCandidates": settings["cloud_types"],
        "dataCenterCandidates": settings.get("data_center_ids"), "dataCenterPriority": settings.get("data_center_priority"),
        "countryCandidates": settings.get("country_codes"),
    }


def _create_pod(
    run_dir: Path,
    *,
    realization_id: str,
    request: dict[str, Any],
    settings: dict[str, Any],
    config: dict[str, Any],
    facts: dict[str, Any],
    purpose: str | None = None,
    controlled_by: dict[str, Any] | None = None,
    dry_run: bool = False,
    yes: bool = False,
    max_lease_sec: int,
    wait_for_capacity_sec: int = 0,
    capacity_poll_interval_sec: int = 30,
    unattended_wait: str | None = None,
) -> str | None:
    """Create one Pod from `request` and record the launch; every Pod Kura creates is created here.

    Takes the billing confirmation, writes the create intent before the first create, tries
    each GPU, cloud, and location candidate in order (or waits for capacity when
    `wait_for_capacity_sec` is set), asks `_pod_made_by_failed_create` after every failed
    create, and records the realization and status. `facts` are what the realization records
    besides the Pod and its request.
    """
    image = request["imageName"]
    log_path = request["env"]["KURA_LOG_PATH"]
    pod_name = request["name"]
    safe_request = _recorded_request({**request, "gpuTypeIds": _runpod_gpu_attempts(settings["gpu_type_ids"])[0]}, settings)
    if dry_run:
        print(json.dumps({"runpod_create_request": safe_request, "logs_path": log_path}, ensure_ascii=False, indent=2))
        return None
    api_key = runpod_api_key("needed to launch a RunPod run")
    if wait_for_capacity_sec < 0:
        raise ValueError("wait_for_capacity_sec must be zero or greater")
    if wait_for_capacity_sec and capacity_poll_interval_sec <= 0:
        raise ValueError("capacity_poll_interval_sec must be greater than zero while waiting for capacity")
    confirmation_measurement: dict[str, Any] | None = _confirm_runpod_launch(
        config,
        settings,
        yes=yes,
        max_lease_sec=max_lease_sec,
        wait_for_capacity_sec=wait_for_capacity_sec,
        unattended_wait=unattended_wait,
        min_cuda_version=request["minCudaVersion"],
        confirmed_at=request_confirmed_at(controlled_by or {}),
    )
    launch = {
        "id": realization_id, "executor": "runpod", **({"controlled_by": controlled_by} if controlled_by else {}),
        **({"purpose": purpose} if purpose else {}),
    }
    pod: dict[str, Any] | None = None
    used_request: dict[str, Any] | None = None
    launch_errors: list[dict[str, str]] = []
    capacity_wait_started_at: str | None = None
    capacity_wait_closed = False

    def close_capacity_wait(outcome: str, **end: Any) -> None:
        """Write the wait's one end line, if a wait started; the last line says where it stands."""
        nonlocal capacity_wait_closed
        if capacity_wait_started_at is None or capacity_wait_closed:
            return
        capacity_wait_closed = True
        append_capacity_wait(run_dir, realization_id, as_record("capacity_wait_end", {"at": _now(), "outcome": outcome, "failed_rounds": capacity_rounds, **end}))

    capacity_wait_started_monotonic = time.monotonic()
    capacity_rounds = 0
    transient_rounds = 0
    controller_phase = "probe"
    intent_written = False
    try:
        while pod is None:
            if wait_for_capacity_sec and capacity_rounds and time.monotonic() - capacity_wait_started_monotonic >= wait_for_capacity_sec:
                break
            launch_errors = []
            round_exceptions: list[ValueError] = []
            attempts: list[tuple[list[str], str, dict[str, list[str]]]] = []
            transient_probe = False
            if wait_for_capacity_sec:
                controller_phase = "probe"
                measurement = confirmation_measurement
                confirmation_measurement = None
                if measurement is None:
                    measurement = runpod_gpu_availability(config, settings["gpu_type_ids"], min_cuda_version=request["minCudaVersion"])
                if measurement.get("status") == "ok":
                    for candidate in measurement.get("candidates", []):
                        if not isinstance(candidate, dict) or not isinstance(candidate.get("gpu_type_id"), str):
                            continue
                        for cloud in candidate.get("clouds", []):
                            if isinstance(cloud, dict) and cloud.get("available") and cloud.get("cloud_type") in settings["cloud_types"]:
                                attempts.extend(
                                    ([candidate["gpu_type_id"]], cloud["cloud_type"], placement)
                                    for placement in _runpod_location_attempts(settings)
                                )
                    if not attempts:
                        transient_rounds = 0
                        launch_errors.append({"gpu_type_ids": ", ".join(settings["gpu_type_ids"]), "cloud_type": ", ".join(settings["cloud_types"]), "error": "RunPod stock snapshot reports no matching GPU capacity", "classification": "capacity"})
                else:
                    kind = str(measurement.get("error_kind") or "request")
                    launch_errors.append({"gpu_type_ids": ", ".join(settings["gpu_type_ids"]), "cloud_type": "availability-probe", "error": _redact_secret_text(str(measurement.get("reason") or "RunPod availability probe failed")), "classification": kind})
                    transient_probe = kind in {"rate_limit", "transient"}
                    if not transient_probe:
                        break
                    transient_rounds += 1
            else:
                attempts = [
                    (gpu_type_ids, cloud_type, placement)
                    for gpu_type_ids in _runpod_gpu_attempts(settings["gpu_type_ids"])
                    for cloud_type in settings["cloud_types"]
                    for placement in _runpod_location_attempts(settings)
                ]

            for gpu_type_ids, cloud_type, placement in attempts:
                attempt_request = dict(request)
                attempt_request["gpuTypeIds"] = gpu_type_ids
                attempt_request["cloudType"] = cloud_type
                attempt_request.update(placement)
                controller_phase = "create"
                if not intent_written:
                    _write_create_intent(run_dir, realization_id, pod_name=pod_name, request=safe_request, image=image, logs_path=log_path, purpose=purpose, controlled_by=controlled_by)
                    intent_written = True
                try:
                    pod = _runpod_request("POST", "/pods", api_key, attempt_request)
                    used_request = attempt_request
                    controller_phase = "probe"
                    break
                except ValueError as exc:
                    pod = _pod_made_by_failed_create(run_dir, realization_id, api_key, pod_name, exc)
                    if pod is not None:
                        used_request = attempt_request
                        controller_phase = "probe"
                        break
                    round_exceptions.append(exc)
                    classification = "capacity" if _is_runpod_capacity_error(exc) else "transient" if _is_runpod_transient_error(exc) else "fatal"
                    launch_errors.append({"gpu_type_ids": ", ".join(gpu_type_ids), "cloud_type": cloud_type, "error": _redact_secret_text(str(exc)), "classification": classification})
                    controller_phase = "probe"
            if pod is not None:
                break
            retryable_create = bool(round_exceptions) and all(_is_runpod_capacity_error(exc) or _is_runpod_transient_error(exc) for exc in round_exceptions)
            if not wait_for_capacity_sec or (attempts and not retryable_create):
                break
            if any(_is_runpod_transient_error(exc) for exc in round_exceptions):
                transient_rounds += 1
            elif round_exceptions:
                transient_rounds = 0
            elapsed = time.monotonic() - capacity_wait_started_monotonic
            if elapsed >= wait_for_capacity_sec:
                break
            capacity_rounds += 1
            now = _now()
            if capacity_wait_started_at is None:
                capacity_wait_started_at = now
                append_run_event(
                    run_dir,
                    {
                        "event": "runpod_capacity_wait_started",
                        "timestamp": now,
                        "executor": "runpod",
                        "timeout_sec": wait_for_capacity_sec,
                        "poll_interval_sec": capacity_poll_interval_sec,
                        "attempts": capacity_rounds,
                        "gpu_type_ids": settings["gpu_type_ids"],
                        "cloud_types": settings["cloud_types"],
                    },
                )
            remaining = max(wait_for_capacity_sec - elapsed, 0)
            capacity_wait = {
                "started_at": capacity_wait_started_at,
                "attempts": capacity_rounds,
                "last_attempt_at": now,
                "remaining_sec": round(remaining),
                "poll_interval_sec": capacity_poll_interval_sec,
                "gpu_type_ids": settings["gpu_type_ids"],
                "cloud_types": settings["cloud_types"],
                "last_result": launch_errors[-1].get("classification") if launch_errors else "capacity",
            }
            append_capacity_wait(run_dir, realization_id, as_record("capacity_wait_round", capacity_wait))

            def mutate_queued(latest: dict[str, Any], capacity_wait: dict[str, Any] = capacity_wait) -> None:
                latest.update({"state": "queued", "started": None, "ended": None, "exit_code": None, "host": "runpod", "capacity_wait": capacity_wait})
                latest.pop("pod_id", None)
                latest.pop("last_observation", None)

            _mutate_run_status(run_dir, mutate_queued)
            backoff = min(2 ** min(transient_rounds, 4), 10) if transient_probe or transient_rounds else 1
            sleep_for = min(capacity_poll_interval_sec * backoff, 300, remaining)
            print(
                f"RunPod capacity unavailable; waiting {sleep_for:.0f}s "
                f"before probe {capacity_rounds + 1} (up to {remaining:.0f}s remaining).",
                file=sys.stderr,
            )
            controller_phase = "sleep"
            sleep_checking_stop(sleep_for)
            controller_phase = "probe"
    except KeyboardInterrupt as exc:
        cancelled_at = _now()
        if capacity_wait_started_at is not None:
            close_capacity_wait("cancelled")
        # RunPod may have created the Pod, or did and its reply was in hand when the interrupt came.
        if intent_written and (controller_phase == "create" or pod is not None):
            raise _hand_over_unconfirmed_create(run_dir, realization_id, pod_name, "the launch was interrupted while RunPod was creating the Pod") from exc

        def mutate_cancelled(latest: dict[str, Any]) -> None:
            latest.update({"state": "interrupted", "ended": cancelled_at, "exit_code": None, "host": "runpod"})
            latest.pop("capacity_wait", None)

        _mutate_run_status(run_dir, mutate_cancelled)
        append_run_event(run_dir, {"event": "runpod_capacity_wait_cancelled", "timestamp": cancelled_at, "executor": "runpod", "attempts": capacity_rounds, "phase": controller_phase})
        if intent_written and pod is None:
            # Every create so far was refused, so no Pod exists; settle the intent here.
            realization_path = run_dir / "realizations" / f"{realization_id}.json"
            cancelled = {
                **launch, "state": "launch_failed", "attempted_at": cancelled_at, "pod": None,
                "request": safe_request, "logs_path": log_path, "create_intent": f"{realization_id}{CREATE_INTENT_SUFFIX}",
                "error": "the capacity wait was cancelled; every create attempt had been refused, so no Pod exists", **kura_provenance(),
            }
            _write_json(realization_path, as_record("realization", cancelled))
            _mutate_run_status(run_dir, lambda latest: point_status_at_launch(latest, realization_id, cancelled))
        raise ValueError("RunPod capacity wait cancelled; no Pod was created") from exc
    except Exception as exc:
        # An unconfirmed create, or any other failure, still ends the wait.
        close_capacity_wait("abandoned", error=_redact_secret_text(str(exc)))
        raise
    realization_path = run_dir / "realizations" / f"{realization_id}.json"
    realization_path.parent.mkdir(exist_ok=True)
    if pod is None or used_request is None:
        failed_at = _now()
        if capacity_wait_started_at is not None:
            close_capacity_wait("gave_up", last_result=launch_errors[-1].get("classification") if launch_errors else None)
        realization = {
            **launch, "state": "launch_failed", "attempted_at": failed_at, "remote_image": image, "pod": None,
            "request": {**safe_request, "launch_attempts": launch_errors}, "logs_path": log_path, **facts,
            "error": "; ".join(f"{item['gpu_type_ids']} {item['cloud_type']}: {item['error']}" for item in launch_errors),
            **kura_provenance(),
        }
        _write_json(realization_path, as_record("realization", realization))
        _mutate_run_status(run_dir, lambda latest: point_status_at_launch(latest, realization_id, realization))
        append_run_event(run_dir, {"event": "run_launch_failed", "timestamp": failed_at, "executor": "runpod", "realization_id": realization_id, "error": realization["error"]})
        raise ValueError("RunPod launch failed for all configured cloud types: " + realization["error"])
    safe_used_request = _recorded_request(used_request, settings)
    if capacity_wait_started_at is not None:
        safe_used_request["capacityWait"] = {"startedAt": capacity_wait_started_at, "failedRounds": capacity_rounds}
        close_capacity_wait("created")
    pod_id = pod.get("id")
    if not isinstance(pod_id, str) or not pod_id:
        raise ValueError("RunPod create response did not include a pod ID")
    realization = {
        **launch, "state": _runpod_state(pod), "launched_at": _now(), "remote_image": image, "pod": _runpod_pod_snapshot(pod),
        "request": safe_used_request, "logs_path": log_path, **facts,
        "create_intent": f"{realization_id}{CREATE_INTENT_SUFFIX}", **kura_provenance(),
    }
    _write_json(realization_path, as_record("realization", realization))
    record_launch_phase(run_dir, realization_id, "pod_created", at=realization["launched_at"], pod_id=pod_id)
    _mutate_run_status(run_dir, lambda latest: point_status_at_launch(latest, realization_id, realization))
    if capacity_wait_started_at is not None:
        append_run_event(run_dir, {"event": "runpod_capacity_acquired", "timestamp": _now(), "executor": "runpod", "attempts": capacity_rounds + 1, "pod_id": pod_id})
    append_run_event(run_dir, {"event": "run_started", "timestamp": _now(), "executor": "runpod", **({"purpose": purpose} if purpose else {}),
                               "realization_id": realization_id, "pod_id": pod_id})
    return realization_id


def launch_runpod(
    *,
    run_dir: Path,
    spec: dict[str, Any],
    image: str,
    config: dict[str, Any],
    dry_run: bool = False,
    wait_for_capacity_sec: int = 0,
    capacity_poll_interval_sec: int = 30,
    yes: bool = False,
    max_lease_sec: int,
    unattended_wait: str | None = None,
    controlled_by: dict[str, Any] | None = None,
) -> str | None:
    """Create a training Pod that Kura uploads the staged bundle to and runs the backend in over SSH."""
    _require_upload_storage(config)
    settings = _runpod_settings(config)
    realization_id = _realization_id()
    workspace_path = settings["workspace_path"]
    # The job over SSH creates and checks these roots; a malformed declaration is refused here first, before any Pod exists.
    validated_write_roots(spec, workspace_path=workspace_path)
    runtime_env = _runpod_training_env(
        spec["env"], workspace_path=workspace_path, run_id=run_dir.name, realization_id=realization_id,
    )
    # Built first: the request refuses a secret in the Pod env before the stage is read.
    request = _pod_create_request(run_dir, realization_id, settings, image=image, env=runtime_env, max_lease_sec=max_lease_sec, start_script="\n".join((
        "set -u",
        'mkdir -p "$KURA_WORKSPACE/runs/$KURA_RUN_ID/logs"',
        'mkdir -p "$KURA_WORKSPACE/runs/$KURA_RUN_ID/outputs" "$KURA_WORKSPACE/runs/$KURA_RUN_ID/checkpoints" "$KURA_WORKSPACE/runs/$KURA_RUN_ID/samples" "$KURA_WORKSPACE/runs/$KURA_RUN_ID/metrics"',
        'touch "$KURA_LOG_PATH"',
        _pod_ssh_setup_shell(),
        'echo "Kura SSH staging pod is ready; waiting for controller" >> "$KURA_LOG_PATH"',
        "sleep infinity",
    )))
    status = _load_status(run_dir)
    stage_ref = status.get("last_stage")
    if not isinstance(stage_ref, str):
        raise ValueError("runpod upload mode found no staged bundle; `kura run execute` stages one before it uploads")
    stage = json.loads((run_dir / stage_ref).read_text(encoding="utf-8"))
    if stage.get("storage_mode") != "upload" or not isinstance(stage.get("archive_name"), str):
        raise ValueError("latest stage is not a runpod upload bundle")
    if (run_dir / "resolved" / "dataset-projection.lock.json").is_file():
        if stage.get("transfer") != "selected-files":
            raise ValueError("manifest-v2 runs require a selected-file stage; stage the run again")
        run = load_yaml(run_dir / "resolved" / "manifest.lock.yaml")
        pinned_manifest = f"realizations/{realization_id}.transfer-manifest.json"
        manifest_sha256 = pin_transfer_manifest(
            run_dir.parent.parent, run_dir, run, stage, run_dir / pinned_manifest,
        )
    transfer = {"archive": str(stage.get("archive")), "archive_name": stage["archive_name"]}
    if stage.get("transfer") == "selected-files":
        # Verified above, before the Pod exists.
        transfer.update({
            "stage": stage_ref,
            "archive_sha256": stage["archive_sha256"],
            "input_sha256": stage["input_sha256"],
            # The Pod accepts only this manifest; upload re-proves the stage
            # against it before sending anything.
            "pinned_manifest": pinned_manifest,
            "manifest_sha256": manifest_sha256,
            "verification": "stage-matches-compile-before-pod-creation",
        })
    facts = {
        "image_identity": image_reference_identity(image),
        **({"adapter_source": spec["adapter_source"]} if isinstance(spec.get("adapter_source"), dict) else {}),
        "container_cwd": spec["cwd"], "backend_command": spec["argv"], "write_roots": spec.get("write_roots", []),
        "workspace_contract": "Kura starts an SSH staging container, uploads the staged bundle with SCP, runs the backend command over SSH, then downloads outputs before stopping the disposable Pod",
        "transfer": transfer, **container_secrets_record(),
    }
    return _create_pod(
        run_dir, realization_id=realization_id, request=request, settings=settings, config=config, facts=facts, controlled_by=controlled_by,
        dry_run=dry_run, yes=yes, max_lease_sec=max_lease_sec, wait_for_capacity_sec=wait_for_capacity_sec,
        capacity_poll_interval_sec=capacity_poll_interval_sec, unattended_wait=unattended_wait,
    )


# Where the Pod keeps its lease deadline, in seconds since the epoch.
LEASE_DEADLINE_PATH = "/tmp/kura-lease-deadline"


def _runpod_lease_guard_shell(*, max_lease_sec: int, log_path: str) -> str:
    """The maximum lease: delete the Pod after ``max_lease_sec`` whatever the controller does."""
    deadline_file = shlex.quote(LEASE_DEADLINE_PATH)
    # The deadline lives in a file, so `kura run lease` can move it; an unreadable
    # file falls back to the deadline set here.
    return f"""
{POD_SELF_DELETE_FUNCTION}
kura_lease_initial=$(( $(date +%s) + {int(max_lease_sec)} ))
# A guard started again on the same Pod never moves a deadline already set.
[ -s {deadline_file} ] || {{ echo "$kura_lease_initial" > {deadline_file}.tmp && mv {deadline_file}.tmp {deadline_file}; }}
(
  set +e
  kura_lease_deadline_now() {{
    kura_lease_deadline=$(cat {deadline_file} 2>/dev/null)
    # Anything but a plausible epoch (digits, at most 11 of them) falls back to the armed deadline.
    case "$kura_lease_deadline" in ''|*[!0-9]*|????????????*) kura_lease_deadline=$kura_lease_initial ;; esac
  }}
  # `kura run lease` may move the deadline while a delete is being retried.
  kura_lease_moved() {{ kura_lease_deadline_now; [ "$(date +%s)" -lt "$kura_lease_deadline" ]; }}
  while :; do
    while :; do
      kura_lease_deadline_now
      [ "$(date +%s)" -ge "$kura_lease_deadline" ] && break
      sleep 30
    done
    mkdir -p "$(dirname {shlex.quote(log_path)})" || true
    echo "[kura] the maximum lease ended; deleting the Pod" >> {shlex.quote(log_path)} 2>&1 || true
    kura_pod_self_delete {shlex.quote(log_path)} kura_lease_moved
    # 2: the lease was moved meanwhile; wait for the new deadline.
    [ "$?" -eq 2 ] || break
  done
) </dev/null >/dev/null 2>&1 &
""".strip()


def _pod_start_script(script: str, *, max_lease_sec: int, log_path: str) -> str:
    """Every start command Kura writes arms the maximum lease before anything else.

    A Pod whose controller never reaches it is then still bounded; this is the
    only guard Kura arms.
    """
    # The guard defines kura_pod_self_delete itself.
    return "\n".join((_runpod_lease_guard_shell(max_lease_sec=max_lease_sec, log_path=log_path), script))


def launch_runpod_session(
    *,
    run_dir: Path,
    image: str,
    config: dict[str, Any],
    purpose: str,
    dry_run: bool = False,
    yes: bool = False,
    max_lease_sec: int = DEFAULT_MAX_LEASE_SEC,
    controlled_by: dict[str, Any] | None = None,
) -> str | None:
    """Create a thin disposable RunPod session without Kura training staging.

    The Pod's maximum lease runs from its start and lives in the deadline file,
    so `kura run lease` can move it like a training Pod's.
    """
    settings = _runpod_settings(config)
    realization_id = _realization_id()
    runtime_env = _runpod_session_env(workspace_path=settings["workspace_path"], run_id=run_dir.name)
    request = _pod_create_request(run_dir, realization_id, settings, image=image, env=runtime_env, max_lease_sec=max_lease_sec, start_script="\n".join((
        "set -u",
        'mkdir -p "$KURA_WORKSPACE/runs/$KURA_RUN_ID/logs"',
        'touch "$KURA_LOG_PATH"',
        _pod_ssh_setup_shell(),
        'echo "Kura RunPod session is ready for controller" >> "$KURA_LOG_PATH"',
        "sleep infinity",
    )))
    facts = {"workspace_contract": "Thin RunPod session; Kura connects over SSH tunnel and records render artifacts locally"}
    return _create_pod(
        run_dir, realization_id=realization_id, request=request, settings=settings, config=config, facts=facts, purpose=purpose,
        controlled_by=controlled_by, dry_run=dry_run, yes=yes, max_lease_sec=max_lease_sec,
    )


def reconcile_runpod(
    run_dir: Path,
    *,
    timeout: float = 30.0,
    blocking: bool = True,
    source: str = "explicit",
) -> dict[str, Any]:
    """Look at the run's Pod and record what is true of it.

    `source` is written into the observation and decides one thing: an `explicit` reconcile
    (`kura run reconcile`, and the runner's follower before it follows a started job) always writes its
    observation, while any other value (`automatic`, from `observe_run`'s polling) writes one
    only when the state or exit code changed, so polling does not fill the run with identical
    records.
    """
    with _run_operation_lock(run_dir, "observe", blocking=blocking):
        api_key = runpod_api_key("needed to reconcile a RunPod run")
        status = _load_status(run_dir)
        realization_ref = status.get("last_realization")
        if not isinstance(realization_ref, str):
            raise ValueError("run has no launched realization")
        realization = json.loads((run_dir / realization_ref).read_text(encoding="utf-8"))
        pod_id = realization.get("pod", {}).get("id")
        if not isinstance(pod_id, str):
            raise ValueError("latest realization has no RunPod pod ID")
        # None: the Pod no longer exists (it deleted itself at its unattended
        # wait or maximum lease, or was deleted elsewhere); recorded as gone.
        pod = _runpod_pod_or_none(pod_id, api_key, timeout=timeout)
        observed_at = _now()
        state = "interrupted" if pod is None else _runpod_state(pod)
        exit_code = None
        ended = None if state == "running" else observed_at
        ended_source = None if state == "running" else "observed_at"
        observation = {
            "realization_id": realization["id"],
            "observed_at": observed_at,
            "source": source,
            "state": state,
            "exit_code": exit_code,
            "ended": ended,
            "ended_source": ended_source,
            "pod_id": pod_id,
            **(_runpod_pod_snapshot(pod) if pod is not None else {"pod_missing": True}),
        }
        recorded = False

        def mutate(latest: dict[str, Any]) -> None:
            nonlocal recorded
            if latest.get("last_realization") != realization_ref:
                return
            lifecycle_changed = latest.get("state") != state or latest.get("exit_code") != exit_code
            if source == "explicit" or lifecycle_changed:
                observation_path = _write_observation(run_dir, realization["id"], observation)
                latest["last_observation"] = str(observation_path.relative_to(run_dir))
                recorded = True
            if latest.get("state") not in TERMINAL_STATES:
                latest.update({"state": state, "exit_code": exit_code, "ended": ended})
            if pod is None:
                latest["pod_missing_at"] = observed_at
            effective_state = latest.get("state") if isinstance(latest.get("state"), str) else state
            _apply_stdout_progress(run_dir, latest, state=effective_state)

        status = _mutate_run_status(run_dir, mutate, blocking=blocking)
        if recorded:
            append_run_event(run_dir, {"event": "run_reconciled", **observation})
        return status


def _duplicate_pod_ids(run_dir: Path, status: dict[str, Any]) -> list[str]:
    """Pods a recovered launch found beside the recorded one (`duplicate_pod_ids` in its realization).

    Only the latest realization is read: a launch that would replace it waits
    while any of them is left (`unstopped_recovered_pod`).
    """
    reference = status.get("last_realization")
    if not isinstance(reference, str):
        return []
    try:
        recorded = json.loads((run_dir / reference).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    duplicates = recorded.get("duplicate_pod_ids") if isinstance(recorded, dict) else None
    if not isinstance(duplicates, list):
        return []
    return [item for item in duplicates if isinstance(item, str) and item != status.get("pod_id")]


def pod_may_exist(status: dict[str, Any]) -> bool:
    """Whether the run's recorded Pod may still exist: one is recorded, no stop deleted it, and RunPod
    has not reported it gone. The one test every caller uses; `pods_left` adds a recovery's duplicates
    and a Pod whose stop failed part-way."""
    return isinstance(status.get("pod_id"), str) and not status.get("pod_stopped_at") and not status.get("pod_missing_at")


def pods_left(run_dir: Path, status: dict[str, Any]) -> list[str]:
    """The run's recorded Pods that may still exist and bill: its Pod while `pod_may_exist`, and every
    duplicate until a stop deleted them all with it.

    A stop that failed part-way keeps the Pod listed even after RunPod reported it gone
    (`_stop_cut_short`): the stop is what looks for Pods by the run's names, so until one ends as
    `stopped` a Pod a lost create reply left may still bill, and the run keeps a follower to finish it."""
    if status.get("pod_stopped_at"):
        return []
    recorded = isinstance(status.get("pod_id"), str) and (pod_may_exist(status) or _stop_cut_short(run_dir, status))
    return ([status["pod_id"]] if recorded else []) + _duplicate_pod_ids(run_dir, status)


def _stop_cut_short(run_dir: Path, status: dict[str, Any]) -> bool:
    """Whether a stop of the run's latest launch failed part-way: it left a `stop` record with outcome
    `failed`. Asked only while no stop has succeeded (`pod_stopped_at` is not set)."""
    reference = status.get("last_realization")
    if not isinstance(reference, str):
        return False
    for path in (run_dir / "realizations").glob(f"{Path(reference).stem}.stop-*.json"):
        try:
            stop = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(stop, dict) and stop.get("outcome") == "failed":
            return True
    return False


def _already_gone(pod_id: str, api_key: str) -> bool:
    """Whether a Pod whose delete failed is gone anyway, by the one rule; any doubt is "no"."""
    try:
        return _runpod_pod_or_none(pod_id, api_key) is None
    except ValueError:
        return False


def _intent_pod_name(run_dir: Path, realization_id: str, intent: dict[str, Any]) -> str:
    """The name a create intent's Pod carries; intents that did not record one used the default."""
    return intent["pod_name"] if isinstance(intent.get("pod_name"), str) else f"kura-{run_dir.name}-{realization_id}"


def _run_pod_names(run_dir: Path) -> list[str]:
    """Every name this run's launches created RunPod Pods under, from their create intents.

    A create whose reply was lost can leave a Pod no record names; it carries
    its intent's name, so deleting by these names catches it whatever the reply
    was. A name holds the run and realization ids, so no other run's Pod
    carries one.
    """
    names = []
    for path in sorted((run_dir / "realizations").glob(f"*{CREATE_INTENT_SUFFIX}")):
        if create_intent_executor(path) != "runpod":
            continue
        try:
            intent = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(intent, dict):
            names.append(_intent_pod_name(run_dir, path.name[: -len(CREATE_INTENT_SUFFIX)], intent))
    return list(dict.fromkeys(names))


def run_without_status_problem(run_dir: Path) -> str | None:
    """Why no command can stop or reconcile this run, or None when its status.json is there.

    Status is not rebuilt from the records yet (run-records ADR, decision 5: shadow mode), so
    without it nothing here can settle, follow, or stop the run. `kura run reconcile` and
    `kura run stop` both say so from here, naming every RunPod Pod the run's records hold (the
    names its create intents used and the ids its realizations recorded), because deleting those
    by hand is then the only way to stop their billing before the maximum lease. Only reads records.
    """
    if not run_dir.is_dir():
        return f"there is no run {run_dir.name} in this workspace (runs/{run_dir.name} does not exist)"
    if (run_dir / "status.json").is_file():
        return None
    directory = run_dir / "realizations"
    pods: dict[str, list[str]] = {name: [] for name in _run_pod_names(run_dir)}
    for path in sorted(directory.glob("*.json")):
        if not is_realization_record(path):
            continue
        try:
            realization = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(realization, dict) or realization.get("executor") != "runpod":
            continue
        pod = realization.get("pod")
        if not isinstance(pod, dict) or not isinstance(pod.get("id"), str):
            continue
        try:
            intent = json.loads((directory / f"{path.stem}{CREATE_INTENT_SUFFIX}").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            intent = None
        if isinstance(intent, dict):
            name = _intent_pod_name(run_dir, path.stem, intent)
        else:
            # A launch from before create intents: its Pod's own record holds the name.
            name = pod["name"] if isinstance(pod.get("name"), str) else _intent_pod_name(run_dir, path.stem, {})
        duplicates = realization.get("duplicate_pod_ids") if isinstance(realization.get("duplicate_pod_ids"), list) else []
        ids = pods.setdefault(name, [])
        ids.extend(pod_id for pod_id in (pod["id"], *duplicates) if isinstance(pod_id, str) and pod_id not in ids)
    problem = (
        f"runs/{run_dir.name}/status.json is missing, and Kura does not rebuild it from the run's records yet; "
        f"restore it (from a backup or a copy of the workspace) and run `kura run reconcile {run_dir.name}`. "
        "Until it is back, Kura can neither stop nor reconcile this run. "
    )
    if not pods:
        return problem + "Its records name no RunPod Pod"
    listed = "; ".join(f"{name} ({'id ' + ', '.join(ids) if ids else 'no id recorded'})" for name, ids in pods.items())
    return problem + (
        f"Its records name these RunPod Pods: {listed}. One that still exists bills until its maximum lease, when it "
        "deletes itself. Deleting it in the RunPod console is the only way to stop its billing sooner, and that "
        "loses every output on it that was not collected"
    )


def stop_runpod(run_dir: Path) -> dict[str, Any]:
    """Delete the run's Pod, any duplicate its records name, and every Pod carrying one of the run's
    Pod names (`_run_pod_names`). Every path that deletes a run's Pods comes here.

    Deleting needs only the API key and the records: no Pod-create setting is
    read, so settings that could not create a Pod never keep one billing.
    """
    status = _load_status(run_dir)
    if unresolved_create_intents(run_dir):
        raise ValueError(
            f"a launch of this run stopped before recording whether its Pod was created; run `kura run reconcile {run_dir.name}` "
            "first, which finds the Pod by name so this command can delete it"
        )
    # Read with that check, while every intent is settled: a launch that starts during this stop adds a
    # name later, and its Pod is never deleted here.
    pod_names = _run_pod_names(run_dir)
    # Only once the records agree that no launch left a Pod is a capacity wait's status believed.
    if in_capacity_wait(status):
        raise ValueError(
            "run is waiting for RunPod capacity, so no Pod exists to delete; the stop stays requested, and the job "
            "runner ends the wait without creating a Pod when it next follows the run (`kura runner start`)"
        )
    api_key = runpod_api_key("needed to stop a RunPod run")
    pod_id = status.get("pod_id")
    if not isinstance(pod_id, str):
        raise ValueError("run has no RunPod pod ID")
    realization = status.get("last_realization")
    realization_id = Path(realization).stem if isinstance(realization, str) else None
    # A status from before realizations still gets its stop recorded.
    stop_record_id = realization_id or "unrecorded"
    if realization_id:
        record_launch_phase(run_dir, realization_id, "pod_stop_requested", pod_id=pod_id)
    # The Pod's container disk is disposable; terminate compute explicitly,
    # together with any duplicate a recovered launch recorded beside it.
    duplicates = _duplicate_pod_ids(run_dir, status)
    requested_at = _now()
    targets: list[dict[str, Any]] = []

    def delete(target: str, **found: str) -> None:
        try:
            _runpod_request("DELETE", f"/pods/{target}", api_key)
            targets.append({"pod_id": target, "result": "deleted", **found})
        except ValueError as exc:
            if not _already_gone(target, api_key):
                write_stop_record(run_dir, stop_record_id, executor="runpod", targets=targets + [{"pod_id": target, "result": "failed", **found}],
                                  requested_at=requested_at, stopped_at=None, outcome="failed", error=_redact_secret_text(str(exc)))
                raise
            targets.append({"pod_id": target, "result": "already_gone", **found})

    for target in (pod_id, *duplicates):
        delete(target)
    try:
        named = [(pod["id"], name) for name in pod_names for pod in _runpod_pods_named(api_key, name)]
    except ValueError as exc:
        error = _redact_secret_text(str(exc))
        write_stop_record(run_dir, stop_record_id, executor="runpod", targets=targets, requested_at=requested_at, stopped_at=None,
                          outcome="failed", error=f"could not list Pods by this run's names: {error}")
        raise ValueError(
            f"handled the run's recorded Pods, but could not list Pods by this run's names to find one a lost create reply left "
            f"({error}); run `kura run stop {run_dir.name}` again"
        ) from exc
    for found_id, name in named:
        if all(item["pod_id"] != found_id for item in targets):
            delete(found_id, found_by="name", pod_name=name)
    ended_at = _now()
    write_stop_record(run_dir, stop_record_id, executor="runpod", targets=targets, requested_at=requested_at, stopped_at=ended_at, outcome="stopped")

    def mutate(latest: dict[str, Any]) -> None:
        if latest.get("pod_id") != pod_id:
            return
        if latest.get("state") not in TERMINAL_STATES:
            latest.update({"state": "interrupted", "exit_code": None, "ended": ended_at})
        latest["pod_stopped_at"] = ended_at

    status = _mutate_run_status(run_dir, mutate)
    if realization_id:
        record_launch_phase(run_dir, realization_id, "pod_stopped", at=ended_at, pod_id=pod_id)
    append_run_event(run_dir, {"event": "runpod_pod_stopped", "timestamp": ended_at, "executor": "runpod", "pod_id": pod_id})
    return status
