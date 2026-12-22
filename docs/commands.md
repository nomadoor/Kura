# Command reference

The commands you'll reach for most. In normal use you tell an AI agent what you
want and it runs these for you; this page is for when you want to look one up.

This is a curated subset. Run `uv run kura --help` (or `uv run kura <command> --help`)
for the complete, authoritative, up-to-date list of commands and options.

Moving from a Kura clone to an installed Kura and a separate workspace:
[moving-to-a-workspace.md](moving-to-a-workspace.md).

## Setup

| Command | Purpose |
| --- | --- |
| `uv sync` | Install Kura and its dependencies into `.venv` |
| `uv run kura init` | Create a workspace in the current directory (folders, `workspace.yaml`, your `knowledge/`), refusing inside another workspace, and list what this machine still needs |
| `uv run kura secrets set <NAME>` | Store one secret (such as `RUNPOD_API_KEY` or `HF_TOKEN`) in the user-level secrets file, reading it with hidden input in your own terminal; `--workspace` stores it in this workspace's `.env.local` instead, which overrides the user file here; `--stdin` reads it from a pipe |
| `uv run kura doctor secrets` | Show which secrets are set and where (environment, `.env.local`, or the user file), never their values |
| `uv run kura cleanup plan` | List what can be freed, by what deleting costs: free (nothing), download (downloaded again when needed), resume data (that run can no longer be resumed; its LoRAs stay); each item with its size, the runs that use it, and when it was last used. `--outputs` also lists each finished run's outputs and checkpoints (never counted as reclaimable); `--json` prints the inventory as data. The Hugging Face cache is listed even outside the workspace |
| `uv run kura cleanup --yes` | With no other option, free the free class: finished runs' scratch data, leftover dataset views, model links, Docker build cache (`docker builder prune` covers the whole Docker host, not only Kura), stopped containers of this workspace's finished runs, and Kura-labelled volumes (a container of an unfinished run or of another workspace is left). Without `--yes` every `kura cleanup` only shows what it would do |
| `uv run kura cleanup --models <id>... --yes` | Remove only these models from the Hugging Face cache. A model that an unfinished, compiled, or unreadable run names is refused, and so is every model and image while a run record that may name one cannot be read. `--models unreferenced` (every model no run record names) waits until no run is unfinished, since a running AI-Toolkit trainer records its downloads only when it ends, and is refused for a Hugging Face cache outside the workspace, which other workspaces may share |
| `uv run kura cleanup --images old --yes` | Remove only Kura images that are not the current pin, an `images.<name>` override, or frozen in an unfinished or compiled run |
| `uv run kura cleanup --resume-data <run>... --yes` | Remove only these finished runs' training states (`finished`: every finished run's); states a continuation references stay, and every LoRA stays |
| `uv run kura cleanup --archive-outputs <run> --to <dir> --yes` | Move a finished run's `outputs/` and `downloads/` to `<dir>/<run>`; its records stay and a record in `realizations/` says where they went |
| `uv run kura cleanup --checkpoints <run> --keep <file>... --yes` | Remove that finished run's checkpoints except the ones named (a path under `outputs/` or a file name), with their copies in a RunPod run's `downloads/<run>/outputs/` snapshot; samples and state folders stay. Refused, as archiving and `kura run prune` are, while an unfinished or compiled render reads the run's checkpoints |
| `uv run kura fix-permissions` | Preview root-owned Kura cache/run files that can block cleanup |
| `uv run kura fix-links` | Preview repair for Kura symlinks with container-private targets |
| `uv run kura --version` | Print the installed Kura version |
| `uv run kura doctor docker` | Check Docker / GPU / cache readiness |
| `uv run kura doctor disk` | Report local disk, cache, Docker storage, and permission risks |
| `uv run kura doctor musubi` | Smoke-test Musubi adapter scripts in the configured image |
| `uv run kura doctor sd-scripts` | Smoke-test the pinned sd-scripts identity and Tier 1 entrypoints |
| `uv run kura doctor runpod` | Check RunPod API, Pods, and Network Volumes |
| `uv run kura doctor comfyui` | Check local ComfyUI endpoint and LoRA staging config |
| `uv run kura doctor comfyui --endpoint http://127.0.0.1:8189` | Check a specific ComfyUI endpoint against the configured LoRA staging directory |
| `uv run kura doctor comfyui --endpoint http://127.0.0.1:8189 --probe-stage` | Temporarily stage a probe LoRA and verify the endpoint can see `comfyui.lora_dir` |
| `uv run kura doctor workspace` | Show which Kura workspace this command sees |

## Datasets

| Command | Purpose |
| --- | --- |
| `uv run kura dataset validate <dataset>` | Validate a dataset manifest |
| `uv run kura dataset inspect <dataset-id-or-path>` | Measure dataset facts without pass/fail judgment |
| `uv run kura dataset inspect <dataset-id-or-path> --json` | Print dataset facts for an agent to read |

## Training runs: normal workflow

| Command | Purpose |
| --- | --- |
| `uv run kura run new --experiment <name> --slug <slug> [--backend ai-toolkit\|musubi-tuner\|sd-scripts] [--executor docker\|runpod] [--gpu <name>]...` | Create a train run; each `--gpu` (repeatable, in priority order) is written to the list `compute.gpu` |
| `uv run kura run new --from <run-id> --slug <slug> [--experiment <name>]` | Create a train run from another training run's `run.yaml`; a compiled run never changes, so a change starts here. It copies settings only: `parent_run` stays empty because the new run does not continue training state; `kura run resume` does that |
| `uv run kura run capabilities <backend> [--arch <value>] [--json]` | Show the `backend.config` fields that backend accepts, including reviewed nested fields and their types/ranges, selector values and applicability, the fields Kura decides from (with what it does with those that have no value list, such as `lr_scheduler`), unverified escape hatches, and unsupported concepts; the pinned trainer image and source; and the model facts Kura owns: for AI-Toolkit, the commit of the pinned upstream UI baseline and how `native_config` merges with it; for sd-scripts, each entrypoint's required and optional model roles; for Musubi Tuner, the roles each architecture reads and their checked formats; and the `model_downloads.<role>` / `model_paths.<role>` entry shapes, with where verified entries are (the family card `.kura/knowledge/model-families/<architecture>.md`, when one exists; Kura keeps no default-weights table). `--arch` takes a value of the architecture selector (`model_arch` for AI-Toolkit, `architecture` otherwise), keeps only the conditional and required fields that can apply to it and its model roles, and for AI-Toolkit adds that value's baseline entry (`name_or_path`, `model_kwargs`, train/model/dataset values); an unknown value is refused with the list. `--json` prints the same filtered facts |
| `uv run kura run plan <run-id>` | Show training settings, Resources facts, model download estimates, and warnings that will be launched; for AI-Toolkit, each effective train and model setting marked `authored` or `baseline` (the pinned upstream UI baseline), and, once compiled, the image sizes the trainer will train (`resolution` is only an upper limit) |
| `uv run kura run resume <source-run> --additional-steps <N>` | Create a derived draft from the latest valid training state and continue the same logical session for `N` optimizer updates |
| `uv run kura run resume <source-run> --to-step <T> [--artifact <id>]` | Create a derived draft toward absolute logical step `T`, optionally selecting an older valid state |
| `uv run kura run execute <run-id> --yes` | Execute through the Docker or RunPod executor frozen in the compiled run, after the start is confirmed (`--yes`, or `y` at a terminal); waits through completion, downloads results, and stops a disposable Pod immediately after confirmed recovery. Following a run already started asks nothing |
| `uv run kura run discard <run-id>` | Preview deletion of a draft or unlaunched compiled run (add `--yes` to delete) |
| `uv run kura run prune <run-id>...` | Preview deleting whole finished runs, outputs and records included (add `--yes` to delete); Kura's one whole-run delete. A run whose publication is pending, whose Pod may still exist (`kura run stop <run-id>` first), or whose launch stopped before recording its Pod or container (`kura run reconcile <run-id>` first) is refused. The run's stopped Docker containers are removed with it |

Compile after editing `run.yaml`, review `run plan`, and obtain the single
launch approval. After that explicit approval, a non-interactive agent uses
`run execute <run-id> --yes`; `--yes` carries that approval to the launch gate
and does not request a second approval. A human running `run execute` directly
in an interactive terminal may omit `--yes` and answer the one launch prompt.
The agent normally performs compile for the user; it is listed below as a
low-level command for inspection and development.

Resume follows the same compile, plan, approval, and execute boundary as a new
run. For example:

```sh
uv run kura run resume <source-run> --additional-steps 1000
uv run kura run compile <derived-run>
uv run kura run plan <derived-run>
# After explicit approval of this plan:
uv run kura run execute <derived-run> --yes
```

Use `--executor runpod --gpu "NVIDIA A40"` on `run resume` when recovery must
move to a new execution environment. An executor or GPU change is a new compute
and cost decision: create the derived draft with that choice, compile it, and
obtain approval for the resulting plan before launch. The source artifact and
training recipe remain frozen.

For RunPod runs, `run plan` measures current stock and hourly price for every
ordered GPU/cloud candidate before approval, and the cost ceiling: the default
12h maximum lease times the highest current hourly price among the requested
GPU types (unknown when RunPod returns no price). It covers GPU charges only;
RunPod bills the container disk separately; Kura creates every Pod without a volume. Choose an available alternative or
record a bounded foreground wait in `run.yaml` before compiling:

```yaml
compute:
  executor: runpod
  gpu: [NVIDIA RTX A5000]   # a list of RunPod GPU type IDs; only on RunPod runs
  capacity:
    mode: wait
    timeout: 6h
    poll_interval: 30s
```

`run execute` follows this frozen policy. Capacity waiting polls RunPod's
read-only stock query and attempts Pod creation only when matching stock is
reported. Authentication, balance, and invalid configuration errors fail
immediately; rate limits, transient network failures, and provider 5xx errors
use bounded backoff while the approved wait window remains. Closing the terminal
or pressing Ctrl+C ends the wait. `run stop` cannot cancel this state because no
Pod exists yet; it reports where the foreground controller must be interrupted.
RunPod's provider-side Deploy When Available queue is not used yet: Kura's
default upload staging still needs the local controller to deliver the dataset
and start training after a Pod is created.

Local Docker checkpoints appear directly under the run's `outputs/` directory.
During a normal RunPod execution, Kura also mirrors completed checkpoints into
the run's `outputs/` while training continues. This makes already-saved weights
available for evaluation and preserves the latest successfully mirrored weight
if training later fails. The pull commands below remain available for an
explicit immediate refresh or interrupted-controller recovery.
A mirrored checkpoint stays in `outputs/` after the trainer prunes it on the
Pod under its retention (`save_last_n_steps`), so a RunPod run can keep more
step checkpoints locally than the same run on Docker, where the trainer prunes
its own disk. Kura does not delete them: they are copies already on the user's
disk, and deleting outputs is the user's choice. The run's status and
publication list only what the trainer kept; delete the extra files by hand
when they are not wanted.

For newly compiled built-in training commands, trainer exit code 0 is not by
itself `completed`. Kura first checks that the realization produced a new,
structurally valid safetensors output, records its size and SHA-256 in an immutable
`realizations/*.publication.json` inventory, and publishes any required
training state. A missing or corrupt required artifact leaves the run in
`recovery_required` locally; `execution_state: completed` and
`publication_state: blocked` keep the two facts distinct. `run execute` then
returns failure without rerunning the trainer. On RunPod, snapshot-transfer
integrity is checked separately from the adapter-content requirement, and a
publication failure leaves the run in state `recovery_required` with its
outputs downloaded. When the controller collected the run, it then deletes the
Pod; after a manual `kura run download`, delete it with `kura run stop`. Runs compiled before this output contract remain
`legacy-unverified` rather than acquiring retroactive verification.
Docker and RunPod settle a finished run with the same rule: status `outputs`
lists only the outputs the run published, so a failed or stopped run's files
stay on disk (in `outputs/`, or in the RunPod snapshot under `downloads/`)
without being listed there, and a failed run whose files could not all be
collected stays `failed` with `publication_state: blocked` and the reason in
`publication_error`.
Backend-native output validators remain responsible for adapter-specific tensor
keys and compatibility; this structural publication check does not judge LoRA
quality or prove that the model is useful.

AI-Toolkit still acquires its own base and companion models, into the Hugging
Face cache (`/workspace/cache/huggingface` in the container, `docker.hf_cache`
on the host): diffusers repositories go to `hub/`, and the single files many
families resolve `model.base` to (files of other repositories) go to the
trainer's `MODELS_PATH`, which Kura sets to `ai-toolkit-models/` inside that
cache (`/workspace/cache/huggingface/ai-toolkit-models` in the container),
checked writable before the training command starts. Those files land on the drive the Hugging Face cache
uses and are shared by every workspace using that cache; runs compiled earlier
keep their frozen `cache/ai-toolkit/models` path, which `kura cleanup plan`
lists as a download (`cache/ai-toolkit`). The model requirement records `model.base` as a
`backend-resolved-selector` (older locks say `huggingface-repository`), and the
settings that steer resolution stay in `resolved/ai-toolkit.yaml`. A training
adapter (`backend.config.assistant_lora_path`, or by default the one the
pinned upstream UI entry names) is a model requirement of its own, role
`training_adapter`, with `selected_by` saying `authored` or `baseline`; the
trainer downloads a Hugging Face one into
`ai-toolkit-models/loras/training_adapters/` unless a file of its name is
already below `ai-toolkit-models/loras/`. A local file is mounted like any
local model path on local Docker; a RunPod run forwards the path as written
without uploading it, as it does a local `model.base`, so on RunPod name a
Hugging Face adapter. When a trainer-downloaded selector (`model.base` or the
adapter) names a gated Hugging Face repository, the plan and the launch preflight
probe one of its files with the declared `HF_TOKEN` and refuse the run
(`model-access`) when access is refused, before a container or a Pod starts; a
selector the hub does not answer as a model repository is left to the trainer.
Locks written before this list no adapter, and those runs
loaded one only if `native_config.model.assistant_lora_path` named it. After the
trainer ends, Kura lists every file under `MODELS_PATH` (path, size, and mtime,
without dot-named entries) in `realizations/<id>.ai-toolkit-models.json`: the
host lists it for a local Docker run, and the RunPod job lists it on the Pod and
the record comes back with the download. The trainer does not say which local
candidate it loaded; compare each mtime with the realization's `launched_at`. A
run launched with the removed `runpod.storage_mode: container_disk` wrote no
listing; its realization says `ai_toolkit_models` with a value starting `not-recorded:`. AI-Toolkit trains from `model.base`,
so compile requires it there. The pinned trainer loads the repository's default
branch and takes no revision, so a run has no `model.revision`: compile refuses
it, because it would record a pin that never happened. sd-scripts and Musubi
Tuner take their models from `backend.config`, where `model_downloads` pins a
file with `revision`, and `model.base` is an optional label for them.

Training-state capture is on by default at the backend's weight checkpoint
cadence. Completed state directories are copied into the protected
`artifacts/training-state/` store with a complete file inventory and SHA-256
digests; the latest two valid generations are retained by default. Resume run
creation selects the highest valid logical step, while `--artifact` can pin an
older generation. The created run records the concrete artifact ID and digest,
so later saves cannot change its input. A source run may be pruned without
removing an artifact still referenced by a derived run.

Backend completion sidecars are accepted only when their schema, backend name,
logical step, and declared payload digests agree. sd-scripts and Musubi Tuner
continue the logical step on Resume (Kura's images patch upstream's counters:
sd-scripts restarted at the step's position within its epoch, Musubi Tuner at
zero), so their checkpoints and states are named, saved, and stopped at logical
steps, and the endpoint state is saved at the end of training; a Resume keeps the
configured cadence. Both trainers run through one Kura state runner that marks
each complete state with the step it holds, so Musubi Tuner's final state is
published too, unless a state of the run at its step is already published: the
trainers write the end state again at the last step state's step, and that
repeat is not copied a second time (its folder stays in `outputs/`). Musubi Tuner restarts the epoch on Resume, so data order is not
continued. AI-Toolkit saves when its completed optimizer updates are a multiple
of the cadence and names and records each step save by them (Kura's image
patches upstream, which used the 0-based iteration index, one below), and Kura
checks the name against the saved optimizer state. Only state directories named
for the run's own output name are published, on every executor. RunPod compile freezes the effective runtime
image, and Resume launch does not accept `--image` overrides.

Resume does not mean "load a LoRA and start over." The plan reports the actual
restoration contract:

| Backend path | Initial Resume level | Restored | Known gap / restriction |
| --- | --- | --- | --- |
| AI-Toolkit standard LoRA | Partial | full-precision Resume weight, optimizer, step, epoch, and Kura RNG snapshot restored at the pre-iterator hook | scheduler is reconstructed; exact post-iterator RNG position and exact data position are not restored; AdamW/AdamW8bit and constant scheduler only |
| Musubi built-ins | Best effort | Accelerate model, optimizer, scheduler, RNG and supported auxiliary state; the step counter continues from the scheduler | application epoch and exact data position are not restored (the epoch restarts); constant scheduler only |
| sd-scripts SD 1.5 / SDXL / FLUX.1 LoRA | Best effort | Accelerate model, optimizer, scheduler, RNG and compatible scaler | Kura normalizes cumulative step metadata; application epoch and exact data position are not restored; constant scheduler and gradient accumulation 1 only |
| sd-scripts Anima LoRA / LLLite | Unsupported | no state is saved | Kura refuses Resume rather than silently degrading to weight-only training |

The selected payload is verified again inside the target container before the
trainer starts. A state-load failure is terminal before the first optimizer
update. RunPod staging transfers only the selected protected artifact and does
not require a Network Volume or the original Pod.

The disposable-Pod path has been exercised for AI-Toolkit, Musubi, and
sd-scripts: each source Pod was stopped after confirmed state download, then a
different Pod received the protected artifact and produced the next logical
step. This validates transport and lifecycle behavior, not Exact Resume. See
`docs/smoke-evidence/2026-08-27-training-resume-runpod.yaml` for the pinned
images, run IDs, artifacts, and declared restoration levels.

## Diagnosis and recovery

Use these only when a normal execution was interrupted or needs inspection.
They remain separate because stopping or forcing a download is a
situation-dependent decision, not a safe universal `recover` action.

| Command | Purpose |
| --- | --- |
| `uv run kura doctor docker` | Diagnose the local Docker/GPU execution environment and which configured Kura images are pulled |
| `uv run kura doctor runpod` | Diagnose RunPod API access and remaining resources |
| `uv run kura run reconcile <run-id>` | Refresh observed Pod/container state without changing it |
| `uv run kura run pull <run-id>` | Copy the latest completed intermediate checkpoint from a running RunPod run without stopping training |
| `uv run kura run pull <run-id> --step <step>` | Copy one completed intermediate checkpoint for evaluation, such as a local ComfyUI render |
| `uv run kura run download <run-id> --force` | Retry downloading a RunPod snapshot after inspecting remote state |
| `uv run kura run stop <run-id> [--yes]` | Explicitly stop the associated Pod/container; a RunPod Pod holding work not collected yet is stopped only with `--yes` |
| `uv run kura run lease <run-id> <duration>` | Set how long a running RunPod Pod may live from now (shows the change, its price, and the cost ceiling from now, then asks; `--yes` only on the user's instruction) |

## Execution flags

`kura run execute <run-id>` is the one way to start a training run, and the
way to follow one again after its session or controller was lost: it follows
the running job and collects it, and never starts a second Pod. A render
starts with `kura render launch <run-id>`. Only a run that has ended without
completing starts again, as a new run from its settings:
`kura run new --from <run-id> --slug <words>`.

While it follows a training run, `kura run execute` returns with exit code 3
when the run needs a look: no new output for 15 minutes of what it watched, or
steps taking 5 times the run's best pace for 5 minutes. The run keeps
going; the command prints why, and the choice is `kura run stop <run-id>` or
`kura run execute <run-id>` to follow it again, which then returns with 3 once
more if the steps get back to normal. The runner also sends the user a notice
when a run slows down and when it recovers, on the channels of the finish
notice, whether or not anyone follows it. Kura never stops a run for being
slow. Otherwise its exit code is the
run's end: 0 completed, 1 failed, 130 interrupted, 2 any other end.

- `--max-lease 12h` deletes the Pod from inside after that long, whatever the
  local controller does. It is a billing fuse, not output preservation, and
  it cannot be turned off: zero is refused.
- `--unattended-wait auto` bounds a Pod whose controller is gone when training
  ends: unless Kura collects the outputs first, the Pod deletes itself after the
  longer of 2 hours and the job time (from remote job start, including model
  download). Pass a duration to change the wait or `0` to rely on the maximum
  lease alone.
- `--yes` confirms the start in a non-interactive session, locally and on
  RunPod. Use it only after the user has seen the plan and said to start.
  Without it and without a terminal, Kura does not start the run; at a
  terminal it asks once. On RunPod the terminal also shows GPU, current hourly
  price, maximum lease, and cost ceiling (the lease times the highest current
  hourly price) before creation.
  `--yes` skips only the question; the cost summary is still printed. A capacity
  wait is approved once before waiting, and its displayed price may change
  before capacity becomes available.
- The compiled `compute.capacity` decides what happens when the GPU is taken:
  by default the run waits for one, without a Pod and so without billing (see
  [workspace-config.md](workspace-config.md)).

## Monitoring

| Command | Purpose |
| --- | --- |
| `uv run kura monitor` | Open the run monitor TUI |
| `uv run kura monitor --all` | Include draft runs in the monitor |
| `uv run kura open <run-id>` | Open the run's results on your desktop: a training run's comparison sheets (`comparisons/<run-id>/` in the workspace) when it has them, else its outputs; a render's image folder. `kura open <path>` opens any folder or file. On WSL it opens in Windows Explorer; nothing is shown to an agent |
| `uv run kura run watch <run-id>` | Watch one run in the TUI |

## Render (ComfyUI comparison images)

| Command | Purpose |
| --- | --- |
| `uv run kura render new --slug <slug>` | Create a ComfyUI render run |
| `uv run kura render compile <run-id>` | Freeze the workflow and the render case queue (`inputs.cases`); a new `inputs.promptset` is refused |
| `uv run kura render launch <run-id>` | Generate images through ComfyUI, on the `executor.name` the render was compiled for: the local endpoint, or a disposable RunPod ComfyUI Pod with the image frozen at compile. `--executor` is optional and refused unless it matches |

A render takes the one start confirmation a training run takes, locally as on
RunPod. Before approving a RunPod render, use
`uv run kura render launch <run-id> --dry-run` to show the
GPU candidates, current hourly prices, maximum lease, and cost ceiling. After the user gives
the single explicit approval, a non-interactive agent launches with `--yes`;
that flag carries the approval through the launch gate and does not ask the
user a second time. A human running the launch in an interactive terminal may
omit `--yes` and answer the one launch prompt.

### Render case queues and matrices

New render runs describe their finite ordered work queue with an explicit JSONL
file:

```yaml
inputs:
  train_run: example-train
  cases: {path: cases/checkpoint-review.jsonl, digest: null}
  workflow: {path: workflows/example-api.json, digest: null}
```

A `digest` of `null` asserts nothing: compile records the file's digest in the
run lock. A `sha256:...` digest asserts the file, and compile refuses the run
when the file no longer matches it.

Each JSONL row has this shape:

```json
{"id":"step-0200-reconstruction","values":{"prompt":"portrait...","negative_prompt":"","seed":42,"steps":28},"checkpoint":{"id":"step-0200","path":"runs/example-train/outputs/model-step00000200.safetensors","hash":null},"meta":{"checkpoint_step":200,"prompt_axis":"reconstruction"}}
```

| Key | Meaning |
| --- | --- |
| `id` | Required safe, unique case identifier |
| `values` | Required mapping of frozen logical workflow inputs for this case |
| `checkpoint` | Optional `{id, path, hash}` artifact selected by `lora`, `checkpoint`, or `model_patch` bindings |
| `meta` | Optional provenance and presentation coordinates that do not alter rendering; the complete authored mapping is preserved |

The agent explicitly lists every desired combination in order. Kura has no
Cartesian-product DSL and never invents combinations. A nine-checkpoint by
three-prompt comparison therefore contains 27 authored rows when each row has
one fixed seed. Repeated values make fixed dimensions explicit.

An explicit queue may use singular `inputs.checkpoint` as one shared default
when no row declares `checkpoint`. Mixing a non-empty shared default with any
case-level checkpoint is rejected because checkpoint provenance would be
ambiguous.

`kura render compile` validates every row and workflow binding, hashes its
artifacts, and freezes the normalized queue as `resolved/cases.jsonl`. Launch
processes that finite queue with `n/N` progress. Kura generates the raw images
and records each case's frozen logical `values`, actual `applied_values`,
checkpoint provenance, and complete authored `meta` in
`samples/images.jsonl`. `applied_values` captures execution substitutions such
as staged ComfyUI file names without rewriting the authored logical values.

A contact sheet or XY plot is not a Kura render output. After generation, an AI
agent may arrange the existing source images under the presentation-only rule in
`AGENTS.md`, without overwriting them, and record the source paths in the related
run's `notes.md`.

### Workflow patches

`workflow_patches` maps a value name to a node and field in the API workflow:

```yaml
workflow_patches:
  prompt:        {node: "5",  field: inputs.text}
  seed:          {node: "8",  field: inputs.seed}
  control_image: {node: "15", field: inputs.image, type: image}
  strength:      {node: "17", field: inputs.strength}
```

`lora` and `model_patch` take their value from the case's `checkpoint`, which
Kura stages into ComfyUI's LoRA or model-patch folder. A base model is chosen in
the workflow itself; `workflow_patches.checkpoint` is refused. Every other binding reads the key of the same name under the
case's `values` mapping.
A no-LoRA baseline and LoRA cases may share one queue when the workflow uses
sidecar `lora_insert`: omit `checkpoint` from the baseline row and Kura leaves
the base workflow unchanged for that case. Direct `lora`, `checkpoint`, and
`model_patch` bindings require a checkpoint on every row because an empty model
name is not a valid loader input.
`type: image` marks a value as a path relative to the cases JSONL directory.
`kura render compile` copies it into `resolved/images/` and records its digest. Local launch
stages that frozen copy into `comfyui.input_dir`; RunPod launch verifies and
uploads the frozen copy into the disposable Pod before ComfyUI starts. Runtime
file names are recorded in `applied_values` without replacing the frozen
logical path in the case provenance.

`id` becomes part of a file name under `resolved/` and `samples/`, so it must be
a single safe name — no path separators, no `.`/`..`, no leading dot — and must
be unique within the queue.

`kura render compile` refuses to guess when the queue and bindings disagree. It
fails when a value has no binding, when a bound value is missing, or when a
binding names a node or field the workflow does not have. A value with no home
in the workflow — a `width` for a workflow that takes its resolution from a
loaded image — is a signal to correct the cases or run, not to build around
Kura.

Local ComfyUI supports case checkpoints through `lora`, `checkpoint`, and
`model_patch`. Repeated local references to the same staging target are
deduplicated; distinct required artifacts are staged before the queue starts
and cleaned up afterwards. RunPod case queues support trained LoRAs through a `lora` binding
or the workflow sidecar's `lora_insert`; Kura uploads every selected LoRA before
starting the remote render. Frozen `type: image` inputs are also deduplicated,
verified, and uploaded before ComfyUI starts. Dynamic full-checkpoint and
model-patch staging remain local-executor features: compile refuses a RunPod
render whose workflow binds `model_patch`, before any Pod starts.

### Legacy promptsets

A render an earlier Kura compiled from `inputs.promptset` still launches and
shows with its frozen cases and output names. Compile refuses a new one: write
one row per case under `inputs.cases` instead (a promptset item with several
`seeds` becomes one row per seed). A singular `inputs.checkpoint` may be
combined with `inputs.cases` only as the shared default described above.

`prompt`, `negative_prompt`, and `seed` are checked the same way. Rendering with
prompts or seeds but no matching binding fails compile, because the workflow would
render its own hardcoded value while `samples/images.jsonl` recorded yours. When a
workflow genuinely fixes one of these, declare it instead of binding it:

```yaml
render:
  workflow_fixed: [negative_prompt]
```

A fixed parameter is one Kura does not control and cannot read back, so Kura
claims nothing about it: `samples/images.jsonl` records it as `null` alongside
the `workflow_fixed` list, and the images.jsonl/realization pair says plainly
which parameters the run did not own. When `seed` is fixed, no case may set
`seed` and `render.default_seed` must be null; `render.default_seed` otherwise
needs a `workflow_patches.seed` binding, or Kura would record a seed that never
reached the workflow.
When `prompt` is workflow-fixed, cases may omit `prompt`; requiring a
placeholder that is never rendered would make the file claim an input Kura does
not own.

A trained LoRA renders at strength 0.8 unless the run says otherwise, because
LoRAs are conventionally trained to look right there and a workflow's own LoRA
node holds whatever value was last left in it. `render.lora_strength` changes
that strength for the run: Kura sets it on the LoRA node bound by
`workflow_patches.lora` (model and clip strength), or on the LoRA it inserts
from the sidecar's `lora_insert`, where a strength written in the sidecar is
otherwise kept. A strength bound per case in `workflow_patches` wins over both.
The `render:` mapping accepts only `output_dir` (a folder inside the run),
`timeout_sec` (whole seconds, at least 1; 600 when omitted), `default_seed`,
`workflow_fixed`, and `lora_strength`. Every other level of a render run.yaml is
closed too, and run.yaml may not set facts compile writes itself, such as
`lora_insert`. A workflow sidecar (`<workflow>.kura.yaml`) takes `source`,
`provenance`, `models`, and `lora_insert`; `lora_insert` takes `kind`
(`model_only` or `model_clip`), `model_node` written as a string such as `'37'`,
and optionally `model_output`, `strength_model`, and for `model_clip`
`clip_node`, `clip_output`, and `strength_clip`. A local compile asks the
endpoint which models it has and refuses a workflow that loads one it does not
have. A local render stages every checkpoint
into ComfyUI's LoRA or model-patch folder (`comfyui.lora_dir`,
`comfyui.model_patches_dir`); a checkpoint it cannot stage is refused, and an
authored checkpoint hash must match its file.

## Checks

| Command | Purpose |
| --- | --- |
| `uv run kura workflow check [<path>...]` | Validate ComfyUI workflow JSON; a named `.json` must be API format unless an `_api.json` twin sits beside it. With no path, the workspace's `workflows/*.json`. Case queues are checked by `kura render compile` |
| `uv run kura check secrets <path>...` | Scan exactly the named files and directories, before sharing them, for the secret values Kura holds and for token shapes (`hf_`, `rpa_`, `Bearer`); reports `path:line` without the value, skips binary and model files, refuses `.env.local` and the user secrets file, and reports an unreadable file as a finding |
| `uv run kura check artifacts <path>...` | List model weight files in the named files and directories |

## Workspace

| Command | Purpose |
| --- | --- |
| `uv run kura workspace migrate [--yes]` | Show and apply the `workspace.yaml` schema migration; the previous file is kept as `workspace.yaml.<timestamp>.bak`, and comments are not carried into the new file |

## Images

Runs pull the images Kura pins by digest; users never build them. Building is a
development task: these commands work only when Kura runs from an editable
install, and they read the image definitions from that checkout, so they work
from any workspace. A build is tagged `kura-<name>:dev` on the local Docker host.

| Command | Purpose |
| --- | --- |
| `uv run kura image build <name> [--ref <ref>]` | Build an image from the editable checkout the running `kura` is installed from (it names it, and refuses when the current directory is in another checkout, such as a worktree, and when the disk where Docker keeps its data, if this host can see it, has less than `docker.min_free_gb` free); `--ref` overrides the upstream image (AI-Toolkit) or Git ref (Musubi Tuner, sd-scripts, ComfyUI) |
| `uv run kura image inspect <name>` | Show the local development build and the pinned image |
| `uv run kura image publish <name> --tag <registry-ref> [--dry-run]` | Push the local development build to a registry reference |

## Upgrading to 0.3.0

`workspace.yaml`, `run.yaml` `backend.config`, and render promptsets are now
closed: a value with no consumer is refused where the file is loaded instead of
being accepted and ignored. A workspace that worked on 0.2.0 can therefore fail
on the first command after upgrading. Every message names the fix, and nothing
is silently changed.

| What you may see | What to do |
| --- | --- |
| `workspace.yaml contains obsolete setting(s) ... Delete these lines.` | Delete them. `kura init` wrote `runpod.container_cwd` in older versions and nothing has read it since the container working directory started coming from the backend adapter. |
| `workspace.yaml <section> contains unsupported key(s): 'x'; use 'y'` | Correct the key. `uv run kura doctor workspace` prints every accepted section and key. |
| `<backend> backend.config contains unsupported key(s): 'optimizer'; use 'optimizer_type'` | Correct the key. `uv run kura run capabilities <backend>` prints accepted top-level and reviewed nested fields, including selector applicability and nested types/ranges. |
| `promptset item '<id>' declares <key> but run.yaml workflow_patches has no binding for it` | Bind the key to a workflow node/field, move it under `meta` if it is provenance rather than a render input, or remove it. |
| AI-Toolkit `backend.config.config` is rejected | Use the ordinary fields (`learning_rate`, `optimizer_type`, `lr_scheduler`, …). Raw nested process overrides move to `backend.config.native_config`, which is reported as an unverified escape hatch. |

Compiled runs from 0.2.0 are unaffected: `resolved/` stays immutable and is not
re-validated. The checks apply when a run is compiled or a workspace is loaded.
