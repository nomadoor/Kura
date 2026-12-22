ARG AI_TOOLKIT_IMAGE=ostris/aitoolkit:0.14.4@sha256:413d8023bf0e3154834527f45ee044014755d33bfda54b78098839ffdb647889
FROM ${AI_TOOLKIT_IMAGE}

ARG AI_TOOLKIT_IMAGE
ARG AI_TOOLKIT_H3_GRADIENT_PATCH_COMMIT=d1985f9bf380b6ce1c409b7875e2d367df486e19
ARG AI_TOOLKIT_H3_GRADIENT_PATCH_SHA256=53cd5a648e9cdcf1dd970a5b0798774e1ca9d0a9ae3a58114623fb2a39e5aaa2
ARG AI_TOOLKIT_H3_GRADIENT_PATCH_ADJUSTMENT=checkpoint-static-nonfinite-masking-v1

# Kura's image intentionally extends the official Ostris AI Toolkit RunPod image
# instead of rebuilding AI Toolkit from a different base. Keep the official
# layout (/app/ai-toolkit, /start.sh, port 8675, sshd support) intact.

ENV DEBIAN_FRONTEND=noninteractive
ENV PIP_DEFAULT_TIMEOUT=180
ENV PIP_RETRIES=5
ENV KURA_AI_TOOLKIT_BASE_IMAGE=${AI_TOOLKIT_IMAGE}

COPY docker/ai-toolkit/kura_runpod_object_job.py /opt/kura_runpod_object_job.py
COPY docker/ai-toolkit/minimax_h3_finite_gradients.patch /tmp/minimax_h3_finite_gradients.patch

RUN echo "${AI_TOOLKIT_H3_GRADIENT_PATCH_SHA256}  /tmp/minimax_h3_finite_gradients.patch" | sha256sum -c - \
    && cd /app/ai-toolkit \
    && if git apply --check /tmp/minimax_h3_finite_gradients.patch; then \
        git apply /tmp/minimax_h3_finite_gradients.patch; \
        patch_status=applied; \
    elif git apply --reverse --check /tmp/minimax_h3_finite_gradients.patch; then \
        patch_status=already-present; \
    else \
        echo "MiniMax-H3 gradient patch is incompatible with the selected AI-Toolkit source" >&2; \
        exit 1; \
    fi \
    && printf '{"upstream_commit":"%s","sha256":"%s","kura_adjustment":"%s","status":"%s"}\n' \
        "${AI_TOOLKIT_H3_GRADIENT_PATCH_COMMIT}" \
        "${AI_TOOLKIT_H3_GRADIENT_PATCH_SHA256}" \
        "${AI_TOOLKIT_H3_GRADIENT_PATCH_ADJUSTMENT}" \
        "${patch_status}" \
        > /opt/kura-ai-toolkit-source-patch.json \
    && rm /tmp/minimax_h3_finite_gradients.patch

# Upstream BaseSDTrainProcess.py (e49a068, lines 2582 and 2734-2744) decides, names, and
# records a step save by the 0-based iteration index, so `_N` holds N+1 optimizer updates;
# 0001 decides, names, and records it by the updates it holds, which Kura's AI-Toolkit state
# runner and plan read. 0002 stops on an out-of-memory error in a training step, where upstream
# discards the batch and keeps going while the loop step still advances (lines 2649-2675). See
# each patch header. 0003 lets train.timestep_logit_mean and timestep_logit_std shape sigmoid
# timesteps, which upstream draws with mean 0 and std 1 only (custom_flowmatch_sampler.py,
# lines 131-144). 0004 makes an Ideogram 4.6 repo id load that repository, where upstream takes
# whichever packaging of the weights a local cache already holds.
COPY docker/ai-toolkit/patches/0001-save-by-completed-updates.patch /tmp/kura-ai-toolkit-patches/0001-save-by-completed-updates.patch
COPY docker/ai-toolkit/patches/0002-fail-on-training-step-oom.patch /tmp/kura-ai-toolkit-patches/0002-fail-on-training-step-oom.patch
COPY docker/ai-toolkit/patches/0003-sigmoid-timestep-logit-mean.patch /tmp/kura-ai-toolkit-patches/0003-sigmoid-timestep-logit-mean.patch
COPY docker/ai-toolkit/patches/0004-ideogram46-loads-the-named-weights.patch /tmp/kura-ai-toolkit-patches/0004-ideogram46-loads-the-named-weights.patch

RUN cd /app/ai-toolkit \
    && git apply --check /tmp/kura-ai-toolkit-patches/0001-save-by-completed-updates.patch \
    && git apply /tmp/kura-ai-toolkit-patches/0001-save-by-completed-updates.patch \
    && git apply --check /tmp/kura-ai-toolkit-patches/0002-fail-on-training-step-oom.patch \
    && git apply /tmp/kura-ai-toolkit-patches/0002-fail-on-training-step-oom.patch \
    && git apply --check /tmp/kura-ai-toolkit-patches/0003-sigmoid-timestep-logit-mean.patch \
    && git apply /tmp/kura-ai-toolkit-patches/0003-sigmoid-timestep-logit-mean.patch \
    && git apply --check /tmp/kura-ai-toolkit-patches/0004-ideogram46-loads-the-named-weights.patch \
    && git apply /tmp/kura-ai-toolkit-patches/0004-ideogram46-loads-the-named-weights.patch \
    && rm -r /tmp/kura-ai-toolkit-patches

LABEL io.kura.patch.save-step="completed-updates-v1"
LABEL io.kura.patch.training-step-oom="fail-v1"
LABEL io.kura.patch.sigmoid-timestep="logit-mean-std-v1"
LABEL io.kura.patch.ideogram46-weights="named-source-v1"

# The base image still trusts the eMudhra intermediate CAs whose keys were compromised on
# 2026-10-19. Raise every trust store in the image to the first release that drops them; the
# build fails if one stays below it. Node 23 (end of life) has no such release, so the
# official UI moves to Node 24 from the same NodeSource repository; its sqlite3 addon is N-API
# and loads unchanged. The new pip goes to /usr/local beside Ubuntu's, which pip cannot remove,
# and comes first on sys.path. Remove this step once the base image ships them.
RUN sed -i 's#/node_23.x#/node_24.x#' /etc/apt/sources.list.d/nodesource.sources \
    && apt-get update \
    && apt-get install -y --only-upgrade ca-certificates nodejs \
    && rm -rf /var/lib/apt/lists/* \
    && dpkg --compare-versions "$(dpkg-query -W -f='${Version}' ca-certificates)" ge 20260816ubuntu0.24.04.1 \
    && dpkg --compare-versions "$(node --version | cut -c2-)" ge 24.22.1 \
    && PIP_CERT=/etc/ssl/certs/ca-certificates.crt python3 -m pip install --no-cache-dir --break-system-packages --ignore-installed "certifi>=2026.10.19" "pip>=26.2.2" \
    && cd /app/ai-toolkit/ui && node -e 'require("sqlite3")'

RUN ln -sfn /app/ai-toolkit /opt/ai-toolkit \
    && python - <<'PY'
import importlib.metadata
import json
import os
import pathlib
import subprocess
import sys

packages = {}
for name in ("torch", "torchvision", "diffusers", "transformers", "accelerate"):
    try:
        packages[name] = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        packages[name] = None

try:
    import torch
    cuda = torch.version.cuda
except Exception:
    cuda = None

ai_toolkit_commit = subprocess.run(
    ["git", "-C", "/app/ai-toolkit", "rev-parse", "HEAD"],
    check=True,
    capture_output=True,
    text=True,
).stdout.strip()
source_patches = [json.loads(pathlib.Path("/opt/kura-ai-toolkit-source-patch.json").read_text(encoding="utf-8"))]

pathlib.Path("/opt/kura-runtime.json").write_text(
    json.dumps(
        {
            "base_image": os.environ["KURA_AI_TOOLKIT_BASE_IMAGE"],
            "ai_toolkit_path": "/app/ai-toolkit",
            "ai_toolkit_commit": ai_toolkit_commit,
            "source_patches": source_patches,
            "python": sys.version.split()[0],
            "packages": packages,
            "cuda": cuda,
        },
        indent=2,
    )
    + "\n",
    encoding="utf-8",
)
PY

WORKDIR /workspace

# Preserve the official image's startup behavior for interactive RunPod use.
CMD ["/start.sh"]
