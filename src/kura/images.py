"""Container images Kura runs, pinned by digest, and how a workspace overrides them.

Users pull these images and never build them. Each digest is the one the
backend's smoke evidence ran with; changing one is a runtime update that needs
its own evidence. A workspace may name another image with `images.<name>`.
Building images is a development task done from an editable Kura checkout.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

PINNED_IMAGES: dict[str, str] = {
    "ai-toolkit": "nomadoor/kura-ai-toolkit@sha256:d8f7bdda959b1b722f608582c0ef15b1598054accb05eb1baea92a1439ca5da3",
    "musubi-tuner": "nomadoor/kura-musubi-tuner@sha256:95ac80592fc5f717cf071a4420bfaee797eb19dece4d2101ebd33962fc3743a9",
    "sd-scripts": "nomadoor/kura-sd-scripts@sha256:561c7bf87582f52c50b989cdc5e1a76f0346d02fc890565c4cc35ebf1245fefc",
    "comfyui": "nomadoor/kura-comfyui@sha256:865a6b5b6103f6d55b5d1522e1f91b6bd4da6d874153ee638c1644d8f8fefc7c",
}

# The build argument that selects each image's upstream source, and the value
# the pinned image was built with. AI-Toolkit builds on the upstream image.
BUILD_SOURCES: dict[str, tuple[str, str]] = {
    "ai-toolkit": ("AI_TOOLKIT_IMAGE", "ostris/aitoolkit:0.14.4@sha256:413d8023bf0e3154834527f45ee044014755d33bfda54b78098839ffdb647889"),
    "musubi-tuner": ("MUSUBI_TUNER_REF", "v0.3.6"),
    "sd-scripts": ("SD_SCRIPTS_REF", "88ff6b5391e89822d0463df8769591273d0d28b1"),
    "comfyui": ("COMFYUI_REF", "81ede5430d11d1b4020e8bf0d84fbf990896696e"),
}

# The CUDA version each image Kura has pinned was built with, by digest, so a
# run compiled against an earlier image keeps that image's requirement. Add the
# new digest here whenever an image is re-pinned.
IMAGE_CUDA_VERSIONS: dict[str, str] = {
    "sha256:9aa6861b0f54f24f0ebad07b6018b431e8c2403d27eed9233595951b466dbc3a": "13.0",
    "sha256:de5d31f26dde97a45457b4fed243f1c5778d3e398f6bbe85b4ff4d74d1a5c211": "12.8",
    "sha256:a3b2cee58a00807c1a1f897f086869821d8dad20b1a090baf96c157772cb8901": "12.8",
    "sha256:4607399fc1b9bcde0ea416ba43eb28069eafb1b80a1914e9906762dba8d24f5a": "12.8",
    "sha256:21294bb1fcd9d7253181a8eb386d8a924837c136a3dcbb03b55a3aeadd8a18a1": "13.0",
    "sha256:66cb9a2fe9b1841db5b9fcd4de27528efb6f9a7223726b8b78a75f544d07da02": "12.8",
    "sha256:4810a8ce5edf6959ae3d1fbd3a75e975ff3d3fdb330f8775fd33542bbc116f06": "12.8",
    "sha256:280fefddccc40ea06d9b96f8106124d7297bdd4d0ed0d3bf7b28a902a4b1d097": "13.0",
    "sha256:addecff7524ddd1bc4731515f50173bcf085814002e76cc4f2ce7c9090ac9a15": "13.0",
    "sha256:f2a66636633a6bf72405823442751097aa314581217080aecc5558aee680bf9a": "13.0",
    "sha256:d7950037664228a57c1a30ac83d4eee6aa3ef2e75261e056e54ddd88db36150c": "13.0",
    "sha256:df2c5b4cf271cef711e7e6bb92482086ebcfb6046d107f549ffaafcd8ab7eb4f": "13.0",
    "sha256:439fbd1ae0fee9fe41ac8600ef7f18587c4c38d9663dcac07e9ff0fc8edfb472": "13.0",
    "sha256:ecace25a51bf944ce71f6c1c1e8d7dcb328509ea4531b42c6e5a073a6a088af9": "13.0",
    "sha256:527d4812bb0c6ca376672c7524f592a240e72a7902aa5b9f586e80f83aed5173": "13.0",
    "sha256:74a0ddbe3b9c19fac41348d9c423605c1a39aefe011d499873994b96ee9a42ef": "12.8",
    "sha256:2e1c004e01bfc61a23b0814aa62f0fa664ce134e23c7ee57ba643b021ea9f553": "13.0",
    "sha256:acb5233771b13f13259fa544643e4b9379d06c3c73f70738a6fd21dbf15bd6a8": "13.0",
    "sha256:5f76b6efe478095b35f692650d5695419226b58834c397eab323e88b6bbd65a0": "13.0",
    "sha256:9918aa0bd3b2f5c1958ae6272a61f63b0f3b51929d6820090da1f53942d04f86": "13.0",
    "sha256:690fcf8b36a630f679f7df828bbc14ce3cd9bcbed15124cd2ac02d792cc2aecc": "13.0",
    "sha256:216c08a9e95a50089f94fe604b16a54e4e3b023d90318c910a91c9e03e94f599": "13.0",
    "sha256:d8f7bdda959b1b722f608582c0ef15b1598054accb05eb1baea92a1439ca5da3": "13.0",
    "sha256:95ac80592fc5f717cf071a4420bfaee797eb19dece4d2101ebd33962fc3743a9": "13.0",
    "sha256:6d5c9aa192aa57408f890fcd25507d993b94ae64ed5369b220d7afbba28ef3ea": "12.8",
    "sha256:561c7bf87582f52c50b989cdc5e1a76f0346d02fc890565c4cc35ebf1245fefc": "12.8",
    "sha256:ba833cb949303d5cde6b422e73ec9bcdaca6168d41de7b1c187749e7fe22b0c4": "13.0",
    "sha256:865a6b5b6103f6d55b5d1522e1f91b6bd4da6d874153ee638c1644d8f8fefc7c": "13.0",
}

# The newest CUDA version seen on RunPod hosts (2026-10-07). A newer driver
# runs an older image, so an image whose version Kura does not know asks for
# this one: it finds fewer hosts, but none whose driver is older than Kura saw.
NEWEST_KNOWN_CUDA = "13.2"

# The tag a development build gets on the local Docker host.
DEVELOPMENT_TAG = "kura-{name}:dev"


def image_names() -> tuple[str, ...]:
    return tuple(PINNED_IMAGES)


def effective_image(config: dict[str, Any], name: str) -> dict[str, str]:
    """Return the image a run uses: the workspace override, else the pinned digest."""

    if name not in PINNED_IMAGES:
        raise ValueError(f"unknown Kura image {name!r}; expected one of: {', '.join(PINNED_IMAGES)}")
    overrides = config.get("images") if isinstance(config.get("images"), dict) else {}
    override = overrides.get(name)
    if override is None:
        return {"name": name, "reference": PINNED_IMAGES[name], "origin": "pinned"}
    if not isinstance(override, str) or not override.strip():
        raise ValueError(f"images.{name} must name an image; delete the line to use the pinned image")
    return {"name": name, "reference": override.strip(), "origin": "override"}


def image_cuda_version(reference: str) -> str | None:
    """The CUDA version an image was built with, when Kura recorded it."""

    _, separator, digest = reference.partition("@")
    return IMAGE_CUDA_VERSIONS.get(digest) if separator else None


def runpod_min_cuda_version(reference: str) -> str:
    """The oldest host CUDA version that runs this image; the newest known when Kura does not know it."""

    return image_cuda_version(reference) or NEWEST_KNOWN_CUDA


def is_mutable(reference: str) -> bool:
    return "@sha256:" not in reference


def mutable_override_warning(image: dict[str, Any]) -> str | None:
    warnings = launch_image_warnings({**image, "frozen": False})
    return warnings[0] if warnings else None


def launch_image(config: dict[str, Any], name: str, env_lock: Any) -> dict[str, Any]:
    """The image a launch uses: the one frozen at compile, else the current one.

    `current` is what `workspace.yaml` selects now, so a plan can say when a
    compiled run would need recompiling to follow it.
    """

    current = effective_image(config, name)
    frozen = env_lock.get("selected_image") if isinstance(env_lock, dict) else None
    if isinstance(frozen, str) and frozen:
        origin = env_lock.get("image_origin")
        return {
            "name": name, "reference": frozen, "origin": origin if isinstance(origin, str) else "compiled",
            "frozen": True, "current": current["reference"],
        }
    return {**current, "frozen": False, "current": current["reference"]}


def launch_image_warnings(image: dict[str, Any]) -> list[str]:
    warnings = []
    if image["origin"] != "pinned" and is_mutable(image["reference"]):
        source = f"images.{image['name']}" if image["origin"] == "override" else "the image frozen at compile"
        warnings.append(f"{source} uses mutable tag {image['reference']}; pin a digest before relying on reproducible behavior")
    if image.get("frozen") and image.get("current") != image["reference"]:
        warnings.append(
            f"workspace.yaml now selects {image['current']}, but this run keeps {image['reference']} from compile; recompile to use the current image"
        )
    return warnings


def enclosing_checkout(start: Path) -> Path | None:
    """The Kura source checkout (a `src/kura` package beside `docker/`) that holds `start`, or None."""

    for directory in (start, *start.parents):
        if (directory / "src" / "kura" / "__init__.py").is_file() and (directory / "docker").is_dir():
            return directory
    return None


def development_checkout() -> Path | None:
    """The checkout of an editable install, which alone may build images."""

    from kura.install_source import kura_provenance

    source = kura_provenance()["kura_source"]
    if source.get("kind") != "editable" or not isinstance(source.get("path"), str):
        return None
    checkout = Path(source["path"])
    return checkout if (checkout / "docker").is_dir() else None
