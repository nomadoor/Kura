# sd-scripts v0.12.0 -> v0.13.1: upstream delta and Kura impact

The inventory the `backend-upgrade-audit` skill asks for, for the pin change
of the sd-scripts image.

## Identities

| | Tag | Commit | Date |
| --- | --- | --- | --- |
| Old pin | v0.12.0 | 690ea7f96c23182352ec63def76d431c6120bd2f | 2026-09-24 |
| New pin | v0.13.1 | 88ff6b5391e89822d0463df8769591273d0d28b1 | 2026-11-23 |

Old image: `nomadoor/kura-sd-scripts@sha256:6d5c9aa192aa57408f890fcd25507d993b94ae64ed5369b220d7afbba28ef3ea`.
New image: `nomadoor/kura-sd-scripts@sha256:561c7bf87582f52c50b989cdc5e1a76f0346d02fc890565c4cc35ebf1245fefc`
(tag `v0.13.1-20261222`). Base and CUDA are unchanged
(`pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime`, 12.8), and so are upstream's
requirements: torch 2.8.0, transformers 5.17.0, diffusers 0.40.0, accelerate
1.15.0, safetensors 0.8.0.

## Kura impact matrix

134 commits, 120 files. CLI arguments were compared at both refs: none was
removed, and no default of a flag Kura emits or owns changed.

| Upstream delta | Kura status | Required action | Evidence |
| --- | --- | --- | --- |
| The text-encoder cache applies `caption_prefix`, `caption_suffix`, and `secondary_separator` (upstream PR 2455) | built-in; Kura refused these three with the cache, because the old trainer ignored them | accept them; `enable_wildcard` and the per-step controls stay refused, since the cache holds one encoding | source; the caption function run in the image; adapter test |
| Existing text-encoder cache files are not rebuilt when these captions change | not affected: Kura's sd-scripts disk cache is scoped to one run | none | source |
| Run control, sample, save, state, stop, and pause commands in `train_network.py` | built-in training loop; off unless `--run_control` is set, which Kura does not emit | none | source; conformance |
| Block swap rewritten around one config object, with an optional host-to-device-only mode | built-in: flux1 and anima `blocks_to_swap`; the new mode is off by default | none | source |
| Anima AdaLN keeps the caller's bf16 autocast (PR 2509) | built-in: anima LoRA and LLLite | none | source |
| Anima block count read from the checkpoint; a file with no DiT block is an error (PR 2502) | built-in: anima | none | source |
| Partial gradient checkpointing (`--gradient_checkpointing_skip_blocks`) | escape hatch | none | source |
| Multi-line captions (`enable_multiline_caption`) | not a Kura dataset field, refused | none | source |
| MOSS-Image LoRA training | unsupported: needs its own selector, model roles, and cache path | its own design | source |
| ConvRot INT8 bases and multi-GPU replica training | escape hatch, untested | none | source |
| `truncated_logit_normal` timestep sampling | the trainer validates the value; untested | none | source |
| `resize_lora.py` SVD method, post-hoc EMA merge, loss analysis tools | unused by Kura | none | source |
| Patch 0001 (symlink name), 0002 (logical Resume step), 0003 (FLUX.1 prefix) | still needed: the patched upstream code is unchanged | headers and comments name the new commit and lines | `git apply --check` in the image build; conformance for 0002 |
| Training states saved by the old image | same-executor Resume refuses another image | none in code | existing refusal |

## Checked in the image, on CPU

- `git rev-parse HEAD` is the pinned commit, with only Kura's three patches on
  top.
- All five entrypoints Kura calls start and print their options.
- `process_caption_for_cache` turns `a;;;b` with a prefix, a suffix, and
  `secondary_separator: ";;;"` into `photo of kura, a,b best quality`.

## Which run covers what

- Conformance (sd15, `train_network.py`), in
  `2026-12-23-sd-scripts-v0.13.1-conformance.yaml`: fresh, split, and Resume
  runs, gradient accumulation, and step saves on local Docker; covers the
  rewritten training loop and patch 0002.
- Not run on the new image: SDXL, FLUX.1 (patch 0003, block swap), Anima LoRA
  (autocast, block count, block swap), and Anima LLLite. They are untested
  there.
- No RunPod run on the new image.
