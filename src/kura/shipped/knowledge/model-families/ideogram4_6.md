# ideogram4_6

## Training

- Recorded: text to image completed one real optimizer step on local Docker
  (RTX 4090, 24 GB) and on RunPod (A40), and editing with one reference
  completed one on RunPod (A40), each at 256x256 with one item, the baseline
  settings, and the default training adapter; every saved LoRA tensor was
  finite. A Pod ran about 5 to 8 minutes, model download included. Not
  observed: two or three references, larger resolutions, peak memory, and
  the quality of a trained LoRA; the lines below without a record are read
  from the pinned trainer's source and the model's repositories.
  source: evidence ai-toolkit-ideogram46-local-2026-12-11-0307, ai-toolkit-ideogram46-2026-12-11-0308, ai-toolkit-ideogram46-edit-2026-12-11-0308
- Recorded: on the AI-Toolkit 0.14.4 image, text to image completed one
  optimizer step on local Docker (24 GB RTX 4090) with the same loss.
  source: evidence ai-toolkit-ideogram46-local-2026-12-23-0053
- Backend and model: AI-Toolkit `model_arch: ideogram4.6` with
  `model.base: ideogram-ai/Ideogram-4.6-dev`. It is one model for both
  modes: a dataset of image and caption trains text to image, and a dataset
  whose samples each have a target, one to three `control` images, and a
  caption trains editing with references, passed in the item's order. A
  dataset cannot mix samples with and without references. The baseline
  fills the upstream UI's settings (`qtype` and `qtype_te: convrot8`,
  `low_vram`, linear timesteps).
  source: AI-Toolkit commit e49a068b (ideogram46.py, ui.tsx entry `ideogram4.6`); Kura profiles `ordinary-image` and `up-to-three-control-image`
- The weights are gated: accept the license on the Hugging Face page of
  `ideogram-ai/Ideogram-4.6-dev` with the account whose token Kura uses
  (`kura secrets set HF_TOKEN`, typed by the user). The license is the
  Ideogram 4.6 Non-Commercial Model Agreement: non-commercial use, and
  commercial use while the user's annual revenue, with affiliates, is under
  US$1M; offering the model as an API or hosted service needs a separate
  agreement. A LoRA trained on it is a Model Derivative: publishing it means
  the same terms for its users, a copy of the agreement, and the attribution
  notice in a Notice file (section 3 of the agreement).
  source: ideogram-oss/ideogram4.6 README (License) and model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL, sections 1-3; Hugging Face metadata of ideogram-ai/Ideogram-4.6-dev (gated)
- Download: from `ideogram-ai/Ideogram-4.6-dev` the trainer loads the
  transformer (about 18.6 GB), the text encoder (about 16.3 GB), and the VAE,
  about 35 GB, and quantizes them to convrot8 while loading.
  `model.base: ideogram-ai/Ideogram-4.6-dev-Comfy` loads the pre-quantized
  ComfyUI files instead, about 19 GB with `convrot8`. Sizes are the
  repositories' file sizes, not measured in a run. The trainer downloads them
  itself, so `kura run plan` does not count them.
  source: Hugging Face file listings of both repositories; AI-Toolkit commit e49a068b (checkpoints46.py, ideogram46.py `_load_transformer`, `_load_text_encoder`)
- The model is distilled to 12 CFG-free steps, and upstream trains it with a
  training adapter live on the transformer and off while sampling. Kura loads
  the adapter the UI names by default
  (`ostris/ideogram_4_training_adapter/ideogram46_training_adapter_v1.safetensors`,
  about 0.2 GB): `kura run plan` lists it as the model input
  `training_adapter`. `backend.config.assistant_lora_path` names another one,
  and `none` trains without one.
  source: AI-Toolkit commit e49a068b (ui.tsx entry `ideogram4.6`, ideogram46.py `load_training_adapter`)
- References: the trainer scales each reference to the target's pixel area,
  keeping its aspect, and refuses more than 20,480 reference tokens in one
  sample (a token is 32×32 pixels): three references fit up to a target of
  about 2600×2600. At `batch_size` above 1, samples with two and three
  references can share a batch (the model pads the shorter one), but Kura
  refuses one reference each, or one mixed with several, because the
  trainer fails on those batches; use `batch_size: 1`. With
  `native_config.train.pool_datasets: true` the samples of every dataset
  count together.
  source: AI-Toolkit commit e49a068b (ideogram46.py `encode_reference_images`, pipeline.py `predict_velocity`, data_loader.py collator); Kura `_refuse_unbatchable_references` (ai_toolkit.py)
- Ideogram's own LoRA recipe, for text to image and for image to image
  with an input image, trains on 8 GPUs: rank and alpha 256, AdamW at
  1e-5 constant (beta2 0.95, epsilon 1e-15, no weight decay), 48 images a
  step, 2,500 steps, a bf16 base with float32 LoRA weights, EMA 0.999,
  caption dropout 0.1 that drops the input image too, and no autocast
  ("autocast corrupts this model's forward pass"). Its timesteps are a
  logit-normal on the noise level, sigmoid(N(mu, 1)) with
  mu = 1 + 0.5 × ln(pixels / 512²), about 1.69 at 1024×1024, so about 5%
  of steps fall on the clean half (noise below 0.5). The baseline here
  samples timesteps uniformly (`linear`); `content_or_style: content`
  instead puts about 79% on the noisy half. To train on the recipe's
  timesteps, set `native_config.train.timestep_type: sigmoid`,
  `timestep_logit_mean` to mu for the training size, `timestep_logit_std:
  1`, and keep `content_or_style: balanced`, since `content` or `style`
  reweights the draw again. The trainer refuses the two values with any
  other `timestep_type`, with `linear_timesteps`, or off the flowmatch
  scheduler. No authored setting drops the input image together with the
  caption: the trainer encodes every sample's references.
  source: ideogram-oss/ideogram4.6 LoRA training example (lora_training README.md and train_lora.sh); diffusers DreamBooth trainer train_dreambooth_lora_ideogram4_6.py (sigma sampling, autocast note) and its `_resolution_aware_mu` (ideogram4_6 before_denoise.py); AI-Toolkit commit e49a068b with Kura patch 0003-sigmoid-timestep-logit-mean (custom_flowmatch_sampler.py `set_train_timesteps`, BaseSDTrainProcess.py timestep indices)
- The text encoder (Qwen3-VL-8B) reads only the caption, never the
  references, so a caption that should carry something from a reference
  has to describe it in words.
  source: AI-Toolkit commit e49a068b (ideogram46.py, pipeline46.py)

## Rendering

- Kura has no shipped workflow for Ideogram 4.6 yet. ComfyUI runs it natively
  from v0.48.0 (diffusion model, Qwen3-VL-8B text encoder, FLUX.2 VAE, euler
  with the Ideogram 4 scheduler at 12 steps and guidance 1), so a trained
  LoRA is tried with the user's own workflow, in their ComfyUI or on the
  ComfyUI v0.49.0 image Kura pins for RunPod.
  source: ComfyUI v0.48.0 release; Comfy-Org workflow template image_ideogram_4_6_image_edit
- Recorded: that image rendered one image edit with a Kura-trained AI-Toolkit
  LoRA (int8 ConvRot files, 1056×768, 12 steps) on local Docker (24 GB
  RTX 4090) and on RunPod (24 GB RTX A5000), with nearly identical pictures.
  source: smoke evidence 2026-12-22-comfyui-v0.49.0

## character

- no entry yet.

## style

- no entry yet.
