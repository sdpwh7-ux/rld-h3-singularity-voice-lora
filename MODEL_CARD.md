---
license: other
license_name: minimax-h3-community-license
license_link: https://huggingface.co/Comfy-Org/MiniMax-H3
base_model: DataifyResearch/Minimax-h3_Singularity_V3
base_model_relation: adapter
language:
  - zh
tags:
  - minimax-h3
  - lora
  - comfyui
  - image-to-video
  - audio-visual
  - speaker-conditioning
---

# RLD H3 Singularity Voice LoRA · rank 64

**RLD Research** · RLD TECHNOLOGIES LLC · [rldgo.com](https://rldgo.com) · [contact@rldgo.com](mailto:contact@rldgo.com)

The adapter conditions native audio in MiniMax-H3 video generation on one voice reference or two ordered references. It uses **Singularity V3 with the PI-4 adapter**. The released checkpoint is `step_0200`, with rank and alpha both 64. Its 108 projection pairs use BF16, with FP32 alpha values. The file is 322,082,472 bytes (307.16 MiB). It contains no base model.

[English report](docs/hf_blog_en.md) · [中文技术报告](docs/hf_blog_zh.md) · [Café comparisons](assets/demos/DEMO_MANIFEST.md) · [Measurements](assets/measurements.csv)

## Run a café prompt

Use [ComfyUI v0.50.0](https://github.com/Comfy-Org/ComfyUI/tree/v0.50.0) with [ComfyUI-piFlow at d36494a](https://github.com/Lakonik/ComfyUI-piFlow/tree/d36494a309254a44c175b558abc7cd0719e78082) and a working Spark attention backend. Install the node requirements, place these files under ComfyUI's `models` directory and restart the server. Only one diffusion base is needed at inference.

| Obtain from | Directory | File |
|---|---|---|
| [Singularity V3](https://huggingface.co/DataifyResearch/Minimax-h3_Singularity_V3) | `diffusion_models` | `Minimax-h3_Singularity_ref2va_v3_pruned_int8.safetensors` |
| [MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) | `text_encoders` | `qwen3vl_32b_minimax_h3_int8_convrot.safetensors` |
| Same | `vae` | `minimax_h3_video_vae_int8_convrot.safetensors` |
| Same | `vae` | `minimax_h3_audio_vae_fp32.safetensors` |
| [PI-4](https://huggingface.co/Lakonik/pi-H3) | `loras` | `pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors` |
| RLD Research model release | `loras` | `rld-h3-singularity-voice-lora-r64-s200.safetensors` |

Check the voice file against [the release manifest](HF_RELEASE_MANIFEST.json). SHA-256 must equal `ce85ffb5c16acfb3ba39a1b70ac5256d020e2a784365914edba8a39ebea2b9aa`.

**Connect `Load LakonLab Adapter` directly to `LoraLoaderModelOnly`, in that order.** PI-4 can replace earlier patches on 12 projections. With the voice adapter last, the training team's runtime check found all 108 targets. The included verifier checks the graph offline.

| API prompt | Steps | Strength | Frames at 24 fps | Reference files |
|---|---:|---:|---:|---|
| [Single](workflows/single.json) | 3 | 1.15 | 124 | `cafe-male.png`, `voice-1.wav` |
| [Dialogue](workflows/dual.json) | 4 | 1.00 | 158 | Above plus `cafe-female.png`, `voice-2.wav` |

Copy the [portraits](assets/demos/DEMO_MANIFEST.md) and your own authorized, clean speech samples into ComfyUI's `input` directory. Match each picture and voice to the same numbered subject in the prompt. To run without a voice reference, bypass the voice LoRA and remove the audio reference connections and corresponding prompt tags.

For a smoke test with the supplied media, use the two synthetic baseline clips as substitute voices. Run these commands in the repository and move the WAV files into the input directory. The study used different recordings, so expect different scores.

```sh
ffmpeg -i assets/demos/single-m-base.mp4 -vn -ac 1 -ar 24000 voice-1.wav
ffmpeg -i assets/demos/single-f-base.mp4 -vn -ac 1 -ar 24000 voice-2.wav
```

These are ComfyUI **API prompts**. Set `COMFY_URL` to the server origin and run from the repository root with Python 3.11+ and curl. This queues one job. Substitute `dual.json` for the dialogue.

```sh
python scripts/verify_workflow_order.py
python -c 'import json; print(json.dumps({"prompt": json.load(open("workflows/single.json"))}))' |
  curl --fail-with-body -H 'Content-Type: application/json' --data-binary @- "${COMFY_URL}/prompt"
```

The presets use Euler, Spark at 20% retention, video/audio shifts of 12/3, and final step scales of 1/3 and 1/2 respectively. Both output 704 × 1248. A single B200 run took 14.18 s for the single preset on the selection scene and 22.93 s for dialogue, with observed peaks of 56.97 and 57.40 GB. Cache state and scene vary. These figures establish neither a minimum memory requirement nor incremental LoRA latency.

## Training and evaluation data

RLD Research distilled video velocity from Singularity V3 and reference-conditioned audio velocity from [official H3](https://huggingface.co/Comfy-Org/MiniMax-H3) with PI-4 applied to both. For unconditioned examples the student follows Singularity on both channels. The second run used 360 training cache entries from 144 scenes, plus six development scenes. The training inventory lists 42 dry speech clips across 36 speaker labels, including 12 pilot files and 30 synthesized with edge-tts. The labels do not establish 36 independent human identities.

Evaluation used three training-held-out Mandarin reference recordings. A real female voice guided checkpoint and strength selection. Two additional voices appear alone and then together in a single café exchange. The no-reference control compares output against the first voice. Source recordings and teacher weights are excluded. All runs in the second evaluation used one seed, `20261231`. Scores use [CAM++](https://huggingface.co/funasr/campplus) embedding cosine.

| Case | Singularity | Step 200 | Official | Measure |
|---|---:|---:|---:|---|
| Selection voice, 1.15 | 0.1909 | 0.6498 | 0.6652 | Full clip |
| Café man, 1.00 | 0.6943 | 0.7704 | 0.7671 | Full clip |
| Café woman, 1.00 | 0.8189 | 0.8497 | 0.8498 | Full clip |
| Dialogue, 1.00 | +0.3364 | +0.3634 | +0.3554 | Matched minus crossed mean |

Both baselines use three steps. Dialogue with this adapter uses four. At three steps and 1.00 the margin was +0.3210. Without a reference, full-clip similarity was 0.0530 with the adapter and 0.0185 without it. One control cannot rule out identity leakage. Speaker similarity does not establish consent, intelligibility, lip synchronization or authenticity.

## Scope and terms

Use only with permission to synthesize each person's likeness and speech. Disclose generated media. Avoid impersonation, authentication, deceptive endorsements and decisions about identity. Overlapping speech, additional speakers, longer clips and other languages are untested. Inspect both visual drift and speaker assignment before distribution.

The weights are based on the **MiniMax-H3** architecture and are subject to the **MiniMax-H3 Community License**. Follow the original model terms and the separate Singularity V3 and PI-4 distribution terms. Obtain those components from their publishers. [MIT](LICENSE) covers this project's code and scripts only. This release confers no rights to third-party voices, likenesses or models.
