# RLD H3 Singularity Voice LoRA

**RLD Research** · RLD TECHNOLOGIES LLC · [rldgo.com](https://rldgo.com) · [contact@rldgo.com](mailto:contact@rldgo.com)

**One Singularity V3 base can generate the picture and both sides of a spoken exchange.** This 307.16 MiB adapter steers reference-conditioned speech inside MiniMax-H3. It adds 108 low-rank updates after PI-4. No second diffusion checkpoint or voice conversion pass is needed at inference.

On the voice used to select the checkpoint, three-step CAM++ rose from **0.1909 to 0.6498**. On a two-turn café prompt, each turn matched its own reference more closely than the other one. The mean gap was **+0.3634**. The same adapter at three steps and strength 1.00 fell below the base on this measure.

[Technical report](docs/hf_blog_en.md) · [中文技术报告](docs/hf_blog_zh.md) · [Model card](MODEL_CARD.md) · [Measurements](assets/measurements.csv) · [Media and hashes](assets/demos/DEMO_MANIFEST.md)

## Listen to the same prompt

| Café study | Base | Step 200 | Full CAM++ or dialogue margin |
|---|---|---|---|
| Man | [Video](assets/demos/single-m-base.mp4) | [Video](assets/demos/single-m-lora.mp4) | 0.6943 → 0.7704 |
| Woman | [Video](assets/demos/single-f-base.mp4) | [Video](assets/demos/single-f-lora.mp4) | 0.8189 → 0.8497 |
| Two turns | [Video](assets/demos/dual-base.mp4) | [Video](assets/demos/dual-lora.mp4) | +0.3364 → +0.3634 |

All six previews use the same seed. Both café singles use three steps and adapter strength 1.00 when enabled. Dialogue compares a three-step base with the four-step preset. [CAM++](https://huggingface.co/funasr/campplus) measures embedding similarity. The dialogue margin subtracts the average score against the wrong voice from the average score against the correct voice. It is a within-clip difference.

![Three single-speaker comparisons and five dialogue settings](assets/figures/fig3_single_and_dual_speaker_campp.png)

## Run a café prompt

Use [ComfyUI v0.50.0](https://github.com/Comfy-Org/ComfyUI/tree/v0.50.0) with [ComfyUI-piFlow at d36494a](https://github.com/Lakonik/ComfyUI-piFlow/tree/d36494a309254a44c175b558abc7cd0719e78082) and a working Spark attention backend. Install the node requirements, place these files under ComfyUI's `models` directory and restart the server. Only one diffusion base is needed at inference.

| Obtain from | Directory | File |
|---|---|---|
| [Singularity V3](https://huggingface.co/DataifyResearch/Minimax-h3_Singularity_V3) | `diffusion_models` | `Minimax-h3_Singularity_ref2va_v3_pruned_int8.safetensors` |
| [MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) | `text_encoders` | `qwen3vl_32b_minimax_h3_int8_convrot.safetensors` |
| Same | `vae` | `minimax_h3_video_vae_int8_convrot.safetensors` |
| Same | `vae` | `minimax_h3_audio_vae_fp32.safetensors` |
| [PI-4](https://huggingface.co/Lakonik/pi-H3) | `loras` | `pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors` |
| [RLD Research on Hugging Face](https://huggingface.co/RLDResearch/rld-h3-singularity-voice-lora) · [Download LoRA](https://huggingface.co/RLDResearch/rld-h3-singularity-voice-lora/resolve/main/rld-h3-singularity-voice-lora-r64-s200.safetensors) | `loras` | `rld-h3-singularity-voice-lora-r64-s200.safetensors` |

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

## Why stop at 200 updates?

A rank-16 pilot scored 0.3680 on the selection voice. With rank 64, full-clip cosine at strength 1.00 fell from 0.6079 at 200 updates to 0.4864 at 400 and 0.4597 at 600. The development audio loss favored later checkpoints. Strength 1.15 improved the early checkpoint's score to 0.6498 but lowered frame SSIM against the base from 0.5599 to 0.4826.

The second training run used 42 training WAVs, including 30 edge-tts samples. RLD Research evaluated three held-out Mandarin voices, reusing two in the dialogue. The selection voice influenced tuning. No-reference similarity to that voice was 0.0530 with the adapter and 0.0185 with bypass. This small study cannot establish zero leakage or general performance. Use only authorized references and label synthetic media.

## Rebuild and check the release

Use Python 3.11+ in an environment outside this directory. The plots and tests need no GPU or model download.

```sh
python -m pip install -r requirements.txt
python scripts/generate_figures.py
python -m unittest discover -s tests -v
python scripts/audit_sanitize.py
```

The Git tree contains the prompts, measurements, figures and approved previews. The weight is distributed separately through the model repository. Maintainers can run `python scripts/audit_sanitize.py --require-hub` to check local Hub staging and verify the checkpoint digest and projection layout.

## License

[MIT](LICENSE) applies to the code and scripts. The LoRA weights are based on the **MiniMax-H3** architecture and subject to the **MiniMax-H3 Community License**. Follow the upstream terms for Singularity V3, MiniMax-H3 and the PI-4 adapter. The [model card](MODEL_CARD.md) covers provenance, limitations and intended use.
