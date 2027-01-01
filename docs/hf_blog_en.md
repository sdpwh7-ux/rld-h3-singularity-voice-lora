# Where H3 lost the voice, and why we stopped at update 200

**RLD Research** · RLD TECHNOLOGIES LLC · [rldgo.com](https://rldgo.com) · [contact@rldgo.com](mailto:contact@rldgo.com)

[中文](hf_blog_zh.md) · [Model card](../MODEL_CARD.md) · [Measurements](../assets/measurements.csv) · [Café clips](../assets/demos/DEMO_MANIFEST.md)

At update 400 development loss improved while speaker similarity fell. On one external Mandarin recording, speaker cosine fell from 0.6079 to 0.4864 between updates 200 and 400. Both clips came from the same prompt, seed, sampler and LoRA strength.

We wanted to keep the window light and framing of Singularity V3 while using the native reference-audio slots of MiniMax-H3. Switching the whole base changed the image along with the voice. Our first experiment therefore asked how much of the official model we could put back before the picture changed.

## 1. A boundary in the weights

H3 puts audio and video tokens through a shared sequence of 50 transformer blocks. The two pruned INT8 checkpoints had 932 corresponding keys, no shape mismatches and 55 dtype differences. All 200 quantized linear maps shared the same ConvRot configuration. This let us swap a weight, its scale and its quantization descriptor together without another quantization pass.

For each block index we divided the L2 norm of the dequantized weight difference by the norm of the official weights. The ratio went from **0.019251 at index 24 to 0.038094 at 25**, a 1.98× jump. The source grouping pools token-refiner tensors with indices 0 and 1. That convention does not affect the boundary.

![Relative weight difference and three-step transplant scores](../assets/figures/fig1_layer_cliff_anatomy.png)

| Official components placed in Singularity | Full CAM++ at three steps |
|---|---:|
| None | 0.1485 |
| Token refiner and blocks 0–24 | 0.1961 |
| Token refiner and all block attention | 0.4801 |
| Token refiner and blocks 25–49 | 0.6851 |
| Entire official checkpoint | 0.6427 |

Both half-stack transplants used the official refiner. Changing which half accompanied it moved the score by 0.4890. The late swap also moved the illumination toward the official render. The attention result gave us a reason to include feed-forward layers. These interventions cannot assign a fixed percentage of speaker identity to an MLP, or isolate the refiner's independent effect. The transplant experiment had its own renders and baselines. We keep it separate from the later B200 scores.

## 2. The order of two patches

We adapted four matrices per block, `attn.qkv_proj`, `attn.out_proj`, `mlp.fc1` and `mlp.fc2`. Two token-refiner blocks plus 25 late blocks give **27 × 4 = 108** targets. The exported file contains 216 BF16 factors and 108 scalar alphas. Rank and alpha are both 64.

PI-4 uses replacement patches on the output projection and the two MLP matrices in blocks 46–49. Applying a replacement after an additive patch can remove that earlier update. Twelve trained targets are exposed to this ordering error. A successful filename lookup tells us little about which updates remain.

Training applied PI-4 to the frozen teachers and student before adding trainable factors. At inference the model output of `Load LakonLab Adapter` must feed `LoraLoaderModelOnly`. The runtime check found **108/108** matches and 108 patches still present. [The verifier](../scripts/verify_workflow_order.py) follows both sampling branches to catch a bypass. It cannot inspect a running model.

![Post-PI4 wiring, patch count and individual B200 runs](../assets/figures/fig4_post_pi4_wiring_and_overhead.png)

## 3. Two stages of velocity distillation

In a 96 GB pilot we trained rank 16 for 400 updates on 160 cached examples. Full speaker cosine reached 0.3680. We changed both capacity and data for the second stage, so the comparison cannot isolate rank.

On one NVIDIA B200 on Modal, we encoded 144 training scenes at 512 × 896 and 124 frames. There were 84 single speakers, 36 alternating pairs and 24 scenes without reference audio. Six development scenes covered those three conditions at three and four steps. The inventory counted 42 dry recordings under 36 speaker labels, with 12 pilot WAVs and 30 additional edge-tts clips. Several synthesized voices use variants of the same underlying voice. File-level separation alone cannot establish independent identities.

The first pass cached Singularity trajectories and velocity targets. The second evaluated official H3 at the same states for conditioned audio. In the equations below, V and A are mean squared errors on video and audio velocity. S denotes Singularity and O the official teacher. C is cosine distance between flattened student and teacher audio velocities.

```text
reference supplied     10 V(S) + 2.5 A(O) + 0.25 C(O)
reference absent       10 V(S) + 2.0 A(S)
```

The optimizer drew one of 360 shuffled cache entries per update. Multiple entries could share a scene. Peak learning rate was 0.00015 after a 40-update warmup. The 600-update run took 5,759.4 s and peaked at 186.14 GB. Only the student and its adapters are needed for generation.

## 4. Two ways of choosing a checkpoint

![Development MSE and external speaker cosine diverge](../assets/figures/fig2_step_ablation_and_loss.png)

| Update | Development audio MSE | External full | External active | SSIM vs base |
|---|---:|---:|---:|---:|
| 0 | 0.302960 | 0.1909 | 0.1799 | 1.0000 |
| 200 | 0.141993 | 0.6079 | 0.5640 | 0.5599 |
| 225, low rate | — | 0.5339 | 0.4958 | 0.5474 |
| 250, low rate | — | 0.4979 | 0.4807 | 0.6317 |
| 400 | 0.124633 | 0.4864 | 0.4500 | 0.6623 |
| 500 | 0.109906 | — | — | — |
| 600 | 0.113738 | 0.4597 | 0.4410 | 0.6207 |

The development column is one three-step synthetic single-speaker case. The external column uses a real female recording excluded from training. We examined it repeatedly when selecting the model, so it serves as a selection set. We have no external result at 500. The best **measured** checkpoint at strength 1.00 was `step_0200`, about 0.56 passes through the cache.

The low-rate branch restarted at 200, took 50 further updates on the remaining permutation and raised the video weight from 10 to 12. Its decline occurred before a full pass through the cache. Fitting the synthetic reference distribution is one explanation. Other possibilities include the changed loss weighting and a voice-specific response. A smaller velocity error does not guarantee a better decoded speaker embedding.

| Three steps at update 200 | CAM++ full | Active | SSIM | PSNR, dB |
|---|---:|---:|---:|---:|
| Strength 0.85 | 0.5462 | 0.5207 | 0.6241 | 16.88 |
| Strength 1.00 | 0.6079 | 0.5640 | 0.5599 | 16.00 |
| Strength 1.15 | 0.6498 | 0.6152 | 0.4826 | 15.05 |
| Official H3 | 0.6652 | 0.6365 | 0.1115 | 8.87 |

We chose 1.15 for the single preset. If matching the base frame matters more, 0.85 is a useful comparison. SSIM measures agreement with the original Singularity render, including differences in pose, movement and crop. It cannot certify realism.

## 5. Two more voices and one exchange

The [café comparisons](../assets/demos/DEMO_MANIFEST.md) use strength 1.00. Both speakers were held out of training. The exchange reuses these two references.

| Single speaker | Base full | Adapted full | Adapted active | Official full | Adapted SSIM |
|---|---:|---:|---:|---:|---:|
| Man | 0.6943 | 0.7704 | 0.7708 | 0.7671 | 0.7094 |
| Woman | 0.8189 | 0.8497 | 0.8574 | 0.8498 | 0.8900 |

![Full clip similarity and dialogue separation](../assets/figures/fig3_single_and_dual_speaker_campp.png)

For dialogue we searched for a 300 ms low-energy window with start times from 2.0 to under 4.5 seconds at 50 ms intervals. We split at the quietest window's center. In the four-step output that was 3.10 s. This assumes a single turn boundary. Each row below compares active speech in one turn to both active references.

| Turn | Reference 1 | Reference 2 |
|---|---:|---:|
| First, 2.67 s active | **0.7477** | 0.3937 |
| Second, 3.00 s active | 0.4318 | **0.8047** |

The diagonal mean was 0.7762. The crossed mean rounded to 0.4128. Subtracting the rounded means gives **+0.3634**.

| Configuration | Matched | Crossed | Margin | SSIM |
|---|---:|---:|---:|---:|
| Singularity, 3 | 0.7306 | 0.3942 | +0.3364 | 1.0000 |
| Official, 3 | 0.7899 | 0.4345 | +0.3554 | 0.2769 |
| LoRA, 3 at 1.00 | 0.7367 | 0.4157 | +0.3210 | 0.7387 |
| LoRA, 3 at 1.15 | 0.7542 | 0.4141 | +0.3401 | 0.6048 |
| LoRA, 4 at 1.00 | 0.7762 | 0.4128 | +0.3634 | 0.5802 |

The official model had the higher matched mean. The four-step adapter crossed less strongly to the other voice. Its margin exceeded the three-step base by 0.0270, but we lack a four-step baseline for this scene. The three-step comparison shows that raising both matched and crossed scores can reduce separation.

## 6. Checking for carryover

| No reference supplied | Full vs selection voice | Active | SSIM vs bypass | PSNR, dB |
|---|---:|---:|---:|---:|
| Bypass | 0.0185 | 0.0354 | 1.0000 | — |
| Step 200 at 1.00 | 0.0530 | 0.0325 | 0.6278 | 17.29 |

Reviewers reported no obvious transfer of that voice in this control. The full score rose by 0.0345 and the active score fell by 0.0029. Neither is zero. This control cannot detect leakage from every training identity. Bypass is the default recommendation without references.

## Measurement notes and v2

The second evaluation used ComfyUI v0.50.0, Spark, seed 20261231, 704 × 1248 at 24 fps, 124 frames for singles and 158 for dialogue. We decoded 16 kHz mono, computed 80-bin mean-centered filterbanks and compared normalized 192-dimensional [CAM++](https://huggingface.co/funasr/campplus) embeddings. Active scoring retains 30 ms frames above the greater of −35 dB and the 99th percentile frame level minus 30 dB. Fewer than ten retained frames trigger full audio. We sampled images at 4 fps, resized to 352 × 624, averaged luminance SSIM over 16 × 16 tiles and computed RGB PSNR. All measurements precede preview compression.

The [CSV](../assets/measurements.csv) includes 30 second-stage executions. `repeat` and `restart` mark repeated settings with different cache states. `step` counts training updates and `steps` counts sampling steps. Training loss rows average 20 consecutive updates ending at the listed index. Blank fields are unavailable or inapplicable.

A second study should separate selection speakers from a locked test set, use licensed human recordings from more speakers, and cross strength with step count over several seeds. We would include matched four-step controls, annotated interruptions and overlapping speech, then compare human judgments against the embedding margin. The present study measures short Mandarin turns. It leaves those questions open.
