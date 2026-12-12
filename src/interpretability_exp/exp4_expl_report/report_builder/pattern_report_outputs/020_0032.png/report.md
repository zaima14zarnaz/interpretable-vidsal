# Visual pattern report

Video 020 · 0032.png · frame position 32 · incomplete

![Selected frame and salient anchors](salient_anchors.png)

![Predicted saliency overlay on the original frame](predicted_saliency.png)

Blue = lower predicted saliency; red = higher predicted saliency. Colors are normalized within each frame.

CUDA error: out of memory
Search for `cudaErrorMemoryAllocation' in https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__TYPES.html for more information.
CUDA kernel errors might be asynchronously reported at some other API call, so the stacktrace below might be incorrect.
For debugging consider passing CUDA_LAUNCH_BLOCKING=1
Compile with `TORCH_USE_CUDA_DSA` to enable device-side assertions.


## Anchor 15425: cell (4, 5)

Video 020 · frame 32 (0032.png)

![Anchor](crops/anchor_15425.png)

### Visual prototype P160 · activation 0.55

Pending LLM inference.

| Match number | Node | Video / frame | Similarity |
| --- | --- | --- | --- |
| 1 | 316807 | 416 / 0096.png | 1.636 |
| 2 | 146620 | 184 / 0352.png | 1.606 |
| 3 | 320754 | 421 / 0480.png | 1.592 |
| 4 | 314214 | 411 / 0096.png | 1.578 |
| 5 | 197178 | 255 / 0672.png | 1.537 |

#### Measured low-level similarities

- 6 of 6 patches have high contrast (Anchor, Match 1, Match 2, Match 3, Match 4, Match 5); random groups reach this 0.1% of the time.
- 5 of 6 patches stand out from their surround (Anchor, Match 1, Match 3, Match 4, Match 5); random groups reach this 1.9% of the time.
- 5 of 6 patches are split into a light and a dark region (Anchor, Match 1, Match 2, Match 3, Match 4); random groups reach this 0.5% of the time.
- 6 of 6 patches are strongly textured (Anchor, Match 1, Match 2, Match 3, Match 4, Match 5); random groups reach this 0.1% of the time.
- 5 of 6 patches have a gently curved or angled, roughly diagonal (\) light/dark boundary, bright lower left and dark upper right (direction spread ±15°; Anchor, Match 1, Match 2, Match 3, Match 4); direction more consistent than in random groups, p < 0.001.

Beyond this, the patches are more alike than random patch groups (each p ≤ 0.024) in brightness, colour, fine edge direction, edge density (mostly many edges) and micro-texture.

### Visual prototype P7 · activation 0.39

Pending LLM inference.

| Match number | Node | Video / frame | Similarity |
| --- | --- | --- | --- |
| 1 | 381077 | 503 / 0288.png | 1.636 |
| 2 | 158116 | 201 / 0096.png | 1.538 |
| 3 | 1470 | 002 / 0672.png | 1.529 |
| 4 | 109051 | 137 / 0160.png | 1.463 |
| 5 | 208973 | 272 / 0224.png | 1.456 |

#### Measured low-level similarities


Beyond this, the patches are more alike than random patch groups (each p ≤ 0.002) in light/dark boundary direction.

### Visual prototype P349 · activation 0.06

Pending LLM inference.

| Match number | Node | Video / frame | Similarity |
| --- | --- | --- | --- |
| 1 | 410451 | 541 / 0480.png | 1.438 |
| 2 | 306667 | 402 / 0352.png | 1.435 |
| 3 | 262087 | 344 / 0224.png | 1.428 |
| 4 | 311166 | 407 / 0096.png | 1.403 |
| 5 | 298422 | 392 / 0032.png | 1.385 |

#### Measured low-level similarities

- 5 of 6 patches are predominantly brown (Anchor, Match 1, Match 3, Match 4, Match 5); random groups reach this <0.1% of the time.

Beyond this, the patches are more alike than random patch groups (each p ≤ 0.009) in brightness (mostly mid-lightness) and light/dark boundary direction.

### Temporal evidence

Selected temporal prototype 960 (candidates [622, 273, 960]; mean motion distance 0.2229248567142559).

Prototype motion: 0.624 ± 0.116 px/frame; direction Rightward (33.9% of moving mass); static mass 1.6%.

| Match | Node | Video / frame | Motion distance | Speed (px/frame) | Direction |
| --- | --- | --- | --- | --- | --- |
| 1 | 352004 | 463 / 0032.png | 0.1029 | 0.721 | Leftward |
| 2 | 451076 | 596 / 0352.png | 0.1077 | 0.708 | Leftward |
| 3 | 166750 | 213 / 0352.png | 0.1083 | 0.664 | Leftward |
| 4 | 394928 | 521 / 0224.png | 0.1097 | 0.670 | Leftward |
| 5 | 209651 | 273 / 0224.png | 0.1275 | 0.721 | Leftward |

### Explanation

**This patch stands out mainly because it matches visual pattern P7.**

| What the concept gate responds to | Share of the patch's score |
| --- | --- |
| Visual pattern P7 | 51% |
| Visual pattern P160 | 40% |
| Lower part of the frame | 6% |
| Everything else (includes 1% from temporal concepts) | 3% |

This figure explains what the model's concept gate (stage 4) highlights. Later stages of the model also shape the final saliency map.

#### Numbers behind the figure

**How the stage-4 gate is computed**

1. Score each concept: a concept scores higher when it stands out on its own (u), stands out in this scene (c), or matches the patch closely (a)

$$z_{ij} = \frac{u_{ij} + \lambda c_{ij}}{\tau} + \log a_{ij}$$

2. Compare across the frame: each source shares out a fixed total over all patches, so if one patch gains, the others lose (s is vis or tmp; the position prior is a learned map, the same for every video)

$$M_s(i) = \frac{\sum_j \exp(z_{ij})}{\sum_{p,k} \exp(z_{pk})}$$

3. Decide what to rely on: a small network reads the patch's concepts and how well they match (r) and weights the three sources; the weights add up to 1

$$(w_{\mathrm{vis}}, w_{\mathrm{tmp}}, w_{\mathrm{pos}}) = \mathrm{softmax}(\mathrm{MLP}(r_i))$$

4. Multiply and add up: HW is the number of patches, so a gate of 1.0 is the average patch (the M values in the tables already include it)

$$G_4(i) = HW\,(w_{\mathrm{vis}} M_{\mathrm{vis}} + w_{\mathrm{tmp}} M_{\mathrm{tmp}} + w_{\mathrm{pos}} M_{\mathrm{pos}})$$

**This patch in detail**

Stage-4 gate: 10.95× frame average → Activated visual concept saliency: 94% of the gate (w 0.82) → P7: 55% of M_vis → Above the frame average mostly through: unary score

Stage-4 gate rank 1 of 84; final saliency rank 1 of 84.

| | Visual concept | Temporal concept | Position |
| --- | --- | --- | --- |
| Source-derived saliency M | 12.50 (99th pct) | 3.06 (88th pct) | 4.08 (92th pct) |
| Contribution weight w | 0.82 | 0.03 | 0.15 |
| Significant (w > 1/3) | ☑ | ☐ | ☐ |
| w·M | 10.24 | 0.08 | 0.63 |
| Share of the gate | 94% | 1% | 6% |

Stage-4 gate = Σ w·M = 10.95× frame average.

#### Visual concept scoring sheet

| Concept | Activation a (decoder) | Unary score, percentile in this frame | Unary score across the dataset (mean ± std of its patches' frame percentiles) | Contextual score, percentile in this frame | Share of M_vis at this patch | Contribution to the gate (gate units) |
| --- | --- | --- | --- | --- | --- | --- |
| P7 | 0.39 | 100th pct | 100th pct ± 0 | 100th pct | 55% | 5.630 |
| P160 | 0.55 | 97th pct | 99th pct ± 1 | 97th pct | 43% | 4.384 |
| P349 | 0.06 | 94th pct | 98th pct ± 1 | 92th pct | 2% | 0.228 |
| **Total w·M** | | | | | M 12.50 × w 0.82 | **10.242** |

Explanation size: 2 of 7 gate terms cover 90% of this patch's gate.

## Anchor 15424: cell (4, 4)

Video 020 · frame 32 (0032.png)

![Anchor](crops/anchor_15424.png)

### Visual prototype P357 · activation 0.42

Pending LLM inference.

| Match number | Node | Video / frame | Similarity |
| --- | --- | --- | --- |
| 1 | 249691 | 325 / 0288.png | 1.418 |
| 2 | 63439 | 076 / 0288.png | 1.281 |
| 3 | 37410 | 047 / 0416.png | 1.197 |
| 4 | 380982 | 503 / 0224.png | 1.185 |
| 5 | 112999 | 142 / 0416.png | 1.151 |

#### Measured low-level similarities

- 4 of 6 patches are predominantly brown (Anchor, Match 2, Match 4, Match 5); random groups reach this 0.4% of the time.

Beyond this, the patches are more alike than random patch groups (each p ≤ 0.009) in brightness (mostly mid-lightness), contrast and light/dark boundary direction.

### Visual prototype P340 · activation 0.35

Pending LLM inference.

| Match number | Node | Video / frame | Similarity |
| --- | --- | --- | --- |
| 1 | 444808 | 588 / 0032.png | 1.443 |
| 2 | 405747 | 534 / 0608.png | 1.392 |
| 3 | 20696 | 027 / 0352.png | 1.388 |
| 4 | 17813 | 023 / 0352.png | 1.355 |
| 5 | 122263 | 153 / 0864.png | 1.329 |

#### Measured low-level similarities


Beyond this, the patches are more alike than random patch groups (each p ≤ 0.008) in brightness (mostly bright), colour (mostly grey) and light/dark boundary direction.

### Visual prototype P455 · activation 0.23

Pending LLM inference.

| Match number | Node | Video / frame | Similarity |
| --- | --- | --- | --- |
| 1 | 262184 | 344 / 0288.png | 1.330 |
| 2 | 20792 | 027 / 0416.png | 1.313 |
| 3 | 283604 | 373 / 0096.png | 1.283 |
| 4 | 82374 | 101 / 0032.png | 1.266 |
| 5 | 18053 | 023 / 0480.png | 1.248 |

#### Measured low-level similarities

- 5 of 6 patches are vivid in colour (Anchor, Match 1, Match 2, Match 3, Match 5); random groups reach this 1.5% of the time.

Beyond this, the patches are more alike than random patch groups (each p ≤ 0.015) in brightness (mostly mid-lightness), colour, fine edge direction, light/dark boundary direction, texture scale (mostly medium-grained) and texture directionality.

### Temporal evidence

Selected temporal prototype 169 (candidates [169, 351, 299]; mean motion distance 0.16491959512931684).

Prototype motion: 0.114 ± 0.031 px/frame; direction Rightward (39.4% of moving mass); static mass 18.7%.

| Match | Node | Video / frame | Motion distance | Speed (px/frame) | Direction |
| --- | --- | --- | --- | --- | --- |
| 1 | 277320 | 364 / 0032.png | 0.0881 | 0.118 | Rightward |
| 2 | 196444 | 255 / 0096.png | 0.1034 | 0.111 | Rightward |
| 3 | 2191 | 004 / 0032.png | 0.1089 | 0.134 | Rightward |
| 4 | 288428 | 379 / 0416.png | 0.1092 | 0.184 | Rightward |
| 5 | 432822 | 570 / 0288.png | 0.1125 | 0.176 | Rightward |

### Explanation

**The strongest single reason this patch stands out is that it matches visual pattern P340.**

| What the concept gate responds to | Share of the patch's score |
| --- | --- |
| Visual pattern P340 | 34% |
| Visual pattern P357 | 31% |
| Visual pattern P455 | 30% |
| Everything else (includes 5% from temporal concepts and position) | 5% |

Similar patch that ranks lower, cell (5, 5): It shows the same pattern but ranks lower. The biggest difference: its other visual patterns add less.

This figure explains what the model's concept gate (stage 4) highlights. Later stages of the model also shape the final saliency map.

#### Numbers behind the figure

**How the stage-4 gate is computed**

1. Score each concept: a concept scores higher when it stands out on its own (u), stands out in this scene (c), or matches the patch closely (a)

$$z_{ij} = \frac{u_{ij} + \lambda c_{ij}}{\tau} + \log a_{ij}$$

2. Compare across the frame: each source shares out a fixed total over all patches, so if one patch gains, the others lose (s is vis or tmp; the position prior is a learned map, the same for every video)

$$M_s(i) = \frac{\sum_j \exp(z_{ij})}{\sum_{p,k} \exp(z_{pk})}$$

3. Decide what to rely on: a small network reads the patch's concepts and how well they match (r) and weights the three sources; the weights add up to 1

$$(w_{\mathrm{vis}}, w_{\mathrm{tmp}}, w_{\mathrm{pos}}) = \mathrm{softmax}(\mathrm{MLP}(r_i))$$

4. Multiply and add up: HW is the number of patches, so a gate of 1.0 is the average patch (the M values in the tables already include it)

$$G_4(i) = HW\,(w_{\mathrm{vis}} M_{\mathrm{vis}} + w_{\mathrm{tmp}} M_{\mathrm{tmp}} + w_{\mathrm{pos}} M_{\mathrm{pos}})$$

**This patch in detail**

Stage-4 gate: 8.18× frame average → Activated visual concept saliency: 95% of the gate (w 0.75) → P340: 36% of M_vis → Above the frame average mostly through: unary score

Stage-4 gate rank 2 of 84; final saliency rank 2 of 84.

| | Visual concept | Temporal concept | Position |
| --- | --- | --- | --- |
| Source-derived saliency M | 10.34 (98th pct) | 0.29 (55th pct) | 2.18 (85th pct) |
| Contribution weight w | 0.75 | 0.06 | 0.19 |
| Significant (w > 1/3) | ☑ | ☐ | ☐ |
| w·M | 7.74 | 0.02 | 0.42 |
| Share of the gate | 95% | 0% | 5% |

Stage-4 gate = Σ w·M = 8.18× frame average.

#### Visual concept scoring sheet

| Concept | Activation a (decoder) | Unary score, percentile in this frame | Unary score across the dataset (mean ± std of its patches' frame percentiles) | Contextual score, percentile in this frame | Share of M_vis at this patch | Contribution to the gate (gate units) |
| --- | --- | --- | --- | --- | --- | --- |
| P340 | 0.35 | 97th pct | 99th pct ± 1 | 97th pct | 36% | 2.808 |
| P357 | 0.42 | 96th pct | 98th pct ± 1 | 96th pct | 33% | 2.516 |
| P455 | 0.23 | 99th pct | 99th pct ± 0 | 99th pct | 31% | 2.414 |
| **Total w·M** | | | | | M 10.34 × w 0.75 | **7.738** |

Explanation size: 3 of 7 gate terms cover 90% of this patch's gate.

## Anchor 15436: cell (5, 4)

Video 020 · frame 32 (0032.png)

![Anchor](crops/anchor_15436.png)

### Visual prototype P23 · activation 0.41

Pending LLM inference.

| Match number | Node | Video / frame | Similarity |
| --- | --- | --- | --- |
| 1 | 20454 | 027 / 0160.png | 1.412 |
| 2 | 430973 | 568 / 0672.png | 1.176 |
| 3 | 241217 | 316 / 0032.png | 1.175 |
| 4 | 160061 | 203 / 0352.png | 1.158 |
| 5 | 60018 | 072 / 0544.png | 1.153 |

#### Measured low-level similarities

- 5 of 6 patches are dark (Match 1, Match 2, Match 3, Match 4, Match 5); random groups reach this 1.7% of the time.
- 5 of 6 patches are unoriented in fine structure (Match 1, Match 2, Match 3, Match 4, Match 5); random groups reach this 1.0% of the time.
- 5 of 6 patches have isotropic texture (Match 1, Match 2, Match 3, Match 4, Match 5); random groups reach this 1.8% of the time.

Beyond this, the patches are more alike than random patch groups (each p ≤ 0.021) in colour (mostly black), contrast, fine edge direction, edge density (mostly many edges) and light/dark boundary direction.

### Visual prototype P177 · activation 0.33

Pending LLM inference.

| Match number | Node | Video / frame | Similarity |
| --- | --- | --- | --- |
| 1 | 21029 | 027 / 0608.png | 1.422 |
| 2 | 106220 | 132 / 0160.png | 1.372 |
| 3 | 413300 | 544 / 0672.png | 1.363 |
| 4 | 156860 | 199 / 0353.png | 1.309 |
| 5 | 349050 | 459 / 0096.png | 1.270 |

#### Measured low-level similarities


Beyond this, the patches are more alike than random patch groups (each p ≤ 0.005) in contrast, light/dark boundary direction and texture scale.

### Visual prototype P134 · activation 0.26

Pending LLM inference.

| Match number | Node | Video / frame | Similarity |
| --- | --- | --- | --- |
| 1 | 16169 | 021 / 0032.png | 1.416 |
| 2 | 319145 | 419 / 0160.png | 1.310 |
| 3 | 383264 | 506 / 0096.png | 1.309 |
| 4 | 417926 | 552 / 0224.png | 1.299 |
| 5 | 18245 | 023 / 0672.png | 1.291 |

#### Measured low-level similarities


Beyond this, the patches are more alike than random patch groups (each p ≤ 0.017) in brightness (mostly mid-lightness), colour, contrast, light/dark boundary direction, texture scale (mostly medium-grained) and micro-texture.

### Temporal evidence

Selected temporal prototype 999 (candidates [776, 999, 743]; mean motion distance 0.1689299347420539).

Prototype motion: 0.322 ± 0.056 px/frame; direction Downward (45.3% of moving mass); static mass 1.5%.

| Match | Node | Video / frame | Motion distance | Speed (px/frame) | Direction |
| --- | --- | --- | --- | --- | --- |
| 1 | 357858 | 471 / 0288.png | 0.0838 | 0.263 | Downward |
| 2 | 182382 | 236 / 0352.png | 0.0873 | 0.270 | Down-left |
| 3 | 297813 | 390 / 0800.png | 0.0981 | 0.249 | Downward |
| 4 | 29057 | 037 / 0416.png | 0.1004 | 0.274 | Downward |
| 5 | 386731 | 510 / 0736.png | 0.1056 | 0.268 | Downward |

### Explanation

**This patch stands out mainly because it matches visual pattern P23.**

| What the concept gate responds to | Share of the patch's score |
| --- | --- |
| Visual pattern P23 | 52% |
| Visual pattern P177 | 26% |
| Visual pattern P134 | 17% |
| Everything else (includes 5% from temporal concepts and position) | 5% |

Similar patch that ranks lower, cell (2, 7): It shows the same pattern but ranks lower. The biggest difference: it matches the pattern less closely.

This figure explains what the model's concept gate (stage 4) highlights. Later stages of the model also shape the final saliency map.

#### Numbers behind the figure

**How the stage-4 gate is computed**

1. Score each concept: a concept scores higher when it stands out on its own (u), stands out in this scene (c), or matches the patch closely (a)

$$z_{ij} = \frac{u_{ij} + \lambda c_{ij}}{\tau} + \log a_{ij}$$

2. Compare across the frame: each source shares out a fixed total over all patches, so if one patch gains, the others lose (s is vis or tmp; the position prior is a learned map, the same for every video)

$$M_s(i) = \frac{\sum_j \exp(z_{ij})}{\sum_{p,k} \exp(z_{pk})}$$

3. Decide what to rely on: a small network reads the patch's concepts and how well they match (r) and weights the three sources; the weights add up to 1

$$(w_{\mathrm{vis}}, w_{\mathrm{tmp}}, w_{\mathrm{pos}}) = \mathrm{softmax}(\mathrm{MLP}(r_i))$$

4. Multiply and add up: HW is the number of patches, so a gate of 1.0 is the average patch (the M values in the tables already include it)

$$G_4(i) = HW\,(w_{\mathrm{vis}} M_{\mathrm{vis}} + w_{\mathrm{tmp}} M_{\mathrm{tmp}} + w_{\mathrm{pos}} M_{\mathrm{pos}})$$

**This patch in detail**

Stage-4 gate: 6.13× frame average → Activated visual concept saliency: 95% of the gate (w 0.63) → P23: 55% of M_vis → Above the frame average mostly through: unary score

Stage-4 gate rank 3 of 84; final saliency rank 3 of 84.

| | Visual concept | Temporal concept | Position |
| --- | --- | --- | --- |
| Source-derived saliency M | 9.26 (97th pct) | 0.87 (65th pct) | 0.88 (71th pct) |
| Contribution weight w | 0.63 | 0.12 | 0.25 |
| Significant (w > 1/3) | ☑ | ☐ | ☐ |
| w·M | 5.81 | 0.11 | 0.22 |
| Share of the gate | 95% | 2% | 4% |

Stage-4 gate = Σ w·M = 6.13× frame average.

#### Visual concept scoring sheet

| Concept | Activation a (decoder) | Unary score, percentile in this frame | Unary score across the dataset (mean ± std of its patches' frame percentiles) | Contextual score, percentile in this frame | Share of M_vis at this patch | Contribution to the gate (gate units) |
| --- | --- | --- | --- | --- | --- | --- |
| P23 | 0.41 | 99th pct | 99th pct ± 1 | 99th pct | 55% | 3.197 |
| P177 | 0.33 | 96th pct | 98th pct ± 1 | 95th pct | 27% | 1.579 |
| P134 | 0.26 | 95th pct | 98th pct ± 1 | 95th pct | 18% | 1.030 |
| **Total w·M** | | | | | M 9.26 × w 0.63 | **5.806** |

Explanation size: 3 of 7 gate terms cover 90% of this patch's gate.
