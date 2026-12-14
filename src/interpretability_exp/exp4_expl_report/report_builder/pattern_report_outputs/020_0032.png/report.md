# Visual pattern report

Video 020 · 0032.png · frame position 32 · complete

![Selected frame and salient anchors](salient_anchors.png)

![Predicted saliency overlay on the original frame](predicted_saliency.png)

Blue = lower predicted saliency; red = higher predicted saliency. Colors are normalized within each frame.

## Anchor 30377: cell (4, 5)

Video 020 · frame 32 (0032.png)

![Anchor](crops/anchor_30377.png)

### Visual prototype P7 · activation 0.76

```json
{
  "Description of each patch": [
    {
      "Anchor": {
        "Semantic object or part (inside patch)": "Child's head (hair and forehead)",
        "Nearby objects (outside patch)": "Woman's face, red shirt, blue shirt"
      }
    },
    {
      "Match 1": {
        "Semantic object or part (inside patch)": "Person's head (hair and forehead)",
        "Nearby objects (outside patch)": "Stage lights, other performers"
      }
    },
    {
      "Match 2": {
        "Semantic object or part (inside patch)": "Finger (part of a hand)",
        "Nearby objects (outside patch)": "Penguin toy, hand with dark nail polish"
      }
    },
    {
      "Match 3": {
        "Semantic object or part (inside patch)": "Human torso (abdomen/side)",
        "Nearby objects (outside patch)": "Bikini top, beach background"
      }
    },
    {
      "Match 4": {
        "Semantic object or part (inside patch)": "Traffic light (red signal)",
        "Nearby objects (outside patch)": "Street, cars, trees"
      }
    },
    {
      "Match 5": {
        "Semantic object or part (inside patch)": "Woman's head (hair and forehead)",
        "Nearby objects (outside patch)": "Bald man's head, massage table"
      }
    }
  ],
  "Semantic similarity": "None",
  "Measured similarities used": [
    "5 of 6 patches have high contrast (Anchor, Match 1, Match 2, Match 4, Match 5); random groups reach this 1.8% of the time.",
    "5 of 6 patches are strongly textured (Anchor, Match 1, Match 2, Match 4, Match 5); random groups reach this 1.9% of the time.",
    "4 of 6 patches have a gently curved or angled, roughly diagonal (\\) light/dark boundary, bright lower left and dark upper right (direction spread ±5°; Anchor, Match 1, Match 2, Match 4); direction more consistent than in random groups, p < 0.001.",
    "Beyond this, the patches are more alike than random patch groups (each p ≤ 0.019) in brightness (mostly mid-lightness), colour, fine edge direction and texture directionality."
  ],
  "Visual pattern title": "High Contrast, Textured, Diagonal Boundary",
  "Description of the common visual pattern": "The majority of the patches (Anchor, Match 1, Match 2, Match 4, Match 5) share a visual pattern characterized by high contrast and strong texture. They also feature a specific lighting structure with a roughly diagonal light/dark boundary where the lower-left side is bright and the upper-right side is dark.",
  "Supporting patches": [
    "Anchor",
    "Match 1",
    "Match 2",
    "Match 4",
    "Match 5"
  ],
  "Non-supporting patches": [
    "Match 3"
  ]
}
```

| Match number | Node | Video / frame | Similarity |
| --- | --- | --- | --- |
| 1 | 276973 | 178 / 0256.png | 1.661 |
| 2 | 642554 | 433 / 0576.png | 1.650 |
| 3 | 13986 | 010 / 0512.png | 1.649 |
| 4 | 617359 | 416 / 0064.png | 1.649 |
| 5 | 394058 | 264 / 0288.png | 1.610 |

#### Measured low-level similarities

- 5 of 6 patches have high contrast (Anchor, Match 1, Match 2, Match 4, Match 5); random groups reach this 1.8% of the time.
- 5 of 6 patches are strongly textured (Anchor, Match 1, Match 2, Match 4, Match 5); random groups reach this 1.9% of the time.
- 4 of 6 patches have a gently curved or angled, roughly diagonal (\) light/dark boundary, bright lower left and dark upper right (direction spread ±5°; Anchor, Match 1, Match 2, Match 4); direction more consistent than in random groups, p < 0.001.

Beyond this, the patches are more alike than random patch groups (each p ≤ 0.019) in brightness (mostly mid-lightness), colour, fine edge direction and texture directionality.

Pattern (LLM): **High Contrast, Textured, Diagonal Boundary** — The majority of the patches (Anchor, Match 1, Match 2, Match 4, Match 5) share a visual pattern characterized by high contrast and strong texture. They also feature a specific lighting structure with a roughly diagonal light/dark boundary where the lower-left side is bright and the upper-right side is dark.

Semantic similarity (LLM): None

### Visual prototype P193 · activation 0.14

```json
{
  "Description of each patch": [
    {
      "Anchor": {
        "Semantic object or part (inside patch)": "Human hair (child's head)",
        "Nearby objects (outside patch)": "Woman's face, red shirt, child's blue shirt"
      }
    },
    {
      "Match 1": {
        "Semantic object or part (inside patch)": "Human skin (chin/mouth area)",
        "Nearby objects (outside patch)": "Man's face, blue shirt"
      }
    },
    {
      "Match 2": {
        "Semantic object or part (inside patch)": "Human skin (eye/cheek area)",
        "Nearby objects (outside patch)": "Man's face, hair, microphone, package"
      }
    },
    {
      "Match 3": {
        "Semantic object or part (inside patch)": "Human skin (hand/wrist area)",
        "Nearby objects (outside patch)": "Purple towel, white bed sheet, hands"
      }
    },
    {
      "Match 4": {
        "Semantic object or part (inside patch)": "Human skin (nose/cheek area)",
        "Nearby objects (outside patch)": "Man's face, plaid shirt, wall decorations"
      }
    },
    {
      "Match 5": {
        "Semantic object or part (inside patch)": "Human skin (face in crowd)",
        "Nearby objects (outside patch)": "Crowd, lights, night sky"
      }
    }
  ],
  "Semantic similarity": "Human skin",
  "Measured similarities used": [
    "5 of 6 patches are predominantly brown (Anchor, Match 1, Match 2, Match 3, Match 4); random groups reach this <0.1% of the time.",
    "Beyond this, the patches are more alike than random patch groups (each p ≤ 0.013) in brightness (mostly mid-lightness), light/dark boundary direction and micro-texture."
  ],
  "Visual pattern title": "Human Skin Texture",
  "Description of the common visual pattern": "The majority of the patches (5 out of 6) display human skin, characterized by a mid-lightness brown tone and specific micro-texture. The visual pattern is defined by the presence of skin surfaces, which share consistent brightness and texture statistics across the different body parts shown.",
  "Supporting patches": [
    "Anchor",
    "Match 1",
    "Match 2",
    "Match 3",
    "Match 4"
  ],
  "Non-supporting patches": [
    "Match 5"
  ]
}
```

| Match number | Node | Video / frame | Similarity |
| --- | --- | --- | --- |
| 1 | 611057 | 410 / 0032.png | 1.398 |
| 2 | 830188 | 563 / 0256.png | 1.298 |
| 3 | 593839 | 399 / 0352.png | 1.236 |
| 4 | 204665 | 130 / 0448.png | 1.215 |
| 5 | 516710 | 348 / 0512.png | 1.187 |

#### Measured low-level similarities

- 5 of 6 patches are predominantly brown (Anchor, Match 1, Match 2, Match 3, Match 4); random groups reach this <0.1% of the time.

Beyond this, the patches are more alike than random patch groups (each p ≤ 0.013) in brightness (mostly mid-lightness), light/dark boundary direction and micro-texture.

Pattern (LLM): **Human Skin Texture** — The majority of the patches (5 out of 6) display human skin, characterized by a mid-lightness brown tone and specific micro-texture. The visual pattern is defined by the presence of skin surfaces, which share consistent brightness and texture statistics across the different body parts shown.

Semantic similarity (LLM): Human skin

### Visual prototype P349 · activation 0.10

```json
{
  "Description of each patch": [
    {
      "Anchor": {
        "Semantic object or part (inside patch)": "Human hair (child's head)",
        "Nearby objects (outside patch)": "Woman's face, red shirt, child's blue shirt"
      }
    },
    {
      "Match 1": {
        "Semantic object or part (inside patch)": "Dog's nose/snout",
        "Nearby objects (outside patch)": "Dog's fur, white bowl, human hand"
      }
    },
    {
      "Match 2": {
        "Semantic object or part (inside patch)": "Fish body (carp)",
        "Nearby objects (outside patch)": "Man holding fish, water, grass"
      }
    },
    {
      "Match 3": {
        "Semantic object or part (inside patch)": "Helmet (child's headgear)",
        "Nearby objects (outside patch)": "Child's face, bicycle parts, other helmets"
      }
    },
    {
      "Match 4": {
        "Semantic object or part (inside patch)": "Rock formation (snowy mountain)",
        "Nearby objects (outside patch)": "Snow, sky, mountain slope"
      }
    },
    {
      "Match 5": {
        "Semantic object or part (inside patch)": "Rock face (climbing wall)",
        "Nearby objects (outside patch)": "Climber's helmet, climbing chain, vegetation"
      }
    }
  ],
  "Semantic similarity": "None",
  "Measured similarities used": [
    "Beyond this, the patches are more alike than random patch groups (each p ≤ 0.006) in brightness (mostly mid-lightness), colour and light/dark boundary direction."
  ],
  "Visual pattern title": "None",
  "Description of the common visual pattern": "None.",
  "Supporting patches": [],
  "Non-supporting patches": []
}
```

| Match number | Node | Video / frame | Similarity |
| --- | --- | --- | --- |
| 1 | 600569 | 403 / 1088.png | 1.487 |
| 2 | 612917 | 411 / 0320.png | 1.435 |
| 3 | 513283 | 345 / 0640.png | 1.407 |
| 4 | 774342 | 524 / 0320.png | 1.402 |
| 5 | 773490 | 523 / 1024.png | 1.339 |

#### Measured low-level similarities


Beyond this, the patches are more alike than random patch groups (each p ≤ 0.006) in brightness (mostly mid-lightness), colour and light/dark boundary direction.

Pattern (LLM): **None** — None.

Semantic similarity (LLM): None

### Temporal evidence

Selected temporal prototype 651 (candidates [327, 473, 651]; mean motion distance 0.2788741592658526).

Prototype motion: 0.850 ± 0.125 px/frame; direction Leftward (53.3% of moving mass); static mass 0.7%.

| Match | Node | Video / frame | Motion distance | Speed (px/frame) | Direction |
| --- | --- | --- | --- | --- | --- |
| 1 | 596041 | 401 / 0352.png | 0.0769 | 0.702 | Leftward |
| 2 | 84617 | 054 / 0128.png | 0.1028 | 0.648 | Leftward |
| 3 | 215240 | 140 / 0352.png | 0.1054 | 0.655 | Leftward |
| 4 | 385406 | 257 / 0064.png | 0.1304 | 0.657 | Leftward |
| 5 | 525406 | 354 / 0160.png | 0.1467 | 0.856 | Leftward |

### Explanation

**This patch stands out mainly because it looks like “High Contrast, Textured, Diagonal Boundary”, which stands out more here than it would alone.**

| What the concept gate responds to | Share of the patch's score |
| --- | --- |
| High Contrast, Textured, Diagonal Boundary (P7) | 79% |
| Human Skin Texture (P193) | 12% |
| Lower part of the frame | 5% |
| Everything else (includes 1% from temporal concepts) | 4% |

The rest of the scene makes this pattern stand out more in this patch.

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

Stage-4 gate: 15.01× frame average → Activated visual concept saliency: 94% of the gate (w 0.78) → P7: 84% of M_vis → Above the frame average mostly through: unary score

Stage-4 gate rank 1 of 84; final saliency rank 1 of 84.

| | Visual concept | Temporal concept | Position |
| --- | --- | --- | --- |
| Source-derived saliency M | 18.04 (99th pct) | 4.16 (95th pct) | 4.02 (92th pct) |
| Contribution weight w | 0.78 | 0.04 | 0.18 |
| Significant (w > 1/3) | ☑ | ☐ | ☐ |
| w·M | 14.14 | 0.17 | 0.71 |
| Share of the gate | 94% | 1% | 5% |

Stage-4 gate = Σ w·M = 15.01× frame average.

#### Visual concept scoring sheet

| Concept | Activation a (decoder) | Unary score, percentile in this frame | Unary score across the dataset (mean ± std of its patches' frame percentiles) | Contextual score, percentile in this frame | Share of M_vis at this patch | Contribution to the gate (gate units) |
| --- | --- | --- | --- | --- | --- | --- |
| P7 | 0.76 | 99th pct | 99th pct ± 0 | 100th pct | 84% | 11.942 |
| P193 | 0.14 | 99th pct | 100th pct ± 0 | 99th pct | 13% | 1.807 |
| P349 | 0.10 | 92th pct | 98th pct ± 1 | 94th pct | 3% | 0.390 |
| **Total w·M** | | | | | M 18.04 × w 0.78 | **14.139** |

Explanation size: 2 of 7 gate terms cover 90% of this patch's gate.

## Anchor 30389: cell (5, 5)

Video 020 · frame 32 (0032.png)

![Anchor](crops/anchor_30389.png)

### Visual prototype P354 · activation 0.49

```json
{
  "Description of each patch": [
    {
      "Anchor": {
        "Semantic object or part (inside patch)": "Human ear",
        "Nearby objects (outside patch)": "Child's head, blue shirt, red jacket"
      }
    },
    {
      "Match 1": {
        "Semantic object or part (inside patch)": "Human cheek/jawline",
        "Nearby objects (outside patch)": "Older man's face, red glasses, black cap"
      }
    },
    {
      "Match 2": {
        "Semantic object or part (inside patch)": "Human mouth/lips",
        "Nearby objects (outside patch)": "Woman's face, dark hair, light top"
      }
    },
    {
      "Match 3": {
        "Semantic object or part (inside patch)": "Human hands/arms",
        "Nearby objects (outside patch)": "Three men, water, inflatable raft"
      }
    },
    {
      "Match 4": {
        "Semantic object or part (inside patch)": "Wooden surface",
        "Nearby objects (outside patch)": "Yellow background, white object"
      }
    },
    {
      "Match 5": {
        "Semantic object or part (inside patch)": "Pink flower",
        "Nearby objects (outside patch)": "White plate, other flowers"
      }
    }
  ],
  "Semantic similarity": "None",
  "Measured similarities used": [
    "Beyond this, the patches are more alike than random patch groups (each p ≤ 0.002) in brightness (mostly mid-lightness), colour and light/dark boundary direction."
  ],
  "Visual pattern title": "None",
  "Description of the common visual pattern": "None.",
  "Supporting patches": [],
  "Non-supporting patches": []
}
```

| Match number | Node | Video / frame | Similarity |
| --- | --- | --- | --- |
| 1 | 442469 | 296 / 0768.png | 1.440 |
| 2 | 354604 | 236 / 0192.png | 1.399 |
| 3 | 426320 | 285 / 0704.png | 1.275 |
| 4 | 624834 | 421 / 0384.png | 1.267 |
| 5 | 564320 | 381 / 0256.png | 1.245 |

#### Measured low-level similarities


Beyond this, the patches are more alike than random patch groups (each p ≤ 0.002) in brightness (mostly mid-lightness), colour and light/dark boundary direction.

Pattern (LLM): **None** — None.

Semantic similarity (LLM): None

### Visual prototype P357 · activation 0.33

```json
{
  "Description of each patch": [
    {
      "Anchor": {
        "Semantic object or part (inside patch)": "Human cheek",
        "Nearby objects (outside patch)": "Child's face, blue shirt, red sweater"
      }
    },
    {
      "Match 1": {
        "Semantic object or part (inside patch)": "Human cheek",
        "Nearby objects (outside patch)": "Man's face, black shirt, woman's profile"
      }
    },
    {
      "Match 2": {
        "Semantic object or part (inside patch)": "Human cheek",
        "Nearby objects (outside patch)": "Woman's face, kitchen shelves, containers"
      }
    },
    {
      "Match 3": {
        "Semantic object or part (inside patch)": "Human cheek",
        "Nearby objects (outside patch)": "Man's face, grey hair, blue shirt"
      }
    },
    {
      "Match 4": {
        "Semantic object or part (inside patch)": "Bird's cheek/face",
        "Nearby objects (outside patch)": "Parrot's head, yellow feathers, cage"
      }
    },
    {
      "Match 5": {
        "Semantic object or part (inside patch)": "Human cheek",
        "Nearby objects (outside patch)": "Man's face, beard, yellow hat"
      }
    }
  ],
  "Semantic similarity": "Human cheek",
  "Measured similarities used": [
    "5 of 6 patches are vivid in colour",
    "5 of 6 patches are predominantly brown",
    "Patches are more alike than random patch groups in brightness, light/dark boundary direction, texture scale, texture directionality and micro-texture"
  ],
  "Visual pattern title": "Human Cheek Texture",
  "Description of the common visual pattern": "The majority of the patches (5 out of 6) depict the cheek of a human face. These regions share a common visual pattern characterized by mid-lightness brightness, coarse texture scale, and isotropic texture directionality.",
  "Supporting patches": [
    "Anchor",
    "Match 1",
    "Match 2",
    "Match 3",
    "Match 5"
  ],
  "Non-supporting patches": [
    "Match 4"
  ]
}
```

| Match number | Node | Video / frame | Similarity |
| --- | --- | --- | --- |
| 1 | 883552 | 599 / 0288.png | 1.526 |
| 2 | 383762 | 255 / 0576.png | 1.493 |
| 3 | 611044 | 410 / 0032.png | 1.455 |
| 4 | 370723 | 245 / 0512.png | 1.309 |
| 5 | 552741 | 373 / 0064.png | 1.287 |

#### Measured low-level similarities

- 5 of 6 patches are vivid in colour (Anchor, Match 1, Match 3, Match 4, Match 5); random groups reach this 1.8% of the time.
- 5 of 6 patches are predominantly brown (Anchor, Match 1, Match 3, Match 4, Match 5); random groups reach this <0.1% of the time.

Beyond this, the patches are more alike than random patch groups (each p ≤ 0.015) in brightness (mostly mid-lightness), light/dark boundary direction, texture scale (mostly coarse), texture directionality (mostly isotropic texture) and micro-texture.

Pattern (LLM): **Human Cheek Texture** — The majority of the patches (5 out of 6) depict the cheek of a human face. These regions share a common visual pattern characterized by mid-lightness brightness, coarse texture scale, and isotropic texture directionality.

Semantic similarity (LLM): Human cheek

### Visual prototype P438 · activation 0.18

```json
{
  "Description of each patch": [
    {
      "Anchor": {
        "Semantic object or part (inside patch)": "Human ear",
        "Nearby objects (outside patch)": "Child's head, red jacket, blue shirt"
      }
    },
    {
      "Match 1": {
        "Semantic object or part (inside patch)": "Human nose",
        "Nearby objects (outside patch)": "Child's face, dark clothing, wooden chair"
      }
    },
    {
      "Match 2": {
        "Semantic object or part (inside patch)": "Polar bear's head/neck",
        "Nearby objects (outside patch)": "Water, rocks"
      }
    },
    {
      "Match 3": {
        "Semantic object or part (inside patch)": "Dog's head/neck",
        "Nearby objects (outside patch)": "Grass, bushes"
      }
    },
    {
      "Match 4": {
        "Semantic object or part (inside patch)": "Lion's head/neck",
        "Nearby objects (outside patch)": "Dirt, dry vegetation"
      }
    },
    {
      "Match 5": {
        "Semantic object or part (inside patch)": "Blue plastic block",
        "Nearby objects (outside patch)": "Yellow and green blocks, child's hands"
      }
    }
  ],
  "Semantic similarity": "None",
  "Measured similarities used": [],
  "Visual pattern title": "None",
  "Description of the common visual pattern": "No visual pattern is shared by strictly more than half of the images.",
  "Supporting patches": [],
  "Non-supporting patches": []
}
```

| Match number | Node | Video / frame | Similarity |
| --- | --- | --- | --- |
| 1 | 220352 | 143 / 0160.png | 1.084 |
| 2 | 808865 | 547 / 0480.png | 1.015 |
| 3 | 97746 | 061 / 0320.png | 0.994 |
| 4 | 258521 | 167 / 0032.png | 0.982 |
| 5 | 304011 | 198 / 0832.png | 0.963 |

#### Measured low-level similarities

None beyond chance.

Pattern (LLM): **None** — No visual pattern is shared by strictly more than half of the images.

Semantic similarity (LLM): None

### Temporal evidence

Selected temporal prototype 644 (candidates [644, 595, 519]; mean motion distance 0.18633468503796302).

Prototype motion: 0.168 ± 0.043 px/frame; direction Rightward (48.2% of moving mass); static mass 10.2%.

| Match | Node | Video / frame | Motion distance | Speed (px/frame) | Direction |
| --- | --- | --- | --- | --- | --- |
| 1 | 348525 | 231 / 0160.png | 0.0820 | 0.128 | Rightward |
| 2 | 679315 | 458 / 0128.png | 0.0923 | 0.125 | Rightward |
| 3 | 579443 | 390 / 0384.png | 0.0937 | 0.139 | Rightward |
| 4 | 468557 | 314 / 0448.png | 0.0957 | 0.142 | Rightward |
| 5 | 268427 | 173 / 0160.png | 0.0982 | 0.151 | Rightward |

### Explanation

**Of the reasons that can be described for this patch, the strongest is that it looks like “Human Cheek Texture”, which stands out about as much here as it would alone.**

| What the concept gate responds to | Share of the patch's score |
| --- | --- |
| Human Cheek Texture (P357) | 15% |
| Lower part of the frame | 4% |
| Movement to the right (T644) | 0% |
| Everything else (includes 81% from other visual and temporal concepts) | 81% |

The rest of the scene barely changes how much this pattern stands out in this patch.

Similar patch that ranks lower, cell (4, 8): It shows the same pattern but ranks lower. The biggest difference: its other visual patterns add less.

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

Stage-4 gate: 9.39× frame average → Activated visual concept saliency: 95% of the gate (w 0.68) → P354: 75% of M_vis → Above the frame average mostly through: unary score

Stage-4 gate rank 2 of 84; final saliency rank 2 of 84.

| | Visual concept | Temporal concept | Position |
| --- | --- | --- | --- |
| Source-derived saliency M | 13.18 (98th pct) | 1.25 (70th pct) | 1.48 (79th pct) |
| Contribution weight w | 0.68 | 0.09 | 0.23 |
| Significant (w > 1/3) | ☑ | ☐ | ☐ |
| w·M | 8.94 | 0.11 | 0.34 |
| Share of the gate | 95% | 1% | 4% |

Stage-4 gate = Σ w·M = 9.39× frame average.

#### Visual concept scoring sheet

| Concept | Activation a (decoder) | Unary score, percentile in this frame | Unary score across the dataset (mean ± std of its patches' frame percentiles) | Contextual score, percentile in this frame | Share of M_vis at this patch | Contribution to the gate (gate units) |
| --- | --- | --- | --- | --- | --- | --- |
| P354 | 0.49 | 100th pct | 100th pct ± 0 | 99th pct | 75% | 6.709 |
| P357 | 0.33 | 95th pct | 98th pct ± 1 | 94th pct | 16% | 1.433 |
| P438 | 0.18 | 96th pct | 99th pct ± 1 | 92th pct | 9% | 0.796 |
| **Total w·M** | | | | | M 13.18 × w 0.68 | **8.937** |

Explanation size: 3 of 7 gate terms cover 90% of this patch's gate.

## Anchor 30378: cell (4, 6)

Video 020 · frame 32 (0032.png)

![Anchor](crops/anchor_30378.png)

### Visual prototype P330 · activation 0.46

```json
{
  "Description of each patch": [
    {
      "Anchor": {
        "Semantic object or part (inside patch)": "A cartoon character (a girl with a bow) printed on a red t-shirt.",
        "Nearby objects (outside patch)": "A child's head, a clown, and the rest of the t-shirt design."
      }
    },
    {
      "Match 1": {
        "Semantic object or part (inside patch)": "A piece of purple cabbage (vegetable).",
        "Nearby objects (outside patch)": "A wooden table surface."
      }
    },
    {
      "Match 2": {
        "Semantic object or part (inside patch)": "A person's face (specifically the mouth and chin area).",
        "Nearby objects (outside patch)": "A booth seat, a table, and another person's shoulder."
      }
    },
    {
      "Match 3": {
        "Semantic object or part (inside patch)": "A person's hand holding a marker.",
        "Nearby objects (outside patch)": "A chalkboard with writing, a calendar, and the back of a student's head."
      }
    },
    {
      "Match 4": {
        "Semantic object or part (inside patch)": "A person's head wearing a camouflage hat.",
        "Nearby objects (outside patch)": "Green foliage, another person's arm, and a green container."
      }
    },
    {
      "Match 5": {
        "Semantic object or part (inside patch)": "A burning log (firewood).",
        "Nearby objects (outside patch)": "Flames and embers."
      }
    }
  ],
  "Semantic similarity": "None.",
  "Measured similarities used": [
    "The patches are more alike than random patch groups in brightness (mostly dark) and light/dark boundary direction."
  ],
  "Visual pattern title": "Dark Foreground Subject",
  "Description of the common visual pattern": "The patches predominantly feature a dark-colored subject (such as a person, vegetable, or log) positioned in the foreground against a lighter or distinct background. The visual pattern is characterized by a strong contrast where the subject is darker than its surroundings, with a light/dark boundary that is generally horizontal or follows the object's contour.",
  "Supporting patches": [
    "Anchor",
    "Match 1",
    "Match 2",
    "Match 3",
    "Match 4",
    "Match 5"
  ],
  "Non-supporting patches": []
}
```

| Match number | Node | Video / frame | Similarity |
| --- | --- | --- | --- |
| 1 | 232237 | 150 / 0352.png | 1.454 |
| 2 | 877745 | 596 / 0192.png | 1.451 |
| 3 | 304301 | 199 / 0033.png | 1.420 |
| 4 | 612209 | 411 / 0064.png | 1.403 |
| 5 | 283901 | 183 / 0224.png | 1.384 |

#### Measured low-level similarities


Beyond this, the patches are more alike than random patch groups (each p ≤ 0.002) in brightness (mostly dark) and light/dark boundary direction.

Pattern (LLM): **Dark Foreground Subject** — The patches predominantly feature a dark-colored subject (such as a person, vegetable, or log) positioned in the foreground against a lighter or distinct background. The visual pattern is characterized by a strong contrast where the subject is darker than its surroundings, with a light/dark boundary that is generally horizontal or follows the object's contour.

Semantic similarity (LLM): None.

### Visual prototype P23 · activation 0.35

```json
{
  "Description of each patch": [
    {
      "Anchor": {
        "Semantic object or part (inside patch)": "A cartoon character (a girl with a bow) printed on a red t-shirt.",
        "Nearby objects (outside patch)": "A young boy in a blue shirt, a person in a clown costume, and the rest of the red t-shirt."
      }
    },
    {
      "Match 1": {
        "Semantic object or part (inside patch)": "A blurry, dark, indistinct shape (likely a hand or object in motion).",
        "Nearby objects (outside patch)": "A dark sleeve and a light-colored, textured surface (possibly a rug or carpet)."
      }
    },
    {
      "Match 2": {
        "Semantic object or part (inside patch)": "The head and shoulders of a person wearing a dark coat and a white scarf.",
        "Nearby objects (outside patch)": "Two children in the foreground, a rural road, and a house in the background."
      }
    },
    {
      "Match 3": {
        "Semantic object or part (inside patch)": "The head and shoulders of a person in a crowd.",
        "Nearby objects (outside patch)": "Other people in a crowd, trees, and a tent-like structure in the background."
      }
    },
    {
      "Match 4": {
        "Semantic object or part (inside patch)": "The head and shoulders of a person wearing a black cap and jacket.",
        "Nearby objects (outside patch)": "Other people standing nearby, a palm tree, and a building in the background."
      }
    },
    {
      "Match 5": {
        "Semantic object or part (inside patch)": "The head and shoulders of a person wearing sunglasses in a crowd.",
        "Nearby objects (outside patch)": "Other people in a crowd, a car, and a bright outdoor background."
      }
    }
  ],
  "Semantic similarity": "None.",
  "Measured similarities used": [
    "The patches are more alike than random patch groups in brightness (mostly dark), colour (mostly black) and light/dark boundary direction."
  ],
  "Visual pattern title": "Dark Human Silhouettes",
  "Description of the common visual pattern": "The majority of the patches (Match 2, Match 3, Match 4, Match 5) feature the head and shoulders of a person, typically wearing dark clothing, set against a brighter background. This aligns with the measured similarities of being mostly dark in color and having consistent light/dark boundary directions.",
  "Supporting patches": [
    "Match 2",
    "Match 3",
    "Match 4",
    "Match 5"
  ],
  "Non-supporting patches": [
    "Anchor",
    "Match 1"
  ]
}
```

| Match number | Node | Video / frame | Similarity |
| --- | --- | --- | --- |
| 1 | 261535 | 169 / 0256.png | 1.437 |
| 2 | 810113 | 548 / 0416.png | 1.420 |
| 3 | 351582 | 233 / 0512.png | 1.414 |
| 4 | 307394 | 200 / 0576.png | 1.396 |
| 5 | 110333 | 068 / 0352.png | 1.376 |

#### Measured low-level similarities


Beyond this, the patches are more alike than random patch groups (each p ≤ 0.007) in brightness (mostly dark), colour (mostly black) and light/dark boundary direction.

Pattern (LLM): **Dark Human Silhouettes** — The majority of the patches (Match 2, Match 3, Match 4, Match 5) feature the head and shoulders of a person, typically wearing dark clothing, set against a brighter background. This aligns with the measured similarities of being mostly dark in color and having consistent light/dark boundary directions.

Semantic similarity (LLM): None.

### Visual prototype P308 · activation 0.20

```json
{
  "Description of each patch": [
    {
      "Anchor": {
        "Semantic object or part (inside patch)": "A cartoon graphic of a dog's head",
        "Nearby objects (outside patch)": "A red t-shirt with cartoon characters, a young boy in a blue shirt, and a clown."
      }
    },
    {
      "Match 1": {
        "Semantic object or part (inside patch)": "A black long-sleeved shirt",
        "Nearby objects (outside patch)": "A man standing against a light-colored wall."
      }
    },
    {
      "Match 2": {
        "Semantic object or part (inside patch)": "A dark suit jacket",
        "Nearby objects (outside patch)": "A crowd of people in a dimly lit room."
      }
    },
    {
      "Match 3": {
        "Semantic object or part (inside patch)": "A dark jacket",
        "Nearby objects (outside patch)": "A crowd of people outdoors, some holding umbrellas."
      }
    },
    {
      "Match 4": {
        "Semantic object or part (inside patch)": "A black suit jacket",
        "Nearby objects (outside patch)": "A man with white hair and sunglasses, and a woman in a striped dress."
      }
    },
    {
      "Match 5": {
        "Semantic object or part (inside patch)": "A dark suit jacket",
        "Nearby objects (outside patch)": "A dark, crowded indoor scene, possibly a boxing ring or stage."
      }
    }
  ],
  "Semantic similarity": "None",
  "Measured similarities used": [
    "5 of 6 patches are dark (Match 1, Match 2, Match 3, Match 4, Match 5).",
    "5 of 6 patches have isotropic texture (Anchor, Match 2, Match 3, Match 4, Match 5).",
    "5 of 6 patches are predominantly black (Match 1, Match 2, Match 3, Match 4, Match 5).",
    "Patches are more alike than random patch groups in fine edge direction and light/dark boundary direction."
  ],
  "Visual pattern title": "Dark, Isotropic Textures",
  "Description of the common visual pattern": "The majority of the patches (5 out of 6) are predominantly black and exhibit isotropic texture, meaning they lack strong directional features. This creates a visual pattern of dark, uniform areas that are distinct from the Anchor patch, which contains a colorful, patterned graphic.",
  "Supporting patches": [
    "Match 1",
    "Match 2",
    "Match 3",
    "Match 4",
    "Match 5"
  ],
  "Non-supporting patches": [
    "Anchor"
  ]
}
```

| Match number | Node | Video / frame | Similarity |
| --- | --- | --- | --- |
| 1 | 335948 | 221 / 0256.png | 1.471 |
| 2 | 838041 | 568 / 0288.png | 1.418 |
| 3 | 753534 | 510 / 0864.png | 1.370 |
| 4 | 117797 | 073 / 0480.png | 1.364 |
| 5 | 490099 | 328 / 0256.png | 1.304 |

#### Measured low-level similarities

- 5 of 6 patches are dark (Match 1, Match 2, Match 3, Match 4, Match 5); random groups reach this 1.8% of the time.
- 5 of 6 patches have isotropic texture (Anchor, Match 2, Match 3, Match 4, Match 5); random groups reach this 1.6% of the time.
- 5 of 6 patches are predominantly black (Match 1, Match 2, Match 3, Match 4, Match 5); random groups reach this 1.6% of the time.

Beyond this, the patches are more alike than random patch groups (each p ≤ 0.022) in fine edge direction and light/dark boundary direction.

Pattern (LLM): **Dark, Isotropic Textures** — The majority of the patches (5 out of 6) are predominantly black and exhibit isotropic texture, meaning they lack strong directional features. This creates a visual pattern of dark, uniform areas that are distinct from the Anchor patch, which contains a colorful, patterned graphic.

Semantic similarity (LLM): None

### Temporal evidence

Selected temporal prototype 99 (candidates [99, 814, 197]; mean motion distance 0.0952072969767382).

Prototype motion: 2.033 ± 0.532 px/frame; direction Leftward (96.9% of moving mass); static mass 0.1%.

| Match | Node | Video / frame | Motion distance | Speed (px/frame) | Direction |
| --- | --- | --- | --- | --- | --- |
| 1 | 80215 | 051 / 0384.png | 0.0244 | 1.676 | Leftward |
| 2 | 329312 | 216 / 0448.png | 0.0403 | 1.685 | Leftward |
| 3 | 795328 | 539 / 0032.png | 0.0441 | 1.667 | Leftward |
| 4 | 240444 | 154 / 1088.png | 0.0441 | 1.681 | Leftward |
| 5 | 132512 | 082 / 0032.png | 0.0455 | 1.665 | Leftward |

### Explanation

**Of the reasons that can be described, the strongest the concept gate gives for this patch is that it looks like “Dark Foreground Subject”, which stands out less here than it would alone.**

Concepts explain only part of this patch. The concept gate does not rank it among the frame's top 3, so later stages of the model raised it.

| What the concept gate responds to | Share of the patch's score |
| --- | --- |
| Dark Foreground Subject (P330) | 23% |
| Lower part of the frame | 21% |
| Movement to the left (T99) | 0% |
| Everything else (includes 56% from other visual and temporal concepts) | 56% |

The rest of the scene makes this pattern stand out less in this patch.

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

Stage-4 gate: 3.48× frame average → Activated visual concept saliency: 78% of the gate (w 0.78) → P23: 64% of M_vis → Above the frame average mostly through: unary score

Stage-4 gate rank 9 of 84; final saliency rank 3 of 84; not among the stage-4 top 3 (final rank set after stage 4).

| | Visual concept | Temporal concept | Position |
| --- | --- | --- | --- |
| Source-derived saliency M | 3.47 (90th pct) | 1.02 (66th pct) | 4.11 (94th pct) |
| Contribution weight w | 0.78 | 0.04 | 0.18 |
| Significant (w > 1/3) | ☑ | ☐ | ☐ |
| w·M | 2.71 | 0.04 | 0.73 |
| Share of the gate | 78% | 1% | 21% |

Stage-4 gate = Σ w·M = 3.48× frame average.

#### Visual concept scoring sheet

| Concept | Activation a (decoder) | Unary score, percentile in this frame | Unary score across the dataset (mean ± std of its patches' frame percentiles) | Contextual score, percentile in this frame | Share of M_vis at this patch | Contribution to the gate (gate units) |
| --- | --- | --- | --- | --- | --- | --- |
| P23 | 0.35 | 93th pct | 98th pct ± 1 | 96th pct | 64% | 1.744 |
| P330 | 0.46 | 89th pct | 95th pct ± 2 | 88th pct | 30% | 0.804 |
| P308 | 0.20 | 84th pct | 92th pct ± 3 | 81th pct | 6% | 0.156 |
| **Total w·M** | | | | | M 3.47 × w 0.78 | **2.705** |

*Patches with a higher M_vis that the model ranks below this patch*

| Cell | w_vis | w_tmp | w_pos | M_vis | M_tmp | M_pos | Gate | Reason |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| (4, 3) | 0.65 | 0.10 | 0.25 | 6.86 | 3.38 | 1.07 | 5.08 | Ranked above this patch at stage 4, but lowered by the stage-3 refinement, which is not concept-based. |
| (5, 4) | 0.62 | 0.12 | 0.26 | 5.91 | 1.56 | 0.86 | 4.09 | Ranked above this patch at stage 4, but lowered by the stage-3 refinement, which is not concept-based. |
| (1, 6) | 0.74 | 0.06 | 0.20 | 5.57 | 6.03 | 2.27 | 4.92 | Ranked above this patch at stage 4, but lowered by the stage-3 refinement, which is not concept-based. |
| (3, 3) | 0.70 | 0.08 | 0.22 | 4.87 | 1.62 | 1.64 | 3.91 | Ranked above this patch at stage 4, but lowered by later decoder stages (not concept-based). |
| (1, 7) | 0.69 | 0.08 | 0.23 | 4.73 | 1.50 | 1.39 | 3.70 | Ranked above this patch at stage 4, but lowered by later decoder stages (not concept-based). |
| (4, 4) | 0.72 | 0.07 | 0.21 | 4.45 | 0.24 | 2.16 | 3.69 | Ranked above this patch at stage 4, but lowered by the stage-3 refinement, which is not concept-based. |

Explanation size: 3 of 7 gate terms cover 90% of this patch's gate.
