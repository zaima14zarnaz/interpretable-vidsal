# Visual pattern report

Video 020 · 0032.png · frame position 32 · complete

![Selected frame and salient anchors](salient_anchors.png)

![Predicted saliency overlay on the original frame](predicted_saliency.png)

Blue = lower predicted saliency; red = higher predicted saliency. Colors are normalized within each frame.

## Anchor 61714: cell (9, 10)

Video 020 · frame 32 (0032.png)

![Anchor](crops/anchor_61714.png)

### Visual prototype P105 · activation 0.44

```json
{
  "Description of each patch": [
    {
      "Anchor": {
        "Semantic object or part (inside patch)": "Human eye",
        "Nearby objects (outside patch)": "Child's face, hair, blue shirt"
      }
    },
    {
      "Match 1": {
        "Semantic object or part (inside patch)": "Human eye",
        "Nearby objects (outside patch)": "Child's face, purple patterned shirt, sidewalk"
      }
    },
    {
      "Match 2": {
        "Semantic object or part (inside patch)": "Corner of a wooden structure",
        "Nearby objects (outside patch)": "Legs, floor, wooden frame"
      }
    },
    {
      "Match 3": {
        "Semantic object or part (inside patch)": "Fried egg (yolk and white)",
        "Nearby objects (outside patch)": "Hand, frying pan, food"
      }
    },
    {
      "Match 4": {
        "Semantic object or part (inside patch)": "Human eye",
        "Nearby objects (outside patch)": "Woman's face, hair, background signage"
      }
    },
    {
      "Match 5": {
        "Semantic object or part (inside patch)": "Human eye",
        "Nearby objects (outside patch)": "Older man's face, bow tie, suit"
      }
    }
  ],
  "Semantic similarity": "Human eye",
  "Measured similarities used": [],
  "Visual pattern title": "Human Eye",
  "Description of the common visual pattern": "The majority of the patches (Anchor, Match 1, Match 4, and Match 5) strictly feature a human eye as the central subject within the red rectangle. These patches share the semantic category of a specific facial feature.",
  "Supporting patches": [
    "Anchor",
    "Match 1",
    "Match 4",
    "Match 5"
  ],
  "Non-supporting patches": [
    "Match 2",
    "Match 3"
  ]
}
```

| Match number | Node | Video / frame | Similarity |
| --- | --- | --- | --- |
| 1 | 1662323 | 548 / 0096.png | 1.947 |
| 2 | 343984 | 105 / 0224.png | 1.875 |
| 3 | 1303262 | 428 / 0608.png | 1.774 |
| 4 | 1106507 | 363 / 0288.png | 1.749 |
| 5 | 656653 | 210 / 0480.png | 1.723 |

#### Measured low-level similarities

None beyond chance.

Pattern (LLM): **Human Eye** — The majority of the patches (Anchor, Match 1, Match 4, and Match 5) strictly feature a human eye as the central subject within the red rectangle. These patches share the semantic category of a specific facial feature.

Semantic similarity (LLM): Human eye

### Visual prototype P54 · activation 0.30

```json
{
  "Description of each patch": [
    {
      "Anchor": {
        "Semantic object or part (inside patch)": "Human eye",
        "Nearby objects (outside patch)": "Child's face, red shirt"
      }
    },
    {
      "Match 1": {
        "Semantic object or part (inside patch)": "Human eye",
        "Nearby objects (outside patch)": "Older man's face, bow and arrow"
      }
    },
    {
      "Match 2": {
        "Semantic object or part (inside patch)": "Human mouth",
        "Nearby objects (outside patch)": "Child's face, blue shirt"
      }
    },
    {
      "Match 3": {
        "Semantic object or part (inside patch)": "Human mouth",
        "Nearby objects (outside patch)": "Man's face, flowers"
      }
    },
    {
      "Match 4": {
        "Semantic object or part (inside patch)": "Human mouth",
        "Nearby objects (outside patch)": "Man's face, black sweater"
      }
    },
    {
      "Match 5": {
        "Semantic object or part (inside patch)": "Human mouth",
        "Nearby objects (outside patch)": "Man's face, black t-shirt"
      }
    }
  ],
  "Semantic similarity": "None",
  "Measured similarities used": [
    "Beyond this, the patches are more alike than random patch groups (each p ≤ 0.001) in light/dark boundary direction."
  ],
  "Visual pattern title": "None",
  "Description of the common visual pattern": "None",
  "Supporting patches": [],
  "Non-supporting patches": []
}
```

| Match number | Node | Video / frame | Similarity |
| --- | --- | --- | --- |
| 1 | 1809754 | 597 / 0928.png | 2.034 |
| 2 | 666421 | 213 / 0224.png | 1.862 |
| 3 | 659652 | 211 / 0544.png | 1.787 |
| 4 | 626701 | 199 / 0225.png | 1.779 |
| 5 | 1388147 | 456 / 0032.png | 1.748 |

#### Measured low-level similarities


Beyond this, the patches are more alike than random patch groups (each p ≤ 0.001) in light/dark boundary direction.

Pattern (LLM): **None** — None

Semantic similarity (LLM): None

### Visual prototype P191 · activation 0.26

```json
{
  "Description of each patch": [
    {
      "Anchor": {
        "Semantic object or part (inside patch)": "Human eye",
        "Nearby objects (outside patch)": "Child's face, hair, red shirt"
      }
    },
    {
      "Match 1": {
        "Semantic object or part (inside patch)": "Dog's paw",
        "Nearby objects (outside patch)": "Grass, person's legs, mat"
      }
    },
    {
      "Match 2": {
        "Semantic object or part (inside patch)": "Human foot/shoe",
        "Nearby objects (outside patch)": "Legs, floor, broom"
      }
    },
    {
      "Match 3": {
        "Semantic object or part (inside patch)": "Human eye",
        "Nearby objects (outside patch)": "Man's face, cap, window"
      }
    },
    {
      "Match 4": {
        "Semantic object or part (inside patch)": "Animal's leg/paw",
        "Nearby objects (outside patch)": "Animal body, water, foliage"
      }
    },
    {
      "Match 5": {
        "Semantic object or part (inside patch)": "Object edge/detail",
        "Nearby objects (outside patch)": "Green object, yellow line, background"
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
| 1 | 535167 | 168 / 0160.png | 1.822 |
| 2 | 550307 | 172 / 0736.png | 1.814 |
| 3 | 1764470 | 581 / 0352.png | 1.810 |
| 4 | 427643 | 133 / 0160.png | 1.712 |
| 5 | 31739 | 011 / 0544.png | 1.686 |

#### Measured low-level similarities

None beyond chance.

Pattern (LLM): **None** — No visual pattern is shared by strictly more than half of the images.

Semantic similarity (LLM): None

### Temporal evidence

Unavailable: Temporal graph not found: /data/quantization/zaima/videosal_datasets/dhf1k/explanation_graphs/temporal_prototypes_stage3/graph.sqlite.

### Explanation

**This patch stands out mainly because it looks like “Human Eye”, which stands out more here than it would alone.**

| What the concept gate responds to | Share of the patch's score |
| --- | --- |
| Human Eye (P105) | 67% |
| Lower part of the frame | 0% |
| Everything else | 33% |

The rest of the scene makes this pattern stand out more in this patch.

This figure explains what the model's concept gate (stage 4) highlights. Later stages of the model also shape the final saliency map.

#### Numbers behind the figure

**How the stage-3 gate is computed**

1. Score each concept: a concept scores higher when it stands out on its own (u), stands out in this scene (c), or matches the patch closely (a)

$$z_{ij} = \frac{u_{ij} + \lambda c_{ij}}{\tau} + \log a_{ij}$$

2. Compare across the frame: each source shares out a fixed total over all patches, so if one patch gains, the others lose (s is vis or tmp; the position prior is a learned map, the same for every video)

$$M_s(i) = \frac{\sum_j \exp(z_{ij})}{\sum_{p,k} \exp(z_{pk})}$$

3. Decide what to rely on: a small network reads the patch's concepts and how well they match (r) and weights the three sources; the weights add up to 1

$$(w_{\mathrm{vis}}, w_{\mathrm{tmp}}, w_{\mathrm{pos}}) = \mathrm{softmax}(\mathrm{MLP}(r_i))$$

4. Multiply and add up: HW is the number of patches, so a gate of 1.0 is the average patch (the M values in the tables already include it)

$$G_4(i) = HW\,(w_{\mathrm{vis}} M_{\mathrm{vis}} + w_{\mathrm{tmp}} M_{\mathrm{tmp}} + w_{\mathrm{pos}} M_{\mathrm{pos}})$$

**This patch in detail**

Stage-4 gate: 30.72× frame average → Activated visual concept saliency: 100% of the gate (w 0.99) → P105: 67% of M_vis → Above the frame average mostly through: unary score

Stage-3 gate rank 1 of 336; final saliency rank 1 of 336.

| | Visual concept | Temporal concept | Position |
| --- | --- | --- | --- |
| Source-derived saliency M | 30.98 (100th pct) | 5.00 (97th pct) | — (—) |
| Contribution weight w | 0.99 | 0.01 | 0.00 |
| Significant (w > 1/3) | ☑ | ☐ | ☐ |
| w·M | 30.67 | 0.05 | 0.00 |
| Share of the gate | 100% | 0% | 0% |

Stage-3 gate = Σ w·M = 30.72× frame average.

#### Visual concept scoring sheet

| Concept | Activation a (decoder) | Unary score, percentile in this frame | Unary score across the dataset (mean ± std of its patches' frame percentiles) | Contextual score, percentile in this frame | Share of M_vis at this patch | Contribution to the gate (gate units) |
| --- | --- | --- | --- | --- | --- | --- |
| P105 | 0.44 | 100th pct | 100th pct ± 0 | 100th pct | 67% | 20.624 |
| P54 | 0.30 | 99th pct | 100th pct ± 0 | 99th pct | 17% | 5.170 |
| P191 | 0.26 | 100th pct | 100th pct ± 0 | 99th pct | 16% | 4.881 |
| **Total w·M** | | | | | M 30.98 × w 0.99 | **30.675** |

Explanation size: 3 of 7 gate terms cover 90% of this patch's gate.

## Anchor 61713: cell (9, 9)

Video 020 · frame 32 (0032.png)

![Anchor](crops/anchor_61713.png)

### Visual prototype P191 · activation 0.41

```json
{
  "Description of each patch": [
    {
      "Anchor": {
        "Semantic object or part (inside patch)": "Human eye",
        "Nearby objects (outside patch)": "Child's face, red clothing"
      }
    },
    {
      "Match 1": {
        "Semantic object or part (inside patch)": "Human eye",
        "Nearby objects (outside patch)": "Woman's face, dark hair"
      }
    },
    {
      "Match 2": {
        "Semantic object or part (inside patch)": "Human eye",
        "Nearby objects (outside patch)": "Man's face, cap"
      }
    },
    {
      "Match 3": {
        "Semantic object or part (inside patch)": "Animal eye",
        "Nearby objects (outside patch)": "Dog's head, rocky ground"
      }
    },
    {
      "Match 4": {
        "Semantic object or part (inside patch)": "Person in a raft",
        "Nearby objects (outside patch)": "Raft, water"
      }
    },
    {
      "Match 5": {
        "Semantic object or part (inside patch)": "Animal leg/paw",
        "Nearby objects (outside patch)": "Water, animal body"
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
| 1 | 153709 | 048 / 0160.png | 1.973 |
| 2 | 1764470 | 581 / 0352.png | 1.943 |
| 3 | 260555 | 078 / 0288.png | 1.836 |
| 4 | 1506088 | 496 / 0032.png | 1.814 |
| 5 | 427667 | 133 / 0160.png | 1.783 |

#### Measured low-level similarities

None beyond chance.

Pattern (LLM): **None** — No visual pattern is shared by strictly more than half of the images.

Semantic similarity (LLM): None

### Visual prototype P54 · activation 0.32

```json
{
  "Description of each patch": [
    {
      "Anchor": {
        "Semantic object or part (inside patch)": "Human eye",
        "Nearby objects (outside patch)": "Child's face, red clothing"
      }
    },
    {
      "Match 1": {
        "Semantic object or part (inside patch)": "Human eye",
        "Nearby objects (outside patch)": "Person's face, dark jacket"
      }
    },
    {
      "Match 2": {
        "Semantic object or part (inside patch)": "Human eye",
        "Nearby objects (outside patch)": "Person's face, white headband"
      }
    },
    {
      "Match 3": {
        "Semantic object or part (inside patch)": "Human eye",
        "Nearby objects (outside patch)": "Man's face, black sweater"
      }
    },
    {
      "Match 4": {
        "Semantic object or part (inside patch)": "Human eye",
        "Nearby objects (outside patch)": "Woman's face, green foliage"
      }
    },
    {
      "Match 5": {
        "Semantic object or part (inside patch)": "Human eye",
        "Nearby objects (outside patch)": "Woman's face, glasses"
      }
    }
  ],
  "Semantic similarity": "Human eye",
  "Measured similarities used": [
    "5 of 6 patches have many edges (Anchor, Match 1, Match 3, Match 4, Match 5); random groups reach this 1.1% of the time.",
    "4 of 6 patches are predominantly brown (Anchor, Match 2, Match 3, Match 5); random groups reach this 0.3% of the time.",
    "Beyond this, the patches are more alike than random patch groups (each p ≤ 0.007) in brightness (mostly mid-lightness), fine edge direction, light/dark boundary direction and micro-texture."
  ],
  "Visual pattern title": "Human Eye",
  "Description of the common visual pattern": "The patches share a high degree of visual similarity in brightness, fine edge direction, and micro-texture, consistent with the complex structure of a human eye. The majority of the patches (5 out of 6) exhibit these specific low-level features.",
  "Supporting patches": [
    "Anchor",
    "Match 1",
    "Match 3",
    "Match 4",
    "Match 5"
  ],
  "Non-supporting patches": [
    "Match 2"
  ]
}
```

| Match number | Node | Video / frame | Similarity |
| --- | --- | --- | --- |
| 1 | 1662605 | 548 / 0160.png | 2.044 |
| 2 | 1302373 | 428 / 0480.png | 1.759 |
| 3 | 626701 | 199 / 0225.png | 1.742 |
| 4 | 873716 | 285 / 0352.png | 1.726 |
| 5 | 907338 | 296 / 0480.png | 1.644 |

#### Measured low-level similarities

- 5 of 6 patches have many edges (Anchor, Match 1, Match 3, Match 4, Match 5); random groups reach this 1.1% of the time.
- 4 of 6 patches are predominantly brown (Anchor, Match 2, Match 3, Match 5); random groups reach this 0.3% of the time.

Beyond this, the patches are more alike than random patch groups (each p ≤ 0.007) in brightness (mostly mid-lightness), fine edge direction, light/dark boundary direction and micro-texture.

Pattern (LLM): **Human Eye** — The patches share a high degree of visual similarity in brightness, fine edge direction, and micro-texture, consistent with the complex structure of a human eye. The majority of the patches (5 out of 6) exhibit these specific low-level features.

Semantic similarity (LLM): Human eye

### Visual prototype P77 · activation 0.26

```json
{
  "Description of each patch": [
    {
      "Anchor": {
        "Semantic object or part (inside patch)": "Human eye",
        "Nearby objects (outside patch)": "Child's face, red clothing"
      }
    },
    {
      "Match 1": {
        "Semantic object or part (inside patch)": "Human eye",
        "Nearby objects (outside patch)": "Dark hair, skin"
      }
    },
    {
      "Match 2": {
        "Semantic object or part (inside patch)": "Water surface",
        "Nearby objects (outside patch)": "Ripples, reflection"
      }
    },
    {
      "Match 3": {
        "Semantic object or part (inside patch)": "Human eye",
        "Nearby objects (outside patch)": "Child's face, foliage"
      }
    },
    {
      "Match 4": {
        "Semantic object or part (inside patch)": "Human finger",
        "Nearby objects (outside patch)": "Piano keys, hand"
      }
    },
    {
      "Match 5": {
        "Semantic object or part (inside patch)": "Surfboard",
        "Nearby objects (outside patch)": "Water, surfer"
      }
    }
  ],
  "Semantic similarity": "None",
  "Measured similarities used": [
    "Beyond this, the patches are more alike than random patch groups (each p ≤ 0.007) in brightness (mostly mid-lightness), colour and light/dark boundary direction."
  ],
  "Visual pattern title": "None",
  "Description of the common visual pattern": "None",
  "Supporting patches": [],
  "Non-supporting patches": []
}
```

| Match number | Node | Video / frame | Similarity |
| --- | --- | --- | --- |
| 1 | 1115432 | 366 / 0352.png | 1.852 |
| 2 | 1782075 | 589 / 0096.png | 1.821 |
| 3 | 256451 | 076 / 0800.png | 1.775 |
| 4 | 466215 | 146 / 0672.png | 1.751 |
| 5 | 137313 | 044 / 0032.png | 1.748 |

#### Measured low-level similarities


Beyond this, the patches are more alike than random patch groups (each p ≤ 0.007) in brightness (mostly mid-lightness), colour and light/dark boundary direction.

Pattern (LLM): **None** — None

Semantic similarity (LLM): None

### Temporal evidence

Unavailable: Temporal graph not found: /data/quantization/zaima/videosal_datasets/dhf1k/explanation_graphs/temporal_prototypes_stage3/graph.sqlite.

### Explanation

**Of the reasons that can be described for this patch, the strongest is that it looks like “Human Eye”, which stands out more here than it would alone.**

| What the concept gate responds to | Share of the patch's score |
| --- | --- |
| Human Eye (P54) | 34% |
| Lower left of the frame | 0% |
| Everything else | 66% |

The rest of the scene makes this pattern stand out more in this patch.

Similar patch that ranks lower, cell (10, 9): It shows the same pattern but ranks lower. The biggest difference: its other visual patterns add less.

This figure explains what the model's concept gate (stage 4) highlights. Later stages of the model also shape the final saliency map.

#### Numbers behind the figure

**How the stage-3 gate is computed**

1. Score each concept: a concept scores higher when it stands out on its own (u), stands out in this scene (c), or matches the patch closely (a)

$$z_{ij} = \frac{u_{ij} + \lambda c_{ij}}{\tau} + \log a_{ij}$$

2. Compare across the frame: each source shares out a fixed total over all patches, so if one patch gains, the others lose (s is vis or tmp; the position prior is a learned map, the same for every video)

$$M_s(i) = \frac{\sum_j \exp(z_{ij})}{\sum_{p,k} \exp(z_{pk})}$$

3. Decide what to rely on: a small network reads the patch's concepts and how well they match (r) and weights the three sources; the weights add up to 1

$$(w_{\mathrm{vis}}, w_{\mathrm{tmp}}, w_{\mathrm{pos}}) = \mathrm{softmax}(\mathrm{MLP}(r_i))$$

4. Multiply and add up: HW is the number of patches, so a gate of 1.0 is the average patch (the M values in the tables already include it)

$$G_4(i) = HW\,(w_{\mathrm{vis}} M_{\mathrm{vis}} + w_{\mathrm{tmp}} M_{\mathrm{tmp}} + w_{\mathrm{pos}} M_{\mathrm{pos}})$$

**This patch in detail**

Stage-4 gate: 16.48× frame average → Activated visual concept saliency: 100% of the gate (w 0.98) → P191: 49% of M_vis → Above the frame average mostly through: unary score

Stage-3 gate rank 2 of 336; final saliency rank 2 of 336.

| | Visual concept | Temporal concept | Position |
| --- | --- | --- | --- |
| Source-derived saliency M | 16.82 (100th pct) | 1.49 (78th pct) | — (—) |
| Contribution weight w | 0.98 | 0.02 | 0.00 |
| Significant (w > 1/3) | ☑ | ☐ | ☐ |
| w·M | 16.44 | 0.03 | 0.00 |
| Share of the gate | 100% | 0% | 0% |

Stage-3 gate = Σ w·M = 16.48× frame average.

#### Visual concept scoring sheet

| Concept | Activation a (decoder) | Unary score, percentile in this frame | Unary score across the dataset (mean ± std of its patches' frame percentiles) | Contextual score, percentile in this frame | Share of M_vis at this patch | Contribution to the gate (gate units) |
| --- | --- | --- | --- | --- | --- | --- |
| P191 | 0.41 | 100th pct | 100th pct ± 0 | 100th pct | 49% | 8.075 |
| P54 | 0.32 | 99th pct | 100th pct ± 0 | 100th pct | 34% | 5.607 |
| P77 | 0.26 | 98th pct | 99th pct ± 1 | 97th pct | 17% | 2.760 |
| **Total w·M** | | | | | M 16.82 × w 0.98 | **16.442** |

Explanation size: 3 of 7 gate terms cover 90% of this patch's gate.

## Anchor 61738: cell (10, 10)

Video 020 · frame 32 (0032.png)

![Anchor](crops/anchor_61738.png)

### Visual prototype P512 · activation 0.36

```json
{
  "Description of each patch": [
    {
      "Anchor": {
        "Semantic object or part (inside patch)": "Human cheek/jawline",
        "Nearby objects (outside patch)": "Human eye, human ear, human hair, blue shirt"
      }
    },
    {
      "Match 1": {
        "Semantic object or part (inside patch)": "Human cheek/jawline",
        "Nearby objects (outside patch)": "Human eye, human ear, human hair, dark background"
      }
    },
    {
      "Match 2": {
        "Semantic object or part (inside patch)": "Animal cheek/jawline",
        "Nearby objects (outside patch)": "Animal eye, animal ear, animal snout"
      }
    },
    {
      "Match 3": {
        "Semantic object or part (inside patch)": "Animal cheek/jawline",
        "Nearby objects (outside patch)": "Animal eye, animal snout, snowy background"
      }
    },
    {
      "Match 4": {
        "Semantic object or part (inside patch)": "Human cheek/jawline",
        "Nearby objects (outside patch)": "Human eye, human ear, human hair, bar background"
      }
    },
    {
      "Match 5": {
        "Semantic object or part (inside patch)": "Animal cheek/jawline",
        "Nearby objects (outside patch)": "Animal eye, animal snout, animal fur"
      }
    }
  ],
  "Semantic similarity": "The objects inside the red rectangles are all facial regions, specifically the cheek or jawline area.",
  "Measured similarities used": [
    "Brightness (mostly bright)",
    "Light/dark boundary direction"
  ],
  "Visual pattern title": "Facial Anatomy",
  "Description of the common visual pattern": "The patches share a semantic similarity as they all depict the cheek or jawline of a face. Visually, they are characterized by bright skin tones with a consistent light/dark boundary direction, distinguishing the facial structure from the surrounding context.",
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
| 1 | 1122317 | 368 / 0544.png | 2.277 |
| 2 | 1747956 | 575 / 0160.png | 2.265 |
| 3 | 1210426 | 396 / 0288.png | 2.248 |
| 4 | 658620 | 211 / 0352.png | 2.083 |
| 5 | 1222839 | 401 / 0224.png | 2.015 |

#### Measured low-level similarities


Beyond this, the patches are more alike than random patch groups (each p ≤ 0.002) in brightness (mostly bright) and light/dark boundary direction.

Pattern (LLM): **Facial Anatomy** — The patches share a semantic similarity as they all depict the cheek or jawline of a face. Visually, they are characterized by bright skin tones with a consistent light/dark boundary direction, distinguishing the facial structure from the surrounding context.

Semantic similarity (LLM): The objects inside the red rectangles are all facial regions, specifically the cheek or jawline area.

### Visual prototype P54 · activation 0.34

```json
{
  "Description of each patch": [
    {
      "Anchor": {
        "Semantic object or part (inside patch)": "Human cheek/jawline",
        "Nearby objects (outside patch)": "Child's face, ear, blue shirt"
      }
    },
    {
      "Match 1": {
        "Semantic object or part (inside patch)": "Human cheek/jawline",
        "Nearby objects (outside patch)": "Hand, blurry background"
      }
    },
    {
      "Match 2": {
        "Semantic object or part (inside patch)": "Human cheek/jawline",
        "Nearby objects (outside patch)": "Hands, blurry background"
      }
    },
    {
      "Match 3": {
        "Semantic object or part (inside patch)": "Human cheek/jawline",
        "Nearby objects (outside patch)": "Beard, hat, red jacket"
      }
    },
    {
      "Match 4": {
        "Semantic object or part (inside patch)": "Human cheek/jawline",
        "Nearby objects (outside patch)": "Hand, blurry background"
      }
    },
    {
      "Match 5": {
        "Semantic object or part (inside patch)": "Human cheek/jawline",
        "Nearby objects (outside patch)": "Crowd, building"
      }
    }
  ],
  "Semantic similarity": "Human cheek/jawline",
  "Measured similarities used": [
    "4 of 6 patches are predominantly brown (Anchor, Match 2, Match 3, Match 5); random groups reach this 0.3% of the time.",
    "Beyond this, the patches are more alike than random patch groups (each p < 0.001) in light/dark boundary direction."
  ],
  "Visual pattern title": "Human Facial Features",
  "Description of the common visual pattern": "The majority of the patches (5 out of 6) focus on the human cheek or jawline area. These patches share a consistent visual pattern of a light-toned skin surface with a distinct, roughly horizontal boundary separating the face from the darker clothing or background below.",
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
| 1 | 1315424 | 432 / 0416.png | 2.335 |
| 2 | 557746 | 175 / 0288.png | 2.191 |
| 3 | 849495 | 276 / 0800.png | 2.186 |
| 4 | 668434 | 213 / 0608.png | 2.104 |
| 5 | 191285 | 059 / 0032.png | 2.100 |

#### Measured low-level similarities

- 4 of 6 patches are predominantly brown (Anchor, Match 2, Match 3, Match 5); random groups reach this 0.3% of the time.

Beyond this, the patches are more alike than random patch groups (each p < 0.001) in light/dark boundary direction.

Pattern (LLM): **Human Facial Features** — The majority of the patches (5 out of 6) focus on the human cheek or jawline area. These patches share a consistent visual pattern of a light-toned skin surface with a distinct, roughly horizontal boundary separating the face from the darker clothing or background below.

Semantic similarity (LLM): Human cheek/jawline

### Visual prototype P77 · activation 0.30

```json
{
  "Description of each patch": [
    {
      "Anchor": {
        "Semantic object or part (inside patch)": "Human cheek/jawline",
        "Nearby objects (outside patch)": "Child's face, hair, blue shirt"
      }
    },
    {
      "Match 1": {
        "Semantic object or part (inside patch)": "Green plant stem/leaves",
        "Nearby objects (outside patch)": "Man's face, kitchen background"
      }
    },
    {
      "Match 2": {
        "Semantic object or part (inside patch)": "Wall surface",
        "Nearby objects (outside patch)": "White object, blue object"
      }
    },
    {
      "Match 3": {
        "Semantic object or part (inside patch)": "Sky",
        "Nearby objects (outside patch)": "Birds"
      }
    },
    {
      "Match 4": {
        "Semantic object or part (inside patch)": "Camouflage fabric",
        "Nearby objects (outside patch)": "Person's arms, dark surface"
      }
    },
    {
      "Match 5": {
        "Semantic object or part (inside patch)": "Helicopter body",
        "Nearby objects (outside patch)": "Helicopter rotor, landing skids"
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
| 1 | 657926 | 211 / 0224.png | 1.925 |
| 2 | 1614638 | 532 / 0416.png | 1.793 |
| 3 | 408364 | 125 / 0480.png | 1.615 |
| 4 | 1114712 | 366 / 0224.png | 1.604 |
| 5 | 894229 | 292 / 0032.png | 1.590 |

#### Measured low-level similarities

None beyond chance.

Pattern (LLM): **None** — No visual pattern is shared by strictly more than half of the images.

Semantic similarity (LLM): None

### Temporal evidence

Unavailable: Temporal graph not found: /data/quantization/zaima/videosal_datasets/dhf1k/explanation_graphs/temporal_prototypes_stage3/graph.sqlite.

### Explanation

**The strongest single reason this patch stands out is that it looks like “Human Facial Features”, which stands out more here than it would alone.**

| What the concept gate responds to | Share of the patch's score |
| --- | --- |
| Human Facial Features (P54) | 43% |
| Facial Anatomy (P512) | 33% |
| Lower part of the frame | 0% |
| Everything else | 24% |

The rest of the scene makes this pattern stand out more in this patch.

Similar patch that ranks lower, cell (10, 9): It shows the same pattern. Later stages of the model rank it lower, which this figure does not explain.

This figure explains what the model's concept gate (stage 4) highlights. Later stages of the model also shape the final saliency map.

#### Numbers behind the figure

**How the stage-3 gate is computed**

1. Score each concept: a concept scores higher when it stands out on its own (u), stands out in this scene (c), or matches the patch closely (a)

$$z_{ij} = \frac{u_{ij} + \lambda c_{ij}}{\tau} + \log a_{ij}$$

2. Compare across the frame: each source shares out a fixed total over all patches, so if one patch gains, the others lose (s is vis or tmp; the position prior is a learned map, the same for every video)

$$M_s(i) = \frac{\sum_j \exp(z_{ij})}{\sum_{p,k} \exp(z_{pk})}$$

3. Decide what to rely on: a small network reads the patch's concepts and how well they match (r) and weights the three sources; the weights add up to 1

$$(w_{\mathrm{vis}}, w_{\mathrm{tmp}}, w_{\mathrm{pos}}) = \mathrm{softmax}(\mathrm{MLP}(r_i))$$

4. Multiply and add up: HW is the number of patches, so a gate of 1.0 is the average patch (the M values in the tables already include it)

$$G_4(i) = HW\,(w_{\mathrm{vis}} M_{\mathrm{vis}} + w_{\mathrm{tmp}} M_{\mathrm{tmp}} + w_{\mathrm{pos}} M_{\mathrm{pos}})$$

**This patch in detail**

Stage-4 gate: 13.85× frame average → Activated visual concept saliency: 100% of the gate (w 0.99) → P54: 43% of M_vis → Above the frame average mostly through: unary score

Stage-3 gate rank 4 of 336; final saliency rank 3 of 336.

| | Visual concept | Temporal concept | Position |
| --- | --- | --- | --- |
| Source-derived saliency M | 14.01 (99th pct) | 1.76 (80th pct) | — (—) |
| Contribution weight w | 0.99 | 0.01 | 0.00 |
| Significant (w > 1/3) | ☑ | ☐ | ☐ |
| w·M | 13.83 | 0.02 | 0.00 |
| Share of the gate | 100% | 0% | 0% |

Stage-3 gate = Σ w·M = 13.85× frame average.

#### Visual concept scoring sheet

| Concept | Activation a (decoder) | Unary score, percentile in this frame | Unary score across the dataset (mean ± std of its patches' frame percentiles) | Contextual score, percentile in this frame | Share of M_vis at this patch | Contribution to the gate (gate units) |
| --- | --- | --- | --- | --- | --- | --- |
| P54 | 0.34 | 99th pct | 100th pct ± 0 | 100th pct | 43% | 5.935 |
| P512 | 0.36 | 99th pct | 99th pct ± 0 | 99th pct | 34% | 4.642 |
| P77 | 0.30 | 98th pct | 99th pct ± 1 | 98th pct | 24% | 3.256 |
| **Total w·M** | | | | | M 14.01 × w 0.99 | **13.832** |

*Patches with a higher M_vis that the model ranks below this patch*

| Cell | w_vis | w_tmp | w_pos | M_vis | M_tmp | M_pos | Gate | Reason |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| (10, 9) | 0.99 | 0.01 | 0.00 | 15.12 | 3.74 | — | 15.01 | Ranked above this patch at stage 4, but lowered by later decoder stages (not concept-based). |

Explanation size: 3 of 7 gate terms cover 90% of this patch's gate.

## Anchor 61737: cell (10, 9)

Video 020 · frame 32 (0032.png)

![Anchor](crops/anchor_61737.png)

### Visual prototype P54 · activation 0.38

```json
{
  "Description of each patch": [
    {
      "Anchor": {
        "Semantic object or part (inside patch)": "Human mouth",
        "Nearby objects (outside patch)": "Human nose, human cheek, human ear, red sleeve"
      }
    },
    {
      "Match 1": {
        "Semantic object or part (inside patch)": "Human mouth",
        "Nearby objects (outside patch)": "Human nose, human chin, human hand, flowers"
      }
    },
    {
      "Match 2": {
        "Semantic object or part (inside patch)": "Human mouth",
        "Nearby objects (outside patch)": "Human nose, human ear, bow, trees"
      }
    },
    {
      "Match 3": {
        "Semantic object or part (inside patch)": "Human mouth",
        "Nearby objects (outside patch)": "Human nose, sunglasses, hat, jacket"
      }
    },
    {
      "Match 4": {
        "Semantic object or part (inside patch)": "Human mouth",
        "Nearby objects (outside patch)": "Human nose, human chin, t-shirt, cap"
      }
    },
    {
      "Match 5": {
        "Semantic object or part (inside patch)": "Human mouth",
        "Nearby objects (outside patch)": "Human nose, human chin, black sweater, background wall"
      }
    }
  ],
  "Semantic similarity": "Human mouth",
  "Measured similarities used": [
    "5 of 6 patches have many edges (Anchor, Match 1, Match 2, Match 3, Match 5); random groups reach this 1.1% of the time.",
    "4 of 6 patches have a gently curved or angled, roughly diagonal (\\) light/dark boundary, bright upper right and dark lower left (direction spread ±10°; Anchor, Match 1, Match 3, Match 4); direction more consistent than in random groups, p < 0.001.",
    "Beyond this, the patches are more alike than random patch groups (each p ≤ 0.020) in brightness (mostly mid-lightness), colour, fine edge direction, texture scale, texture directionality (mostly isotropic texture) and micro-texture."
  ],
  "Visual pattern title": "Human Mouth",
  "Description of the common visual pattern": "The patches share a semantic identity as human mouths. Visually, they exhibit high edge density and a consistent diagonal light/dark boundary with the bright side in the upper right, characteristic of the mouth's shape and lighting.",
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
| 1 | 659652 | 211 / 0544.png | 2.217 |
| 2 | 1809754 | 597 / 0928.png | 2.191 |
| 3 | 965553 | 316 / 0160.png | 2.162 |
| 4 | 1388147 | 456 / 0032.png | 2.155 |
| 5 | 626701 | 199 / 0225.png | 2.098 |

#### Measured low-level similarities

- 5 of 6 patches have many edges (Anchor, Match 1, Match 2, Match 3, Match 5); random groups reach this 1.1% of the time.
- 4 of 6 patches have a gently curved or angled, roughly diagonal (\) light/dark boundary, bright upper right and dark lower left (direction spread ±10°; Anchor, Match 1, Match 3, Match 4); direction more consistent than in random groups, p < 0.001.

Beyond this, the patches are more alike than random patch groups (each p ≤ 0.020) in brightness (mostly mid-lightness), colour, fine edge direction, texture scale, texture directionality (mostly isotropic texture) and micro-texture.

Pattern (LLM): **Human Mouth** — The patches share a semantic identity as human mouths. Visually, they exhibit high edge density and a consistent diagonal light/dark boundary with the bright side in the upper right, characteristic of the mouth's shape and lighting.

Semantic similarity (LLM): Human mouth

### Visual prototype P35 · activation 0.32

```json
{
  "Description of each patch": [
    {
      "Anchor": {
        "Semantic object or part (inside patch)": "Human cheek/jawline",
        "Nearby objects (outside patch)": "Child's face, red sleeve"
      }
    },
    {
      "Match 1": {
        "Semantic object or part (inside patch)": "Red fabric/sleeve",
        "Nearby objects (outside patch)": "White basket, dark surface"
      }
    },
    {
      "Match 2": {
        "Semantic object or part (inside patch)": "Dark, blurry background area",
        "Nearby objects (outside patch)": "Bright light source, indistinct shapes"
      }
    },
    {
      "Match 3": {
        "Semantic object or part (inside patch)": "Human cheek/jawline",
        "Nearby objects (outside patch)": "Person's face, white wall"
      }
    },
    {
      "Match 4": {
        "Semantic object or part (inside patch)": "Wooden floor",
        "Nearby objects (outside patch)": "White cat, furniture"
      }
    },
    {
      "Match 5": {
        "Semantic object or part (inside patch)": "Dark, blurry background area",
        "Nearby objects (outside patch)": "Bright light source, indistinct shapes"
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
| 1 | 1294811 | 426 / 0096.png | 2.145 |
| 2 | 1026562 | 335 / 0416.png | 1.994 |
| 3 | 1413036 | 464 / 0480.png | 1.908 |
| 4 | 1400241 | 460 / 0096.png | 1.881 |
| 5 | 653313 | 209 / 0416.png | 1.877 |

#### Measured low-level similarities

None beyond chance.

Pattern (LLM): **None** — No visual pattern is shared by strictly more than half of the images.

Semantic similarity (LLM): None

### Visual prototype P191 · activation 0.30

```json
{
  "Description of each patch": [
    {
      "Anchor": {
        "Semantic object or part (inside patch)": "Human mouth",
        "Nearby objects (outside patch)": "Human nose, human eye, human ear, red sleeve"
      }
    },
    {
      "Match 1": {
        "Semantic object or part (inside patch)": "Animal leg/paw",
        "Nearby objects (outside patch)": "Water, animal body"
      }
    },
    {
      "Match 2": {
        "Semantic object or part (inside patch)": "Human eye",
        "Nearby objects (outside patch)": "Human nose, human cap, background street scene"
      }
    },
    {
      "Match 3": {
        "Semantic object or part (inside patch)": "Human head/hair",
        "Nearby objects (outside patch)": "Green helmet, grey jacket, other people"
      }
    },
    {
      "Match 4": {
        "Semantic object or part (inside patch)": "Person in a boat",
        "Nearby objects (outside patch)": "Raft, water, other people"
      }
    },
    {
      "Match 5": {
        "Semantic object or part (inside patch)": "Human eye",
        "Nearby objects (outside patch)": "Human nose, human hair, green foliage"
      }
    }
  ],
  "Semantic similarity": "None",
  "Measured similarities used": [
    "Beyond this, the patches are more alike than random patch groups (each p ≤ 0.007) in light/dark boundary direction, texture scale (mostly coarse) and micro-texture."
  ],
  "Visual pattern title": "None",
  "Description of the common visual pattern": "None.",
  "Supporting patches": [],
  "Non-supporting patches": []
}
```

| Match number | Node | Video / frame | Similarity |
| --- | --- | --- | --- |
| 1 | 427667 | 133 / 0160.png | 2.243 |
| 2 | 1764470 | 581 / 0352.png | 2.208 |
| 3 | 586137 | 184 / 0288.png | 2.109 |
| 4 | 1506088 | 496 / 0032.png | 2.095 |
| 5 | 153709 | 048 / 0160.png | 2.036 |

#### Measured low-level similarities


Beyond this, the patches are more alike than random patch groups (each p ≤ 0.007) in light/dark boundary direction, texture scale (mostly coarse) and micro-texture.

Pattern (LLM): **None** — None.

Semantic similarity (LLM): None

### Temporal evidence

Unavailable: Temporal graph not found: /data/quantization/zaima/videosal_datasets/dhf1k/explanation_graphs/temporal_prototypes_stage3/graph.sqlite.

### Explanation

**The strongest single reason this patch stands out is that it looks like “Human Mouth”, which stands out more here than it would alone.**

| What the concept gate responds to | Share of the patch's score |
| --- | --- |
| Human Mouth (P54) | 47% |
| Lower left of the frame | 0% |
| Everything else | 53% |

The rest of the scene makes this pattern stand out more in this patch.

This figure explains what the model's concept gate (stage 4) highlights. Later stages of the model also shape the final saliency map.

#### Numbers behind the figure

**How the stage-3 gate is computed**

1. Score each concept: a concept scores higher when it stands out on its own (u), stands out in this scene (c), or matches the patch closely (a)

$$z_{ij} = \frac{u_{ij} + \lambda c_{ij}}{\tau} + \log a_{ij}$$

2. Compare across the frame: each source shares out a fixed total over all patches, so if one patch gains, the others lose (s is vis or tmp; the position prior is a learned map, the same for every video)

$$M_s(i) = \frac{\sum_j \exp(z_{ij})}{\sum_{p,k} \exp(z_{pk})}$$

3. Decide what to rely on: a small network reads the patch's concepts and how well they match (r) and weights the three sources; the weights add up to 1

$$(w_{\mathrm{vis}}, w_{\mathrm{tmp}}, w_{\mathrm{pos}}) = \mathrm{softmax}(\mathrm{MLP}(r_i))$$

4. Multiply and add up: HW is the number of patches, so a gate of 1.0 is the average patch (the M values in the tables already include it)

$$G_4(i) = HW\,(w_{\mathrm{vis}} M_{\mathrm{vis}} + w_{\mathrm{tmp}} M_{\mathrm{tmp}} + w_{\mathrm{pos}} M_{\mathrm{pos}})$$

**This patch in detail**

Stage-4 gate: 15.01× frame average → Activated visual concept saliency: 100% of the gate (w 0.99) → P54: 47% of M_vis → Above the frame average mostly through: unary score

Stage-3 gate rank 3 of 336; final saliency rank 4 of 336.

| | Visual concept | Temporal concept | Position |
| --- | --- | --- | --- |
| Source-derived saliency M | 15.12 (99th pct) | 3.74 (92th pct) | — (—) |
| Contribution weight w | 0.99 | 0.01 | 0.00 |
| Significant (w > 1/3) | ☑ | ☐ | ☐ |
| w·M | 14.97 | 0.04 | 0.00 |
| Share of the gate | 100% | 0% | 0% |

Stage-3 gate = Σ w·M = 15.01× frame average.

#### Visual concept scoring sheet

| Concept | Activation a (decoder) | Unary score, percentile in this frame | Unary score across the dataset (mean ± std of its patches' frame percentiles) | Contextual score, percentile in this frame | Share of M_vis at this patch | Contribution to the gate (gate units) |
| --- | --- | --- | --- | --- | --- | --- |
| P54 | 0.38 | 100th pct | 100th pct ± 0 | 100th pct | 47% | 7.030 |
| P191 | 0.30 | 100th pct | 100th pct ± 0 | 100th pct | 38% | 5.707 |
| P35 | 0.32 | 97th pct | 99th pct ± 1 | 96th pct | 15% | 2.236 |
| **Total w·M** | | | | | M 15.12 × w 0.99 | **14.973** |

Explanation size: 3 of 7 gate terms cover 90% of this patch's gate.

## Anchor 61715: cell (9, 11)

Video 020 · frame 32 (0032.png)

![Anchor](crops/anchor_61715.png)

### Visual prototype P48 · activation 0.37

```json
{
  "Description of each patch": [
    {
      "Anchor": {
        "Semantic object or part (inside patch)": "Human ear",
        "Nearby objects (outside patch)": "Child's head, red shirt with cartoon print"
      }
    },
    {
      "Match 1": {
        "Semantic object or part (inside patch)": "Human ear",
        "Nearby objects (outside patch)": "Blurred background, dark hair"
      }
    },
    {
      "Match 2": {
        "Semantic object or part (inside patch)": "Human ear",
        "Nearby objects (outside patch)": "Blue sky, clouds, mountain"
      }
    },
    {
      "Match 3": {
        "Semantic object or part (inside patch)": "Human ear",
        "Nearby objects (outside patch)": "Red pole, gymnast's arm, blue curtain"
      }
    },
    {
      "Match 4": {
        "Semantic object or part (inside patch)": "Human ear",
        "Nearby objects (outside patch)": "Purple hair, white shirt"
      }
    },
    {
      "Match 5": {
        "Semantic object or part (inside patch)": "Human ear",
        "Nearby objects (outside patch)": "Blue sky, ladder"
      }
    }
  ],
  "Semantic similarity": "Human ear",
  "Measured similarities used": [
    "5 of 6 patches are vivid in colour (Anchor, Match 1, Match 3, Match 4, Match 5); random groups reach this 1.1% of the time.",
    "5 of 6 patches are split into a light and a dark region (Anchor, Match 1, Match 2, Match 3, Match 5); random groups reach this 0.7% of the time.",
    "5 of 6 patches have a straight, roughly vertical light/dark boundary, bright left and dark right (direction spread ±9°; Anchor, Match 1, Match 2, Match 3, Match 5); direction more consistent than in random groups, p < 0.001.",
    "Beyond this, the patches are more alike than random patch groups (each p ≤ 0.012) in brightness (mostly mid-lightness) and colour."
  ],
  "Visual pattern title": "Human Ear",
  "Description of the common visual pattern": "The patches share a semantic identity as human ears. Visually, most patches exhibit a distinct vertical boundary separating a bright region (the face) from a dark region (the ear), creating a consistent light/dark split.",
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
| 1 | 906542 | 296 / 0352.png | 2.080 |
| 2 | 114035 | 037 / 0032.png | 1.866 |
| 3 | 1738307 | 571 / 0800.png | 1.855 |
| 4 | 476851 | 150 / 0160.png | 1.771 |
| 5 | 986867 | 322 / 0288.png | 1.762 |

#### Measured low-level similarities

- 5 of 6 patches are vivid in colour (Anchor, Match 1, Match 3, Match 4, Match 5); random groups reach this 1.1% of the time.
- 5 of 6 patches are split into a light and a dark region (Anchor, Match 1, Match 2, Match 3, Match 5); random groups reach this 0.7% of the time.
- 5 of 6 patches have a straight, roughly vertical light/dark boundary, bright left and dark right (direction spread ±9°; Anchor, Match 1, Match 2, Match 3, Match 5); direction more consistent than in random groups, p < 0.001.

Beyond this, the patches are more alike than random patch groups (each p ≤ 0.012) in brightness (mostly mid-lightness) and colour.

Pattern (LLM): **Human Ear** — The patches share a semantic identity as human ears. Visually, most patches exhibit a distinct vertical boundary separating a bright region (the face) from a dark region (the ear), creating a consistent light/dark split.

Semantic similarity (LLM): Human ear

### Visual prototype P77 · activation 0.34

```json
{
  "Description of each patch": [
    {
      "Anchor": {
        "Semantic object or part (inside patch)": "Human ear",
        "Nearby objects (outside patch)": "Child's head, red shirt with cartoon print"
      }
    },
    {
      "Match 1": {
        "Semantic object or part (inside patch)": "Human eye",
        "Nearby objects (outside patch)": "Woman's face, dark hair"
      }
    },
    {
      "Match 2": {
        "Semantic object or part (inside patch)": "Human eye",
        "Nearby objects (outside patch)": "Woman's face, cap, pink shirt"
      }
    },
    {
      "Match 3": {
        "Semantic object or part (inside patch)": "Human eye",
        "Nearby objects (outside patch)": "Person's nose, eyebrow"
      }
    },
    {
      "Match 4": {
        "Semantic object or part (inside patch)": "Road surface",
        "Nearby objects (outside patch)": "White car, sky, trees"
      }
    },
    {
      "Match 5": {
        "Semantic object or part (inside patch)": "Human knee",
        "Nearby objects (outside patch)": "Person's leg, red railing"
      }
    }
  ],
  "Semantic similarity": "None",
  "Measured similarities used": [
    "5 of 6 patches are split into a light and a dark region (Anchor, Match 1, Match 2, Match 3, Match 5); random groups reach this 0.7% of the time.",
    "5 of 6 patches have a straight, roughly vertical light/dark boundary, bright left and dark right (direction spread ±11°; Anchor, Match 1, Match 2, Match 3, Match 5); direction more consistent than in random groups, p < 0.001."
  ],
  "Visual pattern title": "Vertical Light-to-Dark Boundary",
  "Description of the common visual pattern": "The majority of patches (Anchor, Match 1, Match 2, Match 3, Match 5) share a specific visual pattern characterized by a straight, roughly vertical boundary separating a bright region on the left from a dark region on the right. This pattern is statistically significant compared to random groups.",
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
| 1 | 1712052 | 565 / 0096.png | 2.015 |
| 2 | 1774548 | 586 / 0096.png | 1.975 |
| 3 | 1439199 | 474 / 0032.png | 1.825 |
| 4 | 1519859 | 502 / 0032.png | 1.784 |
| 5 | 313668 | 096 / 0096.png | 1.776 |

#### Measured low-level similarities

- 5 of 6 patches are split into a light and a dark region (Anchor, Match 1, Match 2, Match 3, Match 5); random groups reach this 0.7% of the time.
- 5 of 6 patches have a straight, roughly vertical light/dark boundary, bright left and dark right (direction spread ±11°; Anchor, Match 1, Match 2, Match 3, Match 5); direction more consistent than in random groups, p < 0.001.

Pattern (LLM): **Vertical Light-to-Dark Boundary** — The majority of patches (Anchor, Match 1, Match 2, Match 3, Match 5) share a specific visual pattern characterized by a straight, roughly vertical boundary separating a bright region on the left from a dark region on the right. This pattern is statistically significant compared to random groups.

Semantic similarity (LLM): None

### Visual prototype P512 · activation 0.29

```json
{
  "Description of each patch": [
    {
      "Anchor": {
        "Semantic object or part (inside patch)": "Human ear",
        "Nearby objects (outside patch)": "Child's head, red shirt with cartoon print"
      }
    },
    {
      "Match 1": {
        "Semantic object or part (inside patch)": "Animal snout/nose",
        "Nearby objects (outside patch)": "Brown fur, food"
      }
    },
    {
      "Match 2": {
        "Semantic object or part (inside patch)": "Animal snout/nose",
        "Nearby objects (outside patch)": "Lion, green foliage"
      }
    },
    {
      "Match 3": {
        "Semantic object or part (inside patch)": "Human nose",
        "Nearby objects (outside patch)": "Man's face, glasses, background interior"
      }
    },
    {
      "Match 4": {
        "Semantic object or part (inside patch)": "Human nose",
        "Nearby objects (outside patch)": "Man's face, cap, green foliage"
      }
    },
    {
      "Match 5": {
        "Semantic object or part (inside patch)": "Animal snout/nose",
        "Nearby objects (outside patch)": "Dark fur, blurry background"
      }
    }
  ],
  "Semantic similarity": "None",
  "Measured similarities used": [
    "4 of 6 patches are predominantly brown (Anchor, Match 1, Match 2, Match 3); random groups reach this 0.3% of the time.",
    "Beyond this, the patches are more alike than random patch groups (each p ≤ 0.001) in light/dark boundary direction."
  ],
  "Visual pattern title": "Brown Facial Features",
  "Description of the common visual pattern": "The majority of the patches (4 out of 6) are predominantly brown and feature a facial part (nose or ear) with a consistent light/dark boundary direction.",
  "Supporting patches": [
    "Anchor",
    "Match 1",
    "Match 2",
    "Match 3"
  ],
  "Non-supporting patches": [
    "Match 4",
    "Match 5"
  ]
}
```

| Match number | Node | Video / frame | Similarity |
| --- | --- | --- | --- |
| 1 | 1193723 | 392 / 0032.png | 2.033 |
| 2 | 1784675 | 590 / 0224.png | 2.005 |
| 3 | 658597 | 211 / 0352.png | 1.896 |
| 4 | 152936 | 048 / 0032.png | 1.790 |
| 5 | 218265 | 066 / 0096.png | 1.777 |

#### Measured low-level similarities

- 4 of 6 patches are predominantly brown (Anchor, Match 1, Match 2, Match 3); random groups reach this 0.3% of the time.

Beyond this, the patches are more alike than random patch groups (each p ≤ 0.001) in light/dark boundary direction.

Pattern (LLM): **Brown Facial Features** — The majority of the patches (4 out of 6) are predominantly brown and feature a facial part (nose or ear) with a consistent light/dark boundary direction.

Semantic similarity (LLM): None

### Temporal evidence

Unavailable: Temporal graph not found: /data/quantization/zaima/videosal_datasets/dhf1k/explanation_graphs/temporal_prototypes_stage3/graph.sqlite.

### Explanation

**The strongest single reason this patch stands out is that it looks like “Vertical Light-to-Dark Boundary”, which stands out more here than it would alone.**

| What the concept gate responds to | Share of the patch's score |
| --- | --- |
| Vertical Light-to-Dark Boundary (P77) | 41% |
| Brown Facial Features (P512) | 40% |
| Human Ear (P48) | 18% |
| Everything else (includes 1% from temporal concepts and position) | 1% |

The rest of the scene makes this pattern stand out more in this patch.

Similar patch that ranks lower, cell (7, 17): It shows the same pattern but ranks lower. The biggest difference: its other visual patterns add less.

This figure explains what the model's concept gate (stage 4) highlights. Later stages of the model also shape the final saliency map.

#### Numbers behind the figure

**How the stage-3 gate is computed**

1. Score each concept: a concept scores higher when it stands out on its own (u), stands out in this scene (c), or matches the patch closely (a)

$$z_{ij} = \frac{u_{ij} + \lambda c_{ij}}{\tau} + \log a_{ij}$$

2. Compare across the frame: each source shares out a fixed total over all patches, so if one patch gains, the others lose (s is vis or tmp; the position prior is a learned map, the same for every video)

$$M_s(i) = \frac{\sum_j \exp(z_{ij})}{\sum_{p,k} \exp(z_{pk})}$$

3. Decide what to rely on: a small network reads the patch's concepts and how well they match (r) and weights the three sources; the weights add up to 1

$$(w_{\mathrm{vis}}, w_{\mathrm{tmp}}, w_{\mathrm{pos}}) = \mathrm{softmax}(\mathrm{MLP}(r_i))$$

4. Multiply and add up: HW is the number of patches, so a gate of 1.0 is the average patch (the M values in the tables already include it)

$$G_4(i) = HW\,(w_{\mathrm{vis}} M_{\mathrm{vis}} + w_{\mathrm{tmp}} M_{\mathrm{tmp}} + w_{\mathrm{pos}} M_{\mathrm{pos}})$$

**This patch in detail**

Stage-4 gate: 8.97× frame average → Activated visual concept saliency: 99% of the gate (w 0.99) → P77: 41% of M_vis → Above the frame average mostly through: unary score

Stage-3 gate rank 7 of 336; final saliency rank 5 of 336.

| | Visual concept | Temporal concept | Position |
| --- | --- | --- | --- |
| Source-derived saliency M | 9.01 (98th pct) | 5.05 (97th pct) | — (—) |
| Contribution weight w | 0.99 | 0.01 | 0.00 |
| Significant (w > 1/3) | ☑ | ☐ | ☐ |
| w·M | 8.93 | 0.05 | 0.00 |
| Share of the gate | 99% | 1% | 0% |

Stage-3 gate = Σ w·M = 8.97× frame average.

#### Visual concept scoring sheet

| Concept | Activation a (decoder) | Unary score, percentile in this frame | Unary score across the dataset (mean ± std of its patches' frame percentiles) | Contextual score, percentile in this frame | Share of M_vis at this patch | Contribution to the gate (gate units) |
| --- | --- | --- | --- | --- | --- | --- |
| P77 | 0.34 | 98th pct | 99th pct ± 1 | 98th pct | 41% | 3.702 |
| P512 | 0.29 | 99th pct | 99th pct ± 0 | 99th pct | 41% | 3.625 |
| P48 | 0.37 | 94th pct | 98th pct ± 1 | 94th pct | 18% | 1.601 |
| **Total w·M** | | | | | M 9.01 × w 0.99 | **8.927** |

*Patches with a higher M_vis that the model ranks below this patch*

| Cell | w_vis | w_tmp | w_pos | M_vis | M_tmp | M_pos | Gate | Reason |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| (2, 13) | 0.99 | 0.01 | 0.00 | 10.61 | 12.71 | — | 10.62 | Ranked above this patch at stage 4, but lowered by later decoder stages (not concept-based). |
| (10, 11) | 0.99 | 0.01 | 0.00 | 9.13 | 1.76 | — | 9.03 | Ranked above this patch at stage 4, but lowered by later decoder stages (not concept-based). |

Explanation size: 3 of 7 gate terms cover 90% of this patch's gate.

## Anchor 61690: cell (8, 10)

Video 020 · frame 32 (0032.png)

![Anchor](crops/anchor_61690.png)

### Visual prototype P48 · activation 0.52

```json
{
  "Description of each patch": [
    {
      "Anchor": {
        "Semantic object or part (inside patch)": "Human hair (top of head)",
        "Nearby objects (outside patch)": "Child's face, red patterned background"
      }
    },
    {
      "Match 1": {
        "Semantic object or part (inside patch)": "Human mouth",
        "Nearby objects (outside patch)": "Sunglasses, nose, chin"
      }
    },
    {
      "Match 2": {
        "Semantic object or part (inside patch)": "Guitar fretboard (frets)",
        "Nearby objects (outside patch)": "Guitar body, strings, hand"
      }
    },
    {
      "Match 3": {
        "Semantic object or part (inside patch)": "Drum stand (metal pole)",
        "Nearby objects (outside patch)": "Drum kit, cymbals, stage lighting"
      }
    },
    {
      "Match 4": {
        "Semantic object or part (inside patch)": "Skateboard wheel",
        "Nearby objects (outside patch)": "Skateboard deck, shoe, concrete ground"
      }
    },
    {
      "Match 5": {
        "Semantic object or part (inside patch)": "Drum rim (metal edge)",
        "Nearby objects (outside patch)": "Drum head, drum shell, hand"
      }
    }
  ],
  "Semantic similarity": "None",
  "Measured similarities used": [
    "4 of 6 patches have a gently curved or angled, roughly diagonal (\\) light/dark boundary, bright lower left and dark upper right (direction spread ±18°; Anchor, Match 2, Match 3, Match 4); direction more consistent than in random groups, p < 0.001.",
    "Beyond this, the patches are more alike than random patch groups (each p ≤ 0.005) in texture scale."
  ],
  "Visual pattern title": "Diagonal Light/Dark Boundary",
  "Description of the common visual pattern": "A visual pattern characterized by a gently curved or angled boundary running diagonally from the lower-left to the upper-right. This boundary separates a bright area in the lower-left from a dark area in the upper-right, a feature shared by the Anchor, Match 2, Match 3, and Match 4.",
  "Supporting patches": [
    "Anchor",
    "Match 2",
    "Match 3",
    "Match 4"
  ],
  "Non-supporting patches": [
    "Match 1",
    "Match 5"
  ]
}
```

| Match number | Node | Video / frame | Similarity |
| --- | --- | --- | --- |
| 1 | 309560 | 095 / 0224.png | 2.113 |
| 2 | 282829 | 085 / 0160.png | 2.044 |
| 3 | 1273013 | 417 / 0736.png | 2.014 |
| 4 | 1696041 | 559 / 0352.png | 2.008 |
| 5 | 443098 | 140 / 0288.png | 1.998 |

#### Measured low-level similarities

- 4 of 6 patches have a gently curved or angled, roughly diagonal (\) light/dark boundary, bright lower left and dark upper right (direction spread ±18°; Anchor, Match 2, Match 3, Match 4); direction more consistent than in random groups, p < 0.001.

Beyond this, the patches are more alike than random patch groups (each p ≤ 0.005) in texture scale.

Pattern (LLM): **Diagonal Light/Dark Boundary** — A visual pattern characterized by a gently curved or angled boundary running diagonally from the lower-left to the upper-right. This boundary separates a bright area in the lower-left from a dark area in the upper-right, a feature shared by the Anchor, Match 2, Match 3, and Match 4.

Semantic similarity (LLM): None

### Visual prototype P499 · activation 0.26

```json
{
  "Description of each patch": [
    {
      "Anchor": {
        "Semantic object or part (inside patch)": "Hair",
        "Nearby objects (outside patch)": "Child's face, red patterned fabric"
      }
    },
    {
      "Match 1": {
        "Semantic object or part (inside patch)": "Hair",
        "Nearby objects (outside patch)": "Dark clothing, blurry background"
      }
    },
    {
      "Match 2": {
        "Semantic object or part (inside patch)": "Hair",
        "Nearby objects (outside patch)": "White fabric, dark clothing"
      }
    },
    {
      "Match 3": {
        "Semantic object or part (inside patch)": "Hair",
        "Nearby objects (outside patch)": "Person's arm, white wall"
      }
    },
    {
      "Match 4": {
        "Semantic object or part (inside patch)": "Hair",
        "Nearby objects (outside patch)": "Dark clothing, blurry background"
      }
    },
    {
      "Match 5": {
        "Semantic object or part (inside patch)": "Hair",
        "Nearby objects (outside patch)": "Blue fabric, blurry background"
      }
    }
  ],
  "Semantic similarity": "Human hair",
  "Measured similarities used": [
    "6 of 6 patches are split into a light and a dark region (Anchor, Match 1, Match 2, Match 3, Match 4, Match 5); random groups reach this <0.1% of the time.",
    "6 of 6 patches have a straight, roughly diagonal (\\) light/dark boundary, bright lower left and dark upper right (direction spread ±11°; Anchor, Match 1, Match 2, Match 3, Match 4, Match 5); direction more consistent than in random groups, p < 0.001."
  ],
  "Visual pattern title": "Diagonal Hair Boundary",
  "Description of the common visual pattern": "All patches contain a section of human hair characterized by a straight, roughly diagonal boundary separating a bright lower-left region from a dark upper-right region.",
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
| 1 | 679021 | 216 / 0800.png | 2.276 |
| 2 | 1684494 | 556 / 0288.png | 2.224 |
| 3 | 1517169 | 500 / 0352.png | 2.220 |
| 4 | 1365087 | 446 / 0736.png | 2.205 |
| 5 | 553954 | 173 / 0544.png | 2.181 |

#### Measured low-level similarities

- 6 of 6 patches are split into a light and a dark region (Anchor, Match 1, Match 2, Match 3, Match 4, Match 5); random groups reach this <0.1% of the time.
- 6 of 6 patches have a straight, roughly diagonal (\) light/dark boundary, bright lower left and dark upper right (direction spread ±11°; Anchor, Match 1, Match 2, Match 3, Match 4, Match 5); direction more consistent than in random groups, p < 0.001.

Pattern (LLM): **Diagonal Hair Boundary** — All patches contain a section of human hair characterized by a straight, roughly diagonal boundary separating a bright lower-left region from a dark upper-right region.

Semantic similarity (LLM): Human hair

### Visual prototype P361 · activation 0.22

```json
{
  "Description of each patch": [
    {
      "Anchor": {
        "Semantic object or part (inside patch)": "Hair",
        "Nearby objects (outside patch)": "Child's face, red patterned fabric"
      }
    },
    {
      "Match 1": {
        "Semantic object or part (inside patch)": "Tire",
        "Nearby objects (outside patch)": "Yellow construction vehicle, dirt ground"
      }
    },
    {
      "Match 2": {
        "Semantic object or part (inside patch)": "Purple background",
        "Nearby objects (outside patch)": "Person on stage"
      }
    },
    {
      "Match 3": {
        "Semantic object or part (inside patch)": "Ground",
        "Nearby objects (outside patch)": "Rocks, dirt"
      }
    },
    {
      "Match 4": {
        "Semantic object or part (inside patch)": "Skin",
        "Nearby objects (outside patch)": "Bodies of people"
      }
    },
    {
      "Match 5": {
        "Semantic object or part (inside patch)": "Skin",
        "Nearby objects (outside patch)": "Fur, dark background"
      }
    }
  ],
  "Semantic similarity": "None",
  "Measured similarities used": [
    "4 of 6 patches have a gently curved or angled, roughly diagonal (\\) light/dark boundary, bright lower left and dark upper right (direction spread ±12°; Anchor, Match 1, Match 4, Match 5); direction more consistent than in random groups, p < 0.001.",
    "Beyond this, the patches are more alike than random patch groups (each p ≤ 0.006) in fine edge direction."
  ],
  "Visual pattern title": "Diagonal Light-Dark Boundary",
  "Description of the common visual pattern": "A visual pattern characterized by a gently curved or angled, roughly diagonal boundary separating a bright lower-left area from a dark upper-right area. This pattern is present in the Anchor, Match 1, Match 4, and Match 5 patches.",
  "Supporting patches": [
    "Anchor",
    "Match 1",
    "Match 4",
    "Match 5"
  ],
  "Non-supporting patches": [
    "Match 2",
    "Match 3"
  ]
}
```

| Match number | Node | Video / frame | Similarity |
| --- | --- | --- | --- |
| 1 | 1753428 | 577 / 0608.png | 2.177 |
| 2 | 1270619 | 417 / 0288.png | 2.108 |
| 3 | 1207766 | 395 / 0480.png | 2.104 |
| 4 | 255876 | 076 / 0672.png | 2.084 |
| 5 | 1258547 | 411 / 0416.png | 2.073 |

#### Measured low-level similarities

- 4 of 6 patches have a gently curved or angled, roughly diagonal (\) light/dark boundary, bright lower left and dark upper right (direction spread ±12°; Anchor, Match 1, Match 4, Match 5); direction more consistent than in random groups, p < 0.001.

Beyond this, the patches are more alike than random patch groups (each p ≤ 0.006) in fine edge direction.

Pattern (LLM): **Diagonal Light-Dark Boundary** — A visual pattern characterized by a gently curved or angled, roughly diagonal boundary separating a bright lower-left area from a dark upper-right area. This pattern is present in the Anchor, Match 1, Match 4, and Match 5 patches.

Semantic similarity (LLM): None

### Temporal evidence

Unavailable: Temporal graph not found: /data/quantization/zaima/videosal_datasets/dhf1k/explanation_graphs/temporal_prototypes_stage3/graph.sqlite.

### Explanation

**The strongest reason the concept gate gives for this patch is that it looks like “Diagonal Light/Dark Boundary”, which stands out more here than it would alone.**

Concepts explain only part of this patch. The concept gate does not rank it among the frame's top 11, so later stages of the model raised it.

| What the concept gate responds to | Share of the patch's score |
| --- | --- |
| Diagonal Light/Dark Boundary (P48) | 68% |
| Diagonal Hair Boundary (P499) | 16% |
| Diagonal Light-Dark Boundary (P361) | 15% |
| Everything else (includes 1% from temporal concepts and position) | 1% |

The rest of the scene makes this pattern stand out more in this patch.

Similar patch that ranks lower, cell (12, 16): It shows the same pattern. Later stages of the model rank it lower, which this figure does not explain.

This figure explains what the model's concept gate (stage 4) highlights. Later stages of the model also shape the final saliency map.

#### Numbers behind the figure

**How the stage-3 gate is computed**

1. Score each concept: a concept scores higher when it stands out on its own (u), stands out in this scene (c), or matches the patch closely (a)

$$z_{ij} = \frac{u_{ij} + \lambda c_{ij}}{\tau} + \log a_{ij}$$

2. Compare across the frame: each source shares out a fixed total over all patches, so if one patch gains, the others lose (s is vis or tmp; the position prior is a learned map, the same for every video)

$$M_s(i) = \frac{\sum_j \exp(z_{ij})}{\sum_{p,k} \exp(z_{pk})}$$

3. Decide what to rely on: a small network reads the patch's concepts and how well they match (r) and weights the three sources; the weights add up to 1

$$(w_{\mathrm{vis}}, w_{\mathrm{tmp}}, w_{\mathrm{pos}}) = \mathrm{softmax}(\mathrm{MLP}(r_i))$$

4. Multiply and add up: HW is the number of patches, so a gate of 1.0 is the average patch (the M values in the tables already include it)

$$G_4(i) = HW\,(w_{\mathrm{vis}} M_{\mathrm{vis}} + w_{\mathrm{tmp}} M_{\mathrm{tmp}} + w_{\mathrm{pos}} M_{\mathrm{pos}})$$

**This patch in detail**

Stage-4 gate: 3.60× frame average → Activated visual concept saliency: 99% of the gate (w 0.99) → P48: 69% of M_vis → Above the frame average mostly through: unary score

Stage-3 gate rank 26 of 336; final saliency rank 6 of 336; not among the stage-3 top 11 (final rank set after stage 3).

| | Visual concept | Temporal concept | Position |
| --- | --- | --- | --- |
| Source-derived saliency M | 3.58 (92th pct) | 5.05 (98th pct) | — (—) |
| Contribution weight w | 0.99 | 0.01 | 0.00 |
| Significant (w > 1/3) | ☑ | ☐ | ☐ |
| w·M | 3.55 | 0.04 | 0.00 |
| Share of the gate | 99% | 1% | 0% |

Stage-3 gate = Σ w·M = 3.60× frame average.

#### Visual concept scoring sheet

| Concept | Activation a (decoder) | Unary score, percentile in this frame | Unary score across the dataset (mean ± std of its patches' frame percentiles) | Contextual score, percentile in this frame | Share of M_vis at this patch | Contribution to the gate (gate units) |
| --- | --- | --- | --- | --- | --- | --- |
| P48 | 0.52 | 95th pct | 98th pct ± 1 | 95th pct | 69% | 2.436 |
| P499 | 0.26 | 89th pct | 96th pct ± 2 | 86th pct | 16% | 0.570 |
| P361 | 0.22 | 90th pct | 96th pct ± 1 | 89th pct | 15% | 0.544 |
| **Total w·M** | | | | | M 3.58 × w 0.99 | **3.550** |

*Patches with a higher M_vis that the model ranks below this patch*

| Cell | w_vis | w_tmp | w_pos | M_vis | M_tmp | M_pos | Gate | Reason |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| (2, 13) | 0.99 | 0.01 | 0.00 | 10.61 | 12.71 | — | 10.62 | Ranked above this patch at stage 4, but lowered by later decoder stages (not concept-based). |
| (10, 11) | 0.99 | 0.01 | 0.00 | 9.13 | 1.76 | — | 9.03 | Ranked above this patch at stage 4, but lowered by later decoder stages (not concept-based). |
| (2, 12) | 0.99 | 0.01 | 0.00 | 8.76 | 12.71 | — | 8.79 | Ranked above this patch at stage 4, but lowered by later decoder stages (not concept-based). |
| (10, 8) | 0.99 | 0.01 | 0.00 | 8.50 | 3.74 | — | 8.46 | Ranked above this patch at stage 4, but lowered by later decoder stages (not concept-based). |
| (3, 14) | 0.99 | 0.01 | 0.00 | 7.89 | 4.63 | — | 7.85 | Ranked above this patch at stage 4, but lowered by later decoder stages (not concept-based). |
| (2, 14) | 0.99 | 0.01 | 0.00 | 7.83 | 4.63 | — | 7.80 | Ranked above this patch at stage 4, but lowered by later decoder stages (not concept-based). |
| (7, 17) | 0.99 | 0.01 | 0.00 | 7.77 | 1.07 | — | 7.68 | Ranked above this patch at stage 4, but lowered by later decoder stages (not concept-based). |
| (8, 9) | 0.98 | 0.02 | 0.00 | 7.23 | 1.50 | — | 7.11 | Ranked above this patch at stage 4, but lowered by later decoder stages (not concept-based). |
| (7, 7) | 0.99 | 0.01 | 0.00 | 6.18 | 1.86 | — | 6.12 | Ranked above this patch at stage 4, but lowered by later decoder stages (not concept-based). |
| (7, 6) | 0.99 | 0.01 | 0.00 | 6.14 | 1.86 | — | 6.08 | Ranked above this patch at stage 4, but lowered by later decoder stages (not concept-based). |
| (7, 18) | 0.98 | 0.02 | 0.00 | 5.75 | 0.64 | — | 5.67 | Ranked above this patch at stage 4, but lowered by later decoder stages (not concept-based). |
| (8, 17) | 0.98 | 0.02 | 0.00 | 5.61 | 0.50 | — | 5.49 | Ranked above this patch at stage 4, but lowered by later decoder stages (not concept-based). |
| (3, 15) | 0.99 | 0.01 | 0.00 | 5.24 | 4.63 | — | 5.23 | Ranked above this patch at stage 4, but lowered by later decoder stages (not concept-based). |
| (8, 11) | 0.99 | 0.01 | 0.00 | 5.22 | 5.05 | — | 5.22 | Ranked above this patch at stage 4, but lowered by later decoder stages (not concept-based). |
| (13, 16) | 0.99 | 0.01 | 0.00 | 4.96 | 1.12 | — | 4.91 | Ranked above this patch at stage 4, but lowered by later decoder stages (not concept-based). |
| (9, 8) | 0.98 | 0.02 | 0.00 | 4.80 | 1.49 | — | 4.73 | Ranked above this patch at stage 4, but lowered by later decoder stages (not concept-based). |
| (13, 17) | 0.99 | 0.01 | 0.00 | 4.70 | 1.12 | — | 4.65 | Ranked above this patch at stage 4, but lowered by later decoder stages (not concept-based). |
| (8, 6) | 0.99 | 0.01 | 0.00 | 4.57 | 3.21 | — | 4.56 | Ranked above this patch at stage 4, but lowered by later decoder stages (not concept-based). |
| (10, 12) | 0.99 | 0.01 | 0.00 | 4.13 | 5.97 | — | 4.15 | Ranked above this patch at stage 4, but lowered by later decoder stages (not concept-based). |
| (12, 16) | 0.99 | 0.01 | 0.00 | 3.92 | 1.12 | — | 3.88 | Ranked above this patch at stage 4, but lowered by later decoder stages (not concept-based). |

Explanation size: 3 of 7 gate terms cover 90% of this patch's gate.

## Anchor 61739: cell (10, 11)

Video 020 · frame 32 (0032.png)

![Anchor](crops/anchor_61739.png)

### Visual prototype P35 · activation 0.40

```json
{
  "Description of each patch": [
    {
      "Anchor": {
        "Semantic object or part (inside patch)": "Human ear",
        "Nearby objects (outside patch)": "Child's head, purple shirt, red shirt"
      }
    },
    {
      "Match 1": {
        "Semantic object or part (inside patch)": "Knife blade",
        "Nearby objects (outside patch)": "Food, hand"
      }
    },
    {
      "Match 2": {
        "Semantic object or part (inside patch)": "Human neck",
        "Nearby objects (outside patch)": "Mouth, chin, hair"
      }
    },
    {
      "Match 3": {
        "Semantic object or part (inside patch)": "Animal leg",
        "Nearby objects (outside patch)": "Saddle, rider, ground"
      }
    },
    {
      "Match 4": {
        "Semantic object or part (inside patch)": "Human arm",
        "Nearby objects (outside patch)": "Torso, legs, blue mat"
      }
    },
    {
      "Match 5": {
        "Semantic object or part (inside patch)": "Water surface",
        "Nearby objects (outside patch)": "Swimmer, pool edge"
      }
    }
  ],
  "Semantic similarity": "None",
  "Measured similarities used": [
    "4 of 6 patches are predominantly brown (Anchor, Match 2, Match 3, Match 4); random groups reach this 0.3% of the time.",
    "Beyond this, the patches are more alike than random patch groups (each p ≤ 0.001) in light/dark boundary direction."
  ],
  "Visual pattern title": "Brown Skin and Texture",
  "Description of the common visual pattern": "The majority of the patches (Anchor, Match 2, Match 3, and Match 4) are predominantly brown and share a consistent light/dark boundary direction, likely corresponding to the lighting on skin or fur.",
  "Supporting patches": [
    "Anchor",
    "Match 2",
    "Match 3",
    "Match 4"
  ],
  "Non-supporting patches": [
    "Match 1",
    "Match 5"
  ]
}
```

| Match number | Node | Video / frame | Similarity |
| --- | --- | --- | --- |
| 1 | 573085 | 180 / 0160.png | 2.168 |
| 2 | 1713132 | 565 / 0288.png | 2.156 |
| 3 | 726658 | 235 / 0480.png | 2.142 |
| 4 | 872433 | 285 / 0096.png | 2.094 |
| 5 | 837489 | 273 / 0032.png | 2.079 |

#### Measured low-level similarities

- 4 of 6 patches are predominantly brown (Anchor, Match 2, Match 3, Match 4); random groups reach this 0.3% of the time.

Beyond this, the patches are more alike than random patch groups (each p ≤ 0.001) in light/dark boundary direction.

Pattern (LLM): **Brown Skin and Texture** — The majority of the patches (Anchor, Match 2, Match 3, and Match 4) are predominantly brown and share a consistent light/dark boundary direction, likely corresponding to the lighting on skin or fur.

Semantic similarity (LLM): None

### Visual prototype P512 · activation 0.32

```json
{
  "Description of each patch": [
    {
      "Anchor": {
        "Semantic object or part (inside patch)": "Human ear",
        "Nearby objects (outside patch)": "Child's head, blue shirt, red shirt"
      }
    },
    {
      "Match 1": {
        "Semantic object or part (inside patch)": "Bird (likely a duck or similar waterfowl)",
        "Nearby objects (outside patch)": "Green grass, dark vertical object"
      }
    },
    {
      "Match 2": {
        "Semantic object or part (inside patch)": "Bird (likely a duck or similar waterfowl)",
        "Nearby objects (outside patch)": "Blonde hair, red background"
      }
    },
    {
      "Match 3": {
        "Semantic object or part (inside patch)": "Bird (likely a duck or similar waterfowl)",
        "Nearby objects (outside patch)": "Green foliage, blue feathers"
      }
    },
    {
      "Match 4": {
        "Semantic object or part (inside patch)": "Bird (likely a duck or similar waterfowl)",
        "Nearby objects (outside patch)": "Green grass, straw"
      }
    },
    {
      "Match 5": {
        "Semantic object or part (inside patch)": "Animal eye (likely a rhinoceros)",
        "Nearby objects (outside patch)": "Grey skin, animal snout"
      }
    }
  ],
  "Semantic similarity": "None",
  "Measured similarities used": [
    "Beyond this, the patches are more alike than random patch groups (each p ≤ 0.002) in light/dark boundary direction."
  ],
  "Visual pattern title": "None",
  "Description of the common visual pattern": "None",
  "Supporting patches": [],
  "Non-supporting patches": []
}
```

| Match number | Node | Video / frame | Similarity |
| --- | --- | --- | --- |
| 1 | 1122317 | 368 / 0544.png | 2.054 |
| 2 | 1653295 | 544 / 0672.png | 1.973 |
| 3 | 1677392 | 553 / 0608.png | 1.949 |
| 4 | 429595 | 133 / 0544.png | 1.941 |
| 5 | 1747956 | 575 / 0160.png | 1.851 |

#### Measured low-level similarities


Beyond this, the patches are more alike than random patch groups (each p ≤ 0.002) in light/dark boundary direction.

Pattern (LLM): **None** — None

Semantic similarity (LLM): None

### Visual prototype P532 · activation 0.28

```json
{
  "Description of each patch": [
    {
      "Anchor": {
        "Semantic object or part (inside patch)": "Human ear",
        "Nearby objects (outside patch)": "Child's head, blue shirt, red shirt"
      }
    },
    {
      "Match 1": {
        "Semantic object or part (inside patch)": "Animal fur/texture",
        "Nearby objects (outside patch)": "Blurred animal features, possibly a face"
      }
    },
    {
      "Match 2": {
        "Semantic object or part (inside patch)": "Dark fabric texture",
        "Nearby objects (outside patch)": "Grey fabric, white trim"
      }
    },
    {
      "Match 3": {
        "Semantic object or part (inside patch)": "Ground texture",
        "Nearby objects (outside patch)": "Rocks, dirt, debris"
      }
    },
    {
      "Match 4": {
        "Semantic object or part (inside patch)": "Animal fur/texture",
        "Nearby objects (outside patch)": "Elephant head, tusks, water"
      }
    },
    {
      "Match 5": {
        "Semantic object or part (inside patch)": "Animal fur/texture",
        "Nearby objects (outside patch)": "Person in white, trees"
      }
    }
  ],
  "Semantic similarity": "None",
  "Measured similarities used": [
    "Beyond this, the patches are more alike than random patch groups (each p ≤ 0.006) in brightness (mostly mid-lightness), colour, light/dark boundary direction and micro-texture."
  ],
  "Visual pattern title": "Mid-lightness Texture",
  "Description of the common visual pattern": "The patches share a visual pattern of mid-lightness brightness, similar color tones, and consistent micro-texture. They also exhibit similar light/dark boundary directions.",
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
| 1 | 1074340 | 352 / 0544.png | 1.910 |
| 2 | 320768 | 097 / 0544.png | 1.858 |
| 3 | 1816527 | 600 / 0160.png | 1.816 |
| 4 | 210495 | 063 / 0608.png | 1.777 |
| 5 | 1807454 | 597 / 0480.png | 1.776 |

#### Measured low-level similarities


Beyond this, the patches are more alike than random patch groups (each p ≤ 0.006) in brightness (mostly mid-lightness), colour, light/dark boundary direction and micro-texture.

Pattern (LLM): **Mid-lightness Texture** — The patches share a visual pattern of mid-lightness brightness, similar color tones, and consistent micro-texture. They also exhibit similar light/dark boundary directions.

Semantic similarity (LLM): None

### Temporal evidence

Unavailable: Temporal graph not found: /data/quantization/zaima/videosal_datasets/dhf1k/explanation_graphs/temporal_prototypes_stage3/graph.sqlite.

### Explanation

**Of the reasons that can be described for this patch, the strongest is that it looks like “Brown Skin and Texture”, which stands out more here than it would alone.**

| What the concept gate responds to | Share of the patch's score |
| --- | --- |
| Brown Skin and Texture (P35) | 33% |
| Mid-lightness Texture (P532) | 22% |
| Lower part of the frame | 0% |
| Everything else | 45% |

The rest of the scene makes this pattern stand out more in this patch.

Similar patch that ranks lower, cell (7, 7): It shows the same pattern but ranks lower. The biggest difference: its other visual patterns add less.

This figure explains what the model's concept gate (stage 4) highlights. Later stages of the model also shape the final saliency map.

#### Numbers behind the figure

**How the stage-3 gate is computed**

1. Score each concept: a concept scores higher when it stands out on its own (u), stands out in this scene (c), or matches the patch closely (a)

$$z_{ij} = \frac{u_{ij} + \lambda c_{ij}}{\tau} + \log a_{ij}$$

2. Compare across the frame: each source shares out a fixed total over all patches, so if one patch gains, the others lose (s is vis or tmp; the position prior is a learned map, the same for every video)

$$M_s(i) = \frac{\sum_j \exp(z_{ij})}{\sum_{p,k} \exp(z_{pk})}$$

3. Decide what to rely on: a small network reads the patch's concepts and how well they match (r) and weights the three sources; the weights add up to 1

$$(w_{\mathrm{vis}}, w_{\mathrm{tmp}}, w_{\mathrm{pos}}) = \mathrm{softmax}(\mathrm{MLP}(r_i))$$

4. Multiply and add up: HW is the number of patches, so a gate of 1.0 is the average patch (the M values in the tables already include it)

$$G_4(i) = HW\,(w_{\mathrm{vis}} M_{\mathrm{vis}} + w_{\mathrm{tmp}} M_{\mathrm{tmp}} + w_{\mathrm{pos}} M_{\mathrm{pos}})$$

**This patch in detail**

Stage-4 gate: 9.03× frame average → Activated visual concept saliency: 100% of the gate (w 0.99) → P512: 45% of M_vis → Above the frame average mostly through: unary score

Stage-3 gate rank 6 of 336; final saliency rank 7 of 336.

| | Visual concept | Temporal concept | Position |
| --- | --- | --- | --- |
| Source-derived saliency M | 9.13 (98th pct) | 1.76 (79th pct) | — (—) |
| Contribution weight w | 0.99 | 0.01 | 0.00 |
| Significant (w > 1/3) | ☑ | ☐ | ☐ |
| w·M | 9.01 | 0.02 | 0.00 |
| Share of the gate | 100% | 0% | 0% |

Stage-3 gate = Σ w·M = 9.03× frame average.

#### Visual concept scoring sheet

| Concept | Activation a (decoder) | Unary score, percentile in this frame | Unary score across the dataset (mean ± std of its patches' frame percentiles) | Contextual score, percentile in this frame | Share of M_vis at this patch | Contribution to the gate (gate units) |
| --- | --- | --- | --- | --- | --- | --- |
| P512 | 0.32 | 99th pct | 99th pct ± 0 | 99th pct | 45% | 4.051 |
| P35 | 0.40 | 98th pct | 99th pct ± 1 | 97th pct | 33% | 2.981 |
| P532 | 0.28 | 96th pct | 98th pct ± 1 | 97th pct | 22% | 1.974 |
| **Total w·M** | | | | | M 9.13 × w 0.99 | **9.006** |

*Patches with a higher M_vis that the model ranks below this patch*

| Cell | w_vis | w_tmp | w_pos | M_vis | M_tmp | M_pos | Gate | Reason |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| (2, 13) | 0.99 | 0.01 | 0.00 | 10.61 | 12.71 | — | 10.62 | Ranked above this patch at stage 4, but lowered by later decoder stages (not concept-based). |

Explanation size: 3 of 7 gate terms cover 90% of this patch's gate.

## Anchor 61689: cell (8, 9)

Video 020 · frame 32 (0032.png)

![Anchor](crops/anchor_61689.png)

### Visual prototype P48 · activation 0.38

```json
{
  "Description of each patch": [
    {
      "Anchor": {
        "Semantic object or part (inside patch)": "Skin (cheek/face)",
        "Nearby objects (outside patch)": "Red clothing, another person's face"
      }
    },
    {
      "Match 1": {
        "Semantic object or part (inside patch)": "Skin (foot/ankle)",
        "Nearby objects (outside patch)": "Shoe, skateboard wheel"
      }
    },
    {
      "Match 2": {
        "Semantic object or part (inside patch)": "Skin (neck/shoulder)",
        "Nearby objects (outside patch)": "Grey jacket, white shirt"
      }
    },
    {
      "Match 3": {
        "Semantic object or part (inside patch)": "Skin (finger/hand)",
        "Nearby objects (outside patch)": "Fishing reel"
      }
    },
    {
      "Match 4": {
        "Semantic object or part (inside patch)": "Skin (arm/shoulder)",
        "Nearby objects (outside patch)": "Ladder, blue sky"
      }
    },
    {
      "Match 5": {
        "Semantic object or part (inside patch)": "Skin (chin/neck)",
        "Nearby objects (outside patch)": "Sunglasses, pink top"
      }
    }
  ],
  "Semantic similarity": "Human skin",
  "Measured similarities used": [
    "Beyond this, the patches are more alike than random patch groups (each p ≤ 0.001) in light/dark boundary direction."
  ],
  "Visual pattern title": "Human Skin Texture",
  "Description of the common visual pattern": "The majority of the patches (Anchor, Match 1, Match 2, Match 3, Match 4, Match 5) contain close-up views of human skin. They share a visual pattern of organic texture with light/dark boundaries oriented roughly horizontally or diagonally, consistent with the measured low-level similarities.",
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
| 1 | 1696041 | 559 / 0352.png | 2.227 |
| 2 | 1648862 | 543 / 0544.png | 2.081 |
| 3 | 318830 | 097 / 0160.png | 2.003 |
| 4 | 986867 | 322 / 0288.png | 1.884 |
| 5 | 309560 | 095 / 0224.png | 1.871 |

#### Measured low-level similarities


Beyond this, the patches are more alike than random patch groups (each p ≤ 0.001) in light/dark boundary direction.

Pattern (LLM): **Human Skin Texture** — The majority of the patches (Anchor, Match 1, Match 2, Match 3, Match 4, Match 5) contain close-up views of human skin. They share a visual pattern of organic texture with light/dark boundaries oriented roughly horizontally or diagonally, consistent with the measured low-level similarities.

Semantic similarity (LLM): Human skin

### Visual prototype P35 · activation 0.34

```json
{
  "Description of each patch": [
    {
      "Anchor": {
        "Semantic object or part (inside patch)": "Wall",
        "Nearby objects (outside patch)": "Children, red clothing"
      }
    },
    {
      "Match 1": {
        "Semantic object or part (inside patch)": "Skin (Human Arm)",
        "Nearby objects (outside patch)": "Human torso, blue surface"
      }
    },
    {
      "Match 2": {
        "Semantic object or part (inside patch)": "Ground (Dirt/Sand)",
        "Nearby objects (outside patch)": "Dark shadow, textured surface"
      }
    },
    {
      "Match 3": {
        "Semantic object or part (inside patch)": "Vehicle (Car)",
        "Nearby objects (outside patch)": "Bright light, dark surroundings"
      }
    },
    {
      "Match 4": {
        "Semantic object or part (inside patch)": "Floor (Wood)",
        "Nearby objects (outside patch)": "White cat, furniture"
      }
    },
    {
      "Match 5": {
        "Semantic object or part (inside patch)": "Skin (Human Torso)",
        "Nearby objects (outside patch)": "Black bikini bottom, hand"
      }
    }
  ],
  "Semantic similarity": "None",
  "Measured similarities used": [],
  "Visual pattern title": "None",
  "Description of the common visual pattern": "None",
  "Supporting patches": [],
  "Non-supporting patches": []
}
```

| Match number | Node | Video / frame | Similarity |
| --- | --- | --- | --- |
| 1 | 872433 | 285 / 0096.png | 1.845 |
| 2 | 1692563 | 558 / 0352.png | 1.837 |
| 3 | 653649 | 209 / 0480.png | 1.814 |
| 4 | 1400241 | 460 / 0096.png | 1.809 |
| 5 | 26290 | 010 / 0096.png | 1.711 |

#### Measured low-level similarities

None beyond chance.

Pattern (LLM): **None** — None

Semantic similarity (LLM): None

### Visual prototype P77 · activation 0.28

```json
{
  "Description of each patch": [
    {
      "Anchor": {
        "Semantic object or part (inside patch)": "Background wall",
        "Nearby objects (outside patch)": "Children's heads, red clothing"
      }
    },
    {
      "Match 1": {
        "Semantic object or part (inside patch)": "Background wall",
        "Nearby objects (outside patch)": "Child's face, arm"
      }
    },
    {
      "Match 2": {
        "Semantic object or part (inside patch)": "Human eye",
        "Nearby objects (outside patch)": "Eyebrow, nose, face"
      }
    },
    {
      "Match 3": {
        "Semantic object or part (inside patch)": "Human finger",
        "Nearby objects (outside patch)": "Hand, piano keys"
      }
    },
    {
      "Match 4": {
        "Semantic object or part (inside patch)": "Wall/Door surface",
        "Nearby objects (outside patch)": "White object, blue object"
      }
    },
    {
      "Match 5": {
        "Semantic object or part (inside patch)": "Leg/Pants",
        "Nearby objects (outside patch)": "Snow, railing"
      }
    }
  ],
  "Semantic similarity": "None",
  "Measured similarities used": [
    "Beyond this, the patches are more alike than random patch groups (each p ≤ 0.005) in edge density (mostly moderate edges)."
  ],
  "Visual pattern title": "None",
  "Description of the common visual pattern": "None",
  "Supporting patches": [],
  "Non-supporting patches": []
}
```

| Match number | Node | Video / frame | Similarity |
| --- | --- | --- | --- |
| 1 | 668122 | 213 / 0544.png | 1.973 |
| 2 | 1439199 | 474 / 0032.png | 1.969 |
| 3 | 466215 | 146 / 0672.png | 1.905 |
| 4 | 1614638 | 532 / 0416.png | 1.898 |
| 5 | 313668 | 096 / 0096.png | 1.878 |

#### Measured low-level similarities


Beyond this, the patches are more alike than random patch groups (each p ≤ 0.005) in edge density (mostly moderate edges).

Pattern (LLM): **None** — None

Semantic similarity (LLM): None

### Temporal evidence

Unavailable: Temporal graph not found: /data/quantization/zaima/videosal_datasets/dhf1k/explanation_graphs/temporal_prototypes_stage3/graph.sqlite.

### Explanation

**Of the reasons that can be described, the strongest the concept gate gives for this patch is that it looks like “Human Skin Texture”, which stands out more here than it would alone.**

Concepts explain only part of this patch. The concept gate does not rank it among the frame's top 11, so later stages of the model raised it.

| What the concept gate responds to | Share of the patch's score |
| --- | --- |
| Human Skin Texture (P48) | 23% |
| Lower left of the frame | 0% |
| Everything else | 77% |

The rest of the scene makes this pattern stand out more in this patch.

Similar patch that ranks lower, cell (12, 16): It shows the same pattern but ranks lower. The biggest difference: its other visual patterns add less.

This figure explains what the model's concept gate (stage 4) highlights. Later stages of the model also shape the final saliency map.

#### Numbers behind the figure

**How the stage-3 gate is computed**

1. Score each concept: a concept scores higher when it stands out on its own (u), stands out in this scene (c), or matches the patch closely (a)

$$z_{ij} = \frac{u_{ij} + \lambda c_{ij}}{\tau} + \log a_{ij}$$

2. Compare across the frame: each source shares out a fixed total over all patches, so if one patch gains, the others lose (s is vis or tmp; the position prior is a learned map, the same for every video)

$$M_s(i) = \frac{\sum_j \exp(z_{ij})}{\sum_{p,k} \exp(z_{pk})}$$

3. Decide what to rely on: a small network reads the patch's concepts and how well they match (r) and weights the three sources; the weights add up to 1

$$(w_{\mathrm{vis}}, w_{\mathrm{tmp}}, w_{\mathrm{pos}}) = \mathrm{softmax}(\mathrm{MLP}(r_i))$$

4. Multiply and add up: HW is the number of patches, so a gate of 1.0 is the average patch (the M values in the tables already include it)

$$G_4(i) = HW\,(w_{\mathrm{vis}} M_{\mathrm{vis}} + w_{\mathrm{tmp}} M_{\mathrm{tmp}} + w_{\mathrm{pos}} M_{\mathrm{pos}})$$

**This patch in detail**

Stage-4 gate: 7.11× frame average → Activated visual concept saliency: 100% of the gate (w 0.98) → P77: 42% of M_vis → Above the frame average mostly through: unary score

Stage-3 gate rank 13 of 336; final saliency rank 8 of 336; not among the stage-3 top 11 (final rank set after stage 3).

| | Visual concept | Temporal concept | Position |
| --- | --- | --- | --- |
| Source-derived saliency M | 7.23 (96th pct) | 1.50 (78th pct) | — (—) |
| Contribution weight w | 0.98 | 0.02 | 0.00 |
| Significant (w > 1/3) | ☑ | ☐ | ☐ |
| w·M | 7.08 | 0.03 | 0.00 |
| Share of the gate | 100% | 0% | 0% |

Stage-3 gate = Σ w·M = 7.11× frame average.

#### Visual concept scoring sheet

| Concept | Activation a (decoder) | Unary score, percentile in this frame | Unary score across the dataset (mean ± std of its patches' frame percentiles) | Contextual score, percentile in this frame | Share of M_vis at this patch | Contribution to the gate (gate units) |
| --- | --- | --- | --- | --- | --- | --- |
| P77 | 0.28 | 98th pct | 99th pct ± 1 | 98th pct | 42% | 2.978 |
| P35 | 0.34 | 97th pct | 99th pct ± 1 | 96th pct | 35% | 2.450 |
| P48 | 0.38 | 94th pct | 98th pct ± 1 | 94th pct | 23% | 1.653 |
| **Total w·M** | | | | | M 7.23 × w 0.98 | **7.080** |

*Patches with a higher M_vis that the model ranks below this patch*

| Cell | w_vis | w_tmp | w_pos | M_vis | M_tmp | M_pos | Gate | Reason |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| (2, 13) | 0.99 | 0.01 | 0.00 | 10.61 | 12.71 | — | 10.62 | Ranked above this patch at stage 4, but lowered by later decoder stages (not concept-based). |
| (2, 12) | 0.99 | 0.01 | 0.00 | 8.76 | 12.71 | — | 8.79 | Ranked above this patch at stage 4, but lowered by later decoder stages (not concept-based). |
| (10, 8) | 0.99 | 0.01 | 0.00 | 8.50 | 3.74 | — | 8.46 | Ranked above this patch at stage 4, but lowered by later decoder stages (not concept-based). |
| (3, 14) | 0.99 | 0.01 | 0.00 | 7.89 | 4.63 | — | 7.85 | Ranked above this patch at stage 4, but lowered by later decoder stages (not concept-based). |
| (2, 14) | 0.99 | 0.01 | 0.00 | 7.83 | 4.63 | — | 7.80 | Ranked above this patch at stage 4, but lowered by later decoder stages (not concept-based). |
| (7, 17) | 0.99 | 0.01 | 0.00 | 7.77 | 1.07 | — | 7.68 | Ranked above this patch at stage 4, but lowered by later decoder stages (not concept-based). |

Explanation size: 3 of 7 gate terms cover 90% of this patch's gate.

## Anchor 61574: cell (3, 14)

Video 020 · frame 32 (0032.png)

![Anchor](crops/anchor_61574.png)

### Visual prototype P35 · activation 0.38

```json
{
  "Description of each patch": [
    {
      "Anchor": {
        "Semantic object or part (inside patch)": "Patterned fabric (cushion/pillow)",
        "Nearby objects (outside patch)": "A person with face paint, a red shirt"
      }
    },
    {
      "Match 1": {
        "Semantic object or part (inside patch)": "Patterned fabric (clothing)",
        "Nearby objects (outside patch)": "People wearing athletic wear (yellow tank top, white shirt)"
      }
    },
    {
      "Match 2": {
        "Semantic object or part (inside patch)": "Ground surface (dirt/road)",
        "Nearby objects (outside patch)": "Grass, a small dark object (possibly a bird or rock)"
      }
    },
    {
      "Match 3": {
        "Semantic object or part (inside patch)": "Dark surface (possibly a screen or object)",
        "Nearby objects (outside patch)": "Blurry background, indistinct shapes"
      }
    },
    {
      "Match 4": {
        "Semantic object or part (inside patch)": "Water surface",
        "Nearby objects (outside patch)": "A person wearing a helmet and tactical gear"
      }
    },
    {
      "Match 5": {
        "Semantic object or part (inside patch)": "Car body (side panel)",
        "Nearby objects (outside patch)": "A car window, side mirror"
      }
    }
  ],
  "Semantic similarity": "None",
  "Measured similarities used": [
    "6 of 6 patches have coarse texture (Anchor, Match 1, Match 2, Match 3, Match 4, Match 5); random groups reach this <0.1% of the time.",
    "6 of 6 patches have single-scale texture (Anchor, Match 1, Match 2, Match 3, Match 4, Match 5); random groups reach this <0.1% of the time.",
    "Beyond this, the patches are more alike than random patch groups (each p ≤ 0.006) in light/dark boundary direction."
  ],
  "Visual pattern title": "Coarse, Single-Scale Texture",
  "Description of the common visual pattern": "All patches share a coarse texture and single-scale texture structure, which is statistically rare for random groups. Additionally, they exhibit similar light/dark boundary directions.",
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
| 1 | 1103548 | 362 / 0608.png | 1.871 |
| 2 | 1786042 | 590 / 0480.png | 1.858 |
| 3 | 1026560 | 335 / 0416.png | 1.832 |
| 4 | 274355 | 082 / 0288.png | 1.780 |
| 5 | 765226 | 247 / 0288.png | 1.752 |

#### Measured low-level similarities

- 6 of 6 patches have coarse texture (Anchor, Match 1, Match 2, Match 3, Match 4, Match 5); random groups reach this <0.1% of the time.
- 6 of 6 patches have single-scale texture (Anchor, Match 1, Match 2, Match 3, Match 4, Match 5); random groups reach this <0.1% of the time.

Beyond this, the patches are more alike than random patch groups (each p ≤ 0.006) in light/dark boundary direction.

Pattern (LLM): **Coarse, Single-Scale Texture** — All patches share a coarse texture and single-scale texture structure, which is statistically rare for random groups. Additionally, they exhibit similar light/dark boundary directions.

Semantic similarity (LLM): None

### Visual prototype P77 · activation 0.32

```json
{
  "Description of each patch": [
    {
      "Anchor": {
        "Semantic object or part (inside patch)": "Patterned fabric (orange with blue leaves)",
        "Nearby objects (outside patch)": "A person with face paint, a red shirt"
      }
    },
    {
      "Match 1": {
        "Semantic object or part (inside patch)": "Muddy water surface",
        "Nearby objects (outside patch)": "Camouflage clothing, a hand"
      }
    },
    {
      "Match 2": {
        "Semantic object or part (inside patch)": "Green wall surface",
        "Nearby objects (outside patch)": "A white object, a blue object"
      }
    },
    {
      "Match 3": {
        "Semantic object or part (inside patch)": "Foliage / Leaves",
        "Nearby objects (outside patch)": "A baby, a fence"
      }
    },
    {
      "Match 4": {
        "Semantic object or part (inside patch)": "Muddy water surface",
        "Nearby objects (outside patch)": "A person in camouflage, a rock"
      }
    },
    {
      "Match 5": {
        "Semantic object or part (inside patch)": "Green plant stem",
        "Nearby objects (outside patch)": "A man's face, a room interior"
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
| 1 | 1114354 | 366 / 0160.png | 1.716 |
| 2 | 1614638 | 532 / 0416.png | 1.666 |
| 3 | 256451 | 076 / 0800.png | 1.597 |
| 4 | 1392131 | 457 / 0224.png | 1.568 |
| 5 | 657926 | 211 / 0224.png | 1.556 |

#### Measured low-level similarities

None beyond chance.

Pattern (LLM): **None** — No visual pattern is shared by strictly more than half of the images.

Semantic similarity (LLM): None

### Visual prototype P178 · activation 0.30

```json
{
  "Description of each patch": [
    {
      "Anchor": {
        "Semantic object or part (inside patch)": "Human ear",
        "Nearby objects (outside patch)": "Face, red shirt, patterned background"
      }
    },
    {
      "Match 1": {
        "Semantic object or part (inside patch)": "Human ear",
        "Nearby objects (outside patch)": "Gymnastics leotard, gym floor"
      }
    },
    {
      "Match 2": {
        "Semantic object or part (inside patch)": "Human ear",
        "Nearby objects (outside patch)": "Child's face, red shirt, railing"
      }
    },
    {
      "Match 3": {
        "Semantic object or part (inside patch)": "Human ear",
        "Nearby objects (outside patch)": "Man in suit, hands clasped, stage"
      }
    },
    {
      "Match 4": {
        "Semantic object or part (inside patch)": "Human ear",
        "Nearby objects (outside patch)": "Yellow and black striped background, blurry face"
      }
    },
    {
      "Match 5": {
        "Semantic object or part (inside patch)": "Human ear",
        "Nearby objects (outside patch)": "Hand, white cloth, green shirt"
      }
    }
  ],
  "Semantic similarity": "Human ear",
  "Measured similarities used": [
    "6 of 6 patches are vivid in colour",
    "5 of 6 patches are predominantly brown"
  ],
  "Visual pattern title": "Human Ear",
  "Description of the common visual pattern": "The patches share a vivid color palette and a predominantly brown tone. The common visual pattern is the human ear, which appears in all six images.",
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
| 1 | 171540 | 053 / 0480.png | 1.968 |
| 2 | 1068605 | 350 / 0736.png | 1.876 |
| 3 | 1501336 | 494 / 0288.png | 1.856 |
| 4 | 1467257 | 483 / 0288.png | 1.826 |
| 5 | 1053226 | 345 / 0544.png | 1.794 |

#### Measured low-level similarities

- 6 of 6 patches are vivid in colour (Anchor, Match 1, Match 2, Match 3, Match 4, Match 5); random groups reach this 0.1% of the time.
- 5 of 6 patches are predominantly brown (Anchor, Match 1, Match 2, Match 4, Match 5); random groups reach this <0.1% of the time.

Pattern (LLM): **Human Ear** — The patches share a vivid color palette and a predominantly brown tone. The common visual pattern is the human ear, which appears in all six images.

Semantic similarity (LLM): Human ear

### Temporal evidence

Unavailable: Temporal graph not found: /data/quantization/zaima/videosal_datasets/dhf1k/explanation_graphs/temporal_prototypes_stage3/graph.sqlite.

### Explanation

**Of the reasons that can be described for this patch, the strongest is that it looks like “Coarse, Single-Scale Texture”, which stands out more here than it would alone.**

| What the concept gate responds to | Share of the patch's score |
| --- | --- |
| Coarse, Single-Scale Texture (P35) | 37% |
| Human Ear (P178) | 19% |
| Upper right of the frame | 0% |
| Everything else (includes 1% from temporal concepts) | 44% |

The rest of the scene makes this pattern stand out more in this patch.

Similar patch that ranks lower, cell (7, 7): It shows the same pattern but ranks lower. The biggest difference: its other visual patterns add less.

This figure explains what the model's concept gate (stage 4) highlights. Later stages of the model also shape the final saliency map.

#### Numbers behind the figure

**How the stage-3 gate is computed**

1. Score each concept: a concept scores higher when it stands out on its own (u), stands out in this scene (c), or matches the patch closely (a)

$$z_{ij} = \frac{u_{ij} + \lambda c_{ij}}{\tau} + \log a_{ij}$$

2. Compare across the frame: each source shares out a fixed total over all patches, so if one patch gains, the others lose (s is vis or tmp; the position prior is a learned map, the same for every video)

$$M_s(i) = \frac{\sum_j \exp(z_{ij})}{\sum_{p,k} \exp(z_{pk})}$$

3. Decide what to rely on: a small network reads the patch's concepts and how well they match (r) and weights the three sources; the weights add up to 1

$$(w_{\mathrm{vis}}, w_{\mathrm{tmp}}, w_{\mathrm{pos}}) = \mathrm{softmax}(\mathrm{MLP}(r_i))$$

4. Multiply and add up: HW is the number of patches, so a gate of 1.0 is the average patch (the M values in the tables already include it)

$$G_4(i) = HW\,(w_{\mathrm{vis}} M_{\mathrm{vis}} + w_{\mathrm{tmp}} M_{\mathrm{tmp}} + w_{\mathrm{pos}} M_{\mathrm{pos}})$$

**This patch in detail**

Stage-4 gate: 7.85× frame average → Activated visual concept saliency: 99% of the gate (w 0.99) → P77: 44% of M_vis → Above the frame average mostly through: unary score

Stage-3 gate rank 10 of 336; final saliency rank 9 of 336.

| | Visual concept | Temporal concept | Position |
| --- | --- | --- | --- |
| Source-derived saliency M | 7.89 (97th pct) | 4.63 (96th pct) | — (—) |
| Contribution weight w | 0.99 | 0.01 | 0.00 |
| Significant (w > 1/3) | ☑ | ☐ | ☐ |
| w·M | 7.80 | 0.05 | 0.00 |
| Share of the gate | 99% | 1% | 0% |

Stage-3 gate = Σ w·M = 7.85× frame average.

#### Visual concept scoring sheet

| Concept | Activation a (decoder) | Unary score, percentile in this frame | Unary score across the dataset (mean ± std of its patches' frame percentiles) | Contextual score, percentile in this frame | Share of M_vis at this patch | Contribution to the gate (gate units) |
| --- | --- | --- | --- | --- | --- | --- |
| P77 | 0.32 | 98th pct | 99th pct ± 1 | 98th pct | 44% | 3.440 |
| P35 | 0.38 | 98th pct | 99th pct ± 1 | 97th pct | 37% | 2.870 |
| P178 | 0.30 | 95th pct | 97th pct ± 1 | 95th pct | 19% | 1.494 |
| **Total w·M** | | | | | M 7.89 × w 0.99 | **7.805** |

*Patches with a higher M_vis that the model ranks below this patch*

| Cell | w_vis | w_tmp | w_pos | M_vis | M_tmp | M_pos | Gate | Reason |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| (2, 13) | 0.99 | 0.01 | 0.00 | 10.61 | 12.71 | — | 10.62 | Ranked above this patch at stage 4, but lowered by later decoder stages (not concept-based). |
| (2, 12) | 0.99 | 0.01 | 0.00 | 8.76 | 12.71 | — | 8.79 | Ranked above this patch at stage 4, but lowered by later decoder stages (not concept-based). |
| (10, 8) | 0.99 | 0.01 | 0.00 | 8.50 | 3.74 | — | 8.46 | Ranked above this patch at stage 4, but lowered by later decoder stages (not concept-based). |

Explanation size: 3 of 7 gate terms cover 90% of this patch's gate.

## Anchor 61549: cell (2, 13)

Video 020 · frame 32 (0032.png)

![Anchor](crops/anchor_61549.png)

### Visual prototype P77 · activation 0.37

```json
{
  "Description of each patch": [
    {
      "Anchor": {
        "Semantic object or part (inside patch)": "Forehead",
        "Nearby objects (outside patch)": "Face, hair, painted markings"
      }
    },
    {
      "Match 1": {
        "Semantic object or part (inside patch)": "Water surface",
        "Nearby objects (outside patch)": "Surfer, wave, spray"
      }
    },
    {
      "Match 2": {
        "Semantic object or part (inside patch)": "Shoulder/Arm",
        "Nearby objects (outside patch)": "Face, clothing"
      }
    },
    {
      "Match 3": {
        "Semantic object or part (inside patch)": "Leg",
        "Nearby objects (outside patch)": "Snowboard, snow"
      }
    },
    {
      "Match 4": {
        "Semantic object or part (inside patch)": "Finger",
        "Nearby objects (outside patch)": "Hand, piano keys"
      }
    },
    {
      "Match 5": {
        "Semantic object or part (inside patch)": "Eye",
        "Nearby objects (outside patch)": "Face, eyebrow"
      }
    }
  ],
  "Semantic similarity": "None",
  "Measured similarities used": [
    "4 of 6 patches have a straight, roughly diagonal (\\) light/dark boundary, bright lower left and dark upper right (direction spread ±19°; Match 1, Match 2, Match 3, Match 5); direction more consistent than in random groups, p < 0.001."
  ],
  "Visual pattern title": "Diagonal Light-Dark Boundary",
  "Description of the common visual pattern": "A straight, roughly diagonal boundary running from the lower-left to the upper-right, where the lower-left side is bright and the upper-right side is dark. This pattern is observed in the water spray, the shoulder/arm, the leg, and the eye.",
  "Supporting patches": [
    "Match 1",
    "Match 2",
    "Match 3",
    "Match 5"
  ],
  "Non-supporting patches": [
    "Anchor",
    "Match 4"
  ]
}
```

| Match number | Node | Video / frame | Similarity |
| --- | --- | --- | --- |
| 1 | 280092 | 084 / 0096.png | 1.862 |
| 2 | 668122 | 213 / 0544.png | 1.848 |
| 3 | 313668 | 096 / 0096.png | 1.842 |
| 4 | 466215 | 146 / 0672.png | 1.821 |
| 5 | 1439199 | 474 / 0032.png | 1.814 |

#### Measured low-level similarities

- 4 of 6 patches have a straight, roughly diagonal (\) light/dark boundary, bright lower left and dark upper right (direction spread ±19°; Match 1, Match 2, Match 3, Match 5); direction more consistent than in random groups, p < 0.001.

Pattern (LLM): **Diagonal Light-Dark Boundary** — A straight, roughly diagonal boundary running from the lower-left to the upper-right, where the lower-left side is bright and the upper-right side is dark. This pattern is observed in the water spray, the shoulder/arm, the leg, and the eye.

Semantic similarity (LLM): None

### Visual prototype P512 · activation 0.35

```json
{
  "Description of each patch": [
    {
      "Anchor": {
        "Semantic object or part (inside patch)": "Human eye",
        "Nearby objects (outside patch)": "Forehead, nose, face"
      }
    },
    {
      "Match 1": {
        "Semantic object or part (inside patch)": "Human eye",
        "Nearby objects (outside patch)": "Forehead, nose, face"
      }
    },
    {
      "Match 2": {
        "Semantic object or part (inside patch)": "Human eye",
        "Nearby objects (outside patch)": "Forehead, nose, face"
      }
    },
    {
      "Match 3": {
        "Semantic object or part (inside patch)": "Cat's eye",
        "Nearby objects (outside patch)": "Cat's head, ears, body"
      }
    },
    {
      "Match 4": {
        "Semantic object or part (inside patch)": "Animal eye",
        "Nearby objects (outside patch)": "Animal head, fur"
      }
    },
    {
      "Match 5": {
        "Semantic object or part (inside patch)": "Animal eye",
        "Nearby objects (outside patch)": "Animal head, fur"
      }
    }
  ],
  "Semantic similarity": "The objects inside the rectangles are all eyes.",
  "Measured similarities used": [
    "6 of 6 patches have high contrast",
    "6 of 6 patches are strongly textured",
    "5 of 6 patches have coarse texture",
    "5 of 6 patches have single-scale texture",
    "4 of 6 patches have a straight, roughly diagonal (\\) light/dark boundary, bright lower left and dark upper right",
    "Beyond this, the patches are more alike than random patch groups (each p ≤ 0.017) in colour, fine edge direction, texture directionality and micro-texture."
  ],
  "Visual pattern title": "Close-up of an eye",
  "Description of the common visual pattern": "The patches share a high-contrast, strongly textured appearance with a consistent diagonal light/dark boundary. This pattern is characteristic of close-up shots of eyes, where the iris and pupil create a distinct dark center against a lighter sclera.",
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
| 1 | 658597 | 211 / 0352.png | 2.204 |
| 2 | 1243265 | 406 / 0608.png | 1.903 |
| 3 | 1400227 | 460 / 0096.png | 1.877 |
| 4 | 1784675 | 590 / 0224.png | 1.876 |
| 5 | 1679482 | 554 / 0224.png | 1.848 |

#### Measured low-level similarities

- 6 of 6 patches have high contrast (Anchor, Match 1, Match 2, Match 3, Match 4, Match 5); random groups reach this 0.2% of the time.
- 6 of 6 patches are strongly textured (Anchor, Match 1, Match 2, Match 3, Match 4, Match 5); random groups reach this 0.2% of the time.
- 5 of 6 patches have coarse texture (Anchor, Match 1, Match 2, Match 3, Match 4); random groups reach this 1.3% of the time.
- 5 of 6 patches have single-scale texture (Anchor, Match 1, Match 2, Match 3, Match 4); random groups reach this 1.3% of the time.
- 4 of 6 patches have a straight, roughly diagonal (\) light/dark boundary, bright lower left and dark upper right (direction spread ±23°; Match 1, Match 3, Match 4, Match 5); direction more consistent than in random groups, p = 0.001.

Beyond this, the patches are more alike than random patch groups (each p ≤ 0.017) in colour, fine edge direction, texture directionality and micro-texture.

Pattern (LLM): **Close-up of an eye** — The patches share a high-contrast, strongly textured appearance with a consistent diagonal light/dark boundary. This pattern is characteristic of close-up shots of eyes, where the iris and pupil create a distinct dark center against a lighter sclera.

Semantic similarity (LLM): The objects inside the rectangles are all eyes.

### Visual prototype P242 · activation 0.28

```json
{
  "Description of each patch": [
    {
      "Anchor": {
        "Semantic object or part (inside patch)": "Human face (specifically the eye and cheek area)",
        "Nearby objects (outside patch)": "Forehead with a red mark, hair, and a patterned background"
      }
    },
    {
      "Match 1": {
        "Semantic object or part (inside patch)": "Human face (specifically the eye and cheek area)",
        "Nearby objects (outside patch)": "A fish being held, a person's arm, and a dark jacket"
      }
    },
    {
      "Match 2": {
        "Semantic object or part (inside patch)": "Human face (specifically the eye and cheek area)",
        "Nearby objects (outside patch)": "A child's nose, mouth, and a grey shirt"
      }
    },
    {
      "Match 3": {
        "Semantic object or part (inside patch)": "Human face (specifically the eye and cheek area)",
        "Nearby objects (outside patch)": "A child's nose, mouth, and a grey shirt"
      }
    },
    {
      "Match 4": {
        "Semantic object or part (inside patch)": "Human hand (specifically the thumb and palm area)",
        "Nearby objects (outside patch)": "A fish and a person's arm"
      }
    },
    {
      "Match 5": {
        "Semantic object or part (inside patch)": "Human body part (specifically the torso/hip area)",
        "Nearby objects (outside patch)": "A person's legs and a dark background"
      }
    }
  ],
  "Semantic similarity": "None",
  "Measured similarities used": [
    "6 of 6 patches are vivid in colour",
    "5 of 6 patches have high contrast",
    "5 of 6 patches are strongly textured",
    "4 of 6 patches are predominantly brown",
    "Patches are more alike than random patch groups in brightness, fine edge direction, light/dark boundary direction, texture scale, texture directionality and micro-texture."
  ],
  "Visual pattern title": "High Contrast, Vivid, Textured Patches",
  "Description of the common visual pattern": "The majority of the patches (5 out of 6) share a visual pattern characterized by vivid colors, high contrast, and strong texture. These patches also exhibit similar brightness levels, fine edge directions, and isotropic micro-texture, distinguishing them from random groups.",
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
| 1 | 101630 | 033 / 0224.png | 1.891 |
| 2 | 1004700 | 327 / 0544.png | 1.872 |
| 3 | 1353805 | 444 / 0352.png | 1.863 |
| 4 | 1086471 | 357 / 0160.png | 1.787 |
| 5 | 569690 | 178 / 0288.png | 1.727 |

#### Measured low-level similarities

- 6 of 6 patches are vivid in colour (Anchor, Match 1, Match 2, Match 3, Match 4, Match 5); random groups reach this 0.1% of the time.
- 5 of 6 patches have high contrast (Anchor, Match 1, Match 2, Match 3, Match 5); random groups reach this 1.8% of the time.
- 5 of 6 patches are strongly textured (Anchor, Match 1, Match 2, Match 3, Match 5); random groups reach this 1.6% of the time.
- 4 of 6 patches are predominantly brown (Anchor, Match 1, Match 3, Match 4); random groups reach this 0.3% of the time.

Beyond this, the patches are more alike than random patch groups (each p ≤ 0.014) in brightness (mostly mid-lightness), fine edge direction, light/dark boundary direction, texture scale (mostly coarse), texture directionality (mostly isotropic texture) and micro-texture.

Pattern (LLM): **High Contrast, Vivid, Textured Patches** — The majority of the patches (5 out of 6) share a visual pattern characterized by vivid colors, high contrast, and strong texture. These patches also exhibit similar brightness levels, fine edge directions, and isotropic micro-texture, distinguishing them from random groups.

Semantic similarity (LLM): None

### Temporal evidence

Unavailable: Temporal graph not found: /data/quantization/zaima/videosal_datasets/dhf1k/explanation_graphs/temporal_prototypes_stage3/graph.sqlite.

### Explanation

**The strongest single reason this patch stands out is that it looks like “Close-up of an eye”, which stands out more here than it would alone.**

| What the concept gate responds to | Share of the patch's score |
| --- | --- |
| Close-up of an eye (P512) | 42% |
| High Contrast, Vivid, Textured Patches (P242) | 18% |
| Top part of the frame | 0% |
| Everything else (includes 1% from temporal concepts) | 40% |

The rest of the scene makes this pattern stand out more in this patch.

Similar patch that ranks lower, cell (2, 12): It shows the same pattern but ranks lower. The biggest difference: its other visual patterns add less.

This figure explains what the model's concept gate (stage 4) highlights. Later stages of the model also shape the final saliency map.

#### Numbers behind the figure

**How the stage-3 gate is computed**

1. Score each concept: a concept scores higher when it stands out on its own (u), stands out in this scene (c), or matches the patch closely (a)

$$z_{ij} = \frac{u_{ij} + \lambda c_{ij}}{\tau} + \log a_{ij}$$

2. Compare across the frame: each source shares out a fixed total over all patches, so if one patch gains, the others lose (s is vis or tmp; the position prior is a learned map, the same for every video)

$$M_s(i) = \frac{\sum_j \exp(z_{ij})}{\sum_{p,k} \exp(z_{pk})}$$

3. Decide what to rely on: a small network reads the patch's concepts and how well they match (r) and weights the three sources; the weights add up to 1

$$(w_{\mathrm{vis}}, w_{\mathrm{tmp}}, w_{\mathrm{pos}}) = \mathrm{softmax}(\mathrm{MLP}(r_i))$$

4. Multiply and add up: HW is the number of patches, so a gate of 1.0 is the average patch (the M values in the tables already include it)

$$G_4(i) = HW\,(w_{\mathrm{vis}} M_{\mathrm{vis}} + w_{\mathrm{tmp}} M_{\mathrm{tmp}} + w_{\mathrm{pos}} M_{\mathrm{pos}})$$

**This patch in detail**

Stage-4 gate: 10.62× frame average → Activated visual concept saliency: 99% of the gate (w 0.99) → P512: 43% of M_vis → Above the frame average mostly through: unary score

Stage-3 gate rank 5 of 336; final saliency rank 10 of 336.

| | Visual concept | Temporal concept | Position |
| --- | --- | --- | --- |
| Source-derived saliency M | 10.61 (99th pct) | 12.71 (100th pct) | — (—) |
| Contribution weight w | 0.99 | 0.01 | 0.00 |
| Significant (w > 1/3) | ☑ | ☐ | ☐ |
| w·M | 10.53 | 0.10 | 0.00 |
| Share of the gate | 99% | 1% | 0% |

Stage-3 gate = Σ w·M = 10.62× frame average.

#### Visual concept scoring sheet

| Concept | Activation a (decoder) | Unary score, percentile in this frame | Unary score across the dataset (mean ± std of its patches' frame percentiles) | Contextual score, percentile in this frame | Share of M_vis at this patch | Contribution to the gate (gate units) |
| --- | --- | --- | --- | --- | --- | --- |
| P512 | 0.35 | 99th pct | 99th pct ± 0 | 99th pct | 43% | 4.476 |
| P77 | 0.37 | 99th pct | 99th pct ± 1 | 99th pct | 40% | 4.183 |
| P242 | 0.28 | 96th pct | 98th pct ± 1 | 94th pct | 18% | 1.869 |
| **Total w·M** | | | | | M 10.61 × w 0.99 | **10.528** |

Explanation size: 3 of 7 gate terms cover 90% of this patch's gate.

## Anchor 61691: cell (8, 11)

Video 020 · frame 32 (0032.png)

![Anchor](crops/anchor_61691.png)

### Visual prototype P193 · activation 0.41

```json
{
  "Description of each patch": [
    {
      "Anchor": {
        "Semantic object or part (inside patch)": "Hair (specifically a section of a child's hair)",
        "Nearby objects (outside patch)": "A child's face, a red shirt with cartoon characters"
      }
    },
    {
      "Match 1": {
        "Semantic object or part (inside patch)": "Tree trunk (specifically a section of bark)",
        "Nearby objects (outside patch)": "A person's profile, a yellow background"
      }
    },
    {
      "Match 2": {
        "Semantic object or part (inside patch)": "Suit jacket (specifically a section of a black suit)",
        "Nearby objects (outside patch)": "A man in a suit, a woman in a dress"
      }
    },
    {
      "Match 3": {
        "Semantic object or part (inside patch)": "Shoulder (specifically a child's shoulder)",
        "Nearby objects (outside patch)": "A child in a costume, a woman in a swimsuit"
      }
    },
    {
      "Match 4": {
        "Semantic object or part (inside patch)": "Clothing (specifically a section of a black garment)",
        "Nearby objects (outside patch)": "A yellow jacket, a hand"
      }
    },
    {
      "Match 5": {
        "Semantic object or part (inside patch)": "Eye (specifically a closed eye)",
        "Nearby objects (outside patch)": "A person's face, hair"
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
| 1 | 1512086 | 498 / 0416.png | 1.852 |
| 2 | 1243929 | 406 / 0736.png | 1.726 |
| 3 | 1557227 | 514 / 0288.png | 1.713 |
| 4 | 848678 | 276 / 0608.png | 1.707 |
| 5 | 1048722 | 344 / 0288.png | 1.685 |

#### Measured low-level similarities

None beyond chance.

Pattern (LLM): **None** — No visual pattern is shared by strictly more than half of the images.

Semantic similarity (LLM): None

### Visual prototype P532 · activation 0.30

```json
{
  "Description of each patch": [
    {
      "Anchor": {
        "Semantic object or part (inside patch)": "Hair",
        "Nearby objects (outside patch)": "Child's face, red shirt with cartoon characters"
      }
    },
    {
      "Match 1": {
        "Semantic object or part (inside patch)": "Water",
        "Nearby objects (outside patch)": "Elephant, grassy bank"
      }
    },
    {
      "Match 2": {
        "Semantic object or part (inside patch)": "Mouth",
        "Nearby objects (outside patch)": "Man's face, beard"
      }
    },
    {
      "Match 3": {
        "Semantic object or part (inside patch)": "Snow",
        "Nearby objects (outside patch)": "Construction vehicle, fence"
      }
    },
    {
      "Match 4": {
        "Semantic object or part (inside patch)": "Light",
        "Nearby objects (outside patch)": "Dark background, blue stage lights"
      }
    },
    {
      "Match 5": {
        "Semantic object or part (inside patch)": "Feather",
        "Nearby objects (outside patch)": "Bird's head, eye"
      }
    }
  ],
  "Semantic similarity": "None",
  "Measured similarities used": [],
  "Visual pattern title": "None",
  "Description of the common visual pattern": "None",
  "Supporting patches": [],
  "Non-supporting patches": []
}
```

| Match number | Node | Video / frame | Similarity |
| --- | --- | --- | --- |
| 1 | 211476 | 063 / 0800.png | 1.842 |
| 2 | 915100 | 298 / 0288.png | 1.829 |
| 3 | 911071 | 297 / 0416.png | 1.815 |
| 4 | 569006 | 178 / 0160.png | 1.776 |
| 5 | 1319600 | 433 / 0672.png | 1.762 |

#### Measured low-level similarities

None beyond chance.

Pattern (LLM): **None** — None

Semantic similarity (LLM): None

### Visual prototype P48 · activation 0.29

```json
{
  "Description of each patch": [
    {
      "Anchor": {
        "Semantic object or part (inside patch)": "Human hair (temple area)",
        "Nearby objects (outside patch)": "Child's face, red shirt with cartoon characters"
      }
    },
    {
      "Match 1": {
        "Semantic object or part (inside patch)": "Human hair (temple area)",
        "Nearby objects (outside patch)": "Man's face, dark background"
      }
    },
    {
      "Match 2": {
        "Semantic object or part (inside patch)": "Human hair (temple area)",
        "Nearby objects (outside patch)": "Woman's face, blue water background"
      }
    },
    {
      "Match 3": {
        "Semantic object or part (inside patch)": "Human hair (temple area)",
        "Nearby objects (outside patch)": "Person's torso, red shirt, shorts"
      }
    },
    {
      "Match 4": {
        "Semantic object or part (inside patch)": "Human hair (temple area)",
        "Nearby objects (outside patch)": "Dog's nose, blurry background"
      }
    },
    {
      "Match 5": {
        "Semantic object or part (inside patch)": "Human hair (temple area)",
        "Nearby objects (outside patch)": "Blurred background foliage"
      }
    }
  ],
  "Semantic similarity": "Human hair (temple area)",
  "Measured similarities used": [
    "Beyond this, the patches are more alike than random patch groups (each p ≤ 0.002) in light/dark boundary direction."
  ],
  "Visual pattern title": "Human Hair Texture",
  "Description of the common visual pattern": "The patches share a common texture of human hair, specifically located at the temple or side of the head. The measured similarities confirm that these patches exhibit consistent light/dark boundary directions and texture statistics compared to random groups.",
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
| 1 | 309908 | 095 / 0288.png | 1.789 |
| 2 | 999423 | 325 / 0416.png | 1.719 |
| 3 | 686599 | 219 / 0416.png | 1.681 |
| 4 | 1227331 | 403 / 0032.png | 1.646 |
| 5 | 1192501 | 391 / 0160.png | 1.616 |

#### Measured low-level similarities


Beyond this, the patches are more alike than random patch groups (each p ≤ 0.002) in light/dark boundary direction.

Pattern (LLM): **Human Hair Texture** — The patches share a common texture of human hair, specifically located at the temple or side of the head. The measured similarities confirm that these patches exhibit consistent light/dark boundary directions and texture statistics compared to random groups.

Semantic similarity (LLM): Human hair (temple area)

### Temporal evidence

Unavailable: Temporal graph not found: /data/quantization/zaima/videosal_datasets/dhf1k/explanation_graphs/temporal_prototypes_stage3/graph.sqlite.

### Explanation

**Of the reasons that can be described, the strongest the concept gate gives for this patch is that it looks like “Human Hair Texture”, which stands out about as much here as it would alone.**

Concepts explain only part of this patch. The concept gate does not rank it among the frame's top 11, so later stages of the model raised it.

| What the concept gate responds to | Share of the patch's score |
| --- | --- |
| Human Hair Texture (P48) | 23% |
| Lower part of the frame | 0% |
| Everything else (includes 1% from temporal concepts) | 77% |

The rest of the scene barely changes how much this pattern stands out in this patch.

Similar patch that ranks lower, cell (12, 16): It shows the same pattern but ranks lower. The biggest difference: its other visual patterns add less.

This figure explains what the model's concept gate (stage 4) highlights. Later stages of the model also shape the final saliency map.

#### Numbers behind the figure

**How the stage-3 gate is computed**

1. Score each concept: a concept scores higher when it stands out on its own (u), stands out in this scene (c), or matches the patch closely (a)

$$z_{ij} = \frac{u_{ij} + \lambda c_{ij}}{\tau} + \log a_{ij}$$

2. Compare across the frame: each source shares out a fixed total over all patches, so if one patch gains, the others lose (s is vis or tmp; the position prior is a learned map, the same for every video)

$$M_s(i) = \frac{\sum_j \exp(z_{ij})}{\sum_{p,k} \exp(z_{pk})}$$

3. Decide what to rely on: a small network reads the patch's concepts and how well they match (r) and weights the three sources; the weights add up to 1

$$(w_{\mathrm{vis}}, w_{\mathrm{tmp}}, w_{\mathrm{pos}}) = \mathrm{softmax}(\mathrm{MLP}(r_i))$$

4. Multiply and add up: HW is the number of patches, so a gate of 1.0 is the average patch (the M values in the tables already include it)

$$G_4(i) = HW\,(w_{\mathrm{vis}} M_{\mathrm{vis}} + w_{\mathrm{tmp}} M_{\mathrm{tmp}} + w_{\mathrm{pos}} M_{\mathrm{pos}})$$

**This patch in detail**

Stage-4 gate: 5.22× frame average → Activated visual concept saliency: 99% of the gate (w 0.99) → P532: 42% of M_vis → Above the frame average mostly through: unary score

Stage-3 gate rank 19 of 336; final saliency rank 11 of 336; not among the stage-3 top 11 (final rank set after stage 3).

| | Visual concept | Temporal concept | Position |
| --- | --- | --- | --- |
| Source-derived saliency M | 5.22 (94th pct) | 5.05 (97th pct) | — (—) |
| Contribution weight w | 0.99 | 0.01 | 0.00 |
| Significant (w > 1/3) | ☑ | ☐ | ☐ |
| w·M | 5.17 | 0.05 | 0.00 |
| Share of the gate | 99% | 1% | 0% |

Stage-3 gate = Σ w·M = 5.22× frame average.

#### Visual concept scoring sheet

| Concept | Activation a (decoder) | Unary score, percentile in this frame | Unary score across the dataset (mean ± std of its patches' frame percentiles) | Contextual score, percentile in this frame | Share of M_vis at this patch | Contribution to the gate (gate units) |
| --- | --- | --- | --- | --- | --- | --- |
| P532 | 0.30 | 96th pct | 98th pct ± 1 | 97th pct | 42% | 2.152 |
| P193 | 0.41 | 94th pct | 97th pct ± 1 | 94th pct | 35% | 1.816 |
| P48 | 0.29 | 93th pct | 98th pct ± 1 | 93th pct | 23% | 1.202 |
| **Total w·M** | | | | | M 5.22 × w 0.99 | **5.171** |

*Patches with a higher M_vis that the model ranks below this patch*

| Cell | w_vis | w_tmp | w_pos | M_vis | M_tmp | M_pos | Gate | Reason |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| (2, 12) | 0.99 | 0.01 | 0.00 | 8.76 | 12.71 | — | 8.79 | Ranked above this patch at stage 4, but lowered by later decoder stages (not concept-based). |
| (10, 8) | 0.99 | 0.01 | 0.00 | 8.50 | 3.74 | — | 8.46 | Ranked above this patch at stage 4, but lowered by later decoder stages (not concept-based). |
| (2, 14) | 0.99 | 0.01 | 0.00 | 7.83 | 4.63 | — | 7.80 | Ranked above this patch at stage 4, but lowered by later decoder stages (not concept-based). |
| (7, 17) | 0.99 | 0.01 | 0.00 | 7.77 | 1.07 | — | 7.68 | Ranked above this patch at stage 4, but lowered by later decoder stages (not concept-based). |
| (7, 7) | 0.99 | 0.01 | 0.00 | 6.18 | 1.86 | — | 6.12 | Ranked above this patch at stage 4, but lowered by later decoder stages (not concept-based). |
| (7, 6) | 0.99 | 0.01 | 0.00 | 6.14 | 1.86 | — | 6.08 | Ranked above this patch at stage 4, but lowered by later decoder stages (not concept-based). |
| (7, 18) | 0.98 | 0.02 | 0.00 | 5.75 | 0.64 | — | 5.67 | Ranked above this patch at stage 4, but lowered by later decoder stages (not concept-based). |
| (8, 17) | 0.98 | 0.02 | 0.00 | 5.61 | 0.50 | — | 5.49 | Ranked above this patch at stage 4, but lowered by later decoder stages (not concept-based). |
| (3, 15) | 0.99 | 0.01 | 0.00 | 5.24 | 4.63 | — | 5.23 | Ranked above this patch at stage 4, but lowered by later decoder stages (not concept-based). |

Explanation size: 3 of 7 gate terms cover 90% of this patch's gate.
