# Visual pattern report

Video 020 · 0032.png · frame position 32 · complete

![Selected frame and salient anchors](salient_anchors.png)

![Predicted saliency overlay on the original frame](predicted_saliency.png)

Blue = lower predicted saliency; red = higher predicted saliency. Colors are normalized within each frame.

## Anchor 15425: cell (4, 5)

Video 020 · frame 32 (0032.png)

![Anchor](crops/anchor_15425.png)

### Visual prototype P7 · activation 0.81

```json
{
  "Description of each patch": [
    {
      "Anchor": {
        "Semantic object or part (inside patch)": "Human hair (child's head)",
        "Nearby objects (outside patch)": "Woman's face, red shirt, blue shirt"
      }
    },
    {
      "Match 1": {
        "Semantic object or part (inside patch)": "Human hair (woman's face)",
        "Nearby objects (outside patch)": "Woman's face, man's face"
      }
    },
    {
      "Match 2": {
        "Semantic object or part (inside patch)": "Hamster's paws and face",
        "Nearby objects (outside patch)": "Wooden structure, glass bowl"
      }
    },
    {
      "Match 3": {
        "Semantic object or part (inside patch)": "Human face (man's head)",
        "Nearby objects (outside patch)": "Blue shirt, red stick, banner"
      }
    },
    {
      "Match 4": {
        "Semantic object or part (inside patch)": "Human face (woman's face)",
        "Nearby objects (outside patch)": "Black cap, grey shirt"
      }
    },
    {
      "Match 5": {
        "Semantic object or part (inside patch)": "Human hand",
        "Nearby objects (outside patch)": "Bird, bracelet"
      }
    }
  ],
  "Semantic similarity": "None",
  "Measured similarities used": [
    "5 of 6 patches are vivid in colour",
    "5 of 6 patches have high contrast",
    "5 of 6 patches stand out from their surround",
    "5 of 6 patches are strongly textured",
    "4 of 6 patches are predominantly brown",
    "Patches are more alike than random patch groups in brightness, edge density and light/dark boundary direction"
  ],
  "Visual pattern title": "High Contrast Vivid Patches",
  "Description of the common visual pattern": "The majority of the patches (5 out of 6) share a visual pattern characterized by vivid colors, high contrast, strong texture, and a distinct appearance from their surroundings. They also share a tendency towards mid-lightness brightness and moderate edge density.",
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
| 1 | 453895 | 599 / 0352.png | 1.655 |
| 2 | 381246 | 503 / 0416.png | 1.621 |
| 3 | 136698 | 172 / 0096.png | 1.560 |
| 4 | 283933 | 373 / 0352.png | 1.544 |
| 5 | 28909 | 037 / 0352.png | 1.514 |

#### Measured low-level similarities

- 5 of 6 patches are vivid in colour (Anchor, Match 1, Match 2, Match 4, Match 5); random groups reach this 1.5% of the time.
- 5 of 6 patches have high contrast (Anchor, Match 2, Match 3, Match 4, Match 5); random groups reach this 1.8% of the time.
- 5 of 6 patches stand out from their surround (Anchor, Match 1, Match 3, Match 4, Match 5); random groups reach this 1.9% of the time.
- 5 of 6 patches are strongly textured (Anchor, Match 2, Match 3, Match 4, Match 5); random groups reach this 1.8% of the time.
- 4 of 6 patches are predominantly brown (Anchor, Match 2, Match 4, Match 5); random groups reach this 0.4% of the time.

Beyond this, the patches are more alike than random patch groups (each p ≤ 0.016) in brightness (mostly mid-lightness), edge density (mostly moderate edges) and light/dark boundary direction.

Pattern (LLM): **High Contrast Vivid Patches** — The majority of the patches (5 out of 6) share a visual pattern characterized by vivid colors, high contrast, strong texture, and a distinct appearance from their surroundings. They also share a tendency towards mid-lightness brightness and moderate edge density.

Semantic similarity (LLM): None

### Visual prototype P427 · activation 0.10

```json
{
  "Description of each patch": [
    {
      "Anchor": {
        "Semantic object or part (inside patch)": "Child's head (hair and forehead)",
        "Nearby objects (outside patch)": "Woman in red, person in red shirt with cartoon print"
      }
    },
    {
      "Match 1": {
        "Semantic object or part (inside patch)": "Hamster's head (snout and eyes)",
        "Nearby objects (outside patch)": "Hamster body, wooden slats"
      }
    },
    {
      "Match 2": {
        "Semantic object or part (inside patch)": "Man's hand holding a skewer",
        "Nearby objects (outside patch)": "Man in brown jacket, skewer with food"
      }
    },
    {
      "Match 3": {
        "Semantic object or part (inside patch)": "Sparkler flame",
        "Nearby objects (outside patch)": "Green grass, yellow balloons"
      }
    },
    {
      "Match 4": {
        "Semantic object or part (inside patch)": "Man's hand holding a dog",
        "Nearby objects (outside patch)": "Man in blue shirt, dog, tripod"
      }
    },
    {
      "Match 5": {
        "Semantic object or part (inside patch)": "Whipped cream on a pastry",
        "Nearby objects (outside patch)": "Pastry base, table surface"
      }
    }
  ],
  "Semantic similarity": "None",
  "Measured similarities used": [
    "6 of 6 patches have isotropic texture (Anchor, Match 1, Match 2, Match 3, Match 4, Match 5); random groups reach this 0.1% of the time.",
    "Beyond this, the patches are more alike than random patch groups (each p ≤ 0.007) in fine edge direction and light/dark boundary direction."
  ],
  "Visual pattern title": "Isotropic Texture",
  "Description of the common visual pattern": "All patches share a texture that is uniform in all directions (isotropic), a statistical property found in 100% of the images. Additionally, they exhibit similar fine edge directions and light/dark boundary orientations compared to random groups.",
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
| 1 | 381077 | 503 / 0288.png | 1.636 |
| 2 | 23225 | 029 / 0864.png | 1.406 |
| 3 | 233801 | 306 / 0352.png | 1.404 |
| 4 | 347298 | 456 / 0224.png | 1.363 |
| 5 | 10316 | 014 / 0352.png | 1.304 |

#### Measured low-level similarities

- 6 of 6 patches have isotropic texture (Anchor, Match 1, Match 2, Match 3, Match 4, Match 5); random groups reach this 0.1% of the time.

Beyond this, the patches are more alike than random patch groups (each p ≤ 0.007) in fine edge direction and light/dark boundary direction.

Pattern (LLM): **Isotropic Texture** — All patches share a texture that is uniform in all directions (isotropic), a statistical property found in 100% of the images. Additionally, they exhibit similar fine edge directions and light/dark boundary orientations compared to random groups.

Semantic similarity (LLM): None

### Visual prototype P349 · activation 0.09

```json
{
  "Description of each patch": [
    {
      "Anchor": {
        "Semantic object or part (inside patch)": "Human hair (child's head)",
        "Nearby objects (outside patch)": "Woman in red, child in blue shirt, person in red shirt"
      }
    },
    {
      "Match 1": {
        "Semantic object or part (inside patch)": "Hedgehog (animal body)",
        "Nearby objects (outside patch)": "White table surface, background furniture"
      }
    },
    {
      "Match 2": {
        "Semantic object or part (inside patch)": "Human hand (fingers)",
        "Nearby objects (outside patch)": "Dough, knife, ring"
      }
    },
    {
      "Match 3": {
        "Semantic object or part (inside patch)": "Human hair (girl's head)",
        "Nearby objects (outside patch)": "Girl in pink dress, piano"
      }
    },
    {
      "Match 4": {
        "Semantic object or part (inside patch)": "Human hair (child's head)",
        "Nearby objects (outside patch)": "Dishwasher, dishes, kitchen cabinets"
      }
    },
    {
      "Match 5": {
        "Semantic object or part (inside patch)": "Human hair (man's head)",
        "Nearby objects (outside patch)": "Crowd of people, man in white shirt"
      }
    }
  ],
  "Semantic similarity": "Human hair",
  "Measured similarities used": [
    "4 of 6 patches are predominantly brown (Anchor, Match 2, Match 3, Match 4); random groups reach this 0.4% of the time.",
    "Beyond this, the patches are more alike than random patch groups (each p ≤ 0.009) in brightness (mostly mid-lightness), light/dark boundary direction and micro-texture."
  ],
  "Visual pattern title": "Brown Human Hair",
  "Description of the common visual pattern": "The majority of the patches (Anchor, Match 2, Match 3, Match 4) feature human hair, which is predominantly brown and shares similar brightness and micro-texture characteristics.",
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
| 1 | 204915 | 267 / 0224.png | 1.427 |
| 2 | 143431 | 180 / 0288.png | 1.401 |
| 3 | 272106 | 358 / 0224.png | 1.337 |
| 4 | 379551 | 501 / 0096.png | 1.314 |
| 5 | 448853 | 594 / 0160.png | 1.302 |

#### Measured low-level similarities

- 4 of 6 patches are predominantly brown (Anchor, Match 2, Match 3, Match 4); random groups reach this 0.4% of the time.

Beyond this, the patches are more alike than random patch groups (each p ≤ 0.009) in brightness (mostly mid-lightness), light/dark boundary direction and micro-texture.

Pattern (LLM): **Brown Human Hair** — The majority of the patches (Anchor, Match 2, Match 3, Match 4) feature human hair, which is predominantly brown and shares similar brightness and micro-texture characteristics.

Semantic similarity (LLM): Human hair

### Temporal evidence

Selected temporal prototype 960 (candidates [622, 960, 273]; mean motion distance 0.21423884772100943).

Prototype motion: 0.621 ± 0.105 px/frame; direction Leftward (34.1% of moving mass); static mass 1.4%.

| Match | Node | Video / frame | Motion distance | Speed (px/frame) | Direction |
| --- | --- | --- | --- | --- | --- |
| 1 | 352004 | 463 / 0032.png | 0.1029 | 0.721 | Leftward |
| 2 | 451076 | 596 / 0352.png | 0.1077 | 0.708 | Leftward |
| 3 | 166750 | 213 / 0352.png | 0.1083 | 0.664 | Leftward |
| 4 | 394928 | 521 / 0224.png | 0.1097 | 0.670 | Leftward |
| 5 | 362079 | 476 / 0480.png | 0.1182 | 0.611 | Leftward |

### Explanation

**Explained by stage 4.**

**What drives this patch**

- Visual concepts contribute the most to this patch's saliency (96% of its stage-4 gate).
- Among the top-3 activated visual concepts for this patch, P7 has the highest contribution (88% of the gate). The remaining two concepts have minor contributions (P427 has 5% and P349 has 2%).
- Visual concept P7 represents patches with vivid colors, high contrast, strong texture, and a distinct appearance from their surroundings. They also share a tendency towards mid-lightness brightness and moderate edge density.
- At this patch, the concept's unary and contextual saliency are at the 100th and 100th percentiles of this frame. This is typical for this concept: across its 99 patches in other frames of the prototype graph, they average the 100th ± 0 and 100th ± 0 percentiles of their frames.
- Patches that activate this concept elsewhere in the dataset are usually salient too: on average they sit at the 100th ± 1 saliency percentile of their frames.
- Temporal concepts contribute only 1% and position contributes only 3%. Both are minor, so they are not discussed further.
- Overall, the concept-based gate (stage 4) ranks this patch 1st of 84 in the frame (18.46 times the frame average).

**Why this patch is salient**


*What drives the visual contribution here*

| | This patch (4, 5) | Frame average |
| --- | --- | --- |
| Top-3 visual prototypes (activation · graph saliency) | P7 · 0.81 · 100±1<br>P427 · 0.10 · 99±1<br>P349 · 0.09 · 98±2 | — |
| Concepts' unary saliency | 99th pct | 50th pct |
| Concepts' contextual saliency | 99th pct | 50th pct |
| Concept activation | 0.69 | 0.36 |
| Weight on visual concepts | 0.79 | 0.45 |
| Visual contribution | 17.64× | 0.04× |

![Visual contribution](explanation/frame_visual_contribution.png) Visual contribution

![Temporal contribution](explanation/frame_temporal_contribution.png) Temporal contribution

![Position contribution](explanation/frame_position_contribution.png) Position contribution

![Combined concept and position saliency (stage-4 gate)](explanation/frame_gate.png) Combined concept and position saliency (stage-4 gate): this patch 18.46×. For this patch: visual 17.64 + temporal 0.18 + position 0.64 = 18.46 times the frame average. The concept-based gate finds the same salient region as the model's final saliency, but ranks the locations inside it differently (5 of the 8 most salient locations are shared; the most salient location is the gate's 1st). The differences come from after the concept-based gate, mostly from a later refinement step that is not explained by concepts (it shares 6 of the 8 most salient locations with the final saliency).

### Explanation inputs

**Visual pattern · P7 · activation 0.81**

- Title: High Contrast Vivid Patches.
- Description: The majority of the patches (5 out of 6) share a visual pattern characterized by vivid colors, high contrast, strong texture, and a distinct appearance from their surroundings. They also share a tendency towards mid-lightness brightness and moderate edge density.
- Semantic similarity: None.

**Visual pattern · P427 · activation 0.10**

- Title: Isotropic Texture.
- Description: All patches share a texture that is uniform in all directions (isotropic), a statistical property found in 100% of the images. Additionally, they exhibit similar fine edge directions and light/dark boundary orientations compared to random groups.
- Semantic similarity: None.

**Visual pattern · P349 · activation 0.09**

- Title: Brown Human Hair.
- Description: The majority of the patches (Anchor, Match 2, Match 3, Match 4) feature human hair, which is predominantly brown and shares similar brightness and micro-texture characteristics.
- Semantic similarity: Human hair.

**Temporal pattern · T960**

- Direction: leftward.
- Magnitude: the concept's patches move at the 75th percentile of patch speeds in the dataset (± 3).
- This patch moves at the 76th percentile.

**Saliency of this patch**

- 100th percentile of predicted saliency in its frame (mean predicted saliency 38.286).

**Top-3 visual concepts at this patch (activation order)**

- P7, activation 0.81:
- – At this patch: unary 100th, contextual 100th percentile among this frame's visual concept scores.
- – Its 99 patches in the prototype graph: saliency 100 ± 1, unary 100 ± 0, contextual 100 ± 0 percentile, each within its own frame.
- P427, activation 0.10:
- – At this patch: unary 98th, contextual 98th percentile among this frame's visual concept scores.
- – Its 100 patches in the prototype graph: saliency 99 ± 1, unary 99 ± 0, contextual 100 ± 0 percentile, each within its own frame.
- P349, activation 0.09:
- – At this patch: unary 97th, contextual 97th percentile among this frame's visual concept scores.
- – Its 100 patches in the prototype graph: saliency 98 ± 2, unary 98 ± 1, contextual 99 ± 1 percentile, each within its own frame.

**Top-3 temporal concepts at this patch (activation order)**

- T622, activation 0.41:
- – At this patch: unary 83rd, contextual 87th percentile among this frame's temporal concept scores.
- – Its 100 patches in the prototype graph: saliency 49 ± 30, unary 52 ± 19, contextual 38 ± 20 percentile, each within its own frame.
- T960 (matched), activation 0.32:
- – At this patch: unary 89th, contextual 87th percentile among this frame's temporal concept scores.
- – Its 100 patches in the prototype graph: saliency 50 ± 31, unary 66 ± 16, contextual 44 ± 18 percentile, each within its own frame.
- T273, activation 0.27:
- – At this patch: unary 94th, contextual 86th percentile among this frame's temporal concept scores.
- – Its 100 patches in the prototype graph: saliency 45 ± 30, unary 69 ± 11, contextual 45 ± 13 percentile, each within its own frame.

**Concept shares of each category's priority**

- Visual priority at this patch: P7 92% (88% of the patch), P427 6% (5% of the patch), P349 2% (2% of the patch).
- Temporal priority at this patch: T622 37% (0% of the patch), T960 33% (0% of the patch) (matched), T273 30% (0% of the patch).

**Patches activating the chosen prototypes**

- Most contributing visual prototype: P7 (largest share of the visual priority (92%)).
- No other patch in this frame activates P7 in its top 3.
- 1 out of 84 stage 4 patches in the given frame have visual prototype P7 in their top-3 activated prototypes (this patch included).
- 1 out of 84 stage 4 patches in the given frame have visual prototype P427 in their top-3 activated prototypes (this patch included).
- 1 out of 84 stage 4 patches in the given frame have visual prototype P349 in their top-3 activated prototypes (this patch included).
- 1 out of 84 stage 4 patches in the given frame have temporal prototype T960 in their top-3 activated prototypes (this patch included).

**Position**

- Bottom-center block of a 5×5 division of the frame (block row 3, column 2).
- Patches in this block are at the 77 ± 21 percentile of predicted saliency within their frames (21,632 patches from 5408 frames).
- Learned position prior (M_pos) at this cell: 3.85× the average location (rank 7 of 84 locations).

**Category contributions at this patch**

- Contribution to this patch's saliency: visual 96%, position 3%, temporal 1%.

**Absolute gate at this patch**

- Stage-4 gate: 18.46× the frame average (rank 1 of 84 patches) = visual 17.64 + temporal 0.18 + position 0.64.
- Gate of every decoder stage at this cell (finer stages averaged over it): stage1 1.00 (rank 75), stage2 1.00 (rank 48), stage3 17.66 (rank 1), stage4 18.46 (rank 1).
- Agreement of each gate with the final saliency over the frame's 84 stage-4 cells:
- – stage-4 gate: Spearman +0.82, top-10% overlap 62%, final saliency peak is the gate's #1; no one-cell offset agrees better.
- – stage3: Spearman +0.87, top-10% overlap 75%, final saliency peak is the gate's #1; no one-cell offset agrees better.
- Flat gates (no spatial gating, std < 0.02): stage1, stage2.
- Gate units: 1.0 is the frame average; the three stage-4 source terms add up to the gate, so they can be compared across patches (unlike the percentages above).

## Anchor 15424: cell (4, 4)

Video 020 · frame 32 (0032.png)

![Anchor](crops/anchor_15424.png)

### Visual prototype P21 · activation 0.45

```json
{
  "Description of each patch": [
    {
      "Anchor": {
        "Semantic object or part (inside patch)": "Human cheek/jawline",
        "Nearby objects (outside patch)": "Woman in red jacket, child in blue shirt"
      }
    },
    {
      "Match 1": {
        "Semantic object or part (inside patch)": "Human cheek/jawline",
        "Nearby objects (outside patch)": "Woman's face, kitchen shelves"
      }
    },
    {
      "Match 2": {
        "Semantic object or part (inside patch)": "Human cheek/jawline",
        "Nearby objects (outside patch)": "Man wearing a cap, wall"
      }
    },
    {
      "Match 3": {
        "Semantic object or part (inside patch)": "Human shoulder/upper arm",
        "Nearby objects (outside patch)": "Child in white shirt, red polka dot sleeve"
      }
    },
    {
      "Match 4": {
        "Semantic object or part (inside patch)": "Human knee/thigh",
        "Nearby objects (outside patch)": "Person sitting, dogs"
      }
    },
    {
      "Match 5": {
        "Semantic object or part (inside patch)": "Human cheek/jawline",
        "Nearby objects (outside patch)": "Girl in pink shirt, couch"
      }
    }
  ],
  "Semantic similarity": "Human body part",
  "Measured similarities used": [
    "Beyond this, the patches are more alike than random patch groups (each p ≤ 0.003) in brightness, colour and light/dark boundary direction."
  ],
  "Visual pattern title": "Human Body Parts",
  "Description of the common visual pattern": "The majority of the patches (Anchor, Match 1, Match 2, Match 5) strictly share the semantic category of a human facial feature, specifically the cheek or jawline. These patches exhibit similar low-level visual properties, such as skin texture and lighting, consistent with the measured similarities.",
  "Supporting patches": [
    "Anchor",
    "Match 1",
    "Match 2",
    "Match 5"
  ],
  "Non-supporting patches": [
    "Match 3",
    "Match 4"
  ]
}
```

| Match number | Node | Video / frame | Similarity |
| --- | --- | --- | --- |
| 1 | 197174 | 255 / 0672.png | 1.571 |
| 2 | 20696 | 027 / 0352.png | 1.388 |
| 3 | 248021 | 323 / 0032.png | 1.330 |
| 4 | 347310 | 456 / 0224.png | 1.315 |
| 5 | 16423 | 021 / 0224.png | 1.310 |

#### Measured low-level similarities


Beyond this, the patches are more alike than random patch groups (each p ≤ 0.003) in brightness, colour and light/dark boundary direction.

Pattern (LLM): **Human Body Parts** — The majority of the patches (Anchor, Match 1, Match 2, Match 5) strictly share the semantic category of a human facial feature, specifically the cheek or jawline. These patches exhibit similar low-level visual properties, such as skin texture and lighting, consistent with the measured similarities.

Semantic similarity (LLM): Human body part

### Visual prototype P357 · activation 0.40

```json
{
  "Description of each patch": [
    {
      "Anchor": {
        "Semantic object or part (inside patch)": "Human cheek and jawline",
        "Nearby objects (outside patch)": "Woman's red jacket, child's blue shirt, woman's necklace"
      }
    },
    {
      "Match 1": {
        "Semantic object or part (inside patch)": "Human hand and wrist",
        "Nearby objects (outside patch)": "Wristwatch, power drill, white wall"
      }
    },
    {
      "Match 2": {
        "Semantic object or part (inside patch)": "Human cheek and jawline",
        "Nearby objects (outside patch)": "Girl's pink shirt, beige sofa, television"
      }
    },
    {
      "Match 3": {
        "Semantic object or part (inside patch)": "Human cheek and jawline",
        "Nearby objects (outside patch)": "Man's glasses, blue jacket, stadium seating"
      }
    },
    {
      "Match 4": {
        "Semantic object or part (inside patch)": "Human cheek and jawline",
        "Nearby objects (outside patch)": "Person's face, patterned blanket, dark background"
      }
    },
    {
      "Match 5": {
        "Semantic object or part (inside patch)": "Human cheek and jawline",
        "Nearby objects (outside patch)": "Woman's blonde hair, purple dress, event lighting"
      }
    }
  ],
  "Semantic similarity": "Human cheek and jawline",
  "Measured similarities used": [
    "5 of 6 patches are vivid in colour (Anchor, Match 1, Match 3, Match 4, Match 5); random groups reach this 1.5% of the time.",
    "5 of 6 patches are predominantly brown (Anchor, Match 1, Match 3, Match 4, Match 5); random groups reach this <0.1% of the time.",
    "Beyond this, the patches are more alike than random patch groups (each p ≤ 0.005) in brightness (mostly mid-lightness) and light/dark boundary direction."
  ],
  "Visual pattern title": "Human Facial Profile",
  "Description of the common visual pattern": "The majority of the patches (5 out of 6) feature a close-up view of a human cheek and jawline. These patches share vivid colors, predominantly brown tones, and a consistent mid-lightness brightness with similar light/dark boundary directions.",
  "Supporting patches": [
    "Anchor",
    "Match 2",
    "Match 3",
    "Match 4",
    "Match 5"
  ],
  "Non-supporting patches": [
    "Match 1"
  ]
}
```

| Match number | Node | Video / frame | Similarity |
| --- | --- | --- | --- |
| 1 | 58914 | 071 / 0288.png | 1.507 |
| 2 | 16579 | 021 / 0352.png | 1.391 |
| 3 | 161235 | 205 / 0288.png | 1.375 |
| 4 | 305464 | 401 / 0032.png | 1.279 |
| 5 | 106552 | 132 / 0416.png | 1.278 |

#### Measured low-level similarities

- 5 of 6 patches are vivid in colour (Anchor, Match 1, Match 3, Match 4, Match 5); random groups reach this 1.5% of the time.
- 5 of 6 patches are predominantly brown (Anchor, Match 1, Match 3, Match 4, Match 5); random groups reach this <0.1% of the time.

Beyond this, the patches are more alike than random patch groups (each p ≤ 0.005) in brightness (mostly mid-lightness) and light/dark boundary direction.

Pattern (LLM): **Human Facial Profile** — The majority of the patches (5 out of 6) feature a close-up view of a human cheek and jawline. These patches share vivid colors, predominantly brown tones, and a consistent mid-lightness brightness with similar light/dark boundary directions.

Semantic similarity (LLM): Human cheek and jawline

### Visual prototype P391 · activation 0.15

```json
{
  "Description of each patch": [
    {
      "Anchor": {
        "Semantic object or part (inside patch)": "Human face (specifically the cheek and eye area of a child)",
        "Nearby objects (outside patch)": "A woman in a red jacket, a child in a blue shirt, and a person in a red shirt with cartoon characters."
      }
    },
    {
      "Match 1": {
        "Semantic object or part (inside patch)": "Human face (specifically the eye and forehead area of a man)",
        "Nearby objects (outside patch)": "A man in a dark shirt, a grey background, and a black barrier."
      }
    },
    {
      "Match 2": {
        "Semantic object or part (inside patch)": "Road surface (asphalt)",
        "Nearby objects (outside patch)": "Vehicles (cars and trucks), sky, and clouds."
      }
    },
    {
      "Match 3": {
        "Semantic object or part (inside patch)": "Tent fabric (green/yellow material)",
        "Nearby objects (outside patch)": "A man in a blue jacket, trees, and grass."
      }
    },
    {
      "Match 4": {
        "Semantic object or part (inside patch)": "Beehive frame (wooden structure with bees)",
        "Nearby objects (outside patch)": "Other beehives, a person's legs, and foliage."
      }
    },
    {
      "Match 5": {
        "Semantic object or part (inside patch)": "Human skin (specifically the center of a star-shaped mark)",
        "Nearby objects (outside patch)": "A star-shaped pattern made of a glittery or metallic substance on skin."
      }
    }
  ],
  "Semantic similarity": "None",
  "Measured similarities used": [
    "Beyond this, the patches are more alike than random patch groups (each p ≤ 0.006) in light/dark boundary direction and texture directionality (mostly isotropic texture)."
  ],
  "Visual pattern title": "None",
  "Description of the common visual pattern": "None.",
  "Supporting patches": [],
  "Non-supporting patches": []
}
```

| Match number | Node | Video / frame | Similarity |
| --- | --- | --- | --- |
| 1 | 171043 | 218 / 0608.png | 1.491 |
| 2 | 168702 | 216 / 0032.png | 1.371 |
| 3 | 93692 | 116 / 0224.png | 1.280 |
| 4 | 84631 | 104 / 0352.png | 1.267 |
| 5 | 320501 | 421 / 0288.png | 1.194 |

#### Measured low-level similarities


Beyond this, the patches are more alike than random patch groups (each p ≤ 0.006) in light/dark boundary direction and texture directionality (mostly isotropic texture).

Pattern (LLM): **None** — None.

Semantic similarity (LLM): None

### Temporal evidence

Selected temporal prototype 169 (candidates [169, 351, 299]; mean motion distance 0.1671295168843023).

Prototype motion: 0.116 ± 0.029 px/frame; direction Rightward (38.6% of moving mass); static mass 17.7%.

| Match | Node | Video / frame | Motion distance | Speed (px/frame) | Direction |
| --- | --- | --- | --- | --- | --- |
| 1 | 196444 | 255 / 0096.png | 0.1034 | 0.111 | Rightward |
| 2 | 2191 | 004 / 0032.png | 0.1089 | 0.134 | Rightward |
| 3 | 288065 | 379 / 0160.png | 0.1100 | 0.104 | Rightward |
| 4 | 432822 | 570 / 0288.png | 0.1125 | 0.176 | Rightward |
| 5 | 220299 | 287 / 0352.png | 0.1155 | 0.131 | Rightward |

### Explanation

**Explained by stage 4.**

**What drives this patch**

- Visual concepts contribute the most to this patch's saliency (89% of its stage-4 gate).
- Among the top-3 activated visual concepts for this patch, P21 (46%), P357 (31%) and P391 (12%) have the highest contributions.
- Visual concept P21 represents patches with similar low-level visual properties, such as skin texture and lighting, consistent with the measured similarities.
- At this patch, the concept's unary and contextual saliency are at the 96th and 95th percentiles of this frame. This is typical for this concept: across its 99 patches in other frames of the prototype graph, they average the 97th ± 1 and 96th ± 1 percentiles of their frames.
- Patches that activate this concept elsewhere in the dataset are usually salient too: on average they sit at the 94th ± 7 saliency percentile of their frames.
- Visual concept P357 is described as follows: the majority of the patches (5 out of 6) feature a close-up view of a human cheek and jawline. They also share vivid colors, predominantly brown tones, and a consistent mid-lightness brightness with similar light/dark boundary directions.
- At this patch, the concept's unary and contextual saliency are at the 91st and 94th percentiles of this frame. This is lower than usual for this concept: across its 100 patches in other frames of the prototype graph, they average the 96th ± 1 and 97th ± 1 percentiles of their frames.
- Patches that activate this concept elsewhere in the dataset are usually salient too: on average they sit at the 96th ± 4 saliency percentile of their frames.
- Temporal concepts contribute only 2% and position contributes only 10%. Both are minor, so they are not discussed further.
- Overall, the concept-based gate (stage 4) ranks this patch 6th of 84 in the frame (3.49 times the frame average).

**Why this patch is salient**


*What drives the visual contribution here*

| | This patch (4, 4) | Frame average | Peak (P) (4, 5) |
| --- | --- | --- | --- |
| Top-3 visual prototypes (activation · graph saliency) | P21 · 0.45 · 94±7<br>P357 · 0.40 · 96±4<br>P391 · 0.15 · 95±5 | — | P7 · 0.81 · 100±1<br>P427 · 0.10 · 99±1<br>P349 · 0.09 · 98±2 |
| Concepts' unary saliency | 93rd pct | 50th pct | 99th pct |
| Concepts' contextual saliency | 92nd pct | 50th pct | 99th pct |
| Concept activation | 0.37 | 0.36 | 0.69 |
| Weight on visual concepts | 0.76 | 0.45 | 0.79 |
| Visual contribution | 3.09× | 0.04× | 17.64× |

![Visual contribution](explanation/frame_visual_contribution.png) Visual contribution

![Temporal contribution](explanation/frame_temporal_contribution.png) Temporal contribution

![Position contribution](explanation/frame_position_contribution.png) Position contribution

![Combined concept and position saliency (stage-4 gate)](explanation/frame_gate.png) Combined concept and position saliency (stage-4 gate): this patch 3.49×. For this patch: visual 3.09 + temporal 0.06 + position 0.34 = 3.49 times the frame average. The concept-based gate finds the same salient region as the model's final saliency, but ranks the locations inside it differently (5 of the 8 most salient locations are shared; the most salient location is the gate's 1st). The differences come from after the concept-based gate, mostly from a later refinement step that is not explained by concepts (it shares 6 of the 8 most salient locations with the final saliency).

**Comparison with similar patches**

- Of the 2 less salient patches in this frame that also activate P21 and P357, the concept-based gate (stage 4) ranks this patch above all 2 of them, mainly because of its higher visual contribution.

### Explanation inputs

**Visual pattern · P21 · activation 0.45**

- Title: Human Body Parts.
- Description: The majority of the patches (Anchor, Match 1, Match 2, Match 5) strictly share the semantic category of a human facial feature, specifically the cheek or jawline. These patches exhibit similar low-level visual properties, such as skin texture and lighting, consistent with the measured similarities.
- Semantic similarity: Human body part.

**Visual pattern · P357 · activation 0.40**

- Title: Human Facial Profile.
- Description: The majority of the patches (5 out of 6) feature a close-up view of a human cheek and jawline. These patches share vivid colors, predominantly brown tones, and a consistent mid-lightness brightness with similar light/dark boundary directions.
- Semantic similarity: Human cheek and jawline.

**Visual pattern · P391 · activation 0.15**

- Title: None.
- Description: None.
- Semantic similarity: None.

**Temporal pattern · T169**

- Direction: rightward.
- Magnitude: the concept's patches move at the 42nd percentile of patch speeds in the dataset (± 4).
- This patch moves at the 48th percentile.

**Saliency of this patch**

- 99th percentile of predicted saliency in its frame (mean predicted saliency 17.784).

**Top-3 visual concepts at this patch (activation order)**

- P21, activation 0.45:
- – At this patch: unary 96th, contextual 95th percentile among this frame's visual concept scores.
- – Its 99 patches in the prototype graph: saliency 94 ± 7, unary 97 ± 1, contextual 96 ± 1 percentile, each within its own frame.
- P357, activation 0.40:
- – At this patch: unary 91st, contextual 94th percentile among this frame's visual concept scores.
- – Its 100 patches in the prototype graph: saliency 96 ± 4, unary 96 ± 1, contextual 97 ± 1 percentile, each within its own frame.
- P391, activation 0.15:
- – At this patch: unary 94th, contextual 91st percentile among this frame's visual concept scores.
- – Its 100 patches in the prototype graph: saliency 95 ± 5, unary 98 ± 1, contextual 97 ± 1 percentile, each within its own frame.

**Top-3 temporal concepts at this patch (activation order)**

- T169 (matched), activation 0.54:
- – At this patch: unary 39th, contextual 35th percentile among this frame's temporal concept scores.
- – Its 100 patches in the prototype graph: saliency 51 ± 31, unary 42 ± 21, contextual 33 ± 20 percentile, each within its own frame.
- T351, activation 0.25:
- – At this patch: unary 62nd, contextual 75th percentile among this frame's temporal concept scores.
- – Its 100 patches in the prototype graph: saliency 53 ± 30, unary 60 ± 19, contextual 53 ± 21 percentile, each within its own frame.
- T299, activation 0.21:
- – At this patch: unary 51st, contextual 59th percentile among this frame's temporal concept scores.
- – Its 100 patches in the prototype graph: saliency 50 ± 30, unary 53 ± 16, contextual 51 ± 18 percentile, each within its own frame.

**Concept shares of each category's priority**

- Visual priority at this patch: P21 51% (46% of the patch), P357 35% (31% of the patch), P391 14% (12% of the patch).
- Temporal priority at this patch: T351 59% (1% of the patch), T299 25% (0% of the patch), T169 15% (0% of the patch) (matched).

**Patches activating the chosen prototypes**

- Most contributing visual prototype: P21 (largest share of the visual priority (51%)).
- The 2 other patches in this frame that activate P21 sit in positions whose mean saliency is 73 ± 4 percentile; this patch's block (bottom-left) averages the 57th.
- Their learned position prior (M_pos) is 1.47 ± 0.08× the average location; this patch's is 2.03× (rank 13 of 84).
- 3 out of 84 stage 4 patches in the given frame have visual prototype P21 in their top-3 activated prototypes (this patch included).
- Compared with those 3 patches, this patch ranks (1 = highest):
- – Activation of the prototype: 1st of 3 (this patch 0.45; the others 0.32 ± 0.04).
- – Contextual score of the prototype: 1st of 3 (this patch 0.275; the others 0.267 ± 0.004).
- – Position prior (its 5×5 block's mean saliency percentile): 3rd of 3 (this patch 57; the others 73 ± 4).
- Patches with P21 in their top-3, by saliency (each prototype: activation, then unary and contextual percentile in this frame):
- – This patch (4, 4) · bottom-left block (57 ± 28) · M_pos 2.03× (rank 13/84) · saliency 99th percentile (value 17.784) · contributions visual 89%, position 10%, temporal 2%.
-    Stage-4 gate 3.49 (rank 6/84) = visual 3.09 + temporal 0.06 + position 0.34; gates by stage s1 1.00, s2 0.99, s3 8.30, s4 3.49.
-    Its top-3: P21 (0.45, unary 96th, contextual 95th); P357 (0.40, unary 91st, contextual 94th); P391 (0.15, unary 94th, contextual 91st).
- – Cell (5, 5) · bottom-center block (77 ± 21) · M_pos 1.40× (rank 18/84) · saliency 98th percentile (value 16.764) · contributions visual 82%, position 13%, temporal 5%.
-    Stage-4 gate 1.70 (rank 12/84) = visual 1.39 + temporal 0.09 + position 0.22; gates by stage s1 1.00, s2 1.02, s3 6.99, s4 1.70.
-    Its top-3: P34 (0.48, unary 69th, contextual 72nd); P21 (0.27, unary 94th, contextual 93rd); P180 (0.25, unary 91st, contextual 89th).
- – Cell (3, 3) · center-left block (70 ± 26) · M_pos 1.55× (rank 17/84) · saliency 96th percentile (value 9.336) · contributions visual 86%, position 8%, temporal 5%.
-    Stage-4 gate 2.98 (rank 7/84) = visual 2.57 + temporal 0.16 + position 0.24; gates by stage s1 1.00, s2 1.02, s3 4.78, s4 2.98.
-    Its top-3: P21 (0.36, unary 95th, contextual 93rd); P357 (0.36, unary 91st, contextual 93rd); P397 (0.27, unary 88th, contextual 89th).
- Stage-4 gate agrees with the saliency order for 2 of the 2 other patches with P21 (ties within 5% count as agreeing).
- 2 out of 84 stage 4 patches in the given frame have visual prototype P357 in their top-3 activated prototypes (this patch included).
- Compared with those 2 patches, this patch ranks (1 = highest):
- – Activation of the prototype: 1st of 2 (this patch 0.40; the others 0.36 ± 0.00).
- – Contextual score of the prototype: 1st of 2 (this patch 0.272; the others 0.271 ± 0.000).
- – Position prior (its 5×5 block's mean saliency percentile): 2nd of 2 (this patch 57; the others 70 ± 0).
- Patches with P357 in their top-3, by saliency (each prototype: activation, then unary and contextual percentile in this frame):
- – This patch (4, 4) · bottom-left block (57 ± 28) · M_pos 2.03× (rank 13/84) · saliency 99th percentile (value 17.784) · contributions visual 89%, position 10%, temporal 2%.
-    Stage-4 gate 3.49 (rank 6/84) = visual 3.09 + temporal 0.06 + position 0.34; gates by stage s1 1.00, s2 0.99, s3 8.30, s4 3.49.
-    Its top-3: P21 (0.45, unary 96th, contextual 95th); P357 (0.40, unary 91st, contextual 94th); P391 (0.15, unary 94th, contextual 91st).
- – Cell (3, 3) · center-left block (70 ± 26) · M_pos 1.55× (rank 17/84) · saliency 96th percentile (value 9.336) · contributions visual 86%, position 8%, temporal 5%.
-    Stage-4 gate 2.98 (rank 7/84) = visual 2.57 + temporal 0.16 + position 0.24; gates by stage s1 1.00, s2 1.02, s3 4.78, s4 2.98.
-    Its top-3: P21 (0.36, unary 95th, contextual 93rd); P357 (0.36, unary 91st, contextual 93rd); P397 (0.27, unary 88th, contextual 89th).
- Stage-4 gate agrees with the saliency order for 1 of the 1 other patches with P357 (ties within 5% count as agreeing).
- 1 out of 84 stage 4 patches in the given frame have visual prototype P391 in their top-3 activated prototypes (this patch included).
- 1 out of 84 stage 4 patches in the given frame have temporal prototype T169 in their top-3 activated prototypes (this patch included).

**Position**

- Bottom-left block of a 5×5 division of the frame (block row 3, column 1).
- Patches in this block are at the 57 ± 28 percentile of predicted saliency within their frames (32,448 patches from 5408 frames).
- Learned position prior (M_pos) at this cell: 2.03× the average location (rank 13 of 84 locations).

**Category contributions at this patch**

- Contribution to this patch's saliency: visual 89%, position 10%, temporal 2%.

**Absolute gate at this patch**

- Stage-4 gate: 3.49× the frame average (rank 6 of 84 patches) = visual 3.09 + temporal 0.06 + position 0.34.
- Gate of every decoder stage at this cell (finer stages averaged over it): stage1 1.00 (rank 17), stage2 0.99 (rank 59), stage3 8.30 (rank 2), stage4 3.49 (rank 6).
- Agreement of each gate with the final saliency over the frame's 84 stage-4 cells:
- – stage-4 gate: Spearman +0.82, top-10% overlap 62%, final saliency peak is the gate's #1; no one-cell offset agrees better.
- – stage3: Spearman +0.87, top-10% overlap 75%, final saliency peak is the gate's #1; no one-cell offset agrees better.
- Flat gates (no spatial gating, std < 0.02): stage1, stage2.
- Gate units: 1.0 is the frame average; the three stage-4 source terms add up to the gate, so they can be compared across patches (unlike the percentages above).

## Anchor 15437: cell (5, 5)

Video 020 · frame 32 (0032.png)

![Anchor](crops/anchor_15437.png)

### Visual prototype P34 · activation 0.48

```json
{
  "Description of each patch": [
    {
      "Anchor": {
        "Semantic object or part (inside patch)": "Human ear",
        "Nearby objects (outside patch)": "Child's head, red sweater, blue shirt"
      }
    },
    {
      "Match 1": {
        "Semantic object or part (inside patch)": "Human ear",
        "Nearby objects (outside patch)": "Person's face, yellow food container"
      }
    },
    {
      "Match 2": {
        "Semantic object or part (inside patch)": "Human ear",
        "Nearby objects (outside patch)": "Green dinosaur toy, plastic surface"
      }
    },
    {
      "Match 3": {
        "Semantic object or part (inside patch)": "Kitchen faucet",
        "Nearby objects (outside patch)": "Sink, countertop, dishes"
      }
    },
    {
      "Match 4": {
        "Semantic object or part (inside patch)": "Bowl rim",
        "Nearby objects (outside patch)": "Soup, other dishes"
      }
    },
    {
      "Match 5": {
        "Semantic object or part (inside patch)": "Ship hull",
        "Nearby objects (outside patch)": "Water, night sky"
      }
    }
  ],
  "Semantic similarity": "None",
  "Measured similarities used": [
    "Beyond this, the patches are more alike than random patch groups (each p ≤ 0.004) in brightness (mostly mid-lightness), colour (mostly grey) and light/dark boundary direction."
  ],
  "Visual pattern title": "Mid-lightness Grey Patches",
  "Description of the common visual pattern": "The patches share a visual pattern of being mid-lightness in brightness, predominantly grey in color, and featuring a consistent light/dark boundary direction. This pattern is supported by the Anchor, Match 1, Match 2, and Match 3.",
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
| 1 | 359894 | 474 / 0096.png | 1.478 |
| 2 | 324121 | 426 / 0416.png | 1.409 |
| 3 | 83763 | 103 / 0032.png | 1.406 |
| 4 | 74046 | 090 / 0672.png | 1.357 |
| 5 | 148327 | 186 / 0608.png | 1.349 |

#### Measured low-level similarities


Beyond this, the patches are more alike than random patch groups (each p ≤ 0.004) in brightness (mostly mid-lightness), colour (mostly grey) and light/dark boundary direction.

Pattern (LLM): **Mid-lightness Grey Patches** — The patches share a visual pattern of being mid-lightness in brightness, predominantly grey in color, and featuring a consistent light/dark boundary direction. This pattern is supported by the Anchor, Match 1, Match 2, and Match 3.

Semantic similarity (LLM): None

### Visual prototype P21 · activation 0.27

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
        "Semantic object or part (inside patch)": "Human ear",
        "Nearby objects (outside patch)": "Girl's head, ponytail, grey top"
      }
    },
    {
      "Match 2": {
        "Semantic object or part (inside patch)": "Human ear",
        "Nearby objects (outside patch)": "Man's head, patterned cap, black shirt"
      }
    },
    {
      "Match 3": {
        "Semantic object or part (inside patch)": "Human ear",
        "Nearby objects (outside patch)": "Woman's face, shelf, containers"
      }
    },
    {
      "Match 4": {
        "Semantic object or part (inside patch)": "Animal ear",
        "Nearby objects (outside patch)": "Cheetah's head, foliage, dark background"
      }
    },
    {
      "Match 5": {
        "Semantic object or part (inside patch)": "Human ear",
        "Nearby objects (outside patch)": "Hand, power drill, white wall"
      }
    }
  ],
  "Semantic similarity": "Human ear",
  "Measured similarities used": [
    "4 of 6 patches are predominantly brown (Anchor, Match 1, Match 2, Match 5); random groups reach this 0.4% of the time.",
    "Beyond this, the patches are more alike than random patch groups (each p ≤ 0.005) in light/dark boundary direction and texture directionality (mostly isotropic texture)."
  ],
  "Visual pattern title": "Human Ear",
  "Description of the common visual pattern": "The majority of the patches (5 out of 6) feature a human ear, sharing a common biological part and similar isotropic texture. The measured similarities confirm that these patches share consistent light/dark boundary directions and texture statistics.",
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
| 1 | 127918 | 160 / 0352.png | 1.496 |
| 2 | 20696 | 027 / 0352.png | 1.418 |
| 3 | 197090 | 255 / 0608.png | 1.407 |
| 4 | 328217 | 431 / 0544.png | 1.401 |
| 5 | 59262 | 071 / 0544.png | 1.367 |

#### Measured low-level similarities

- 4 of 6 patches are predominantly brown (Anchor, Match 1, Match 2, Match 5); random groups reach this 0.4% of the time.

Beyond this, the patches are more alike than random patch groups (each p ≤ 0.005) in light/dark boundary direction and texture directionality (mostly isotropic texture).

Pattern (LLM): **Human Ear** — The majority of the patches (5 out of 6) feature a human ear, sharing a common biological part and similar isotropic texture. The measured similarities confirm that these patches share consistent light/dark boundary directions and texture statistics.

Semantic similarity (LLM): Human ear

### Visual prototype P180 · activation 0.25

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
        "Semantic object or part (inside patch)": "Airplane wing",
        "Nearby objects (outside patch)": "Airplane fuselage, landing gear, sky"
      }
    },
    {
      "Match 2": {
        "Semantic object or part (inside patch)": "Purple plastic toy",
        "Nearby objects (outside patch)": "Table, other toys, pink bottles"
      }
    },
    {
      "Match 3": {
        "Semantic object or part (inside patch)": "Car side mirror",
        "Nearby objects (outside patch)": "Blue car, driver, window"
      }
    },
    {
      "Match 4": {
        "Semantic object or part (inside patch)": "Wooden log",
        "Nearby objects (outside patch)": "Table, person's hands, other logs"
      }
    },
    {
      "Match 5": {
        "Semantic object or part (inside patch)": "Wooden log",
        "Nearby objects (outside patch)": "Man's hand, beanie, bushes"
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
| 1 | 158815 | 202 / 0160.png | 1.450 |
| 2 | 409973 | 541 / 0096.png | 1.293 |
| 3 | 334698 | 439 / 0288.png | 1.273 |
| 4 | 22744 | 029 / 0480.png | 1.255 |
| 5 | 369460 | 488 / 0096.png | 1.179 |

#### Measured low-level similarities


Beyond this, the patches are more alike than random patch groups (each p ≤ 0.003) in fine edge direction and light/dark boundary direction.

Pattern (LLM): **None** — None

Semantic similarity (LLM): None

### Temporal evidence

Selected temporal prototype 536 (candidates [466, 536, 603]; mean motion distance 0.15963678769628326).

Prototype motion: 0.145 ± 0.032 px/frame; direction Rightward (55.4% of moving mass); static mass 4.9%.

| Match | Node | Video / frame | Motion distance | Speed (px/frame) | Direction |
| --- | --- | --- | --- | --- | --- |
| 1 | 74557 | 091 / 0288.png | 0.1065 | 0.116 | Rightward |
| 2 | 46544 | 057 / 0480.png | 0.1078 | 0.157 | Rightward |
| 3 | 44517 | 055 / 0224.png | 0.1078 | 0.126 | Rightward |
| 4 | 373854 | 493 / 0160.png | 0.1109 | 0.129 | Rightward |
| 5 | 442103 | 583 / 0160.png | 0.1121 | 0.115 | Rightward |

### Explanation

**Partly explained by stage 4.**

**What drives this patch**

- Visual concepts contribute the most to this patch's saliency (82% of its stage-4 gate), followed by position 13%.
- Among the top-3 activated visual concepts for this patch, P21 (49%) and P180 (29%) have the highest contributions. The remaining concept has minor contributions (P34 has 4%).
- The patch actually resembles P34 more closely (activation 0.48 vs 0.27), but P34 has a low unary saliency (69th percentile in this frame), so it contributes less.
- Visual concept P21 is described as follows: the majority of the patches (5 out of 6) feature a human ear, sharing a common biological part and similar isotropic texture. The measured similarities confirm that these patches share consistent light/dark boundary directions and texture statistics.
- At this patch, the concept's unary and contextual saliency are at the 94th and 93rd percentiles of this frame. This is lower than usual for this concept: across its 100 patches in other frames of the prototype graph, they average the 97th ± 1 and 96th ± 1 percentiles of their frames.
- Patches that activate this concept elsewhere in the dataset are usually salient too: on average they sit at the 94th ± 7 saliency percentile of their frames.
- Visual concept P180 is described as follows: none.
- At this patch, the concept's unary and contextual saliency are at the 91st and 89th percentiles of this frame. This is lower than usual for this concept: across its 80 patches in other frames of the prototype graph, they average the 96th ± 1 and 96th ± 2 percentiles of their frames.
- Patches that activate this concept elsewhere in the dataset are usually salient too: on average they sit at the 96th ± 6 saliency percentile of their frames.
- Position contributes 13%. The model's learned position prior favours this location: it is 1.40 times the average location (rank 18 of 84, in the bottom-center region of the frame). Across the dataset, patches in this region average the 77th saliency percentile.
- Temporal concepts contribute only 5%. This is minor, so it is not discussed further.
- Overall, the concept-based gate (stage 4) ranks this patch 12th of 84 in the frame (1.70 times the frame average).

**Why this patch is salient**


*What drives the visual contribution here*

| | This patch (5, 5) | Frame average | Peak (P) (4, 5) |
| --- | --- | --- | --- |
| Top-3 visual prototypes (activation · graph saliency) | P34 · 0.48 · 65±20<br>P21 · 0.27 · 94±7<br>P180 · 0.25 · 96±6 | — | P7 · 0.81 · 100±1<br>P427 · 0.10 · 99±1<br>P349 · 0.09 · 98±2 |
| Concepts' unary saliency | 88th pct | 50th pct | 99th pct |
| Concepts' contextual saliency | 85th pct | 50th pct | 99th pct |
| Concept activation | 0.27 | 0.36 | 0.69 |
| Weight on visual concepts | 0.77 | 0.45 | 0.79 |
| Visual contribution | 1.39× | 0.04× | 17.64× |

![Visual contribution](explanation/frame_visual_contribution.png) Visual contribution

![Temporal contribution](explanation/frame_temporal_contribution.png) Temporal contribution

![Position contribution](explanation/frame_position_contribution.png) Position contribution

![Combined concept and position saliency (stage-4 gate)](explanation/frame_gate.png) Combined concept and position saliency (stage-4 gate): this patch 1.70×. For this patch: visual 1.39 + temporal 0.09 + position 0.22 = 1.70 times the frame average. The concept-based gate finds the same salient region as the model's final saliency, but ranks the locations inside it differently (5 of the 8 most salient locations are shared; the most salient location is the gate's 1st). The differences come from after the concept-based gate, mostly from a later refinement step that is not explained by concepts (it shares 6 of the 8 most salient locations with the final saliency).

**Comparison with similar patches**

- Cell (3, 3) is less salient than this patch but gets a higher stage-4 gate (2.98 vs 1.70, mostly from its visual contribution: 2.57 vs 1.39), so stage 4 alone does not explain why this patch is more salient. This patch is ahead at stage 3, which is not explained by concepts.

### Explanation inputs

**Visual pattern · P34 · activation 0.48**

- Title: Mid-lightness Grey Patches.
- Description: The patches share a visual pattern of being mid-lightness in brightness, predominantly grey in color, and featuring a consistent light/dark boundary direction. This pattern is supported by the Anchor, Match 1, Match 2, and Match 3.
- Semantic similarity: None.

**Visual pattern · P21 · activation 0.27**

- Title: Human Ear.
- Description: The majority of the patches (5 out of 6) feature a human ear, sharing a common biological part and similar isotropic texture. The measured similarities confirm that these patches share consistent light/dark boundary directions and texture statistics.
- Semantic similarity: Human ear.

**Visual pattern · P180 · activation 0.25**

- Title: None.
- Description: None
- Semantic similarity: None.

**Temporal pattern · T536**

- Direction: rightward.
- Magnitude: the concept's patches move at the 46th percentile of patch speeds in the dataset (± 4).
- This patch moves at the 44th percentile.

**Saliency of this patch**

- 98th percentile of predicted saliency in its frame (mean predicted saliency 16.764).

**Top-3 visual concepts at this patch (activation order)**

- P34, activation 0.48:
- – At this patch: unary 69th, contextual 72nd percentile among this frame's visual concept scores.
- – Its 100 patches in the prototype graph: saliency 65 ± 20, unary 86 ± 5, contextual 88 ± 4 percentile, each within its own frame.
- P21, activation 0.27:
- – At this patch: unary 94th, contextual 93rd percentile among this frame's visual concept scores.
- – Its 100 patches in the prototype graph: saliency 94 ± 7, unary 97 ± 1, contextual 96 ± 1 percentile, each within its own frame.
- P180, activation 0.25:
- – At this patch: unary 91st, contextual 89th percentile among this frame's visual concept scores.
- – Its 80 patches in the prototype graph: saliency 96 ± 6, unary 96 ± 1, contextual 96 ± 2 percentile, each within its own frame.

**Top-3 temporal concepts at this patch (activation order)**

- T466, activation 0.51:
- – At this patch: unary 61st, contextual 55th percentile among this frame's temporal concept scores.
- – Its 100 patches in the prototype graph: saliency 55 ± 29, unary 57 ± 21, contextual 43 ± 22 percentile, each within its own frame.
- T536 (matched), activation 0.40:
- – At this patch: unary 53rd, contextual 50th percentile among this frame's temporal concept scores.
- – Its 100 patches in the prototype graph: saliency 42 ± 28, unary 44 ± 19, contextual 30 ± 16 percentile, each within its own frame.
- T603, activation 0.09:
- – At this patch: unary 66th, contextual 70th percentile among this frame's temporal concept scores.
- – Its 100 patches in the prototype graph: saliency 58 ± 30, unary 64 ± 21, contextual 53 ± 22 percentile, each within its own frame.

**Concept shares of each category's priority**

- Visual priority at this patch: P21 60% (49% of the patch), P180 35% (29% of the patch), P34 5% (4% of the patch).
- Temporal priority at this patch: T466 57% (3% of the patch), T536 27% (1% of the patch) (matched), T603 16% (1% of the patch).

**Patches activating the chosen prototypes**

- Most contributing visual prototype: P21 (largest share of the visual priority (60%)).
- The 2 other patches in this frame that activate P21 sit in positions whose mean saliency is 63 ± 6 percentile; this patch's block (bottom-center) averages the 77th.
- Their learned position prior (M_pos) is 1.79 ± 0.24× the average location; this patch's is 1.40× (rank 18 of 84).
- 2 out of 84 stage 4 patches in the given frame have visual prototype P34 in their top-3 activated prototypes (this patch included).
- Compared with those 2 patches, this patch ranks (1 = highest):
- – Activation of the prototype: 2nd of 2 (this patch 0.48; the others 0.58 ± 0.00).
- – Contextual score of the prototype: 2nd of 2 (this patch 0.091; the others 0.097 ± 0.000).
- – Position prior (its 5×5 block's mean saliency percentile): 1st of 2 (this patch 77; the others 70 ± 0).
- Patches with P34 in their top-3, by saliency (each prototype: activation, then unary and contextual percentile in this frame):
- – This patch (5, 5) · bottom-center block (77 ± 21) · M_pos 1.40× (rank 18/84) · saliency 98th percentile (value 16.764) · contributions visual 82%, position 13%, temporal 5%.
-    Stage-4 gate 1.70 (rank 12/84) = visual 1.39 + temporal 0.09 + position 0.22; gates by stage s1 1.00, s2 1.02, s3 6.99, s4 1.70.
-    Its top-3: P34 (0.48, unary 69th, contextual 72nd); P21 (0.27, unary 94th, contextual 93rd); P180 (0.25, unary 91st, contextual 89th).
- – Cell (3, 4) · center-left block (70 ± 26) · M_pos 3.30× (rank 9/84) · saliency 82nd percentile (value -0.756) · contributions position 78%, visual 15%, temporal 7%.
-    Stage-4 gate 0.74 (rank 22/84) = visual 0.11 + temporal 0.05 + position 0.57; gates by stage s1 1.00, s2 0.99, s3 0.94, s4 0.74.
-    Its top-3: P34 (0.58, unary 70th, contextual 73rd); P178 (0.27, unary 44th, contextual 45th); P488 (0.15, unary 61st, contextual 67th).
- Stage-4 gate agrees with the saliency order for 1 of the 1 other patches with P34 (ties within 5% count as agreeing).
- 3 out of 84 stage 4 patches in the given frame have visual prototype P21 in their top-3 activated prototypes (this patch included).
- Compared with those 3 patches, this patch ranks (1 = highest):
- – Activation of the prototype: 3rd of 3 (this patch 0.27; the others 0.40 ± 0.04).
- – Contextual score of the prototype: 3rd of 3 (this patch 0.263; the others 0.273 ± 0.002).
- – Position prior (its 5×5 block's mean saliency percentile): 1st of 3 (this patch 77; the others 63 ± 6).
- Patches with P21 in their top-3, by saliency (each prototype: activation, then unary and contextual percentile in this frame):
- – Cell (4, 4) · bottom-left block (57 ± 28) · M_pos 2.03× (rank 13/84) · saliency 99th percentile (value 17.784) · contributions visual 89%, position 10%, temporal 2%.
-    Stage-4 gate 3.49 (rank 6/84) = visual 3.09 + temporal 0.06 + position 0.34; gates by stage s1 1.00, s2 0.99, s3 8.30, s4 3.49.
-    Its top-3: P21 (0.45, unary 96th, contextual 95th); P357 (0.40, unary 91st, contextual 94th); P391 (0.15, unary 94th, contextual 91st).
- – This patch (5, 5) · bottom-center block (77 ± 21) · M_pos 1.40× (rank 18/84) · saliency 98th percentile (value 16.764) · contributions visual 82%, position 13%, temporal 5%.
-    Stage-4 gate 1.70 (rank 12/84) = visual 1.39 + temporal 0.09 + position 0.22; gates by stage s1 1.00, s2 1.02, s3 6.99, s4 1.70.
-    Its top-3: P34 (0.48, unary 69th, contextual 72nd); P21 (0.27, unary 94th, contextual 93rd); P180 (0.25, unary 91st, contextual 89th).
- – Cell (3, 3) · center-left block (70 ± 26) · M_pos 1.55× (rank 17/84) · saliency 96th percentile (value 9.336) · contributions visual 86%, position 8%, temporal 5%.
-    Stage-4 gate 2.98 (rank 7/84) = visual 2.57 + temporal 0.16 + position 0.24; gates by stage s1 1.00, s2 1.02, s3 4.78, s4 2.98.
-    Its top-3: P21 (0.36, unary 95th, contextual 93rd); P357 (0.36, unary 91st, contextual 93rd); P397 (0.27, unary 88th, contextual 89th).
- Stage-4 gate agrees with the saliency order for 1 of the 2 other patches with P21 (ties within 5% count as agreeing).
- – Not explained by stage 4: this patch has higher saliency than cell (3, 3), but its stage-4 gate is lower (1.70 vs 2.98); this patch leads in the stage3 gate, whose concepts are not interpreted.
- 1 out of 84 stage 4 patches in the given frame have visual prototype P180 in their top-3 activated prototypes (this patch included).
- 1 out of 84 stage 4 patches in the given frame have temporal prototype T536 in their top-3 activated prototypes (this patch included).

**Position**

- Bottom-center block of a 5×5 division of the frame (block row 3, column 2).
- Patches in this block are at the 77 ± 21 percentile of predicted saliency within their frames (21,632 patches from 5408 frames).
- Learned position prior (M_pos) at this cell: 1.40× the average location (rank 18 of 84 locations).

**Category contributions at this patch**

- Contribution to this patch's saliency: visual 82%, position 13%, temporal 5%.

**Absolute gate at this patch**

- Stage-4 gate: 1.70× the frame average (rank 12 of 84 patches) = visual 1.39 + temporal 0.09 + position 0.22.
- Gate of every decoder stage at this cell (finer stages averaged over it): stage1 1.00 (rank 71), stage2 1.02 (rank 11), stage3 6.99 (rank 3), stage4 1.70 (rank 12).
- Agreement of each gate with the final saliency over the frame's 84 stage-4 cells:
- – stage-4 gate: Spearman +0.82, top-10% overlap 62%, final saliency peak is the gate's #1; no one-cell offset agrees better.
- – stage3: Spearman +0.87, top-10% overlap 75%, final saliency peak is the gate's #1; no one-cell offset agrees better.
- Flat gates (no spatial gating, std < 0.02): stage1, stage2.
- Gate units: 1.0 is the frame average; the three stage-4 source terms add up to the gate, so they can be compared across patches (unlike the percentages above).
