# Visual pattern report

Video 090 · 0032.png · frame position 32 · complete

![Selected frame and salient anchors](salient_anchors.png)

![Predicted saliency overlay on the original frame](predicted_saliency.png)

Blue = lower predicted saliency; red = higher predicted saliency. Colors are normalized within each frame.

## Anchor 73192: cell (2, 4)

Video 090 · frame 32 (0032.png)

![Anchor](crops/anchor_73192.png)

### Visual prototype P174 · activation 0.51

```json
{
  "Description of each patch": [
    {
      "Anchor": {
        "Semantic object or part (inside patch)": "Cooked meat (pork ribs)",
        "Nearby objects (outside patch)": "Plate, chopsticks, sauce"
      }
    },
    {
      "Match 1": {
        "Semantic object or part (inside patch)": "Clouds",
        "Nearby objects (outside patch)": "Metal pole, blue sky"
      }
    },
    {
      "Match 2": {
        "Semantic object or part (inside patch)": "Foggy or misty surface",
        "Nearby objects (outside patch)": "Ground, reddish textured object"
      }
    },
    {
      "Match 3": {
        "Semantic object or part (inside patch)": "Clouds",
        "Nearby objects (outside patch)": "Sky, distant land/horizon"
      }
    },
    {
      "Match 4": {
        "Semantic object or part (inside patch)": "Clouds",
        "Nearby objects (outside patch)": "Blue sky"
      }
    },
    {
      "Match 5": {
        "Semantic object or part (inside patch)": "Clouds",
        "Nearby objects (outside patch)": "Trees, sky"
      }
    }
  ],
  "Semantic similarity": "None",
  "Measured similarities used": [
    "5 of 6 patches are predominantly grey (Anchor, Match 2, Match 3, Match 4, Match 5); random groups reach this 0.6% of the time.",
    "Beyond this, the patches are more alike than random patch groups (each p ≤ 0.006) in brightness (mostly bright) and light/dark boundary direction."
  ],
  "Visual pattern title": "Predominantly Grey Texture",
  "Description of the common visual pattern": "The majority of the patches (5 out of 6) share a predominantly grey coloration and high brightness. This visual pattern is supported by the Anchor, Match 2, Match 3, Match 4, and Match 5.",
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
| 1 | 86917 | 106 / 0288.png | 1.423 |
| 2 | 359954 | 474 / 0160.png | 1.416 |
| 3 | 321916 | 423 / 0096.png | 1.383 |
| 4 | 223906 | 292 / 0288.png | 1.377 |
| 5 | 424117 | 559 / 0480.png | 1.359 |

#### Measured low-level similarities

- 5 of 6 patches are predominantly grey (Anchor, Match 2, Match 3, Match 4, Match 5); random groups reach this 0.6% of the time.

Beyond this, the patches are more alike than random patch groups (each p ≤ 0.006) in brightness (mostly bright) and light/dark boundary direction.

Pattern (LLM): **Predominantly Grey Texture** — The majority of the patches (5 out of 6) share a predominantly grey coloration and high brightness. This visual pattern is supported by the Anchor, Match 2, Match 3, Match 4, and Match 5.

Semantic similarity (LLM): None

### Visual prototype P45 · activation 0.34

```json
{
  "Description of each patch": [
    {
      "Anchor": {
        "Semantic object or part (inside patch)": "Piece of cooked meat",
        "Nearby objects (outside patch)": "Plate, chopsticks, other food"
      }
    },
    {
      "Match 1": {
        "Semantic object or part (inside patch)": "Ocean water",
        "Nearby objects (outside patch)": "Beach, waves, buildings"
      }
    },
    {
      "Match 2": {
        "Semantic object or part (inside patch)": "Volcanic ash cloud",
        "Nearby objects (outside patch)": "Mountains, news ticker"
      }
    },
    {
      "Match 3": {
        "Semantic object or part (inside patch)": "Mountain slope",
        "Nearby objects (outside patch)": "Rocks, vegetation, snow"
      }
    },
    {
      "Match 4": {
        "Semantic object or part (inside patch)": "Person's back",
        "Nearby objects (outside patch)": "Wooden frame, floor"
      }
    },
    {
      "Match 5": {
        "Semantic object or part (inside patch)": "Purple fabric",
        "Nearby objects (outside patch)": "White sheet, scissors"
      }
    }
  ],
  "Semantic similarity": "None",
  "Measured similarities used": [
    "6 of 6 patches are predominantly grey (Anchor, Match 1, Match 2, Match 3, Match 4, Match 5); random groups reach this <0.1% of the time.",
    "Beyond this, the patches are more alike than random patch groups (each p ≤ 0.002) in light/dark boundary direction."
  ],
  "Visual pattern title": "Grey Texture and Boundary Consistency",
  "Description of the common visual pattern": "All patches are predominantly grey and share a consistent light/dark boundary direction. This pattern is supported by all six images.",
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
| 1 | 374263 | 493 / 0480.png | 1.445 |
| 2 | 151675 | 191 / 0480.png | 1.374 |
| 3 | 3884 | 005 / 0416.png | 1.367 |
| 4 | 86142 | 105 / 0352.png | 1.319 |
| 5 | 304554 | 399 / 0224.png | 1.312 |

#### Measured low-level similarities

- 6 of 6 patches are predominantly grey (Anchor, Match 1, Match 2, Match 3, Match 4, Match 5); random groups reach this <0.1% of the time.

Beyond this, the patches are more alike than random patch groups (each p ≤ 0.002) in light/dark boundary direction.

Pattern (LLM): **Grey Texture and Boundary Consistency** — All patches are predominantly grey and share a consistent light/dark boundary direction. This pattern is supported by all six images.

Semantic similarity (LLM): None

### Visual prototype P22 · activation 0.15

```json
{
  "Description of each patch": [
    {
      "Anchor": {
        "Semantic object or part (inside patch)": "Wall",
        "Nearby objects (outside patch)": "Plate of food"
      }
    },
    {
      "Match 1": {
        "Semantic object or part (inside patch)": "Wall",
        "Nearby objects (outside patch)": "Fruit"
      }
    },
    {
      "Match 2": {
        "Semantic object or part (inside patch)": "Wall",
        "Nearby objects (outside patch)": "Person's head"
      }
    },
    {
      "Match 3": {
        "Semantic object or part (inside patch)": "Wall",
        "Nearby objects (outside patch)": "Person's arm"
      }
    },
    {
      "Match 4": {
        "Semantic object or part (inside patch)": "Wall",
        "Nearby objects (outside patch)": "Pictures and sofa"
      }
    },
    {
      "Match 5": {
        "Semantic object or part (inside patch)": "Wall",
        "Nearby objects (outside patch)": "Furniture"
      }
    }
  ],
  "Semantic similarity": "Wall",
  "Measured similarities used": [
    "5 of 6 patches are achromatic",
    "6 of 6 patches are bright",
    "5 of 6 patches have low contrast",
    "5 of 6 patches are smooth",
    "6 of 6 patches are predominantly grey",
    "Patches are more alike than random patch groups in light/dark boundary direction"
  ],
  "Visual pattern title": "Uniform Background Wall",
  "Description of the common visual pattern": "The majority of patches (5 out of 6) depict a smooth, predominantly grey wall surface. These patches share low contrast and achromatic properties, serving as a uniform background behind various foreground objects.",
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
| 1 | 366781 | 483 / 0288.png | 1.506 |
| 2 | 403744 | 532 / 0480.png | 1.488 |
| 3 | 17783 | 023 / 0288.png | 1.481 |
| 4 | 104963 | 130 / 0160.png | 1.467 |
| 5 | 365521 | 481 / 0160.png | 1.434 |

#### Measured low-level similarities

- 5 of 6 patches are achromatic (Anchor, Match 1, Match 3, Match 4, Match 5); random groups reach this 1.1% of the time.
- 6 of 6 patches are bright (Anchor, Match 1, Match 2, Match 3, Match 4, Match 5); random groups reach this 0.4% of the time.
- 5 of 6 patches have low contrast (Match 1, Match 2, Match 3, Match 4, Match 5); random groups reach this 1.7% of the time.
- 5 of 6 patches are smooth (Match 1, Match 2, Match 3, Match 4, Match 5); random groups reach this 1.7% of the time.
- 6 of 6 patches are predominantly grey (Anchor, Match 1, Match 2, Match 3, Match 4, Match 5); random groups reach this <0.1% of the time.

Beyond this, the patches are more alike than random patch groups (each p ≤ 0.004) in light/dark boundary direction.

Pattern (LLM): **Uniform Background Wall** — The majority of patches (5 out of 6) depict a smooth, predominantly grey wall surface. These patches share low contrast and achromatic properties, serving as a uniform background behind various foreground objects.

Semantic similarity (LLM): Wall

### Temporal evidence

Selected temporal prototype 158 (candidates [158, 151, 835]; mean motion distance 0.08062323678375011).

Prototype motion: 0.830 ± 0.084 px/frame; direction Down-right (73.0% of moving mass); static mass 0.7%.

| Match | Node | Video / frame | Motion distance | Speed (px/frame) | Direction |
| --- | --- | --- | --- | --- | --- |
| 1 | 307386 | 403 / 0480.png | 0.0096 | 0.935 | Down-right |
| 2 | 282132 | 371 / 0032.png | 0.0103 | 0.923 | Down-right |
| 3 | 24869 | 032 / 0224.png | 0.0152 | 0.909 | Down-right |
| 4 | 158244 | 201 / 0160.png | 0.0156 | 0.929 | Down-right |
| 5 | 115410 | 145 / 0544.png | 0.0174 | 0.931 | Down-right |

### Explanation inputs

**Visual pattern · P174 · activation 0.51**

- Title: Predominantly Grey Texture.
- Description: The majority of the patches (5 out of 6) share a predominantly grey coloration and high brightness. This visual pattern is supported by the Anchor, Match 2, Match 3, Match 4, and Match 5.
- Semantic similarity: None.

**Visual pattern · P45 · activation 0.34**

- Title: Grey Texture and Boundary Consistency.
- Description: All patches are predominantly grey and share a consistent light/dark boundary direction. This pattern is supported by all six images.
- Semantic similarity: None.

**Visual pattern · P22 · activation 0.15**

- Title: Uniform Background Wall.
- Description: The majority of patches (5 out of 6) depict a smooth, predominantly grey wall surface. These patches share low contrast and achromatic properties, serving as a uniform background behind various foreground objects.
- Semantic similarity: Wall.

**Temporal pattern · T158**

- Direction: down-right.
- Magnitude: the concept's patches move at the 81st percentile of patch speeds in the dataset (± 2).
- This patch moves at the 84th percentile.

**Saliency of this patch**

- 100th percentile of predicted saliency in its frame (mean predicted saliency 10.522).

**Top-3 visual concepts at this patch (activation order)**

- P174, activation 0.51:
- – At this patch: unary 16th, contextual 22nd percentile among this frame's visual concept scores.
- – Its 100 patches in the prototype graph: saliency 46 ± 23, unary 31 ± 8, contextual 37 ± 9 percentile, each within its own frame.
- P45, activation 0.34:
- – At this patch: unary 82nd, contextual 86th percentile among this frame's visual concept scores.
- – Its 100 patches in the prototype graph: saliency 82 ± 15, unary 90 ± 4, contextual 92 ± 3 percentile, each within its own frame.
- P22, activation 0.15:
- – At this patch: unary 29th, contextual 31st percentile among this frame's visual concept scores.
- – Its 100 patches in the prototype graph: saliency 25 ± 26, unary 52 ± 9, contextual 57 ± 7 percentile, each within its own frame.

**Top-3 temporal concepts at this patch (activation order)**

- T158 (matched), activation 0.44:
- – At this patch: unary 32nd, contextual 35th percentile among this frame's temporal concept scores.
- – Its 100 patches in the prototype graph: saliency 50 ± 32, unary 44 ± 21, contextual 43 ± 22 percentile, each within its own frame.
- T151, activation 0.28:
- – At this patch: unary 45th, contextual 58th percentile among this frame's temporal concept scores.
- – Its 100 patches in the prototype graph: saliency 52 ± 26, unary 37 ± 20, contextual 34 ± 17 percentile, each within its own frame.
- T835, activation 0.28:
- – At this patch: unary 63rd, contextual 69th percentile among this frame's temporal concept scores.
- – Its 100 patches in the prototype graph: saliency 60 ± 28, unary 56 ± 21, contextual 50 ± 21 percentile, each within its own frame.

**Concept shares of each category's priority**

- Visual priority at this patch: P45 97% (45% of the patch), P174 2% (1% of the patch), P22 1% (1% of the patch).
- Temporal priority at this patch: T835 42% (3% of the patch), T151 32% (3% of the patch), T158 26% (2% of the patch) (matched).

**Patches activating the chosen prototypes**

- Most contributing visual prototype: P45 (largest share of the visual priority (97%)).
- The 3 other patches in this frame that activate P45 sit in positions whose mean saliency is 61 ± 13 percentile; this patch's block (top-left) averages the 56th.
- Their learned position prior (M_pos) is 2.00 ± 2.49× the average location; this patch's is 2.72× (rank 10 of 84).
- 1 out of 84 stage 4 patches in the given frame have visual prototype P174 in their top-3 activated prototypes (this patch included).
- 4 out of 84 stage 4 patches in the given frame have visual prototype P45 in their top-3 activated prototypes (this patch included).
- Compared with those 4 patches, this patch ranks (1 = highest):
- – Activation of the prototype: 3rd of 4 (this patch 0.34; the others 0.34 ± 0.08).
- – Contextual score of the prototype: 3rd of 4 (this patch 0.169; the others 0.169 ± 0.007).
- – Position prior (its 5×5 block's mean saliency percentile): 3rd of 4 (this patch 56; the others 61 ± 13).
- Patches with P45 in their top-3, by saliency (each prototype: activation, then unary and contextual percentile in this frame):
- – This patch (2, 4) · top-left block (56 ± 29) · M_pos 2.72× (rank 10/84) · saliency 100th percentile (value 10.522) · contributions visual 46%, position 46%, temporal 8%.
-    Stage-4 gate 1.11 (rank 24/84) = visual 0.51 + temporal 0.09 + position 0.51; gates by stage s1 1.00, s2 0.99, s3 2.67, s4 1.11.
-    Its top-3: P174 (0.51, unary 16th, contextual 22nd); P45 (0.34, unary 82nd, contextual 86th); P22 (0.15, unary 29th, contextual 31st).
- – Cell (2, 5) · top-center block (79 ± 22) · M_pos 5.52× (rank 4/84) · saliency 95th percentile (value 4.770) · contributions visual 60%, position 36%, temporal 4%.
-    Stage-4 gate 3.20 (rank 8/84) = visual 1.93 + temporal 0.12 + position 1.15; gates by stage s1 1.00, s2 1.01, s3 1.69, s4 3.20.
-    Its top-3: P45 (0.41, unary 83rd, contextual 88th); P22 (0.37, unary 33rd, contextual 34th); P397 (0.22, unary 93rd, contextual 95th).
- – Cell (6, 6) · bottom boundary-center block (47 ± 25) · M_pos 0.26× (rank 42/84) · saliency 42nd percentile (value -3.818) · contributions visual 74%, position 26%, temporal 0%.
-    Stage-4 gate 0.59 (rank 34/84) = visual 0.44 + temporal 0.00 + position 0.15; gates by stage s1 1.00, s2 0.99, s3 0.38, s4 0.59.
-    Its top-3: P45 (0.38, unary 82nd, contextual 87th); P295 (0.38, unary 60th, contextual 59th); P509 (0.24, unary 33rd, contextual 35th).
- – Cell (5, 2) · bottom-left block (57 ± 28) · M_pos 0.24× (rank 44/84) · saliency 11th percentile (value -3.916) · contributions visual 62%, position 38%, temporal 0%.
-    Stage-4 gate 0.38 (rank 42/84) = visual 0.24 + temporal 0.00 + position 0.14; gates by stage s1 1.01, s2 1.01, s3 0.09, s4 0.38.
-    Its top-3: P509 (0.51, unary 35th, contextual 39th); P70 (0.26, unary 56th, contextual 53rd); P45 (0.23, unary 80th, contextual 85th).
- Stage-4 gate agrees with the saliency order for 2 of the 3 other patches with P45 (ties within 5% count as agreeing).
- – Not explained by stage 4: this patch has higher saliency than cell (2, 5), but its stage-4 gate is lower (1.11 vs 3.20); this patch leads in the stage3 gate, whose concepts are not interpreted.
- 3 out of 84 stage 4 patches in the given frame have visual prototype P22 in their top-3 activated prototypes (this patch included).
- Compared with those 3 patches, this patch ranks (1 = highest):
- – Activation of the prototype: 2nd of 3 (this patch 0.15; the others 0.23 ± 0.14).
- – Contextual score of the prototype: 2nd of 3 (this patch -0.072; the others -0.069 ± 0.006).
- – Position prior (its 5×5 block's mean saliency percentile): 2nd of 3 (this patch 56; the others 63 ± 16).
- Patches with P22 in their top-3, by saliency (each prototype: activation, then unary and contextual percentile in this frame):
- – This patch (2, 4) · top-left block (56 ± 29) · M_pos 2.72× (rank 10/84) · saliency 100th percentile (value 10.522) · contributions visual 46%, position 46%, temporal 8%.
-    Stage-4 gate 1.11 (rank 24/84) = visual 0.51 + temporal 0.09 + position 0.51; gates by stage s1 1.00, s2 0.99, s3 2.67, s4 1.11.
-    Its top-3: P174 (0.51, unary 16th, contextual 22nd); P45 (0.34, unary 82nd, contextual 86th); P22 (0.15, unary 29th, contextual 31st).
- – Cell (2, 5) · top-center block (79 ± 22) · M_pos 5.52× (rank 4/84) · saliency 95th percentile (value 4.770) · contributions visual 60%, position 36%, temporal 4%.
-    Stage-4 gate 3.20 (rank 8/84) = visual 1.93 + temporal 0.12 + position 1.15; gates by stage s1 1.00, s2 1.01, s3 1.69, s4 3.20.
-    Its top-3: P45 (0.41, unary 83rd, contextual 88th); P22 (0.37, unary 33rd, contextual 34th); P397 (0.22, unary 93rd, contextual 95th).
- – Cell (6, 5) · bottom boundary-center block (47 ± 25) · M_pos 0.31× (rank 39/84) · saliency 34th percentile (value -3.867) · contributions position 75%, visual 21%, temporal 4%.
-    Stage-4 gate 0.20 (rank 53/84) = visual 0.04 + temporal 0.01 + position 0.15; gates by stage s1 1.00, s2 1.00, s3 0.27, s4 0.20.
-    Its top-3: P106 (0.75, unary 16th, contextual 23rd); P476 (0.15, unary 59th, contextual 60th); P22 (0.10, unary 28th, contextual 30th).
- Stage-4 gate agrees with the saliency order for 1 of the 2 other patches with P22 (ties within 5% count as agreeing).
- – Not explained by stage 4: this patch has higher saliency than cell (2, 5), but its stage-4 gate is lower (1.11 vs 3.20); this patch leads in the stage3 gate, whose concepts are not interpreted.
- 1 out of 84 stage 4 patches in the given frame have temporal prototype T158 in their top-3 activated prototypes (this patch included).

**Position**

- Top-left block of a 5×5 division of the frame (block row 1, column 1).
- Patches in this block are at the 56 ± 29 percentile of predicted saliency within their frames (32,448 patches from 5408 frames).
- Learned position prior (M_pos) at this cell: 2.72× the average location (rank 10 of 84 locations).

**Category contributions at this patch**

- Contribution to this patch's saliency: visual 46%, position 46%, temporal 8%.

**Absolute gate at this patch**

- Stage-4 gate: 1.11× the frame average (rank 24 of 84 patches) = visual 0.51 + temporal 0.09 + position 0.51.
- Gate of every decoder stage at this cell (finer stages averaged over it): stage1 1.00 (rank 27), stage2 0.99 (rank 65), stage3 2.67 (rank 8), stage4 1.11 (rank 24).
- Agreement of each gate with the final saliency over the frame's 84 stage-4 cells:
- – stage-4 gate: Spearman +0.83.
- – stage1: Spearman -0.20.
- – stage2: Spearman +0.00.
- – stage3: Spearman +0.95.
- Gate units: 1.0 is the frame average; the three stage-4 source terms add up to the gate, so they can be compared across patches (unlike the percentages above).

## Anchor 73209: cell (3, 9)

Video 090 · frame 32 (0032.png)

![Anchor](crops/anchor_73209.png)

### Visual prototype P33 · activation 0.36

```json
{
  "Description of each patch": [
    {
      "Anchor": {
        "Semantic object or part (inside patch)": "Dark food ingredient (likely wood ear mushroom or similar)",
        "Nearby objects (outside patch)": "Other food items in a bowl"
      }
    },
    {
      "Match 1": {
        "Semantic object or part (inside patch)": "Dark water surface",
        "Nearby objects (outside patch)": "Koi fish, grass"
      }
    },
    {
      "Match 2": {
        "Semantic object or part (inside patch)": "Dark water surface",
        "Nearby objects (outside patch)": "Wave crest"
      }
    },
    {
      "Match 3": {
        "Semantic object or part (inside patch)": "Dark water surface",
        "Nearby objects (outside patch)": "River bank, fishing rod"
      }
    },
    {
      "Match 4": {
        "Semantic object or part (inside patch)": "Dark foliage/shadows",
        "Nearby objects (outside patch)": "Amusement park structures"
      }
    },
    {
      "Match 5": {
        "Semantic object or part (inside patch)": "Dark water surface",
        "Nearby objects (outside patch)": "Fish"
      }
    }
  ],
  "Semantic similarity": "None",
  "Measured similarities used": [
    "6 of 6 patches are predominantly black (Anchor, Match 1, Match 2, Match 3, Match 4, Match 5); random groups reach this 0.3% of the time.",
    "Beyond this, the patches are more alike than random patch groups (each p ≤ 0.004) in brightness (mostly dark) and contrast with the surroundings (mostly differs moderately from its surround)."
  ],
  "Visual pattern title": "Dark Texture",
  "Description of the common visual pattern": "The patches share a visual pattern of being predominantly black or very dark with moderate contrast against their surroundings. This low-level similarity is consistent across all images, despite the semantic objects being different.",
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
| 1 | 376465 | 495 / 0544.png | 1.484 |
| 2 | 70019 | 084 / 0096.png | 1.389 |
| 3 | 25167 | 033 / 0032.png | 1.366 |
| 4 | 343964 | 451 / 0224.png | 1.358 |
| 5 | 271433 | 357 / 0032.png | 1.343 |

#### Measured low-level similarities

- 6 of 6 patches are predominantly black (Anchor, Match 1, Match 2, Match 3, Match 4, Match 5); random groups reach this 0.3% of the time.

Beyond this, the patches are more alike than random patch groups (each p ≤ 0.004) in brightness (mostly dark) and contrast with the surroundings (mostly differs moderately from its surround).

Pattern (LLM): **Dark Texture** — The patches share a visual pattern of being predominantly black or very dark with moderate contrast against their surroundings. This low-level similarity is consistent across all images, despite the semantic objects being different.

Semantic similarity (LLM): None

### Visual prototype P549 · activation 0.36

```json
{
  "Description of each patch": [
    {
      "Anchor": {
        "Semantic object or part (inside patch)": "Food (mushrooms and fried onions)",
        "Nearby objects (outside patch)": "White bowl with green rim"
      }
    },
    {
      "Match 1": {
        "Semantic object or part (inside patch)": "Human hair (dark)",
        "Nearby objects (outside patch)": "Human head, blonde hair"
      }
    },
    {
      "Match 2": {
        "Semantic object or part (inside patch)": "Human hair (dark)",
        "Nearby objects (outside patch)": "Greek flag, person's shoulder"
      }
    },
    {
      "Match 3": {
        "Semantic object or part (inside patch)": "Animal fur (horse)",
        "Nearby objects (outside patch)": "Rider, arena sand"
      }
    },
    {
      "Match 4": {
        "Semantic object or part (inside patch)": "Human skin (arm)",
        "Nearby objects (outside patch)": "Blue apron, yellow shirt"
      }
    },
    {
      "Match 5": {
        "Semantic object or part (inside patch)": "Knife blade (metal)",
        "Nearby objects (outside patch)": "Dough, cutting board"
      }
    }
  ],
  "Semantic similarity": "None",
  "Measured similarities used": [
    "6 of 6 patches are dark (Anchor, Match 1, Match 2, Match 3, Match 4, Match 5); random groups reach this <0.1% of the time.",
    "Beyond this, the patches are more alike than random patch groups (each p ≤ 0.007) in colour (mostly black), light/dark boundary direction and texture scale."
  ],
  "Visual pattern title": "Dark Texture Patches",
  "Description of the common visual pattern": "All patches contain dark, textured surfaces that are visually similar in low-level features. The pattern is defined by the dark coloration and the specific texture scale of the objects, which includes organic materials like hair and fur, as well as inorganic materials like metal and food.",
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
| 1 | 266464 | 350 / 0224.png | 1.378 |
| 2 | 372170 | 490 / 0544.png | 1.373 |
| 3 | 181231 | 235 / 0160.png | 1.324 |
| 4 | 451137 | 596 / 0416.png | 1.320 |
| 5 | 143907 | 180 / 0672.png | 1.292 |

#### Measured low-level similarities

- 6 of 6 patches are dark (Anchor, Match 1, Match 2, Match 3, Match 4, Match 5); random groups reach this <0.1% of the time.

Beyond this, the patches are more alike than random patch groups (each p ≤ 0.007) in colour (mostly black), light/dark boundary direction and texture scale.

Pattern (LLM): **Dark Texture Patches** — All patches contain dark, textured surfaces that are visually similar in low-level features. The pattern is defined by the dark coloration and the specific texture scale of the objects, which includes organic materials like hair and fur, as well as inorganic materials like metal and food.

Semantic similarity (LLM): None

### Visual prototype P198 · activation 0.29

```json
{
  "Description of each patch": [
    {
      "Anchor": {
        "Semantic object or part (inside patch)": "Dark food ingredient (likely wood ear mushroom or similar)",
        "Nearby objects (outside patch)": "Other food items in a white bowl with a green rim"
      }
    },
    {
      "Match 1": {
        "Semantic object or part (inside patch)": "Dark shadow or gap between rocks",
        "Nearby objects (outside patch)": "A blue fish and a light-colored rock"
      }
    },
    {
      "Match 2": {
        "Semantic object or part (inside patch)": "Dark shadow or gap between a hand and a vacuum hose",
        "Nearby objects (outside patch)": "A hand, a vacuum cleaner hose, and a patterned sofa"
      }
    },
    {
      "Match 3": {
        "Semantic object or part (inside patch)": "Dark shadow or gap between fountain tiers",
        "Nearby objects (outside patch)": "A large outdoor fountain and a statue"
      }
    },
    {
      "Match 4": {
        "Semantic object or part (inside patch)": "Dark shadow or gap between gymnastics bars",
        "Nearby objects (outside patch)": "Gymnastics parallel bars and a gymnast"
      }
    },
    {
      "Match 5": {
        "Semantic object or part (inside patch)": "Dark shadow or gap between stage lights",
        "Nearby objects (outside patch)": "A stage with bright lights and a performer"
      }
    }
  ],
  "Semantic similarity": "None",
  "Measured similarities used": [
    "6 of 6 patches are dark (Anchor, Match 1, Match 2, Match 3, Match 4, Match 5); random groups reach this <0.1% of the time.",
    "6 of 6 patches are predominantly black (Anchor, Match 1, Match 2, Match 3, Match 4, Match 5); random groups reach this 0.3% of the time.",
    "Beyond this, the patches are more alike than random patch groups (each p ≤ 0.016) in fine edge direction, light/dark boundary direction and light/dark split strength."
  ],
  "Visual pattern title": "Dark Interstitial Shadow",
  "Description of the common visual pattern": "The patches share a visual pattern of being dark, predominantly black regions that represent shadows or gaps between objects. These areas are characterized by consistent fine edge directions and light/dark boundary structures, distinguishing them from random dark patches.",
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
| 1 | 357963 | 471 / 0352.png | 1.496 |
| 2 | 312618 | 409 / 0224.png | 1.430 |
| 3 | 241863 | 316 / 0544.png | 1.418 |
| 4 | 29864 | 038 / 0608.png | 1.402 |
| 5 | 24892 | 032 / 0224.png | 1.392 |

#### Measured low-level similarities

- 6 of 6 patches are dark (Anchor, Match 1, Match 2, Match 3, Match 4, Match 5); random groups reach this <0.1% of the time.
- 6 of 6 patches are predominantly black (Anchor, Match 1, Match 2, Match 3, Match 4, Match 5); random groups reach this 0.3% of the time.

Beyond this, the patches are more alike than random patch groups (each p ≤ 0.016) in fine edge direction, light/dark boundary direction and light/dark split strength.

Pattern (LLM): **Dark Interstitial Shadow** — The patches share a visual pattern of being dark, predominantly black regions that represent shadows or gaps between objects. These areas are characterized by consistent fine edge directions and light/dark boundary structures, distinguishing them from random dark patches.

Semantic similarity (LLM): None

### Temporal evidence

Selected temporal prototype None (candidates []; mean motion distance None).

| Match | Node | Video / frame | Motion distance | Speed (px/frame) | Direction |
| --- | --- | --- | --- | --- | --- |

### Explanation inputs

**Visual pattern · P33 · activation 0.36**

- Title: Dark Texture.
- Description: The patches share a visual pattern of being predominantly black or very dark with moderate contrast against their surroundings. This low-level similarity is consistent across all images, despite the semantic objects being different.
- Semantic similarity: None.

**Visual pattern · P549 · activation 0.36**

- Title: Dark Texture Patches.
- Description: All patches contain dark, textured surfaces that are visually similar in low-level features. The pattern is defined by the dark coloration and the specific texture scale of the objects, which includes organic materials like hair and fur, as well as inorganic materials like metal and food.
- Semantic similarity: None.

**Visual pattern · P198 · activation 0.29**

- Title: Dark Interstitial Shadow.
- Description: The patches share a visual pattern of being dark, predominantly black regions that represent shadows or gaps between objects. These areas are characterized by consistent fine edge directions and light/dark boundary structures, distinguishing them from random dark patches.
- Semantic similarity: None.

**Temporal pattern · T—**

- Unavailable: no usable motion descriptors.

**Saliency of this patch**

- 99th percentile of predicted saliency in its frame (mean predicted saliency 7.276).

**Top-3 visual concepts at this patch (activation order)**

- P33, activation 0.36:
- – At this patch: unary 75th, contextual 75th percentile among this frame's visual concept scores.
- – Its 100 patches in the prototype graph: saliency 67 ± 24, unary 85 ± 4, contextual 85 ± 5 percentile, each within its own frame.
- P549, activation 0.36:
- – At this patch: unary 89th, contextual 83rd percentile among this frame's visual concept scores.
- – Its 100 patches in the prototype graph: saliency 73 ± 22, unary 90 ± 3, contextual 87 ± 4 percentile, each within its own frame.
- P198, activation 0.29:
- – At this patch: unary 69th, contextual 65th percentile among this frame's visual concept scores.
- – Its 100 patches in the prototype graph: saliency 71 ± 23, unary 77 ± 5, contextual 76 ± 5 percentile, each within its own frame.

**Top-3 temporal concepts at this patch**

- Unavailable (None).

**Concept shares of each category's priority**

- Visual priority at this patch: P549 66% (56% of the patch), P33 22% (19% of the patch), P198 12% (10% of the patch).
- Temporal priority: unavailable (no valid concepts).

**Patches activating the chosen prototypes**

- Most contributing visual prototype: P549 (largest share of the visual priority (66%)).
- The 2 other patches in this frame that activate P549 sit in positions whose mean saliency is 37 ± 3 percentile; this patch's block (center-right) averages the 71th.
- Their learned position prior (M_pos) is 0.21 ± 0.08× the average location; this patch's is 0.73× (rank 28 of 84).
- 2 out of 84 stage 4 patches in the given frame have visual prototype P33 in their top-3 activated prototypes (this patch included).
- Compared with those 2 patches, this patch ranks (1 = highest):
- – Activation of the prototype: 2nd of 2 (this patch 0.36; the others 0.73 ± 0.00).
- – Contextual score of the prototype: 2nd of 2 (this patch 0.093; the others 0.117 ± 0.000).
- – Position prior (its 5×5 block's mean saliency percentile): 1st of 2 (this patch 71; the others 34 ± 0).
- Patches with P33 in their top-3, by saliency (each prototype: activation, then unary and contextual percentile in this frame):
- – This patch (3, 9) · center-right block (71 ± 26) · M_pos 0.73× (rank 28/84) · saliency 99th percentile (value 7.276) · contributions visual 85%, position 15%, temporal 0%.
-    Stage-4 gate 1.12 (rank 23/84) = visual 0.95 + temporal 0.00 + position 0.17; gates by stage s1 1.00, s2 1.00, s3 5.14, s4 1.12.
-    Its top-3: P33 (0.36, unary 75th, contextual 75th); P549 (0.36, unary 89th, contextual 83rd); P198 (0.29, unary 69th, contextual 65th).
- – Cell (1, 1) · top-left boundary block (34 ± 22) · M_pos 0.13× (rank 56/84) · saliency 47th percentile (value -3.746) · contributions visual 69%, position 30%, temporal 1%.
-    Stage-4 gate 0.38 (rank 41/84) = visual 0.26 + temporal 0.00 + position 0.11; gates by stage s1 1.00, s2 1.00, s3 0.44, s4 0.38.
-    Its top-3: P33 (0.73, unary 78th, contextual 79th); P76 (0.20, unary 45th, contextual 35th); P549 (0.07, unary 86th, contextual 79th).
- Stage-4 gate agrees with the saliency order for 1 of the 1 other patches with P33 (ties within 5% count as agreeing).
- 3 out of 84 stage 4 patches in the given frame have visual prototype P549 in their top-3 activated prototypes (this patch included).
- Compared with those 3 patches, this patch ranks (1 = highest):
- – Activation of the prototype: 1st of 3 (this patch 0.36; the others 0.19 ± 0.11).
- – Contextual score of the prototype: 1st of 3 (this patch 0.140; the others 0.125 ± 0.010).
- – Position prior (its 5×5 block's mean saliency percentile): 1st of 3 (this patch 71; the others 37 ± 3).
- Patches with P549 in their top-3, by saliency (each prototype: activation, then unary and contextual percentile in this frame):
- – This patch (3, 9) · center-right block (71 ± 26) · M_pos 0.73× (rank 28/84) · saliency 99th percentile (value 7.276) · contributions visual 85%, position 15%, temporal 0%.
-    Stage-4 gate 1.12 (rank 23/84) = visual 0.95 + temporal 0.00 + position 0.17; gates by stage s1 1.00, s2 1.00, s3 5.14, s4 1.12.
-    Its top-3: P33 (0.36, unary 75th, contextual 75th); P549 (0.36, unary 89th, contextual 83rd); P198 (0.29, unary 69th, contextual 65th).
- – Cell (3, 10) · center-right boundary block (40 ± 24) · M_pos 0.28× (rank 41/84) · saliency 92nd percentile (value 4.017) · contributions visual 97%, position 3%, temporal 0%.
-    Stage-4 gate 6.20 (rank 2/84) = visual 6.02 + temporal 0.01 + position 0.17; gates by stage s1 1.00, s2 0.99, s3 3.85, s4 6.20.
-    Its top-3: P319 (0.38, unary 94th, contextual 93rd); P232 (0.32, unary 100th, contextual 99th); P549 (0.30, unary 88th, contextual 82nd).
- – Cell (1, 1) · top-left boundary block (34 ± 22) · M_pos 0.13× (rank 56/84) · saliency 47th percentile (value -3.746) · contributions visual 69%, position 30%, temporal 1%.
-    Stage-4 gate 0.38 (rank 41/84) = visual 0.26 + temporal 0.00 + position 0.11; gates by stage s1 1.00, s2 1.00, s3 0.44, s4 0.38.
-    Its top-3: P33 (0.73, unary 78th, contextual 79th); P76 (0.20, unary 45th, contextual 35th); P549 (0.07, unary 86th, contextual 79th).
- Stage-4 gate agrees with the saliency order for 1 of the 2 other patches with P549 (ties within 5% count as agreeing).
- – Not explained by stage 4: this patch has higher saliency than cell (3, 10), but its stage-4 gate is lower (1.12 vs 6.20); this patch leads in the stage3 gate, whose concepts are not interpreted.
- 2 out of 84 stage 4 patches in the given frame have visual prototype P198 in their top-3 activated prototypes (this patch included).
- Compared with those 2 patches, this patch ranks (1 = highest):
- – Activation of the prototype: 1st of 2 (this patch 0.29; the others 0.21 ± 0.00).
- – Contextual score of the prototype: 1st of 2 (this patch 0.067; the others 0.062 ± 0.000).
- – Position prior (its 5×5 block's mean saliency percentile): 1st of 2 (this patch 71; the others 35 ± 0).
- Patches with P198 in their top-3, by saliency (each prototype: activation, then unary and contextual percentile in this frame):
- – This patch (3, 9) · center-right block (71 ± 26) · M_pos 0.73× (rank 28/84) · saliency 99th percentile (value 7.276) · contributions visual 85%, position 15%, temporal 0%.
-    Stage-4 gate 1.12 (rank 23/84) = visual 0.95 + temporal 0.00 + position 0.17; gates by stage s1 1.00, s2 1.00, s3 5.14, s4 1.12.
-    Its top-3: P33 (0.36, unary 75th, contextual 75th); P549 (0.36, unary 89th, contextual 83rd); P198 (0.29, unary 69th, contextual 65th).
- – Cell (4, 11) · bottom-right boundary block (35 ± 22) · M_pos 0.10× (rank 62/84) · saliency 51st percentile (value -3.653) · contributions position 56%, visual 43%, temporal 1%.
-    Stage-4 gate 0.17 (rank 56/84) = visual 0.07 + temporal 0.00 + position 0.09; gates by stage s1 1.00, s2 0.98, s3 0.62, s4 0.17.
-    Its top-3: P296 (0.51, unary 53rd, contextual 58th); P276 (0.28, unary 63rd, contextual 59th); P198 (0.21, unary 66th, contextual 64th).
- Stage-4 gate agrees with the saliency order for 1 of the 1 other patches with P198 (ties within 5% count as agreeing).
- Spread of the chosen temporal prototype: unavailable (no chosen prototype).

**Position**

- Center-right block of a 5×5 division of the frame (block row 2, column 3).
- Patches in this block are at the 71 ± 26 percentile of predicted saliency within their frames (16,224 patches from 5408 frames).
- Learned position prior (M_pos) at this cell: 0.73× the average location (rank 28 of 84 locations).

**Category contributions at this patch**

- Contribution to this patch's saliency: visual 85%, position 15%, temporal 0%.

**Absolute gate at this patch**

- Stage-4 gate: 1.12× the frame average (rank 23 of 84 patches) = visual 0.95 + temporal 0.00 + position 0.17.
- Gate of every decoder stage at this cell (finer stages averaged over it): stage1 1.00 (rank 29), stage2 1.00 (rank 31), stage3 5.14 (rank 2), stage4 1.12 (rank 23).
- Agreement of each gate with the final saliency over the frame's 84 stage-4 cells:
- – stage-4 gate: Spearman +0.83.
- – stage1: Spearman -0.20.
- – stage2: Spearman +0.00.
- – stage3: Spearman +0.95.
- Gate units: 1.0 is the frame average; the three stage-4 source terms add up to the gate, so they can be compared across patches (unlike the percentages above).

## Anchor 73197: cell (2, 9)

Video 090 · frame 32 (0032.png)

![Anchor](crops/anchor_73197.png)

### Visual prototype P474 · activation 0.45

```json
{
  "Description of each patch": [
    {
      "Anchor": {
        "Semantic object or part (inside patch)": "Cooked food (meat/organ)",
        "Nearby objects (outside patch)": "Plate, other food items"
      }
    },
    {
      "Match 1": {
        "Semantic object or part (inside patch)": "Human knee",
        "Nearby objects (outside patch)": "Legs, clothing"
      }
    },
    {
      "Match 2": {
        "Semantic object or part (inside patch)": "Human shoulder/arm",
        "Nearby objects (outside patch)": "Man, boat, water"
      }
    },
    {
      "Match 3": {
        "Semantic object or part (inside patch)": "Human elbow/arm",
        "Nearby objects (outside patch)": "Clothing, hand"
      }
    },
    {
      "Match 4": {
        "Semantic object or part (inside patch)": "Human elbow/arm",
        "Nearby objects (outside patch)": "Person in camo, outdoor setting"
      }
    },
    {
      "Match 5": {
        "Semantic object or part (inside patch)": "Curved surface (likely a pipe or cable)",
        "Nearby objects (outside patch)": "Dark background"
      }
    }
  ],
  "Semantic similarity": "None",
  "Measured similarities used": [
    "Beyond this, the patches are more alike than random patch groups (each p ≤ 0.008) in brightness (mostly mid-lightness), colour (mostly black), light/dark boundary direction and texture scale (mostly coarse)."
  ],
  "Visual pattern title": "None",
  "Description of the common visual pattern": "None.",
  "Supporting patches": [],
  "Non-supporting patches": []
}
```

| Match number | Node | Video / frame | Similarity |
| --- | --- | --- | --- |
| 1 | 16193 | 021 / 0032.png | 1.643 |
| 2 | 173252 | 223 / 0032.png | 1.489 |
| 3 | 18453 | 023 / 0800.png | 1.488 |
| 4 | 278826 | 366 / 0352.png | 1.480 |
| 5 | 402418 | 531 / 0160.png | 1.469 |

#### Measured low-level similarities


Beyond this, the patches are more alike than random patch groups (each p ≤ 0.008) in brightness (mostly mid-lightness), colour (mostly black), light/dark boundary direction and texture scale (mostly coarse).

Pattern (LLM): **None** — None.

Semantic similarity (LLM): None

### Visual prototype P535 · activation 0.34

```json
{
  "Description of each patch": [
    {
      "Anchor": {
        "Semantic object or part (inside patch)": "A piece of cooked food (likely meat or fungus) in a dish",
        "Nearby objects (outside patch)": "Other food items, a white bowl, and a green rim"
      }
    },
    {
      "Match 1": {
        "Semantic object or part (inside patch)": "Fur on an animal (likely a sloth)",
        "Nearby objects (outside patch)": "The animal's face, eye, and arm"
      }
    },
    {
      "Match 2": {
        "Semantic object or part (inside patch)": "A dark, shadowed area (likely a doorway or window)",
        "Nearby objects (outside patch)": "A person in a tan coat and a staircase"
      }
    },
    {
      "Match 3": {
        "Semantic object or part (inside patch)": "A dark, blurry object (possibly a fruit or insect) on a stem",
        "Nearby objects (outside patch)": "Green foliage and a black background"
      }
    },
    {
      "Match 4": {
        "Semantic object or part (inside patch)": "A dark, blurry figure (likely a person) in the background",
        "Nearby objects (outside patch)": "A green surface (likely a pool table) and a fence"
      }
    },
    {
      "Match 5": {
        "Semantic object or part (inside patch)": "A dark, blurry object (likely a helmet or part of a vehicle) in the foreground",
        "Nearby objects (outside patch)": "A road, grass, and sky"
      }
    }
  ],
  "Semantic similarity": "None",
  "Measured similarities used": [
    "Beyond this, the patches are more alike than random patch groups (each p ≤ 0.003) in brightness (mostly dark), colour (mostly black), fine edge direction and light/dark boundary direction."
  ],
  "Visual pattern title": "Dark, Blurry Foreground Objects",
  "Description of the common visual pattern": "The majority of the patches (Anchor, Match 3, Match 4, Match 5) feature a dark, blurry object situated in the foreground or mid-ground. These objects share low-level similarities in brightness (mostly dark), color (mostly black), and fine edge direction, often appearing as indistinct shapes against a brighter or more detailed background.",
  "Supporting patches": [
    "Anchor",
    "Match 3",
    "Match 4",
    "Match 5"
  ],
  "Non-supporting patches": [
    "Match 1",
    "Match 2"
  ]
}
```

| Match number | Node | Video / frame | Similarity |
| --- | --- | --- | --- |
| 1 | 111857 | 141 / 0224.png | 1.487 |
| 2 | 17594 | 023 / 0160.png | 1.471 |
| 3 | 217441 | 283 / 0416.png | 1.416 |
| 4 | 187752 | 243 / 0160.png | 1.385 |
| 5 | 380401 | 502 / 0352.png | 1.385 |

#### Measured low-level similarities


Beyond this, the patches are more alike than random patch groups (each p ≤ 0.003) in brightness (mostly dark), colour (mostly black), fine edge direction and light/dark boundary direction.

Pattern (LLM): **Dark, Blurry Foreground Objects** — The majority of the patches (Anchor, Match 3, Match 4, Match 5) feature a dark, blurry object situated in the foreground or mid-ground. These objects share low-level similarities in brightness (mostly dark), color (mostly black), and fine edge direction, often appearing as indistinct shapes against a brighter or more detailed background.

Semantic similarity (LLM): None

### Visual prototype P392 · activation 0.21

```json
{
  "Description of each patch": [
    {
      "Anchor": {
        "Semantic object or part (inside patch)": "A piece of cooked food (likely meat or offal) in a dish",
        "Nearby objects (outside patch)": "Other food items, a white bowl, and a green rim"
      }
    },
    {
      "Match 1": {
        "Semantic object or part (inside patch)": "A section of a red freight train car",
        "Nearby objects (outside patch)": "Train tracks, overhead wires, and other train cars"
      }
    },
    {
      "Match 2": {
        "Semantic object or part (inside patch)": "A section of a wooden surface (table or floor)",
        "Nearby objects (outside patch)": "A green plastic object and a white surface"
      }
    },
    {
      "Match 3": {
        "Semantic object or part (inside patch)": "A dark background area behind a person",
        "Nearby objects (outside patch)": "A person playing cards, a table, and cards"
      }
    },
    {
      "Match 4": {
        "Semantic object or part (inside patch)": "A person's face (specifically the nose and cheek area)",
        "Nearby objects (outside patch)": "A man's head, a black truck, and a yellow taxi"
      }
    },
    {
      "Match 5": {
        "Semantic object or part (inside patch)": "A chicken's body (specifically the breast area)",
        "Nearby objects (outside patch)": "A person holding the chicken, a dark background, and vertical lines"
      }
    }
  ],
  "Semantic similarity": "None",
  "Measured similarities used": [
    "Beyond this, the patches are more alike than random patch groups (each p ≤ 0.006) in colour (mostly black) and light/dark boundary direction."
  ],
  "Visual pattern title": "None",
  "Description of the common visual pattern": "None.",
  "Supporting patches": [],
  "Non-supporting patches": []
}
```

| Match number | Node | Video / frame | Similarity |
| --- | --- | --- | --- |
| 1 | 45763 | 056 / 0736.png | 1.580 |
| 2 | 161989 | 207 / 0096.png | 1.498 |
| 3 | 208867 | 272 / 0160.png | 1.489 |
| 4 | 332588 | 437 / 0096.png | 1.416 |
| 5 | 20118 | 026 / 0416.png | 1.354 |

#### Measured low-level similarities


Beyond this, the patches are more alike than random patch groups (each p ≤ 0.006) in colour (mostly black) and light/dark boundary direction.

Pattern (LLM): **None** — None.

Semantic similarity (LLM): None

### Temporal evidence

Selected temporal prototype 935 (candidates [935, 813, 217]; mean motion distance 0.041637682793962384).

Prototype motion: 2.270 ± 0.399 px/frame; direction Upward (76.8% of moving mass); static mass 0.2%.

| Match | Node | Video / frame | Motion distance | Speed (px/frame) | Direction |
| --- | --- | --- | --- | --- | --- |
| 1 | 72533 | 089 / 0096.png | 0.0168 | 2.331 | Upward |
| 2 | 102688 | 126 / 0096.png | 0.0183 | 2.300 | Upward |
| 3 | 38953 | 048 / 0544.png | 0.0188 | 2.350 | Upward |
| 4 | 223766 | 292 / 0160.png | 0.0191 | 2.073 | Upward |
| 5 | 289317 | 381 / 0096.png | 0.0212 | 3.185 | Upward |

### Explanation inputs

**Visual pattern · P474 · activation 0.45**

- Title: None.
- Description: None.
- Semantic similarity: None.

**Visual pattern · P535 · activation 0.34**

- Title: Dark, Blurry Foreground Objects.
- Description: The majority of the patches (Anchor, Match 3, Match 4, Match 5) feature a dark, blurry object situated in the foreground or mid-ground. These objects share low-level similarities in brightness (mostly dark), color (mostly black), and fine edge direction, often appearing as indistinct shapes against a brighter or more detailed background.
- Semantic similarity: None.

**Visual pattern · P392 · activation 0.21**

- Title: None.
- Description: None.
- Semantic similarity: None.

**Temporal pattern · T935**

- Direction: upward.
- Magnitude: the concept's patches move at the 97th percentile of patch speeds in the dataset (± 1).
- This patch moves at the 97th percentile.

**Saliency of this patch**

- 98th percentile of predicted saliency in its frame (mean predicted saliency 6.941).

**Top-3 visual concepts at this patch (activation order)**

- P474, activation 0.45:
- – At this patch: unary 79th, contextual 71st percentile among this frame's visual concept scores.
- – Its 100 patches in the prototype graph: saliency 71 ± 24, unary 83 ± 4, contextual 79 ± 5 percentile, each within its own frame.
- P535, activation 0.34:
- – At this patch: unary 53rd, contextual 47th percentile among this frame's visual concept scores.
- – Its 100 patches in the prototype graph: saliency 45 ± 21, unary 69 ± 5, contextual 69 ± 6 percentile, each within its own frame.
- P392, activation 0.21:
- – At this patch: unary 96th, contextual 91st percentile among this frame's visual concept scores.
- – Its 100 patches in the prototype graph: saliency 85 ± 23, unary 96 ± 2, contextual 93 ± 2 percentile, each within its own frame.

**Top-3 temporal concepts at this patch (activation order)**

- T935 (matched), activation 0.41:
- – At this patch: unary 25th, contextual 19th percentile among this frame's temporal concept scores.
- – Its 100 patches in the prototype graph: saliency 66 ± 24, unary 33 ± 23, contextual 21 ± 18 percentile, each within its own frame.
- T813, activation 0.32:
- – At this patch: unary 53rd, contextual 48th percentile among this frame's temporal concept scores.
- – Its 100 patches in the prototype graph: saliency 57 ± 25, unary 49 ± 19, contextual 36 ± 19 percentile, each within its own frame.
- T217, activation 0.28:
- – At this patch: unary 31st, contextual 29th percentile among this frame's temporal concept scores.
- – Its 100 patches in the prototype graph: saliency 56 ± 27, unary 32 ± 22, contextual 20 ± 17 percentile, each within its own frame.

**Concept shares of each category's priority**

- Visual priority at this patch: P392 80% (70% of the patch), P474 17% (15% of the patch), P535 3% (2% of the patch).
- Temporal priority at this patch: T813 57% (2% of the patch), T217 23% (1% of the patch), T935 20% (1% of the patch) (matched).

**Patches activating the chosen prototypes**

- Most contributing visual prototype: P392 (largest share of the visual priority (80%)).
- No other patch in this frame activates P392 in its top 3.
- 2 out of 84 stage 4 patches in the given frame have visual prototype P474 in their top-3 activated prototypes (this patch included).
- Compared with those 2 patches, this patch ranks (1 = highest):
- – Activation of the prototype: 1st of 2 (this patch 0.45; the others 0.26 ± 0.00).
- – Contextual score of the prototype: 1st of 2 (this patch 0.080; the others 0.066 ± 0.000).
- – Position prior (its 5×5 block's mean saliency percentile): 1st of 2 (this patch 59; the others 35 ± 0).
- Patches with P474 in their top-3, by saliency (each prototype: activation, then unary and contextual percentile in this frame):
- – This patch (2, 9) · top-right block (59 ± 29) · M_pos 0.68× (rank 30/84) · saliency 98th percentile (value 6.941) · contributions visual 88%, position 9%, temporal 3%.
-    Stage-4 gate 1.88 (rank 15/84) = visual 1.66 + temporal 0.06 + position 0.17; gates by stage s1 1.00, s2 0.99, s3 4.14, s4 1.88.
-    Its top-3: P474 (0.45, unary 79th, contextual 71st); P535 (0.34, unary 53rd, contextual 47th); P392 (0.21, unary 96th, contextual 91st).
- – Cell (2, 10) · top-right boundary block (35 ± 23) · M_pos 0.23× (rank 45/84) · saliency 90th percentile (value 3.424) · contributions visual 92%, position 7%, temporal 0%.
-    Stage-4 gate 2.14 (rank 13/84) = visual 1.98 + temporal 0.01 + position 0.15; gates by stage s1 1.00, s2 1.01, s3 1.39, s4 2.14.
-    Its top-3: P70 (0.51, unary 58th, contextual 58th); P474 (0.26, unary 77th, contextual 65th); P177 (0.23, unary 97th, contextual 98th).
- Stage-4 gate agrees with the saliency order for 0 of the 1 other patches with P474 (ties within 5% count as agreeing).
- – Not explained by stage 4: this patch has higher saliency than cell (2, 10), but its stage-4 gate is lower (1.88 vs 2.14); this patch leads in the stage3 gate, whose concepts are not interpreted.
- 3 out of 84 stage 4 patches in the given frame have visual prototype P535 in their top-3 activated prototypes (this patch included).
- Compared with those 3 patches, this patch ranks (1 = highest):
- – Activation of the prototype: 3rd of 3 (this patch 0.34; the others 0.61 ± 0.06).
- – Contextual score of the prototype: 3rd of 3 (this patch -0.011; the others 0.008 ± 0.004).
- – Position prior (its 5×5 block's mean saliency percentile): 1st of 3 (this patch 59; the others 56 ± 0).
- Patches with P535 in their top-3, by saliency (each prototype: activation, then unary and contextual percentile in this frame):
- – This patch (2, 9) · top-right block (59 ± 29) · M_pos 0.68× (rank 30/84) · saliency 98th percentile (value 6.941) · contributions visual 88%, position 9%, temporal 3%.
-    Stage-4 gate 1.88 (rank 15/84) = visual 1.66 + temporal 0.06 + position 0.17; gates by stage s1 1.00, s2 0.99, s3 4.14, s4 1.88.
-    Its top-3: P474 (0.45, unary 79th, contextual 71st); P535 (0.34, unary 53rd, contextual 47th); P392 (0.21, unary 96th, contextual 91st).
- – Cell (2, 2) · top-left block (56 ± 29) · M_pos 0.64× (rank 31/84) · saliency 77th percentile (value -1.251) · contributions visual 90%, position 8%, temporal 2%.
-    Stage-4 gate 2.33 (rank 12/84) = visual 2.10 + temporal 0.05 + position 0.18; gates by stage s1 1.00, s2 0.99, s3 2.12, s4 2.33.
-    Its top-3: P535 (0.67, unary 56th, contextual 54th); P293 (0.23, unary 93rd, contextual 89th); P66 (0.10, unary 97th, contextual 98th).
- – Cell (1, 2) · top-left block (56 ± 29) · M_pos 0.25× (rank 43/84) · saliency 57th percentile (value -3.196) · contributions visual 76%, position 22%, temporal 2%.
-    Stage-4 gate 0.70 (rank 31/84) = visual 0.53 + temporal 0.02 + position 0.15; gates by stage s1 1.00, s2 0.98, s3 0.49, s4 0.70.
-    Its top-3: P535 (0.55, unary 55th, contextual 49th); P534 (0.25, unary 66th, contextual 61st); P293 (0.19, unary 92nd, contextual 89th).
- Stage-4 gate agrees with the saliency order for 1 of the 2 other patches with P535 (ties within 5% count as agreeing).
- – Not explained by stage 4: this patch has higher saliency than cell (2, 2), but its stage-4 gate is lower (1.88 vs 2.33); this patch leads in the stage3 gate, whose concepts are not interpreted.
- 1 out of 84 stage 4 patches in the given frame have visual prototype P392 in their top-3 activated prototypes (this patch included).
- 1 out of 84 stage 4 patches in the given frame have temporal prototype T935 in their top-3 activated prototypes (this patch included).

**Position**

- Top-right block of a 5×5 division of the frame (block row 1, column 3).
- Patches in this block are at the 59 ± 29 percentile of predicted saliency within their frames (32,448 patches from 5408 frames).
- Learned position prior (M_pos) at this cell: 0.68× the average location (rank 30 of 84 locations).

**Category contributions at this patch**

- Contribution to this patch's saliency: visual 88%, position 9%, temporal 3%.

**Absolute gate at this patch**

- Stage-4 gate: 1.88× the frame average (rank 15 of 84 patches) = visual 1.66 + temporal 0.06 + position 0.17.
- Gate of every decoder stage at this cell (finer stages averaged over it): stage1 1.00 (rank 25), stage2 0.99 (rank 51), stage3 4.14 (rank 5), stage4 1.88 (rank 15).
- Agreement of each gate with the final saliency over the frame's 84 stage-4 cells:
- – stage-4 gate: Spearman +0.83.
- – stage1: Spearman -0.20.
- – stage2: Spearman +0.00.
- – stage3: Spearman +0.95.
- Gate units: 1.0 is the frame average; the three stage-4 source terms add up to the gate, so they can be compared across patches (unlike the percentages above).
