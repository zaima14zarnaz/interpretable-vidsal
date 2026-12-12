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

**This patch stands out mainly because it looks like “High Contrast Vivid Patches”, which stands out more here than it would alone.**

| What the concept gate responds to | Share of the patch's score |
| --- | --- |
| High Contrast Vivid Patches (P7) | 88% |
| Isotropic Texture (P427) | 5% |
| Lower part of the frame | 4% |
| Everything else (includes 1% from temporal concepts) | 3% |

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

Stage-4 gate: 18.46× frame average → Activated visual concept saliency: 96% of the gate (w 0.79) → P7: 92% of M_vis → Above the frame average mostly through: unary score

Stage-4 gate rank 1 of 84; final saliency rank 1 of 84.

| | Visual concept | Temporal concept | Position |
| --- | --- | --- | --- |
| Source-derived saliency M | 22.37 (99th pct) | 3.56 (95th pct) | 3.97 (92th pct) |
| Contribution weight w | 0.79 | 0.05 | 0.16 |
| Significant (w > 1/3) | ☑ | ☐ | ☐ |
| w·M | 17.64 | 0.18 | 0.64 |
| Share of the gate | 96% | 1% | 3% |

Stage-4 gate = Σ w·M = 18.46× frame average.

#### Visual concept scoring sheet

| Concept | Activation a (decoder) | Unary score, percentile in this frame | Unary score across the dataset (mean ± std of its patches' frame percentiles) | Contextual score, percentile in this frame | Share of M_vis at this patch | Contribution to the gate (gate units) |
| --- | --- | --- | --- | --- | --- | --- |
| P7 | 0.81 | 100th pct | 100th pct ± 0 | 100th pct | 92% | 16.279 |
| P427 | 0.10 | 98th pct | 99th pct ± 0 | 98th pct | 6% | 0.973 |
| P349 | 0.09 | 97th pct | 98th pct ± 1 | 97th pct | 2% | 0.393 |
| **Total w·M** | | | | | M 22.37 × w 0.79 | **17.644** |

Explanation size: 2 of 7 gate terms cover 90% of this patch's gate.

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

**The strongest reason the concept gate gives for this patch is that it looks like “Human Body Parts”, which stands out about as much here as it would alone.**

Concepts explain only part of this patch. The concept gate does not rank it among the frame's top 3, so later stages of the model raised it.

| What the concept gate responds to | Share of the patch's score |
| --- | --- |
| Human Body Parts (P21) | 45% |
| Human Facial Profile (P357) | 31% |
| Lower left of the frame | 10% |
| Everything else (includes 2% from temporal concepts) | 14% |

The rest of the scene barely changes how much this pattern stands out in this patch.

Similar patch that ranks lower, cell (3, 3): It shows the same pattern but ranks lower. The biggest difference: it matches the pattern less closely.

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

Stage-4 gate: 3.49× frame average → Activated visual concept saliency: 89% of the gate (w 0.76) → P21: 51% of M_vis → Above the frame average mostly through: unary score

Stage-4 gate rank 6 of 84; final saliency rank 2 of 84; not among the stage-4 top 3 (final rank set after stage 4).

| | Visual concept | Temporal concept | Position |
| --- | --- | --- | --- |
| Source-derived saliency M | 4.05 (94th pct) | 0.77 (59th pct) | 2.09 (85th pct) |
| Contribution weight w | 0.76 | 0.08 | 0.16 |
| Significant (w > 1/3) | ☑ | ☐ | ☐ |
| w·M | 3.09 | 0.06 | 0.34 |
| Share of the gate | 89% | 2% | 10% |

Stage-4 gate = Σ w·M = 3.49× frame average.

#### Visual concept scoring sheet

| Concept | Activation a (decoder) | Unary score, percentile in this frame | Unary score across the dataset (mean ± std of its patches' frame percentiles) | Contextual score, percentile in this frame | Share of M_vis at this patch | Contribution to the gate (gate units) |
| --- | --- | --- | --- | --- | --- | --- |
| P21 | 0.45 | 96th pct | 97th pct ± 1 | 95th pct | 51% | 1.587 |
| P357 | 0.40 | 92th pct | 96th pct ± 1 | 94th pct | 35% | 1.071 |
| P391 | 0.15 | 94th pct | 98th pct ± 1 | 91th pct | 14% | 0.433 |
| **Total w·M** | | | | | M 4.05 × w 0.76 | **3.092** |

*Patches with a higher M_vis that the model ranks below this patch*

| Cell | w_vis | w_tmp | w_pos | M_vis | M_tmp | M_pos | Gate | Reason |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| (6, 5) | 0.61 | 0.02 | 0.37 | 10.47 | 0.39 | 0.32 | 6.49 | Ranked above this patch at stage 4, but lowered by the stage-3 refinement, which is not concept-based. |
| (1, 7) | 0.78 | 0.07 | 0.15 | 8.65 | 3.56 | 1.35 | 7.22 | Ranked above this patch at stage 4, but lowered by the stage-3 refinement, which is not concept-based. |
| (4, 6) | 0.77 | 0.06 | 0.17 | 8.31 | 1.84 | 4.15 | 7.22 | Ranked above this patch at stage 4, but lowered by the stage-3 refinement, which is not concept-based. |
| (4, 3) | 0.78 | 0.07 | 0.15 | 7.99 | 1.98 | 1.04 | 6.52 | Ranked above this patch at stage 4, but lowered by the stage-3 refinement, which is not concept-based. |

Explanation size: 4 of 7 gate terms cover 90% of this patch's gate.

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

**The strongest reason the concept gate gives for this patch is that it looks like “Human Ear”, which stands out less here than it would alone.**

Concepts explain only part of this patch. The concept gate does not rank it among the frame's top 3, so later stages of the model raised it.

| What the concept gate responds to | Share of the patch's score |
| --- | --- |
| Human Ear (P21) | 49% |
| Lower part of the frame | 13% |
| Mid-lightness Grey Patches (P34) | 4% |
| Everything else (includes 5% from temporal concepts) | 34% |

The rest of the scene makes this pattern stand out less in this patch.

Similar patch that ranks lower, cell (3, 3): It shows the same pattern. Later stages of the model rank it lower, which this figure does not explain.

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

Stage-4 gate: 1.70× frame average → Activated visual concept saliency: 82% of the gate (w 0.77) → P21: 60% of M_vis → Above the frame average mostly through: unary score

Stage-4 gate rank 12 of 84; final saliency rank 3 of 84; not among the stage-4 top 3 (final rank set after stage 4).

| | Visual concept | Temporal concept | Position |
| --- | --- | --- | --- |
| Source-derived saliency M | 1.82 (89th pct) | 1.06 (65th pct) | 1.44 (79th pct) |
| Contribution weight w | 0.77 | 0.08 | 0.15 |
| Significant (w > 1/3) | ☑ | ☐ | ☐ |
| w·M | 1.39 | 0.09 | 0.22 |
| Share of the gate | 82% | 5% | 13% |

Stage-4 gate = Σ w·M = 1.70× frame average.

#### Visual concept scoring sheet

| Concept | Activation a (decoder) | Unary score, percentile in this frame | Unary score across the dataset (mean ± std of its patches' frame percentiles) | Contextual score, percentile in this frame | Share of M_vis at this patch | Contribution to the gate (gate units) |
| --- | --- | --- | --- | --- | --- | --- |
| P21 | 0.27 | 94th pct | 97th pct ± 1 | 93th pct | 60% | 0.829 |
| P180 | 0.25 | 91th pct | 96th pct ± 1 | 90th pct | 35% | 0.491 |
| P34 | 0.48 | 69th pct | 86th pct ± 5 | 72th pct | 5% | 0.073 |
| **Total w·M** | | | | | M 1.82 × w 0.77 | **1.393** |

*Patches with a higher M_vis that the model ranks below this patch*

| Cell | w_vis | w_tmp | w_pos | M_vis | M_tmp | M_pos | Gate | Reason |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| (6, 5) | 0.61 | 0.02 | 0.37 | 10.47 | 0.39 | 0.32 | 6.49 | Ranked above this patch at stage 4, but lowered by the stage-3 refinement, which is not concept-based. |
| (1, 7) | 0.78 | 0.07 | 0.15 | 8.65 | 3.56 | 1.35 | 7.22 | Ranked above this patch at stage 4, but lowered by the stage-3 refinement, which is not concept-based. |
| (4, 6) | 0.77 | 0.06 | 0.17 | 8.31 | 1.84 | 4.15 | 7.22 | Ranked above this patch at stage 4, but lowered by the stage-3 refinement, which is not concept-based. |
| (4, 3) | 0.78 | 0.07 | 0.15 | 7.99 | 1.98 | 1.04 | 6.52 | Ranked above this patch at stage 4, but lowered by the stage-3 refinement, which is not concept-based. |
| (3, 3) | 0.78 | 0.07 | 0.15 | 3.30 | 2.37 | 1.60 | 2.98 | Ranked above this patch at stage 4, but lowered by the stage-3 refinement, which is not concept-based. |
| (2, 7) | 0.77 | 0.06 | 0.17 | 2.20 | 1.32 | 3.62 | 2.38 | Ranked above this patch at stage 4, but lowered by the stage-3 refinement, which is not concept-based. |
| (1, 8) | 0.74 | 0.10 | 0.16 | 2.00 | 0.06 | 0.77 | 1.61 | High position contribution combined with low position prior (+0.10); high temporal concept contribution combined with low temporal concept priority (+0.08), partly offset by its higher activated visual concept saliency (-0.09). Gate gap 0.09 = sum of the terms. |

Explanation size: 3 of 7 gate terms cover 90% of this patch's gate.
