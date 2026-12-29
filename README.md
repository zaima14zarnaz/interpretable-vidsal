# Explainable Video Saliency

A video saliency model that predicts where people look in a video and shows which visual and motion concepts led to each prediction.

Given a window of 32 RGB frames, the model predicts the saliency map of the last frame. The prediction is routed through a set of learned prototypes, each tied to a fixed cluster of real training patches. A salient region can therefore be traced back to the prototypes it matched, and to example patches of those prototypes.

- [How it works](#how-it-works)
- [Model Prediction Interpretations](#model-prediction-interpretations)
- [Setup](#setup)
- [Data](#data)
- [Building the concept banks and caches](#building-the-concept-banks-and-caches)
- [Training](#training)
- [Evaluation](#evaluation)
- [Interpretation Report Generation](#interpretation-report-generation)
- [Ablations](#ablations)
- [Results](#results)

## How it works

![Model architecture: a video window is encoded into appearance and motion features, matched to visual and temporal prototypes, scored to form a gate for each decoder stage, and decoded into a saliency map with an explanation report](model_arch.png)

*Model architecture. Labels E1 to E4 mark the parts that feed the explanation report.*

1. **Backbone.** A Video Swin-S network, pretrained on Kinetics-400, extracts features at four stages.
2. **Concept matching.** Each patch of the last frame is matched to its top 3 prototypes:
   - **Visual concepts** come from clusters of patches with similar appearance.
   - **Temporal concepts** come from clusters of patches with similar optical flow, after camera motion is removed. They are matched at stage 4 only.
3. **Priority scoring.** At stages 3 and 4, each matched concept gets two scores:
   - The **unary score** says how salient the concept is on its own.
   - The **contextual score** depends on the concepts in the surrounding patches.
4. **Gating.** The visual, temporal and position priorities are combined with learned weights into a gate, which is a map of how important each patch is. The position prior starts from the average saliency map of the training set.
5. **Decoding.** A coarse-to-fine decoder produces the final map. With the default `MASK_ONLY_DECODER = True`, the gates are the only route from the backbone to the prediction.

Stage 4 is a 7 × 12 grid of patches and is the stage used for explanations. During fine-tuning, stage 3 (14 × 24) is limited to refining stage 4: it can change a cell by at most a factor of 2. This keeps the prediction dependent on the stage that is explained.

## Model Prediction Interpretations

For a chosen frame, the interpretable report explains why the model marked certain patches as salient. Each salient patch gets a figure like this one:

![Explanation of one salient patch, a boy's forehead: 79% of its score comes from the visual concept "High Contrast, Textured, Diagonal Boundary", 12% from "Human Skin Texture", 5% from its position in the frame and 4% from everything else](report.png)

*Explanation of one salient patch (black box). The concept names are written by a vision-language model from example patches.*

How to read it:

- **Summary sentence.** Names the concept that contributes most, and says whether it stands out more or less here than it would alone. This compares the concept's priority with and without its contextual score.
- **Outlines on the frame.** Show where each concept appears in the frame. The green outline shows where the model tends to look in any video.
- **Concept cards.** "Looks like" compares the patch with training patches of the same prototype. When a temporal concept is among the largest contributors, its card shows similar motion instead.
- **Position card.** Shows the learned position prior, with the patch marked on it.
- **Bars.** Show how much of the patch's score comes from each concept or from position. With "Everything else", they add up to 100%.

In this example, the patch is salient mainly because of its appearance: the two visual concepts make up 91% of its score, position adds 5%, and temporal concepts add only 1%.

Below this figure, the report also compares the patch with a similar one that ranks lower, and gives the exact numbers in a collapsible section.

The score explained here is the patch's stage-4 gate, so explanations are at the level of 7 × 12 regions, not pixels. Later decoder stages refine the final map, and the report flags patches that stage 4 alone does not rank among the most salient.

The report code is in `src/interpretations/`. The main script is `report_builder/explanation_report.py`; see [Interpretation Report Generation](#interpretation-report-generation) for how to run it.

## Setup

The project has been run with Python 3.10, PyTorch 2.12 and torchvision 0.27 on Linux with an NVIDIA GPU.

```bash
git clone git@github.com:zaima14zarnaz/interpretable-vidsal.git
cd interpretable-vidsal

conda create -n explainable_vidsal python=3.10
conda activate explainable_vidsal
pip install -r requirements.txt
pip install pandas scipy timm einops opencv-python
```

The second `pip install` adds packages that the code uses but `requirements.txt` does not list. Two features need more than this:

- The temporal cluster viewer needs FFmpeg with H.264 encoding.
- GPU Farneback optical flow needs an OpenCV build with CUDA. RAFT runs on the GPU through torchvision and does not need it.

### Set your paths

Dataset, cache and weight locations are absolute paths in the code. Change these before the first run:

| What | Where |
|---|---|
| Pretrained Video Swin-S weights (`swin_small_patch244_window877_kinetics400_1k.pth`) | `DEFAULT_PRETRAINED_PATH` in `src/model/backbones/video_swin_custom.py` |
| Training and validation data, temporal cache and temporal banks | `DHF1K_*` and `TEMPORAL_CLUSTER_ROOT` in `src/train.py` |
| Visual bank | `DEFAULT_PATCH_CLUSTER_DIR` in `src/model/model.py` |
| Training maps and output folder for the position prior | `DEFAULT_SALIENCY_TRAIN_ROOT` and `DEFAULT_CENTER_BIAS_DIR` in `src/model/model.py` |
| Backbone feature cache | `CACHE_ROOT` in `src/model/backbone_feature_cache.py` |
| Default checkpoint for evaluation | `CHECKPOINT_PATH` in `src/evaluation.py` |

Keep a folder named `dhf1k` in the DHF1K paths. The UCF Sports paths are derived from them by replacing that folder name.

## Data

| Dataset | Training folder | Evaluation folder | Support |
|---|---|---|---|
| DHF1K | `dhf1k/train` | `dhf1k/val` | Full |
| UCF Sports | `ucfsports/training` | `ucfsports/testing` | Full |
| DADA-2000 | `dada2000/train` | `dada2000/test` | Clustering and caching scripts only; not yet accepted by `train.py` or `evaluation.py` |

Every video has the same three folders:

```text
<dataset>/<split>/<video>/
├── images/     RGB frames
├── maps/       continuous saliency maps
└── fixation/   fixation maps
```

Scripts for extracting frames and preparing splits are in `src/dataset/`.

## Building the concept banks and caches

Training needs four things on disk, built in this order:

1. a cache of frozen backbone features
2. a visual concept bank, clustered from those features
3. a temporal concept bank, clustered from optical flow
4. an optical-flow cache, built against that temporal bank

Several of these scripts choose the dataset with a `dataset_name` constant near the top of the file. **Check it before each run**, because it may be set to a different dataset.

The commands below use DHF1K and RAFT-small optical flow:

```bash
cd src/build_prototype_clusters
export DHF1K_ROOT=/path/to/videosal_datasets/dhf1k

# 1. Backbone features (large; add --max-windows 8 --dry-run to estimate the size first)
python cache_backbone_features.py --split train --device cuda:0

# 2. Visual concept bank
python form_patch_clusters.py \
  --gpu 0 --clustering finch --finch-level 0 \
  --output-dir "$DHF1K_ROOT/concept_clusters/patch_cluster_frozen_ref/patch_cluster_level0"

# 3. Temporal concept bank
python form_temporal_clusters.py \
  --dataset-root "$DHF1K_ROOT" \
  --output-dir "$DHF1K_ROOT/concept_clusters/temporal_clusters/raft_small" \
  --flow-estimator raft-small --flow-gap 6 --window-len 32 --stride 32 \
  --clustering finch --finch-level 0 \
  --flow-weight 1.0 --magnitude-weight 1.0 --variation-weight 0 --global-weight 0 \
  --gpu 0

# 4. Optical-flow cache for that bank
python cache_optical_flow.py \
  --gpu 0 --flow-estimator raft-small \
  --bank-dir "$DHF1K_ROOT/concept_clusters/temporal_clusters/raft_small" \
  --dataset-root "$DHF1K_ROOT" \
  --cache-root "$DHF1K_ROOT/cached_temporal_feats" \
  --splits train val --augmentations original hflip --stride 1
```

FINCH chooses the number of clusters, so it differs between banks. It is stored as `num_prototypes` in each bank's `manifest.json`. The current DHF1K banks are:

| Bank | Clusters |
|---|---|
| Visual | 561 |
| Temporal, Farneback flow | 1,034 |
| Temporal, DIS medium flow | 1,034 (the Farneback clusters, with member patches from DIS medium flow) |
| Temporal, DIS fast flow | 1,077 |
| Temporal, RAFT-small flow | 1,048 |

**The flow cache and the temporal bank must match.** If you change the bank, `reassign_temporal_cache.py` can update an existing cache without recomputing the flow, as long as the flow extraction settings are the same.

To browse the clusters in a web browser:

```bash
python view_patch_clusters.py --cluster-dir /path/to/visual_bank
python view_temporal_clusters.py --cluster-dir /path/to/temporal_bank
```

## Training

Run training from `src/`. A DHF1K model is trained in two phases:

```bash
cd src
BANK="$DHF1K_ROOT/concept_clusters/temporal_clusters/raft_small"
CACHE="$DHF1K_ROOT/cached_temporal_feats/raft-small/optical_flow_training_inputs_v1/<namespace>"

# Phase 1: initial training, 200 epochs
python train.py --phase initial --dataset dhf1k --gpu 0 \
  --temporal-cluster-dir "$BANK" --temporal-cache-dir "$CACHE" \
  --temporal-expected-clusters 1048

# Phase 2: fine-tuning, 100 epochs, with stage 3 bounded by stage 4
python train.py --phase finetune --dataset dhf1k --gpu 0 \
  --checkpoint training_outputs/ckpts/<run>/<checkpoint>.pth \
  --temporal-cluster-dir "$BANK" --temporal-cache-dir "$CACHE" \
  --temporal-expected-clusters 1048
```

`<namespace>` is the long hash folder created by `cache_optical_flow.py`. `--temporal-expected-clusters` must equal the bank's `num_prototypes`.

To continue an interrupted run, use `--phase resume --checkpoint <path>` with the same bank and cache options.

To transfer a DHF1K model to UCF Sports with UCF Sports' own concept banks, first build those banks and caches, then run:

```bash
python train.py --phase finetune --dataset ucfsports --bank-source dataset --gpu 0 \
  --checkpoint /path/to/dhf1k_checkpoint.pth \
  --temporal-cache-dir /path/to/ucfsports_flow_cache
```

This loads the DHF1K weights except for the prototypes tied to a bank, which are re-initialised from the new banks. Without `--bank-source dataset`, the model keeps the DHF1K banks, and the flow cache must have been built against them.

Outputs:

- **Checkpoints:** `training_outputs/ckpts/<timestamp>/`, as `epoch_NNN.pth` and `best_checkpoint.pth` (lowest validation loss)
- **Metrics and sample maps:** `training_outputs/`

Learning rates, loss weights, batch size and other settings are constants at the top of `train.py`. Run `python train.py --help` for the command-line options.

## Evaluation

```bash
cd src
python evaluation.py --dataset dhf1k --checkpoint /path/to/checkpoint.pth
python evaluation.py --dataset ucfsports --checkpoint /path/to/checkpoint.pth
```

This reports CC, SIM and NSS (higher is better for all three) and saves results to `evaluation_outputs/`.

- The GPU is set by `EVALUATION_GPU_ID` in `evaluation.py`.
- `--bank-source` defaults to `dataset` here but to `dhf1k` in `train.py`. For a UCF Sports model trained with the DHF1K banks, pass `--bank-source dhf1k`.
- `--pad-start` also scores the first 31 frames of each video, by padding with copies of the first frame.


## Interpretation Report Generation

The report shows, for each salient patch in a frame, the concepts that made it salient, with matching example patches from other videos.

**1. Build the prototype graphs** (once per checkpoint). Set `CHECKPOINT_PATH`, `DATASET_ROOTS`, `OUTPUT_DIR` and `TEMPORAL_OUTPUT_DIR` at the top of `generate_prot_graph.py`, keep `ACTION = "extract"`, then run:

```bash
cd src/interpretations/prot_graphs
python generate_prot_graph.py
```

**2. Generate a report** for one frame, using the same checkpoint:

```bash
cd ../report_builder
python explanation_report.py \
  --video-id 020 --frame-name 0032.png \
  --dataset-dir "$DHF1K_ROOT/train" \
  --checkpoint /path/to/checkpoint.pth \
  --prototype-graph-dir /path/to/visual_prototypes \
  --temporal-graph-dir /path/to/temporal_prototypes \
  --temporal-cluster-script ../../build_prototype_clusters/form_temporal_clusters.py \
  --query-patch-count 5 \
  --device cuda:0 --llm-device cuda:0
```

Pattern descriptions are written by a local Qwen3.5-9B model, which needs about 19 GB of GPU memory and `pip install accelerate`. Add `--prepare-only` to skip them. The report is saved to `pattern_report_outputs/<video>_<frame>/`; an existing report is never overwritten.

**3. View the report:**

```bash
python explanation_report.py --view-only --output pattern_report_outputs/020_0032.png
```

This opens `http://127.0.0.1:8765/report.html`. On a remote server, first run `ssh -N -L 8765:127.0.0.1:8765 user@server` on your own computer.

### Other scripts in `src/interpretations/`

| Script | Purpose |
|---|---|
| `prot_graphs/generate_vis_sim_graph.py` | Builds and serves a graph of visually similar patches, using the prototype graph from step 1 |
| `prot_graphs/analyze_prototypes.py` | Lists prototypes whose most strongly activated patches are highly salient |
| `report_builder/gate_agreement_survey.py` | Measures how well each stage's gate agrees with the final saliency map over many frames |
| `report_builder/explanation_size_survey.py` | Counts how many concepts are needed to explain 90% of a patch's stage-4 gate, across saved reports |
| `find_significant_temporal.py` | Finds frames where temporal concepts have a high weight |

More example commands are in `src/interpretations/run_cmnds.txt`.

## Ablations

These ablations change a trained model at test time to check whether its explanations reflect what it uses. Run them from `src/`:

| Question | Command |
|---|---|
| How good is the stage-4 gate as a saliency map by itself? | `python evaluation.py --stage_map_eval stage4` |
| Does the prediction depend on the gate? | `python ablations/ablate_stage_maps.py` |
| How much does each source (visual, temporal, position) contribute? | `python ablations/ablate_sources.py` |
| How much do the unary, contextual and activation terms contribute? | `python evaluation.py --ablation_table` |
| How good are the gates and the per-source maps as saliency maps? | `python ablations/evaluate_gate_maps.py`, `python ablations/evaluate_priority_maps.py` |

Add `--dataset` and `--checkpoint` to each command.

## Results

Recorded on 18 December 2026:

| Dataset | Model | CC | SIM | NSS |
|---|---|---|---|---|
| DHF1K (val) | Baseline, not fully interpretable | 0.5422 | 0.4279 | 3.1988 |
| DHF1K (val) | Fully interpretable, fine-tuned | 0.5256 | 0.4166 | 3.0597 |
| UCF Sports (testing) | Baseline, not fully interpretable | 0.6922 | 0.5567 | 4.0744 |
| UCF Sports (testing) | Fully interpretable, UCF Sports banks | 0.6887 | 0.5552 | 4.0200 |

- These results predate the current contextual score (`--context-mode neighborhood`) and the RAFT-small bank, so the default settings will not reproduce them exactly.
- The UCF Sports comparison is provisional, because its baseline was trained under an earlier regimen.
- On DHF1K, randomly shuffling the stage-4 gate lowers CC by 78%, while shuffling the stage-3 gate lowers it by 3%. The prediction therefore depends mainly on the stage used for explanations.
- Removing the temporal concepts has little effect on accuracy: about 1% on every metric on UCF Sports.

