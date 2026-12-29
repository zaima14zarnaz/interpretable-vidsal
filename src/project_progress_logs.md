# Project progress logs

*Interpretable video saliency model (DHF1K, UCF Sports). Entry of 9 December 2026, 10:25 a.m.; UCF Sports results added and updated 16 December 2026; UCF Sports source ablation added 17 December 2026; UCF Sports training regimen and results replaced 18 December 2026; stage-3 bound restored in the code and UCF Sports retrained and re-ablated 18 December 2026 (evening); UCF Sports ablation stride confirmed, to-dos added, and DHF1K source ablations corrected to stages 3 and 4 on 21 December 2026; stage-4 gate resolution control and AUC added 21 December 2026, 4:01 p.m. EST; DADA-2000 (third benchmark) download sources and W³DA split added 21 December 2026, 11:42 p.m. EST; DADA-2000 data sources per modality and fixation rescaling added 22 December 2026, 1:51 a.m. EST; note on the stopped retraining without the activation term added 22 December 2026, 1:56 p.m. EST; UCF Sports score-ablation table (stride 1) added 22 December 2026, 3:52 p.m. EST; unary × contextual 2 × 2 table and its interpretation added 22 December 2026, 4:11 p.m. EST; Issue 3 (the contextual score copies the unary score) added 23 December 2026, 12:40 p.m. EST; the duel arena (attempt 2) and the contextual loss (attempt 3) added to Issue 3 on 23 December 2026, 12:56 p.m. EST; the offline context-signal test and epochs 1–10 of the contextual-loss run added to Issue 3 on 23 December 2026, 2:20 p.m. EST; the reasons for removing the prototype arena, an overview of all attempts and the status of attempt 4 added to Issue 3 on 23 December 2026, 7:17 p.m. EST.*

## Summary

- **Issue 1, solved:** stage 3 carried most of the saliency information, but the explanations use stage 4. Stage 4 is now the stage the prediction depends on.
- **Issue 1 came back on 18 December and is fixed again:** the stage-3 bound was missing from the code on GitHub, so stage 3 ran independently of stage 4. With the bound restored and UCF Sports fine-tuned with it, a stage-4 shuffle costs 70% CC and a stage-3 shuffle 6% (DHF1K: 78% and 3%). See "The bound was missing from the code" under Issue 1.
- **Issue 2, investigated:** removing the temporal concept bank barely changes performance. Simpler speed-only temporal concepts did worse, so the original 1,042-cluster bank is back. On UCF Sports (paper version with the bound, 18 December evening, sources removed at stages 3 and 4), removing the temporal bank costs about 1% on every metric, the position prior nothing, while removing the visual bank costs 28% CC, 25% SIM and 41% NSS.
- **Cost of interpretability:** against the non-interpretable baseline, the fully interpretable model loses 3.1% CC, 2.6% SIM and 4.3% NSS on DHF1K. On UCF Sports (paper version with the bound, 18 December evening: DHF1K weights, native UCF Sports banks and caches) it loses 0.5% CC, 0.3% SIM and 1.3% NSS; this UCF gap is provisional, because the baseline was trained under the earlier regimen. See the Results table under Issue 1.
- **Score ablations (UCF Sports, stride 1, 22 December):** the unary and contextual scores together carry 82% of the gate's CC effect (94% of SIM, 88% of NSS), mostly shared between them; the position prior carries the rest (18% of CC); the source weights and log a add nothing on net. See "Score-term ablations".
- **Issue 3, the most critical so far; attempt 4 is successful, with further analysis ongoing:** the prototype arena is removed, and the contextual score is now built on the unary scores of the prototypes in the surrounding patches. Still being analysed: whether this is more than smoothing. How we got there: in the original design the contextual score was almost a copy of the unary score and did not respond to the scene, although a central claim of the paper depends on it. The first redesign of the prototype arena removed most of the copying, but the score still did not track saliency. The second redesign (the duel arena) made the unary score fixed per prototype and the contextual score change with the scene, but the contextual score still did not track saliency. A loss on the contextual score itself (attempt 3) was barely learned after 10 epochs (training accuracy 50.3–51.8%, chance 50%). An offline test shows why: which other prototypes are in the frame adds only 1–3 points over fixed scores. The patches *around* a prototype help more, but a second test shows this is only about how salient the neighbours usually are, which blurred ground truth can explain; *which* concepts they are added nothing. A corrected and wider test confirms this at stage 4 (visual): neither competition in an arena, nor which concepts surround a patch, nor a separate position map per concept adds anything beyond a shared position map and the surrounding unary scores, for any group of prototypes. Position (plain centre bias) is by far the strongest reason why the same prototype is salient in one place and not in another. See Issue 3.
- **Paper version for every benchmark other than DHF1K (decided 18 December):** load the DHF1K weights, but use the benchmark's own visual and temporal cluster banks and caches. This is the only transfer version reported in the paper.

## Issue 1: stage 3 carried the saliency information

### The problem

- **Stage 3 was the stage that mattered.** Shuffling or flattening the stage-3 gate map caused a large drop in performance; doing the same to the stage-4 map did not.
- **This made the explanations unfaithful.** The explanation report describes the prediction with **stage-4** concepts.
- **Explaining stage 3 instead was not a good option:**
  - The temporal concepts are added at stage 4, not stage 3.
  - Stage-3 patches are too small and often contain no coherent object or object part, so reports built on them are hard to interpret.
- **Decision:** keep stage 4 as the explained stage.

### The fix: stage 3 as a bounded refinement of stage 4

- **Two phases:**
  1. Train the model with independent decoder maps at every stage.
  2. Fine-tune with stage 3 constrained to build on the stage-4 map.
- **This is a constraint built into the decoder, not a loss.** It has no trainable parameters and is controlled by `stage3_refine_max_factor` (F = 2). Fine-tuning lets the rest of the model adapt to it.

**Equation**

$$
r = \log\frac{G_3^{\text{raw}}}{G_4^{\uparrow}}, \qquad
G_3 = \operatorname{normalise}\!\left( G_4^{\uparrow} \cdot \exp\!\big(\beta \tanh(r/\beta)\big) \right), \qquad \beta = \ln F
$$

- $G_4^{\uparrow}$: the stage-4 gate copied onto the stage-3 cells it covers.
- $G_3^{\text{raw}}$: the gate the stage-3 concepts would produce on their own.
- $r$: how far stage 3 wants to move from stage 4, on a log scale.
- $G_3$: the gate actually applied. It is normalised so its frame mean is 1.

**What it means**

- **Start from stage 4:** stage 3 can only multiply the stage-4 map by a correction.
- **The correction is bounded:** `tanh` squeezes $r$ into $(-\beta, \beta)$. With F = 2, stage 3 can raise or lower any cell by at most 2× relative to stage 4, before normalisation.
- **Stage 3 can refine but not override:** a region that stage 4 rates low cannot become strongly salient through stage 3 alone.
- **Explanations stay exact:** $\log G_3$ is the stage-4 term plus a bounded stage-3 correction, so each part can be reported separately.

### Results

| Dataset | Model | CC | SIM | NSS |
|---|---|---|---|---|
| DHF1K (val) | Partially interpretable, the non-interpretable baseline (prototype-derived maps layered on top of backbone features at each stage gate, then passed to the next decoder stage) | 0.5422 | 0.4279 | 3.1988 |
| DHF1K (val) | Fully interpretable, initial training (before fine-tuning) | 0.5305 | 0.4187 | 3.0910 |
| DHF1K (val) | Fully interpretable, after fine-tuning with the stage-3 bound (21 epochs) | 0.5256 | 0.4166 | 3.0597 |
| UCF Sports (testing) | Non-interpretable baseline, DHF1K checkpoint fine-tuned on UCF Sports (earlier regimen, see below) | 0.6922 | 0.5567 | 4.0744 |
| UCF Sports (testing) | Fully interpretable, paper version with the stage-3 bound: DHF1K weights, UCF Sports banks and caches (18 December, evening; `ckpts/20261218_202320/epoch_061.pth`) | 0.6887 | 0.5552 | 4.0200 |

**Superseded UCF Sports runs.** Fully interpretable, paper regimen but without the stage-3 bound (dependency loss only; 18 December, morning): 0.6877 / 0.5574 / 4.0149. Fully interpretable with the DHF1K banks (16 December, evening): 0.6915 / 0.5567 / 3.9118. Earlier that morning: baseline 0.7139 / 0.5721 / 4.3023, interpretable 0.7043 / 0.5701 / 4.0945. None of these go in the paper.

**Cost of interpretability** (added 16 December 2026). Each metric shows the non-interpretable baseline → the fully interpretable model (after fine-tuning), then the gap (baseline − interpretable) and the drop relative to the baseline.

| Dataset | CC (baseline → interpretable) | CC gap | SIM (baseline → interpretable) | SIM gap | NSS (baseline → interpretable) | NSS gap |
|---|---|---|---|---|---|---|
| DHF1K (val) | 0.5422 → 0.5256 | 0.0166 (−3.1%) | 0.4279 → 0.4166 | 0.0113 (−2.6%) | 3.1988 → 3.0597 | 0.1391 (−4.3%) |
| UCF Sports (testing), provisional | 0.6922 → 0.6887 | 0.0035 (−0.5%) | 0.5567 → 0.5552 | 0.0015 (−0.3%) | 4.0744 → 4.0200 | 0.0544 (−1.3%) |

- **The UCF Sports gap is provisional.** The baseline was fine-tuned under the earlier regimen (DHF1K banks, relabelled cache), while the interpretable model uses the paper regimen below. Retrain the baseline under the same regimen before quoting this gap.
- **NSS drops most on both datasets** (4.3% on DHF1K, 1.3% on UCF Sports), while CC and SIM change less. A drop concentrated in NSS fits a gate bottleneck that softens peak sharpness, rather than one that finds the wrong regions. Untested: compare peak heights or map entropy of the two models on a few clips.
- **Against published methods on UCF Sports** (TMFI-Net 0.707 / 0.565 / 3.863): CC −2.6%, SIM −1.7%, NSS +4.1% (+2.9% against STSANet's 3.908, the best published NSS in that table), for the model with the bound (0.6887 / 0.5552 / 4.0200). Not yet on the same protocol: this skips each video's first 31 frames, while TMFI-Net's test script scores them by padding with the first frame (`evaluation.py --pad-start`). The `--pad-start` run has since been done (21 December 2026); use its scores for this comparison.
- **UCF Sports training regimen (paper version, 18 December 2026):**
  - **Weights:** everything is loaded from the DHF1K fine-tuned checkpoint (backbone, decoder, gates, flow encoder, stage 1–3 prototypes) except the prototypes tied to a cluster bank: the stage-4 visual prototypes and the temporal concepts with their reference tensors.
  - **Banks and caches:** UCF Sports' own visual patch-cluster bank and temporal cluster bank, with backbone-feature and optical-flow caches built on `ucfsports/training` and `ucfsports/testing`; the flow cache is assigned against the UCF Sports temporal bank.
  - **Prototype initialisation:** stage-4 visual prototypes are initialised from the UCF Sports patch-cluster bank; temporal concepts are reinitialised by passing the UCF Sports bank's reference inputs through the DHF1K flow encoder.
  - **Training:** `--phase finetune --dataset ucfsports --bank-source dataset`, backbone unfrozen, learning rate 5e-5, same-size batching because UCF Sports frames come in five sizes. Stage 3 is a bounded refinement of stage 4 in the forward pass (`STAGE3_REFINE_MAX_FACTOR = 2.0`, saved in the checkpoint), plus the stage-3 dependency loss (weight 1.0, factor 2) on the gate before the bound.
  - **Evaluation:** `ucfsports/testing` with `evaluation.py`: stride 1, without start padding, so every frame from the 32nd of each video on is scored; the first 31 frames and any video shorter than 32 frames are not. TMFI-Net's protocol also scores those frames, so rerun with `--pad-start` for the published-methods comparison.
- **Single runs.** The UCF Sports test split is small (47 videos), so a CC gap of 0.0035 is well within run-to-run variation. Before quoting a gap in the paper, bootstrap over test videos or run 2–3 seeds per model.
- **For the paper:** call the baseline the "ungated" variant, not "non-interpretable": its decoder also sees ungated backbone features, so its concept maps do not determine its predictions. Report this comparison in the ablation section, and evaluate every frame (stride 1) for any table that compares with published methods.

**Ablations after fine-tuning.** Changes are relative to the fine-tuned model.

| Ablation | CC | SIM | NSS | CC change | SIM change | NSS change |
|---|---|---|---|---|---|---|
| None (fine-tuned model) | 0.5256 | 0.4166 | 3.0597 | — | — | — |
| Stage 4 uniform | 0.4363 | 0.2199 | 2.3227 | −17.0% | −47.2% | −24.1% |
| Stage 4 shuffle | 0.1156 | 0.1474 | 0.6056 | −78.0% | −64.6% | −80.2% |
| Stage 3 uniform | 0.5089 | 0.3517 | 2.8859 | −3.2% | −15.6% | −5.7% |
| Stage 3 shuffle | 0.5094 | 0.3863 | 2.9056 | −3.1% | −7.3% | −5.0% |

**Conclusion:** stage 4 now drives the prediction and stage 3 adds little, so issue 1 is solved.

- **Cost:** fine-tuning cost about 1% of CC (0.5305 → 0.5256).
- **One caveat:** a uniform stage-3 map still costs 15.6% of SIM, far less than stage 4's 47.2% but more than CC and NSS show. Mention it in the paper.
- **For the paper:** call stage 3 "a bounded refinement of stage 4", not "fully determined by stage 4", because it still uses its own concepts for the correction.

### The bound was missing from the code (18 December 2026)

- **Symptom:** the same UCF Sports checkpoint gave opposite gate ablations on two days. On the 17th a stage-4 shuffle collapsed the prediction (CC 0.002). On the 18th a stage-4 shuffle barely mattered (CC 0.685) and a stage-3 shuffle collapsed it (CC 0.097): the original Issue 1 pattern.
- **Cause:** the decoder bound above was not in the code on GitHub (`upsampling_decoder_v3`, or any other branch). `ExplainableVidSalModel` accepted `stage3_refine_max_factor` and ignored it, and `train.py` never set it. The only link between the stages was the stage-3 dependency loss, which acts in training only, so at test time stage 3 was independent of stage 4. The `model.py` built on the GitHub code replaced a server copy that presumably had the bound.
- **Fix:**
  - **`model.py`:** the bound is applied again in the forward pass of the stage-3 block, around the stage-4 gate; the per-source contributions and concept priorities are rescaled per cell so they still add up to the gate; the gate before the bound and the log-correction are returned for the explanation report. `None` or 1 switches it off (exactly the earlier outputs).
  - **`train.py`:** `STAGE3_REFINE_MAX_FACTOR = 2.0`, on for `--phase finetune`, off for `--phase initial`, from the checkpoint for `--phase resume`; saved in the checkpoint's `model_config`, so `evaluation.py` applies it automatically. With the bound on, the dependency loss is computed on the stage-3 gate before the bound.
  - **`evaluation.py`:** stage-3 uniform and shuffle now act on stage 3's own gate before the bound, and the bound is applied again around the stage-4 gate (`--stage3_ablation_point before_bound`, the default). `after_bound` intervenes on the applied gate instead, which also destroys the stage-4 layout carried into stage 3.
- **Results without the bound are superseded:** the 0.6877 UCF Sports model (trained with the dependency loss only) and its source ablations.

**UCF Sports (testing), paper version with the bound** (checkpoint `ckpts/20261218_202320/epoch_061.pth`; UCF Sports clusters and caches; `stage3_refine_max_factor = 2.0`). Changes are relative to the unablated model.

| Ablation | CC | SIM | NSS | CC change | SIM change | NSS change |
|---|---|---|---|---|---|---|
| None | 0.6887 | 0.5552 | 4.0200 | — | — | — |
| Stage 4 uniform | 0.5965 | 0.3872 | 2.7616 | −13.4% | −30.3% | −31.3% |
| Stage 4 shuffle | 0.2043 | 0.2323 | 0.9836 | −70.3% | −58.2% | −75.5% |
| Stage 3 shuffle | 0.6448 | 0.5049 | 3.3690 | −6.4% | −9.1% | −16.2% |
| Stage 3 uniform | 0.6614 | 0.4929 | 3.4611 | −4.0% | −11.2% | −13.9% |

- **Stage 4 drives the UCF Sports prediction again.** A stage-4 shuffle costs 70% CC and 76% NSS, close to DHF1K (78% and 80%).
- **Stage 3 refines, but matters more than on DHF1K.** A stage-3 shuffle costs 6.4% CC and 16.2% NSS, against 3.1% and 5.0% on DHF1K; its NSS cost is about a fifth of stage 4's.
- **A uniform stage-3 gate costs about as much as shuffling it** (4.0% CC, 11.2% SIM, 13.9% NSS). On DHF1K it cost 3.2% CC, 15.6% SIM and 5.7% NSS. So on both datasets SIM and NSS depend on stage 3's correction more than CC does: stage 3 mainly sharpens and reshapes the peaks that stage 4 places.
- **A uniform stage-4 gate costs less CC than on DHF1K** (13.4% vs 17.0%) **but more NSS** (31.3% vs 24.1%): without the stage-4 layout the map keeps roughly the right regions but loses its peaks.
- **Stride confirmed (21 December 2026):** the four ablations were scored at stride 1, the same as the unablated row (1,526 windows, from frame 32 on), not stride 32.
- **Still to confirm:** that the stage-3 shuffle and uniform runs used `before_bound` (their gate checks end with "intervened before_bound"); otherwise rerun them before quoting the changes.
- **Source ablations on this model:** see Issue 2 (UCF Sports, paper version with the bound).

### The stage-4 gate as a saliency map on its own (21 December 2026)

The stage-4 gate, the quantity the explanations decompose, is scored directly against the ground truth and compared with the model's final saliency map. Models: the fine-tuned DHF1K model and the UCF Sports paper version with the bound (`ckpts/20261218_202320/epoch_061.pth`). The change is the stage-4 map relative to the final map.

| Dataset | Map | CC | SIM | NSS | CC change | SIM change | NSS change |
|---|---|---|---|---|---|---|---|
| DHF1K (val) | Final map | 0.5256 | 0.4166 | 3.0597 | — | — | — |
| DHF1K (val) | Stage-4 gate alone | 0.4942 | 0.3306 | 2.7351 | −6.0% | −20.6% | −10.6% |
| UCF Sports (testing) | Final map | 0.6887 | 0.5552 | 4.0200 | — | — | — |
| UCF Sports (testing) | Stage-4 gate alone | 0.6300 | 0.4378 | 2.8749 | −8.5% | −21.1% | −28.5% |

- **The stage-4 gate alone recovers most of the final map's CC:** 94% on DHF1K and 91% on UCF Sports. So the explained quantity already places the salient regions.
- **SIM drops about 21% on both datasets,** much more than CC. This fits a coarse 7 × 12 gate whose mass is spread more widely than the final map's.
- **NSS drops far more on UCF Sports (28.5%) than on DHF1K (10.6%).** This matches the gate ablations, where stage 3 mattered more for NSS on UCF Sports: there, the peaks are sharpened mostly after stage 4.
- **For the paper:** the stage-4 gate gives the region-level prediction, and the later decoder stages sharpen its peaks. This supports presenting the explanations as region-level.
- **Protocol to confirm:** the final-map rows are the scores logged above (DHF1K 0.5256, UCF Sports from frame 32 on). Check that the stage-4 map runs used the same stride; if not, score the final map in the same run.

#### Resolution control: the final map pooled to the stage-4 grid (21 December 2026, 4:01 p.m. EST)

To separate what the gate lacks from what its 7 × 12 resolution costs, the final map is average-pooled to the stage-4 grid and post-processed exactly like the gate map (bilinear upsample, Gaussian blur, min-max), with `evaluation.py --coarse_map_eval stage4`. Each change is relative to the row above it.

| Dataset | Map | CC | SIM | AUC | NSS | CC change | SIM change | NSS change |
|---|---|---|---|---|---|---|---|---|
| DHF1K (val) | Final map, full resolution | 0.5256 | 0.4166 | — | 3.0597 | — | — | — |
| DHF1K (val) | Final map pooled to 7 × 12 | 0.5056 | 0.3670 | 0.9071 | 2.7643 | −3.8% | −11.9% | −9.7% |
| DHF1K (val) | Stage-4 gate | 0.4942 | 0.3306 | 0.9071 | 2.7351 | −2.3% | −9.9% | −1.1% |
| UCF Sports (testing) | Final map, full resolution | 0.6887 | 0.5552 | — | 4.0200 | — | — | — |
| UCF Sports (testing) | Final map pooled to 7 × 12 | 0.6578 | 0.5076 | 0.9060 | 3.0139 | −4.5% | −8.6% | −25.0% |
| UCF Sports (testing) | Stage-4 gate | 0.6300 | 0.4378 | 0.9074 | 2.8749 | −4.2% | −13.8% | −4.6% |

**Share of the gap between the stage-4 gate and the full-resolution final map that comes from resolution alone**

| Dataset | CC | SIM | NSS |
|---|---|---|---|
| DHF1K (val) | 64% | 58% | 91% |
| UCF Sports (testing) | 53% | 41% | 88% |

- **The gate ranks regions as well as the final prediction.** At the 7 × 12 grid, the gate's AUC matches the pooled final map's (0.9071 vs 0.9071 on DHF1K, 0.9074 vs 0.9060 on UCF Sports).
- **The NSS gap is almost all resolution.** At the same grid, the gate loses only 1.1% (DHF1K) and 4.6% (UCF Sports) NSS. So the later stages are not "finding the fixation points": the large NSS gap comes from predicting at full resolution rather than on a 7 × 12 grid. This corrects the reading of the table above.
- **What remains is mainly in SIM** (−9.9% and −13.8% at the same grid). It reflects how the later decoder stages redistribute saliency between regions, adjusting the relative heights of the peaks the gate places. This fits the stage-3 gate ablations, where SIM and NSS depended more on stage 3 than CC did.
- **Draft text for the paper:**
  > At the resolution of the stage-4 grid, the gate ranks regions as well as the final prediction (AUC 0.907 vs 0.907 on DHF1K, 0.907 vs 0.906 on UCF Sports). Most of the remaining gap to the full-resolution map in NSS (about 90%), and about half of it in SIM, comes from resolution alone. The rest reflects how the later decoder stages redistribute saliency between regions.
- **Still to do:**
  - Add the AUC of the full-resolution final map.
  - Score the full-resolution final map in the same run setting as these rows. `build_val_loader` in `evaluation.py` has `stride=32` hard-coded, so the logged full-resolution scores may use a different stride.

## Issue 2: the temporal concepts add little

### Ablation of the gate sources (fine-tuned model)

Changes are relative to the fine-tuned model.

**DHF1K (val), each source removed at stages 3 and 4** (corrected 21 December 2026: this table was previously labelled stage 4 only, but the runs removed each source at stages 3 and 4, the same as UCF Sports)

| Source removed at stages 3 and 4 | CC | SIM | NSS | CC change | SIM change | NSS change |
|---|---|---|---|---|---|---|
| None (fine-tuned model) | 0.5256 | 0.4166 | 3.0597 | — | — | — |
| Visual concept bank | 0.4288 | 0.3415 | 2.3572 | −18.4% | −18.0% | −23.0% |
| Position prior | 0.5143 | 0.4143 | 3.0211 | −2.1% | −0.6% | −1.3% |
| Temporal concept bank | 0.5228 | 0.4163 | 3.0525 | −0.5% | −0.1% | −0.2% |

**UCF Sports (testing), paper version with the stage-3 bound** (added 18 December 2026, evening; checkpoint `ckpts/20261218_202320/epoch_061.pth`; each source removed at stages 3 and 4, with `--ablation_stages stage3,stage4`)

| Source removed at stages 3 and 4 | CC | SIM | NSS | CC change | SIM change | NSS change |
|---|---|---|---|---|---|---|
| None (paper version with the bound) | 0.6887 | 0.5552 | 4.0200 | — | — | — |
| Visual concept bank | 0.4969 | 0.4162 | 2.3590 | −27.8% | −25.0% | −41.3% |
| Temporal concept bank | 0.6812 | 0.5484 | 4.0019 | −1.1% | −1.2% | −0.5% |
| Position prior | 0.6863 | 0.5562 | 4.0191 | −0.3% | +0.2% | −0.0% |

- **Same order as DHF1K: visual ≫ temporal ≈ position.** The visual bank carries the prediction; removing it costs 28% CC and 41% NSS.
- **The temporal bank adds about 1%** on every metric, slightly more than without the bound (0.4–1.0%), but within run-to-run noise on 47 test videos.
- **The position prior adds nothing** (all changes ≤ 0.3%), unlike DHF1K, where removing it at stages 3 and 4 costs 2.1% CC.
- **Removing the visual bank costs less than in the model without the bound** (28% vs 39% CC, 41% vs 50% NSS). A possible reason, untested: with the bound, stage 3 can only refine stage 4, so the model leans less on stage-3 visual evidence that the ablation takes away.
- **Comparable with DHF1K:** both tables remove each source at stages 3 and 4. The visual bank costs more on UCF Sports (28% vs 18% CC, 41% vs 23% NSS).
- **Stride confirmed (21 December 2026):** these runs were scored at stride 1, the same as the unablated row.

**UCF Sports (testing), paper regimen without the stage-3 bound** (added 18 December 2026; superseded by the model with the bound, above. DHF1K weights, UCF Sports banks and caches; each source removed at **every gated stage**, stages 3 and 4, with `--ablation_stages stage3,stage4`)

| Source removed at stages 3 and 4 | CC | SIM | NSS | CC change | SIM change | NSS change |
|---|---|---|---|---|---|---|
| None (model without the bound) | 0.6877 | 0.5574 | 4.0149 | — | — | — |
| Visual concept bank | 0.4191 | 0.3740 | 2.0076 | −39.1% | −32.9% | −50.0% |
| Temporal concept bank | 0.6823 | 0.5516 | 4.0008 | −0.8% | −1.0% | −0.4% |
| Position prior | 0.6883 | 0.5588 | 4.0217 | +0.1% | +0.3% | +0.2% |

- **The visual bank carries the UCF Sports prediction.** Removing it at stages 3 and 4 halves NSS and costs 39% CC. This is a much larger drop than on DHF1K (18–23%, also removed at stages 3 and 4).
- **The temporal bank still adds little** (≤ 1.0% on every metric), even on a motion-heavy, action-centred dataset with its own temporal clusters.
- **Removing the position prior changes nothing** (all changes ≤ 0.3% and positive), unlike DHF1K, where it costs 2.1% CC.
- **The paper version depends on its gate, unlike the earlier UCF Sports model** (DHF1K banks, below), where removing the visual bank at stage 4 cost only 0.3% CC. The earlier model was ablated at stage 4 only, so part of this difference may come from also removing the source at stage 3.
- **Single runs on a small test set** (47 videos): the temporal and position changes are within noise.

**UCF Sports (testing), earlier model** (added 17 December 2026; superseded: this was the earlier model fine-tuned with the DHF1K banks, not the paper version, with sources removed at stage 4 only.)

| Source removed at stage 4 | CC | SIM | NSS | CC change | SIM change | NSS change |
|---|---|---|---|---|---|---|
| None (fine-tuned model) | 0.6915 | 0.5567 | 3.9118 | — | — | — |
| Visual concept bank | 0.6895 | 0.5466 | 3.7954 | −0.3% | −1.8% | −3.0% |
| Position prior | 0.6903 | 0.5581 | 3.9079 | −0.2% | +0.3% | −0.1% |
| Temporal concept bank | 0.6912 | 0.5568 | 3.9129 | −0.0% | +0.0% | +0.0% |

- **Same order as DHF1K:** visual > position > temporal. Removing the temporal bank changes nothing on UCF Sports either, even though UCF Sports is a motion-heavy, action-centred dataset.
- **But every source matters far less on UCF Sports.** Removing the visual bank costs 0.3% CC and 3.0% NSS, against 18.4% and 23.0% on DHF1K (removed at stages 3 and 4 there, so not the same setting). So on UCF Sports the prediction depends little on any single gate source at stage 4. Check whether stage 4 still drives the UCF Sports prediction: run the stage-4 uniform and shuffle ablations on UCF Sports, as for DHF1K above. If they also change little, the UCF Sports fine-tune may have learned to route around the stage-4 gate (for example through stage 3 or a gate that has become nearly flat), and the explanations would not be faithful there.
- **Single runs on a small test set** (47 videos): changes below about 0.5% are within noise.
- **Gate ablations on that same earlier model** (stage 3 uniform 0.6897 / 0.5028 / 3.4868; stage 4 shuffle 0.0018 / 0.1286 / 0.0075; stage 4 uniform all zeros, probably a degenerate output) showed stage 4 drives its prediction. They also need rerunning on the paper version.

### Original temporal bank

- **How it was built:** 1,042 clusters formed by FINCH clustering at level 0. They use the optical flow's magnitude and direction, after camera motion is removed.
- **Spread within clusters:** for each cluster we computed the mean and standard deviation of its patches' saliency.
  - The spread was very large in almost every cluster.
  - The cluster means overlapped heavily.
  - The only clear difference was between still and moving clusters: moving patches tended to be more salient.
- **Held-out videos:** the temporal cluster explains 1.3% of saliency variance; patch location explains 16.5%.
- **Lookup test (validation set):** each patch is given its cluster's average training saliency, and that map is scored.

| Map | CC |
|---|---|
| Temporal cluster | 0.137 |
| Visual cluster | 0.460 |
| Position | 0.319 |
| Oracle (upper reference) | 0.771 |

### Speed analysis (motion magnitude)

- **Method:** patches grouped into 8 bins of speed (pixels/frame, camera motion removed), using flow gaps of 2, 4 and 8 frames. Bin edges were set at speed percentiles, not equal ranges.
- **Findings:**
  - Still patches are rarely salient: about 3.5% are salient in the slowest bin, when their location alone predicts about 7%.
  - The salient share rises with speed up to about 0.3 pixels/frame, then levels off at about 13%. It dips to about 11% for the fastest patches.
  - Speed explains only about 1.0–1.3% of saliency variance, depending on the gap.
- **Conclusion:** motion matters mainly as still versus moving. How fast a patch moves adds little.

### Direction analysis

- **Method:** moving patches grouped by the direction of their mean motion: N, NE, E, SE, S, SW, W, NW. Two extra groups: mixed (pixels move in different directions) and still.
- **Findings (4-frame gap):**
  - All 8 directions are salient about equally often (about 10.9–11.7%), close to what location and speed alone predict.
  - East and west are the most common directions (about 13% of patches each), but they are not more salient than the others.
  - Mixed motion: about 10.5% salient. Still: about 4.4% salient. Still patches are 24% of all patches but only 11% of salient patches.
- **Conclusion:** direction makes no meaningful difference to saliency.

### Experiment: speed-only temporal concepts

- **Bank:** still, 7 speed bins and a placeholder for unreliable flow. Camera motion removed and direction ignored.
- **Training:** mask on and independent stages, the same settings as the comparison run.
- **Expectation:** better performance, and a larger drop when the temporal bank is removed.
- **Result:** neither happened.
  - Performance was lower than with the 1,042 clusters (CC at epoch 3: 0.452 vs 0.480).
  - Removing the temporal bank made an even smaller difference than before.
- **Note:** the first version had no temporal losses. A second version restored the encoder and losses with direction removed, but it was not trained before the decision below.

### Decision

- **Back to the 1,042-cluster bank.** It adds more information to the model than the speed bins, even though the saliency within each cluster is less consistent.
- **Likely reasons, untested:** the richer motion description seen by the learned flow encoder, and the extra training signal from the temporal losses.

## Issue 3: the contextual score copies the unary score (23 December 2026, 12:40 p.m. EST)

**The most critical issue so far:** one of the paper's central claims depends on the contextual score. **Status (23 December 2026, 7:17 p.m. EST): attempt 4 is successful, with further analysis ongoing** to find out whether its contextual score is more than smoothing.

**All attempts at a glance**

| Attempt | Contextual score is built on | Outcome |
|---|---|---|
| Original design | Pairwise comparison of all prototypes in the frame (prototype arena) | Failed: almost a copy of the unary score (correlation 0.96–0.99) |
| 1. Relative arena | The same comparison, minus the prototype's usual result | Failed: mostly no longer a copy, but does not follow saliency |
| 2. Duel arena | One table of duels between prototypes; the unary score comes from the same table | Partly: unary score stable, no longer a copy; still does not follow saliency |
| 3. Duel arena + contextual loss | The same, with a loss on the contextual score itself | Failed: the loss was barely learned (50.3–51.8% on training pairs) |
| **4. Surrounding unary scores, no arena** | **Unary scores of the prototypes in the surrounding patches, embedded by their relative place** | **Successful; analysis ongoing: is it more than smoothing?** |

### How we found it

The score ablation (UCF Sports, see "Score-term ablations") removed each score separately, then both:

| Removed | CC change | SIM change | NSS change |
|---|---|---|---|
| Contextual score | +1.0% | −3.9% | −2.4% |
| Unary score | −9.5% | −32.5% | −27.5% |
| Both | −65.1% | −64.7% | −76.2% |

Removing context alone costs little, but removing both costs far more than removing unary alone. This is what we would see if context were a weaker copy of unary, so we tested that directly.

### What the contextual score should do

- **Unary score:** about the same for a prototype in every frame.
- **Contextual score:** changes with the scene. If prototype P1 is salient in frame A, but less salient in frame B because a stronger prototype P2 is present there, P1's contextual score should be higher in A than in B.

### Tests on the old design (DHF1K val, stride 32): all three failed

**Test 1: correlation between the two scores** (`prototype_consistency.py`), measured within each frame.

**Test 2: does the contextual score follow saliency for the same prototype?** (`same_prototype_pairs.py`)

- **Pairs:** two patches from different videos with the same best-matching prototype and nearly equal activation (difference ≤ 0.05), one salient and one not. "Nearby" pairs are also at about the same place in the frame (within 1/6 of its height and width).
- **Salient patch:** its mean ground-truth saliency is **at least 2×** the frame's mean.
- **Non-salient patch:** its mean ground-truth saliency is **at most 0.5×** the frame's mean. Patches in between are not used.
- **Measure:** how often the salient patch has the higher contextual score, after removing each frame's offset. 50% is chance.

**Test 3: does the contextual score vary for the same prototype across frames?** (`prototype_consistency.py`) Its standard deviation within a prototype, relative to its total standard deviation, and the share of its variance explained by the prototype alone on held-out videos.

| Stage | Source | Test 1: correlation with unary | Test 2: salient patch higher (all / nearby pairs) | Test 3: within-prototype std / total std | Test 3: explained by the prototype alone |
|---|---|---|---|---|---|
| 4 | Visual | 0.988 | 48.3% / 47.2% | 0.095 | 99.1% |
| 4 | Temporal | 0.962 | 50.5% / 52.3% | 0.229 | 94.6% |
| 3 | Visual | 0.973 | 49.2% / 49.5% | 0.040 | 99.8% |
| 3 | Temporal | 0.964 | 50.8% / 51.6% | 0.156 | 97.5% |

- **Test 1:** the two scores are almost identical in every row.
- **Test 2:** at or close to chance. The best row (52.3%) is only slightly above it.
- **Test 3:** the score is almost fixed per prototype instead of changing with the scene.

**Cause:** the arena's comparison can reduce to a fixed value per prototype minus the frame's average, which the softmax treats exactly like a second unary score. Nothing in the design prevented this, and it was the easiest solution to learn.

### Attempt 1: subtract each prototype's usual contextual score (did not solve it)

- **Change:** the same pairwise comparison, minus the prototype's usual comparison result, so a fixed score per prototype cancels (`context_mode = "relative"`). The comparison vectors are also rescaled and λ starts at 0.05, because the score otherwise stayed near 0.
- **What improved:** after 3 epochs, the correlation with unary fell to about 0 (between −0.02 and 0.02), except for stage-3 visual concepts (0.65, still 95% fixed per prototype, cause unknown).
- **What did not:** the score now changes between scenes, but not in the right direction. Test 2, stage 4, all / nearby pairs:

| Run | Visual | Temporal |
|---|---|---|
| Fine-tuned from the DHF1K initial checkpoint, 3 epochs | 49.0% / 49.4% | 51.2% / 52.6% |
| New design, 3 epochs | 52.8% / 50.5% | 48.9% / 50.3% |
| New design, later checkpoint | 49.2% / 49.3% | 48.6% / 48.8% |

- **Why:** the subtraction only stops the score from being fixed. Nothing in the equation explicitly makes a prototype's contextual score higher where its patch is salient.

### Attempt 2: the duel arena (23 December 2026; solved the copying, not the saliency behaviour)

**What changed:** the whole scoring module, not only the arena. Before, an MLP gave the unary score and a separate comparison gave the contextual score. Now both scores are read from **one table of duels between prototypes** (`context_mode = "duel"`, stages 3 and 4, visual and temporal concepts separately).

**Step 1: every pair of prototypes has a duel, with the same result in every frame**

$$
d_{nm} = 2\,(s_n - s_m) + \frac{q_n \cdot k_m - k_n \cdot q_m}{\sqrt{R}}, \qquad
g_{nm} = \tanh\!\left(\frac{d_{nm}}{2}\right)
$$

**Step 2: the two scores of prototype n in frame f**

$$
u_n = \sum_m \pi_m\, g_{nm}, \qquad
c_n^{f} = \sum_m \left(\omega_m^{f} - \pi_m\right) g_{nm}, \qquad
u_n + c_n^{f} = \sum_m \omega_m^{f}\, g_{nm}
$$

**Step 3: the logit of concept slot j of patch i, matched to prototype n**

$$
z_{ij} = \frac{u_n + c_n^{f}}{\tau} + \log a_{ij}, \qquad \tau = 0.1
$$

| Term | Meaning |
|---|---|
| $n, m$ | Two prototypes of the same source (visual or temporal) |
| $s_n$ | General strength of prototype n: an MLP on the prototype only, with no position and no activation |
| $q_n, k_n$ | Learned matchup vectors of prototype n, of length R. They let n beat m even if m is stronger overall |
| $d_{nm}$ | Duel margin: the log-odds that n is more salient than m. $d_{nm} = -d_{mn}$ |
| $g_{nm}$ | Duel result, between −1 (n always loses) and 1 (n always wins): P(n wins) − P(m wins) |
| $\omega_m^{f}$ | How much of frame f prototype m takes up: its share of the frame's total activation |
| $\pi_m$ | How much of a typical frame prototype m takes up: the running average of $\omega_m$ over training frames |
| $u_n$ | Unary score: n's average duel result against its **typical** opponents |
| $c_n^{f}$ | Contextual score: how that result changes because of **this frame's** opponents |
| $a_{ij}$ | Activation of concept slot j of patch i |

There is no λ any more: the two scores have the same unit and add up to the prototype's average duel result in the frame.

**Duel loss** (weight 1.0 by default). Of two *different* prototypes in the *same* frame, the more salient one should win:

$$
L_{\text{duel}} = \frac{\sum_{n,m} w_{nm}\, \log\!\left(1 + e^{-d_{nm}\,\operatorname{sign}(S_n - S_m)}\right)}{\sum_{n,m} w_{nm}}, \qquad
w_{nm} = \omega_n\, \omega_m\, |S_n - S_m|
$$

Here $S_n$ is the mean ground-truth saliency of the frame's patches matched to prototype n, weighted by activation.

**Why we expected it to work**

- **Competition is explicit.** A prototype gets a score only by winning or losing duels, so no score can bypass the comparison.
- **The unary score cannot vary between frames.** It uses only the prototype and its typical opponents.
- **The contextual score cannot become a second unary score.** $\omega - \pi$ averages to zero over the training frames, so each prototype's contextual score does too.
- **Context has a readable cause.** The score moves only when the opponents change. If a prototype that beats n takes up more of the frame than usual, $c_n$ falls.
- **It stays interpretable.** Each score is a sum over opponents, so a report can name the prototypes that raised or lowered it.

**What it solved** (visual and temporal prototypes; *exact values from `prototype_consistency.py` to be added*)

- **Unary score:** its standard deviation for the same prototype across frames dropped to nearly zero. It varied before.
- **Contextual score:** its standard deviation for the same prototype across frames is higher than before, so it now changes with the scene.
- **Copying:** the correlation between the two scores is now small (0.96–0.99 in the old design).
- **Accuracy (DHF1K val, epoch 79, stage 3–4 bound not enabled):** CC 0.5261, SIM 0.4178, AUC 0.9071, NSS 3.0811. The earlier model without the bound had 0.5305 / 0.4187 / 3.0910 (CC / SIM / NSS).

**What it did not solve: the contextual score still does not follow saliency.** When the same prototype is matched to a salient patch in one frame and a non-salient patch in another, its contextual score should be at a higher percentile within the frame where the patch is salient. The table gives the average percentile in each case, for the same checkpoint (`ckpts/20261223_031906/epoch_079.pth`, pairs at any place, `same_prototype_pairs.py`). "Higher" is how often the salient case has the higher percentile; 50% is chance.

| Stage | Source | Prototypes | Contextual percentile: salient | not salient | Difference in points [interval] | Higher |
|---|---|---|---|---|---|---|
| 4 | Visual | 350 | 49.9 | 51.3 | −1.43 [−3.73, +0.85] | 48.8% |
| 4 | Temporal | 862 | 51.2 | 50.7 | +0.45 [−0.92, +1.77] | 51.0% |
| 3 | Visual | 342 | 49.5 | 49.2 | +0.24 [−1.65, +2.15] | 50.0% |
| 3 | Temporal | 920 | 50.1 | 50.2 | −0.08 [−1.37, +1.20] | 50.6% |

- **Every difference is compatible with zero.** For pairs at nearly the same place in the frame, no row is better than chance either.
- **Per prototype (stage 3, visual):** counting the top 5% of a frame's patches as salient and the bottom 60% as non-salient, agreement averages 50.2% over the 92 prototypes with at least 10 salient and 10 non-salient frames. The best ten prototypes are no better than luck would give.

**Why it was not enough: nothing asked for this behaviour**

- **The ground truth supervises only the combined result.** The final map and each stage's gate are built from u + c, so the saliency losses never look at the contextual score alone.
- **Those losses compare patches within one frame.** The unary score can satisfy most of that by itself. Nothing compares the *same* prototype between *two* frames.
- **The duel loss does not ask for it either.** It teaches which of two different prototypes wins, a result that is the same in every frame.

### Attempt 3: a loss on the contextual score (23 December 2026; not successful, closed)

**Idea:** supervise the missing behaviour directly. For the same prototype in two frames, the contextual score should be higher in the frame where its patches are more salient.

For prototype n, active in frames A and B:

$$
L_{\text{ctx}} = \frac{\sum_{n,A,B} w_n^{AB}\, \log\!\left(1 + \exp\!\left(-\dfrac{(\tilde c_n^{A} - \tilde c_n^{B})\,\operatorname{sign}(S_n^{A} - S_n^{B})}{\tau}\right)\right)}{\sum_{n,A,B} w_n^{AB}}
$$

$$
\tilde c_n^{A} = c_n^{A} - \sum_m \omega_m^{A} c_m^{A}, \qquad
S_n^{A} = \log\!\left(1 + \frac{\bar y_n^{A}}{\bar y^{A}}\right), \qquad
w_n^{AB} = \sqrt{\omega_n^{A}\,\omega_n^{B}}\;|S_n^{A} - S_n^{B}|
$$

| Term | Meaning |
|---|---|
| $\tilde c_n^{A}$ | Contextual score of n in frame A minus the frame's average. The softmax ignores a shift of the whole frame, so only this part affects the gate |
| $\bar y_n^{A}$ | Mean ground-truth saliency of the patches matched to n in frame A, weighted by activation |
| $\bar y^{A}$ | Mean ground-truth saliency of frame A |
| $S_n^{A}$ | Target: how salient n's patches are relative to their frame. The log keeps a few extreme patches from dominating |
| sign(…) | Which of the two frames should have the higher score |
| $w_n^{AB}$ | Weight of the pair: larger when the saliency gap is larger and when n takes up more of both frames |
| $\tau$ | The same temperature (0.1) as in the logit |

- **Frame memory:** a forward pass holds only 2 frames, so the same prototype rarely appears in both. The model keeps the last 256 training frames (their $\omega$ and $S$) and pairs the current frames with them. Their contextual scores are recomputed with the current weights, so they are never out of date.
- **Total loss:** $L = L_{\text{previous}} + \lambda_{\text{ctx}} L_{\text{ctx}}$, with a suggested starting weight of 1.0 (`lambda_context`). It averages over stages 3 and 4 and over the visual and temporal sources, and is used in training only.

**Why it should work**

- **It trains exactly the behaviour we test.** The test compares the same prototype between a salient and a non-salient frame, and so does the loss.
- **The unary score cannot satisfy it.** The unary score is the same in both frames, so it cancels in the difference. Only the contextual score can lower this loss.
- **The only way to lower it is through opponents.** The loss has to learn which prototypes, when present, make n more or less salient.

**Check on made-up data** (stand-in features, not DHF1K; new frames that were not used in training)

| Made-up situation | What should happen | Duel loss only | With the contextual loss |
|---|---|---|---|
| Other prototypes in the frame predict saliency | Above 50% | 53% | **68%** |
| Other prototypes predict nothing | 50% | 48% | 51% |
| A face makes everything except a sign less salient: the sign's gate when a face appears | Stays high | 11.4 → 3.0 | **10.8 → 9.2** |
| A face makes everything less salient: how often an object's contextual score is lower with a face | Near 100% | 95% | 93% |

- **The loss can teach context when the frame contains a clue,** and it does not invent one when there is none.
- **Simple suppression was already learned by the duel loss.** The new loss helps when context should act on some prototypes and not on others.

**Known limits**

- **It works only if the opponents carry a clue.** If the set of prototypes in a frame says nothing about when n is salient in DHF1K, the loss can only memorise the training videos.
- **One contextual score per prototype per frame.** It cannot separate a salient and a non-salient patch of the same prototype in the same frame.
- **Small opponents count little,** because $\omega$ measures area. On the made-up data, an object's contextual score was lower with a face in 93% of comparisons when the face covered 8 patches, but in only 58% when it covered 1. Possible fix, not tested: weight opponents by strength as well as area.

**Status and how to judge the run**

- **Run:** `ckpts/20261223_132015`, started 23 December 2026, 1:20 p.m. EST. DHF1K, `--phase initial` (200 epochs from scratch), stage-3 bound off, duel loss weight 1.0, contextual loss weight 1.0. The log confirms that the contextual loss is on. Accuracy is on training pairs; 0.5 is chance.

| Epoch | Contextual loss | Contextual accuracy | Duel loss | Duel accuracy | Val CC | Val SIM | Val NSS |
|---|---|---|---|---|---|---|---|
| 1 | 0.6932 | 0.507 | 0.6514 | 0.667 | 0.4349 | 0.3386 | 2.4215 |
| 2 | 0.6928 | 0.511 | 0.6143 | 0.702 | 0.4432 | 0.3472 | 2.4720 |
| 3 | 0.6929 | 0.510 | — | — | — | — | — |
| 4 | 0.6942 | 0.507 | — | — | — | — | — |
| 5 | 0.6952 | 0.503 | — | — | — | — | — |
| 6 | 0.6951 | 0.511 | — | — | — | — | — |
| 7 | 0.6963 | 0.507 | — | — | — | — | — |
| 8 | 0.6956 | 0.506 | — | — | — | — | — |
| 9 | 0.6956 | 0.511 | — | — | — | — | — |
| 10 | 0.6956 | 0.518 | — | — | — | — | — |

- **Reading after 10 epochs:** the loss is not being learned so far. Accuracy shows no trend over epochs 1–9 (average 50.8%), and the loss has risen slightly above 0.6931, the value for guessing. Epoch 10 is the highest accuracy, but the loss did not fall with it, so it may be a one-off.
- **Validation test, stage 3, visual** (corrected `same_prototype_pairs.py`, frames at least 35 saliency-percentile points apart):

| Epoch | Prototypes | Contextual score | Fixed baseline | Difference in points [95% interval] |
|---|---|---|---|---|
| 3 | 276 | 49.7% | 49.6% | +0.1 [−1.5, +1.7] |
| 4 | 300 | 49.1% | 48.7% | +0.4 [−1.4, +2.2] |

- **Rule set in advance for epochs 11–13:** continue only if accuracy stays above 51.5% and the loss falls. The cut-offs are a judgement, not established values.

- **An earlier run on 23 December did not use this loss:** `train.py` had no `lambda_context` (so its weight was 0) and `model/model.py` was the version without the loss. That run is another run of attempt 2 (duel arena and duel loss only), so it serves as the comparison for the new run at the same epochs.
- **Results of that earlier run (DHF1K val, stage 3, visual; attempt 2, not attempt 3),** with the corrected `same_prototype_pairs.py`, which gives each prototype one saliency per frame. Values are how often the contextual percentile is higher in the more salient frame, for frames at least 35 saliency-percentile points apart. The fixed baseline is a constant score per prototype.

| Epoch | CC | SIM | AUC | NSS | Prototypes | Contextual score | Fixed baseline | Difference in points [95% interval] |
|---|---|---|---|---|---|---|---|---|
| 10 | 0.4938 | 0.3838 | 0.9010 | 2.8240 | 244 | 50.2% | 49.3% | +0.9 [−0.8, +2.5] |
| 11 | 0.5006 | 0.3868 | 0.9016 | 2.8400 | 249 | 49.4% | 49.8% | −0.4 [−2.0, +1.3] |

- **Reading:** without the contextual loss, the contextual score stays at the baseline. This agrees with epoch 79 of the earlier duel run and says nothing about attempt 3.
- **The test that decides:** `same_prototype_pairs.py` on the **validation** set, stages 4 and 3, visual and temporal. It passes if the salient case has the higher contextual percentile clearly more than 50% of the time and the interval of the difference stays above 0, without a loss in CC, SIM and NSS.
- **Overall metrics cannot answer this.** The model reached similar CC with a contextual score at chance (attempt 2).
- **The training log's "Context epoch" accuracy is not evidence by itself.** If it rises but the validation test stays at 50%, the model is memorising.

### Offline test: does the data contain the clue at all? (23 December 2026; run 2:27 p.m. EST)

**Why:** a training accuracy near 50% has three possible causes, and another training run cannot tell them apart.

1. **The data does not support it:** which other prototypes are in a frame says nothing about when a prototype is salient.
2. **The data supports it for some prototypes only,** and the average over all of them hides it.
3. **The clue is there, but the loss cannot learn it in the current training setup.**

**How it works** (`check_context_signal.py`; does not train or change the model)

1. Run a trained checkpoint once and save which prototypes every patch activates and how salient the patch is: 8 windows from each training video, and every validation window at stride 32.
2. Fit small predictors on the training videos with the contextual loss: for the same prototype in two frames, score it higher in the frame where its patches are more salient.
3. Score them on validation videos: the share of same-prototype pairs in the right order, weighted as in the contextual loss. 50% is chance. Intervals resample whole videos.

It covers stage 4 visual, stage 4 temporal and stage 3 visual.

| Predictor | What it knows |
|---|---|
| Strength | One fixed score per prototype, minus the frame's average. The softmax over the unary scores already does this |
| Duel table | The model's contextual score, with the same equation |
| Whole frame | A free network that sees all the other prototypes in the frame: an estimate of what any score of this kind could reach |
| Shuffled | The same network, given another frame's prototypes: the baseline for "whole frame" |
| Position | Where in the frame the prototype's patches are (a reference, not context) |
| Surroundings | A free network that sees the prototypes in the patches around it |
| Position + surroundings | Both together |

**How it separates the scenarios**

- **All prototypes (scenario 1 or not):** the average gain of the duel table over chance, and of the whole-frame network over the shuffled one.
- **Some prototypes (scenario 2):** the most responsive prototypes (best 10% and 25%) are picked on held-out *training* videos and then scored on *validation* videos, so picking lucky ones cannot create a result. Each prototype is also tested on its own, and all are saved to a JSON file.
- **Training problem (cause 3):** the duel table finds the clue offline, although the full model did not learn it.

**Checks on made-up data with known answers**

| Prototypes that truly respond | Verdict of the test |
|---|---|
| None (5 datasets) | Scenario 1 in all 5 |
| About 10%, moderate effect (2 datasets) | Scenario 2 in both |
| About 10%, very weak effect (1 dataset) | Missed (it reported scenario 1) |
| All (1 dataset) | Supported for most prototypes |

- **Limits:** it can miss a very weak effect. In the two moderate cases, 14 of the 20 prototypes named one by one were truly responsive, so the group result is more reliable than single names.

**Command** (from `src/`): `python check_context_signal.py --checkpoint training_outputs/ckpts/20261223_031906/epoch_079.pth --gpu 0`

**What each result leads to**

| Result | Next step | What the paper could claim |
|---|---|---|
| Supported for most prototypes, and the duel table can use it | Keep the design and change how the loss is trained | The original claim, if the trained model then passes the validation test |
| Supported for some prototypes | Use the contextual score and its loss for those only: $z = (u_n + r_n c_n)/\tau + \log a$, with $r_n$ = 1 for responsive prototypes and 0 for the rest | Some concepts depend on the scene, others are salient on their own, and the model identifies which |
| Supported, but only the free network can use it | Change the form of the contextual score | Depends on the new form |
| Not supported | Stop changing the arena. If the surroundings predict saliency beyond position, try the patches around a prototype as the context | No claim based on which prototypes are present |

- **If only some respond:** choose them on training videos only (`gain_heldout_training` in the JSON file, not `passes`, which uses validation videos), and compare with the same number of random prototypes.

**Results** (checkpoint `ckpts/20261223_031906/epoch_079.pth`; 3,576 training, 1,195 tuning and 1,834 validation frames from 100 validation videos). Validation accuracy; 50% is chance.

| Predictor | Stage 4 visual | Stage 4 temporal | Stage 3 visual |
|---|---|---|---|
| Strength (no context) | 59.0% [57.6, 60.7] | 62.1% [59.6, 64.7] | 56.8% [55.3, 58.4] |
| Duel table (current contextual score) | 55.5% [53.9, 57.0] | 55.0% [52.8, 57.2] | 55.3% [54.2, 56.3] |
| Whole frame (free network) | 61.1% [59.6, 62.7] | 63.4% [61.2, 65.8] | 59.7% [58.1, 61.3] |
| Shuffled (baseline for whole frame) | 59.1% [57.7, 60.8] | 62.1% [59.6, 64.7] | 56.7% [55.2, 58.4] |
| Position | 69.4% [68.1, 70.8] | 76.6% [74.1, 78.7] | 66.7% [65.3, 68.1] |
| Surroundings | 69.1% [67.7, 70.6] | 65.9% [63.9, 68.1] | 72.5% [71.1, 73.9] |
| Position + surroundings | 74.0% [72.8, 75.2] | 77.1% [74.8, 79.0] | 74.9% [73.7, 76.1] |

| Gain in points [95% interval] | Stage 4 visual | Stage 4 temporal | Stage 3 visual |
|---|---|---|---|
| Whole frame over shuffled | +2.0 [+0.9, +3.2] | +1.4 [−0.2, +3.0] | +2.9 [+1.9, +3.9] |
| Whole frame, best 10% of prototypes | +0.1 [−3.2, +4.0] | +2.2 [+0.1, +4.4] | +5.4 [+2.4, +9.3] |
| Prototypes that pass one by one (whole frame) | 8 of 457 | 0 of 950 | 37 of 495 |
| Surroundings over position | +4.6 [+3.7, +5.5] | +0.5 [−0.1, +1.1] | +8.2 [+7.0, +9.4] |

- **The other prototypes in the frame carry a real but small clue.** Even a free network gains only 1–3 points over fixed scores, so no contextual score of the current kind can do much better.
- **The script's printed verdicts were too generous** ("scenario 2" at stage 4, "most prototypes" at stage 3). They compare the duel table with 50%, but fixed scores without any context already reach 57–62%, more than the duel table. At stage 4, the free network finds no reliable responsive group.
- **Position matters most:** the same prototype is more salient in some places of the frame than in others. The model already has a position prior.
- **The surroundings carry the strongest contextual clue for visual concepts,** also beyond position. For temporal concepts they add nothing clear beyond position.
- **Caveats on the surroundings:** the ground-truth maps are blurred, so a patch next to a salient object is partly salient by spill-over; the surroundings include patches of the same prototype; and "position" is only the prototype's average position in the frame.
- **Design considered next:** a *local* arena, in which each patch's concepts duel with the concepts in the patches around it instead of the whole frame. Tested offline below; not supported.

### Offline test of a local arena (23 December 2026, 2:59 p.m. EST): provisional, to be repeated

**Correction (23 December 2026, 3:50 p.m. EST):** the fit in this test (and in the first offline test) stopped too early. A check at the model's real size (561 prototypes) showed that this can miss even a strong effect. The zeros below are therefore not reliable; the gains above zero are. The corrected test, `check_position_arena.py`, covers the same question and adds: a position-aware arena with a position-free unary score, the surrounding prototypes, and their unary scores, each with and without position. Its results are in the next section and confirm the conclusion below for stage 4.

**Question:** can an interpretable score built on the *neighbouring* patches' concepts say when a prototype's patch is salient, beyond its position and beyond blur in the ground truth?

**Method** (`check_local_duel.py`, on the saved assignments; same videos as above): pairs of *patches* with the same best-matching prototype in different validation videos; is the more salient patch scored higher? 50% is chance. Two interpretable forms: a *duel* with the neighbours, and an *influence* table (a neighbour makes the prototype more or less salient, without a contest). Blur control ("neighbour glow"): how salient the neighbours usually are, as one number, whatever concepts they are.

| Predictor (validation) | Stage 4 visual | Stage 3 visual |
|---|---|---|
| Strength (one fixed score per prototype) | 57.0% | 53.7% |
| + position of the patch | 78.2% | 77.4% |
| + neighbour glow (blur control) | 80.8% | 81.1% |

| Gain in points [95% interval] | Stage 4 visual | Stage 3 visual |
|---|---|---|
| Duel with touching patches, beyond position | +2.3 [+1.4, +3.2] | +3.5 [+2.7, +4.3] |
| Influence of touching patches, beyond position | +2.4 [+1.5, +3.4] | +3.3 [+2.5, +4.2] |
| Duel, beyond the blur control | −0.1 [−0.3, +0.0] | 0.0 |
| Influence, beyond the blur control | −0.1 [−0.2, +0.1] | 0.0 |
| Free network, beyond the blur control | −0.1 [−0.3, +0.0] | 0.0 |
| Patches at least 32 px away, influence | +0.1 [−0.1, +0.3] | 0.0 |
| Prototypes that pass one by one, beyond the blur control | 0 of 344 | 0 of 390 |

- **Which concepts are nearby does not matter,** once we know how salient the neighbours usually are. Even a free network finds nothing, and no single prototype passes.
- **The local gain cannot be claimed as context:** blurred ground truth would produce it too.
- **Position explains most of it:** 57% → 78% at stage 4 and 54% → 77% at stage 3. ("Position" also includes how much of the neighbourhood has the same prototype.) Not yet known: how much of this is a general centre bias and how much is specific to each concept.
- **Limits:** the 0.0 values at stage 3 mean that the added parts never improved on the held-out training videos and were dropped, not that the effect was measured as exactly zero. The checks on made-up data used strong effects, so a weak effect could be missed. The test only sees prototype identities, not the patches' features.
- **Conclusion for Issue 3:** see the corrected test below.

### Corrected test: position, surrounding prototypes and their unary scores in the arena (23 December 2026, 3:56 p.m. EST; stage 4 visual)

**Question:** does the arena work if its tokens also see (P) the patch's position, (U) the unary scores of the surrounding prototypes, or (I) which prototypes surround it? The unary score sees the prototype only.

**Method** (`check_position_arena.py`, on the saved assignments of `ckpts/20261223_031906/epoch_079.pth`; 3,576 training, 1,195 tuning and 1,834 validation frames, 100 validation videos): pairs of patches with the same prototype in different videos; is the more salient patch scored higher? 50% is chance. "Alone" uses the patch's own token only. "Arena" lets all tokens of the frame duel. "Swapped" is the same arena with opponents from another frame, so arena minus swapped is what the competition itself adds.

| Predictor | Training videos | Validation videos | Same frame |
|---|---|---|---|
| Prototype only | 59.2% | 57.6% [56.1, 59.3] | 50.0% |
| Shared position map | 77.1% | 77.5% [75.7, 79.2] | 77.4% |
| Alone: P (own map per concept) | 77.4% | 77.6% [75.9, 79.2] | 77.4% |
| Alone: U | 74.7% | 74.2% [72.7, 75.7] | 75.1% |
| Alone: U+I | 76.1% | 74.5% [73.0, 76.0] | 75.1% |
| Alone: P+U | 80.7% | 80.2% [78.8, 81.6] | 80.0% |
| Alone: P+U+I | 81.1% | 80.4% [79.1, 81.7] | 80.0% |
| Arena: P / swapped | 79.8% / 77.5% | 77.7% / 77.6% | 77.6% / 77.5% |
| Arena: U+I / swapped | 77.2% / 76.2% | 75.2% / 74.6% | 75.3% / 75.0% |
| Arena: P+U+I / swapped | 82.9% / 81.5% | 80.4% / 80.5% | 79.7% / 80.4% |

| What it adds on validation videos | Gain in points [95% interval] |
|---|---|
| Centre bias: one shared map | +19.9 [+17.8, +21.7] |
| Own position map for every concept | +0.1 [−0.2, +0.4] |
| Unary scores around the patch, without / with position | +16.6 [+15.0, +18.2] / +2.6 [+2.0, +3.3] |
| Which concepts are around, without / with position | +0.3 [−0.1, +0.7] / +0.2 [−0.0, +0.4] |
| Competition: arena with position | +0.1 [−0.5, +0.8] |
| Competition: arena with surroundings | +0.5 [+0.2, +0.9] |
| Competition: arena with position and surroundings | −0.1 [−0.7, +0.4] |

- **Competition adds nothing useful.** The upper ends of the intervals are below 1 point. The small gain without position (+0.5) disappears once position is known.
- **The arenas fit the training videos better (by 1–2 points) but this does not carry over** to validation videos.
- **No subset responds.** For own maps, surrounding concepts and competition, 0 of 344 prototypes pass one by one, and the groups picked on training videos show no gain on validation videos.
- **Position is a shared centre bias,** which the model's position prior already covers. A separate spatial score per concept is not supported.
- **Surrounding unary scores help a little beyond position** (+2.6), but blurred ground truth can cause this, so it is not evidence of context.
- **Conclusion for Issue 3 (stage 4, visual):** the data does not support a contextual score based on prototype identities, in any of the forms tried. Attempts 2 and 3 are closed.
- **Limits:** the test sees prototype identities, positions and unary scores, not the patches' visual features. Stage 4 temporal and stage 3 visual are still running.
- **Decision (23 December 2026):** drop the arena and build the contextual score on the surrounding unary scores (attempt 4 below).
- **Other options considered:** (1) one test of visual contrast, i.e. whether a patch is more salient when its features differ from the rest of the frame (needs one new pass to save features); (2) build the paper's main claim on concept gates that determine the prediction, and report this negative result.

### Why we removed the prototype arena and use the surrounding unary scores instead (23 December 2026)

The decision rests on the corrected test above (stage 4, visual, 100 validation videos). All gains are in points of validation accuracy, for patches with the same prototype in different videos.

**Against the arena**

- **The opponents do not matter.** Replacing a frame's prototypes with those of an unrelated frame changes the arena's accuracy by +0.1 [−0.5, +0.8] with position, +0.5 [+0.2, +0.9] with surroundings and −0.1 [−0.7, +0.4] with both. Real competition would make the arena clearly worse with the wrong opponents.
- **What the arena learns does not carry over.** With position and surroundings it reaches 82.9% on training videos, against 81.1% for the same information without an arena, but both reach 80.4% on validation videos.
- **It is not hidden in a few prototypes.** 0 of 344 prototypes pass one by one, and the most responsive ones picked on training videos show no gain on validation videos.
- **The earlier attempts agree.** Three versions of the arena (attempts 1–3) did not follow saliency either, even with a loss that asked for it.

**For the surrounding unary scores**

- **They are the only contextual input that helps beyond position:** 77.6% → 80.2%, a gain of +2.6 [+2.0, +3.3]. Without position the gain is +16.6, but most of that is centre bias, so +2.6 is the number to quote.
- **How salient the neighbours usually are is enough.** Knowing *which* prototypes they are adds only +0.2 [−0.0, +0.4]. This is why the score reads the neighbours' unary scores and not their identities.
- **It can differ between two patches of the same prototype in one frame.** The arena gave a prototype one contextual score per frame.
- **It is easier to explain.** The score is a linear sum over the surrounding patches, so each neighbour's contribution can be reported exactly.

**What this decision does not show:** that the effect is context and not smoothing. Neighbouring patches can belong to the same object, and the ground-truth maps are blurred; both would also make the surrounding unary scores useful. See "Ongoing analysis" under attempt 4.

### Attempt 4: surrounding unary scores, no arena (23 December 2026; successful, analysis ongoing)

**Change** (`context_mode = "neighborhood"`, stages 3 and 4, visual and temporal concepts separately): concepts are no longer compared with each other. The contextual score reads how salient the concepts *around* a patch usually are.

$$
e_i = \sum_j a_j\,\big(\text{unary}_j - \text{typical}_j\big)\,E_{d(j)}, \qquad
\text{context}_i = b_n \cdot e_i, \qquad
z_i = \frac{\text{unary}_n + \text{context}_i}{\tau} + \log a_i
$$

*Changed on 23 December 2026, 4:18 p.m. EST: the surrounding unary scores are embedded one by one instead of averaged (first version: $\text{context}_i = \beta_n(\text{surroundings}_i - \text{typical}_i)$).*

| Term | Meaning |
|---|---|
| $\text{unary}_n$ | MLP on prototype n alone: the same in every frame and at every place |
| $j$ | Every concept slot with *another* prototype in the patches around patch i (stage 4: 1 patch away, stage 3: up to 2) |
| $a_j$ | Share of slot j in the activation of its own patch |
| $\text{typical}_j$ | Mean unary score usually found at j's place of the frame (running average over training frames). Removes centre bias |
| $E_{d(j)}$ | Learned vector (32 numbers) for where j lies relative to patch i: left, above right, … |
| $e_i$ | Embedding of the surroundings of patch i |
| $b_n$ | How prototype n reads that embedding: an MLP on the prototype, starting at 0 |

- **Exact contributions:** the embedding is linear, so the contextual score is a sum over the neighbours, each with weight $w_{n,d} = b_n \cdot E_d$. For every concept, $w_n$ is a small map (3 × 3 at stage 4, 5 × 5 at stage 3) of where a salient neighbour raises or lowers it.

- **Loss** (`lambda_context`, 1.0): of two patches with the same prototype in the same frame, the more salient one should have the higher contextual score. The unary score is equal in both, so it cancels; the loss trains $b$ and $E$ only.
- **Why:** the surrounding unary scores were the only contextual input that helped beyond position offline (+2.6 points, stage 4 visual).
- **Differences from the offline test:** there, a small network combined the prototype with the *average* surrounding unary score. Embedding every score by its relative place has not been tested offline.
- **Open risk:** blurred ground truth can produce this effect. To be checked with the raw fixation points before claiming context.
- **It is not competition.** Neighbours can raise or lower a concept; the paper's wording has to change if this is used.
- **Checkpoints:** starts from a "raw" or "relative" checkpoint (their unary scores are kept). A "duel" checkpoint cannot be used, because its unary score is itself a duel result.

**Results so far**

- **Status: successful.** It is the first contextual score in this project that works. *The numbers of the behaviour test (`context_report.py`) are still to be added here.*
- **The contextual loss is learned from the first epoch:** loss 0.6902 and training accuracy 54.1% in epoch 1. (Attempt 3 had 0.6932 and 50.7%, but it compared patches of different frames, so the two are not directly comparable.)
- **It is no longer a copy of the unary score** (DHF1K val; epoch of this checkpoint not recorded):

| Stage | Source | Correlation with unary, original design | Correlation with unary, attempt 4 [95% interval] | Size relative to the unary score |
|---|---|---|---|---|
| 4 | Visual | 0.988 | 0.345 [0.321, 0.368] | 16% |
| 4 | Temporal | 0.962 | −0.129 [−0.160, −0.098] | 5% |
| 3 | Visual | 0.973 | 0.262 [0.248, 0.276] | 90% |
| 3 | Temporal | 0.964 | 0.199 [0.179, 0.220] | 6% |

- **Temporal concepts hardly use it** (5–6% of the unary score's size), so present it as an effect of visual concepts.

**Ongoing analysis: is it just smoothing?**

| Question | Check | It is more than smoothing if |
|---|---|---|
| Is it a plain average of the neighbours? | `context_report.py`, question 7c: learned score against a plain average | The learned score is clearly better |
| Do the neighbours just belong to the same object? | Segment the DHF1K validation frames (stride 32) and separate neighbours on the same object from neighbours on another object | The effect remains for neighbours on another object |
| Is it blur in the ground truth? | Question 7b: raw fixation points instead of blurred maps, patches at the same place in the frame | The effect remains with fixation points |
| Does it use this scene? | Question 7e: contextual scores of another frame | The wrong scene helps less |
| Does it respond to the video? | Question 6: blur the video around a patch, and far away as a control | Only the nearby blur changes the score |

- **Until these are done,** do not describe the score as scene context in the paper. What can be said now: a concept's saliency also depends on how salient its surroundings usually are.

**Update for the paper:** the architecture figure still shows the old scoring (the prototype arena and λ in the logit), and the claim that prototypes compete has to be replaced.

## Current state of the code

- **Scoring module (23 December 2026):** the score on the surrounding unary scores (`context_mode = "neighborhood"`, trained with `lambda_context`) is the current design in the local `model.py` and `train.py`. The earlier designs ("raw", "relative", "duel") can still be selected, so old checkpoints can be evaluated. The points below are from earlier entries.
- **The original files are restored:** `model.py`, `train.py` and `evaluation.py` with the learned flow encoder, motion direction, the 1,042-cluster bank (`concept_clusters/temporal_cluster`) and all three temporal losses.
- **One change in `train.py`:** the stage 3–4 constraint is off for `--phase initial`, on for `--phase finetune`, and taken from the checkpoint for `--phase resume`. Since 18 December this covers both the bound in the forward pass (`STAGE3_REFINE_MAX_FACTOR`) and the dependency loss; before that, the code on GitHub had only the loss.
- **Transfer to other datasets (18 December):** `--dataset {dhf1k,ucfsports}` selects the data paths; `--bank-source dataset` uses that dataset's own cluster banks and caches, loading all checkpoint weights except the bank-tied prototypes. `evaluation.py --pad-start` scores every frame, computing the padded windows' optical flow during evaluation.

## Third benchmark: DADA-2000 (21 December 2026)

Driver attention in accident scenarios, chosen to show the model in a real-world, safety-critical setting.

### Download sources

| Source | Link | Videos | Frames | Notes |
|---|---|---|---|---|
| W³DA on Hugging Face (DADA part) | https://huggingface.co/datasets/JYT4chenxiyuxi/W3DA/tree/main (files `DADA_training.zip`, 11.05 GB, and `DADA_test.zip`, 6.55 GB) | 998 training, 599 test (1,597 in total); no validation set | Training: 33,939 keyframes (W³DA paper). Test: not given separately; the paper lists 64,936 DADA frames in total, so about 30,997 test keyframes if that total is training + test only (unverified). | Sampled keyframes only (about every 15th frame), with RGB (`raw_frames`), gaze maps, heatmaps and "what/why" text. Video folders are renumbered (`0001`, `0002`, …) with no link back to the original category/video IDs. |
| DADA-2000 full release on Hugging Face (MM-AU) | https://huggingface.co/datasets/JeffreyChou/MM-AU/tree/main | 1,962 | All frames (131 GB) | Same 1,962 videos as the Google Drive copy; no split files. |
| DADA-2000 full release on Google Drive (downloaded) | https://drive.google.com/drive/folders/1l1_xOMWfs2eSoh0771ZJOcS2tcKwhh-C | 1,962 | All frames | Six split-zip parts (about 118 GB). Lacks categories 25–29, 31, 32, 35 and 46 entirely, and most of 22 and 34. |

### Splits

- **Official TITS split** (`train_file.json`, `val_file.json`, `test_file.json` from LOTVS-DADA): 598 / 198 / 222 entries, 1,013 distinct videos (5 appear in two splits). 401 of them are missing from the Google Drive copy, and the 53 GB Baidu package that holds them cannot be downloaded from outside China. The split JSONs may also use the Baidu package's numbering, so even the 612 matching folders are unconfirmed.
- **W³DA split** (998 training / 599 test): the most promising alternative. W³DA reports DADA-trained baselines on its test set (SCAFNet, DBNet, PGNet, FBLNet, MTSF). Its keyframes are too sparse for our model (Video Swin windows and optical-flow pairs need consecutive frames), so the plan is to match each W³DA video to the full-frame Google Drive copy by image similarity, then train and evaluate with full temporal context on W³DA's split.

### Data used (22 December 2026)

- **Layout:** `dada2000/{train,test}/<video>/{images,maps,fixation}/`, following the W³DA split.
- **Images and saliency maps:** from the Hugging Face (W³DA) version of the dataset.
- **Fixation maps:** from the original DADA-2000 Google Drive release, copied into each video after matching the W³DA videos to the original videos (`match_w3da_to_dada.py`). The Hugging Face version has no fixation maps.
- **Fixation values rescaled:** the original fixation maps are binary with values 0 and 1. Pixels with value 1 were set to 255 (`scale_fixations.py`), so the maps match the 0/255 fixation maps of DHF1K and UCF Sports.

## Score-term ablations (22 December 2026, 3:52 p.m. EST)

**UCF Sports (testing), stride 1 (1,526 windows), final map, every gated stage** (checkpoint `ucfsports.pth`, the paper version with the bound; `evaluation.py --ablation_table`, removed sources' MLP inputs zeroed). The concept-token logit is z = (unary + λ·context)/τ + log a. Changes are relative to row 1. Supersedes the stride-32 run of the same table (69 windows).

| Row | Removed | CC | SIM | AUC | NSS | CC change | SIM change | AUC change | NSS change |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Nothing removed | 0.6887 | 0.5552 | 0.9140 | 4.0200 | — | — | — | — |
| 2 | Contextual score (λ = 0) | 0.6958 | 0.5338 | 0.9188 | 3.9234 | +1.0% | −3.9% | +0.5% | −2.4% |
| 3 | Unary score | 0.6232 | 0.3747 | 0.9126 | 2.9127 | −9.5% | −32.5% | −0.2% | −27.5% |
| 4 | Unary + contextual scores | 0.2402 | 0.1960 | 0.8038 | 0.9581 | −65.1% | −64.7% | −12.1% | −76.2% |
| 5 | Activation term (log a) | 0.6896 | 0.5541 | 0.9139 | 3.9713 | +0.1% | −0.2% | −0.0% | −1.2% |
| 6 | Unary + activation | 0.6220 | 0.3782 | 0.9123 | 2.8999 | −9.7% | −31.9% | −0.2% | −27.9% |
| 7 | Contextual + activation | 0.6967 | 0.5334 | 0.9182 | 3.8677 | +1.2% | −3.9% | +0.5% | −3.8% |
| 8 | Unary + contextual + activation | 0.2981 | 0.2076 | 0.8442 | 1.1876 | −56.7% | −62.6% | −7.6% | −70.5% |
| 9 | Unary + contextual + position | 0.1395 | 0.1737 | 0.6967 | 0.5468 | −79.7% | −68.7% | −23.8% | −86.4% |
| 10 | Unary + contextual + activation + position | 0.2215 | 0.1855 | 0.7844 | 0.8722 | −67.8% | −66.6% | −14.2% | −78.3% |
| 11 | Uniform gate (no spatial information) | 0.1395 | 0.1736 | 0.6909 | 0.5432 | −79.7% | −68.7% | −24.4% | −86.5% |

**Share of the gate's contribution (row 1 − row 11) carried by each part.** The split depends on the order in which terms are removed; both orders the table supports are given.

| Order | Part | CC | SIM | NSS |
|---|---|---|---|---|
| log a kept (rows 1 → 4 → 9 → 11) | Unary + contextual scores | 81.7% | 94.1% | 88.1% |
| | Position prior | 18.3% | 5.8% | 11.8% |
| | Source weights + log a | 0.0% | 0.0% | 0.1% |
| log a first (rows 1 → 5 → 8 → 10 → 11) | log a | −0.2% | 0.3% | 1.4% |
| | Unary + contextual scores | 71.3% | 90.8% | 80.1% |
| | Position prior | 13.9% | 5.8% | 9.1% |
| | Source weights | 14.9% | 3.1% | 9.5% |

**How the two scores share their contribution** (log a kept, as shares of the gate's contribution)

| | CC | SIM | NSS |
|---|---|---|---|
| Unary only, not covered by context (row 1 − row 3) | 11.9% | 47.3% | 31.8% |
| Context only, not covered by unary (row 1 − row 2) | −1.3% | 5.6% | 2.8% |
| Shared: either score alone can carry it | 71.0% | 41.2% | 53.4% |

- **Concept scoring carries most of the gate:** the unary and contextual scores together account for 71–82% of its CC effect and 80–94% of its SIM and NSS effect.
- **The two scores largely overlap.** Each removed alone costs little (context ≈ 0 CC, unary −9.5% CC), but removing both collapses the map (−65% CC). The drop-one runs therefore understate context: with the unary score gone, context alone holds CC at 0.62. The model leans on the unary score while both are present.
- **The position prior is the second factor** (14–18% of CC, about 6% of SIM).
- **log a has almost no effect while the scores are present** (row 5: ≤ 1.2%), because the scores dominate the logits at τ = 0.1. On its own, it points slightly away from salient regions: row 4 is below row 8, and row 9 is below row 10. A likely reason, untested: with scores gone, a patch's mass follows its total activation (one minus the null-prototype share), which measures how well the patch matches the bank (typicality) rather than saliency.
- **The source weights and log a cancel out:** with scores and position removed, the source weights alone keep CC at 0.22 (row 10), but adding log a back brings it to the floor (row 9 = row 11, CC 0.1395).
- **The explanation is complete in a strong sense:** the checkpoint is mask-only, so the map is built only from these quantities, and together they account for all of the gap between the full model and a structureless map.
- **AUC reacts only to large changes** (−12% and −24% in rows 4 and 11); it barely moves in the drop-one rows.
- **For the paper:** report the scores-first order (log a kept), since log a hardly matters in the trained model, and present the unary/contextual result as a 2 × 2 so the overlap is visible.
- **Still to do:** the same table on DHF1K.

### Unary × contextual score, 2 × 2 (22 December 2026, 4:11 p.m. EST)

UCF Sports (testing), stride 1, final map; the same runs as rows 1–4 above. The unary score is removed at every gated stage; the contextual score exists only at stages 3 and 4. Each cell is CC / SIM / NSS.

| | Contextual on | Contextual off |
|---|---|---|
| **Unary on** | 0.6887 / 0.5552 / 4.0200 | 0.6958 / 0.5338 / 3.9234 |
| **Unary off** | 0.6232 / 0.3747 / 2.9127 | 0.2402 / 0.1960 / 0.9581 |

**What each score adds, with and without the other**

| Score added | When the other score is | CC | SIM | NSS |
|---|---|---|---|---|
| Contextual | present | −0.0071 | +0.0214 | +0.0966 |
| Contextual | missing | +0.3830 | +0.1787 | +1.9546 |
| Unary | present | +0.0655 | +0.1805 | +1.1073 |
| Unary | missing | +0.4556 | +0.3378 | +2.9653 |

**What this means** (written before the Issue 3 tests of 23 December 2026, which show that the contextual score is almost a copy of the unary score on DHF1K; read the points below with that in mind)

- **The two scores overlap; the contextual score is not useless.** Either score can stand in for much of the other, so removing one hides its effect and removing both exposes it. If context carried no useful information, removing both would cost about the same as removing unary alone (CC about 0.62). It falls to 0.24.
- **The overlap is uneven.** Unary has information that context cannot replace: removing it alone costs 9.5% CC, 32.5% SIM and 27.5% NSS. Beyond unary, context adds nothing in CC and only 3.9% SIM and 2.4% NSS.
- **The intact model relies mainly on the unary score.**
- **Overlap in average metrics is not agreement patch by patch.** The two scores may pick the same regions for different reasons, or disagree on some patches. Since measured on DHF1K: they correlate at 0.96–0.99 (see Issue 3).
- **Withdrawn (23 December 2026):** the claim that the contextual score is informative because it keeps CC at 0.62 without the unary score. A copy of the unary score would do the same (see Issue 3).
- **What it cannot claim yet:** that the model needs the contextual score, or that context improves accuracy. On this evidence it should not be the headline contribution; present unary vs contextual as a way to read the explanations.
- **Limits:** one training run, one dataset and a small test set (47 videos). The small SIM and NSS drops from removing context may be noise.

**Next checks**

1. Run the same 2 × 2 on DHF1K.
2. Bootstrap over videos (not windows, which are near-copies within a video) for the SIM and NSS drops from removing context. This needs per-video scores saved by `evaluation.py`.
3. Compare the unary and contextual scores patch by patch. Where they disagree, check which one matches human gaze; patches where context is right and unary is wrong would be the best evidence for context.
4. Optional, one training run (36–48 hours): train without the contextual score. If it performs as well, context is not necessary for accuracy.

## Experiment: retraining without the activation term (22 December 2026, stopped)

- **Why we tried it:** in the UCF Sports score-ablation table (stride 32, 69 windows), removing the unary and contextual scores *and* the activation term (log a) did better than removing the two scores alone (CC 0.309 vs 0.250), and removing the activation term by itself changed very little (CC +0.1%, NSS −1.1%).
- **What we did:** retrained the model on DHF1K with the activation removed from the concept scoring (no strength element in the concept tokens, equal context weights, no log a in the priority logits).
- **Result:** much worse performance from the first epoch, so the run was stopped and the model was reverted to its previous version, with the activation kept.
- **Likely reason:** without the activation, all of a patch's top-k concepts count equally, so the gate loses the information on which concepts the patch actually matches. The ablation rows that favoured removing log a had both scores already removed, a state the trained model never runs in; with the scores present, log a has little effect because the scores dominate the logits (τ = 0.1).

## Open items

- **Position input to the gate weights:** decide whether the source-weight MLP should stop receiving the position prior. At the moment the visual/position weighting can depend on where a patch is.
- **Rerun the ablations** after the next training and fine-tuning run.
- **UCF Sports, paper version with the bound:** retrain the ungated baseline under the same regimen. The `--pad-start` evaluation (every frame scored) is done (21 December 2026).
- **Push the restored bound to GitHub** (`model.py`, `train.py`, `evaluation.py`), so it cannot be lost again.
- **DADA-2000:** download the two W³DA DADA zips, match W³DA videos to the 1,962-video copy, confirm the exact test keyframe count, and decide whether to ask the DADA authors for the official subset.

## To-do (Monday, 21 December 2026): corrections on current ablations

1. **Not needed (21 December 2026): ablate DHF1K at stages 3 and 4.** The DHF1K source ablations already removed each source at stages 3 and 4, the same as UCF Sports; only the label in this log was wrong, and it is now corrected.
2. **Rerun the gate agreement survey on the fine-tuned model.** The current results (74% top-10% overlap, Spearman ρ = 0.67; see `claude/gate_agreement_results.md`) were measured on 1 December, before fine-tuning with the stage-3 bound, so they don't describe the paper model.

## To-do (Monday, 21 December 2026): remaining ablations

Items 1–4 and 6 need evaluation only; item 5 needs a training run (about 36–48 hours).

1. **Concept interventions.**
   - For each salient patch, remove its top-contributing concept and measure the drop in saliency at that patch.
   - Compare with removing a random or lowest-ranked concept.
   - A deletion curve, removing concepts in ranked order, gives one number per dataset.
   - This tests the "because" wording in the explanations.
2. **Done on UCF Sports (22 December 2026; DHF1K still to run): unary vs contextual score.** Results under "Score-term ablations".
   - Set λ = 0 to remove the contextual score, then remove the unary score instead.
   - Report CC/SIM/NSS for each.
   - This shows whether context carries real weight, which is the main answer to the circularity concern.
3. ~~**The stage-4 gate as a saliency map on its own.**~~ **Done (21 December 2026); results under Issue 1.**
   - Score the stage-4 gate directly against the ground truth (CC/SIM/NSS), next to the final map.
   - This shows how much of the prediction the explained quantity accounts for.
4. **Done on UCF Sports (22 December 2026; DHF1K still to run): remove concepts after their activation.** Results under "Score-term ablations".
   - Drop the activation term (log a) from the gate logit.
   - This tests whether matching a concept matters, or only the concept's learned saliency.
5. **Optional: train a model without the temporal bank.**
   - Removing the bank at test time only shows that the trained model doesn't rely on it; reviewers may ask why it's included at all.
   - A model trained without it shows whether the bank helps during training (for example through the temporal losses).
   - If there's no time, present temporal concepts as an explanation feature (motion-based descriptions) rather than an accuracy gain.
6. **Done on DHF1K for the old design (23 December 2026; results under Issue 3): unary vs contextual score, patch by patch** (added 22 December 2026).
   - Compare the two scores at every patch of every frame, and report how often they agree and how often they disagree.
   - Suggested measures, per frame at stage 4: the rank correlation between the two scores, and the share of each score's top-10% patches (8 of 84) that are also in the other's.
   - Where they disagree, check which score matches human gaze.
   - This shows whether the overlap in the 2 × 2 table (see "Unary × contextual score, 2 × 2") means the scores pick the same patches, or reach similar average metrics in different ways.

**Figures discussed:** `temporal_concepts_evidence.png` (spread within clusters, variance explained, speed bins, source ablation) and `direction_gap4_vs_saliency.png` (direction analysis).
