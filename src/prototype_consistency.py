"""Is a concept's score a fixed property of the concept, whatever the scene?

    python prototype_consistency.py --dataset dhf1k --checkpoint OLD_CHECKPOINT.pth --stride 32

Runs the normal evaluation and, at stages 3 and 4, collects for every activated concept of
every patch: its prototype id, unary score, lambda * contextual score, and the patch's
ground-truth saliency (divided by the frame mean). Nothing in the model is changed.
Works with model.py versions before and after context_mode.

Model fitted to each quantity y:   y = f(prototype) + offset(frame) + rest
The offset is needed because the softmax ignores a constant added to a whole frame, and
because a fixed score per prototype, compared with the frame's other concepts, gives
f(prototype) - average f in the frame: the same prototype then gets different raw values.

Columns (all weighted by activation):
    raw_std        std of y within one prototype, no frame offset (inflated, see above)
    within_std     the same after removing the frame offset: what the scene changes
    total_std      std of y within a frame, over all prototypes
    within/total   0 = fixed score per prototype, 1 = the prototype says nothing
    explained      share of the within-frame variance predicted by f(prototype) on HELD-OUT
                   videos (5 folds). 1 = fixed score per prototype, 0 = no help. Use this
                   one: a prototype seen in one video only looks stable for free.
And the unary/contextual correlation within a frame, before and after removing each
prototype's fixed part. High before and low after = fixed prototype scores caused it.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

STAGES = ("stage4", "stage3")
NAMES = ("unary", "context", "gt_saliency")


def centre(y, w, group, n):
    """Remove the weighted mean of every group."""
    total = np.bincount(group, w, n)
    mean = np.bincount(group, w * y, n) / np.maximum(total, 1e-12)
    return y - mean[group]


def fit(y, w, frame, proto, n_frames, n_protos, iterations=500, tol=1e-6):
    """f(prototype) of the weighted fit y = f(prototype) + offset(frame)."""
    f = np.zeros(n_protos)
    total = np.maximum(np.bincount(proto, w, n_protos), 1e-12)
    scale = np.sqrt(np.average(centre(y, w, frame, n_frames) ** 2, weights=w)) + 1e-12
    for _ in range(iterations):
        step = np.bincount(proto, w * centre(y - f[proto], w, frame, n_frames), n_protos) / total
        f += step
        if np.abs(step).max() < tol * scale:
            break
    return f


def wstd(y, w):
    return float(np.sqrt(np.average((y - np.average(y, weights=w)) ** 2, weights=w)))


def wcorr(a, b, w):
    a, b = a - np.average(a, weights=w), b - np.average(b, weights=w)
    d = np.sqrt((w * a * a).sum() * (w * b * b).sum())
    return float((w * a * b).sum() / d) if d > 1e-15 else float("nan")


def explained_heldout(y, w, frame, proto, video, nf, np_, folds=5):
    videos = np.random.default_rng(0).permutation(video.max() + 1)
    fold_of = np.empty(len(videos), int)
    fold_of[videos] = np.arange(len(videos)) % folds
    fold, rest, total = fold_of[video], 0.0, 0.0
    for k in range(min(folds, len(videos))):
        train, test = fold != k, fold == k
        if not train.any() or not test.any():
            continue
        f = fit(y[train], w[train], frame[train], proto[train], nf, np_)
        test &= np.isin(proto, np.unique(proto[train]))
        yt, wt, ft = y[test], w[test], frame[test]
        rest += (wt * centre(yt - f[proto[test]], wt, ft, nf) ** 2).sum()
        total += (wt * centre(yt, wt, ft, nf) ** 2).sum()
    return float(1 - rest / total) if total > 0 else float("nan")


def analyse(data):
    """data: dict of flat arrays frame, video, proto, weight, unary, context, gt_saliency."""
    keep = data["weight"] > 1e-8
    d = {k: np.asarray(v)[keep] for k, v in data.items()}
    frame, video, proto = (np.unique(d[k], return_inverse=True)[1] for k in ("frame", "video", "proto"))
    ids = np.unique(d["proto"])
    w, nf, np_ = d["weight"].astype(float), frame.max() + 1, len(ids)
    out, rest, centred, per = {}, {}, {}, {}
    mass = np.bincount(proto, w, np_)
    for name in NAMES:
        y = d[name].astype(float)
        f = fit(y, w, frame, proto, nf, np_)
        centred[name] = centre(y, w, frame, nf)
        rest[name] = centre(y - f[proto], w, frame, nf)
        total, within = wstd(centred[name], w), wstd(rest[name], w)
        out[name] = {
            "raw_std": wstd(centre(y, w, proto, np_), w), "within_std": within,
            "total_std": total, "within/total": within / total if total > 0 else float("nan"),
            "explained": explained_heldout(y, w, frame, proto, video, nf, np_),
        }
        per[f"{name}_fixed"] = f - np.average(f, weights=mass)
        per[f"{name}_within_std"] = np.sqrt(np.bincount(proto, w * rest[name] ** 2, np_) / mass)
    corr = {"before": wcorr(centred["unary"], centred["context"], w),
            # Undefined (nan) when a score has almost nothing left after the removal.
            "after": (wcorr(rest["unary"], rest["context"], w)
                      if min(out[n]["within/total"] for n in ("unary", "context")) > 0.01
                      else float("nan")),
            "fixed_parts": wcorr(per["unary_fixed"], per["context_fixed"], mass)}
    seen = np.unique(np.stack([proto, video]), axis=1)[0]
    table = [{"prototype": int(ids[j]), "videos": int((seen == j).sum()), "weight": float(mass[j]),
              **{k: float(v[j]) for k, v in per.items()}} for j in range(np_)]
    return out, corr, table


class Recorder:
    def __init__(self, target_last_map):
        self.store, self.frames, self.target = defaultdict(lambda: defaultdict(list)), 0, target_last_map

    def set_batch(self, batch):
        if len(batch) < 7 or not batch[6]:
            raise RuntimeError("The loader returned no sample metadata (video ids).")
        self.videos = [str(m["video_id"]) for m in batch[6]]
        gt = self.target(batch[2]).detach().float().cpu()
        self.gt = gt.reshape(len(self.videos), 1, *gt.shape[-2:])
        self.base, self.frames = self.frames, self.frames + len(self.videos)

    def record(self, stage, source, strength, result, modality, concept_out):
        H, W = modality["activations"].shape[-2:]
        ids = prototype_ids(concept_out, source, H, W)[:, -1].permute(0, 3, 1, 2)  # [B, K, H, W]
        if ids.shape != modality["activations"][:, -1].shape:
            raise RuntimeError(f"{stage} {source}: prototype ids {tuple(ids.shape)} do not match "
                               f"activations {tuple(modality['activations'][:, -1].shape)}.")
        B, K, H, W = ids.shape
        valid = result["concept_validity"][:, -1].permute(0, 3, 1, 2)
        gt = F.adaptive_avg_pool2d(self.gt, (H, W))
        gt = gt / gt.mean((-2, -1), keepdim=True).clamp_min(1e-12)
        fill = lambda x: np.repeat(np.asarray(x), K * H * W)
        flat = lambda x: x.detach().float().cpu().numpy().reshape(-1)
        s = self.store[(stage, source)]
        s["frame"].append(fill(np.arange(B) + self.base))
        s["video"].append(fill(self.videos))
        s["proto"].append(ids.reshape(-1).cpu().numpy())
        s["weight"].append(flat(modality["activations"][:, -1]) * flat(valid))
        s["unary"].append(flat(result["unary_scores"][:, -1]))
        s["context"].append(strength * flat(result["pairwise_context"][:, -1]))
        s["gt_saliency"].append(flat(gt.expand(B, K, H, W)))


def prototype_ids(concept_out, source, H, W):
    """[B, T, H, W, K] bank index of every concept slot, as the decoder uses them."""
    if source == "visual":
        return concept_out["active_visual_prototype_indices"]
    ids = concept_out["temporal_out"]["active_temporal_prototype_indices"]
    # Stage 3 reuses the stage-4 temporal cells (same indexing as DecoderBlock).
    h, w = ids.shape[2:4]
    rows = torch.arange(H, device=ids.device) * h // H
    cols = torch.arange(W, device=ids.device) * w // W
    return ids.index_select(2, rows).index_select(3, cols)


def attach(block, stage, recorder):
    current = {}
    block.register_forward_pre_hook(
        lambda module, args, kwargs: current.update(concept_out=kwargs["concept_out"]), with_kwargs=True)
    original = block._prioritize_concept_patch_activations

    def recorded(modality_outs, source=None, include_position=True):
        result = original(modality_outs, source=source, include_position=include_position)
        recorder.record(stage, source, float(block.pairwise_strength.detach()), result, modality_outs[0],
                        current["concept_out"])
        return result

    block._prioritize_concept_patch_activations = recorded


class RecordingLoader:
    def __init__(self, loader, recorder):
        self.loader, self.recorder = loader, recorder

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        for batch in self.loader:
            self.recorder.set_batch(batch)
            yield batch


def report(recorder, out_dir, info):
    os.makedirs(out_dir, exist_ok=True)
    columns = ("raw_std", "within_std", "total_std", "within/total", "explained")
    lines = ["| Stage | Source | Quantity | " + " | ".join(columns) + " |", "|" + "---|" * 8]
    corr_lines = ["| Stage | Source | Correlation before | after removing prototype scores | "
                  "between the fixed prototype scores |", "|" + "---|" * 5]
    summary = {}
    for (stage, source), store in recorder.store.items():
        out, corr, table = analyse({k: np.concatenate(v) for k, v in store.items()})
        summary[f"{stage}/{source}"] = {"scores": out, "unary_context_correlation": corr}
        lines += [f"| {stage} | {source} | {n} | " + " | ".join(f"{out[n][c]:.3g}" for c in columns) + " |"
                  for n in NAMES]
        corr_lines.append(f"| {stage} | {source} | {corr['before']:.3f} | {corr['after']:.3f} | {corr['fixed_parts']:.3f} |")
        with open(os.path.join(out_dir, f"prototypes_{stage}_{source}.csv"), "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(sorted(table, key=lambda r: -r["weight"]))
    text = "\n".join(lines + [""] + corr_lines) + "\n"
    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write(text)
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({**info, "summary": summary}, f, indent=2)
    return text


def main():
    import evaluation as ev
    from metrics import prepare_target_last_map
    from model.model import _unwrap_model

    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--dataset", choices=ev.train_cfg.SUPPORTED_DATASETS, default="dhf1k")
    p.add_argument("--bank-source", choices=ev.train_cfg.BANK_SOURCES, default="dataset")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--stride", type=int, default=32)
    p.add_argument("--output", default=None)
    args = p.parse_args()
    ev.configure_dataset(args.dataset, args.bank_source)
    out_dir = args.output or os.path.join("evaluation_outputs", "prototype_consistency", args.dataset)
    ev.OUTPUT_DIR = out_dir
    recorder = Recorder(prepare_target_last_map)
    dataset_class, build_model, build_loader = ev.DatasetLoader, ev.build_model, ev.build_val_loader

    def recorded_model(*a, **k):
        model = build_model(*a, **k)
        for stage in STAGES:
            attach(_unwrap_model(model).saliency_prediction.fusion_blocks[stage], stage, recorder)
        return model

    def recorded_loader(*a, **k):
        loader, dataset = build_loader(*a, **k)
        return RecordingLoader(loader, recorder), dataset

    ev.DatasetLoader = lambda *a, **k: dataset_class(*a, **{**k, "stride": args.stride})
    ev.build_model, ev.build_val_loader = recorded_model, recorded_loader
    results = ev.evaluate_checkpoint(args.checkpoint, bank_source_arg=args.bank_source)
    print("\n" + report(recorder, out_dir, {
        "checkpoint": args.checkpoint, "checkpoint_epoch": results["checkpoint_epoch"],
        "context_mode": results["decoder_config"].get("context_mode"),
        "stride": args.stride, "metrics": results["metrics"]}))
    print(f"Saved: {out_dir}/summary.md, summary.json, prototypes_<stage>_<source>.csv")


if __name__ == "__main__":
    main()
