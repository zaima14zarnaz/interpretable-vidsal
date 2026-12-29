"""How far should the contextual score look? Radius 1 to 4, on the trained model, without training.

    python context_radius.py --dataset dhf1k     --checkpoint DHF1K_CHECKPOINT.pth --gpu 0
    python context_radius.py --dataset ucfsports --checkpoint UCF_CHECKPOINT.pth   --gpu 0

Needs ablations/context_report.py, and prototype_consistency.py in the same folder. Nothing in the model is changed.

"Ring r" = the patches exactly r steps away (diagonals count as one step): 8, 16, 24 and 32 patches.
"Radius r" = rings 1 to r together.

 A. Ground truth only: is what surrounds a salient patch salient too, and how far does that reach?
 B. The model's unary scores in ring r alone: does the more salient of two patches with the SAME
    prototype have the more salient surroundings? (50% = chance)
 C. What does each radius add? Patches of a frame are ranked by saliency from
        unary score + position + rings 1..r
    with one weight per ring, fitted on some videos and scored on the others (5 folds).
    This is the test that justifies a radius: a larger one is worth it only if its outer ring adds something.

What a ring holds is what the contextual score reads: activation share x (unary score - usual unary score at
that place), summed over the slots with another prototype. "Usual" comes from the other videos.
The checkpoint has learned weights only for the radius it was trained with, so the rings are weighted the same
way at every radius (one number per ring), not with the learned weights per concept.
Limit: the unary scores were trained together with the model's own radius. Only a training run per radius
removes that. Brackets are 95% intervals from resampling whole videos.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ablations"))
import context_report as cr
import prototype_consistency as pc

RADII = (1, 2, 3, 4)
STRIDE = {"dhf1k": 32, "ucfsports": 1}  # default step between scored frames
SALIENT, NOT_SALIENT = .05, .60         # top 5% and bottom 60% of a frame's patches (blurred map)
FOLDS, PAIRS = 5, 300                   # part C: folds of videos, random pairs per frame used for fitting


class Recorder(cr.Recorder):
    """Also keeps all concept slots of every patch, because every slot counts as surroundings."""

    def record(self, stage, source, strength, result, modality, concept_out):
        if source not in self.sources:
            return
        super().record(stage, source, strength, result, modality, concept_out)
        H, W = modality["activations"].shape[-2:]
        ids = pc.prototype_ids(concept_out, source, H, W)[:, -1].permute(0, 3, 1, 2)
        B, K = ids.shape[:2]
        flat = lambda x: x.detach().float().cpu().reshape(B, K, H * W).transpose(1, 2)
        fired = (flat(modality["activations"][:, -1]) * flat(result["concept_validity"][:, -1].permute(0, 3, 1, 2))).clamp_min(0)
        s = self.store[stage, source]
        s["slot proto"].append(ids.cpu().reshape(B, K, H * W).transpose(1, 2).numpy().astype(np.int32))
        s["slot share"].append((fired / fired.sum(-1, keepdim=True).clamp_min(1e-12)).numpy())
        s["slot unary"].append(flat(result["unary_scores"][:, -1]).numpy())


def ring_steps(r):
    return [(y, x) for y in range(-r, r + 1) for x in range(-r, r + 1) if max(abs(y), abs(x)) == r]


def neighbours(H, W, step, device):
    """(patches that have a neighbour at this step, those neighbours)"""
    y, x = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device), indexing="ij")
    ny, nx = y + step[0], x + step[1]
    ok = (ny >= 0) & (ny < H) & (nx >= 0) & (nx < W)
    return (y * W + x)[ok], (ny * W + nx)[ok]


def ring_mean(x, grid, r):
    """Mean of x [F, P] over the existing patches of ring r around every patch (nan if there are none)."""
    total, count = torch.zeros_like(x), torch.zeros_like(x[0])
    for step in ring_steps(r):
        here, there = neighbours(*grid, step, x.device)
        total[:, here] += x[:, there]
        count[here] += 1
    return torch.where(count > 0, total / count.clamp_min(1), torch.full_like(total, float("nan")))


def ring_scores(proto, ids, surprise, grid):
    """[F, P, len(RADII)]: what ring r holds for the prototype of every patch, own prototype left out."""
    out = torch.zeros(*proto.shape, len(RADII), device=surprise.device)
    for i, r in enumerate(RADII):
        for step in ring_steps(r):
            here, there = neighbours(*grid, step, surprise.device)
            out[:, here, i] += (surprise[:, there] * (ids[:, there] != proto[:, here, None])).sum(-1)
    return out


def other_videos_mean(top, low, code):
    """For every frame, sum(top) / sum(low) per place over the frames of all OTHER videos."""
    V = int(code.max()) + 1
    per = [torch.zeros(V, x.shape[1], dtype=torch.float64, device=x.device).index_add_(0, code, x.double()) for x in (top, low)]
    t, l = (x.sum(0, keepdim=True) - x for x in per)
    return torch.where(l > 1e-9, t / l.clamp_min(1e-9), torch.zeros_like(t))[code].float()


def fit(features, target, seed=0):
    """One weight per feature [F, P, n]: of two patches in a frame, the more salient one should score higher."""
    N, P, n = features.shape
    g = torch.Generator().manual_seed(seed)
    a, b = (torch.randint(P, (N, PAIRS), generator=g).to(features.device) for _ in range(2))
    take = lambda x, i: x.gather(1, i[..., None].expand(-1, -1, x.shape[-1]))
    gap = (take(target[..., None], a) - take(target[..., None], b))[..., 0].double()
    x = (take(features, a) - take(features, b)).double() * gap.sign()[..., None]
    x, weight = x.reshape(-1, n), gap.abs().reshape(-1)
    weight = weight / weight.sum()
    w = torch.zeros(n, dtype=torch.float64, device=x.device, requires_grad=True)
    optimiser = torch.optim.LBFGS([w], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        optimiser.zero_grad()
        loss = (weight * F.softplus(-(x @ w))).sum() + 1e-6 * (w * w).sum()
        loss.backward()
        return loss

    with torch.enable_grad():
        optimiser.step(closure)
    return w.detach()


def analyse(recorder, key, device, trained_radius):
    s, (stage, source) = recorder.store[key], key
    d = {k: torch.as_tensor(np.concatenate(s[k]), device=device)
         for k in ("proto", "activation", "unary", "context", *cr.TARGETS, "slot proto", "slot share", "slot unary")}
    usable = (d["blurred map"].amax(1) > 0) & (d["fixations"].amax(1) > 0)
    d = {k: v[usable] for k, v in d.items()}
    d["proto"] = d["proto"].long()
    code = np.unique(np.array(s["video"])[usable.cpu().numpy()], return_inverse=True)[1]
    d["code"], d["grid"] = torch.as_tensor(code, device=device), s["grid"]
    H, W = grid = s["grid"]
    v = cr.Videos(code)
    if v.V < FOLDS:
        raise RuntimeError(f"Part C needs at least {FOLDS} videos with ground truth, found {v.V}.")
    P, N = H * W, len(code)
    lines, out = [], {"frames": N, "videos": v.V, "grid": [H, W], "trained_radius": trained_radius}
    say = lines.append
    say(f"{'=' * 118}\n{stage}, {source} concepts | {H} x {W} patches | {N} frames, {v.V} videos | "
        f"radius the model was trained with: {trained_radius or 'none (another kind of contextual score)'}")
    say("   Reach of each radius (share of the frame's width / height): " +
        ", ".join(f"{r}: {100 * r / W:.0f}% / {100 * r / H:.0f}%" for r in RADII))
    show = lambda m, c, f="{:.1f}% [{:.1f}, {:.1f}]": f.format(m, *c)
    points = lambda m, c: show(m, c, "{:+.2f} [{:+.2f}, {:+.2f}]")

    # A
    truth = {t: torch.expm1(d[t]) for t in cr.TARGETS}  # 1 = the frame's average
    order = d["blurred map"].argsort(dim=1, descending=True, stable=True).argsort(dim=1, stable=True)
    groups = {"salient": (order < max(1, round(SALIENT * P))).float(),
              "not salient": (order >= P - round(NOT_SALIENT * P)).float()}
    ones = torch.ones(N, P, device=device)
    say(f"\nA. ARE THE SURROUNDINGS OF A SALIENT PATCH SALIENT?   Ground truth only; 1 = average of the frame")
    say(f"   salient: the top {100 * SALIENT:.0f}% of a frame's patches; not salient: the bottom {100 * NOT_SALIENT:.0f}%.")
    say("   expected: mean saliency of the same places in other videos, so above it = more than centre bias.")
    say(f"   {'ground truth':<14}{'ring':<6}{'around salient patches':<27}{'expected there':<27}{'around not salient':<27}"
        "ring patches above average (salient)")
    out["A"] = {}

    def group_mean(x, group):
        ok = torch.isfinite(x)
        top, low = (torch.nan_to_num(x) * group).sum(1).cpu().numpy(), (ok * group).sum(1).cpu().numpy()
        return v.mean(cr.ratio(top, low), low)

    for t in cr.TARGETS:
        usual = other_videos_mean(truth[t], ones, d["code"])
        for r in RADII:
            around = ring_mean(truth[t], grid, r)
            row = {"around salient": group_mean(around, groups["salient"]),
                   "expected": group_mean(ring_mean(usual, grid, r), groups["salient"]),
                   "around not salient": group_mean(around, groups["not salient"]),
                   "share above average": group_mean(ring_mean((truth[t] > 1).float(), grid, r), groups["salient"])}
            out["A"][f"{t} | ring {r}"] = row
            m, c = row["share above average"]
            cells = "".join(f"{show(*row[k], '{:.2f} [{:.2f}, {:.2f}]'):<27}" for k in ("around salient", "expected", "around not salient"))
            say(f"   {t:<14}{r:<6}{cells}{show(100 * m, [100 * z for z in c])}")

    # What the rings hold, as the contextual score reads it.
    share, unary = d["slot share"], d["slot unary"]
    typical = other_videos_mean((share * unary).sum(-1), share.sum(-1), d["code"])
    surprise = share * (unary - typical[..., None])
    rings = torch.cat([ring_scores(d["proto"][f], d["slot proto"][f], surprise[f], grid) for f in torch.arange(N, device=device).split(256)])

    # B
    a = d["activation"]
    centre = lambda x: x - (a * x).sum(1, keepdim=True) / a.sum(1, keepdim=True).clamp_min(1e-12)
    say("\nB. DO THE UNARY SCORES OF ONE RING ALONE POINT THE RIGHT WAY?   Same prototype, two patches (50% = chance)")
    say(f"   {'':<30}{'same frame':<48}other video, same place")
    say(f"   {'':<30}{'blurred map':<24}{'fixations':<24}{'blurred map':<24}fixations")
    out["B"] = {}
    rows = {f"ring {r}": rings[..., i] for i, r in enumerate(RADII)}
    if float(centre(d["context"]).std()) > 1e-9:
        rows["the model's contextual score"] = d["context"]
    for name, y in rows.items():
        result = {t: cr.summarise(cr.same_prototype(d, centre(y), t, cr.NEAR[stage]), v.times) for t in cr.TARGETS}
        out["B"][name] = {t: {q: {z: x[z] for z in ("percent", "interval")} for q, x in y.items()} for t, y in result.items()}
        say(f"   {name:<30}" + "".join(f"{show(result[t][q]['percent'], result[t][q]['interval']):<24}"
                                        for q in ("same frame", "other video, same place") for t in cr.TARGETS))

    # C
    fold = torch.as_tensor(np.random.default_rng(0).permutation(v.V)[code] % FOLDS, device=device)
    scores, weights = {r: torch.zeros(N, P, device=device) for r in (0, *RADII)}, {r: [] for r in (0, *RADII)}
    for k in range(FOLDS):
        train, test = fold != k, fold == k
        place = d["blurred map"][train].mean(0).expand(N, P)
        features = torch.stack([d["unary"], place, *rings.unbind(-1)], -1)
        size = features[train].std((0, 1)).clamp_min(1e-9)
        features = features / size
        for r in scores:
            use = [0, 1] + [2 + i for i, q in enumerate(RADII) if q <= r]
            w = fit(features[train][..., use], d["blurred map"][train])
            scores[r][test] = (features[test][..., use].double() @ w).float()
            weights[r].append(w.cpu().numpy())
    say("\nC. WHAT DOES EACH RADIUS ADD?   Ranking all patches of a frame on videos not used for fitting, in points")
    tables = {t: {r: cr.ranking(d, y, t) for r, y in scores.items()} for t in cr.TARGETS}
    value = lambda t, r: 100 * cr.ratio(tables[t][r][0].sum(), tables[t][r][1].sum())
    draws = lambda t, r: 100 * cr.ratio(v.times @ tables[t][r][0], v.times @ tables[t][r][1])
    say("   Without surroundings (unary + position): " + ", ".join(f"{t} {value(t, 0):.1f}%" for t in cr.TARGETS))
    say(f"   {'radius':<9}{'gain over no surroundings':<54}what the outermost ring adds to the smaller radius")
    say(f"   {'':<9}" + "".join(f"{t:<27}" for t in cr.TARGETS) * 2)
    out["C"] = {"without surroundings": {t: value(t, 0) for t in cr.TARGETS}}
    gain = lambda t, r, q: (value(t, r) - value(t, q), cr.interval(draws(t, r) - draws(t, q)))
    for r in RADII:
        row = {"gain": {t: gain(t, r, 0) for t in cr.TARGETS}, "added by the outermost ring": {t: gain(t, r, r - 1) for t in cr.TARGETS},
               "ring weights": np.mean(weights[r], 0)[2:].tolist()}
        out["C"][f"radius {r}"] = row
        say(f"   {r:<9}" + "".join(f"{points(*x[t]):<27}" for x in (row["gain"], row["added by the outermost ring"]) for t in cr.TARGETS))
    say("   Fitted weight of rings 1 to 4 (radius 4, per standard deviation of the ring; negative = salient surroundings lower the score): "
        + ", ".join(f"{x:+.2f}" for x in out["C"]["radius 4"]["ring weights"]))

    # Summary on fixations
    total = max(value("fixations", r) - value("fixations", 0) for r in RADII)
    say("")
    if gain("fixations", 1, 0)[1][0] <= 0:
        say("   -> Radius 1 does not clearly help beyond unary score and position (fixations).")
    elif total > 0:
        say("   -> Share of the best radius's gain that each radius reaches (fixations): " +
            ", ".join(f"{r}: {100 * (value('fixations', r) - value('fixations', 0)) / total:.0f}%" for r in RADII))
    for r in RADII[1:]:
        m, c = gain("fixations", r, r - 1)
        say(f"   -> Radius {r} instead of {r - 1}: " + ((f"better, by {m:.2f} points" + (" (under 5% of the best radius's gain)." if m < .05 * total else ".")) if c[0] > 0 else f"worse, by {-m:.2f} points." if c[1] < 0 else
            f"no clear difference; at most {c[1]:.2f} points better."))
    return out, "\n".join(lines)


def main():
    import evaluation as ev
    from metrics import prepare_target_last_map
    from model.model import _unwrap_model

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=ev.train_cfg.SUPPORTED_DATASETS, default="dhf1k")
    p.add_argument("--bank-source", choices=ev.train_cfg.BANK_SOURCES, default="dataset")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--stride", type=int, default=None, help="Default: 32 for dhf1k, 1 for ucfsports.")
    p.add_argument("--max-frames", type=int, default=2000, help="At most this many frames, spread evenly over all videos (0 = all).")
    p.add_argument("--temporal", action="store_true", help="Also test the temporal concepts.")
    p.add_argument("--gpu", type=int, default=0, help="For the statistics.")
    p.add_argument("--output", default=None)
    args = p.parse_args()
    stride = args.stride or STRIDE.get(args.dataset, 32)
    ev.configure_dataset(args.dataset, args.bank_source)
    out_dir = args.output or os.path.join("evaluation_outputs", "context_radius", args.dataset)
    os.makedirs(out_dir, exist_ok=True)
    ev.OUTPUT_DIR = out_dir
    ev.CHECKPOINT_DECODER_KEYS.setdefault("context_mode", "raw")  # older evaluation.py files do not read it
    recorder, radius = Recorder(prepare_target_last_map), {}
    recorder.sources = ("visual", "temporal") if args.temporal else ("visual",)
    dataset_class, build_model, build_loader = ev.DatasetLoader, ev.build_model, ev.build_val_loader

    def recorded_model(*a, **k):
        model = _unwrap_model(build_model(*a, **k))
        for stage in pc.STAGES:
            block = model.saliency_prediction.fusion_blocks[stage]
            if getattr(block, "context_mode", None) == "neighborhood":
                radius[stage] = int(block.neighborhood_radius)
            pc.attach(block, stage, recorder)
        return model

    def recorded_loader(*a, **k):
        loader, dataset = build_loader(*a, **k)
        return pc.RecordingLoader(loader, recorder), dataset

    def fewer_frames(*a, **k):
        dataset = dataset_class(*a, **{**k, "stride": stride})
        n = len(dataset.windows)
        if 0 < args.max_frames < n:
            dataset.windows = [dataset.windows[i] for i in np.linspace(0, n - 1, args.max_frames).round().astype(int)]
        print(f"Frames: {len(dataset.windows)} of {n}", flush=True)
        return dataset

    ev.DatasetLoader = fewer_frames
    ev.build_model, ev.build_val_loader = recorded_model, recorded_loader
    results = ev.evaluate_checkpoint(args.checkpoint, bank_source_arg=args.bank_source)
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    mode = results["decoder_config"].get("context_mode")
    texts = [f"CONTEXT RADIUS | {args.checkpoint}, epoch {results['checkpoint_epoch']} | context_mode = {mode} | "
             f"{args.dataset}, stride {stride}"]
    if mode != "neighborhood":
        texts.append("NOTE: this checkpoint does not use the surroundings-based contextual score. A to C still test its unary "
                     "scores, but not the final design.")
    saved = {}
    for key in sorted(recorder.store, reverse=True):
        print(f"Statistics: {' '.join(key)} ...", flush=True)
        saved[" ".join(key)], text = analyse(recorder, key, device, radius.get(key[0]))
        texts.append(text)
    report = "\n\n".join(texts)
    print("\n\n" + report)
    with open(os.path.join(out_dir, "context_radius.txt"), "w", encoding="utf-8") as f:
        f.write(report + "\n")
    with open(os.path.join(out_dir, "context_radius.json"), "w", encoding="utf-8") as f:
        json.dump({"checkpoint": args.checkpoint, "epoch": results["checkpoint_epoch"], "context_mode": mode, "dataset": args.dataset,
                   "stride": stride, "sets": saved}, f, indent=2, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))
    print(f"\nSaved: {out_dir}/context_radius.txt and .json")


if __name__ == "__main__":
    main()
