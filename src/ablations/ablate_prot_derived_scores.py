"""All questions about the contextual score, answered in one run.

    python ablations/context_report.py --dataset dhf1k --checkpoint CHECKPOINT.pth --stride 32 --gpu 0

Uses evaluation.py and prototype_consistency.py from src/, the folder above this one. Nothing in the model is changed.

 1. Is the contextual score a copy of the unary score?
 2. Is the unary score stable for the same prototype across frames?            (small std = good)
 3. Does the contextual score change for the same prototype?                    (large std = good)
 4. a) Does it point the right way?   b) Does it help?         (blurred maps AND raw fixation points)
 5. Raise or lower the unary scores around a patch: does its contextual score follow?
 6. Blur the video around a patch: does its contextual score follow?
 7. What reviewers may ask:
    a) Is it only centre bias?             b) Is it only blur in the ground truth?
    c) Is it only smoothing?               d) Do concepts react differently?
    e) Does it use THIS scene?             f) Does the whole model need it?

5, 6, 7c and 7d need context_mode="neighborhood"; the rest works for every mode. Question 6 runs the
model again on blurred videos (--blur-frames, default 200; 0 skips it). Question 7f evaluates the
model twice more with a score removed (--skip-ablation skips it).
Brackets are 95% intervals from resampling whole videos. The limits behind PASS / FAIL are judgement
calls, listed in LIMITS below; report the numbers, not the verdicts.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)  # evaluation.py, train.py, metrics.py, model/ ...

import prototype_consistency as pc

TARGETS = ("blurred map", "fixations")
NEAR = {"stage4": 1, "stage3": 2}  # patches; also how far the surroundings reach
MAX_PATCHES, DRAWS = 2000, 2000
SHIFTS = (-2.0, -1.0, -0.5, 0.5, 1.0, 2.0)  # question 5, in standard deviations of the unary score
LIMITS = {
    "copy: correlation below": 0.7,
    "stable unary: std across frames / std between prototypes below": 0.05,
    "changing context: share fixed per prototype below": 0.5,
    "not centre bias: share explained by position below": 0.25,
    "not even ring: direction share of the weight maps above": 0.25,
}


# ---------------------------------------------------------------- recording
class Recorder:
    """Keeps every patch's strongest concept slot, both ground truths, and what surrounds the patch."""

    def __init__(self, last_map):
        self.last_map, self.frames, self.paused = last_map, 0, False
        self.store, self.terms, self.maps_of = defaultdict(lambda: defaultdict(list)), {}, {}

    def set_batch(self, batch):
        if len(batch) < 7 or not batch[6]:
            raise RuntimeError("The loader returned no sample metadata (video ids).")
        if not torch.is_tensor(batch[3]):
            raise RuntimeError("The loader returned no fixation maps.")
        self.videos = [str(m["video_id"]) for m in batch[6]]
        B = len(self.videos)
        last = [self.last_map(x).detach().float().cpu() for x in (batch[2], batch[3])]
        self.maps = {"blurred map": last[0].reshape(B, 1, *last[0].shape[-2:]),
                     "fixations": (last[1].reshape(B, 1, *last[1].shape[-2:]) > 0).float()}
        self.base, self.frames = self.frames, self.frames + B

    def watch(self, block, stage):
        """Also keep the parts of a neighbourhood score."""
        if not hasattr(block, "_neighborhood_scores"):
            return
        original = block._neighborhood_scores

        def watched(bank, ids, activations, valid, source, spatial_hw, slots):
            out = original(bank, ids, activations, valid, source, spatial_hw, slots)
            self.terms[stage, source] = (block, out[3], out[0].detach())
            return out

        block._neighborhood_scores = watched

    def record(self, stage, source, strength, result, modality, concept_out):
        if self.paused:
            return
        H, W = modality["activations"].shape[-2:]
        ids = pc.prototype_ids(concept_out, source, H, W)[:, -1].permute(0, 3, 1, 2)
        B, K = ids.shape[:2]
        valid = result["concept_validity"][:, -1].permute(0, 3, 1, 2)
        flat = lambda x: x.detach().float().cpu().reshape(B, K, H * W)
        activation = flat(modality["activations"][:, -1]) * flat(valid)
        best, slot = activation.max(1, keepdim=True)
        pick = lambda x: x.gather(1, slot)[:, 0].numpy()
        s = self.store[stage, source]
        s["proto"].append(pick(ids.cpu().reshape(B, K, H * W)))
        s["activation"].append(best[:, 0].numpy())
        s["unary"].append(pick(flat(result["unary_scores"][:, -1])))
        s["context"].append(strength * pick(flat(result["pairwise_context"][:, -1])))
        for name, full in self.maps.items():
            cells = F.adaptive_avg_pool2d(full, (H, W))
            cells = cells / cells.mean((-2, -1), keepdim=True).clamp_min(1e-12)
            s[name].append(torch.log1p(cells).reshape(B, H * W).numpy())
        s["video"] += self.videos
        s["frame"] += range(self.base, self.base + B)
        s["grid"] = (H, W)
        if (stage, source) in self.terms:
            block, terms, _ = self.terms[stage, source]
            T = terms["prototype_ids"].shape[0] // B
            last = lambda x: x.reshape(B, T, *x.shape[1:])[:, -1]
            pid, act = last(terms["prototype_ids"]), last(terms["activations"])
            weight = terms["weight_maps"].detach()
            share = act / act.sum(-1, keepdim=True).clamp_min(1e-12)
            around, inside = block._surrounding_patches(H, W, pid.device)
            other = pid[:, around][:, :, None] != pid[..., None, None]
            mass = ((share[:, around] * inside[None, :, :, None])[:, :, None] * other).sum(-1)
            # Change of every slot's contextual score if all unary scores around rise by 1.
            per_unit = (weight[pid] * mass).sum(-1) * (act > 0)
            s["per_unit"].append(per_unit.cpu().numpy())
            s["priority"].append(result["concept_priorities"][:, -1].detach().float().cpu()
                                 .reshape(B, K, H * W).transpose(1, 2).numpy())
            k = slot[:, 0, :, None]
            plain = last(terms["surroundings"]).detach().cpu().sum(-1) / \
                mass.cpu().sum(-1).clamp_min(1e-6)  # average, without the learned weights
            s["plain"].append(plain.gather(2, k)[..., 0].numpy())
            s["best_per_unit"].append(per_unit.cpu().gather(2, k)[..., 0].numpy())
            self.maps_of[stage, source] = weight.cpu().numpy()


class BlurTest:
    """Question 6: after a normal forward pass, runs the model again with blurred surroundings."""

    KINDS = ("salient surroundings", "random patch")

    def __init__(self, recorder, frames, total, seed=0):
        self.recorder, self.left, self.rows = recorder, frames, []
        self.every = max(1.0, total / max(1, frames))  # spread over the whole validation set
        self.next, self.seen, self.rng = 0.0, 0, np.random.default_rng(seed)

    def attach(self, model):
        model.register_forward_hook(self.hook, with_kwargs=True)

    def state(self, B):
        """Unary, contextual score and surroundings of every slot, stage 4 visual, last frame."""
        _, terms, unary = self.recorder.terms["stage4", "visual"]
        T = terms["prototype_ids"].shape[0] // B
        last = lambda x: x.detach().float().reshape(B, T, *x.shape[1:])[:, -1]
        act = last(terms["activations"])
        slot = act.argmax(-1, keepdim=True)
        take = lambda x: x.gather(-1, slot)[..., 0].cpu().numpy()
        around = last(terms["surroundings"]).sum(-1)
        return {"proto": take(terms["prototype_ids"].reshape(B, T, *terms["prototype_ids"].shape[1:])[:, -1]),
                "context": take(last(terms["context"])), "around": take(around),
                "unary": take(unary.float().reshape(B, T, *act.shape[1:])[:, -1])}

    @staticmethod
    def blurred(video):
        """The whole window with a strong blur (standard deviation: half a patch)."""
        x = video.reshape(-1, 1, *video.shape[-2:]).float()
        with torch.autocast(device_type=x.device.type, enabled=False):
            out = BlurTest._smooth(x, video.shape[-1] / 24).reshape(video.shape)
        return out if video.is_floating_point() else out.round().clamp(0, 255).to(video.dtype)

    @staticmethod
    def _smooth(x, sigma):
        r = int(3 * sigma)
        line = torch.exp(-torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) ** 2 / (2 * sigma ** 2))
        line = line / line.sum()
        out = []
        for part in x.split(64):  # enough for one frame or more at a time
            part = F.conv2d(F.pad(part, (r, r, 0, 0), mode="replicate"), line.view(1, 1, 1, -1))
            out.append(F.conv2d(F.pad(part, (0, 0, r, r), mode="replicate"), line.view(1, 1, -1, 1)))
        return torch.cat(out)

    @staticmethod
    def ring(centre, W, H, h, w, device):
        """The 8 patches around a patch as a pixel mask; the patch itself stays sharp."""
        y, x = centre // W, centre % W
        edge = lambda i, n, size: round(i * size / n)
        m = torch.zeros(h, w, dtype=torch.bool, device=device)
        m[edge(max(0, y - 1), H, h): edge(min(H, y + 2), H, h), edge(max(0, x - 1), W, w): edge(min(W, x + 2), W, w)] = True
        m[edge(y, H, h): edge(y + 1, H, h), edge(x, W, w): edge(x + 1, W, w)] = False
        return m

    def hook(self, model, args, kwargs, output):
        rec = self.recorder
        if rec.paused or self.left <= 0 or ("stage4", "visual") not in rec.terms:
            return
        video = args[0] if args else kwargs["x"]
        B, start = len(video), self.seen
        self.seen += B
        if self.seen <= self.next:
            return
        self.next += self.every * B
        self.left -= B
        H, W = rec.terms["stage4", "visual"][1]["spatial_hw"]
        before = self.state(B)
        inner = np.array([y * W + x for y in range(1, H - 1) for x in range(1, W - 1)])
        far_of = lambda c: self.rng.choice([q for q in inner if max(abs(q // W - c // W), abs(q % W - c % W)) >= 4])
        targets = {"salient surroundings": np.array([inner[np.argmax(before["around"][b][inner])] for b in range(B)]),
                   "random patch": self.rng.choice(inner, B)}
        soft = self.blurred(video)
        kwargs = {**kwargs, "saliency_maps": None}
        rec.paused = True
        try:
            for kind, target in targets.items():
                far = np.array([far_of(c) for c in target])
                for where, centre in (("around it", target), ("far away", far)):
                    mask = torch.stack([self.ring(c, W, H, *video.shape[-2:], video.device) for c in centre])
                    mixed = torch.where(mask.view(B, *[1] * (video.dim() - 3), *video.shape[-2:]), soft, video)
                    model(mixed, *args[1:], **kwargs) if args else model(**{**kwargs, "x": mixed})
                    after = self.state(B)
                    for b, c in enumerate(target):
                        self.rows.append({
                            "video": rec.videos[b], "kind": kind, "where": where,
                            "same_prototype": bool(before["proto"][b, c] == after["proto"][b, c]),
                            **{f"{k}_{when}": float(s[k][b, c]) for when, s in (("before", before), ("after", after))
                               for k in ("context", "around", "unary")}})
        finally:
            rec.paused = False


# ---------------------------------------------------------------- statistics
def interval(x):
    x = np.asarray(x, float)
    return [float(v) for v in np.nanpercentile(x, [2.5, 97.5])] if np.isfinite(x).any() else [float("nan")] * 2


class Videos:
    """Bootstrap over videos for numbers that are averages over frames."""

    def __init__(self, code, seed=0):
        self.code, self.V = np.asarray(code), int(np.max(code)) + 1
        self.times = np.random.default_rng(seed).multinomial(self.V, np.full(self.V, 1 / self.V), DRAWS).astype(float)

    def mean(self, values, weights=None):
        values = np.asarray(values, float)
        w = np.isfinite(values) * (1.0 if weights is None else np.asarray(weights, float))
        top = np.bincount(self.code, np.nan_to_num(values) * w, self.V)
        low = np.bincount(self.code, w, self.V)
        return ratio(top.sum(), low.sum()), interval(ratio(self.times @ top, self.times @ low))


def ratio(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    out = np.divide(a, b, out=np.full(np.broadcast(a, b).shape, np.nan), where=b > 0)
    return float(out) if out.ndim == 0 else out


def correct(difference, gap):
    return (difference * gap.sign() > 1e-7).to(gap) + .5 * (difference.abs() <= 1e-7).to(gap)


def frame_correlations(u, c):
    def corr(a, b):
        a, b = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
        return ratio((a * b).sum(1), np.sqrt((a * a).sum(1) * (b * b).sum(1)))
    ranks = lambda x: x.argsort(1, kind="stable").argsort(1, kind="stable").astype(float)
    k = max(1, round(.1 * u.shape[1]))
    top = lambda x: np.argsort(-x, 1, kind="stable")[:, :k]
    both = np.array([len(np.intersect1d(a, b)) / k for a, b in zip(top(u), top(c))])
    return corr(u, c), corr(ranks(u), ranks(c)), both


def same_prototype(d, score, target, near):
    """{pair type: [2, V, V]}: weights of the pairs in the right order, and of all pairs."""
    n, a, c, t = (x.reshape(-1) for x in (d["proto"], d["activation"], score, d[target]))
    F_, P = d["proto"].shape
    device, V, (H, W) = n.device, int(d["code"].max()) + 1, d["grid"]
    frame, video = torch.arange(F_, device=device).repeat_interleave(P), d["code"].repeat_interleave(P)
    place = torch.arange(P, device=device).repeat(F_)
    y, x = place // W, place % W
    out = {k: torch.zeros(2, V * V, dtype=torch.float64, device=device)
           for k in ("same frame", "other video", "other video, same place")}
    order, start, generator = torch.argsort(n, stable=True), 0, torch.Generator().manual_seed(0)
    for count in torch.bincount(n).tolist():
        r, start = order[start: start + count], start + count
        r = r[a[r] > 1e-8]
        if len(r) > MAX_PATCHES:
            r = r[torch.randperm(len(r), generator=generator)[:MAX_PATCHES].to(device)]
        if len(r) < 2:
            continue
        gap = t[r][:, None] - t[r][None]
        weight = (a[r][:, None] * a[r][None]).sqrt() * gap.abs()
        right = weight * correct(c[r][:, None] - c[r][None], gap)
        cell = (video[r][:, None] * V + video[r][None]).reshape(-1)
        other = video[r][:, None] != video[r][None]
        close = ((y[r][:, None] - y[r][None]).abs() <= near) & ((x[r][:, None] - x[r][None]).abs() <= near)
        for key, allowed in (("same frame", frame[r][:, None] == frame[r][None]), ("other video", other),
                             ("other video, same place", other & close)):
            for i, value in enumerate((right, weight)):
                out[key][i].index_add_(0, cell, (value * allowed).reshape(-1).double())
    return {k: v.view(2, V, V).cpu().numpy() for k, v in out.items()}


def summarise(tables, times):
    out = {}
    for key, table in tables.items():
        draws = ([times @ np.diagonal(x) for x in table] if key == "same frame"
                 else [((times @ x) * times).sum(1) for x in table])
        out[key] = {"percent": 100 * ratio(table[0].sum(), table[1].sum()), "interval": interval(100 * ratio(*draws)),
                    "draws": 100 * ratio(*draws)}
    return out


def ranking(d, score, target):
    """[2, V]: any two patches of a frame, weights in the right order and in total, by video."""
    out = torch.zeros(2, int(d["code"].max()) + 1, dtype=torch.float64, device=d["code"].device)
    for f in torch.arange(len(d["code"]), device=d["code"].device).split(32):
        t, s = d[target][f], score[f]
        gap = t[:, :, None] - t[:, None]
        right = gap.abs() * correct(s[:, :, None] - s[:, None], gap)
        for i, value in enumerate((right, gap.abs())):
            out[i].index_add_(0, d["code"][f], value.sum((1, 2)).double())
    return out.cpu().numpy()


def explained_by_place(c, code, folds=5):
    """Share of the within-frame variance of c predicted by the place alone, on held-out videos."""
    fold = np.random.default_rng(0).permutation(code.max() + 1)[code] % folds
    rest = total = 0.0
    c = c - c.mean(1, keepdims=True)
    for k in range(folds):
        if (fold == k).any() and (fold != k).any():
            guess = c[fold != k].mean(0)
            rest += ((c[fold == k] - guess) ** 2).sum()
            total += (c[fold == k] ** 2).sum()
    return 1 - rest / total if total > 0 else float("nan")


def direction_share(maps, radius):
    """Share of the variance of the weight maps that is NOT an even ring around the patch."""
    places = [(y, x) for y in range(-radius, radius + 1) for x in range(-radius, radius + 1) if (y, x) != (0, 0)]
    # Same distance = same ring; straight and diagonal neighbours count as different distances.
    ring = np.array([y * y + x * x for y, x in places])
    even = np.stack([maps[:, ring == r].mean(1) for r in np.unique(ring)], 1)[:, np.searchsorted(np.unique(ring), ring)]
    total = (maps ** 2).sum()
    return float(((maps - even) ** 2).sum() / total) if total > 0 else float("nan")


# -------------------------------------------------------------------- report
def analyse(recorder, key, device, tau):
    s, (stage, source) = recorder.store[key], key
    d = {k: torch.as_tensor(np.concatenate(s[k]), device=device) for k in ("proto", "activation", "unary", "context", *TARGETS)}
    d["proto"] = d["proto"].long()
    usable = (d["blurred map"].amax(1) > 0) & (d["fixations"].amax(1) > 0)
    d = {k: v[usable] for k, v in d.items()}
    keep = usable.cpu().numpy()
    code = np.unique(np.array(s["video"])[keep], return_inverse=True)[1]
    d["code"], d["grid"] = torch.as_tensor(code, device=device), s["grid"]
    centre = lambda x: x - (d["activation"] * x).sum(1, keepdim=True) / d["activation"].sum(1, keepdim=True).clamp_min(1e-12)
    raw_unary, unary, context = d["unary"], centre(d["unary"]), centre(d["context"])
    u, c, a, p = (x.cpu().numpy().astype(float) for x in (unary, context, d["activation"], d["proto"]))
    v, r, lines = Videos(code), {}, []
    say = lines.append
    verdict = lambda ok, yes, no: f"   -> {'PASS' if ok else 'FAIL'}: {yes if ok else no}"
    say(f"{'=' * 100}\n{stage}, {source} | {len(code)} frames, {v.V} videos")
    if np.std(c) < 1e-9:
        say("The contextual score is zero everywhere: nothing to test.")
        return {"zero": True}, "\n".join(lines)

    # 1
    pearson, spearman, top = frame_correlations(u, c)
    r["copy"] = {k: dict(zip(("mean", "interval"), v.mean(x))) for k, x in
                 (("pearson", pearson), ("spearman", spearman), ("top 10% shared", top))}
    x = r["copy"]
    say("\n1. IS THE CONTEXTUAL SCORE A COPY OF THE UNARY SCORE?   (1 = copy, 0 = unrelated)")
    for k in ("pearson", "spearman"):
        say(f"   {k + ' correlation':<28}{x[k]['mean']:.3f} [{x[k]['interval'][0]:.3f}, {x[k]['interval'][1]:.3f}]")
    say(f"   {'top 10% patches in common':<28}{100 * x['top 10% shared']['mean']:.0f}%   (unrelated scores: about 10%)")
    limit = LIMITS["copy: correlation below"]
    say(verdict(max(abs(i) for i in x["pearson"]["interval"] + x["spearman"]["interval"]) < limit, "not a copy.",
                "too close to a copy."))

    # 2 and 3
    flat, weight = p.reshape(-1).astype(int), a.reshape(-1)
    M = flat.max() + 1
    mass = np.bincount(flat, weight, M)
    frames_of = np.bincount(np.unique(np.stack([flat, np.repeat(np.arange(len(p)), p.shape[1])]), axis=1)[0], minlength=M)
    many = frames_of >= 10

    def spread(y):
        y = y.reshape(-1)
        mean = np.bincount(flat, weight * y, M) / np.maximum(mass, 1e-12)
        within = np.sqrt(np.bincount(flat, weight * (y - mean[flat]) ** 2, M) / np.maximum(mass, 1e-12))
        average = np.average(mean, weights=mass)
        return within, float(np.sqrt(np.average((mean - average) ** 2, weights=mass))), \
            float(np.sqrt(np.average((y - np.average(y, weights=weight)) ** 2, weights=weight)))
    typical = lambda x: float(np.average(x[many], weights=mass[many])) if many.any() else float("nan")
    within_u, between_u, _ = spread(raw_unary.cpu().numpy().astype(float))
    within_c, between_c, total_c = spread(c)
    frame_id = np.repeat(np.arange(len(p)), p.shape[1])
    proto_id = np.unique(flat, return_inverse=True)[1]
    fixed = pc.explained_heldout(c.reshape(-1), np.maximum(weight, 1e-9), frame_id, proto_id,
                                 np.repeat(code, p.shape[1]), len(p), proto_id.max() + 1)
    share_u = typical(within_u) / max(between_u, 1e-12)
    r["unary_std"] = {"same_prototype": typical(within_u), "between_prototypes": between_u, "ratio": share_u}
    r["context_std"] = {"same_prototype": typical(within_c), "between_prototypes": between_c, "total": total_c,
                        "fixed_share": fixed, "over_unary_spread": total_c / max(u.std(), 1e-12)}
    say("\n2. IS THE UNARY SCORE STABLE FOR THE SAME PROTOTYPE ACROSS FRAMES?   (small = good)")
    say(f"   std for the same prototype   {typical(within_u):.5f}     std between prototypes   {between_u:.5f}"
        f"     ratio   {100 * share_u:.1f}%")
    say(verdict(share_u < LIMITS["stable unary: std across frames / std between prototypes below"], "stable.",
                "the unary score changes with the scene."))
    say("\n3. DOES THE CONTEXTUAL SCORE CHANGE FOR THE SAME PROTOTYPE?   (large = good)")
    say(f"   std for the same prototype   {typical(within_c):.5f}     std between prototypes   {between_c:.5f}")
    say(f"   share fixed per prototype, on held-out videos   {100 * max(0, fixed):.0f}%   (100% = never changes)")
    say(f"   size: {100 * r['context_std']['over_unary_spread']:.0f}% of the unary score's spread")
    say(verdict(fixed < LIMITS["changing context: share fixed per prototype below"], "it changes with the scene.",
                "it is mostly fixed per prototype.") + " (Whether it changes the RIGHT way: question 4.)")

    # 4a
    near = NEAR[stage]
    scores = {"contextual": context}
    if "plain" in s:
        scores["plain average"] = centre(torch.as_tensor(np.concatenate(s["plain"])[keep], device=device))
    right = {t: {k: summarise(same_prototype(d, y, t, near), v.times) for k, y in scores.items()} for t in TARGETS}
    say("\n4a. DOES IT POINT THE RIGHT WAY?   Same prototype, two patches: higher where more salient (50% = chance)")
    say(f"   {'':<28}{TARGETS[0]:<24}{TARGETS[1]}")
    show = lambda y: "{:5.1f}% [{:.1f}, {:.1f}]".format(y["percent"], *y["interval"])
    for k in right[TARGETS[0]]["contextual"]:
        say(f"   {k:<28}" + "".join(f"{show(right[t]['contextual'][k]):<24}" for t in TARGETS))
    strict = [right[t]["contextual"]["other video, same place"]["interval"][0] > 50 for t in TARGETS]
    say(verdict(strict[1], "yes, also at the same place in the frame and with raw fixation points.",
                "only for the blurred map." if strict[0] else "not shown at the same place in the frame."))
    # 4b
    shuffled = context[torch.as_tensor(np.random.default_rng(0).permutation(len(code)), device=device)]
    options = {"unary": unary, "unary + contextual": unary + context, "unary + context of another frame": unary + shuffled}
    help_ = {}
    say("\n4b. DOES IT HELP?   Any two patches of a frame: is the more salient one ranked higher?")
    for t in TARGETS:
        tables = {k: ranking(d, y, t) for k, y in options.items()}
        value = {k: 100 * ratio(y[0].sum(), y[1].sum()) for k, y in tables.items()}
        draws = {k: 100 * ratio(v.times @ y[0], v.times @ y[1]) for k, y in tables.items()}
        gain = {k: (value[k] - value["unary"], interval(draws[k] - draws["unary"])) for k in list(options)[1:]}
        help_[t] = {"accuracy": value, "gain": gain}
        g = gain["unary + contextual"]
        say(f"   {t:<13}unary {value['unary']:.1f}% -> with context {value['unary + contextual']:.1f}%"
            f"   gain {g[0]:+.2f} [{g[1][0]:+.2f}, {g[1][1]:+.2f}]")
    helps = help_["fixations"]["gain"]["unary + contextual"][1][0] > 0
    say(verdict(helps, "context improves the ranking of patches.", "no clear improvement."))
    r["right_way"] = {t: {k: {m: {q: w for q, w in z.items() if q != "draws"} for m, z in y.items()}
                          for k, y in right[t].items()} for t in TARGETS}
    r["helps"] = help_

    # 5
    neighborhood = "per_unit" in s
    say("\n5. RAISE OR LOWER THE UNARY SCORES AROUND A PATCH: DOES ITS CONTEXTUAL SCORE FOLLOW?")
    if not neighborhood:
        say("   Skipped: this model's contextual score does not read the surrounding unary scores.")
    else:
        unit = float(u.std())
        per = np.concatenate(s["per_unit"])[keep]  # [F, P, K]
        prior = np.concatenate(s["priority"])[keep]
        prior = prior / np.maximum(prior.sum((1, 2), keepdims=True), 1e-12)
        best = np.concatenate(s["best_per_unit"])[keep]
        has = np.abs(best) > 1e-9
        say(f"   All unary scores around a patch are shifted by a number of standard deviations (1 std = {unit:.4f}).")
        say(f"   {'shift':<10}{'change of the contextual score':<36}{'patches that follow':<24}{'visual saliency share of the patch'}")
        r["raise_lower"] = {}
        for shift in SHIFTS:
            delta, own = best * shift * unit, prior.sum(2)
            boosted = (prior * np.exp(np.clip(per * shift * unit / tau, -50, 50))).sum(2)
            new = boosted / np.maximum(1 - own + boosted, 1e-12)
            mean, ci = v.mean((delta * a).sum(1) / a.sum(1))
            follow, _ = v.mean(((np.sign(best) > 0) * has * a).sum(1) / np.maximum((has * a).sum(1), 1e-12))
            factor = np.exp(np.average(np.log(np.maximum(new, 1e-12) / np.maximum(own, 1e-12)), weights=a))
            r["raise_lower"][shift] = {"change": mean, "interval": ci, "follow": follow, "saliency_factor": float(factor)}
            say(f"   {shift:+.1f} std  {mean / unit:+.3f} std [{ci[0] / unit:+.3f}, {ci[1] / unit:+.3f}]"
                f"{'':<8}{100 * follow:5.1f}%{'':<18}x {factor:.3f}")
        up = r["raise_lower"][1.0]
        say(verdict(up["interval"][0] > 0 and up["follow"] > .5,
                    "raising the surroundings raises the contextual score, lowering them lowers it.",
                    "on average, more salient surroundings do not raise the contextual score."))
        say("   (The score is linear by design, so this shows what the model learned, not a law of the data.")
        say(f"   Patches further than {near} away have no effect at all, also by design.)")

    # 7, everything except the whole-model ablation
    say("\n7a. IS IT ONLY CENTRE BIAS?")
    H, W = s["grid"]
    yy, xx = np.divmod(np.arange(H * W), W)
    distance = np.hypot((yy + .5) / H - .5, (xx + .5) / W - .5)
    toward, _, _ = frame_correlations(c, np.tile(-distance, (len(c), 1)))
    place = explained_by_place(c, code)
    r["centre"] = {"explained_by_place": place, "correlation_with_centre": v.mean(toward)}
    say(f"   variance explained by the place in the frame alone, held-out videos   {100 * max(0, place):.1f}%")
    say(f"   correlation with closeness to the centre   {r['centre']['correlation_with_centre'][0]:+.3f}")
    say(verdict(place < LIMITS["not centre bias: share explained by position below"], "mostly not.",
                "a large part of it is position."))
    say("\n7b. IS IT ONLY BLUR IN THE GROUND TRUTH?")
    x = [right[t]["contextual"]["other video, same place"] for t in TARGETS]
    say(f"   same prototype, same place: blurred map {show(x[0])} | raw fixation points {show(x[1])}")
    if neighborhood:
        r["direction_share"] = direction_share(recorder.maps_of[key], near)
        say(f"   weight maps: {100 * r['direction_share']:.0f}% depends on the direction (blur alone would give even rings, 0%)")
    say(verdict(strict[1], "not only: it holds for fixation points, to which no blur was added.",
                "blur is not ruled out."))
    if neighborhood:
        say("\n7c. IS IT ONLY SMOOTHING?   Learned score against a plain average of the surrounding unary scores")
        r["smoothing"] = {}
        for t in TARGETS:
            one, two = (right[t][k]["other video"] for k in ("contextual", "plain average"))
            gain = one["percent"] - two["percent"], interval(one["draws"] - two["draws"])
            r["smoothing"][t] = gain
            say(f"   {t:<13}learned {one['percent']:.1f}% | plain average {two['percent']:.1f}% | difference "
                f"{gain[0]:+.1f} [{gain[1][0]:+.1f}, {gain[1][1]:+.1f}]")
        say(verdict(r["smoothing"]["fixations"][1][0] > 0, "the learned weights add something to an average.",
                    "a plain average does as well."))
        total = recorder.maps_of[key].sum(1)[np.flatnonzero(many)]
        size = mass[many]
        r["concepts"] = {"tested": int(many.sum()), "raised": float(np.average(total > 0)),
                         "mean": float(np.average(total, weights=size)), "std": float(np.std(total))}
        say("\n7d. DO CONCEPTS REACT DIFFERENTLY TO THEIR SURROUNDINGS?")
        say(f"   total weight of the surroundings over {many.sum()} concepts: mean {r['concepts']['mean']:+.3f}, "
            f"std {r['concepts']['std']:.3f}")
        say(f"   raised by salient surroundings: {100 * r['concepts']['raised']:.0f}% of the concepts, "
            f"lowered: {100 - 100 * r['concepts']['raised']:.0f}%")
        order = np.argsort(total)
        ids = np.flatnonzero(many)
        say("   raised most:  " + ", ".join(f"{ids[i]} ({total[i]:+.2f})" for i in order[::-1][:5]))
        say("   raised least: " + ", ".join(f"{ids[i]} ({total[i]:+.2f})" for i in order[:5]))
        r["concepts"]["weights"] = {int(i): float(t) for i, t in zip(ids, total)}
    say("\n7e. DOES IT USE THIS SCENE?   The same model with the contextual scores of another frame")
    own, wrong = (help_["fixations"]["gain"][k] for k in ("unary + contextual", "unary + context of another frame"))
    say(f"   gain over the unary score, fixation points: its own {own[0]:+.2f} [{own[1][0]:+.2f}, {own[1][1]:+.2f}]"
        f" | another frame's {wrong[0]:+.2f} [{wrong[1][0]:+.2f}, {wrong[1][1]:+.2f}]")
    say(verdict(own[1][0] > 0 and own[1][0] > wrong[1][1], "yes: the wrong scene's context does not help as much.",
                "not shown."))
    return r, "\n".join(lines)


def blur_report(rows):
    lines = [f"{'=' * 100}\n6. BLUR THE VIDEO AROUND A PATCH: DOES ITS CONTEXTUAL SCORE FOLLOW?   (stage 4, visual)"]
    if not rows:
        return {}, "\n".join(lines + ["   Skipped."])
    lines.append("   The 8 surrounding patches are blurred in the whole video window; the patch itself stays sharp.")
    lines.append("   Control: the same blur far away (4 or more patches). Only patches that keep their prototype count.")
    code = np.unique([r["video"] for r in rows], return_inverse=True)[1]
    v, out, get = Videos(code), {}, lambda k: np.array([r[k] for r in rows], float)
    keep = get("same_prototype") > 0
    change, around = get("context_after") - get("context_before"), get("around_after") - get("around_before")
    unary = np.abs(get("unary_after") - get("unary_before"))
    lines.append(f"   {'patch':<24}{'blurred':<12}{'kept prototype':<17}{'surroundings change':<22}"
                 f"{'contextual score change':<36}{'went down'}")
    for kind in BlurTest.KINDS:
        for where in ("around it", "far away"):
            q = np.array([r["kind"] == kind and r["where"] == where for r in rows])
            use = np.where(q & keep, 1.0, 0.0)
            mean, ci = v.mean(change, use)
            out[f"{kind}, {where}"] = {
                "kept": ratio((q & keep).sum(), q.sum()), "surroundings": v.mean(around, use)[0], "change": mean,
                "interval": ci, "down": v.mean((change < 0).astype(float), use)[0], "size": v.mean(np.abs(change), use)[0],
                "unary_change": v.mean(unary, use)[0]}
            x = out[f"{kind}, {where}"]
            lines.append(f"   {kind:<24}{where:<12}{100 * x['kept']:5.0f}%{'':<11}{x['surroundings']:+.4f}{'':<15}"
                         f"{mean:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]{'':<9}{100 * x['down']:.0f}%")
    q = keep & np.array([r["where"] == "around it" for r in rows])
    out["correlation"] = float(np.corrcoef(around[q], change[q])[0, 1]) if q.sum() > 2 and change[q].std() > 0 else float("nan")
    near, far = out["salient surroundings, around it"], out["salient surroundings, far away"]
    lines.append(f"   surroundings and contextual score change together: correlation {out['correlation']:+.2f}")
    lines.append(f"   the patch's unary score changed by {near['unary_change']:.5f} (should be 0)")
    lines.append("   (Patches with salient surroundings were picked because theirs were high, so some drop is expected from")
    lines.append("   any change. The random patches and the correlation do not have that problem: look at them too.)")
    ok = near["interval"][1] < 0 and near["size"] > far["size"]
    lines.append("   -> " + ("PASS: blurring salient surroundings lowers the contextual score, more than blurring far away."
                             if ok else "FAIL: no clear drop, or a far blur does as much."))
    return out, "\n".join(lines)


def main():
    import evaluation as ev
    from metrics import prepare_target_last_map
    from model.model import _unwrap_model

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=ev.train_cfg.SUPPORTED_DATASETS, default="dhf1k")
    p.add_argument("--bank-source", choices=ev.train_cfg.BANK_SOURCES, default="dataset")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--stride", type=int, default=32)
    p.add_argument("--blur-frames", type=int, default=200, help="Frames for question 6 (0 = skip).")
    p.add_argument("--skip-ablation", action="store_true", help="Skip question 7f (two more evaluations).")
    p.add_argument("--gpu", type=int, default=0, help="Only for the statistics after the evaluation.")
    p.add_argument("--output", default=None)
    args = p.parse_args()
    ev.configure_dataset(args.dataset, args.bank_source)
    out_dir = args.output or os.path.join(SRC_DIR, "evaluation_outputs", "context_report", args.dataset)
    os.makedirs(out_dir, exist_ok=True)
    ev.OUTPUT_DIR = out_dir
    ev.CHECKPOINT_DECODER_KEYS.setdefault("context_mode", "raw")  # older evaluation.py files do not read it
    recorder, state = Recorder(prepare_target_last_map), {}
    dataset_class, build_model, build_loader = ev.DatasetLoader, ev.build_model, ev.build_val_loader

    def recorded_model(*a, **k):
        model = state["model"] = _unwrap_model(build_model(*a, **k))
        for stage in pc.STAGES:
            block = model.saliency_prediction.fusion_blocks[stage]
            recorder.watch(block, stage)
            pc.attach(block, stage, recorder)
            state["tau"] = float(block.priority_temperature)
        return model

    def recorded_loader(*a, **k):
        loader, dataset = build_loader(*a, **k)
        if args.blur_frames > 0:
            state["blur"] = BlurTest(recorder, args.blur_frames, len(dataset))
            state["blur"].attach(state["model"])
        return pc.RecordingLoader(loader, recorder), dataset

    ev.DatasetLoader = lambda *a, **k: dataset_class(*a, **{**k, "stride": args.stride})
    ev.build_model, ev.build_val_loader = recorded_model, recorded_loader
    results = ev.evaluate_checkpoint(args.checkpoint, bank_source_arg=args.bank_source)
    ev.build_model, ev.build_val_loader = build_model, build_loader
    state.pop("model", None)
    recorder.terms.clear()
    mode = results["decoder_config"].get("context_mode")
    texts = [f"CONTEXT REPORT | {args.checkpoint}, epoch {results['checkpoint_epoch']} | context_mode = {mode} | "
             f"{args.dataset}, stride {args.stride}"]
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    saved = {}
    for key in sorted(recorder.store, reverse=True):
        saved[" ".join(key)], text = analyse(recorder, key, device, state["tau"])
        texts.append(text)
    blur, text = blur_report(state["blur"].rows if "blur" in state else [])
    texts.append(text)
    lines = [f"{'=' * 100}\n7f. DOES THE WHOLE MODEL NEED IT?   Final saliency map, scores removed at stages 3 and 4"]
    ablation = {"nothing removed": results["metrics"]}
    if args.skip_ablation:
        lines.append("   Skipped.")
    else:
        names = {term: name for name, term in ev.SCORE_ABLATIONS.items()}
        for label, term in (("contextual score removed", "context"), ("unary score removed", "unary")):
            ablation[label] = ev.evaluate_checkpoint(args.checkpoint, bank_source_arg=args.bank_source,
                                                     ablation=(names[term],), ablation_stages=("stage3", "stage4"))["metrics"]
        shown = [k for k in ("CC", "SIM", "AUC", "NSS") if k in results["metrics"]]
        lines.append(f"   {'':<28}" + "".join(f"{k:<20}" for k in shown))
        for label, m in ablation.items():
            lines.append(f"   {label:<28}" + "".join(
                "{:<20}".format(f"{m[k]:.4f}" + ("" if label == "nothing removed" else
                                                  f" ({100 * (m[k] / results['metrics'][k] - 1):+.1f}%)")) for k in shown))
        drop = [ablation["contextual score removed"][k] < results["metrics"][k] for k in shown]
        lines.append(f"   -> Removing the contextual score lowers {sum(drop)} of {len(drop)} metrics. (One run without error "
                     "bars: ignore changes under about 0.5%.)")
    texts.append("\n".join(lines))
    print("\n\n" + "\n\n".join(texts))
    with open(os.path.join(out_dir, "context_report.txt"), "w", encoding="utf-8") as f:
        f.write("\n\n".join(texts) + "\n")
    with open(os.path.join(out_dir, "context_report.json"), "w", encoding="utf-8") as f:
        json.dump({"checkpoint": args.checkpoint, "epoch": results["checkpoint_epoch"], "context_mode": mode,
                   "stride": args.stride, "metrics": ablation, "limits": LIMITS, "sets": saved, "blur": blur},
                  f, indent=2, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))
    print(f"\nSaved: {out_dir}/context_report.txt and .json")


if __name__ == "__main__":
    main()
