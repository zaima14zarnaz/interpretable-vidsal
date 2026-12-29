"""Does the contextual score reach ACROSS objects, or is it local smoothing?

    pip install transformers scipy
    python object_context.py --dataset dhf1k --checkpoint CHECKPOINT.pth --stride 32 --gpu 0

Needs ablations/context_report.py, and prototype_consistency.py in the same folder, and
context_mode="neighborhood". Nothing in the model is changed.

Every scored frame is split into regions with Mask2Former (COCO panoptic, downloaded on first use;
masks are saved, so later runs skip this step). Every object is its own region, so two people are two
regions; all areas of one background class (sky, wall, ...) are one region.

A patch has EVERY region it contains as a label, with the share of its area as weight, for example
{person 1: 40%, wall: 60%}. No cut-off decides which labels count. For a patch and a surrounding
patch, take a random pixel in each. The chance of each case below is the weight of that case:
    same object            both pixels on the same object
    same background        both on the same background region
    different objects      on two different objects
    object and background  one on an object, the other on background
    different backgrounds  on two different background regions
    unknown                at least one pixel is unlabelled
Example: {person 1: 40%, wall: 60%} next to {person 1: 70%, wall: 30%}: same object 28%, same
background 18%, object and background 54%. The weights of a pair add up to 1 and the contextual score
is an exact sum over the surrounding patches, so it splits exactly into these cases. (Assumption: what
a surrounding patch adds is spread evenly over its area.)
"Different regions" is the sum of the three "different" cases. "No region in common" is a strict check:
only surrounding patches that share no label at all with the patch, counted in full.

 A. Where does what raises the contextual score come from?
 B. Does each part point the right way? Same prototype, two patches (50% = chance).
 C. Does each part help to rank the patches of a frame?
 D. Is it only smoothing? Each part against the same neighbours without the learned weights.
 E. Does it spill saliency from objects onto the background beside them?
 F. Is it only the masks? The parts in B and C are the model's score times the area of each case, and
    that area comes from Mask2Former, not from the model. Objects are salient, so the area alone can
    point the right way. F tests the area alone, and the score per neighbour with the area taken out.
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

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ablations"))
import context_report as cr
import prototype_consistency as pc

MODEL = "facebook/mask2former-swin-large-coco-panoptic"
THINGS = 80        # COCO panoptic: labels 0-79 are objects, 80-132 background
PARTS = ("same object", "same background", "different objects", "object and background",
         "different backgrounds", "unknown")
ALL_DIFFERENT, STRICT = "different regions (all)", "no region in common"
COLUMNS = (*PARTS, ALL_DIFFERENT, STRICT)
SHORT = ("same obj.", "same bg", "diff. objects", "obj. and bg", "diff. bg", "unknown", "all different", "none in common")
KINDS = ("object", "background, object in reach", "background, no object in reach")  # of the area of a patch


class Segmenter:
    """Object masks of one frame, from disk if they were made before."""

    def __init__(self, cache, device, name=MODEL):
        self.cache, self.device, self.name, self.model = cache, device, name, None

    def load(self):
        from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
        self.processor = AutoImageProcessor.from_pretrained(self.name)
        self.model = Mask2FormerForUniversalSegmentation.from_pretrained(self.name).to(self.device).eval()

    def __call__(self, image_path, video, frame):
        """(map [h, w] with 0 = unlabelled and 1..S = segments, labels of the S segments, their names)"""
        path = os.path.join(self.cache, video, os.path.splitext(frame)[0] + ".npz")
        if os.path.isfile(path):
            z = np.load(path)
            return z["segments"].astype(int), z["labels"], [str(n) for n in z["names"]]
        from PIL import Image
        if self.model is None:
            self.load()
        with Image.open(image_path) as image:
            image = image.convert("RGB")
        with torch.no_grad(), torch.autocast(device_type=torch.device(self.device).type, enabled=False):
            inputs = {k: v.to(self.device) for k, v in self.processor(images=image, return_tensors="pt").items()}
            result = self.processor.post_process_panoptic_segmentation(
                self.model(**inputs), target_sizes=[image.size[::-1]],
                label_ids_to_fuse=set(range(THINGS, 133)))[0]  # one region per background class
        raw = result["segmentation"].cpu().numpy()
        out, labels, names = np.zeros(raw.shape, np.uint8), [], []
        for info in result["segments_info"][:255]:
            labels.append(info["label_id"])
            names.append(self.model.config.id2label[info["label_id"]])
            out[raw == info["id"]] = len(labels)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez_compressed(path, segments=out, labels=np.array(labels, int), names=np.array(names, dtype=str))
        return out.astype(int), np.array(labels, int), names


def patch_labels(segments, labels, H, W):
    """cover [P, S]: share of every patch covered by each region; is_object [S]."""
    S = len(labels)
    if S == 0:
        return np.zeros((H * W, 1)), np.zeros(1, bool)
    one_hot = F.one_hot(torch.as_tensor(segments), S + 1)[..., 1:].permute(2, 0, 1).double()
    cover = F.adaptive_avg_pool2d(one_hot[None], (H, W))[0].reshape(S, -1).T.numpy()
    return cover, np.asarray(labels) < THINGS


def relation(cover, is_object, around, inside):
    """[P, D, len(COLUMNS)]: weight of every case for a patch and each surrounding patch."""
    mine, theirs = cover[:, None], cover[around]
    both = mine * theirs
    same_object, same_background = both[..., is_object].sum(-1), both[..., ~is_object].sum(-1)
    o1, o2 = mine[..., is_object].sum(-1), theirs[..., is_object].sum(-1)
    b1, b2 = mine[..., ~is_object].sum(-1), theirs[..., ~is_object].sum(-1)
    objects, mixed, backgrounds = o1 * o2 - same_object, o1 * b2 + b1 * o2, b1 * b2 - same_background
    strict = ~((mine > 0) & (theirs > 0)).any(-1) & (o1 + b1 > 0) & (o2 + b2 > 0)
    out = np.stack([same_object, same_background, objects, mixed, backgrounds, 1 - (o1 + b1) * (o2 + b2),
                    objects + mixed + backgrounds, strict], -1)
    return np.clip(out, 0, 1) * inside[..., None]


def patch_kind(cover, is_object, around, inside):
    """[P, 3]: share of every patch that is of each kind. "In reach": the patch or one of the
    surrounding patches the score reads contains an object."""
    on_object, on_background = cover[:, is_object].sum(1), cover[:, ~is_object].sum(1)
    reach = (on_object > 0) | ((on_object[around] > 0) & inside).any(1)
    return np.stack([on_object, on_background * reach, on_background * ~reach], 1)


class Recorder(cr.Recorder):
    def __init__(self, last_map, segmenter):
        super().__init__(last_map)
        self.segmenter, self.images, self.relations = segmenter, [], {}

    def set_batch(self, batch):
        super().set_batch(batch)
        self.relations, self.current = {}, []
        for m in batch[6]:
            path = os.path.join(m["dataset_dir"], str(m["video_id"]), "images", m["frame_names"][-1])
            self.current.append(self.segmenter(path, str(m["video_id"]), m["frame_names"][-1]))
            self.images.append((path, str(m["video_id"]), m["frame_names"][-1]))

    def record(self, stage, source, strength, result, modality, concept_out):
        super().record(stage, source, strength, result, modality, concept_out)
        if (stage, source) not in self.terms:
            raise RuntimeError('This test needs a context_mode="neighborhood" checkpoint.')
        block, terms, _ = self.terms[stage, source]
        H, W = terms["spatial_hw"]
        B = len(self.videos)
        if stage not in self.relations:
            around, inside = (x.cpu().numpy() for x in block._surrounding_patches(H, W, "cpu"))
            rel, kinds = [], []
            for segments, labels, _ in self.current:
                cover, is_object = patch_labels(segments, labels, H, W)
                rel.append(relation(cover, is_object, around, inside))
                kinds.append(patch_kind(cover, is_object, around, inside))
            self.relations[stage] = np.stack(rel), np.stack(kinds)
        rel, kinds = self.relations[stage]
        last = lambda x: x.reshape(B, -1, *x.shape[1:])[:, -1]
        slot = last(terms["activations"]).argmax(-1)[..., None, None]
        of_best = lambda x: x.gather(2, slot.expand(-1, -1, 1, x.shape[-1]))[:, :, 0].cpu().numpy()  # [B, P, D]
        parts = of_best(last(terms["contributions"]).detach().float())
        # The same neighbours without the learned weights, and how much activation each one has.
        ids, act = last(terms["prototype_ids"]), last(terms["activations"]).float()
        share = act / act.sum(-1, keepdim=True).clamp_min(1e-12)
        near, exists = block._surrounding_patches(H, W, ids.device)
        other = ids[:, near][:, :, None] != ids[..., None, None]
        mass = ((share[:, near] * exists[None, :, :, None])[:, :, None] * other).sum(-1)
        s = self.store[stage, source]
        plain = of_best(last(terms["surroundings"]).detach().float())
        # Sums over the surrounding patches, one column per case.
        add = lambda x: np.einsum("bpd,bpdg->bpg", x.astype(np.float64), rel)
        biggest = np.take_along_axis(rel, parts.argmax(2)[..., None, None], 2)[:, :, 0]
        s["parts"].append(parts.astype(np.float32))
        for name, x in (("split", add(parts)), ("plain", add(plain)), ("mass", add(of_best(mass))),
                        ("raised", add(np.maximum(parts, 0))), ("weight", rel.sum(2)), ("biggest", biggest), ("kind", kinds)):
            s["case " + name].append(x.astype(np.float32))
        s["case plain whole"].append(plain.sum(2))
        s["case mass whole"].append(of_best(mass).sum(2))


def pair_ranking(d, score, target, first, second):
    """cr.ranking for pairs of one patch from `first` and one from `second` ([F, P] weights)."""
    out = torch.zeros(2, int(d["code"].max()) + 1, dtype=torch.float64, device=d["code"].device)
    for f in torch.arange(len(d["code"]), device=d["code"].device).split(32):
        t, y = d[target][f], score[f]
        gap = t[:, :, None] - t[:, None]
        weight = gap.abs() * first[f][:, :, None] * second[f][:, None]
        for i, value in enumerate((weight * cr.correct(y[:, :, None] - y[:, None], gap), weight)):
            out[i].index_add_(0, d["code"][f], value.sum((1, 2)).double())
    return out.cpu().numpy()


def analyse(recorder, key, device):
    s, (stage, source) = recorder.store[key], key
    lines = [f"{'=' * 110}\n{stage}, {source} concepts"]
    say = lines.append
    d = {k: torch.as_tensor(np.concatenate(s[k]), device=device) for k in ("proto", "activation", "unary", "context", *cr.TARGETS)}
    d["proto"] = d["proto"].long()
    usable = (d["blurred map"].amax(1) > 0) & (d["fixations"].amax(1) > 0)
    keep = usable.cpu().numpy()
    d = {k: v[usable] for k, v in d.items()}
    code = np.unique(np.array(s["video"])[keep], return_inverse=True)[1]
    d["code"], d["grid"] = torch.as_tensor(code, device=device), s["grid"]
    load = lambda k: np.concatenate(s[k])[keep]
    parts = load("parts")
    split, plain, mass, raised, weight, biggest, kind = (
        load("case " + k) for k in ("split", "plain", "mass", "raised", "weight", "biggest", "kind"))
    column = {name: i for i, name in enumerate(COLUMNS)}
    a, v = d["activation"].cpu().numpy(), cr.Videos(code)
    total = d["context"].cpu().numpy()
    error = np.abs(parts.sum(2) - total)[a > 1e-8].max()
    if error > 1e-3 * max(1, np.abs(total).max()):
        raise RuntimeError(f"The parts do not add up to the contextual score (error {error:.2e}).")
    P_ = len(PARTS)
    if np.abs(split[..., :P_].sum(2) - parts.sum(2)).max() > 1e-3 * max(1, np.abs(total).max()):
        raise RuntimeError("The cases do not add up to the contextual score.")
    places = weight[..., :P_].sum(2)  # surrounding patches inside the frame
    amount = weight / np.maximum(places, 1)[..., None]  # share of the surroundings of each case
    out = {"frames": len(code), "videos": v.V}
    show = lambda m, c, f="{:5.1f}% [{:.1f}, {:.1f}]": f.format(m, *c)
    difference = lambda m, c: show(m, c, "{:+.2f} [{:+.2f}, {:+.2f}]")

    # A
    say("\nA. WHERE DOES WHAT RAISES THE CONTEXTUAL SCORE COME FROM?   (the first six columns add up to 100%)")
    say(f"   {'':<44}" + "".join(f"{x:<15}" for x in SHORT))
    active = a > 1e-8
    above = np.maximum(total, 0) * active
    rows = {
        "all surrounding patches (for comparison)": (weight * active[..., None], places * active),
        "the same, patches weighted by their score": (weight * above[..., None], places * above),
        "everything that raised a score": (raised * active[..., None], raised[..., :P_].sum(2) * active),
        "the neighbour that raised it most": (biggest * above[..., None], above),
    }
    out["A"] = {}
    for name, (top, low) in rows.items():
        x = [v.mean(cr.ratio(top[..., i].sum(1), low.sum(1)), low.sum(1)) for i in range(len(COLUMNS))]
        out["A"][name] = {p: dict(share=m, interval=c) for p, (m, c) in zip(COLUMNS, x)}
        say(f"   {name:<44}" + "".join(f"{f'{100 * m:.1f}%':<15}" for m, _ in x))

    # B
    centre = lambda x: x - (d["activation"] * x).sum(1, keepdim=True) / d["activation"].sum(1, keepdim=True).clamp_min(1e-12)
    tensor = lambda x: torch.as_tensor(x, device=device, dtype=torch.float32)

    def same_prototype(score, use):
        e = {**d, "activation": d["activation"] * tensor(use)}
        if float(e["activation"].sum()) <= 0:
            return None
        y = centre(tensor(score))
        return {t: cr.summarise(cr.same_prototype(e, y, t, cr.NEAR[stage]), v.times) for t in cr.TARGETS}

    clean = lambda r: {t: {q: {z: x[z] for z in ("percent", "interval")} for q, x in y.items()} for t, y in r.items()}
    tested = [p for p in COLUMNS if p != "unknown"]
    tests = {"whole score": (total, np.ones_like(total)),
             **{p: (split[..., column[p]], amount[..., column[p]]) for p in tested}}
    say("\nB. DOES EACH PART POINT THE RIGHT WAY?   Same prototype, two patches: higher where more salient (50% = chance)")
    say("   Patches count by how much of their surroundings is of that case, so rows weigh the patches differently.")
    say("   Rows for a part also contain the area of the masks; read them together with F. The whole score does not.")
    say(f"   {'part of the contextual score':<46}{'pairs from':<26}{'blurred map':<24}fixations")
    out["B"], learned = {}, {}
    for name, (score, use) in tests.items():
        result = same_prototype(score, use)
        if result is None:
            continue
        learned[name], out["B"][name] = result, clean(result)
        for q in ("same frame", "other video, same place"):
            cells = [show(result[t][q]["percent"], result[t][q]["interval"]) for t in cr.TARGETS]
            say(f"   {name:<46}{q:<26}{cells[0]:<24}{cells[1]}")

    # C
    unary = centre(d["unary"])

    def gain(options, rank):
        """{name: {target: (gain over the first option in points, interval)}}"""
        result = defaultdict(dict)
        for t in cr.TARGETS:
            tables = {q: rank(y, t) for q, y in options.items()}
            value = {q: 100 * cr.ratio(y[0].sum(), y[1].sum()) for q, y in tables.items()}
            draws = {q: 100 * cr.ratio(v.times @ y[0], v.times @ y[1]) for q, y in tables.items()}
            base = next(iter(options))
            for q in list(options)[1:]:
                result[q][t] = value[q] - value[base], cr.interval(draws[q] - draws[base])
        return result

    with_part = lambda x: unary + centre(tensor(x))
    everything = lambda y, t: cr.ranking(d, y, t)
    gains = gain({"unary": unary, "whole score": with_part(total), **{p: with_part(split[..., column[p]]) for p in tested}}, everything)
    say("\nC. DOES EACH PART HELP?   Any two patches of a frame: gain in ranking accuracy over the unary score, in points")
    say("   Rows for a part also contain the area of the masks (see F). The whole score does not.")
    say(f"   {'part added to the unary score':<46}{'blurred map':<28}fixations")
    for name, g in gains.items():
        say(f"   {name:<46}" + "".join(f"{difference(*g[t]):<28}" for t in cr.TARGETS))
    out["C"] = {q: dict(g) for q, g in gains.items()}

    # D
    say("\nD. IS IT ONLY SMOOTHING?   Learned part minus the same neighbours without the learned weights, in points")
    say("   average: mean unary score of those neighbours. sum: one equal weight for every neighbour (ranking: same spread).")
    say(f"   {'part':<24}{'test':<38}{'against':<10}{'blurred map':<28}fixations")
    out["D"], beats = {}, {}
    for name in ("whole score", "different objects", ALL_DIFFERENT, STRICT):
        if name not in learned:
            continue
        added, carried = ((load("case plain whole"), load("case mass whole")) if name == "whole score" else
                          (plain[..., column[name]], mass[..., column[name]]))
        baselines = {"average": added / np.maximum(carried, 1e-6), "sum": added}
        score, use = tests[name]
        for label, y in baselines.items():
            result = same_prototype(y, use)
            for q in ("same frame", "other video, same place"):
                x = {t: (learned[name][t][q]["percent"] - result[t][q]["percent"],
                         cr.interval(learned[name][t][q]["draws"] - result[t][q]["draws"])) for t in cr.TARGETS}
                out["D"][f"{name} | {q} | {label}"] = x
                beats[name, q, label] = x["fixations"]
                say(f"   {name:<24}{'same prototype, ' + q.replace('other video, ', ''):<38}{label:<10}"
                    + "".join(f"{difference(*x[t]):<28}" for t in cr.TARGETS))
            size = lambda z: float(centre(tensor(z)).std())
            scaled = y * size(score) / max(size(y), 1e-12)
            x = gain({"plain": with_part(scaled), "learned": with_part(score)}, everything)["learned"]
            out["D"][f"{name} | ranking | {label}"] = dict(x)
            beats[name, "ranking", label] = x["fixations"]
            say(f"   {name:<24}{'ranking, any two patches':<38}{label:<10}" + "".join(f"{difference(*x[t]):<28}" for t in cr.TARGETS))

    # E
    say("\nE. DOES IT SPILL SALIENCY FROM OBJECTS ONTO THE BACKGROUND BESIDE THEM?")
    say(f"   {'':<44}" + "".join(f"{x:<34}" for x in KINDS))
    truth = np.expm1(d["fixations"].cpu().numpy())  # 1 = the frame's average
    over = lambda y: np.maximum(y, 0) * active
    groups = {"the area of all patches": np.ones_like(total),
              "contextual score above average": over(centre(d["context"]).cpu().numpy()),
              "unary score above average": over(centre(d["unary"]).cpu().numpy()),
              "true fixations": truth}
    out["E"] = {"where": {}, "fixation density": {}, "pairs": {}}
    for name, g in groups.items():
        low = (g[..., None] * kind).sum((1, 2))
        x = [v.mean(cr.ratio((g * kind[..., i]).sum(1), low), low) for i in range(3)]
        out["E"]["where"][name] = {q: dict(share=m, interval=c) for q, (m, c) in zip(KINDS, x)}
        say(f"   {'share of ' + name:<44}" + "".join(f"{show(100 * m, [100 * z for z in c]):<34}" for m, c in x))
    for name in ("the area of all patches", "contextual score above average"):
        x = []
        for i in range(3):
            g = groups[name] * kind[..., i]
            x.append(v.mean(cr.ratio((truth * g).sum(1), g.sum(1)), g.sum(1)))
        out["E"]["fixation density"][name] = {q: dict(times_frame_average=m, interval=c) for q, (m, c) in zip(KINDS, x)}
        label = "fixations there (1 = frame average)" if name.startswith("the area") else "the same, weighted by contextual score"
        say(f"   {label:<44}" + "".join(f"{show(m, c, '{:.2f} [{:.2f}, {:.2f}]'):<34}" for m, c in x))
    say("   What the whole contextual score changes for each kind of pair (gain in ranking accuracy, in points):")
    say(f"   {'one patch / the other':<66}{'blurred map':<28}fixations")
    is_kind = [tensor(kind[..., i]) for i in range(3)]
    spill = {}
    for i, j in ((1, 0), (1, 2), (0, 2), (0, 0), (1, 1), (2, 2)):
        x = gain({"unary": unary, "whole": with_part(total)}, lambda y, t: pair_ranking(d, y, t, is_kind[i], is_kind[j]))["whole"]
        out["E"]["pairs"][f"{KINDS[i]} / {KINDS[j]}"] = dict(x)
        spill[i, j] = x["fixations"]
        say(f"   {KINDS[i] + ' / ' + KINDS[j]:<66}" + "".join(f"{difference(*x[t]):<28}" for t in cr.TARGETS))

    # F
    say("\nF. IS IT ONLY THE MASKS?   Same prototype, two patches, on fixations (50% = chance; last column in points)")
    say("   area only: how much of the surroundings is of that case, nothing from the model.")
    say("   score per neighbour: mean contextual score of the neighbours of that case; the area cannot help it.")
    say("   minus plain average: the same, minus the mean unary score of those neighbours.")
    say(f"   {'part of the surroundings':<28}{'pairs from':<26}{'area only':<24}{'score per neighbour':<24}minus plain average")
    out["F"], own = {}, {}

    def per_neighbour(score, use):
        """same_prototype, with the frame's offset taken over the patches that have such neighbours."""
        w = d["activation"] * tensor(use)
        y = tensor(score)
        y = y - (w * y).sum(1, keepdim=True) / w.sum(1, keepdim=True).clamp_min(1e-12)
        e = {**d, "activation": w}
        return {t: cr.summarise(cr.same_prototype(e, y, t, cr.NEAR[stage]), v.times) for t in cr.TARGETS}

    for name in tested:
        if name not in learned:
            continue
        i = column[name]
        use = amount[..., i]
        area = same_prototype(weight[..., i], use)
        mine = per_neighbour(split[..., i] / np.maximum(weight[..., i], 1e-6), use)
        average = per_neighbour(plain[..., i] / np.maximum(mass[..., i], 1e-6), use)
        own[name] = mine
        out["F"][name] = {"area only": clean(area), "score per neighbour": clean(mine), "minus plain average": {}}
        for q in ("same frame", "other video, same place"):
            x = {t: (mine[t][q]["percent"] - average[t][q]["percent"],
                     cr.interval(mine[t][q]["draws"] - average[t][q]["draws"])) for t in cr.TARGETS}
            out["F"][name]["minus plain average"][q] = x
            cells = [show(z["fixations"][q]["percent"], z["fixations"][q]["interval"]) for z in (area, mine)]
            say(f"   {name:<28}{q:<26}{cells[0]:<24}{cells[1]:<24}{difference(*x['fixations'])}")

    # Verdicts, all on fixations.
    say("")
    for name in ("different objects", ALL_DIFFERENT):
        if name not in learned:
            continue
        # Without the area of the masks (F), so that the masks cannot create a "yes".
        right = own[name]["fixations"]["other video, same place"]["interval"][0] > 50
        say(f"   -> Across {name}: " + (
            "yes: the score of these neighbours points the right way without help from the masks (F)." if right else
            "not shown: without the area of the masks (F), it is not clearly better than chance."))
    better = {q: all(beats["whole score", q, label][1][0] > 0 for label in ("average", "sum"))
              for q in ("other video, same place", "ranking")}
    say("   -> More than smoothing (whole score against both the plain average and the plain sum): " + (
        "yes: better for the same prototype and for the ranking." if all(better.values()) else
        "only for the same prototype at the same place; the ranking is not clearly better." if better["other video, same place"] else
        "only for the ranking; not clearly better for the same prototype at the same place." if better["ranking"] else
        "not shown: equal weights do about as well."))
    say("   -> Spill-over: " + (
        "yes: context makes background beside objects compete wrongly with the objects." if spill[1, 0][1][1] < 0 else
        "no: context also improves the order of objects and the background beside them." if spill[1, 0][1][0] > 0 else
        "not clear: no measurable change in the order of objects and the background beside them."))

    # Frames for the pictures: the highest contextual scores, one per video.
    ranked = np.where(active, total, -np.inf)
    peak = ranked.max(1)
    order, seen, examples = np.argsort(-peak), set(), []
    frame_index = np.flatnonzero(keep)
    for f in order:
        if code[f] not in seen and np.isfinite(peak[f]):
            seen.add(code[f])
            p = int(ranked[f].argmax())
            examples.append((int(frame_index[f]), p, parts[f, p]))
    return out, "\n".join(lines), examples


def pictures(recorder, examples, grid, radius, path, count=12):
    """Check the masks by eye: see the figure title for the colours."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    (H, W), n = grid, min(count, len(examples))
    if n == 0:
        return
    fig, axes = plt.subplots(-(-n // 3), 3, figsize=(15, 3.2 * -(-n // 3)), squeeze=False, constrained_layout=True)
    offsets = [(y, x) for y in range(-radius, radius + 1) for x in range(-radius, radius + 1) if (y, x) != (0, 0)]
    for ax in axes.flat:
        ax.axis("off")
    colours = np.array([[.12, .47, .71], [1, .5, .05], [0, 0, 0]])  # same region, different, unknown
    for ax, (f, p, part) in zip(axes.flat, examples):
        image_path, video, frame = recorder.images[f]
        with Image.open(image_path) as image:
            image = np.asarray(image.convert("RGB"))
        segments, labels, _ = recorder.segmenter(image_path, video, frame)
        cover, is_object = patch_labels(segments, labels, H, W)
        cells = [(p // W + dy, p % W + dx) for dy, dx in offsets]
        inside = np.array([[0 <= y < H and 0 <= x < W for y, x in cells]])
        around = np.array([[min(max(y, 0), H - 1) * W + min(max(x, 0), W - 1) for y, x in cells]])
        w8 = relation(cover, is_object, np.repeat(around, H * W, 0), np.repeat(inside, H * W, 0))[p]
        mix = np.stack([w8[:, :2].sum(1), w8[:, 2:5].sum(1), w8[:, 5]], 1)
        h, w = image.shape[:2]
        ax.imshow(image)
        ax.contour(segments, levels=np.arange(.5, segments.max() + 1), colors="white", linewidths=.8)
        box = lambda y, x, **k: ax.add_patch(plt.Rectangle((x * w / W, y * h / H), w / W, h / H, **k))
        for (y, x), ok, c, m in zip(cells, inside[0], part, mix):
            if ok:
                box(y, x, color=np.clip(m @ colours, 0, 1), alpha=.4, lw=0)
                ax.text((x + .5) * w / W, (y + .5) * h / H, f"{100 * c:+.0f}", ha="center", va="center", fontsize=7, color="white")
        box(p // W, p % W, fill=False, ec="red", lw=2)
        ax.set_title(f"{video}/{frame}  score {part.sum():+.3f}", fontsize=8)
    fig.suptitle("Red: the patch. Blue: same region, orange: different region, black: unlabelled; in between = a mixture by area. "
                 "Numbers: what each neighbour adds, x 100.")
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    import evaluation as ev
    from metrics import prepare_target_last_map
    from model.model import _unwrap_model

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=ev.train_cfg.SUPPORTED_DATASETS, default="dhf1k")
    p.add_argument("--bank-source", choices=ev.train_cfg.BANK_SOURCES, default="dataset")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--stride", type=int, default=32)
    p.add_argument("--gpu", type=int, default=0, help="For the segmentation and the statistics.")
    p.add_argument("--segmenter", default=MODEL, help="Any Mask2Former COCO panoptic model.")
    p.add_argument("--output", default=None)
    args = p.parse_args()
    ev.configure_dataset(args.dataset, args.bank_source)
    root = "evaluation_outputs"
    out_dir = args.output or os.path.join(root, "object_context", args.dataset)
    os.makedirs(out_dir, exist_ok=True)
    ev.OUTPUT_DIR = out_dir
    ev.CHECKPOINT_DECODER_KEYS.setdefault("context_mode", "raw")
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    cache = os.path.join(root, "segments", args.segmenter.split("/")[-1], args.dataset)
    recorder = Recorder(prepare_target_last_map, Segmenter(cache, device, args.segmenter))
    dataset_class, build_model, build_loader = ev.DatasetLoader, ev.build_model, ev.build_val_loader

    def recorded_model(*a, **k):
        model = _unwrap_model(build_model(*a, **k))
        for stage in pc.STAGES:
            block = model.saliency_prediction.fusion_blocks[stage]
            recorder.watch(block, stage)
            pc.attach(block, stage, recorder)
        return model

    def recorded_loader(*a, **k):
        loader, dataset = build_loader(*a, **k)
        return pc.RecordingLoader(loader, recorder), dataset

    ev.DatasetLoader = lambda *a, **k: dataset_class(*a, **{**k, "stride": args.stride})
    ev.build_model, ev.build_val_loader = recorded_model, recorded_loader
    results = ev.evaluate_checkpoint(args.checkpoint, bank_source_arg=args.bank_source)
    recorder.terms.clear()
    recorder.segmenter.model = None
    os.makedirs(out_dir, exist_ok=True)  # may have been deleted during the run
    texts = [f"OBJECT CONTEXT | {args.checkpoint}, epoch {results['checkpoint_epoch']} | {args.dataset}, stride {args.stride} | {args.segmenter}"]
    saved = {}
    for key in sorted(recorder.store, reverse=True):
        print(f"Statistics: {' '.join(key)} ...", flush=True)
        saved[" ".join(key)], text, examples = analyse(recorder, key, device)
        texts.append(text)
        pictures(recorder, examples, recorder.store[key]["grid"], cr.NEAR[key[0]], os.path.join(out_dir, f"examples_{'_'.join(key)}.png"))
    report = "\n\n".join(texts)
    print("\n\n" + report)
    with open(os.path.join(out_dir, "object_context.txt"), "w", encoding="utf-8") as f:
        f.write(report + "\n")
    with open(os.path.join(out_dir, "object_context.json"), "w", encoding="utf-8") as f:
        json.dump({"checkpoint": args.checkpoint, "epoch": results["checkpoint_epoch"], "stride": args.stride,
                   "grouping": "labels weighted by area, no cut-offs", "sets": saved}, f, indent=2, default=float)
    print(f"\nSaved: {out_dir}/object_context.txt, .json and examples_*.png (look at these to check the masks)")


if __name__ == "__main__":
    main()
