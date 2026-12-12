"""Lookup test: how well does cluster identity alone predict saliency? No training.

1. Training set: average ground-truth saliency of the stage-4 patches in each
   temporal cluster and in each visual cluster.
2. Validation set: give each patch its cluster's average and score that map with
   train.validate_one_epoch (the same CC / SIM / NSS code as evaluation.py).
3. Score references the same way: M_pos, a per-location average, and an oracle.

Put this file next to the EDITED evaluation.py (the one with --stage_map_eval
M_tmp) and run from there. It uses evaluation.CHECKPOINT_PATH by default.

    python cluster_lookup_test.py --inspect      # run this first, about 1 batch
    python cluster_lookup_test.py --limit 5      # short end-to-end trial
    python cluster_lookup_test.py                # full test

A patch's cluster is the prototype in its first (strongest) slot. The script
looks for those ids, and for the ground-truth map, in the tensors that pass
through the model. If it cannot tell which tensor to use it stops and lists the
options; choose with --temporal-key, --visual-key and --gt-key.

Details
- Each training frame is scaled to mean saliency 1 before averaging, so every
  frame counts equally and 1.0 means "as salient as an average patch".
- Rarely seen clusters are pulled towards 1.0 (--prior-count pseudo-patches).
  Clusters never seen in training get exactly 1.0.
- Maps are upsampled, blurred and min-max scaled like evaluation.py's gate maps.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import inspect
import json
import os
import re
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

# build_prototype_clusters/ -> src/ (where evaluation.py lives)
_SRC_DIR = Path(__file__).resolve().parents[1]
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))
import evaluation as ev  # noqa: E402

train_cfg = ev.train_cfg

MAPS = {
    "temporal_lookup": "average saliency of the patch's temporal cluster",
    "visual_lookup": "average saliency of the patch's visual cluster",
    "position_lookup": "average saliency at the patch's location (centre bias)",
    "M_pos": "the model's learned position prior",
    "oracle": "ground truth averaged over patches (check / upper reference)",
}
TEMPORAL_NAME = re.compile(r"temporal|tmp|flow|motion", re.I)
INDEX_NAME = re.compile(r"idx|index|indices|assign|cluster|label|topk|(^|[._])ids?($|[._])", re.I)


# ---------------------------------------------------------------- model and data

def load_model(checkpoint_path: str):
    """Same steps as evaluation.evaluate_checkpoint, up to the loaded model."""
    train_cfg.set_seed(ev.SEED)
    backbone_device, head_device = ev._resolve_devices()
    print(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = train_cfg._read_checkpoint(checkpoint_path)
    kwargs = ev.get_model_kwargs()
    saved = checkpoint.get("model_config") or {}
    for key, default in ev.CHECKPOINT_DECODER_KEYS.items():
        kwargs[key] = saved.get(key, default)
    model = ev.build_model(backbone_device, head_device, model_kwargs=kwargs)
    if not ev.TEMPORAL_CONCEPTS_ON:
        raise SystemExit("TEMPORAL_CONCEPTS_ON is False in train.py; this test needs it.")
    temporal_cache = train_cfg.TemporalFlowCache(kwargs["temporal_cache_dir"], model)
    train_cfg._verify_stage4_patch_cluster_bank(model)
    train_cfg._load_model_checkpoint(model, checkpoint, checkpoint_path)
    train_cfg._verify_patch_cluster_checkpoint_metadata(
        model, checkpoint, is_resume=False, checkpoint_path=checkpoint_path
    )
    return model, temporal_cache, head_device


class RecordingLoader:
    """DataLoader wrapper that remembers the batch being processed."""

    def __init__(self, loader, limit: Optional[int] = None):
        self.loader, self.limit = loader, limit
        self.batch, self.yielded = None, 0

    def __getattr__(self, name):
        return getattr(self.loader, name)

    def __len__(self):
        n = len(self.loader)
        return n if self.limit is None else min(n, self.limit)

    def __iter__(self):
        self.yielded = 0
        for batch in self.loader:
            if self.yielded >= len(self):
                return
            self.batch = batch
            self.yielded += 1
            yield batch


def build_loader(directory: str, stride: int) -> DataLoader:
    """evaluation.build_val_loader for any split directory and stride."""
    dataset = ev.DatasetLoader(
        directory, window_len=ev.WINDOW_LEN, stride=stride,
        random_train_sampling=False, return_sample_metadata=True,
    )
    extra = {"prefetch_factor": 4} if ev.NUM_WORKERS > 0 else {}
    return DataLoader(
        dataset, batch_size=ev.BATCH_SIZE, shuffle=False, num_workers=ev.NUM_WORKERS,
        collate_fn=ev.video_saliency_collate_fn, pin_memory=torch.cuda.is_available(), **extra,
    )


# ------------------------------------------------- reading tensors from the model

def walk(obj: Any, path: str) -> Iterator[Tuple[str, torch.Tensor]]:
    """Every tensor in nested dicts, sequences and dataclasses, with its path."""
    if torch.is_tensor(obj):
        yield path, obj
    elif isinstance(obj, dict):
        for key, value in obj.items():
            yield from walk(value, f"{path}.{key}")
    elif isinstance(obj, (list, tuple)):
        for i, value in enumerate(obj):
            yield from walk(value, f"{path}.{i}")
    elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        yield from walk({f.name: getattr(obj, f.name) for f in dataclasses.fields(obj)}, path)


def named_args(function: Callable, args, kwargs) -> Dict[str, Any]:
    try:
        return dict(inspect.signature(function).bind(*args, **kwargs).arguments)
    except (TypeError, ValueError):
        return {**{str(i): a for i, a in enumerate(args)}, **kwargs}


@contextmanager
def intercept(model, loader: RecordingLoader, on_forward: Callable) -> Iterator[None]:
    """Call on_forward(scopes, decoder_output) after every decoder forward.

    scopes holds the inputs and outputs of the model parts that see stage-4
    concepts. A map returned by on_forward replaces the predicted map."""
    core = ev._unwrap_model(model)
    decoder = core.saliency_prediction
    block = ev._gated_blocks(model, ("stage4",))["stage4"]
    forward, priority = decoder.forward, block._source_weighted_priority
    scopes: Dict[str, Any] = {}
    calls = [0]

    def model_in(module, args, kwargs):
        scopes.clear()
        scopes["model_in"] = named_args(module.forward, args, kwargs)

    def concept_out(module, args, output):
        scopes["concept_stage4"] = output

    def wrapped_priority(*args, **kwargs):
        scopes["priority_in"] = named_args(priority, args, kwargs)
        result, token_modality = priority(*args, **kwargs)
        scopes["priority_out"] = result
        scopes["token_modality"] = token_modality
        return result, token_modality

    def wrapped_forward(*args, **kwargs):
        scopes["decoder_in"] = named_args(forward, args, kwargs)
        out = forward(*args, **kwargs)
        calls[0] += 1
        if calls[0] != loader.yielded:
            raise SystemExit(
                f"Forward {calls[0]} ran after batch {loader.yielded} was loaded, so batches and "
                "predictions cannot be matched (validate_one_epoch prefetches or splits batches)."
            )
        scopes["batch"] = loader.batch
        new_map = on_forward(scopes, out)
        return out if new_map is None else ev._with_replaced_map(out, new_map)

    hooks = [
        core.register_forward_pre_hook(model_in, with_kwargs=True),
        core.concept_creations["stage4"].register_forward_hook(concept_out),
    ]
    decoder.forward, block._source_weighted_priority = wrapped_forward, wrapped_priority
    try:
        yield
    finally:
        del decoder.forward, block._source_weighted_priority
        for hook in hooks:
            hook.remove()


def frame_info(scopes: Dict[str, Any]) -> Tuple[int, int, Tuple[int, int]]:
    """(batch size, gated frames, (rows, cols)) of the stage-4 gate."""
    b, t, h, w = scopes["priority_out"]["patch_priority_gate"].shape
    return b, t, (h, w)


def patch_ids(x: torch.Tensor, info, slot: int = 0) -> Optional[torch.Tensor]:
    """Last-frame cluster id of each patch, [B, N], or None if x has another layout.

    Accepts ids laid out as [..., H, W, K], [..., N, K], [..., H, W] or [..., N],
    with leading [B], [B, T] or [B*T], and also [B, K, H, W] / [B, K, N]."""
    batch, frames, (h, w) = info
    n, shape = h * w, tuple(x.shape)
    slots_last = False
    if len(shape) >= 3 and shape[-2:] == (h, w):
        lead, x = shape[:-2], x.reshape(*shape[:-2], n)
    elif len(shape) >= 4 and shape[-3:-1] == (h, w):
        lead, slots_last = shape[:-3], True
    elif len(shape) >= 2 and shape[-1] == n:
        lead = shape[:-1]
    elif len(shape) >= 3 and shape[-2] == n:
        lead, slots_last = shape[:-2], True
    else:
        return None
    if slots_last:
        if slot >= shape[-1]:
            return None
        x = x[..., slot]
    total = 1
    for size in lead:
        total *= size
    if total % batch:
        return None
    rest = total // batch
    x = x.reshape(batch, rest, n)
    if rest == 1 or slots_last or rest == frames:
        return x[:, -1].long()                       # last frame of the window
    return x[:, slot].long() if slot < rest else None  # slots come before the grid


def is_integer(x: torch.Tensor) -> bool:
    return not x.is_floating_point() and not x.is_complex() and x.dtype != torch.bool


def gt_maps(x: torch.Tensor, batch: int) -> Optional[torch.Tensor]:
    """[B, 1, H, W] ground truth of the last frame, or None if x is not map-shaped."""
    if x.ndim not in (3, 4, 5) or x.shape[0] != batch or min(x.shape[-2:]) < 32:
        return None
    if x.ndim == 5 and 1 not in (x.shape[1], x.shape[2]):
        return None                                   # RGB clip
    if x.ndim == 4 and x.shape[1] == 3:
        return None                                   # RGB image
    return x.reshape(batch, -1, *x.shape[-2:])[:, -1:].float()


def describe(x: torch.Tensor) -> str:
    text = f"{str(x.dtype).replace('torch.', ''):8s} {tuple(x.shape)}"
    if is_integer(x) and x.numel():
        text += f"  ids {int(x.min())}..{int(x.max())}, {x.unique().numel()} distinct"
    return text


class Keys:
    """Which tensors hold the temporal ids, the visual ids and the ground truth."""

    def __init__(self, args):
        self.paths = {"temporal": args.temporal_key, "visual": args.visual_key, "gt": args.gt_key}
        self.slots = {"temporal": args.temporal_slot, "visual": args.visual_slot}
        self.resolved = False

    @staticmethod
    def tensors(scopes) -> Dict[str, torch.Tensor]:
        return {p: t for name, value in scopes.items() for p, t in walk(value, name)}

    def resolve(self, scopes, show_all: bool) -> None:
        tensors, info = self.tensors(scopes), frame_info(scopes)
        if show_all:
            print("\nTensors seen in one forward pass:")
            for path, x in tensors.items():
                print(f"  {path}: {describe(x)}")
        options: Dict[str, List[str]] = {}
        for kind in ("temporal", "visual"):
            options[kind] = [
                p for p, x in tensors.items()
                if is_integer(x) and INDEX_NAME.search(p)
                and bool(TEMPORAL_NAME.search(p)) == (kind == "temporal")
                and patch_ids(x, info, self.slots[kind]) is not None
            ]
            if kind == "visual":                      # prefer the stage-4 concept module
                own = [p for p in options[kind] if p.startswith("concept_stage4")]
                options[kind] = own or options[kind]
        options["gt"] = []
        for path, x in tensors.items():
            if path.startswith("batch") and x.is_floating_point():
                maps = gt_maps(x, info[0])
                # A fixation map is (nearly) two-valued; a saliency map is not.
                if maps is not None and maps.unique().numel() > 8:
                    options["gt"].append(path)

        problems = []
        for kind, chosen in self.paths.items():
            if chosen is not None:
                if chosen not in tensors:
                    problems.append(f"--{kind}-key {chosen} does not exist")
                elif kind != "gt" and patch_ids(tensors[chosen], info, self.slots[kind]) is None:
                    problems.append(f"--{kind}-key {chosen} has no per-patch layout")
                elif kind == "gt" and gt_maps(tensors[chosen], info[0]) is None:
                    problems.append(f"--gt-key {chosen} is not a map")
                continue
            found = options[kind]
            read = (
                (lambda p: gt_maps(tensors[p], info[0])) if kind == "gt"
                else (lambda p, k=kind: patch_ids(tensors[p], info, self.slots[k]))
            )
            same = found and all(
                read(p).shape == read(found[0]).shape
                and torch.equal(read(p).cpu(), read(found[0]).cpu()) for p in found[1:]
            )
            if same:
                self.paths[kind] = found[0]
            else:
                listing = "".join(f"\n      {p}: {describe(tensors[p])}" for p in found)
                problems.append(
                    f"--{kind}-key needed: " + (f"several candidates{listing}" if found else "none found")
                )
        print("\nUsing:")
        for kind, path in self.paths.items():
            print(f"  {kind:8s} {path}" + (f"  {describe(tensors[path])}" if path in tensors else ""))
        if problems:
            raise SystemExit(
                "\nCould not settle every input:\n  - " + "\n  - ".join(problems)
                + ("" if show_all else "\nRun with --inspect to list every tensor.")
            )
        self.resolved = True

    def read(self, scopes) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(temporal ids [B,N], visual ids [B,N], patch saliency [B,N] with mean 1)."""
        info = frame_info(scopes)
        values = {}
        for kind, path in self.paths.items():
            values[kind] = find(scopes, path)
        ids = [patch_ids(values[k], info, self.slots[k]).cpu() for k in ("temporal", "visual")]
        saliency = F.adaptive_avg_pool2d(gt_maps(values["gt"], info[0]), info[2]).flatten(1).cpu()
        mean = saliency.mean(1, keepdim=True)
        return ids[0], ids[1], torch.where(mean > 0, saliency / mean.clamp_min(1e-12), 0.0)


def find(scopes, path: str) -> torch.Tensor:
    for candidate, x in walk(scopes[path.split(".")[0]], path.split(".")[0]):
        if candidate == path:
            return x
    raise SystemExit(f"{path} is missing in a later batch.")


# ------------------------------------------------------------------- lookup tables

class Table:
    """Average ground-truth saliency per id."""

    def __init__(self):
        self.total = torch.zeros(0, dtype=torch.float64)
        self.count = torch.zeros(0, dtype=torch.float64)

    def add(self, ids: torch.Tensor, saliency: torch.Tensor) -> None:
        keep = ids >= 0                               # negative = no valid cluster
        ids, saliency = ids[keep], saliency[keep].double()
        if not ids.numel():
            return
        grow = int(ids.max()) + 1 - len(self.total)
        if grow > 0:
            self.total = F.pad(self.total, (0, grow))
            self.count = F.pad(self.count, (0, grow))
        self.total.index_add_(0, ids, saliency)
        self.count.index_add_(0, ids, torch.ones_like(saliency))

    def lookup(self, ids: torch.Tensor, prior: float) -> Tuple[torch.Tensor, int]:
        """Average saliency per id, and how many ids were unseen in training."""
        average = (self.total + prior) / (self.count + prior).clamp_min(1e-12)
        average = torch.where(self.count > 0, average, 1.0)
        known = (ids >= 0) & (ids < len(average))
        safe = ids.clamp(0, max(len(average) - 1, 0))
        values = torch.where(known, average[safe], 1.0)
        unseen = int((~known).sum() + (known & (self.count[safe] == 0)).sum())
        return values.float(), unseen


def run(model, loader, device, temporal_cache, split, output_dir, on_forward) -> Dict[str, float]:
    """One pass of train.validate_one_epoch with on_forward attached."""
    previous = train_cfg.MAP_SAVE_INTERVAL
    train_cfg.MAP_SAVE_INTERVAL = 10**9
    try:
        with torch.no_grad(), intercept(model, loader, on_forward):
            _, metrics, _ = train_cfg.validate_one_epoch(
                model, loader, device, epoch=0, output_dir=output_dir,
                temporal_cache=temporal_cache, temporal_split=split,
            )
    finally:
        train_cfg.MAP_SAVE_INTERVAL = previous
    return metrics or {}


class _Stop(Exception):
    pass


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", default=ev.CHECKPOINT_PATH)
    p.add_argument("--train-dir", default=os.path.join(os.path.dirname(ev.VAL_DATASET_DIR.rstrip("/")), "train"))
    p.add_argument("--train-split", default="train", help="split name in the temporal flow cache")
    p.add_argument("--train-stride", type=int, default=32)
    p.add_argument("--maps", nargs="+", choices=list(MAPS), default=list(MAPS))
    p.add_argument("--prior-count", type=float, default=20.0)
    p.add_argument("--output-dir", default=os.path.join(ev.OUTPUT_DIR, "cluster_lookup"))
    p.add_argument("--reuse-tables", action="store_true", help="skip step 1 and load the saved tables")
    p.add_argument("--limit", type=int, help="use only this many batches per pass (trial run)")
    p.add_argument("--inspect", action="store_true", help="list the tensors of one batch and stop")
    for kind in ("temporal", "visual"):
        p.add_argument(f"--{kind}-key")
        p.add_argument(f"--{kind}-slot", type=int, default=0)
    p.add_argument("--gt-key")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    model, cache, device = load_model(args.checkpoint)
    val_loader = build_loader(ev.VAL_DATASET_DIR, 32)     # stride of evaluation.py
    keys = Keys(args)

    # Settle the inputs on one validation batch before the long training pass.
    def settle(scopes, out):
        keys.resolve(scopes, show_all=args.inspect)
        raise _Stop

    try:
        run(model, RecordingLoader(val_loader, 1), device, cache, ev.TEMPORAL_VAL_SPLIT,
            args.output_dir, settle)
    except _Stop:
        pass
    if not keys.resolved:
        raise SystemExit("The decoder never ran on the first validation batch.")
    if args.inspect:
        return

    # Step 1: tables from the training set.
    # A trial run (--limit) keeps its own file, so it can never pass for the full one.
    name = "tables.pt" if args.limit is None else f"tables_limit{args.limit}.pt"
    tables_path = os.path.join(args.output_dir, name)
    setup = {
        "checkpoint": str(args.checkpoint), "train_dir": args.train_dir,
        "train_stride": args.train_stride, "keys": keys.paths, "slots": keys.slots,
    }
    if args.reuse_tables:
        saved = torch.load(tables_path, weights_only=True)
        if saved["setup"] != setup:
            raise SystemExit(f"{tables_path} was made with other settings: {saved['setup']}")
        tables = {}
        for name, (total, count) in saved["tables"].items():
            tables[name] = Table()
            tables[name].total, tables[name].count = total, count
    else:
        tables = {"temporal": Table(), "visual": Table(), "position": Table()}

        def collect(scopes, out):
            temporal, visual, saliency = keys.read(scopes)
            valid = saliency.sum(1) > 0                # skip frames with an empty map
            position = torch.arange(saliency.shape[1]).expand_as(saliency)
            for name, ids in (("temporal", temporal), ("visual", visual), ("position", position)):
                tables[name].add(ids[valid], saliency[valid])

        train_loader = RecordingLoader(build_loader(args.train_dir, args.train_stride), args.limit)
        print(f"\nStep 1: {len(train_loader)} training batches from {args.train_dir}")
        run(model, train_loader, device, cache, args.train_split, args.output_dir, collect)
        torch.save({"setup": setup, "tables": {k: (t.total, t.count) for k, t in tables.items()}}, tables_path)

    print("\nTraining tables")
    table_stats = {}
    for name, table in tables.items():
        seen = table.count > 0
        if not seen.any():
            raise SystemExit(f"No {name} ids were collected from the training set.")
        average = (table.total[seen] + args.prior_count) / (table.count[seen] + args.prior_count)
        weight = table.count[seen] / table.count[seen].sum()
        centre = (weight * average).sum()
        spread = float((weight * (average - centre) ** 2).sum().sqrt())
        table_stats[name] = {
            "ids_seen": int(seen.sum()), "patches": int(table.count.sum()),
            "lowest_average": float(average.min()), "highest_average": float(average.max()),
            "patch_weighted_std": spread,
        }
        print(f"  {name:8s} {int(seen.sum())} ids seen | {int(table.count.sum())} patches | average "
              f"saliency {float(average.min()):.2f} to {float(average.max()):.2f} | spread {spread:.2f}")
    expected = getattr(train_cfg, "TEMPORAL_EXPECTED_CLUSTERS", None)
    if isinstance(expected, int) and len(tables["temporal"].total) > expected:
        raise SystemExit(
            f"Temporal ids go up to {len(tables['temporal'].total) - 1}, but train.py expects "
            f"{expected} temporal clusters: --temporal-key is the wrong tensor."
        )

    # Steps 2 and 3: score each map on the validation set.
    results = []
    for name in args.maps:
        loader = RecordingLoader(val_loader, args.limit)
        unseen, total = [0], [0]

        def predict(scopes, out, name=name):
            _, _, (h, w) = frame_info(scopes)
            if name == "M_pos":
                values = ev._source_priority_map(scopes["priority_out"], "position")
            else:
                temporal, visual, saliency = keys.read(scopes)
                if name == "oracle":
                    values = saliency
                else:
                    kind = name.split("_")[0]
                    position = torch.arange(h * w).expand_as(saliency)
                    ids = {"temporal": temporal, "visual": visual, "position": position}[kind]
                    values, new = tables[kind].lookup(ids, args.prior_count)
                    unseen[0] += new
                    total[0] += ids.numel()
            return ev._patch_map_to_saliency(values.reshape(-1, h, w), out["saliency_map"])

        ev.SOURCE_MAP_CHECK.clear()
        ev.SOURCE_MAP_CHECK.update(frames=0, flat_frames=0, mean_mismatch_frames=0,
                                   min_weight=float("inf"), max_weight=0.0)
        print(f"\nScoring {name}: {MAPS[name]}")
        metrics = run(model, loader, device, cache, ev.TEMPORAL_VAL_SPLIT, args.output_dir, predict)
        if name == "M_pos" and ev.SOURCE_MAP_CHECK["mean_mismatch_frames"]:
            print("  WARNING: M_pos could not be recovered reliably (see evaluation.py's scale check).")
        share = unseen[0] / total[0] if total[0] else 0.0
        results.append({"map": name, **{m: float(metrics[m]) for m in ("CC", "SIM", "NSS")},
                        "patches_with_unseen_cluster": round(share, 5)})

    print("\n" + f"{'map':17s}{'CC':>8s}{'SIM':>8s}{'NSS':>8s}   unseen")
    for r in results:
        print(f"{r['map']:17s}{r['CC']:8.4f}{r['SIM']:8.4f}{r['NSS']:8.4f}   {100 * r['patches_with_unseen_cluster']:.2f}%")
    by_name = {r["map"]: r for r in results}
    if "oracle" in by_name and by_name["oracle"]["CC"] < max(r["CC"] for r in results):
        print("WARNING: the oracle is not the best map, so --gt-key is probably wrong. Do not use these scores.")
    if args.limit is not None:
        print(f"Trial run on {args.limit} batches per pass: do not report these numbers.")

    suffix = "" if args.limit is None else f"_limit{args.limit}"
    with open(os.path.join(args.output_dir, f"results{suffix}.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    with open(os.path.join(args.output_dir, f"results{suffix}.json"), "w") as f:
        json.dump({"setup": setup, "prior_count": args.prior_count, "limit": args.limit,
                   "tables": table_stats, "results": results}, f, indent=2)
    print(f"Saved to {args.output_dir}")


if __name__ == "__main__":
    main()
