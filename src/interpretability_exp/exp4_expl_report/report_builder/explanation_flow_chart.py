"""Rule-based explanation of one salient patch, following the stage-4 flow chart.

explanation_report.py builds one `info` dict per salient patch (flow_chart_info)
and calls explain_patch(info, outdir). The result is short structured text plus
two score-map images, shown in the report's Explanation panel.

Flow chart
----------
0. Faithfulness  Does the stage-4 gate rank this patch about as high as its
                 saliency? If not, say which decoder stage sets its rank.
1. Selection     Rank every term of the stage-4 gate together (each visual
                 concept, each temporal concept, position) by its share of the
                 patch's gate. Keep the largest until they cover KEEP_CUMULATIVE,
                 plus any single term >= KEEP_SINGLE. Everything else is dropped.
2. Concepts      For each kept concept: its pattern, why it carries the priority
                 (a higher-activation concept with low learned saliency is named),
                 and its unary/contextual percentiles vs. its typical values.
3. Comparison    Factor tables (this patch, frame average, peak) for the strong concept
                 sources, each with a map of what separates the patch from the others, beside
                 the visual, temporal and position contribution maps and their sum.
4. Position      Learned prior M_pos vs. the dataset statistic for the location.
5. Peers         Less salient patches of the frame that share a kept concept:
                 does the stage-4 gate rank this patch higher, and which term
                 accounts for the gap? If not, which earlier stage does.

Score maps
----------
For bank b and cell p, with r(p,k) = the slot's share of the bank's decoder
priority at p (the "share" in concept_shares; the softmax of
(u + lambda*c)/tau + log a over the cell's slots):

    unary map      U_b(p) = sum_k r(p,k) * unary(p,k)
    contextual map C_b(p) = sum_k r(p,k) * contextual(p,k)

i.e. the scores of the concepts the model actually weights at p. lambda and tau
only rescale these maps, so they are not needed. frame_score_maps() computes
them once per frame from the decoder slot table; they are saved in report.json
so saved reports can be rebuilt without the model.

Input schema (shares 0-1, percentiles 0-100, gates in frame-average units)
------------------------------------------------------------------------
info = {
  "anchor_id": 123, "cell": [2, 4], "saliency_pct": 100.0, "saliency_value": 10.522,
  "gate": {"value": 1.11, "rank": 24, "out_of": 84,
           "sources": {"visual": 0.51, "temporal": 0.09, "position": 0.51},
           "stages": {"stage1": {"value": 1.0, "rank": 27}, ..., "stage4": {...}}},
  "category_shares": {"visual": .46, "temporal": .08, "position": .46} or None,
  "concepts": {"visual": [concept, ...], "temporal": [concept, ...]},
      concept = {"id": 45, "activation": 0.34, "bank_share": 0.97, "patch_share": 0.45,
                 "unary_pct": 82, "context_pct": 86,
                 "typical_unary": (90, 4) or None, "typical_context": (92, 3) or None,
                 "title": str or None, "description": str or None, "semantic": str or None,
                 "matched": bool, "direction": str or None, "speed_pct": float or None}
  "position": {"m_pos": 2.72, "m_pos_rank": 10, "out_of": 84, "block": "top-left",
               "block_pct": (56, 29) or None},
  "peers": {"visual": {45: [peer, ...]}, "temporal": {...}},
      peer = {"cell": [2, 5], "saliency_pct": 95, "saliency_value": 4.77,
              "gate": {"value": 3.2, "sources": {...}, "stages": {...}}}
  "maps": the frame's frame_score_maps() result (or None),
  "frame_file": "frame.png",
}
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
from PIL import Image

KEEP_CUMULATIVE = 0.80     # keep gate terms until they cover this share of the patch's gate
KEEP_SINGLE = 0.20         # ...and any single term at least this large
MIN_TERM = 0.05            # never keep a term below this share
FAITHFUL_MARGIN = 15       # gate rank percentile may trail the saliency percentile by this much
TYPICAL_Z = 1.5            # |z| beyond this counts as above/below the concept's typical value
TIE_MARGIN = 0.05          # relative gate difference treated as a tie
MAX_CONCEPTS = 2           # concept sections shown
MAX_PEER_LINES = 2         # failure lines shown in the peer section
MAP_DIR = "explanation"    # images, relative to the report directory
LETTER = {"visual": "P", "temporal": "T"}
STAGES = ("stage1", "stage2", "stage3", "stage4")


# ----------------------------------------------------------------- helpers

def _ord(value):
    n = int(round(value))
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


NUMBER_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}


def _pct(share):
    return f"{100 * share:.0f}%"


def _cell(cell):
    return f"({cell[0]}, {cell[1]})"


def _rank_pct(rank, n):
    return 100.0 * (1 - (rank - 1) / max(n - 1, 1))


def _name(source, cid):
    return f"{LETTER[source]}{cid}"


def _grid(values):
    """JSON grid (None = missing) -> float array (nan = missing)."""
    return np.array([[np.nan if v is None else float(v) for v in row] for row in values], dtype=np.float64)


def _json_grid(array):
    return [[None if not math.isfinite(v) else round(float(v), 6) for v in row] for row in np.asarray(array)]


def _vs_typical(value, typical):
    if value is None or not typical or typical[1] in (None, 0):
        return None
    z = (value - typical[0]) / typical[1]
    return "below" if z <= -TYPICAL_Z else "above" if z >= TYPICAL_Z else "typical"


# ----------------------------------------------------------------- frame maps

MIN_FIT_R2 = 0.98          # the fitted (lambda, tau) must reproduce the decoder priorities this well


def fit_priority_logit(groups):
    """Recover 1/tau and lambda/tau from the decoder's own priorities.

    In one cell and bank, priority(p,k) = w_s(p) * exp(z(p,k)) / Z with
    z = (u + lambda*c)/tau + log a. Within a cell w_s(p) and Z are constants, so
    after removing each cell's mean:  (log priority - log a)' = u'/tau + c'*lambda/tau.
    Least squares over all cells of the frame; returns (lambda, tau, r2) or None."""
    ys, us, cs = [], [], []
    for group in groups:
        if len(group) < 2:
            continue
        y = np.log([s["priority"] for s in group]) - np.log([s["activation"] for s in group])
        u = np.array([s["unary"] for s in group], dtype=np.float64)
        c = np.array([s["contextual"] for s in group], dtype=np.float64)
        ys.append(y - y.mean()); us.append(u - u.mean()); cs.append(c - c.mean())
    if len(ys) < 3:
        return None
    y, X = np.concatenate(ys), np.stack([np.concatenate(us), np.concatenate(cs)], axis=1)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    total = float((y ** 2).sum())
    r2 = 1 - float(((y - X @ coef) ** 2).sum()) / total if total > 0 else 0.0
    if coef[0] <= 0:
        return None
    return float(coef[1] / coef[0]), float(1 / coef[0]), r2


def frame_score_maps(score_table, gates, grid, lam=None, tau=None, weights=None):
    """All maps of one frame on the stage-4 grid, for the explanation. JSON-ready.

    Per concept bank, with z(p,k) = (u + lambda*c)/tau + log a over the cell's valid
    slots and r(p,k) = softmax_k z (the slot's share of the bank's priority at p):
        unary, contextual        sum_k r*u, sum_k r*c (raw score units)
        unary_part, context_part sum_k r*u/tau, sum_k r*lambda*c/tau
        match_part               sum_k r*log a
        spread                   -sum_k r*log r
        logit                    the four parts' sum = logsumexp_k z(p,k)  (exact)
    Frame-level: contributions w_c*M_c, gate (their sum), saliency (per-cell final
    saliency), reliance w_c (source weights), stage3_gate.

    lam / tau: the model's values; None fits them per bank from the priorities
    (fit_priority_logit); the logit-based maps are kept only if the fit reproduces them.
    weights: {"visual"|"temporal"|"position": HxW source weights}."""
    h, w = map(int, grid)
    out = {"available": False, "grid": [h, w],
           "definition": ("logit = logsumexp over the cell's concept slots of (u + lambda*c)/tau + log a, split "
                          "exactly into unary, contextual, match (log a) and spread parts")}
    for source in LETTER:
        cells = {}
        for (row, col), slots in (score_table or {}).items():
            group = [s for s in slots or [] if s["source"] == source and s.get("valid")
                     and all(s.get(k) is not None for k in ("priority", "unary", "contextual"))
                     and s["priority"] > 0]
            if group and 0 <= row < h and 0 <= col < w:
                cells[(row, col)] = group
        if not cells:
            continue
        kinds = ("unary", "contextual", "unary_part", "context_part", "match_part", "spread", "logit")
        maps = {kind: np.full((h, w), np.nan) for kind in kinds}
        with_a = [[s for s in g if (s.get("activation") or 0) > 0] for g in cells.values()]
        if lam is not None and tau is not None:
            logit = {"available": True, "lambda": float(lam), "tau": float(tau), "source": "configured"}
        else:
            fit = fit_priority_logit(with_a)
            if fit is None:
                logit = {"available": False, "reason": "too few cells with two or more active slots to fit lambda, tau"}
            else:
                logit = {"lambda": fit[0], "tau": fit[1], "fit_r2": fit[2], "source": "fitted from decoder priorities",
                         "available": fit[2] >= MIN_FIT_R2}
                if not logit["available"]:
                    logit["reason"] = (f"fitted lambda/tau reproduce the priorities with R² {fit[2]:.3f} only; "
                                       "set the model's values (PRIORITY_LAMBDA, PRIORITY_TAU)")
        for (row, col), group in cells.items():
            r = np.array([s["priority"] for s in group], dtype=np.float64)
            r /= r.sum()
            u = np.array([s["unary"] for s in group], dtype=np.float64)
            c = np.array([s["contextual"] for s in group], dtype=np.float64)
            maps["unary"][row, col], maps["contextual"][row, col] = float(r @ u), float(r @ c)
            a = np.array([s.get("activation") or 0 for s in group], dtype=np.float64)
            if logit["available"] and (a > 0).all():
                lam_, tau_ = logit["lambda"], logit["tau"]
                z = (u + lam_ * c) / tau_ + np.log(a)
                q = np.exp(z - z.max()); q /= q.sum()          # = r when the priorities follow z
                parts = {"unary_part": q @ (u / tau_), "context_part": q @ (lam_ * c / tau_),
                         "match_part": q @ np.log(a), "spread": -(q @ np.log(np.maximum(q, 1e-300)))}
                for kind, value in parts.items():
                    maps[kind][row, col] = float(value)
                maps["logit"][row, col] = float(sum(parts.values()))   # = logsumexp_k z
        bank = {kind: _json_grid(m) for kind, m in maps.items() if np.isfinite(m).any()}
        bank["logit_parameters"] = logit
        out[source] = bank
        out["available"] = True
    terms = (gates or {}).get("sources") or {}
    if terms:   # w_c * M_c, gate units (they add up to the gate; 1.0 = frame average)
        out["contributions"] = {name: _json_grid(term) for name, term in terms.items()}
    if (gates or {}).get("total") is not None:
        out["gate"] = _json_grid(gates["total"])
    if (gates or {}).get("saliency") is not None:
        out["saliency"] = _json_grid(gates["saliency"])
    stage3 = ((gates or {}).get("stages") or {}).get("stage3") or {}
    if stage3.get("available") and stage3.get("map") is not None:
        out["stage3_gate"] = _json_grid(stage3["map"])
    if weights:
        out["reliance"] = {name: _json_grid(grid_) for name, grid_ in weights.items() if grid_ is not None}
    return out


# ----------------------------------------------------------------- map images

HEATMAP_ALPHA = 0.5        # same opacity as the report's saliency overlay
PANEL_WIDTH = 560          # pixels per map image


def _jet(t):
    """OpenCV-style JET for t in [0, 1] (same as explanation_report.jet_colormap)."""
    t = np.clip(t, 0.0, 1.0)
    return np.stack([np.clip(1.5 - 4.0 * np.abs(t - c), 0.0, 1.0) for c in (0.75, 0.5, 0.25)], axis=-1)


def smooth_to(values, width, height):
    """Smooth display version of a cell grid at (height, width): cubic upsampling and a
    Gaussian blur of about a third of a cell, so the map reads like the saliency overlay
    instead of a mosaic of cells. Display only: ranks and text use the raw grid."""
    values = np.asarray(values, dtype=np.float64)
    gh, gw = values.shape
    try:
        from scipy.ndimage import gaussian_filter, zoom
        big = zoom(values, (height / gh, width / gw), order=3, mode="nearest", grid_mode=True)[:height, :width]
        big = gaussian_filter(big, sigma=(0.35 * height / gh, 0.35 * width / gw), mode="nearest")
        if big.shape == (height, width):
            return big
    except ImportError:
        pass
    resample = getattr(getattr(Image, "Resampling", Image), "BICUBIC")
    return np.asarray(Image.fromarray(values.astype(np.float32), mode="F").resize((width, height), resample),
                      dtype=np.float64)


# ----------------------------------------------------------------- frame maps and agreement

TOP_FRACTION = 0.10        # "salient region" = this share of the frame's cells
REGION_CLOSE, REGION_SAME = 6 / 8, 4 / 8   # overlap needed for "closely matches" / "same region"


def render_heatmap(frame, values, out_path, limits=None, alpha=HEATMAP_ALPHA):
    """A smooth JET heatmap of a cell grid over the frame (no boxes or text); returns (low, high)."""
    values = np.asarray(values, dtype=np.float64)
    finite = values[np.isfinite(values)]
    if not finite.size:
        raise ValueError("map has no finite values")
    fw, fh = frame.size
    low, high = limits if limits else (float(finite.min()), float(finite.max()))
    smooth = smooth_to(np.where(np.isfinite(values), values, finite.min()), fw, fh)
    t = np.full(smooth.shape, 0.5) if high <= low else (smooth - low) / (high - low)
    base = np.asarray(frame, dtype=np.float64) / 255.0
    Image.fromarray(np.rint(np.clip((1 - alpha) * base + alpha * _jet(t), 0, 1) * 255).astype(np.uint8)).save(out_path)
    return low, high


def frame_card_grids(maps):
    """{map key: (grid, scale group)}: the source contributions w_c*M_c and the stage-4 gate."""
    grids = {}
    for name, grid in ((maps or {}).get("contributions") or {}).items():
        grids[f"{name}_contribution"] = (_grid(grid), "gate")
    if (maps or {}).get("gate"):
        grids["gate"] = (_grid(maps["gate"]), "gate")
    return grids


def render_frame_maps(maps, frame_path, outdir, alpha=HEATMAP_ALPHA):
    """Render the frame's contribution and gate maps once: {key: {"file", "low", "high"}}.
    All share one range (0 to the gate's maximum), so the contributions add up by eye."""
    grids = frame_card_grids(maps)
    if not grids:
        return {}
    with Image.open(frame_path) as source:
        frame = source.convert("RGB")
    frame = frame.resize((PANEL_WIDTH, max(1, round(frame.height * PANEL_WIDTH / frame.width))))
    gate_max = max(float(np.nanmax(g)) for g, group in grids.values() if group == "gate") \
        if any(group == "gate" for _, group in grids.values()) else None
    images = {}
    (Path(outdir) / MAP_DIR).mkdir(parents=True, exist_ok=True)
    for key, (grid, group) in grids.items():
        limits = (0.0, gate_max) if group == "gate" else None
        rel = Path(MAP_DIR) / f"frame_{key}.png"
        try:
            low, high = render_heatmap(frame, grid, Path(outdir) / rel, limits, alpha)
        except ValueError:
            continue
        images[key] = {"file": rel.as_posix(), "low": low, "high": high}
    return images


def _top(values, k):
    flat = np.where(np.isfinite(values), values, -np.inf).ravel()
    return set(np.argsort(-flat, kind="stable")[:k].tolist())


def agreement_lines(info):
    """Step 9 text: region overlap of the stage-4 gate with the final saliency, graded
    wording, attribution of the difference, and the patch line."""
    maps = info.get("maps") or {}
    if not maps.get("gate") or not maps.get("saliency"):
        return []
    S, G = _grid(maps["saliency"]), _grid(maps["gate"])
    n = int(np.isfinite(S).sum())
    k = max(1, int(round(TOP_FRACTION * n)))
    salient = _top(S, k)
    overlap = len(salient & _top(G, k))
    peak = int(np.nanargmax(S))
    peak_rank = int(1 + (G.ravel() > G.ravel()[peak]).sum())
    if overlap >= REGION_CLOSE * k and peak_rank == 1:
        case = "close"
        lines = ["In this frame, the concept-based gate and the model's final saliency agree: they pick out the same "
                 f"salient region and the same most salient location ({overlap} of the {k} most salient locations "
                 "are shared)."]
    elif overlap >= REGION_SAME * k or peak_rank <= 3:
        case = "region"
        lines = ["The concept-based gate finds the same salient region as the model's final saliency, but ranks the "
                 f"locations inside it differently ({overlap} of the {k} most salient locations are shared; the most "
                 f"salient location is the gate's {_ord(peak_rank)})."]
    else:
        case = "differs"
        lines = ["In this frame, the model's final saliency differs substantially from the concept-based gate, so the "
                 f"concepts explain only part of where the model looks (only {overlap} of the {k} most salient "
                 "locations are shared)."]
    if case != "close":
        s3 = maps.get("stage3_gate")
        s3_overlap = len(salient & _top(_grid(s3), k)) if s3 else None
        if s3_overlap is not None and s3_overlap > overlap:
            lines.append("The differences come from after the concept-based gate, mostly from a later refinement "
                         f"step that is not explained by concepts (it shares {s3_overlap} of the {k} most salient "
                         "locations with the final saliency).")
        else:
            lines.append("The differences come from parts of the decoder outside the concept-based gate.")
    cell = tuple(info["cell"])
    if math.isfinite(S[cell]) and math.isfinite(G[cell]):
        rank = int(1 + (S > S[cell]).sum())
        lines.append(f"This patch: gate {G[cell]:.2f}× the frame average; final saliency rank {rank} of {n} "
                     f"(top {max(1, math.ceil(100 * rank / n))}% of the frame).")
    return lines


# ----------------------------------------------------------------- comparison view

LN2 = math.log(2)
SOURCE_COLOURS = {"visual": "#146b67", "temporal": "#4b4fc4", "position": "#c48a1c"}   # as the report's bars
TABLE_MIN_SHARE = KEEP_SINGLE   # a concept source gets a table if it carries at least this share of the gate
SIMILAR_BITS = 1.0              # patches within 2x of this one count as "similar saliency"
FACTORS = ("unary", "contextual", "match", "weight", "scores")
FACTOR_WORDS = {   # (table label, "more" clause, "less" clause, short name, colour on the map, description)
    "unary": ("Concepts' unary saliency", "its concepts have a higher unary saliency",
              "its concepts have a lower unary saliency", "concepts' unary saliency", "#d9534f",
              "The standalone saliency of the concepts matched to the patch."),
    "contextual": ("Concepts' contextual saliency", "its concepts have a higher contextual saliency",
                   "its concepts have a lower contextual saliency", "concepts' contextual saliency", "#f0ad4e",
                   "The saliency of the concepts matched to the patch, relative to the concepts matched to the other "
                   "patches in the frame."),
    "match": ("Concept activation", "it resembles its matched prototypes more closely",
              "it resembles its matched prototypes less closely", "concept activation", "#5bc0de",
              "How closely the patch resembles its matched prototypes."),
    "weight": ("Weight on {bank} concepts", "the model relies more on {bank} concepts here",
               "the model relies less on {bank} concepts here", "weight on {bank} concepts", "#9b59b6",
               "How much the model relies on {bank} concepts at the patch, rather than on the other sources."),
    "scores": ("Concept scores", "its concept scores are higher", "its concept scores are lower",
               "concept scores", "#d9534f",
               "The concepts' unary and contextual saliency and their activation, combined."),
}


def _cell_value(grid, cell):
    if not grid:
        return None
    v = _grid(grid)[tuple(cell)]
    return float(v) if math.isfinite(v) else None


def _percentile(grid, cell):
    """Midrank percentile (0-100) of a cell's value within the frame."""
    values = grid[np.isfinite(grid)]
    v = grid[tuple(cell)]
    if not values.size or not math.isfinite(v):
        return None
    return float(100 * ((values < v).sum() + 0.5 * (values == v).sum()) / values.size)


def _cell_of(index, shape):
    return tuple(int(x) for x in np.unravel_index(int(index), shape))


def cell_top_prototypes(score_table, k=3):
    """{bank: {"r,c": [[prototype_id, activation], ...]}}: each cell's top-k active decoder concept
    slots by activation (the concepts whose scores feed the priority)."""
    out = {}
    for bank in LETTER:
        cells = {}
        for (row, col), slots in (score_table or {}).items():
            group = [s for s in slots or [] if s["source"] == bank and s.get("valid") and s.get("activation") is not None]
            group.sort(key=lambda s: -s["activation"])
            if group:
                cells[f"{row},{col}"] = [[int(s["prototype_id"]), round(float(s["activation"]), 4)] for s in group[:k]]
        if cells:
            out[bank] = cells
    return out


def reference_cells(maps, cell):
    """The frame's peak (highest stage-4 gate), unless it is this patch."""
    gate = _grid(maps["gate"])
    flat = np.where(np.isfinite(gate), gate, -np.inf).ravel()
    peak = _cell_of(int(flat.argmax()), gate.shape)
    return {"peak": peak if peak != tuple(cell) else None}


def factor_grids(maps, bank):
    """Per-cell log2 factors of the bank's contribution. For every cell
        log2 contribution = unary + contextual + match + weight + (frame constant),
    so differences between cells, or from the frame average, are exact. "match" includes the
    small several-concept support term. Without lambda/tau the concept part is one "scores" factor."""
    contributions = (maps.get("contributions") or {}).get(bank)
    if not contributions:
        return None
    term = _grid(contributions)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = {"total": np.where(term > 0, np.log2(term), np.nan)}
        reliance = (maps.get("reliance") or {}).get(bank)
        if reliance:
            w = _grid(reliance)
            out["weight"] = np.where(w > 0, np.log2(w), np.nan)
        b = maps.get(bank) or {}
        if all(b.get(k) for k in ("unary_part", "context_part", "match_part", "spread")):
            out["unary"] = _grid(b["unary_part"]) / LN2
            out["contextual"] = _grid(b["context_part"]) / LN2
            out["match"] = (_grid(b["match_part"]) + _grid(b["spread"])) / LN2
        elif "weight" in out:
            out["scores"] = out["total"] - out["weight"]          # exact remainder
    return out


def robustness(grids, bank, cell):
    """Against every other patch of the frame: which factor separates it from this patch most.

    Returns (category grid, counts). Categories: a factor key, "similar" (within 2x of this
    patch), "self", or None (unreadable)."""
    keys = [k for k in FACTORS if k in grids]
    shape = grids["total"].shape
    category = np.full(shape, None, dtype=object)
    counts = {"less": {}, "more": {}, "similar": 0}
    me = grids["total"][tuple(cell)]
    if not math.isfinite(me) or not keys:
        return None, counts
    for r in range(shape[0]):
        for c in range(shape[1]):
            if (r, c) == tuple(cell):
                category[r, c] = "self"
                continue
            total = me - grids["total"][r, c]
            if not math.isfinite(total):
                continue
            if abs(total) < SIMILAR_BITS:
                category[r, c] = "similar"
                counts["similar"] += 1
                continue
            sign = 1 if total > 0 else -1
            diffs = {k: grids[k][tuple(cell)] - grids[k][r, c] for k in keys}
            best = max(diffs, key=lambda k: sign * diffs[k])
            category[r, c] = best
            side = counts["less" if total > 0 else "more"]
            side[best] = side.get(best, 0) + 1
    return category, counts


def comparison_table(maps, bank, cell, refs, concepts=(), grids=None):
    """Rows of the bank's factor table: this patch, the frame average and the peak."""
    b = maps.get(bank) or {}
    peak = refs.get("peak")
    columns = [("This patch", tuple(cell)), ("Frame average", None)] + ([("Peak (P)", peak)] if peak else [])
    unary, context = (_grid(b[k]) if b.get(k) else None for k in ("unary", "contextual"))
    contributions = (maps.get("contributions") or {}).get(bank)
    reliance = (maps.get("reliance") or {}).get(bank)
    rows = []

    def geo_mean(grid, transform=lambda g: g):
        g = transform(grid)
        g = g[np.isfinite(g) & (g > 0)]
        return float(np.exp(np.mean(np.log(g)))) if g.size else None

    def row(key, why, at_cell, average):
        values = [at_cell(c) if c is not None else average for _, c in columns]
        if any(v is not None for v in values):
            rows.append({"label": FACTOR_WORDS[key][0].format(bank=bank), "why": why,
                         "values": [v if v is not None else "n/a" for v in values]})

    tops = ((maps.get("top_prototypes") or {}).get(bank)) or {}
    stats = ((maps.get("prototype_saliency") or {}).get(bank)) or {}
    letter = LETTER[bank]

    def proto_line(pid, act, stat):
        sal = f" · {stat['mean']:.0f}±{stat['std']:.0f}" if stat and stat.get("mean") is not None else ""
        return f"{letter}{pid} · {act:.2f}{sal}"

    own = [{"id": x["id"], "activation": x.get("activation"),
            "typical_saliency": ({"mean": x["typical_saliency"][0], "std": x["typical_saliency"][1]}
                                 if x.get("typical_saliency") else None)} for x in concepts]

    def proto_lines(c):
        if c is None:
            return ["—"]
        if f"{c[0]},{c[1]}" in tops:
            return [proto_line(pid, act, stats.get(str(pid))) for pid, act in tops[f"{c[0]},{c[1]}"]]
        if tuple(c) == tuple(cell) and own:     # older reports: this patch from its explanation inputs
            return [proto_line(x["id"], x.get("activation") or 0, x.get("typical_saliency")) for x in own]
        return ["n/a (prepare the report again)"]

    values = [proto_lines(c) for _, c in columns]
    if any(v and v[0] not in ("—", "n/a (prepare the report again)") for v in values):
        rows.append({"label": f"Top-3 {bank} prototypes (activation · graph saliency)", "lines": True,
                     "why": ("The three most activated prototypes at this location, with their activation and how salient "
                             "their patches in the prototype graph usually are (mean ± std saliency percentile, each "
                             "within its own frame)."),
                     "values": values})
    if unary is not None:
        row("unary", FACTOR_WORDS["unary"][5] + " Shown as a percentile within this frame.",
            lambda c: (f"{_ord(p)} pct" if (p := _percentile(unary, c)) is not None else None), "50th pct")
    if context is not None:
        row("contextual", FACTOR_WORDS["contextual"][5] + " Shown as a percentile within this frame.",
            lambda c: (f"{_ord(p)} pct" if (p := _percentile(context, c)) is not None else None), "50th pct")
    if b.get("match_part"):
        match = _grid(b["match_part"])
        avg = geo_mean(match, np.exp)
        row("match", FACTOR_WORDS["match"][5] + " Average activation, from 0 to 1.",
            lambda c: (f"{math.exp(v):.2f}" if (v := _cell_value(b["match_part"], c)) is not None else None),
            None if avg is None else f"{avg:.2f}")
    if reliance:
        avg = geo_mean(_grid(reliance))
        row("weight", FACTOR_WORDS["weight"][5].format(bank=bank) + " Source weight w, from 0 to 1.",
            lambda c: (f"{v:.2f}" if (v := _cell_value(reliance, c)) is not None else None),
            None if avg is None else f"{avg:.2f}")
    avg = geo_mean(_grid(contributions)) if contributions else None
    rows.append({"label": f"{bank.capitalize()} contribution", "total": True,
                 "why": "The source's share of the stage-4 gate, in multiples of the frame average (1.0 = average). The frame-average column uses geometric means.",
                 "values": [(f"{v:.2f}×" if (v := _cell_value(contributions, c)) is not None else "n/a") if c is not None
                            else (f"{avg:.2f}×" if avg is not None else "n/a") for _, c in columns]})
    out = {"bank": bank, "title": f"What drives the {bank} contribution here", "colour": SOURCE_COLOURS[bank],
           "columns": [f"{name} {_cell(c)}" if c is not None else name for name, c in columns], "rows": rows,
           "factor_map": None}
    if grids:
        category, counts = robustness(grids, bank, cell)
        if category is not None:
            used = sorted({k for side in ("less", "more") for k in counts[side]},
                          key=lambda k: -(counts["less"].get(k, 0) + counts["more"].get(k, 0)))
            out["factor_map"] = {
                "cells": [[category[r, c] for c in range(category.shape[1])] for r in range(category.shape[0])],
                "legend": [{"key": k, "label": FACTOR_WORDS[k][3].format(bank=bank).capitalize(),
                            "colour": FACTOR_WORDS[k][4], "description": FACTOR_WORDS[k][5].format(bank=bank),
                            "count": counts["less"].get(k, 0) + counts["more"].get(k, 0)} for k in used]
                          + ([{"key": "similar", "label": "Similar (within 2×)", "colour": "#b8c2ca",
                               "description": f"Patches whose {bank} contribution is within a factor of 2 of this "
                                              "patch's; they are not counted.",
                               "count": counts["similar"]}] if counts["similar"] else []),
                "title": "What separates this patch from each other patch"}
    return out


def comparison_view(info, kept):
    """Left: factor tables for the strong concept sources (this patch, frame average, peak), each with
    a dominant-factor map. Right: visual, temporal and
    position contribution maps and their sum (the stage-4 gate). This patch and the peak are marked everywhere."""
    maps, images = info.get("maps") or {}, info.get("map_images") or {}
    if not maps.get("gate") or not maps.get("contributions"):
        return None
    cell = tuple(info["cell"])
    refs = reference_cells(maps, cell)
    gate = info.get("gate") or {}
    sources = gate.get("sources") or {}
    tables = []
    for bank in LETTER:
        share = (sources.get(bank) or 0) / gate["value"] if gate.get("value") else 0
        if (share >= TABLE_MIN_SHARE or any(t["kind"] == bank for t in kept)) and \
                (maps.get("contributions") or {}).get(bank):
            tables.append(comparison_table(maps, bank, cell, refs, info["concepts"].get(bank) or [],
                                           factor_grids(maps, bank)))
    cards = []
    for name in ("visual", "temporal", "position"):
        key = f"{name}_contribution"
        if key not in images:
            continue
        cards.append({"key": name, "title": f"{name.capitalize()} contribution",
                      "formula": {"visual": "w_vis·M_vis", "temporal": "w_tmp·M_tmp", "position": "w_pos·M_pos"}[name],
                      "image": images[key]["file"], "colour": SOURCE_COLOURS[name],
                      "highlight": any(t["bank"] == name for t in tables)})
    combined = None
    if "gate" in images:
        terms = " + ".join(f"{k} {v:.2f}" for k, v in sources.items())
        lines = [l for l in agreement_lines(info) if not l.startswith("This patch:")]
        combined = {"title": "Combined concept and position saliency (stage-4 gate)", "image": images["gate"]["file"],
                    "value": f"{gate['value']:.2f}×" if gate.get("value") is not None else "n/a",
                    "note": (f"For this patch: {terms} = {gate['value']:.2f} times the frame average."
                             if terms else ""),
                    "lines": lines}
    return {"grid": maps.get("grid"), "frame": info.get("frame_file", "frame.png"),
            "marks": {"this": list(cell), **({"peak": list(refs["peak"])} if refs.get("peak") else {})},
            "tables": tables, "maps": cards, "combined": combined,
            "legend": ("All four maps use the same colour scale (from 0 to the maximum of the combined map), so the "
                       "three contribution maps add up to the combined map. White box: this patch. P: the patch with "
                       "the highest combined saliency in this frame. The \"Frame average\" column compares this patch "
                       "with the frame's average patch (geometric mean), so no single reference patch is picked.")}


# ----------------------------------------------------------------- flow steps

def check_faithfulness(info):
    """Step 0. faithful: the stage-4 gate rank keeps up with the saliency percentile."""
    gate = info["gate"]
    n = gate["out_of"]
    faithful = _rank_pct(gate["rank"], n) >= info["saliency_pct"] - FAITHFUL_MARGIN
    stages = gate.get("stages") or {}
    earlier = [(s, v) for s, v in stages.items() if s != "stage4" and v.get("rank") is not None]
    best = min(earlier, key=lambda kv: kv[1]["rank"]) if earlier else None
    decided_at = best[0] if (not faithful and best and best[1]["rank"] < gate["rank"]) else None
    return {"faithful": faithful, "decided_at": decided_at,
            "decided_rank": best[1]["rank"] if decided_at else None}


def select_terms(info):
    """Step 1. All gate terms ranked by share of the patch's gate; keep the largest."""
    gate = info["gate"]
    sources = gate.get("sources") or {}
    position = (sources["position"] / gate["value"] if sources.get("position") is not None and gate.get("value")
                else (info.get("category_shares") or {}).get("position"))
    terms = [] if position is None else [{"kind": "position", "id": None, "share": float(position)}]
    for source in LETTER:
        for c in info["concepts"].get(source) or []:
            if c.get("patch_share") is not None:
                terms.append({"kind": source, "id": c["id"], "share": float(c["patch_share"])})
    terms.sort(key=lambda t: -t["share"])
    kept, covered = [], 0.0
    for t in terms:
        if t["share"] >= MIN_TERM and (covered < KEEP_CUMULATIVE or t["share"] >= KEEP_SINGLE):
            kept.append(t)
            covered += t["share"]
    dropped = [t for t in terms if t not in kept]
    return kept, dropped, covered


def _join(items):
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


SOURCE_PLURAL = {"visual": "Visual concepts", "temporal": "Temporal concepts", "position": "Position"}


def concept_description(source, concept):
    """One or two plain sentences on what the concept represents.

    LLM pattern descriptions are written about the image group ("The majority of the patches
    (5 out of 6) share ..."); they are rephrased as "<concept> represents patches with ...",
    and sentences about which images support the pattern are dropped."""
    name = f"{source.capitalize()} concept {_name(source, concept['id'])}"
    text = " ".join(str(concept.get("description") or "").split())
    if text:
        sentences = [x for x in re.split(r"(?<=[.!?])\s+", text)
                     if x and not re.search(r"supported by|\banchor\b|\bmatch \d", x, re.I)]
        out = []
        for i, sentence in enumerate(sentences[:2]):
            sentence = sentence.rstrip(".")
            m = re.match(r"^(?:the majority of (?:the )?patches|most(?: of the)? patches|all(?: of the)?(?: \w+)? patches|"
                         r"the patches|these patches|(?:the )?patches)(?:\s*\([^)]*\))?,?\s+(?:all\s+)?"
                         r"(?:share|have|show|exhibit|display)\s+(.*)$", sentence, re.I)
            if m:
                rest = re.sub(r"^(?:an? )?(?:common |similar |consistent )?(?:visual )?(?:pattern|appearance)\s+"
                              r"(?:characterized by|of|with|featuring)\s+", "", m.group(1), flags=re.I)
                out.append((f"{name} represents patches with {rest}" if i == 0 else f"They also share {rest}") + ".")
            elif i == 0:
                out.append(f"{name} is described as follows: {sentence[0].lower() + sentence[1:]}.")
            else:
                out.append(re.sub(r"^(?:the|these) patches\b", "They", sentence, flags=re.I) + ".")
        if out:
            return " ".join(out)
    if source == "temporal" and concept.get("direction"):
        speed = (f", faster than {concept['speed_pct']:.0f}% of patches in the dataset"
                 if concept.get("speed_pct") is not None else "")
        return f"{name} represents patches moving {concept['direction'].lower()}{speed}."
    return None


def concept_score_lines(source, concept):
    """The concept's scores at this patch, compared with its usual scores and saliency elsewhere."""
    lines = []
    u, c = concept.get("unary_pct"), concept.get("context_pct")
    if u is None or c is None:
        return lines
    line = (f"At this patch, the concept's unary and contextual saliency are at the {_ord(u)} and {_ord(c)} "
            "percentiles of this frame.")
    tu, tc = concept.get("typical_unary"), concept.get("typical_context")
    verdict = _vs_typical(u, tu)
    if verdict and tc:
        count = f" {tu[2]}" if len(tu) > 2 and tu[2] else ""
        lead = {"typical": "This is typical for this concept",
                "below": "This is lower than usual for this concept",
                "above": "This is higher than usual for this concept"}[verdict]
        line += (f" {lead}: across its{count} patches in other frames of the prototype graph, they average "
                 f"the {_ord(tu[0])} ± {tu[1]:.0f} and {_ord(tc[0])} ± {tc[1]:.0f} percentiles of their frames.")
    lines.append(line)
    ts = concept.get("typical_saliency")
    if ts:
        word = "salient too" if ts[0] >= 65 else "only moderately salient" if ts[0] >= 40 else "rarely salient"
        lines.append(f"Patches that activate this concept elsewhere in the dataset are usually {word}: on average "
                     f"they sit at the {_ord(ts[0])} ± {ts[1]:.0f} saliency percentile of their frames.")
    return lines


def position_line(info):
    """The learned position prior at this patch, compared with the dataset's saliency at that location."""
    p = info.get("position") or {}
    if p.get("m_pos") is None:
        return None
    n = p.get("out_of") or info["gate"]["out_of"]
    line = (f"The model's learned position prior favours this location: it is {p['m_pos']:.2f} times the average "
            f"location (rank {p['m_pos_rank']} of {n}, in the {p.get('block') or 'same'} region of the frame).")
    stats = p.get("block_pct")
    if stats:
        if _rank_pct(p["m_pos_rank"], n) >= 75 and stats[0] < 65:
            line += (f" Across the dataset, patches in this region are only of average saliency (the {_ord(stats[0])} "
                     f"± {stats[1]:.0f} percentile), so the model favours this location more than the data does.")
        else:
            line += f" Across the dataset, patches in this region average the {_ord(stats[0])} saliency percentile."
    return line


def driver_lines(info, kept, dropped, faith, lookup):
    """'What drives this patch': which source contributes most, which concepts within it, what
    those concepts represent and how they score, and which minor sources are left out."""
    gate = info["gate"]
    sources = {k: v / gate["value"] for k, v in (gate.get("sources") or {}).items()} if gate.get("value") else \
        dict(info.get("category_shares") or {})
    kept_sources = [x for x in ("visual", "temporal", "position") if any(t["kind"] == x for t in kept)]
    ordered = sorted(kept_sources, key=lambda x: -sources.get(x, 0))
    lines = []
    if ordered:
        first = ordered[0]
        lead = (f"{SOURCE_PLURAL[first]} contribute the most to this patch's saliency "
                f"({_pct(sources.get(first, 0))} of its stage-4 gate)")
        others = [f"{SOURCE_PLURAL[x].lower()} {_pct(sources.get(x, 0))}" for x in ordered[1:]]
        lines.append(lead + (f", followed by {_join(others)}." if others else "."))
    for source in ordered:
        if source == "position":
            line = position_line(info)
            if line:
                lines.append(f"Position contributes {_pct(sources.get('position', 0))}. {line}")
            continue
        bank = sorted(info["concepts"].get(source) or [], key=lambda c: -(c.get("patch_share") or 0))
        main = [c for c in bank if any(t["kind"] == source and t["id"] == c["id"] for t in kept)]
        minor = [c for c in bank if c not in main]
        names = [f"{_name(source, c['id'])} ({_pct(c['patch_share'] or 0)})" for c in main]
        if len(main) == 1:
            text = (f"Among the top-{len(bank)} activated {source} concepts for this patch, {_name(source, main[0]['id'])} "
                    f"has the highest contribution ({_pct(main[0]['patch_share'] or 0)} of the gate).")
        else:
            text = (f"Among the top-{len(bank)} activated {source} concepts for this patch, {_join(names)} "
                    "have the highest contributions.")
        if minor:
            parts = [f"{_name(source, c['id'])} has {_pct(c.get('patch_share') or 0)}" for c in minor]
            text += (f" The remaining {'concept has' if len(minor) == 1 else NUMBER_WORDS.get(len(minor), len(minor)) + ' concepts have'} "
                     f"minor contributions ({_join(parts)}).")
        lines.append(text)
        stronger = [c for c in bank if c not in main and (c.get("activation") or 0) > (main[0].get("activation") or 0)]
        if stronger:
            x = max(stronger, key=lambda c: c["activation"])
            low = f" ({_ord(x['unary_pct'])} percentile in this frame)" if x.get("unary_pct") is not None else ""
            lines.append(f"The patch actually resembles {_name(source, x['id'])} more closely (activation "
                         f"{x['activation']:.2f} vs {main[0]['activation']:.2f}), but {_name(source, x['id'])} has a "
                         f"low unary saliency{low}, so it contributes less.")
        for c in main[:MAX_CONCEPTS]:
            description = concept_description(source, c)
            if description:
                lines.append(description)
            lines += concept_score_lines(source, c)
    leftovers = [x for x in ("visual", "temporal", "position") if x not in kept_sources and sources.get(x) is not None]
    if leftovers:
        def amount(x):
            verb = "contributes" if x == "position" else "contribute"
            return f"{verb} only {_pct(sources[x])}" if sources[x] >= 0.005 else f"{verb} less than 1%"
        text = _join([f"{SOURCE_PLURAL[x].lower()} {amount(x)}" for x in leftovers])
        tail = "This is minor, so it is" if len(leftovers) == 1 else "Both are minor, so they are"
        lines.append(f"{text[0].upper() + text[1:]}. {tail} not discussed further.")
    if faith["decided_at"]:
        lines.append(f"Note: the concept-based gate (stage 4) ranks this patch only {_ord(gate['rank'])} of "
                     f"{gate['out_of']}. Its final ranking is set mostly at "
                     f"{faith['decided_at'].replace('stage', 'stage ')}, which is not explained by concepts.")
    else:
        lines.append(f"Overall, the concept-based gate (stage 4) ranks this patch {_ord(gate['rank'])} of "
                     f"{gate['out_of']} in the frame ({gate['value']:.2f} times the frame average).")
    return lines


def compare_peers(info, kept):
    """Step 5. Less salient patches sharing a kept concept, compared on the stage-4 gate."""
    gate = info["gate"]
    me = info.get("saliency_value")
    peers, shared = {}, {}
    for t in kept:
        if t["kind"] == "position":
            continue
        for peer in (info.get("peers") or {}).get(t["kind"], {}).get(t["id"], []):
            pg = peer.get("gate") or {}
            lower = (peer.get("saliency_value") < me if me is not None and peer.get("saliency_value") is not None
                     else (peer.get("saliency_pct") or 0) < info["saliency_pct"])
            if lower and pg.get("value") is not None:
                key = tuple(peer["cell"])
                peers[key] = peer
                shared.setdefault(key, []).append(_name(t["kind"], t["id"]))
    if not peers:
        return [], True, []
    ok, failures = [], []
    for cell, peer in peers.items():
        pg = peer["gate"]
        margin = TIE_MARGIN * max(abs(gate["value"]), abs(pg["value"]), 1e-9)
        diffs = {k: (gate["sources"].get(k) or 0) - (pg.get("sources", {}).get(k) or 0) for k in gate.get("sources", {})}
        if gate["value"] >= pg["value"] - margin:
            ok.append(max(diffs, key=diffs.get) if diffs else None)
        else:
            failures.append((cell, peer, min(diffs, key=diffs.get) if diffs else None))
    names = sorted({n for v in shared.values() for n in v})
    lines = []
    if ok:
        terms = sorted({t for t in ok if t})
        lines.append(f"Of the {len(peers)} less salient {'patch' if len(peers) == 1 else 'patches'} in this frame "
                     f"that also activate {_join(names)}, the concept-based gate (stage 4) ranks this patch above "
                     + (f"all {len(ok)} of them" if len(ok) == len(peers) and len(ok) > 1 else
                        "it" if len(peers) == 1 else f"{len(ok)} of them") + (f", mainly because of its higher {_join(terms)} contribution." if terms else "."))
    mine = gate.get("stages") or {}
    for cell, peer, term in failures[:MAX_PEER_LINES]:
        pg = peer["gate"]
        line = (f"Cell {_cell(cell)} is less salient than this patch but gets a higher stage-4 gate "
                f"({pg['value']:.2f} vs {gate['value']:.2f}")
        if term:
            line += f", mostly from its {term} contribution: {pg['sources'][term]:.2f} vs {gate['sources'][term]:.2f}"
        line += "), so stage 4 alone does not explain why this patch is more salient."
        theirs = pg.get("stages") or {}
        ahead = [s_ for s_ in STAGES[:-1] if s_ in mine and s_ in theirs
                 and mine[s_]["value"] > theirs[s_]["value"] * (1 + TIE_MARGIN)]
        if ahead:
            line += (f" This patch is ahead at {_join([x.replace('stage', 'stage ') for x in ahead])}, which is not "
                     "explained by concepts.")
        lines.append(line)
    if len(failures) > MAX_PEER_LINES:
        lines.append(f"The same holds for {len(failures) - MAX_PEER_LINES} more "
                     f"{'patch' if len(failures) - MAX_PEER_LINES == 1 else 'patches'}.")
    return lines, not failures, list(peers)


# ----------------------------------------------------------------- entry point

def explain_patch(info, outdir=None, alpha=HEATMAP_ALPHA):
    """Run the flow chart for one patch.

    Returns {"available", "verdict", "verdict_kind", "summary",
             "sections": [{"key", "title", "lines", "images": [{"file", "alt"}]}], "path"}.
    info["map_images"] (render_frame_maps, once per frame) supplies the contribution maps;
    outdir and alpha are kept for callers and unused here."""
    gate = info.get("gate") or {}
    if gate.get("value") is None or gate.get("rank") is None:
        return {"available": False, "reason": "stage-4 gate not in the model output"}
    path = []
    faith = check_faithfulness(info)
    path.append("faithful" if faith["faithful"] else f"rank set at {faith['decided_at'] or 'unknown stage'}")
    kept, dropped, covered = select_terms(info)
    if not kept:
        return {"available": False, "reason": "no gate term above the minimum share"}
    path.append("kept " + ", ".join("position" if t["kind"] == "position" else _name(t["kind"], t["id"]) for t in kept))
    lookup = {(s, c["id"]): c for s in LETTER for c in info["concepts"].get(s) or []}

    # What drives the patch (one narrative section)
    sections = [{"key": "drivers", "title": "What drives this patch",
                 "lines": driver_lines(info, kept, dropped, faith, lookup)}]

    # Peers (needed before the maps, which outline them)
    peer_lines, peers_ok, peer_cells = compare_peers(info, kept)
    path.append("peers explained" if peers_ok else "peers not explained")

    # Why this patch is salient: factor tables + contribution maps
    view = comparison_view(info, kept)
    if view:
        sections.append({"key": "comparison", "title": "Why this patch is salient", "lines": [], "comparison": view})
    if not view and any(t["kind"] == "position" for t in kept):   # position text only when the maps are missing
        line = position_line(info)
        if line:
            sections.append({"key": "position", "title": "Position", "lines": [line]})

    if peer_lines:
        sections.append({"key": "peers", "title": "Comparison with similar patches", "lines": peer_lines})

    # Verdict and summary
    explained = faith["faithful"] and peers_ok
    if explained:
        verdict, kind = "Explained by stage 4", "explained"
    elif faith["faithful"] or peers_ok:
        verdict, kind = "Partly explained by stage 4", "partial"
    elif faith["decided_at"]:
        verdict, kind = f"Final ranking set at {faith['decided_at'].replace('stage', 'stage ')}", "earlier"
    else:
        verdict, kind = "Not explained by stage 4", "none"
    path.append(verdict)

    summary = ""   # the drivers section carries the explanation
    return {"available": True, "verdict": verdict, "verdict_kind": kind, "summary": summary,
            "sections": sections, "path": path}
