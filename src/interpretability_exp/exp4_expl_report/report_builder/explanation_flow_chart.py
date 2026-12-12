"""Fixed-template explanation of one salient patch, read off the stage-4 gate.

explanation_report.py builds one `info` dict per salient patch (flow_chart_info)
and calls explain_patch(info). The result is structured data that the report's
Explanation panel shows at two levels.

Level 1, the figure (level1_figure, result["figure"]), readable without knowing the
model: a one-sentence summary; the frame with the outlines of the patch's three
largest gate terms; one card per term with examples and one bar (its share of the
gate, plus an "Everything else" bar); the leading concept's priority with and
without the contextual score; and one similar patch that ranks lower.

Level 2, the numbers behind it (collapsed in the panel), laid out as:

  tables  a breadcrumb through the computation, the coverage line, the source
          table (derived saliency, contribution weight, w·M, share of the gate),
          then for every SIGNIFICANT source (w above 1/3, the source-weight MLP's
          equal-weight starting point): a scoring sheet of its concept slots, and
          the patches with a higher source-derived saliency that the model still
          ranks below this patch, each with the exact reason.
  gate    how the gate is computed, in four steps (EQUATIONS, priority_maps and
          the patch's own values from the source table).

Every number is a term of the exact decomposition of the stage-4 gate:

    z_ij       = (u_ij + lambda * c_ij) / tau + log a_ij
    M_c(i)     = sum_j softmax over all tokens of source c in the frame (z)_ij
    G_4(i)     = H*W * sum_c w_c(i) * M_c(i)          (frame mean = 1)

so the slot contributions add up to w_c*M_c, and the three source terms add up to
the gate. No thresholds decide what is said: rows are ranked, a source is shown
when its weight is above the model's own uniform baseline, and every "reason" is
the sign and size of exact gate differences.

Score maps
----------
frame_score_maps() computes, once per frame, the per-cell decoder slot table and
the score maps; they are saved in report.json so saved reports can be rebuilt
without the model.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
from PIL import Image

LETTER = {"visual": "P", "temporal": "T"}
SOURCES = ("visual", "temporal", "position")
STAGES = ("stage1", "stage2", "stage3", "stage4")
SIGNIFICANT_WEIGHT = 1 / 3      # the source-weight MLP starts at equal weights (zero-initialised last layer)
EXPLANATION_COVERAGE = 0.90     # explanation size: gate terms needed to cover this share of the patch's gate
SHEET_ROWS = 3                  # concept slots listed by name per source; the rest are summed in one row
MAP_DIR = "explanation"         # images, relative to the report directory

SOURCE_LABEL = {"visual": "Visual concept", "temporal": "Temporal concept", "position": "Position"}
SALIENCY_NAME = {"visual": "Visual concept priority", "temporal": "Temporal concept priority",
                 "position": "Position prior"}
WEIGHT_NAME = {"visual": "Visual concept contribution", "temporal": "Temporal concept contribution",
               "position": "Position contribution"}
PRODUCT_NAME = {"visual": "Activated visual concept saliency", "temporal": "Activated temporal concept saliency",
                "position": "Position-derived saliency"}
SYMBOL = {"visual": "vis", "temporal": "tmp", "position": "pos"}

# How the gate is computed, for report.md. The HTML report shows the same four steps as figures, with these
# equations typeset in advance (explanation_report.GATE_MATH): re-typeset them there when changing one here.
# Sources are indexed by s, because c is the contextual score.
EQUATIONS = [
    {"label": "1. Score each concept",
     "text": "a concept scores higher when it stands out on its own (u), stands out in this scene (c), or matches the "
             "patch closely (a)",
     "tex": r"z_{ij} = \frac{u_{ij} + \lambda c_{ij}}{\tau} + \log a_{ij}"},
    {"label": "2. Compare across the frame",
     "text": "each source shares out a fixed total over all patches, so if one patch gains, the others lose (s is vis or "
             "tmp; the position prior is a learned map, the same for every video)",
     "tex": r"M_s(i) = \frac{\sum_j \exp(z_{ij})}{\sum_{p,k} \exp(z_{pk})}"},
    {"label": "3. Decide what to rely on",
     "text": "a small network reads the patch's concepts and how well they match (r) and weights the three sources; the "
             "weights add up to 1",
     "tex": r"(w_{\mathrm{vis}}, w_{\mathrm{tmp}}, w_{\mathrm{pos}}) = \mathrm{softmax}(\mathrm{MLP}(r_i))"},
    {"label": "4. Multiply and add up",
     "text": "HW is the number of patches, so a gate of 1.0 is the average patch (the M values in the tables already "
             "include it)",
     "tex": r"G_4(i) = HW\,(w_{\mathrm{vis}} M_{\mathrm{vis}} + w_{\mathrm{tmp}} M_{\mathrm{tmp}} + w_{\mathrm{pos}} M_{\mathrm{pos}})"},
]


# ----------------------------------------------------------------- helpers

def _name(source, cid):
    return f"{LETTER[source]}{cid}"


def _grid(values):
    """JSON grid (None = missing) -> float array (nan = missing)."""
    return np.array([[np.nan if v is None else float(v) for v in row] for row in values], dtype=np.float64)


def _json_grid(array):
    return [[None if not math.isfinite(v) else round(float(v), 6) for v in row] for row in np.asarray(array)]


def _percentile(values, value):
    """Midrank percentile (0-100) of value among the finite values."""
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not values.size or value is None or not math.isfinite(value):
        return None
    return float(100 * ((values < value).sum() + 0.5 * (values == value).sum()) / values.size)


def _rank(grid, cell):
    """1-based rank of a cell's value in its grid (1 = highest)."""
    v = grid[tuple(cell)]
    return int(1 + (grid[np.isfinite(grid)] > v).sum()) if math.isfinite(v) else None


def _r(v, d=4):
    return None if v is None or not math.isfinite(float(v)) else round(float(v), d)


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


SLOT_KEYS = ("source", "prototype_id", "rank", "activation", "priority", "unary", "contextual", "valid")


def frame_score_maps(score_table, gates, grid, lam=None, tau=None, weights=None):
    """Everything the explanation needs about one frame, on the stage-4 grid. JSON-ready.

    slots: {"row,col": [slot, ...]} - the decoder's concept slots at every cell
    (source, prototype ID, activation a, priority, unary u, contextual c, validity);
    a slot's priority times H*W is its exact contribution to the gate.
    Per concept bank, with r(p,k) = the slot's share of the bank's priority at p:
        unary, contextual        sum_k r*u, sum_k r*c (raw score units)
        unary_part, context_part sum_k r*u/tau, sum_k r*lambda*c/tau
        match_part               sum_k r*log a
        spread                   -sum_k r*log r
        logit                    the four parts' sum = logsumexp_k z(p,k)  (exact)
    Frame-level: contributions w_c*M_c (gate units), gate (their sum), saliency (per-cell
    final saliency), reliance w_c (source weights), stage gates.
    lam / tau: the model's values; None fits them per bank from the priorities."""
    h, w = map(int, grid)
    out = {"available": False, "grid": [h, w],
           "definition": ("logit = logsumexp over the cell's concept slots of (u + lambda*c)/tau + log a, split "
                          "exactly into unary, contextual, match (log a) and spread parts")}
    slots_out = {}
    for (row, col), slots in (score_table or {}).items():
        if slots and 0 <= row < h and 0 <= col < w:
            slots_out[f"{row},{col}"] = [{k: (_r(s.get(k), 8) if isinstance(s.get(k), float) else s.get(k))
                                           for k in SLOT_KEYS} for s in slots]
    if slots_out:
        out["slots"] = slots_out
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
                q = np.exp(z - z.max()); q /= q.sum()
                parts = {"unary_part": q @ (u / tau_), "context_part": q @ (lam_ * c / tau_),
                         "match_part": q @ np.log(a), "spread": -(q @ np.log(np.maximum(q, 1e-300)))}
                for kind, value in parts.items():
                    maps[kind][row, col] = float(value)
                maps["logit"][row, col] = float(sum(parts.values()))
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
    out["stage_gates"] = {stage: _json_grid(item["map"]) for stage, item in ((gates or {}).get("stages") or {}).items()
                          if item.get("available") and item.get("map") is not None}
    if "stage3" in out["stage_gates"]:
        out["stage3_gate"] = out["stage_gates"]["stage3"]
    if weights:
        out["reliance"] = {name: _json_grid(grid_) for name, grid_ in weights.items() if grid_ is not None}
    return out


def slot_table(maps):
    """{(row, col): [slot, ...]} from frame_score_maps()["slots"]."""
    out = {}
    for key, slots in ((maps or {}).get("slots") or {}).items():
        row, col = map(int, key.split(","))
        out[(row, col)] = slots
    return out


def concept_activation_grid(maps, source, prototype_id):
    """a_ij of one concept at every cell of the frame (0 where it is not among the cell's slots)."""
    h, w = (maps or {}).get("grid") or (0, 0)
    grid = np.zeros((h, w))
    for (row, col), slots in slot_table(maps).items():
        for s in slots:
            if s["source"] == source and int(s["prototype_id"]) == int(prototype_id) and s.get("valid"):
                grid[row, col] = max(grid[row, col], float(s.get("activation") or 0))
    return grid


# ----------------------------------------------------------------- map images

HEATMAP_ALPHA = 0.5        # same opacity as the report's saliency overlay
PANEL_WIDTH = 560          # pixels per map image


def _jet(t):
    """OpenCV-style JET for t in [0, 1] (same as explanation_report.jet_colormap)."""
    t = np.clip(t, 0.0, 1.0)
    return np.stack([np.clip(1.5 - 4.0 * np.abs(t - c), 0.0, 1.0) for c in (0.75, 0.5, 0.25)], axis=-1)


def smooth_to(values, width, height):
    """Smooth display version of a cell grid at (height, width). Display only."""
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


def _panel_frame(frame_path):
    with Image.open(frame_path) as source:
        frame = source.convert("RGB")
    return frame.resize((PANEL_WIDTH, max(1, round(frame.height * PANEL_WIDTH / frame.width))))


def render_frame_maps(maps, frame_path, outdir, alpha=HEATMAP_ALPHA):
    """Frame-level images, rendered once: {key: {"file", "low", "high"}}.

    Kept for report.json compatibility (the source contribution maps and the gate,
    one shared range); the Explanation panel uses render_activation_maps()."""
    grids = {f"{name}_contribution": _grid(grid) for name, grid in ((maps or {}).get("contributions") or {}).items()}
    if (maps or {}).get("gate"):
        grids["gate"] = _grid(maps["gate"])
    if not grids:
        return {}
    frame = _panel_frame(frame_path)
    top = max(float(np.nanmax(g)) for g in grids.values())
    (Path(outdir) / MAP_DIR).mkdir(parents=True, exist_ok=True)
    images = {}
    for key, grid in grids.items():
        rel = Path(MAP_DIR) / f"frame_{key}.png"
        try:
            low, high = render_heatmap(frame, grid, Path(outdir) / rel, (0.0, top), alpha)
        except ValueError:
            continue
        images[key] = {"file": rel.as_posix(), "low": low, "high": high}
    return images


def render_activation_maps(maps, frame_path, outdir, concepts, alpha=HEATMAP_ALPHA):
    """Where each concept fires in this frame: a heatmap of its activation a_ij over the frame.

    concepts: iterable of (source, prototype_id). Returns {"visual:7": {"file", "max"}, ...};
    each map runs from 0 to its own maximum activation."""
    if not slot_table(maps):
        return {}
    frame = _panel_frame(frame_path)
    (Path(outdir) / MAP_DIR).mkdir(parents=True, exist_ok=True)
    images = {}
    for source, pid in sorted({(s, int(p)) for s, p in concepts if p is not None}):
        grid = concept_activation_grid(maps, source, pid)
        top = float(grid.max()) if grid.size else 0.0
        rel = Path(MAP_DIR) / f"activation_{source}_{pid}.png"
        try:
            render_heatmap(frame, grid, Path(outdir) / rel, (0.0, top if top > 0 else 1.0), alpha)
        except ValueError:
            continue
        images[f"{source}:{pid}"] = {"file": rel.as_posix(), "max": top}
    return images


# ----------------------------------------------------------------- frame quantities

def source_grids(maps):
    """Per-cell w_c, w_c*M_c (gate units) and M_c = (w_c*M_c)/w_c for the three sources, plus the gate."""
    contributions = {k: _grid(v) for k, v in ((maps or {}).get("contributions") or {}).items()}
    reliance = {k: _grid(v) for k, v in ((maps or {}).get("reliance") or {}).items()}
    if not contributions:
        return None
    out = {"wM": contributions, "w": reliance, "M": {}}
    for name, term in contributions.items():
        w = reliance.get(name)
        if w is not None:
            with np.errstate(divide="ignore", invalid="ignore"):
                out["M"][name] = np.where(w > 0, term / w, np.nan)
    out["gate"] = _grid(maps["gate"]) if (maps or {}).get("gate") else sum(contributions.values())
    out["saliency"] = _grid(maps["saliency"]) if (maps or {}).get("saliency") else None
    out["stages"] = {k: _grid(v) for k, v in ((maps or {}).get("stage_gates") or {}).items()}
    return out


def priority_maps(maps):
    """M of each source over the frame in gate units, JSON-ready ({} when the weights are unavailable)."""
    frame = source_grids(maps)
    return {} if frame is None else {name: _json_grid(frame["M"][name]) for name in SOURCES if name in frame["M"]}


LN2 = math.log(2)
LIFT_WORDS = {"unary": "unary score", "contextual": "contextual score", "match": "activation",
              "weight": "contribution weight"}


def lift_terms(maps, source, cell):
    """How far each factor of log2(w*M) lifts this patch above the frame mean (bits; exact).

    log2(w*M) = log2 w + (u/tau + lambda*c/tau + log a + spread)/ln 2 + frame constant."""
    b = (maps or {}).get(source) or {}
    reliance = ((maps or {}).get("reliance") or {}).get(source)
    if not reliance or not all(b.get(k) for k in ("unary_part", "context_part", "match_part", "spread")):
        return None
    grids = {"unary": _grid(b["unary_part"]) / LN2, "contextual": _grid(b["context_part"]) / LN2,
             "match": (_grid(b["match_part"]) + _grid(b["spread"])) / LN2}
    with np.errstate(divide="ignore", invalid="ignore"):
        w = _grid(reliance)
        grids["weight"] = np.where(w > 0, np.log2(w), np.nan)
    out = {}
    for k, g in grids.items():
        v = g[tuple(cell)]
        if math.isfinite(v):
            out[k] = float(v - np.nanmean(g))
    return out or None


# ----------------------------------------------------------------- template parts

def sources_table(frame, cell):
    """One row per source: M (gate units) and its frame percentile, w, w*M, share of the gate."""
    rows = []
    gate = float(frame["gate"][tuple(cell)])
    for name in SOURCES:
        wM = frame["wM"].get(name)
        if wM is None:
            continue
        w = frame["w"].get(name)
        M = frame["M"].get(name)
        m_value = float(M[tuple(cell)]) if M is not None and math.isfinite(M[tuple(cell)]) else None
        w_value = float(w[tuple(cell)]) if w is not None else None
        rows.append({"source": name, "label": SOURCE_LABEL[name], "symbol": SYMBOL[name],
                     "M": _r(m_value), "M_name": SALIENCY_NAME[name],
                     "M_pct": _r(_percentile(M, m_value), 1) if M is not None else None,
                     "M_rank": _rank(M, cell) if M is not None else None,
                     "w": _r(w_value), "w_name": WEIGHT_NAME[name],
                     "significant": w_value is not None and w_value > SIGNIFICANT_WEIGHT - 1e-9,
                     "wM": _r(float(wM[tuple(cell)])), "wM_name": PRODUCT_NAME[name],
                     "share": _r(float(wM[tuple(cell)]) / gate if gate else None, 4)})
    return {"rows": rows, "gate": _r(gate), "gate_rank": _rank(frame["gate"], cell),
            "out_of": int(np.isfinite(frame["gate"]).sum()), "threshold": SIGNIFICANT_WEIGHT,
            "threshold_note": ("A source is significant when its contribution weight is above 1/3, the equal "
                               "weight the source-weight MLP starts from.")}


def concept_sheet(info, maps, frame, source, cell):
    """Scoring sheet of one concept source at the patch: every decoder slot, its exact share.

    Rows are the cell's valid slots ranked by contribution; the top SHEET_ROWS are named,
    the rest summed, so the column of gate contributions adds up to w*M."""
    slots = [s for s in slot_table(maps).get(tuple(cell)) or [] if s["source"] == source]
    valid = [s for s in slots if s.get("valid") and s.get("priority") is not None]
    if not valid:
        return {"source": source, "available": False, "reason": f"no valid {source} concept slots at this patch"}
    h, w = maps["grid"]
    every = [s2 for cell_slots in slot_table(maps).values() for s2 in cell_slots
             if s2["source"] == source and s2.get("valid")]
    ref = {k: [s2[k] for s2 in every if s2.get(k) is not None] for k in ("unary", "contextual")}
    typical = {int(c["id"]): c for c in (info.get("concepts") or {}).get(source) or []}
    cards = (info.get("cards") or {}).get(source) or {}
    images = info.get("activation_images") or {}
    total_priority = sum(float(s["priority"]) for s in valid)
    valid.sort(key=lambda s: -float(s["priority"]))
    rows = []
    for s in valid:
        pid = int(s["prototype_id"])
        t = typical.get(pid) or {}
        tu = t.get("typical_unary")
        rows.append({"id": pid, "name": _name(source, pid), "card": cards.get(str(pid), cards.get(pid)),
                     "activation_map": (images.get(f"{source}:{pid}") or {}).get("file"),
                     "activation": _r(s.get("activation")),
                     "unary_pct": _r(_percentile(ref["unary"], s.get("unary")), 1),
                     "unary_dataset": ({"mean": _r(tu[0], 1), "std": _r(tu[1], 1),
                                        "count": tu[2] if len(tu) > 2 else None} if tu else None),
                     "context_pct": _r(_percentile(ref["contextual"], s.get("contextual")), 1),
                     "share_of_M": _r(float(s["priority"]) / total_priority if total_priority else None),
                     "gate_part": _r(float(s["priority"]) * h * w)})
    named, rest = rows[:SHEET_ROWS], rows[SHEET_ROWS:]
    other = None
    if rest:
        other = {"count": len(rest), "share_of_M": _r(sum(r["share_of_M"] or 0 for r in rest)),
                 "gate_part": _r(sum(r["gate_part"] or 0 for r in rest))}
    row = next(r for r in sources_table(frame, cell)["rows"] if r["source"] == source)
    lift = lift_terms(maps, source, cell)
    return {"source": source, "available": True, "title": f"{SOURCE_LABEL[source]} scoring sheet",
            "rows": named, "other": other,
            "total": {"M": row["M"], "M_pct": row["M_pct"], "w": row["w"], "wM": row["wM"]},
            "lift": ({"term": max(lift, key=lift.get), "bits": _r(max(lift.values()), 2),
                      "words": LIFT_WORDS[max(lift, key=lift.get)], "all": {k: _r(v, 2) for k, v in lift.items()}}
                     if lift else None),
            "columns": {"activation": "Activation a (decoder)",
                        "unary_pct": "Unary score, percentile in this frame",
                        "unary_dataset": "Unary score across the dataset (mean ± std of its patches' frame percentiles)",
                        "context_pct": "Contextual score, percentile in this frame",
                        "share_of_M": f"Share of M_{SYMBOL[source]} at this patch",
                        "gate_part": "Contribution to the gate (gate units)"}}


def position_sheet(info, frame, cell):
    p = info.get("position") or {}
    row = next(r for r in sources_table(frame, cell)["rows"] if r["source"] == "position")
    block = p.get("block_pct")
    return {"source": "position", "available": True, "title": "Position",
            "M": row["M"], "M_pct": row["M_pct"], "M_rank": row["M_rank"], "w": row["w"], "wM": row["wM"],
            "block": p.get("block"),
            "dataset_saliency": {"mean": _r(block[0], 1), "std": _r(block[1], 1)} if block else None,
            "dataset_note": "mean ± std saliency percentile of patches in this block of the frame, across the dataset"}


def _reason(frame, source, me, other):
    """Why `other` (higher M_source) is still ranked below this patch: exact gate differences."""
    gate = frame["gate"]
    g_me, g_q = float(gate[me]), float(gate[other])
    if g_q >= g_me:
        stage3 = frame["stages"].get("stage3")
        if stage3 is not None and math.isfinite(stage3[other]) and stage3[other] < stage3[me]:
            return "later", ("Ranked above this patch at stage 4, but lowered by the stage-3 refinement, which is "
                             "not concept-based.")
        return "later", "Ranked above this patch at stage 4, but lowered by later decoder stages (not concept-based)."
    parts, against = [], []
    deltas = {k: float(frame["wM"][k][me] - frame["wM"][k][other]) for k in SOURCES if k in frame["wM"]}
    label = {"visual": "visual concept", "temporal": "temporal concept", "position": "position"}
    derived = {"visual": "visual concept priority", "temporal": "temporal concept priority", "position": "position prior"}
    for k, d in sorted(deltas.items(), key=lambda kv: -kv[1]):
        if d <= 0:
            if d < 0:   # this term favours the other patch; listed so the parts add up to the gap
                against.append(f"its higher {PRODUCT_NAME[k].lower()} ({d:+.2f})")
            continue
        w_me, w_q = float(frame["w"][k][me]), float(frame["w"][k][other])
        m_me, m_q = float(frame["M"][k][me]), float(frame["M"][k][other])
        if k == source or (w_q < w_me and m_q >= m_me):
            text = f"low {label[k]} contribution (w {w_q:.2f} vs {w_me:.2f})"
        elif w_q >= w_me and m_q < m_me:
            text = f"high {label[k]} contribution combined with low {derived[k]}"
        else:
            text = f"lower {label[k]} contribution and {derived[k]}"
        parts.append(f"{text} ({d:+.2f})")
    text = "; ".join(parts)
    if against:
        text += ", partly offset by " + " and ".join(against)
    text = (text[0].upper() + text[1:] + f". Gate gap {g_me - g_q:.2f} = sum of the terms.") if text else "Lower stage-4 gate."
    return "gate", text


def higher_but_lower(frame, source, cell):
    """Patches with a higher M_source than this patch that the model still ranks below it."""
    M, saliency = frame["M"].get(source), frame["saliency"]
    if M is None or saliency is None:
        return None
    me = tuple(cell)
    rows = []
    for r in range(M.shape[0]):
        for c in range(M.shape[1]):
            q = (r, c)
            if q == me or not (math.isfinite(M[q]) and math.isfinite(saliency[q])):
                continue
            if M[q] > M[me] and saliency[q] < saliency[me]:
                kind, reason = _reason(frame, source, me, q)
                rows.append({"cell": [r, c], "kind": kind, "reason": reason, "gate": _r(float(frame["gate"][q])),
                             **{f"w_{SYMBOL[k]}": _r(float(frame["w"][k][q])) for k in SOURCES if k in frame["w"]},
                             **{f"M_{SYMBOL[k]}": _r(float(frame["M"][k][q])) for k in SOURCES if k in frame["M"]}})
    rows.sort(key=lambda x: -(x.get(f"M_{SYMBOL[source]}") or 0))
    return {"source": source, "title": f"Patches with a higher M_{SYMBOL[source]} that the model ranks below this patch",
            "rows": rows, "this": {"gate": _r(float(frame["gate"][me])),
                                   **{f"w_{SYMBOL[k]}": _r(float(frame["w"][k][me])) for k in SOURCES if k in frame["w"]},
                                   **{f"M_{SYMBOL[k]}": _r(float(frame["M"][k][me])) for k in SOURCES if k in frame["M"]}},
            "legend": {"gate": "Lower stage-4 gate (reason = the gate terms that favour this patch)",
                       "later": "Higher stage-4 gate, lowered by a later decoder stage"}}


def explanation_size(info, maps, frame, cell, coverage=EXPLANATION_COVERAGE):
    """Number of gate terms (concept slots and position) needed to cover `coverage` of the patch's gate."""
    h, w = maps["grid"]
    gate = float(frame["gate"][tuple(cell)])
    if gate <= 0:
        return None
    terms = [float(s["priority"]) * h * w for s in slot_table(maps).get(tuple(cell)) or []
             if s.get("valid") and s.get("priority") is not None]
    if "position" in frame["wM"]:
        terms.append(float(frame["wM"]["position"][tuple(cell)]))
    covered, count = 0.0, 0
    for t in sorted(terms, reverse=True):
        covered += t / gate
        count += 1
        if covered >= coverage - 1e-9:
            break
    return {"terms": count, "of": len(terms), "coverage": coverage, "covered": _r(covered, 3)}


def coverage_line(info, frame, cell):
    """Stage-4 gate rank next to the final saliency rank; flagged when stage 4 does not
    place the patch among its top-k, with k = the number of salient patches in the report."""
    k = int(info.get("salient_count") or 1)
    gate_rank = _rank(frame["gate"], cell)
    sal_rank = _rank(frame["saliency"], cell) if frame["saliency"] is not None else None
    stage3 = frame["stages"].get("stage3")
    return {"gate_rank": gate_rank, "saliency_rank": sal_rank, "out_of": int(np.isfinite(frame["gate"]).sum()),
            "salient_count": k, "in_gate_top": gate_rank is not None and gate_rank <= k,
            "stage3_rank": _rank(stage3, cell) if stage3 is not None else None}


# ----------------------------------------------------------------- level-1 figure

FIGURE_TERMS = 3               # described gate terms drawn as cards; the rest are summed in "Everything else"
CONTOUR_LEVEL = 0.5            # outlines sit halfway between a map's lowest and highest value (display only)
CONTOUR_SCALE = 16             # display pixels per stage-4 cell when tracing outlines
SAME_MARGIN = 0.05             # "about as much": with and without context differ by at most this share
RECONSTRUCTION_TOLERANCE = 0.05  # lambda and tau must rebuild the source's M this well (share of its maximum)
DIRECTION_WORDS = ("to the right", "down and to the right", "downward", "down and to the left",
                   "to the left", "up and to the left", "upward", "up and to the right")   # motion bins, E clockwise
ROW_WORDS = {"top boundary": "Top", "top": "Upper", "center": "", "bottom": "Lower", "bottom boundary": "Bottom"}
COL_WORDS = {"left boundary": "left", "left": "left", "center": "", "right": "right", "right boundary": "right"}


def contour_paths(values, level=CONTOUR_LEVEL, scale=CONTOUR_SCALE):
    """Closed outlines of a cell grid, as lists of (x, y) in cell units (marching squares).

    The grid is smoothed exactly like the heatmaps, and the outline is drawn at
    `level` of the smoothed map's range. Regions cut by the frame edge are closed along it."""
    values = np.asarray(values, dtype=np.float64)
    finite = values[np.isfinite(values)]
    if not finite.size or float(finite.max()) <= float(finite.min()):
        return []
    gh, gw = values.shape
    big = smooth_to(np.where(np.isfinite(values), values, finite.min()), gw * scale, gh * scale)
    low, high = float(big.min()), float(big.max())
    if high <= low:
        return []
    v = np.pad((big - low) / (high - low) - level, 1, constant_values=-level)
    inside = v > 0

    def cross(a, b):
        """Point where the edge between pixels a and b crosses the level, in cell units."""
        t = v[a] / (v[a] - v[b])
        y, x = a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])
        return (min(max((x - 0.5) / scale, 0.0), float(gw)), min(max((y - 0.5) / scale, 0.0), float(gh)))

    points, links = {}, {}
    rows, cols = np.nonzero((inside[:-1, :-1] != inside[1:, :-1]) | (inside[:-1, :-1] != inside[:-1, 1:])
                            | (inside[:-1, :-1] != inside[1:, 1:]))
    for r, c in zip(rows.tolist(), cols.tolist()):
        corners = ((r, c), (r, c + 1), (r + 1, c + 1), (r + 1, c))
        hits = []
        for a, b in zip(corners, corners[1:] + corners[:1]):
            if inside[a] != inside[b]:
                key = (min(a, b), max(a, b))
                points.setdefault(key, cross(*key))
                hits.append(key)
        for a, b in zip(hits[::2], hits[1::2]):
            links.setdefault(a, []).append(b)
            links.setdefault(b, []).append(a)
    paths, seen = [], set()
    for start in links:
        if start in seen:
            continue
        path, node = [], start
        while node is not None:
            seen.add(node)
            path.append(points[node])
            node = next((n for n in links[node] if n not in seen), None)
        if len(path) >= 8:
            paths.append(path)
    return paths


def _outline(values, cell, direction):
    """SVG path of a map's outlines (cell units) and the point a connector line starts from.

    The connector starts on the outline closest to this patch, on the side facing its card."""
    paths = contour_paths(values)
    centre = (cell[1] + 0.5, cell[0] + 0.5)
    if not paths:
        return None, [round(cell[1] + 1.0, 3), round(centre[1], 3)]
    nearest = min(paths, key=lambda p: min((x - centre[0]) ** 2 + (y - centre[1]) ** 2 for x, y in p))
    link = max(nearest, key=lambda p: p[0] * direction[0] + p[1] * direction[1])
    d = " ".join("M" + " L".join(f"{x:.2f},{y:.2f}" for x, y in p[::2]) + " Z" for p in paths)
    return d, [round(float(link[0]), 3), round(float(link[1]), 3)]


# Titles with which the LLM says that it found no shared pattern.
NO_PATTERN = re.compile(r"^(none|null|n/?a)\b|^(no|not) (common|shared|clear|majority|consistent|single|dominant|visual)\b", re.I)


def _concept_name(source, pid, record):
    """(plain-language name, whether it is a real description) of one concept at this patch."""
    record = record or {}
    if source == "visual":
        title = str(record.get("title") or "").strip().rstrip(".")
        # A title only describes this patch if the LLM did not list the patch as an exception to it.
        if title and not NO_PATTERN.match(title) and record.get("anchor_supports") is not False:
            return title, True
        return f"Visual pattern {_name(source, pid)}", False
    if record.get("matched"):
        static = record.get("static_fraction")
        if static is not None and static > 0.5:          # most of the concept's valid flow is below the motion threshold
            return "Little movement", True
        if record.get("motion_bin") is not None:
            return f"Movement {DIRECTION_WORDS[int(record['motion_bin']) % 8]}", True
        if static is not None:
            return "Movement in mixed directions", True
    return f"Motion pattern {_name(source, pid)}", False


def _position_name(block):
    """Plain words for a 5x5 block name such as 'top boundary-left'."""
    row, _, col = str(block or "").partition("-")
    if row not in ROW_WORDS or col not in COL_WORDS:
        return "Position in the frame"
    row, col = ROW_WORDS[row], COL_WORDS[col]
    if row and col:
        return f"{row} {col} of the frame"
    return f"{row} part of the frame" if row else f"{col.capitalize()} side of the frame" if col else "Centre of the frame"


def _whole_percent(shares):
    """Shares as whole percentages that add up to exactly 100 (largest remainder)."""
    raw = [100 * max(0.0, s) for s in shares]
    total = sum(raw) or 1.0
    raw = [100 * v / total for v in raw]
    out = [int(math.floor(v)) for v in raw]
    for i in sorted(range(len(raw)), key=lambda i: out[i] - raw[i])[:100 - sum(out)]:
        out[i] += 1
    return out


def concept_priority_grids(maps, frame, source, prototype_id):
    """One concept's priority at every cell, with and without the contextual score.

    scene: softmax over the source's tokens of z = (u + lambda*c)/tau + log a, as the model does;
    alone: the same softmax with lambda*c removed. Both x H*W (1 = the source's average patch) and
    0 where the concept is not among the cell's slots. The scene version must rebuild the
    model's own M, otherwise nothing is returned."""
    params = ((maps or {}).get(source) or {}).get("logit_parameters") or {}
    if not params.get("available"):
        return {"available": False, "reason": params.get("reason") or "lambda and tau of the priority logit are unknown"}
    lam, tau = float(params["lambda"]), float(params["tau"])
    tokens = [(cell, s) for cell, slots in slot_table(maps).items() for s in slots
              if s["source"] == source and s.get("valid") and (s.get("activation") or 0) > 0
              and s.get("unary") is not None and s.get("contextual") is not None]
    if not tokens:
        return {"available": False, "reason": f"no valid {source} concept slots in this frame"}
    h, w = maps["grid"]
    u = np.array([float(s["unary"]) for _, s in tokens])
    c = np.array([float(s["contextual"]) for _, s in tokens])
    log_a = np.log([float(s["activation"]) for _, s in tokens])
    out = {}
    for key, z in (("scene", (u + lam * c) / tau + log_a), ("alone", u / tau + log_a)):
        mass = np.exp(z - z.max())
        mass *= h * w / mass.sum()
        concept, everything = np.zeros((h, w)), np.zeros((h, w))
        for (cell, s), m in zip(tokens, mass):
            everything[cell] += m
            if int(s["prototype_id"]) == int(prototype_id):
                concept[cell] += m
        out[key] = concept
        if key == "scene":
            model = frame["M"].get(source)
            if model is None:
                return {"available": False, "reason": "contribution weights not in the model output"}
            error = float(np.nanmax(np.abs(everything - model)) / max(float(np.nanmax(model)), 1e-12))
            if not error <= RECONSTRUCTION_TOLERANCE:
                return {"available": False,
                        "reason": f"lambda and tau rebuild the model's priorities only to within {error:.0%}; "
                                  "set PRIORITY_LAMBDA and PRIORITY_TAU"}
            out["reconstruction_error"] = error
    return {"available": True, **out}


def _context_panel(grids, cell):
    """The maps ignoring and considering the rest of the scene, and what the scene changes at this patch."""
    if not grids["available"]:
        return grids
    alone, scene = float(grids["alone"][cell]), float(grids["scene"][cell])
    change = ("same" if abs(scene - alone) <= SAME_MARGIN * max(scene, alone) else "more" if scene > alone else "less")
    return {"available": True, "alone": _json_grid(grids["alone"]), "scene": _json_grid(grids["scene"]),
            "max": _r(max(float(grids["alone"].max()), float(grids["scene"].max())), 6),
            "at_patch": {"alone": _r(alone), "scene": _r(scene)}, "change": change,
            "reconstruction_error": _r(grids["reconstruction_error"], 6),
            "text": {"more": "The rest of the scene makes this pattern stand out more in this patch.",
                     "less": "The rest of the scene makes this pattern stand out less in this patch.",
                     "same": "The rest of the scene barely changes how much this pattern stands out in this patch."}[change],
            "definition": ("the concept's share of its source's priority, with the contextual score (right) and with the "
                           "term lambda*c removed (left); same colour scale")}


def _slot_at(maps, cell, source, prototype_id):
    return next((s for s in slot_table(maps).get(tuple(cell)) or [] if s["source"] == source and s.get("valid")
                 and s.get("priority") is not None and int(s["prototype_id"]) == int(prototype_id)), None)


def similar_patch(info, maps, frame, cell, source, prototype_id):
    """One patch with the same concept that the model ranks lower, and the largest gate difference.

    Choice (the same for every patch, whatever the reason turns out to be): outside the report's
    salient set and not touching this patch if possible, then the highest activation of the concept."""
    saliency, gate = frame["saliency"], frame["gate"]
    if saliency is None:
        return {"available": False, "reason": "The final saliency map is not in this report."}
    h, w = maps["grid"]
    me, mine = tuple(cell), _slot_at(maps, cell, source, prototype_id)
    candidates = []
    for q in slot_table(maps):
        slot = _slot_at(maps, q, source, prototype_id)
        if q == me or slot is None or not saliency[q] < saliency[me]:
            continue
        candidates.append((_rank(saliency, q) > int(info.get("salient_count") or 1),
                           max(abs(q[0] - me[0]), abs(q[1] - me[1])) > 1, float(slot.get("activation") or 0), q, slot))
    if not candidates or mine is None:
        return {"available": False, "reason": "No other patch in this frame shows this pattern and ranks lower."}
    *_, q, slot = max(candidates, key=lambda x: (x[0], x[1], x[2], -x[3][0], -x[3][1]))
    out = {"available": True, "cell": list(q), "gate_gap": _r(float(gate[me] - gate[q]))}
    if gate[q] >= gate[me]:
        return {**out, "term": "later", "source": None,
                "text": "It shows the same pattern. Later stages of the model rank it lower, which this figure does not explain."}
    lead = {p: float(s["priority"]) * h * w for p, s in ((me, mine), (q, slot))}
    other = "temporal" if source == "visual" else "visual"
    gaps = {"concept": lead[me] - lead[q]}
    if source in frame["wM"]:
        gaps["same_source"] = float(frame["wM"][source][me] - frame["wM"][source][q]) - gaps["concept"]
    for name in (other, "position"):
        if name in frame["wM"]:
            gaps[name] = float(frame["wM"][name][me] - frame["wM"][name][q])
    term = max(gaps, key=gaps.get)
    looks = {"visual": "visual patterns", "temporal": "motion"}
    if term == "concept":
        params = ((maps or {}).get(source) or {}).get("logit_parameters") or {}
        words, factors = "this pattern counts for less there", {}
        weight = frame["w"].get(source)
        if params.get("available") and weight is not None and weight[me] > 0 and weight[q] > 0 \
                and (mine.get("activation") or 0) > 0 and (slot.get("activation") or 0) > 0:
            lam, tau = float(params["lambda"]), float(params["tau"])
            factors = {"it matches the pattern less closely": math.log(mine["activation"] / slot["activation"]),
                       "the rest of the scene makes the pattern stand out less there": lam * (mine["contextual"] - slot["contextual"]) / tau,
                       "the pattern itself scores lower there": (mine["unary"] - slot["unary"]) / tau,
                       f"the model relies less on {looks[source]} there": math.log(weight[me] / weight[q])}
            words = max(factors, key=factors.get)
        target = source
    elif term == "same_source":
        target, words = source, (f"its other {'visual' if source == 'visual' else 'motion'} patterns add less")
    elif term == "position":
        lower = frame["M"].get("position") is not None and frame["M"]["position"][q] < frame["M"]["position"][me]
        target, words = "position", ("it is in a place the model favours less" if lower
                                     else "the model relies less on position there")
    else:
        target, words = term, ("its motion adds less" if term == "temporal" else "what it looks like adds less")
    return {**out, "term": term, "source": target, "reason_words": words, "gaps": {k: _r(v) for k, v in gaps.items()},
            "text": f"It shows the same pattern but ranks lower. The biggest difference: {words}."}


def _headline(lead, change, in_gate_top, strongest=True):
    """The one-sentence summary as {before, name, after, source}; `name` is coloured by source.

    strongest: False when a concept that could not be described has a larger share than `lead`."""
    source, name, named = lead["source"], lead["name"], lead["named"]
    inner = name[0].lower() + name[1:]
    if source == "visual":
        clause = ("it looks like ", f"“{name}”", "") if named else ("it matches ", inner, "")
    elif source == "temporal":
        clause = ("of its motion (", inner, ")")
    else:
        clause = ("of its position (", inner, ")")
    if not in_gate_top:
        start = ("The strongest reason the concept gate gives for this patch is " if strongest
                 else "Of the reasons that can be described, the strongest the concept gate gives for this patch is ")
    elif lead["share"] > 0.5:
        start = "This patch stands out mainly because "
    elif strongest:
        start = "The strongest single reason this patch stands out is "
    else:
        start = "Of the reasons that can be described for this patch, the strongest is "
    if not start.endswith("because "):       # "... is that it looks like" / "... is its motion"
        clause = (("that " + clause[0]) if source == "visual" else clause[0][3:], *clause[1:])
    tail = {"more": ", which stands out more here than it would alone",
            "less": ", which stands out less here than it would alone",
            "same": ", which stands out about as much here as it would alone"}.get(change, "")
    before, after = start + clause[0], clause[2] + (tail if source != "position" else "") + "."
    return {"before": before, "name": clause[1], "after": after, "source": source, "text": before + clause[1] + after}


def _rest_text(terms, shown, gate, rest_percent):
    """What "Everything else" includes: the sources without a card, with their exact share of the gate.

    When every source has a card, it names the sources of the concepts that are left over."""
    with_card = {t["source"] for t in shown}
    left = [t for t in terms if not any(t is s for s in shown)]
    sources = [s for s in SOURCES if s not in with_card] or [s for s in LETTER if any(t["source"] == s for t in left)]
    part, total = sum(t["value"] for t in left if t["source"] in sources), sum(t["value"] for t in left)
    # The whole bar's own percentage when nothing else is in it, so the two numbers agree.
    percent = rest_percent if total - part < 1e-9 * gate else min(rest_percent, int(round(100 * part / gate)))
    if percent <= 0:
        return None
    other = "" if len(with_card) < len(SOURCES) else "other "
    kinds = [s for s in sources if s in LETTER]
    names = [f"{other}{' and '.join(kinds)} concepts"] if kinds else []
    return f"Includes {percent}% from {' and '.join(names + (['position'] if 'position' in sources else []))}"


def level1_figure(info, maps, frame, cell, coverage):
    """Everything the report's main figure shows for one patch. All shares are exact gate terms."""
    h, w = maps["grid"]
    gate = float(frame["gate"][cell])
    if not gate > 0:
        return {"available": False, "reason": "the stage-4 gate is zero at this patch"}
    records = {s: {int(c["id"]): c for c in (info.get("concepts") or {}).get(s) or []} for s in LETTER}
    cards = info.get("cards") or {}
    terms = [{"source": s["source"], "id": int(s["prototype_id"]), "value": float(s["priority"]) * h * w}
             for s in slot_table(maps).get(cell) or []
             if s["source"] in LETTER and s.get("valid") and s.get("priority") is not None]
    if not terms:
        return {"available": False, "reason": "no decoder concept slots saved for this patch; rebuild the report"}
    if "position" in frame["wM"]:
        terms.append({"source": "position", "id": None, "value": float(frame["wM"]["position"][cell])})
    terms.sort(key=lambda t: -t["value"])
    for term in terms:
        source, pid = term["source"], term["id"]
        record = records[source].get(pid) if source in LETTER else None
        term["name"], term["named"] = (_concept_name(source, pid, record) if source in LETTER else
                                       (_position_name((info.get("position") or {}).get("block")), True))
        # Only described concepts are drawn. One still waiting for its LLM answer keeps its code as a name.
        term["described"] = term["named"] or bool((record or {}).get("pending"))
        term["examples"] = (record or {}).get("examples")
    described = [t for t in terms if t["described"]]
    undescribed = [t for t in terms if not t["described"]]
    if not described:
        return {"available": False, "reason": "none of this patch's concepts could be described"}
    shown, used = described[:FIGURE_TERMS], {}
    rest = max(0.0, gate - sum(t["value"] for t in shown))
    percents = _whole_percent([t["value"] / gate for t in shown] + [rest / gate])
    rest_text = _rest_text(terms, shown, gate, percents[-1])
    directions = ((1.0, -0.8), (1.0, 0.3), (0.7, 1.0))
    for i, term in enumerate(shown):
        source, pid = term["source"], term["id"]
        if source == "position":
            grid = frame["M"].get("position")
            term["map"] = _json_grid(grid) if grid is not None else None
        else:
            grid = concept_activation_grid(maps, source, pid)
            link = cards.get(source) or {}
            term["card"] = link.get(str(pid), link.get(pid))
        outline, start = _outline(grid, cell, directions[min(i, 2)]) if grid is not None else (None, [cell[1] + 1, cell[0] + .5])
        term.update(code=None if pid is None else _name(source, pid), value=_r(term["value"]),
                    share=_r(term["value"] / gate), percent=percents[i], shade=used.get(source, 0),
                    outline=outline, link=start)
        used[source] = used.get(source, 0) + 1
    # The context maps and the similar patch are about one concept: the largest described concept term.
    focus = next((t for t in described if t["source"] != "position"), None)
    if focus is None:
        context = similar = {"available": False, "reason": "None of this patch's concepts could be described"}
    else:
        context = _context_panel(concept_priority_grids(maps, frame, focus["source"], focus["id"]), cell)
        similar = similar_patch(info, maps, frame, cell, focus["source"], focus["id"])
    lead = shown[0]
    hidden = sum(t["value"] for t in undescribed) / gate
    return {"available": True, "terms": shown,
            # Concepts without a description are not drawn, but their share stays in "Everything else".
            "rest": {"share": _r(rest / gate), "percent": percents[-1], "count": len(terms) - len(shown),
                     "undescribed_share": _r(hidden), "undescribed": [_name(t["source"], t["id"]) for t in undescribed],
                     "text": rest_text},
            "focus": None if focus is None else {"source": focus["source"], "id": focus["id"], "name": focus["name"],
                                                 "named": focus["named"], "code": _name(focus["source"], focus["id"])},
            "headline": _headline(lead, context.get("change") if lead["source"] != "position" else None,
                                  coverage["in_gate_top"],
                                  strongest=not undescribed or undescribed[0]["value"] <= lead["value"]),
            "caution": (None if coverage["in_gate_top"] else
                        "Concepts explain only part of this patch. The concept gate does not rank it among the frame's "
                        f"top {coverage['salient_count']}, so later stages of the model raised it."),
            "context": context, "similar": similar,
            "note": ("This figure explains what the model's concept gate (stage 4) highlights. Later stages of the model "
                     "also shape the final saliency map.")}


# ----------------------------------------------------------------- entry point

def explain_patch(info, outdir=None, alpha=HEATMAP_ALPHA):
    """Build the fixed explanation template for one patch (structured data, no prose verdicts)."""
    maps = info.get("maps") or {}
    frame = source_grids(maps)
    if frame is None or not maps.get("grid"):
        return {"available": False, "reason": "stage-4 source contributions not in the model output"}
    cell = tuple(int(v) for v in info["cell"])
    table = sources_table(frame, cell)
    significant = [r["source"] for r in table["rows"] if r["significant"]]
    sections = []
    for source in SOURCES:
        if source not in significant:
            continue
        sheet = position_sheet(info, frame, cell) if source == "position" else concept_sheet(info, maps, frame, source, cell)
        sections.append({"source": source, "sheet": sheet, "others": higher_but_lower(frame, source, cell)})
    # Breadcrumb: gate -> largest source term -> its largest slot -> the factor that lifts it most.
    top = max(table["rows"], key=lambda r: r["wM"] or 0)
    path = [{"label": "Stage-4 gate", "value": f"{table['gate']:.2f}× frame average"},
            {"label": PRODUCT_NAME[top["source"]], "value": f"{100 * (top['share'] or 0):.0f}% of the gate (w {top['w']:.2f})"}]
    sheet = next((s["sheet"] for s in sections if s["source"] == top["source"]), None)
    if top["source"] != "position" and sheet is None:
        sheet = concept_sheet(info, maps, frame, top["source"], cell)
    if sheet and sheet.get("available") and top["source"] != "position" and sheet["rows"]:
        first = sheet["rows"][0]
        path.append({"label": first["name"], "value": f"{100 * (first['share_of_M'] or 0):.0f}% of M_{SYMBOL[top['source']]}"})
        if sheet.get("lift"):
            path.append({"label": "Above the frame average mostly through", "value": sheet["lift"]["words"]})
    coverage = coverage_line(info, frame, cell)
    try:
        figure = level1_figure(info, maps, frame, cell, coverage)
    except (KeyError, TypeError, ValueError, IndexError, StopIteration) as error:   # never lose the numbers below it
        figure = {"available": False, "reason": f"figure failed: {type(error).__name__}: {error}"}
    return {"available": True, "template": "gate_scoring_sheet_v1", "cell": list(cell), "figure": figure,
            "path": path, "coverage": coverage, "sources": table,
            "significant": significant, "sections": sections,
            "size": explanation_size(info, maps, frame, cell),
            "equations": EQUATIONS, "grid": maps["grid"], "frame": info.get("frame_file", "frame.png")}
