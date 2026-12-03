#!/usr/bin/env python3
"""Low-level visual similarity of image patches (no LLM, no learned features).

Five attribute families, each with a feature extractor and a distance:

  colour     CIELAB; achromatic share, chroma-weighted hue histogram (12 circular
             bins), lightness histogram, dominant Lab colours (k-means), and a
             distribution over 11 basic colour names (Berlin & Kay terms).
             Position-free: no localised colour comparison.
  contrast   RMS and robust Michelson contrast of lightness, mean lightness, and,
             when the surrounding context is given, patch-vs-surround differences
             in lightness, colour (Delta E) and edge orientation.
  structure  FINE structure (texture-scale edges): magnitude-weighted edge-orientation
             histogram (8 bins over 180 deg), structure-tensor dominant orientation
             and coherence, edge density.
  boundary   COARSE light/dark boundary: Otsu two-region split of lightness (split
             strength eta, bright-side direction over 360 deg = polarity, boundary
             orientation over 180 deg, balance = area share of the smaller region),
             plus heavily smoothed gradients (sigma = patch/8): a 16-bin signed
             direction histogram, the unsigned orientation histogram and coherence.
             Fine texture cannot drown out a single large boundary here.
  texture    measured on the ORIGINAL-resolution patch: grey, contrast-normalised;
             complex Gabor bank (wavelengths 4/8/16/32 px x 6 orientations) ->
             scale profile and per-scale anisotropy; rotation-invariant uniform LBP
             at (8 points, r=1) and (16 points, r=2). Distances: EMD for the scale
             profile, absolute difference for anisotropy, chi-square for LBP.

Group level: an attribute counts as SHARED only if (a) strictly more than half
of the patches have the same label and (b) random groups of the same size,
drawn from a pool of background patches, reach that agreement rarely (p <=
alpha). Continuous dispersion (mean pairwise distance) is tested the same way.
describe_shared_attributes() turns the result into short statements for an LLM,
which should then add only semantics.

Typical use (from explanation_report.py):

    feats = [extract_patch_features(model_crop, original_crop, context, box)
             for ... in patches]
    pool  = [extract_patch_features(...) for ... in random_background_patches]
    summary = summarize_group_similarity(feats, pool)
    concise = describe_group(summary)   # bullets + one paragraph + boundary geometry
    statements = describe_shared_attributes(summary)   # full legacy list

Inputs are RGB uint8 (or float in [0,1]) arrays, HxWx3. Dependencies: numpy,
scipy; OpenCV is used for Canny edges when installed. All outputs are plain
Python / JSON-ready values.
"""
from __future__ import annotations

import math
from itertools import combinations
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage
from scipy.signal import fftconvolve


# ---------------------------------------------------------------------------
# Basic conversions and histogram distances
# ---------------------------------------------------------------------------

def to_float_rgb(image) -> np.ndarray:
    """HxWx3 RGB as float64 in [0, 1] (uint8 or float input)."""
    a = np.asarray(image)
    if a.ndim != 3 or a.shape[-1] != 3 or min(a.shape[:2]) < 1:
        raise ValueError(f"Expected an HxWx3 RGB image, got shape {a.shape}.")
    a = a.astype(np.float64)
    if a.max(initial=0) > 1.0 + 1e-6:
        a = a / 255.0
    return np.clip(a, 0.0, 1.0)


def rgb_to_lab(image) -> np.ndarray:
    """sRGB (D65) to CIELAB; returns HxWx3 float64 (L in 0..100)."""
    rgb = to_float_rgb(image)
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    matrix = np.array([[0.4124564, 0.3575761, 0.1804375],
                       [0.2126729, 0.7151522, 0.0721750],
                       [0.0193339, 0.1191920, 0.9503041]])
    xyz = linear @ matrix.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16.0 / 116.0)
    lightness = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([lightness, a, b], axis=-1)


def grey(image) -> np.ndarray:
    """Perceptual lightness L*/100 in [0, 1]."""
    return rgb_to_lab(image)[..., 0] / 100.0


def normalise_histogram(values) -> np.ndarray:
    h = np.clip(np.asarray(values, dtype=np.float64), 0, None)
    total = h.sum()
    return h / total if total > 1e-12 else np.zeros_like(h)


def soft_circular_histogram(angles, weights, n_bins: int, period: float) -> np.ndarray:
    """Linear-interpolated histogram of angles on a circle of the given period."""
    angles = np.mod(np.asarray(angles, dtype=np.float64).ravel(), period)
    weights = np.asarray(weights, dtype=np.float64).ravel()
    position = angles / period * n_bins
    lower = np.floor(position).astype(np.int64)
    fraction = position - lower
    hist = np.bincount(lower % n_bins, weights=weights * (1 - fraction), minlength=n_bins)
    hist += np.bincount((lower + 1) % n_bins, weights=weights * fraction, minlength=n_bins)
    return hist


def circular_emd(p, q) -> float:
    """Exact EMD between two histograms on a circle, in [0, 1].

    Unit cost between neighbouring bins; the result is divided by n/2, the
    largest possible distance (all mass moved to the opposite bin)."""
    p, q = normalise_histogram(p), normalise_histogram(q)
    cumulative = np.cumsum(p - q)
    return float(np.abs(cumulative - np.median(cumulative)).sum() / (len(p) / 2.0))


def linear_emd(p, q) -> float:
    """EMD between histograms over ordered bins (e.g. scales), in [0, 1]."""
    p, q = normalise_histogram(p), normalise_histogram(q)
    if len(p) < 2:
        return 0.0
    return float(np.abs(np.cumsum(p - q)).sum() / (len(p) - 1))


def chi_square(p, q) -> float:
    """Symmetric chi-square distance 0.5 * sum (p-q)^2 / (p+q), in [0, 1]."""
    p, q = normalise_histogram(p), normalise_histogram(q)
    s = p + q
    mask = s > 1e-12
    return float(0.5 * np.sum((p[mask] - q[mask]) ** 2 / s[mask]))


# ---------------------------------------------------------------------------
# Colour
# ---------------------------------------------------------------------------

def basic_colour_names() -> Tuple[str, ...]:
    """The 11 basic colour terms, in the order of van de Weijer's w2c table."""
    return ("black", "blue", "brown", "grey", "green", "orange",
            "pink", "purple", "red", "white", "yellow")


def basic_colour_prototypes() -> np.ndarray:
    """Approximate CIELAB centres of the 11 basic colour terms (same order).

    Used only when no learned colour-naming table is supplied; the soft
    nearest-prototype assignment is an approximation of perceptual naming."""
    return np.array([
        [12.0, 0.0, 0.0],      # black
        [42.0, 12.0, -55.0],   # blue
        [38.0, 18.0, 28.0],    # brown
        [55.0, 0.0, 0.0],      # grey
        [55.0, -48.0, 42.0],   # green
        [65.0, 38.0, 65.0],    # orange
        [76.0, 32.0, 4.0],     # pink
        [40.0, 45.0, -38.0],   # purple
        [46.0, 66.0, 46.0],    # red
        [95.0, 0.0, 0.0],      # white
        [88.0, -6.0, 80.0],    # yellow
    ])


def colour_name_distribution(image, w2c_table=None, sigma: float = 18.0) -> np.ndarray:
    """Mean per-pixel probability of the 11 basic colour names.

    w2c_table: optional van de Weijer et al. (2009) table, shape (32768, 11),
    indexed by (R//8) + 32*(G//8) + 1024*(B//8). Without it, a soft assignment
    to basic_colour_prototypes() in CIELAB (Gaussian, sigma in Delta E) is used."""
    if w2c_table is not None:
        rgb = np.clip(np.round(to_float_rgb(image) * 255), 0, 255).astype(np.int64)
        index = rgb[..., 0] // 8 + 32 * (rgb[..., 1] // 8) + 1024 * (rgb[..., 2] // 8)
        probabilities = np.asarray(w2c_table, dtype=np.float64)[index.ravel()]
        return normalise_histogram(probabilities.mean(axis=0))
    lab = rgb_to_lab(image).reshape(-1, 3)
    d2 = ((lab[:, None, :] - basic_colour_prototypes()[None]) ** 2).sum(-1)
    weights = np.exp(-(d2 - d2.min(axis=1, keepdims=True)) / (2 * sigma ** 2))
    weights /= weights.sum(axis=1, keepdims=True)
    return weights.mean(axis=0)


def dominant_colours(lab_pixels, k: int = 3, iterations: int = 20,
                     max_pixels: int = 2000, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """k-means in CIELAB; returns (centres [k,3], weights [k]) sorted by weight."""
    x = np.asarray(lab_pixels, dtype=np.float64).reshape(-1, 3)
    rng = np.random.default_rng(seed)
    if len(x) > max_pixels:
        x = x[rng.choice(len(x), max_pixels, replace=False)]
    k = max(1, min(int(k), len(np.unique(np.round(x, 1), axis=0))))
    centres = [x[rng.integers(len(x))]]
    for _ in range(1, k):  # k-means++ initialisation
        d2 = np.min(((x[:, None] - np.array(centres)[None]) ** 2).sum(-1), axis=1)
        centres.append(x[rng.choice(len(x), p=d2 / d2.sum())] if d2.sum() > 0 else x[rng.integers(len(x))])
    centres = np.array(centres)
    for _ in range(iterations):
        labels = ((x[:, None] - centres[None]) ** 2).sum(-1).argmin(axis=1)
        updated = np.array([x[labels == j].mean(axis=0) if np.any(labels == j) else centres[j]
                            for j in range(k)])
        if np.allclose(updated, centres):
            break
        centres = updated
    labels = ((x[:, None] - centres[None]) ** 2).sum(-1).argmin(axis=1)
    weights = np.bincount(labels, minlength=k) / len(labels)
    order = np.argsort(-weights)
    return centres[order], weights[order]


def colour_features(image, chroma_threshold: float = 10.0, n_hue_bins: int = 12,
                    n_lightness_bins: int = 8, n_dominant: int = 3, w2c_table=None,
                    seed: int = 0) -> Dict[str, Any]:
    """Position-free colour description of one patch."""
    lab = rgb_to_lab(image)
    pixels = lab.reshape(-1, 3)
    chroma = np.hypot(pixels[:, 1], pixels[:, 2])
    chromatic = chroma >= chroma_threshold
    hue = np.arctan2(pixels[:, 2], pixels[:, 1])
    hue_hist = (soft_circular_histogram(hue[chromatic], chroma[chromatic], n_hue_bins, 2 * math.pi)
                if chromatic.any() else np.zeros(n_hue_bins))
    light_hist = np.histogram(np.clip(pixels[:, 0], 0, 100), bins=n_lightness_bins, range=(0, 100))[0]
    centres, weights = dominant_colours(pixels, n_dominant, seed=seed)
    names = colour_name_distribution(image, w2c_table)
    return {
        "achromatic_fraction": float(1.0 - chromatic.mean()),
        "mean_chroma": float(chroma.mean()),
        "mean_lab": pixels.mean(axis=0).tolist(),
        "hue_histogram": normalise_histogram(hue_hist).tolist(),
        "lightness_histogram": normalise_histogram(light_hist).tolist(),
        "dominant_lab": centres.tolist(),
        "dominant_weights": weights.tolist(),
        "colour_names": names.tolist(),
        "dominant_name": basic_colour_names()[int(np.argmax(names))],
    }


def dominant_colour_distance(centres_a, weights_a, centres_b, weights_b) -> float:
    """Symmetric weighted nearest-centre Delta E between dominant colours, /100."""
    a, b = np.asarray(centres_a, float), np.asarray(centres_b, float)
    wa, wb = normalise_histogram(weights_a), normalise_histogram(weights_b)
    d = np.sqrt(((a[:, None] - b[None]) ** 2).sum(-1))
    return float(0.5 * (wa @ d.min(axis=1) + wb @ d.min(axis=0)) / 100.0)


def colour_distance(a: Dict[str, Any], b: Dict[str, Any], min_chromatic: float = 0.05) -> Dict[str, Optional[float]]:
    """Component distances between two colour_features() results (0 = identical)."""
    both_chromatic = (1 - a["achromatic_fraction"] >= min_chromatic
                      and 1 - b["achromatic_fraction"] >= min_chromatic)
    return {
        "hue_emd": circular_emd(a["hue_histogram"], b["hue_histogram"]) if both_chromatic else None,
        "lightness_emd": linear_emd(a["lightness_histogram"], b["lightness_histogram"]),
        "colour_name_distance": float(0.5 * np.abs(np.subtract(a["colour_names"], b["colour_names"])).sum()),
        "dominant_colour_distance": dominant_colour_distance(
            a["dominant_lab"], a["dominant_weights"], b["dominant_lab"], b["dominant_weights"]),
        "achromatic_difference": abs(a["achromatic_fraction"] - b["achromatic_fraction"]),
    }


# ---------------------------------------------------------------------------
# Structure (also used for patch-vs-surround orientation contrast)
# ---------------------------------------------------------------------------

def gradients(grey_image, smoothing: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """Sobel gradients (gx right, gy UP) of a lightly smoothed grey image."""
    g = ndimage.gaussian_filter(np.asarray(grey_image, dtype=np.float64), smoothing) if smoothing else grey_image
    gx = ndimage.sobel(g, axis=1, mode="reflect")
    gy = -ndimage.sobel(g, axis=0, mode="reflect")  # image rows run downward
    return gx, gy


def edge_orientation_histogram(grey_image, n_bins: int = 8, smoothing: float = 1.0,
                               mask=None) -> np.ndarray:
    """Magnitude-weighted EDGE orientations over [0, 180) deg; 0 = horizontal edge."""
    gx, gy = gradients(grey_image, smoothing)
    magnitude = np.hypot(gx, gy)
    edge_angle = np.mod(np.arctan2(gy, gx) + math.pi / 2, math.pi)
    if mask is not None:
        magnitude, edge_angle = magnitude[mask], edge_angle[mask]
    return normalise_histogram(soft_circular_histogram(edge_angle, magnitude, n_bins, math.pi))


def edge_density(grey_image, low: int = 50, high: int = 150) -> float:
    """Fraction of Canny edge pixels (absolute thresholds on 0..255 lightness)."""
    g8 = np.clip(np.round(np.asarray(grey_image) * 255), 0, 255).astype(np.uint8)
    try:
        import cv2
        edges = cv2.Canny(g8, low, high) > 0
    except ImportError:  # gradient-threshold fallback
        gx, gy = gradients(g8 / 255.0)
        edges = np.hypot(gx, gy) > high / 255.0
    return float(edges.mean())


def structure_features(image, n_bins: int = 8, smoothing: float = 1.0) -> Dict[str, Any]:
    """Edge-orientation histogram, structure tensor and edge density of one patch."""
    g = grey(image)
    gx, gy = gradients(g, smoothing)
    jxx, jyy, jxy = float((gx * gx).sum()), float((gy * gy).sum()), float((gx * gy).sum())
    root = math.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2)
    l1, l2 = (jxx + jyy + root) / 2, (jxx + jyy - root) / 2
    coherence = (l1 - l2) / (l1 + l2) if l1 + l2 > 1e-12 else 0.0
    gradient_angle = 0.5 * math.atan2(2 * jxy, jxx - jyy)
    edge_angle = math.degrees((gradient_angle + math.pi / 2) % math.pi)
    return {
        "orientation_histogram": edge_orientation_histogram(g, n_bins, smoothing).tolist(),
        "coherence": float(coherence),
        "dominant_edge_orientation_degrees": float(edge_angle),
        "mean_gradient_magnitude": float(np.hypot(gx, gy).mean()),
        "edge_density": edge_density(g),
    }


def angular_difference_degrees(a: float, b: float, period: float = 180.0) -> float:
    d = abs(a - b) % period
    return min(d, period - d)


def structure_distance(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Optional[float]]:
    """Component distances between two structure_features() results."""
    weight = min(a["coherence"], b["coherence"])
    return {
        "orientation_emd": circular_emd(a["orientation_histogram"], b["orientation_histogram"]),
        "coherence_difference": abs(a["coherence"] - b["coherence"]),
        # Dominant orientation only means something when both patches are oriented.
        "dominant_orientation_difference": (
            angular_difference_degrees(a["dominant_edge_orientation_degrees"],
                                       b["dominant_edge_orientation_degrees"]) / 90.0
            if weight >= 0.2 else None),
        "edge_density_difference": abs(a["edge_density"] - b["edge_density"]),
    }


# ---------------------------------------------------------------------------
# Coarse light/dark boundary (polarity-aware)
# ---------------------------------------------------------------------------

def otsu_split(values, n_bins: int = 256) -> Tuple[float, float]:
    """Otsu threshold of values in [0, 1] and eta = between-class / total variance."""
    v = np.clip(np.asarray(values, dtype=np.float64).ravel(), 0.0, 1.0)
    total_variance = v.var()
    if total_variance < 1e-10:
        return float(v.mean()), 0.0
    hist, edges = np.histogram(v, bins=n_bins, range=(0.0, 1.0))
    p = hist / hist.sum()
    centres = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(p)
    m0 = np.cumsum(p * centres)
    mean = m0[-1]
    w1 = 1.0 - w0
    valid = (w0 > 1e-12) & (w1 > 1e-12)
    between = np.zeros_like(w0)
    between[valid] = (mean * w0[valid] - m0[valid]) ** 2 / (w0[valid] * w1[valid])
    k = int(np.argmax(between))
    return float(edges[k + 1]), float(np.clip(between[k] / total_variance, 0.0, 1.0))


def direction_word(degrees: float) -> str:
    """Direction (0 = right, 90 = up, y up) as a word: right, upper right, above, ..."""
    words = ("right", "upper right", "above", "upper left", "left", "lower left", "below", "lower right")
    return words[int(((degrees % 360) + 22.5) // 45) % 8]


def boundary_features(image, coarse_sigma_fraction: float = 0.125, n_signed_bins: int = 16,
                      n_unsigned_bins: int = 8, flat_std: float = 1e-3) -> Dict[str, Any]:
    """Coarse light/dark boundary of one patch (model-input crop).

    Angles use x to the right and y UP. bright_direction_degrees points from the
    dark region's centre to the bright region's centre (0 = bright on the right,
    90 = bright above, 270 = bright below). boundary_orientation_degrees is the
    boundary line itself, perpendicular to that (0 = horizontal, 90 = vertical).
    Coarse gradient directions also point from dark to bright."""
    lightness = grey(image)
    height, width = lightness.shape
    result: Dict[str, Any] = {"flat": float(lightness.std()) < flat_std}
    if result["flat"]:
        result.update(split_strength=0.0, balance=0.0, separation=0.0, bright_fraction=0.0,
                      bright_direction_degrees=None, boundary_orientation_degrees=None,
                      signed_direction_histogram=np.zeros(n_signed_bins).tolist(),
                      coarse_orientation_histogram=np.zeros(n_unsigned_bins).tolist(),
                      coarse_coherence=0.0, coarse_edge_orientation_degrees=None,
                      polarity_consistency=0.0, coarse_sigma=None)
        return result
    threshold, eta = otsu_split(lightness)
    bright = lightness > threshold
    rows, cols = np.mgrid[:height, :width].astype(np.float64)
    x = (cols + 0.5) / width - 0.5          # aspect-neutral, centred coordinates
    y = 0.5 - (rows + 0.5) / height         # y up
    bright_fraction = float(bright.mean())
    if 0 < bright.sum() < bright.size:
        vector = np.array([x[bright].mean() - x[~bright].mean(), y[bright].mean() - y[~bright].mean()])
    else:
        vector = np.zeros(2)
    separation = float(np.hypot(*vector))
    direction = float(math.degrees(math.atan2(vector[1], vector[0])) % 360) if separation > 1e-9 else None
    sigma = max(1.0, coarse_sigma_fraction * min(height, width))
    gx, gy = gradients(lightness, sigma)     # gradients point dark -> bright
    magnitude = np.hypot(gx, gy)
    signed = soft_circular_histogram(np.arctan2(gy, gx), magnitude, n_signed_bins, 2 * math.pi)
    unsigned = soft_circular_histogram(np.mod(np.arctan2(gy, gx) + math.pi / 2, math.pi),
                                       magnitude, n_unsigned_bins, math.pi)
    jxx, jyy, jxy = float((gx * gx).sum()), float((gy * gy).sum()), float((gx * gy).sum())
    root = math.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2)
    coherence = root / (jxx + jyy) if jxx + jyy > 1e-12 else 0.0
    edge_orientation = math.degrees((0.5 * math.atan2(2 * jxy, jxx - jyy) + math.pi / 2) % math.pi)
    mean_vector = np.array([gx.mean(), gy.mean()])
    result.update(
        split_strength=eta, otsu_threshold=threshold, bright_fraction=bright_fraction,
        balance=float(min(bright_fraction, 1.0 - bright_fraction)), separation=separation,
        bright_direction_degrees=direction,
        boundary_orientation_degrees=((direction + 90.0) % 180.0) if direction is not None else None,
        signed_direction_histogram=normalise_histogram(signed).tolist(),
        coarse_orientation_histogram=normalise_histogram(unsigned).tolist(),
        coarse_coherence=float(coherence), coarse_edge_orientation_degrees=float(edge_orientation),
        # 1 = every coarse gradient points the same way (one clean boundary)
        polarity_consistency=float(np.hypot(*mean_vector) / max(magnitude.mean(), 1e-12)),
        coarse_sigma=float(sigma))
    return result


def boundary_distance(a: Dict[str, Any], b: Dict[str, Any], min_split: float = 0.5) -> Dict[str, Optional[float]]:
    """Component distances between two boundary_features() results.

    Polarity and boundary-orientation differences are only defined when both
    patches have a split of at least min_split (eta); otherwise the direction
    of a weak split is noise."""
    both_split = (a["bright_direction_degrees"] is not None and b["bright_direction_degrees"] is not None
                  and a["split_strength"] >= min_split and b["split_strength"] >= min_split)
    return {
        "signed_direction_emd": circular_emd(a["signed_direction_histogram"], b["signed_direction_histogram"]),
        "coarse_orientation_emd": circular_emd(a["coarse_orientation_histogram"], b["coarse_orientation_histogram"]),
        "polarity_difference": (angular_difference_degrees(a["bright_direction_degrees"],
                                                           b["bright_direction_degrees"], 360.0) / 180.0
                                if both_split else None),
        "boundary_orientation_difference": (angular_difference_degrees(a["boundary_orientation_degrees"],
                                                                       b["boundary_orientation_degrees"]) / 90.0
                                            if both_split else None),
        "split_strength_difference": abs(a["split_strength"] - b["split_strength"]),
    }


# ---------------------------------------------------------------------------
# Contrast (patch alone, and patch vs its surround)
# ---------------------------------------------------------------------------

def contrast_features(image, context=None, patch_box=None, surround_width: Optional[int] = None,
                      n_orientation_bins: int = 8) -> Dict[str, Any]:
    """Contrast of one patch; centre-surround terms when context is given.

    context: RGB image containing the patch; patch_box: (left, top, right, bottom)
    of the patch inside context (half-open pixel box). surround_width: ring width
    in pixels around the box (default: the patch size; whole context if None and
    the context is smaller)."""
    lab = rgb_to_lab(image)
    lightness = lab[..., 0] / 100.0
    low, high = np.percentile(lightness, [5, 95])
    result = {
        "rms_contrast": float(lightness.std()),
        "michelson_contrast": float((high - low) / (high + low)) if high + low > 1e-6 else 0.0,
        "mean_lightness": float(lightness.mean()),
        "dynamic_range": float(high - low),
        "surround_available": False,
    }
    if context is None or patch_box is None:
        return result
    context_lab = rgb_to_lab(context)
    height, width = context_lab.shape[:2]
    left, top, right, bottom = (int(v) for v in patch_box)
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError("patch_box lies outside the context image.")
    ring = surround_width if surround_width is not None else max(right - left, bottom - top)
    region = np.zeros((height, width), bool)
    region[max(0, top - ring):min(height, bottom + ring), max(0, left - ring):min(width, right + ring)] = True
    region[top:bottom, left:right] = False
    if region.sum() < 16:
        return result
    inside = context_lab[top:bottom, left:right].reshape(-1, 3)
    outside = context_lab[region]
    grey_context = context_lab[..., 0] / 100.0
    inner_mask = np.zeros((height, width), bool)
    inner_mask[top:bottom, left:right] = True
    patch_orientation = edge_orientation_histogram(grey_context, n_orientation_bins, mask=inner_mask)
    surround_orientation = edge_orientation_histogram(grey_context, n_orientation_bins, mask=region)
    result.update(
        surround_available=True,
        lightness_surround_difference=float(abs(inside[:, 0].mean() - outside[:, 0].mean()) / 100.0),
        colour_surround_difference=float(np.linalg.norm(inside.mean(axis=0) - outside.mean(axis=0)) / 100.0),
        contrast_surround_ratio=float((inside[:, 0].std() + 1e-3) / (outside[:, 0].std() + 1e-3)),
        orientation_surround_difference=circular_emd(patch_orientation, surround_orientation),
    )
    return result


def contrast_distance(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Optional[float]]:
    """Component distances between two contrast_features() results."""
    both = a.get("surround_available") and b.get("surround_available")
    return {
        "rms_contrast_difference": abs(a["rms_contrast"] - b["rms_contrast"]),
        "mean_lightness_difference": abs(a["mean_lightness"] - b["mean_lightness"]),
        "colour_surround_difference": (abs(a["colour_surround_difference"] - b["colour_surround_difference"])
                                       if both else None),
        "log_contrast_ratio_difference": (abs(math.log(a["contrast_surround_ratio"]) - math.log(b["contrast_surround_ratio"]))
                                          if both else None),
    }


# ---------------------------------------------------------------------------
# Texture (original-resolution patch)
# ---------------------------------------------------------------------------

def gabor_kernel(wavelength: float, theta: float, bandwidth_sigma: float = 0.56,
                 aspect: float = 1.0, truncate: float = 3.0) -> np.ndarray:
    """Complex Gabor kernel, zero DC, unit L2 norm. sigma = 0.56 * wavelength (~1 octave)."""
    sigma = bandwidth_sigma * wavelength
    half = int(math.ceil(truncate * sigma))
    y, x = np.mgrid[-half:half + 1, -half:half + 1].astype(np.float64)
    xr = x * math.cos(theta) + y * math.sin(theta)
    yr = -x * math.sin(theta) + y * math.cos(theta)
    envelope = np.exp(-(xr ** 2 + (aspect * yr) ** 2) / (2 * sigma ** 2))
    kernel = envelope * np.exp(1j * 2 * math.pi * xr / wavelength)
    kernel -= envelope * (kernel.sum() / envelope.sum())  # remove DC response
    return kernel / np.sqrt((np.abs(kernel) ** 2).sum())


def gabor_energies(grey_image, wavelengths: Sequence[float] = (4, 8, 16, 32),
                   n_orientations: int = 6) -> np.ndarray:
    """Mean squared magnitude of each complex Gabor response, [scales, orientations].

    The image is mirror-padded by each kernel's half-size, so kernels larger than
    the patch (coarsest scale on small patches) see a reflected continuation."""
    g = np.asarray(grey_image, dtype=np.float64)
    energies = np.zeros((len(wavelengths), n_orientations))
    for i, wavelength in enumerate(wavelengths):
        for j in range(n_orientations):
            kernel = gabor_kernel(wavelength, math.pi * j / n_orientations)
            half = kernel.shape[0] // 2
            padded = np.pad(g, half, mode="symmetric")
            response = fftconvolve(padded, kernel, mode="valid")
            energies[i, j] = float(np.mean(np.abs(response) ** 2))
    return energies


def lbp_histogram(grey_image, points: int = 8, radius: float = 1.0) -> np.ndarray:
    """Rotation-invariant uniform LBP histogram (points + 2 bins).

    Bin c (0..points) = uniform patterns with c neighbours >= centre; the last
    bin collects all non-uniform patterns. Samples use bilinear interpolation;
    border pixels without a full neighbourhood are excluded."""
    g = np.asarray(grey_image, dtype=np.float64)
    height, width = g.shape
    margin = int(math.ceil(radius)) + 1
    if height <= 2 * margin or width <= 2 * margin:
        raise ValueError("Patch too small for this LBP radius.")
    yy, xx = np.mgrid[margin:height - margin, margin:width - margin].astype(np.float64)
    centre = g[margin:height - margin, margin:width - margin]
    bits = []
    for p in range(points):
        angle = 2 * math.pi * p / points
        sample = ndimage.map_coordinates(g, [yy - radius * math.sin(angle), xx + radius * math.cos(angle)],
                                         order=1, mode="reflect")
        bits.append(sample >= centre - 1e-12)
    bits = np.stack(bits)  # [points, H', W']
    transitions = (bits != np.roll(bits, 1, axis=0)).sum(axis=0)
    codes = np.where(transitions <= 2, bits.sum(axis=0), points + 1)
    return normalise_histogram(np.bincount(codes.ravel(), minlength=points + 2))


def texture_features(original_resolution_patch, wavelengths: Sequence[float] = (4, 8, 16, 32),
                     n_orientations: int = 6, lbp_configs: Sequence[Tuple[int, float]] = ((8, 1.0), (16, 2.0)),
                     flat_std: float = 1e-3) -> Dict[str, Any]:
    """Contrast-normalised texture of a patch cut from the ORIGINAL frame."""
    g = grey(original_resolution_patch)
    std = float(g.std())
    result: Dict[str, Any] = {"lightness_std": std, "flat": std < flat_std,
                              "patch_size": list(g.shape), "wavelengths": list(wavelengths),
                              "n_orientations": int(n_orientations)}
    if result["flat"]:
        result.update(scale_profile=None, anisotropy=None, energy_distribution=None,
                      lbp={f"P{p}_R{r:g}": None for p, r in lbp_configs})
        return result
    z = (g - g.mean()) / std  # contrast removed: texture describes pattern shape only
    energies = gabor_energies(z, wavelengths, n_orientations)
    distribution = normalise_histogram(energies.ravel()).reshape(energies.shape)
    anisotropy = energies.max(axis=1) / np.maximum(energies.mean(axis=1), 1e-12)
    scale_profile = distribution.sum(axis=1)
    result.update(
        scale_profile=scale_profile.tolist(),
        anisotropy=anisotropy.tolist(),
        # (a - 1)/(n - 1): 0 = isotropic, 1 = all energy in one orientation.
        anisotropy_normalised=((anisotropy - 1) / max(n_orientations - 1, 1)).tolist(),
        scale_centroid=float(np.dot(scale_profile, np.arange(len(wavelengths))) / max(len(wavelengths) - 1, 1)),
        scale_concentration=float(scale_profile.max()),
        energy_distribution=distribution.tolist(),
        lbp={f"P{p}_R{r:g}": lbp_histogram(z, p, r).tolist() for p, r in lbp_configs},
    )
    return result


def texture_distance(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Optional[float]]:
    """Component distances between two texture_features() results."""
    if a["flat"] or b["flat"]:
        same = a["flat"] and b["flat"]
        value = 0.0 if same else 1.0
        return {"scale_emd": value, "anisotropy_difference": value, "lbp_chi_square": value}
    return {
        "scale_emd": linear_emd(a["scale_profile"], b["scale_profile"]),
        "anisotropy_difference": float(np.mean(np.abs(np.subtract(a["anisotropy_normalised"],
                                                                  b["anisotropy_normalised"])))),
        "lbp_chi_square": float(np.mean([chi_square(a["lbp"][key], b["lbp"][key]) for key in a["lbp"]])),
    }


# ---------------------------------------------------------------------------
# One patch, all families
# ---------------------------------------------------------------------------

def extract_patch_features(model_input_patch, original_resolution_patch=None, context=None,
                           patch_box=None, w2c_table=None) -> Dict[str, Any]:
    """All four families for one patch.

    model_input_patch: the patch as the model saw it (colour, contrast, structure).
    original_resolution_patch: the same cell cut from the original frame (texture);
        falls back to model_input_patch, recorded in texture['source'].
    context / patch_box: surrounding image and the patch box inside it (contrast)."""
    texture_source = "original_resolution" if original_resolution_patch is not None else "model_input"
    texture = texture_features(original_resolution_patch if original_resolution_patch is not None
                               else model_input_patch)
    texture["source"] = texture_source
    return {
        "colour": colour_features(model_input_patch, w2c_table=w2c_table),
        "contrast": contrast_features(model_input_patch, context, patch_box),
        "structure": structure_features(model_input_patch),
        "boundary": boundary_features(model_input_patch),
        "texture": texture,
    }


def family_distance(a: Dict[str, Any], b: Dict[str, Any], family: str) -> Dict[str, Optional[float]]:
    functions = {"colour": colour_distance, "contrast": contrast_distance,
                 "structure": structure_distance, "boundary": boundary_distance,
                 "texture": texture_distance}
    return functions[family](a[family], b[family])


def pairwise_distances(features: Sequence[Dict[str, Any]], family: str) -> Dict[str, np.ndarray]:
    """{component: [n, n] matrix} with NaN where a component is undefined."""
    n = len(features)
    matrices: Dict[str, np.ndarray] = {}
    for i, j in combinations(range(n), 2):
        for name, value in family_distance(features[i], features[j], family).items():
            matrix = matrices.setdefault(name, np.full((n, n), np.nan))
            matrix[i, j] = matrix[j, i] = np.nan if value is None else value
    for matrix in matrices.values():
        np.fill_diagonal(matrix, 0.0)
    return matrices


def distance_components() -> Dict[str, Tuple[str, ...]]:
    return {
        "colour": ("hue_emd", "lightness_emd", "colour_name_distance", "dominant_colour_distance",
                   "achromatic_difference"),
        "contrast": ("rms_contrast_difference", "mean_lightness_difference", "colour_surround_difference",
                     "log_contrast_ratio_difference"),
        "structure": ("orientation_emd", "coherence_difference", "dominant_orientation_difference",
                      "edge_density_difference"),
        "boundary": ("signed_direction_emd", "coarse_orientation_emd", "polarity_difference",
                     "boundary_orientation_difference", "split_strength_difference"),
        "texture": ("scale_emd", "anisotropy_difference", "lbp_chi_square"),
    }


# ---------------------------------------------------------------------------
# Categorical labels (thresholds fitted on a background pool)
# ---------------------------------------------------------------------------

def _scalar_attributes() -> Dict[str, Tuple[str, str, Tuple[str, str, str]]]:
    """attribute -> (family, feature key, (low, middle, high) label words)."""
    return {
        "colourfulness": ("colour", "mean_chroma", ("muted", "moderately saturated", "vivid")),
        "lightness": ("colour", "mean_lab", ("dark", "mid-lightness", "bright")),
        "contrast_level": ("contrast", "rms_contrast", ("low contrast", "medium contrast", "high contrast")),
        "surround_contrast": ("contrast", "colour_surround_difference",
                              ("blends with its surround", "differs moderately from its surround",
                               "stands out from its surround")),
        "orientedness": ("structure", "coherence", ("unoriented", "weakly oriented", "strongly oriented")),
        "edge_density": ("structure", "edge_density", ("few edges", "moderate edges", "many edges")),
        "split": ("boundary", "split_strength", ("no clear split", "no clear split",
                                                 "split into a light and a dark region")),
        "texture_strength": ("texture", "lightness_std", ("smooth", "moderately textured", "strongly textured")),
        "texture_scale": ("texture", "scale_centroid", ("fine-grained", "medium-grained", "coarse")),
        "texture_directionality": ("texture", "anisotropy_mean", ("isotropic texture", "mixed-direction texture",
                                                                  "directional texture")),
        "texture_scale_concentration": ("texture", "scale_concentration",
                                        ("broadband texture", "mixed-scale texture", "single-scale texture")),
    }


def _scalar_value(features: Dict[str, Any], family: str, key: str) -> Optional[float]:
    block = features[family]
    if key == "mean_lab":
        return float(block["mean_lab"][0])
    if key == "anisotropy_mean":
        values = block.get("anisotropy_normalised")
        return None if values is None else float(np.mean(values))
    value = block.get(key)
    return None if value is None else float(value)


def fit_label_thresholds(pool_features: Sequence[Dict[str, Any]],
                         percentiles: Tuple[float, float] = (100 / 3, 200 / 3)) -> Dict[str, List[float]]:
    """Tertile thresholds of each scalar attribute over a background patch pool."""
    thresholds = {}
    for name, (family, key, _) in _scalar_attributes().items():
        values = [v for f in pool_features if (v := _scalar_value(f, family, key)) is not None]
        if len(values) >= 3:
            thresholds[name] = np.percentile(values, percentiles).astype(float).tolist()
    return thresholds


def orientation_word(degrees: float) -> str:
    """Edge orientation (0 = horizontal, counter-clockwise, y up) as a word."""
    d = degrees % 180
    if d < 22.5 or d >= 157.5:
        return "horizontal"
    if d < 67.5:
        return "diagonal (/)"
    if d < 112.5:
        return "vertical"
    return "diagonal (\\)"


def patch_labels(features: Dict[str, Any], thresholds: Dict[str, List[float]],
                 achromatic_cut: float = 0.8, min_split_balance: float = 0.15) -> Dict[str, Optional[str]]:
    """Categorical description of one patch (None where undefined)."""
    labels: Dict[str, Optional[str]] = {}
    for name, (family, key, words) in _scalar_attributes().items():
        value = _scalar_value(features, family, key)
        if value is None or name not in thresholds:
            labels[name] = None
            continue
        low, high = thresholds[name]
        labels[name] = words[0] if value < low else words[2] if value > high else words[1]
    if features["colour"]["achromatic_fraction"] >= achromatic_cut:
        labels["colourfulness"] = "achromatic"
    labels["dominant_colour"] = features["colour"]["dominant_name"]
    boundary = features.get("boundary")
    clear_split = False
    if boundary is not None and labels.get("split") == "split into a light and a dark region":
        if boundary["balance"] < min_split_balance:
            # A small bright (or dark) region: a spot, not a dividing boundary.
            labels["split"] = ("small bright spot on dark ground" if boundary["bright_fraction"] < 0.5
                               else "small dark spot on bright ground")
        else:
            clear_split = boundary["bright_direction_degrees"] is not None
    labels["bright_side"] = direction_word(boundary["bright_direction_degrees"]) if clear_split else None
    labels["boundary_orientation"] = (orientation_word(boundary["boundary_orientation_degrees"])
                                      if clear_split else None)
    oriented = labels.get("orientedness") == "strongly oriented"
    labels["edge_orientation"] = (orientation_word(features["structure"]["dominant_edge_orientation_degrees"])
                                  if oriented else None)
    return labels


# ---------------------------------------------------------------------------
# Group similarity with a random-group baseline
# ---------------------------------------------------------------------------

def label_agreement(labels: Sequence[Optional[str]]) -> Optional[Dict[str, Any]]:
    """Modal label, its count and the indices that carry it."""
    present = [label for label in labels if label is not None]
    if not present:
        return None
    values, counts = np.unique(present, return_counts=True)
    modal = str(values[int(np.argmax(counts))])
    return {"label": modal, "count": int(counts.max()), "group_size": len(labels),
            "fraction": float(counts.max() / len(labels)),
            "supporting_indices": [i for i, label in enumerate(labels) if label == modal]}


def label_null_probability(label: str, count: int, group_size: int,
                           pool_labels: Sequence[Optional[str]], n_groups: int = 2000,
                           seed: int = 0) -> Optional[float]:
    """P(at least `count` of a random group of `group_size` pool patches have `label`)."""
    pool = np.array([lab == label for lab in pool_labels], dtype=bool)
    if len(pool) < group_size:
        return None
    rng = np.random.default_rng(seed)
    draws = np.array([pool[rng.choice(len(pool), group_size, replace=False)].sum() for _ in range(n_groups)])
    return float((np.sum(draws >= count) + 1) / (n_groups + 1))


def group_dispersion(matrix: np.ndarray, indices: Optional[Sequence[int]] = None,
                     min_valid_fraction: float = 0.5) -> Optional[float]:
    """Mean pairwise distance (NaN pairs ignored); None if too few pairs are defined."""
    m = matrix if indices is None else matrix[np.ix_(indices, indices)]
    upper = m[np.triu_indices(len(m), k=1)]
    if not len(upper):
        return None
    valid = upper[~np.isnan(upper)]
    if len(valid) < max(1, min_valid_fraction * len(upper)):
        return None
    return float(valid.mean())


def dispersion_null_probability(observed: float, pool_matrix: np.ndarray, group_size: int,
                                n_groups: int = 2000, seed: int = 0) -> Optional[float]:
    """P(a random pool group is at least as tight as the observed group)."""
    if len(pool_matrix) < group_size:
        return None
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_groups):
        value = group_dispersion(pool_matrix, rng.choice(len(pool_matrix), group_size, replace=False))
        if value is not None:
            null.append(value)
    if not null:
        return None
    null = np.array(null)
    return float((np.sum(null <= observed) + 1) / (len(null) + 1))


def benjamini_hochberg(p_values: Sequence[Optional[float]]) -> List[Optional[float]]:
    """Benjamini-Hochberg adjusted p-values (q-values); None entries are skipped."""
    indexed = [(i, p) for i, p in enumerate(p_values) if p is not None]
    adjusted: List[Optional[float]] = [None] * len(p_values)
    if not indexed:
        return adjusted
    order = sorted(indexed, key=lambda item: item[1])
    m = len(order)
    running = 1.0
    for rank in range(m, 0, -1):
        index, p = order[rank - 1]
        running = min(running, p * m / rank)
        adjusted[index] = float(min(running, 1.0))
    return adjusted


# Boundary shape from the coarse (sigma = patch/8) gradient structure tensor:
# coherence ~1 = one straight edge, lower = curved/cornered, ~0 = closed blob.
BOUNDARY_SHAPE_CUTS = (0.4, 0.75)
# Straight but opposing gradients (low polarity consistency) = a band/stripe
# with the same tone on both sides, not a two-sided light/dark split.
BAND_POLARITY_CUT = 0.4
BOUNDARY_CONSISTENCY = 0.7   # min mean resultant length to call directions consistent


def _circular_mean(values, period: float) -> Tuple[float, float, float]:
    """(mean, resultant length R in [0,1], circular standard deviation), in input units."""
    angles = np.radians(np.asarray(values, dtype=np.float64) * 360.0 / period)
    c, s = float(np.cos(angles).mean()), float(np.sin(angles).mean())
    r = math.hypot(c, s)
    mean = (math.degrees(math.atan2(s, c)) % 360.0) * period / 360.0
    spread = math.degrees(math.sqrt(-2.0 * math.log(r))) * period / 360.0 if r > 1e-12 else float("inf")
    return mean, r, spread


def boundary_shape_word(coherence: float, polarity_consistency: float) -> str:
    low, high = BOUNDARY_SHAPE_CUTS
    if coherence >= high:
        return "straight band" if polarity_consistency < BAND_POLARITY_CUT else "straight"
    if coherence >= low:
        return "gently curved or angled"
    return "strongly curved (rounded or cornered)"


def group_boundary_geometry(features: Sequence[Dict[str, Any]],
                            group_labels: Sequence[Dict[str, Optional[str]]],
                            min_consistency: float = BOUNDARY_CONSISTENCY) -> Dict[str, Any]:
    """Common direction and shape of the light/dark boundary across a patch group.

    Uses only patches with a clear, balanced split (patch_labels gives them a
    bright_side). If their bright-side directions agree (R >= min_consistency),
    the boundary is described with polarity (bright side + orientation);
    otherwise, if only the boundary lines agree (axial R), with orientation alone.
    Shape uses the median coarse coherence / polarity consistency of the
    patches that agree with the common direction."""
    n = len(features)
    split = [i for i, labels in enumerate(group_labels) if labels.get("bright_side") is not None]
    result: Dict[str, Any] = {"available": False, "group_size": n, "split_indices": split}
    if len(split) < 2:
        result["reason"] = "fewer than two patches have a clear light/dark split"
        return result
    bright = [float(features[i]["boundary"]["bright_direction_degrees"]) for i in split]
    lines = [float(features[i]["boundary"]["boundary_orientation_degrees"]) for i in split]
    mean, r, spread = _circular_mean(bright, 360.0)
    axial_mean, axial_r, axial_spread = _circular_mean(lines, 180.0)
    if r >= min_consistency:
        mode = "polarity"
        agreeing = [i for i, d in zip(split, bright) if angular_difference_degrees(d, mean, 360.0) <= 45.0]
        orientation = (mean + 90.0) % 180.0
        bright_side = direction_word(mean)
    elif axial_r >= min_consistency:
        mode = "orientation_only"
        agreeing = [i for i, d in zip(split, lines) if angular_difference_degrees(d, axial_mean, 180.0) <= 22.5]
        orientation, bright_side, spread = axial_mean, None, axial_spread
    else:
        result.update(reason="boundary directions of the split patches disagree",
                      polarity_resultant=r, orientation_resultant=axial_r)
        return result
    # Re-estimate the common direction and its spread from the agreeing patches only,
    # so one outlier split does not inflate the reported spread.
    if mode == "polarity":
        mean, _, spread = _circular_mean([features[i]["boundary"]["bright_direction_degrees"] for i in agreeing], 360.0)
        orientation, bright_side = (mean + 90.0) % 180.0, direction_word(mean)
    else:
        orientation, _, spread = _circular_mean(
            [features[i]["boundary"]["boundary_orientation_degrees"] for i in agreeing], 180.0)
    coherence = float(np.median([features[i]["boundary"]["coarse_coherence"] for i in agreeing]))
    polarity = float(np.median([features[i]["boundary"]["polarity_consistency"] for i in agreeing]))
    result.update(available=True, mode=mode, supporting_indices=agreeing, count=len(agreeing),
                  bright_direction_degrees=mean if mode == "polarity" else None,
                  bright_side=bright_side,
                  dark_side=_opposite_side(bright_side) if bright_side else None,
                  boundary_orientation_degrees=float(orientation),
                  boundary_orientation=orientation_word(orientation),
                  spread_degrees=float(spread), polarity_resultant=r, orientation_resultant=axial_r,
                  median_coarse_coherence=coherence, median_polarity_consistency=polarity,
                  shape=boundary_shape_word(coherence, polarity),
                  definition=("angles: x right, y up; bright side = direction from the dark to the bright "
                              "region centre; spread = circular standard deviation over the agreeing patches"))
    return result


def summarize_group_similarity(features: Sequence[Dict[str, Any]], pool_features: Sequence[Dict[str, Any]],
                               alpha: float = 0.05, n_groups: int = 2000, seed: int = 0,
                               correction: str = "fdr_bh",
                               neutral_labels: Sequence[str] = ("moderately saturated", "mid-lightness",
                                                                "medium contrast", "weakly oriented",
                                                                "moderate edges", "moderately textured",
                                                                "medium-grained", "mixed-direction texture",
                                                                "mixed-scale texture",
                                                                "differs moderately from its surround",
                                                                "no clear split"),
                               thresholds: Optional[Dict[str, List[float]]] = None,
                               pool_matrices: Optional[Dict[str, Dict[str, np.ndarray]]] = None) -> Dict[str, Any]:
    """Which low-level attributes a patch group shares beyond chance.

    features: extract_patch_features() of the group (e.g. anchor + matches, or a
        prototype's graph members). pool_features: the same for background patches
        (random patches from the graph), used for label thresholds and both nulls.
    An attribute is reported as shared when strictly more than half of the group
    has the same label AND random pool groups reach that count with probability
    <= alpha after correction. Middle-tertile labels are reported but never called shared.
    correction="fdr_bh" (default) applies Benjamini-Hochberg across ALL tests of
    the group (labels and dispersions), so testing many attributes does not
    produce chance findings; "none" uses the raw probabilities.
    thresholds / pool_matrices can be passed in to reuse them across groups."""
    n = len(features)
    if n < 2:
        raise ValueError("Need at least two patches.")
    thresholds = thresholds if thresholds is not None else fit_label_thresholds(pool_features)
    group_labels = [patch_labels(f, thresholds) for f in features]
    pool_labels = [patch_labels(f, thresholds) for f in pool_features]
    attributes = []
    for attribute in group_labels[0]:
        agreement = label_agreement([labels[attribute] for labels in group_labels])
        if agreement is None:
            continue
        p = label_null_probability(agreement["label"], agreement["count"], n,
                                   [labels[attribute] for labels in pool_labels], n_groups, seed)
        majority = agreement["count"] * 2 > n
        informative = agreement["label"] not in neutral_labels
        attributes.append({"attribute": attribute, **agreement, "null_probability": p,
                           "majority": majority, "informative": informative})
    dispersions = []
    for family, components in distance_components().items():
        matrices = pairwise_distances(features, family)
        if pool_matrices is not None and family in pool_matrices:
            pool_family = pool_matrices[family]
        else:
            pool_family = pairwise_distances(pool_features, family)
        for component in components:
            if component not in matrices:
                continue
            observed = group_dispersion(matrices[component])
            p = (dispersion_null_probability(observed, pool_family[component], n, n_groups, seed)
                 if observed is not None and component in pool_family else None)
            dispersions.append({"family": family, "component": component, "mean_pairwise_distance": observed,
                                "null_probability": p})
    boundary_geometry = group_boundary_geometry(features, group_labels)
    tests = attributes + dispersions
    if correction == "fdr_bh":
        adjusted = benjamini_hochberg([item["null_probability"] for item in tests])
    elif correction == "none":
        adjusted = [item["null_probability"] for item in tests]
    else:
        raise ValueError("correction must be 'fdr_bh' or 'none'.")
    for item, q in zip(tests, adjusted):
        item["adjusted_probability"] = q
    for item in attributes:
        q = item["adjusted_probability"]
        item["shared"] = bool(item["majority"] and item["informative"] and q is not None and q <= alpha)
    for item in dispersions:
        q = item["adjusted_probability"]
        item["tighter_than_chance"] = bool(q is not None and q <= alpha)
    return {"group_size": n, "pool_size": len(pool_features), "alpha": alpha, "n_null_groups": n_groups,
            "correction": correction, "n_tests": len(tests),
            "thresholds": thresholds, "patch_labels": group_labels, "attributes": attributes,
            "dispersions": dispersions, "boundary_geometry": boundary_geometry,
            "texture_sources": sorted({f["texture"].get("source", "unknown") for f in features}),
            "method": ("labels from background-pool tertiles; shared = strict majority with the same "
                       "non-middle label and random-group probability <= alpha; dispersion = mean pairwise "
                       "distance vs random groups of the same size; Benjamini-Hochberg correction across "
                       "all tests of the group unless correction='none'")}


def pool_distance_matrices(pool_features: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, np.ndarray]]:
    """Precompute background-pool distance matrices once; pass to summarize_group_similarity.

    Families missing from older cached pools are skipped by the caller and
    recomputed there."""
    return {family: pairwise_distances(pool_features, family) for family in distance_components()}


def _opposite_side(word: str) -> str:
    opposite = {"right": "left", "left": "right", "above": "below", "below": "above",
                "upper right": "lower left", "lower left": "upper right",
                "upper left": "lower right", "lower right": "upper left"}
    return opposite.get(word, "opposite")


def _attribute_phrase(attribute: str, label: str) -> str:
    """Verb phrase completing 'N of M patches ...'."""
    phrases = {
        "dominant_colour": f"are predominantly {label}",
        "colourfulness": "are achromatic" if label == "achromatic" else f"are {label} in colour",
        "lightness": f"are {label}",
        "contrast_level": f"have {label}",
        "surround_contrast": "blend with their surround" if label.startswith("blends")
                             else "stand out from their surround" if label.startswith("stands")
                             else "differ moderately from their surround",
        "orientedness": f"are {label} in fine structure",
        "edge_orientation": f"are dominated by {label} fine edges",
        "split": f"are {label}" if label.startswith("split") else f"contain a {label}",
        "bright_side": f"have the bright side {label} and the dark side {_opposite_side(label)}",
        "boundary_orientation": f"have a {label} light/dark boundary",
        "edge_density": f"have {label}",
        "texture_strength": f"are {label}",
        "texture_scale": f"have {label} texture" if label != "coarse" else "have coarse texture",
        "texture_directionality": f"have {label}",
        "texture_scale_concentration": f"have {label}",
    }
    return phrases.get(attribute, f"share {attribute} = {label}")


def _percent_text(p: float) -> str:
    return "<0.1%" if p < 0.001 else f"{100 * p:.1f}%"


def _p_text(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def describe_shared_attributes(summary: Dict[str, Any], labels: Optional[Sequence[str]] = None,
                               include_dispersion: bool = True) -> List[str]:
    """Short factual statements for the LLM, one per shared attribute.

    labels: names for the patches in group order (default 'Anchor', 'Match 1', ...)."""
    n = summary["group_size"]
    labels = list(labels) if labels is not None else ["Anchor", *[f"Match {i}" for i in range(1, n)]]
    statements = []
    for item in summary["attributes"]:
        if not item["shared"]:
            continue
        who = ", ".join(labels[i] for i in item["supporting_indices"])
        statements.append(f"{item['count']} of {n} patches {_attribute_phrase(item['attribute'], item['label'])} "
                          f"({who}); random groups reach this {_percent_text(item['null_probability'])} of the time.")
    if include_dispersion:
        names = {"hue_emd": "hue distribution", "lightness_emd": "lightness distribution",
                 "colour_name_distance": "colour-name distribution", "dominant_colour_distance": "dominant colours",
                 "orientation_emd": "fine edge-orientation distribution", "edge_density_difference": "edge density",
                 "signed_direction_emd": "light/dark boundary direction (with polarity)",
                 "coarse_orientation_emd": "coarse boundary orientation",
                 "polarity_difference": "bright-side direction",
                 "boundary_orientation_difference": "light/dark boundary orientation",
                 "split_strength_difference": "light/dark split strength",
                 "scale_emd": "texture scale profile", "anisotropy_difference": "texture directionality",
                 "lbp_chi_square": "micro-texture (LBP) pattern", "rms_contrast_difference": "contrast",
                 "colour_surround_difference": "colour contrast with the surround"}
        for item in summary["dispersions"]:
            if item["tighter_than_chance"] and item["component"] in names:
                statements.append(f"The patches have more similar {names[item['component']]} than random patch "
                                  f"groups ({_p_text(item['null_probability'])}).")
    return statements


# ---------------------------------------------------------------------------
# Concise description: headline bullets + one condensed paragraph
# ---------------------------------------------------------------------------

BOUNDARY_DIRECTION_COMPONENTS = ("signed_direction_emd", "coarse_orientation_emd",
                                 "polarity_difference", "boundary_orientation_difference")

# Dispersion components grouped into plain-language topics for the paragraph:
# topic -> (components, label attribute giving a concrete value, attribute
# whose shared label already covers the topic).
DETAIL_TOPICS = (
    ("brightness", ("lightness_emd", "mean_lightness_difference"), "lightness", "lightness"),
    ("colour", ("hue_emd", "colour_name_distance", "dominant_colour_distance", "achromatic_difference"),
     "dominant_colour", "dominant_colour"),
    ("contrast", ("rms_contrast_difference", "log_contrast_ratio_difference"), None, "contrast_level"),
    ("contrast with the surroundings", ("colour_surround_difference",), "surround_contrast", "surround_contrast"),
    ("fine edge direction", ("orientation_emd", "dominant_orientation_difference", "coherence_difference"),
     "edge_orientation", "edge_orientation"),
    ("edge density", ("edge_density_difference",), "edge_density", "edge_density"),
    ("light/dark boundary direction", BOUNDARY_DIRECTION_COMPONENTS, None, "boundary_orientation"),
    ("light/dark split strength", ("split_strength_difference",), None, "split"),
    ("texture scale", ("scale_emd",), "texture_scale", "texture_scale"),
    ("texture directionality", ("anisotropy_difference",), "texture_directionality", "texture_directionality"),
    ("micro-texture", ("lbp_chi_square",), None, None),
)


def _join_words(words: Sequence[str]) -> str:
    words = list(words)
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def boundary_statement(geometry: Dict[str, Any], labels: Sequence[str],
                       p_value: Optional[float]) -> Optional[str]:
    """One sentence on the common boundary's orientation, bright side and shape."""
    if not geometry.get("available"):
        return None
    n = geometry["group_size"]
    who = ", ".join(labels[i] for i in geometry["supporting_indices"])
    shape = geometry["shape"]
    orientation = geometry["boundary_orientation"]
    line = f"a {shape}, roughly {orientation} light/dark boundary"
    if geometry["mode"] == "polarity":
        line += f", bright {geometry['bright_side']} and dark {geometry['dark_side']}"
    else:
        line += " (which side is bright varies)"
    evidence = f"; direction more consistent than in random groups, {_p_text(p_value)}" if p_value is not None else ""
    return (f"{geometry['count']} of {n} patches have {line} "
            f"(direction spread ±{geometry['spread_degrees']:.0f}°; {who}){evidence}.")


def describe_group(summary: Dict[str, Any], labels: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """Concise, at-a-glance description of a group's shared low-level properties.

    statements: the shared categorical attributes (as describe_shared_attributes),
        except bright-side / boundary-orientation labels, which are replaced by one
        boundary sentence (orientation, bright side, shape) whenever the boundary
        direction is tighter than chance or such a label is shared.
    paragraph: ONE sentence condensing the remaining tighter-than-chance
        dispersions into plain topics (with a concrete majority value where one
        exists) and a single evidence bound, instead of one line per p-value.
        Topics already stated by a bullet are dropped.
    detailed_statements: the full legacy list, kept for audit in report.json."""
    n = summary["group_size"]
    labels = list(labels) if labels is not None else ["Anchor", *[f"Match {i}" for i in range(1, n)]]
    by_attribute = {item["attribute"]: item for item in summary["attributes"]}
    shared = {name for name, item in by_attribute.items() if item["shared"]}
    tight = {item["component"]: item for item in summary["dispersions"] if item["tighter_than_chance"]}

    geometry = summary.get("boundary_geometry") or {"available": False}
    boundary_tests = [tight[c]["null_probability"] for c in BOUNDARY_DIRECTION_COMPONENTS
                      if c in tight and tight[c]["null_probability"] is not None]
    boundary_evidence = bool(boundary_tests) or bool(shared & {"bright_side", "boundary_orientation"})
    use_boundary = (geometry.get("available") and geometry["count"] * 2 > n and boundary_evidence)

    statements = []
    for item in summary["attributes"]:
        if not item["shared"] or (use_boundary and item["attribute"] in ("bright_side", "boundary_orientation")):
            continue
        who = ", ".join(labels[i] for i in item["supporting_indices"])
        statements.append(f"{item['count']} of {n} patches {_attribute_phrase(item['attribute'], item['label'])} "
                          f"({who}); random groups reach this {_percent_text(item['null_probability'])} of the time.")
    boundary_line = None
    if use_boundary:
        p_values = boundary_tests or [by_attribute[a]["null_probability"] for a in ("bright_side", "boundary_orientation")
                                      if a in shared and by_attribute[a]["null_probability"] is not None]
        boundary_line = boundary_statement(geometry, labels, min(p_values) if p_values else None)
        statements.append(boundary_line)

    topics, p_values = [], []
    for topic, components, value_attribute, covered_by in DETAIL_TOPICS:
        hits = [tight[c] for c in components if c in tight]
        if not hits:
            continue
        if covered_by in shared or (topic == "light/dark boundary direction" and use_boundary):
            continue
        text = topic
        item = by_attribute.get(value_attribute) if value_attribute else None
        if item is not None and item["majority"]:
            text += f" (mostly {item['label']})"
        topics.append(text)
        p_values += [h["null_probability"] for h in hits if h["null_probability"] is not None]
    paragraph = None
    if topics:
        worst = max(p_values) if p_values else None
        bound = ("" if worst is None else " (each p < 0.001)" if worst < 0.001
                 else f" (each p ≤ {worst:.3f})")
        paragraph = (f"Beyond this, the patches are more alike than random patch groups{bound} in "
                     f"{_join_words(topics)}.")
    return {"statements": statements, "paragraph": paragraph, "boundary_statement": boundary_line,
            "boundary_geometry": geometry,
            "detailed_statements": describe_shared_attributes(summary, labels)}
