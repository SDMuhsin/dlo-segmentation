"""Colour handling for inserted connectors (pure functions on BGR uint8)."""
from __future__ import annotations

import numpy as np


def mean_wire_bgr(point_rgb: np.ndarray, seg: np.ndarray,
                  fallback_idx: np.ndarray | None = None) -> np.ndarray:
    """Mean BGR of the harness wire-like points (classes 0,1,2), as floats.

    Uses the colours BEFORE scene lighting. Falls back to ``fallback_idx`` points
    (the replaced connector) and finally to mid-grey when no wire exists.
    """
    m = np.isin(np.asarray(seg).astype(int), (0, 1, 2))
    if m.any():
        return point_rgb[m].astype(np.float64).mean(0)
    if fallback_idx is not None and len(fallback_idx):
        return point_rgb[fallback_idx].astype(np.float64).mean(0)
    return np.full(3, 128.0)


def luminance(bgr: np.ndarray) -> np.ndarray:
    return 0.114 * bgr[:, 0] + 0.587 * bgr[:, 1] + 0.299 * bgr[:, 2]


def tint_and_jitter(colors: np.ndarray, wire_bgr: np.ndarray, wire_tint: float,
                    jitter: float, u: np.ndarray) -> np.ndarray:
    """Return the final per-point BGR uint8 colours of an inserted connector.

    ``wire_tint`` blends from the asset's native colours (0) toward the frame's
    wire colour (1). The tinted colour keeps the asset's luminance structure
    (pins, seams, shading stay visible) by scaling the wire colour with the
    per-point luminance relative to the asset mean (clipped to [0.5, 1.6]).
    ``jitter`` applies a global brightness gain U(1-j, 1+j) and a per-channel
    gain U(1-j/2, 1+j/2); ``u`` are 4 pre-drawn uniforms in [0, 1) so the draw
    count does not depend on the knob values.
    """
    c = colors.astype(np.float64)
    if wire_tint > 0.0:
        lum = luminance(c)
        ratio = np.clip(lum / max(float(lum.mean()), 1e-6), 0.5, 1.6)
        tinted = np.clip(wire_bgr[None, :] * ratio[:, None], 0, 255)
        c = (1.0 - wire_tint) * c + wire_tint * tinted
    if jitter > 0.0:
        gain = (1.0 + jitter * (2 * u[0] - 1)) * (1.0 + 0.5 * jitter * (2 * u[1:4] - 1))
        c = c * gain[None, :]
    return np.clip(np.rint(c), 0, 255).astype(np.uint8)


VARIANTS = ("native", "light", "metal", "coloured")


def _hsv_to_bgr(h: float, s: float, v: float) -> np.ndarray:
    h6 = (h % 1.0) * 6.0
    i = int(h6) % 6
    f = h6 - int(h6)
    p, q, t = v * (1 - s), v * (1 - f * s), v * (1 - (1 - f) * s)
    r, g, b = [(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)][i]
    return np.array([b, g, r]) * 255.0


def _rotate_hue(c: np.ndarray, deg: float) -> np.ndarray:
    """Rotate the chroma of BGR colours about the grey axis (YIQ rotation)."""
    a = np.deg2rad(deg)
    ca, sa = np.cos(a), np.sin(a)
    to_yiq = np.array([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]])
    rot = np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]])
    m = np.linalg.inv(to_yiq) @ rot @ to_yiq            # acts on RGB
    rgb = c[:, ::-1] @ m.T
    return rgb[:, ::-1]


def diversify(colors: np.ndarray, axial: np.ndarray | None, light_p: float, metal_p: float,
              colour_p: float, hue_deg: float, sat_jitter: float,
              u: np.ndarray) -> tuple[np.ndarray, str]:
    """Colour variants of one connector, driven by 8 pre-drawn uniforms ``u``.

    ``colors`` are float BGR; ``axial`` is the canonical long-axis coordinate of
    each point (cable end -0.5, mating end +0.5). One variant is picked from
    ``u[0]``: ``light`` (white or pale plastic, a little of the native chroma
    kept), ``metal`` (grey or silver, the mating end brighter), ``coloured``
    (random hue and saturation, the asset's light/dark structure kept) or
    ``native``. Then a global hue rotation of +-``hue_deg`` and a saturation
    scale of 1 +- ``sat_jitter``. Returns float BGR (not clipped) and the name.
    """
    lum = luminance(colors)
    ratio = np.clip(lum / max(float(lum.mean()), 1e-6), 0.5, 1.6)
    v = float(u[0])
    if v < light_p:
        name = "light"
        base = 180.0 + 60.0 * u[1]
        grey = base * np.clip(0.75 + 0.25 * ratio, 0.6, 1.2)
        c = grey[:, None] + 0.15 * (colors - lum[:, None])
    elif v < light_p + metal_p:
        name = "metal"
        base = 110.0 + 60.0 * u[1]
        grey = base * ratio ** 1.5
        if axial is not None:
            grey = np.where(axial > 0.15, np.maximum(grey, 195.0 + 45.0 * u[2]), grey)
        c = grey[:, None] * np.array([1.06, 1.0, 0.95])[None, :]
    elif v < light_p + metal_p + colour_p:
        name = "coloured"
        target = _hsv_to_bgr(u[1], 0.35 + 0.55 * u[2], 0.65 + 0.35 * u[3])
        c = np.clip(target[None, :] * ratio[:, None], 0, 255)
    else:
        name, c = "native", colors
    if hue_deg > 0.0:
        c = _rotate_hue(c, hue_deg * (2 * u[4] - 1))
    if sat_jitter > 0.0:
        gray = luminance(c)[:, None]
        c = gray + (1.0 + sat_jitter * (2 * u[5] - 1)) * (c - gray)
    return c, name


def connector_colours(colors: np.ndarray, axial: np.ndarray | None, wire_bgr: np.ndarray,
                      cfg, u_color, aug_u: np.ndarray) -> tuple[np.ndarray, str]:
    """Final BGR uint8 colours of one inserted connector and its variant name.

    With every diversity knob at 0 this is exactly :func:`tint_and_jitter`.
    """
    if not (cfg.light_variant_prob or cfg.metal_variant_prob or cfg.colour_variant_prob
            or cfg.hue_jitter_deg or cfg.sat_jitter):
        return tint_and_jitter(colors, wire_bgr, cfg.wire_tint, cfg.asset_color_jitter,
                               np.asarray(u_color)), "native"
    base = tint_and_jitter(colors, wire_bgr, cfg.wire_tint, cfg.asset_color_jitter,
                           np.asarray(u_color)).astype(np.float64)
    out, name = diversify(base, axial, cfg.light_variant_prob, cfg.metal_variant_prob,
                          cfg.colour_variant_prob, cfg.hue_jitter_deg, cfg.sat_jitter, aug_u)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8), name
