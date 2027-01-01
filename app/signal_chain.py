"""The signal chain strip on the overview, drawn from the running link's data."""

from __future__ import annotations

import numpy as np

from adcs.modulation import constellation
from adcs.results import LinkResult

PANEL, GAP, HEIGHT = 192, 30, 132
MARGIN, TOP = 20, 42
SHOWN = 8  # symbols
ACCENT, BLACK, WHITE, GREY = "#ff4d14", "#000000", "#ffffff", "#6e6e6e"


def signal_chain_svg(result: LinkResult) -> str:
    """Return an SVG following the first symbols from sent to recovered bits."""
    link = result.config
    delay = (result.taps.size - 1) // 2
    window = slice(delay, delay + SHOWN * link.sps)
    panels = [
        ("Bits sent", _bits(result.tx_bits, result.tx_bits, link)),
        ("Symbols used", _points(result)),
        ("Waveform sent", _wave(result.tx_waveform[window].real)),
        ("Waveform received", _wave(result.rx_waveform[window].real)),
        ("Bits recovered", _bits(result.rx_bits, result.tx_bits, link)),
    ]
    width = 5 * PANEL + 4 * GAP + 2 * MARGIN
    height = TOP + HEIGHT + MARGIN
    parts = [f'<rect width="{width}" height="{height}" rx="8" fill="{ACCENT}"/>']
    for i, (title, body) in enumerate(panels):
        x = MARGIN + i * (PANEL + GAP)
        parts.append(
            f'<g transform="translate({x},0)">'
            f'<text y="28" fill="{BLACK}" font-size="15" font-weight="700">{title}'
            f'</text><g transform="translate(0,{TOP})">'
            f'<rect width="{PANEL}" height="{HEIGHT}" rx="5" fill="{BLACK}"/>'
            f"{body}</g></g>"
        )
        if i:
            parts.append(
                f'<path d="M{x - GAP + 6} {TOP + HEIGHT / 2}h{GAP - 12}'
                f'm-6 -5l6 5l-6 5" '
                f'stroke="{BLACK}" fill="none" stroke-width="2.5"/>'
            )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" font-family="sans-serif">'
        f"{''.join(parts)}</svg>"
    )


def _bits(bits, sent, link) -> str:
    """Draw bit groups in two columns, wrong bits in orange and underlined."""
    k = link.scheme.bits_per_symbol
    out = []
    for n in range(SHOWN):
        x, y = 22 + (n // 4) * 92, 30 + (n % 4) * 26
        for b in range(k):
            i = n * k + b
            wrong = bits[i] != sent[i]
            style = (
                f'fill="{ACCENT}" font-weight="700" text-decoration="underline"'
                if wrong
                else f'fill="{WHITE}"'
            )
            out.append(
                f'<text x="{x + b * 15}" y="{y}" font-family="monospace" '
                f'font-size="17" {style}>{bits[i]}</text>'
            )
    return "".join(out)


def _points(result) -> str:
    """Draw the alphabet, highlighting the points the shown symbols use."""
    used = result.tx_symbols[:SHOWN]
    dots = []
    for z in constellation(result.config.scheme):
        x, y = PANEL / 2 + z.real * 42, HEIGHT / 2 - z.imag * 42
        radius, fill = (6, ACCENT) if z in used else (3.5, GREY)
        dots.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{radius}" fill="{fill}"/>')
    return "".join(dots)


def _wave(y) -> str:
    scale = 46 / max(np.abs(y).max(), 1e-9)
    x = np.linspace(8, PANEL - 8, y.size)
    path = " ".join(
        f"{a:.1f},{HEIGHT / 2 - b * scale:.1f}" for a, b in zip(x, y, strict=True)
    )
    return (
        f'<polyline points="{path}" fill="none" stroke="{WHITE}" '
        'stroke-width="2" stroke-linejoin="round"/>'
    )
