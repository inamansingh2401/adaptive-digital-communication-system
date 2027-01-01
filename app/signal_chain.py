"""The transmitter, channel and receiver pipeline, drawn from the running link."""

from __future__ import annotations

from base64 import b64encode

import numpy as np

from adcs.modulation import constellation
from adcs.results import LinkResult
from adcs.visualization import THEMES

WIDTH, HEIGHT = 190, 112
SHOWN = 8  # symbols
_T = THEMES["dark"]
SENT, RECEIVED, WRONG, GREY = _T["signal"], _T["measured"], _T["wrong"], _T["muted"]


def pipeline_html(result: LinkResult, wrong_bits: int, burst_db: float) -> str:
    """Return the three stages, each showing the first symbols of this burst."""
    link = result.config
    delay = (result.taps.size - 1) // 2
    sent = result.tx_waveform[delay : delay + SHOWN * link.sps].real
    got = result.rx_waveform[delay : delay + SHOWN * link.sps].real
    filtered = result.mf_waveform[2 * delay : 2 * delay + SHOWN * link.sps].real
    scale = 44 / max(np.abs(sent).max(), np.abs(got).max(), 1e-9)
    stages = [
        (
            "Transmitter", f"{link.scheme}, {link.symbol_rate_hz / 1e6:g} Msym/s", 3,
            [
                ("Bits sent", _bits(result.tx_bits, result.tx_bits, link)),
                ("Symbols used", _points(result)),
                ("Waveform sent", _wave(sent, SENT, scale)),
            ],
        ),
        (
            "Channel", f"{link.channel}, {burst_db:.1f} dB", 1,
            [("Waveform received", _wave(got, RECEIVED, scale))],
        ),
        (
            "Receiver", f"{wrong_bits:,} of {result.tx_bits.size:,} bits wrong", 2,
            [
                ("Filter output", _wave(filtered, RECEIVED, None, link.sps)),
                ("Bits recovered", _bits(result.rx_bits, result.tx_bits, link)),
            ],
        ),
    ]  # fmt: skip
    parts = []
    for name, detail, span, panels in stages:
        figures = "".join(
            f"<figure><img src='{_image(body)}' alt=''>"
            f"<figcaption>{title}</figcaption></figure>"
            for title, body in panels
        )
        parts.append(
            f"<section style='flex-grow:{span};flex-basis:{span * 8.5}rem'>"
            f"<header><b>{name}</b><span>{detail}</span></header>"
            f"<div>{figures}</div></section>"
        )
    return f"<div class='chain'>{''.join(parts)}</div>"


def _image(body: str) -> str:
    """Wrap a drawing as a data address, because st.html removes inline SVG."""
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" '
        f'width="{WIDTH}" height="{HEIGHT}">{body}</svg>'
    )
    return "data:image/svg+xml;base64," + b64encode(svg.encode()).decode()


def _bits(bits, sent, link) -> str:
    """Draw bit groups in two columns, wrong bits in gold and underlined."""
    k = link.scheme.bits_per_symbol
    out = []
    for n in range(SHOWN):
        x, y = 26 + (n // 4) * 82, 26 + (n % 4) * 23
        for b in range(k):
            i = n * k + b
            wrong = bits[i] != sent[i]
            style = (
                f'fill="{WRONG}" font-weight="700" text-decoration="underline"'
                if wrong
                else f'fill="{SENT}"'
            )
            out.append(
                f'<text x="{x + b * 14}" y="{y}" font-family="monospace" '
                f'font-size="16" {style}>{bits[i]}</text>'
            )
    return "".join(out)


def _points(result) -> str:
    """Draw the alphabet, highlighting the points the shown symbols use."""
    used = result.tx_symbols[:SHOWN]
    dots = [
        f'<path d="M{WIDTH / 2} 8V{HEIGHT - 8}M{WIDTH / 2 - 52} {HEIGHT / 2}h104" '
        f'stroke="{_T["axis"]}"/>'
    ]
    for z in constellation(result.config.scheme):
        x, y = WIDTH / 2 + z.real * 40, HEIGHT / 2 - z.imag * 40
        radius, fill = (5.5, SENT) if z in used else (3, GREY)
        dots.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{radius}" fill="{fill}"/>')
    return "".join(dots)


def _wave(y, colour: str, scale: float | None, sps: int = 0) -> str:
    """Draw one waveform. ``sps`` adds a dot at every symbol instant."""
    scale = scale or 44 / max(np.abs(y).max(), 1e-9)
    x = np.linspace(8, WIDTH - 8, y.size)
    at = HEIGHT / 2 - y * scale
    path = " ".join(f"{a:.1f},{b:.1f}" for a, b in zip(x, at, strict=True))
    dots = ""
    if sps:
        dots = "".join(
            f'<circle cx="{x[i]:.1f}" cy="{at[i]:.1f}" r="3.5" fill="{SENT}"/>'
            for i in range(0, y.size, sps)
        )
    return (
        f'<path d="M0 {HEIGHT / 2}H{WIDTH}" stroke="{_T["grid"]}"/>'
        f'<polyline points="{path}" fill="none" stroke="{colour}" '
        f'stroke-width="1.75" stroke-linejoin="round"/>{dots}'
    )
