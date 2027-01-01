"""The transmission pipeline, drawn from the running link."""

from __future__ import annotations

from base64 import b64encode

import numpy as np

from adcs.results import LinkResult
from adcs.visualization import THEMES

WIDTH, HEIGHT = 110, 84
BITS, SHOWN = 4, 8  # symbols listed as bits, and drawn as waveforms
_T = THEMES["light"]
SENT, RECEIVED = _T["signal"], _T["measured"]


def pipeline_html(result: LinkResult, burst_db: float) -> str:
    """Return the five stages, each showing the first symbols of this burst."""
    link = result.config
    delay = (result.taps.size - 1) // 2
    sent = result.tx_waveform[delay : delay + SHOWN * link.sps].real
    got = result.rx_waveform[delay : delay + SHOWN * link.sps].real
    filtered = result.mf_waveform[2 * delay : 2 * delay + SHOWN * link.sps].real
    scale = 37 / max(np.abs(sent).max(), np.abs(got).max(), 1e-9)
    stages = [
        ("Bit stream", "sent", _bits(result.tx_bits, result.tx_bits, link)),
        ("Modulator", link.scheme, _wave(sent, SENT, scale)),
        ("Channel", f"{link.channel}, {burst_db:.1f} dB", _wave(got, RECEIVED, scale)),
        ("Demodulator", link.scheme, _wave(filtered, RECEIVED, None, link.sps)),
        ("Recovered bits", "received", _bits(result.rx_bits, result.tx_bits, link)),
    ]
    tiles = "".join(
        f"<figure class='{name.lower().replace(' ', '-')}'><img src='{_image(body)}' "
        f"alt=''><b>{name}</b><span>{detail}</span></figure>"
        for name, detail, body in stages
    )
    return f"<div class='chain'>{tiles}</div>"


def _image(body: str) -> str:
    """Wrap a drawing as a data address, because st.html removes inline SVG."""
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" '
        f'width="{WIDTH}" height="{HEIGHT}">{body}</svg>'
    )
    return "data:image/svg+xml;base64," + b64encode(svg.encode()).decode()


def _bits(bits, sent, link) -> str:
    """Draw one bit group per line, wrong bits in violet and underlined."""
    k = link.scheme.bits_per_symbol
    left = WIDTH / 2 - (k - 1) * 6.5
    out = []
    for i in range(BITS * k):
        wrong = bits[i] != sent[i]
        style = (
            f'fill="{RECEIVED}" font-weight="700" text-decoration="underline"'
            if wrong
            else f'fill="{SENT}"'
        )
        out.append(
            f'<text x="{left + i % k * 13}" y="{18 + i // k * 19}" '
            f'font-family="monospace" font-size="16" text-anchor="middle" {style}>'
            f"{bits[i]}</text>"
        )
    return "".join(out)


def _wave(y, colour: str, scale: float | None, sps: int = 0) -> str:
    """Draw one waveform. ``sps`` adds a dot at every symbol instant."""
    scale = scale or 37 / max(np.abs(y).max(), 1e-9)
    x = np.linspace(4, WIDTH - 4, y.size)
    at = HEIGHT / 2 - y * scale
    path = " ".join(f"{a:.1f},{b:.1f}" for a, b in zip(x, at, strict=True))
    dots = ""
    if sps:
        dots = "".join(
            f'<circle cx="{x[i]:.1f}" cy="{at[i]:.1f}" r="2.6" fill="{SENT}"/>'
            for i in range(0, y.size, sps)
        )
    return (
        f'<polyline points="{path}" fill="none" stroke="{colour}" '
        f'stroke-width="1.6" stroke-linejoin="round"/>{dots}'
    )
