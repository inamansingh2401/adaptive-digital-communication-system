"""The modulation status panel: what is in use, and where the SNR sits."""

from __future__ import annotations

from adcs.adaptive import thresholds
from adcs.config import Modulation
from adcs.visualization import THEMES

LOW, HIGH = -5.0, 35.0
COLOURS = dict(zip(Modulation, THEMES["dark"]["series"], strict=True))


def _at(db: float) -> float:
    return 100 * (min(max(db, LOW), HIGH) - LOW) / (HIGH - LOW)


def status_html(
    scheme: Modulation, burst_db: float, target: float, hysteresis_db: float,
    reason: str, source: str,
) -> str:  # fmt: skip
    """Return the scheme in use beside an SNR scale split at the thresholds."""
    limits = thresholds(target)
    edges = [LOW, *limits.values(), HIGH]
    names = ["No scheme meets the target", *limits]
    zones = []
    for name, left, right in zip(names, edges, edges[1:], strict=False):
        used = name == scheme
        colour = COLOURS.get(name, THEMES["dark"]["axis"])
        zones.append(
            f"<div class='zone{' on' * used}' style='left:{_at(left):.2f}%;"
            f"width:{_at(right) - _at(left):.2f}%;--c:{colour}'>"
            f"<b>{name}</b></div>"
        )
    ticks = [f"<i style='left:{_at(db):.2f}%'>{db:.1f}</i>" for db in limits.values()]
    ups = [
        f"<u style='left:{_at(db + hysteresis_db):.2f}%'></u>"
        for s, db in limits.items()
        if s != "BPSK"
    ]
    return (
        f"<div class='status' style='--now:{COLOURS[scheme]}'>"
        f"<div class='now'><span>{source}</span><strong>{scheme}</strong>"
        f"<p>{reason}</p></div>"
        f"<div class='scale'><div class='bar'>{''.join(zones)}{''.join(ups)}"
        f"<div class='mark' style='left:{_at(burst_db):.2f}%'>"
        f"<b>{burst_db:.1f} dB</b></div></div>"
        f"<div class='ticks'>{''.join(ticks)}</div>"
        f"<p>Es/N0 in dB. A scheme meets the target BER from its threshold upwards. "
        f"Dotted lines are where Auto steps up, {hysteresis_db:g} dB later.</p>"
        "</div></div>"
    )
