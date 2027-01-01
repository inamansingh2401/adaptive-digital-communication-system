"""The modulation status panel: what is in use, and where the SNR sits."""

from __future__ import annotations

from adcs.adaptive import thresholds
from adcs.config import Modulation

LOW, HIGH = -5.0, 35.0


def _at(db: float) -> float:
    return 100 * (min(max(db, LOW), HIGH) - LOW) / (HIGH - LOW)


def status_html(
    scheme: Modulation, burst_db: float, target: float, hysteresis_db: float,
    reason: str,
) -> str:  # fmt: skip
    """Return the scheme in use above an SNR scale split at the thresholds."""
    limits = thresholds(target)
    edges = [LOW, *limits.values(), HIGH]
    names = ["Below target", *limits]
    zones = []
    for name, left, right in zip(names, edges, edges[1:], strict=False):
        used = name == scheme
        zones.append(
            f"<div class='zone{' on' * used}' style='left:{_at(left):.2f}%;"
            f"width:{_at(right) - _at(left):.2f}%'>"
            f"<b>{name}</b></div>"
        )
    ticks = [f"<i style='left:{_at(db):.2f}%'>{db:.1f}</i>" for db in limits.values()]
    ups = [
        f"<u style='left:{_at(db + hysteresis_db):.2f}%'></u>"
        for s, db in limits.items()
        if s != "BPSK"
    ]
    return (
        "<div class='status'>"
        "<div class='now'><div><span>Current decision</span>"
        f"<strong>{scheme}</strong></div><div><span>Reason</span><p>{reason}</p></div>"
        "</div>"
        f"<div class='scale'><div class='bar'>{''.join(zones)}{''.join(ups)}"
        f"<div class='mark' style='left:{_at(burst_db):.2f}%'>"
        f"<b>{burst_db:.1f} dB</b></div></div>"
        f"<div class='ticks'>{''.join(ticks)}</div>"
        f"<p>Thresholds in dB. Dotted lines, {hysteresis_db:g} dB higher, are where "
        "Auto steps up.</p>"
        "</div></div>"
    )
