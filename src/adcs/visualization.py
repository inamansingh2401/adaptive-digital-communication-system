"""Plotly figures drawn from finished results. Nothing is simulated here.

Each scheme keeps one colour and marker everywhere. In the dark theme of the
dashboard only black, gold and white are used: grey dotted BPSK, white dashed QPSK and
solid gold 16-QAM. They also differ in lightness, line style, marker and label. On
signal plots, gold is what was received or measured, and white is the clean reference
or, as a cross, a wrong decision.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from numpy.typing import NDArray
from plotly.subplots import make_subplots

from adcs import theory
from adcs.adaptive import decisions, thresholds
from adcs.config import Modulation
from adcs.demodulation import QAM16_BOUNDARY
from adcs.metrics import esn0_to_ebn0_db, wilson_interval
from adcs.modulation import constellation, label_bits
from adcs.results import AdaptiveTrace, BerCurve, LinkResult
from adcs.signal_analysis import eye_traces, psd_welch, theoretical_psd

THEMES = {
    "dark": {
        "surface": "#171717", "ink": "#f0eee7", "muted": "#aba9a3",
        "grid": "#272625", "axis": "#53524f",
        "signal": "#f0eee7", "measured": "#d0a52c", "wrong": "#f0eee7",
        "plain": "#84837f",
        "series": ("#9b9993", "#f0eee7", "#d0a52c"),
    },
    "light": {
        "surface": "#ffffff", "ink": "#111111", "muted": "#666666",
        "grid": "#e8e8e8", "axis": "#c4c4c4",
        "signal": "#d9731a", "measured": "#0b8f7c", "wrong": "#d9731a",
        "plain": "#8c8c8c",
        "series": ("#0b8f7c", "#d9731a", "#8a3fb0"),
    },
}  # fmt: skip
DASHES = ("solid", "8px,4px", "2px,3px", "10px,4px,2px,4px")  # one per experiment
LINES = ("2px,4px", "10px,4px", "solid")  # one per scheme, in the same order
SYMBOLS = ("circle", "diamond", "square")  # so schemes differ without colour too


def _theme(name: str) -> dict:
    return THEMES["light" if name == "light" else "dark"]


def _colour(scheme: Modulation, t: dict) -> str:
    return t["series"][list(Modulation).index(scheme)]


def _dash(scheme: Modulation) -> str:
    return LINES[list(Modulation).index(scheme)]


def _symbol(scheme: Modulation) -> str:
    return SYMBOLS[list(Modulation).index(scheme)]


def _style(fig: go.Figure, t: dict, height: int, **layout) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor=t["surface"],
        plot_bgcolor=t["surface"],
        font={
            "family": "Archivo, system-ui, sans-serif",
            "size": 13,
            "color": t["muted"],
        },
        margin={"l": 64, "r": 24, "t": 76, "b": 60},
        legend={
            "orientation": "h",
            "yref": "container",
            "y": 0.985,
            "yanchor": "top",
            "x": 0,
        },
        hoverlabel={"bgcolor": t["surface"], "font": {"color": t["ink"]}},
        **layout,
    )
    fig.update_annotations(font={"size": 13, "color": t["ink"]})
    axis = {
        "gridcolor": t["grid"],
        "linecolor": t["axis"],
        "zeroline": False,
        "title_font_size": 13,
    }
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


def _reference_line(fig, t, y, text, log=False, side="left", **where) -> None:
    fig.add_hline(
        y=y,
        line={"color": t["axis"], "width": 1},
        annotation={"text": text, "font": {"color": t["muted"], "size": 12}}
        # On a log axis Plotly places annotations by exponent, unlike lines.
        | ({"y": float(np.log10(y))} if log else {}),
        annotation_position=f"top {side}",
        **where,
    )


def _line(x, y, name, colour, width=2, **kwargs) -> go.Scatter:
    return go.Scatter(
        x=x, y=y, name=name, mode="lines", line={"color": colour, "width": width},
        **kwargs,
    )  # fmt: skip


def waveform_fig(
    result: LinkResult,
    kind: str = "tx",
    n_symbols: int = 24,
    theme: str = "dark",
    height: int = 440,
) -> go.Figure:
    """Plot I and Q against time for the first symbols.

    ``kind`` is "tx" (sent), "rx" (received over sent) or "mf" (equalised
    matched filter output). Dots on "tx" and "mf" mark the symbol instants.
    """
    t, c = _theme(theme), result.config
    n_symbols = min(n_symbols, c.n_symbols)
    delay = (result.taps.size - 1) // 2 * (2 if kind == "mf" else 1)
    idx = np.arange(delay, delay + n_symbols * c.sps)
    time = (idx - delay) / c.sps
    fig = make_subplots(
        2, 1, shared_xaxes=True, vertical_spacing=0.09,
        subplot_titles=("In-phase (I)", "Quadrature (Q)"),
    )  # fmt: skip
    for row, part in enumerate((np.real, np.imag), start=1):
        show = row == 1
        if kind == "tx":
            lines = [(result.tx_waveform, "Sent waveform", t["signal"], 2)]
        elif kind == "rx":
            lines = [
                (result.rx_waveform, "Received", t["measured"], 1.25),
                (result.h * result.tx_waveform, "Without noise", t["signal"], 2.5),
            ]
        else:
            lines = [(result.mf_waveform, "Filter output", t["measured"], 2)]
        for wave, name, colour, width in lines:
            fig.add_trace(
                _line(time, part(wave[idx]), name, colour, width, showlegend=show),
                row, 1,
            )  # fmt: skip
        if kind != "rx":
            at = np.arange(n_symbols)
            wave = lines[0][0]
            fig.add_trace(
                go.Scatter(
                    x=at, y=part(wave[delay + at * c.sps]), mode="markers",
                    name="Symbol instant", showlegend=show,
                    marker={"color": t["ink"], "size": 8,
                            "line": {"color": t["surface"], "width": 2}},
                ), row, 1,
            )  # fmt: skip
    fig.update_xaxes(title_text="Time (symbol periods)", row=2, col=1)
    fig.update_yaxes(title_text="Amplitude")
    return _style(fig, t, height, hovermode="x unified")


def passband_fig(
    time_s: NDArray, carrier_wave: NDArray, envelope: NDArray, theme: str = "dark"
) -> go.Figure:
    """Plot the real signal on a carrier with its envelope."""
    t = _theme(theme)
    fig = go.Figure(
        [
            _line(time_s * 1e6, carrier_wave, "Signal on carrier", t["measured"], 1.5),
            _line(time_s * 1e6, envelope, "Envelope", t["signal"], 2.5),
        ]
    )
    fig.update_xaxes(title_text="Time (µs)")
    fig.update_yaxes(title_text="Amplitude")
    return _style(fig, t, 320)


def psd_fig(
    result: LinkResult, received: bool = False, theme: str = "dark"
) -> go.Figure:
    """Plot the estimated spectrum over the theoretical one."""
    t, c = _theme(theme), result.config
    wave = result.rx_waveform / result.h if received else result.tx_waveform
    n0 = result.n0 / abs(result.h[0]) ** 2 if received else 0.0
    fs = c.sample_rate_hz
    freq, measured = psd_welch(wave, fs)
    expected = theoretical_psd(result.taps, c.sps, freq, fs, n0)
    # Relative to the in-band level, so the axis does not depend on units.
    level = -10 * np.log10(fs)
    fig = go.Figure(
        [
            # Theory is the wide line underneath, so both stay visible.
            _line(freq / c.symbol_rate_hz, expected - level, "Theory", t["signal"], 4),
            _line(freq / c.symbol_rate_hz, measured - level, "Measured (Welch)",
                  t["measured"], 1.5),
        ]
    )  # fmt: skip
    for edge in (-1, 1):
        fig.add_vline(
            x=edge * (1 + c.rolloff) / 2,
            line={"color": t["axis"], "width": 1},
        )
    # Start the axis a little below the noise floor, when there is one.
    lowest = max(-80.0, 10 * np.log10(n0) - 15) if received else -80.0
    fig.update_xaxes(title_text="Frequency / symbol rate", range=[-2, 2])
    fig.update_yaxes(title_text="PSD (dB, 0 = in-band level)", range=[lowest, 10])
    return _style(fig, t, 360, hovermode="x unified")


def eye_fig(result: LinkResult, n_traces: int = 150, theme: str = "dark") -> go.Figure:
    """Overlay two-symbol windows of the equalised matched filter output."""
    t, c = _theme(theme), result.config
    n_traces = min(n_traces, c.n_symbols - 2)
    traces = eye_traces(result.mf_waveform, c.sps, result.taps.size - 1, n_traces)
    x = np.append(np.arange(-c.sps, c.sps + 1) / c.sps, np.nan)
    gaps = np.full((traces.shape[0], 1), np.nan)
    fig = make_subplots(1, 2, subplot_titles=("In-phase (I)", "Quadrature (Q)"))
    for col, part in enumerate((np.real, np.imag), start=1):
        y = np.hstack([part(traces), gaps]).ravel()
        fig.add_trace(
            _line(np.tile(x, len(traces)), y, "", t["measured"], 1, opacity=0.65,
                  showlegend=False, hoverinfo="skip"), 1, col,
        )  # fmt: skip
        fig.add_vline(
            x=0, line={"color": t["axis"], "width": 1},
            row=1, col=col,
        )  # fmt: skip
    fig.update_xaxes(title_text="Time from symbol instant (periods)")
    fig.update_yaxes(title_text="Amplitude", col=1)
    return _style(fig, t, 380)


def constellation_fig(
    result: LinkResult,
    equalised: bool = True,
    max_points: int = 3000,
    theme: str = "dark",
    height: int = 540,
) -> go.Figure:
    """Plot received symbols, ideal points and decision boundaries."""
    t, scheme = _theme(theme), result.config.scheme
    k = scheme.bits_per_symbol
    z = (result.eq_symbols if equalised else result.rx_symbols)[:max_points]
    sent = result.tx_bits.reshape(-1, k)[:max_points]
    wrong = np.any(sent != result.rx_bits.reshape(-1, k)[:max_points], axis=1)
    fig = go.Figure()
    for mask, name, colour, size in (
        (~wrong, "Correct", t["measured"], 4),
        (wrong, "Wrong decision", t["wrong"], 7),
    ):
        fig.add_trace(
            go.Scattergl(
                x=z[mask].real, y=z[mask].imag, mode="markers", name=name,
                marker={"color": colour, "size": size,
                        "symbol": "circle" if name == "Correct" else "x",
                        "opacity": 0.65 if name == "Correct" else 1},
                hovertemplate="I %{x:.3f}<br>Q %{y:.3f}<extra></extra>",
            )
        )  # fmt: skip
    points = constellation(scheme)
    labels = ["".join(map(str, row)) for row in label_bits(scheme)]
    fig.add_trace(
        go.Scattergl(
            x=points.real, y=points.imag, mode="markers", name="Ideal point",
            text=labels,
            marker={"color": t["ink"], "size": 11,
                    "line": {"color": t["surface"], "width": 2}},
            hovertemplate="%{text}<extra></extra>",
        )
    )  # fmt: skip
    # Labels sit on a filled box, so the cloud of points cannot hide them.
    for point, label in zip(points, labels, strict=True):
        fig.add_annotation(
            x=point.real, y=point.imag, text=label, showarrow=False, yshift=19,
            bgcolor=t["surface"], borderpad=2, opacity=0.9,
        )  # fmt: skip
    if equalised:
        cuts = [0, -QAM16_BOUNDARY, QAM16_BOUNDARY] if k == 4 else [0]
        line = {"color": t["axis"], "width": 1}
        for cut in cuts:
            fig.add_vline(x=cut, line=line)
            if k > 1:
                fig.add_hline(y=cut, line=line)
    # Deep fades throw a few points very far; do not let them set the scale.
    limit = float(np.clip(1.15 * np.quantile(np.abs(z), 0.98), 1.5, 3.0))
    fig.update_xaxes(title_text="In-phase (I)", range=[-limit, limit])
    fig.update_yaxes(
        title_text="Quadrature (Q)", range=[-limit, limit], scaleanchor="x"
    )
    return _style(fig, t, height)


def fading_fig(power_db: NDArray, theme: str = "dark") -> go.Figure:
    """Plot channel gain power over blocks."""
    t = _theme(theme)
    fig = go.Figure([_line(np.arange(power_db.size), power_db, "", t["signal"])])
    _reference_line(fig, t, 0, "Average, 0 dB")
    fig.update_xaxes(title_text="Block")
    fig.update_yaxes(title_text="Gain |h|² (dB)")
    return _style(fig, t, 320, showlegend=False)


def ber_fig(
    curves: list[BerCurve],
    metric: str = "ber",
    axis: str = "Es/N0",
    target_ber: float | None = None,
    theme: str = "dark",
    height: int = 520,
    marked: tuple[Modulation, float, float] | None = None,
) -> go.Figure:
    """Plot simulated points over theoretical curves on a log scale.

    ``marked`` is (scheme, Es/N0 in dB, error rate) of one link to point out.

    Points with no errors are drawn as open triangles at the 95% upper bound,
    because zero cannot be plotted and is not what was learned. Only the
    simulated points are in the legend. Lines and triangles share their colours.
    """
    t = _theme(theme)
    fig = go.Figure()
    lowest = 1e-1
    for curve in curves:
        colour, k = _colour(curve.scheme, t), curve.scheme.bits_per_symbol
        shift = esn0_to_ebn0_db(0, k) if axis == "Eb/N0" else 0.0
        x = curve.esn0_db + shift
        fine = np.linspace(curve.esn0_db.min(), curve.esn0_db.max(), 200)
        measured = curve.ber if metric == "ber" else curve.ser
        formula = theory.ber if metric == "ber" else theory.ser
        fig.add_trace(
            _line(fine + shift, formula(curve.scheme, curve.channel, fine),
                  f"{curve.scheme} theory", colour,
                  showlegend=False, hovertemplate="%{y:.2e}")
            .update(line_dash=_dash(curve.scheme))
        )  # fmt: skip
        seen = curve.n_errors > 0
        bars = None
        if metric == "ber":
            bars = {
                "type": "data", "symmetric": False, "thickness": 1.5, "width": 3,
                "array": (curve.ci_high - curve.ber)[seen],
                "arrayminus": (curve.ber - curve.ci_low)[seen],
            }  # fmt: skip
        marker = {"color": colour, "size": 10, "symbol": _symbol(curve.scheme),
                  "line": {"color": t["surface"], "width": 2}}  # fmt: skip
        fig.add_trace(
            go.Scatter(
                x=x[seen], y=measured[seen], mode="markers", error_y=bars,
                name=f"{curve.scheme} simulated", marker=marker,
                hovertemplate="%{y:.2e}",
            )
        )  # fmt: skip
        if metric == "ber" and np.any(~seen):
            fig.add_trace(
                go.Scatter(
                    x=x[~seen], y=curve.ci_high[~seen], mode="markers",
                    name=f"{curve.scheme} no errors, upper bound",
                    showlegend=False,
                    marker={"color": colour, "size": 10,
                            "symbol": "triangle-down-open"},
                    hovertemplate="below %{y:.2e}",
                )
            )  # fmt: skip
            lowest = min(lowest, curve.ci_high[~seen].min())
        if np.any(seen):
            lowest = min(lowest, measured[seen].min())
    if marked:
        scheme, db, rate = marked
        shift = esn0_to_ebn0_db(0, scheme.bits_per_symbol) if axis == "Eb/N0" else 0.0
        fig.add_trace(
            go.Scatter(
                x=[db + shift], y=[rate], mode="markers", name="Your link, theory",
                marker={"symbol": "circle-open", "size": 20, "color": t["ink"],
                        "line": {"width": 2.5}},
                hovertemplate="%{y:.2e}",
            )
        )  # fmt: skip
        lowest = min(lowest, max(rate, 1e-7))
    _name_curves(fig, curves, lowest, target_ber)
    if target_ber:
        _reference_line(fig, t, target_ber, f"Target BER {target_ber:.0e}", log=True)
    fig.update_xaxes(title_text=f"{axis} (dB)")
    fig.update_yaxes(
        title_text="Bit error rate" if metric == "ber" else "Symbol error rate",
        type="log", range=[np.log10(lowest) - 0.7, 0], exponentformat="power", dtick=1,
    )  # fmt: skip
    return _style(fig, t, height, hovermode="x unified")


def _name_curves(fig, curves, lowest, target_ber) -> None:
    """Write each scheme beside its theory curve, where the curves are far apart."""
    level = np.log10(target_ber / 4) if target_ber else 0.5 * np.log10(lowest)
    level = max(level, 0.8 * np.log10(lowest))
    spots = []
    for curve in curves:
        line = next(d for d in fig.data if d.name == f"{curve.scheme} theory")
        x, y = np.asarray(line.x), np.log10(np.maximum(line.y, 1e-300))
        at = int(np.argmax(y <= level)) if y[-1] <= level else x.size - 1
        if spots and abs(spots[-1][1] - x[at]) < 0.5:  # the same curve per bit
            spots[-1][0] += f", {curve.scheme}"
        else:
            spots.append([str(curve.scheme), x[at], y[at], at == x.size - 1])
    for text, x, y, at_end in spots:
        where = (
            {"xanchor": "right", "yshift": 13} if at_end
            else {"xanchor": "left", "xshift": 7}
        )  # fmt: skip
        fig.add_annotation(x=x, y=y, text=text, showarrow=False, **where)


def experiment_fig(runs: dict[str, list[BerCurve]], theme: str = "dark") -> go.Figure:
    """Overlay the simulated BER of several experiments.

    Colour shows the scheme, line style shows the experiment.
    """
    t = _theme(theme)
    fig = go.Figure()
    lowest = 1e-1
    for dash, (name, curves) in zip(DASHES, runs.items(), strict=False):
        for curve in curves:
            seen = curve.n_errors > 0
            y = np.where(seen, curve.ber, curve.ci_high)
            lowest = min(lowest, y.min())
            colour = _colour(curve.scheme, t)
            trace = _line(
                curve.esn0_db, np.where(seen, curve.ber, np.nan),
                f"{name}, {curve.scheme}", colour, hovertemplate="%{y:.2e}",
            )  # fmt: skip
            marker = {"size": 9, "symbol": _symbol(curve.scheme)}
            fig.add_trace(
                trace.update(mode="lines+markers", line_dash=dash, marker=marker)
            )
            if not seen.all():
                fig.add_trace(
                    go.Scatter(
                        x=curve.esn0_db[~seen], y=curve.ci_high[~seen], mode="markers",
                        name=f"{name}, {curve.scheme}, no errors", showlegend=False,
                        marker={"color": colour, "size": 10,
                                "symbol": "triangle-down-open"},
                        hovertemplate="below %{y:.2e}",
                    )
                )  # fmt: skip
    fig.update_xaxes(title_text="Es/N0 (dB)")
    fig.update_yaxes(
        title_text="Bit error rate", type="log", range=[np.log10(lowest) - 0.5, 0],
        exponentformat="power", dtick=1,
    )  # fmt: skip
    return _style(fig, t, 520, hovermode="x unified")


def goodput_fig(
    curves: list[BerCurve],
    symbol_rate_hz: float,
    target_ber: float,
    theme: str = "dark",
) -> go.Figure:
    """Plot simulated goodput, and the fastest scheme within the target BER.

    The rings apply the thresholds to the exact SNR. They are not a run of the
    controller, which also has hysteresis and a delay.
    """
    t = _theme(theme)
    fig = go.Figure()
    chosen = None
    limits = thresholds(target_ber)
    for curve in curves:
        rate = curve.goodput_bps(symbol_rate_hz) / 1e6
        if chosen is None:
            chosen = np.full(rate.size, np.nan)
        chosen = np.where(curve.esn0_db >= limits[curve.scheme], rate, chosen)
        trace = _line(curve.esn0_db, rate, str(curve.scheme), _colour(curve.scheme, t))
        marker = {"size": 9, "symbol": _symbol(curve.scheme)}
        trace.update(mode="lines+markers", marker=marker, line_dash=_dash(curve.scheme))
        fig.add_trace(trace)
        fig.add_annotation(
            x=curve.esn0_db[-1], y=rate[-1], text=str(curve.scheme), showarrow=False,
            xanchor="right", yshift=17, xshift=6,
        )  # fmt: skip
    if curves and curves[0].channel == "AWGN":
        fig.add_trace(
            go.Scatter(
                x=curves[0].esn0_db, y=chosen, mode="markers",
                name=f"Fastest with BER ≤ {target_ber:.0e}",
                marker={"symbol": "circle-open", "size": 17, "color": t["ink"],
                        "line": {"width": 2}},
            )
        )  # fmt: skip
    fig.update_xaxes(title_text="Es/N0 (dB)")
    fig.update_yaxes(title_text="Goodput (Mbit/s)", rangemode="tozero")
    return _style(fig, t, 420, hovermode="x unified")


def adaptive_fig(trace: AdaptiveTrace, theme: str = "dark") -> go.Figure:
    """Plot SNR coloured by the chosen scheme, the scheme, and the BER."""
    t, target = _theme(theme), trace.config.target_ber
    block = np.arange(trace.esn0_true_db.size)
    chosen = np.array([str(s) for s in trace.scheme])
    fig = make_subplots(
        3, 1, shared_xaxes=True, row_heights=[0.5, 0.18, 0.32], vertical_spacing=0.07,
        subplot_titles=("Es/N0 and switching thresholds", "Chosen scheme",
                        "Bit error rate per block: dots measured, line expected"),
    )  # fmt: skip
    _snr_by_scheme(fig, trace, t, row=1, col=1)
    for scheme, level in thresholds(target).items():
        _reference_line(fig, t, level, f"{scheme} {level:.1f} dB", row=1, col=1)
    fig.add_trace(_line(block, chosen, "Scheme", t["axis"], 1, showlegend=False), 2, 1)
    fig.data[-1].update(line_shape="hv", hoverinfo="skip")
    for scheme in Modulation:
        on = chosen == scheme
        fig.add_trace(
            go.Scatter(x=block[on], y=chosen[on], mode="markers", name=str(scheme),
                       showlegend=False, marker={"color": _colour(scheme, t),
                       "size": 6, "symbol": "square"}), 2, 1,
        )  # fmt: skip
    measured = trace.n_errors / trace.n_bits
    shades = np.array([_colour(s, t) for s in trace.scheme])
    fig.add_trace(
        go.Scatter(
            x=block[measured > 0], y=measured[measured > 0], mode="markers",
            name="Measured", showlegend=False,
            marker={"color": shades[measured > 0], "size": 6},
            hovertemplate="%{y:.1e}",
        ), 3, 1,
    )  # fmt: skip
    fig.add_trace(
        _line(block, np.maximum(trace.expected_ber, 1e-12), "Expected at this SNR",
              t["ink"], 1.5, showlegend=False, hovertemplate="%{y:.1e}"), 3, 1,
    )  # fmt: skip
    _reference_line(fig, t, target, f"Target {target:.0e}", log=True, row=3, col=1)
    fig.update_yaxes(title_text="dB", row=1, col=1)
    fig.update_yaxes(
        categoryorder="array", categoryarray=[str(s) for s in Modulation], row=2, col=1
    )
    fig.update_yaxes(
        type="log", range=[-6, 0], exponentformat="power", dtick=2, row=3, col=1
    )
    fig.update_xaxes(title_text="Block", row=3, col=1)
    fig = _style(fig, t, 720)
    return fig


def history_fig(
    trace: AdaptiveTrace, height: int = 400, theme: str = "dark"
) -> go.Figure:
    """Plot the SNR of a run coloured by the scheme used, with every switch marked."""
    t = _theme(theme)
    fig = go.Figure()
    _snr_by_scheme(fig, trace, t)
    for scheme, level in thresholds(trace.config.target_ber).items():
        _reference_line(fig, t, level, f"{scheme} {level:.1f} dB")
    changed = [d.block for d in decisions(trace)]
    fig.add_trace(
        go.Scatter(
            x=changed, y=trace.esn0_true_db[changed], mode="markers", name="Switch",
            marker={"symbol": "circle-open", "size": 13, "color": t["ink"],
                    "line": {"width": 2}},
            text=[str(trace.scheme[n]) for n in changed],
            hovertemplate="to %{text}<extra></extra>",
        )
    )  # fmt: skip
    fig.update_xaxes(title_text="Block")
    fig.update_yaxes(title_text="Es/N0 (dB)")
    return _style(fig, t, height)


def _snr_by_scheme(fig, trace, t, **where) -> None:
    block = np.arange(trace.esn0_true_db.size)
    chosen = np.array([str(s) for s in trace.scheme])
    for scheme in Modulation:
        on = chosen == scheme
        # Extend each run by one point so neighbouring segments join up.
        drawn = on | np.append(False, on[:-1])
        fig.add_trace(
            _line(block, np.where(drawn, trace.esn0_true_db, np.nan), str(scheme),
                  _colour(scheme, t), 2.5, hovertemplate="%{y:.1f} dB")
            .update(line_dash=_dash(scheme)), **where,
        )  # fmt: skip


def comparison_fig(
    names: list[str], goodput_mbps: list[float], errors: list[int], bits: list[int],
    target_ber: float, theme: str = "dark",
) -> go.Figure:  # fmt: skip
    """Compare goodput and BER of the adaptive run with fixed schemes.

    A run without errors is drawn as an open triangle at its 95% upper bound.
    """
    t = _theme(theme)
    ber = [
        e / n if e else wilson_interval(0, n)[1]
        for e, n in zip(errors, bits, strict=True)
    ]
    labels = [f"{'' if e else '< '}{b:.1e}" for e, b in zip(errors, ber, strict=True)]
    # The axis names every bar, so colour only points out the adaptive system.
    fixed = {str(s) for s in Modulation}
    colours = [t["plain"] if str(n) in fixed else t["measured"] for n in names]
    # Just under the target line, a label above the dot would sit on the line.
    sides = [
        "bottom center" if target_ber / 5 < b <= target_ber else "top center"
        for b in ber
    ]
    fig = make_subplots(
        1, 2, horizontal_spacing=0.14,
        subplot_titles=("Goodput (Mbit/s)", "Average bit error rate"),
    )  # fmt: skip
    fig.add_trace(
        go.Bar(x=names, y=goodput_mbps, marker_color=colours, width=0.35,
               text=[f"{v:.2f}" for v in goodput_mbps], textposition="outside",
               textfont_color=t["ink"], cliponaxis=False), 1, 1,
    )  # fmt: skip
    fig.add_trace(
        go.Scatter(x=names, y=ber, mode="markers+text", text=labels,
                   textposition=sides, textfont_color=t["ink"],
                   marker={"color": colours, "size": 14, "symbol": [
                       "circle" if e else "triangle-down-open" for e in errors]}),
        1, 2,
    )  # fmt: skip
    _reference_line(
        fig,
        t,
        target_ber,
        f"Target {target_ber:.0e}",
        log=True,
        side="right",
        row=1,
        col=2,
    )
    top = max([*ber, target_ber])
    low = min([*ber, target_ber])
    fig.update_yaxes(
        type="log", range=[np.log10(low) - 0.5, np.log10(top) + 0.5],
        exponentformat="power", dtick=1, row=1, col=2,
    )  # fmt: skip
    return _style(fig, t, 380, showlegend=False)
