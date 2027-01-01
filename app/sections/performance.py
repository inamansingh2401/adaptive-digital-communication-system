"""Simulated against theoretical error rates, for all schemes side by side."""

import numpy as np
import pandas as pd
import streamlit as st
from runner import card, compare, error_rate, plot, target_ber

from adcs import theory
from adcs.config import PACKET_BITS, Modulation, StopRule
from adcs.metrics import spectral_efficiency
from adcs.validation import ConfigError
from adcs.visualization import ber_fig, goodput_fig

EFFORTS = {"200k": 200_000, "2M": 2_000_000, "10M": 10_000_000}


def sweep_form(key: str, channel: str):
    """Ask for the SNR grid and effort. Returns (grid, stop rule)."""
    top = 30 if channel == "Rayleigh" else 18
    with st.form(key):
        cols = st.columns([3, 1, 2, 1.5], vertical_alignment="bottom")
        low, high = cols[0].slider("SNR range, Es/N0 (dB)", -5, 40, (0, top))
        step = cols[1].selectbox("Step (dB)", [1, 2, 3, 5], index=1)
        effort = cols[2].select_slider(
            "Bits per point, at most", list(EFFORTS), value="2M",
            help="More bits reach lower error rates and take longer.",
        )  # fmt: skip
        cols[3].form_submit_button("Run simulation", type="primary", width="stretch")
    return snr_grid(low, high, step), StopRule(min_errors=200, max_bits=EFFORTS[effort])


def snr_grid(low: float, high: float, step: float) -> tuple[float, ...]:
    """Return the SNR points of a sweep, ends included where the step allows."""
    if low == high:
        raise ConfigError("the SNR range is empty, choose two different ends")
    return tuple(float(x) for x in np.arange(low, high + 1e-9, step))


def render(link):
    grid, stop = sweep_form("ber-form", link.channel)
    cols = st.columns(3)
    shown = cols[0].pills(
        "Schemes", [str(s) for s in Modulation], selection_mode="multi",
        default=[str(s) for s in Modulation], key="ber-schemes",
    )  # fmt: skip
    metric = cols[1].segmented_control(
        "Error rate", ["Bit", "Symbol"], default="Bit", required=True
    )
    axis = cols[2].segmented_control(
        "SNR axis", ["Es/N0", "Eb/N0"], default="Es/N0", required=True
    )
    curves = [
        c for s, c in compare(link.channel, grid, stop, link.seed).items() if s in shown
    ]
    if not curves:
        st.info("Select at least one scheme.")
        return
    name = "ber" if metric == "Bit" else "ser"
    here = float(getattr(theory, name)(link.scheme, link.channel, link.esn0_db))
    marked = (link.scheme, link.esn0_db, here)
    left, right = st.columns(2)
    with left, card(f"{metric} error rate vs SNR", "ber", "bar_chart"):
        target = target_ber() if name == "ber" else None
        plot(ber_fig(curves, name, axis, target, marked=marked), "ber-main")
        st.caption(
            "Lines are exact formulas. Dots are simulated, with 95% confidence "
            "intervals for the bit error rate. They should agree. Open triangles had "
            "no errors and mark an upper bound."
            + (
                " Per bit, BPSK and QPSK are equally robust, so their curves coincide."
                if axis == "Eb/N0"
                else ""
            )
        )
    with right, card("Goodput vs SNR", "goodput", "stacks"):
        figure = goodput_fig(curves, link.symbol_rate_hz, target_ber())
        plot(figure.update_layout(height=520), "ber-rate")
        st.caption(
            f"Goodput is the throughput a user receives: only {PACKET_BITS}-bit "
            "packets without any error count. It reaches zero when every packet is "
            "damaged."
        )

    with card("Side by side at one SNR", "side", "table_rows"):
        nearest = min(grid, key=lambda db: abs(db - link.esn0_db))
        db = st.select_slider("Compare at Es/N0 (dB)", grid, value=nearest)
        _at_one_snr(link, curves, grid.index(db))
    with st.expander("Every simulated point"):
        _points(curves)


def _at_one_snr(link, curves, i):
    rows = []
    for c in curves:
        rate = c.goodput_bps(link.symbol_rate_hz)[i]
        efficiency = spectral_efficiency(rate, link.symbol_rate_hz, link.rolloff)
        rows.append(
            {
                "Scheme": str(c.scheme),
                "BER": error_rate(c.n_errors[i], c.n_bits[i]),
                "BER theory": f"{c.theory_ber[i]:.2e}",
                "SER": f"{c.ser[i]:.2e}" if c.n_errors[i] else "no errors",
                "Goodput (Mbit/s)": f"{rate / 1e6:.3f}",
                "Spectral efficiency (bit/s/Hz)": f"{efficiency:.3f}",
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True)


def curve_table(curves) -> pd.DataFrame:
    """List every simulated point with its theory and its amount of data."""
    return pd.concat(
        pd.DataFrame(
            {
                "Scheme": str(c.scheme), "Channel": str(c.channel),
                "Es/N0 (dB)": c.esn0_db,
                "BER simulated": c.ber, "BER theory": c.theory_ber,
                "95% low": c.ci_low, "95% high": c.ci_high,
                "SER simulated": c.ser, "SER theory": c.theory_ser,
                "Bit errors": c.n_errors, "Bits": c.n_bits,
            }
        )
        for c in curves
    )  # fmt: skip


def _points(curves):
    rates = ["BER simulated", "BER theory", "95% low", "95% high", "SER simulated",
             "SER theory"]  # fmt: skip
    style = dict.fromkeys(rates, "{:.2e}") | {"Es/N0 (dB)": "{:g}"}
    st.dataframe(
        curve_table(curves).reset_index(drop=True).style.format(style), hide_index=True
    )
