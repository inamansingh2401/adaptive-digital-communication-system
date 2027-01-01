"""Simulated against theoretical error rates."""

import numpy as np
import pandas as pd
import streamlit as st
from runner import compare, plot

from adcs.config import Modulation, StopRule
from adcs.validation import ConfigError
from adcs.visualization import ber_fig


def sweep_form(key: str, channel: str):
    """Ask for the SNR grid and effort. Returns (grid, stop rule)."""
    top = 30 if channel == "Rayleigh" else 18
    with st.form(key):
        cols = st.columns([3, 1, 2], vertical_alignment="bottom")
        low, high = cols[0].slider("SNR range, Es/N0 (dB)", -5, 40, (0, top))
        step = cols[1].selectbox("Step (dB)", [1, 2, 3, 5], index=1)
        effort = cols[2].select_slider(
            "Bits per point, at most", ["200k", "2M", "10M"], value="2M",
            help="More bits reach lower error rates and take longer.",
        )  # fmt: skip
        st.form_submit_button("Run simulation", type="primary")
    if low == high:
        raise ConfigError("the SNR range is empty, choose two different ends")
    bits = {"200k": 200_000, "2M": 2_000_000, "10M": 10_000_000}[effort]
    grid = tuple(float(x) for x in np.arange(low, high + 1e-9, step))
    return grid, StopRule(min_errors=200, max_bits=bits)


def render(link):
    st.markdown(
        "Lines are exact formulas. Dots are simulated, with 95% confidence intervals. "
        "They should agree."
    )
    grid, stop = sweep_form("ber-form", link.channel)
    shown = st.pills(
        "Schemes", [str(s) for s in Modulation], selection_mode="multi",
        default=[str(s) for s in Modulation], key="ber-schemes",
    )  # fmt: skip
    cols = st.columns(2)
    metric = cols[0].segmented_control(
        "Error rate", ["Bit", "Symbol"], default="Bit", required=True
    )
    axis = cols[1].segmented_control(
        "SNR axis", ["Es/N0", "Eb/N0"], default="Es/N0", required=True
    )
    curves = [
        c for s, c in compare(link.channel, grid, stop, link.seed).items() if s in shown
    ]
    if not curves:
        st.info("Select at least one scheme.")
        return
    name = "ber" if metric == "Bit" else "ser"
    plot(ber_fig(curves, name, axis), "ber-main")
    if axis == "Eb/N0":
        st.caption(
            "Per bit, BPSK and QPSK are equally robust, so their curves coincide."
        )
    with st.expander("Data table"):
        st.dataframe(
            pd.concat(
                pd.DataFrame(
                    {
                        "Scheme": str(c.scheme), "Es/N0 (dB)": c.esn0_db,
                        "BER simulated": c.ber, "BER theory": c.theory_ber,
                        "95% low": c.ci_low, "95% high": c.ci_high,
                        "SER simulated": c.ser, "SER theory": c.theory_ser,
                        "Bit errors": c.n_errors, "Bits": c.n_bits,
                    }
                )
                for c in curves
            ).style.format(
                dict.fromkeys(
                    ["BER simulated", "BER theory", "95% low", "95% high",
                     "SER simulated", "SER theory"], "{:.2e}",
                ) | {"Es/N0 (dB)": "{:g}"}
            ),
            hide_index=True,
        )  # fmt: skip
