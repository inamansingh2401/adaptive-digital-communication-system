"""From bits to a transmitted waveform."""

import numpy as np
import pandas as pd
import streamlit as st
from runner import card, plot, waveform

from adcs.pulse_shaping import to_passband
from adcs.visualization import passband_fig, psd_fig, waveform_fig

FORMULAS = {
    "BPSK": r"s = 1-2b_0",
    "QPSK": r"s = \frac{(1-2b_0) + j(1-2b_1)}{\sqrt{2}}",
    "16-QAM": r"s = \frac{(1-2b_0)[2-(1-2b_2)] + j(1-2b_1)[2-(1-2b_3)]}{\sqrt{10}}",
}


def render(link):
    result = waveform(link)
    k = link.scheme.bits_per_symbol
    left, right = st.columns([2, 3])
    with left, card("1. Bits become symbols", "symbols", "memory"):
        st.markdown(
            f"{link.scheme} carries **{k} bit{'s' * (k > 1)}** per symbol. The scale "
            "factor keeps the average symbol energy at 1."
        )
        st.latex(FORMULAS[link.scheme])
        groups = result.tx_bits[: 8 * k].reshape(-1, k)
        table = pd.DataFrame(
            {
                "Symbol": np.arange(len(groups)),
                "Bits": ["".join(map(str, g)) for g in groups],
                "I": result.tx_symbols[:8].real,
                "Q": result.tx_symbols[:8].imag,
            }
        )
        st.dataframe(
            table.style.format({"I": "{:+.3f}", "Q": "{:+.3f}"}), hide_index=True
        )
    with right, card("2. Symbols become a waveform", "waveform", "graphic_eq"):
        st.markdown(
            "A root raised cosine pulse limits the bandwidth. Before the receiver's "
            "matched filter, neighbouring pulses still overlap at the symbol instants."
        )
        plot(waveform_fig(result, "tx"), "tx-waveform")

    left, right = st.columns(2)
    with left, card("3. The waveform modulates a carrier", "carrier", "cell_tower"):
        start = (result.taps.size - 1) // 2
        part = result.tx_waveform[start : start + 12 * link.sps]
        # Interpolate so that each carrier cycle has enough points to look smooth.
        fine = np.linspace(0, part.size - 1, part.size * 8)
        grid = np.arange(part.size)
        smooth = np.interp(fine, grid, part.real) + 1j * np.interp(
            fine, grid, part.imag
        )
        fs = link.sample_rate_hz * 8
        carrier = to_passband(smooth, 2 * link.symbol_rate_hz, fs)
        figure = passband_fig(
            np.arange(smooth.size) / fs, carrier, np.sqrt(2) * np.abs(smooth)
        )
        plot(figure.update_layout(height=360), "tx-carrier")
        st.caption(
            "Shown with a carrier at twice the symbol rate so the cycles are visible. "
            "The simulation itself works at baseband, which is mathematically "
            "equivalent."
        )
    with right, card("4. Power spectral density", "psd", "equalizer"):
        plot(psd_fig(result), "tx-psd")
        st.caption(
            "The two thin vertical lines mark the occupied bandwidth, "
            "(1 + roll-off) × symbol rate = "
            f"{(1 + link.rolloff) * link.symbol_rate_hz / 1e6:.3g} MHz."
        )
