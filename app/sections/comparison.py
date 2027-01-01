"""All schemes under identical conditions, and adaptive against fixed."""

import pandas as pd
import streamlit as st
from runner import adaptive, compare, fixed, plot

from adcs.config import Modulation
from adcs.metrics import spectral_efficiency
from adcs.simulation import summarise
from adcs.visualization import ber_fig, comparison_fig, throughput_fig
from sections.adaptive_demo import adaptive_form
from sections.ber_snr import sweep_form


def render(link):
    st.markdown(
        "Every scheme meets the same noise samples and the same fades, so differences "
        "come from the modulation alone."
    )
    schemes, system = st.tabs(["Schemes against SNR", "Adaptive against fixed"])
    with schemes:
        _against_snr(link)
    with system:
        _against_fixed(link)


def _against_snr(link):
    grid, stop = sweep_form("comparison-form", link.channel)
    curves = list(compare(link.channel, grid, stop, link.seed).values())
    plot(ber_fig(curves, target_ber=1e-3), "comparison-ber")
    plot(throughput_fig(curves, link.symbol_rate_hz, 1e-3), "comparison-rate")
    db = st.select_slider("Compare at Es/N0 (dB)", grid, value=grid[len(grid) // 2])
    i = grid.index(db)
    rows = []
    for c in curves:
        rate = c.scheme.bits_per_symbol * link.symbol_rate_hz * (1 - c.ber[i])
        efficiency = spectral_efficiency(rate, link.symbol_rate_hz, link.rolloff)
        rows.append(
            {
                "Scheme": str(c.scheme),
                "BER": f"{c.ber[i]:.2e}" if c.n_errors[i] else f"< {c.ci_high[i]:.0e}",
                "BER theory": f"{c.theory_ber[i]:.2e}",
                "SER": f"{c.ser[i]:.2e}" if c.n_errors[i] else "no errors",
                "Throughput (Mbit/s)": f"{rate / 1e6:.3f}",
                "Spectral efficiency (bit/s/Hz)": f"{efficiency:.3f}",
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True)


def _against_fixed(link):
    config = adaptive_form("comparison-adaptive-form", link, lowest=8)
    runs = {"Adaptive": adaptive(config)}
    runs |= {str(s): fixed(config, s) for s in Modulation}
    totals = {name: summarise(trace) for name, trace in runs.items()}
    plot(
        comparison_fig(
            list(totals), [t.goodput_bps / 1e6 for t in totals.values()],
            [t.ber for t in totals.values()], config.target_ber,
        ), "comparison-system",
    )  # fmt: skip
    st.dataframe(
        pd.DataFrame(
            {
                "System": list(totals),
                "BER": [f"{t.ber:.2e}" for t in totals.values()],
                "Throughput (Mbit/s)": [
                    f"{t.throughput_bps / 1e6:.2f}" for t in totals.values()
                ],
                "Goodput (Mbit/s)": [
                    f"{t.goodput_bps / 1e6:.2f}" for t in totals.values()
                ],
                "Blocks within target": [
                    f"{100 * t.target_met_fraction:.0f}%" for t in totals.values()
                ],
            }
        ),
        hide_index=True,
    )
    st.caption(
        f"Throughput counts correct bits. Goodput counts only {config.packet_bits}-bit "
        "packets that arrive without any error, which is what a user receives when "
        "there is no error correction."
    )
