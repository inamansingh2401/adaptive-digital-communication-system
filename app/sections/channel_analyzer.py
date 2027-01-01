"""Noise and fading."""

import numpy as np
import streamlit as st
from runner import plot, waveform
from scipy.special import j0

from adcs.channel import GRID, jakes_gains
from adcs.rng import stream
from adcs.visualization import fading_fig, psd_fig, waveform_fig


def render(link):
    result = waveform(link)
    h = result.h[0]
    gain_db = 20 * np.log10(abs(h))
    cols = st.columns(4)
    cols[0].metric("Noise variance N0", f"{result.n0:.4f}", border=True)
    cols[1].metric("Channel gain |h|²", f"{gain_db:+.2f} dB", border=True)
    cols[2].metric("Channel phase", f"{np.degrees(np.angle(h)):+.0f}°", border=True)
    cols[3].metric(
        "SNR of this burst", f"{link.esn0_db + gain_db:.1f} dB", border=True,
        help="Average Es/N0 plus the channel gain.",
    )  # fmt: skip

    left, right = st.columns(2)
    with left:
        st.subheader("Received waveform")
        plot(waveform_fig(result, "rx"), "ch-waveform")
        st.caption(
            f"The raw waveform looks {10 * np.log10(link.sps):.0f} dB noisier than the "
            f"SNR setting. Each symbol is spread over {link.sps} samples, and the "
            "matched filter adds them back together."
        )
    with right:
        st.subheader("Received spectrum")
        plot(psd_fig(result, received=True).update_layout(height=440), "ch-psd")
        st.caption(
            "White noise fills every frequency equally, which sets the flat floor."
            + (
                " The channel gain is divided out, so a deep fade shows as a higher "
                "floor."
                if link.channel == "Rayleigh"
                else ""
            )
        )

    st.subheader("The channel model")
    st.latex(
        r"y = h\,s + n, \qquad n \sim \mathcal{CN}(0, N_0), \quad N_0 = E_s/\gamma"
    )

    if link.channel == "Rayleigh":
        st.subheader("How fading moves over time")
        doppler = st.slider("Doppler × block time", 0.0, 0.2, 0.02, 0.005)
        rho = float(j0(2 * np.pi * doppler))
        gains = jakes_gains(300, doppler, stream(link.seed, "fading"))[:, GRID // 2]
        plot(fading_fig(20 * np.log10(np.abs(gains))), "ch-fading")
        st.caption(
            f"Correlation between neighbouring blocks: {rho:.3f}. Faster movement "
            "means the last measurement says less about the next block."
        )
    else:
        st.info("Choose the Rayleigh channel in the sidebar to add fading.")
