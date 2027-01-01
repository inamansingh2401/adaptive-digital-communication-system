"""Link summary."""

import numpy as np
import streamlit as st
from runner import error_rate, lead_metric, plot, rate, sci, waveform
from signal_chain import signal_chain_svg

from adcs import theory
from adcs.adaptive import thresholds
from adcs.metrics import bit_errors, spectral_efficiency, symbol_errors
from adcs.visualization import constellation_fig, waveform_fig


def render(link):
    st.markdown(
        "Random bits are modulated, sent through a noisy channel and recovered. "
        "Change the link in the sidebar and every section follows."
    )
    result = waveform(link)
    st.image(signal_chain_svg(result), width="stretch")
    st.caption("The first 8 symbols of this link, from real simulated data.")
    k = link.scheme.bits_per_symbol
    n_bits = result.tx_bits.size
    wrong_bits, ber = bit_errors(result.tx_bits, result.rx_bits)
    wrong_symbols, _ = symbol_errors(result.tx_bits, result.rx_bits, k)
    throughput = k * link.symbol_rate_hz * (1 - ber)
    burst_db = link.esn0_db + 20 * np.log10(abs(result.h[0]))
    expected = float(theory.ber(link.scheme, "AWGN", burst_db))

    cols = st.columns(5)
    lead_metric(cols[0], "Bit error rate", error_rate(wrong_bits, n_bits))
    cols[1].metric(
        "Theoretical BER",
        sci(expected),
        border=True,
        help=f"At this burst's own SNR of {burst_db:.1f} dB, fading included.",
    )
    cols[2].metric(
        "Symbol error rate", error_rate(wrong_symbols, link.n_symbols), border=True
    )
    cols[3].metric("Throughput", rate(throughput), border=True)
    efficiency = spectral_efficiency(throughput, link.symbol_rate_hz, link.rolloff)
    cols[4].metric(
        "Efficiency (bit/s/Hz)",
        f"{efficiency:.2f}",
        border=True,
        help="Spectral efficiency: throughput over occupied bandwidth.",
    )

    st.caption(
        f"{wrong_bits:,} wrong bits out of {n_bits:,}. With few errors, expect the "
        "measured BER to scatter around theory. The BER and SNR section runs longer "
        "tests."
    )

    usable = [s for s, db in thresholds(1e-3).items() if link.esn0_db >= db]
    if link.channel == "Rayleigh":
        st.info(
            "In fading the best scheme changes from moment to moment. See Adaptive "
            "modulation."
        )
    elif not usable:
        st.warning(
            "At this SNR no scheme reaches a BER of 10⁻³. BPSK is the safest choice."
        )
    else:
        st.info(
            f"At {link.esn0_db:g} dB, the fastest scheme with a BER of 10⁻³ or better "
            f"is **{usable[-1]}**."
        )

    left, right = st.columns(2)
    with left:
        st.subheader("Received symbols")
        plot(constellation_fig(result), "overview-constellation")
    with right:
        st.subheader("Received waveform")
        plot(waveform_fig(result, "rx"), "overview-waveform")
