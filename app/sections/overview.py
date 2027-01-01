"""Link summary."""

import numpy as np
import streamlit as st
from runner import error_rate, lead_metric, plot, rate, sci, waveform
from signal_chain import signal_chain_svg

from adcs import theory
from adcs.adaptive import thresholds
from adcs.config import PACKET_BITS, AdaptiveConfig
from adcs.metrics import bit_errors, packets_ok, spectral_efficiency, symbol_errors
from adcs.visualization import constellation_fig, waveform_fig


def render(link):
    st.markdown(
        "Random bits are modulated, sent through a noisy channel and recovered. "
        "The sidebar sets the link for this section and the next four. BER and SNR, "
        "Adaptive modulation and Comparison choose their own SNR and schemes, and take "
        "only the channel, seed and rates from the sidebar."
    )
    result = waveform(link)
    st.image(signal_chain_svg(result), width="stretch")
    st.caption("The first 8 symbols of this link, from real simulated data.")
    k = link.scheme.bits_per_symbol
    n_bits = result.tx_bits.size
    wrong_bits, _ = bit_errors(result.tx_bits, result.rx_bits)
    wrong_symbols, _ = symbol_errors(result.tx_bits, result.rx_bits, k)
    intact, packets = packets_ok(result.tx_bits, result.rx_bits, PACKET_BITS)
    goodput = k * link.symbol_rate_hz * intact / packets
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
    cols[3].metric(
        "Goodput", rate(goodput), border=True,
        help=f"Throughput counting only {PACKET_BITS}-bit packets that arrive intact: "
        f"{intact} of {packets} here.",
    )  # fmt: skip
    efficiency = spectral_efficiency(goodput, link.symbol_rate_hz, link.rolloff)
    cols[4].metric(
        "Efficiency (bit/s/Hz)",
        f"{efficiency:.2f}",
        border=True,
        help="Spectral efficiency: goodput over occupied bandwidth.",
    )

    st.caption(
        f"{wrong_bits:,} wrong bits out of {n_bits:,}. With few errors, expect the "
        "measured BER to scatter around theory. The BER and SNR section runs longer "
        "tests."
    )

    limits = thresholds(1e-3)
    usable = [s for s, db in limits.items() if link.esn0_db >= db]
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
            f"is **{usable[-1]}**." + _hysteresis_note(link.esn0_db, usable[-1], limits)
        )

    left, right = st.columns(2)
    with left:
        st.subheader("Received symbols")
        plot(constellation_fig(result), "overview-constellation")
    with right:
        st.subheader("Received waveform")
        plot(waveform_fig(result, "rx"), "overview-waveform")


def _hysteresis_note(esn0_db, scheme, limits) -> str:
    """Say when the adaptive section may use a slower scheme at this SNR."""
    step_up = limits[scheme] + AdaptiveConfig.hysteresis_db
    if scheme == "BPSK" or esn0_db >= step_up:
        return ""
    return (
        f" The adaptive system steps up to it only at {step_up:.1f} dB, to avoid rapid "
        "switching."
    )
