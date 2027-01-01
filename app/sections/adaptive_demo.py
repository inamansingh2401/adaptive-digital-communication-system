"""The adaptive controller at work."""

import streamlit as st
from runner import adaptive, error_rate, lead_metric, percent, plot, rate

from adcs.adaptive import thresholds
from adcs.config import AdaptiveConfig, Estimator, Profile
from adcs.simulation import summarise
from adcs.visualization import adaptive_fig

TARGETS = {"1e-2": 1e-2, "1e-3": 1e-3, "1e-4": 1e-4, "1e-5": 1e-5}


def adaptive_form(key: str, link, lowest: int = 2) -> AdaptiveConfig:
    """Ask for the run settings. Channel, seed and rates come from the link."""
    fading = link.channel == "Rayleigh"
    with st.form(key):
        cols = st.columns(4, vertical_alignment="bottom")
        profile = cols[0].selectbox(
            "Average SNR over time", [str(p) for p in Profile],
            index=4 if fading else 0,
            format_func=lambda p: p + " (mid-range)" * (p == "Constant"),
        )  # fmt: skip
        low, high = cols[1].slider(
            "SNR range (dB)", -5, 35, (15, 25) if fading else (lowest, 24)
        )
        target = cols[2].selectbox("Target BER", list(TARGETS), index=1)
        hysteresis = cols[3].slider("Hysteresis (dB)", 0.0, 4.0, 1.0, 0.25)
        cols = st.columns(4, vertical_alignment="bottom")
        blocks = cols[0].select_slider("Blocks", [100, 200, 400, 1000], value=400)
        estimator = cols[1].selectbox("Channel knowledge", [str(e) for e in Estimator])
        doppler = cols[2].slider(
            "Doppler × block time", 0.0, 0.2, 0.02, 0.005, disabled=not fading,
            help="How far the fade moves during one block. Rayleigh channel only.",
        )  # fmt: skip
        cols[3].form_submit_button("Run simulation", type="primary", width="stretch")
    return AdaptiveConfig(
        target_ber=TARGETS[target], hysteresis_db=hysteresis, channel=link.channel,
        profile=profile, low_db=low, high_db=high, n_blocks=blocks,
        doppler_norm=doppler, estimator=estimator, seed=link.seed,
        symbol_rate_hz=link.symbol_rate_hz, rolloff=link.rolloff,
    )  # fmt: skip


def render(link):
    st.markdown(
        "The controller sends each block with the fastest scheme that should meet the "
        "target BER, judging by the previous block."
    )
    config = adaptive_form("adaptive-form", link)
    trace = adaptive(config)
    summary = summarise(trace)
    cols = st.columns(5)
    lead_metric(cols[0], "Average BER", error_rate(summary.n_errors, summary.n_bits))
    cols[1].metric(
        "Goodput", rate(summary.goodput_bps), border=True,
        help=f"Throughput counting only {config.packet_bits}-bit packets that arrive "
        "intact.",
    )  # fmt: skip
    cols[2].metric("Bits per symbol", f"{summary.bits_per_symbol:.2f}", border=True)
    cols[3].metric(
        "Blocks within target", percent(summary.target_met_fraction),
        border=True,
        help="Blocks whose theoretical BER at their true SNR is within the target. "
        "Channel estimation errors are not included.",
    )  # fmt: skip
    cols[4].metric("Scheme changes", summary.n_switches, border=True)
    plot(adaptive_fig(trace), "adaptive-main")

    limits = thresholds(config.target_ber)
    if trace.esn0_true_db.min() < limits["BPSK"]:
        st.warning(
            f"Part of this run is below {limits['BPSK']:.1f} dB, where no scheme meets "
            "the target. The system stays on BPSK there, which raises the average BER."
        )
    with st.expander("Where the thresholds come from"):
        st.markdown(
            "BER falls steadily as SNR rises, so each scheme meets the target above "
            "exactly one SNR. That SNR is found by inverting the BER formula:"
        )
        st.latex(
            r"\mathrm{BPSK}: Q(\sqrt{2\gamma}) \qquad \mathrm{QPSK}: Q(\sqrt{\gamma})"
        )
        st.latex(
            r"\mathrm{16\text{-}QAM}: \tfrac34 Q\!\left(\sqrt{\gamma/5}\right)"
            r"+\tfrac12 Q\!\left(3\sqrt{\gamma/5}\right)"
            r"-\tfrac14 Q\!\left(5\sqrt{\gamma/5}\right)"
        )
        st.table(
            {
                "Scheme": [str(s) for s in limits],
                "Step down below (dB)": [
                    "never" if s == "BPSK" else f"{v:.2f}" for s, v in limits.items()
                ],
                "Step up above (dB)": [
                    "–" if s == "BPSK" else f"{v + config.hysteresis_db:.2f}"
                    for s, v in limits.items()
                ],
            }
        )
        st.markdown(
            "The gap between the two levels is the hysteresis. It stops the system "
            "from switching back and forth when the SNR hovers near a threshold. If "
            "the measured BER is clearly above target, all levels rise by 1 dB."
        )
