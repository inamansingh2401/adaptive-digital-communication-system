"""The adaptive controller at work, and what it gains over one fixed scheme."""

import pandas as pd
import streamlit as st
from runner import (
    adaptive,
    card,
    error_rate,
    fixed,
    lead_metric,
    percent,
    plot,
    rate,
    target_ber,
)

from adcs.adaptive import decisions, thresholds
from adcs.config import AdaptiveConfig, Estimator, Modulation, Profile
from adcs.simulation import summarise
from adcs.visualization import adaptive_fig, comparison_fig
from sections.control_center import decision_table


def adaptive_form(key: str, link) -> AdaptiveConfig:
    """Ask for the run settings. Channel, target, seed and rates come from the link."""
    fading = link.channel == "Rayleigh"
    with st.form(key):
        cols = st.columns(4, vertical_alignment="bottom")
        profile = cols[0].selectbox(
            "Average SNR over time", [str(p) for p in Profile],
            index=4 if fading else 0,
            format_func=lambda p: p + " (mid-range)" * (p == "Constant"),
        )  # fmt: skip
        low, high = cols[1].slider(
            "SNR range (dB)", -5, 35, (15, 25) if fading else (2, 24)
        )
        hysteresis = cols[2].slider("Hysteresis (dB)", 0.0, 4.0, 1.0, 0.25)
        blocks = cols[3].select_slider("Blocks", [100, 200, 400, 1000], value=400)
        cols = st.columns(4, vertical_alignment="bottom")
        estimator = cols[0].selectbox("Channel knowledge", [str(e) for e in Estimator])
        doppler = cols[1].slider(
            "Doppler × block time", 0.0, 0.2, 0.02, 0.005, disabled=not fading,
            help="How far the fade moves during one block. Rayleigh channel only.",
        )  # fmt: skip
        cols[3].form_submit_button("Run simulation", type="primary", width="stretch")
    return AdaptiveConfig(
        target_ber=target_ber(), hysteresis_db=hysteresis, channel=link.channel,
        profile=profile, low_db=low, high_db=high, n_blocks=blocks,
        doppler_norm=doppler, estimator=estimator, seed=link.seed,
        symbol_rate_hz=link.symbol_rate_hz, rolloff=link.rolloff,
    )  # fmt: skip


def render(link):
    config = adaptive_form("adaptive-form", link)
    trace = adaptive(config)
    summary = summarise(trace)
    cols = st.columns([1, 1.25, 1, 1.2, 1])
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

    run, gain, why = st.tabs(
        ["Decision history", "Adaptive against fixed", "Where the thresholds come from"]
    )
    with run:
        _run(config, trace)
    with gain, card("Adaptive against fixed schemes", "gain", "bar_chart"):
        _against_fixed(config, trace)
    with why, card("Where the thresholds come from", "why", "functions"):
        _thresholds(config)


def _run(config, trace):
    limits = thresholds(config.target_ber)
    if trace.esn0_true_db.min() < limits["BPSK"]:
        st.warning(
            f"Part of this run is below {limits['BPSK']:.1f} dB, where no scheme meets "
            "the target. The system stays on BPSK there, which raises the average BER."
        )
    with card("Scheme and error rate over the run", "run", "timeline"):
        plot(adaptive_fig(trace), "adaptive-main")
    log = decisions(trace)
    with card("Every change and its reason", "log", "table_rows"):
        if log:
            st.dataframe(decision_table(log), hide_index=True)
        else:
            st.info("The SNR never crossed a switching level in this run.")


def _against_fixed(config, trace):
    st.markdown(
        "The same run again with each scheme held fixed. Every run meets the same SNR "
        "and the same fades, so differences come from the modulation alone."
    )
    runs = {"Adaptive": trace}
    runs |= {str(s): fixed(config, s) for s in Modulation}
    totals = {name: summarise(t) for name, t in runs.items()}
    plot(
        comparison_fig(
            list(totals), [t.goodput_bps / 1e6 for t in totals.values()],
            [t.n_errors for t in totals.values()],
            [t.n_bits for t in totals.values()], config.target_ber,
        ), "adaptive-system",
    )  # fmt: skip
    st.dataframe(
        pd.DataFrame(
            {
                "System": list(totals),
                "BER": [error_rate(t.n_errors, t.n_bits) for t in totals.values()],
                "Goodput (Mbit/s)": [
                    f"{t.goodput_bps / 1e6:.2f}" for t in totals.values()
                ],
                "Blocks within target": [
                    percent(t.target_met_fraction) for t in totals.values()
                ],
            }
        ),
        hide_index=True,
    )
    st.caption(
        f"Goodput counts only {config.packet_bits}-bit packets that arrive without any "
        "error, which is what a user receives when there is no error correction."
        + (
            " One fading run depends on its seed. The project report averages 20."
            if config.channel == "Rayleigh"
            else ""
        )
    )


def _thresholds(config):
    limits = thresholds(config.target_ber)
    st.markdown(
        "BER falls steadily as SNR rises, so each scheme meets the target above "
        "exactly one SNR. That SNR is found by inverting the BER formula:"
    )
    st.latex(r"\mathrm{BPSK}: Q(\sqrt{2\gamma}) \qquad \mathrm{QPSK}: Q(\sqrt{\gamma})")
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
