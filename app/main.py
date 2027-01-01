"""Dashboard entry point: navigation, shared link settings, error display.

Run with: streamlit run app/main.py
"""

from __future__ import annotations

import sys
from functools import partial
from pathlib import Path

import streamlit as st

# Find adcs even where only requirements.txt was installed, as on a web host.
APP = Path(__file__).resolve().parent
SRC = str(APP.parent / "src")
if SRC not in sys.path:  # Streamlit runs this file again on every click
    sys.path.insert(0, SRC)

from runner import TARGETS, apply_style, automatic, page_title, resolve_scheme
from sections import (
    adaptive_intelligence,
    channel_analyzer,
    control_center,
    experiment_studio,
    performance,
    receiver_analysis,
    signal_lab,
)

from adcs.config import DEFAULT_SEED, ChannelType, LinkConfig, Modulation
from adcs.validation import ConfigError

PROJECT = "Adaptive Digital Communication System"

# Title, icon, what it answers, module.
SECTIONS = {
    "control-center": (
        "Control Center", ":material/speed:",
        "Bits are modulated, sent through a noisy channel and recovered. The system "
        "picks the modulation that suits the channel.", control_center,
    ),
    "signal-lab": (
        "Signal Lab", ":material/graphic_eq:",
        "How bits become symbols, a waveform and a signal on a carrier.", signal_lab,
    ),
    "channel-analyzer": (
        "Channel Analyzer", ":material/air:",
        "What noise and fading do to the signal on its way.", channel_analyzer,
    ),
    "receiver-analysis": (
        "Receiver Analysis", ":material/settings_input_antenna:",
        "How the receiver turns the noisy signal back into bits, and where it fails.",
        receiver_analysis,
    ),
    "performance-analytics": (
        "Performance Analytics", ":material/show_chart:",
        "All three schemes under the same noise and the same fades, against exact "
        "theory.", performance,
    ),
    "adaptive-intelligence": (
        "Adaptive Intelligence", ":material/swap_vert:",
        "The controller sends each block with the fastest scheme that should meet the "
        "target BER, judging by the previous block.", adaptive_intelligence,
    ),
    "experiment-studio": (
        "Experiment Studio", ":material/science:",
        "Set up your own runs, keep them side by side and export the results.",
        experiment_studio,
    ),
}  # fmt: skip


def link_settings(section: str = "control-center") -> LinkConfig:
    """Draw the sidebar. Controls that a section does not use are switched off."""
    own = section == "experiment-studio"  # has its own settings
    run = own or section == "adaptive-intelligence"  # sets scheme and SNR itself
    with st.sidebar:
        st.subheader("Link settings")
        if own:
            st.caption("Experiment Studio uses the settings in its own form.")
        elif run:
            st.caption("The run below sets the modulation and the SNR by itself.")
        choice = st.segmented_control(
            "Modulation", ["Auto", *(str(s) for s in Modulation)], default="Auto",
            key="scheme", required=True, disabled=run,
            help="Auto applies the controller's switching rule to the SNR of this "
            "burst.",
        )  # fmt: skip
        kind = st.segmented_control(
            "Channel", [str(c) for c in ChannelType], default="AWGN", key="kind",
            required=True, disabled=own,
        )  # fmt: skip
        esn0_db = st.slider(
            "SNR, Es/N0 (dB)", -5.0, 35.0, 12.0, 0.5, key="esn0", disabled=run,
            help="Energy per symbol over noise density, after the matched filter.",
        )  # fmt: skip
        st.select_slider(
            "Target BER",
            list(TARGETS),
            value="10⁻³",
            key="target",
            disabled=own,
            help="Sets the switching thresholds. A stricter target needs more SNR.",
        )
        with st.expander("Signal settings"):
            n_symbols = st.number_input(
                "Symbols", 128, 20_000, 2000, 500, key="n", disabled=run
            )
            rate_msym = st.number_input(
                "Symbol rate (Msym/s)", 0.01, 1000.0, 1.0, key="rate", disabled=own
            )
            rolloff = st.slider(
                "Roll-off", 0.05, 1.0, 0.25, 0.05, key="rolloff", disabled=own
            )
            seed = st.number_input(
                "Random seed", 0, 2**32 - 1, DEFAULT_SEED, key="seed", disabled=own,
                help="The same seed always reproduces the same result.",
            )  # fmt: skip
    link = LinkConfig(
        scheme="BPSK" if choice == "Auto" else choice, channel=kind, esn0_db=esn0_db,
        n_symbols=int(n_symbols), seed=int(seed), symbol_rate_hz=rate_msym * 1e6,
        rolloff=rolloff,
    )  # fmt: skip
    return resolve_scheme(link) if automatic() else link


def show(name: str) -> None:
    """Draw one section. Invalid settings show their message, not a traceback."""
    title, _, purpose, module = SECTIONS[name]
    link = link_settings(name)
    apply_style()
    if name != "control-center":  # draws the project title and its status itself
        page_title(title, purpose)
    try:
        module.render(link)
    except ConfigError as error:
        st.error(f"These settings cannot be simulated: {error}")


def main() -> None:
    st.set_page_config(
        page_title=PROJECT,
        page_icon=":material/cell_tower:",
        layout="wide",
    )
    st.logo(str(APP / "static" / "logo.svg"), size="large")
    pages = [
        st.Page(partial(show, name), title=title, icon=icon, url_path=name,
                default=name == "control-center")
        for name, (title, icon, *_) in SECTIONS.items()
    ]  # fmt: skip
    page = st.navigation(pages)
    keep_settings()
    page.run()


def keep_settings() -> None:
    """Carry the sidebar over to the next section, which draws it again."""
    for key in ("scheme", "kind", "esn0", "target", "n", "rate", "rolloff", "seed"):
        if key in st.session_state:
            st.session_state[key] = st.session_state[key]


if __name__ == "__main__":
    main()
