"""Dashboard entry point: navigation, shared link settings, error display.

Run with: streamlit run app/main.py
"""

from __future__ import annotations

import sys
from functools import partial
from pathlib import Path

import streamlit as st

# Find adcs even where only requirements.txt was installed, as on a web host.
SRC = str(Path(__file__).resolve().parents[1] / "src")
if SRC not in sys.path:  # Streamlit runs this file again on every click
    sys.path.insert(0, SRC)

from runner import apply_style
from sections import (
    adaptive_demo,
    ber_snr,
    channel,
    comparison,
    constellation,
    overview,
    receiver,
    transmitter,
)

from adcs.config import DEFAULT_SEED, ChannelType, LinkConfig, Modulation
from adcs.validation import ConfigError

SECTIONS = {
    "overview": ("Overview", ":material/dashboard:", overview),
    "transmitter": ("Transmitter", ":material/cell_tower:", transmitter),
    "channel": ("Channel", ":material/air:", channel),
    "receiver": ("Receiver", ":material/settings_input_antenna:", receiver),
    "constellation": ("Constellation", ":material/scatter_plot:", constellation),
    "ber-snr": ("BER and SNR", ":material/show_chart:", ber_snr),
    "adaptive": ("Adaptive modulation", ":material/swap_vert:", adaptive_demo),
    "comparison": ("Comparison", ":material/bar_chart:", comparison),
}


def link_settings() -> LinkConfig:
    """Draw the sidebar. Every section describes this one link."""
    with st.sidebar:
        st.subheader("Link settings")
        scheme = st.segmented_control(
            "Modulation", [str(s) for s in Modulation], default="QPSK", key="scheme",
            required=True,
        )  # fmt: skip
        kind = st.segmented_control(
            "Channel", [str(c) for c in ChannelType], default="AWGN", key="kind",
            required=True,
        )  # fmt: skip
        esn0_db = st.slider(
            "SNR, Es/N0 (dB)", -5.0, 35.0, 12.0, 0.5, key="esn0",
            help="Energy per symbol over noise density, after the matched filter.",
        )  # fmt: skip
        with st.expander("Signal settings"):
            n_symbols = st.number_input("Symbols", 128, 20_000, 2000, 500, key="n")
            rate_msym = st.number_input(
                "Symbol rate (Msym/s)", 0.01, 1000.0, 1.0, key="rate"
            )
            rolloff = st.slider("Roll-off", 0.05, 1.0, 0.25, 0.05, key="rolloff")
            seed = st.number_input(
                "Random seed", 0, 2**32 - 1, DEFAULT_SEED, key="seed",
                help="The same seed always reproduces the same result.",
            )  # fmt: skip
    return LinkConfig(
        scheme=scheme, channel=kind, esn0_db=esn0_db, n_symbols=int(n_symbols),
        seed=int(seed), symbol_rate_hz=rate_msym * 1e6, rolloff=rolloff,
    )  # fmt: skip


def show(name: str, link: LinkConfig) -> None:
    """Draw one section. Invalid settings show their message, not a traceback."""
    title, _, module = SECTIONS[name]
    apply_style()
    st.title(title)
    try:
        module.render(link)
    except ConfigError as error:
        st.error(f"These settings cannot be simulated: {error}")


def main() -> None:
    st.set_page_config(
        page_title="Adaptive Digital Communication System",
        page_icon=":material/cell_tower:",
        layout="wide",
    )
    link = link_settings()
    pages = [
        st.Page(partial(show, name, link), title=title, icon=icon, url_path=name,
                default=name == "overview")
        for name, (title, icon, _) in SECTIONS.items()
    ]  # fmt: skip
    st.navigation(pages).run()


if __name__ == "__main__":
    main()
