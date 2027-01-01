"""Constellation diagram."""

from dataclasses import replace

import numpy as np
import streamlit as st
from runner import error_rate, plot, symbols

from adcs.metrics import evm_rms, symbol_errors
from adcs.visualization import constellation_fig


def render(link):
    left, right = st.columns([3, 2])
    with right:
        points = st.slider("Points shown", 200, 5000, 2000, 200)
        before = fast = False
        if link.channel == "Rayleigh":
            before = st.toggle("Show before equalisation")
            fast = st.toggle(
                "New gain for every symbol", value=True,
                help="Off: one gain for the whole run.",
            )  # fmt: skip
            block = 1 if fast else link.n_symbols
            link = replace(link, fading_block_symbols=block)
        result = symbols(link)
        if fast:
            # Deep fades make the mean of 1/|h|^2 diverge, so EVM has no stable value.
            wrong, _ = symbol_errors(
                result.tx_bits, result.rx_bits, link.scheme.bits_per_symbol
            )
            st.metric("Symbol error rate", error_rate(wrong, link.n_symbols),
                      border=True)  # fmt: skip
        else:
            st.metric(
                "EVM after equalisation",
                f"{100 * evm_rms(result.eq_symbols, result.tx_symbols):.1f}%",
                border=True,
            )
        if link.channel == "AWGN":
            st.metric(
                "Expected EVM, √N0", f"{100 * np.sqrt(result.n0):.1f}%", border=True
            )
        st.markdown(
            "Each label is the bit group of that point. Neighbours differ in exactly "
            "one bit (Gray coding), so the most likely mistake costs one bit.\n\n"
            "Dashed lines are the decision boundaries. A symbol that crosses one is "
            "decoded as the wrong point."
        )
        if link.channel == "Rayleigh":
            st.markdown(
                "Equalisation puts the points back in place but cannot restore the SNR "
                "lost in a fade, so faded symbols scatter widely. Points outside the "
                "axes are not drawn."
            )
    with left:
        plot(constellation_fig(result, not before, points), "constellation-main")
