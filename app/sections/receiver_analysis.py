"""Matched filter, eye diagram, constellation and recovered bits."""

from dataclasses import replace

import numpy as np
import pandas as pd
import streamlit as st
from runner import card, error_rate, plot, symbols, waveform

from adcs.metrics import bit_errors, errors_per_group, evm_rms, symbol_errors
from adcs.visualization import constellation_fig, eye_fig, waveform_fig


def render(link):
    result = waveform(link)
    k = link.scheme.bits_per_symbol
    wrong_bits, _ = bit_errors(result.tx_bits, result.rx_bits)
    wrong_symbols, _ = symbol_errors(result.tx_bits, result.rx_bits, k)
    cols = st.columns(4)
    cols[0].metric(
        "Wrong bits", f"{wrong_bits:,} of {result.tx_bits.size:,}", border=True
    )
    cols[1].metric(
        "Bit error rate", error_rate(wrong_bits, result.tx_bits.size), border=True
    )
    cols[2].metric(
        "Symbol error rate", error_rate(wrong_symbols, link.n_symbols), border=True
    )
    cols[3].metric(
        "EVM", f"{100 * evm_rms(result.eq_symbols, result.tx_symbols):.1f}%",
        border=True,
        help="RMS distance between received and ideal points.",
    )  # fmt: skip

    signal, points, bits = st.tabs(
        ["Filter and eye diagram", "Constellation", "Sent and recovered bits"]
    )
    with signal:
        _signal(result)
    with points:
        _constellation(link)
    with bits, card("Sent and recovered bits", "bits", "table_rows"):
        _bits(link, result)


def _signal(result):
    left, right = st.columns(2)
    with left, card("Matched filter output", "filter", "graphic_eq"):
        plot(waveform_fig(result, "mf"), "rx-waveform")
        st.caption(
            "The filter has the same shape as the transmitted pulse, which gives the "
            "highest SNR at the symbol instants. Dots mark the samples used for "
            "decisions."
        )
    with right, card("Eye diagram", "eye", "visibility"):
        eye = st.container()
        st.caption(
            "An open eye at time 0 means symbols can be told apart. Noise closes it. "
            "16-QAM has four levels per axis, so its eyes are smaller."
        )
        traces = st.slider("Traces", 50, 500, 150, 50)
        with eye:
            plot(eye_fig(result, traces).update_layout(height=440), "rx-eye")


def _constellation(link):
    left, right = st.columns([3, 2])
    with right, card("Reading the diagram", "reading", "info"):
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
            "The thin lines are the decision boundaries. A symbol that crosses one is "
            "decoded as the wrong point."
        )
        if link.channel == "Rayleigh":
            st.markdown(
                "Equalisation puts the points back in place but cannot restore the SNR "
                "lost in a fade, so faded symbols scatter widely. Points outside the "
                "axes are not drawn."
            )
    with left, card("Constellation diagram", "constellation", "scatter_plot"):
        plot(constellation_fig(result, not before, points), "constellation-main")


def _bits(link, result):
    k = link.scheme.bits_per_symbol
    sent, received = result.tx_bits.reshape(-1, k), result.rx_bits.reshape(-1, k)
    per_symbol = errors_per_group(result.tx_bits, result.rx_bits, k)
    only_errors = st.toggle("Show only symbols with errors", value=False)
    index = np.flatnonzero(per_symbol) if only_errors else np.arange(link.n_symbols)
    index = index[:200]
    if index.size == 0:
        st.success("Every symbol was recovered correctly.")
        return
    table = pd.DataFrame(
        {
            "Symbol": index,
            "Sent": ["".join(map(str, row)) for row in sent[index]],
            "Received": ["".join(map(str, row)) for row in received[index]],
            "Result": np.where(
                per_symbol[index] > 0,
                [f"✗ {n} wrong" for n in per_symbol[index]],
                "✓",
            ),
        }
    )
    st.dataframe(table, hide_index=True, height=320)
    st.caption("Up to 200 symbols are listed.")
