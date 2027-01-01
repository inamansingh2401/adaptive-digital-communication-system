"""Matched filter, eye diagram and recovered bits."""

import numpy as np
import pandas as pd
import streamlit as st
from runner import error_rate, plot, waveform

from adcs.metrics import bit_errors, errors_per_group, evm_rms, symbol_errors
from adcs.visualization import eye_fig, waveform_fig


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

    st.subheader("Matched filter output")
    st.markdown(
        "The filter has the same shape as the transmitted pulse, which gives the "
        "highest SNR at the symbol instants. Dots mark the samples used for decisions."
    )
    plot(waveform_fig(result, "mf"), "rx-waveform")

    st.subheader("Eye diagram")
    traces = st.slider("Traces", 50, 500, 150, 50)
    plot(eye_fig(result, traces), "rx-eye")
    st.caption(
        "An open eye at time 0 means symbols can be told apart. Noise closes it. "
        "16-QAM has four levels per axis, so its eyes are smaller."
    )

    st.subheader("Sent and recovered bits")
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
