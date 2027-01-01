"""The whole link at a glance, for one burst or a stream of new ones."""

from dataclasses import replace

import numpy as np
import pandas as pd
import streamlit as st
from runner import (
    adaptive,
    automatic,
    compare,
    error_rate,
    lead_metric,
    plot,
    rate,
    resolve_scheme,
    sci,
    target_ber,
    waveform,
)
from signal_chain import pipeline_html
from status import status_html

from adcs import theory
from adcs.adaptive import decisions, next_scheme, thresholds
from adcs.config import PACKET_BITS, AdaptiveConfig, Modulation, StopRule
from adcs.metrics import bit_errors, packets_ok, spectral_efficiency, symbol_errors
from adcs.simulation import burst_esn0_db
from adcs.visualization import ber_fig, constellation_fig, history_fig, waveform_fig

LIVE_SECONDS = 1.5
HYSTERESIS_DB = AdaptiveConfig.hysteresis_db


def render(link):
    live = st.toggle(
        "Live: keep sending new bursts", key="live",
        help="Simulates a new burst every 1.5 seconds, with new data, noise and "
        "fading. Off shows one reproducible burst.",
    )  # fmt: skip
    st.fragment(_burst, run_every=LIVE_SECONDS if live else None)(link, live)

    left, right = st.columns(2)
    with left:
        st.subheader("Bit error rate against SNR")
        _ber_curves(link)
    with right:
        st.subheader("Adaptive decision history")
        _history(link)


def _burst(link, live):
    """Simulate and draw one burst. In live mode every call sends the next one."""
    record = _next_burst(link, live)
    link = replace(link, seed=(link.seed + record["burst"]) % 2**32)
    if automatic():
        link = resolve_scheme(link)
    result = waveform(link)
    k = link.scheme.bits_per_symbol
    n_bits = result.tx_bits.size
    wrong_bits, _ = bit_errors(result.tx_bits, result.rx_bits)
    wrong_symbols, _ = symbol_errors(result.tx_bits, result.rx_bits, k)
    intact, packets = packets_ok(result.tx_bits, result.rx_bits, PACKET_BITS)
    goodput = k * link.symbol_rate_hz * intact / packets
    efficiency = spectral_efficiency(goodput, link.symbol_rate_hz, link.rolloff)
    burst_db = burst_esn0_db(link)
    expected = float(theory.ber(link.scheme, "AWGN", burst_db))
    record["errors"] += wrong_bits
    record["bits"] += n_bits

    st.html(
        status_html(
            link.scheme, burst_db, target_ber(), HYSTERESIS_DB,
            _reason(link.scheme, burst_db),
            "Modulation in use, chosen by Auto"
            if automatic() else "Modulation in use, set by you",
        )
    )  # fmt: skip

    cols = st.columns(4)
    fade = f"{burst_db - link.esn0_db:+.1f} dB from fading"
    cols[0].metric(
        "SNR of this burst", f"{burst_db:.1f} dB", border=True,
        delta=fade if link.channel == "Rayleigh" else "set in the sidebar",
        delta_color="off", delta_arrow="off",
    )  # fmt: skip
    lead_metric(
        cols[1], "Bit error rate", error_rate(wrong_bits, n_bits),
        delta=f"theory {sci(expected)}", delta_color="off", delta_arrow="off",
        help=f"Theory is for this burst's own SNR of {burst_db:.1f} dB, fading "
        f"included. Symbol error rate: {error_rate(wrong_symbols, link.n_symbols)}.",
    )  # fmt: skip
    cols[2].metric(
        "Throughput (goodput)", rate(goodput), border=True,
        delta=f"{intact} of {packets} packets intact", delta_color="off",
        delta_arrow="off",
        help=f"Counts only {PACKET_BITS}-bit packets that arrive without any error.",
    )  # fmt: skip
    cols[3].metric(
        "Spectral efficiency (bit/s/Hz)", f"{efficiency:.2f}", border=True,
        delta=f"{(1 + link.rolloff) * link.symbol_rate_hz / 1e6:.3g} MHz occupied",
        delta_color="off", delta_arrow="off",
        help="Goodput over occupied bandwidth.",
    )  # fmt: skip
    if record["burst"]:
        st.caption(
            f"Burst {record['burst'] + 1}, seed {link.seed}. Across all bursts so far: "
            f"{record['errors']:,} wrong bits out of {record['bits']:,}, a BER of "
            f"{error_rate(record['errors'], record['bits'])}."
        )
    else:
        st.caption(
            f"{wrong_bits:,} wrong bits out of {n_bits:,}. With few errors, expect the "
            "measured BER to scatter around theory. Performance Analytics runs longer "
            "tests."
        )

    st.html(pipeline_html(result, wrong_bits, burst_db))
    st.caption(f"The first 8 symbols of this burst of {link.n_symbols:,}.")

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Received waveform")
        plot(waveform_fig(result, "rx", height=460), "cc-waveform")
    with right:
        st.subheader("Constellation")
        plot(constellation_fig(result, height=460), "cc-constellation")


def _next_burst(link, live) -> dict:
    """Return the running totals, moved on to the next burst when live.

    Any change of settings starts again from the first burst, whose seed is the
    one in the sidebar.
    """
    settings = replace(link, scheme="BPSK") if automatic() else link
    key = (settings, automatic(), target_ber())
    record = st.session_state.get("bursts")
    if record is None or record["key"] != key or not live:
        record = {"key": key, "burst": 0, "errors": 0, "bits": 0}
    else:
        record["burst"] += 1
    st.session_state["bursts"] = record
    return record


def _reason(scheme, burst_db) -> str:
    """Say why this scheme is in use, or what Auto would do instead."""
    limits = thresholds(target_ber())
    usable = [s for s, db in limits.items() if burst_db >= db]
    goal = f"a BER of {st.session_state.get('target', '10⁻³')}"
    if not automatic():
        meets = "meets" if scheme in usable else "misses"
        auto = next_scheme(
            Modulation.BPSK, burst_db, AdaptiveConfig(target_ber=target_ber())
        )
        other = "" if auto == scheme else f" Auto would start with {auto}."
        return f"It {meets} {goal} at this SNR.{other}"
    if not usable:
        return f"No scheme reaches {goal} at this SNR. BPSK is the safest choice."
    if usable[-1] != scheme:
        up = limits[usable[-1]] + HYSTERESIS_DB
        return (
            f"{usable[-1]} would also meet {goal}. Auto steps up to it only at "
            f"{up:.1f} dB, to avoid rapid switching."
        )
    return f"The fastest scheme that meets {goal} at this SNR."


def _ber_curves(link):
    grid = tuple(
        float(x) for x in range(0, 31 if link.channel == "Rayleigh" else 19, 2)
    )
    curves = compare(link.channel, grid, StopRule(100, 200_000), link.seed)
    here = float(theory.ber(link.scheme, link.channel, link.esn0_db))
    plot(
        ber_fig(list(curves.values()), target_ber=target_ber(), height=470,
                marked=(link.scheme, link.esn0_db, here)),
        "cc-ber",
    )  # fmt: skip
    st.caption(
        "Lines are theory, dots are simulated with up to 200,000 bits each. "
        "Open triangles had no errors and mark an upper bound."
        + (
            " Over many fades, averaged. The burst above is a single fade."
            if link.channel == "Rayleigh"
            else ""
        )
    )


def _history(link):
    fading = link.channel == "Rayleigh"
    config = AdaptiveConfig(
        target_ber=target_ber(), channel=link.channel, seed=link.seed, n_blocks=400,
        profile="Constant" if fading else "Ramp up and down",
        low_db=15 if fading else 2, high_db=25 if fading else 24,
        symbol_rate_hz=link.symbol_rate_hz, rolloff=link.rolloff,
    )  # fmt: skip
    trace = adaptive(config)
    log = decisions(trace)
    plot(history_fig(trace, 470), "cc-history")
    average = "a constant 20 dB average" if fading else "2 to 24 dB and back"
    st.caption(
        f"A separate run of {config.n_blocks} blocks over {average}, with {len(log)} "
        "changes of scheme. Adaptive Intelligence shows each decision and its reason."
    )


def decision_table(log) -> pd.DataFrame:
    """List decisions with the level that caused each."""
    return pd.DataFrame(
        {
            "Block": [d.block for d in log],
            "Change": [f"{d.before} → {d.after}" for d in log],
            "SNR seen (dB)": np.round([d.esn0_db for d in log], 2),
            "Reason": [
                f"{'at or above' if d.faster else 'below'} {d.limit_db:.2f} dB, "
                + (f"{d.after} threshold plus hysteresis" if d.faster
                   else f"the {d.before} threshold")
                for d in log
            ],
        }
    )  # fmt: skip
