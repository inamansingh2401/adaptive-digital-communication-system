"""The whole link at a glance, for one burst or a stream of new ones."""

from dataclasses import replace

import numpy as np
import pandas as pd
import streamlit as st
from runner import (
    adaptive,
    automatic,
    card,
    compare,
    error_rate,
    kpi,
    page_title,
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
    left, right = st.columns([5, 2], vertical_alignment="center")
    with left:
        page_title(
            "Adaptive Digital Communication System",
            "Modulation &nbsp;•&nbsp; Channel &nbsp;•&nbsp; Adaptation", topics=True,
        )  # fmt: skip
    with right.container(horizontal=True, horizontal_alignment="right",
                         vertical_alignment="center"):  # fmt: skip
        live = st.toggle(
            "Live", key="live",
            help="Simulates a new burst every 1.5 seconds, with new data, noise and "
            "fading. Off shows one reproducible burst.",
        )  # fmt: skip
        state, kind = ("Simulation running", "") if live else ("Single burst", " still")
        st.html(f"<div class='state{kind}'>{state}</div>", width="content")
    st.fragment(_burst, run_every=LIVE_SECONDS if live else None)(link, live)


def _burst(link, live):
    """Simulate and draw one burst. In live mode every call sends the next one."""
    if st.session_state.pop("scheme_changed", False):
        st.rerun()  # redraw the sidebar and the other panels too
    record = _next_burst(link, live)
    link = replace(link, seed=(link.seed + record["burst"]) % 2**32)
    if automatic():
        link = resolve_scheme(link)
    st.session_state["active"] = str(link.scheme)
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

    cols = st.container(key="kpis").columns(4)
    kpi(
        cols[0], "modulation", "Modulation", str(link.scheme),
        "chosen by Auto" if automatic() else "set by you",
        f"{k} bit{'s' * (k > 1)} per symbol.",
    )  # fmt: skip
    kpi(
        cols[1], "snr", "SNR", f"{burst_db:.1f} dB",
        f"{burst_db - link.esn0_db:+.1f} dB from fading"
        if link.channel == "Rayleigh" else "Es/N0, this burst",
        "Energy per symbol over noise density, this burst's fading included.",
    )  # fmt: skip
    kpi(
        cols[2], "ber", "BER", error_rate(wrong_bits, n_bits),
        f"theory {sci(expected)}",
        f"Theory is for this burst's own SNR of {burst_db:.1f} dB, fading included. "
        f"Symbol error rate: {error_rate(wrong_symbols, link.n_symbols)}.",
    )  # fmt: skip
    kpi(
        cols[3], "throughput", "Throughput", rate(goodput),
        f"{efficiency:.2f} bit/s/Hz",
        f"Goodput: counts only {PACKET_BITS}-bit packets that arrive without any "
        f"error, {intact} of {packets} here. Spectral efficiency is goodput over the "
        f"occupied {(1 + link.rolloff) * link.symbol_rate_hz / 1e6:.3g} MHz.",
    )  # fmt: skip

    left, right = st.container(key="pair-top").columns([5, 6])
    with left, card("Constellation Diagram", "constellation", "scatter_plot", _pick):
        plot(constellation_fig(result, height=430), "cc-constellation")
        st.caption(_totals(link, record, wrong_bits, n_bits))
    with right, card("BER vs SNR", "ber", "bar_chart"):
        _ber_curves(link)

    left, right = st.container(key="pair-middle").columns([8, 5])
    with left, card("Transmission Pipeline", "pipeline", "stacks"):
        st.html(pipeline_html(result, burst_db))
        st.caption(
            f"The start of this burst of {link.n_symbols:,} symbols: bits of the first "
            "4, waveforms of the first 8."
        )
    with right, card("Adaptive Modulation", "adaptive", "memory", _auto_switch):
        st.html(
            status_html(
                link.scheme, burst_db, target_ber(), HYSTERESIS_DB,
                _reason(link.scheme, burst_db),
            )
        )  # fmt: skip

    left, right = st.container(key="pair-bottom").columns(2)
    with left, card("Received Waveform", "waveform", "graphic_eq"):
        plot(waveform_fig(result, "rx", height=440), "cc-waveform")
    with right, card("Adaptive Decision History", "history", "timeline"):
        _history(link)


def _totals(link, record, wrong_bits, n_bits) -> str:
    if record["burst"]:
        return (
            f"Burst {record['burst'] + 1}, seed {link.seed}. Across all bursts so far: "
            f"{record['errors']:,} wrong bits out of {record['bits']:,}, a BER of "
            f"{error_rate(record['errors'], record['bits'])}."
        )
    return (
        f"{wrong_bits:,} wrong bits out of {n_bits:,}. With few errors, expect the "
        "measured BER to scatter around theory."
    )


def _pick():
    """Offer the modulation beside the constellation. Same setting as the sidebar."""
    st.session_state["pick"] = st.session_state["active"]
    st.selectbox(
        "Modulation", [str(s) for s in Modulation], key="pick", width=130,
        label_visibility="collapsed", on_change=_set_scheme, args=("pick",),
    )  # fmt: skip


def _auto_switch():
    """Turn Auto on, or keep the scheme in use. Same setting as the sidebar."""
    st.session_state["auto"] = automatic()
    st.toggle("Auto", key="auto", on_change=_set_scheme, args=("auto",))


def _set_scheme(source: str) -> None:
    chosen = st.session_state[source]
    if source == "auto":
        chosen = "Auto" if chosen else st.session_state["active"]
    st.session_state["scheme"] = chosen
    st.session_state["scheme_changed"] = True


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
    compare = f"SNR {burst_db:.1f} dB {{}} {limits[scheme]:.1f} dB.<br>"
    if not automatic():
        meets = (
            compare.format("≥") + f"{scheme} meets {goal}."
            if scheme in usable
            else compare.format("&lt;") + f"{scheme} misses {goal}."
        )
        auto = next_scheme(
            Modulation.BPSK, burst_db, AdaptiveConfig(target_ber=target_ber())
        )
        return meets + ("" if auto == scheme else f" Auto would start with {auto}.")
    if not usable:
        return (
            compare.format("&lt;")
            + f"No scheme reaches {goal}. BPSK is the safest choice."
        )
    if usable[-1] != scheme:
        up = limits[usable[-1]] + HYSTERESIS_DB
        return (
            f"{usable[-1]} would also meet {goal}. Auto steps up to it only at "
            f"{up:.1f} dB, to avoid rapid switching."
        )
    return compare.format("≥") + f"The fastest scheme that meets {goal}."


def _ber_curves(link):
    grid = tuple(
        float(x) for x in range(0, 31 if link.channel == "Rayleigh" else 19, 2)
    )
    curves = compare(link.channel, grid, StopRule(100, 200_000), link.seed)
    here = float(theory.ber(link.scheme, link.channel, link.esn0_db))
    plot(
        ber_fig(list(curves.values()), target_ber=target_ber(), height=430,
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
    plot(history_fig(trace, 380), "cc-history")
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
