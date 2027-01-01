"""Design a sweep, keep several side by side, and export the results."""

import pandas as pd
import streamlit as st
from runner import TARGETS, card, compare, plot

from adcs.config import DEFAULT_SEED, ChannelType, Modulation, StopRule
from adcs.validation import ConfigError
from adcs.visualization import experiment_fig
from sections.performance import EFFORTS, curve_table, snr_grid

KEPT = 4  # as many line styles as stay easy to tell apart


def render(_link):
    runs = st.session_state.setdefault("experiments", {})
    with st.form("studio-form"):
        cols = st.columns([2, 2, 3], vertical_alignment="bottom")
        name = cols[0].text_input("Name", placeholder="Optional", max_chars=40)
        channel = cols[1].segmented_control(
            "Channel model", [str(c) for c in ChannelType], default="Rayleigh",
            required=True,
        )  # fmt: skip
        schemes = cols[2].pills(
            "Schemes", [str(s) for s in Modulation], selection_mode="multi",
            default=["QPSK", "16-QAM"],
        )  # fmt: skip
        cols = st.columns(4, vertical_alignment="bottom")
        low, high = cols[0].slider("SNR range, Es/N0 (dB)", -5, 40, (0, 24))
        step = cols[1].selectbox("Step (dB)", [1, 2, 3, 5], index=2)
        effort = cols[2].select_slider(
            "Bits per point, at most", list(EFFORTS), value="200k"
        )
        errors = cols[3].select_slider(
            "Stop a point after this many errors", [50, 100, 200, 500], value=100,
            help="100 errors give a relative standard error near 10%.",
        )  # fmt: skip
        cols = st.columns(4, vertical_alignment="bottom")
        seed = cols[0].number_input("Seed", 0, 2**32 - 1, DEFAULT_SEED)
        target = cols[1].select_slider("Goal BER", list(TARGETS), value="10⁻³")
        go = cols[3].form_submit_button(
            "Run experiment", type="primary", width="stretch"
        )
    if go:
        if not schemes:
            raise ConfigError("select at least one scheme")
        settings = (channel, snr_grid(low, high, step),
                    StopRule(errors, EFFORTS[effort]), int(seed))  # fmt: skip
        compare(*settings)  # fill the cache first, so a failure is not kept
        st.session_state["made"] = st.session_state.get("made", 0) + 1
        name = name.strip() or f"Experiment {st.session_state['made']}"
        runs.pop(name, None)
        runs[name] = {"settings": settings, "schemes": schemes, "target": target}
        while len(runs) > KEPT:
            runs.pop(next(iter(runs)))
    if not runs:
        st.info(
            "Choose the settings and run. Run again with another channel or seed to "
            f"compare. The last {KEPT} experiments stay here until you close the page."
        )
        return
    _results(runs)


def _results(runs):
    chosen = st.pills(
        "Experiments shown", list(runs), selection_mode="multi", default=list(runs)
    )
    if not chosen:
        st.info("Select at least one experiment.")
        return
    curves = {
        name: [
            c for s, c in compare(*runs[name]["settings"]).items()
            if s in runs[name]["schemes"]
        ]
        for name in chosen
    }  # fmt: skip
    with card("Bit error rate vs SNR", "ber", "bar_chart"):
        plot(experiment_fig(curves), "studio-ber")
        st.caption(
            "Every dot is simulated. Colour and marker show the scheme, line style the "
            "experiment. Open triangles had no errors and mark an upper bound."
        )

    with card("Lowest SNR that meets the goal", "goal", "target"):
        st.dataframe(
            [_summary(name, runs[name], curves[name]) for name in chosen],
            hide_index=True,
        )
        st.caption(
            "Read from the simulated points, so it is only as fine as the SNR step. A "
            "point counts when the upper end of its 95% interval is within the goal."
        )

    parts = []
    for name in chosen:
        table = curve_table(curves[name])
        table.insert(0, "Experiment", name)
        table["Seed"] = runs[name]["settings"][3]
        parts.append(table)
    left, right = st.columns([1, 3], vertical_alignment="center")
    left.download_button(
        "Download as CSV", _csv(parts), "experiments.csv", "text/csv", width="stretch"
    )
    if right.button("Clear experiments"):
        runs.clear()
        st.rerun()
    with st.expander("Repeat an experiment in Python"):
        name = chosen[-1]
        channel, grid, stop, seed = runs[name]["settings"]
        st.markdown(f"This gives the same numbers as **{name}**.")
        st.code(
            "from adcs.config import StopRule\n"
            "from adcs.simulation import compare\n\n"
            f'curves = compare("{channel}", {list(grid)},\n'
            f"                 StopRule({stop.min_errors}, {stop.max_bits}), "
            f"seed={seed})\n"
            f"for scheme in {runs[name]['schemes']}:\n"
            "    print(scheme, curves[scheme].ber)"
        )


def _csv(tables) -> bytes:
    # Mark the encoding, so that spreadsheets read names with accents correctly.
    return pd.concat(tables).to_csv(index=False).encode("utf-8-sig")


def _summary(name, run, curves) -> dict:
    channel, grid, _, seed = run["settings"]
    goal = TARGETS[run["target"]]
    row = {
        "Experiment": name, "Channel": channel, "Seed": seed,
        "Bits simulated": f"{sum(int(c.n_bits.sum()) for c in curves):,}",
        "Goal BER": run["target"],
    }  # fmt: skip
    for curve in curves:
        good = curve.ci_high <= goal
        row[f"{curve.scheme} (dB)"] = (
            f"{grid[int(good.argmax())]:g}" if good.any() else "not reached"
        )
    return row
