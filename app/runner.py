"""Cached calls into the simulator, and small display helpers.

Every cache key is a frozen settings object (or plain numbers), so the same
settings always show the same result without running again.
"""

from __future__ import annotations

from dataclasses import replace

import streamlit as st

from adcs import simulation
from adcs.adaptive import next_scheme
from adcs.config import AdaptiveConfig, LinkConfig, Modulation, StopRule
from adcs.metrics import wilson_interval

TARGETS = {"10⁻²": 1e-2, "10⁻³": 1e-3, "10⁻⁴": 1e-4, "10⁻⁵": 1e-5}


def target_ber() -> float:
    """Return the target BER chosen in the sidebar."""
    return TARGETS[st.session_state.get("target", "10⁻³")]


@st.cache_data(max_entries=20, show_spinner=False)
def waveform(link: LinkConfig):
    return simulation.simulate_waveform(link)


@st.cache_data(max_entries=20, show_spinner=False)
def symbols(link: LinkConfig):
    return simulation.simulate_symbols(link)


@st.cache_data(max_entries=20, show_spinner="Simulating BER curves…")
def compare(channel: str, esn0_db: tuple[float, ...], stop: StopRule, seed: int):
    return simulation.compare(channel, esn0_db, stop, seed)


@st.cache_data(max_entries=20, show_spinner="Running the adaptive link…")
def adaptive(config: AdaptiveConfig):
    return simulation.run_adaptive(config)


@st.cache_data(max_entries=40, show_spinner="Running the fixed schemes…")
def fixed(config: AdaptiveConfig, scheme: Modulation):
    return simulation.run_fixed(config, scheme)


_CSS = """
<style>
.stApp { --line: #353432; --gold: #d0a52c; --quiet: #aba9a3; --ink: #f0eee7; }
[data-testid="stMainBlockContainer"] { padding-top: 3.2rem; max-width: 100rem; }
[data-testid="stSidebar"] { border-right: 1px solid var(--line); }
[data-testid="stForm"] { border-width: 1px 0; border-radius: 0; padding: 1.2rem 0; }
h1 { letter-spacing: -0.015em; }
[data-testid="stMetric"] {
  background: none; border: 0; padding: 0; margin: 0.4rem 0;
}
[data-testid="stMetric"] > div { padding: 0; }
[data-testid="stMetricValue"] {
  font-variant-numeric: tabular-nums; height: 2.6rem; line-height: 2.6rem;
}
[data-testid="stMetricLabel"] { color: var(--quiet); }
[data-testid="stMetricDelta"] {
  color: var(--quiet); background: none; padding: 0;
  height: 1.4rem; line-height: 1.4rem;
}
[class*="st-key-lead"] [data-testid="stMetricValue"] { color: var(--gold); }
[data-testid="stSidebar"] [data-testid="stButtonGroup"] button { padding: 0 0.5rem; }
[data-testid="stSidebarNavLink"][aria-current="page"] {
  background: none;
}
[data-testid="stSidebarNavLink"][aria-current="page"] * { color: var(--gold); }
[data-testid="stBaseButton-primaryFormSubmit"],
[data-testid="stBaseButton-primaryFormSubmit"]:hover { color: #171717; }

.status {
  display: flex; flex-wrap: wrap; gap: 0 3rem; margin: 0.5rem 0 1rem;
  color: var(--ink);
}
.status p { margin: 0; color: var(--quiet); font-size: 0.875rem; line-height: 1.45; }
.status .now { flex: 1 1 15rem; }
.status .now span { color: var(--quiet); font-size: 0.875rem; }
.status .now strong {
  display: block; color: var(--gold); font-size: 3.6rem; line-height: 1.12;
  font-weight: 650; letter-spacing: -0.03em;
}
.status .scale { flex: 4 1 30rem; padding: 2rem 0 0; }
.status .bar { position: relative; height: 1.9rem; }
.status .zone {
  position: absolute; inset-block: 0; border-right: 3px solid #171717;
  background: #3a3937;
}
.status .zone:first-child { background: #242322; }
.status .zone.on { background: var(--gold); }
.status .zone b {
  position: absolute; top: calc(100% + 0.35rem); left: 0; right: 0; overflow: hidden;
  text-align: center; white-space: nowrap; text-overflow: ellipsis;
  color: var(--quiet); font-size: 0.875rem; font-weight: 500;
}
.status .zone.on b { color: var(--ink); font-weight: 650; }
.status .bar u {
  position: absolute; inset-block: 0; border-left: 2px dotted var(--ink);
}
.status .mark {
  position: absolute; top: -0.6rem; bottom: -0.2rem; width: 2px; margin-left: -1px;
  background: var(--ink);
}
.status .mark b {
  position: absolute; bottom: 100%; left: 50%; transform: translateX(-50%);
  padding: 0.1rem 0.5rem; border-radius: 0.2rem; white-space: nowrap;
  background: var(--ink); color: #171717; font-size: 0.875rem;
  font-variant-numeric: tabular-nums;
}
.status .ticks { position: relative; height: 1.7rem; margin-top: 1.8rem; }
.status .ticks i {
  position: absolute; transform: translateX(-50%); font-style: normal;
  font-size: 0.8125rem; color: var(--quiet); font-variant-numeric: tabular-nums;
}

.chain { display: flex; flex-wrap: wrap; gap: 1.5rem 2.6rem; color: var(--ink); }
.chain section {
  position: relative; min-width: 0;
}
.chain section + section::before {
  content: ""; position: absolute; left: -1.8rem; top: 50%; width: 0.6rem;
  height: 0.6rem; border: solid var(--quiet); border-width: 2px 2px 0 0;
  transform: rotate(45deg);
}
.chain header {
  display: flex; flex-direction: column; padding: 0 0 0.6rem;
  border-bottom: 1px solid var(--line);
}
.chain header span, .chain figcaption { color: var(--quiet); font-size: 0.875rem; }
.chain header span { font-variant-numeric: tabular-nums; }
.chain section > div { display: flex; }
.chain figure { flex: 1 1 0; min-width: 0; margin: 0; padding: 0.7rem 0.6rem; }
.chain figure img { display: block; width: 100%; height: auto; }
.chain figcaption { text-align: center; }

@media (max-width: 50rem) {
  .status .zone b { font-size: 0.75rem; }
  .chain section { flex-basis: 100% !important; }
  .chain figure img { max-height: 7rem; }
  .chain section + section::before { left: 50%; top: -1.25rem; rotate: 90deg; }
}
</style>
"""


def apply_style() -> None:
    """Add what the theme file cannot express."""
    st.html(_CSS)


def lead_metric(column, label: str, value: str, **options) -> None:
    """Draw the most important number of a section in the accent colour."""
    with column.container(key=f"lead-{label.lower().replace(' ', '-')}"):
        st.metric(label, value, border=True, **options)


def plot(figure, key: str) -> None:
    """Draw a figure with the colours it was built with."""
    st.plotly_chart(
        figure, key=key, theme=None, config={"displaylogo": False}, width="stretch"
    )


def rate(bits_per_second: float) -> str:
    """Format a rate with a unit, such as 1.97 Mbit/s."""
    for size, unit in ((1e9, "Gbit/s"), (1e6, "Mbit/s"), (1e3, "kbit/s")):
        if bits_per_second >= size:
            return f"{bits_per_second / size:.2f} {unit}"
    return f"{bits_per_second:.0f} bit/s"


def error_rate(errors: int, total: int) -> str:
    """Format an error rate. Zero errors gives the 95% upper bound, not zero."""
    if errors:
        return sci(errors / total)
    return f"< {sci(wilson_interval(0, total)[1])}"


def percent(fraction: float) -> str:
    """Format a share with one decimal, so that 99.5% does not become 100%."""
    return f"{100 * fraction:.1f}%"


def sci(value: float, digits: int = 1) -> str:
    """Format a small number as 3.4 × 10⁻⁵, or as 0.12 when it is not small."""
    if value >= 0.01:
        return f"{value:.3f}"
    mantissa, exponent = f"{value:.{digits}e}".split("e")
    power = str(int(exponent)).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return f"{mantissa} × 10{power}"


def automatic() -> bool:
    """Whether the sidebar leaves the modulation to the controller."""
    return st.session_state.get("scheme", "Auto") == "Auto"


def resolve_scheme(link: LinkConfig) -> LinkConfig:
    """Let the switching rule pick the scheme for this burst.

    The scheme in use is remembered, because hysteresis depends on it.
    """
    current = st.session_state.get("active", Modulation.BPSK)
    chosen = next_scheme(
        Modulation(str(current)),
        simulation.burst_esn0_db(link),
        AdaptiveConfig(target_ber=target_ber()),
    )
    st.session_state["active"] = str(chosen)
    return replace(link, scheme=chosen)
