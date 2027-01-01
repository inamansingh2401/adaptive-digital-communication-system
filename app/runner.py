"""Cached calls into the simulator, and small display helpers.

Every cache key is a frozen settings object (or plain numbers), so the same
settings always show the same result without running again.
"""

from __future__ import annotations

import streamlit as st

from adcs import simulation
from adcs.config import AdaptiveConfig, LinkConfig, Modulation, StopRule
from adcs.metrics import wilson_interval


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
[data-testid="stMainBlockContainer"] { padding-top: 3rem; }
[data-testid="stMetric"] { background: #3a3a3e; border: 1px solid #4d4d52; }
[class*="st-key-lead"] [data-testid="stMetricValue"] { color: #f6b73c; }
[data-testid="stSidebarNavLink"][aria-current="page"] { background: #434348; }
[data-testid="stBaseButton-primaryFormSubmit"] {
  background: #f6b73c; border-color: #f6b73c; color: #232326;
}
[data-testid="stBaseButton-primaryFormSubmit"]:hover {
  background: #ffc957; border-color: #ffc957; color: #232326;
}
[data-testid="stPlotlyChart"] {
  border: 1px solid #4d4d52; border-radius: 0.6rem; overflow: hidden;
}
</style>
"""


def apply_style() -> None:
    """Add what the theme file cannot express."""
    st.html(_CSS)


def lead_metric(column, label: str, value: str) -> None:
    """Draw the most important number of a section in the accent colour."""
    with column.container(key=f"lead-{label.lower().replace(' ', '-')}"):
        st.metric(label, value, border=True)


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
