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
.stApp {
  --violet: #7655a6; --deep: #542b83; --tint: #f7f3fc; --pearl: #eae7e2;
  --line: #e2d8ef; --quiet: #625c6b; --ink: #17151b;
  --lift: 0 1px 2px rgb(84 43 131 / 5%), 0 8px 24px rgb(84 43 131 / 9%);
}
[data-testid="stMain"] {
  background:
    url("app/static/waves.svg") no-repeat right top / 52rem auto,
    linear-gradient(120deg, #fff 45%, var(--tint));
}
[data-testid="stHeader"] { background: none; }
/* Streamlit Community Cloud adds "Fork" and a GitHub icon for visitors. Hide both.
   Only the owner has an edit button, and keeps the rest of the toolbar. */
[data-testid="stToolbarActionButton"]:has([aria-label="source"]),
[data-testid="stToolbarActions"]:not(:has([aria-label="edit"])) { display: none; }
[data-testid="stMainBlockContainer"] {
  padding: 2.4rem clamp(1rem, 3vw, 3rem) 3rem; max-width: 104rem;
}
h1 { letter-spacing: -0.02em; }
.title {
  display: flex; flex-direction: column; gap: 0.15rem; padding-left: 1.1rem;
  border-left: 0.5rem solid var(--violet); border-radius: 0.2rem; color: var(--ink);
}
.title h1 {
  margin: 0; padding: 0; font-size: 1.95rem; line-height: 1.2; font-weight: 650;
}
.title span { color: var(--quiet); }
.title span.topics {
  text-transform: uppercase; letter-spacing: 0.16em; font-size: 0.8125rem;
}
.state {
  display: inline-flex; align-items: center; gap: 0.6rem; padding: 0.5rem 1.1rem;
  border: 1px solid var(--line); border-radius: 2rem; background: #fff;
  box-shadow: var(--lift); color: var(--deep); font-weight: 500; white-space: nowrap;
}
.state::before {
  content: ""; width: 0.75rem; height: 0.75rem; border-radius: 50%;
  background: var(--violet);
}
.state.still::before { background: none; box-shadow: inset 0 0 0 2px #9b80c4; }

[data-testid="stSidebar"] { border-right: 1px solid var(--line); }
[data-testid="stSidebarContent"] {
  background: url("app/static/horizon.svg") no-repeat center bottom / 100% auto local;
  scrollbar-gutter: auto;
}
[data-testid="stSidebarUserContent"] { padding-bottom: 15rem; }
[data-testid="stSidebar"] [data-testid="stButtonGroup"] button { padding: 0 0.5rem; }
[data-testid="stSidebarNavLink"] { padding-block: 0.4rem; }
[data-testid="stSidebarNavLink"][aria-current="page"] {
  background: linear-gradient(100deg, var(--deep), var(--violet));
  box-shadow: var(--lift);
}
[data-testid="stSidebarNavLink"][aria-current="page"] * {
  color: #fff; font-weight: 600;
}
[data-testid="stBaseButton-primaryFormSubmit"] {
  background: linear-gradient(#8062af, var(--violet)); border-color: var(--violet);
}
[data-testid="stBaseButton-primaryFormSubmit"],
[data-testid="stBaseButton-primaryFormSubmit"]:hover { color: #fff; }

[data-testid="stMetric"], [data-testid="stForm"], [class*="st-key-card-"] {
  background: #fff; border: 1px solid var(--line); border-radius: 0.75rem;
  box-shadow: var(--lift);
}
[data-testid="stMetricValue"] {
  font-variant-numeric: tabular-nums; height: 2.6rem; line-height: 2.6rem;
}
[data-testid="stMetricLabel"] { color: var(--quiet); }
[data-testid="stMetricDelta"] {
  color: var(--quiet); background: none; padding: 0;
  height: 1.4rem; line-height: 1.4rem;
}
[class*="st-key-lead"] [data-testid="stMetricValue"] { color: var(--violet); }

/* Four in a row where the numbers fit, otherwise two, otherwise one. */
.st-key-kpis { container-type: inline-size; }
.st-key-kpis [data-testid="stHorizontalBlock"] {
  display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
}
.st-key-kpis [data-testid="stColumn"] { width: auto; min-width: 0; }
@container (max-width: 60rem) {
  .st-key-kpis [data-testid="stHorizontalBlock"] {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}
@container (max-width: 30rem) {
  .st-key-kpis [data-testid="stHorizontalBlock"] { grid-template-columns: 1fr; }
}
/* Two panels side by side, or one above the other where they would be cramped. */
[class*="st-key-pair-"] > * > [data-testid="stHorizontalBlock"] { flex-wrap: wrap; }
[class*="st-key-pair-"] > * > * > [data-testid="stColumn"] {
  min-width: min(100%, 21rem);
}
.st-key-pair-middle > * > * > [data-testid="stColumn"]:first-child {
  min-width: min(100%, 36rem);
}
[class*="st-key-kpi-"] [data-testid="stMetric"] {
  position: relative; overflow: hidden; padding: 1.1rem 0.5rem 1rem 5.2rem;
}
[class*="st-key-kpi-"] [data-testid="stMetric"] > div { padding: 0; }
[class*="st-key-kpi-"] [data-testid="stMetric"]::before {
  position: absolute; left: 1rem; top: 1.2rem; width: 3.2rem; height: 3.2rem;
  display: grid; place-items: center; border-radius: 0.6rem; background: #ece3f8;
  color: var(--deep); font: 400 1.9rem/1 "Material Symbols Rounded";
  font-feature-settings: "liga";
}
.st-key-kpi-modulation [data-testid="stMetric"]::before { content: "memory"; }
.st-key-kpi-snr [data-testid="stMetric"]::before { content: "signal_cellular_alt"; }
.st-key-kpi-ber [data-testid="stMetric"]::before { content: "target"; }
.st-key-kpi-throughput [data-testid="stMetric"]::before { content: "stacks"; }
[class*="st-key-kpi-"] [data-testid="stMetric"]::after {
  content: ""; position: absolute; right: 0; bottom: 0; width: 2.1rem; height: 2.1rem;
  background: linear-gradient(135deg, transparent 50%, #e2d3f5 50%);
}
[class*="st-key-kpi-"] [data-testid="stMetricLabel"] { color: var(--ink); }
[class*="st-key-kpi-"] [data-testid="stMetricValue"] {
  color: var(--deep); font-size: 1.65rem; height: 2.2rem; line-height: 2.2rem;
}

[class*="st-key-card-"] { padding: 0 1.1rem 1rem; overflow: hidden; gap: 0.6rem; }
[class*="st-key-head-"] {
  margin: 0 -1.1rem; padding: 0.55rem 1.1rem; min-height: 3.6rem; flex-wrap: wrap;
  width: calc(100% + 2.2rem); max-width: none;
  background:
    linear-gradient(125deg, transparent calc(100% - 8rem),
      #e9dff6 0 calc(100% - 5.5rem), transparent 0 calc(100% - 5rem), #e9dff6 0),
    linear-gradient(#fbf8fe, #f0e8fa);
  border-bottom: 1px solid var(--line);
}
/* A control that does not fit beside the title goes below it. */
[class*="st-key-head-"] > :first-child { flex: 1 0 max-content; width: auto; }
.card-title {
  display: flex; align-items: center; gap: 0.8rem; color: var(--ink);
  font-size: 1.15rem; font-weight: 600; white-space: nowrap;
}
.card-title i {
  color: var(--deep); font: 400 1.6rem/1 "Material Symbols Rounded";
  font-feature-settings: "liga";
}
.st-key-pick div:has(> [role="combobox"]), .st-key-pick [role="group"] {
  background: #fff; border-radius: 2rem;
}

.status { color: var(--ink); }
.status p { margin: 0; color: var(--quiet); font-size: 0.875rem; line-height: 1.45; }
.status .now { display: grid; grid-template-columns: auto 1fr; }
.status .now > div { display: flex; flex-direction: column; gap: 0.5rem; }
.status .now > div + div {
  margin-left: 1rem; padding-left: 1rem; border-left: 1px solid var(--line);
}
.status .now span { font-size: 0.9375rem; }
.status .now strong {
  padding: 0.55rem 1.3rem; border-radius: 2rem; color: #fff; text-align: center;
  background: linear-gradient(100deg, var(--deep), var(--violet));
  font-size: 1.2rem; font-weight: 600;
}
.status .now p {
  padding: 0.55rem 0.8rem; border-left: 4px solid var(--violet);
  border-radius: 0.4rem; background: #f0e8fa; color: var(--ink); font-size: 0.9375rem;
}
.status .scale { padding: 2.6rem 0 0; }
.status .bar { position: relative; height: 1.7rem; }
.status .zone {
  position: absolute; inset-block: 0; border-right: 3px solid #fff;
  background: #ddd2ec;
}
.status .zone:first-child { background: var(--pearl); }
.status .zone.on { background: linear-gradient(#8a6db6, var(--violet)); }
.status .zone b {
  position: absolute; top: calc(100% + 0.35rem); left: -3rem; right: -3rem;
  text-align: center; white-space: nowrap;
  color: var(--quiet); font-size: 0.875rem; font-weight: 500;
}
.status .zone.on b { color: var(--deep); font-weight: 650; }
.status .bar u {
  position: absolute; inset-block: 0; border-left: 2px dotted var(--ink);
}
.status .mark {
  position: absolute; top: -0.6rem; bottom: -0.2rem; width: 2px; margin-left: -1px;
  background: var(--ink);
}
.status .mark b {
  position: absolute; bottom: 100%; left: 50%; transform: translateX(-50%);
  padding: 0.1rem 0.5rem; border-radius: 0.3rem; white-space: nowrap;
  background: var(--ink); color: #fff; font-size: 0.875rem;
  font-variant-numeric: tabular-nums;
}
.status .ticks { position: relative; height: 1.7rem; margin-top: 1.8rem; }
.status .ticks i {
  position: absolute; transform: translateX(-50%); font-style: normal;
  font-size: 0.8125rem; color: var(--quiet); font-variant-numeric: tabular-nums;
}

.chain { display: flex; gap: 1.5rem; padding: 0.8rem 0 0.2rem; color: var(--ink); }
.chain figure {
  position: relative; flex: 1 1 0; min-width: 0; margin: 0; padding: 1rem 0.4rem;
  display: flex; flex-direction: column; align-items: center; gap: 0.15rem;
  border: 1px solid var(--line); border-radius: 0.7rem; background: #fff;
  box-shadow: var(--lift); text-align: center; line-height: 1.3;
}
.chain figure.channel {
  background: linear-gradient(#efe4fc, #dfccf6); border-color: #c5a9e8;
}
.chain figure + figure::before {
  content: "arrow_forward"; position: absolute; right: 100%; top: 50%; width: 1.5rem;
  margin-top: -0.6rem; color: var(--deep);
  font: 600 1.2rem/1 "Material Symbols Rounded"; font-feature-settings: "liga";
  text-align: center;
}
.chain img { width: 100%; max-width: 9rem; height: auto; margin-bottom: 0.4rem; }
.chain b { font-size: 0.9375rem; font-weight: 600; }
.chain span { color: var(--quiet); font-size: 0.8125rem; }

@media (max-width: 50rem) {
  .status .zone b { font-size: 0.75rem; }
  .chain { flex-direction: column; }
  .chain figure + figure::before {
    right: 50%; top: -1.35rem; margin: 0 -0.75rem 0 0; rotate: 90deg;
  }
}
</style>
"""


def apply_style() -> None:
    """Add what the theme file cannot express."""
    st.html(_CSS)


def card(title: str, key: str, icon: str, control=None):
    """Open a raised panel. ``control`` draws a widget at the right of its title."""
    panel = st.container(key=f"card-{key}", height="stretch")
    head = panel.container(
        key=f"head-{key}", horizontal=True, vertical_alignment="center"
    )
    with head:
        st.html(f"<div class='card-title'><i>{icon}</i>{title}</div>", width="stretch")
        if control:
            control()
    return panel


def page_title(title: str, detail: str, topics: bool = False) -> None:
    """Draw the title beside its violet bar."""
    kind = " class='topics'" if topics else ""
    st.html(f"<div class='title'><h1>{title}</h1><span{kind}>{detail}</span></div>")


def kpi(column, key: str, label: str, value: str, detail: str, tip: str) -> None:
    """Draw one of the main numbers with its icon."""
    with column.container(key=f"kpi-{key}"):
        st.metric(
            label, value, delta=detail, delta_color="off", delta_arrow="off",
            border=True, help=tip,
        )  # fmt: skip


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
