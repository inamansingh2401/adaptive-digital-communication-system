"""Regenerate every graph used in the README and the report.

Run from the repository root: python scripts/generate_figures.py
Needs the dev extras, and Chrome or Chromium for the image export.
"""

from pathlib import Path

from adcs import simulation as sim
from adcs import visualization as viz
from adcs.config import AdaptiveConfig, LinkConfig, Modulation, StopRule

OUT = Path(__file__).parents[1] / "docs" / "images"
STOP = StopRule(min_errors=400, max_bits=5_000_000)


def save(figure, name: str, width: int = 1000) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    figure.write_image(OUT / f"{name}.png", width=width, scale=1.5)
    print("wrote", name)


def main() -> None:
    awgn = list(sim.compare("AWGN", range(0, 19), STOP).values())
    fading = list(sim.compare("Rayleigh", range(0, 36, 3), STOP).values())
    save(viz.ber_fig(awgn, target_ber=1e-3), "ber_awgn")
    save(viz.ber_fig(fading, target_ber=1e-3), "ber_rayleigh")
    save(viz.throughput_fig(awgn, 1e6, 1e-3), "throughput")
    for channel, curves in (("AWGN", awgn), ("Rayleigh", fading)):
        for c in curves:
            used = c.n_errors >= 400
            gap = abs(c.ber[used] / c.theory_ber[used] - 1).max()
            print(f"{channel} {c.scheme}: largest gap to theory {100 * gap:.1f}%")

    link = LinkConfig("16-QAM", "AWGN", 20, 4000)
    result = sim.simulate_waveform(link)
    save(viz.eye_fig(result, 250), "eye_16qam")
    save(viz.constellation_fig(result), "constellation_16qam", 640)
    save(viz.psd_fig(result), "psd")

    runs = {
        "ramp": AdaptiveConfig(low_db=8, high_db=24, n_blocks=400),
        "rayleigh": AdaptiveConfig(
            channel="Rayleigh", profile="Constant", low_db=20, high_db=20,
            n_blocks=3000,
        ),
        "rayleigh, pilots": AdaptiveConfig(
            channel="Rayleigh", profile="Constant", low_db=20, high_db=20,
            n_blocks=3000, estimator="Pilot symbols",
        ),
    }  # fmt: skip
    for name, config in runs.items():
        traces = {"Adaptive": sim.run_adaptive(config)}
        traces |= {str(s): sim.run_fixed(config, s) for s in Modulation}
        totals = {k: sim.summarise(t) for k, t in traces.items()}
        print(f"\n{name}")
        for k, s in totals.items():
            print(
                f"{k:9s} BER {s.ber:.2e}  throughput {s.throughput_bps / 1e6:.2f}  "
                f"goodput {s.goodput_bps / 1e6:.2f} Mbit/s  "
                f"within target {100 * s.target_met_fraction:.0f}%  "
                f"switches {s.n_switches}"
            )
        if name == "ramp":
            save(viz.adaptive_fig(traces["Adaptive"]), "adaptive_ramp")
            save(
                viz.comparison_fig(
                    list(totals), [s.goodput_bps / 1e6 for s in totals.values()],
                    [s.ber for s in totals.values()], config.target_ber,
                ), "comparison",
            )  # fmt: skip


if __name__ == "__main__":
    main()
