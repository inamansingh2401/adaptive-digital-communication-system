# Adaptive Digital Communication System

**A radio link that changes its modulation to suit the channel, simulated from bits to bits.**

**[Open the live dashboard](https://adaptivedigitalcommunicationsystem.streamlit.app)**. It runs in the browser, with nothing to install. If it is asleep, press the button on the page and it starts again.

Random bits are modulated with BPSK, QPSK or 16-QAM, sent through noise or fading, and recovered. A controller measures the channel and picks the fastest scheme that still meets a target bit error rate. Its switching points come from exact theory, not from tuning.

![Control Center](docs/images/dashboard_control_center.png)

- **Real simulation.** Every number and graph comes from the simulator, including live mode, which simulates a new burst every 1.5 seconds.
- **Checked against theory.** The theoretical error rate fell inside the 95% confidence interval for 91 of 93 simulated points.
- **Measured gain.** With SNR sweeping from 8 to 24 dB, the adaptive link delivers 2.70 Mbit/s within the target. The best fixed scheme that also meets it gives 1.91.

## The dashboard

| Section | What it shows |
|---|---|
| Control Center | Modulation in use and why, SNR, BER, throughput, efficiency, the whole link, decision history |
| Signal Lab | Bits to symbols, waveform, carrier and power spectrum |
| Channel Analyzer | Noise, fading and the received spectrum |
| Receiver Analysis | Matched filter, eye diagram, constellation, sent and recovered bits |
| Performance Analytics | Simulated and theoretical error rates, and goodput, for all schemes |
| Adaptive Intelligence | Every switching decision with its reason, and adaptive against fixed schemes |
| Experiment Studio | Your own sweeps, kept side by side, with CSV export and the Python to repeat them |

![Adaptive Intelligence](docs/images/dashboard_adaptive.png)

## Run it

You need Python 3.11 or newer.

```bash
git clone https://github.com/inamansingh2401/adaptive-digital-communication-system.git
cd adaptive-digital-communication-system
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app/main.py
```

`requirements.txt` holds the exact versions that the tests run with.

To put it online with [Streamlit Community Cloud](https://share.streamlit.io), choose this repository, the `main` branch and `app/main.py` as the main file. It needs no secrets or other settings.

To run the tests:

```bash
pip install -r requirements.txt -e ".[app,dev]"
pytest
```

To use the simulator without the dashboard:

```python
from adcs.config import AdaptiveConfig
from adcs.simulation import run_adaptive, summarise, sweep_ber

curve = sweep_ber("16-QAM", "AWGN", [10, 12, 14])
print(curve.ber, curve.theory_ber)

print(summarise(run_adaptive(AdaptiveConfig(low_db=8, high_db=24))))
```

## What it does

| Part | Included |
|---|---|
| Modulation | BPSK, QPSK, 16-QAM, Gray coded, equal average power |
| Pulse shaping | Root raised cosine with a matched filter at the receiver |
| Channel | AWGN and flat Rayleigh fading that moves within each block, adjustable SNR |
| Receiver | Matched filter, one-tap equaliser, nearest-point decisions, optional pilot-based channel estimation |
| Metrics | BER, SER, goodput (error-free throughput), spectral efficiency, EVM, confidence intervals |
| Plots | Waveforms, constellation, eye diagram, power spectrum, BER against SNR |
| Adaptation | Thresholds computed from a target BER, with hysteresis and BER feedback |

## Results

### Simulation agrees with theory

![BER in AWGN](docs/images/ber_awgn.png)

Lines are exact formulas and dots are simulated. Open triangles had no errors and mark an upper bound. Across both channels and all three schemes, the theoretical value fell inside the 95% confidence interval for 91 of 93 points.

Rayleigh fading is far harsher. At a BER of 10⁻³, BPSK needs 24.0 dB on average instead of 6.8 dB.

![BER in Rayleigh fading](docs/images/ber_rayleigh.png)

### Adaptive modulation

SNR rises from 8 to 24 dB and falls again over 400 blocks. The target BER is 10⁻³.

![Adaptive run](docs/images/adaptive_ramp.png)

| System | Average BER | Goodput (Mbit/s) | Blocks within target |
|---|---|---|---|
| **Adaptive** | 7.7 × 10⁻⁵ | **2.70** | 99.5% |
| BPSK | 1.5 × 10⁻⁵ | 1.00 | 100.0% |
| QPSK | 4.0 × 10⁻⁴ | 1.91 | 88.5% |
| 16-QAM | 1.8 × 10⁻² | 2.30 | 46.5% |

Goodput counts only 128-bit packets that arrive without an error. Two of the 400 adaptive blocks missed the target slightly, because the controller reacts one block late.

Rayleigh fading varies a lot from run to run, so these are averages over 20 seeds of 3,000 blocks each, at 20 dB average SNR:

| System | Average BER (range) | Runs within target | Goodput (Mbit/s) | Blocks within target |
|---|---|---|---|---|
| **Adaptive** | 8.9 × 10⁻⁴ (3.6 × 10⁻⁴ to 1.4 × 10⁻³) | 12 of 20 | **3.05** | 92.0% |
| BPSK | 2.2 × 10⁻³ (7.7 × 10⁻⁴ to 3.7 × 10⁻³) | 1 of 20 | 0.97 | 95.4% |
| QPSK | 4.5 × 10⁻³ (2.1 × 10⁻³ to 6.6 × 10⁻³) | 0 of 20 | 1.88 | 91.3% |
| 16-QAM | 1.7 × 10⁻² (1.2 × 10⁻² to 2.5 × 10⁻²) | 0 of 20 | 2.97 | 64.6% |

Only the adaptive system meets the target on average. It beat 16-QAM on goodput in every run, but only by 2.9% on average (1.2% to 7.7%). The misses come from deep fades, where even BPSK fails.

With 32 pilot symbols per block instead of perfect channel knowledge, adaptive goodput averages 2.91 Mbit/s, its BER is 9.5 × 10⁻⁴, and 11 of 20 runs meet the target.

Run `python scripts/generate_figures.py` to reproduce these graphs and tables.

## How thresholds are chosen

BER falls steadily as SNR rises, so "BER is at most the target" means the same as "SNR is at least some threshold". The program finds that threshold by inverting the exact BER formula. None are typed in.

| Scheme | Minimum Es/N0 for BER 10⁻³ | Step up at |
|---|---|---|
| BPSK | 6.79 dB | fallback |
| QPSK | 9.80 dB | 10.80 dB |
| 16-QAM | 16.54 dB | 17.54 dB |

The 1 dB gap is hysteresis. It prevents rapid switching when the SNR hovers near a threshold. The full derivation is in [docs/mathematics.md](docs/mathematics.md).

## Limits

- **No error-correcting code.** Real systems code their data, which moves every threshold and narrows the gap to 16-QAM.
- **Perfect synchronisation.** Timing, carrier frequency and phase are assumed known.
- **Small gain over 16-QAM in Rayleigh fading.** At 20 dB the main benefit is a BER about 20 times lower, not speed.
- **Flat fading only.** There is no multipath echo between symbols, so no frequency-selective channel or OFDM.
- **Feedback is free and error-free,** with a delay of one block.
- **The BER feedback compares against the sent bits.** A real receiver would infer errors from known symbols or a checksum.
- **Hysteresis can hold a slower scheme.** Within 1 dB above a threshold, the system may stay on the slower one.
- **The feedback settings** (20-block window, 1 dB step) are design choices. They were not optimised.

## Documentation

- [Architecture](docs/architecture.md): modules, data flow and how they communicate
- [Mathematics](docs/mathematics.md): every equation used, with derivations
- [Project report](docs/report.md)

## License

[MIT](LICENSE). The Archivo font in `app/static` keeps its own licence, the [SIL Open Font License](app/static/archivo-LICENSE.txt).
