# Adaptive Digital Communication System

A digital communication simulator in Python. It sends random bits through a noisy or fading channel using BPSK, QPSK or 16-QAM, recovers them, and measures the errors. A controller picks the modulation for each block from the measured channel quality.

Every number and graph comes from the simulation, and the simulated error rates are tested against exact theory.

![Dashboard overview](docs/images/dashboard_overview.png)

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

To put it online with [Streamlit Community Cloud](https://share.streamlit.io), choose this repository, the `main` branch and `app/main.py` as the main file. It needs no secrets or other settings.

To run the tests:

```bash
pip install -e ".[app,dev]"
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

Lines are exact formulas and dots are simulated. Across both channels and all three schemes, the theoretical value fell inside the 95% confidence interval for 91 of 93 points.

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
- [Interview questions](docs/interview_questions.md): questions and answers based on this code
