# Architecture

The signal processing is a plain Python package, `adcs`. The dashboard is a thin layer on top. The package never imports the dashboard, so every number on screen can be reproduced from a test or a script.

## Data flow

```mermaid
flowchart LR
    RNG[rng<br/>random bits] --> MOD[modulation<br/>bits to symbols]
    MOD --> PS[pulse_shaping<br/>symbols to waveform]
    PS --> CH[channel<br/>fading and noise]
    CH --> RX[receiver<br/>matched filter,<br/>equaliser]
    RX --> DEM[demodulation<br/>symbols to bits]
    DEM --> MET[metrics<br/>BER, SER, goodput]
    RNG -. sent bits .-> MET
    RX -- SNR estimate --> AD[adaptive<br/>controller]
    MET -- measured BER --> AD
    TH[theory<br/>exact BER] -- thresholds --> AD
    AD -- scheme for next block --> MOD
```

There are two paths through this chain:

- The **waveform path** runs everything. It feeds the waveform, eye and spectrum plots.
- The **symbol path** skips pulse shaping and filtering, using `y = h·s + n` directly. It gives the same error rates with 8 times fewer samples, so BER curves and adaptive runs use it.

## Layers

```mermaid
flowchart TB
    APP[app/ dashboard sections] --> RUN[app/runner.py<br/>cache]
    RUN --> SIM[simulation.py<br/>complete experiments]
    APP --> VIZ[visualization.py<br/>figures]
    SIM --> CHAIN[modulation, pulse_shaping, channel,<br/>receiver, demodulation]
    SIM --> CTRL[adaptive, theory, metrics]
    VIZ --> ANA[signal_analysis, theory]
    CHAIN --> BASE[config, validation, rng]
    CTRL --> BASE
```

Modules communicate only through function arguments and return values. The signal modules never call each other. `simulation.py` is the one place that connects them, so each can be built and tested alone.

## Modules

| Module | Takes | Returns |
|---|---|---|
| `rng.random_bits` | count, generator | bits |
| `modulation.modulate` | bits, scheme | complex symbols |
| `pulse_shaping.shape` | symbols, filter taps | complex waveform |
| `channel.awgn` | signal, noise variance | noisy signal |
| `channel.rayleigh_gains` | count, block length | complex gains |
| `channel.jakes_gains` | blocks, Doppler | gain over time, within and between blocks |
| `receiver.matched_filter_and_sample` | waveform, taps | one sample per symbol |
| `receiver.equalise` | symbols, gains | corrected symbols |
| `receiver.estimate_channel` | received pilots, pilots | gain and noise estimate |
| `demodulation.demodulate` | symbols, scheme | bits |
| `metrics` | sent and received bits | error counts, rates |
| `theory.ber`, `theory.ser` | scheme, channel, SNR | exact error rate |
| `theory.required_esn0_db` | scheme, channel, target BER | SNR threshold |
| `adaptive.AdaptiveController` | SNR estimate, measured errors | next scheme |
| `adaptive.decisions` | finished run | every switch and the level that caused it |
| `simulation` | settings object | result object |
| `visualization` | result object | Plotly figure |

`config.py` holds the settings and `results.py` the results. Both are frozen dataclasses, so they cannot change during a run and can be used as cache keys.

## Dashboard

`app/main.py` draws the navigation and the sidebar, then calls the `render` function of one module in `app/sections/`. `status.py` and `signal_chain.py` draw the Adaptive Modulation and Transmission Pipeline cards of the Control Center. The look is set in `.streamlit/config.toml` and in the style block of `runner.py`.

- **Auto** in the sidebar applies the controller's switching rule to the SNR of the current burst. It does not use BER feedback, which only the full runs in Adaptive Intelligence have.
- **Live mode** simulates burst n with the sidebar's seed plus n, so any live burst can be repeated.
- Controls that a section does not use are switched off there.

## Conventions

- Average symbol energy is 1 for every scheme.
- SNR always means Es/N0 in dB, per symbol, after the matched filter.
- Noise variance per complex sample is N0, split equally between I and Q.
- Pulses have unit energy, so the same N0 applies to waveform samples and to symbols.
- Names ending in `_db`, `_hz` and `_bps` carry those units.

## Random seeds

One master seed drives everything. Each use of randomness has its own stream, identified by a name and numbers such as the SNR and the block. This has three useful effects:

- The same settings always give the same result.
- All schemes meet the same noise samples and fades, which makes the comparison fair.
- A BER point does not change when the SNR grid around it changes.
- On a single link, changing the SNR keeps the same fade and noise pattern, so a better SNR never looks worse.

## Errors

Invalid inputs raise `ConfigError`, which names the field, the value and the allowed range. The dashboard shows the message in place of the result.
