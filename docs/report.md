# Project report

## Summary

This project simulates a digital radio link and adapts its modulation to the channel. The simulated error rates match exact theory in AWGN and Rayleigh fading. With SNR sweeping between 8 and 24 dB, the adaptive system delivered 2.70 Mbit/s of error-free packets at a symbol rate of 1 Msym/s, and every block was within the 10⁻³ BER target. The best fixed scheme that met the target on average, QPSK, delivered 1.91 Mbit/s.

## Problem

A fixed modulation is a compromise. 16-QAM carries 4 bits per symbol but needs a strong signal. BPSK survives a weak signal but carries 1 bit. Radio channels vary, so any fixed choice either wastes a good channel or fails on a bad one. Wi-Fi, LTE and 5G all adapt their modulation for this reason.

## Method

1. Random bits are mapped to Gray-coded symbols of equal average power.
2. A root raised cosine filter shapes them into a band-limited waveform.
3. The channel applies a complex gain and adds white Gaussian noise.
4. The receiver applies a matched filter, removes the gain and picks the nearest constellation point.
5. Comparing sent and received bits gives the error rates.
6. The controller uses the last block's SNR and errors to choose the next block's scheme.

[mathematics.md](mathematics.md) has the equations and [architecture.md](architecture.md) the code structure.

## Validation

| Check | Result |
|---|---|
| Theory inside the simulated 95% interval | 213 of 222 points (96%) |
| Noise and fading power against the set value | Within 1% over 10⁶ samples |
| Fading amplitude distribution | Passes a Kolmogorov–Smirnov test for Rayleigh |
| Waveform path against theory | Agrees at 4 and 8 samples per symbol |
| Spectrum against theory | Area within 2% of signal power, over 99% of power in band |
| Closed-form Rayleigh error rates | Match numerical integration to 1 part in 10⁶ |
| Thresholds | Inverting and re-evaluating returns the target BER |

These are automated tests, except the first row, which was a separate run.

## Results

### Error rate against SNR

![BER in AWGN](images/ber_awgn.png)

At a BER of 10⁻³ in AWGN, QPSK needs 3.0 dB more than BPSK, and 16-QAM needs 6.7 dB more than QPSK.

![BER in Rayleigh fading](images/ber_rayleigh.png)

Fading adds about 17 dB to the SNR needed by BPSK and QPSK at that BER, because occasional deep fades cause most of the errors.

### Throughput

![Throughput](images/throughput.png)

Raw throughput always favours 16-QAM, even at low SNR where nearly a third of its bits are wrong. This shows why throughput alone is the wrong goal, and why the controller has a BER target.

### Adaptive against fixed

![Adaptive against fixed](images/comparison.png)

In Rayleigh fading at 20 dB average SNR, the adaptive system had an average BER of 9.5 × 10⁻⁴ and a goodput of 2.81 Mbit/s. No fixed scheme met the target. Fixed 16-QAM came close on goodput, at 2.66 Mbit/s, but its BER was 22 times higher.

With pilot-based channel estimation the adaptive BER rose to 1.04 × 10⁻³, slightly over target. Estimation errors cause some wrong scheme choices and also disturb the equaliser.

### Eye diagram and spectrum

![16-QAM eye diagram](images/eye_16qam.png)

At 20 dB, 16-QAM shows three open eyes per axis, between its four levels.

![Spectrum](images/psd.png)

The measured spectrum follows theory. The side lobes come from cutting the filter to 16 symbols.

## Limits

There is no error-correcting code, synchronisation is perfect, fading is flat, and feedback arrives without errors. The README lists these in full. The absolute numbers should not be compared with a real modem.

## Next steps

1. Add a convolutional or LDPC code and recompute the thresholds from coded error rates.
2. Add frequency-selective fading with OFDM, and adapt each subcarrier.
3. Add 64-QAM, which needs a new constellation, decision rule and BER formula.
4. Test the algorithm on recorded or live signals from a software-defined radio.
