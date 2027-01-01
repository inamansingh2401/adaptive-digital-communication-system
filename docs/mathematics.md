# Mathematics

Notation: γ is Es/N0 as a ratio, k is the number of bits per symbol, and Q is the Gaussian tail probability

$$Q(x)=\frac{1}{\sqrt{2\pi}}\int_x^\infty e^{-t^2/2}\,dt=\tfrac12\,\mathrm{erfc}\!\left(\frac{x}{\sqrt2}\right)$$

## 1. Modulation (`modulation.py`)

Bits are mapped to points in the I/Q plane. Bit 0 goes to the positive side of an axis.

$$s_{\mathrm{BPSK}}=1-2b_0 \qquad s_{\mathrm{QPSK}}=\frac{(1-2b_0)+j(1-2b_1)}{\sqrt2}$$

$$s_{\mathrm{16QAM}}=\frac{(1-2b_0)[2-(1-2b_2)]+j(1-2b_1)[2-(1-2b_3)]}{\sqrt{10}}$$

QPSK and 16-QAM use the 3GPP TS 38.211 layout.

**Scaling.** Each 16-QAM axis takes the levels ±a and ±3a with equal probability. The average energy is 2·(a² + 9a²)/2 = 10a². Setting it to 1 gives a = 1/√10. All schemes then transmit equal power.

**Gray coding.** Neighbouring points differ in exactly one bit, so the most likely symbol error costs one bit error.

**Distance.** The gap between nearest points is 2 for BPSK, √2 for QPSK and 2/√10 ≈ 0.63 for 16-QAM. Smaller gaps need a higher SNR.

## 2. Pulse shaping (`pulse_shaping.py`)

Symbols become a waveform by adding up scaled, shifted pulses:

$$x[m]=\sum_n s_n\,g[m-nL]$$

Here L is the number of samples per symbol. The pulse g is a root raised cosine with roll-off β. With time t in symbol periods:

$$g(t)=\frac{\sin(\pi t(1-\beta))+4\beta t\cos(\pi t(1+\beta))}{\pi t\,(1-(4\beta t)^2)}$$

This is 0/0 at two places, where the code uses the limits:

$$g(0)=1-\beta+\frac{4\beta}{\pi}\qquad g\!\left(\pm\tfrac{1}{4\beta}\right)=\frac{\beta}{\sqrt2}\left[\left(1+\tfrac2\pi\right)\sin\tfrac{\pi}{4\beta}+\left(1-\tfrac2\pi\right)\cos\tfrac{\pi}{4\beta}\right]$$

The taps are then scaled so that Σg² = 1.

Two root raised cosine filters in a row, one at each end of the link, form a raised cosine. Its value is zero at every other symbol instant, so symbols do not interfere. Cutting the filter to 16 symbols leaves interference near −58 dB. At 10 symbols it is about −39 dB, which is enough to disturb 16-QAM slightly.

The occupied bandwidth is Rs(1 + β), where Rs is the symbol rate.

## 3. Channel (`channel.py`)

$$y=h\,s+n,\qquad n\sim\mathcal{CN}(0,N_0),\qquad N_0=\frac{1}{\gamma}$$

**AWGN:** h = 1. Noise has variance N0/2 on each of I and Q.

**Rayleigh fading:** h is complex Gaussian with E|h|² = 1. It models many reflected paths and no direct path. The SNR of one symbol or block is |h|²γ̄, which is exponentially distributed around the average γ̄.

**Fading over time.** Neighbouring blocks are correlated with the first-order model

$$h_{n+1}=\rho h_n+\sqrt{1-\rho^2}\,w_n,\qquad \rho=J_0(2\pi f_dT_b)$$

where f_d is the Doppler frequency, T_b the block duration and w_n a fresh complex Gaussian. This matches the Jakes model between neighbouring blocks only, not at longer spacing.

**Oversampling.** The matched filter output contains the noise Σg·w, whose variance is N0·Σg² = N0. So the noise variance per waveform sample is N0 with no factor of L. The SNR seen on raw samples is lower than γ by 10log₁₀(L), or 9 dB at 8 samples per symbol.

## 4. Receiver (`receiver.py`, `demodulation.py`)

**Matched filter.** Filtering with the pulse's own shape gives the highest SNR at the symbol instant.

**Equaliser.** One complex multiplication removes the gain:

$$z=\frac{h^*}{|h|^2}y=s+\frac{n}{h}$$

The noise variance becomes N0/|h|². The points return to their places, but the SNR lost in the fade does not come back.

**Decision.** Bits are equally likely and noise is Gaussian, so the most likely symbol is the nearest point. On a grid with independent I and Q noise, this reduces to comparing each axis with fixed boundaries: 0, and ±2/√10 for 16-QAM.

**Channel estimation.** With P known pilots p and received values r:

$$\hat h=\frac{\sum p^*r}{\sum|p|^2}\qquad \hat N_0=\frac{1}{P-1}\sum|r-\hat h p|^2$$

The factor P−1 accounts for estimating h from the same data. On average |ĥ|² is too large by N0/P, which the code subtracts.

## 5. Error rates in AWGN (`theory.py`)

**BPSK.** An error occurs when noise of variance N0/2 exceeds the distance 1: BER = Q(√(2γ)).

**QPSK.** Each axis is BPSK with half the energy: BER = Q(√γ).

**16-QAM.** Let x = √(γ/5), which is the level a divided by the noise deviation √(N0/2). The two bits on an axis have different error rates:

- Sign bit: ½[Q(x) + Q(3x)], averaged over the inner and outer level.
- Level bit: ½[2Q(x) + Q(3x) − Q(5x)].

Their average is the exact BER:

$$P_b=\tfrac34Q(x)+\tfrac12Q(3x)-\tfrac14Q(5x)$$

**Symbol error rate.** If one axis fails with probability P, the symbol fails with 1 − (1−P)². P is Q(√γ) for QPSK and 1.5·Q(x) for 16-QAM. For BPSK, SER equals BER.

**Eb/N0.** Eb/N0 in dB is Es/N0 − 10log₁₀(k). At equal Eb/N0, BPSK and QPSK have the same BER. At equal Es/N0, BPSK is 3 dB more robust. A transmitter that changes modulation at constant power keeps Es/N0 fixed, so the controller uses Es/N0.

## 6. Error rates in Rayleigh fading

Averaging over the exponential distribution of SNR gives

$$E\left[Q(\sqrt{c\gamma})\right]=\tfrac12(1-\mu)\qquad \mu=\sqrt{\frac{c\bar\gamma}{2+c\bar\gamma}}$$

$$E\left[Q^2(\sqrt{c\gamma})\right]=\tfrac14\left[1-\frac{4\mu}{\pi}\arctan\frac1\mu\right]$$

Every AWGN formula above is a sum of such terms, so each average is exact. The code writes (1−μ)/2 as 1/[(2+cγ̄)(1+μ)], which avoids subtracting nearly equal numbers at high SNR. The tests confirm both averages by numerical integration.

At high SNR, BER falls only as 1/γ̄, instead of exponentially as in AWGN. Most errors happen in deep fades.

## 7. Confidence in a simulated BER (`metrics.py`)

With E errors, the relative standard error is about 1/√E. 100 errors give roughly 10%.

Error bars use the 95% Wilson interval. With no errors in N bits, its upper bound is near 3.8/N, so the plots show a bound and never a BER of zero.

Bits in one symbol share the same fade, so their errors are not independent. The simulation measures how much this inflates the variance and reduces the sample size by that factor before computing the interval.

## 8. Adaptive thresholds (`adaptive.py`)

The goal is to send the most bits per symbol while BER stays at or below a target P*:

$$\max_i k_i\quad\text{subject to}\quad P_{b,i}(\gamma)\le P^*$$

Each BER curve falls steadily with γ, so each constraint is equivalent to γ ≥ γᵢ*, where

$$P_{b,i}(\gamma_i^*)=P^*$$

The code solves this with a root finder. For P* = 10⁻³ the thresholds are 6.79, 9.80 and 16.54 dB.

**Why AWGN formulas under fading?** The gain is constant within a block, and the SNR used already includes it. Within one block, the channel is simply AWGN at that SNR. If the controller knew only the average SNR, it would have to use the Rayleigh formulas, and the thresholds would be 23.97, 26.98 and 32.97 dB.

**Hysteresis.** The controller steps down at γᵢ* and steps up at γᵢ* + 1 dB. Without the gap, estimation noise near a threshold would cause constant switching.

**BER feedback.** The controller adds up errors over the last 20 blocks. If the lower end of the 95% interval is above the target, all thresholds rise by 1 dB, up to 3 dB, and then decay by 0.05 dB per block. This handles problems the SNR does not show, such as estimation errors. The four numbers are design choices.

**Below the BPSK threshold** no scheme meets the target. The system stays on BPSK and reports that the target is missed.

**Long-run check.** In Rayleigh fading at 20 dB average SNR with ideal switching, the block SNR is exponential. Each scheme is used with probability exp(−γᵢ*/γ̄) − exp(−γᵢ₊₁*/γ̄), which gives 3.18 bits per symbol. A test confirms this. The simulated controller reaches about 2.9, because of hysteresis and the one-block delay.

## 9. Rates

- Throughput: correct data bits divided by airtime, with pilots counted in the airtime.
- Goodput: bits in error-free packets divided by the same airtime.
- Spectral efficiency: throughput divided by Rs(1 + β). Without errors and with β = 0.25, it is 0.8, 1.6 and 3.2 bit/s/Hz.
