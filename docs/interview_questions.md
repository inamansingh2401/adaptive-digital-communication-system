# Interview questions

Questions an interviewer could ask about this project, with short answers.

## Modulation

**Why does 16-QAM need a higher SNR than QPSK?**
At equal power its points are closer together: 0.63 apart instead of 1.41. Less noise is enough to cross a boundary.

**Why divide by √10 in 16-QAM?**
The levels ±1 and ±3 on two axes give an average energy of 10. Dividing by √10 makes it 1, so all schemes are compared at equal power.

**What does Gray coding do?**
It makes neighbouring points differ in one bit. Most symbol errors land on a neighbour, so BER is about SER/k at high SNR.

**BPSK and QPSK have the same BER curve. True or false?**
True against Eb/N0, false against Es/N0. QPSK splits its symbol energy between two bits, so it needs 3 dB more Es/N0.

**Why does the controller use Es/N0 and not Eb/N0?**
Changing the modulation at constant power leaves Es/N0 unchanged, but changes Eb/N0. The controller needs a measure that does not depend on its own decision.

## Pulse shaping and receiver

**Why split the raised cosine filter between transmitter and receiver?**
The pair gives zero intersymbol interference. The receiver half is also the matched filter, which maximises SNR.

**Why is there no samples-per-symbol factor in your noise variance?**
The pulse has unit energy, so the matched filter output has noise variance N0·Σg² = N0. Adding the factor would shift the BER curve by 9 dB at 8 samples per symbol.

**Why a filter length of 16 symbols?**
Residual interference is about −58 dB, compared with −39 dB at 10 symbols, and that was enough to raise 16-QAM BER slightly.

**What does an eye diagram show?**
The opening at the sampling instant is the noise margin. The width of the opening shows tolerance to timing error.

**Is nearest-point detection optimal?**
Yes, for equally likely symbols in Gaussian noise. The likelihood depends only on distance to the point.

## Channel

**Why is Rayleigh fading so much worse than AWGN?**
BER averages over the fades, and a few deep ones dominate. BER falls as 1/SNR instead of exponentially. Diversity or coding restores a steeper slope.

**Does equalisation recover the lost SNR?**
No. Dividing by h scales signal and noise together.

**What does flat fading assume?**
The signal bandwidth is much smaller than the coherence bandwidth, so one complex gain describes the channel.

## Simulation

**How do you know your BER simulation is right?**
It is tested against exact formulas in both channels. The formulas are tested separately, by integrating over decision regions and over the fading distribution.

**How many bits do you need to measure a BER of 10⁻⁵?**
About 10⁷, to see 100 errors, which gives a standard error near 10%.

**What do you report when there are no errors?**
An upper bound, about 3/N to 4/N depending on the method. Zero errors does not mean a BER of zero.

**Why are the confidence intervals wider in fading?**
Bits in one symbol share a fade, so their errors come together. The effective sample is smaller than the number of bits.

**How do you make the comparison between schemes fair?**
All schemes use the same average power, the same noise samples and the same fades.

## Adaptive algorithm

**How did you choose the thresholds?**
By inverting the exact BER formula at the target BER. Changing the target moves them automatically.

**Why use the AWGN formula in a fading channel?**
The gain is constant within a block and the measured SNR already includes it. Within that block the channel is AWGN.

**What does hysteresis cost?**
Throughput. Between the threshold and 1 dB above it, the system may stay on a slower scheme that it did not need.

**What happens if feedback arrives late?**
The channel has moved on. With fast fading the chosen scheme may be wrong, so the BER rises. The simulation includes a one-block delay, and the Doppler setting controls how much it matters.

**16-QAM had higher throughput than your adaptive system. Why is adaptive better?**
Throughput counts every correct bit, even when a packet also has errors. 16-QAM missed the BER target by a factor of about 18 in the ramp test, and its goodput was lower. With strong coding the gap would narrow.

**How do real systems do this?**
LTE and 5G phones report a channel quality index, and the base station picks a modulation and code rate from a table, usually aiming for a 10% block error rate. An outer loop then corrects the choice from acknowledgements, much like the BER feedback here.

**What would you change for a real radio?**
Add timing and carrier recovery, channel coding, and a checksum to detect errors, since a receiver does not know the sent bits.
