"""Adaptive modulation: switching thresholds and the controller.

Goal: send as many bits per symbol as possible while BER stays at or below a
target. BER falls steadily with SNR, so "BER <= target" is the same statement
as "SNR >= threshold", where the threshold inverts the exact AWGN BER formula.
AWGN is the right formula under block fading too, because the gain is constant
within a block and the SNR used already includes that block's fade.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from adcs.config import AdaptiveConfig, ChannelType, Modulation, check_target_ber
from adcs.metrics import wilson_interval
from adcs.results import AdaptiveTrace
from adcs.theory import required_esn0_db

# BER feedback. These are design choices, not derived optima.
WINDOW_BLOCKS = 20
MARGIN_STEP_DB = 1.0
MARGIN_MAX_DB = 3.0
MARGIN_DECAY_DB = 0.05


def thresholds(target_ber: float) -> dict[Modulation, float]:
    """Return the lowest Es/N0 in dB at which each scheme meets the target."""
    target_ber = check_target_ber(target_ber)
    return {s: required_esn0_db(s, ChannelType.AWGN, target_ber) for s in Modulation}


class AdaptiveController:
    """Chooses the scheme for the next block from feedback on the last one.

    * Step down as soon as the SNR is below the current scheme's threshold.
    * Step up only when it is ``hysteresis_db`` above the faster scheme's
      threshold, so noise around a threshold does not cause rapid switching.
    * If the measured BER is above target with 95% confidence, raise every
      threshold. This catches errors the SNR alone does not explain, such as
      a biased estimate or a channel that changes before the next block.
    * Below the BPSK threshold no scheme meets the target. Stay on BPSK.
    """

    def __init__(self, config: AdaptiveConfig) -> None:
        self._config = config
        self._thresholds = thresholds(config.target_ber)
        self._window: deque[tuple[int, int]] = deque(maxlen=WINDOW_BLOCKS)
        self.scheme = Modulation.BPSK
        self.margin_db = 0.0
        self.target_reachable = False

    def select(self, esn0_est_db: float) -> Modulation:
        """Update and return the scheme, given the latest Es/N0 estimate in dB."""
        snr = esn0_est_db - self.margin_db
        ladder = list(Modulation)
        qualified = [s for s in ladder if snr >= self._thresholds[s]]
        self.target_reachable = bool(qualified)
        fastest = qualified[-1] if qualified else Modulation.BPSK
        current = ladder.index(self.scheme)
        if ladder.index(fastest) < current:
            self.scheme = fastest
        else:
            hysteresis = self._config.hysteresis_db
            for faster in ladder[current + 1 :]:
                if snr >= self._thresholds[faster] + hysteresis:
                    self.scheme = faster
        return self.scheme

    def report_ber(self, errors: int, bits: int) -> None:
        """Feed back the measured errors of the last block.

        Blocks sent while no scheme could meet the target are ignored: a
        higher margin would not have helped them.
        """
        self.margin_db = max(0.0, self.margin_db - MARGIN_DECAY_DB)
        if not self.target_reachable:
            return
        self._window.append((errors, bits))
        total_errors = sum(e for e, _ in self._window)
        total_bits = sum(b for _, b in self._window)
        if wilson_interval(total_errors, total_bits)[0] > self._config.target_ber:
            self.margin_db = min(MARGIN_MAX_DB, self.margin_db + MARGIN_STEP_DB)
            self._window.clear()  # judge the new margin on new data only


def next_scheme(
    current: Modulation, esn0_db: float, config: AdaptiveConfig
) -> Modulation:
    """Apply the controller's switching rule once, without BER feedback."""
    controller = AdaptiveController(config)
    controller.scheme = current
    return controller.select(esn0_db)


@dataclass(frozen=True)
class Decision:
    """One change of scheme in a run.

    ``esn0_db`` is the estimate from the block before, which is what the
    controller saw. ``limit_db`` is the level that it crossed, with any margin.
    """

    block: int
    esn0_db: float
    before: Modulation
    after: Modulation
    limit_db: float

    @property
    def faster(self) -> bool:
        return self.after.bits_per_symbol > self.before.bits_per_symbol


def decisions(trace: AdaptiveTrace) -> list[Decision]:
    """List every change of scheme in a run with the level that caused it."""
    config, limits, out = trace.config, thresholds(trace.config.target_ber), []
    for n in range(1, len(trace.scheme)):
        before, after = trace.scheme[n - 1], trace.scheme[n]
        if before is after:
            continue
        faster = after.bits_per_symbol > before.bits_per_symbol
        limit = limits[after] + config.hysteresis_db if faster else limits[before]
        limit += float(trace.margin_db[n])
        out.append(Decision(n, float(trace.esn0_est_db[n - 1]), before, after, limit))
    return out
