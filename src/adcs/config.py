"""Enums, settings and defaults.

Settings are frozen dataclasses checked once, when they are created. A frozen
object can be a cache key and cannot drift while an experiment runs.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from adcs.pulse_shaping import MAX_SPAN, shortest_span
from adcs.validation import ConfigError, check_float, check_int

DEFAULT_SEED = 2027
ESN0_MIN_DB, ESN0_MAX_DB = -10.0, 40.0
ROLLOFF_MIN = 0.05
PACKET_BITS = 128  # goodput counts packets of this size that arrive intact


class Modulation(StrEnum):
    """Supported schemes, from most robust to fastest."""

    BPSK = "BPSK"
    QPSK = "QPSK"
    QAM16 = "16-QAM"

    @property
    def bits_per_symbol(self) -> int:
        return {"BPSK": 1, "QPSK": 2, "16-QAM": 4}[self.value]


class ChannelType(StrEnum):
    AWGN = "AWGN"
    RAYLEIGH = "Rayleigh"


class Profile(StrEnum):
    """How average SNR moves during an adaptive run."""

    RAMP = "Ramp up and down"
    SINE = "Sine"
    STEPS = "Steps"
    RANDOM_WALK = "Random walk"
    CONSTANT = "Constant"


class Estimator(StrEnum):
    """What the receiver knows about the channel."""

    PERFECT = "Perfect"
    PILOT = "Pilot symbols"


def as_enum(kind: type[StrEnum], value, name: str):
    """Convert a string such as ``"QPSK"`` to its enum member."""
    try:
        return kind(value)
    except ValueError:
        allowed = ", ".join(kind)
        raise ConfigError(f"{name} must be one of {allowed}, got {value!r}") from None


def check_esn0_db(value: float, name: str = "Es/N0 (dB)") -> float:
    return check_float(value, name, ESN0_MIN_DB, ESN0_MAX_DB)


def check_target_ber(value: float) -> float:
    return check_float(value, "target BER", 1e-5, 1e-1)


def check_seed(value: int) -> int:
    return check_int(value, "seed", 0, 2**32 - 1)


def check_even(value: int, name: str, low: int, high: int) -> int:
    value = check_int(value, name, low, high)
    if value % 2:
        raise ConfigError(f"{name} must be even, got {value}")
    return value


class _Checked:
    """Lets a frozen dataclass replace fields with their checked values."""

    def _set(self, **values) -> None:
        for name, value in values.items():
            object.__setattr__(self, name, value)


@dataclass(frozen=True)
class LinkConfig(_Checked):
    """One point-to-point link at a single SNR.

    ``fading_block_symbols`` is how many symbols share one Rayleigh gain in
    the symbol path. The waveform path always uses one gain for the burst.
    ``span`` is the pulse length in symbols. None picks one from the roll-off.
    """

    scheme: Modulation = Modulation.QPSK
    channel: ChannelType = ChannelType.AWGN
    esn0_db: float = 12.0
    n_symbols: int = 2000
    seed: int = DEFAULT_SEED
    symbol_rate_hz: float = 1e6
    sps: int = 8
    rolloff: float = 0.25
    span: int | None = None
    fading_block_symbols: int = 1

    def __post_init__(self) -> None:
        self._set(
            scheme=as_enum(Modulation, self.scheme, "scheme"),
            channel=as_enum(ChannelType, self.channel, "channel"),
            esn0_db=check_esn0_db(self.esn0_db),
            n_symbols=check_int(
                self.n_symbols, "symbols per run", PACKET_BITS, 1_000_000
            ),
            seed=check_seed(self.seed),
            symbol_rate_hz=check_float(
                self.symbol_rate_hz, "symbol rate (Hz)", 1.0, 1e12
            ),
            sps=check_even(self.sps, "samples per symbol", 4, 16),
            rolloff=check_float(self.rolloff, "roll-off", ROLLOFF_MIN, 1.0),
            span=None
            if self.span is None
            else check_even(self.span, "filter length (symbols)", 6, MAX_SPAN),
            fading_block_symbols=check_int(
                self.fading_block_symbols, "fading block (symbols)", 1, 1_000_000
            ),
        )

    @property
    def sample_rate_hz(self) -> float:
        return self.symbol_rate_hz * self.sps

    @property
    def filter_span(self) -> int:
        return shortest_span(self.rolloff) if self.span is None else self.span


@dataclass(frozen=True)
class StopRule(_Checked):
    """When a BER point has enough data.

    A point runs in chunks until it has ``min_errors`` bit errors or has sent
    ``max_bits``. 100 errors give a relative standard error near 10%.
    """

    min_errors: int = 100
    max_bits: int = 2_000_000
    chunk_symbols: int = 100_000

    def __post_init__(self) -> None:
        self._set(
            min_errors=check_int(self.min_errors, "minimum errors", 10, 1_000_000),
            max_bits=check_int(self.max_bits, "maximum bits", 1000, 10**9),
            chunk_symbols=check_int(
                self.chunk_symbols, "symbols per chunk", PACKET_BITS, 1_000_000
            ),
        )


@dataclass(frozen=True)
class AdaptiveConfig(_Checked):
    """An adaptive run over ``n_blocks`` blocks.

    ``doppler_norm`` is Doppler frequency times block duration. It sets how far
    a Rayleigh gain moves within a block and before the next one.
    """

    target_ber: float = 1e-3
    hysteresis_db: float = 1.0
    channel: ChannelType = ChannelType.AWGN
    profile: Profile = Profile.RAMP
    low_db: float = 2.0
    high_db: float = 24.0
    n_blocks: int = 200
    block_symbols: int = 1024
    doppler_norm: float = 0.02
    estimator: Estimator = Estimator.PERFECT
    n_pilots: int = 32
    packet_bits: int = PACKET_BITS
    symbol_rate_hz: float = 1e6
    rolloff: float = 0.25
    seed: int = DEFAULT_SEED

    def __post_init__(self) -> None:
        self._set(
            target_ber=check_target_ber(self.target_ber),
            hysteresis_db=check_float(self.hysteresis_db, "hysteresis (dB)", 0, 6),
            channel=as_enum(ChannelType, self.channel, "channel"),
            profile=as_enum(Profile, self.profile, "SNR profile"),
            low_db=check_esn0_db(self.low_db, "lowest Es/N0 (dB)"),
            high_db=check_esn0_db(self.high_db, "highest Es/N0 (dB)"),
            n_blocks=check_int(self.n_blocks, "blocks", 10, 5000),
            block_symbols=check_int(
                self.block_symbols, "symbols per block", 64, 100_000
            ),
            doppler_norm=check_float(self.doppler_norm, "Doppler x block time", 0, 0.3),
            estimator=as_enum(Estimator, self.estimator, "estimator"),
            n_pilots=check_int(self.n_pilots, "pilot symbols", 4, 4096),
            packet_bits=check_int(self.packet_bits, "packet length (bits)", 8, 100_000),
            symbol_rate_hz=check_float(
                self.symbol_rate_hz, "symbol rate (Hz)", 1.0, 1e12
            ),
            rolloff=check_float(self.rolloff, "roll-off", ROLLOFF_MIN, 1.0),
            seed=check_seed(self.seed),
        )
        if self.low_db > self.high_db:
            raise ConfigError(
                f"lowest Es/N0 ({self.low_db} dB) is above the highest "
                f"({self.high_db} dB)"
            )
        if self.block_symbols % self.packet_bits:
            raise ConfigError(
                f"symbols per block ({self.block_symbols}) must be a multiple of "
                f"the packet length ({self.packet_bits} bits), so that every scheme "
                "carries whole packets"
            )
