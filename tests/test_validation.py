import numpy as np
import pytest

from adcs.config import AdaptiveConfig, LinkConfig, Modulation, StopRule
from adcs.validation import ConfigError


def test_defaults_are_valid_and_strings_become_enums():
    AdaptiveConfig(), StopRule()
    link = LinkConfig(scheme="16-QAM", channel="Rayleigh")
    assert link.scheme is Modulation.QAM16
    assert link == LinkConfig(scheme=Modulation.QAM16, channel="Rayleigh")
    assert hash(link)  # usable as a cache key


@pytest.mark.parametrize("field, value", [
    ("scheme", "64-QAM"), ("scheme", None), ("channel", "fibre"),
    ("esn0_db", np.nan), ("esn0_db", np.inf), ("esn0_db", 41), ("esn0_db", "loud"),
    ("n_symbols", 99), ("n_symbols", 1000.0), ("n_symbols", True),
    ("seed", -1), ("seed", 2**32), ("sps", 5), ("sps", 2), ("span", 7),
    ("rolloff", 0), ("rolloff", 1.1), ("symbol_rate_hz", 0),
    ("fading_block_symbols", 0),
])  # fmt: skip
def test_bad_link_settings_are_rejected(field, value):
    with pytest.raises(ConfigError):
        LinkConfig(**{field: value})


@pytest.mark.parametrize("settings", [
    {"target_ber": 0.2}, {"target_ber": 0}, {"hysteresis_db": -1},
    {"low_db": 20, "high_db": 10}, {"block_symbols": 1000, "packet_bits": 128},
    {"n_blocks": 5}, {"estimator": "guess"}, {"profile": "chaos"},
])  # fmt: skip
def test_bad_adaptive_settings_are_rejected(settings):
    with pytest.raises(ConfigError):
        AdaptiveConfig(**settings)


def test_message_names_field_value_and_range():
    with pytest.raises(ConfigError, match=r"roll-off .* 0.01 and 1.0, got 3.0"):
        LinkConfig(rolloff=3)
