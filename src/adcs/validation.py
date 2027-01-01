"""Input checks shared by every module.

Everything here raises :class:`ConfigError`, a ``ValueError`` whose message
names the field, the value received and the allowed range. The dashboard shows
that message as it is.
"""

from __future__ import annotations

import math
import operator

import numpy as np
from numpy.typing import ArrayLike, NDArray


class ConfigError(ValueError):
    """An input is outside the range the simulator supports."""


def check_int(value: int, name: str, low: int, high: int | None = None) -> int:
    """Return ``value`` as an int within [low, high]; rejects bools and floats."""
    if isinstance(value, (bool, np.bool_)):
        raise ConfigError(f"{name} must be an integer, got {value}")
    try:
        result = operator.index(value)
    except TypeError:
        raise ConfigError(f"{name} must be an integer, got {value!r}") from None
    _check_range(result, name, low, high)
    return result


def check_float(value: float, name: str, low: float, high: float) -> float:
    """Return ``value`` as a finite float within [low, high]."""
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise ConfigError(f"{name} must be a number, got {value!r}") from None
    if not math.isfinite(result):
        raise ConfigError(f"{name} must be finite, got {result}")
    _check_range(result, name, low, high)
    return result


def _check_range(value, name, low, high) -> None:
    if value < low or (high is not None and value > high):
        allowed = f"at least {low}" if high is None else f"between {low} and {high}"
        raise ConfigError(f"{name} must be {allowed}, got {value}")


def check_bits(bits: ArrayLike, name: str = "bits") -> NDArray[np.uint8]:
    """Return ``bits`` as a 1-D uint8 array, rejecting anything but 0 and 1.

    The check runs before the cast, so 0.5, -1 or 256 cannot silently wrap or
    truncate into a valid bit.
    """
    array = np.asarray(bits)
    _check_shape(array, name)
    if array.dtype.kind not in "buif" or not np.all((array == 0) | (array == 1)):
        raise ConfigError(f"{name} must contain only the numbers 0 and 1")
    return array.astype(np.uint8)


def check_samples(values: ArrayLike, name: str) -> NDArray:
    """Return ``values`` as a non-empty, finite, 1-D float or complex array."""
    array = np.asarray(values)
    _check_shape(array, name)
    if array.dtype.kind not in "iufc" or not np.all(np.isfinite(array)):
        raise ConfigError(f"{name} must contain only finite numbers")
    return array.astype(np.complex128 if array.dtype.kind == "c" else np.float64)


def _check_shape(array: NDArray, name: str) -> None:
    if array.ndim != 1 or array.size == 0:
        raise ConfigError(
            f"{name} must be one-dimensional and not empty, got shape {array.shape}"
        )


def check_same_length(a: NDArray, b: NDArray, names: str) -> None:
    """Require two arrays to have equal length."""
    if a.size != b.size:
        raise ConfigError(f"{names} must have equal length, got {a.size} and {b.size}")
