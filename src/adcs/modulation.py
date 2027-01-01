"""Bit-to-symbol mapping for BPSK, QPSK and 16-QAM.

* Average symbol energy is 1, so all schemes transmit equal power.
* The first bit of each group is the most significant bit of the label.
* QPSK and 16-QAM follow the 3GPP TS 38.211 layout: bit 0 maps to the
  positive side of an axis.
* BPSK is real (+1, -1), not the diagonal version in TS 38.211. Rotating a
  constellation does not change its error rate.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from adcs.config import Modulation, as_enum
from adcs.validation import ConfigError, check_bits


def label_bits(scheme: Modulation | str) -> NDArray[np.uint8]:
    """Return the bits of every label, shape (2**k, k), first bit in column 0."""
    k = as_enum(Modulation, scheme, "scheme").bits_per_symbol
    return ((np.arange(1 << k)[:, None] >> np.arange(k - 1, -1, -1)) & 1).astype(
        np.uint8
    )


def _build(scheme: Modulation) -> NDArray[np.complex128]:
    sign = 1.0 - 2.0 * label_bits(scheme).T  # bit 0 -> +1, bit 1 -> -1
    if scheme is Modulation.BPSK:
        points = sign[0] + 0j
    elif scheme is Modulation.QPSK:
        points = (sign[0] + 1j * sign[1]) / np.sqrt(2)
    else:
        # b0, b1 choose the side of I, Q; b2, b3 choose level 1 or 3.
        in_phase = sign[0] * (2 - sign[2])
        quadrature = sign[1] * (2 - sign[3])
        points = (in_phase + 1j * quadrature) / np.sqrt(10)
    points.setflags(write=False)
    return points


_POINTS = {scheme: _build(scheme) for scheme in Modulation}


def constellation(scheme: Modulation | str) -> NDArray[np.complex128]:
    """Return the 2**k points, indexed by bit label. The array is read-only."""
    return _POINTS[as_enum(Modulation, scheme, "scheme")]


def modulate(bits: ArrayLike, scheme: Modulation | str) -> NDArray[np.complex128]:
    """Map bits to symbols, one symbol per k bits.

    Raises ConfigError if the bit count is not a multiple of k. Padding
    silently would corrupt the error count later.
    """
    scheme = as_enum(Modulation, scheme, "scheme")
    array = check_bits(bits)
    k = scheme.bits_per_symbol
    if array.size % k:
        raise ConfigError(f"{scheme} needs a multiple of {k} bits, got {array.size}")
    labels = array.reshape(-1, k) @ (1 << np.arange(k - 1, -1, -1))
    return _POINTS[scheme][labels]
