"""Nearest-point (maximum likelihood) symbol decisions.

Noise on I and Q is independent and the points form a grid, so the nearest
point is found by comparing each axis with fixed boundaries.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from adcs.config import Modulation, as_enum
from adcs.validation import check_samples

#: 16-QAM boundary between inner and outer levels, halfway from 1 to 3.
QAM16_BOUNDARY = 2 / np.sqrt(10)


def demodulate(z: ArrayLike, scheme: Modulation | str) -> NDArray[np.uint8]:
    """Return the k bits of the point nearest to each equalised symbol."""
    scheme = as_enum(Modulation, scheme, "scheme")
    z = check_samples(z, "equalised symbols")
    if scheme is Modulation.BPSK:
        columns = [z.real < 0]
    else:
        columns = [z.real < 0, z.imag < 0]
        if scheme is Modulation.QAM16:
            columns += [
                np.abs(z.real) > QAM16_BOUNDARY,
                np.abs(z.imag) > QAM16_BOUNDARY,
            ]
    return np.stack(columns, axis=1).astype(np.uint8).ravel()
