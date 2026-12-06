r"""
The arrival cost in one form, for both families (docs/contact_aided_mhe.md): everything before the oldest state, in
square-root form around a fixed anchor.

    e_0 = W_0 \xi[S_0] + c_0                   \xi the family's coordinates of x_s against the anchor

Comparisons use W^\top W and W^\top c, since a square root is unique only up to a rotation of its rows.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SqrtArrival:
    """
    One arrival: its anchor and the square-root information on some coordinates of its xi.
    """

    anchor: object  # a state of the family, with the oldest node's contacts
    W0: np.ndarray  # shape (r, q)
    S0: np.ndarray  # the coordinates of xi it has information on, shape (q,)
    c0: np.ndarray  # shape (r,)
