"""Order Flow Imbalance at the best quote (Cont, Kukanov and Stoikov, 2014).

For consecutive book states (P_b, Q_b, P_a, Q_a) -> (P_b', Q_b', P_a', Q_a'):

    e = [Q_b' if P_b' > P_b] + [Q_b' - Q_b if P_b' == P_b] - [Q_b if P_b' < P_b]
      - [Q_a' if P_a' < P_a] - [Q_a' - Q_a if P_a' == P_a] + [Q_a if P_a' > P_a]

which can be written compactly as

    e = 1{P_b' >= P_b} Q_b' - 1{P_b' <= P_b} Q_b
      - 1{P_a' <= P_a} Q_a' + 1{P_a' >= P_a} Q_a

Positive e means buying pressure at the touch: bids added or asks removed.
OFI over a window is the sum of e over the updates inside it.

Everything here is integer lots, so the sums are exact.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def event_ofi(quotes: pd.DataFrame) -> pd.Series:
    """e_n for every book state, relative to the previous state in the same segment.

    The first state of each segment gets NaN, because there is nothing valid to
    compare it with.
    """
    bp, bq = quotes.bid_px.values, quotes.bid_qty.values
    ap, aq = quotes.ask_px.values, quotes.ask_qty.values
    seg = quotes.segment.values
    e = np.full(len(quotes), np.nan)
    if len(quotes) < 2:
        return pd.Series(e, index=quotes.index, name="e")
    pb, pqb, pa, pqa = bp[:-1], bq[:-1], ap[:-1], aq[:-1]
    nb, nqb, na, nqa = bp[1:], bq[1:], ap[1:], aq[1:]
    val = ((nb >= pb) * nqb - (nb <= pb) * pqb
           - (na <= pa) * nqa + (na >= pa) * pqa).astype(float)
    same = seg[1:] == seg[:-1]
    e[1:] = np.where(same, val, np.nan)
    return pd.Series(e, index=quotes.index, name="e")


def ofi_reference(prev: tuple, cur: tuple) -> int:
    """Case-by-case version of the formula, used by the tests as a cross-check."""
    (pb, qb, pa, qa), (nb, nqb, na, nqa) = prev, cur
    if nb > pb:
        d_bid = nqb
    elif nb == pb:
        d_bid = nqb - qb
    else:
        d_bid = -qb
    if na < pa:
        d_ask = nqa
    elif na == pa:
        d_ask = nqa - qa
    else:
        d_ask = -qa
    return d_bid - d_ask
