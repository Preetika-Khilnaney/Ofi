"""Load a recording (real Deribit or synthetic) into one ordered event stream.

A recording is gzipped JSON lines. Each line is one of:

* ``{"ch": "meta", ...}``       instrument, tick size, lot size
* ``{"ch": "book", "data": ...}``   a Deribit ``book.<instrument>.100ms`` message
* ``{"ch": "trades", "data": [...]}`` a Deribit ``trades.<instrument>.100ms`` message
* ``{"ch": "gap"}``             the recorder lost data; the book is invalid until
                               the next snapshot

Output
------
``quotes``: one row per book message after it is applied, with the best bid and
ask in ticks and lots, top-5 depth and a ``segment`` number. The segment number
increases after every gap, and nothing is ever compared across segments.

``trades``: one row per trade, price in ticks, size in lots, aggressor side.

``events``: quotes and trades merged in time order for the queue simulator.
When a trade and a book update share a millisecond, the trade comes first,
because the trade is what changed the book.
"""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from typing import Iterator

import numpy as np
import pandas as pd

from .l2book import GapError, L2Book


@dataclass
class Recording:
    meta: dict
    quotes: pd.DataFrame
    trades: pd.DataFrame
    n_gaps: int
    n_crossed: int


def _lines(path: str) -> Iterator[dict]:
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        for line in _safe(f):
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    # A recorder stopped mid-write leaves a broken last line.
                    continue


def _safe(f):
    # A recording cut off mid-write ends without a gzip trailer; keep what was read.
    try:
        for line in f:
            yield line
    except EOFError:
        return


def load(path: str) -> Recording:
    meta = None
    book = None
    quote_rows, trade_rows = [], []
    segment, n_gaps, n_crossed = 0, 0, 0
    in_gap = True  # until the first snapshot

    for rec in _lines(path):
        ch = rec.get("ch")
        if ch == "meta":
            # A second meta line means the recorder was restarted on the same
            # file: everything before it is a separate segment.
            if book is not None and not in_gap:
                n_gaps += 1
                segment += 1
            in_gap = True
            meta = meta or rec
            book = L2Book(rec["tick_size"], rec["lot_size"])
            continue
        if book is None:
            raise ValueError("recording must start with a meta line")
        if ch == "gap":
            if not in_gap:
                n_gaps += 1
                segment += 1
            in_gap = True
            book.change_id = None
            continue
        if ch == "trades":
            for t in rec["data"]:
                trade_rows.append((int(t["timestamp"]), book.to_ticks(t["price"]),
                                   book.to_lots(t["amount"]), 1 if t["direction"] == "buy" else -1))
            continue
        if ch != "book":
            continue
        msg = rec["data"]
        try:
            book.apply(msg)
        except GapError:
            if not in_gap:
                n_gaps += 1
                segment += 1
            in_gap = True
            continue
        if msg["type"] == "snapshot" and in_gap:
            in_gap = False
        if in_gap or not book.ready:
            continue
        bp, bq, ap, aq = book.best()
        if bp >= ap:
            n_crossed += 1
            continue
        d_b, d_a = book.depth_sum(5)
        quote_rows.append((int(msg["timestamp"]), bp, bq, ap, aq, d_b, d_a, segment))

    quotes = pd.DataFrame(quote_rows, columns=["ts", "bid_px", "bid_qty", "ask_px", "ask_qty",
                                               "bid_depth5", "ask_depth5", "segment"])
    trades = pd.DataFrame(trade_rows, columns=["ts", "px", "qty", "aggressor"])
    # Recorded messages can arrive slightly out of exchange-time order.
    quotes = quotes.sort_values("ts", kind="stable").reset_index(drop=True)
    trades = trades.sort_values("ts", kind="stable").reset_index(drop=True)
    quotes["mid"] = (quotes.bid_px + quotes.ask_px) / 2.0
    quotes["spread"] = quotes.ask_px - quotes.bid_px
    return Recording(meta or {}, quotes, trades, n_gaps, n_crossed)


def merged_events(rec: Recording) -> pd.DataFrame:
    """Quotes and trades in one time-ordered table (trades first on ties)."""
    q = rec.quotes.assign(kind=1)
    t = rec.trades.assign(kind=0)
    ev = pd.concat([t, q], ignore_index=True, sort=False)
    return ev.sort_values(["ts", "kind"], kind="stable").reset_index(drop=True)


def segment_of_trades(rec: Recording) -> np.ndarray:
    """Segment number for each trade, from the latest quote before it."""
    idx = np.searchsorted(rec.quotes.ts.values, rec.trades.ts.values, side="right") - 1
    seg = np.full(len(idx), -1)
    ok = idx >= 0
    seg[ok] = rec.quotes.segment.values[idx[ok]]
    return seg
