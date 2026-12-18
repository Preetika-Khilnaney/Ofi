import gzip
import json
import random

import numpy as np
import pandas as pd
import pytest

from ofisim import queue_sim
from ofisim.data import load, merged_events
from ofisim.l2book import GapError, L2Book
from ofisim.ofi import event_ofi, ofi_reference


# ------------------------------------------------------------------ OFI ---

def _quotes(rows, seg=None):
    q = pd.DataFrame(rows, columns=["bid_px", "bid_qty", "ask_px", "ask_qty"])
    q["segment"] = seg if seg is not None else 0
    return q


def test_ofi_hand_cases():
    rows = [(100, 5, 101, 5),
            (100, 8, 101, 5),   # bid size up 3          -> +3
            (100, 8, 101, 2),   # ask size down 3        -> +3
            (101, 4, 102, 6),   # bid up (new 4), ask up (old 2 gone) -> 4 + 2 = +6
            (100, 9, 101, 7),   # bid down (old 4 gone), ask down (new 7) -> -4 - 7 = -11
            ]
    e = event_ofi(_quotes(rows)).tolist()
    assert np.isnan(e[0])
    assert e[1:] == [3, 3, 6, -11]


def test_ofi_matches_case_by_case_reference():
    rng = random.Random(1)
    rows, bp = [], 1000
    for _ in range(3000):
        bp += rng.choice([-1, 0, 0, 1])
        rows.append((bp, rng.randint(1, 30), bp + rng.choice([1, 1, 2]), rng.randint(1, 30)))
    e = event_ofi(_quotes(rows)).values
    for i in range(1, len(rows)):
        assert e[i] == ofi_reference(rows[i - 1], rows[i])


def test_ofi_not_computed_across_gaps():
    rows = [(100, 5, 101, 5), (100, 9, 101, 5), (100, 1, 101, 5)]
    e = event_ofi(_quotes(rows, seg=[0, 0, 1])).tolist()
    assert e[1] == 4 and np.isnan(e[2])


# ---------------------------------------------------------- queue model ---

def _events(items):
    """items: ("q", ts, bid_px, bid_qty, ask_px, ask_qty) or ("t", ts, px, qty, aggressor)."""
    rows = []
    for it in items:
        if it[0] == "q":
            _, ts, bp, bq, ap, aq = it
            rows.append(dict(ts=ts, kind=1, bid_px=bp, bid_qty=bq, ask_px=ap, ask_qty=aq, segment=0,
                             px=np.nan, qty=np.nan, aggressor=np.nan))
        else:
            _, ts, px, qty, ag = it
            rows.append(dict(ts=ts, kind=0, bid_px=np.nan, bid_qty=np.nan, ask_px=np.nan, ask_qty=np.nan,
                             segment=np.nan, px=px, qty=qty, aggressor=ag))
    return pd.DataFrame(rows)


def _one(events, side=1, life=10_000, **kw):
    pl = pd.DataFrame({"tag": [1], "side": [side], "place_ts": [10], "life_ms": [life]})
    return queue_sim.run(events, pl, **kw).iloc[0]


def test_fill_only_after_queue_ahead_trades():
    ev = _events([("q", 0, 100, 5, 101, 5),
                  ("t", 20, 100, 3, -1),     # 3 of the 5 ahead
                  ("q", 25, 100, 2, 101, 5),
                  ("t", 30, 100, 2, -1),     # the other 2: still not us
                  ("q", 35, 100, 0, 101, 5),
                  ("t", 40, 100, 1, -1)])    # now us
    r = _one(ev)
    assert r.fill_ts == 40 and r.end_reason == "filled"


def test_buy_aggressor_does_not_fill_our_bid():
    ev = _events([("q", 0, 100, 1, 101, 5), ("t", 20, 100, 5, +1), ("q", 30, 100, 1, 101, 5)])
    assert pd.isna(_one(ev, life=1000).fill_ts)


def test_trade_through_fills():
    ev = _events([("q", 0, 100, 50, 101, 5), ("t", 20, 99, 1, -1)])
    assert _one(ev).end_reason == "filled (trade-through)"


def test_crossed_by_opposite_side_fills():
    ev = _events([("q", 0, 100, 50, 101, 5), ("q", 20, 99, 3, 100, 4)])
    assert _one(ev).end_reason == "filled (crossed)"


def test_cancellation_rules():
    # 10 ahead; the level then drops to 4 with no trades: 6 lots were cancelled.
    base = [("q", 0, 100, 10, 101, 5), ("q", 20, 100, 4, 101, 5), ("t", 30, 100, 3, -1)]
    # prorata: 10 - 6*10/10 = 4 ahead, a 3-lot trade leaves us unfilled.
    assert pd.isna(_one(_events(base), life=100, rule="prorata").fill_ts)
    # front: all 6 were ahead of us -> 4 ahead -> same here.
    assert pd.isna(_one(_events(base), life=100, rule="front").fill_ts)
    ev = _events(base + [("t", 40, 100, 1, -1), ("t", 50, 100, 1, -1)])
    assert _one(ev, life=100, rule="prorata").fill_ts == 50
    # back: nobody ahead left, queue_ahead is capped at the visible 4.
    assert _one(ev, life=100, rule="back").fill_ts == 50


def test_requote_versus_keep_resting():
    ev = _events([("q", 0, 100, 5, 101, 5), ("q", 20, 100.5, 1, 101, 5),
                  ("q", 30, 100, 0, 101, 5), ("t", 40, 100, 1, -1)])
    assert _one(ev).end_reason.startswith("requoted")
    assert _one(ev, requote=False).fill_ts == 40


def test_expiry():
    ev = _events([("q", 0, 100, 5, 101, 5), ("q", 5000, 100, 5, 101, 5)])
    assert _one(ev, life=1000).end_reason == "expired"


# ----------------------------------------------------- L2 book and loader ---

def _book_msg(kind, cid, prev, bids, asks, ts=0):
    d = {"type": kind, "change_id": cid, "timestamp": ts, "bids": bids, "asks": asks}
    if prev is not None:
        d["prev_change_id"] = prev
    return d


def test_l2_book_and_gap():
    b = L2Book(0.5, 10)
    b.apply(_book_msg("snapshot", 1, None, [["new", 100.0, 50]], [["new", 100.5, 30]]))
    b.apply(_book_msg("change", 2, 1, [["change", 100.0, 20]], []))
    assert b.best() == (200, 2, 201, 3)
    with pytest.raises(GapError):
        b.apply(_book_msg("change", 9, 7, [], [["delete", 100.5, 0]]))


def test_loader_survives_truncated_file(tmp_path):
    p = tmp_path / "rec.jsonl.gz"
    with gzip.open(p, "wt") as f:
        f.write(json.dumps({"ch": "meta", "instrument": "X", "tick_size": 0.5, "lot_size": 10}) + "\n")
        f.write(json.dumps({"ch": "book", "data": _book_msg("snapshot", 1, None, [["new", 100.0, 50]],
                                                            [["new", 100.5, 30]], 1)}) + "\n")
        f.write(json.dumps({"ch": "trades", "data": [{"timestamp": 2, "price": 100.0, "amount": 10,
                                                      "direction": "sell"}]}) + "\n")
    raw = p.read_bytes()
    p.write_bytes(raw[:-6])  # cut the gzip trailer, as a killed recorder would
    rec = load(str(p))
    assert len(rec.quotes) == 1 and len(rec.trades) <= 1
    assert len(merged_events(rec)) >= 1
