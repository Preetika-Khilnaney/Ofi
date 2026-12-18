"""Simulated passive orders on replayed market data, with queue position.

Market data shows the size at a price, not who is in the queue. So a resting
order's place in the queue has to be modelled:

* When the order is placed at the best price, the size already there is ahead
  of it (``queue_ahead``).
* A trade at the order's price uses up the queue from the front. Once more
  lots trade than were ahead, the order is filled.
* A trade at a worse price than the order (a trade-through), or the opposite
  best price reaching the order's price, fills it at once.
* When the size at the level falls by more than trades explain, the rest were
  cancellations. Where those cancellations sat in the queue is unknown, so
  three rules are offered:
    - ``prorata`` (default): cancellations are spread evenly over the queue
    - ``back``: they all came from behind us (pessimistic: we never move up)
    - ``front``: they all came from ahead of us (optimistic)
* If a better price appears on our side, by default the order is cancelled:
  it is no longer at the touch and a market maker would requote. With
  ``requote=False`` it keeps resting; the data only shows the best level, so
  its queue is updated again once its price is back at the touch.
* An order still unfilled after ``life_ms`` is cancelled.

Fills are at the order's own price. Sizes are 1 lot, so a fill is all or
nothing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd


@dataclass
class SimOrder:
    tag: int
    side: int  # +1 buy (rests on the bid), -1 sell (rests on the ask)
    price: int
    place_ts: int
    expire_ts: int
    queue_ahead: float
    level_vis: float
    self_in_book: bool = False
    fill_ts: Optional[int] = None
    end_reason: str = ""


@dataclass
class QueueSim:
    rule: str = "prorata"
    orders: List[SimOrder] = field(default_factory=list)

    def _cancels(self, o: SimOrder, new_vis: float) -> None:
        drop = o.level_vis - new_vis
        if drop > 0:
            if self.rule == "prorata" and o.level_vis > 0:
                o.queue_ahead -= drop * o.queue_ahead / o.level_vis
            elif self.rule == "front":
                o.queue_ahead -= drop
            # "back": nothing ahead of us moves
        o.queue_ahead = max(0.0, min(o.queue_ahead, new_vis))
        o.level_vis = new_vis


def run(events: pd.DataFrame, placements: pd.DataFrame, rule: str = "prorata",
        requote: bool = True) -> pd.DataFrame:
    """Simulate many passive orders in one pass over the event stream.

    ``events``: output of ``ofisim.data.merged_events``.
    ``placements``: columns tag, side (+1/-1), place_ts, life_ms and optionally
    self_in_book. Each order is placed at the best price on its side, using the
    latest book state at or before ``place_ts``.

    ``requote``: if True, an order is cancelled once a better price appears on
    its side (what a quoting strategy would do). If False it keeps resting,
    which matches how the synthetic probes behave.

    Returns the placements with fill_ts, end_reason, price and queue_ahead_at_place.
    """
    ev_ts = events.ts.values
    kind = events.kind.values
    bpx, bqty = events.bid_px.values, events.bid_qty.values
    apx, aqty = events.ask_px.values, events.ask_qty.values
    tpx, tqty, aggr = events.px.values, events.qty.values, events.aggressor.values
    seg = events.segment.values

    pl = placements.sort_values("place_ts").reset_index(drop=True)
    pl_ts = pl.place_ts.values
    sim = QueueSim(rule)
    done: List[SimOrder] = []
    active: List[SimOrder] = []
    j = 0
    last_q = None  # index of the latest quote event
    for i in range(len(ev_ts)):
        t = ev_ts[i]
        # Activate placements whose time has come, using the latest quote.
        while j < len(pl) and pl_ts[j] <= t:
            if last_q is not None and pl_ts[j] >= ev_ts[last_q]:
                side = int(pl.side[j])
                price = int(bpx[last_q] if side == 1 else apx[last_q])
                vis = float(bqty[last_q] if side == 1 else aqty[last_q])
                o = SimOrder(int(pl.tag[j]), side, price, int(pl_ts[j]), int(pl_ts[j] + pl.life_ms[j]),
                             vis, vis, bool(pl.get("self_in_book", pd.Series(False, index=pl.index))[j]))
                o.segment = seg[last_q]
                o.q0 = vis
                active.append(o)
            j += 1
        if not active:
            if kind[i] == 1:
                last_q = i
            continue
        still = []
        for o in active:
            if t > o.expire_ts:
                o.end_reason = "expired"
                done.append(o)
                continue
            if kind[i] == 0:  # trade
                # A trade by an aggressor on the other side can reach us.
                if aggr[i] != -o.side:
                    still.append(o)
                    continue
                px = tpx[i]
                through = (px < o.price) if o.side == 1 else (px > o.price)
                if through:
                    o.fill_ts, o.end_reason = int(t), "filled (trade-through)"
                    done.append(o)
                    continue
                if px == o.price:
                    q = float(tqty[i])
                    if q > o.queue_ahead:
                        o.fill_ts, o.end_reason = int(t), "filled"
                        done.append(o)
                        continue
                    o.queue_ahead -= q
                    o.level_vis = max(0.0, o.level_vis - q)
                still.append(o)
            else:  # book update
                if seg[i] != o.segment:
                    o.end_reason = "data gap"
                    done.append(o)
                    continue
                best_own = bpx[i] if o.side == 1 else apx[i]
                best_opp = apx[i] if o.side == 1 else bpx[i]
                if (best_opp <= o.price) if o.side == 1 else (best_opp >= o.price):
                    o.fill_ts, o.end_reason = int(t), "filled (crossed)"
                    done.append(o)
                    continue
                if (best_own > o.price) if o.side == 1 else (best_own < o.price):
                    if requote:
                        o.end_reason = "requoted (better price ahead)"
                        done.append(o)
                        continue
                    still.append(o)  # resting behind the touch; size there is unseen
                    continue
                if best_own == o.price:
                    vis = float(bqty[i] if o.side == 1 else aqty[i]) - (1 if o.self_in_book else 0)
                    sim._cancels(o, max(0.0, vis))
                else:  # our level vanished from the data: we are alone at a better price
                    o.queue_ahead, o.level_vis = 0.0, 0.0
                still.append(o)
        active = still
        if kind[i] == 1:
            last_q = i
    for o in active:
        o.end_reason = "end of data"
        done.append(o)

    res = pd.DataFrame([{"tag": o.tag, "price": o.price, "fill_ts": o.fill_ts,
                         "end_reason": o.end_reason, "queue_ahead_at_place": o.q0} for o in done])
    if res.empty:
        res = pd.DataFrame(columns=["tag", "price", "fill_ts", "end_reason", "queue_ahead_at_place"])
    return placements.merge(res, on="tag", how="left")
