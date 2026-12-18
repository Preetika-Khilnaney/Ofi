"""Synthetic market: random order flow through the real matching engine.

The order flow follows the zero-intelligence model of Cont, Stoikov and
Talreja (2010): limit orders arrive at a distance of i ticks from the opposite
best price at rate A / i**alpha, market orders arrive at rate mu, and every
resting order is cancelled at rate theta. Nobody in it is informed, so any
predictive power found in this market comes from queue mechanics alone.

The output has exactly the format of a Deribit recording (100 ms book changes
and trades, the same tick and lot sizes), so the analysis code cannot tell the
two apart.

Probes: at regular intervals a real 1-lot order is placed at the best price
and cancelled after a fixed time. Because the engine knows the true queue
position and the true fill time of each probe, the probes are the ground truth
for checking the queue model in ``ofisim.queue_sim``, which only sees what a
real backtest sees: 100 ms book states and trades.
"""

from __future__ import annotations

import gzip
import json
import random
from dataclasses import dataclass

import pandas as pd

from .order_book import OrderBook, Side, TIF

TICK = 0.5
LOT = 10


@dataclass
class ZIParams:
    hours: float = 2.0
    levels: int = 20
    limit_rate: float = 1.5  # A: per side, at 1 tick from the opposite best
    alpha: float = 0.8
    market_rate: float = 1.4  # per side
    cancel_rate: float = 0.1  # per resting order
    start_price: int = 200_000  # ticks
    seed: int = 7
    bucket_ms: int = 100
    probe_every_s: float = 4.0
    probe_life_s: float = 10.0
    # 0 = market order sides are independent (pure zero-intelligence).
    # Above 0, each market order repeats the previous one's side with
    # probability (1 + flow_persistence) / 2. Real order flow is persistent
    # (large orders are split up), and this is a known source of short-term
    # predictability, so it serves as a positive control for the backtest.
    flow_persistence: float = 0.0


def _size(rng: random.Random) -> int:
    n = 1
    while rng.random() < 0.45 and n < 20:
        n += 1
    return n


def simulate(out_path: str, probes_path: str, p: ZIParams = ZIParams()) -> dict:
    rng = random.Random(p.seed)
    ob = OrderBook()
    live: list = []
    pos: dict = {}
    oid = 0

    def track(i):
        pos[i] = len(live)
        live.append(i)

    def untrack(i):
        j = pos.pop(i, None)
        if j is None:
            return
        last = live.pop()
        if last != i:
            live[j] = last
            pos[last] = j

    # Initial book: a few orders on each of the first `levels` ticks.
    for i in range(1, p.levels + 1):
        for side, px in ((Side.BUY, p.start_price - i), (Side.SELL, p.start_price + i)):
            for _ in range(2):
                oid += 1
                ob.add_limit(oid, side, px, _size(rng))
                track(oid)

    w_lim = [p.limit_rate / i ** p.alpha for i in range(1, p.levels + 1)]
    lim_total = sum(w_lim)
    last_bid, last_ask = ob.best_bid(), ob.best_ask()

    f = gzip.open(out_path, "wt")
    f.write(json.dumps({"ch": "meta", "instrument": "SYNTH", "tick_size": TICK, "lot_size": LOT,
                        "model": "zero-intelligence (Cont-Stoikov-Talreja)" + (" with persistent order flow" if p.flow_persistence > 0 else ""), "params": p.__dict__}) + "\n")

    published: dict = {Side.BUY: {}, Side.SELL: {}}
    touched = {Side.BUY: set(), Side.SELL: set()}
    bucket_trades: list = []
    change_id = 0

    def publish(ts_ms: int, snapshot: bool) -> None:
        nonlocal change_id
        msg = {"type": "snapshot" if snapshot else "change", "timestamp": ts_ms}
        for side, key in ((Side.BUY, "bids"), (Side.SELL, "asks")):
            rows = []
            prices = (set(published[side]) | set(p_ for p_, _ in ob.depth(side, 10_000))) if snapshot \
                else touched[side]
            for px in sorted(prices):
                now = ob.level_qty(side, px)
                before = published[side].get(px, 0)
                if snapshot:
                    if now:
                        rows.append(["new", px * TICK, now * LOT])
                elif now != before:
                    rows.append(["delete" if now == 0 else ("new" if before == 0 else "change"),
                                 px * TICK, now * LOT])
                if now:
                    published[side][px] = now
                else:
                    published[side].pop(px, None)
            touched[side].clear()
            msg[key] = rows
        if not snapshot and not msg["bids"] and not msg["asks"]:
            return
        if not snapshot:
            msg["prev_change_id"] = change_id
        change_id += 1
        msg["change_id"] = change_id
        f.write(json.dumps({"ch": "book", "data": msg}) + "\n")

    t = 0.0
    end = p.hours * 3600
    next_bucket = p.bucket_ms / 1000
    publish(0, snapshot=True)

    probe = None  # dict for the live probe
    probe_rows = []
    next_probe = p.probe_every_s
    probe_side = Side.BUY

    def handle_fills(fills, ts):
        nonlocal probe
        for fl in fills:
            bucket_trades.append({"timestamp": int(ts * 1000), "price": fl.price * TICK,
                                  "amount": fl.qty * LOT, "direction": fl.taker_side.value})
            touched[fl.taker_side.opposite].add(fl.price)
            if ob.get(fl.maker_id) is None:
                untrack(fl.maker_id)
            if probe and fl.maker_id == probe["id"] and ob.get(fl.maker_id) is None:
                probe["fill_ms"] = int(ts * 1000)
                probe_rows.append(probe)
                probe = None

    last_mkt = None
    while t < end:
        rate = 2 * lim_total + 2 * p.market_rate + p.cancel_rate * len(live)
        t += rng.expovariate(rate)
        while t >= next_bucket:
            ts_pub = int(next_bucket * 1000)
            if bucket_trades:
                f.write(json.dumps({"ch": "trades", "data": bucket_trades}) + "\n")
                bucket_trades = []
            publish(ts_pub, snapshot=False)
            next_bucket += p.bucket_ms / 1000

        # Probe management happens between market events.
        if probe and t - probe["place_ms"] / 1000 >= p.probe_life_s:
            ob.cancel(probe["id"])
            touched[probe["side_enum"]].add(probe["price"])
            probe["fill_ms"] = None
            probe_rows.append(probe)
            probe = None
        if probe is None and t >= next_probe:
            best = ob.best_bid() if probe_side is Side.BUY else ob.best_ask()
            if best is not None:
                oid += 1
                ahead = ob.level_qty(probe_side, best)
                ob.add_limit(oid, probe_side, best, 1, owner="probe")
                touched[probe_side].add(best)
                probe = {"id": oid, "side": probe_side.value, "side_enum": probe_side, "price": best,
                         "place_ms": int(t * 1000), "true_queue_ahead": ahead}
            probe_side = probe_side.opposite
            next_probe = t + p.probe_every_s

        u = rng.random() * rate
        bb, ba = ob.best_bid(), ob.best_ask()
        last_bid = bb if bb is not None else last_bid
        last_ask = ba if ba is not None else last_ask
        if u < 2 * lim_total:
            side = Side.BUY if u < lim_total else Side.SELL
            r = (u % lim_total)
            i = 0
            while r >= w_lim[i]:
                r -= w_lim[i]
                i += 1
            dist = i + 1
            px = last_ask - dist if side is Side.BUY else last_bid + dist
            oid += 1
            fills = ob.add_limit(oid, side, px, _size(rng))
            touched[side].add(px)
            handle_fills(fills, t)
            if ob.get(oid) is not None:
                track(oid)
        elif u < 2 * lim_total + 2 * p.market_rate:
            side = Side.BUY if u < 2 * lim_total + p.market_rate else Side.SELL
            if p.flow_persistence > 0:
                if last_mkt is not None and rng.random() < p.flow_persistence:
                    side = last_mkt
                last_mkt = side
            oid += 1
            handle_fills(ob.market(oid, side, _size(rng), TIF.IOC), t)
        elif live:
            victim = live[rng.randrange(len(live))]
            o = ob.get(victim)
            if probe and victim == probe["id"]:
                continue
            touched[o.side].add(o.price)
            ob.cancel(victim)
            untrack(victim)

    f.close()
    rows = pd.DataFrame([{k: v for k, v in r.items() if k != "side_enum"} for r in probe_rows])
    rows.to_csv(probes_path, index=False)
    return {"orders": oid, "probes": len(rows), "end_bid": ob.best_bid(), "end_ask": ob.best_ask()}
