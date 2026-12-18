import random

import pytest

from ofisim.order_book import TIF, Fill, OrderBook, OrderError, Side

B, S = Side.BUY, Side.SELL


def test_resting_orders_and_best_prices():
    ob = OrderBook()
    assert ob.add_limit(1, B, 100, 5) == []
    assert ob.add_limit(2, S, 103, 4) == []
    ob.add_limit(3, B, 101, 2)
    assert ob.best_bid() == 101 and ob.best_ask() == 103
    assert ob.depth(B) == [(101, 2), (100, 5)]
    ob.check_invariants()


def test_price_then_time_priority():
    ob = OrderBook()
    ob.add_limit(1, S, 101, 3)
    ob.add_limit(2, S, 100, 2)
    ob.add_limit(3, S, 100, 4)  # same price as 2 but later
    fills = ob.add_limit(4, B, 101, 7)
    assert [(f.maker_id, f.price, f.qty) for f in fills] == [(2, 100, 2), (3, 100, 4), (1, 101, 1)]
    assert ob.get(1).remaining == 2
    ob.check_invariants()


def test_crossing_limit_trades_at_resting_price_and_rests_remainder():
    ob = OrderBook()
    ob.add_limit(1, S, 100, 3)
    fills = ob.add_limit(2, B, 105, 5)
    assert fills == [Fill(2, 1, B, 100, 3, fills[0].seq)]
    assert ob.best_bid() == 105 and ob.level_qty(B, 105) == 2 and ob.best_ask() is None


def test_ioc_limit_does_not_rest():
    ob = OrderBook()
    ob.add_limit(1, S, 100, 3)
    fills = ob.add_limit(2, B, 100, 5, TIF.IOC)
    assert sum(f.qty for f in fills) == 3
    assert ob.best_bid() is None and 2 not in ob


def test_fok_is_all_or_nothing():
    ob = OrderBook()
    ob.add_limit(1, S, 100, 3)
    ob.add_limit(2, S, 101, 3)
    assert ob.add_limit(3, B, 100, 4, TIF.FOK) == []  # only 3 lots at or below 100
    assert ob.level_qty(S, 100) == 3
    assert sum(f.qty for f in ob.add_limit(4, B, 101, 6, TIF.FOK)) == 6
    assert ob.best_ask() is None


def test_market_orders():
    ob = OrderBook()
    ob.add_limit(1, B, 99, 2)
    ob.add_limit(2, B, 98, 2)
    fills = ob.market(3, S, 3)
    assert [(f.price, f.qty) for f in fills] == [(99, 2), (98, 1)]
    assert ob.market(4, S, 10, TIF.FOK) == []  # only 1 lot left
    assert sum(f.qty for f in ob.market(5, S, 10)) == 1  # IOC takes what exists
    with pytest.raises(OrderError):
        ob.market(6, S, 1, TIF.GTC)


def test_cancel_partially_filled_removes_only_remainder():
    ob = OrderBook()
    ob.add_limit(1, S, 100, 5)
    ob.add_limit(2, B, 100, 2)  # fills 2 of order 1
    assert ob.cancel(1) == 3
    assert ob.best_ask() is None
    with pytest.raises(OrderError, match="already filled or cancelled"):
        ob.cancel(1)


def test_cancel_rejects_filled_and_unknown():
    ob = OrderBook()
    ob.add_limit(1, S, 100, 2)
    ob.add_limit(2, B, 100, 2)
    with pytest.raises(OrderError, match="already filled"):
        ob.cancel(1)
    with pytest.raises(OrderError, match="unknown"):
        ob.cancel(99)


def test_cancel_from_middle_of_queue_keeps_fifo():
    ob = OrderBook()
    for oid in (1, 2, 3):
        ob.add_limit(oid, B, 100, 1)
    ob.cancel(2)
    assert ob.queue_position(3) == 1
    fills = ob.market(9, S, 2)
    assert [f.maker_id for f in fills] == [1, 3]


def test_reduce_keeps_priority():
    ob = OrderBook()
    ob.add_limit(1, B, 100, 5)
    ob.add_limit(2, B, 100, 1)
    ob.reduce(1, 2)
    assert ob.queue_position(2) == 2
    assert [f.maker_id for f in ob.market(3, S, 1)] == [1]


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "3"])
def test_rejects_bad_quantities(bad):
    with pytest.raises(OrderError):
        OrderBook().add_limit(1, B, 100, bad)


def test_rejects_float_price_and_duplicate_ids():
    ob = OrderBook()
    with pytest.raises(OrderError):
        ob.add_limit(1, B, 100.5, 1)
    ob.add_limit(2, B, 100, 1)
    with pytest.raises(OrderError):
        ob.add_limit(2, B, 100, 1)


# ---------------------------------------------------------------------------
# Randomised comparison against a deliberately simple reference engine.


class NaiveBook:
    """Obviously-correct O(n) engine: one list of resting orders."""

    def __init__(self):
        self.orders = []  # dicts with id, side, price, rem, seq
        self.seq = 0

    def _key(self, o, side):
        return (o["price"], o["seq"]) if side is S else (-o["price"], o["seq"])

    def add(self, oid, side, price, qty, tif):
        self.seq += 1
        opp = [o for o in self.orders if o["side"] is side.opposite and
               (price is None or (o["price"] <= price if side is B else o["price"] >= price))]
        opp.sort(key=lambda o: self._key(o, side.opposite))
        if tif is TIF.FOK and sum(o["rem"] for o in opp) < qty:
            return []
        fills, rem = [], qty
        for o in opp:
            if rem == 0:
                break
            t = min(rem, o["rem"])
            o["rem"] -= t
            rem -= t
            fills.append((oid, o["id"], o["price"], t))
        self.orders = [o for o in self.orders if o["rem"] > 0]
        if rem and tif is TIF.GTC:
            self.orders.append(dict(id=oid, side=side, price=price, rem=rem, seq=self.seq))
        return fills

    def cancel(self, oid):
        for o in self.orders:
            if o["id"] == oid:
                self.orders.remove(o)
                return o["rem"]
        return None

    def state(self):
        out = {}
        for o in self.orders:
            out[(o["side"], o["price"])] = out.get((o["side"], o["price"]), 0) + o["rem"]
        return out


@pytest.mark.parametrize("seed", range(5))
def test_random_operations_match_reference(seed):
    rng = random.Random(seed)
    ob, ref = OrderBook(), NaiveBook()
    live = []
    for oid in range(1, 4001):
        r = rng.random()
        if r < 0.25 and live:
            victim = live.pop(rng.randrange(len(live)))
            expect = ref.cancel(victim)
            if expect is None:
                with pytest.raises(OrderError):
                    ob.cancel(victim)
            else:
                assert ob.cancel(victim) == expect
            continue
        side = rng.choice([B, S])
        qty = rng.randint(1, 6)
        if r < 0.35:
            tif = rng.choice([TIF.IOC, TIF.FOK])
            got = ob.market(oid, side, qty, tif)
            want = ref.add(oid, side, None, qty, tif)
        else:
            price = rng.randint(95, 105)
            tif = rng.choice([TIF.GTC] * 4 + [TIF.IOC, TIF.FOK])
            got = ob.add_limit(oid, side, price, qty, tif)
            want = ref.add(oid, side, price, qty, tif)
            if tif is TIF.GTC:
                live.append(oid)
        assert [(f.taker_id, f.maker_id, f.price, f.qty) for f in got] == want
        if oid % 97 == 0:
            ob.check_invariants()
            mine = {}
            for s in Side:
                for p, q in ob.depth(s, 1000):
                    mine[(s, p)] = q
            assert mine == ref.state()
