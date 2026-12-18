"""Price-time priority limit order book with a matching engine.

Design rules
------------
* Prices are integer ticks and sizes are integer lots everywhere inside the
  engine. Conversion to and from decimals happens only at the edges
  (``ofisim.data``), so price comparisons are always exact.
* Each price level is a FIFO queue. It is an ``OrderedDict`` keyed by order id,
  which gives FIFO iteration and O(1) removal from anywhere in the queue.
* ``self._index`` maps every resting order id to its order, so a cancel finds
  its order in O(1).
* Each side keeps its prices in a ``SortedList``, so the best price is O(1) and
  adding or removing a price level is O(log n).

Time in force
-------------
* ``GTC``: match what crosses, rest the remainder.
* ``IOC``: match what crosses, cancel the remainder.
* ``FOK``: fill completely and immediately, or do nothing at all.

Not modelled: self-trade prevention, hidden or iceberg orders, auctions.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional

from sortedcontainers import SortedList


class Side(str, Enum):
    BUY = "buy"
    SELL = "sell"

    @property
    def opposite(self) -> "Side":
        return Side.SELL if self is Side.BUY else Side.BUY


class TIF(str, Enum):
    GTC = "GTC"
    IOC = "IOC"
    FOK = "FOK"


class OrderError(ValueError):
    """Raised for invalid orders and invalid cancels."""


@dataclass
class Order:
    order_id: int
    side: Side
    price: Optional[int]  # ticks; None for a market order
    qty: int  # original size in lots
    remaining: int
    seq: int  # arrival sequence number, the "time" in price-time priority
    owner: str = ""


@dataclass(frozen=True)
class Fill:
    taker_id: int
    maker_id: int
    taker_side: Side
    price: int  # ticks, always the resting (maker) price
    qty: int  # lots
    seq: int


@dataclass
class PriceLevel:
    price: int
    orders: "OrderedDict[int, Order]" = field(default_factory=OrderedDict)
    total: int = 0  # sum of remaining lots at this level

    def append(self, order: Order) -> None:
        self.orders[order.order_id] = order
        self.total += order.remaining

    def remove(self, order_id: int) -> Order:
        order = self.orders.pop(order_id)
        self.total -= order.remaining
        return order


class OrderBook:
    def __init__(self) -> None:
        self._levels: Dict[Side, Dict[int, PriceLevel]] = {Side.BUY: {}, Side.SELL: {}}
        self._prices: Dict[Side, SortedList] = {Side.BUY: SortedList(), Side.SELL: SortedList()}
        self._index: Dict[int, Order] = {}
        self._done: set = set()  # ids that were filled or cancelled
        self._seq = 0

    # ------------------------------------------------------------------ queries
    def best_bid(self) -> Optional[int]:
        p = self._prices[Side.BUY]
        return p[-1] if p else None

    def best_ask(self) -> Optional[int]:
        p = self._prices[Side.SELL]
        return p[0] if p else None

    def level_qty(self, side: Side, price: int) -> int:
        lvl = self._levels[side].get(price)
        return lvl.total if lvl else 0

    def depth(self, side: Side, n: int = 5) -> List[tuple]:
        """Top ``n`` levels as (price, total lots), best first."""
        prices = self._prices[side]
        chosen = list(reversed(prices[-n:])) if side is Side.BUY else list(prices[:n])
        return [(p, self._levels[side][p].total) for p in chosen]

    def queue_position(self, order_id: int) -> int:
        """Lots resting ahead of this order at its price level."""
        order = self._index.get(order_id)
        if order is None:
            raise OrderError(f"order {order_id} is not resting")
        ahead = 0
        for oid, o in self._levels[order.side][order.price].orders.items():
            if oid == order_id:
                return ahead
            ahead += o.remaining
        raise AssertionError("index and level out of sync")

    def get(self, order_id: int) -> Optional[Order]:
        return self._index.get(order_id)

    def __contains__(self, order_id: int) -> bool:
        return order_id in self._index

    # ------------------------------------------------------------------ helpers
    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def _check_new_id(self, order_id: int) -> None:
        if order_id in self._index or order_id in self._done:
            raise OrderError(f"duplicate order id {order_id}")

    @staticmethod
    def _check_qty(qty: int) -> None:
        if not isinstance(qty, int) or isinstance(qty, bool) or qty <= 0:
            raise OrderError(f"quantity must be a positive integer number of lots, got {qty!r}")

    @staticmethod
    def _crosses(side: Side, limit: Optional[int], resting_price: int) -> bool:
        if limit is None:
            return True
        return resting_price <= limit if side is Side.BUY else resting_price >= limit

    def _best_opposite(self, side: Side) -> Optional[int]:
        return self.best_ask() if side is Side.BUY else self.best_bid()

    def _available(self, side: Side, limit: Optional[int], need: int) -> int:
        """Lots on the opposite side that an order could take, capped at ``need``."""
        opp = side.opposite
        prices = self._prices[opp]
        it = iter(prices) if opp is Side.SELL else reversed(prices)
        total = 0
        for p in it:
            if not self._crosses(side, limit, p):
                break
            total += self._levels[opp][p].total
            if total >= need:
                break
        return total

    def _match(self, order: Order) -> List[Fill]:
        fills: List[Fill] = []
        opp = order.side.opposite
        while order.remaining > 0:
            best = self._best_opposite(order.side)
            if best is None or not self._crosses(order.side, order.price, best):
                break
            level = self._levels[opp][best]
            while order.remaining > 0 and level.orders:
                maker_id, maker = next(iter(level.orders.items()))
                traded = min(order.remaining, maker.remaining)
                maker.remaining -= traded
                level.total -= traded
                order.remaining -= traded
                fills.append(Fill(order.order_id, maker_id, order.side, best, traded, self._next_seq()))
                if maker.remaining == 0:
                    level.orders.popitem(last=False)
                    del self._index[maker_id]
                    self._done.add(maker_id)
            if not level.orders:
                del self._levels[opp][best]
                self._prices[opp].remove(best)
        return fills

    def _rest(self, order: Order) -> None:
        levels = self._levels[order.side]
        level = levels.get(order.price)
        if level is None:
            level = levels[order.price] = PriceLevel(order.price)
            self._prices[order.side].add(order.price)
        level.append(order)
        self._index[order.order_id] = order

    # ------------------------------------------------------------------ actions
    def add_limit(self, order_id: int, side: Side, price: int, qty: int,
                  tif: TIF = TIF.GTC, owner: str = "") -> List[Fill]:
        """Submit a limit order. Returns the fills it caused as the taker."""
        side, tif = Side(side), TIF(tif)
        self._check_new_id(order_id)
        self._check_qty(qty)
        if not isinstance(price, int) or isinstance(price, bool):
            raise OrderError(f"price must be an integer number of ticks, got {price!r}")
        order = Order(order_id, side, price, qty, qty, self._next_seq(), owner)
        if tif is TIF.FOK and self._available(side, price, qty) < qty:
            self._done.add(order_id)
            return []
        fills = self._match(order)
        if order.remaining > 0 and tif is TIF.GTC:
            self._rest(order)
        else:
            self._done.add(order_id)
        return fills

    def market(self, order_id: int, side: Side, qty: int, tif: TIF = TIF.IOC,
               owner: str = "") -> List[Fill]:
        """Market order. Must be IOC (fill what exists) or FOK (all or nothing)."""
        side, tif = Side(side), TIF(tif)
        if tif is TIF.GTC:
            raise OrderError("a market order cannot rest; use IOC or FOK")
        self._check_new_id(order_id)
        self._check_qty(qty)
        order = Order(order_id, side, None, qty, qty, self._next_seq(), owner)
        self._done.add(order_id)
        if tif is TIF.FOK and self._available(side, None, qty) < qty:
            return []
        return self._match(order)

    def cancel(self, order_id: int) -> int:
        """Cancel a resting order. Returns the lots removed.

        A partially filled order loses only its unfilled remainder; the fills
        it already had stand. Cancelling an unknown, fully filled or already
        cancelled order raises ``OrderError``.
        """
        order = self._index.get(order_id)
        if order is None:
            state = "already filled or cancelled" if order_id in self._done else "unknown"
            raise OrderError(f"cannot cancel order {order_id}: {state}")
        level = self._levels[order.side][order.price]
        level.remove(order_id)
        del self._index[order_id]
        self._done.add(order_id)
        if not level.orders:
            del self._levels[order.side][order.price]
            self._prices[order.side].remove(order.price)
        return order.remaining

    def reduce(self, order_id: int, new_remaining: int) -> None:
        """Shrink a resting order in place. It keeps its queue priority."""
        order = self._index.get(order_id)
        if order is None:
            raise OrderError(f"order {order_id} is not resting")
        if not 0 < new_remaining < order.remaining:
            raise OrderError("reduce must leave a smaller, positive remainder")
        level = self._levels[order.side][order.price]
        level.total -= order.remaining - new_remaining
        order.remaining = new_remaining

    # ------------------------------------------------------------------ checks
    def check_invariants(self) -> None:
        bb, ba = self.best_bid(), self.best_ask()
        assert bb is None or ba is None or bb < ba, "book is crossed"
        count = 0
        for side in Side:
            assert list(self._prices[side]) == sorted(self._levels[side]), "price index out of sync"
            for p, lvl in self._levels[side].items():
                assert lvl.orders, "empty level left in the book"
                assert lvl.total == sum(o.remaining for o in lvl.orders.values())
                for oid, o in lvl.orders.items():
                    assert o.remaining > 0 and o.price == p and o.side is side
                    assert self._index[oid] is o
                    count += 1
        assert count == len(self._index)
