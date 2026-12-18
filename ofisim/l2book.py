"""Level-2 market-data book rebuilt from Deribit snapshot and change messages.

This is not the matching engine. Public market data has no order ids, only the
total size at each price, so it is kept as {price ticks: lots} per side.

Each change message carries ``prev_change_id``. If it does not equal the last
``change_id`` applied, a message was lost and the book can no longer be
trusted; ``GapError`` is raised and the caller must wait for a new snapshot.
"""

from __future__ import annotations

from typing import Optional, Tuple

from sortedcontainers import SortedDict


class GapError(RuntimeError):
    pass


class L2Book:
    def __init__(self, tick_size: float, lot_size: float):
        self.tick_size = tick_size
        self.lot_size = lot_size
        self.bids: SortedDict = SortedDict()
        self.asks: SortedDict = SortedDict()
        self.change_id: Optional[int] = None

    # Decimal -> integer conversion happens here and nowhere else.
    def to_ticks(self, price: float) -> int:
        t = round(price / self.tick_size)
        if abs(t * self.tick_size - price) > 1e-6 * max(1.0, abs(price)):
            raise ValueError(f"price {price} is not a multiple of tick {self.tick_size}")
        return t

    def to_lots(self, amount: float) -> int:
        return int(round(amount / self.lot_size))

    def _apply_side(self, book: SortedDict, rows) -> None:
        for action, price, amount in rows:
            p = self.to_ticks(price)
            if action == "delete" or amount == 0:
                book.pop(p, None)
            else:  # "new" or "change"
                book[p] = self.to_lots(amount)

    def apply(self, msg: dict) -> None:
        if msg["type"] == "snapshot":
            self.bids.clear()
            self.asks.clear()
        else:
            if self.change_id is None or msg.get("prev_change_id") != self.change_id:
                expected = self.change_id
                self.change_id = None
                raise GapError(f"expected prev_change_id {expected}, got {msg.get('prev_change_id')}")
        self._apply_side(self.bids, msg.get("bids", []))
        self._apply_side(self.asks, msg.get("asks", []))
        self.change_id = msg["change_id"]

    @property
    def ready(self) -> bool:
        return self.change_id is not None and bool(self.bids) and bool(self.asks)

    def best(self) -> Tuple[int, int, int, int]:
        bp, bq = self.bids.peekitem(-1)
        ap, aq = self.asks.peekitem(0)
        return bp, bq, ap, aq

    def depth_sum(self, n: int = 5) -> Tuple[int, int]:
        nb = min(n, len(self.bids))
        na = min(n, len(self.asks))
        b = sum(self.bids.peekitem(-i - 1)[1] for i in range(nb))
        a = sum(self.asks.peekitem(i)[1] for i in range(na))
        return b, a

    def qty_at(self, side: str, price: int) -> int:
        return (self.bids if side == "buy" else self.asks).get(price, 0)
