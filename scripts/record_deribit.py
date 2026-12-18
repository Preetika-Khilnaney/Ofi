"""Record Deribit public order-book and trade data to a gzipped JSON-lines file.

Usage (run on a machine with normal internet access):

    python scripts/record_deribit.py --minutes 120 --out data/btc_perp.jsonl.gz

Channels (public, no API key):
    book.<instrument>.100ms    full-depth book: one snapshot, then grouped changes
    trades.<instrument>.100ms  trades, grouped per 100 ms

The 100 ms channels are the finest book data Deribit gives without logging in,
so OFI is measured between 100 ms book states, not on every single update.

Gaps: every change message names the change it follows (``prev_change_id``).
If one is missing, the recorder writes a ``gap`` line and resubscribes to get a
fresh snapshot. It also writes a ``gap`` line after any reconnect.
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import os
import json
import time

import websockets

URL = "wss://www.deribit.com/ws/api/v2"


class Recorder:
    def __init__(self, instrument: str, out: str, minutes: float):
        self.instrument = instrument
        self.book_ch = f"book.{instrument}.100ms"
        self.trades_ch = f"trades.{instrument}.100ms"
        self.end = time.time() + minutes * 60
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        # Append, so a second run adds to the same file; the loader treats the
        # restart as a data gap.
        self.f = gzip.open(out, "at")
        self.last_change = None
        self.counts = {"book": 0, "trades": 0, "gap": 0}
        self._id = 0

    def write(self, obj: dict) -> None:
        self.f.write(json.dumps(obj, separators=(",", ":")) + "\n")

    def gap(self, reason: str) -> None:
        self.last_change = None
        self.counts["gap"] += 1
        self.write({"ch": "gap", "recv_ms": int(time.time() * 1000), "reason": reason})

    async def send(self, ws, method: str, params: dict) -> None:
        self._id += 1
        await ws.send(json.dumps({"jsonrpc": "2.0", "id": self._id, "method": method, "params": params}))

    async def session(self) -> None:
        async with websockets.connect(URL, max_size=None, ping_interval=20) as ws:
            await self.send(ws, "public/get_instrument", {"instrument_name": self.instrument})
            await self.send(ws, "public/set_heartbeat", {"interval": 30})
            await self.send(ws, "public/subscribe", {"channels": [self.book_ch, self.trades_ch]})
            last_flush = time.time()
            while time.time() < self.end:
                raw = await asyncio.wait_for(ws.recv(), timeout=60)
                msg = json.loads(raw)
                if "error" in msg:
                    raise RuntimeError(f"Deribit error: {msg['error']}")
                result = msg.get("result")
                if isinstance(result, dict) and "tick_size" in result:
                    self.write({"ch": "meta", "instrument": self.instrument,
                                "tick_size": result["tick_size"],
                                "lot_size": result.get("contract_size", 1),
                                "recorded_from": int(time.time() * 1000)})
                    continue
                method = msg.get("method")
                if method == "heartbeat":
                    if msg["params"].get("type") == "test_request":
                        await self.send(ws, "public/test", {})
                    continue
                if method != "subscription":
                    continue
                ch, data = msg["params"]["channel"], msg["params"]["data"]
                recv_ms = int(time.time() * 1000)
                if ch == self.book_ch:
                    if data["type"] == "change" and data.get("prev_change_id") != self.last_change:
                        self.gap("missed book change")
                        await self.send(ws, "public/unsubscribe", {"channels": [self.book_ch]})
                        await self.send(ws, "public/subscribe", {"channels": [self.book_ch]})
                        continue
                    self.last_change = data["change_id"]
                    self.counts["book"] += 1
                    self.write({"ch": "book", "recv_ms": recv_ms, "data": data})
                elif ch == self.trades_ch:
                    self.counts["trades"] += len(data)
                    self.write({"ch": "trades", "recv_ms": recv_ms, "data": data})
                if time.time() - last_flush > 5:
                    self.f.flush()
                    last_flush = time.time()
                    left = (self.end - time.time()) / 60
                    print(f"\rbook msgs {self.counts['book']:>8}  trades {self.counts['trades']:>7}  "
                          f"gaps {self.counts['gap']}  {left:5.1f} min left", end="", flush=True)

    async def run(self) -> None:
        backoff = 1
        while time.time() < self.end:
            try:
                await self.session()
            except (OSError, asyncio.TimeoutError, websockets.WebSocketException) as e:
                self.gap(f"connection lost: {e!r}")
                print(f"\nreconnecting in {backoff}s after {e!r}")
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 60)
            else:
                backoff = 1
        self.f.close()
        print(f"\ndone: {self.counts}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instrument", default="BTC-PERPETUAL")
    ap.add_argument("--minutes", type=float, default=120)
    ap.add_argument("--out", default="data/btc_perp.jsonl.gz")
    a = ap.parse_args()
    rec = Recorder(a.instrument, a.out, a.minutes)
    try:
        asyncio.run(rec.run())
    except KeyboardInterrupt:
        print("\nstopped early; the file is still usable")
    finally:
        if not rec.f.closed:
            rec.f.close()


if __name__ == "__main__":
    main()
