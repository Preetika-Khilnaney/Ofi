# Order Flow Imbalance: signal, queue model and backtest

Does the imbalance between buying and selling pressure at the top of the order
book predict where the price goes next? And if it does, is the edge big enough
to pay for trading on it?

This project answers that for the BTC perpetual future on Deribit, from
order-book and trade data recorded live. It has four parts:

1. **A price-time priority matching engine** (`ofisim/order_book.py`), tested
   against a simple reference implementation on 20,000 random operations.
2. **A recorder and an L2 book** (`scripts/record_deribit.py`, `ofisim/l2book.py`)
   that rebuild the order book from Deribit's incremental feed and detect
   missed messages using the exchange's change ids.
3. **A queue-position model** (`ofisim/queue_sim.py`). Public data shows how
   much size sits at a price, not where a given order is in the queue, so the
   model infers it. It is checked against the matching engine, which knows the
   true answer.
4. **A backtest** (`backtest.py`) that measures the signal out of sample, then
   tests two ways to use it: crossing the spread, and quoting passively.

## How it works

### The signal
Order Flow Imbalance (Cont, Kukanov and Stoikov, 2014) adds up, between two
book updates, how the best bid and best ask changed:

```
e = 1{Pb' ≥ Pb}·Qb' − 1{Pb' ≤ Pb}·Qb − 1{Pa' ≤ Pa}·Qa' + 1{Pa' ≥ Pa}·Qa
```

Size added to the bid, or removed from the ask, counts as buying pressure.
Summed over a clock window and divided by the typical size at the touch, it is
the signal.

### Why OFI rather than trade imbalance
Trade imbalance only sees market orders. OFI also sees limit orders being added
and cancelled, which is most of what happens in a book. A wall of bids being
pulled moves the price as surely as a market sell does, and only OFI sees it.
The backtest reports both, so the claim is tested and not assumed.

### What is measured, and how
* Mid-price changes over fixed clock windows (default 1 s), not "the next
  tick", so results don't depend on how often the feed updates.
* The first 60% of the recording, in time order, is for fitting. Every number
  reported comes from the last 40%. Thresholds come from the training part only.
* **Contemporaneous fit:** OFI in a window against the price move in that same
  window. This is expected to be strong; it is the mechanism, not a strategy.
* **Prediction:** OFI now against the move over the next 1 to 10 windows, with
  out-of-sample R² against a zero forecast, and how fast the link decays.
* **Thin versus thick book:** the same tests split into terciles by touch
  depth. The same imbalance should move a thin book further.
* **Taker rule:** buy or sell when OFI is in the top or bottom 5% or 10%, exit
  after h windows. Hit rate, average win and loss, payoff ratio and expectancy
  `p·W − (1−p)·L`, both before costs and after paying the spread on entry and exit.
* **Passive quoting:** quote one lot on each side at the touch every window,
  fill it through the queue model, and measure markouts (the mid 1, 5 and 10
  seconds after the fill, against the fill price). Fills are split by whether
  the quote was placed with or against the recent flow, which measures adverse
  selection directly.

### When the signal fails
Things the backtest is built to reveal, and the README of a real run should discuss:
* At horizons past a few seconds the correlation fades to nothing.
* A gross edge smaller than the spread cannot be traded by crossing it.
* Passive fills are adverse-selected: you are filled exactly when the price is
  about to move through you.
* Gaps in the data reset everything; windows spanning a gap are dropped.

## Checks on synthetic data

`ofisim/synthetic.py` runs a zero-intelligence market (Cont, Stoikov and Talreja,
2010) through the matching engine and writes it in Deribit's exact message
format. It also places probe orders and records where they really sat in the
queue and when they really filled. The results below come from two synthetic
markets and prove the **code** works. They say nothing about real markets.

**Queue model against the truth** (1,350 probes, 2 hours):

| Cancellation rule | Predicted fill rate | True fill rate | Agreement |
|---|---|---|---|
| Pro-rata (default) | 0.874 | 0.881 | 0.981 |
| All from behind (pessimistic) | 0.850 | 0.881 | 0.967 |
| All from in front (optimistic) | 0.883 | 0.881 | 0.981 |

**Negative check: pure noise.** With independent order flow, OFI explains moves
in the same window (correlation 0.39) but predicts nothing (0.02 one window
ahead), and the taker rule loses roughly the spread on every trade. The
backtest does not invent an edge.

**Positive check: persistent flow.** When market orders tend to repeat their
side (`--flow-persistence 0.8`), the backtest finds the predictability
(correlation 0.14 one window ahead, decaying over ten seconds) and a positive
gross edge, still smaller than the cost of crossing the spread.

Full outputs are in `results_synthetic/` and `results_synthetic_persistent/`.

## Running it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q                       # 33 tests

# Record real data (needs internet access to Deribit; no account or key)
python scripts/record_deribit.py --minutes 120 --out data/btc_perp.jsonl.gz

# Backtest it
python backtest.py data/btc_perp.jsonl.gz --out results

# Synthetic markets
python scripts/make_synthetic.py --hours 2
python backtest.py data/synthetic.jsonl.gz --probes data/synthetic_probes.csv --out results_synthetic
```

Options: `--window-ms` (default 1000), `--quote-life-ms` (default 5000),
`--queue-rule prorata|back|front`.

## Limitations
* Deribit's public book channel used here is batched every 100 ms, so very
  fast changes inside a batch are netted out. The raw channel needs an account.
* The queue model is checked on a synthetic market. Real cancellation patterns
  may differ, which is why all three cancellation rules are reported.
* Two hours is one market regime. Conclusions need several recordings on
  different days.
* Passive fills assume our one lot does not change anyone else's behaviour.
* There are no fees in the P&L. Deribit charges takers and pays or charges
  makers depending on the instrument; add them before drawing conclusions.

## References
* Cont, Kukanov, Stoikov (2014). The price impact of order book events. *Journal of Financial Econometrics*.
* Cont, Stoikov, Talreja (2010). A stochastic model for order book dynamics. *Operations Research*.
