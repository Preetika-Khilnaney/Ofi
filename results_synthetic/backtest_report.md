# OFI backtest: SYNTH

Recording: `data/synthetic.jsonl.gz`, 2.00 hours, 67,555 book updates, 29,554 trades, 0 data gaps. Windows of 1000 ms; the first 60% is training, every number below is from the last 40%. 1 tick = 0.5 in price.

> **Synthetic data.** This market is a zero-intelligence simulation with no informed traders, so it tests the code, not the market. Do not quote these numbers.

## 1. Signal

| Signal | Contemp. corr | Contemp. R² (OOS) | Corr h=1 | R² h=1 (OOS) | Corr h=5 |
|---|---|---|---|---|---|
| OFI / depth | 0.390 | 0.152 | 0.022 | 0.0001 | 0.007 |
| Trade imbalance / depth | 0.354 | 0.125 | 0.011 | -0.0010 | 0.033 |

OOS R² is measured against a zero forecast; negative means worse than predicting no change.

![contemporaneous](figures/contemporaneous.png)

![decay](figures/decay.png)

## 2. Thin versus thick book

| Book | Windows | Avg touch depth (lots) | Corr same window | Corr next window | Mean abs mid change |
|---|---|---|---|---|---|
| thin | 862 | 4.3 | 0.517 | 0.010 | 0.343 |
| middle | 963 | 8.0 | 0.349 | 0.038 | 0.199 |
| thick | 1055 | 13.3 | 0.290 | 0.025 | 0.102 |

## 3. Taker rule (cross the spread on a strong signal)

Signal thresholds are quantiles of OFI/depth in the training set. One position at a time.

| Tail | Horizon | Trades | Hit rate | Avg win | Avg loss | Payoff | Expectancy gross | Avg cost | Expectancy net |
|---|---|---|---|---|---|---|---|---|---|
| 5% | 1 | 310 | 0.161 | 0.71 | 0.88 | 0.81 | 0.032 | 1.14 | -1.110 |
| 5% | 5 | 204 | 0.275 | 1.03 | 1.03 | 1.00 | 0.020 | 1.13 | -1.113 |
| 10% | 1 | 533 | 0.165 | 0.80 | 0.78 | 1.02 | 0.043 | 1.15 | -1.111 |
| 10% | 5 | 288 | 0.274 | 1.03 | 0.99 | 1.04 | 0.031 | 1.15 | -1.118 |

All P&L in ticks per trade. Expectancy = hit rate × avg win − loss rate × avg loss (flat trades count as neither).

## 4. Passive quoting and adverse selection

5,760 one-lot quotes at the touch (one per side per window), each cancelled after 5000 ms or when a better price appears. Queue rule: prorata. Fill rate 0.615.

| Group | Fills | At fill | Markout 1 s | Markout 5 s | Markout 10 s |
|---|---|---|---|---|---|
| All fills | 3545 | 0.487 | 0.320 | 0.277 | 0.270 |
| Quoted with the flow | 1565 | 0.494 | 0.332 | 0.266 | 0.289 |
| Quoted against the flow | 1691 | 0.481 | 0.320 | 0.291 | 0.250 |
| Skip quotes against strong flow | 2949 | 0.490 | 0.322 | 0.279 | 0.287 |

Markout = mid after τ minus fill price, signed so positive is profit, in ticks. It includes the half spread earned at the fill.

![markouts](figures/markouts.png)

## 5. Queue model check against the matching engine

The synthetic market records where each probe order really sat in the queue and when it filled. The queue model sees only the public data and has to infer the same thing.

| Cancel rule | Probes | Predicted fill rate | True fill rate | Agreement | False fills | Missed fills | Median fill-time error (s) |
|---|---|---|---|---|---|---|---|
| prorata | 1350 | 0.874 | 0.881 | 0.981 | 8 | 18 | 0.00 |
| back | 1350 | 0.850 | 0.881 | 0.967 | 1 | 44 | 0.00 |
| front | 1350 | 0.883 | 0.881 | 0.981 | 14 | 12 | 0.00 |
