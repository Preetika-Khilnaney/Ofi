# OFI backtest: SYNTH

Recording: `data/synthetic_persistent.jsonl.gz`, 2.00 hours, 67,442 book updates, 29,235 trades, 0 data gaps. Windows of 1000 ms; the first 60% is training, every number below is from the last 40%. 1 tick = 0.5 in price.

> **Synthetic data.** This market is a zero-intelligence simulation with no informed traders, so it tests the code, not the market. Do not quote these numbers.

## 1. Signal

| Signal | Contemp. corr | Contemp. R² (OOS) | Corr h=1 | R² h=1 (OOS) | Corr h=5 |
|---|---|---|---|---|---|
| OFI / depth | 0.531 | 0.282 | 0.141 | 0.0190 | 0.134 |
| Trade imbalance / depth | 0.507 | 0.258 | 0.199 | 0.0397 | 0.184 |

OOS R² is measured against a zero forecast; negative means worse than predicting no change.

![contemporaneous](figures/contemporaneous.png)

![decay](figures/decay.png)

## 2. Thin versus thick book

| Book | Windows | Avg touch depth (lots) | Corr same window | Corr next window | Mean abs mid change |
|---|---|---|---|---|---|
| thin | 1005 | 4.2 | 0.630 | 0.152 | 0.397 |
| middle | 959 | 7.8 | 0.496 | 0.126 | 0.218 |
| thick | 916 | 13.1 | 0.449 | 0.149 | 0.141 |

## 3. Taker rule (cross the spread on a strong signal)

Signal thresholds are quantiles of OFI/depth in the training set. One position at a time.

| Tail | Horizon | Trades | Hit rate | Avg win | Avg loss | Payoff | Expectancy gross | Avg cost | Expectancy net |
|---|---|---|---|---|---|---|---|---|---|
| 5% | 1 | 313 | 0.284 | 0.72 | 0.73 | 0.98 | 0.104 | 1.23 | -1.121 |
| 5% | 5 | 206 | 0.466 | 1.19 | 1.11 | 1.07 | 0.328 | 1.21 | -0.883 |
| 10% | 1 | 620 | 0.269 | 0.77 | 0.75 | 1.03 | 0.117 | 1.21 | -1.090 |
| 10% | 5 | 320 | 0.441 | 1.19 | 1.16 | 1.03 | 0.259 | 1.22 | -0.956 |

All P&L in ticks per trade. Expectancy = hit rate × avg win − loss rate × avg loss (flat trades count as neither).

## 4. Passive quoting and adverse selection

5,760 one-lot quotes at the touch (one per side per window), each cancelled after 5000 ms or when a better price appears. Queue rule: prorata. Fill rate 0.545.

| Group | Fills | At fill | Markout 1 s | Markout 5 s | Markout 10 s |
|---|---|---|---|---|---|
| All fills | 3139 | 0.480 | 0.138 | -0.036 | -0.009 |
| Quoted with the flow | 1197 | 0.501 | 0.175 | -0.024 | -0.044 |
| Quoted against the flow | 1749 | 0.467 | 0.104 | -0.047 | 0.001 |
| Skip quotes against strong flow | 2580 | 0.487 | 0.158 | -0.029 | -0.025 |

Markout = mid after τ minus fill price, signed so positive is profit, in ticks. It includes the half spread earned at the fill.

![markouts](figures/markouts.png)
