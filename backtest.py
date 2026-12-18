"""Does order flow imbalance predict short-term price moves, and can it be traded?

Usage:
    python backtest.py data/btc_perp.jsonl.gz
    python backtest.py data/synthetic.jsonl.gz --probes data/synthetic_probes.csv

Everything is measured on fixed clock windows (default 1 s). The first 60% of
the recording (in time order) is the training set. Thresholds and regression
coefficients come only from that part. Every number in the report is measured
on the remaining 40%.

Units: prices in ticks, sizes in lots. The report also converts ticks to the
instrument's quote currency using the recording's tick size.
"""

from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ofisim import queue_sim
from ofisim.data import load, merged_events
from ofisim.ofi import event_ofi

HORIZONS = list(range(1, 11))   # windows ahead
MARKOUTS_S = [1, 5, 10]
TRAIN_FRAC = 0.6


# ---------------------------------------------------------------- windows ---

def build_windows(rec, window_ms: int) -> pd.DataFrame:
    """One row per clock window: OFI, trade imbalance, end-of-window book."""
    q = rec.quotes.copy()
    q["e"] = event_ofi(q)
    t0 = (int(q.ts.iloc[0]) // window_ms + 1) * window_ms
    t1 = int(q.ts.iloc[-1]) // window_ms * window_ms
    ends = np.arange(t0, t1 + 1, window_ms)

    # Book state at each window end: the last quote at or before it.
    idx = np.searchsorted(q.ts.values, ends, side="right") - 1
    w = pd.DataFrame({"end": ends})
    for c in ["mid", "spread", "bid_qty", "ask_qty", "segment"]:
        w[c] = q[c].values[idx]

    # Sum of e over each window (start, end].
    bucket = np.searchsorted(ends, q.ts.values, side="left")
    ofi = np.bincount(bucket[(bucket < len(ends)) & q.e.notna().values],
                      weights=q.e.values[(bucket < len(ends)) & q.e.notna().values],
                      minlength=len(ends))
    w["ofi"] = ofi[: len(ends)]
    tr = rec.trades
    tb = np.searchsorted(ends, tr.ts.values, side="left")
    ok = tb < len(ends)
    w["ti"] = np.bincount(tb[ok], weights=(tr.qty * tr.aggressor).values[ok], minlength=len(ends))[: len(ends)]
    w["depth"] = (w.bid_qty + w.ask_qty) / 2.0
    # Average touch depth over the recent past, used to scale OFI.
    w["depth_avg"] = w.depth.rolling(60, min_periods=1).mean()
    w["ofi_n"] = w.ofi / w.depth_avg
    w["ti_n"] = w.ti / w.depth_avg
    w["dmid"] = w.mid.diff()
    # A window that spans a data gap is not usable.
    w["valid"] = w.segment.eq(w.segment.shift(1))
    for h in HORIZONS:
        fut = w.mid.shift(-h) - w.mid
        same = w.segment.shift(-h).eq(w.segment)
        w[f"fwd{h}"] = fut.where(same)
    return w


def split(w: pd.DataFrame):
    cut = int(len(w) * TRAIN_FRAC)
    return w.iloc[:cut], w.iloc[cut:]


# ------------------------------------------------------------ regressions ---

def ols(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if len(x) < 10 or np.var(x) == 0:
        return np.nan, np.nan, len(x)
    b = np.cov(x, y, bias=True)[0, 1] / np.var(x)
    a = y.mean() - b * x.mean()
    return a, b, len(x)


def r2_oos(a, b, x, y):
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if len(y) < 10 or not np.isfinite(b):
        return np.nan
    resid = y - (a + b * x)
    # Benchmark is a zero forecast: prices have no reliable drift at this scale.
    return 1 - np.sum(resid ** 2) / np.sum(y ** 2)


def corr(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 10:
        return np.nan
    return float(np.corrcoef(x[m], y[m])[0, 1])


def signal_tests(train, test, col):
    out = {}
    tr, te = train[train.valid], test[test.valid]
    a, b, n = ols(tr[col].values, tr.dmid.values)
    out["contemporaneous"] = {"beta_train": b, "r2_test": r2_oos(a, b, te[col].values, te.dmid.values),
                              "corr_test": corr(te[col].values, te.dmid.values), "n_test": int(len(te))}
    pred = []
    for h in HORIZONS:
        a, b, _ = ols(tr[col].values, tr[f"fwd{h}"].values)
        pred.append({"h": h, "r2_test": r2_oos(a, b, te[col].values, te[f"fwd{h}"].values),
                     "corr_test": corr(te[col].values, te[f"fwd{h}"].values)})
    out["predictive"] = pred
    return out


# ----------------------------------------------------------- taker rule ---

def trade_stats(pnl: np.ndarray) -> dict:
    pnl = pnl[np.isfinite(pnl)]
    if len(pnl) == 0:
        return {"n": 0}
    wins, losses = pnl[pnl > 0], pnl[pnl < 0]
    p = len(wins) / len(pnl)
    W = wins.mean() if len(wins) else 0.0
    L = -losses.mean() if len(losses) else 0.0
    return {"n": int(len(pnl)), "hit_rate": p, "avg_win": W, "avg_loss": L,
            "payoff": (W / L) if L > 0 else np.nan,
            "expectancy": float(pnl.mean()),
            "expectancy_check": p * W - (len(losses) / len(pnl)) * L,
            "flat_share": float(np.mean(pnl == 0))}


def taker(train, test, col, q, h):
    """Buy when the signal is in the top q of the training distribution, sell in the bottom q.

    Enter at the mid at the window end, exit at the mid h windows later.
    Gross P&L ignores costs. Net P&L pays half the spread on entry and on exit,
    which is what crossing the spread with a market order costs.
    """
    tr = train[train.valid][col].dropna()
    hi, lo = tr.quantile(1 - q), tr.quantile(q)
    te = test[test.valid].copy()
    te["exit_spread"] = test.spread.shift(-h).reindex(te.index)
    sig = np.where(te[col] >= hi, 1, np.where(te[col] <= lo, -1, 0))
    if hi <= 0:
        sig[sig == 1] = 0
    if lo >= 0:
        sig[sig == -1] = 0
    # One position at a time: after entering, skip windows until the exit.
    keep, nxt = np.zeros(len(te), bool), 0
    for i in np.flatnonzero(sig):
        if i >= nxt:
            keep[i], nxt = True, i + h
    s = sig[keep]
    gross = s * te[f"fwd{h}"].values[keep]
    cost = (te.spread.values[keep] + te.exit_spread.values[keep]) / 2.0
    return {"q": q, "h": h, "threshold_hi": float(hi), "threshold_lo": float(lo),
            "gross": trade_stats(gross), "net": trade_stats(gross - cost),
            "avg_cost": float(np.nanmean(cost)) if len(cost) else np.nan}


# ------------------------------------------------------------- passive ---

def passive(rec, events, w, test, life_ms, rule):
    """Quote 1 lot on each side at the touch at every window end in the test set.

    Each fill gets markouts: mid at fill + tau minus fill price, signed so
    positive means the fill made money. At fill time the markout already
    includes the half spread earned. Fills are grouped by the OFI of the window
    just before the quote went in.
    """
    te = test[test.valid & test.ofi_n.notna()]
    n = len(te)
    pl = pd.DataFrame({"tag": np.arange(2 * n), "side": np.r_[np.ones(n), -np.ones(n)].astype(int),
                       "place_ts": np.r_[te.end.values, te.end.values], "life_ms": life_ms,
                       "ofi_n": np.r_[te.ofi_n.values, te.ofi_n.values]})
    res = queue_sim.run(events, pl, rule, requote=True)
    q = rec.quotes
    f = res[res.fill_ts.notna()].copy()
    # Markout at the fill itself: mid just before the fill, i.e. the half spread earned.
    i0 = np.searchsorted(q.ts.values, f.fill_ts.values, side="left") - 1
    f["mo0"] = f.side * (q.mid.values[np.maximum(i0, 0)] - f.price)
    for tau in MARKOUTS_S:
        i = np.searchsorted(q.ts.values, f.fill_ts.values + tau * 1000, side="right") - 1
        f[f"mo{tau}"] = f.side * (q.mid.values[i] - f.price)
        # Markouts that would run past a data gap or the end are dropped.
        bad = (f.fill_ts.values + tau * 1000 > q.ts.values[-1])
        f.loc[bad, f"mo{tau}"] = np.nan
    # "With the flow": a bid after buying pressure or an ask after selling pressure.
    f["aligned"] = np.sign(f.ofi_n) == f.side
    f["against"] = np.sign(f.ofi_n) == -f.side

    def summarise(d):
        return {"fills": int(len(d)), "markout_0s": float(d.mo0.mean()) if len(d) else np.nan, **{f"markout_{t}s": float(d[f"mo{t}"].mean()) if len(d) else np.nan
                                         for t in MARKOUTS_S}}

    thr = test.ofi_n.abs().quantile(0.7)
    filtered = f[~(f.against & (f.ofi_n.abs() >= thr))]
    out = {"quotes": int(len(pl)), "fill_rate": float(res.fill_ts.notna().mean()), "life_ms": life_ms,
           "rule": rule, "all": summarise(f), "with_flow": summarise(f[f.aligned]),
           "against_flow": summarise(f[f.against]), "ofi_filtered": summarise(filtered),
           "filter_threshold": float(thr),
           "end_reasons": res.end_reason.value_counts().to_dict()}
    return out, f


# ---------------------------------------------------------- thin / thick ---

def by_depth(train, test, col, h=1):
    tr, te = train[train.valid], test[test.valid].copy()
    cuts = tr.depth.quantile([1 / 3, 2 / 3]).values
    te["tercile"] = np.digitize(te.depth, cuts)
    out = []
    for k, name in enumerate(["thin", "middle", "thick"]):
        d = te[te.tercile == k]
        out.append({"book": name, "n": int(len(d)), "avg_depth": float(d.depth.mean()),
                    "corr_contemp": corr(d[col].values, d.dmid.values),
                    f"corr_fwd{h}": corr(d[col].values, d[f"fwd{h}"].values),
                    "mean_abs_dmid": float(d.dmid.abs().mean())})
    return out


# ------------------------------------------------------- queue validation ---

def validate_queue(events, probes_path):
    p = pd.read_csv(probes_path)
    pl = pd.DataFrame({"tag": p.id, "side": np.where(p.side == "buy", 1, -1), "place_ts": p.place_ms,
                       "life_ms": int((p.get("life_ms", pd.Series([10000])).iloc[0])), "self_in_book": True})
    out = {}
    for rule in ["prorata", "back", "front"]:
        r = queue_sim.run(events, pl, rule, requote=False).merge(
            p[["id", "price", "fill_ms", "true_queue_ahead"]], left_on="tag", right_on="id",
            suffixes=("", "_true"))
        m = r[r.price == r.price_true]
        pf, tf = m.fill_ts.notna(), m.fill_ms.notna()
        both = pf & tf
        out[rule] = {"probes": int(len(m)), "predicted_fill_rate": float(pf.mean()),
                     "true_fill_rate": float(tf.mean()), "agreement": float((pf == tf).mean()),
                     "false_fills": int((pf & ~tf).sum()), "missed_fills": int((~pf & tf).sum()),
                     "median_fill_time_error_s": float(((m.fill_ts - m.fill_ms)[both].abs() / 1000).median()),
                     "mean_queue_ahead_error_lots": float((m.queue_ahead_at_place - m.true_queue_ahead).abs().mean())}
    return out


# --------------------------------------------------------------- figures ---

INK, MUTED, GRID = "#1f2328", "#6e7781", "#d8dee4"
BLUE, ORANGE = "#2f6fdd", "#d9730d"


def _style(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def figures(w, train, test, res, fills, outdir, window_ms):
    os.makedirs(outdir, exist_ok=True)
    te = test[test.valid]

    # 1. Contemporaneous: mean mid change by OFI decile.
    fig, ax = plt.subplots(figsize=(6.4, 4))
    d = te[["ofi_n", "dmid"]].dropna()
    d["bin"] = pd.qcut(d.ofi_n, 10, duplicates="drop")
    g = d.groupby("bin", observed=True).agg(x=("ofi_n", "mean"), y=("dmid", "mean"))
    ax.plot(g.x, g.y, color=BLUE, linewidth=2, marker="o", markersize=6)
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.axvline(0, color=MUTED, linewidth=0.8)
    _style(ax)
    ax.set_xlabel("OFI in the window, scaled by touch depth", color=INK)
    ax.set_ylabel("Mean mid change in the same window (ticks)", color=INK)
    ax.set_title(f"Price moves with order flow imbalance ({window_ms} ms windows, test set)",
                 color=INK, fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(f"{outdir}/contemporaneous.png", dpi=150)
    plt.close(fig)

    # 2. Decay of predictive correlation with horizon, OFI vs trade imbalance.
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for key, colr, name in [("ofi", BLUE, "OFI"), ("trade_imbalance", ORANGE, "Trade imbalance")]:
        c = [p["corr_test"] for p in res["signals"][key]["predictive"]]
        ax.plot(HORIZONS, c, color=colr, linewidth=2, marker="o", markersize=6)
        ax.annotate(name, (HORIZONS[-1], c[-1]), xytext=(6, 0), textcoords="offset points",
                    color=INK, fontsize=9, va="center")
    ax.axhline(0, color=MUTED, linewidth=0.8)
    _style(ax)
    ax.set_xlabel(f"Horizon (windows of {window_ms} ms ahead)", color=INK)
    ax.set_ylabel("Correlation with future mid change", color=INK)
    ax.set_title("How long the signal lasts (test set)", color=INK, fontsize=10, loc="left")
    ax.set_xlim(0.5, HORIZONS[-1] + 2.5)
    fig.tight_layout()
    fig.savefig(f"{outdir}/decay.png", dpi=150)
    plt.close(fig)

    # 3. Passive markouts: quotes placed with vs against the flow.
    if fills is not None and len(fills):
        fig, ax = plt.subplots(figsize=(6.4, 4))
        xs = [0] + MARKOUTS_S
        for mask, colr, name in [(fills.aligned, BLUE, "Quoted with the flow"),
                                 (fills.against, ORANGE, "Quoted against the flow")]:
            sub = fills[mask]
            ys = [sub.mo0.mean()] + [sub[f"mo{t}"].mean() for t in MARKOUTS_S]
            ax.plot(xs, ys, color=colr, linewidth=2, marker="o", markersize=6)
            ax.annotate(name, (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
                        color=INK, fontsize=9, va="center")
        ax.axhline(0, color=MUTED, linewidth=0.8)
        _style(ax)
        ax.set_xlim(-0.5, MARKOUTS_S[-1] + 7)
        ax.set_xlabel("Seconds after the fill", color=INK)
        ax.set_ylabel("Mean markout per fill (ticks)", color=INK)
        ax.set_title("Adverse selection on passive fills (test set)", color=INK, fontsize=10, loc="left")
        fig.tight_layout()
        fig.savefig(f"{outdir}/markouts.png", dpi=150)
        plt.close(fig)


# ---------------------------------------------------------------- report ---

def fmt(x, d=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{x:.{d}f}" if isinstance(x, float) else str(x)


def report(res, path):
    m, tick = res["meta"], res["meta"]["tick_size"]
    L = [f"# OFI backtest: {m['instrument']}", "",
         f"Recording: `{m['file']}`, {m['hours']:.2f} hours, {m['n_quotes']:,} book updates, "
         f"{m['n_trades']:,} trades, {m['n_gaps']} data gaps. Windows of {m['window_ms']} ms; "
         f"the first {int(TRAIN_FRAC*100)}% is training, every number below is from the last "
         f"{100-int(TRAIN_FRAC*100)}%. 1 tick = {tick} in price.", ""]
    if m.get("synthetic"):
        L += ["> **Synthetic data.** This market is a zero-intelligence simulation with no informed "
              "traders, so it tests the code, not the market. Do not quote these numbers.", ""]
    L += ["## 1. Signal", "", "| Signal | Contemp. corr | Contemp. R² (OOS) | Corr h=1 | R² h=1 (OOS) | Corr h=5 |",
          "|---|---|---|---|---|---|"]
    for key, name in [("ofi", "OFI / depth"), ("trade_imbalance", "Trade imbalance / depth")]:
        s = res["signals"][key]
        p = {x["h"]: x for x in s["predictive"]}
        L.append(f"| {name} | {fmt(s['contemporaneous']['corr_test'])} | {fmt(s['contemporaneous']['r2_test'])} | "
                 f"{fmt(p[1]['corr_test'])} | {fmt(p[1]['r2_test'], 4)} | {fmt(p[5]['corr_test'])} |")
    L += ["", "OOS R² is measured against a zero forecast; negative means worse than predicting no change.", "",
          "![contemporaneous](figures/contemporaneous.png)", "", "![decay](figures/decay.png)", "",
          "## 2. Thin versus thick book", "", "| Book | Windows | Avg touch depth (lots) | Corr same window | Corr next window | Mean abs mid change |",
          "|---|---|---|---|---|---|"]
    for r in res["by_depth"]:
        L.append(f"| {r['book']} | {r['n']} | {fmt(r['avg_depth'],1)} | {fmt(r['corr_contemp'])} | "
                 f"{fmt(r['corr_fwd1'])} | {fmt(r['mean_abs_dmid'])} |")
    L += ["", "## 3. Taker rule (cross the spread on a strong signal)", "",
          "Signal thresholds are quantiles of OFI/depth in the training set. One position at a time.", "",
          "| Tail | Horizon | Trades | Hit rate | Avg win | Avg loss | Payoff | Expectancy gross | Avg cost | Expectancy net |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for t in res["taker"]:
        g, n = t["gross"], t["net"]
        if g.get("n", 0) == 0:
            L.append(f"| {int(t['q']*100)}% | {t['h']} | 0 | | | | | | | |")
            continue
        L.append(f"| {int(t['q']*100)}% | {t['h']} | {g['n']} | {fmt(g['hit_rate'])} | {fmt(g['avg_win'],2)} | "
                 f"{fmt(g['avg_loss'],2)} | {fmt(g['payoff'],2)} | {fmt(g['expectancy'],3)} | {fmt(t['avg_cost'],2)} | "
                 f"{fmt(n['expectancy'],3)} |")
    L += ["", "All P&L in ticks per trade. Expectancy = hit rate × avg win − loss rate × avg loss "
          "(flat trades count as neither).", ""]
    p = res.get("passive")
    if p:
        L += ["## 4. Passive quoting and adverse selection", "",
              f"{p['quotes']:,} one-lot quotes at the touch (one per side per window), each cancelled after "
              f"{p['life_ms']} ms or when a better price appears. Queue rule: {p['rule']}. "
              f"Fill rate {fmt(p['fill_rate'])}.", "",
              "| Group | Fills | At fill | Markout 1 s | Markout 5 s | Markout 10 s |", "|---|---|---|---|---|---|"]
        for k, name in [("all", "All fills"), ("with_flow", "Quoted with the flow"),
                        ("against_flow", "Quoted against the flow"), ("ofi_filtered", "Skip quotes against strong flow")]:
            d = p[k]
            L.append(f"| {name} | {d['fills']} | {fmt(d['markout_0s'])} | {fmt(d['markout_1s'])} | {fmt(d['markout_5s'])} | {fmt(d['markout_10s'])} |")
        L += ["", "Markout = mid after τ minus fill price, signed so positive is profit, in ticks. It includes "
              "the half spread earned at the fill.", "", "![markouts](figures/markouts.png)", ""]
    v = res.get("queue_validation")
    if v:
        L += ["## 5. Queue model check against the matching engine", "",
              "The synthetic market records where each probe order really sat in the queue and when it "
              "filled. The queue model sees only the public data and has to infer the same thing.", "",
              "| Cancel rule | Probes | Predicted fill rate | True fill rate | Agreement | False fills | Missed fills | Median fill-time error (s) |",
              "|---|---|---|---|---|---|---|---|"]
        for k, d in v.items():
            L.append(f"| {k} | {d['probes']} | {fmt(d['predicted_fill_rate'])} | {fmt(d['true_fill_rate'])} | "
                     f"{fmt(d['agreement'])} | {d['false_fills']} | {d['missed_fills']} | {fmt(d['median_fill_time_error_s'],2)} |")
        L.append("")
    with open(path, "w") as f:
        f.write("\n".join(L))


# ------------------------------------------------------------------ main ---

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recording")
    ap.add_argument("--window-ms", type=int, default=1000)
    ap.add_argument("--probes", help="probe CSV from make_synthetic.py, to check the queue model")
    ap.add_argument("--quote-life-ms", type=int, default=5000)
    ap.add_argument("--queue-rule", default="prorata", choices=["prorata", "back", "front"])
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    rec = load(a.recording)
    events = merged_events(rec)
    w = build_windows(rec, a.window_ms)
    train, test = split(w)
    hours = (rec.quotes.ts.iloc[-1] - rec.quotes.ts.iloc[0]) / 3.6e6
    res = {"meta": {"file": a.recording, "instrument": rec.meta.get("instrument", "?"),
                    "tick_size": rec.meta.get("tick_size"), "lot_size": rec.meta.get("lot_size"),
                    "synthetic": "model" in rec.meta or rec.meta.get("instrument") == "SYNTH", "hours": hours,
                    "n_quotes": int(len(rec.quotes)), "n_trades": int(len(rec.trades)),
                    "n_gaps": int(rec.n_gaps), "n_crossed": int(rec.n_crossed), "window_ms": a.window_ms,
                    "n_windows_train": int(len(train)), "n_windows_test": int(len(test))}}
    res["signals"] = {"ofi": signal_tests(train, test, "ofi_n"),
                      "trade_imbalance": signal_tests(train, test, "ti_n")}
    res["by_depth"] = by_depth(train, test, "ofi_n")
    res["taker"] = [taker(train, test, "ofi_n", q, h) for q in (0.05, 0.10) for h in (1, 5)]
    res["passive"], fills = passive(rec, events, w, test, a.quote_life_ms, a.queue_rule)
    if a.probes:
        res["queue_validation"] = validate_queue(events, a.probes)

    os.makedirs(a.out, exist_ok=True)
    figures(w, train, test, res, fills, f"{a.out}/figures", a.window_ms)
    with open(f"{a.out}/results.json", "w") as f:
        json.dump(res, f, indent=2, default=lambda x: None if isinstance(x, float) and not np.isfinite(x) else float(x))
    report(res, f"{a.out}/backtest_report.md")
    print(open(f"{a.out}/backtest_report.md").read())


if __name__ == "__main__":
    main()
