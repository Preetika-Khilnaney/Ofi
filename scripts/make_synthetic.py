"""Generate a synthetic recording (and probe ground truth) through the matching engine.

    python scripts/make_synthetic.py --hours 2 --out data/synthetic.jsonl.gz
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ofisim.synthetic import ZIParams, simulate  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--hours", type=float, default=2.0)
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--flow-persistence", type=float, default=0.0,
                help="0 = independent market order sides; e.g. 0.8 = strongly persistent flow")
ap.add_argument("--out", default="data/synthetic.jsonl.gz")
ap.add_argument("--probes", default="data/synthetic_probes.csv")
a = ap.parse_args()
t0 = time.time()
print(simulate(a.out, a.probes, ZIParams(hours=a.hours, seed=a.seed, flow_persistence=a.flow_persistence)), f"{time.time() - t0:.0f}s")
