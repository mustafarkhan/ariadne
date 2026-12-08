"""Generate procedural-tunnel VO pairs: train (worlds 0-39), val (500-509), test (1000-1019, held out)."""
import argparse
import numpy as np
from ariadne.vo.data import synth_pairs

ap = argparse.ArgumentParser()
ap.add_argument("--train", type=int, default=30000)
ap.add_argument("--val", type=int, default=2000)
ap.add_argument("--test", type=int, default=3000)
ap.add_argument("--out", default="data")
a = ap.parse_args()
for name, seeds, n, s in (("train", range(0, 40), a.train, 1), ("val", range(500, 510), a.val, 2),
                          ("test", range(1000, 1020), a.test, 3)):
    arr = synth_pairs(seeds, n, np.random.default_rng(s))
    np.savez(f"{a.out}/{name}.npz", **arr)
    print(name, n)
