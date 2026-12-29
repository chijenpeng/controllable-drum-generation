"""Paired comparison of the control scores: AMT-CLaMP minus AMT-Tag per window, 10,000 bootstrap samples over windows.

Run inside the folder that holds ctl_amt_tag/analysis (AMT-Tag) and ctl_amt_clamp/analysis (AMT-CLaMP):
    python <repo>/scripts/amt/paired_control.py
"""

import json
import random
from collections import defaultdict

tags = "crashes density intensity fills feel subdivision timekeeper".split()


def load(m, s, t):
    return {
        (r["segment"], str(r["requested"])): r for r in map(json.loads, open(f"ctl_{m}/analysis/{s}/{t}/rows.jsonl"))
    }


def null_corr_rows(R, segs):  # empirical null: expected match of realized under a uniformly random request
    vals = sorted({k[1] for k in R})
    K = len(vals)
    o = {}
    for g in segs:
        real = [str(R[(g, v)]["realized_tag"]) for v in vals]
        o[g] = (sum(a == v for a, v in zip(real, vals)) / K, real)
    return o


def boot(d, n=10000):
    r = random.Random(0)
    N = len(d)
    b = sorted(sum(r.choices(d, k=N)) / N for _ in range(n))
    return sum(d) / N, b[int(0.025 * n)], b[int(0.975 * n)]


for s in ("splice", "loop"):
    print("##", s, "raw hit rate, AMT-CLaMP - AMT-Tag, paired by window")
    allw = defaultdict(list)
    for t in tags:
        A, B = load("amt_tag", s, t), load("amt_clamp", s, t)
        segs = sorted({k[0] for k in A})
        assert A.keys() == B.keys()
        a, b = null_corr_rows(A, segs), null_corr_rows(B, segs)
        d = [b[g][0] - a[g][0] for g in segs]
        for g, x in zip(segs, d):
            allw[g].append(x)
        m, l, h = boot(d)
        print(
            f"{t:12s} AMT-Tag {sum(a[g][0] for g in segs) / 60:.3f} AMT-CLaMP {sum(b[g][0] for g in segs) / 60:.3f} "
            f"diff {m:+.3f} [{l:+.3f},{h:+.3f}]{' *' if l > 0 or h < 0 else ''}"
        )
    m, l, h = boot([sum(x) / 7 for x in allw.values()])
    print(f"{'mean of 7':12s} diff {m:+.3f} [{l:+.3f},{h:+.3f}]")
A, B = load("amt_tag", "splice", "timekeeper"), load("amt_clamp", "splice", "timekeeper")
for v in ("tom", "crash", "ride", "hihat", "open_hh", "none"):
    d = [(B[(g, v)]["realized_tag"] == v) - (A[(g, v)]["realized_tag"] == v) for g in sorted({k[0] for k in A})]
    print(v, "%+.3f [%+.3f,%+.3f]" % boot(d))
