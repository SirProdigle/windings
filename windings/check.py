"""How right the counts are, where the organisers' absolute winding anchors give the truth at both ends of a segment.
For scoring only: nothing that makes the constraints reads this."""
import json
from pathlib import Path

import numpy as np

from .rays import angle

RECORDS = ('anchors_train_records.json', 'anchors_held_records.json')


def load_anchors(folder, umbilicus):
    """p (n, 3) zyx, W (the absolute winding, continuous along a sheet) and theta of every anchor in `folder`"""
    recs = [r for f in RECORDS for r in json.loads((Path(folder) / f).read_text())]
    p = np.array([r['p'][::-1] for r in recs], np.float64)
    return dict(p=p, W=np.array([r['w_cont'] for r in recs], np.float64), theta=angle(umbilicus, p))


def crossing_truth(grids, cross, anchors, umbilicus, tol, sense):
    """the absolute winding at each crossing, from the anchors on its patch (within tol voxels of a vertex, within 90
    degrees of the crossing); W moves by sense * dtheta / 2 pi along a sheet. NaN where the patch holds no anchor, or its
    anchors disagree by more than a quarter winding (a patch on two sheets)."""
    from scipy.spatial import cKDTree
    tree = cKDTree(anchors['p'])
    W = np.full(len(cross), np.nan)
    th_cross = angle(umbilicus, cross[:, 4:7])
    for n in np.unique(cross[:, 1]).astype(int):
        g = grids[n]
        v = g[(g > -0.5).all(-1)].astype(np.float64)
        hit = np.unique(np.concatenate([np.asarray(h, np.int64) for h in tree.query_ball_point(v, tol)] + [np.zeros(0, np.int64)]))
        if not len(hit):
            continue
        for c in np.flatnonzero(cross[:, 1] == n):
            d = np.angle(np.exp(1j * (th_cross[c] - anchors['theta'][hit])))
            near = np.abs(d) < np.pi / 2
            if near.any():
                w = anchors['W'][hit][near] + sense * d[near] / (2 * np.pi)
                if np.ptp(w) <= 0.25:
                    W[c] = np.median(w)
    return W


def score(pairs, dh, steps, W):
    """exact share of the raw counts, of the kept ones and of the dropped ones, where both ends have the truth; and of the
    kept counts of one sheet or more, how many and how many right"""
    true = np.rint(W[pairs[:, 1]] - W[pairs[:, 0]])
    known = np.isfinite(true) & np.isfinite(dh)
    kept = known & (steps >= 0)
    raw = np.rint(dh)
    share = lambda m: round(float(m.mean()), 4) if m.size else None
    return dict(known=int(known.sum()), raw_exact=share((raw == true)[known]),
                kept=int(kept.sum()), kept_exact=share((steps == true)[kept]),
                dropped=int((known & ~kept).sum()), dropped_exact=share((raw == true)[known & ~kept]),
                kept_nonzero=int((kept & (steps > 0)).sum()), kept_nonzero_right=int((kept & (steps > 0) & (steps == true)).sum()))
