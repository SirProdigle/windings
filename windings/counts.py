"""From counts to constraints: keep the counts that are sure and that the loops agree with, then write each ray's kept run
as short point collections the fitter reads (`wind_a` = sheets counted from the collection's first point)."""
import time

import numpy as np


def sure_steps(dh, dh2, max_off=0.25, max_disagree=0.25):
    """the whole sheet count of each segment, or -1 where it is unsure: unread, more than max_off from a whole number,
    the two reads more than max_disagree apart, or negative"""
    k = np.rint(dh)
    sure = np.isfinite(dh) & np.isfinite(dh2) & (np.abs(dh - k) <= max_off) & (np.abs(dh - dh2) <= max_disagree) & (k >= 0)
    return np.where(sure, k, -1).astype(np.int64)


def loop_check(cross, pairs, steps, angles, sense, rounds=6):
    """Drop the sure steps that disagree with one winding number per patch fitted to all of them.

    On a patch the winding at a crossing is u + sense * theta / 2 pi, with theta unwrapped about the patch's mean angle;
    u comes from least squares over every sure step, reweighted towards the median (L1). A step that the loops through its
    two patches contradict by more than half a winding is set to -1. Returns (steps, the fitted winding at every crossing).
    That winding is right locally but drifts over long chains, so it cannot serve as an absolute winding number."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import lsqr
    pid = cross[:, 1].astype(np.int64)
    n = pid.max() + 1
    th = (cross[:, 0].astype(np.int64) % angles) * (2 * np.pi / angles)
    mean = np.angle(np.bincount(pid, np.cos(th), n) + 1j * np.bincount(pid, np.sin(th), n))
    tu = mean[pid] + np.angle(np.exp(1j * (th - mean[pid])))
    a, b = pairs[:, 0], pairs[:, 1]
    rhs = steps - sense * np.rint((tu[b] - tu[a]) / (2 * np.pi))
    e = np.flatnonzero(steps >= 0)
    rows = np.r_[np.arange(len(e)), np.arange(len(e))]
    A = coo_matrix((np.r_[-np.ones(len(e)), np.ones(len(e))], (rows, np.r_[pid[a[e]], pid[b[e]]])), shape=(len(e), n)).tocsr()
    w = np.ones(len(e))
    for _ in range(rounds):
        u = lsqr(A.multiply(w[:, None]).tocsr(), rhs[e] * w, atol=1e-8, btol=1e-8, iter_lim=4000)[0]
        res = A @ u - rhs[e]
        w = 1 / np.sqrt(np.maximum(np.abs(res), 0.05))
    out = steps.copy()
    out[e[np.abs(res) > 0.5]] = -1
    return out, u[pid] + sense * tu / (2 * np.pi)


def runs(pairs, steps, max_points=6):
    """collections as lists of (crossing, sheets from the first crossing): each unbroken run of sure steps along a ray, cut
    into pieces of at most max_points that share their end crossing, so each piece is tied to the next"""
    out, cur = [], []
    for (a, b), s in zip(pairs, steps):
        if s < 0 or (cur and cur[-1][0] != a):
            if len(cur) > 1:
                out.append(cur)
            cur = []
            if s < 0:
                continue
        if not cur:
            cur = [(int(a), 0)]
        cur.append((int(b), cur[-1][1] + int(s)))
        if len(cur) == max_points:
            out.append(cur)
            cur = [(int(b), 0)]
    if len(cur) > 1:
        out.append(cur)
    return [[(c, w - piece[0][1]) for c, w in piece] for piece in out]


def point_collections(cross, pieces):
    """VC3D point collections, one per piece: a point at each crossing (xyz), wind_a relative to the piece's first point"""
    now = int(time.time() * 1000)
    cols, pid = {}, 0
    for n, piece in enumerate(pieces, 1):
        pts = {}
        for c, w in piece:
            pid += 1
            z, y, x = cross[c, 4:7]
            pts[str(pid)] = dict(p=[float(x), float(y), float(z)], creation_time=now, wind_a=float(w))
        ray = int(cross[piece[0][0], 0])
        cols[str(n)] = dict(name=f'auto_ray{ray}_{n}', points=pts, metadata=dict(winding_is_absolute=False),
                            color=[0.2, 0.7, 0.9])
    return dict(collections=cols, vc_pointcollections_json_version='1')
