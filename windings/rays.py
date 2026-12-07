"""Rays from the scroll's centre line, and where they cross the patches of an object store.

A layer of rays sits at one height, `angles` rays evenly round the centre line. Going outward, a ray crosses one patch after
another; each pair of neighbouring crossings is a segment whose sheets the field counts."""
import json
import sys
from pathlib import Path

import numpy as np


def load_umbilicus(path):
    """the centre line as (n, 3) zyx control points sorted by z: the organisers' JSON ({"control_points": [{x, y, z}, ...]}),
    a JSON list of [z, y, x] rows, or a text file with z y x on each line"""
    text = Path(path).read_text()
    try:
        d = json.loads(text)
        if isinstance(d, dict):
            d = d.get('control_points', d.get('points', d))
        pts = np.array([[p['z'], p['y'], p['x']] if isinstance(p, dict) else list(p)[:3] for p in d], np.float64)
    except ValueError:
        pts = np.array([[float(v) for v in ln.replace(',', ' ').split()[:3]] for ln in text.splitlines()
                        if ln.strip() and not ln.lstrip().startswith('#')], np.float64)
    return pts[np.argsort(pts[:, 0])]


def centre(umbilicus, z):
    """(y, x) of the centre line at heights z: linear between control points, constant beyond the ends"""
    z = np.asarray(z, np.float64)
    return np.stack([np.interp(z, umbilicus[:, 0], umbilicus[:, 1]), np.interp(z, umbilicus[:, 0], umbilicus[:, 2])], -1)


def angle(umbilicus, p):
    """atan2(y - cy, x - cx) of points (n, 3) zyx about the centre line"""
    c = centre(umbilicus, p[:, 0])
    return np.arctan2(p[:, 1] - c[:, 0], p[:, 2] - c[:, 1])


def read_patches(store_path, level, z0, z1, exclude=(), villa=None):
    """(uuids, grids) of the store's patches that reach into z0..z1: grids (H, W, 3) zyx in the fit frame, -1 where invalid.
    Read with the fitter's own reader, from spiral-fitting/ of the villa checkout (`villa`, else $VILLA)."""
    import os
    root = Path(villa or os.environ.get('VILLA', '')) / 'spiral-fitting'
    if not (root / 'object_store_inputs.py').exists():
        raise SystemExit(f'no spiral-fitting/object_store_inputs.py under {root.parent}: give --villa or set $VILLA')
    sys.path.insert(0, str(root))
    import object_store_inputs as osi
    from vc_object_store.locations import open_store
    uuids, grids = [], []
    with open_store(str(store_path), read_only=True) as store:
        snap = osi.read_snapshot(store, osi.InputRequest(fit_volume_level=level, outer_shell='off'))
        for obj in snap.objects_of('surface'):
            if obj.uuid in exclude:
                continue
            zyx, invalid, _ = osi._surface_zyxs(store, obj, 'patch')
            z = zyx[..., 0][~invalid]
            if z.size and z.max() >= z0 and z.min() <= z1:
                uuids.append(obj.uuid); grids.append(zyx)
    return uuids, grids


def load_exclude(path):
    """patch uuids to leave out: a fitter settings JSON (its object_store_patch_exclude_uuids), a JSON list, or one per line"""
    if not path:
        return set()
    text = Path(path).read_text()
    try:
        d = json.loads(text)
        return set(d.get('object_store_patch_exclude_uuids', []) if isinstance(d, dict) else d)
    except ValueError:
        return {ln.split()[-1] for ln in text.splitlines() if ln.strip() and not ln.startswith('#')}


def crossings(grids, umbilicus, zs, angles, tol):
    """Where each patch meets each ray. A ray is (layer k at height zs[k], angle m of `angles`), numbered k * angles + m.
    Per ray and patch, the vertex nearest the ray within `tol` voxels; dropped where the patch runs along the ray (its near
    vertices spread over more than 4 tol in radius: a tip, or a turn met twice). Rows: ray, patch, i, j, z, y, x, radius,
    sorted by ray, then radius."""
    zs = np.asarray(zs, np.float64)
    step = 2 * np.pi / angles
    rows = []
    for n, g in enumerate(grids):
        ii, jj = np.nonzero((g > -0.5).all(-1))
        p = g[ii, jj].astype(np.float64)
        k = np.clip(np.searchsorted(zs, p[:, 0]), 1, len(zs) - 1)
        k = np.where(np.abs(zs[k - 1] - p[:, 0]) < np.abs(zs[k] - p[:, 0]), k - 1, k)
        dz = p[:, 0] - zs[k]
        near = np.abs(dz) <= tol
        ii, jj, p, k, dz = ii[near], jj[near], p[near], k[near], dz[near]
        c = centre(umbilicus, p[:, 0])
        dy, dx = p[:, 1] - c[:, 0], p[:, 2] - c[:, 1]
        r = np.hypot(dy, dx)
        th = np.arctan2(dy, dx) % (2 * np.pi)
        m = np.rint(th / step).astype(np.int64) % angles
        side = r * np.abs(np.angle(np.exp(1j * (th - m * step))))
        on = side <= tol
        ray, cost = k[on] * angles + m[on], dz[on] ** 2 + side[on] ** 2
        for q in np.unique(ray):
            s = ray == q
            if np.ptp(r[on][s]) > 4 * tol:
                continue
            best = np.argmin(np.where(s, cost, np.inf))
            rows.append((q, n, ii[on][best], jj[on][best], *p[on][best], r[on][best]))
    rows = np.array(rows, np.float64).reshape(-1, 8)
    return rows[np.lexsort((rows[:, 7], rows[:, 0]))]


def segments(cross, max_gap):
    """index pairs (inner, outer) of neighbouring crossings on each ray, at most max_gap voxels apart"""
    same = cross[1:, 0] == cross[:-1, 0]
    gap = np.linalg.norm(cross[1:, 4:7] - cross[:-1, 4:7], axis=1)
    i = np.flatnonzero(same & (gap <= max_gap))
    return np.stack([i, i + 1], 1)
