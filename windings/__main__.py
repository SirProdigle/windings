"""python -m windings VERB WORK ... : automatic winding constraints for the organisers' spiral fitter.

  rays         WORK --store S.vcobj --umbilicus U.json --z0 Z --z1 Z   rays through the store's patches; the segments to count
  read         WORK --volume URL --weights W.pt                        the winding field counts the sheets along every segment
  collections  WORK --sense -1                                         sure, loop-checked counts as point collections
  store        WORK --into COPY.vcobj                                  the collections into a copy of the store, tagged

Every verb reads and writes the one work folder WORK."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np


def parser():
    ap = argparse.ArgumentParser(prog='python -m windings', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='verb', required=True)

    p = sub.add_parser('rays', help="rays through the store's patches; the segments to count")
    p.add_argument('work')
    p.add_argument('--store', required=True, help='the object store (.vcobj) holding the patches')
    p.add_argument('--umbilicus', required=True, help='the centre line, in the fit frame')
    p.add_argument('--z0', type=float, required=True)
    p.add_argument('--z1', type=float, required=True)
    p.add_argument('--level', type=int, default=2, help='the fit frame as a level of the scan (PHerc0332: 2)')
    p.add_argument('--dz', type=float, default=64, help='height between ray layers (64)')
    p.add_argument('--angles', type=int, default=48, help='rays per layer (48)')
    p.add_argument('--tol', type=float, default=3, help='a vertex is on a ray within this many voxels (3)')
    p.add_argument('--max-gap', type=float, default=88, help='longest segment in voxels (88)')
    p.add_argument('--exclude', default='', help='patches to leave out: a fitter settings JSON (its object_store_patch_exclude_uuids) or a list')
    p.add_argument('--anchors', default='', help='for scoring only: the anchors/ folder of the dataset; writes the true winding at each crossing')
    p.add_argument('--sense', type=int, default=-1, choices=[-1, 1], help="with --anchors: the scroll's winding sense (PHerc0332: -1)")
    p.add_argument('--villa', default='', help='the villa checkout the fitter runs from (default $VILLA)')

    p = sub.add_parser('read', help='the winding field counts the sheets along every segment')
    p.add_argument('work')
    p.add_argument('--volume', required=True, help='the scan level the fit frame is in (a zarr array path or URL)')
    p.add_argument('--weights', required=True, help='the winding field (windingfield-c5.pt)')
    p.add_argument('--device', default='', help='cuda or cpu (default: cuda where there is one)')
    p.add_argument('--reads', type=int, default=1, choices=[1, 2], help='2: read each segment again in a shifted cube')
    p.add_argument('--neighbours', action='store_true', help='a second count of each segment from the neighbouring cube that '
                   'holds it deepest: no second pass (not with --reads 2)')
    p.add_argument('--threads', type=int, default=16, help='threads fetching the scan ahead of the reader (16)')
    p.add_argument('--batch', type=int, default=1, help='cubes per forward pass (1; 4 is faster but moves counts by up to 0.02)')

    p = sub.add_parser('collections', help='sure, loop-checked counts as point collections')
    p.add_argument('work')
    p.add_argument('--sense', type=int, choices=[-1, 1], help="the scroll's winding sense (PHerc0332: -1): drops the counts the loops contradict")
    p.add_argument('--pitch', type=float, help='a control: count the gap / PITCH voxels instead of reading the field')
    p.add_argument('--max-off', type=float, default=0.25, help='a count is sure within this of a whole number (0.25)')
    p.add_argument('--max-disagree', type=float, default=0.25, help='... and the two reads within this of each other (0.25)')
    p.add_argument('--max-points', type=int, default=6, help='points per collection (6)')

    p = sub.add_parser('store', help='the collections into a copy of the store, tagged')
    p.add_argument('work')
    p.add_argument('--into', required=True, help='a COPY of the store (written in place)')
    p.add_argument('--tag', default='auto-windings', help='the tag the fitter selects them by (auto-windings)')
    return ap


def rays(a, work):
    from . import rays as R
    um = R.load_umbilicus(a.umbilicus)
    t0 = time.time()
    uuids, grids = R.read_patches(a.store, a.level, a.z0 - a.tol, a.z1 + a.tol, R.load_exclude(a.exclude), a.villa or None)
    print(f'{len(grids):,} patches read in {time.time() - t0:.0f} s', flush=True)
    zs = np.arange(a.z0, a.z1 + 1e-6, a.dz)
    cross = R.crossings(grids, um, zs, a.angles, a.tol)
    pairs = R.segments(cross, a.max_gap)
    np.savez(work / 'crossings.npz', cross=cross, zs=zs, angles=a.angles)
    np.savez(work / 'segments.npz', a=cross[pairs[:, 0], 4:7], b=cross[pairs[:, 1], 4:7], pairs=pairs)
    (work / 'patches.json').write_text(json.dumps(uuids))
    if a.anchors:
        from . import check
        W = check.crossing_truth(grids, cross, check.load_anchors(a.anchors, um), um, a.tol, a.sense)
        np.savez(work / 'truth.npz', W=W)
        print(f'truth at {np.isfinite(W).mean():.1%} of crossings', flush=True)
    return dict(store=a.store, umbilicus=a.umbilicus, z=[a.z0, a.z1, a.dz], level=a.level, angles=a.angles, tol=a.tol,
                max_gap=a.max_gap, exclude=a.exclude, patches=len(grids), crossings=len(cross), segments=len(pairs))


def read(a, work):
    import torch
    from . import field
    if a.neighbours and a.reads == 2:
        raise SystemExit('--neighbours takes the second count from the one pass: leave --reads 2 out')
    seg = np.load(work / 'segments.npz')
    device = a.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    model = field.load(a.weights, device)
    volume = field.open_volume(a.volume)
    t0 = time.time()
    # a stopped read goes on from its saved counts, if they are of these weights and this scan
    with open(a.weights, 'rb') as f:
        tag = f'{a.volume} {hashlib.file_digest(f, "sha256").hexdigest()}'
    kw = dict(batch=a.batch, threads=a.threads, tag=tag)
    if a.neighbours:
        dh, dh2 = field.read(model, volume, seg['a'], seg['b'], second=True, state=work / 'read_state.npz', **kw)
        out = {'dh': dh, 'dh2': dh2}
    else:
        out = {'dh': field.read(model, volume, seg['a'], seg['b'], state=work / 'read_state.npz', **kw)}
    if a.reads == 2:
        out['dh2'] = field.read(model, volume, seg['a'], seg['b'], shift=32, state=work / 'read_state_2.npz', **kw)
    np.savez(work / 'dh.npz', **out)
    for f in work.glob('read_state*.npz'):
        f.unlink()
    rep = dict(volume=a.volume, weights=a.weights, device=device, reads=a.reads, neighbours=a.neighbours, segments=len(out['dh']),
               answered=round(float(np.isfinite(out['dh']).mean()), 4), seconds=round(time.time() - t0))
    if 'dh2' in out:
        rep['counted_twice'] = round(float(np.isfinite(out['dh2']).mean()), 4)
    return rep


def collections(a, work):
    from . import counts
    c = np.load(work / 'crossings.npz')
    cross, angles = c['cross'], int(c['angles'])
    seg = np.load(work / 'segments.npz')
    pairs = seg['pairs']
    if a.pitch:
        dh = dh2 = np.linalg.norm(seg['b'] - seg['a'], axis=1) / a.pitch
    else:
        d = np.load(work / 'dh.npz')
        dh = d['dh'].astype(np.float64)
        dh2 = d['dh2'].astype(np.float64) if 'dh2' in d else dh
    steps = counts.sure_steps(dh, dh2, a.max_off, a.max_disagree)
    sure = int((steps >= 0).sum())
    if a.sense:
        steps, _ = counts.loop_check(cross, pairs, steps, angles, a.sense)
    pieces = counts.runs(pairs, steps, a.max_points)
    (work / 'relative_windings.json').write_text(json.dumps(counts.point_collections(cross, pieces)))
    rep = dict(source=f'gap / {a.pitch}' if a.pitch else 'field', sense=a.sense, max_off=a.max_off, max_disagree=a.max_disagree,
               max_points=a.max_points, segments=len(steps), sure=sure, kept=int((steps >= 0).sum()),
               collections=len(pieces), points=sum(len(p) for p in pieces))
    if (work / 'truth.npz').exists():
        from . import check
        rep['truth'] = check.score(pairs, dh, steps, np.load(work / 'truth.npz')['W'])
    return rep


def store(a, work):
    from . import store as S
    level = json.loads((work / 'rays.json').read_text())['level']
    return dict(into=a.into, tag=a.tag, collections=S.add(work, a.into, level, a.tag))


def main(argv=None):
    a = parser().parse_args(argv)
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    rep = globals()[a.verb](a, work)
    (work / f'{a.verb}.json').write_text(json.dumps(rep, indent=1) + '\n')
    print(json.dumps(rep))
    return 0


if __name__ == '__main__':
    sys.exit(main())
