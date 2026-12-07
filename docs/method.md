# Method

## The steps

**Rays** (`windings/rays.py`). Ray layers every `--dz` 64 slices between `--z0` and `--z1`, `--angles` 48 rays a layer, all
in the fit frame (PHerc0332: level 2 of the scan, 9.6 µm voxels). A patch vertex is on a ray when it lies within `--tol` 3
voxels of it in height and sideways. Per ray and patch the nearest such vertex is the crossing. Where a patch runs along the
ray (its vertices near the ray spread over more than 12 voxels outward: a tip, or a turn met twice) the crossing is dropped
as ambiguous. Neighbouring crossings on a ray, at most `--max-gap` 88 voxels apart, make a segment. Patches the fitter
excludes are left out (`--exclude` takes the fitter's settings file); on PHerc0332 these are the scorer's held-out and rim
patches.

**Count** (`windings/field.py`). Each segment is read in one 128-voxel cube of the scan, centred on the 64-voxel lattice
point nearest its middle; segments whose ends are within 4 voxels of that cube's faces are not read (0.03 % here). The
network gives h per voxel, and the count is h(end) − h(start), sampled trilinearly. `--reads 2` reads every segment again in
a cube shifted by 32 voxels on each axis.

**Keep** (`windings/counts.py`, `sure_steps`). A count is kept when it is within 0.25 of a whole number, not negative, and
(with two reads) the reads agree within 0.25.

**Loop check** (`loop_check`). A spiral has no whole sheet number without a seam, so each patch gets a number u, and its
winding at a crossing is u + sense × θ / 2π, with θ unwrapped about the patch's mean angle. u is fitted to all kept counts
by least squares, reweighted six times towards the median. A count that the fit misses by more than half a sheet sits on a
loop that does not close, and is dropped. On PHerc0332, 451,931 of 538,983 counts pass the first test and 424,124 the second.

**Write** (`runs`, `point_collections`, `windings/store.py`). Each unbroken run of kept counts along a ray is cut into point
collections of at most six crossings, each sharing its last point with the next. A point carries `wind_a`, the sheets
counted from the collection's first point, with `winding_is_absolute` false. They are ingested into a copy of the store
2,000 at a time and tagged `auto-windings`. The fitter links them to their patches at startup (about 5 minutes for 548,000
points).

## How right the counts are

The organisers' absolute winding anchors give the truth at both ends of 36,974 segments (17 % of crossings lie on a patch
with anchors; `rays --anchors` writes it, `collections` scores against it).

| Counts from | Raw, exact | Kept, exact | Kept counts of 1+ sheets | ... of them right |
|---|---|---|---|---|
| windingfield-b10, two reads (the fits) | 90.4 % | 94.6 % of 32,623 | 2,422 | 1,911 (78.9 %) |
| windingfield-c5, one read | 90.5 % | 94.6 % of 32,611 | 1,901 | 1,521 (80.0 %) |
| gap / 15 voxels | 88.4 % | 95.0 % of 26,896 | 1,288 | 922 (71.6 %) |

Most segments join two patches on the same sheet, which is easy. The counts that carry information are those of one sheet
or more. There the network gets twice as many right as the gap rule, with fewer mistakes per count. 15 voxels is the best
single sheet pitch on the anchor truth, so the gap rule is tuned in its own favour.

## The weights

Both are atlas-mini-h's architecture (the DINOvol g256 backbone and a small 3-D U-Net decoder) with one head that gives h.

- `windingfield-c5`: the organisers' DINOvol g256 backbone, all 10 blocks fine-tuned; decoder and head trained from scratch.
  Trained on PHerc0139 (traced sheets, slices 6,320 to 6,740 held out) and PHerc. Paris. 4 (click chains), 6,000 steps,
  seed 0, loss on chains of counts; step 4,000 kept.
- `windingfield-b10`: atlas-mini-h's released weights, all 10 backbone blocks fine-tuned on PHerc0139 (slices 6,320 to 6,740
  held out), 3,000 steps.

The training code is not part of this package.

## Limits

- **One scroll, one stage.** Every fit is on PHerc0332 at 10,000 steps. We did not compare at 25,000 steps, the organisers'
  full recipe, nor on another scroll.
- **The network's share is small.** The gap rule through the same pipeline gets about two thirds of the gain. The network
  adds +1.35 f025, consistent across seeds but small.
- **Counts drift over long chains.** Where two sheets touch, the network tends to count one too few. That error is
  systematic, so the loop check cannot see it. Collections are kept short for this reason.
- **Only between existing patches.** Rays cross only patches already in the store: this adds relations, not new surface.
- **Memory.** A fit with 548,000 more points needs more than 46 GB of RAM at its load (33 GB without them).
- **Seven lines lose on top of the hand recipe.** With WC21, lines in slices 1,870 to 2,530 lose 0.3 to 6 points on both
  seeds. Our counts near them agree with the hand fit's own counts better than elsewhere (0.6 % against 1.6 % disagree), so
  it looks like a trade-off inside the fit.
