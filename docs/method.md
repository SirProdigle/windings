# Method

## The steps

### Rays (`windings/rays.py`)

A layer of rays sits every `--dz` 64 slices between `--z0` and `--z1`, with `--angles` 48 rays per layer. Everything is in
the fit frame (for PHerc0332, level 2 of the scan, 9.6 µm voxels). A patch vertex is on a ray when it lies within `--tol`
3 voxels of it, both in height and sideways, and the nearest such vertex of each patch is where the ray crosses it. If a
patch runs along the ray instead of across it (its vertices near the ray spread more than 12 voxels outward, as at a
patch's tip or where a turn is met twice), that crossing is ambiguous and is dropped. Neighbouring crossings on a ray, at
most `--max-gap` 88 voxels apart, form a segment.

`--exclude` takes the fitter's settings file and leaves out the patches it excludes. On PHerc0332 those are the patches the
scorer holds out and the patches on the rim.

### Count (`windings/field.py`)

Each segment is read in one 128-voxel cube of the scan, centred on the point of a 64-voxel grid nearest the segment's
middle. If either end is within 4 voxels of the cube's faces, the segment is not read (0.03 % of segments here). The
network gives a value h for every voxel, and the count is h at the outer end minus h at the inner end, interpolated
between voxels. With `--reads 2`, every segment is read a second time in a cube shifted by 32 voxels on each axis.

The cubes lie 64 voxels apart and are 128 wide, so most segments also lie inside a neighbouring cube that is read
anyway. With `--neighbours`, the second count is taken there, from the neighbour that holds the segment deepest, and no
second pass is made. On PHerc0332 with windingfield-b10 that gives a second count for 99.7 % of the segments (a second
pass: all but 0.03 %), and the kept counts are as often right as with two reads (table below). No fit has been run with
these counts yet, so `--reads 2` stays what the results used.

The scan is fetched a chunk at a time, each chunk once, by `--threads` 16 threads that run ahead of the network (up to
2 GiB of chunks are held). The counts so far are saved every 500 cubes in the work folder, and a read that was stopped
goes on from them when the same line is run again, provided the segments, the weights and the scan are the same.

### Keep (`windings/counts.py`, `sure_steps`)

A count is kept when it is within 0.25 of a whole number and not negative. With two reads, the reads must also agree
within 0.25.

### Loop check (`loop_check`)

Going once round a spiral takes you one sheet further out, so a patch's winding number grows with its angle around the
centre. Each patch gets one offset u, and its winding at a crossing is u + sense × θ / 2π, where θ is the angle of the
crossing measured from the patch's mean angle. The offsets are fitted to all kept counts at once by least squares,
reweighted six times so that a few bad counts cannot pull the fit. A count the fit misses by more than half a sheet is
dropped, because following it round a loop of patches would not bring you back to the same sheet. On PHerc0332, 451,931 of
538,983 counts pass the first test and 424,124 pass both.

### Write (`runs`, `point_collections`, `windings/store.py`)

Each unbroken run of kept counts along a ray is cut into point collections of at most six crossings, each sharing its last
point with the next. Every point carries `wind_a`, the number of sheets from the collection's first point, and the
collection is marked `winding_is_absolute: false`. They go into a copy of the store 2,000 at a time, tagged
`auto-windings`. The fitter links them to their patches when it starts (about 5 minutes for 548,000 points).

## How often the counts are right

The organisers' absolute winding anchors give the true count for 36,974 segments (17 % of crossings lie on a patch with
anchors). `rays --anchors` records it and `collections` scores against it.

| Counts from | Raw counts right | Kept counts right | Kept counts of 1+ sheets | Of those, right |
|---|---|---|---|---|
| windingfield-b10, two reads (used for the fits) | 90.4 % | 94.6 % of 32,623 | 2,422 | 1,911 (78.9 %) |
| windingfield-b10, one read with `--neighbours` | 90.4 % | 94.65 % of 32,593 | 2,422 | 1,916 (79.1 %) |
| windingfield-c5, one read | 90.5 % | 94.6 % of 32,611 | 1,901 | 1,521 (80.0 %) |
| gap / 15 voxels | 88.4 % | 95.0 % of 26,896 | 1,288 | 922 (71.6 %) |

Most segments join two patches on the same sheet, and those counts are easy. The useful ones say there is at least one
sheet between two patches. On those the network gets about twice as many right as the gap rule, and a larger share of
its answers are right. The gap rule uses 15 voxels because that is the best single sheet spacing on the anchors, so this
comparison is as kind to it as it can be.

## The weights

Both use atlas-mini-h's architecture: the DINOvol g256 backbone and a small 3-D U-Net decoder, with one output head for h.

- `windingfield-c5` starts from the organisers' DINOvol g256 backbone, with all 10 blocks fine-tuned and the decoder and
  head trained from scratch. It was trained on PHerc0139 (traced sheets, with slices 6,320 to 6,740 held out) and
  PHerc. Paris. 4 (chains of clicked points) for 6,000 steps with seed 0, and the weights from step 4,000 were kept.
- `windingfield-b10` starts from atlas-mini-h's released weights, with all 10 backbone blocks fine-tuned on PHerc0139
  (the same slices held out) for 3,000 steps.

The training code is not part of this package.

## Limits

- Every fit is on PHerc0332 at 10,000 steps. We have not compared at 25,000 steps, the organisers' full recipe, or on any
  other scroll.
- Counting sheets as the gap / 15 voxels, through the same pipeline, gets about two thirds of the gain. The network's own
  share is +1.35 f025: the same sign on both seeds, but small.
- Where two sheets touch, the network tends to count one too few. That error goes the same way every time, so the loop
  check cannot catch it, and it adds up along a chain. This is why collections are kept short.
- Rays only cross patches that are already in the store, so the tool links existing surface and adds none.
- With 548,000 extra points, a fit needed more than 46 GB of RAM while it loads (33 GB without them). That was measured
  with the memory patches of 1.0.0; the two added in 1.1 lower the load ([reproduce.md](reproduce.md), last section).
- On top of the organisers' hand recipe, seven lines between slices 1,870 and 2,530 lose 0.3 to 6 points on both seeds.
  Near those lines our counts disagree with the hand fit's own counts less often than elsewhere (0.6 % against 1.6 %), so
  the loss seems to come from how the fit balances the extra constraints against its other terms.
