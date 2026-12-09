# windings: automatic winding constraints for the spiral fitter

The Vesuvius Challenge spiral fitter (`villa/spiral-fitting`) unrolls a scroll from many small patches of surface. To fit
them together it needs to know how many sheets lie between patches. On its test scroll, PHerc0332, that comes from people:
303 hand-traced fibres and 209 anchor collections.

This package gets the same kind of information from the scan alone. A network counts the sheets between neighbouring
patches along rays from the scroll's centre, and the clear, consistent counts are written as point collections. The fitter
reads them with no change to its code.

![Rays through the patches of PHerc0332 at one height](docs/rays.png)

## Result

With no human input, the organisers' fitter puts about 46 % of the points on their hand-traced lines on the right sheet.
Adding these constraints raises that to about 50 %. Their full hand annotation reaches 54 %, so the constraints close about
half of that gap with no human work. On 597 patches that were kept out of the fit, the share placed on the right sheet goes
from 61 % to 65-66 %.

The fits are on PHerc0332, scored by the organisers' own frozen scorer on their 51 hand-traced lines. Each fit is their
recipe for 10,000 steps, run with two seeds. f025 is the share of line points that the fit puts on the right sheet
(within a quarter turn). Held-out patches is the share of those 597 patches placed on the right sheet.

| Fit | Hand input | f025, seed 1 / 2 | Held-out patches |
|---|---|---|---|
| Fully automatic | none | 45.2 / 46.2 | 60.9 / 60.7 |
| Fully automatic + these constraints | none | **49.4 / 49.9** | **65.1 / 66.0** |
| Fully automatic + the same pipeline, sheets counted as gap / 15 voxels | none | 48.4 / 48.2 | 62.8 / 65.3 |
| The organisers' recipe (WC21) | fibres, anchors | 54.0 / 54.1 | 69.6 / 69.6 |
| WC21 + these constraints | fibres, anchors | 55.2 / 54.9 | 70.0 / 69.9 |

- Without hand input, the constraints add 4.2 and 3.7 points of f025. The organisers' promotion gate accepts the change on
  both seeds (mean +3.96, 90 % interval +3.03 to +4.97). The 22 hand-traced fibres the organisers hold out also come out
  slightly better.
- Row 3 runs the same pipeline but counts sheets as the gap between patches divided by 15 voxels. It gets about two thirds
  of the gain, so the network's own share is +1.35 (90 % interval +0.79 to +1.93).
- On top of the full hand annotation, the constraints add about one point (+1.2 and +0.8).

![Change per truth line](docs/lines.png)

The picture below shows the same thing in cross-section. The coloured dots are one of the organisers' hand-traced lines,
which follows a single sheet round several turns of the scroll. Each dot is coloured by where the fit puts it: green on the
traced sheet, red on a different one. The left panels are the fully automatic fit, the right panels the same fit with these
constraints (seed 1). This is line 001010, the one that gains most (+8.7 points); the median line gains +4.4. The bottom row
enlarges the boxed stretch, where the two fits differ most.

![One traced sheet in cross-section, with and without the constraints](docs/section.jpg)

## How it works

1. Every 64 slices, 48 rays go out from the scroll's centre line. Each ray crosses the fitter's patches one after another,
   and each pair of neighbouring crossings is a segment.
2. The winding field, a 3-D network, reads a 128-voxel cube of scan around each segment. It gives every voxel a number that
   goes up by one per sheet outward, so the difference between a segment's two ends is the number of sheets between them.
3. A count is kept only if it is within a quarter of a whole number.
4. One winding number per patch is fitted to all the kept counts at once. Any count that misses that fit by more than half
   a sheet is dropped: following it round a loop of patches would not bring you back to the same sheet.
5. Each unbroken run of kept counts along a ray is written as short point collections (at most six points, each sharing its
   last point with the next). They go into a copy of the fitter's store under the tag `auto-windings`.

No step uses PHerc0332's truth. The network never saw this scroll, the settings were fixed before any fit was scored, and
the patches the scorer holds out are left out of the rays. [docs/method.md](docs/method.md) has the details and the limits.

## Use it

In the organisers' fitter environment ([fitter/setup.sh](fitter/setup.sh) builds it on Ubuntu):

```bash
pip install --no-deps "dinovol-2 @ git+https://github.com/ScrollPrize/villa@f05d1c52784fff342df1ce7dd9d35b397fac2e0e#subdirectory=dinovol" -e .
export VILLA=/path/to/villa                 # the checkout the fitter runs from
D=/path/to/PHerc0332/20251211183505         # the organisers' dataset
W=work/z1700

python -m windings rays $W --store $D/wc21/m1121seam22_wc21.vcobj --umbilicus $D/umbilicus/umbilicus.json \
    --z0 1700 --z1 4600 --exclude $D/wc21/inputs/overrides_Va_WC21_s1_10k.json
python -m windings read $W --weights windingfield-c5.pt \
    --volume https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0332/volumes/20251211183505-2.399um-0.2m-78keV-masked.zarr/2
python -m windings collections $W --sense -1
cp --reflink=auto $D/wc21/m1121seam22_wc21.vcobj mine.vcobj
python -m windings store $W --into mine.vcobj
```

Then fit `mine.vcobj` with `auto-windings` added to the fitter's `object_store_pcl_tags`. Every step writes into `$W`
and records its settings there. A `read` or a `store` that was stopped goes on where it stopped when the same line is run
again.

On one RTX 4090 and a 16-core CPU, for PHerc0332 between slices 1,700 and 4,600 (85,151 patches, 538,983 segments): rays
6 minutes, read 16 minutes from a local copy of the scan (34,178 cubes), collections 1 minute, store 7 minutes. Over the
internet the read took about 4 hours with 1.0.0; 1.1 reads a sample of 576 cubes in 67 seconds where 1.0.0 takes 313, so
expect about a fifth of that. The read fits in 5 GB of GPU memory. A fit with the constraints added needs more than
46 GB of RAM.

## Weights

Download from the [release](../../releases/latest). Both are under CC BY-NC 4.0.

| File | What | Kept counts of one sheet or more that are right |
|---|---|---|
| `windingfield-c5.pt` (use this) | The organisers' DINOvol backbone with a decoder trained from scratch on PHerc0139 and PHerc. Paris. 4 | 1,521 of 1,901 (80.0 %) |
| `windingfield-b10.pt` | atlas-mini-h fine-tuned on PHerc0139; the fits above used it (with `--reads 2`) | 1,911 of 2,422 (78.9 %) |

The last column is scored on the 36,974 segments where the organisers' winding anchors give the true count. Counting the
gap / 15 voxels instead gets 922 of 1,288 right (71.6 %). Neither network saw PHerc0332.

## Reproduce the results

[docs/reproduce.md](docs/reproduce.md) covers setup, the ten fits, the gate, and the time and memory each needs.

## Changes

**1.1.0** (9 December 2026). The counts, the collections and the results above are those of 1.0.0.

- `read` fetches each chunk of the scan once, with a few threads running ahead of the network (`--threads`). 1.0.0
  fetched every cube on its own: for PHerc0332 that was 114,697 chunk requests for 6,756 different chunks, and 273,024
  for 7,640 in the second pass of `--reads 2`. Over the internet, 576 cubes (the first 10,000 segments) took 67 seconds
  against 313, one run after the other on the same RTX 4090. From a local copy of the scan the GPU sets the pace and
  the time is about the same.
- A `read` that was stopped goes on from the counts it had saved, and so does a `store`. Running `store` a second time
  adds nothing; 1.0.0 stopped with "ingest refused".
- `read --neighbours` takes a second count of each segment from a neighbouring cube of the same pass, instead of the
  second pass of `--reads 2`. Against the anchors the kept counts are as often right
  ([docs/method.md](docs/method.md)), but no fit has been run with them yet.
- `fitter/`: two more memory patches. Loading a fit of the organisers' own objects now peaks at 25.6 GiB instead of 32.3,
  and a fit with 424,124 added collections ran whole in 45.2 GB on a rented A40 with `ARM_EVAL_ON_HOST=0`
  ([docs/reproduce.md](docs/reproduce.md), last section). `arm.sh` now builds the patched fitter files from the fitter's
  commit on every run; 1.0.0's patch loop cannot apply seven patches twice.

## Licence

Code: MIT. Weights: CC BY-NC 4.0. Vendored code keeps its own licence ([windings/vendor](windings/vendor/README.md)).
