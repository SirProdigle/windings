# windings: automatic winding constraints for the spiral fitter

The Vesuvius Challenge spiral fitter (`villa/spiral-fitting`) unrolls a scroll from many small patches of surface. To fit
them together it needs to know how many sheets lie between patches. On its test scroll, PHerc0332, that comes from people:
303 hand-traced fibres and 209 anchor collections.

This package gets the same kind of information from the scan alone. A network counts the sheets between neighbouring
patches along rays from the scroll's centre. The counts that are clear and consistent become point collections that the
fitter reads as they are. The fitter itself is unchanged.

![Rays through the patches of PHerc0332 at one height](docs/rays.png)

## Result

PHerc0332, scored by the organisers' own frozen scorer on their 51 hand-traced lines. Each fit is their recipe for 10,000
steps, run with two seeds. f025 is the share of line points that the fit puts on the right sheet (within a quarter turn).
Held-out patches is the share of 597 patches, kept out of the fit, that it places on the right sheet.

| Fit | Hand input | f025, seed 1 / 2 | Held-out patches |
|---|---|---|---|
| Fully automatic | none | 45.2 / 46.2 | 60.9 / 60.7 |
| Fully automatic + these constraints | none | **49.4 / 49.9** | **65.1 / 66.0** |
| Fully automatic + the same pipeline, counts from gap / 15 voxels | none | 48.4 / 48.2 | 62.8 / 65.3 |
| The organisers' recipe (WC21) | fibres, anchors | 54.0 / 54.1 | 69.6 / 69.6 |
| WC21 + these constraints | fibres, anchors | 55.2 / 54.9 | 70.0 / 69.9 |

- Without any hand input, the constraints win back close to half of what the hand annotation is worth: +4.2 and +3.7 f025.
  The organisers' promotion gate promotes the change on both seeds (mean +3.96, 90 % interval +3.03 to +4.97). Held-out
  patches gain 4.3 and 5.3 points, and held-out fibres are no worse.
- About two thirds of that gain comes from the pipeline alone: the same rays and checks with counts from the gap between
  patches (row 3). The network adds +1.35 on top (90 % interval +0.79 to +1.93).
- On top of the full hand recipe the constraints add about one point (+1.2 and +0.8).

![Change per truth line](docs/lines.png)

## How it works

1. **Rays.** Every 64 slices, 48 rays leave the scroll's centre line. Each ray crosses the fitter's patches one after
   another. Each pair of neighbouring crossings is a segment.
2. **Count.** The winding field, a 3-D network, reads a 128-voxel cube of scan around each segment. It gives every voxel a
   number that goes up by one per sheet outward. The difference between the segment's ends is its count of sheets.
3. **Keep the clear counts.** A count must be within a quarter of a whole number.
4. **Check the loops.** One winding number per patch is fitted to all counts at once. A count that disagrees with the loops
   through its two patches by more than half a sheet is dropped.
5. **Write.** Each unbroken run of kept counts along a ray becomes short point collections (at most six points, each sharing
   its end with the next). They go into a copy of the fitter's store under the tag `auto-windings`.

Nothing reads the scroll's truth. The network never saw PHerc0332, the settings were fixed before any fit was scored, and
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
and records its settings there.

On one RTX 4090 and a 16-core CPU, for PHerc0332 between slices 1,700 and 4,600 (85,151 patches, 538,983 segments): rays
6 minutes, read 16 minutes from a local copy of the scan (34,178 cubes; about 4 hours over the internet), collections
1 minute, store 7 minutes. The read fits in 5 GB of GPU memory. A fit with the constraints added needs more than 46 GB of
RAM.

## Weights

Download from the [release](../../releases/latest). Both are CC BY-NC 4.0, like the scan data they were trained on.

| File | What | Kept counts of one sheet or more that are right |
|---|---|---|
| `windingfield-c5.pt` (use this) | The organisers' DINOvol backbone with a decoder trained from scratch on PHerc0139 and PHerc. Paris. 4 | 1,521 of 1,901 (80.0 %) |
| `windingfield-b10.pt` | atlas-mini-h fine-tuned on PHerc0139; the fits above used it (with `--reads 2`) | 1,911 of 2,422 (78.9 %) |

Counts are checked where the organisers' winding anchors give the truth at both ends of a segment (36,974 segments). For
comparison, counting the gap / 15 voxels gets 922 of 1,288 right (71.6 %). Neither network saw PHerc0332.

## Reproduce the results

[docs/reproduce.md](docs/reproduce.md): setup, the ten fits, the gate, and what each costs.

## Licence

Code: MIT. Weights: CC BY-NC 4.0. Vendored code keeps its own licence ([windings/vendor](windings/vendor/README.md)).
