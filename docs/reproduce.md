# Reproduce the PHerc0332 results

The results come from ten fits: five settings, each with two seeds, all at the organisers' stage Va (10,000 steps). Each
is scored by the organisers' frozen scorer, and pairs of settings are compared with their promotion gate.

## 1. Setup

On Ubuntu 24.04 with an NVIDIA GPU (12 GB or more), about 40 GB of free disk and sudo:

```bash
bash fitter/setup.sh ~/0332          # villa at 0bddf2757 and its env, the dataset, Lasagna; prints the three exports
export DATA=~/0332/dataset VILLA=~/0332/villa LASAGNA=~/0332/lasagna
PY=$VILLA/spiral-fitting/.venv/bin/python
```

## 2. The constraints

The results in the README used `windingfield-b10` with two reads, as below. `windingfield-c5` with one read is the
default for new work: it never saw PHerc0332 and its training log is published. Its counts are as accurate as b10's, but
no fit has been run with them yet.

```bash
W=work/z1700
$PY -m windings rays $W --store $DATA/wc21/m1121seam22_wc21.vcobj --umbilicus $DATA/umbilicus/umbilicus.json \
    --z0 1700 --z1 4600 --exclude $DATA/wc21/inputs/overrides_Va_WC21_s1_10k.json --anchors $DATA/anchors
$PY -m windings read $W --weights windingfield-b10.pt --reads 2 \
    --volume https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0332/volumes/20251211183505-2.399um-0.2m-78keV-masked.zarr/2
$PY -m windings collections $W --sense -1               # 123,773 collections, 547,897 points

cp -r $W work/z1700_gap                                  # the control: the same rays, counts from the gap / 15 voxels
$PY -m windings collections work/z1700_gap --sense -1 --pitch 15

mkdir -p stores
for s in ours gap; do cp --reflink=auto $DATA/wc21/m1121seam22_wc21.vcobj stores/$s.vcobj; done
$PY -m windings store $W --into stores/ours.vcobj
$PY -m windings store work/z1700_gap --into stores/gap.vcobj
```

A `read` or a `store` that was stopped goes on where it stopped when the same line is run again.

To skip the read, take the work folder the fits used from the release (`PHerc0332-z1700-b10.tar.gz`: rays, counts and
collections) and go straight to `store`:

```bash
mkdir -p work && tar -xzf PHerc0332-z1700-b10.tar.gz -C work
```

`rays --anchors` records the true counts so that `collections` can score its own (in `collections.json`). No other step
uses them.

## 3. The fits

```bash
AUTO='{"object_store_fiber_tags": ["auto"], "object_store_pcl_tags": []}'               # no hand fibres or anchors
AUTO_PLUS='{"object_store_fiber_tags": ["auto"], "object_store_pcl_tags": ["auto-windings"]}'
WC21_PLUS='{"object_store_pcl_tags": {"+": ["auto-windings"]}}'                         # WC21's own tags, plus ours
for s in 1 2; do
  bash fitter/arm.sh runs/wc21      --seed $s --set '{}'
  bash fitter/arm.sh runs/wc21_ours --seed $s --set "$WC21_PLUS" --store stores/ours.vcobj
  bash fitter/arm.sh runs/auto      --seed $s --set "$AUTO"
  bash fitter/arm.sh runs/auto_ours --seed $s --set "$AUTO_PLUS" --store stores/ours.vcobj
  bash fitter/arm.sh runs/auto_gap  --seed $s --set "$AUTO_PLUS" --store stores/gap.vcobj
done
```

Each fit writes a line `TSCORE Va_s<seed> f025 ... f05 ... held_patches ...` to `runs/<name>/logs/arm.log`. Our results,
seed 1 / seed 2:

| Run | f025 | f05 | held patches |
|---|---|---|---|
| wc21 | 54.00 / 54.13 | 84.15 / 84.30 | 69.64 / 69.62 |
| wc21_ours | 55.21 / 54.92 | 85.21 / 85.07 | 70.00 / 69.92 |
| auto | 45.22 / 46.17 | 74.89 / 76.11 | 60.85 / 60.66 |
| auto_ours | 49.42 / 49.89 | 80.79 / 81.15 | 65.12 / 66.01 |
| auto_gap | 48.44 / 48.17 | 79.49 / 79.68 | 62.82 / 65.29 |

Replays are close but not exact: our run of WC21 seed 1 gave 54.00 where the organisers published 54.12. Expect
differences of about a tenth of a point.

## 4. The gate

```bash
bash fitter/gate.sh runs/auto_ours runs/auto        # PROMOTE: f025 +4.20 / +3.72
bash fitter/gate.sh runs/auto_gap runs/auto         # PROMOTE: f025 +3.21 / +2.00
bash fitter/gate.sh runs/auto_ours runs/auto_gap    # the network's share: +0.98 / +1.72, not promoted (seed 1 is under +1.0)
bash fitter/gate.sh runs/wc21_ours runs/wc21        # +1.21 / +0.80, not promoted (seed 2 is under +1.0)
```

## Time, memory and cost

| Step | Time | Needs |
|---|---|---|
| rays | 6 min | CPU only |
| read | about 16 min a read on an RTX 4090 from a local copy of the scan; over the internet about 4 h with 1.0.0 and about a fifth of that with 1.1 (576 cubes: 67 s against 313 s) | 5 GB of GPU memory |
| collections | 1 min | CPU only |
| store | 7 min | CPU only |
| a fit on WC21's own objects | 1.5 to 3 h | 33 GB of RAM, 12 GB of GPU memory |
| a fit with the constraints added | 2 to 7 h | more than 46 GB of RAM, 12 GB of GPU memory |

The fitter's speed depends on the CPU, so a faster GPU does not make it quicker. RAM is the limit: we ran the fits with
constraints on rented A100 SXM machines for their 117 GB of RAM, about 7 hours and $15 each.

`fitter/patches/` holds changes to the fitter that only reduce its memory use. Five came with 1.0.0: they keep the
evaluation quads in host memory, release the store snapshot after setup, slim down an index and the load, and keep a
memory-mapped copy of the loaded inputs so that a resumed fit skips the load. The scores are the same with or without
them. 1.1 adds two: the track exclusion is indexed one slab of z at a time (2.5 GiB where one index took 7.2), and the
store's records are kept packed while the fit reads them. With these two the fitter prints the same input digest and
keeps the same tracks as without. arm.sh applies all seven.

What the two change, measured on fits of 10,000 steps (the times above and the 33 and 46 GB in the table are from
before them):

| Fit | Measured | 1.0.0's five patches | all seven |
|---|---|---|---|
| WC21's own objects | highest RAM while loading | 32.3 GiB | 25.6 GiB |
| 424,124 collections added (3.4 times those above) | highest RAM while loading | 49.7 GB | 36.5 GB |
| the same | RAM while training | 42.0 GB | 29.8 GB |
| the same | highest RAM of the whole run | 65.8 GB | 45.2 GB with `ARM_EVAL_ON_HOST=0` |

Once collections are added, the highest point of a run is the evaluation that ends every fit and held-out pass. arm.sh
keeps its quads in host memory, which suits a 12 GB GPU and costs 15 to 24 GB of RAM for a minute. `ARM_EVAL_ON_HOST=0`
puts them on the GPU first, as the fitter does unpatched: with the 424,124 collections that took 24 GB of GPU memory for
ten seconds and 10 GB of RAM. That fit then ran whole on a rented A40 (48 GB of GPU memory, 46.6 GiB of RAM) in 5.8
hours for $3.40, with 1.4 GB of RAM to spare: take a machine with more if you can. The fits of the results above have
not been run again with the seven patches.
