"""The winding field: a 3-D network that gives every voxel of a 128-voxel cube of scan a number h, one more per sheet
outward. The number of sheets between two points of one cube is h(b) - h(a)."""
import hashlib
import time

import numpy as np
import torch
from torch import nn

SIDE = 128      # cube side in voxels
MARGIN = 4      # a point this close to a cube face is not read in that cube


def _atlas():
    from .vendor import timm_layers
    timm_layers.install()
    from .vendor import atlas_mini_h
    return atlas_mini_h


class WindingField(nn.Module):
    """atlas-mini-h's DINOvol backbone and U-Net decoder, with one head that gives h per voxel"""

    def __init__(self, backbone_state):
        super().__init__()
        am = _atlas()
        base, am.base_backbone_weights = am.base_backbone_weights, lambda: backbone_state
        try:
            self.net = am.AtlasMiniH()
        finally:
            am.base_backbone_weights = base
        c = am.WIDTHS[-1]
        self.head = nn.Sequential(nn.Conv3d(c, c, 3, padding=1, bias=False), nn.GroupNorm(8, c), nn.SiLU(),
                                  nn.Conv3d(c, c, 3, padding=1, bias=False), nn.GroupNorm(8, c), nn.SiLU(),
                                  nn.Conv3d(c, 1, 1))

    def forward(self, ct):
        """ct (B, 128, 128, 128) uint8 -> h (B, 128, 128, 128) float32"""
        am, backbone, dec = _atlas(), self.net.backbone, self.net.decoder
        x = am.standardise(ct)
        b, _, d, hh, w = x.shape
        f = backbone.forward_features(x)
        tokens = f['x_norm_patchtokens'].transpose(1, 2).reshape(b, 480, d // 8, hh // 8, w // 8)
        skips = f['embed_skips']
        y = dec.bottom(dec.tokens(tokens))
        y = dec.block2(torch.cat((dec.up2(y), dec.skip2(skips[2])), 1))
        y = dec.block1(torch.cat((dec.up1(y), dec.skip1(skips[1])), 1))
        y = dec.block0(torch.cat((dec.up0(y), dec.skip0(skips[0]), x.to(y.dtype)), 1))
        return self.head(dec.refine(y))[:, 0].float()


def load(path, device='cpu'):
    """the field from a weights file (a state dict), in eval mode"""
    state = torch.load(path, map_location='cpu', weights_only=True)
    prefix = 'net.backbone.'
    model = WindingField({k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)})
    model.load_state_dict(state)
    return model.to(device).eval()


def open_volume(spec):
    """a scan as a zarr array: a local path or URL of one resolution level, e.g. .../PHerc0332/...-masked.zarr/2"""
    import zarr
    return zarr.open_array(spec, mode='r')


def cubes(a, b, shape, shift=0, grid=64):
    """the low corner of the cube each segment is read in: on a `grid` lattice offset by `shift`, centred near the
    segment's middle, kept inside the volume; and whether both ends lie at least MARGIN voxels inside it"""
    low = np.round(((a + b) / 2 - shift) / grid) * grid - SIDE // 2 + shift
    low = np.clip(low, 0, np.asarray(shape) - SIDE).astype(np.int64)
    ra, rb = a - low, b - low
    inside = np.all((ra >= MARGIN) & (ra <= SIDE - 1 - MARGIN) & (rb >= MARGIN) & (rb <= SIDE - 1 - MARGIN), 1)
    return low, inside


class Chunks:
    """The scan's chunks, each fetched once: a cache in front of the zarr array, filled ahead of the reader by a few threads.

    Neighbouring cubes overlap by half and share their chunks, so reading cube by cube asks a remote store for the same
    chunk again and again (PHerc0332: 114,697 requests for 6,756 distinct chunks). `keep` chunks are held (default: 2 GiB
    of them; least recently used out first); a failed read is retried after 2, 4, 8 and 16 s whatever the error."""

    def __init__(self, volume, keep=None, threads=16, tries=5):
        from collections import OrderedDict
        from concurrent.futures import ThreadPoolExecutor
        if volume.dtype != np.uint8:
            raise SystemExit(f'the volume is {volume.dtype}: the field reads the 8-bit scan (values 0 to 255)')
        self.shape = np.asarray(volume.shape[-3:]); self.size = np.asarray(volume.chunks[-3:])
        self.volume, self.tries = volume, tries
        self.keep = keep or max(64, 2 ** 31 // int(self.size.prod()))
        self.pool = ThreadPoolExecutor(threads) if threads > 1 else None
        self.held = OrderedDict()       # chunk index (z, y, x) -> its voxels, or the Future that will give them
        self.fetched = 0

    def _fetch(self, key):
        sl = tuple(slice(int(k * c), int(min((k + 1) * c, n))) for k, c, n in zip(key, self.size, self.shape))
        for k in range(self.tries):
            try:
                return np.asarray(self.volume[sl])
            except Exception as e:                      # a remote store fails in many ways (timeouts, resets, 5xx)
                if k == self.tries - 1:
                    raise
                print(f'read of chunk {key} failed ({type(e).__name__}: {e}); retrying', flush=True)
                time.sleep(2 * 2 ** k)

    def _keys(self, low):
        lo, hi = np.asarray(low) // self.size, (np.asarray(low) + SIDE - 1) // self.size
        return [(z, y, x) for z in range(lo[0], hi[0] + 1) for y in range(lo[1], hi[1] + 1) for x in range(lo[2], hi[2] + 1)]

    def want(self, lows):
        """start fetching the chunks under the cubes at `lows` (their low corners) that are not held yet"""
        for low in lows:
            for key in self._keys(low):
                if key in self.held:
                    self.held.move_to_end(key)
                else:
                    self.fetched += 1
                    self.held[key] = self.pool.submit(self._fetch, key) if self.pool else self._fetch(key)
        while len(self.held) > self.keep:
            self.held.popitem(last=False)

    def cube(self, low):
        """the cube of scan with its low corner at `low`, (SIDE, SIDE, SIDE) uint8"""
        low = np.asarray(low, np.int64)
        self.want([low])
        out = np.empty((SIDE,) * 3, np.uint8)
        for key in self._keys(low):
            v = self.held[key]
            if not isinstance(v, np.ndarray):
                v = self.held[key] = v.result()
            start = np.asarray(key) * self.size
            a = np.maximum(low, start); b = np.minimum(low + SIDE, start + v.shape)
            out[tuple(slice(p - q, r - q) for p, q, r in zip(a, low, b))] = v[tuple(slice(p - q, r - q) for p, q, r in zip(a, start, b))]
        return out


def _sample(h, pos):
    """h (1, Z, Y, X) at points pos (1, N, 3) zyx, trilinear -> (1, N)"""
    _, Z, Y, X = h.shape
    g = torch.stack([pos[..., 2] / (X - 1), pos[..., 1] / (Y - 1), pos[..., 0] / (Z - 1)], -1) * 2 - 1
    return nn.functional.grid_sample(h[:, None], g[:, :, None, None, :], mode='bilinear', align_corners=True)[:, 0, :, 0, 0]


def neighbours(a, b, corners, own, grid=64):
    """(segment, cube) for every cube of `corners`, other than the segment's own, that holds both ends of the segment at
    least MARGIN voxels inside it, with how deep inside (the smaller distance of its ends from a face). Cubes lie `grid`
    apart and are SIDE wide, so a segment's two ends sit in several of them: a second count of it costs no second pass."""
    span = int(corners.max()) + SIDE + 1
    code = lambda c: (c[:, 0] * span + c[:, 1]) * span + c[:, 2]
    keys = code(corners.astype(np.int64)); order = np.argsort(keys); keys = keys[order]
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    phase = corners[own] % grid                       # the lattice the segment's own cube lies on
    first = np.ceil((hi - (SIDE - 1 - MARGIN) - phase) / grid).astype(np.int64)
    segs, cubes_, depth = [], [], []
    for dz in range(2):
        for dy in range(2):
            for dx in range(2):
                low = (first + (dz, dy, dx)) * grid + phase
                ok = np.all((low >= 0) & (lo - low >= MARGIN) & (low + SIDE - 1 - hi >= MARGIN), 1)
                k = code(low[ok]); at = np.minimum(np.searchsorted(keys, k), len(keys) - 1)
                hit = keys[at] == k
                seg = np.flatnonzero(ok)[hit]; cube = order[at[hit]]
                other = cube != own[seg]
                seg, cube = seg[other], cube[other]
                segs.append(seg); cubes_.append(cube)
                depth.append(np.minimum(lo[seg] - corners[cube], corners[cube] + SIDE - 1 - hi[seg]).min(1))
    return np.concatenate(segs), np.concatenate(cubes_), np.concatenate(depth)


def read(model, volume, a, b, shift=0, grid=64, batch=4, every=500, second=False, threads=16, keep=None, state=None, tag=''):
    """h(b) - h(a) for every segment (a, b: (n, 3) zyx voxels of the volume), each read in the cube centred nearest its
    middle; NaN where a segment does not fit in one. Segments up to about 2 * (64 - grid / 2 - MARGIN) voxels long fit
    (grid 64: 56).

    second=True returns (dh, dh2): dh2 is a second count of the same segment from the neighbouring cube that holds it
    deepest (NaN where none does), taken from forward passes the first count needs anyway.

    `state`: a file the counts so far are saved to every `every` cubes; a read that finds it goes on from there, if it was
    written for the same segments and settings and the same `tag` (the caller's name for the weights and the scan)."""
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    dh = np.full(len(a), np.nan, np.float32); dh2 = dh.copy()
    low, inside = cubes(a, b, volume.shape[-3:], shift, grid)
    idx = np.flatnonzero(inside)
    corners, which = np.unique(low[idx], axis=0, return_inverse=True)
    which = which.ravel()
    order = np.argsort(which, kind='stable')
    bounds = np.searchsorted(which[order], np.arange(len(corners) + 1))
    if second:
        seg2, cube2, depth2 = neighbours(a[idx], b[idx], corners, which, grid)
        seg2 = idx[seg2]; o2 = np.argsort(cube2, kind='stable'); seg2, depth2 = seg2[o2], depth2[o2]
        bounds2 = np.searchsorted(cube2[o2], np.arange(len(corners) + 1))
        best = np.full(len(a), -1.0)                  # how deep the cube behind dh2 holds the segment
    done = 0
    key = hashlib.sha256(a.tobytes() + b.tobytes()
                         + repr((tuple(volume.shape), shift, grid, batch, second, tag)).encode()).hexdigest()
    if state is not None and state.exists():
        with np.load(state) as f:
            if 'key' in f and str(f['key']) == key:
                done, dh, dh2 = int(f['done']), f['dh'], f['dh2']
                if second:
                    best = f['best']
                print(f'going on from {state.name}: {done:,} of {len(corners):,} cubes are read', flush=True)
            else:
                print(f'{state.name} is from another read (other segments, weights, scan or settings): starting again', flush=True)
    dev = next(model.parameters()).device
    chunks = Chunks(volume, keep, threads)
    ahead = max(batch, 4 * threads)                   # cubes whose chunks are fetched before the reader gets to them
    t0 = time.time()

    def save(k):
        if state is not None:
            tmp = state.with_suffix('.tmp.npz')
            np.savez(tmp, dh=dh, dh2=dh2, best=best if second else np.zeros(0), done=k, key=key)
            tmp.replace(state)

    for k0 in range(done, len(corners), batch):
        ks = range(k0, min(len(corners), k0 + batch))
        chunks.want(corners[k0:k0 + batch + ahead])
        ct = torch.from_numpy(np.stack([chunks.cube(corners[k]) for k in ks])).to(dev)
        with torch.inference_mode(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == 'cuda'):
            h = model(ct).float()
            for j, k in enumerate(ks):
                sel = idx[order[bounds[k]:bounds[k + 1]]]
                more = seg2[bounds2[k]:bounds2[k + 1]] if second else sel[:0]
                both = np.concatenate([sel, more])
                pts = torch.from_numpy(np.concatenate([a[both], b[both]]) - corners[k]).float().to(dev)[None]
                v = _sample(h[j:j + 1], pts)[0].cpu().numpy()
                v = v[len(both):] - v[:len(both)]
                dh[sel] = v[:len(sel)]
                if len(more):
                    d = depth2[bounds2[k]:bounds2[k + 1]]
                    better = d > best[more]
                    dh2[more[better]] = v[len(sel):][better]; best[more[better]] = d[better]
        n = ks[-1] + 1
        if (k0 // batch) % every == 0 or n == len(corners):
            print(f'{n:,} / {len(corners):,} cubes, {time.time() - t0:.0f} s, {chunks.fetched:,} chunks fetched', flush=True)
            save(n)
    if chunks.pool:
        chunks.pool.shutdown()
    return (dh, dh2) if second else dh
