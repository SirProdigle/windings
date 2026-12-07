"""The winding field: a 3-D network that gives every voxel of a 128-voxel cube of scan a number h, one more per sheet
outward. The number of sheets between two points of one cube is h(b) - h(a)."""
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


def _block(volume, low, tries=4):
    """one cube of scan as uint8; a failed remote read is retried after 10, 20, 40 s"""
    sl = tuple(slice(int(v), int(v) + SIDE) for v in low)
    for k in range(tries - 1):
        try:
            return np.clip(np.asarray(volume[sl]), 0, 255).astype(np.uint8)
        except (OSError, TimeoutError) as e:
            print(f'read of cube {tuple(int(v) for v in low)} failed ({e}); retrying', flush=True)
            time.sleep(10 * 2 ** k)
    return np.clip(np.asarray(volume[sl]), 0, 255).astype(np.uint8)


def _sample(h, pos):
    """h (1, Z, Y, X) at points pos (1, N, 3) zyx, trilinear -> (1, N)"""
    _, Z, Y, X = h.shape
    g = torch.stack([pos[..., 2] / (X - 1), pos[..., 1] / (Y - 1), pos[..., 0] / (Z - 1)], -1) * 2 - 1
    return nn.functional.grid_sample(h[:, None], g[:, :, None, None, :], mode='bilinear', align_corners=True)[:, 0, :, 0, 0]


def read(model, volume, a, b, shift=0, grid=64, batch=4, every=500):
    """h(b) - h(a) for every segment (a, b: (n, 3) zyx voxels of the volume), each read in one cube; NaN where a segment does
    not fit in one. Segments up to about 2 * (64 - grid / 2 - MARGIN) voxels long fit (grid 64: 56)."""
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    dh = np.full(len(a), np.nan, np.float32)
    low, inside = cubes(a, b, volume.shape[-3:], shift, grid)
    idx = np.flatnonzero(inside)
    corners, which = np.unique(low[idx], axis=0, return_inverse=True)
    which = which.ravel()
    order = np.argsort(which, kind='stable')
    bounds = np.searchsorted(which[order], np.arange(len(corners) + 1))
    dev = next(model.parameters()).device
    t0 = time.time()
    for k0 in range(0, len(corners), batch):
        ks = range(k0, min(len(corners), k0 + batch))
        ct = torch.from_numpy(np.stack([_block(volume, corners[k]) for k in ks])).to(dev)
        with torch.inference_mode(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == 'cuda'):
            h = model(ct).float()
            for j, k in enumerate(ks):
                sel = idx[order[bounds[k]:bounds[k + 1]]]
                pts = torch.from_numpy(np.concatenate([a[sel], b[sel]]) - corners[k]).float().to(dev)[None]
                v = _sample(h[j:j + 1], pts)[0].cpu().numpy()
                dh[sel] = v[len(sel):] - v[:len(sel)]
        if (k0 // batch) % every == 0 or ks[-1] == len(corners) - 1:
            print(f'{ks[-1] + 1:,} / {len(corners):,} cubes, {time.time() - t0:.0f} s', flush=True)
    return dh
