"""The read's plumbing on a made-up scan, with a stand-in for the network that returns the scan itself as h."""
import numpy as np
import torch
import zarr

from windings import field


class Echo(torch.nn.Module):
    """h = the scan's own value, so h(b) - h(a) is known for any two points whatever cube they are read in"""

    def __init__(self):
        super().__init__()
        self.p = torch.nn.Parameter(torch.zeros(1))

    def forward(self, ct):
        return ct.float()


def scan(shape=(300, 260, 330), chunk=64):
    z, y, x = np.meshgrid(*[np.arange(n) for n in shape], indexing='ij')
    return zarr.array((z // 4 + y // 3 + x // 5).astype(np.uint8), chunks=(chunk,) * 3)


def test_chunks_give_the_same_cubes_and_fetch_each_chunk_once():
    vol = scan()
    full = np.asarray(vol[:])
    chunks = field.Chunks(vol, threads=4)
    lows = [(0, 0, 0), (64, 32, 100), (172, 132, 202), (100, 7, 13)]
    for low in lows + lows:
        z, y, x = low
        assert np.array_equal(chunks.cube(low), full[z:z + 128, y:y + 128, x:x + 128])
    assert chunks.fetched <= 5 * 5 * 6        # no more than the chunks there are, however often a cube is asked for


def segments(seed, n):
    rng = np.random.default_rng(seed)
    a = rng.integers(20, 200, (n, 3)).astype(np.float64)
    return a, a + rng.integers(-15, 16, (n, 3))


def test_read_counts_each_segment_in_its_own_cube_and_again_in_a_neighbour():
    vol = scan()
    full = np.asarray(vol[:]).astype(np.float64)
    a, b = segments(0, 400)
    want = full[tuple(b.astype(int).T)] - full[tuple(a.astype(int).T)]
    one = field.read(Echo(), vol, a, b, threads=2)
    assert np.isfinite(one).all() and np.allclose(one, want, atol=1e-3)
    dh, dh2 = field.read(Echo(), vol, a, b, threads=2, second=True)
    assert np.array_equal(dh, one)            # the second count changes nothing in the first
    twice = np.isfinite(dh2)
    assert twice.mean() > 0.5 and np.allclose(dh2[twice], want[twice], atol=1e-3)


class Counted(Echo):
    """the stand-in network, counting its forward passes and failing at pass `stop`"""

    def __init__(self, stop=0):
        super().__init__()
        self.calls, self.stop = 0, stop

    def forward(self, ct):
        self.calls += 1
        if self.calls == self.stop:
            raise RuntimeError('the link dropped')
        return ct.float()


def stopped(*args, **kw):
    """a read that fails at its sixth cube, leaving its state behind"""
    try:
        field.read(Counted(stop=6), *args, **kw)
    except RuntimeError:
        return
    raise AssertionError('the read was not stopped')


def test_read_goes_on_from_its_saved_state(tmp_path):
    vol = scan()
    a, b = segments(1, 300)
    for second in (False, True):
        first = Counted()
        whole = field.read(first, vol, a, b, batch=1, threads=1, second=second)
        state = tmp_path / f'read_state_{second}.npz'
        stopped(vol, a, b, batch=1, threads=1, every=2, second=second, state=state)
        done = int(np.load(state)['done'])
        assert 0 < done < 6
        rest = Counted()
        again = field.read(rest, vol, a, b, batch=1, threads=1, every=2, second=second, state=state)
        assert rest.calls == first.calls - done                                     # only the cubes not read yet ...
        assert np.array_equal(np.stack(whole), np.stack(again), equal_nan=True)     # ... and the counts are the same


def test_a_state_of_another_read_is_not_gone_on_from(tmp_path):
    vol = scan()
    a, b = segments(2, 300)
    state = tmp_path / 'read_state.npz'
    stopped(vol, a, b, batch=1, threads=1, every=2, state=state, tag='one network')
    saved = state.read_bytes()
    for kw in (dict(tag='another network'), dict(tag='one network', shift=32), dict(tag='one network', second=True)):
        alone = Counted()
        want = field.read(alone, vol, a, b, batch=1, threads=1, **kw)
        state.write_bytes(saved)
        model = Counted()
        got = field.read(model, vol, a, b, batch=1, threads=1, state=state, **kw)
        assert model.calls == alone.calls                                           # every cube read again
        assert np.array_equal(np.stack(want), np.stack(got), equal_nan=True)
