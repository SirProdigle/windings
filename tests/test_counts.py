"""The counting logic on a made-up spiral: three rays through three patches, one wrong count."""
import numpy as np

from windings import counts


def spiral():
    """three rays (0, 12 and 24 of 48: angles 0, pi / 2, pi), each crossing patches 0, 1, 2 in turn"""
    rows = []
    for ray, (dy, dx) in ((0, (0, 1)), (12, (1, 0)), (24, (0, -1))):
        rows += [[ray, p, 0, 0, 0, r * dy, r * dx, r] for p, r in enumerate((10, 20, 30))]
    pairs = np.array([[0, 1], [1, 2], [3, 4], [4, 5], [6, 7], [7, 8]])
    return np.array(rows, float), pairs


def test_sure_steps():
    dh = np.array([1.1, 0.7, np.nan, 2.0, -1.0])
    assert counts.sure_steps(dh, dh).tolist() == [1, -1, -1, 2, -1]


def test_loop_check_drops_the_count_the_loops_contradict():
    cross, pairs = spiral()
    steps = np.array([1, 1, 1, 1, 1, 3])    # patch 1 -> 2: one sheet on two rays, three on the third
    kept, _ = counts.loop_check(cross, pairs, steps, angles=48, sense=-1)
    assert kept.tolist() == [1, 1, 1, 1, 1, -1]


def test_runs_share_their_end_points():
    pairs = np.array([[0, 1], [1, 2], [2, 3], [3, 4]])
    pieces = counts.runs(pairs, np.array([0, 1, 1, 0]), max_points=3)
    assert pieces == [[(0, 0), (1, 0), (2, 1)], [(2, 0), (3, 1), (4, 1)]]
