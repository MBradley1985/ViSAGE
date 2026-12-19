"""The nearest-halo index builds its tree only when asked, and answers as
a tree built up front does."""

import numpy as np
from scipy.spatial import KDTree

from visage.utils.kdtree import NearestHaloIndex


def test_lazy_tree_answers_the_same():
    rng = np.random.default_rng(3)
    pts = rng.uniform(0, 100, (20_000, 3)).astype(np.float32)
    idx = NearestHaloIndex()
    idx.update(pts)
    assert idx._tree is None  # nothing built on update
    ref = KDTree(pts)
    for q in rng.uniform(0, 100, (200, 3)):
        assert idx.nearest(tuple(q)) == int(ref.query(q)[1])
        got = np.sort(idx.within_radius(tuple(q), 3.0))
        np.testing.assert_array_equal(
            got, np.sort(ref.query_ball_point(q, 3.0))
        )
    assert idx._tree is not None
