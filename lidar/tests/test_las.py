import numpy as np

from vizloc.util import save_las


def test_las_round_trip(tmp_path):
    import laspy

    path = tmp_path / "points.las"
    points = np.array([[41.8, -87.6, 12.0], [41.8, -87.6, 13.0]])
    save_las(path, points, intensity=np.array([7, 8]), timestamp=np.array([100, 101]))
    result = laspy.read(path)
    np.testing.assert_allclose(result.z, [12, 13])
    np.testing.assert_array_equal(result.intensity, [7, 8])
