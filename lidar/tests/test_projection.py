"""Offline projection and LiDAR range checks for the vizloc camera model."""


import numpy as np


def test_camera_projects_and_renders_known_enu_points():
    from vizloc.providers.drive_data import ImageCapture

    camera = ImageCapture(
        lla=(41.88, -87.62, 180.0), timestamp=0.0, img_id="synthetic",
        nrow=12, ncol=16, fov_deg_x=90.0, head_rad=0.0, prin_pt=(8.5, 6.5),
    )
    # The camera faces north. With focal length 8 px, 3 m east (or up)
    # at 4 m north shifts the projection 6 px right (or up).
    lla = camera.enu_to_lla([
        [0, 8, 0], [3, 4, 0], [0, 4, 3], [0, -4, 0], [8, 4, 0],
    ])
    pixels, visible = camera.project_points(lla)
    np.testing.assert_array_equal(visible, [True, True, True, False, False])
    np.testing.assert_allclose(
        pixels[visible], [[8.5, 6.5], [14.5, 6.5], [8.5, 0.5]], atol=1e-6
    )

    indices = camera.render_points(lla, pt_rad=1)
    assert indices.shape == (12, 16)
    np.testing.assert_array_equal(indices[[6, 6, 0], [8, 14, 8]], [0, 1, 2])
    assert indices[10, 2] == -1  # pixel with no projected return
    np.testing.assert_array_equal(np.unique(indices), [-1, 0, 1, 2])
    ranges = camera.distance_to(lla)
    np.testing.assert_allclose(ranges[visible], [8.0, 5.0, 5.0], atol=1e-6)
