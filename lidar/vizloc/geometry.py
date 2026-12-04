import cv2
import pyquaternion
import pymap3d as p3d
import numpy as np


def fov_to_focal(fov_deg, sens_sz):
    """
    Converts field-of-view to focal length

    :param fov_deg: field-of-view, in degrees
    :param sens_sz: sensor size, in arbitrary units

    :return: focal length, in same units as input sensor size
    """
    return 0.5 * sens_sz / np.tan(0.5 * np.deg2rad(fov_deg))


def focal_to_fov(focal_len, sens_sz):
    """
    Converts field-of-view to focal length

    :param focal_len: focal length, in arbitrary units
    :param sens_sz: sensor size, in same units as input focal length

    :return: field-of-view, in degrees
    """
    return np.rad2deg(2 * np.arctan(0.5 * sens_sz / focal_len))


def heading_to_rvec(head_rad):
    """
    Converts a heading (radians from north) to an openCV orientation vector. Assumes the camera x-axis is parallel to
    the ground, and y axis is perpendicular.

    :param head_rad: heading, radians from north
    :return rvec: a 3-element orientation vector
    """
    # Create the rotation matrix based on heading. This can be derived from first-principles
    rot_mat = [[np.cos(head_rad), -np.sin(head_rad), 0],
               [0,                0,                -1],
               [np.sin(head_rad), np.cos(head_rad),  0]]
    rvec, _ = cv2.Rodrigues(np.array(rot_mat))  # convert rotation matrix to openCV rvec format
    return rvec


def rvec_to_point_vec(rvec):
    """
    Converts a camera orientation to a 3d direction (in ENU coordinates)

    :param rvec: a 3-element orientation vector

    :return: 3-element ENU vector describing the direction that the camera faces
    """
    rot_mat, _ = cv2.Rodrigues(rvec)
    return rot_mat[2]


def rvec_to_heading(rvec):
    """
    Converts a camera orientation to a heading (radians from north)

    :param rvec: a 3-element orientation vector
    :return: heading (radians from north)
    """
    rot_mat, _ = cv2.Rodrigues(rvec)
    return np.arctan2(rot_mat[2, 0], rot_mat[2, 1])  # camera z-axis points in direction of heading


def cross_matrix(vv):
    """
    Computes the 3x3 "cross matrix" [v]_x for an input 3-vector v

    :param vv: 3-vector

    :return cross_mat: 3x3 "cross matrix" [v]_x
    """
    if not isinstance(vv, np.ndarray) or vv.size != 3:
        raise IOError("Input vv must be a 3-element ndarray")

    return np.array([[0, -vv[2], vv[1]],
                     [vv[2], 0, -vv[0]],
                     [-vv[1], vv[0], 0]])


def quaternion_to_rvec(qq):
    """
    Converts a 3d orientation from quaternion representation to openCV Rodrigues representation

    :param qq: 4-element quaternion array

    :return rvec: Rodrigues representation
    """
    if len(qq) != 4:
        raise IOError("Input qq must be 4-element array")
    rot_mat = pyquaternion.Quaternion(qq).rotation_matrix  # convert quaternion to rotation matrix
    rvec, _ = cv2.Rodrigues(rot_mat)  # convert rotation matrix to cv2 rvec format
    return rvec


def rvec_to_quaternion(rvec):
    """
    Converts a 3d orientation from penCV Rodrigues angles to quaternion representation

    :param rvec: Rodrigues representation

    :return: 4-element quaternion array
    """
    return pyquaternion.Quaternion(matrix=cv2.Rodrigues(rvec)[0])


def rvectvec_to_enu(rvec, tvec):
    """Converts rvec, tvec pair to xyz position"""
    return -cv2.Rodrigues(rvec)[0].T.dot(tvec)


def get_intrinsics(fov_deg_x, img_nrow, img_ncol, fov_deg_y=None, prin_pt=None, skew=0.0):
    """
    Computes camera intrinsic parameters

    :param fov_deg_x: horizontal field-of-view, in degrees
    :param fov_deg_y: vertical field-of-view, in degrees (if None, assume square pixels, and derive from image size
    and fov_deg_x)
    :param img_nrow: image size; number of pixels in vertical dimension
    :param img_ncol: image size; number of pixels in horizontal dimension
    :param prin_pt: principal point (x, y), in pixels. If None, sets to image center
    :param skew: skew parameter for camera

    :return cam_mat: 3x3 intrinsic camera matrix
    :return focal_len: focal length (in units of pixels)
    :return fov_deg: (horizontal, vertical) field-of-view, in degrees
    :return sens_sz: (horizontal, vertical) sensor size, in pixels
    :return prin_pt: (horizontal, vertical) position of principal point
    """
    assert 0 <= fov_deg_x <= 180, "fov_deg_x must be in [0, 180]"
    assert img_nrow > 0, "img_nrow must be positive"
    assert img_ncol > 0, "img_ncol must be positive"
    if fov_deg_y is not None:
        assert 0 <= fov_deg_y <= 180, "fov_deg_y must be in [0, 180]"
    if prin_pt is None:  # set principal point to image center
        prin_pt = (0.5 * img_ncol, 0.5 * img_nrow)
    else:
        assert len(prin_pt) == 2, "input prin_pt must be length-2 array"

    # Compute focal length, in units of horizontal pixels
    focal_len = fov_to_focal(fov_deg=fov_deg_x, sens_sz=img_ncol)
    if fov_deg_y is None:  # assume square pixels, and derive vertical field-of-view
        fov_deg_y = focal_to_fov(focal_len=focal_len, sens_sz=img_nrow)

    fov_deg = np.array((fov_deg_x, fov_deg_y))  # store field-of-view

    # Define (x,y) sensor size, in fixed units of horizontal pixels. If pixels are square, _sens_sz will equal the
    # image size
    sens_sz = np.array((float(img_ncol), 2 * focal_len * np.tan(0.5 * np.deg2rad(fov_deg_y))))

    # Create camera matrix
    cam_mat = np.array([(focal_len * img_ncol / sens_sz[0], skew, prin_pt[0]),
                        (0, focal_len * img_nrow / sens_sz[1], prin_pt[1]),
                        (0, 0, 1)])

    return cam_mat, focal_len, fov_deg, sens_sz, prin_pt, skew


def get_epipolar_lines(xy, fund_mat):
    """
    Compute the epipolar lines corresponding to input (x, y) points

    :param xy: Nx2 array
    :param fund_mat:
    :return:
    """
    # Check inputs
    assert isinstance(xy, np.ndarray)
    assert isinstance(fund_mat, np.ndarray) and fund_mat.shape == (3, 3), "fund_mat must be 3x3 matrix"
    if xy.ndim == 1:
        xy = np.expand_dims(xy, 0)
    assert xy.ndim == 2 and xy.shape[1] == 2, "xy must be Nx2 array"

    # Convert to homogenous coordinates
    xy = np.hstack((xy, np.ones((len(xy), 1))))
    epi_lines = fund_mat.dot(xy.T).T  # compute epipolar lines

    # normalize as suggested in: http://homepages.inf.ed.ac.uk/rbf/CVonline/LOCAL_COPIES/BEARDSLEY/node2.html
    for ll in epi_lines:
        ll /= np.linalg.norm(ll[:2])
    return epi_lines


def enu_to_lla(enu, lla0):
    """
    Convert (east, north, up) to (lat, lon, alt) with input world origin

    :param enu: Nx3 array of (east, north, up) coordinates
    :param lla0: (lat, lon, alt) tuple for "world origin"

    :return: Nx3 array of (lat, lon, alt) coordinates
    """

    # Check input format
    if not isinstance(enu, np.ndarray):
        enu = np.array(enu)
    if enu.ndim == 1:
        if len(enu) != 3:
            raise ValueError("Input enu must be Nx3 or 3-element array")
    elif enu.ndim == 2:
        if enu.shape[1] != 3:
            raise ValueError("Input enu must be Nx3 or 3-element array")
    else:
        raise ValueError("Input enu must be Nx3 or 3-element array")
    if not isinstance(lla0, tuple) or len(lla0) != 3:
        raise ValueError("Input lla0 must be a 3-element tuple")

    # Convert coordinates
    return np.array(p3d.enu2geodetic(e=enu[:, 0] if enu.ndim == 2 else enu[0],
                                     n=enu[:, 1] if enu.ndim == 2 else enu[1],
                                     u=enu[:, 2] if enu.ndim == 2 else enu[2],
                                     lat0=lla0[0], lon0=lla0[1], h0=lla0[2])).T


def lla_to_enu(lla, lla0):
    """
    Convert (lat, lon, alt) to (east, north, up) using input world origin

    :param lla: Nx3 or 3-element array of (lat, lon, alt) for N points
    :param lla0: (lat, lon, alt) tuple for "world origin"

    :return enu: Nx3 array of meters (east, north, up) from camera for N points
    """
    # Check input format
    if not isinstance(lla, np.ndarray):
        lla = np.array(lla)
    if lla.ndim == 1:
        if len(lla) != 3:
            raise IOError("Input lla must be Nx3 or 3-element array")
    elif lla.ndim == 2:
        if lla.shape[1] != 3:
            raise IOError("Input lla must be Nx3 or 3-element array")
    else:
        raise IOError("Input lla must be Nx3 or 3-element array")
    if not isinstance(lla0, tuple) or len(lla0) != 3:
        raise ValueError("Input lla0 must be a 3-element tuple")

    # Convert coordinates
    return np.array(p3d.geodetic2enu(lat=lla[:, 0] if lla.ndim == 2 else lla[0],
                                     lon=lla[:, 1] if lla.ndim == 2 else lla[1],
                                     h=lla[:, 2] if lla.ndim == 2 else lla[2],
                                     lat0=lla0[0], lon0=lla0[1], h0=lla0[2])).T
