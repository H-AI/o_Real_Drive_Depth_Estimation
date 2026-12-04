import numpy as np
from .providers.drive_data import ImageCapture


# TODO port the RANSAC method to generalized version
def triangulate_pts_3d(ij, imgs):
    """
    Estimates 3d position of a location based on "A generic sfm framework" by Ramalingam, Lodha, Sturm.
    https://perception.inrialpes.fr/Publications/2006/RLS06/RamalingamLodhaSturm-cviu2006.pdf

    :param ij: Nx2 array of N (i, j) pixel coordinates
    :param imgs: a list of N images corresponding to the N coordinates

    :return lla: Nx3 array of N (lat, lon, alt) coordinates of the estimated position
    """
    assert isinstance(ij, np.ndarray) and ij.ndim == 2 and ij.shape[1] == 2
    assert isinstance(imgs, list) and all([isinstance(i, ImageCapture) for i in imgs]), "imgs must be list of DriveData"
    assert len(imgs) == len(ij), "input dimension mismatch"

    # Extract calculations
    ref_img = imgs[0]  # use the first image as reference
    b, bba_sum, a_sum = np.zeros((3, 0)), np.zeros((3, 1)), np.zeros((3, 1))  # intiailize variables
    for ij0, img in zip(ij, imgs):  # loop over detections
        ai = ref_img.lla_to_enu(np.expand_dims(np.array(img.lla), 0)).T  # Camera ENU coordinates
        bi = img.pxl_to_vec(ij=np.expand_dims(ij0, 0)).T  # ENU vector in direction of detection
        b = np.hstack((b, bi))  # append Bi to end of B

        # Accumulate sums
        bba_sum += np.dot(bi.dot(bi.T), ai)
        a_sum += ai

    # Compute estimate of ray intersections
    ndet = len(imgs)  # number of detections
    bbt = b.dot(b.T)
    c = ndet * np.eye(3) - bbt
    cinv = np.linalg.inv(c)
    p = np.dot(np.eye(3) / ndet + bbt.dot(cinv) / ndet, a_sum) - cinv.dot(
        bba_sum)  # estimated intersection of detection rays

    # Create output location
    lla = ref_img.enu_to_lla(p.T)  # compute (lat, lon, alt) of ray intersectioin
    return lla
