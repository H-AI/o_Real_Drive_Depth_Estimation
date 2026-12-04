import cv2
import io
import os
import copy
import geojson as gj
import pymap3d as p3d
import numpy as np
from PIL import Image

from scipy.ndimage import maximum_filter
from shapely.geometry import Polygon, Point

from vizloc import geometry
from vizloc.image_utils import imwrite, line_to_plot_pts
GJ_PRECISION = 10  # number of decimal points for geojson

class DriveData:
    """Generic drive data from any collection source. Consists of a set of consecutive image captures"""

    def __init__(self):
        """Base constructor"""
        self.img = []  # initialize empty list of images  TODO rename this - LH 6/15/18
        self.captures = {}  # initialize empty set of capture instances

    def get_img(self, img_name):
        """
        Retrieves image with given name

        :param img_name: query name

        :return: ImageCapture object retrieved by query. None if it is not found
        """
        for img in self.img:
            if img.img_id == img_name:
                return img
        return None

    def create_geojson(self, json_path=None, show_path=False, clr=None, fov_ray_sz=1.0):
        """
        Create .json file of camera data for visualization on http://geojson.io

        :param json_path: path to write json file to. If None, no file is written
        :param show_path: bool flag indicating if camera path should be displayed in .json
        :param clr: 3-element list/tuple/ndarray indicating desired color
        :param fov_ray_sz: length of FOV plot

        :return geo_json: GeoJson object
        """
        # Create gejosn obj
        feats = [img.create_geojson(fov_ray_sz=fov_ray_sz, det_ray_sz=0, clr=clr) for img in self.img]

        # Add camera visualizations
        if show_path:
            lla = np.array([cam.lla for cam in self.img])  # extract camera lat/lon/alt
            feats.append(gj.Feature(geometry=gj.LineString(coordinates=lla[:, [1, 0]].tolist(), precision=GJ_PRECISION),
                                    properties={'clr': clr}))
        feats = gj.FeatureCollection(feats)
        if json_path:
            with open(json_path, 'w') as fid:
                gj.dump(feats, fid)
        return feats

    def add_capture(self, capture):
        """
        Append a capture to the list of images

        :param capture: an ImageCapture object

        :return: None; modifies self
        """

        if not isinstance(capture, ImageCapture):
            raise IOError("Input capture must be an ImageCapture object")

        capture.drive = self
        self.img.append(capture)

        # Grow list of capture instances
        if capture.timestamp in self.captures:
            self.captures[capture.timestamp].append(capture)
        else:
            self.captures[capture.timestamp] = [capture]

    def imwrite(self, out_dir):
        """
        Write out all images

        :param out_dir: directory to write to

        :return: None; writes to file
        """
        # Check inputs
        if not os.path.exists(out_dir):
            os.makedirs(out_dir)  # Create directory

        for nn, img in enumerate(self.img):  # Write images
            img_name = f'{img.img_id}.jpg' if not img.img_id.endswith('.jpg') else img.img_id
            print(f"Writing image {img_name} {nn+1} (of {len(self.img)}) to {out_dir}...")
            img.imwrite(os.path.join(out_dir, img_name))

    def mask_bound_box(self, lat_rng, lon_rng):
        """
        Masks to keep images within a bounding box

        :param lat_rng: bounding box latitude range
        :param lon_rng: bounding box longitude range

        :return: None; modifies self
        """
        lla = np.array([img.lla for img in self.img])
        self.mask_custom(mask=(min(lat_rng) <= lla[:, 0]) & (lla[:, 0] <= max(lat_rng)) &
                              (min(lon_rng) <= lla[:, 1]) & (lla[:, 1] <= max(lon_rng)))

    def mask_polygon(self, bound_poly):
        """
        Masks out images outside of a bounding polygon

        :param bound_poly: a Nx2 array bounding polygon in format [[lat0, lon0], [lat1, lon1], ... , [latN, lonN]]

        :return: None; modifies self
        """
        if not isinstance(bound_poly, Polygon):  # convert ndarray to polygon
            bound_poly = Polygon(bound_poly)
        assert isinstance(bound_poly, Polygon)

        # Mask out images
        imgs = self.img
        self.img = []
        self.captures = {}
        for img in imgs:
            if bound_poly.contains(Point(img.lla[0], img.lla[1])):
                self.add_capture(img)

    def mask_index(self, min_idx=0, max_idx=None):
        """
        Masks out images by index, keeping only images in range [min_idx, max_idx]

        :param min_idx: minimum image index
        :param max_idx: maximum image index

        :return: None; modifies self
        """
        if max_idx is None:
            max_idx = len(self.img)
        imgs = self.img[min_idx : max_idx]
        self.img = []
        self.captures = {}
        for img in imgs:
            self.add_capture(img)

    def mask_custom(self, mask):
        """
        Mask out images with a custom input mask

        :param mask: ndarray the size of self.img indicating which images to keep

        :return: None; modifies self
        """
        assert isinstance(mask, np.ndarray)
        assert len(mask) == len(self.img)

        # Extract original images
        imgs = np.array(self.img)[mask]

        # Redefine images
        self.img = []
        self.captures = {}
        for img in imgs:
            self.add_capture(img)

    def mask_heading(self, head_deg, dth=20):
        """
        Masks images to retain those with a desired heading

        :param head_deg: desired heading, in degrees
        :param dth: acceptable offset from desired heading (full angle)

        :return: None; modifies self
        """
        self.mask_custom(mask=np.array([img.head_diff(head_deg=head_deg) for img in self.img]) < dth)

    def mask_camera(self, cam_id):
        """
        Masks images to retain those with the desired camera id

        :param cam_id: camera ID

        :return: None; modifies self
        """
        self.mask_custom(mask=np.array([img.cam_id == cam_id for img in self.img]))

    def mask_timestamp(self, tmin, tmax):
        """
        Masks images to desired timestamp range

        :param tmin: minimum timestamp
        :param tmax: maximum timestamp

        :return: None; modifies self
        """
        assert tmax > tmin, "must have tmax > tmin"
        self.mask_custom(mask=np.array([tmin <= img.timestamp <= tmax for img in self.img]))

    def partition_by_camera(self):
        """
        Break this drive into sub-drives; one for each camera

        :return: Dictionary of DriveData objects, keyed by cameraID, containing only the images from that camera
        """
        drives = {}
        for tt in sorted(list(self.captures.keys())):
            for img in self.captures[tt]:
                if img.cam_id not in drives:
                    # Create a new drive of same type, and clear images
                    drives[img.cam_id] = copy.copy(self)
                    drives[img.cam_id].img = []
                    drives[img.cam_id].captures = {}
                drives[img.cam_id].add_capture(img)
        return drives

    def partition_by_dt(self, dt_thresh=None):
        """
        Break this drive into sub-drives, grouping images from sequential timestamps

        :param dt_thresh: threshold for timestamp delta; if None, computes automatically

        :return: List of DriveData objects
        """
        captures = self.captures
        if dt_thresh is None:  # automatically compute dt threshold
            dt = np.diff(list(captures.keys()))  # time between captures
            dt_med = np.median(dt)
            dt_mad = np.median(np.abs(dt - dt_med))  # median absolute deviation (MAD)
            dt_thresh = dt_med + 10 * dt_mad  # set threshold as 10x MAD
        dt = np.diff([img.timestamp for img in self.img])
        idx = np.where(dt > dt_thresh)[0]  # captures where the timestamp jumps

        drives = []  # initialize output
        for min_idx, max_idx in zip(np.hstack((0, idx + 1)), np.hstack((idx, len(self.img)))):
            new_drive = copy.copy(self)  # initialize new drive
            new_drive.mask_index(min_idx=min_idx, max_idx=max_idx)  # mask to selected images
            drives.append(new_drive)
        return drives

    def set_heading_as_bearing(self):
        """
        Sets the heading of all images equal to their bearing

        :return: None; modifies self
        """
        for img0, img1 in zip(self.img[:-1], self.img[1:]):
            enu = img0.lla_to_enu(lla=img1.lla)
            head_rad = np.arctan2(enu[0], enu[1])
            img0.set_pose(head_rad=head_rad)  # TODO do this in 3d instead of 2d?? - LH 3/19/21
        img1.set_pose(head_rad=head_rad)  # set final image heading to the same as the preceding image


class ImageCapture:
    """Generic image capture from any collection source"""

    def __init__(self, lla, timestamp, nrow, ncol, img_id, rvec=None, head_rad=None,
                 fov_deg_x=60.0, fov_deg_y=None, prin_pt=None, lens_dist=0.0, cam_id=0):
        """
        Constructor

        :param lla: (lat, lon, alt) of capture
        :param timestamp: POSIX time of capture
        :param nrow: number of pixel rows in the image
        :param ncol: number of pixel columns in the image
        :param img_id: a unique identifier for the image
        :param rvec: camera pose, as openCV 3-vector. This corresponds to a 3x3 rotation matrix, found as
        R = cv2.Rodrigues(rvec). The rotation matrix transforms world ENU orientation to camera orientation via
        X_cam = np.dot(R, X_world), where X_cam = [right, down, forward] from camera, and
        X_world = [east, north, up] from camera
        :param head_rad: heading (clockwise radians from north)
        :param fov_deg_x: horizontal field of view, in degrees
        :param fov_deg_y: vertical field of view, in degrees
        :param prin_pt: principal point (x, y), in pixels. If None, sets to image center
        :param lens_dist: lens distortion coefficient(s)
        :param cam_id: index to identify source camera
        """

        if not isinstance(lla, tuple) or len(lla) != 3:
            raise IOError("Input lla must be a 3-element tuple")
        if not isinstance(timestamp, float):
            raise IOError("Input timestamp must be a float value")
        if (rvec is None) == (head_rad is None):
            raise IOError("Must input one, and only one, rvec or head_rad")

        if head_rad is None:  # user input rvec to specify orientation
            if not isinstance(rvec, np.ndarray) or (len(rvec) != 3):
                raise IOError("Input rvec must be a 3-element ndarray")
        else:  # user input head_rad to specify orientation
            if not isinstance(head_rad, float):
                raise IOError("Input head_rad must be a float value")
            rvec = geometry.heading_to_rvec(head_rad=head_rad)  # derive rvec from heading
        assert isinstance(img_id, str), 'Input img_id must be a str'

        self.lla = lla  # TODO switch this to self.lat and self.lon - LH 6/15/18
        self.img_id = img_id
        self.cam_id = cam_id
        self.rvec = rvec
        self.timestamp = timestamp
        self.img_sz = {'nrow': nrow, 'ncol': ncol}

        # initialize intrinsics
        self._cam_mat = self.focal_len = self._sens_sz = \
            self._fov_deg = self._prin_pt = self._skew = self.lens_dist = None
        self.set_intrinsics(fov_deg_x=fov_deg_x, fov_deg_y=fov_deg_y, prin_pt=prin_pt, lens_dist=lens_dist)
        self.drive = None  # drive associated with camera

    def imread(self):
        """
        Default method for reading image data by converting image bytes. May be desirable to implement in each sub-class

        :return: array of pixel values
        """
        return np.array(Image.open(io.BytesIO(self.imread_bytes())))

    def imread_bytes(self):
        """
        Placeholder method for reading image raw byte data (must be implemented in sub-classes)

        :return: byte array of image
        """
        raise NotImplementedError("Method must be implemented in sub-class")

    def imshow(self):
        """Displays the image pixel data"""
        import matplotlib.pyplot as plt
        plt.imshow(self.imread())

    def imwrite(self, fname=True, crop_win=None, flip_bgr=False, resz=1.0):
        """
        Writes a given image to file with EXIF tags

        :param fname: path to output file. If True, use default self.img_id. If None,
        data will be written to returned byte array
        :param crop_win: [min_row, max_row, min_col, max_col]. Elements of -1 indicate
        :param flip_bgr: bool flag; True = convert input bgr to rgb; False = input is already rgb

        :return: None; writes to file
        """
        # Read image data
        img_in = self.imread()  # Read image
        img = img_in[:, :, [2, 1, 0]] if flip_bgr else img_in

        if crop_win is not None:  # crop image
            assert len(crop_win) == 4
            crop_win[0] = max(0, crop_win[0])
            crop_win[1] = img.shape[0] if crop_win[1] < 0 else crop_win[1]
            crop_win[2] = max(0, crop_win[2])
            crop_win[3] = img.shape[1] if crop_win[3] < 0 else crop_win[3]
            img = img[crop_win[0]:crop_win[1], crop_win[2]:crop_win[3], :]

        if resz != 1.0:  # resize image
            img = cv2.resize(img_in, (0, 0), fx=resz, fy=resz)

        img = Image.fromarray(img)  # convert to PIL

        # Extract heading, in degrees [0, 360)
        head_deg = np.rad2deg(np.mod(self.get_heading(), 2 * np.pi))

        # Determine focal length
        focal_len_35mm = 36.0 * self.focal_len / max(self._sens_sz)  # 35mm film produces 36x24mm pictures

        # Save image
        path = f'{self.img_id}.jpg' if not self.img_id.endswith('.jpg') else self.img_id
        return imwrite(img=img, lat_lon=self.lla[:2], head_deg=head_deg, timestamp=self.timestamp, bear_deg=None,
                       focal_len_35mm=focal_len_35mm, path=path if fname is True else fname)

    def set_intrinsics(self, fov_deg_x, fov_deg_y=None, prin_pt=None, skew=0.0, lens_dist=0.0):
        """
        Updates the camera intrinsic parameters

        :param fov_deg_x: horizontal field-of-view, in degrees
        :param fov_deg_y: vertical field-of-view, in degrees (if None, assume square pixels, and derive from image size
        and fov_deg_x)
        :param prin_pt: principal point (x, y), in pixels. If None, sets to image center
        :param skew: skew parameter for camera
        :param lens_dist: lens distortion coefficient(s)

        :return: None (modifies self)
        """
        self._cam_mat, self.focal_len, self._fov_deg, self._sens_sz, self._prin_pt, self._skew = \
            geometry.get_intrinsics(fov_deg_x=fov_deg_x, fov_deg_y=fov_deg_y, prin_pt=prin_pt, skew=skew,
                                    img_nrow=self.img_sz['nrow'], img_ncol=self.img_sz['ncol'])
        self.lens_dist = lens_dist  # set lens distortion

    def set_pose(self, lla=None, rvec=None, head_rad=None):
        """
        Updates the position and heading data for the camera

        :param lla: updated lat/lon/alt position (if None, lla remains unchanged)
        :param rvec: camera pose, as openCV 3-vector
        :param head_rad: updated heading = direction camera is pointing. Clockwise angle from north, in radians.
        If None, heading remains unchanged

        :return: None (modifies self)
        """
        if lla is not None:
            if not isinstance(lla, tuple) or len(lla) != 3:
                raise IOError("Input lla must be a 3-element tuple")
            self.lla = lla

        if rvec is not None:
            if head_rad is not None:
                raise IOError("Only one input rvec or head_rad is allowed")
            if not isinstance(rvec, np.ndarray) or (rvec.size != 3):
                raise IOError("rvec must be a 3-element ndarray")
            self.rvec = rvec
        elif head_rad is not None:
            if not isinstance(head_rad, float):
                raise IOError("Input heading must be a float")
            self.rvec = geometry.heading_to_rvec(head_rad)

    def get_heading(self, as_deg=False):
        """
        Retrieves camera heading (clockwise angle from north)

        :param as_deg: bool flag; True = return degrees; False = return radians

        :return: clockwise angle from north of the direction the camera is facing
        """
        head_rad = geometry.rvec_to_heading(rvec=self.rvec)
        return np.rad2deg(head_rad) if as_deg else head_rad

    def head_diff(self, head_rad=None, head_deg=None):
        """
        Computes difference in heading from input. Must input either head_rad OR head_deg

        :param head_rad: input heading in radians
        :param head_deg: input heading in degrees

        :return heading separation, in degrees:
        """
        assert np.logical_xor(head_rad is None, head_deg is None), "Input either head_rad or head_deg"
        if head_rad is None:
            head_rad = np.deg2rad(head_deg)  # convert to radians
        self_head_rad = self.get_heading()
        return np.rad2deg(np.arccos(np.cos(self_head_rad) * np.cos(head_rad) +
                                    np.sin(self_head_rad) * np.sin(head_rad)))

    def get_cam_mat(self):
        """Retrieves 3x3 camera matrix (protected element)"""
        return self._cam_mat

    def get_point_vec(self):
        """
        Retrieves the 3d direction of face of the camera (in ENU coordinates)

        :return: (east, north, up) vector of camera's face
        """
        return geometry.rvec_to_point_vec(rvec=self.rvec)

    def get_rot_matrix(self):
        """
        Retrieves the cameras rotation matrix (maps world coordinates to camera coordinates)

        :return: 3x3 rotation matrix as numpy array
        """
        return cv2.Rodrigues(self.rvec)[0]

    # noinspection PyTypeChecker,PyUnresolvedReferences
    def create_geojson(self, fov_ray_sz=1, json_path=None, clr=None, **kwargs):
        """
        Create .json file of camera data for visualization on http://geojson.io

        :param fov_ray_sz: length of plotted field of view. If == 0, then no FOV is created
        :param json_path: path to write .json file. If None, then no file is written
        :param clr: 3-element list/tuple/ndarray indicating desired color
        :param kwargs: additional feature properties

        :return geo_json: GeoJson object
        """
        lla, hd = (self.lla, self.get_heading())
        if fov_ray_sz > 0:
            # Compute FOV points
            fov_heading = hd + np.deg2rad(self._fov_deg[0]) / 2 * np.array([-1, 1])  # heading of field of view
            # Compute "camera body" points
            body_heading = hd + np.pi/2 * np.array([-1, 1])

            # convert heading (clockwise angle from north) to theta (counter-clockwise angle from east)
            fov_th, body_th = np.pi / 2 - fov_heading, np.pi / 2 - body_heading

            # Create FOV triangle
            fov_lat, fov_lon, _ = p3d.enu2geodetic(e=fov_ray_sz * np.cos(fov_th), n=fov_ray_sz * np.sin(fov_th),
                                                   u=np.zeros(fov_th.shape), lat0=lla[0], lon0=lla[1], h0=0)
            # Add line for "camera body"
            body_lat, body_lon, _ = p3d.enu2geodetic(e=fov_ray_sz / 2 * np.cos(body_th),
                                                     n=fov_ray_sz / 2 * np.sin(body_th),
                                                     u=np.zeros(body_th.shape), lat0=lla[0], lon0=lla[1], h0=0)
            poly = gj.Polygon(coordinates=[[(lla[1], lla[0]),
                                            (body_lon[0], body_lat[0]),
                                            (lla[1], lla[0]),
                                            (fov_lon[0], fov_lat[0]),
                                            (fov_lon[1], fov_lat[1]),
                                            (lla[1], lla[0]),
                                            (body_lon[1], body_lat[1]),
                                            (lla[1], lla[0])]], precision=GJ_PRECISION)
            props = {'name': self.img_id}
            props.update(kwargs)
            cam_feat = gj.Feature(geometry=poly, properties=props)
        if json_path:
            with open(json_path, 'w') as fid:
                gj.dump(cam_feat, fid)

        return cam_feat

    def get_dth(self, pxl_ij):
        """
        Compute the angle displacement, in radians, from FOV center to a pixel position

        :param pxl_ij: pixel (row, col) to compute angle to

        :return dth_x: x-direction angular displacement (radians) from FOV center to input pixel, in radians
        :return dth_y: y-direction angular displacement (radians) from FOV center to input pixel, in radians
        """
        # TODO redo these calculations with new model - LH 8/27/19
        # Compute displacement from image center to pixel
        dpxl = np.array((float(pxl_ij[1]) / self.img_sz['ncol'], float(pxl_ij[0]) / self.img_sz['nrow'])) - 0.5

        # Compute the angular displacement in each direction
        dth_x, dth_y = np.arctan2(dpxl * self._sens_sz, self.focal_len)

        return dth_x, dth_y

    def get_planar_points(self, cam_ht, ij=None):
        """
        Retrieves the depth of points on the ground plane for input pixels

        :param cam_ht: height of the camera above the ground plane
        :param ij: Nx2 array of (i,j) pixel coordinates. If None, all pixels are used
        :param ij: Nx2 array of (i,j) pixel coordinates. If None, all pixels are used

        :return lla: Nx3 ndarray of geodedic coordinates on the ground plane for each input pixel. If no ij input, lla
        is a MxNx3 array, matching the size of the image
        """
        # TODO have this method return that lat/lon/alt of points - LH 8/23/18
        # Extract ENU vectors corresponding to input pixels
        vec = self.pxl_to_vec(ij=ij).T

        # Now find the intersection of the vectors and the ground plane
        aa = -cam_ht / vec[2]  # points on vector satisfy (x,y,z) = a * vec for some a. Solve for intersection on plane
        mask = aa < 0  # pixels where the intersection is behind the camera
        for nn in range(3):  # scale vectors
            vec[nn] *= aa  # scale the vector to meet the ground plane
            vec[nn, mask] = np.nan  # ignore pixels where the intersection is behind the camera

        # Convert ENU to geodedic
        lla = np.array(p3d.enu2geodetic(e=vec[0], n=vec[1], u=vec[2],
                                        lat0=self.lla[0], lon0=self.lla[1], h0=self.lla[2])).T
        return lla if ij is not None else np.reshape(lla, (self.img_sz['nrow'], self.img_sz['ncol'], 3))

    def get_planar_mask(self):
        """
        Compute pixels that lie on the ground plane

        :return: binary mask indicating which pixels are on the ground plane
        """
        # TODO there is an elegant way to do this. Find it and implement - LH 7/8/20
        vec = self.pxl_to_vec(ij=None)  # Extract ENU vectors corresponding to all pixels
        mask = np.reshape(vec[:, 2] < 0, (self.img_sz['nrow'], self.img_sz['ncol']))  # find points on ground
        return mask

    def pxl_to_vec(self, ij=None, as_enu=True):
        """
        Converts pixel coordinates to a vector

        :param ij: Nx2 array of (i,j) pixel coordinates. If None, all pixels are used
        :param as_enu: bool value indicating that the output is in east-north-up coordinates. Otherwise they are in
        camera coordinates, where x is right, y is down and z is out.  In both cases, the camera is at the origin.

        :return vec: Nx3 array of (x,y,z) unit-vectors from the camera center, pointing in the direction of the pixel on
        the focal plane
        """
        if ij is None:  # use all pixels by default
            jj, ii = np.meshgrid(np.arange(self.img_sz['ncol']), np.arange(self.img_sz['nrow']))
            ij = np.vstack((ii.flatten(), jj.flatten())).T
        else:
            assert isinstance(ij, np.ndarray) and (ij.ndim == 2) and (ij.shape[1] == 2), "ij must be Nx2 ndarray"
        if len(ij) == 0:
            return np.zeros((0, 3))  # cv2.undistortPoints() will crash with empty ij

        # Apply lens distortion correction
        if isinstance(self.lens_dist, np.ndarray):
            ji = np.ascontiguousarray(np.expand_dims(ij[:, [1, 0]], 1), dtype='float32')
            dist_coeffs = np.zeros(5)
            nval = min(5, len(self.lens_dist))
            dist_coeffs[:nval] = self.lens_dist[:nval]
            xy = cv2.undistortPoints(src=ji, cameraMatrix=self._cam_mat, distCoeffs=dist_coeffs).squeeze(1)

            # xy is in "normalized coordinates", or position on the focal sensor
            xx = xy[:, 0]
            yy = xy[:, 1]
            zz = 1.0
        else:
            # Compute the pixel positions on the image sensor
            xx = (ij[:, 1] + 0.5 - self._prin_pt[0]) * self._sens_sz[0] / self.img_sz['ncol']
            yy = (ij[:, 0] + 0.5 - self._prin_pt[1]) * self._sens_sz[1] / self.img_sz['nrow']
            zz = self.focal_len

        # Normalize vector output
        mag = np.sqrt(xx ** 2 + yy ** 2 + zz ** 2)
        vec = np.vstack((xx / mag, yy / mag, zz / mag)).T

        # Multiplication by the inverse rotation matrix (its transpose) converts camera to ENU coordinates
        return np.dot(self.get_rot_matrix().T, vec.T).T if as_enu else vec

    def point_camera(self, pt, is_enu=True):
        """
        Point camera at a target at an input coordinate. Maintains that the camera x-axis is parallel to the
        ground plane

        :param pt: (east, north, up) or (lat, lon, alt) coordinates of target (format depends on input is_enu).
        Origin is at the camera location
        :param is_enu: bool value. True = pt is in ENU coordinates; False = pt is in (lat, lon, alt) coordinates

        :return: None; modifies self
        """
        if not isinstance(pt, np.ndarray) or pt.size != 3:
            raise IOError("Input pt must be a 3-element ndarray")

        if not is_enu:  # convert (lat, lon, alt) to enu
            pt = np.array(p3d.geodetic2enu(lat=pt[0], lon=pt[1], h=pt[2],
                                           lat0=self.lla[0], lon0=self.lla[1], h0=self.lla[2]))
        # When the camera is pointed at the input enu coordinate, the camera z-axis will point in the direction of
        # the point
        zz = np.squeeze(pt) / np.linalg.norm(pt)
        # The camera x-axis is parallel to the ground, so its z-componenet is zero. It is also perpendicular to zz, so
        # that dot(zz, xx) = 0
        xx = np.array([zz[1], -zz[0], 0.0])
        xx /= np.linalg.norm(xx)  # normalize
        # Finally, the y-axis of the camera is perpendicular to both zz and xx, so find it as the cross product
        yy = np.cross(zz, xx)

        # Combine into rotation matrix
        rot_mat = np.vstack((xx, yy, zz))

        # Set pose
        rvec, _ = cv2.Rodrigues(rot_mat)
        self.set_pose(rvec=rvec)

    def get_projection_mat(self, ref_lla=None):
        """
        Compute the projection matrix for image. Assumes the world origin is at camera center

        :param ref_lla: Nx3 array of (lat, lon, alt) coordinates of world origin

        :return: 3x4 projection matrix for image
        """
        # Check inputs
        if ref_lla is None:
            ref_lla = self.lla  # set world origin at camera position, by default
        elif len(ref_lla) != 3:
            raise IOError("Input ref_lla must be a 3-element array")

        # Compute extrinsic matrix
        rot_mat, _ = cv2.Rodrigues(self.rvec)  # extract rotation matrix
        cam_loc = p3d.geodetic2enu(lat=self.lla[0], lon=self.lla[1], h=self.lla[2],
                                   lat0=ref_lla[0], lon0=ref_lla[1], h0=ref_lla[2])
        tvec = -np.dot(rot_mat, cam_loc)  # translation vector
        rt = np.hstack((rot_mat, np.expand_dims(tvec, axis=1)))  # [R | t] matrix

        return np.dot(self._cam_mat, rt)  # compute projection matrix

    def project_points(self, lla):
        """
        Projects world points to the camera pixel coordinates

        :param lla: Nx3 array of (lat, lon, alt) coordinates of N world points

        :return pxl: Nx2 array of (x, y) coordinates of N pixel points
        :return mask: N-element array indicating which points project within the image
        """
        # Check inputs  TODO add these checks, allow single coordinate input - LH 9/13/18
        # if not isinstance(lla, np.ndarray) or lla.shape[1] != 3:
        #     raise IOError("Input lla must be an Nx3 ndarray")

        # TODO check sub-pixel accuracy. Does pixel index start at 0? - LH 8/29/19
        # TODO Do we project to the middle of a pixel? - LH 8/27/19
        # Convert input points to ENU
        npts = len(lla)
        xyz = self.lla_to_enu(lla).T

        # Project points using camera matrix (will not use lens distortion)
        proj_mat = self.get_projection_mat()

        pxl = np.dot(proj_mat, np.vstack((xyz, np.ones(npts))))
        front_mask = pxl[2, :] > 0  # determine which points are in front of the camera

        # Convert homogenous coordinates
        pxl /= pxl[2, :]
        pxl = pxl[:2].T

        # find points that project within image points
        img_mask = np.all(pxl > 0, axis=1) & np.all(pxl < [self.img_sz['ncol'], self.img_sz['nrow']], axis=1)
        return pxl, front_mask & img_mask

    def latlon_to_line(self, lat, lon):
        """
        Computes a line in the 2D image that passes through

        :param lat: latitude of point
        :param lon: longitude of point

        :return: 3-element array (l1, l2, l3) describing line, where l1 * x + l2 * y + l3 = 0 for all pixels (x, y) on
        the line
        """
        # Project the point at the camera height and 1 meter above it
        ji, mask = self.project_points(lla=np.array([[lat, lon, self.lla[2]],
                                                     [lat, lon, self.lla[2] + 1]]))
        line = np.cross(np.hstack((ji[0], 1.0)), np.hstack((ji[1], 1.0)))
        return line / np.linalg.norm(line)  # return normalized line coefficients

    def planar_intersection(self, planar_lla, ij):
        """
        Computes the intersection of a pixel with an input plane

        :param planar_lla: 3x3 array where each row gives the (lat, lon, alt) position of a point on the plane
        :param ij: Nx2 array of (i, j) coordinates for N pixels

        :return: 3-element array of (lat, lon, alt) of line-plane intersection
        """
        # Derivation of the line-plane intersection:
        # https://en.wikipedia.org/wiki/Line%E2%80%93plane_intersection

        # Extract a vector (in ENU coordinates) from camera center (ENU origin) through the input pixel
        lab = self.pxl_to_vec(ij=np.array(ij), as_enu=True)
        # Extract three points on the plane in ENU coordinates
        p0, p1, p2 = self.lla_to_enu(lla=planar_lla)
        p01, p02 = p0 - p1, p0 - p2  # compute vectors connecting vertices on plane
        tt = np.dot(np.cross(p01, p02), -p0) / -np.dot(lab, np.cross(p01, p02))  # compute distance from camera to point

        # Return point on plane as lla
        return self.enu_to_lla(np.vstack((tt, tt, tt)).T * lab)

    def lla_to_enu(self, lla):
        """
        Convert (lat, lon, alt) to (east, north, up) using image's world origin

        :param lla: Nx3 or 3-element array of (lat, lon, alt) for N points

        :return enu: Nx3 array of meters (east, north, up) from camera for N points
        """
        return geometry.lla_to_enu(lla=lla, lla0=self.lla)

    def enu_to_lla(self, enu):
        """
        Convert (east, north, up) to (lat, lon, alt) with image's world origin

        :param enu: Nx3 or 3-element array of meters (east, north, up) from camera for N points

        :return lla: Nx3 array of (lat, lon, alt) for N points
        """
        return geometry.enu_to_lla(enu=enu, lla0=self.lla)

    def distance_to(self, lla, ignore_alt=False):
        """
        Computes distance to input lla values

        :param lla: Nx3 array of (lat, lon, alt) values
        :param ignore_alt: bool flag; True = ignore altitude in distance calculation

        :return: N-element array of distances to input lla values
        """
        enu = self.lla_to_enu(lla=lla)  # enu coordinates with self at origin
        is1d = enu.ndim == 1  # flag for single lla input
        if ignore_alt:  # ignore altitude
            enu = enu[:2] if is1d else enu[:, :2]
        return np.linalg.norm(enu, axis=0 if is1d else 1)

    def heading_to(self, lla):
        """
        Computes the heading to input lla values

        :param lla: Nx3 array of (lat, lon, alt) values

        :return: N-element array of headings to input lla values
        """
        enu = self.lla_to_enu(lla=lla)
        is1d = enu.ndim == 1  # flag for single lla input
        return np.arctan2(enu[0], enu[1]) if is1d else np.arctan2(enu[:, 0], enu[:, 1])

    def render_points(self, lla, pt_rad=1, grayscale=False):
        """
        Render points on an image

        :param lla: Nx3 array of (lat, lon, alt) coordinates of N world points
        :param pt_rad: radius, in pixels, of each point on the image
        :param grayscale: bool flag; True = return grayscale visualization encoding distance to camera;
        False (default) = return index image

        :return: if grayscale = False: 2d image where each pixel is an index of the corresponding input lla point
        if grayscale = True: 2d image visualization of rendered points. Closest points are brightest
        """
        # Project points to camera
        pxl, pt_mask = self.project_points(lla)

        # ignore pixels outside of image
        pts_idx = np.where(pt_mask)[0]
        pxl = pxl[pt_mask].astype(int)
        dist = np.linalg.norm(self.lla_to_enu(lla[pt_mask]), axis=1)  # distance from camera to each projected point
        sort_idx = np.argsort(-dist)  # sort pixels from furthest to closest

        # Create a rendering of the points by ranked index of distance
        rank_idx = np.argsort(sort_idx)  # the rank of points, by distance rank_idx = 0 indicates it is the furthest pt
        rank_img = -np.ones((self.img_sz['nrow'], self.img_sz['ncol']), dtype=int)  # initialize
        rank_img[pxl[:, 1], pxl[:, 0]] = rank_idx
        rank_img = maximum_filter(rank_img, size=(2 * pt_rad, 2 * pt_rad))  # smooth with max filter (fills in gaps)
        mask = rank_img > -1

        # Convert back to original indices. This gives a correspondence between pixel and point
        idx_img = -np.ones((self.img_sz['nrow'], self.img_sz['ncol']), dtype=int)  # initialize
        idx_img[mask] = pts_idx[sort_idx[rank_img[mask]]]

        if not grayscale:  # return index image
            return idx_img
        else:  # return grayscale visualization
            mask = idx_img > -1
            lla_mask = lla[idx_img[mask]]
            inv_dist_mask = 1 / np.linalg.norm(self.lla_to_enu(lla_mask), axis=1)
            inv_dist_mask /= inv_dist_mask.max()
            dist_img = np.zeros_like(idx_img, dtype='uint8')
            dist_img[mask] = inv_dist_mask * 255
            return np.dstack([dist_img, dist_img, dist_img])

    def get_fundamental_mat(self, cap):
        """
        Computes the fundamental matrix, F, from this image to another. i.e. for point x0 in self, and x1 in cap,
        x1.T * F * x0 = 0

        :param cap: an ImageCapture object

        :return: 3x3 fundamental matrix with the input capture
        """
        if not isinstance(cap, ImageCapture):
            raise IOError("Input cap must be a ImageCapture object")

        # Compute projection matrices with world origin at the location of self.lla
        p0, p1 = self.get_projection_mat(ref_lla=self.lla), cap.get_projection_mat(ref_lla=self.lla)

        # Extract epipole (position of first camera (self), aka the world origin, in second image (cap))
        e1 = np.dot(p1, np.array([0, 0, 0, 1]))  # Find epipole. Similar to self.project_points(c0)
        e1 /= e1[2]  # normalize epipole

        # Compute fundamental matrix following equation (9.1) in Hartley-Zissermann
        # http://cvrs.whu.edu.cn/downloads/ebooks/Multiple%20View%20Geometry%20in%20Computer%20Vision%20(Second%20Edition).pdf
        return np.dot(geometry.cross_matrix(e1), np.dot(p1, np.linalg.pinv(p0)))

    def get_epipolar_lines(self, cap, det_xy):
        """
        Computes the epipolar lines in an input capture of the input coordinates. i.e. computes the epipolar lines, l1,
        in image, cap, corresponding to points in image self

        :param cap: an ImageCapture object of image1
        :param det_xy: coordinates of detections

        :return epi_lines: Nx3 array of line vectors for each of N detections
        """
        if not isinstance(cap, ImageCapture):
            raise IOError("Input cap must be a ImageCapture object")
        return geometry.get_epipolar_lines(xy=det_xy, fund_mat=self.get_fundamental_mat(cap))

    def plot_epipolar_lines(self, cap, det_xy, fund_mat=None):
        """
        Plots the epipolar lines self.detections on input ImageCapture object, cap.
        Detection points are in image self, epipolar lines are on image cap

        :param cap: an ImageCapture object of image
        :param det_xy: coordinates of detections
        :param fund_mat: 3x3 fundamental matrix; if None, computes it

        :return: None (creates plot)
        """
        import matplotlib.pyplot as plt

        # Compute epipolar lines
        if det_xy.ndim == 1:
            det_xy = np.expand_dims(det_xy, 0)
        epi_lines = self.get_epipolar_lines(
            cap=cap, det_xy=det_xy) if fund_mat is None else geometry.get_epipolar_lines(xy=det_xy, fund_mat=fund_mat)
        plt.figure()
        plt.imshow(self.imread())
        plt.plot(np.vstack((det_xy[:, 0], det_xy[:, 0])),
                 np.vstack((det_xy[:, 1], det_xy[:, 1])), '.')

        epi_line_pts = np.array([cap.line_to_plot_pts(ll) for ll in epi_lines])
        epi_x, epi_y = epi_line_pts[:, :, 0], epi_line_pts[:, :, 1]
        plt.figure()
        plt.imshow(cap.imread())
        plt.plot(epi_x.T, epi_y.T)
        plt.show()

    def line_to_plot_pts(self, line):
        """
        Converts a 3-element line to a pair of points for plotting

        :return xy: 2x2 array [(x1,y1), (x2,y2)] of plot points (empty if the line does not cross the image)
        """
        return line_to_plot_pts(line=line, nrow=self.img_sz['nrow'], ncol=self.img_sz['ncol'])
