import os
import cv2
import glob
from PIL import Image
import numpy as np
import shutil
from vizloc.image_utils import extract_exif
from .drive_data import DriveData, ImageCapture


class FileDirectory(DriveData):
    def __init__(self, dir_name, ext='jpg'):
        """
        Constructor

        :param dir_name: directory containing images
        :param ext: extension of image files
        """
        super().__init__()  # initialize DriveData
        for img_path in sorted(glob.glob(os.path.join(dir_name, f'*.{ext}'))):
            self.add_capture(FileImage(img_path))
        self.dir_name = dir_name

    def imwrite(self, out_dir):
        """
        Overloaded method to imwrite. Simply copy files

        :param out_dir: output directory

        :return: None; writes to out_dir
        """
        os.makedirs(out_dir, exist_ok=True)
        for img in self.img:
            out_path = os.path.join(out_dir, img.img_id)
            if out_path != img.file_path:
                print(f"Copying {img.img_id} to {out_dir}")
                shutil.copy(img.file_path, out_path)


class FileImage(ImageCapture):
    """A single image from file"""

    def __init__(self, file_path):
        """Constructor"""
        if not os.path.exists(file_path):
            raise FileExistsError(f"Could not find input file {file_path}")
        self.file_path = file_path
        self.exif, fov_deg, lon_lat, head_deg, bear_deg, tt = extract_exif(self.file_path)

        ncol, nrow = Image.open(self.file_path).size  # extract image size
        fov_deg_x = 60.0  # default field-of-view
        if fov_deg:
            if ncol > nrow:  # x is widest image dimension; FOV is for horizontal view
                fov_deg_x = fov_deg
            else:  # y is widest image dimension; FOV is for vertical view
                focal_len = 0.5 * nrow / np.tan(0.5 * np.deg2rad(fov_deg))  # focal length, in pixels
                fov_deg_x = np.rad2deg(2 * np.arctan(0.5 * ncol / focal_len))

        # Extract GPS from EXIF
        super().__init__(lla=(lon_lat[1], lon_lat[0], 0.0) if lon_lat else (0.0, 0.0, 0.0),  # assume zero altitude
                         head_rad=head_deg * np.pi / 180 if head_deg else 0.0,
                         timestamp=tt if tt else 0.0, nrow=nrow, ncol=ncol, fov_deg_x=fov_deg_x,
                         img_id=os.path.basename(file_path))

    def imread(self):
        """Returns pixel data read from file"""
        return cv2.cvtColor(cv2.imread(self.file_path), cv2.COLOR_BGR2RGB)

    def imread_bytes(self):
        """Returns byte array"""
        return open(self.file_path, 'rb').read()
