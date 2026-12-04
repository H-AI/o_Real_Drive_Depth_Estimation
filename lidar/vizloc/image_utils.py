import piexif
import io
import numpy as np
import time
import re
from PIL import Image
from datetime import datetime, timedelta
from typing import List, Tuple, Union

from vizloc.geometry import focal_to_fov


def imwrite(img, path, lat_lon, head_deg=None, bear_deg=None, timestamp=None, focal_len_35mm=None,
            cam_make=None, cam_model=None):
    """
    Write image with embedded EXIF metadata

    :param img: PIL image object
    :param path: path to output image file. If None, image bytes are output
    :param lat_lon: (latitude, longitude) of image capture
    :param head_deg: heading (direction of face), in degrees. Clockwise degrees from north of the direction of camera
    :param bear_deg: bearing (direction of travel), in degrees. Clockwise degrees from north of the direction of camera
    :param timestamp: timestamp to include in EXIF
    :param cam_make: manufacturer of camera
    :param cam_model: model of camera
    :param focal_len_35mm: focal length of camera using 35mm film

    :return: None; writes to file
    """
    # TODO add type checks for inputs - LH 2/12/19
    # Create EXIF data to include in image file
    if len(lat_lon) != 2:
        raise IOError("Input lat_lon must be a 2-element array")
    lat, lon = lat_lon
    gps_ifd = {piexif.GPSIFD.GPSLatitudeRef: 'N' if lat > 0 else 'S',
               piexif.GPSIFD.GPSLatitude: dd2dms(np.abs(lat)),
               piexif.GPSIFD.GPSLongitudeRef: 'E' if lon > 0 else 'W',
               piexif.GPSIFD.GPSLongitude: dd2dms(np.abs(lon)),
               piexif.GPSIFD.GPSVersionID: (2, 3, 0, 0)}  # set GPS version to 2.3.0.0
    exif_ifd = {}  # initialize EXIF data
    if timestamp:
        # Convert POSIX time to a datetime, expected timestamp units is seconds
        t_cap = datetime.utcfromtimestamp(timestamp)
        date_str = '{}:{}:{}'.format(t_cap.year, t_cap.month, t_cap.day)
        datetime_str = '{} {}:{}:{}'.format(date_str, t_cap.hour, t_cap.minute, t_cap.second)
        exif_ifd[piexif.ExifIFD.DateTimeOriginal] = datetime_str
        exif_ifd[piexif.ExifIFD.DateTimeDigitized] = datetime_str
        exif_ifd[piexif.ExifIFD.SubSecTimeOriginal] = str(t_cap.microsecond / float(1e6))
        exif_ifd[piexif.ExifIFD.SubSecTimeDigitized] = str(t_cap.microsecond / float(1e6))
    if head_deg is not None:  # include heading
        if head_deg < 0 or head_deg >= 360:
            raise IOError("Input head_deg must be in [0, 360)")
        gps_ifd[piexif.GPSIFD.GPSImgDirection] = (int(head_deg * 1e3), int(1e3))
    if bear_deg is not None:  # include bearing
        if bear_deg < 0 or bear_deg >= 360:
            raise IOError("Input bear_deg must be in [0, 360)")
        gps_ifd[piexif.GPSIFD.GPSDestBearingRef] = b'T'
        gps_ifd[piexif.GPSIFD.GPSDestBearing] = (int(bear_deg * 1e3), int(1e3))
    if cam_make:
        exif_ifd[piexif.ExifIFD.LensMake] = cam_make
    if cam_model:
        exif_ifd[piexif.ExifIFD.LensModel] = cam_model
    if focal_len_35mm:
        exif_ifd[piexif.ExifIFD.FocalLengthIn35mmFilm] = int(focal_len_35mm)

    exif_dict = {"GPS": gps_ifd}
    if len(exif_ifd) > 0:
        exif_dict["Exif"] = exif_ifd
    exif_bytes = piexif.dump(exif_dict)

    if path is not None:  # Write image to file
        img.save(path, exif=exif_bytes)
    else:  # Dump file bytes to array
        byte_arr = io.BytesIO()  # initialiize byte array
        img.save(byte_arr, exif=exif_bytes, format='JPEG')  # dump image data to byte array
        return byte_arr.getvalue()  # return byte array


def np_to_bytes(img_np):
    """
    Convert a numpy array to JPEG encoded byte array

    :param img_np: numpy ndarray

    :return jpg_bytes: byte array
    """
    img_pil = Image.fromarray(img_np)  # convert to PIL
    byte_io = io.BytesIO()
    img_pil.save(byte_io, format="JPEG")  # apply jpeg encoding
    jpg_bytes = byte_io.getvalue()  # extract jpeg bytes
    byte_io.close()
    return jpg_bytes


# noinspection PyUnboundLocalVariable
def extract_exif(img_path):
    """
    Extracts EXIF and formats

    :param img_path: path to image file

    :return exif: raw EXIF dict
    :return fov_deg: field-of-view, in degrees, of the widest image dimension
    :return lon_lat: (longitude, latitude) tuple
    :return head_deg: heading (direction of camera point), in clockwise degrees from north
    :return bear_deg: bearing (direction of camera travel), in clockwise degrees from north
    :return timestamp: microseconds  TODO figure out format - LH 8/9/19
    """
    exif = piexif.load(img_path)  # load raw EXIF

    # Extract focal length
    ky = piexif.ExifIFD.FocalLengthIn35mmFilm
    fov_deg = None
    if ky in exif['Exif']:  # compute field-of-view
        focal_len = exif['Exif'][ky]
        fov_deg = focal_to_fov(focal_len=focal_len, sens_sz=36)  # 35mm film produces 36x24mm pictures

    # Extract GPS data
    lon_lat = None
    if piexif.GPSIFD.GPSLatitude in exif['GPS']:
        lat = dms2dd(exif['GPS'][piexif.GPSIFD.GPSLatitude])
        lat *= 1.0 if exif['GPS'][piexif.GPSIFD.GPSLatitudeRef] == b'N' else -1.0
        lon = dms2dd(exif['GPS'][piexif.GPSIFD.GPSLongitude])
        lon *= 1.0 if exif['GPS'][piexif.GPSIFD.GPSLongitudeRef] == b'E' else -1.0
        lon_lat = (lon, lat)

    # Extract heading and bearing
    ky = piexif.GPSIFD.GPSImgDirection
    head_deg = tpl2flt(exif['GPS'][ky]) if ky in exif['GPS'] else None
    ky = piexif.GPSIFD.GPSDestBearing
    bear_deg = tpl2flt(exif['GPS'][ky]) if ky in exif['GPS'] else None

    # Extract timestamp
    timestamp = None
    if piexif.ExifIFD.DateTimeOriginal in exif['Exif']:
        tstr = exif['Exif'][piexif.ExifIFD.DateTimeOriginal].decode('utf-8')
        tag = piexif.ExifIFD.SubSecTimeOriginal
        microsec = int(float(exif['Exif'][tag]) * 1e6) if tag in exif['Exif'] else 0  # microseconds
        dtime = datetime.strptime(tstr, '%Y:%m:%d %H:%M:%S') + timedelta(microseconds=microsec)
        timestamp = time.mktime(dtime.timetuple()) + dtime.microsecond / 1e6

    return exif, fov_deg, lon_lat, head_deg, bear_deg, timestamp


def dd2dms(dd):
    """
    Convert degrees to degrees, minutes seconds representation

    :param dd: positive degrees measurement

    :return: tuple (degees, minutes, seconds), where each of the entries is a fractional representation (num, den)
    """
    if dd < 0:
        raise IOError("input must be positive")
    mnt, sec = divmod(dd * 3600, 60)
    deg, mnt = divmod(mnt, 60)
    return (int(deg), 1), (int(mnt), 1), (int(sec * 1000), 1000)


def dms2dd(dms: Union[str, Tuple, List]) -> float:
    """Convert degree minute second to decimal degree

    Args:
        dms: A latitude or longitude in degree, minute, second format
            If dms is string it will be parsed to find deg or ° and \'"
            where \' indicated minutes and " indicates seconds.
            If dms is a list or tuple, the 3 internal floats convert in the
            order of degree, minute, second.

    Returns:
        A floating point representation of the latitude or longitude in
        decimal degree.

    Examples:
    >>> test_str = '0 deg 51\'56.29"S'
    >>> self._dms2dd(test_str)
    -0.13725

    """
    if isinstance(dms, str):
        degrees, minutes, seconds, direction = re.split('[deg | °\'"]+', dms)
        dd = float(degrees) + float(minutes)/60 + float(seconds)/(60*60)
        if direction in ('S','W'):
            dd *= -1
        return dd
    elif isinstance(dms, list) or isinstance(dms, tuple):
        return (tpl2flt(dms[0]) + tpl2flt(dms[1]) / 60.0 +
                tpl2flt(dms[2]) / 3600.0)
    else:
        raise ValueError("dms must be string, list, or tuple")


def tpl2flt(tpl):
    """
    Converts tuple to float

    :param tpl: input tuple (num, den)

    :return:
    """
    assert len(tpl) == 2
    return tpl[0] / float(tpl[1])


def match_fov(sens_sz, img_sz):
    """
    Computes the "utilized size" of the image sensor. It is common for some phone cameras to discard pixels from either
    top/bottom of the image or the left/right to create a desired aspect ratio. By discarding pixels from the sensor,
    the camera is utilizing a smaller sensor than it truly has.

    :param sens_sz: sensor size (width, height)
    :param img_sz: image size (width, height)

    :return: utilized sensor size (width, height)
    """
    assert len(sens_sz) == 2, "Input sens_sz must be length-2"
    assert len(img_sz) == 2, "Input img_sz must be length-2"

    img_aspect = img_sz[0] / img_sz[1]
    sens_aspect = sens_sz[0] / sens_sz[1]
    if img_aspect < sens_aspect:  # image uses fraction of sensor dimension 0
        sens_sz[0] = sens_sz[1] * img_aspect
    elif img_aspect > sens_aspect:  # image uses fraction of sensor dimension 1
        sens_sz[1] = sens_sz[0] / img_aspect
    return sens_sz


def line_to_plot_pts(line, nrow, ncol):
    """
    Converts a 3-element line to a pair of points for plotting

    :param line: 3-element line coeffieicnts
    :param nrow: number of pixel rows in image
    :param ncol: number of pixel columns in image

    :return xy: 2x2 array [(x1,y1), (x2,y2)] of plot points (empty if the line does not cross the image)
    """
    xy = [find_line_pt(line=line, nrow=nrow, ncol=ncol, xx=0),  # crosses left edge (x = col = 0)
          find_line_pt(line=line, nrow=nrow, ncol=ncol, yy=0),  # crosses top edge (y = row = 0)
          find_line_pt(line=line, nrow=nrow, ncol=ncol, xx=ncol - 1),  # crosses right edge (x = col = ncol-1)
          find_line_pt(line=line, nrow=nrow, ncol=ncol, yy=nrow - 1)]  # crosses bottom edge (y = row = nrow-1)
    xy = np.array([pt for pt in xy if pt is not None])  # ignore points outside of image
    return xy if xy.size > 0 else np.array([[None, None], [None, None]])


def find_line_pt(line, nrow, ncol, xx=None, yy=None):
    """Compute where the line crosses the input x or y position"""
    if xx is None:
        xx = -(line[2] + line[1] * yy) / line[0]
    elif yy is None:
        yy = -(line[2] + line[0] * xx) / line[1]
    # determine if the point is inside the image
    is_interior = (xx >= 0) and (xx <= ncol - 1) and (yy >= 0) and (yy <= nrow - 1)
    return (xx, yy) if is_interior else None