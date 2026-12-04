"""Util functions for scripts"""

import math
import laspy
import pyproj
import numpy as np


def convert_wgs_to_utm(lat, lon):
    """
    Creates the EPSG code for conversion of input (lat, lon) to UTM projection

    Does not handle the irregular UTM grid zones.

    :param lat: query latitude
    :param lon: query longitude

    :return: (EPSG code, UTM zone)
    """
    # From https://stackoverflow.com/questions/40132542/get-a-cartesian-projection-accurate-around-a-lat-lng-pair
    utm_band = str((int(math.floor((lon + 180) / 6)) % 60) + 1)
    if len(utm_band) == 1:
        utm_band = '0' + utm_band
    if lat >= 0:
        epsg_code = '326' + utm_band
    else:
        epsg_code = '327' + utm_band

    return epsg_code, utm_band


def save_las(file_name, pts_lla, colors=None, intensity=None, timestamp=None):
    """
    Save LIDAR data as las file.

    :param file_name: Output file name
    :param pts_lla: Numpy array of [lat, lon, alt] coordinates
    :param colors: Optional point colors
    :param intensity: Point intensities
    :param timestamp: Point gps timestamps
    """
    # Save as UTM
    epsg_code, utm_zone = convert_wgs_to_utm(pts_lla[0, 0], pts_lla[0, 1])  # extract code for UTM zone

    in_crs = pyproj.CRS('epsg:4326')  # WGS84 system
    out_crs = pyproj.CRS(f'epsg:{epsg_code}')  # UTM system

    transformer = pyproj.transformer.Transformer.from_crs(in_crs, out_crs)
    pts = np.c_[transformer.transform(pts_lla[:, 0], pts_lla[:, 1], pts_lla[:, 2])]

    header = laspy.LasHeader(version="1.2",
                             point_format=2 if timestamp is None else 1)

    header.offsets = pts[0]
    header.scales = [0.001, 0.001, 0.001]
    header.add_crs(out_crs)
    las = laspy.LasData(header)

    las.x = pts[:, 0]
    las.y = pts[:, 1]
    las.z = pts[:, 2]

    if intensity is not None:
        las.intensity = intensity
    if timestamp is not None:
        las.gps_time = timestamp

    # Assumes color is scaled to (0-1)  TODO change to uint8 dtype - LH 3/6/19
    if colors is not None:
        las.red = (colors[:, 0] * (2 ** 16 - 1)).astype(np.uint16)
        las.green = (colors[:, 1] * (2 ** 16 - 1)).astype(np.uint16)
        las.blue = (colors[:, 2] * (2 ** 16 - 1)).astype(np.uint16)

    las.write(file_name)
