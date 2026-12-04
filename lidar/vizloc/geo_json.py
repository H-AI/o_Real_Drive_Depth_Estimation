import json
import numpy as np


class GeoJson:  # TODO deprecate this whole class. Use geojson module instead - LH 08/10/21
    """Utility class for writing .json files, supporting visualizations for http://geojson.io"""
    def __init__(self):
        self.features = []  # list of dictionaries for feature data

    def add_feature(self, geo_type, lat, lon, clr=None, **kwargs):
        """
        Appends feature to list

        :param geo_type: string indicating geometry type
        :param lat: N-element ndarray of latitude data
        :param lon: N-element ndarray of longitude data
        :param clr: 3-element uint8 ndarray indicating desired color
        :param kwargs: any additional properties to include (e.g. name="name")
        :return: None (modifies self)
        """
        if geo_type == "Point":
            lon_lat = [lon, lat]
        elif geo_type == "Polygon":
            # Create array of lat/lon data, appending first entry to start
            lon_lat = np.vstack((np.hstack((lon, lon[0])),
                                 np.hstack((lat, lat[0]))))
            lon_lat = [lon_lat.T.tolist()]  # convert to list
        elif geo_type == "LineString":
            lon_lat = np.vstack((lon, lat))
            lon_lat = lon_lat.T.tolist()  # convert to list
        else:
            raise IOError("Unsupported input geo_type = {}".format(geo_type))

        # Create geometry data in geojson format
        geo_data = {"type": geo_type, "coordinates": lon_lat}
        feat_data = {"type": "Feature", "properties": {}, "geometry": geo_data}

        if clr is not None:
            if not isinstance(clr, np.ndarray):
                clr = np.array(clr, dtype='uint8')
            if clr.size != 3:
                raise IOError("input clr must have 3 elements")
            clr_str = "#{0:02x}{1:02x}{2:02x}".format(clr[0], clr[1], clr[2])
            feat_data["properties"]["stroke"] = clr_str

        # Add additional properties
        feat_data["properties"].update(kwargs)

        # Add features
        self.features.append(feat_data)

    def merge(self, geo_json):
        """
        Merges features of input geo_json to self

        :param geo_json: GeoJson object
        :return: None (modifies self)
        """
        if not isinstance(geo_json, type(self)):
            raise IOError("input geo_json must be GeoJson object")

        self.features += geo_json.features

    def write_json(self, json_path):
        """
        Write json data to file

        :param json_path: path to output file
        :return: None (writes to file)
        """
        json_data = {"type": "FeatureCollection", "features": self.features}
        write_json(json_data=json_data, json_path=json_path)


def write_json(json_data, json_path):
    """
    Write out .json file

    :param json_data: dictionary of json data
    :param json_path: path to .json file to write out
    :return: None; writes to file
    """
    print(f"Writing visualization to {json_path}")
    with open(json_path, 'w') as fid:
        json.dump(json_data, fid, indent=4, sort_keys=True)
