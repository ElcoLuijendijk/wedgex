"""
Calculate the distance of the central Nepal thermochronology samples to the Main Frontal Thrust.

The samples are spread over a swath between 84 and 85.7 E. Following McQuarrie and Ehlers (2017, GSA Memoir 213, Fig. 5C), the position of each sample along the section is the shortest distance to the trace of the Main Frontal Thrust, which is stored in data/mft_central_nepal.geojson. The result is written to data/thermochron_data_central_nepal_projected.csv, with the distance in the column projected_distance_along_xsection that is used by the model.

Run from the main wedgex directory: python utilities/project_central_nepal_data.py

Requires pandas, pyproj and shapely.
"""

import json

import pandas as pd
import pyproj
from shapely.geometry import LineString, Point

data_file = 'data/thermochron_data_central_nepal.csv'
mft_file = 'data/mft_central_nepal.geojson'
output_file = 'data/thermochron_data_central_nepal_projected.csv'

# UTM zone 45N covers central Nepal
utm_projection = 'EPSG:32645'

d = pd.read_csv(data_file)
mft_coords = json.load(open(mft_file))['features'][0]['geometry']['coordinates']

transformer = pyproj.Transformer.from_crs('EPSG:4326', utm_projection, always_xy=True)
mft = LineString([transformer.transform(lon, lat) for lon, lat in mft_coords])

d['projected_distance_along_xsection'] = [mft.distance(Point(transformer.transform(lon, lat)))
                                          for lon, lat in zip(d['longitude'], d['latitude'])]

d.to_csv(output_file, index=False)

print('distance to the Main Frontal Thrust (km) per thermochronometer:')
print((d.groupby('system')['projected_distance_along_xsection'].describe().drop(columns='count') / 1e3).round(1))
print('written to', output_file)
