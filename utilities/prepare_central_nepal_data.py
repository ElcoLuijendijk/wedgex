"""
Prepare the thermochronology data of the central Nepal cross-section for wedgex.

The script reproduces all steps from the source data to the model input:

1. Read the thermochronology data of central Nepal from the spreadsheet with data compiled for McQuarrie and Ehlers (2017, GSA Memoir 213, Fig. 5C), digitized from the original publications by a student assistant. Only samples listed under Central Nepal Samples are used, which excludes samples further west outside the swath between 84 and 85.7 E. Samples without coordinates are excluded as well. The result is written to thermochron_data_central_nepal.csv.

2. Download the GEM Global Active Faults Database and extract the trace of the Main Frontal Thrust in central Nepal. Two reverse fault segments of the HimaTibetMap compilation cover the swath of the data and are joined into one trace, which is written to mft_central_nepal.geojson.

3. Calculate the shortest distance of each sample to the trace of the Main Frontal Thrust, following the distance from the deformation front used by McQuarrie and Ehlers (2017). The result is written to thermochron_data_central_nepal_projected.csv, with the distance in the column projected_distance_along_xsection that is used by the model.

Run from the main wedgex directory:

python utilities/prepare_central_nepal_data.py

Optional arguments: --spreadsheet with the path of the spreadsheet, --output-dir with the directory for the output files (default data), and --skip-download to reuse an existing mft_central_nepal.geojson in the output directory instead of downloading the fault database.

Requires pandas, openpyxl, pyproj and shapely.
"""

import argparse
import json
import os
import tempfile
import urllib.request

import pandas as pd
import pyproj
from shapely.geometry import LineString, Point

default_spreadsheet = 'manuscript/thermochron_data/Thermodata_base .xlsx'
sheet_name = 'D_C_Central_Nepal'

gem_url = ('https://raw.githubusercontent.com/GEMScienceTools/gem-global-active-faults/master/geojson/'
           'gem_active_faults_harmonized.geojson')

# UTM zone 45N covers central Nepal
utm_projection = 'EPSG:32645'

# longitude where the western fault segment is replaced by the eastern segment, which overlap between 84.56 and 84.71 E
segment_boundary_longitude = 84.56

output_columns = ['figure', 'cross-section_name', 'id', 'sample', 'unit', 'lithology', 'longitude', 'latitude',
                  'elevation', 'age', 'pooled_age', 'mean_age', 'age_error_1s', 'age_error_pooled_1s',
                  'age_error_mean_1s', 'age_error_2s_plus', 'age_error_2s_minus', 'system', 'reference']


def read_spreadsheet(spreadsheet):
    """
    Read the central Nepal samples from the spreadsheet and return them in the column format used by wedgex.

    The sheet contains blocks of samples for each thermochronometer, with sub headers that indicate whether the samples belong to the central Nepal swath or are other samples. The sub headers are tracked to select only the central Nepal samples.
    """

    raw = pd.read_excel(spreadsheet, sheet_name=sheet_name, header=None)

    records = []
    group = None
    for _, row in raw.iloc[2:].iterrows():
        label = row[0]
        age = pd.to_numeric(row[6], errors='coerce')
        if pd.isna(age):
            if isinstance(label, str) and label.strip() in ('Central Nepal Samples', 'Other Samples'):
                group = label.strip()
            elif isinstance(label, str) and label.startswith('Diagramm'):
                group = 'Central Nepal Samples'
            continue
        records.append({'figure': 'McQuarrie and Ehlers 2017, Fig. 5C', 'cross-section_name': 'Central Nepal',
                        'group': group, 'sample': row[0], 'unit': row[1], 'lithology': row[2],
                        'longitude': row[3], 'latitude': row[4], 'elevation': row[5], 'age': age,
                        'age_error_1s': row[7], 'system': str(row[8]).strip(), 'reference': row[9]})

    d = pd.DataFrame(records)
    for column in ['longitude', 'latitude', 'elevation', 'age_error_1s']:
        d[column] = pd.to_numeric(d[column], errors='coerce')

    # correct the spelling of the author name in the reference column
    d['reference'] = d['reference'].astype(str).str.replace('Hermann_2010', 'Herman_2010')

    keep = (d['group'] == 'Central Nepal Samples') & d['longitude'].notna()
    d = d.loc[keep].drop(columns='group')
    for column in output_columns:
        if column not in d.columns:
            d[column] = None

    return d[output_columns]


def download_mft_trace():
    """
    Download the GEM Global Active Faults Database and return the trace of the Main Frontal Thrust in central Nepal as a list of longitude, latitude pairs.
    """

    with tempfile.TemporaryDirectory() as tmp:
        fn = os.path.join(tmp, 'gem_active_faults.geojson')
        urllib.request.urlretrieve(gem_url, fn)
        faults = json.load(open(fn))

    segments = []
    for feature in faults['features']:
        geometry, properties = feature['geometry'], feature['properties']
        if geometry is None or geometry['type'] != 'LineString':
            continue
        if properties.get('slip_type') != 'Reverse' or properties.get('catalog_name') != 'HimaTibetMap':
            continue
        lons = [c[0] for c in geometry['coordinates']]
        lats = [c[1] for c in geometry['coordinates']]
        if max(lons) > 83.5 and min(lons) < 86.5 and min(lats) > 26.0 and max(lats) < 28.5:
            segments.append(geometry['coordinates'])

    # the western segment ends at 84.71 E and the eastern segment starts at 84.56 E. the trace uses the western
    # segment west of 84.56 E and the full eastern segment
    west = next(s for s in segments if min(c[0] for c in s) < 82.0)
    east = next(s for s in segments if min(c[0] for c in s) > 84.5 and max(c[0] for c in s) > 86.0)

    return [c for c in west if c[0] < segment_boundary_longitude] + east


def write_mft_trace(trace, fn):
    """
    Write the trace of the Main Frontal Thrust to a geojson file, with the source of the data.
    """

    source = ('GEM Global Active Faults Database (https://github.com/GEMScienceTools/gem-global-active-faults), '
              'HimaTibetMap compilation, two reverse fault segments between 82 and 86.2 E joined into one trace')
    gj = {'type': 'FeatureCollection',
          'features': [{'type': 'Feature',
                        'properties': {'name': 'Main Frontal Thrust, central Nepal',
                                       'source': source,
                                       'license': 'CC BY-SA 4.0, check the license of the GEM database before publication'},
                        'geometry': {'type': 'LineString', 'coordinates': trace}}]}
    json.dump(gj, open(fn, 'w'), indent=1)


def project_samples(d, mft_file):
    """
    Add the shortest distance of each sample to the trace of the Main Frontal Thrust (m) as projected_distance_along_xsection.
    """

    mft_coords = json.load(open(mft_file))['features'][0]['geometry']['coordinates']
    transformer = pyproj.Transformer.from_crs('EPSG:4326', utm_projection, always_xy=True)
    mft = LineString([transformer.transform(lon, lat) for lon, lat in mft_coords])

    d = d.copy()
    d['projected_distance_along_xsection'] = [mft.distance(Point(transformer.transform(lon, lat)))
                                              for lon, lat in zip(d['longitude'], d['latitude'])]
    return d


def main():
    parser = argparse.ArgumentParser(description='Prepare the central Nepal thermochronology data for wedgex')
    parser.add_argument('--spreadsheet', default=default_spreadsheet)
    parser.add_argument('--output-dir', default='data')
    parser.add_argument('--skip-download', action='store_true')
    arguments = parser.parse_args()

    data_file = os.path.join(arguments.output_dir, 'thermochron_data_central_nepal.csv')
    mft_file = os.path.join(arguments.output_dir, 'mft_central_nepal.geojson')
    projected_file = os.path.join(arguments.output_dir, 'thermochron_data_central_nepal_projected.csv')

    print('step 1: reading samples from %s' % arguments.spreadsheet)
    d = read_spreadsheet(arguments.spreadsheet)
    d.to_csv(data_file, index=False)
    print('written %i samples to %s' % (len(d), data_file))

    if arguments.skip_download:
        print('step 2: using existing trace of the Main Frontal Thrust in %s' % mft_file)
    else:
        print('step 2: downloading the GEM Global Active Faults Database')
        trace = download_mft_trace()
        write_mft_trace(trace, mft_file)
        print('written trace of the Main Frontal Thrust with %i points to %s' % (len(trace), mft_file))

    print('step 3: calculating the distance of the samples to the Main Frontal Thrust')
    d = pd.read_csv(data_file)
    d = project_samples(d, mft_file)
    d.to_csv(projected_file, index=False)

    print('distance to the Main Frontal Thrust (km) per thermochronometer:')
    summary = d.groupby('system')['projected_distance_along_xsection'].describe().drop(columns='count') / 1e3
    print(summary.round(1))
    print('written to %s' % projected_file)


if __name__ == '__main__':
    main()
