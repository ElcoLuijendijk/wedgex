"""
Prepare the thermochronology data of the central Nepal cross-section for wedgex.

The script reproduces all steps from the source data to the model input:

1. Read the compilation of thermochronology data of central Nepal in data/source/thermochron_compilation_central_nepal.csv. This file contains all samples of the spreadsheet with data compiled for McQuarrie and Ehlers (2017, GSA Memoir 213, Fig. 5C), digitized from the original publications by a student assistant, with corrected references and the MAr sample HT-11 of Herman et al. (2010, Table 1), which is missing in the spreadsheet. The column note lists all changes to the spreadsheet. The compilation can be regenerated from the spreadsheet with the option --from-spreadsheet. Only samples listed under Central Nepal Samples are used, which excludes samples further west outside the swath between 84 and 85.7 E. Samples without coordinates are excluded as well. The result is written to thermochron_data_central_nepal.csv.

2. Download the GEM Global Active Faults Database and extract the trace of the Main Frontal Thrust in central Nepal. Two reverse fault segments of the HimaTibetMap compilation cover the swath of the data and are joined into one trace, which is written to mft_central_nepal.geojson.

3. Calculate the shortest distance of each sample to the trace of the Main Frontal Thrust, following the distance from the deformation front used by McQuarrie and Ehlers (2017). The result is written to thermochron_data_central_nepal_projected.csv, with the distance in the column projected_distance_along_xsection that is used by the model.

Run from the main wedgex directory:

python utilities/prepare_central_nepal_data.py

Optional arguments: --from-spreadsheet to regenerate the compilation from the spreadsheet (which is not part of the repository), --spreadsheet with the path of the spreadsheet, --output-dir with the directory for the output files (default data), and --skip-download to reuse an existing mft_central_nepal.geojson in the output directory instead of downloading the fault database.

Requires pandas, pyproj and shapely, and openpyxl for the option --from-spreadsheet.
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
compilation_file = 'data/source/thermochron_compilation_central_nepal.csv'

# references in the spreadsheet and the corrected references used in the compilation
reference_corrections = {'Hermann_2010(Journal_of_Geophysical_Research)': 'Herman et al. (2010), J. Geophys. Res. 115',
                         'Cross_2014(PhD_Thesis)': 'Cross (2014), M.S. thesis, University of Arizona'}

# samples that are listed in the original publications but are missing in the spreadsheet
missing_samples = [{'group': 'Central Nepal Samples', 'sample': 'HT-11', 'longitude': 85.049, 'latitude': 27.472,
                    'age_Ma': 20.8, 'age_error_1s_Ma': 0.1, 'system': 'MAr',
                    'reference': 'Herman et al. (2010), J. Geophys. Res. 115',
                    'note': 'missing in the spreadsheet, added from Herman et al. (2010) Table 1, no elevation reported'}]

compilation_columns = ['group', 'sample', 'unit', 'lithology', 'longitude', 'latitude', 'elevation_m', 'age_Ma',
                       'age_error_1s_Ma', 'system', 'reference', 'note']

gem_url = ('https://raw.githubusercontent.com/GEMScienceTools/gem-global-active-faults/master/geojson/'
           'gem_active_faults_harmonized.geojson')

# UTM zone 45N covers central Nepal
utm_projection = 'EPSG:32645'

# longitude where the western fault segment is replaced by the eastern segment, which overlap between 84.56 and 84.71 E
segment_boundary_longitude = 84.56

output_columns = ['figure', 'cross-section_name', 'id', 'sample', 'unit', 'lithology', 'longitude', 'latitude',
                  'elevation', 'age', 'pooled_age', 'mean_age', 'age_error_1s', 'age_error_pooled_1s',
                  'age_error_mean_1s', 'age_error_2s_plus', 'age_error_2s_minus', 'system', 'reference']


def spreadsheet_to_compilation(spreadsheet):
    """
    Read all samples from the spreadsheet and return a table with one row per sample, with corrected references and the samples that are missing in the spreadsheet.

    The sheet contains blocks of samples for each thermochronometer, with sub headers that indicate whether the samples belong to the central Nepal swath or are other samples. The sub headers are tracked and stored in the column group.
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
        reference = row[9] if isinstance(row[9], str) else ''
        note = ''
        if reference in reference_corrections:
            note = 'reference corrected, spreadsheet: %s' % reference
            reference = reference_corrections[reference]
        records.append({'group': group, 'sample': str(row[0]).strip(),
                        'unit': row[1].strip() if isinstance(row[1], str) else None,
                        'lithology': row[2].strip() if isinstance(row[2], str) else None,
                        'longitude': row[3], 'latitude': row[4], 'elevation_m': row[5], 'age_Ma': age,
                        'age_error_1s_Ma': row[7], 'system': str(row[8]).strip(), 'reference': reference,
                        'note': note})

    d = pd.concat([pd.DataFrame(records), pd.DataFrame(missing_samples)], ignore_index=True)
    for column in ['longitude', 'latitude', 'elevation_m', 'age_error_1s_Ma']:
        d[column] = pd.to_numeric(d[column], errors='coerce')

    return d[compilation_columns]


def read_compilation(fn):
    """
    Read the central Nepal samples from the compilation and return them in the column format used by wedgex.
    """

    c = pd.read_csv(fn)
    keep = (c['group'] == 'Central Nepal Samples') & c['longitude'].notna()
    c = c.loc[keep]

    d = pd.DataFrame({'figure': 'McQuarrie and Ehlers 2017, Fig. 5C', 'cross-section_name': 'Central Nepal',
                      'sample': c['sample'], 'unit': c['unit'], 'lithology': c['lithology'],
                      'longitude': c['longitude'], 'latitude': c['latitude'], 'elevation': c['elevation_m'],
                      'age': c['age_Ma'], 'age_error_1s': c['age_error_1s_Ma'], 'system': c['system'],
                      'reference': c['reference']})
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
    parser.add_argument('--from-spreadsheet', action='store_true')
    parser.add_argument('--spreadsheet', default=default_spreadsheet)
    parser.add_argument('--output-dir', default='data')
    parser.add_argument('--skip-download', action='store_true')
    arguments = parser.parse_args()

    data_file = os.path.join(arguments.output_dir, 'thermochron_data_central_nepal.csv')
    mft_file = os.path.join(arguments.output_dir, 'mft_central_nepal.geojson')
    projected_file = os.path.join(arguments.output_dir, 'thermochron_data_central_nepal_projected.csv')

    if arguments.from_spreadsheet:
        print('step 0: writing the compilation of all samples in %s to %s' % (arguments.spreadsheet, compilation_file))
        os.makedirs(os.path.dirname(compilation_file), exist_ok=True)
        spreadsheet_to_compilation(arguments.spreadsheet).to_csv(compilation_file, index=False)

    print('step 1: reading samples from %s' % compilation_file)
    d = read_compilation(compilation_file)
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
