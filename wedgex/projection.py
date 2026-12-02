"""Calculate the distance of thermochronology samples to the tip of the wedge.

The model needs the horizontal distance of each sample to the tip of the wedge. This
module calculates it from the longitude and latitude of the samples and a line, in
one of two ways:

front: the shortest distance of each sample to the trace of the frontal thrust (the
tip of the wedge). This is used for the central Nepal data.

section: the distance along a cross-section line, from the first point of the line,
after projecting each sample onto the line. The line should start at the tip of the
wedge. This is used for the Kuru Chu data.

The coordinates are converted to the UTM zone of the samples with pyproj. The line is
read from a GeoJSON file or from a csv file with the columns longitude and latitude.
"""

import json
import math

import numpy as np
import pandas as pd


def read_line(filename: str, name: str | None = None) -> np.ndarray:
    """Read a line, such as a fault trace or a cross-section line.

    Args:
        filename: GeoJSON file with a LineString, or a csv file with the columns
            longitude and latitude, one row per point of the line.
        name: Name of the line, if the GeoJSON file contains several lines. The
            name is compared with the property name of each feature.

    Returns:
        Array with one row per point of the line and the columns longitude and
        latitude.

    Raises:
        ValueError: If the file contains no line, or several lines and no name.
    """
    if filename.lower().endswith(".csv"):
        line = pd.read_csv(filename)
        return line[["longitude", "latitude"]].to_numpy(dtype=float)

    with open(filename) as geojson_file:
        data = json.load(geojson_file)
    if data.get("type") == "FeatureCollection":
        features = data["features"]
    elif data.get("type") == "Feature":
        features = [data]
    else:
        features = [{"geometry": data, "properties": {}}]

    lines = []
    for feature in features:
        geometry = feature.get("geometry") or {}
        properties = feature.get("properties") or {}
        if name is not None and properties.get("name") != name:
            continue
        if geometry.get("type") == "LineString":
            lines.append(geometry["coordinates"])
        elif geometry.get("type") == "MultiLineString":
            lines.extend(geometry["coordinates"])

    if len(lines) == 0:
        message = f"no line found in {filename}"
        if name is not None:
            message += f" with the name {name}"
        raise ValueError(message)
    if len(lines) > 1:
        message = (
            f"{filename} contains {len(lines)} lines, select one with its name or "
            "keep only one line in the file"
        )
        raise ValueError(message)
    return np.array(lines[0], dtype=float)[:, :2]


def utm_crs(longitude: float, latitude: float) -> str:
    """Return the EPSG code of the UTM zone of a location.

    Args:
        longitude: Longitude (degrees).
        latitude: Latitude (degrees).

    Returns:
        EPSG code, for instance EPSG:32645 for UTM zone 45 north.
    """
    zone = math.floor((longitude + 180.0) / 6.0) + 1
    hemisphere = 326 if latitude >= 0 else 327
    return f"EPSG:{hemisphere}{zone:02d}"


def distance_to_polyline(
    x: np.ndarray, y: np.ndarray, line_x: np.ndarray, line_y: np.ndarray
) -> tuple:
    """Find the nearest point on a line for each point.

    Args:
        x: x coordinates of the points (m).
        y: y coordinates of the points (m).
        line_x: x coordinates of the line (m).
        line_y: y coordinates of the line (m).

    Returns:
        The shortest distance of each point to the line (m), and the distance along
        the line from its first point to the nearest point on the line (m).
    """
    start_x, start_y = line_x[:-1], line_y[:-1]
    dx, dy = np.diff(line_x), np.diff(line_y)
    segment_length = np.hypot(dx, dy)
    start_distance = np.concatenate([[0.0], np.cumsum(segment_length)[:-1]])

    # position of the nearest point on each segment, as a fraction of the segment
    px = x[:, np.newaxis] - start_x
    py = y[:, np.newaxis] - start_y
    fraction = (px * dx + py * dy) / segment_length**2
    fraction = np.clip(fraction, 0.0, 1.0)
    distance = np.hypot(px - fraction * dx, py - fraction * dy)

    nearest = np.argmin(distance, axis=1)
    rows = np.arange(len(x))
    along_line = (
        start_distance[nearest] + fraction[rows, nearest] * segment_length[nearest]
    )
    return distance[rows, nearest], along_line


def project_samples(
    df: pd.DataFrame,
    line: np.ndarray,
    mode: str = "front",
    crs: str | None = None,
) -> pd.DataFrame:
    """Add the distance of each sample to the tip of the wedge.

    Args:
        df: Samples, with the columns longitude and latitude (degrees).
        line: Longitude and latitude of the points of the line, as returned by
            read_line.
        mode: 'front' for the shortest distance to the line, which is the trace of
            the frontal thrust, or 'section' for the distance along the line from
            its first point, which is the tip of the wedge.
        crs: Projected coordinate system with units of m, by default the UTM zone
            of the middle of the samples.

    Returns:
        Copy of the samples with the column projected_distance_along_xsection, the
        distance to the tip of the wedge (m), and the column distance_to_line, the
        shortest distance of each sample to the line (m).

    Raises:
        ValueError: If the mode is unknown or coordinates are missing.
    """
    if mode not in ("front", "section"):
        raise ValueError(f"unknown mode {mode}, use front or section")
    for column in ("longitude", "latitude"):
        if column not in df.columns:
            raise ValueError(f"the samples have no column {column}")
        if pd.to_numeric(df[column], errors="coerce").isna().any():
            bad = df.index[pd.to_numeric(df[column], errors="coerce").isna()]
            lines = [int(n) + 2 for n in bad]
            message = f"missing or invalid {column} of the samples on lines {lines}"
            raise ValueError(message)

    try:
        import pyproj
    except ImportError as error:
        message = (
            "calculating distances needs the module pyproj, install it with pip "
            "install pyproj or conda install pyproj"
        )
        raise ImportError(message) from error

    longitude = df["longitude"].to_numpy(dtype=float)
    latitude = df["latitude"].to_numpy(dtype=float)
    if crs is None:
        crs = utm_crs(float(np.mean(longitude)), float(np.mean(latitude)))
    transformer = pyproj.Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    line_x, line_y = transformer.transform(line[:, 0], line[:, 1])
    x, y = transformer.transform(longitude, latitude)

    distance, along_line = distance_to_polyline(
        np.asarray(x), np.asarray(y), np.asarray(line_x), np.asarray(line_y)
    )

    projected = df.copy()
    if mode == "front":
        projected["projected_distance_along_xsection"] = distance
    else:
        projected["projected_distance_along_xsection"] = along_line
    projected["distance_to_line"] = distance
    return projected
