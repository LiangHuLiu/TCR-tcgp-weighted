#!/usr/bin/env python3
"""
Week 4 lab: download, write, and plot visible and infrared satellite data.

This script is designed for undergraduate practical classes. It downloads
public NOAA GOES ABI Level-1b NetCDF data, writes the files into a local lab
folder, converts radiance to student-readable quantities, and plots:

  * visible reflectance from band 2
  * upper-level water vapour brightness temperature from band 9
  * clean longwave infrared brightness temperature from band 13

The default example uses GOES-18 over the western United States/Pacific. For a
tropical cyclone case, students can change --date and --hour to a storm time.

Examples
--------
Download and plot the default case:

    python scripts/satellite_visible_ir_lab.py

Use GOES-16 instead of GOES-18:

    python scripts/satellite_visible_ir_lab.py --satellite G16

Plot an existing file without downloading:

    python scripts/satellite_visible_ir_lab.py --no-download
"""

import argparse
import datetime as dt
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Tuple

plt = None
np = None
xr = None
ccrs = None


def ensure_dependencies():
    global plt, np, xr, ccrs
    try:
        import matplotlib.pyplot as mpl_pyplot
        import numpy as numpy_module
        import xarray as xarray_module
    except ImportError as exc:
        raise SystemExit(
            "Missing a required package: {}. Activate the lab environment first, "
            "for example: conda activate tc_risk".format(exc.name)
        )

    plt = mpl_pyplot
    np = numpy_module
    xr = xarray_module

    try:
        import cartopy.crs as cartopy_crs
        ccrs = cartopy_crs
    except ImportError:
        ccrs = None


GOES_BUCKETS = {
    "G16": "noaa-goes16",
    "G17": "noaa-goes17",
    "G18": "noaa-goes18",
}

BANDS = {
    "visible": {
        "channel": 2,
        "label": "Band 2 visible red reflectance",
        "cmap": "gray",
        "units": "reflectance",
    },
    "water_vapour": {
        "channel": 9,
        "label": "Band 9 upper-level water vapour",
        "cmap": "Greys_r",
        "units": "brightness temperature (deg C)",
    },
    "infrared": {
        "channel": 13,
        "label": "Band 13 clean infrared",
        "cmap": "Greys_r",
        "units": "brightness temperature (deg C)",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download and plot GOES visible, water-vapour, and IR satellite data."
    )
    parser.add_argument(
        "--satellite",
        choices=sorted(GOES_BUCKETS),
        default="G18",
        help="GOES satellite to use. G18 is GOES-West; G16 is GOES-East.",
    )
    parser.add_argument(
        "--product",
        choices=["ABI-L1b-RadC", "ABI-L1b-RadF"],
        default="ABI-L1b-RadC",
        help=(
            "ABI product. RadC is regional CONUS/PACUS sized; RadF is full disk "
            "and much larger."
        ),
    )
    parser.add_argument(
        "--date",
        default="2025-08-05",
        help="UTC date to download in YYYY-MM-DD format.",
    )
    parser.add_argument(
        "--hour",
        type=int,
        default=18,
        help="UTC hour to download, 0-23.",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path("outputs/satellite_lab"),
        help="Directory for downloaded NetCDF files and figures.",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Skip download and use matching files that already exist in --outdir.",
    )
    parser.add_argument(
        "--extent",
        nargs=4,
        type=float,
        metavar=("WEST", "EAST", "SOUTH", "NORTH"),
        default=None,
        help=(
            "Optional map extent in lon/lat degrees. Example for western US: "
            "--extent -130 -100 20 50"
        ),
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=160,
        help="Figure resolution.",
    )
    return parser.parse_args()


def abi_prefix(product: str, date: dt.date, hour: int, channel: int) -> str:
    day_of_year = date.timetuple().tm_yday
    return (
        f"{product}/{date.year:04d}/{day_of_year:03d}/{hour:02d}/"
        f"OR_{product}-M6C{channel:02d}_"
    )


def list_s3_keys(bucket: str, prefix: str) -> List[str]:
    params = urllib.parse.urlencode({"list-type": "2", "prefix": prefix})
    url = f"https://{bucket}.s3.amazonaws.com/?{params}"
    with urllib.request.urlopen(url, timeout=60) as response:
        xml_text = response.read()

    root = ET.fromstring(xml_text)
    namespace = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    keys = [node.text for node in root.findall(".//s3:Key", namespace)]
    return [key for key in keys if key]


def download_file(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=120) as response:
        total = response.headers.get("Content-Length", "unknown")
        print(f"Downloading {destination.name} ({total} bytes)")
        destination.write_bytes(response.read())


def find_or_download_file(
    bucket: str,
    product: str,
    date: dt.date,
    hour: int,
    channel: int,
    outdir: Path,
    no_download: bool,
) -> Path:
    pattern = f"OR_{product}-M*C{channel:02d}_G*.nc"
    existing = sorted(outdir.glob(pattern))
    if no_download:
        if not existing:
            raise FileNotFoundError(
                f"No existing band {channel} files found in {outdir}. "
                "Run once without --no-download first."
            )
        return existing[-1]

    prefix = abi_prefix(product, date, hour, channel)
    keys = list_s3_keys(bucket, prefix)
    if not keys:
        raise RuntimeError(
            f"No GOES files found for bucket={bucket}, product={product}, "
            f"date={date}, hour={hour:02d}, channel={channel}."
        )

    key = keys[0]
    destination = outdir / Path(key).name
    if destination.exists():
        print(f"Using existing {destination}")
        return destination

    download_file(f"https://{bucket}.s3.amazonaws.com/{key}", destination)
    return destination


def radiance_to_brightness_temperature(ds):
    radiance = ds["Rad"].where(ds["Rad"] > 0)
    fk1 = float(ds["planck_fk1"])
    fk2 = float(ds["planck_fk2"])
    bc1 = float(ds["planck_bc1"])
    bc2 = float(ds["planck_bc2"])
    return (fk2 / np.log((fk1 / radiance) + 1.0) - bc1) / bc2 - 273.15


def radiance_to_reflectance(ds):
    reflectance = ds["Rad"] * float(ds["kappa0"])
    return reflectance.clip(min=0.0, max=1.0)


def geostationary_projection(ds):
    if ccrs is None:
        return None
    projection = ds["goes_imager_projection"]
    return ccrs.Geostationary(
        central_longitude=float(projection.longitude_of_projection_origin),
        satellite_height=float(projection.perspective_point_height),
        sweep_axis=str(projection.sweep_angle_axis),
    )


def axis_coordinates_metres(ds):
    projection = ds["goes_imager_projection"]
    height = float(projection.perspective_point_height)
    x = ds["x"].values * height
    y = ds["y"].values * height
    return x, y


def plot_abi_file(
    path: Path,
    kind: str,
    output: Path,
    extent: Optional[List[float]],
    dpi: int,
) -> None:
    info = BANDS[kind]
    with xr.open_dataset(path) as ds:
        if kind == "visible":
            data = radiance_to_reflectance(ds)
            vmin, vmax = 0.0, 1.0
        else:
            data = radiance_to_brightness_temperature(ds)
            vmin, vmax = -80.0, 35.0

        projection = geostationary_projection(ds)
        x, y = axis_coordinates_metres(ds)

        if projection is None:
            fig, ax = plt.subplots(figsize=(9, 7))
            image = ax.imshow(
                data,
                origin="upper",
                cmap=info["cmap"],
                vmin=vmin,
                vmax=vmax,
            )
            ax.set_xlabel("x pixel")
            ax.set_ylabel("y pixel")
        else:
            fig = plt.figure(figsize=(9, 7))
            ax = plt.axes(projection=projection)
            image = ax.imshow(
                data,
                origin="upper",
                extent=(x.min(), x.max(), y.min(), y.max()),
                transform=projection,
                cmap=info["cmap"],
                vmin=vmin,
                vmax=vmax,
            )
            ax.coastlines(resolution="50m", linewidth=0.7)
            ax.gridlines(draw_labels=False, linewidth=0.3, color="0.5", alpha=0.5)
            if extent is not None:
                ax.set_extent(extent, crs=ccrs.PlateCarree())

        ax.set_title(f"{info['label']}\n{path.name}", fontsize=10)
        cbar = fig.colorbar(image, ax=ax, shrink=0.82, pad=0.03)
        cbar.set_label(info["units"])
        fig.tight_layout()
        fig.savefig(output, dpi=dpi)
        plt.close(fig)


def print_student_prompts(outputs: Dict[str, Path]) -> None:
    print("\nStudent checks")
    print("1. Visible image: which clouds are brightest, and why?")
    print("2. Infrared image: where are the coldest cloud tops?")
    print("3. Water vapour image: where is the upper-level moist/dry air?")
    print("4. Compare visible and IR: can you find low clouds that are bright in visible")
    print("   but not very cold in IR?")
    print("5. For tropical cyclone forecasting, explain why geostationary IR is useful")
    print("   both day and night, while visible imagery is daytime-only.\n")
    print("Created figures:")
    for kind, path in outputs.items():
        print(f"  {kind}: {path}")


def main() -> int:
    args = parse_args()
    ensure_dependencies()
    if args.hour < 0 or args.hour > 23:
        raise ValueError("--hour must be between 0 and 23")

    date = dt.datetime.strptime(args.date, "%Y-%m-%d").date()
    bucket = GOES_BUCKETS[args.satellite]
    args.outdir.mkdir(parents=True, exist_ok=True)

    downloaded = {}  # type: Dict[str, Path]
    for kind, info in BANDS.items():
        downloaded[kind] = find_or_download_file(
            bucket=bucket,
            product=args.product,
            date=date,
            hour=args.hour,
            channel=info["channel"],
            outdir=args.outdir,
            no_download=args.no_download,
        )

    figures = {}  # type: Dict[str, Path]
    for kind, path in downloaded.items():
        figure_path = args.outdir / f"{kind}_{args.satellite}_{args.date}_{args.hour:02d}z.png"
        print(f"Plotting {kind}: {figure_path}")
        plot_abi_file(path, kind, figure_path, args.extent, args.dpi)
        figures[kind] = figure_path

    print_student_prompts(figures)
    return 0


if __name__ == "__main__":
    sys.exit(main())
