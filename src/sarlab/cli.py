"""Command-line interface for sarlab (zero-SNAP SAR/InSAR processing)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional

from . import insar, io, orbit, tops_insar
from .graph import Graph, capabilities


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="sarlab",
        description="Zero-SNAP native Python SAR & InSAR processing engine.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("info", help="Print engine capabilities and supported operators as JSON.")

    p_run = sub.add_parser("run", help="Execute a GraphXML workflow file.")
    p_run.add_argument("graph_xml", help="Path to GraphXML file.")
    p_run.add_argument("--out", default="./sarlab_outputs", help="Output directory.")

    p_unw = sub.add_parser("unwrap", help="Unwrap a wrapped phase GeoTIFF.")
    p_unw.add_argument("input", help="Input wrapped phase raster.")
    p_unw.add_argument("-o", "--output", required=True, help="Output unwrapped GeoTIFF.")
    p_unw.add_argument("--coherence", default=None, help="Optional coherence raster (auto-scales uint8 0..255).")
    p_unw.add_argument("--mode", default="auto", choices=["auto", "snaphu", "Weighted-PCG", "DCT-Poisson"])
    p_unw.add_argument("--cost", default="smooth", choices=["smooth", "defo", "topo"])
    p_unw.add_argument("--ntiles", default="1,1", help="SNAPHU tile grid as rows,cols (e.g. 2,2).")
    p_unw.add_argument("--nproc", type=int, default=1, help="Worker processes for tiled SNAPHU.")
    p_unw.add_argument("--units", default="mm", choices=["mm", "rad"])

    p_orb = sub.add_parser("orbit-info", help="Inspect a Sentinel-1 POEORB/RESORB .EOF file.")
    p_orb.add_argument("eof", help="Path to .EOF orbit file.")

    p_forb = sub.add_parser("fetch-orbit", help="Auto-download & cache ESA Sentinel-1 AUX_POEORB/RESORB .EOF file.")
    p_forb.add_argument("mission", help="Sentinel-1 mission (S1A, S1B, S1C, S1D).")
    p_forb.add_argument("sensing_time", help="UTC acquisition timestamp (ISO-8601).")
    p_forb.add_argument("--type", dest="orbit_type", default="auto", choices=["auto", "POEORB", "RESORB"])
    p_forb.add_argument("--cache-dir", default=None, help="Optional local cache directory.")

    p_tops = sub.add_parser("tops-ifg", help="Generate a geocoded interferogram directly from raw S1 TOPS .SAFE/.SAFE.zip.")
    p_tops.add_argument("primary", help="Primary Sentinel-1 SLC .SAFE or .SAFE.zip path.")
    p_tops.add_argument("secondary", help="Secondary Sentinel-1 SLC .SAFE or .SAFE.zip path.")
    p_tops.add_argument("--dem", required=True, help="DEM GeoTIFF path.")
    p_tops.add_argument("-o", "--output", required=True, help="Output wrapped interferogram GeoTIFF.")
    p_tops.add_argument("--subswath", default="IW1", help="Subswath (IW1, IW2, IW3, IW1,IW2, or AUTO).")
    p_tops.add_argument("--pol", default="VV", help="Polarization (VV, VH, HH, HV).")
    p_tops.add_argument("--pri-eof", default=None, help="Optional primary AUX_POEORB/RESORB .EOF file.")
    p_tops.add_argument("--sec-eof", default=None, help="Optional secondary AUX_POEORB/RESORB .EOF file.")
    p_tops.add_argument("--auto-orbit", action="store_true", help="Auto-download ESA AUX_POEORB/RESORB orbits.")
    p_tops.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p_tops.add_argument("--bounds", default=None, help="AOI bounds as west,south,east,north.")
    p_tops.add_argument("--rg-looks", type=int, default=10, help="Range multilook factor.")
    p_tops.add_argument("--az-looks", type=int, default=2, help="Azimuth multilook factor.")
    p_tops.add_argument("--no-esd", action="store_true", help="Disable Enhanced Spectral Diversity refinement.")
    p_tops.add_argument("--geoid-offset", type=float, default=0.0, help="Geoid-to-ellipsoid height offset in meters.")

    p_stk = sub.add_parser("tops-stack", help="Run multi-date raw S1 TOPS .SAFE/.SAFE.zip stack -> HDF5 time series.")
    p_stk.add_argument("scenes", nargs="+", help="List of Sentinel-1 SLC .SAFE or .SAFE.zip paths.")
    p_stk.add_argument("--dem", required=True, help="DEM GeoTIFF path.")
    p_stk.add_argument("-o", "--output", required=True, help="Output HDF5 time-series path (.h5).")
    p_stk.add_argument("--velocity-out", default=None, help="Optional output velocity GeoTIFF path.")
    p_stk.add_argument("--ps-out", default=None, help="Optional output PS points GeoJSON path.")
    p_stk.add_argument("--subswath", default="IW1", help="Subswath (IW1, IW2, IW3, IW1,IW2, or AUTO).")
    p_stk.add_argument("--pol", default="VV", help="Polarization (VV, VH, HH, HV).")
    p_stk.add_argument("--auto-orbit", action="store_true", help="Auto-download ESA AUX_POEORB/RESORB orbits.")
    p_stk.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p_stk.add_argument("--bounds", default=None, help="AOI bounds as west,south,east,north.")
    p_stk.add_argument("--max-neighbors", type=int, default=2, help="SBAS sequential neighbor depth.")
    p_stk.add_argument("--rg-looks", type=int, default=10, help="Range multilook factor.")
    p_stk.add_argument("--az-looks", type=int, default=2, help="Azimuth multilook factor.")
    p_stk.add_argument("--no-esd", action="store_true", help="Disable Enhanced Spectral Diversity refinement.")
    p_stk.add_argument("--no-aps", action="store_true", help="Disable spatiotemporal APS filtering.")
    p_stk.add_argument("--geoid-offset", type=float, default=0.0, help="Geoid-to-ellipsoid height offset in meters.")

    args = parser.parse_args(argv)

    if args.command == "info":
        print(json.dumps(capabilities(), indent=2))
        return 0

    if args.command == "run":
        xml_text = Path(args.graph_xml).expanduser().read_text(encoding="utf-8")
        res = Graph.from_xml(xml_text).run(output_dir=args.out)
        print(json.dumps(res, indent=2, default=str))
        return 0

    if args.command == "unwrap":
        if args.coherence:
            prod = io.read_interferogram(args.input, args.coherence)
        else:
            prod = io.read(args.input)
        tile_parts = [int(x.strip()) for x in str(args.ntiles).split(",")]
        ntiles = (tile_parts[0], tile_parts[1]) if len(tile_parts) == 2 else (1, 1)
        unw = insar.phase_unwrap(
            prod,
            mode=args.mode,
            output_units=args.units,
            cost=args.cost,
            ntiles=ntiles,
            nproc=args.nproc,
        )
        out_path = io.write_geotiff(unw, args.output)
        print(json.dumps({"output": str(out_path), "engine": unw.metadata.get("engine"), "units": unw.units, "stats": unw.stats()}, indent=2))
        return 0

    if args.command == "orbit-info":
        track = orbit.parse_poeorb_eof(args.eof)
        mid_t = float(0.5 * (track.times_s[0] + track.times_s[-1]))
        import numpy as np

        pos, vel = orbit.interpolate_orbit_hermite(track, np.array([mid_t]))
        print(
            json.dumps(
                {
                    "mission": track.mission,
                    "osv_count": len(track.vectors),
                    "start_utc": track.vectors[0].utc_iso,
                    "end_utc": track.vectors[-1].utc_iso,
                    "mid_position_m": [round(float(x), 3) for x in pos[0]],
                    "mid_velocity_m_s": [round(float(x), 4) for x in vel[0]],
                },
                indent=2,
            )
        )
        return 0

    if args.command == "fetch-orbit":
        eof_path = orbit.fetch_s1_orbit(
            args.mission,
            args.sensing_time,
            orbit_type=args.orbit_type,
            cache_dir=args.cache_dir,
        )
        print(json.dumps({"orbit_eof": str(eof_path)}, indent=2))
        return 0

    if args.command == "tops-ifg":
        bounds_t = None
        if args.bounds:
            parts = [float(x.strip()) for x in str(args.bounds).split(",")]
            if len(parts) == 4:
                bounds_t = (parts[0], parts[1], parts[2], parts[3])
        prod = tops_insar.tops_interferogram(
            args.primary,
            args.secondary,
            args.dem,
            subswath=args.subswath,
            polarization=args.pol,
            primary_orbit_eof=args.pri_eof,
            secondary_orbit_eof=args.sec_eof,
            auto_orbit=args.auto_orbit,
            bounds=bounds_t,
            apply_esd=not args.no_esd,
            rg_looks=args.rg_looks,
            az_looks=args.az_looks,
            geoid_offset_m=args.geoid_offset,
            device=args.device,
        )
        out_path = io.write_geotiff(prod, args.output)
        print(
            json.dumps(
                {
                    "output": str(out_path),
                    "engine": prod.metadata.get("engine"),
                    "subswaths": prod.metadata.get("subswaths_merged"),
                    "bursts": prod.metadata.get("bursts_processed"),
                    "esd": prod.metadata.get("esd"),
                    "stats": prod.stats(),
                },
                indent=2,
            )
        )
        return 0

    if args.command == "tops-stack":
        bounds_t = None
        if args.bounds:
            parts = [float(x.strip()) for x in str(args.bounds).split(",")]
            if len(parts) == 4:
                bounds_t = (parts[0], parts[1], parts[2], parts[3])
        ts = tops_insar.tops_stack(
            args.scenes,
            args.dem,
            subswath=args.subswath,
            polarization=args.pol,
            auto_orbit=args.auto_orbit,
            bounds=bounds_t,
            max_neighbors=args.max_neighbors,
            apply_esd=not args.no_esd,
            apply_aps_filter=not args.no_aps,
            rg_looks=args.rg_looks,
            az_looks=args.az_looks,
            geoid_offset_m=args.geoid_offset,
            device=args.device,
        )
        h5_path = ts.save_hdf5(args.output)
        summary = {
            "output": str(h5_path),
            "engine": ts.metadata.get("engine"),
            "dates": ts.dates,
            "date_pairs": ts.metadata.get("date_pairs"),
            "bursts": ts.metadata.get("bursts_processed"),
            "loop_closure": ts.metadata.get("loop_closure"),
            "velocity_stats": ts.to_velocity_product().stats(),
        }
        if args.velocity_out:
            summary["velocity_output"] = str(io.write_geotiff(ts.to_velocity_product(), args.velocity_out))
        if args.ps_out:
            ps_vec = insar.ps_extract(ts.to_velocity_product())
            summary["ps_output"] = str(io.write_geojson(ps_vec, args.ps_out))
            summary["ps_count"] = ps_vec.feature_count
        print(json.dumps(summary, indent=2, default=str))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
