"""Command-line interface for sarlab (zero-SNAP SAR/InSAR processing)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional

from . import insar, io, orbit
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

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
