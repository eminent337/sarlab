"""Fluent Graph API and standard GraphXML codec/executor for sarlab."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
from xml.sax.saxutils import escape

from . import insar, io, sar, tops_insar
from .gpu import gpu_info
from .tops import probe_tops_backends
from .types import LOSGeometry, RasterProduct, VectorProduct

SUPPORTED_OPERATORS: List[str] = [
    "Read",
    "Write",
    "S1-Burst-Subset",
    "Calibration",
    "LinearToFromdB",
    "Speckle-Filter",
    "Subset",
    "Multilook",
    "BandMaths",
    "Coregister",
    "Terrain-Correction",
    "Interferogram",
    "S1-TOPS-Interferogram",
    "S1-TOPS-Stack",
    "Topo-Phase-Removal",
    "GoldsteinFilter",
    "Phase-Unwrap",
    "Loop-Closure-Check",
    "Atmospheric-Correction",
    "LOS-Decomposition",
    "SAR-Flood-Detection",
    "SAR-Coherent-Change",
    "SAR-DualPol-Indices",
    "SBAS-Inversion",
    "PS-Extraction",
]

LEGACY_SNAP_STUBS = {
    "apply-orbit-file": "Read (parses real Sentinel-1 XML orbit/wavelength metadata)",
    "topsar-split": "S1-Burst-Subset",
    "back-geocoding": "Coregister",
}


def capabilities() -> Dict[str, Any]:
    """Inspect installed engines, GPU status, optional backends, and supported operators."""
    backends = probe_tops_backends()
    return {
        "engine": "sarlab",
        "snap_required": False,
        "snaphu_py_available": backends["snaphu"],
        "gpu": gpu_info(),
        "tops_backends": backends,
        "operators": list(SUPPORTED_OPERATORS),
    }


def _coerce_param(raw: Optional[str]) -> Any:
    if raw is None:
        return ""
    text = raw.strip()
    if text.lower() == "true":
        return True
    if text.lower() == "false":
        return False
    if text == "":
        return ""
    try:
        return int(text) if text.lstrip("-").isdigit() else float(text)
    except ValueError:
        return text


@dataclass
class GraphNode:
    node_id: str
    operator: str
    sources: List[str] = field(default_factory=list)
    params: Dict[str, Any] = field(default_factory=dict)


class Graph:
    """Fluent GraphXML-compatible SAR/InSAR pipeline builder & executor."""

    def __init__(self, graph_id: str = "sarlab_graph") -> None:
        self.graph_id = graph_id
        self.nodes: List[GraphNode] = []

    def add(
        self,
        node_id: str,
        operator: str,
        sources: Optional[List[str]] = None,
        **params: Any,
    ) -> "Graph":
        self.nodes.append(
            GraphNode(
                node_id=node_id,
                operator=operator,
                sources=list(sources or []),
                params=dict(params),
            )
        )
        return self

    def validate(self) -> List[str]:
        issues: List[str] = []
        ids = {n.node_id for n in self.nodes}
        for n in self.nodes:
            low = n.operator.lower()
            if low in LEGACY_SNAP_STUBS:
                issues.append(f"Node '{n.node_id}' uses removed SNAP stub '{n.operator}'; use {LEGACY_SNAP_STUBS[low]}.")
            for src in n.sources:
                if src not in ids:
                    issues.append(f"Node '{n.node_id}' references missing source '{src}'.")
        try:
            self._topo_sort()
        except ValueError as exc:
            issues.append(str(exc))
        return issues

    def _topo_sort(self) -> List[GraphNode]:
        in_deg = {n.node_id: 0 for n in self.nodes}
        adj: Dict[str, List[str]] = {n.node_id: [] for n in self.nodes}
        nmap = {n.node_id: n for n in self.nodes}
        for n in self.nodes:
            for src in n.sources:
                if src in adj:
                    adj[src].append(n.node_id)
                    in_deg[n.node_id] += 1
        q = deque([nid for nid, deg in in_deg.items() if deg == 0])
        out: List[GraphNode] = []
        while q:
            nid = q.popleft()
            out.append(nmap[nid])
            for nb in adj[nid]:
                in_deg[nb] -= 1
                if in_deg[nb] == 0:
                    q.append(nb)
        if len(out) != len(self.nodes):
            raise ValueError("Graph contains a cycle.")
        return out

    def to_xml(self) -> str:
        lines = [f'<graph id="{escape(self.graph_id)}">', "  <version>1.0</version>"]
        for n in self.nodes:
            lines.append(f'  <node id="{escape(n.node_id)}">')
            lines.append(f"    <operator>{escape(n.operator)}</operator>")
            lines.append("    <sources>")
            for src in n.sources:
                lines.append(f'      <sourceProduct refid="{escape(src)}"/>')
            lines.append("    </sources>")
            lines.append("    <parameters>")
            for k, v in n.params.items():
                if v is not None:
                    lines.append(f"      <{k}>{escape(str(v))}</{k}>")
            lines.append("    </parameters>")
            lines.append("  </node>")
        lines.append("</graph>")
        return "\n".join(lines)

    @classmethod
    def from_xml(cls, xml_text: str) -> "Graph":
        try:
            root = ET.fromstring(xml_text)
        except ET.ParseError as exc:
            raise ValueError(f"Invalid GraphXML: {exc}") from exc
        g = cls(graph_id=root.get("id", "sarlab_graph"))
        for el in root.findall(".//node"):
            nid = el.get("id", "")
            op_el = el.find("operator")
            op = op_el.text.strip() if op_el is not None and op_el.text else el.get("operator", "")
            src_el = el.find("sources")
            sources = [
                src.get("ref") or src.get("refid")
                for src in (list(src_el) if src_el is not None else [])
                if (src.get("ref") or src.get("refid"))
            ]
            params_el = el.find("parameters")
            params = {p.tag: _coerce_param(p.text) for p in (list(params_el) if params_el is not None else [])}
            g.add(nid, op, sources=[s for s in sources if s], **params)
        return g

    def run(self, output_dir: Union[str, Path] = "./sarlab_outputs") -> Dict[str, Any]:
        out_root = Path(output_dir).expanduser()
        order = self._topo_sort()
        products: Dict[str, Union[RasterProduct, VectorProduct]] = {}
        node_details: Dict[str, Dict[str, Any]] = {}
        outputs: List[Dict[str, Any]] = []

        for node in order:
            op = node.operator.lower()
            if op in LEGACY_SNAP_STUBS:
                raise ValueError(
                    f"Legacy SNAP stub '{node.operator}' removed. Use native {LEGACY_SNAP_STUBS[op]}."
                )
            ups = [products[s] for s in node.sources if s in products]
            p = node.params

            def _r(idx: int = 0) -> RasterProduct:
                if idx >= len(ups) or not isinstance(ups[idx], RasterProduct):
                    raise ValueError(f"Operator '{node.operator}' requires raster upstream #{idx}.")
                return ups[idx]  # type: ignore[return-value]

            prod: Union[RasterProduct, VectorProduct]
            if op == "read":
                path = str(p.get("scenePath") or p.get("productPath") or p.get("file") or p.get("path") or "")
                prod = io.read(path, polarization=str(p.get("polarization", "VV")), subswath=str(p.get("subswath", "IW2")))
            elif op == "write":
                if not ups:
                    raise ValueError("Write node has no connected upstream product.")
                stem = str(p.get("fileName") or p.get("outputName") or "sarlab_output")
                up = ups[0]
                if isinstance(up, VectorProduct):
                    out_p = io.write_geojson(up, out_root / f"{Path(stem).stem}.geojson")
                    outputs.append({"operator": "Write", "output_kind": "vector", "path": str(out_p), "feature_count": up.feature_count})
                else:
                    out_p = io.write_geotiff(up, out_root / f"{Path(stem).stem}.tif")
                    outputs.append({"operator": "Write", "output_kind": "raster", "path": str(out_p), "units": up.units, "stats": up.stats()})
                prod = up
            elif op == "s1-burst-subset":
                prod = sar.s1_burst_subset(_r(0), first_burst=int(p.get("firstBurst", 1)), last_burst=int(p.get("lastBurst", 3)), lines_per_burst=p.get("linesPerBurst"))
            elif op in ("calibration", "lineartofromdb"):
                to_db = str(p.get("outputSigmaBand", "dB")).lower() != "linear" and "fromdb" not in op
                prod = sar.calibrate(_r(0), to_db=to_db)
            elif "speckle" in op:
                prod = sar.speckle_filter(_r(0), method=str(p.get("filter", "Refined Lee")), window_size=int(p.get("windowSize", 5)))
            elif "subset" in op:
                win = tuple(int(x) for x in str(p["window"]).split(",")) if p.get("window") else None
                bb = tuple(float(x) for x in str(p["bbox"]).split(",")) if p.get("bbox") else None
                prod = sar.subset(_r(0), window=win, bbox=bb)  # type: ignore[arg-type]
            elif "multilook" in op:
                prod = sar.multilook(_r(0), rg_looks=int(p.get("nRgLooks", 2)), az_looks=int(p.get("nAzLooks", 2)))
            elif "bandmaths" in op:
                sec = ups[1] if len(ups) > 1 and isinstance(ups[1], RasterProduct) else None
                prod = sar.band_maths(_r(0), expression=str(p.get("expression", "B1")), secondary=sec)
            elif op == "coregister":
                prod = sar.coregister(_r(0), _r(1), spline_order=int(p.get("splineOrder", 3)), device=str(p.get("device", "auto")))
            elif "terrain" in op:
                prod = sar.terrain_correct(_r(0), output_crs=str(p.get("outputCrs", "EPSG:4326")))
            elif op == "s1-tops-stack":
                raw_scenes = str(p.get("scenePaths") or "").replace(";", ",")
                scenes_list = [s.strip() for s in raw_scenes.split(",") if s.strip()]
                raw_bounds = str(p.get("bounds") or "").strip()
                bounds_t = (
                    tuple(float(x.strip()) for x in raw_bounds.split(","))
                    if raw_bounds and len(raw_bounds.split(",")) == 4
                    else None
                )
                raw_dates = str(p.get("dates") or "").strip()
                dates_list = [x.strip() for x in raw_dates.split(",") if x.strip()] if raw_dates else None
                raw_bi = str(p.get("burstIndices") or "").strip()
                bi_list = [int(x.strip()) for x in raw_bi.split(",") if x.strip()] if raw_bi else None
                ts = tops_insar.tops_stack(
                    scenes_list,
                    str(p.get("demPath") or ""),
                    dates=dates_list,
                    subswath=str(p.get("subswath", "IW1")),
                    polarization=str(p.get("polarization", "VV")),
                    burst_indices=bi_list,
                    bounds=bounds_t,  # type: ignore[arg-type]
                    max_neighbors=int(p.get("maxNeighbors", 2)),
                    apply_esd=bool(p.get("applyEsd", True)),
                    remove_topo_phase=bool(p.get("removeTopoPhase", True)),
                    rg_looks=int(p.get("rgLooks", 10)),
                    az_looks=int(p.get("azLooks", 2)),
                    apply_aps_filter=bool(p.get("applyApsFilter", True)),
                    output_crs=str(p.get("outputCrs", "EPSG:4326")),
                    geoid_offset_m=float(p.get("geoidOffsetM", 0.0)),
                    auto_orbit=bool(p.get("autoOrbit", False)),
                    device=str(p.get("device", "auto")),
                )
                if p.get("outputHdf5"):
                    ts.save_hdf5(str(p["outputHdf5"]))
                prod = ts.to_velocity_product()
            elif op == "s1-tops-interferogram":
                raw_bounds = str(p.get("bounds") or "").strip()
                bounds_t = (
                    tuple(float(x.strip()) for x in raw_bounds.split(","))
                    if raw_bounds and len(raw_bounds.split(",")) == 4
                    else None
                )
                raw_bi = str(p.get("burstIndices") or "").strip()
                bi_list = [int(x.strip()) for x in raw_bi.split(",") if x.strip()] if raw_bi else None
                prod = tops_insar.tops_interferogram(
                    str(p.get("primaryPath") or ""),
                    str(p.get("secondaryPath") or ""),
                    str(p.get("demPath") or ""),
                    subswath=str(p.get("subswath", "IW1")),
                    polarization=str(p.get("polarization", "VV")),
                    primary_orbit_eof=p.get("primaryOrbitEof") or None,
                    secondary_orbit_eof=p.get("secondaryOrbitEof") or None,
                    auto_orbit=bool(p.get("autoOrbit", False)),
                    burst_indices=bi_list,
                    bounds=bounds_t,  # type: ignore[arg-type]
                    apply_esd=bool(p.get("applyEsd", True)),
                    remove_topo_phase=bool(p.get("removeTopoPhase", True)),
                    rg_looks=int(p.get("rgLooks", 10)),
                    az_looks=int(p.get("azLooks", 2)),
                    geocode=bool(p.get("geocode", True)),
                    output_crs=str(p.get("outputCrs", "EPSG:4326")),
                    geoid_offset_m=float(p.get("geoidOffsetM", 0.0)),
                    device=str(p.get("device", "auto")),
                )
            elif "interferogram" in op:
                sec = ups[1] if len(ups) > 1 and isinstance(ups[1], RasterProduct) else None
                prod = insar.interferogram(_r(0), sec, coherence_window=int(p.get("coherenceWindow", 5)))
            elif op == "topo-phase-removal":
                dem_p = _r(1) if len(ups) > 1 and isinstance(ups[1], RasterProduct) else io.read(str(p.get("demPath", "")))
                prod = insar.topo_phase_removal(_r(0), dem_p, perp_baseline_m=float(p.get("perpBaselineM", 100.0)), slant_range_m=float(p.get("slantRangeM", 850000.0)), incidence_angle_deg=p.get("incidenceAngleDeg"))
            elif "goldstein" in op:
                prod = insar.goldstein_filter(_r(0), alpha=float(p.get("alpha", 0.75)), adaptive=bool(p.get("adaptive", True)), fft_size=int(p.get("fftSize", 64)), device=str(p.get("device", "auto")))
            elif op in ("phase-unwrap", "snaphuunwrap") or "unwrap" in op:
                raw_tiles = str(p.get("ntiles", "1,1")).split(",")
                ntiles_t = (
                    (int(raw_tiles[0]), int(raw_tiles[1]))
                    if len(raw_tiles) == 2
                    else (1, 1)
                )
                prod = insar.phase_unwrap(
                    _r(0),
                    mode=str(p.get("unwrapMode") or p.get("mode") or "auto"),
                    coherence_threshold=float(p.get("coherenceThreshold", 0.25)),
                    congruence=bool(p.get("congruence", True)),
                    output_units=str(p.get("outputUnits", "rad")),
                    max_iterations=int(p.get("maxIterations", 40)),
                    cost=str(p.get("cost", "smooth")),
                    ntiles=ntiles_t,
                    nproc=int(p.get("nproc", 1)),
                )
            elif op == "loop-closure-check":
                prod = insar.loop_closure_check(_r(0), _r(1), _r(2), tolerance_rad=float(p.get("toleranceRad", 1.5)))
            elif op == "atmospheric-correction":
                dem_p = _r(1) if len(ups) > 1 and isinstance(ups[1], RasterProduct) else (io.read(str(p["demPath"])) if p.get("demPath") else None)
                prod = insar.atmospheric_correction(_r(0), dem=dem_p, method=str(p.get("method", "auto")), poly_order=int(p.get("polyOrder", 1)), corr_threshold=float(p.get("corrThreshold", 0.3)), primary_ztd=p.get("primaryZtdPath"), secondary_ztd=p.get("secondaryZtdPath"), force=bool(p.get("force", False)))
            elif op == "los-decomposition":
                ga = LOSGeometry("ASCENDING", float(p.get("ascIncidenceDeg", 39.0)), float(p.get("ascAzimuthDeg", -13.0)))
                gd = LOSGeometry("DESCENDING", float(p.get("descIncidenceDeg", 39.0)), float(p.get("descAzimuthDeg", -167.0)))
                prod = insar.los_decompose(_r(0), _r(1), geom_asc=ga, geom_desc=gd, output_component=str(p.get("outputComponent", "vertical")))
            elif "flood" in op:
                prod = sar.flood_detect(_r(0), method=str(p.get("thresholdMethod", "otsu")), threshold_db=p.get("thresholdDb"), min_size_px=int(p.get("minSizePx", 8)), despeckle=bool(p.get("despeckle", True)))
            elif "coherent-change" in op or "ccd" in op:
                prod = sar.ccd_detect(_r(0), _r(1), gamma_threshold=float(p.get("gammaThreshold", 0.6)), coherence_window=int(p.get("coherenceWindow", 7)), min_size_px=int(p.get("minSizePx", 12)))
            elif "dualpol" in op or "indices" in op:
                vh_p = ups[1] if len(ups) > 1 and isinstance(ups[1], RasterProduct) else None
                prod = sar.dualpol_indices(_r(0), vh_p)
            elif op in ("sbas-inversion", "mintpy-sbas"):
                r_ups = [u for u in ups if isinstance(u, RasterProduct)]
                pairs = None
                if p.get("datePairs"):
                    pairs = [(int(a), int(b)) for a, b in (t.split("-") for t in str(p["datePairs"]).split(",") if "-" in t)]
                prod = insar.sbas_invert(r_ups, date_pairs=pairs, dt_days=float(p.get("dtDays", 12.0)))
            elif op in ("ps-extraction", "stamps-ps"):
                prod = insar.ps_extract(_r(0), coherence_threshold=float(p.get("coherenceThreshold", 0.7)), max_points=int(p.get("maxPoints", 5000)))
            else:
                raise ValueError(f"Unsupported operator: '{node.operator}'")

            products[node.node_id] = prod
            node_details[node.node_id] = {
                "operator": node.operator,
                "kind": "vector" if isinstance(prod, VectorProduct) else "raster",
                "metadata": prod.metadata,
            }

        return {"status": "success", "nodes_executed": len(order), "node_details": node_details, "outputs": outputs}


__all__ = ["Graph", "GraphNode", "SUPPORTED_OPERATORS", "capabilities"]
