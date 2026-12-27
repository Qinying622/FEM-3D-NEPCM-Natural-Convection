"""Post-process saved Stage 4 XDMF fields without rerunning the solver.

The Stage 4 XDMF export contains nodal P1 visualization fields. In particular,
the wall heat flux below is computed from the piecewise-linear exported theta
field, not from the original P2 finite-element solution. This module does not
claim validation against the published results.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


EXPECTED_PARAMETERS = {
    "Pr": 6.2,
    "Ra": 1.0e5,
    "phi": 0.03,
    "Ste": 0.313,
    "theta_f": 0.3,
    "delta": 0.05,
    "density_ratio": 0.9,
    "lambda": 0.4,
    "Nc": 3.0,
    "Nv": 3.0,
}


@dataclass(frozen=True)
class SavedFields:
    """Mesh coordinates/connectivity and nodal values from the XDMF export."""

    points: np.ndarray
    triangles: np.ndarray
    U: np.ndarray
    V: np.ndarray
    velocity_magnitude: np.ndarray
    pressure: np.ndarray
    theta: np.ndarray
    Cr: np.ndarray


@dataclass(frozen=True)
class WallProfile:
    """Piecewise-constant wall flux values, one per boundary edge."""

    y_midpoints: np.ndarray
    local_nusselt: np.ndarray
    edge_lengths: np.ndarray
    average_nusselt: float
    wall_length: float


@dataclass(frozen=True)
class NusseltResults:
    hot: WallProfile
    cold: WallProfile

    @property
    def average_difference(self) -> float:
        """Signed heat-balance difference Nu_hot - Nu_cold."""
        return self.hot.average_nusselt - self.cold.average_nusselt


def read_diagnostics(path: str | Path) -> dict[str, Any]:
    """Load solver metadata and reject output from a different parameter set."""
    with Path(path).open(encoding="utf-8") as stream:
        metadata = json.load(stream)
    if not metadata.get("solver", {}).get("converged", False):
        raise ValueError("Saved Stage 4 diagnostics do not report convergence")
    actual = metadata.get("parameters", {})
    mismatches = {
        key: (actual.get(key), expected)
        for key, expected in EXPECTED_PARAMETERS.items()
        if actual.get(key) is None or not math.isclose(
            float(actual[key]), expected, rel_tol=0.0, abs_tol=1.0e-12
        )
    }
    if mismatches:
        raise ValueError(f"Saved simulation parameters differ from approved values: {mismatches}")
    return metadata


def _temporary_single_grid_xdmf(xdmf_path: Path, temporary_dir: Path) -> Path:
    """Flatten Stage 4's XDMF collections into a VTK-readable single grid.

    VTK's XDMF reader in the current environment does not reliably read the
    original collection/XInclude layout. This temporary index points to the
    same HDF5 datasets and never changes the Stage 4 XDMF or HDF5 files.
    """
    source_tree = ET.parse(xdmf_path)
    source_domain = source_tree.getroot().find("Domain")
    if source_domain is None:
        raise ValueError(f"No XDMF Domain found in {xdmf_path}")
    source_mesh = source_domain.find("Grid[@Name='mesh']")
    if source_mesh is None:
        raise ValueError("The XDMF file has no Grid named 'mesh'")
    topology = source_mesh.find("Topology")
    geometry = source_mesh.find("Geometry")
    attributes = source_domain.findall(".//Attribute")
    required = {"velocity", "pressure", "theta", "velocity_magnitude", "Cr"}
    found = {attribute.attrib.get("Name") for attribute in attributes}
    missing = required - found
    if missing:
        raise ValueError(f"Missing fields in XDMF: {sorted(missing)}")

    root = ET.Element("Xdmf", Version="3.0")
    domain = ET.SubElement(root, "Domain")
    grid = ET.SubElement(domain, "Grid", Name="Grid", GridType="Uniform")
    if topology is None or geometry is None:
        raise ValueError("The XDMF mesh is missing topology or geometry")
    grid.append(ET.fromstring(ET.tostring(topology)))
    grid.append(ET.fromstring(ET.tostring(geometry)))
    ET.SubElement(grid, "Time", Value="0")
    for attribute in attributes:
        grid.append(ET.fromstring(ET.tostring(attribute)))

    hdf5_path = xdmf_path.with_suffix(".h5").resolve()
    for item in root.findall(".//DataItem"):
        if item.text and ":" in item.text:
            dataset_path = item.text.split(":", 1)[1]
            item.text = f"{hdf5_path}:{dataset_path}"
    output_path = temporary_dir / "readable_fields.xdmf"
    ET.ElementTree(root).write(output_path, encoding="utf-8", xml_declaration=True)
    return output_path


def read_saved_fields(
    xdmf_path: str | Path,
    diagnostics_path: str | Path,
) -> tuple[SavedFields, dict[str, Any]]:
    """Read all saved nodal fields using the environment's PyVista/VTK reader."""
    xdmf_path = Path(xdmf_path).resolve()
    diagnostics = read_diagnostics(diagnostics_path)
    if not xdmf_path.is_file() or not xdmf_path.with_suffix(".h5").is_file():
        raise FileNotFoundError("Both the XDMF index and matching HDF5 file are required")
    try:
        import pyvista as pv
    except ImportError as exc:
        raise RuntimeError("PyVista/VTK is required to read these saved XDMF fields") from exc

    with tempfile.TemporaryDirectory(prefix="nepcm-xdmf-") as temporary:
        readable_path = _temporary_single_grid_xdmf(xdmf_path, Path(temporary))
        grid = pv.read(str(readable_path))

    if not isinstance(grid, pv.UnstructuredGrid):
        raise TypeError(f"Expected an unstructured triangular mesh; got {type(grid).__name__}")
    cells = np.asarray(grid.cells, dtype=np.int64)
    if cells.size == 0 or np.any(cells.reshape((-1, 4))[:, 0] != 3):
        raise ValueError("Expected a triangular mesh in the saved XDMF")
    triangles = cells.reshape((-1, 4))[:, 1:].copy()
    point_data = grid.point_data
    velocity = np.asarray(point_data["velocity"])
    if velocity.ndim != 2 or velocity.shape[1] < 2:
        raise ValueError("Saved velocity must contain at least U and V components")
    points = np.asarray(grid.points, dtype=float)[:, :2].copy()

    def scalar(name: str) -> np.ndarray:
        values = np.asarray(point_data[name], dtype=float).reshape(-1)
        if values.size != points.shape[0] or not np.isfinite(values).all():
            raise ValueError(f"Field {name!r} has invalid nodal data")
        return values.copy()

    values = SavedFields(
        points=points,
        triangles=triangles,
        U=np.asarray(velocity[:, 0], dtype=float).copy(),
        V=np.asarray(velocity[:, 1], dtype=float).copy(),
        velocity_magnitude=scalar("velocity_magnitude"),
        pressure=scalar("pressure"),
        theta=scalar("theta"),
        Cr=scalar("Cr"),
    )
    if not np.isfinite(values.U).all() or not np.isfinite(values.V).all():
        raise ValueError("Saved velocity contains non-finite values")
    return values, diagnostics


def conductivity_ratio(phi: float, nc: float) -> float:
    """Dimensionless k_b/k_f = 1 + Nc*phi used in the paper's Eq. (29)."""
    if not (math.isfinite(phi) and 0.0 <= phi <= 1.0 and math.isfinite(nc)):
        raise ValueError("phi and Nc must be finite, and phi must lie in [0, 1]")
    ratio = 1.0 + nc * phi
    if ratio <= 0.0:
        raise ValueError("The effective conductivity ratio must be positive")
    return ratio


def _triangle_temperature_gradients(
    points: np.ndarray, triangles: np.ndarray, theta: np.ndarray
) -> np.ndarray:
    """Return the constant (dtheta/dX, dtheta/dY) on every P1 triangle."""
    if points.ndim != 2 or points.shape[1] < 2 or triangles.ndim != 2 or triangles.shape[1] != 3:
        raise ValueError("Expected 2D points and three-node triangular cells")
    if theta.ndim != 1 or theta.size != points.shape[0]:
        raise ValueError("theta must provide one value per mesh point")
    gradients = np.empty((triangles.shape[0], 2), dtype=float)
    for cell_index, vertex_ids in enumerate(triangles):
        xy = points[vertex_ids, :2]
        matrix = np.column_stack((xy, np.ones(3)))
        coefficients = np.linalg.solve(matrix, theta[vertex_ids])
        gradients[cell_index] = coefficients[:2]
    if not np.isfinite(gradients).all():
        raise ValueError("Could not compute finite elementwise temperature gradients")
    return gradients


def _wall_profile(
    points: np.ndarray,
    triangles: np.ndarray,
    gradients: np.ndarray,
    conductivity_ratio_value: float,
    wall_x: float,
    tolerance: float,
) -> WallProfile:
    """Compute wall-edge flux samples from their unique adjacent triangle."""
    edge_cells: dict[tuple[int, int], list[int]] = {}
    for cell_index, triangle in enumerate(triangles):
        for a, b in ((triangle[0], triangle[1]), (triangle[1], triangle[2]), (triangle[2], triangle[0])):
            edge_cells.setdefault(tuple(sorted((int(a), int(b)))), []).append(cell_index)

    y_midpoints: list[float] = []
    local_values: list[float] = []
    lengths: list[float] = []
    for (a, b), adjacent_cells in edge_cells.items():
        if len(adjacent_cells) != 1:
            continue
        endpoints = points[[a, b], :2]
        if not np.all(np.isclose(endpoints[:, 0], wall_x, atol=tolerance, rtol=0.0)):
            continue
        dy = abs(float(endpoints[1, 1] - endpoints[0, 1]))
        if dy <= tolerance:
            continue
        # Eqs. (28)-(29) use - (k_b/k_f) dtheta/dX on both vertical walls.
        nu_y = -conductivity_ratio_value * gradients[adjacent_cells[0], 0]
        y_midpoints.append(float(np.mean(endpoints[:, 1])))
        local_values.append(float(nu_y))
        lengths.append(dy)

    if not lengths:
        raise ValueError(f"No boundary edges found on X={wall_x:g}")
    order = np.argsort(y_midpoints)
    y = np.asarray(y_midpoints)[order]
    nu = np.asarray(local_values)[order]
    edge_lengths = np.asarray(lengths)[order]
    wall_length = float(np.sum(edge_lengths))
    average = float(np.sum(nu * edge_lengths) / wall_length)
    return WallProfile(y, nu, edge_lengths, average, wall_length)


def calculate_nusselt_numbers(
    points: np.ndarray,
    triangles: np.ndarray,
    theta: np.ndarray,
    *,
    phi: float,
    nc: float,
    tolerance: float = 1.0e-10,
) -> NusseltResults:
    """Compute local and edge-integrated average wall Nusselt numbers.

    Local values follow Eqs. (28)-(29) (PDF p. 743): both vertical walls use
    ``Nu_y = -(k_b/k_f) * dtheta/dX``. Each value is constant over a boundary
    edge because the available exported temperature is P1. The averages use
    edge-length-weighted integration over the unit-height cavity.
    """
    if tolerance <= 0.0 or not math.isfinite(tolerance):
        raise ValueError("tolerance must be finite and positive")
    gradients = _triangle_temperature_gradients(points, triangles, theta)
    k_ratio = conductivity_ratio(phi, nc)
    hot = _wall_profile(points, triangles, gradients, k_ratio, 0.0, tolerance)
    cold = _wall_profile(points, triangles, gradients, k_ratio, 1.0, tolerance)
    return NusseltResults(hot, cold)


def _save_plots(fields: SavedFields, output: Path, parameters: dict[str, Any]) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.tri as mtri

    output.mkdir(parents=True, exist_ok=True)
    tri = mtri.Triangulation(fields.points[:, 0], fields.points[:, 1], fields.triangles)
    plot_files: list[str] = []

    def contour_plot(values: np.ndarray, title: str, label: str, filename: str) -> None:
        fig, ax = plt.subplots(figsize=(6.2, 5.2), constrained_layout=True)
        filled = ax.tricontourf(tri, values, levels=24, cmap="coolwarm")
        ax.tricontour(tri, values, levels=12, colors="black", linewidths=0.45, alpha=0.7)
        fig.colorbar(filled, ax=ax, label=label)
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="X", ylabel="Y", title=title)
        ax.set_aspect("equal")
        fig.savefig(output / filename, dpi=200)
        plt.close(fig)
        plot_files.append(filename)

    contour_plot(fields.theta, "Dimensionless temperature", r"$\theta$", "temperature_contours.png")
    contour_plot(
        fields.velocity_magnitude,
        "Velocity magnitude",
        r"$\sqrt{U^2+V^2}$",
        "velocity_magnitude_contours.png",
    )
    contour_plot(fields.pressure, "Dimensionless pressure", r"$P$", "pressure_contours.png")
    contour_plot(fields.Cr, "Effective heat capacity ratio", r"$C_r(\theta)$", "heat_capacity_contours.png")

    # Reconstruct the Cartesian nodal grid only for streamplot visualization.
    x_values = np.unique(np.round(fields.points[:, 0], 12))
    y_values = np.unique(np.round(fields.points[:, 1], 12))
    if x_values.size * y_values.size != fields.points.shape[0]:
        raise ValueError("The saved mesh is not a complete Cartesian nodal grid for streamlines")
    u_grid = np.empty((y_values.size, x_values.size), dtype=float)
    v_grid = np.empty_like(u_grid)
    ix = np.searchsorted(x_values, np.round(fields.points[:, 0], 12))
    iy = np.searchsorted(y_values, np.round(fields.points[:, 1], 12))
    u_grid[iy, ix] = fields.U
    v_grid[iy, ix] = fields.V
    fig, ax = plt.subplots(figsize=(6.2, 5.2), constrained_layout=True)
    speed = np.sqrt(u_grid**2 + v_grid**2)
    image = ax.contourf(x_values, y_values, speed, levels=24, cmap="viridis")
    ax.streamplot(x_values, y_values, u_grid, v_grid, color="white", density=1.4, linewidth=0.8)
    fig.colorbar(image, ax=ax, label=r"$\sqrt{U^2+V^2}$")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="X", ylabel="Y", title="Velocity streamlines")
    ax.set_aspect("equal")
    fig.savefig(output / "velocity_streamlines.png", dpi=200)
    plt.close(fig)
    plot_files.append("velocity_streamlines.png")
    return plot_files


def run_postprocessing(
    xdmf_path: str | Path = "results/nepcm_cavity.xdmf",
    diagnostics_path: str | Path = "results/solver_diagnostics.json",
    output_directory: str | Path = "results/postprocessing",
) -> dict[str, Any]:
    """Read existing data, write plots/tables/summary, and return summary."""
    xdmf_path = Path(xdmf_path)
    diagnostics_path = Path(diagnostics_path)
    output = Path(output_directory)
    fields, diagnostics = read_saved_fields(xdmf_path, diagnostics_path)
    parameters = diagnostics["parameters"]
    nu = calculate_nusselt_numbers(
        fields.points,
        fields.triangles,
        fields.theta,
        phi=float(parameters["phi"]),
        nc=float(parameters["Nc"]),
    )
    output.mkdir(parents=True, exist_ok=True)

    field_csv = output / "nodal_fields.csv"
    with field_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("X", "Y", "U", "V", "velocity_magnitude", "P", "theta", "Cr"))
        writer.writerows(
            zip(
                fields.points[:, 0],
                fields.points[:, 1],
                fields.U,
                fields.V,
                fields.velocity_magnitude,
                fields.pressure,
                fields.theta,
                fields.Cr,
            )
        )

    nusselt_csv = output / "local_nusselt_walls.csv"
    with nusselt_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("wall", "Y_midpoint", "Nu_local", "edge_length"))
        for wall_name, profile in (("hot", nu.hot), ("cold", nu.cold)):
            writer.writerows(
                (wall_name, y, value, length)
                for y, value, length in zip(
                    profile.y_midpoints, profile.local_nusselt, profile.edge_lengths
                )
            )

    plot_files = _save_plots(fields, output, parameters)
    mean_wall_nusselt = 0.5 * (
        abs(nu.hot.average_nusselt) + abs(nu.cold.average_nusselt)
    )
    relative_difference_percent = (
        100.0 * abs(nu.average_difference) / mean_wall_nusselt
        if mean_wall_nusselt > 0.0
        else None
    )
    summary = {
        "source_xdmf": str(xdmf_path),
        "source_hdf5": str(xdmf_path.with_suffix(".h5")),
        "parameters": parameters,
        "field_storage": {
            "mesh_points": int(fields.points.shape[0]),
            "triangles": int(fields.triangles.shape[0]),
            "velocity_storage_components": 3,
            "used_velocity_components": ["U", "V"],
            "stored_fields_are_nodal_visualization_data": True,
            "exported_field_order": "P1 interpolants; wall gradients are computed from exported theta",
        },
        "nusselt_method": {
            "paper_equations": "Eqs. (28)-(30), PDF p. 743",
            "local_sign_convention": "Nu_y = -(1 + Nc*phi) * dtheta/dX at both X=0 and X=1",
            "conductivity_ratio_kb_over_kf": conductivity_ratio(
                float(parameters["phi"]), float(parameters["Nc"])
            ),
            "wall_integration": "edge-length-weighted integral of piecewise-constant P1 boundary flux",
            "hot_wall_average": nu.hot.average_nusselt,
            "cold_wall_average": nu.cold.average_nusselt,
            "hot_minus_cold_average": nu.average_difference,
            "absolute_heat_balance_difference": abs(nu.average_difference),
            "relative_heat_balance_difference_percent": relative_difference_percent,
            "hot_wall_length": nu.hot.wall_length,
            "cold_wall_length": nu.cold.wall_length,
        },
        "plots": plot_files,
        "data_files": [field_csv.name, nusselt_csv.name],
        "paper_validation_performed": False,
    }
    summary_path = output / "postprocessing_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    summary["summary_file"] = summary_path.name
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xdmf", type=Path, default=Path("results/nepcm_cavity.xdmf"))
    parser.add_argument(
        "--diagnostics", type=Path, default=Path("results/solver_diagnostics.json")
    )
    parser.add_argument("--output", type=Path, default=Path("results/postprocessing"))
    args = parser.parse_args(argv)
    summary = run_postprocessing(args.xdmf, args.diagnostics, args.output)
    print(json.dumps(summary["nusselt_method"], indent=2))
    print(f"Post-processing outputs saved to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
