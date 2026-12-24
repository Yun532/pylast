"""
Event visualization primitives for pylast.

This module is based on the LACT event plotting workflow, but is written as a
package module: no local paths, no notebook-only state, and no hard dependency
on a specific input file. It focuses on camera, array, and SDP diagnostics for
already loaded pylast event containers.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple

import matplotlib
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib import patheffects
from matplotlib.colors import Normalize
from matplotlib.patches import Ellipse
from matplotlib.offsetbox import AnchoredText
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
from mpl_toolkits.axes_grid1 import make_axes_locatable

from ..helper import convert_to_fov
from .lhaaso_background import draw_lhaaso_background


matplotlib.rcParams["path.simplify"] = True
matplotlib.rcParams["agg.path.chunksize"] = 20000


_ROOT_POINTING_CACHE: Dict[str, Optional[float]] = {}
_CAMERA_BACKGROUND = "#f0f1f3"
_CAMERA_LABEL_SIZE = 14
_CAMERA_TICK_SIZE = 12


def _style_camera_axis(ax):
    ax.xaxis.label.set_fontsize(_CAMERA_LABEL_SIZE)
    ax.yaxis.label.set_fontsize(_CAMERA_LABEL_SIZE)
    ax.tick_params(axis="both", labelsize=_CAMERA_TICK_SIZE)


def _style_camera_colorbar(colorbar, label="Charge [p.e.]"):
    colorbar.set_label(label, size=_CAMERA_LABEL_SIZE)
    colorbar.ax.tick_params(labelsize=_CAMERA_TICK_SIZE)


def _place_detail_boxes(ax, boxes, vertices, image):
    """Choose corner positions using actual box and pixel footprints at draw size."""
    ax.figure.draw_without_rendering()
    points = ax.transData.transform(vertices.reshape(-1, 2)).reshape(vertices.shape)
    pixel_min, pixel_max = points.min(axis=1), points.max(axis=1)
    charge = np.abs(np.ma.filled(np.ma.masked_invalid(image), 0))
    annotations = [text.get_window_extent() for text in ax.texts if text.get_text()]
    legend = ax.get_legend()
    legend_bounds = legend.get_window_extent().padded(ax.figure.dpi * 6 / 72) if legend is not None else None
    candidates = []
    for box in boxes:
        options = []
        for location in (2, 1, 3, 4):  # upper left/right, lower left/right
            box.loc = location
            bounds = box.get_window_extent().padded(ax.figure.dpi * 6 / 72)
            covered = ((pixel_min[:, 0] < bounds.x1) & (pixel_max[:, 0] > bounds.x0)
                       & (pixel_min[:, 1] < bounds.y1) & (pixel_max[:, 1] > bounds.y0))
            options.append((location, bounds, charge[covered].sum(),
                            sum(bounds.overlaps(label) for label in annotations)))
        candidates.append(options)

    def score(positions):
        overlap = 0.0
        for i, (_, bounds, _, _) in enumerate(positions):
            if legend_bounds is not None:
                overlap += (max(0, min(bounds.x1, legend_bounds.x1) - max(bounds.x0, legend_bounds.x0))
                            * max(0, min(bounds.y1, legend_bounds.y1) - max(bounds.y0, legend_bounds.y0)))
            for _, other, _, _ in positions[i + 1:]:
                overlap += (max(0, min(bounds.x1, other.x1) - max(bounds.x0, other.x0))
                            * max(0, min(bounds.y1, other.y1) - max(bounds.y0, other.y0)))
        return overlap, sum(p[2] for p in positions), sum(p[3] for p in positions)

    best = min(product(*candidates), key=score)
    for box, position in zip(boxes, best):
        box.loc = position[0]


@dataclass
class TelescopeGeometry:
    tel_id: int
    pos_x: float
    pos_y: float
    focal_length: float
    pix_x: np.ndarray
    pix_y: np.ndarray
    pix_size: np.ndarray


@dataclass
class EventData:
    event_id: int
    energy: float
    core_x: float
    core_y: float
    zenith_deg: float
    azimuth_deg: float
    x_max: float
    first_interaction_height: float
    image_by_tel: Dict[int, np.ndarray]
    image_sum_by_tel: Dict[int, float]
    active_tels: np.ndarray
    is_led: Optional[bool] = None


@dataclass
class HillasParameters:
    """Display geometry: full ellipse axes and centroid in cm, psi in degrees."""
    length: float
    width: float
    psi: float
    cog_x: float
    cog_y: float
    focal_length: float


def _add_hillas_outline(ax, x, y, length, width, psi, *, centroid_size=3):
    """Draw an ellipse in plot coordinates; length/width are full diameters."""
    if not np.all(np.isfinite([x, y, length, width, psi])) or min(length, width) <= 0:
        return
    ellipse = Ellipse((x, y), width=length, height=width, angle=psi,
                      edgecolor="r", facecolor="none", lw=2,
                      zorder=10000)
    ax.add_patch(ellipse)
    ax.plot(x, y, marker="o", linestyle="None", color="r", ms=centroid_size, zorder=10005)


def _camera_legend(ax):
    """Explain only overlays actually drawn; deduplicate gathered telescopes."""
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        unique = dict(zip(labels, handles))
        order = [label for label in ("Hillas major axis", "True SDP", "Reconstructed SDP",
                                     "True direction", "Reconstructed direction") if label in unique]
        order += [label for label in unique if label not in order]
        legend = ax.legend([unique[label] for label in order], order,
                           loc="upper right", fontsize=8, framealpha=0.85,
                           edgecolor="none", handlelength=3.2)
        legend.set_zorder(10020)


def _to_numpy(value, dtype=float) -> np.ndarray:
    return np.asarray(value, dtype=dtype)


def _first_attr(obj, *names):
    for name in names:
        if hasattr(obj, name):
            return getattr(obj, name)
    raise AttributeError(f"{type(obj).__name__} has none of: {', '.join(names)}")


def _rad(deg: float) -> float:
    return np.deg2rad(deg)


def _deg(rad: float) -> float:
    return np.rad2deg(rad)


def _ground_to_plot_xy(north: float, west: float) -> Tuple[float, float]:
    """Convert pylast/sim_telarray ground coordinates to plot East/North."""

    return -float(west), float(north)


def _azimuth_vector_xy(azimuth_deg: float, mode: str = "source"):
    azimuth_rad = np.deg2rad(azimuth_deg)
    dx, dy = np.sin(azimuth_rad), np.cos(azimuth_rad)
    if mode == "incoming":
        return -dx, -dy
    return dx, dy


def _add_array_compass(ax, x0: float, y0: float, length: float):
    ax.annotate(
        "",
        xy=(x0, y0 + length),
        xytext=(x0, y0),
        arrowprops=dict(arrowstyle="-|>", lw=1.2, color="0.08"),
        zorder=8,
    )
    ax.text(x0, y0 + length * 1.12, "N", ha="center", va="bottom", fontsize=11, weight="bold")
    ax.text(x0, y0 - length * 0.18, "S", ha="center", va="top", fontsize=9, color="0.35")
    ax.annotate(
        "",
        xy=(x0 + length, y0),
        xytext=(x0, y0),
        arrowprops=dict(arrowstyle="-|>", lw=1.0, color="0.35"),
        zorder=8,
    )
    ax.text(x0 + length * 1.12, y0, "E", ha="left", va="center", fontsize=9, color="0.35")
    ax.text(x0 - length * 0.18, y0, "W", ha="right", va="center", fontsize=9, color="0.35")


def _add_telescope_direction_inset(ax, x0: float, y0: float, length: float, azimuth_deg: float):
    dx, dy = _azimuth_vector_xy(azimuth_deg, mode="source")
    end_x = x0 + dx * 0.72 * length
    end_y = y0 + dy * 0.72 * length
    ax.annotate(
        "",
        xy=(end_x, end_y),
        xytext=(x0, y0),
        arrowprops=dict(arrowstyle="-|>", lw=1.35, color="#2166ac"),
        zorder=8,
    )
    ax.text(
        end_x,
        end_y,
        "Telescope",
        ha="left" if dx >= 0 else "right",
        va="bottom" if dy >= 0 else "top",
        fontsize=8.0,
        color="#2166ac",
        weight="bold",
        bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.78),
        zorder=9,
    )


def _add_arrival_arrow(
    ax,
    core_x: float,
    core_y: float,
    azimuth_deg: float,
    span: float,
    mode: str = "incoming",
    color: str = "#b2182b",
    label: str = "True direction",
    line_style: str = "-",
):
    dx, dy = _azimuth_vector_xy(azimuth_deg, mode=mode)
    length = 0.13 * span
    start_x = core_x - dx * length
    start_y = core_y - dy * length
    label_x = start_x - dx * length * 0.07
    label_y = start_y - dy * length * 0.07
    ax.annotate(
        "",
        xy=(core_x, core_y),
        xytext=(start_x, start_y),
        arrowprops=dict(arrowstyle="-|>", lw=1.6, color=color, linestyle=line_style),
        zorder=8,
    )
    ax.text(
        label_x,
        label_y,
        label,
        ha="right" if dx >= 0 else "left",
        va="top" if dy >= 0 else "bottom",
        fontsize=8.2,
        color=color,
        weight="bold",
        zorder=9,
        bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="none", alpha=0.78),
    )


def _total_quantity_label(quantity: str) -> str:
    if quantity == "pe":
        return "Total p.e."
    return f"Total {quantity}"


def _format_count(value) -> str:
    if value is None or not np.isfinite(value):
        return "n/a"
    if abs(value - round(value)) < 1.0e-6 and abs(value) < 1.0e9:
        return f"{int(round(value))}"
    return f"{value:.3g}"


def _event_ground_counts(event, source=None) -> Dict[str, float]:
    keys = ("ground_gammas", "ground_electrons", "ground_hadrons", "ground_muons")
    counts = {}
    shower = getattr(getattr(event, "simulation", None), "shower", None)
    if shower is not None:
        for key in keys:
            value = getattr(shower, key, None)
            if value is not None:
                try:
                    counts[key] = float(value)
                except Exception:
                    pass
    if source is not None and hasattr(source, "get_ground_counts"):
        for key, value in source.get_ground_counts(event).items():
            try:
                counts[key] = float(value)
            except Exception:
                pass
    return counts


def _event_info_text(
    event_id: int,
    core_x: Optional[float],
    core_y: Optional[float],
    arrival_az: Optional[float],
    ground_counts: Optional[Mapping[str, float]] = None,
) -> str:
    lines = []
    if event_id is not None:
        lines.append(f"event_id = {event_id}")
    if core_x is not None and core_y is not None and np.all(np.isfinite([core_x, core_y])):
        lines.append(f"core: east = {core_x:.1f} m, north = {core_y:.1f} m")
    if arrival_az is not None and np.isfinite(arrival_az):
        lines.append(f"truth az = {arrival_az:.2f} deg")
    if ground_counts:
        lines.append(
            "ground: "
            f"gamma={_format_count(ground_counts.get('ground_gammas'))}, "
            f"e={_format_count(ground_counts.get('ground_electrons'))}"
        )
        lines.append(
            "        "
            f"had={_format_count(ground_counts.get('ground_hadrons'))}, "
            f"mu={_format_count(ground_counts.get('ground_muons'))}"
        )
    return "\n".join(lines)


def _root_filename(source) -> Optional[str]:
    filename = getattr(source, "input_filename", None)
    if filename is None:
        filename = getattr(source, "_input_filename", None)
    if filename is None:
        return None
    return str(filename)


def _root_pointing_azimuth_deg(source) -> Optional[float]:
    filename = _root_filename(source)
    if filename is None:
        return None
    if filename in _ROOT_POINTING_CACHE:
        return _ROOT_POINTING_CACHE[filename]
    try:
        import ROOT

        root_file = ROOT.TFile.Open(filename)
        if not root_file or root_file.IsZombie():
            _ROOT_POINTING_CACHE[filename] = None
            return None
        tree = root_file.Get("telescopes")
        if tree is None or tree.GetEntries() == 0 or tree.GetBranch("pointing_az_deg") is None:
            root_file.Close()
            _ROOT_POINTING_CACHE[filename] = None
            return None
        tree.GetEntry(0)
        azimuth = float(tree.pointing_az_deg)
        root_file.Close()
    except Exception:
        azimuth = None
    _ROOT_POINTING_CACHE[filename] = azimuth
    return azimuth


def _event_pointing_azimuth_deg(event, source=None) -> Optional[float]:
    pointing = getattr(event, "pointing", None)
    if pointing is not None:
        for attr in ("array_azimuth", "azimuth"):
            value = getattr(pointing, attr, None)
            if value is not None and np.isfinite(value):
                return float(np.rad2deg(value))
    if source is not None:
        return _root_pointing_azimuth_deg(source)
    return None


def _triggered_tel_ids(event, fallback: Iterable[int] = (), source=None) -> np.ndarray:
    original_triggered = getattr(event, "_pylast_original_triggered_tels", None)
    if original_triggered is not None:
        original_array = np.asarray(list(original_triggered), dtype=int)
        if original_array.size:
            return original_array
    if source is not None and hasattr(source, "get_triggered_tels"):
        source_triggered = np.asarray(source.get_triggered_tels(event), dtype=int)
        if source_triggered.size:
            return source_triggered
    simulation = getattr(event, "simulation", None)
    triggered = getattr(simulation, "triggered_tels", None)
    if triggered is not None:
        triggered_array = np.asarray(list(triggered), dtype=int)
        if triggered_array.size:
            return triggered_array
    r1 = getattr(event, "r1", None)
    r1_tels = getattr(r1, "tels", None) if r1 is not None else None
    if r1_tels:
        return np.asarray(sorted(int(tel_id) for tel_id in r1_tels), dtype=int)
    dl0 = getattr(event, "dl0", None)
    dl0_tels = getattr(dl0, "tels", None) if dl0 is not None else None
    if dl0_tels:
        return np.asarray(sorted(int(tel_id) for tel_id in dl0_tels), dtype=int)
    return np.asarray(list(fallback), dtype=int)


def _reco_geometry(event, reconstructor: str = "HillasReconstructor"):
    geometry = getattr(getattr(event, "dl2", None), "geometry", {}) or {}
    reco = geometry.get(reconstructor)
    if reco is None or not bool(getattr(reco, "is_valid", False)):
        return None
    return reco


def _reco_core_xy(reco) -> Optional[Tuple[float, float]]:
    if reco is None:
        return None
    north = float(getattr(reco, "core_x", np.nan))
    west = float(getattr(reco, "core_y", np.nan))
    if np.isfinite(north) and np.isfinite(west):
        return _ground_to_plot_xy(north, west)
    return None


def _reco_azimuth_deg(reco) -> Optional[float]:
    if reco is None:
        return None
    azimuth = float(getattr(reco, "az", np.nan))
    if np.isfinite(azimuth):
        return float(np.rad2deg(azimuth))
    return None


def _selected_image_tel_ids(
    event,
    data: EventData,
    hillas: Mapping[int, HillasParameters],
    image_level: str,
    include_non_triggered: bool,
    only_hillas_tels: bool,
    source=None,
) -> Sequence[int]:
    if only_hillas_tels:
        return sorted(hillas)
    if include_non_triggered:
        return sorted(int(tel_id) for tel_id in data.active_tels)

    selected = _triggered_tel_ids(event, source=source)
    if image_level in {"simulation_fake_clean", "dl1"}:
        # A camera may trigger but fail image cleaning.  Clean-image plots must
        # only retain telescopes for which the selected clean level actually
        # contains a non-empty image.
        active = set(int(tel_id) for tel_id in data.active_tels)
        selected = np.asarray(
            [int(tel_id) for tel_id in selected if int(tel_id) in active],
            dtype=int,
        )
    if selected.size == 0 and image_level in {
        "auto", "detector", "image_pe", "true", "truth",
        "simulation",
        "simulation_fake",
        "simulation_fake_clean",
        "dl1",
    }:
        # Some sources do not preserve a triggered-telescope list at every
        # stage. Simtel true-image plots use simulation.tels directly, and
        # ImageProcessor fills event.dl1 while rebuilding simulation-level
        # products. In those cases, use the telescopes with nonzero images.
        selected = data.active_tels
    return sorted(int(tel_id) for tel_id in selected)


def _enu_from_az_zd(azimuth_rad: float, zenith_rad: float) -> np.ndarray:
    sin_z, cos_z = np.sin(zenith_rad), np.cos(zenith_rad)
    sin_a, cos_a = np.sin(azimuth_rad), np.cos(azimuth_rad)
    return np.array([sin_z * sin_a, sin_z * cos_a, cos_z])


def _camera_basis(azimuth_rad: float, zenith_rad: float):
    cos_a, sin_a = np.cos(azimuth_rad), np.sin(azimuth_rad)
    cos_z, sin_z = np.cos(zenith_rad), np.sin(zenith_rad)
    optical_axis = np.array([sin_z * sin_a, sin_z * cos_a, cos_z])
    e_az = np.array([cos_a, -sin_a, 0.0])
    e_el = np.array([-cos_z * sin_a, -cos_z * cos_a, sin_z])
    return e_az, e_el, optical_axis


def _camera_to_plot_xy(camera_x, camera_y):
    """Map canonical pylast camera coordinates to the original plot order.

    Pylast reconstruction uses camera ``x`` for the elevation-like offset and
    camera ``y`` for the azimuth-like offset. The original camera renderer
    displays camera ``y`` horizontally and camera ``x`` vertically.
    """

    return camera_y, camera_x


def incident_point_on_camera(
    source_azimuth_rad: float,
    source_zenith_rad: float,
    telescope_azimuth_rad: float,
    telescope_zenith_rad: float,
    camera_rotation_deg: float = 0.0,
    focal_length: Optional[float] = None,
    flip_x: float = 1.0,
    flip_y: float = 1.0,
):
    """Project a sky direction into canonical pylast camera coordinates.

    The first two return values follow :func:`pylast.helper.convert_to_fov`:
    camera ``x`` is the elevation-like tangent-plane offset and camera ``y``
    is the azimuth-like offset. With a focal length, the final two values are
    the corresponding focal-plane positions in the focal-length unit.
    """

    camera_x, camera_y = convert_to_fov(
        np.pi / 2.0 - source_zenith_rad,
        source_azimuth_rad,
        np.pi / 2.0 - telescope_zenith_rad,
        telescope_azimuth_rad,
    )
    camera_x = float(camera_x)
    camera_y = float(camera_y)

    cos_rot = np.cos(_rad(camera_rotation_deg))
    sin_rot = np.sin(_rad(camera_rotation_deg))
    camera_x_rot = (cos_rot * camera_x + sin_rot * camera_y) * flip_x
    camera_y_rot = (-sin_rot * camera_x + cos_rot * camera_y) * flip_y

    if focal_length is None:
        return camera_x_rot, camera_y_rot, None, None
    return (
        camera_x_rot,
        camera_y_rot,
        focal_length * camera_x_rot,
        focal_length * camera_y_rot,
    )


def _extract_subarray_geometry(source) -> Dict[int, TelescopeGeometry]:
    geometries: Dict[int, TelescopeGeometry] = {}
    subarray = source.subarray
    for tel_id, tel_position in subarray.tel_positions.items():
        telescope = subarray.tels[tel_id]
        optics = _first_attr(telescope, "optics", "optics_description")
        camera = _first_attr(telescope, "camera", "camera_description")
        geometry = _first_attr(camera, "geometry", "camera_geometry")

        pix_area = _to_numpy(geometry.pix_area)
        pos_x, pos_y = _ground_to_plot_xy(tel_position[0], tel_position[1])
        geometries[int(tel_id)] = TelescopeGeometry(
            tel_id=int(tel_id),
            pos_x=pos_x,
            pos_y=pos_y,
            focal_length=float(optics.equivalent_focal_length) * 100.0,
            pix_x=_to_numpy(geometry.pix_x) * 100.0,
            pix_y=_to_numpy(geometry.pix_y) * 100.0,
            pix_size=np.sqrt(pix_area) * 100.0,
        )
    return geometries


def _event_id(event) -> int:
    return int(getattr(event, "event_id", getattr(event, "count", 0)))


def _event_label(event) -> str:
    return f"{_event_id(event)}" + (" (LED)" if getattr(event, "is_led", None) is True else "")


def _shower(event):
    return getattr(getattr(event, "simulation", None), "shower", None)


def _image_from_event(event, tel_id: int, image_level: str) -> np.ndarray:
    if image_level in {"detector", "image_pe", "auto", "true", "truth", "simulation"}:
        cameras = getattr(getattr(event, "simulation", None), "tels", {})
        cam = cameras.get(tel_id)
        if image_level in {"true", "truth", "simulation"}:
            if cam is None:
                return np.array([], dtype=float)
            true_pe = getattr(cam, "true_image_pe", None)
            return _to_numpy(true_pe if true_pe is not None and len(true_pe) else cam.true_image)
        detector = getattr(cam, "detector_image_pe", None)
        if detector is not None and len(detector):
            return _to_numpy(detector)
        if image_level != "auto":
            return np.array([], dtype=float)
        # Data and non-LACT sources can supply a calibrated image. Never
        # silently substitute pre-response truth for a missing detector image.
        image_level = "dl0"

    if image_level in {"simulation_fake", "simulation_fake_clean"}:
        if getattr(event, "simulation", None) is None or tel_id not in event.simulation.tels:
            return np.array([], dtype=float)
        camera = event.simulation.tels[tel_id]
        image = _to_numpy(camera.fake_image)
        if image_level == "simulation_fake_clean":
            mask = _to_numpy(camera.fake_image_mask, dtype=bool)
            if mask.size != image.size:
                return np.array([], dtype=float)
            image = image * mask
        return image

    if image_level == "dl0":
        if not hasattr(event, "dl0") or event.dl0 is None or tel_id not in event.dl0.tels:
            return np.array([], dtype=float)
        return _to_numpy(event.dl0.tels[tel_id].image)

    if image_level == "dl1":
        if not hasattr(event, "dl1") or event.dl1 is None or tel_id not in event.dl1.tels:
            return np.array([], dtype=float)
        camera = event.dl1.tels[tel_id]
        image = _to_numpy(camera.image)
        if hasattr(camera, "mask") and camera.mask is not None:
            image = image * _to_numpy(camera.mask, dtype=bool)
        return image

    raise ValueError(
        "image_level must be one of: auto, detector, truth, simulation, simulation_fake, "
        "simulation_fake_clean, dl0, dl1"
    )


def read_event_data(event, tel_geoms: Mapping[int, TelescopeGeometry], image_level: str = "auto") -> EventData:
    """Extract event metadata and per-telescope images."""

    shower = _shower(event)
    image_by_tel: Dict[int, np.ndarray] = {}
    image_sum_by_tel: Dict[int, float] = {}

    for tel_id in sorted(tel_geoms):
        image = _image_from_event(event, tel_id, image_level)
        image_by_tel[tel_id] = image
        image_sum_by_tel[tel_id] = float(np.sum(image)) if image.size else 0.0

    active_tels = np.array(
        [tel_id for tel_id, image_sum in image_sum_by_tel.items() if image_sum > 0.0],
        dtype=int,
    )

    altitude = float(getattr(shower, "alt", np.nan))
    azimuth = float(getattr(shower, "az", np.nan))
    core_x, core_y = _ground_to_plot_xy(
        float(getattr(shower, "core_x", np.nan)), float(getattr(shower, "core_y", np.nan))
    )
    return EventData(
        event_id=_event_id(event),
        energy=float(getattr(shower, "energy", np.nan)),
        core_x=core_x,
        core_y=core_y,
        zenith_deg=float(90.0 - _deg(altitude)),
        azimuth_deg=float(_deg(azimuth)),
        x_max=float(getattr(shower, "x_max", np.nan)),
        first_interaction_height=float(getattr(shower, "h_first_int", np.nan)),
        image_by_tel=image_by_tel,
        image_sum_by_tel=image_sum_by_tel,
        active_tels=active_tels,
        is_led=getattr(event, "is_led", None),
    )


def event_summary(events: Sequence, tel_geoms: Mapping[int, TelescopeGeometry], image_level: str = "auto"):
    """Return simple energy and image-size summary statistics."""

    stats = {
        "total_events": len(events),
        "active_events": 0,
        "min_energy": float("inf"),
        "max_energy": -float("inf"),
        "min_image_sum": float("inf"),
        "max_image_sum": -float("inf"),
        "min_energy_event": -1,
        "max_energy_event": -1,
        "min_image_sum_event": -1,
        "max_image_sum_event": -1,
    }

    for index, event in enumerate(events):
        data = read_event_data(event, tel_geoms, image_level=image_level)
        if len(data.active_tels) == 0:
            continue
        stats["active_events"] += 1
        total_image_sum = float(sum(data.image_sum_by_tel.values()))

        if data.energy < stats["min_energy"]:
            stats["min_energy"] = data.energy
            stats["min_energy_event"] = index
        if data.energy > stats["max_energy"]:
            stats["max_energy"] = data.energy
            stats["max_energy_event"] = index
        if total_image_sum < stats["min_image_sum"]:
            stats["min_image_sum"] = total_image_sum
            stats["min_image_sum_event"] = index
        if total_image_sum > stats["max_image_sum"]:
            stats["max_image_sum"] = total_image_sum
            stats["max_image_sum_event"] = index

    return stats


def find_closest_event(
    events: Sequence,
    tel_geoms: Mapping[int, TelescopeGeometry],
    image_level: str = "auto",
    target_energy: Optional[float] = None,
    target_image_sum: Optional[float] = None,
    target_ntel: Optional[int] = None,
    target_xmax: Optional[float] = None,
) -> Optional[int]:
    """Find the event index closest to requested shower/image properties."""

    targets = [target_energy, target_image_sum, target_ntel, target_xmax]
    if all(target is None for target in targets):
        return None

    best_index = None
    best_distance = float("inf")
    for index, event in enumerate(events):
        data = read_event_data(event, tel_geoms, image_level=image_level)
        if len(data.active_tels) == 0:
            continue

        distance = 0.0
        weights = 0
        if target_energy:
            distance += ((data.energy - target_energy) / target_energy) ** 2
            weights += 1
        if target_image_sum:
            total_image_sum = float(sum(data.image_sum_by_tel.values()))
            distance += ((total_image_sum - target_image_sum) / target_image_sum) ** 2
            weights += 1
        if target_ntel:
            distance += ((len(data.active_tels) - target_ntel) / target_ntel) ** 2
            weights += 1
        if target_xmax:
            distance += ((data.x_max - target_xmax) / target_xmax) ** 2
            weights += 1

        if weights == 0:
            continue
        distance = float(np.sqrt(distance / weights))
        if distance < best_distance:
            best_distance = distance
            best_index = index

    return best_index


class EventVisualizer:
    """High-level LACT/pylast event visualizer."""

    def __init__(
        self,
        source,
        enable_secondary_axes: bool = True,
        outline_pixels: bool = True,
        edge_color=(0, 0, 0, 0.5),
        edge_linewidth: float = 0.2,
    ):
        self.source = source
        self.tel_geoms = _extract_subarray_geometry(source)
        self._verts_cache = {}
        self._extent_cache = {}
        self._transparent_plasma = None
        self.enable_secondary_axes = enable_secondary_axes
        self.outline_pixels = outline_pixels
        self.edge_color = edge_color
        self.edge_linewidth = edge_linewidth

    def summarize_events(self, events: Sequence, image_level: str = "auto"):
        return event_summary(events, self.tel_geoms, image_level=image_level)

    def find_closest_event(self, events: Sequence, image_level: str = "auto", **targets):
        return find_closest_event(events, self.tel_geoms, image_level=image_level, **targets)

    def plot_telescopes(
        self,
        event,
        output_path: Optional[str] = None,
        image_level: str = "auto",
        highlighted_tel_ids: Optional[Iterable[int]] = None,
        core_position: Optional[Sequence[float]] = None,
        include_non_triggered: bool = False,
        show_lhaaso_background: bool = True,
        ed_pos_file: Optional[str] = None,
        md_pos_file: Optional[str] = None,
        show_truth_direction: bool = True,
        show_reco_direction: bool = True,
        reconstructor: str = "HillasReconstructor",
        show: bool = True,
        finish: bool = True,
        external_reconstructions=None,
    ):
        data = read_event_data(event, self.tel_geoms, image_level=image_level)
        tel_ids = sorted(self.tel_geoms)
        east = np.asarray([self.tel_geoms[t].pos_x for t in tel_ids], dtype=float)
        north = np.asarray([self.tel_geoms[t].pos_y for t in tel_ids], dtype=float)
        raw_values = np.asarray([data.image_sum_by_tel[t] for t in tel_ids], dtype=float)
        if highlighted_tel_ids is None:
            highlighted_tel_ids = _triggered_tel_ids(event, source=self.source)
        highlighted_tel_ids = set(int(t) for t in highlighted_tel_ids)
        triggered_mask = np.asarray([t in highlighted_tel_ids for t in tel_ids], dtype=bool)
        values = raw_values if include_non_triggered else np.where(triggered_mask, raw_values, 0.0)

        plt.rcParams.update({
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 13,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.linewidth": 0.8,
        })
        fig, ax = plt.subplots(figsize=(7.6, 7.0))
        span = max(float(np.ptp(east)), float(np.ptp(north)), 1.0)
        pad = 0.18 * span
        marker_size = 86
        background = {}
        if show_lhaaso_background:
            background = draw_lhaaso_background(
                ax,
                ed_pos_file=ed_pos_file,
                md_pos_file=md_pos_file,
                set_limits=False,
                show_legend=False,
            )

        positive = values[values > 0]
        zero_mask = values <= 0.0
        if np.any(zero_mask):
            ax.scatter(
                east[zero_mask],
                north[zero_mask],
                s=marker_size,
                facecolors="none",
                edgecolors="0.25",
                linewidth=0.9,
                zorder=3,
            )
        if positive.size:
            vmin = float(np.min(positive))
            vmax = float(np.max(positive))
            if np.isclose(vmin, vmax):
                pad_value = max(abs(vmax) * 0.05, 1.0)
                vmin = max(0.0, vmax - pad_value)
                vmax = vmax + pad_value
            norm = Normalize(vmin=vmin, vmax=vmax)
            color_mask = values > 0.0
        else:
            norm = Normalize(vmin=0.0, vmax=1.0)
            color_mask = np.zeros_like(values, dtype=bool)
        scatter = ax.scatter(
            east[color_mask],
            north[color_mask],
            s=marker_size,
            c=values[color_mask],
            cmap="inferno",
            norm=norm,
            edgecolor="0.08",
            linewidth=0.35,
            zorder=3,
        )
        if np.any(triggered_mask):
            ax.scatter(
                east[triggered_mask],
                north[triggered_mask],
                s=marker_size * 1.35,
                facecolors="none",
                edgecolors="#d73027",
                linewidth=1.8,
                zorder=6,
            )
        if positive.size > 1:
            cbar = fig.colorbar(scatter, ax=ax, fraction=0.046, pad=0.04)
            cbar.set_label(_total_quantity_label("pe"), fontsize=11)
            cbar.locator = MaxNLocator(nbins=4)
            cbar.formatter = FormatStrFormatter("%.3g")
            cbar.update_ticks()
            cbar.minorticks_off()
            cbar.ax.tick_params(labelsize=9, direction="out", length=3, width=1)

        for tel_id in tel_ids:
            geom = self.tel_geoms[tel_id]
            ax.annotate(
                f"T{tel_id + 1}",
                xy=(geom.pos_x, geom.pos_y),
                xytext=(3.0, 3.0),
                textcoords="offset points",
                ha="left",
                va="bottom",
                fontsize=7.2,
                color="0.12",
            )

        if core_position is None:
            core_x, core_y = data.core_x, data.core_y
        else:
            core_x, core_y = core_position
        if np.all(np.isfinite([core_x, core_y])):
            ax.scatter(
                [core_x],
                [core_y],
                marker="*",
                s=230,
                c="#d73027",
                edgecolor="white",
                linewidth=0.8,
                label="True core",
                zorder=6,
            )
        if show_truth_direction and np.all(np.isfinite([core_x, core_y, data.azimuth_deg])):
            _add_arrival_arrow(
                ax,
                core_x,
                core_y,
                data.azimuth_deg,
                span,
                mode="incoming",
                color="#b2182b",
                label="True direction",
                line_style="-",
            )
        reco = _reco_geometry(event, reconstructor=reconstructor)
        reco_core = _reco_core_xy(reco)
        reco_azimuth_deg = _reco_azimuth_deg(reco)
        if show_reco_direction and reco_core is not None:
            ax.scatter(
                [reco_core[0]],
                [reco_core[1]],
                marker="x",
                s=110,
                c="#2166ac",
                linewidth=2.2,
                label="Reco core",
                zorder=7,
            )
            if reco_azimuth_deg is not None:
                _add_arrival_arrow(
                    ax,
                    reco_core[0],
                    reco_core[1],
                    reco_azimuth_deg,
                    span,
                    mode="incoming",
                    color="#2166ac",
                    label="Reco direction",
                    line_style="--",
                )
        ground_prefix = "Array " if getattr(self.source, "ground_coordinate_frame", None) == "LHAASO_ARRAY_MAP" else ""
        ax.set_xlabel(f"{ground_prefix}East (m)")
        ax.set_ylabel(f"{ground_prefix}North (m)")
        ax.set_title(f"LACT array event_id={_event_label(event)}")
        extra_x = [core_x] if np.isfinite(core_x) else []
        extra_y = [core_y] if np.isfinite(core_y) else []
        if reco_core is not None:
            extra_x.append(reco_core[0])
            extra_y.append(reco_core[1])
        limit_east = np.concatenate([east, np.asarray(extra_x, dtype=float)])
        limit_north = np.concatenate([north, np.asarray(extra_y, dtype=float)])
        if show_lhaaso_background:
            bg_x = []
            bg_y = []
            for key in ("ed", "md"):
                arr = background.get(key)
                if arr is not None and np.asarray(arr).size:
                    bg_x.extend(np.asarray(arr)[:, 0].tolist())
                    bg_y.extend(np.asarray(arr)[:, 1].tolist())
            if bg_x and bg_y:
                limit_east = np.concatenate([limit_east, np.asarray(bg_x, dtype=float)])
                limit_north = np.concatenate([limit_north, np.asarray(bg_y, dtype=float)])
        ax.set_xlim(float(np.min(limit_east)) - pad, float(np.max(limit_east)) + pad)
        ax.set_ylim(float(np.min(limit_north)) - pad, float(np.max(limit_north)) + pad)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, alpha=0.25, linewidth=0.55)
        ax.tick_params(direction="in", top=True, right=True)
        x_min, x_max = ax.get_xlim()
        y_min, y_max = ax.get_ylim()
        axis_span = min(x_max - x_min, y_max - y_min)
        compass_length = 0.075 * axis_span
        compass_x = x_min + 0.070 * (x_max - x_min)
        compass_y = y_min + 0.085 * (y_max - y_min)
        _add_array_compass(ax, compass_x, compass_y, compass_length)
        pointing_azimuth_deg = _event_pointing_azimuth_deg(event, source=self.source)
        if pointing_azimuth_deg is not None:
            pointing_x = x_min + 0.075 * (x_max - x_min)
            pointing_y = y_max - 0.105 * (y_max - y_min)
            _add_telescope_direction_inset(ax, pointing_x, pointing_y, compass_length, pointing_azimuth_deg)
        info = _event_info_text(
            data.event_id,
            core_x,
            core_y,
            data.azimuth_deg,
        )
        if info:
            ax.text(
                0.99,
                0.01,
                info,
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=8.4,
                color="0.12",
                bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="0.55", alpha=0.94),
            )
        if external_reconstructions:
            from .real_data import draw_external_event_cores
            draw_external_event_cores(ax, external_reconstructions, event_id=data.event_id, event=event)
        handles, labels = ax.get_legend_handles_labels()
        if handles and finish:
            by_label = dict(zip(labels, handles))
            ax.legend(by_label.values(), by_label.keys(), loc="upper right", fontsize=8, frameon=True)
        fig.tight_layout()
        if finish:
            self._finish(fig, output_path, show)
        return fig, ax

    def draw_event_sdp_planes(
        self,
        ax,
        event,
        tel_ids: Optional[Iterable[int]] = None,
        core_position: Optional[Sequence[float]] = None,
        color: str = "#2563eb",
        label: str = "SDP plane",
        line_style: str = "-.",
        show_labels: bool = True,
    ) -> Dict[int, Tuple[float, float]]:
        """Draw ground intersections of telescope-core shower-detector planes."""

        data = read_event_data(event, self.tel_geoms, image_level="dl0")
        if core_position is None:
            core_x, core_y = data.core_x, data.core_y
        else:
            core_x, core_y = float(core_position[0]), float(core_position[1])
        if tel_ids is None:
            tel_ids = _triggered_tel_ids(event, source=self.source)
        xlim = ax.get_xlim()
        ylim = ax.get_ylim()
        span = float(np.hypot(xlim[1] - xlim[0], ylim[1] - ylim[0]))
        directions: Dict[int, Tuple[float, float]] = {}
        first_line = True
        for tel_id in sorted(int(t) for t in tel_ids):
            geom = self.tel_geoms.get(tel_id)
            if geom is None:
                continue
            dx = core_x - geom.pos_x
            dy = core_y - geom.pos_y
            norm = float(np.hypot(dx, dy))
            if not np.isfinite(norm) or norm <= 0.0:
                continue
            ux, uy = dx / norm, dy / norm
            directions[tel_id] = (ux, uy)
            ax.plot(
                [geom.pos_x - span * ux, geom.pos_x + span * ux],
                [geom.pos_y - span * uy, geom.pos_y + span * uy],
                color=color,
                linestyle=line_style,
                linewidth=1.35,
                alpha=0.82,
                zorder=5,
                label=label if first_line else None,
            )
            first_line = False
            if show_labels:
                ax.text(
                    geom.pos_x + 0.05 * span * ux,
                    geom.pos_y + 0.05 * span * uy,
                    f"T{tel_id + 1} SDP",
                    color=color,
                    fontsize=7.0,
                    ha="left",
                    va="bottom",
                    zorder=7,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.70, pad=1.5),
                )
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        return directions

    def plot_event_cores(
        self,
        event,
        output_path: Optional[str] = None,
        image_level: str = "auto",
        include_non_triggered: bool = False,
        show_truth_direction: bool = True,
        show_reco_direction: bool = True,
        reconstructor: str = "HillasReconstructor",
        show: bool = True,
        external_reconstructions=None,
    ):
        return self.plot_telescopes(
            event,
            output_path=output_path,
            image_level=image_level,
            include_non_triggered=include_non_triggered,
            show_lhaaso_background=True,
            show_truth_direction=show_truth_direction,
            show_reco_direction=show_reco_direction,
            reconstructor=reconstructor,
            show=show,
            external_reconstructions=external_reconstructions,
        )

    def plot_pe_time_series(
        self,
        event,
        telescope_ids: Optional[Iterable[int]] = None,
        output_path: Optional[str] = None,
        absolute_time: bool = False,
        cumulative: bool = False,
        show_trigger: bool = True,
        show: bool = True,
    ):
        """Plot camera-integrated p.e. versus time for selected telescopes.

        Each curve is the sum over all camera pixels in one R1 waveform time
        bin. By default, triggered telescopes are used; if trigger metadata is
        unavailable, all telescopes with an R1 waveform are shown.
        """

        r1 = getattr(event, "r1", None)
        telescope_waveforms = getattr(r1, "tels", {}) if r1 is not None else {}
        available = sorted(
            int(telescope_id) for telescope_id in telescope_waveforms
        )
        if telescope_ids is None:
            triggered = set(_triggered_tel_ids(event, source=self.source))
            telescope_ids = [
                telescope_id for telescope_id in available
                if telescope_id in triggered
            ] or available
        else:
            telescope_ids = [
                int(telescope_id) for telescope_id in telescope_ids
                if int(telescope_id) in telescope_waveforms
            ]
        if not telescope_ids:
            raise ValueError("no R1 p.e. waveform is available for this event")

        get_waveform_timing = getattr(
            self.source, "get_waveform_timing", None
        )
        trigger_timing = {}
        get_trigger_timing = getattr(self.source, "get_trigger_timing", None)
        if show_trigger and get_trigger_timing is not None:
            trigger_timing = get_trigger_timing(event)

        axis_key = "absolute_time_ns" if absolute_time else "time_centers_ns"
        waveform_metadata = {
            telescope_id: (get_waveform_timing(event, telescope_id)
                           if get_waveform_timing is not None else {})
            for telescope_id in telescope_ids
        }
        has_time_axis = all(
            np.asarray(waveform_metadata[telescope_id].get(axis_key, [])).size
            == np.asarray(telescope_waveforms[telescope_id].waveform).shape[-1]
            and np.all(np.isfinite(waveform_metadata[telescope_id].get(axis_key, [])))
            for telescope_id in telescope_ids
        )
        fig, ax = plt.subplots(figsize=(10.2, 6.2), constrained_layout=True)
        for telescope_id in telescope_ids:
            camera = telescope_waveforms[telescope_id]
            waveform = np.asarray(camera.waveform, dtype=float)
            if waveform.ndim != 2:
                raise ValueError(
                    f"R1 waveform for telescope {telescope_id} must be 2D"
                )
            pe_per_bin = np.sum(waveform, axis=0)
            if cumulative:
                pe_per_bin = np.cumsum(pe_per_bin)

            metadata = waveform_metadata[telescope_id]
            time_axis = np.asarray(metadata.get(axis_key, []), dtype=float)
            if not has_time_axis:
                time_axis = np.arange(pe_per_bin.size, dtype=float)
            line, = ax.plot(
                time_axis,
                pe_per_bin,
                linewidth=1.5,
                label=(
                    f"T{telescope_id + 1} "
                    f"(sum={float(np.sum(waveform)):.1f} p.e.)"
                ),
            )

            timing = trigger_timing.get(telescope_id, {})
            trigger_time = timing.get("trigger_first_time_ns", np.nan)
            if show_trigger and has_time_axis and np.isfinite(trigger_time):
                reference_time = float(
                    metadata.get("reference_time_ns", 0.0)
                )
                if not absolute_time:
                    trigger_time -= reference_time
                ax.axvline(
                    trigger_time,
                    color=line.get_color(),
                    linestyle="--",
                    linewidth=0.9,
                    alpha=0.75,
                    label=f"T{telescope_id + 1} first threshold",
                )
                max_time = timing.get(
                    "trigger_max_multiplicity_time_ns", np.nan
                )
                if np.isfinite(max_time) and not np.isclose(
                    max_time,
                    timing.get("trigger_first_time_ns", np.nan),
                ):
                    if not absolute_time:
                        max_time -= reference_time
                    ax.axvline(
                        max_time,
                        color=line.get_color(),
                        linestyle=":",
                        linewidth=1.1,
                        alpha=0.85,
                        label=f"T{telescope_id + 1} max multiplicity",
                    )

        reference = "absolute arrival time" if absolute_time else "waveform time relative to its configured reference"
        ax.set_xlabel(f"{reference} (ns)" if has_time_axis else "Waveform sample index")
        ax.set_ylabel(
            "Cumulative integrated p.e."
            if cumulative else ("Camera-integrated p.e. per time bin" if has_time_axis else "Camera-integrated p.e. per sample")
        )
        ax.set_title(
            f"LACT p.e. time series event_id={_event_label(event)}"
        )
        ax.grid(True, alpha=0.25)
        ax.tick_params(direction="in", top=True, right=True)
        ax.legend(fontsize=8, ncols=2)
        self._finish(fig, output_path, show)
        return fig, ax

    def plot_trigger_timing(
        self,
        event,
        output_path: Optional[str] = None,
        image_level: str = "auto",
        show_lhaaso_background: bool = True,
        annotate: bool = True,
        time_field: str = "trigger",
        wavefront_speed_m_per_ns: float = 0.29974,
        show: bool = True,
    ):
        """Plot raw and position-corrected selected-camera delays.

        ``trigger`` uses the LACT_sim trigger list and trigger time. ``peak``
        and ``first`` use the current pyLAST trigger list with the camera peak
        or first-photoelectron time. All array positions remain visible, while
        only selected telescopes are colored and annotated. The color scale
        encodes integrated p.e. and the position correction is recomputed from
        event truth and telescope geometry.
        """

        time_field = str(time_field).strip().lower()
        aliases = {
            "trigger": ("trigger_first_time_ns", "trigger"),
            "peak": ("time_peak_ns", "peak"),
            "first": ("time_first_ns", "first"),
        }
        if time_field not in aliases:
            raise ValueError("time_field must be trigger, peak, or first")
        value_key, timing_label = aliases[time_field]
        getter_name = (
            "get_trigger_timing"
            if time_field == "trigger" else "get_observation_timing"
        )
        get_timing = getattr(self.source, getter_name, None)
        if get_timing is None:
            raise ValueError(
                f"{time_field} timing plots require a LACT ROOT event source"
            )
        timing = get_timing(event)
        if time_field == "trigger":
            selected_tel_ids = set(timing)
        else:
            simulation = getattr(event, "simulation", None)
            current_triggered = getattr(simulation, "triggered_tels", None)
            selected_tel_ids = (
                set(int(telescope_id) for telescope_id in current_triggered)
                if current_triggered is not None else set()
            )
            if not selected_tel_ids:
                selected_tel_ids = set(
                    int(telescope_id) for telescope_id in
                    _triggered_tel_ids(event, source=self.source)
                )
        selected_tel_ids = {
            telescope_id for telescope_id in selected_tel_ids
            if telescope_id in self.tel_geoms
        }
        missing_timing = sorted(
            telescope_id for telescope_id in selected_tel_ids
            if telescope_id not in timing
            or not np.isfinite(timing[telescope_id].get(value_key, np.nan))
        )
        if missing_timing:
            display_ids = ", ".join(
                f"T{telescope_id + 1}" for telescope_id in missing_timing
            )
            raise ValueError(
                f"selected telescopes lack finite {time_field} timing: "
                f"{display_ids}; regenerate the LACT ROOT file with "
                "waveform.time_reference=image_first"
            )
        tel_ids = sorted(selected_tel_ids)
        if not tel_ids:
            raise ValueError(
                f"no {time_field} timing is available for the selected telescopes"
            )

        first_times = np.asarray(
            [
                timing[telescope_id].get(value_key, np.nan)
                for telescope_id in tel_ids
            ],
            dtype=float,
        )
        if not np.all(np.isfinite(first_times)):
            raise ValueError(f"selected LACT {time_field} times must be finite")

        first_relative = first_times - float(np.min(first_times))
        first_span = float(np.ptp(first_times))

        data = read_event_data(event, self.tel_geoms, image_level=image_level)
        if (not np.isfinite(wavefront_speed_m_per_ns) or
                wavefront_speed_m_per_ns <= 0.0):
            raise ValueError("wavefront_speed_m_per_ns must be finite and > 0")
        pe = np.asarray(
            [max(0.0, data.image_sum_by_tel.get(telescope_id, 0.0))
             for telescope_id in tel_ids],
            dtype=float,
        )
        marker_sizes = 86.0
        east = np.asarray(
            [self.tel_geoms[telescope_id].pos_x for telescope_id in tel_ids],
            dtype=float,
        )
        north = np.asarray(
            [self.tel_geoms[telescope_id].pos_y for telescope_id in tel_ids],
            dtype=float,
        )
        up = np.zeros(len(tel_ids), dtype=float)
        subarray = getattr(self.source, "subarray", None)
        tel_positions = getattr(subarray, "tel_positions", {})
        for index, telescope_id in enumerate(tel_ids):
            try:
                value = tel_positions[telescope_id][2]
                if hasattr(value, "to_value"):
                    value = value.to_value("m")
                up[index] = float(value)
            except (KeyError, IndexError, TypeError, ValueError):
                up[index] = 0.0

        altitude_rad = np.deg2rad(90.0 - data.zenith_deg)
        azimuth_rad = np.deg2rad(data.azimuth_deg)
        source_enu = np.asarray(
            [
                np.cos(altitude_rad) * np.sin(azimuth_rad),
                np.cos(altitude_rad) * np.cos(azimuth_rad),
                np.sin(altitude_rad),
            ],
            dtype=float,
        )
        positions_enu = np.column_stack([east, north, up])
        # A telescope displaced toward the source is reached earlier than the
        # array origin, hence the minus sign. The absolute zero is arbitrary;
        # only differences between telescopes are observable.
        position_times = -(positions_enu @ source_enu) / wavefront_speed_m_per_ns
        position_relative = position_times - float(np.min(position_times))
        corrected_times = first_times - position_times
        corrected_relative = corrected_times - float(np.min(corrected_times))
        corrected_span = float(np.ptp(corrected_times))
        all_tel_ids = sorted(self.tel_geoms)
        all_east = np.asarray(
            [self.tel_geoms[telescope_id].pos_x for telescope_id in all_tel_ids],
            dtype=float,
        )
        all_north = np.asarray(
            [self.tel_geoms[telescope_id].pos_y for telescope_id in all_tel_ids],
            dtype=float,
        )
        array_span = max(
            float(np.ptp(all_east)), float(np.ptp(all_north)), 1.0
        )
        array_pad = 0.18 * array_span

        label_positions = {}
        east_midpoint = float(np.median(east))
        label_groups = [
            (
                [index for index, value in enumerate(east)
                 if value <= east_midpoint],
                float(np.min(all_east)) + 0.035 * array_span,
                "left",
            ),
            (
                [index for index, value in enumerate(east)
                 if value > east_midpoint],
                float(np.max(all_east)) - 0.035 * array_span,
                "right",
            ),
        ]
        label_y_top = float(np.max(all_north)) - 0.07 * array_span
        label_y_bottom = float(np.min(all_north)) + 0.07 * array_span
        for indices, label_x, horizontal_alignment in label_groups:
            ordered = sorted(indices, key=lambda index: north[index], reverse=True)
            label_y = np.linspace(label_y_top, label_y_bottom, max(len(ordered), 1))
            for slot, index in enumerate(ordered):
                label_positions[index] = (
                    label_x, float(label_y[slot]), horizontal_alignment
                )

        panels = [first_relative]
        fig, axes = plt.subplots(
            1, len(panels),
            figsize=(7.2 * len(panels), 7.0),
            sharex=True, sharey=True,
            constrained_layout=True,
        )
        axes = np.atleast_1d(axes)
        scatters = []
        for ax, relative_times in zip(axes, panels):
            background = {}
            if show_lhaaso_background:
                background = draw_lhaaso_background(
                    ax, set_limits=False, show_legend=False
                )
            ax.scatter(
                all_east, all_north, s=42, facecolors="none",
                edgecolors="0.55", linewidth=0.7, zorder=2,
            )
            positive_pe = pe[pe > 0.0]
            if positive_pe.size:
                pe_min = float(np.min(positive_pe))
                pe_max = float(np.max(positive_pe))
                if np.isclose(pe_min, pe_max):
                    pe_pad = max(abs(pe_max) * 0.05, 1.0)
                    pe_min = max(0.0, pe_max - pe_pad)
                    pe_max += pe_pad
                panel_norm = Normalize(vmin=pe_min, vmax=pe_max)
            else:
                panel_norm = Normalize(vmin=0.0, vmax=1.0)
            scatter = ax.scatter(
                east, north, s=marker_sizes, c=pe,
                cmap="inferno", norm=panel_norm, edgecolor="0.08",
                linewidth=0.35, zorder=4,
            )
            ax.scatter(
                east, north, s=marker_sizes * 1.35, facecolors="none",
                edgecolors="#d73027", linewidth=1.8, zorder=6,
            )
            scatters.append(scatter)
            if annotate:
                triggered_ids = set(tel_ids)
                for telescope_id in all_tel_ids:
                    if telescope_id in triggered_ids:
                        continue
                    geom = self.tel_geoms[telescope_id]
                    ax.annotate(
                        f"T{telescope_id + 1}",
                        xy=(geom.pos_x, geom.pos_y),
                        xytext=(3.0, 3.0),
                        textcoords="offset points",
                        ha="left", va="bottom", fontsize=5.7,
                        color="0.38", zorder=3,
                    )
            ax.scatter(
                [data.core_x], [data.core_y], marker="*", s=230,
                c="#d73027", edgecolor="white", linewidth=0.8,
                label="True core", zorder=6,
            )
            if data.azimuth_deg is not None:
                _add_arrival_arrow(
                    ax, data.core_x, data.core_y, data.azimuth_deg, array_span,
                    mode="incoming", color="#b2182b", label="Arrival direction",
                    line_style="-",
                )
            if annotate:
                for index, telescope_id in enumerate(tel_ids):
                    label = (
                        f"T{telescope_id + 1}\n"
                        f"{pe[index]:.0f} pe\n"
                        f"{timing_label} Δt {relative_times[index]:.1f} ns\n"
                        f"pos Δt {position_relative[index]:.1f} ns\n"
                        f"corr Δt {corrected_relative[index]:.1f} ns"
                    )
                    label_x, label_y, horizontal_alignment = label_positions[index]
                    ax.annotate(
                        label,
                        xy=(east[index], north[index]),
                        xytext=(label_x, label_y), textcoords="data",
                        ha=horizontal_alignment, va="center",
                        fontsize=6.2, color="0.10",
                        bbox=dict(
                            boxstyle="round,pad=0.18", facecolor="white",
                            edgecolor="none", alpha=0.76,
                        ),
                        arrowprops=dict(
                            arrowstyle="-", color="0.30", linewidth=0.55,
                            alpha=0.75,
                        ),
                        zorder=7,
                    )
            limit_east = np.concatenate([
                all_east, np.asarray([data.core_x], dtype=float)
            ])
            limit_north = np.concatenate([
                all_north, np.asarray([data.core_y], dtype=float)
            ])
            if show_lhaaso_background:
                bg_east = []
                bg_north = []
                for key in ("ed", "md"):
                    positions = background.get(key)
                    if positions is not None and np.asarray(positions).size:
                        bg_east.extend(np.asarray(positions)[:, 0].tolist())
                        bg_north.extend(np.asarray(positions)[:, 1].tolist())
                if bg_east and bg_north:
                    limit_east = np.concatenate([
                        limit_east, np.asarray(bg_east, dtype=float)
                    ])
                    limit_north = np.concatenate([
                        limit_north, np.asarray(bg_north, dtype=float)
                    ])
            ax.set_xlim(
                float(np.min(limit_east)) - array_pad,
                float(np.max(limit_east)) + array_pad,
            )
            ax.set_ylim(
                float(np.min(limit_north)) - array_pad,
                float(np.max(limit_north)) + array_pad,
            )
            ax.set_title(
                f"LACT {timing_label} timing event_id={_event_label(event)} | "
                f"raw {first_span:.1f} ns → corrected {corrected_span:.1f} ns"
            )
            ax.set_xlabel("East (m)")
            ax.grid(True, alpha=0.22, linewidth=0.55)
            ax.tick_params(direction="in", top=True, right=True)
            ax.set_aspect("equal", adjustable="box")
        axes[0].set_ylabel("North (m)")
        x_min, x_max = axes[0].get_xlim()
        y_min, y_max = axes[0].get_ylim()
        compass_length = 0.075 * min(x_max - x_min, y_max - y_min)
        _add_array_compass(
            axes[0],
            x_min + 0.070 * (x_max - x_min),
            y_min + 0.085 * (y_max - y_min),
            compass_length,
        )
        handles, labels = axes[0].get_legend_handles_labels()
        if handles:
            axes[0].legend(handles, labels, loc="upper right", fontsize=8)
        for ax, scatter in zip(axes, scatters):
            colorbar = fig.colorbar(
                scatter, ax=ax, fraction=0.042, pad=0.025,
            )
            colorbar.set_label(_total_quantity_label("pe"))
            colorbar.locator = MaxNLocator(nbins=4)
            colorbar.formatter = FormatStrFormatter("%.3g")
            colorbar.update_ticks()
        self._finish(fig, output_path, show)
        return fig, axes

    def plot_event_sdp_planes(
        self,
        event,
        output_path: Optional[str] = None,
        image_level: str = "auto",
        include_non_triggered: bool = False,
        show_reco: bool = True,
        reconstructor: str = "HillasReconstructor",
        show: bool = True,
    ):
        fig, ax = self.plot_telescopes(
            event,
            output_path=None,
            image_level=image_level,
            include_non_triggered=include_non_triggered,
            show_lhaaso_background=True,
            show_truth_direction=True,
            show_reco_direction=show_reco,
            reconstructor=reconstructor,
            show=False,
            finish=False,
        )
        data = read_event_data(event, self.tel_geoms, image_level=image_level)
        self.draw_event_sdp_planes(
            ax,
            event,
            tel_ids=_triggered_tel_ids(event, source=self.source),
            core_position=(data.core_x, data.core_y),
            color="#6a51a3",
            label="Truth SDP",
            line_style="-.",
            show_labels=True,
        )
        if show_reco:
            reco = _reco_geometry(event, reconstructor=reconstructor)
            reco_core = _reco_core_xy(reco)
            if reco_core is not None:
                self.draw_event_sdp_planes(
                    ax,
                    event,
                    tel_ids=_triggered_tel_ids(event, source=self.source),
                    core_position=reco_core,
                    color="#2166ac",
                    label="Reco SDP",
                    line_style="--",
                    show_labels=False,
                )
        ax.set_title(f"LACT SDP planes event_id={_event_label(event)}")
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(handles, labels, loc="upper right", fontsize=8, frameon=True)
        fig.tight_layout()
        self._finish(fig, output_path, show)
        return fig, ax

    def plot_event_sdp_planes_3d(
        self,
        event,
        output_path: Optional[str] = None,
        image_level: str = "auto",
        include_non_triggered: bool = False,
        z_max: float = 1200.0,
        show_reco: bool = True,
        reconstructor: str = "HillasReconstructor",
        show: bool = True,
    ):
        """Draw a 3D SDP diagnostic using telescope positions and shower axis.

        The truth plane for each telescope is defined by the telescope ground
        position and the true shower axis through the true core. When a valid
        DL2 geometry reconstruction is present, reconstructed SDP planes,
        reconstructed core, and reconstructed axis are overlaid for comparison.
        """

        data = read_event_data(event, self.tel_geoms, image_level=image_level)
        hillas = self._get_hillas_parameters(event, image_level=image_level)
        tel_ids = _selected_image_tel_ids(
            event,
            data,
            hillas,
            image_level,
            include_non_triggered,
            only_hillas_tels=False,
            source=self.source,
        )

        shower = _shower(event)
        core = np.array([data.core_x, data.core_y, 0.0], dtype=float)
        truth_axis = (_enu_from_az_zd(float(shower.az), np.pi / 2 - float(shower.alt))
                      if shower is not None else np.full(3, np.nan))
        has_truth = np.all(np.isfinite([*core, *truth_axis]))
        if truth_axis[2] < 0:
            truth_axis = -truth_axis
        if abs(truth_axis[2]) < 1.0e-6:
            truth_axis[2] = 1.0e-6
        axis_top = core + truth_axis * (z_max / truth_axis[2])

        fig = plt.figure(figsize=(11, 8))
        ax = fig.add_subplot(111, projection="3d")

        all_x = [core[0], axis_top[0]] if has_truth else [g.pos_x for g in self.tel_geoms.values()]
        all_y = [core[1], axis_top[1]] if has_truth else [g.pos_y for g in self.tel_geoms.values()]
        colors = plt.cm.tab20(np.linspace(0, 1, max(len(tel_ids), 1)))
        plane_half_width = max(80.0, 0.12 * max(1.0, np.ptp([g.pos_x for g in self.tel_geoms.values()])))
        offset_samples = np.linspace(-plane_half_width, plane_half_width, 2)
        if not tel_ids:
            ax.text2D(
                0.02,
                0.96,
                "No triggered telescopes found for this event.",
                transform=ax.transAxes,
                fontsize=10,
                color="#7f1d1d",
            )

        def draw_plane_family(axis, base_core, line_color, surface_color, line_style, alpha, label_prefix):
            family_any = False
            axis_samples_local = np.linspace(0.0, z_max / axis[2], 2)
            for index, tel_id in enumerate(tel_ids):
                geom = self.tel_geoms.get(int(tel_id))
                if geom is None:
                    continue
                tel_ground = np.array([geom.pos_x, geom.pos_y, 0.0], dtype=float)
                ground_vec = tel_ground - base_core
                ground_norm = float(np.linalg.norm(ground_vec[:2]))
                if ground_norm <= 0 or not np.isfinite(ground_norm):
                    continue
                u = ground_vec / ground_norm
                line_ground = np.vstack(
                    [base_core - u * plane_half_width * 1.6, tel_ground + u * plane_half_width * 1.6]
                )
                color = colors[index] if surface_color is None else surface_color
                ax.plot(
                    line_ground[:, 0],
                    line_ground[:, 1],
                    np.zeros(line_ground.shape[0]),
                    color=line_color if line_color is not None else color,
                    linestyle=line_style,
                    linewidth=1.2,
                    alpha=0.95,
                    label=label_prefix if not family_any else None,
                )
                aa, bb = np.meshgrid(offset_samples, axis_samples_local)
                surf = base_core[None, None, :] + aa[..., None] * u[None, None, :] + bb[..., None] * axis[None, None, :]
                ax.plot_surface(
                    surf[..., 0],
                    surf[..., 1],
                    surf[..., 2],
                    color=color,
                    alpha=alpha,
                    linewidth=0,
                    shade=False,
                )
                all_x.extend([line_ground[0, 0], line_ground[1, 0], surf[..., 0].min(), surf[..., 0].max()])
                all_y.extend([line_ground[0, 1], line_ground[1, 1], surf[..., 1].min(), surf[..., 1].max()])
                family_any = True

        for index, tel_id in enumerate(tel_ids):
            geom = self.tel_geoms.get(int(tel_id))
            if geom is None:
                continue
            tel_ground = np.array([geom.pos_x, geom.pos_y, 0.0], dtype=float)
            color = colors[index]
            ax.scatter([geom.pos_x], [geom.pos_y], [0.0], color=color, s=45, edgecolor="black", linewidth=0.4)
            ax.text(geom.pos_x, geom.pos_y, 0.0, f"T{int(tel_id) + 1}", fontsize=8, color=color)
            all_x.append(geom.pos_x)
            all_y.append(geom.pos_y)

        if has_truth:
            draw_plane_family(
                truth_axis, core, line_color=None, surface_color=None,
                line_style="-", alpha=0.13, label_prefix="True SDP planes",
            )
            ax.scatter([core[0]], [core[1]], [0.0], marker="*", s=180, color="#b2182b", label="True core")
            ax.plot(
                [core[0], axis_top[0]], [core[1], axis_top[1]], [core[2], axis_top[2]],
                color="#b2182b", linewidth=2.4, label="True shower axis / SDP intersection",
            )

        if show_reco:
            geometry = getattr(getattr(event, "dl2", None), "geometry", {}) or {}
            reco = geometry.get(reconstructor)
            if reco is not None and bool(getattr(reco, "is_valid", False)):
                reco_alt = float(getattr(reco, "alt", np.nan))
                reco_az = float(getattr(reco, "az", np.nan))
                if np.isfinite(reco_alt) and np.isfinite(reco_az) and (_reco_core_xy(reco) is not None or has_truth):
                    reco_core_xy = _reco_core_xy(reco)
                    if reco_core_xy is None:
                        reco_core_xy = (core[0], core[1])
                    reco_core = np.array([reco_core_xy[0], reco_core_xy[1], 0.0], dtype=float)
                    reco_axis = _enu_from_az_zd(reco_az, np.pi / 2 - reco_alt)
                    if reco_axis[2] < 0:
                        reco_axis = -reco_axis
                    if abs(reco_axis[2]) >= 1.0e-6:
                        reco_top = reco_core + reco_axis * (z_max / reco_axis[2])
                        ax.scatter(
                            [reco_core[0]],
                            [reco_core[1]],
                            [0.0],
                            marker="x",
                            s=90,
                            color="#2166ac",
                            label="Reco core",
                        )
                        ax.plot(
                            [reco_core[0], reco_top[0]],
                            [reco_core[1], reco_top[1]],
                            [reco_core[2], reco_top[2]],
                            color="#2166ac",
                            linewidth=2.0,
                            linestyle="--",
                            label=f"{reconstructor} axis",
                        )
                        draw_plane_family(
                            reco_axis,
                            reco_core,
                            line_color="#2166ac",
                            surface_color="#2166ac",
                            line_style="--",
                            alpha=0.075,
                            label_prefix=f"{reconstructor} SDP planes",
                        )
                        all_x.extend([reco_core[0], reco_top[0]])
                        all_y.extend([reco_core[1], reco_top[1]])

        ax.set_xlabel("East (m)")
        ax.set_ylabel("North (m)")
        ax.set_zlabel("Height (m)")
        ax.set_title(f"3D SDP planes event_id={_event_label(event)}")
        ax.set_zlim(0.0, z_max)
        x_mid = 0.5 * (float(np.min(all_x)) + float(np.max(all_x)))
        y_mid = 0.5 * (float(np.min(all_y)) + float(np.max(all_y)))
        xy_span = max(float(np.ptp(all_x)), float(np.ptp(all_y)), 1.0)
        pad = 0.08 * xy_span
        ax.set_xlim(x_mid - xy_span / 2 - pad, x_mid + xy_span / 2 + pad)
        ax.set_ylim(y_mid - xy_span / 2 - pad, y_mid + xy_span / 2 + pad)
        ax.view_init(elev=24, azim=-58)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="upper left", fontsize=8)
        fig.tight_layout()
        self._finish(fig, output_path, show)
        return fig, ax

    def plot_event_sdp_planes_3d_interactive(
        self,
        event,
        output_html: Optional[str] = None,
        image_level: str = "auto",
        include_non_triggered: bool = False,
        z_max: float = 1200.0,
        show_reco: bool = True,
        reconstructor: str = "HillasReconstructor",
    ):
        """Draw an interactive 3D SDP diagnostic with Plotly.

        This is intended for notebooks and HTML reports. It uses the same event
        information as :meth:`plot_event_sdp_planes_3d`, but keeps each axis,
        telescope, ground intersection, and SDP plane as a separately hoverable
        object so the event geometry can be inspected by rotating the view.
        """

        try:
            import plotly.graph_objects as go
        except ImportError as exc:
            raise ImportError("plot_event_sdp_planes_3d_interactive requires plotly") from exc

        data = read_event_data(event, self.tel_geoms, image_level=image_level)
        hillas = self._get_hillas_parameters(event, image_level=image_level)
        tel_ids = _selected_image_tel_ids(
            event,
            data,
            hillas,
            image_level,
            include_non_triggered,
            only_hillas_tels=False,
            source=self.source,
        )

        shower = _shower(event)
        true_core = np.array([data.core_x, data.core_y, 0.0], dtype=float)
        true_axis = (_enu_from_az_zd(float(shower.az), np.pi / 2 - float(shower.alt))
                     if shower is not None else np.full(3, np.nan))
        has_truth = np.all(np.isfinite([*true_core, *true_axis]))
        if true_axis[2] < 0:
            true_axis = -true_axis
        if abs(true_axis[2]) < 1.0e-6:
            true_axis[2] = 1.0e-6
        true_top = true_core + true_axis * (z_max / true_axis[2])

        all_x = [true_core[0], true_top[0]] if has_truth else []
        all_y = [true_core[1], true_top[1]] if has_truth else []
        traces = []
        palette = [mcolors.to_hex(c) for c in plt.cm.tab20(np.linspace(0, 1, max(len(tel_ids), 1)))]
        plane_half_width = max(100.0, 0.16 * max(1.0, np.ptp([g.pos_x for g in self.tel_geoms.values()])))
        axis_samples = np.linspace(0.0, 1.0, 2)
        offset_samples = np.linspace(-plane_half_width, plane_half_width, 2)

        all_tel_x = [geom.pos_x for geom in self.tel_geoms.values()]
        all_tel_y = [geom.pos_y for geom in self.tel_geoms.values()]
        all_tel_names = [f"T{tel_id + 1}" for tel_id in self.tel_geoms]
        all_x.extend(all_tel_x)
        all_y.extend(all_tel_y)
        traces.append(
            go.Scatter3d(
                x=all_tel_x,
                y=all_tel_y,
                z=[0.0] * len(all_tel_x),
                mode="markers",
                name="All telescopes",
                text=all_tel_names,
                hovertemplate="%{text}<br>East=%{x:.1f} m<br>North=%{y:.1f} m<extra></extra>",
                marker=dict(size=3, color="rgba(120,120,120,0.45)"),
                showlegend=True,
            )
        )

        active_x, active_y, active_text, active_color = [], [], [], []
        for index, tel_id in enumerate(tel_ids):
            geom = self.tel_geoms.get(int(tel_id))
            if geom is None:
                continue
            active_x.append(geom.pos_x)
            active_y.append(geom.pos_y)
            active_text.append(f"T{int(tel_id) + 1}")
            active_color.append(palette[index % len(palette)])
            all_x.append(geom.pos_x)
            all_y.append(geom.pos_y)
        if active_x:
            traces.append(
                go.Scatter3d(
                    x=active_x,
                    y=active_y,
                    z=[0.0] * len(active_x),
                    mode="markers+text",
                    name="Triggered telescopes",
                    text=active_text,
                    textposition="top center",
                    hovertemplate="%{text}<br>East=%{x:.1f} m<br>North=%{y:.1f} m<extra></extra>",
                    marker=dict(size=7, color=active_color, line=dict(color="black", width=1.2)),
                )
            )

        def add_axis(core, top, color, name, dash="solid"):
            traces.append(
                go.Scatter3d(
                    x=[core[0], top[0]],
                    y=[core[1], top[1]],
                    z=[core[2], top[2]],
                    mode="lines",
                    name=name,
                    line=dict(color=color, width=8, dash=dash),
                    hovertemplate=f"{name}<br>East=%{{x:.1f}} m<br>North=%{{y:.1f}} m<br>Height=%{{z:.1f}} m<extra></extra>",
                )
            )

        def add_core(core, color, symbol, name, size):
            traces.append(
                go.Scatter3d(
                    x=[core[0]],
                    y=[core[1]],
                    z=[0.0],
                    mode="markers",
                    name=name,
                    marker=dict(size=size, color=color, symbol=symbol, line=dict(color="black", width=1.0)),
                    hovertemplate=f"{name}<br>East=%{{x:.1f}} m<br>North=%{{y:.1f}} m<extra></extra>",
                )
            )

        def add_plane_family(axis, core, colors, surface_opacity, line_dash, legend_prefix, group_prefix):
            family_added = False
            scale = z_max / axis[2]
            for index, tel_id in enumerate(tel_ids):
                geom = self.tel_geoms.get(int(tel_id))
                if geom is None:
                    continue
                tel_ground = np.array([geom.pos_x, geom.pos_y, 0.0], dtype=float)
                ground_vec = tel_ground - core
                ground_norm = float(np.linalg.norm(ground_vec[:2]))
                if ground_norm <= 0 or not np.isfinite(ground_norm):
                    continue
                u = ground_vec / ground_norm
                color = colors[index % len(colors)] if isinstance(colors, list) else colors
                aa, bb = np.meshgrid(offset_samples, axis_samples * scale)
                surf = core[None, None, :] + aa[..., None] * u[None, None, :] + bb[..., None] * axis[None, None, :]
                traces.append(
                    go.Surface(
                        x=surf[..., 0].tolist(),
                        y=surf[..., 1].tolist(),
                        z=surf[..., 2].tolist(),
                        name=f"{legend_prefix} T{int(tel_id) + 1}",
                        legendgroup=group_prefix,
                        showscale=False,
                        showlegend=not family_added,
                        opacity=surface_opacity,
                        colorscale=[[0.0, color], [1.0, color]],
                        hovertemplate=(
                            f"{legend_prefix} T{int(tel_id) + 1}<br>"
                            "East=%{x:.1f} m<br>North=%{y:.1f} m<br>Height=%{z:.1f} m<extra></extra>"
                        ),
                    )
                )
                line_a = core - u * plane_half_width * 1.8
                line_b = tel_ground + u * plane_half_width * 1.8
                traces.append(
                    go.Scatter3d(
                        x=[line_a[0], line_b[0]],
                        y=[line_a[1], line_b[1]],
                        z=[0.0, 0.0],
                        mode="lines",
                        name=f"{legend_prefix} ground lines",
                        legendgroup=group_prefix,
                        showlegend=False,
                        line=dict(color=color, width=4, dash=line_dash),
                        hovertemplate=f"{legend_prefix} T{int(tel_id) + 1} ground line<extra></extra>",
                    )
                )
                all_x.extend([line_a[0], line_b[0], float(np.min(surf[..., 0])), float(np.max(surf[..., 0]))])
                all_y.extend([line_a[1], line_b[1], float(np.min(surf[..., 1])), float(np.max(surf[..., 1]))])
                family_added = True

        if tel_ids and has_truth:
            add_plane_family(
                true_axis,
                true_core,
                palette,
                surface_opacity=0.18,
                line_dash="solid",
                legend_prefix="Truth SDP",
                group_prefix="truth_sdp",
            )
        if has_truth:
            add_core(true_core, "#b2182b", "diamond", "True core", 8)
            add_axis(true_core, true_top, "#b2182b", "True shower axis", dash="solid")

        if show_reco:
            geometry = getattr(getattr(event, "dl2", None), "geometry", {}) or {}
            reco = geometry.get(reconstructor)
            if reco is not None and bool(getattr(reco, "is_valid", False)):
                reco_alt = float(getattr(reco, "alt", np.nan))
                reco_az = float(getattr(reco, "az", np.nan))
                if np.isfinite(reco_alt) and np.isfinite(reco_az) and (_reco_core_xy(reco) is not None or has_truth):
                    reco_core_xy = _reco_core_xy(reco)
                    if reco_core_xy is None:
                        reco_core_xy = (true_core[0], true_core[1])
                    reco_core = np.array([reco_core_xy[0], reco_core_xy[1], 0.0], dtype=float)
                    reco_axis = _enu_from_az_zd(reco_az, np.pi / 2 - reco_alt)
                    if reco_axis[2] < 0:
                        reco_axis = -reco_axis
                    if abs(reco_axis[2]) >= 1.0e-6:
                        reco_top = reco_core + reco_axis * (z_max / reco_axis[2])
                        add_plane_family(
                            reco_axis,
                            reco_core,
                            "#2166ac",
                            surface_opacity=0.10,
                            line_dash="dash",
                            legend_prefix=f"{reconstructor} SDP",
                            group_prefix="reco_sdp",
                        )
                        add_core(reco_core, "#2166ac", "x", "Reco core", 8)
                        add_axis(reco_core, reco_top, "#2166ac", f"{reconstructor} axis", dash="dash")
                        all_x.extend([reco_core[0], reco_top[0]])
                        all_y.extend([reco_core[1], reco_top[1]])

        xy_span = max(float(np.ptp(all_x)), float(np.ptp(all_y)), 1.0)
        x_mid = 0.5 * (float(np.min(all_x)) + float(np.max(all_x)))
        y_mid = 0.5 * (float(np.min(all_y)) + float(np.max(all_y)))
        pad = 0.10 * xy_span
        fig = go.Figure(data=traces)
        fig.update_layout(
            title=f"3D SDP geometry event_id={_event_label(event)}",
            template="plotly_white",
            width=1000,
            height=760,
            legend=dict(x=0.02, y=0.98, bgcolor="rgba(255,255,255,0.72)"),
            margin=dict(l=0, r=0, t=50, b=0),
            scene=dict(
                xaxis=dict(title="East (m)", range=[x_mid - xy_span / 2 - pad, x_mid + xy_span / 2 + pad]),
                yaxis=dict(title="North (m)", range=[y_mid - xy_span / 2 - pad, y_mid + xy_span / 2 + pad]),
                zaxis=dict(title="Height (m)", range=[0.0, z_max]),
                aspectmode="data",
                camera=dict(eye=dict(x=1.55, y=-1.85, z=1.15), up=dict(x=0, y=0, z=1)),
            ),
            annotations=[
                dict(
                    text="No triggered telescopes found; only array layout and shower axis are shown.",
                    showarrow=False,
                    x=0.02,
                    y=0.02,
                    xref="paper",
                    yref="paper",
                    font=dict(color="#7f1d1d", size=12),
                    bgcolor="rgba(255,255,255,0.82)",
                    bordercolor="#fecaca",
                )
            ]
            if not tel_ids
            else [],
        )
        if output_html:
            fig.write_html(output_html, include_plotlyjs="cdn", full_html=True)
        return fig

    def plot_event(
        self,
        event,
        output_path: Optional[str] = None,
        image_level: str = "auto",
        show_hillas: bool = False,
        only_hillas_tels: bool = False,
        include_non_triggered: bool = False,
        show_ideal_position: bool = False,
        show_truth_sdp: bool = False,
        show_reco_position: bool = False,
        show_reco_sdp: bool = False,
        reconstructor: str = "HillasReconstructor",
        show: bool = True,
        external_reconstructions=None,
    ):
        data = read_event_data(event, self.tel_geoms, image_level=image_level)
        hillas = self._get_hillas_parameters(event, image_level=image_level)

        tel_ids = _selected_image_tel_ids(
            event,
            data,
            hillas,
            image_level,
            include_non_triggered,
            only_hillas_tels,
            source=self.source,
        )
        if not tel_ids:
            return None, None

        cols = max(1, int(np.sqrt(len(tel_ids) + 1)))
        rows = int(np.ceil((len(tel_ids) + 1) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(6 * cols + 2, 6 * rows))
        axes = np.asarray(axes).reshape(-1)

        axes[0].axis("off")
        axes[0].text(
            0.05,
            0.5,
            self._event_text(data, len(tel_ids), ground_counts=_event_ground_counts(event, source=self.source)),
            fontsize=22,
            fontweight="bold",
            ha="left",
            va="center",
            transform=axes[0].transAxes,
            linespacing=1.3,
        )

        for index, tel_id in enumerate(tel_ids, start=1):
            image = data.image_by_tel[tel_id]
            norm, cmap = self._image_norm(image)
            self._draw_camera_image(axes[index], self.tel_geoms[tel_id], image, norm, cmap)
            axes[index].text(
                0.05,
                0.96,
                f"Telescope {tel_id + 1}",
                transform=axes[index].transAxes,
                fontsize=11,
                color="black",
                va="top",
                ha="left",
                bbox=dict(facecolor="white", alpha=0.7, edgecolor="none"),
            )
            if show_hillas and tel_id in hillas:
                self._draw_hillas_ellipse(axes[index], hillas[tel_id])
            if show_ideal_position:
                self._draw_ideal_position(axes[index], event)
            if show_truth_sdp:
                self._draw_truth_sdp_line(axes[index], event, tel_id)
            if show_reco_position:
                self._draw_reco_position(axes[index], event, reconstructor=reconstructor)
            if show_reco_sdp:
                self._draw_reco_sdp_line(axes[index], event, tel_id, reconstructor=reconstructor)
            if external_reconstructions:
                from .real_data import draw_external_camera_overlays
                draw_external_camera_overlays(self, axes[index], event, tel_id, external_reconstructions)
            _camera_legend(axes[index])

        for ax in axes[len(tel_ids) + 1 :]:
            ax.axis("off")

        fig.tight_layout(pad=1.0)
        self._finish(fig, output_path, show)
        return fig, axes

    def plot_time_images(
        self, event, *, tel_id=None, quantity="peak_time", show_charge=False,
        cleaned=False, output_path=None, show=True,
    ):
        """Plot pixel timing, optionally alongside charge, using native ROOT tel_id keys.

        With no tel_id, show all readouts with valid times on a common time scale.
        Missing times stay masked. Zero and negative times are valid samples.
        """
        labels = {"peak_time": "Peak time [ns]", "mean_time": "Mean time [ns]",
                  "peak_sample": "Peak sample [index]"}
        if quantity not in labels:
            raise ValueError(f"quantity must be one of {tuple(labels)}")
        if tel_id is not None and (isinstance(tel_id, (bool, np.bool_))
                                   or not isinstance(tel_id, (int, np.integer))):
            raise ValueError("tel_id must be a zero-based telescope ID")
        if not hasattr(self.source, "get_pixel_timing"):
            raise ValueError("Pixel timing requires a LACT source with timing information")
        timing = self.source.get_pixel_timing(event)
        panels = []
        for tid in sorted(timing) if tel_id is None else [int(tel_id)]:
            if tid not in self.tel_geoms or tid not in timing:
                raise ValueError(f"No camera readout for tel_id={tid}")
            geom = self.tel_geoms[tid]
            values = np.asarray(timing[tid].get(quantity, []), dtype=float)
            if not values.size:
                continue
            if values.shape != geom.pix_x.shape:
                raise ValueError(f"Incomplete {quantity} for tel_id={tid}")
            if cleaned:
                dl1 = getattr(getattr(event, "dl1", None), "tels", {}).get(tid)
                mask = _to_numpy(getattr(dl1, "mask", []), dtype=bool)
                if mask.shape != values.shape:
                    continue
                values = np.where(mask, values, np.nan)
            charge = None
            measured = getattr(event, "simulation", None) is None
            if show_charge or measured:
                charge = _image_from_event(event, tid, "dl1" if cleaned else "auto")
                if charge.shape != values.shape:
                    raise ValueError(f"No matching charge image for tel_id={tid}")
                if measured:
                    # eventShow can encode a missing pulse with PeakPos=0.
                    # Keep a genuine sample 0 if the pixel has signal.
                    values = np.where(charge > 0, values, np.nan)
            if not np.isfinite(values).any():
                continue
            panels.append((tid, values, charge))
        if not panels:
            raise ValueError(f"No valid {quantity} for this selection. Check pixel data and sampling clock.")

        times = np.concatenate([row[1][np.isfinite(row[1])] for row in panels])
        lo, hi = times.min(), times.max()
        norm = Normalize(lo, hi) if lo != hi else Normalize(lo - .5, hi + .5)
        colors = plt.cm.viridis.with_extremes(bad=_CAMERA_BACKGROUND)
        cols = 2 if show_charge else min(3, len(panels))
        rows = len(panels) if show_charge else int(np.ceil(len(panels) / cols))
        fig, grid = plt.subplots(rows, cols, figsize=(7 * cols, 6 * rows), squeeze=False)
        axes = grid.ravel()
        for i, (tid, values, charge) in enumerate(panels):
            geom = self.tel_geoms[tid]
            title = f"Event {_event_label(event)}     tel_id {tid}"
            if show_charge:
                ax = axes[2 * i]
                self._draw_camera_image(ax, geom, charge, *self._image_norm(charge))
                ax.set_title(title, pad=12)
            ax = axes[2 * i + 1 if show_charge else i]
            self._draw_camera_image(ax, geom, values, norm, colors,
                                    mask_zero=False, colorbar_label=labels[quantity])
            ax.set_title(title, pad=12)
        for ax in axes[len(panels) * (2 if show_charge else 1):]:
            ax.axis("off")
        fig.tight_layout(pad=1.2)
        self._finish(fig, output_path, show)
        return fig, axes

    def plot_image_detail(
        self, event, tel_id: int, output_path: Optional[str] = None,
        image_level: str = "dl1", zoom: bool = False, cmap: str = "plasma",
        show_ideal_position: bool = False, show_reco_position: bool = False,
        reconstructor: str = "HillasReconstructor", show: bool = True,
        external_reconstructions=None,
    ):
        """Show one camera with annotated, already computed Hillas parameters.

        ``tel_id`` is the one-based telescope number shown in the overview.
        Internally it selects the event/subarray key ``tel_id - 1``.
        No cleaning or parameterization is performed here. DL0/truth displays
        use DL1 parameters; fake-image displays use simulation parameters.
        Length and width are
        one-sigma values, while the ellipse has full axes 2*length and 2*width.
        Returns ``(figure, camera_axis)``; angles retain pylast's X-to-Y convention.
        """
        if isinstance(tel_id, (bool, np.bool_)) or not isinstance(tel_id, (int, np.integer)) or tel_id < 1:
            raise ValueError("tel_id must be a positive integer (1-based telescope number)")
        tel_id = int(tel_id) - 1
        if tel_id not in self.tel_geoms:
            raise ValueError(f"Unknown tel_id {tel_id + 1}; use a telescope number shown in the camera overview")
        geom = self.tel_geoms[tel_id]
        image = _image_from_event(event, tel_id, image_level)
        if image.ndim != 1 or image.size != geom.pix_x.size:
            raise ValueError(f"No complete {image_level} image for tel_id={tel_id + 1}")

        fake = image_level in {"simulation_fake", "simulation_fake_clean"}
        container = getattr(event, "simulation" if fake else "dl1", None)
        camera = getattr(container, "tels", {}).get(tel_id)
        params = getattr(getattr(camera, "image_parameters", None), "hillas", None)
        mask = getattr(camera, "fake_image_mask" if fake else "mask", None)
        if mask is not None:
            mask = np.asarray(mask, dtype=bool)
            if mask.shape != image.shape:
                raise ValueError("Image and Hillas cleaning mask must have the same shape")
        valid = params is not None and np.all(np.isfinite([
            params.x, params.y, params.length, params.width, params.psi, params.intensity,
        ])) and min(params.length, params.width, params.intensity) > 0
        valid = valid and (mask is None or np.any(mask))
        hillas = self._scale_hillas(tel_id, params) if valid else None

        fig, ax = plt.subplots(figsize=(11, 10))
        norm, colors = self._image_norm(image)
        if cmap != "plasma":
            colors = matplotlib.colormaps[cmap].with_extremes(
                under=_CAMERA_BACKGROUND, bad=_CAMERA_BACKGROUND)
        clean = image_level in {"dl1", "simulation_fake_clean"}
        shown_image = np.ma.masked_invalid(image)
        if clean and mask is not None:
            shown_image = np.ma.masked_where(~mask, shown_image)
        self._draw_camera_image(ax, geom, shown_image, norm, colors)

        if zoom:
            selected = np.isfinite(image) & (image > 0)
            if mask is not None:
                selected &= mask
            if np.any(selected):
                xx, yy = _camera_to_plot_xy(geom.pix_x[selected], geom.pix_y[selected])
                xx, yy = np.r_[xx, 0.0], np.r_[yy, 0.0]
                if hillas is not None:
                    cx, cy = _camera_to_plot_xy(hillas.cog_x, hillas.cog_y)
                    xx = np.r_[xx, cx - hillas.length, cx + hillas.length]
                    yy = np.r_[yy, cy - hillas.length, cy + hillas.length]
                pad = max(float(np.max(geom.pix_size)) * 2, 0.18 * max(np.ptp(xx), np.ptp(yy)))
                ax.set_xlim(xx.min() - pad, xx.max() + pad)
                ax.set_ylim(yy.min() - pad, yy.max() + pad)

        if hillas is not None:
            self._draw_hillas_ellipse(ax, hillas, centroid_size=7)
            ax.patches[-1].set_linewidth(2.8)
            ax.lines[-1].set_linewidth(2.0)
            self._annotate_hillas(ax, hillas, params)
        ax.plot(0, 0, marker="+", color="#6c568c", ms=14, mew=2.5, zorder=10003)
        center_at_right = -ax.get_xlim()[0] / np.ptp(ax.get_xlim()) > 0.75
        ax.annotate("Camera center", (0, 0), xytext=(-8 if center_at_right else 8, -17),
                    textcoords="offset points", ha="right" if center_at_right else "left",
                    fontsize=12, fontweight="bold", color="#6c568c", zorder=10004)
        if show_ideal_position:
            self._draw_ideal_position(ax, event)
        if show_reco_position:
            self._draw_reco_position(ax, event, reconstructor=reconstructor)
        if external_reconstructions:
            from .real_data import draw_external_camera_overlays
            draw_external_camera_overlays(self, ax, event, tel_id, external_reconstructions)
            _camera_legend(ax)

        n_clean = str(np.count_nonzero(mask)) if mask is not None else "unavailable"
        rows = [("Selected pixels", n_clean)]
        if hillas is not None:
            rows += [("Intensity", f"{params.intensity:,.1f} p.e.")]
            for label, attr in [("Centroid X", "x"), ("Centroid Y", "y"),
                                ("Length (1 sigma)", "length"), ("Width (1 sigma)", "width"),
                                ("Psi", "psi"), ("r", "r"), ("Phi", "phi")]:
                value = getattr(params, attr, np.nan)
                rows.append((label, f"{np.degrees(value):.3f} deg" if np.isfinite(value) else "n/a"))
            for attr in ("skewness", "kurtosis"):
                value = getattr(params, attr, np.nan)
                rows.append((attr.capitalize(), f"{value:.3f}" if np.isfinite(value) else "n/a"))
        else:
            rows.append(("Hillas", "unavailable / invalid"))
        text = [f"Telescope {tel_id + 1}"]
        pointing = getattr(event, "pointing", None)
        alt = getattr(pointing, "array_altitude", None)
        az = getattr(pointing, "array_azimuth", None)
        if all(v is not None and np.isfinite(v) for v in (alt, az)):
            text += ["Pointing (array):",
                     f"Zen: {90 - np.degrees(alt):.2f} deg   Az: {np.degrees(az) % 360:.2f} deg"]
        truth = []
        shower = getattr(getattr(event, "simulation", None), "shower", None)
        energy = getattr(shower, "energy", None)
        if energy is not None and np.isfinite(energy) and energy > 0:
            truth.append(f"True energy: {energy:.2f} TeV")
        core = [getattr(shower, k, np.nan) for k in ("core_x", "core_y")]
        if all(v is not None and np.isfinite(v) for v in core):
            east, north = _ground_to_plot_xy(*core)
            truth += [f"True core east: {east:.1f} m", f"True core north: {north:.1f} m"]
        alt, az = (getattr(shower, k, None) for k in ("alt", "az"))
        if all(v is not None and np.isfinite(v) for v in (alt, az)):
            truth += [f"True zenith: {90 - np.degrees(alt):.2f} deg",
                      f"True azimuth: {np.degrees(az) % 360:.2f} deg"]
        text += [""] + [f"{label}: {value}" for label, value in rows]
        boxes = [(text, "_pylast_parameter_box")]
        if truth:
            boxes.append((truth, "_pylast_truth_box"))
        artists = []
        for lines, attribute in boxes:
            box = AnchoredText("\n".join(lines), loc="upper left",
                               prop=dict(size=10, linespacing=1.35),
                               frameon=True, borderpad=0.9, pad=0.65)
            box.patch.set(facecolor="white", edgecolor="none", alpha=0.72)
            box.set_zorder(10010)
            ax.add_artist(box)
            setattr(ax, attribute, box)
            artists.append(box)
        ax.set_title(f"LACT image event_id={_event_label(event)}", fontsize=16, pad=44)
        fig.tight_layout()
        _place_detail_boxes(ax, artists, self._vertices_for(geom), shown_image)
        self._finish(fig, output_path, show)
        return fig, ax

    def _annotate_hillas(self, ax, hillas, params):
        """Annotate in canonical camera coordinates, then swap to plot Y/X."""
        center = np.array(_camera_to_plot_xy(hillas.cog_x, hillas.cog_y))
        psi = float(params.psi)
        major = np.array([np.sin(psi), np.cos(psi)])
        minor = np.array([np.cos(psi), -np.sin(psi)])
        span = min(np.ptp(ax.get_xlim()), np.ptp(ax.get_ylim()))
        halo = [patheffects.Stroke(linewidth=3.5, foreground="white"), patheffects.Normal()]
        gap = max(hillas.width * 0.35, span * 0.025)
        # Offset dimension lines outside the ellipse. Each measures one sigma;
        # faint extension lines connect them to the corresponding semi-axis.
        for name, size, direction, outward, offset, color in [
            ("length", hillas.length / 2, major, -minor,
             -minor * (hillas.width / 2 + gap), "#0072B2"),
            ("width", hillas.width / 2, minor, -major,
             -major * (hillas.length / 2 + gap), "#009E73"),
        ]:
            start = center + offset
            end = start + size * direction
            for anchor in (center, center + size * direction):
                tip = anchor + offset * 1.08
                ax.plot([anchor[0], tip[0]], [anchor[1], tip[1]], color=color,
                        lw=1.1, alpha=0.65, zorder=10001)
            ax.annotate("", xy=end, xytext=start, zorder=10003,
                        arrowprops=dict(arrowstyle="|-|", color=color, lw=2.2, shrinkA=0, shrinkB=0))
            angle = (np.degrees(np.arctan2(direction[1], direction[0])) + 90) % 180 - 90
            label_xy = (start + end) / 2 + outward * gap * 0.75
            ax.text(*label_xy, name, rotation=angle, rotation_mode="anchor",
                    ha="center", va="center", fontsize=14, fontweight="bold", color=color,
                    zorder=10004, path_effects=halo)
        ax.annotate("COG", center, xytext=(-14, -19), textcoords="offset points",
                    ha="right", fontsize=12, fontweight="bold", color="r", zorder=10004, path_effects=halo)
        radius = float(np.hypot(*center))
        if radius > 1e-12:
            ax.plot([0, center[0]], [0, center[1]], color="#6c568c", ls=":", lw=2.2,
                    zorder=9999, path_effects=halo)
            ax.annotate("r", center * 0.45,
                        xytext=(10, 12), textcoords="offset points", ha="left",
                        color="#6c568c", fontsize=14, fontweight="bold", zorder=10004, path_effects=halo)
        # Sampling canonical angles also handles negative angles without a 360-degree sweep.
        arcs = [(center, psi, min(hillas.length * 0.65, span * 0.12), "psi", "#b66a00")]
        if radius > 1e-12:
            arcs.append((np.zeros(2), np.arctan2(params.y, params.x),
                         min(radius * 0.38, span * 0.10), "phi", "#6c568c"))
        for origin, angle, arc_r, label, color in arcs:
            theta = np.linspace(0, angle, 80)
            ax.plot(origin[0] + arc_r * np.sin(theta), origin[1] + arc_r * np.cos(theta),
                    color=color, lw=2.0, zorder=10001, path_effects=halo)
            ax.plot([origin[0], origin[0]], [origin[1], origin[1] + arc_r * 1.2],
                    color=color, ls=":", lw=1.4, zorder=10001)
            point = origin + arc_r * 1.24 * np.array([np.sin(angle / 2), np.cos(angle / 2)])
            ax.text(*point, f"$\\{label}$", color=color, fontsize=16, fontweight="bold", ha="center",
                    va="center", zorder=10004, path_effects=halo)

    def plot_cleaned_event(self, event, output_path: Optional[str] = None, show_hillas: bool = True, show: bool = True):
        return self.plot_event(
            event,
            output_path=output_path,
            image_level="dl1",
            show_hillas=show_hillas,
            only_hillas_tels=False,
            show=show,
        )

    def plot_gathered_event(
        self,
        event,
        output_path: Optional[str] = None,
        image_level: str = "auto",
        show_hillas: bool = True,
        only_hillas: bool = False,
        only_image: bool = False,
        only_hillas_tels: bool = False,
        include_non_triggered: bool = False,
        zero_eps: float = 0.0,
        show_colorbar: bool = False,
        show_ideal_position: bool = False,
        show_truth_sdp: bool = False,
        show_reco_position: bool = False,
        show_reco_sdp: bool = False,
        reconstructor: str = "HillasReconstructor",
        show: bool = True,
        external_reconstructions=None,
    ):
        if only_hillas and only_image:
            raise ValueError("only_hillas and only_image cannot both be true")

        data = read_event_data(event, self.tel_geoms, image_level=image_level)
        hillas = self._get_hillas_parameters(event, image_level=image_level)
        tel_ids = _selected_image_tel_ids(
            event,
            data,
            hillas,
            image_level,
            include_non_triggered,
            only_hillas_tels,
            source=self.source,
        )
        if not tel_ids:
            return None, None

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        info_ax, ax = axes
        info_ax.axis("off")
        info_ax.text(
            0.05,
            0.5,
            self._event_text(data, len(tel_ids), ground_counts=_event_ground_counts(event, source=self.source)),
            fontsize=22,
            fontweight="bold",
            ha="left",
            va="center",
            transform=info_ax.transAxes,
            linespacing=1.3,
        )

        for tel_id in tel_ids:
            self._draw_camera_frame(ax, self.tel_geoms[tel_id], edgecolor=(0, 0, 0, 0.35), lw=0.25, zorder=1)

        cmap = self._transparent_zero_cmap()
        caxes = []
        if show_colorbar:
            divider = make_axes_locatable(ax)
            for index, _ in enumerate(tel_ids):
                pad = 1.15 if index == 0 and self.enable_secondary_axes else 0.9
                caxes.append(divider.append_axes("right", size="2%", pad=pad))

        for index, tel_id in enumerate(tel_ids):
            geom = self.tel_geoms[tel_id]
            if not only_hillas:
                image = np.asarray(data.image_by_tel[tel_id], dtype=float)
                if zero_eps > 0:
                    image = image.copy()
                    image[image <= zero_eps] = 0.0
                max_value = max(float(np.max(image)) if np.any(image > 0) else 1.0, 1.0)
                norm, _ = self._image_norm(image)
                verts = self._vertices_for(geom)
                pc = PolyCollection(
                    verts,
                    array=np.ma.masked_invalid(np.ma.masked_equal(image, 0)),
                    cmap=cmap,
                    norm=norm,
                    edgecolors="none",
                    linewidth=0.0,
                    rasterized=True,
                    zorder=2 + index * 0.01,
                )
                ax.add_collection(pc)
                ax.text(
                    0.02,
                    0.98 - 0.04 * index,
                    f"Tel {tel_id + 1} (max {max_value:.1f})",
                    transform=ax.transAxes,
                    fontsize=10,
                    color="black",
                    va="top",
                    ha="left",
                    bbox=dict(facecolor="white", alpha=0.6, edgecolor="none"),
                )
                if show_colorbar:
                    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
                    sm.set_array([])
                    colorbar = plt.colorbar(sm, cax=caxes[index], orientation="vertical")
                    _style_camera_colorbar(colorbar)
                    caxes[index].set_title(f"Tel {tel_id + 1}", fontsize=_CAMERA_TICK_SIZE)

            if show_hillas and not only_image and tel_id in hillas:
                self._draw_hillas_ellipse(ax, hillas[tel_id])

        if show_ideal_position:
            self._draw_ideal_position(ax, event)
        if show_truth_sdp:
            for tel_id in tel_ids:
                self._draw_truth_sdp_line(ax, event, tel_id)
        if show_reco_position:
            self._draw_reco_position(ax, event, reconstructor=reconstructor)
        if show_reco_sdp:
            for tel_id in tel_ids:
                self._draw_reco_sdp_line(ax, event, tel_id, reconstructor=reconstructor)
        if external_reconstructions:
            from .real_data import draw_external_camera_overlays
            for tel_id in tel_ids:
                draw_external_camera_overlays(self, ax, event, tel_id, external_reconstructions)

        _camera_legend(ax)

        fig.tight_layout(pad=1.0)
        self._finish(fig, output_path, show)
        return fig, axes

    def plot_custom_event(
        self,
        event,
        images: Mapping[int, np.ndarray],
        masks: Optional[Mapping[int, np.ndarray]] = None,
        hillas: Optional[Mapping[int, object]] = None,
        incident_positions: Optional[Mapping[int, Mapping[str, float]]] = None,
        output_path: Optional[str] = None,
        show: bool = True,
    ):
        data = read_event_data(event, self.tel_geoms, image_level="auto")
        tel_ids = sorted(images.keys())
        if masks is not None:
            tel_ids = [tel_id for tel_id in tel_ids if np.max(masks[tel_id]) > 0]
        if hillas is not None:
            hillas_params = self._hillas_from_mapping(hillas)
            tel_ids = sorted(hillas_params)
        else:
            hillas_params = {}

        if not tel_ids:
            return None, None

        cols = max(1, int(np.sqrt(len(tel_ids) + 1)))
        rows = int(np.ceil((len(tel_ids) + 1) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(6 * cols + 2, 6 * rows))
        axes = np.asarray(axes).reshape(-1)
        axes[0].axis("off")
        axes[0].text(
            0.05,
            0.5,
            self._event_text(data, len(tel_ids)),
            fontsize=22,
            fontweight="bold",
            ha="left",
            va="center",
            transform=axes[0].transAxes,
            linespacing=1.3,
        )

        for index, tel_id in enumerate(tel_ids, start=1):
            image = np.asarray(images[tel_id], dtype=float)
            if masks is not None:
                image = image * np.asarray(masks[tel_id], dtype=bool)
            if image.size == 0 or np.max(image) <= 0:
                continue
            norm, cmap = self._image_norm(image)
            self._draw_camera_image(axes[index], self.tel_geoms[tel_id], image, norm, cmap)
            axes[index].text(
                0.05,
                0.96,
                f"Telescope {tel_id + 1}",
                transform=axes[index].transAxes,
                fontsize=11,
                va="top",
                ha="left",
                bbox=dict(facecolor="white", alpha=0.7, edgecolor="none"),
            )
            if tel_id in hillas_params:
                self._draw_hillas_ellipse(axes[index], hillas_params[tel_id])
            if incident_positions and tel_id in incident_positions:
                pos = incident_positions[tel_id]
                plot_x, plot_y = _camera_to_plot_xy(pos["x_hat"], pos["y_hat"])
                axes[index].plot(
                    plot_x,
                    plot_y,
                    marker="x",
                    linestyle="None",
                    color="cyan",
                    ms=5,
                    zorder=10000,
                )

        for ax in axes[len(tel_ids) + 1 :]:
            ax.axis("off")

        fig.tight_layout(pad=1.0)
        self._finish(fig, output_path, show)
        return fig, axes

    def _event_text(self, data: EventData, n_tel: int, ground_counts: Optional[Mapping[str, float]] = None) -> str:
        lines = []
        if np.isfinite(data.energy):
            lines.append(f"Energy: {data.energy:.2f} TeV")
        if np.all(np.isfinite([data.core_x, data.core_y])):
            lines.append(f"Core: (east={data.core_x:.1f}, north={data.core_y:.1f}) m")
        if np.all(np.isfinite([data.zenith_deg, data.azimuth_deg])):
            lines.append(f"Direction: (ze={data.zenith_deg:.1f} deg, az={data.azimuth_deg:.1f} deg)")
        if np.isfinite(data.x_max):
            lines.append(f"Xmax: {data.x_max:.1f} g/cm2")
        if np.isfinite(data.first_interaction_height):
            lines.append(f"First Int: {data.first_interaction_height:.1f} m")
        if not lines:
            lines.append(f"Event: {data.event_id}")
        if data.is_led is True:
            lines.append("LED calibration event")
        if ground_counts:
            lines.append(
                "Ground: "
                f"gamma={_format_count(ground_counts.get('ground_gammas'))}, "
                f"e={_format_count(ground_counts.get('ground_electrons'))}"
            )
            lines.append(
                "        "
                f"had={_format_count(ground_counts.get('ground_hadrons'))}, "
                f"mu={_format_count(ground_counts.get('ground_muons'))}"
            )
        lines.append(f"Active Tels: {n_tel}")
        return "\n".join(lines)

    def _image_norm(self, image: np.ndarray):
        finite = np.asarray(image)[np.isfinite(image)]
        max_value = max(float(finite.max()) if finite.size else 1.0, 1.0)
        min_value = min(float(finite.min()) if finite.size else 0.0, 0.0)
        cmap = plt.cm.plasma.with_extremes(under=_CAMERA_BACKGROUND, bad=_CAMERA_BACKGROUND)
        # Shade empty pixels without discarding positive sub-photoelectron charge.
        vmin = np.finfo(float).eps * max_value if min_value == 0 else min_value
        return Normalize(vmin=vmin, vmax=max_value), cmap

    def _vertices_for(self, tel_geom: TelescopeGeometry) -> np.ndarray:
        key = tel_geom.tel_id
        if key not in self._verts_cache:
            x, y = _camera_to_plot_xy(
                tel_geom.pix_x.astype(float),
                tel_geom.pix_y.astype(float),
            )
            size = tel_geom.pix_size.astype(float)
            x0 = (x - size / 2)[:, None]
            x1 = (x + size / 2)[:, None]
            y0 = (y - size / 2)[:, None]
            y1 = (y + size / 2)[:, None]
            verts = np.concatenate(
                [
                    np.stack([x0, y0], axis=2),
                    np.stack([x0, y1], axis=2),
                    np.stack([x1, y1], axis=2),
                    np.stack([x1, y0], axis=2),
                    np.stack([x0, y0], axis=2),
                ],
                axis=1,
            ).astype(float)
            self._verts_cache[key] = verts
            pad = float(np.max(size))
            self._extent_cache[key] = (
                (float(x.min() - pad), float(x.max() + pad)),
                (float(y.min() - pad), float(y.max() + pad)),
            )
        return self._verts_cache[key]

    def _draw_camera_image(self, ax, tel_geom: TelescopeGeometry, image: np.ndarray, norm, cmap,
                           add_colorbar: bool = True, *, mask_zero=True, colorbar_label="Charge [p.e.]"):
        verts = self._vertices_for(tel_geom)
        values = np.ma.masked_invalid(np.ma.asarray(image, dtype=float))
        if mask_zero:
            values = np.ma.masked_equal(values, 0)
        pc = PolyCollection(
            verts,
            array=values,
            cmap=cmap,
            norm=norm,
            edgecolor=self.edge_color if self.outline_pixels else "none",
            linewidth=self.edge_linewidth if self.outline_pixels else 0.0,
            rasterized=True,
        )
        ax.add_collection(pc)
        self._format_camera_axes(ax, tel_geom)
        if add_colorbar:
            divider = make_axes_locatable(ax)
            cax = divider.append_axes("right", size="5%", pad=1.15 if self.enable_secondary_axes else 0.15)
            sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
            sm.set_array([])
            _style_camera_colorbar(plt.colorbar(sm, cax=cax), colorbar_label)

    def _draw_camera_frame(self, ax, tel_geom: TelescopeGeometry, edgecolor=(0, 0, 0, 0.35), lw: float = 0.25, zorder: int = 1):
        verts = self._vertices_for(tel_geom)
        pc = PolyCollection(verts, facecolors=_CAMERA_BACKGROUND, edgecolors=edgecolor, linewidth=lw, rasterized=False, zorder=zorder)
        ax.add_collection(pc)
        self._format_camera_axes(ax, tel_geom)

    def _format_camera_axes(self, ax, tel_geom: TelescopeGeometry):
        xlim, ylim = self._extent_cache[tel_geom.tel_id]
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal")
        ax.set_xlabel("Azimuth-like camera Y (cm)")
        ax.set_ylabel("Elevation-like camera X (cm)")
        _style_camera_axis(ax)
        if self.enable_secondary_axes and not hasattr(ax, "_pylast_secondary_axes_added"):
            secax_x = ax.secondary_xaxis(
                "top",
                functions=(
                    lambda x: np.degrees(np.arctan(x / tel_geom.focal_length)),
                    lambda deg: np.tan(np.radians(deg)) * tel_geom.focal_length,
                ),
            )
            secax_x.set_xlabel("Azimuth offset (degrees)")
            secax_y = ax.secondary_yaxis(
                "right",
                functions=(
                    lambda y: np.degrees(np.arctan(y / tel_geom.focal_length)),
                    lambda deg: np.tan(np.radians(deg)) * tel_geom.focal_length,
                ),
            )
            secax_y.set_ylabel("Elevation offset (degrees)")
            _style_camera_axis(secax_x)
            _style_camera_axis(secax_y)
            ax._pylast_secondary_axes_added = True

    def _transparent_zero_cmap(self):
        if self._transparent_plasma is None:
            self._transparent_plasma = plt.cm.plasma.with_extremes(under=(0, 0, 0, 0), bad=(0, 0, 0, 0))
        return self._transparent_plasma

    def _get_hillas_parameters(
        self,
        event,
        image_level: str = "dl1",
    ) -> Dict[int, HillasParameters]:
        if image_level in {"simulation_fake", "simulation_fake_clean"}:
            simulation = getattr(event, "simulation", None)
            tels = getattr(simulation, "tels", {}) if simulation is not None else {}
            hillas = {}
            for tel_id, camera in tels.items():
                if tel_id not in self.tel_geoms:
                    continue
                if image_level == "simulation_fake_clean":
                    image = _to_numpy(getattr(camera, "fake_image", []))
                    mask = _to_numpy(
                        getattr(camera, "fake_image_mask", []), dtype=bool
                    )
                    if (
                        image.size == 0
                        or mask.size != image.size
                        or not np.any(mask)
                        or not np.any(image * mask)
                    ):
                        continue
                image_parameters = getattr(camera, "image_parameters", None)
                params = getattr(image_parameters, "hillas", None)
                if params is None:
                    continue
                hillas[tel_id] = self._scale_hillas(tel_id, params)
            return hillas

        if not hasattr(event, "dl1") or event.dl1 is None or not hasattr(event.dl1, "tels"):
            return {}
        hillas = {}
        for tel_id, dl1 in event.dl1.tels.items():
            if tel_id not in self.tel_geoms:
                continue
            if not hasattr(dl1, "image_parameters") or not hasattr(dl1.image_parameters, "hillas"):
                continue
            params = dl1.image_parameters.hillas
            hillas[tel_id] = self._scale_hillas(tel_id, params)
        return hillas

    def _hillas_from_mapping(self, hillas_mapping: Mapping[int, object]) -> Dict[int, HillasParameters]:
        hillas = {}
        for tel_id, params in hillas_mapping.items():
            if params is None or tel_id not in self.tel_geoms:
                continue
            hillas[tel_id] = self._scale_hillas(tel_id, params)
        return hillas

    def _scale_hillas(self, tel_id: int, params) -> HillasParameters:
        geom = self.tel_geoms[tel_id]
        cog_x = getattr(params, "x", getattr(params, "cog_x", 0.0))
        cog_y = getattr(params, "y", getattr(params, "cog_y", 0.0))
        return HillasParameters(
            length=float(params.length) * geom.focal_length * 2,
            width=float(params.width) * geom.focal_length * 2,
            psi=float(params.psi) * 180.0 / np.pi,
            cog_x=float(cog_x) * geom.focal_length,
            cog_y=float(cog_y) * geom.focal_length,
            focal_length=geom.focal_length,
        )

    def _draw_hillas_ellipse(self, ax, hillas: HillasParameters, *, centroid_size=3):
        plot_cog_x, plot_cog_y = _camera_to_plot_xy(hillas.cog_x, hillas.cog_y)
        if not np.all(np.isfinite([hillas.length, hillas.width, hillas.psi,
                                   hillas.cog_x, hillas.cog_y])) or min(hillas.length, hillas.width) <= 0:
            return
        _add_hillas_outline(ax, plot_cog_x, plot_cog_y, hillas.length, hillas.width,
                            90.0 - hillas.psi, centroid_size=centroid_size)
        angular_half_len = float(np.tan(np.deg2rad(3.5)) * hillas.focal_length)
        try:
            xlim = ax.get_xlim()
            ylim = ax.get_ylim()
            extent_half_len = 0.65 * float(np.hypot(xlim[1] - xlim[0], ylim[1] - ylim[0]))
            half_len = min(max(angular_half_len, 8.0 * hillas.length), extent_half_len)
        except Exception:
            half_len = max(angular_half_len, 8.0 * hillas.length)
        psi = np.deg2rad(hillas.psi)
        camera_dx = half_len * np.cos(psi)
        camera_dy = half_len * np.sin(psi)
        plot_dx, plot_dy = _camera_to_plot_xy(camera_dx, camera_dy)
        ax.plot(
            [plot_cog_x - plot_dx, plot_cog_x + plot_dx],
            [plot_cog_y - plot_dy, plot_cog_y + plot_dy],
            color="r",
            lw=1.4,
            ls="--",
            zorder=9999,
            label="Hillas major axis",
        )

    def _draw_ideal_position(self, ax, event):
        if not hasattr(event, "pointing") or event.pointing is None:
            return
        shower = getattr(getattr(event, "simulation", None), "shower", None)
        angles = [getattr(shower, key, None) for key in ("alt", "az")]
        angles += [getattr(event.pointing, key, None) for key in ("array_altitude", "array_azimuth")]
        if not all(value is not None and np.isfinite(value) for value in angles):
            return
        first_tel = next(iter(self.tel_geoms))
        focal_length = self.tel_geoms[first_tel].focal_length
        _, _, x_camera, y_camera = incident_point_on_camera(
            source_azimuth_rad=float(shower.az),
            source_zenith_rad=np.pi / 2 - float(shower.alt),
            telescope_azimuth_rad=float(event.pointing.array_azimuth),
            telescope_zenith_rad=np.pi / 2 - float(event.pointing.array_altitude),
            focal_length=focal_length,
        )
        if x_camera is not None and y_camera is not None:
            plot_x, plot_y = _camera_to_plot_xy(x_camera, y_camera)
            ax.plot(
                plot_x,
                plot_y,
                marker="x",
                linestyle="None",
                color="magenta",
                ms=6,
                mew=1.5,
                zorder=10000,
                label="True direction",
            )

    def _draw_reco_position(self, ax, event, reconstructor: str = "HillasReconstructor"):
        if not hasattr(event, "pointing") or event.pointing is None:
            return
        reco = _reco_geometry(event, reconstructor=reconstructor)
        if reco is None:
            return
        reco_alt = float(getattr(reco, "alt", np.nan))
        reco_az = float(getattr(reco, "az", np.nan))
        if not np.isfinite(reco_alt) or not np.isfinite(reco_az):
            return
        first_tel = next(iter(self.tel_geoms))
        focal_length = self.tel_geoms[first_tel].focal_length
        _, _, x_camera, y_camera = incident_point_on_camera(
            source_azimuth_rad=reco_az,
            source_zenith_rad=np.pi / 2 - reco_alt,
            telescope_azimuth_rad=float(event.pointing.array_azimuth),
            telescope_zenith_rad=np.pi / 2 - float(event.pointing.array_altitude),
            focal_length=focal_length,
        )
        if x_camera is not None and y_camera is not None:
            plot_x, plot_y = _camera_to_plot_xy(x_camera, y_camera)
            ax.plot(
                plot_x,
                plot_y,
                marker="+",
                linestyle="None",
                color="#2166ac",
                ms=8,
                mew=1.8,
                zorder=10001,
                label="Reconstructed direction",
            )

    def _draw_sdp_line(
        self,
        ax,
        event,
        tel_id: int,
        source_az: float,
        source_alt: float,
        core_xy: Tuple[float, float],
        *,
        color: str,
        line_style: str,
        line_width: float,
        label: str,
    ) -> bool:
        """Project one shower-detector plane onto a telescope camera."""

        if (
            not hasattr(event, "pointing")
            or event.pointing is None
            or tel_id not in self.tel_geoms
            or not np.all(np.isfinite([source_az, source_alt, *core_xy]))
        ):
            return False

        geom = self.tel_geoms[tel_id]
        tel_az = float(event.pointing.array_azimuth)
        tel_zenith = np.pi / 2 - float(event.pointing.array_altitude)
        source = _enu_from_az_zd(source_az, np.pi / 2 - source_alt)
        core_vector = np.array(
            [core_xy[0] - geom.pos_x, core_xy[1] - geom.pos_y, 0.0],
            dtype=float,
        )
        normal = np.cross(source, core_vector)
        if not np.all(np.isfinite(normal)) or np.linalg.norm(normal) <= 0.0:
            return False

        e_az, e_el, optical_axis = _camera_basis(tel_az, tel_zenith)
        direction = np.cross(normal, optical_axis)
        camera_dx = float(direction @ e_el)
        camera_dy = float(direction @ e_az)
        norm = float(np.hypot(camera_dx, camera_dy))
        if not np.isfinite(norm) or norm <= 0.0:
            return False
        camera_dx /= norm
        camera_dy /= norm

        _, _, x_camera, y_camera = incident_point_on_camera(
            source_azimuth_rad=source_az,
            source_zenith_rad=np.pi / 2 - source_alt,
            telescope_azimuth_rad=tel_az,
            telescope_zenith_rad=tel_zenith,
            focal_length=geom.focal_length,
        )
        if x_camera is None or y_camera is None or not np.all(
            np.isfinite([x_camera, y_camera])
        ):
            return False

        xlim = ax.get_xlim()
        ylim = ax.get_ylim()
        half_len = 0.55 * float(
            np.hypot(xlim[1] - xlim[0], ylim[1] - ylim[0])
        )
        plot_x, plot_y = _camera_to_plot_xy(float(x_camera), float(y_camera))
        plot_dx, plot_dy = _camera_to_plot_xy(camera_dx, camera_dy)
        ax.plot(
            [plot_x - half_len * plot_dx, plot_x + half_len * plot_dx],
            [plot_y - half_len * plot_dy, plot_y + half_len * plot_dy],
            color=color,
            lw=line_width,
            ls=line_style,
            alpha=0.95,
            zorder=10000,
            label=label,
        )
        return True

    def _draw_truth_sdp_line(self, ax, event, tel_id: int) -> bool:
        """Draw the MC-truth SDP; return False when truth/core is unavailable."""

        try:
            shower = _shower(event)
            core_xy = _ground_to_plot_xy(
                float(shower.core_x), float(shower.core_y)
            )
            return self._draw_sdp_line(
                ax,
                event,
                tel_id,
                float(shower.az),
                float(shower.alt),
                core_xy,
                color="magenta",
                line_style="-",
                line_width=1.8,
                label="True SDP",
            )
        except (AttributeError, TypeError, ValueError):
            return False

    def _draw_reco_sdp_line(self, ax, event, tel_id: int, reconstructor: str = "HillasReconstructor"):
        if not hasattr(event, "pointing") or event.pointing is None or tel_id not in self.tel_geoms:
            return
        reco = _reco_geometry(event, reconstructor=reconstructor)
        reco_core = _reco_core_xy(reco)
        if reco is None or reco_core is None:
            return
        reco_alt = float(getattr(reco, "alt", np.nan))
        reco_az = float(getattr(reco, "az", np.nan))
        if not np.isfinite(reco_alt) or not np.isfinite(reco_az):
            return

        return self._draw_sdp_line(
            ax,
            event,
            tel_id,
            reco_az,
            reco_alt,
            reco_core,
            color="#2166ac",
            line_style="--",
            line_width=1.8,
            label="Reconstructed SDP",
        )

    def _finish(self, fig, output_path: Optional[str], show: bool):
        if output_path:
            fig.savefig(output_path, dpi=300, bbox_inches="tight")
        if show:
            plt.show()
        else:
            plt.close(fig)


Visualizer = EventVisualizer


__all__ = [
    "EventData",
    "EventVisualizer",
    "HillasParameters",
    "TelescopeGeometry",
    "Visualizer",
    "event_summary",
    "find_closest_event",
    "incident_point_on_camera",
    "read_event_data",
]
