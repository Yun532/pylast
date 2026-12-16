"""Geodetic locations used for sky transforms, separate from local array geometry."""

import csv
import math
from pathlib import Path


def array_center():
    """Default LACT reference position, with approximate height in metres."""
    from astropy.coordinates import EarthLocation

    return EarthLocation.from_geodetic(100.1387944444, 29.3576555556, 4410.)


def _location(lon, lat, height):
    from astropy.coordinates import EarthLocation

    lon, lat, height = float(lon), float(lat), float(height)
    if not (-180 <= lon <= 180 and -90 <= lat <= 90 and math.isfinite(height)):
        raise ValueError("Invalid geodetic telescope position")
    return EarthLocation.from_geodetic(lon, lat, height)


def _read_root(filename):
    """Read only instrument metadata. Never interpret local x/y/z as lon/lat/height."""
    if not filename:
        return None, []
    filename = str(filename)
    if filename.startswith("/eos/"):
        filename = "root://eos01.ihep.ac.cn/" + filename
    if "://" not in filename and not Path(filename).is_file():
        return None, []

    import ROOT

    center, rows = None, []
    with ROOT.TDirectory.TContext(), ROOT.TFile.Open(filename, "READ") as root:
        run = root.Get("run")
        if run and run.InheritsFrom("TTree") and run.GetEntries() == 1:
            run.GetEntry(0)
            coords = [getattr(run, key, math.nan) for key in ("site_lon", "site_lat", "site_alt")]
            if all(map(math.isfinite, coords)):
                center = _location(*coords)
        tree = root.Get("telescopes")
        if not tree or not tree.InheritsFrom("TTree"):
            return center, rows
        fields = {b.GetName() for b in tree.GetListOfBranches()}
        key = next((k for k in ("tel_id", "telescope_id") if k in fields), None)
        pairs = (("longitude_deg", "latitude_deg"), ("lon_deg", "lat_deg"),
                 ("site_lon", "site_lat"), ("longitude", "latitude"))
        pair = next((p for p in pairs if fields.issuperset(p)), None)
        if key is None or pair is None:
            return center, rows
        lon, lat = pair
        # PyROOT exposes a /C leaf as a buffer, unlike a std::string branch.
        name_leaf = tree.GetLeaf("telescope_name")
        for entry in tree:
            x, y = float(getattr(entry, lon)), float(getattr(entry, lat))
            if not (math.isfinite(x) and math.isfinite(y)):
                continue
            height = getattr(entry, "height_m", getattr(entry, "site_alt", math.nan))
            name = (name_leaf.GetValueString() if name_leaf and name_leaf.InheritsFrom("TLeafC")
                    else str(getattr(entry, "telescope_name", "")))
            rows.append((int(getattr(entry, key)), name.strip(), x, y,
                         height if math.isfinite(height) else None))
    return center, rows


def _read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = set(reader.fieldnames or ())
        if not {"latitude_deg", "longitude_deg"} <= fields or not fields & {"tel_id", "telescope_name"}:
            raise ValueError("Expected latitude_deg, longitude_deg and tel_id or telescope_name")
        for row in reader:
            key = (row.get("tel_id") or "").strip()
            name = (row.get("telescope_name") or "").strip()
            if not key and not name:
                raise ValueError(f"Missing telescope identifier on CSV line {reader.line_num}")
            yield (int(key) if key else None, name, row["longitude_deg"], row["latitude_deg"],
                   (row.get("height_m") or "").strip() or None)


def _index(rows, height):
    ids, names = {}, {}
    for tid, name, lon, lat, alt in rows:
        if tid in ids or name in names:
            raise ValueError("Duplicate telescope ID or name in coordinate table")
        location = _location(lon, lat, height if alt is None else alt)
        if tid is not None:
            ids[tid] = location
        if name:
            names[name] = location
    return ids, names


class TelescopeLocations:
    """Resolve a single run's sky-transform sites without serializing the input table.

    A named ROOT telescope is authoritative when it identifies the requested
    physical device. Otherwise an explicitly supplied CSV overrides an ID-only
    ROOT position. No CSV is discovered or opened by default.
    """

    def __init__(self, source, location=None, *, telescope_coordinates=None, telescope_names=None):
        filename = getattr(source, "input_filename", None)
        root_center, rows = _read_root(filename)
        self.center = location if location is not None else root_center
        self.default_center = self.center is None and bool(filename or hasattr(source, "telescope_id"))
        if self.default_center:
            self.center = array_center()
        self.names = {int(k): str(v).strip() for k, v in (telescope_names or {}).items()}
        height = self.center.height.to_value("m") if self.center is not None else 4410.
        self._root, self._root_names = _index(rows, height)
        self._root_devices = {tid: name for tid, name, *_ in rows if name}
        external = _read_csv(telescope_coordinates) if telescope_coordinates is not None else ()
        self._csv, self._csv_names = _index(external, height)

    def for_telescope(self, tel_id):
        """None selects array reconstruction. An explicit name never guesses a CSV row by ID."""
        if tel_id is None:
            return self.center
        name = self.names.get(tel_id, self._root_devices.get(tel_id))
        if name:
            if name in self._root_names:
                return self._root_names[name]
            if name in self._csv_names:
                return self._csv_names[name]
            if tel_id in self._root_devices:
                # A different physical instrument may reuse a local camera ID.
                return self.center
        elif tel_id in self._csv:
            return self._csv[tel_id]
        return self._root.get(tel_id, self.center)
