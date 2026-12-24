"""Stream pyLAST events to split, merged or compact LACT ROOT files."""

from datetime import datetime, timezone
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ._lact_images import image_rows, telescope_rows
from ._lact_reco import reco_rows
from ._lact_root import RootProduct
from ._lact_schema import FORMAT_VERSION, MODES, branches
from .telescope_locations import TelescopeLocations


_DAY_NS = 86_400_000_000_000
_PRIMARY = {1: "gamma", 2: "positron", 3: "electron", 14: "proton", 402: "helium"}


def _mc_config(config):
    """Only copy defined production parameters. Stored rows are not thrown counts."""
    attrs = {}
    if config is None:
        return attrs
    version = getattr(config, "corsika_version", 0)
    if version > 0 and math.isfinite(version):
        attrs["mc_corsika_version"] = str(np.float32(version))
    n, reuse = getattr(config, "n_showers", 0), getattr(config, "shower_reuse", 0)
    if n > 0 and reuse > 0:
        attrs["mc_n_thrown"] = int(n) * int(reuse)
    if 0 < config.energy_range_min < config.energy_range_max:
        attrs.update(mc_energy_min=config.energy_range_min, mc_energy_max=config.energy_range_max,
                     mc_spectral_index=config.spectral_index, mc_viewcone_min=config.min_viewcone_radius,
                     mc_viewcone_max=config.max_viewcone_radius)
    if config.core_pos_mode == 0 and 0 <= config.min_scatter_range < config.max_scatter_range:
        lo, hi = config.min_scatter_range, config.max_scatter_range
        attrs.update(mc_core_radius_min=lo, mc_core_radius_max=hi, mc_area=math.pi * (hi**2 - lo**2))
    return attrs


def _truth(sim):
    shower = sim.shower
    row = {"mc_" + key: getattr(shower, key, math.nan)
           for key in ("energy", "core_x", "core_y", "h_first_int", "x_max")}
    row.update(mc_alt=math.degrees(shower.alt), mc_az=math.degrees(shower.az) % 360,
               mc_shower_id=getattr(sim, "shower_event_id", -1), mc_array_id=getattr(sim, "array_id", -1))
    if getattr(sim, "has_explicit_area_weight", False):
        row["mc_area_weight_m2"] = sim.area_weight_m2
    return row


def _time(event, run):
    seconds = getattr(event, "rabbit_time", None)
    tick = getattr(event, "rabbit_tick", None)
    if seconds is None or tick is None or seconds <= 0:
        return {"time_ns": 0, "time": math.nan}
    if not 0 <= tick < 125_000_000:
        raise ValueError("Rabbit tick must be in [0, 125000000)")
    ns = int(seconds) * 1_000_000_000 + int(tick) * 8
    ref = run.setdefault("mjd_ref", 40587 + ns // _DAY_NS)
    return {"time_ns": ns, "time": (ns - (ref - 40587) * _DAY_NS) / 1e9}


def _set_utc_and_icrs(row, location):
    """Use the same Rabbit instant for UTC, telescope pointing and shower direction."""
    if not row["time_ns"]:
        return
    from astropy import units as u
    from astropy.coordinates import AltAz, SkyCoord
    from astropy.time import Time
    from astropy.utils import iers

    # Keep the subsecond part separate until Astropy converts TAI to UTC.
    seconds, ns = divmod(row["time_ns"], 1_000_000_000)
    with iers.conf.set_temp("auto_download", False):
        time = Time(seconds, ns / 1e9, format="unix_tai", scale="tai")
        row["mjd_utc"] = time.utc.mjd
        if location is None:
            return

        # The pointing is still meaningful for LED and unreconstructed events.
        prefixes = [p for p in ("pointing_", "")
                    if math.isfinite(row[p + "alt"]) and math.isfinite(row[p + "az"])]
        if not prefixes:
            return
        sky = SkyCoord(alt=[row[p + "alt"] for p in prefixes],
                       az=[row[p + "az"] for p in prefixes], unit=u.deg,
                       frame=AltAz(obstime=time, location=location, pressure=0*u.hPa)).icrs
        for prefix, ra, dec in zip(prefixes, sky.ra.deg, sky.dec.deg):
            row[prefix + "ra"] = ra
            row[prefix + "dec"] = dec


class LactDataWriter:
    """Write one run fragment directly from live pyLAST events.

    output_mode: 'split' (default), 'merged', 'user' or 'all'. Only 'user'
    filters LED events. Set write_images=False to omit the pixels tree.
    Call writer(event, result) once per event, in increasing event_id order.
    The optional result is the mono or stereo reconstruction for that event.
    location is the array center, never the private per-telescope position.
    telescope_coordinates optionally names a CSV for measured mono directions.
    telescope_names maps internal IDs to physical names in coordinate tables.
    Optional metadata supplies fields such as cleaning, calib_version and model_hash.
    For simulated image_pe with waveform times, open LactEventSource with
    use_waveforms="timing" and pass the event directly to ImageProcessor.
    Use a context manager or call close() to finish and publish the files.
    """

    def __init__(self, source, output_dir, *, output_mode="split", reco_version="native",
                 write_images=True, run_id=None, subrun_id=1, overwrite=False,
                 geometry_name=None, energy_name=None, particle_name=None,
                 location=None, metadata=None, data_type=None, hillas_config=None,
                 telescope_coordinates=None, telescope_names=None):
        if output_mode not in MODES:
            raise ValueError(f"output_mode must be one of {tuple(MODES)}")
        if not reco_version or reco_version in (".", "..") or any(c in reco_version for c in "/\\:"):
            raise ValueError("reco_version must be a single directory name")
        if data_type not in (None, "mc", "data"):
            raise ValueError("data_type must be 'mc' or 'data'")
        if subrun_id < 0 or (run_id is not None and run_id < 0):
            raise ValueError("run_id and subrun_id must be nonnegative")
        self._source = source
        self._dir = Path(output_dir)
        self.output_mode = output_mode
        self._products = [p for p in MODES[output_mode] if p != "dl1_image" or write_images]
        self._methods = dict(geometry_name=geometry_name, energy_name=energy_name, particle_name=particle_name)
        if hillas_config is not None:
            from ..helper import ImageQuery
            self._methods["hillas_query"] = ImageQuery(hillas_config["ImageQuery"])
            self._methods["hillas_layer"] = "simulation" if hillas_config.get("use_fake_hillas", True) else "dl1"
        self._images = write_images
        self._overwrite = overwrite
        self._location = location
        self._coordinate_file = telescope_coordinates
        self._telescope_names = telescope_names
        self._data_type = data_type
        self._run_id = run_id
        self._input_run = self._last_id = self._stage = None
        self._files = {}
        self._closed = False
        self.paths = {}
        self._run = dict(subrun_id=int(subrun_id), format_version=FORMAT_VERSION,
                         created=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                         input_files=str(getattr(source, "input_filename", "")), reco_version=reco_version)
        self._metadata = dict(metadata or {})
        allowed = set(branches("merged", False)["run"]) - {
            "run_id", "subrun_id", "n_events", "n_tel_events", "format_version",
            "data_type", "created", "reco_version", "site_lon", "site_lat", "site_alt"}
        if self._metadata.keys() - allowed:
            raise ValueError(f"Unsupported run metadata: {sorted(self._metadata.keys() - allowed)}")

    def _start(self):
        import ROOT

        run = self._run
        run.update(run_id=self._run_id, data_type=self._data_type)
        center = self._location
        if self._data_type == "mc":
            run.update(_mc_config(getattr(self._source, "simulation_config", None)))
            if hasattr(self._source, "simulation_metadata"):
                run.update(self._source.simulation_metadata())
            run["mjd_ref"] = 0
        else:
            run["mc_n_thrown"] = 0
            interval = getattr(self._source, "sampling_interval_ns", 0)
            if interval > 0:
                run["sampling_interval"] = interval
            self._sites = TelescopeLocations(self._source, center, telescope_coordinates=self._coordinate_file,
                                             telescope_names=self._telescope_names)
            center = self._sites.center
            if self._sites.default_center:
                run["site_approximate"] = True
        if center is not None:
            run.update(site_lon=float(center.lon.deg), site_lat=float(center.lat.deg),
                       site_alt=float(center.height.to_value("m")))
        atm = getattr(self._source, "atmosphere_model", None)
        if atm is not None:
            run.update(atmosphere=atm.input_filename, atm_alt=np.asarray(atm.alt_km)*1000, atm_depth=atm.thick)
        run.update(self._metadata)
        if run.get("atmosphere"):
            run["atmosphere"] = str(run["atmosphere"]).replace("\\", "/").rsplit("/", 1)[-1]
        telescopes = telescope_rows(self._source.subarray)
        self._sizes = {row["tel_id"]: row["n_pixels"] for row in telescopes}
        stem = f"run{self._run_id:06d}.{run['subrun_id']:04d}"
        for product in self._products:
            folder = self._dir / product
            if product in ("dl2", "merged", "user"):
                folder /= run["reco_version"]
            target = folder / f"{stem}.{product}.root"
            if target.exists() and not self._overwrite:
                raise FileExistsError(target)
            self.paths[product] = target
        self._dir.mkdir(parents=True, exist_ok=True)
        self._stage = TemporaryDirectory(prefix=".lact-", dir=self._dir)
        for product, target in self.paths.items():
            path = Path(self._stage.name) / target.name
            self._files[product] = RootProduct(ROOT, path, product, self._images, telescopes)

    def _append(self, event, result):
        event_id = int(event.event_id)
        input_run = int(getattr(event, "run_id", 0))
        sim = getattr(event, "simulation", None)
        kind = "mc" if sim is not None else "data"
        if self._data_type is not None and kind != self._data_type:
            raise ValueError("Cannot mix measured and simulated events")
        if self._last_id is not None and event_id <= self._last_id:
            raise ValueError("event_id must be unique and strictly increasing")
        if self._input_run is not None and input_run != self._input_run:
            raise ValueError("Each output fragment must contain a single input run")
        if not self._files:
            self._input_run = input_run
            if self._run_id is None:
                self._run_id = input_run
            self._data_type = kind
            self._start()
        run = self._run
        key = dict(run_id=self._run_id, event_id=event_id)
        led = getattr(event, "is_led", None)
        pointing = getattr(event, "pointing", None)
        row = dict(key, is_led=-1 if led is None else int(led),
                   pointing_alt=math.degrees(getattr(pointing, "array_altitude", math.nan)),
                   pointing_az=math.degrees(getattr(pointing, "array_azimuth", math.nan)) % 360)
        if sim is not None:
            row.update(_truth(sim), time_ns=0, time=math.nan)
            primary = getattr(sim.shower, "shower_primary_id", None)
            if primary is not None:
                run.setdefault("mc_particle", _PRIMARY.get(primary, str(primary)))
        else:
            row.update(_time(event, run))
        images, pixels = image_rows(event, write_images=self._images, source=self._source)
        row["n_images"] = len(images)
        row["n_images_valid"] = sum(int(im["image_valid"]) for im in images.values())
        reco, estimates, info = reco_rows(event, result, n_valid=row["n_images_valid"], **self._methods)
        for name, value in info.items():
            if not value or (name in ("reco_method", "cut_version") and name in self._metadata):
                continue
            if run.get(name) and run[name] != value:
                raise ValueError(f"Inconsistent {name} within a run fragment")
            run[name] = value
        mono_id = reco.pop("_mono_tel_id", None)
        if reco.pop("_unreconstructed", False) and len(self._sizes) == 1:
            mono_id = next(iter(self._sizes))
        row.update(reco)
        if sim is None:
            _set_utc_and_icrs(row, self._sites.for_telescope(mono_id))
        tel_rows, pix_rows = [], []
        for tid, image in images.items():
            if tid not in self._sizes:
                raise ValueError(f"Telescope {tid} is missing from the subarray")
            ids = dict(key, tel_id=tid)
            tel_rows.append({**ids, **image, **estimates.get(tid, {})})
            if self._images:
                if any(len(v) not in (0, self._sizes[tid]) for v in pixels[tid].values()):
                    raise ValueError(f"Pixel count does not match telescope {tid}")
                pix_rows.append({**ids, **pixels[tid]})
        for product in self._files.values():
            product.append(row, tel_rows, pix_rows)
        self._last_id = event_id

    def __call__(self, event, result=None):
        if self._closed:
            raise RuntimeError("Writer is closed")
        try:
            self._append(event, result)
        except BaseException:
            self._abort()
            raise

    def _abort(self):
        self._closed = True
        for product in self._files.values():
            product.abort()
        if self._stage:
            self._stage.cleanup()

    def close(self):
        """Publish completed files. Empty runs need explicit run_id and data_type."""
        if self._closed:
            return
        try:
            if not self._files:
                if self._run_id is None or self._data_type is None:
                    raise ValueError("An empty run requires run_id and data_type")
                self._start()
            for product in self._files.values():
                product.finish(self._run)
            for path in self.paths.values():
                path.parent.mkdir(parents=True, exist_ok=True)
                if path.exists() and not self._overwrite:
                    raise FileExistsError(path)
            for path in self.paths.values():
                (Path(self._stage.name) / path.name).replace(path)
            self._stage.cleanup()
            self._closed = True
        except BaseException:
            self._abort()
            raise

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            self.close()
        else:
            self._abort()
