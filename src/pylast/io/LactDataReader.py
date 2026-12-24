"""Read the flat LACT ROOT products written by LactDataWriter."""

from contextlib import ExitStack
from functools import cached_property
import json
import math
from operator import index as to_index

import numpy as np

from ._lact_schema import branches


def _uses_image_pe(run):
    """Both direct-image modes have the same DL0 order, even with a clock."""
    label = run.get("calib_version", "")
    if isinstance(label, str) and label.startswith("{"):
        try:
            label = json.loads(label).get("charge")
        except ValueError:
            return False
    return label == "LACT_sim observations.image_pe"


def _rows(arrays):
    # Convert numpy scalars to Python values, keeping vector branches as arrays.
    keys = tuple(arrays)
    return [dict(zip(keys, values)) for values in zip(*(a.tolist() for a in arrays.values()))]


def _read_run(file):
    if "run" not in file or file["run"].num_entries != 1:
        raise ValueError("Expected one run entry in a flat LACT ROOT file")
    return _rows(file["run"].arrays(library="np"))[0]


class _Table:
    """One tree, optionally joined to a companion tree by its actual keys."""

    def __init__(self, tree, companion=None, exclude=()):
        self.tree = tree
        self.other = companion
        self.names = [k for k in tree.keys() if k not in exclude]
        if companion is not None:
            self.names.extend(k for k in companion.keys() if k not in self.names)
        self._block = None

    @cached_property
    def keys(self):
        fields = ["run_id", "event_id"]
        if self.tree.name != "events":
            fields.append("tel_id")
        return self.tree.arrays(fields, library="np")

    def align(self, other):
        """Fast path for writer order. Otherwise match unique composite keys."""
        if other.num_entries != self.tree.num_entries:
            raise ValueError(f"Different number of rows in {other.name}")
        keys = other.arrays(list(self.keys), library="np")
        if all(np.array_equal(values, keys[k]) for k, values in self.keys.items()):
            return None
        import pandas as pd

        def index(columns):
            return pd.MultiIndex.from_arrays([columns[k] for k in self.keys])

        left, right = index(self.keys), index(keys)
        if not left.is_unique or not right.is_unique:
            raise ValueError(f"Duplicate keys in {other.name}")
        order = right.get_indexer(left)
        if np.any(order < 0):
            raise ValueError(f"Mismatched keys in {other.name}")
        return order

    @cached_property
    def order(self):
        return self.align(self.other) if self.other is not None else None

    def arrays(self, names, start=0, stop=None):
        main = [k for k in names if k in self.tree]
        data = self.tree.arrays(main, entry_start=start, entry_stop=stop, library="np") if main else {}
        extra = [k for k in names if k not in main]
        if extra:
            if self.order is None:
                data.update(self.other.arrays(extra, entry_start=start, entry_stop=stop, library="np"))
            else:
                # Only scalar columns are joined this way, never camera vectors.
                positions = self.order[start:stop]
                data.update({k: a[positions] for k, a in self.other.arrays(extra, library="np").items()})
        return data

    def frame(self, columns):
        import pandas as pd

        names = self.names if columns is None else ([columns] if isinstance(columns, str) else list(columns))
        unknown = set(names) - set(self.names)
        if unknown:
            raise KeyError(f"Missing {self.tree.name} columns: {sorted(unknown)}")
        return pd.DataFrame(self.arrays(names), columns=names)

    def rows(self, start, stop):
        # Amortize TTree decompression during iteration, without holding all
        # Hillas and reconstruction parameters for a long run in memory.
        if start == stop:
            return []
        if self._block is None or start < self._block[0] or stop > self._block[1]:
            end = min(self.tree.num_entries, max(stop, start + 1024))
            self._block = start, end, self.arrays(self.names, start, end)
        offset, _, data = self._block
        return _rows({k: a[start-offset:stop-offset] for k, a in data.items()})


class LactDataReader:
    """Read a merged file or DL1 with optional DL1 image and DL2 companions.

    Indexing is by zero-based entry, by_id() uses the saved event_id.
    events() and tel_events() return pandas tables in file units. Indexing
    creates independent native pyLAST events (angles in radians). Pixel
    vectors are read only for the requested event. Compact user files and
    standalone DL2 files support table access only.
    """

    def __init__(self, path, *, image_file=None, dl2_file=None, read_images=True, read_dl2=True):
        import uproot

        self.input_filename = str(path)
        self._files = ExitStack()
        self._closed = False
        self._timing_index, self._timing = None, {}

        def open_file(filename):
            return self._files.enter_context(uproot.open(filename, array_cache=None))

        def companion(filename, required):
            file = open_file(filename)
            run = _read_run(file)
            for key in ("run_id", "subrun_id", "data_type", "format_version"):
                if run.get(key) != self.run.get(key):
                    raise ValueError(f"Incompatible {key} in {filename}")
            if not all(name in file and set(fields) <= set(file[name].keys())
                       for name, fields in required.items()):
                raise ValueError(f"Missing required companion branches in {filename}")
            self.run.update({k: v for k, v in run.items() if k not in self.run})
            return file

        with self._files:
            file = open_file(path)
            self.run = _read_run(file)
            if "events" not in file or "tel_events" not in file:
                raise ValueError("Open the DL1 or merged ROOT as the main file, not DL1 image")
            self._instrument = file.get("telescopes")
            self._pixels = file.get("pixels") if read_images else None
            if read_images and image_file is not None:
                if self._pixels is not None:
                    raise ValueError("The main file already contains pixels")
                self._pixels = companion(image_file, {"pixels": ["charge", "clean_mask"]})["pixels"]
            dl2 = None
            if read_dl2 and dl2_file is not None:
                if "reco_valid" in file["events"]:
                    raise ValueError("The main file already contains DL2")
                dl2 = companion(dl2_file, {"events": ["reco_valid"], "tel_events": ["used_in_reco"]})
            dl1 = branches("dl1", False)

            def table(name):
                tree = file[name]
                exclude = () if read_dl2 else set(tree.keys()) - set(dl1[name])
                return _Table(tree, dl2[name] if dl2 is not None else None, exclude)

            self._events, self._images = table("events"), table("tel_events")
            self.has_dl2 = "reco_valid" in self._events.names
            self.has_images = self._pixels is not None
            self._native_run = dict(self.run, _image_pe=_uses_image_pe(self.run))
            self._files = self._files.pop_all()

    def __enter__(self):
        self._check_open()
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        self._files.close()
        self._timing_index, self._timing = None, {}
        self._closed = True

    def _check_open(self):
        if self._closed:
            raise ValueError("LactDataReader is closed")

    def __len__(self):
        return self._events.tree.num_entries

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def events(self, columns=None):
        """One row per event, including events with no camera readout."""
        self._check_open()
        return self._events.frame(columns)

    def tel_events(self, columns=None):
        """One row per readout, including cameras with image_valid=False."""
        self._check_open()
        return self._images.frame(columns)

    @cached_property
    def _telescopes(self):
        if self._instrument is None or "pix_area" not in self._instrument:
            raise ValueError("Native events require full DL1 or merged ROOT. Use events()/tel_events() for tables.")
        return _rows(self._instrument.arrays(library="np"))

    @cached_property
    def subarray(self):
        from .. import _pylast_lact_reader as native
        subarray = native.build_subarray(self._telescopes)
        self.activate_atmosphere()
        return subarray

    def activate_atmosphere(self):
        """Select this file's depth profile for the process-wide native Hillas model."""
        from .. import _pylast_lact_reader as native
        native.activate_atmosphere(self.run)

    @cached_property
    def _sizes(self):
        sizes = {row["tel_id"]: row["n_pixels"] for row in self._telescopes}
        if len(sizes) != len(self._telescopes) or any(n < 0 for n in sizes.values()):
            raise ValueError("Invalid telescope IDs or pixel counts")
        return sizes

    @cached_property
    def _offsets(self):
        # The writer orders by event_id, then tel_id. Check this invariant
        # before using prefix sums, including events with no telescope rows.
        e, t = self._events.keys, self._images.keys
        ids, tels = e["event_id"], t["tel_id"]
        if any(np.any(keys["run_id"] != self.run["run_id"]) for keys in (e, t)):
            raise ValueError("Row run_id differs from run metadata")
        n = self._events.tree["n_images"].array(library="np")
        if np.any(n < 0) or np.sum(n) != len(tels) or np.any(ids[1:] <= ids[:-1]):
            raise ValueError("Invalid event order or n_images")
        if not np.array_equal(t["event_id"], np.repeat(ids, n)):
            raise ValueError("tel_events keys disagree with events.n_images")
        same = t["event_id"][1:] == t["event_id"][:-1]
        if np.any(same & (tels[1:] <= tels[:-1])) or not np.isin(tels, list(self._sizes)).all():
            raise ValueError("Unknown, duplicated or unordered telescope IDs")
        return np.cumsum(np.r_[np.int64(0), n], dtype=np.int64)

    def _index(self, i):
        self._check_open()
        i = to_index(i)
        if i < 0:
            i += len(self)
        if not 0 <= i < len(self):
            raise IndexError(i)
        return i

    def _locate(self, event_id):
        self._check_open()
        event_id = to_index(event_id)
        ids = self._events.keys["event_id"]
        i = np.searchsorted(ids, event_id)
        if i == len(ids) or ids[i] != event_id:
            raise KeyError(event_id)
        return int(i)

    def by_id(self, event_id):
        return self[self._locate(event_id)]

    def get_triggered_tels(self, event_or_id):
        i = self._locate(getattr(event_or_id, "event_id", event_or_id))
        start, stop = self._offsets[i:i+2]
        return tuple(self._images.keys["tel_id"][start:stop].tolist())

    def get_observation_timing(self, event_or_id):
        """Return each readout's original simulation time origin in ns."""
        i = self._locate(getattr(event_or_id, "event_id", event_or_id))
        start, stop = self._offsets[i:i+2]
        return {row["tel_id"]: {"time_first_ns": row.get("time_first_ns", math.nan)}
                for row in self._images.rows(start, stop)}

    @property
    def sampling_interval_ns(self):
        return self.run.get("sampling_interval", math.nan)

    def get_pixel_timing(self, event_or_id):
        """Return saved times and zero-based samples keyed by tel_id, without rebasing."""
        i = self._locate(getattr(event_or_id, "event_id", event_or_id))
        if not self.has_images:
            return {}
        if i != self._timing_index:
            self._remember_timing(i, self.pixels(i))
        return {tid: {name: values.copy() for name, values in row.items()}
                for tid, row in self._timing.items()}

    def _remember_timing(self, index, pixels):
        # Avoid a second ROOT read when plotting or re-exporting a loaded event.
        keys = ("peak_time", "mean_time", "peak_sample")
        # Pre-v0.5 MC called an absolute extractor time "peak_time". Its
        # camera zero is missing. Leave the original vector available via pixels().
        if self.run["data_type"] == "mc" and "time_first_ns" not in self._images.names:
            keys = ("peak_sample",)
        self._timing = {tid: {key: row[key] for key in keys if key in row}
                        for tid, row in pixels.items()}
        self._timing_index = index

    def simulation_metadata(self):
        """Keep charge provenance and the sampling clock when re-exporting MC."""
        return {key: self.run[key] for key in ("calib_version", "sampling_interval",
                "mc_lact_sim_version", "mc_lact_sim_commit", "mc_config_id") if key in self.run}

    @cached_property
    def _pixel_order(self):
        return self._images.align(self._pixels)

    def pixels(self, index):
        """Return {tel_id: vector columns} for a single event, in ROOT units."""
        i = self._index(index)
        if not self.has_images:
            raise ValueError("Pixels unavailable. Supply image_file or open a merged file with read_images=True.")
        start, stop = self._offsets[i:i+2]
        if start == stop:
            return {}
        fields = [k for k in self._pixels.keys() if k not in self._images.keys]
        if self._pixel_order is None:
            rows = _rows(self._pixels.arrays(fields, entry_start=start, entry_stop=stop, library="np"))
        else:
            rows = [_rows(self._pixels.arrays(fields, entry_start=j, entry_stop=j+1, library="np"))[0]
                    for j in self._pixel_order[start:stop]]
        result = {}
        for tid, vectors in zip(self._images.keys["tel_id"][start:stop].tolist(), rows):
            if any(len(v) not in (0, self._sizes[tid]) for v in vectors.values()):
                raise ValueError(f"Pixel count differs from camera geometry for telescope {tid}")
            result[tid] = vectors
        return result

    def __getitem__(self, index):
        i = self._index(index)
        sizes = self._sizes
        start, stop = self._offsets[i:i+2]
        row, = self._events.rows(i, i+1)
        images = self._images.rows(start, stop)
        for image in images:
            image["n_pixels"] = sizes[image["tel_id"]]
        pixels = self.pixels(i) if self.has_images else {}
        self._remember_timing(i, pixels)
        from .. import _pylast_lact_reader as native

        event = native.build_event(self._native_run, row, images, pixels, self.has_images)
        if self.has_dl2 and self.run.get("reco_method"):
            methods = self.run["reco_method"].split(" + ")
            native.restore_dl2(event, methods, row, images)
        return event
