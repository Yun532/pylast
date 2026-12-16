"""Small, streaming PyROOT backend. Buffers live as long as their branches."""

from math import nan

import numpy as np

from ._lact_schema import branches

_TYPES = {"I": np.int32, "L": np.int64, "S": np.int16, "B": np.int8,
          "F": np.float32, "D": np.float64, "O": np.bool_}
_VECTOR = {"vf": ("float", np.float32), "vb": ("bool", np.bool_)}


class _Tree:
    def __init__(self, root, name, fields):
        self.tree = root.TTree(name, name)
        self.columns = []
        for key, kind in fields.items():
            if kind == "str":
                buffer = root.std.string()
                self.tree.Branch(key, buffer)
                default = ""
            elif kind in _VECTOR:
                buffer = root.std.vector(_VECTOR[kind][0])()
                self.tree.Branch(key, buffer)
                default = ()
            else:
                buffer = np.zeros(1, dtype=_TYPES[kind])
                self.tree.Branch(key, buffer, f"{key}/{kind}")
                default = nan if kind in ("F", "D") else False if kind == "O" else -1
            self.columns.append((key, kind, buffer, default))

    def fill(self, row):
        for key, kind, buffer, default in self.columns:
            value = row.get(key, default)
            if kind == "str":
                buffer.assign(str(value))
            elif kind in _VECTOR:
                if len(value):
                    data = np.ascontiguousarray(value, dtype=_VECTOR[kind][1])
                    buffer.swap(type(buffer)(data))
                else:
                    buffer.clear()
            else:
                buffer[0] = value
        if self.tree.Fill() < 0:
            raise OSError(f"Failed to fill {self.tree.GetName()}")


class RootProduct:
    """One output file with its own trees, counters and LED policy."""

    def __init__(self, root, path, product, write_images, telescopes):
        self.user = product == "user"
        self.n_events = self.n_tel_events = 0
        # Do not change the current ROOT directory of the caller's event source.
        with root.TDirectory.TContext():
            self.file = root.TFile.Open(str(path), "CREATE")
            if not self.file or self.file.IsZombie():
                raise OSError(f"Could not open {path}")
            try:
                self.file.SetCompressionSettings(505)
                self.trees = {name: _Tree(root, name, fields)
                              for name, fields in branches(product, write_images).items()}
                if "telescopes" in self.trees:
                    for row in telescopes:
                        self.trees["telescopes"].fill(row)
            except BaseException:
                self.file.Close()
                raise

    def append(self, event, images, pixels):
        if self.user and event["is_led"] == 1:
            return
        if "events" in self.trees:
            self.trees["events"].fill(event)
        if "tel_events" in self.trees:
            for row in images:
                self.trees["tel_events"].fill(row)
        if "pixels" in self.trees:
            for row in pixels:
                self.trees["pixels"].fill(row)
        self.n_events += 1
        self.n_tel_events += len(images)

    def finish(self, metadata):
        self.trees["run"].fill(dict(metadata, n_events=self.n_events, n_tel_events=self.n_tel_events))
        for tree, major, minor in (("events", "run_id", "event_id"),
                                   ("tel_events", "event_id", "tel_id")):
            if tree in self.trees:
                t = self.trees[tree].tree
                if t.GetEntries() and t.BuildIndex(major, minor) < 0:
                    raise OSError(f"Could not index {tree}")
        if self.file.Write() <= 0 or self.file.TestBit(self.file.kWriteError):
            raise OSError(f"Failed to write {self.file.GetName()}")
        self.file.Close()

    def abort(self):
        if self.file.IsOpen():
            self.file.Close()
