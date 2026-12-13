"""Test LACT readout flags without depending on an external production file."""
from array import array

import numpy as np
import pytest

ROOT = pytest.importorskip("ROOT")
from pylast.io import LactEventSource
from pylast.visualize.event_visualizer import _image_from_event


@pytest.fixture
def simulation(tmp_path):
    path = tmp_path / "readout.root"
    f = ROOT.TFile(str(path), "RECREATE")
    config = ROOT.TTree("config", "")
    schema = ROOT.std.string("lact_event_root")
    version = array("i", [1])
    config.Branch("schema_name", schema)
    config.Branch("schema_version", version, "schema_version/I")
    config.Fill()
    pixels = ROOT.TTree("camera_pixels", "")
    pid, shape = array("i", [0]), array("i", [1])
    x, y, size = array("d", [0]), array("d", [0]), array("d", [.02])
    pixels.Branch("pixel_id", pid, "pixel_id/I")
    pixels.Branch("shape_code", shape, "shape_code/I")
    for name, value in (("x_m", x), ("y_m", y), ("size_m", size)):
        pixels.Branch(name, value, name + "/D")
    for i in range(9):
        pid[0], x[0], y[0] = i + 10, i % 3 * .02, i // 3 * .02
        pixels.Fill()
    telescopes = ROOT.TTree("telescopes", "")
    tel = array("i", [0])
    telescopes.Branch("telescope_id", tel, "telescope_id/I")
    obs = ROOT.TTree("observations", "")
    event, trigger = array("q", [102]), array("b", [1])
    obs.Branch("event_id", event, "event_id/L")
    obs.Branch("telescope_id", tel, "telescope_id/I")
    obs.Branch("triggered", trigger, "triggered/O")
    ids = ROOT.std.vector("int")([14, 10, 11])
    detector = ROOT.std.vector("float")([10000, 8000, 7999])
    primary = ROOT.std.vector("float")([11000, 9200, 10500])
    obs.Branch("pixel_id", ids)
    obs.Branch("image_pe", detector)
    obs.Branch("image_primary_cherenkov_pe", primary)
    for i in range(2):
        tel[0], trigger[0] = i, 1 - i
        detector[0] = 10000 - i
        telescopes.Fill()
        obs.Fill()
    f.Write()
    f.Close()
    return str(path)


def test_detector_threshold_and_truth(simulation):
    src = LactEventSource(simulation)
    event = src[0]
    camera = event.simulation.tels[0]
    assert camera.is_saturated is True
    assert camera.saturation_mask.dtype == np.bool_
    np.testing.assert_array_equal(np.flatnonzero(camera.saturation_mask), [4])
    np.testing.assert_array_equal(event.dl0.tels[0].saturation_mask, camera.saturation_mask)
    assert event.simulation.tels[1].is_saturated is False
    assert _image_from_event(event, 0, "auto")[4] == 10000
    assert _image_from_event(event, 0, "truth")[4] == 11000
    low = LactEventSource(simulation, saturation_threshold_pe=8000)[0]
    for t in (0, 1):
        other = low.simulation.tels[t]
        np.testing.assert_array_equal(np.flatnonzero(other.saturation_mask), [0, 4])
        np.testing.assert_array_equal(other.detector_image_pe, event.simulation.tels[t].detector_image_pe)


@pytest.mark.parametrize("threshold", [0, -1, np.nan, np.inf])
def test_invalid_saturation_threshold(simulation, threshold):
    with pytest.raises(ValueError, match="saturation_threshold_pe"):
        LactEventSource(simulation, saturation_threshold_pe=threshold)
