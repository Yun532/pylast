"""Test LACT readout flags without depending on an external production file."""
from array import array
import json

import numpy as np
import pytest

ROOT = pytest.importorskip("ROOT")
from pylast.io import LactEventSource
from pylast.image import ImageProcessor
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
    optics = ROOT.TTree("optics", "")
    focal_length = array("d", [8.])
    optics.Branch("effective_focal_length_m", focal_length, "effective_focal_length_m/D")
    optics.Fill()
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
    first, reference = array("d", [-60.]), array("d", [-59.])
    obs.Branch("time_first_ns", first, "time_first_ns/D")
    obs.Branch("reference_time_ns", reference, "reference_time_ns/D")
    ids = ROOT.std.vector("int")([14, 10, 11])
    detector = ROOT.std.vector("float")([10000, 7000, 6999])
    primary = ROOT.std.vector("float")([11000, 9200, 10500])
    obs.Branch("pixel_id", ids)
    obs.Branch("image_pe", detector)
    obs.Branch("image_primary_cherenkov_pe", primary)
    for i in range(2):
        tel[0], trigger[0] = i, 1 - i
        detector[0] = 10000 if i == 0 else 6999
        telescopes.Fill()
        obs.Fill()
    f.Write()
    f.Close()
    return str(path)


def test_image_pe_with_waveforms(simulation):
    # Give the waveform a different charge from the detector image and truth.
    with ROOT.TFile.Open(simulation, "UPDATE") as f:
        clock = ROOT.TTree("waveform_config", "")
        width = array("d", [4.])
        bins = array("i", [2])
        centers = ROOT.std.vector("double")([-2., 2.])
        clock.Branch("n_time_bins", bins, "n_time_bins/I")
        clock.Branch("time_bin_width_ns", width, "time_bin_width_ns/D")
        clock.Branch("time_centers_ns", centers)
        clock.Fill()
        tree = ROOT.TTree("waveforms", "")
        event, tel = array("q", [102]), array("i", [0])
        size = array("i", [9])
        ids = ROOT.std.vector("int")([14])
        times = ROOT.std.vector("unsigned short")([1])
        values = ROOT.std.vector("float")([3.5])
        tree.Branch("event_id", event, "event_id/L")
        tree.Branch("telescope_id", tel, "telescope_id/I")
        tree.Branch("n_pixels_camera", size, "n_pixels_camera/I")
        tree.Branch("n_time_bins", bins, "n_time_bins/I")
        reference = array("d", [-58.])
        tree.Branch("reference_time_ns", reference, "reference_time_ns/D")
        tree.Branch("pixel_id", ids)
        tree.Branch("time_bin", times)
        tree.Branch("pe", values)
        tree.Fill()
        f.Write()

    default = LactEventSource(simulation)
    original = default[0]
    assert original.dl0 is None
    assert original.r1.tels[0].waveform.sum() == 3.5
    src = LactEventSource(simulation, use_waveforms=False)
    event = src[0]
    assert event.r1 is None or not event.r1.tels
    assert list(event.dl0.tels) == [0]
    np.testing.assert_array_equal(event.dl0.tels[0].image, event.simulation.tels[0].detector_image_pe)
    assert event.dl0.tels[0].image[4] == 10000
    assert event.simulation.tels[0].true_image_pe[4] == 11000
    assert src.get_waveform_timing(event, 0) == {}
    assert src.simulation_metadata()["calib_version"] == "LACT_sim observations.image_pe"

    timed = LactEventSource(simulation, use_waveforms="timing")
    ev = timed[0]
    assert list(ev.dl0.tels) == [0]
    np.testing.assert_equal(ev.dl0.tels[0].image, event.dl0.tels[0].image)
    row = timed.get_pixel_timing(ev)[0]
    assert row["peak_sample"][4] == 1
    assert row["peak_time"][4] == row["mean_time"][4] == 4.
    assert all(np.isnan(col[0]) for col in row.values())
    assert timed.simulation_metadata()["sampling_interval"] == 4.


def test_timing_without_waveform_tree(simulation):
    src = LactEventSource(simulation, use_waveforms="timing")
    event = src[0]
    assert event.dl0.tels[0].image[4] == 10000
    assert not src.get_pixel_timing(event)[0]["mean_time"].size
    assert "sampling_interval" not in src.simulation_metadata()
    with pytest.raises(ValueError, match="use_waveforms"):
        LactEventSource(simulation, use_waveforms="time")


def test_preserve_default_threshold(simulation):
    src = LactEventSource(simulation)
    assert src.saturation_threshold_pe == 10000
    event = src[0]
    for level in (event.simulation.tels[0], event.dl0.tels[0]):
        assert level.saturation_threshold_pe == 10000
        assert level.n_saturated_pixels == 1
        np.testing.assert_array_equal(np.flatnonzero(level.saturation_mask), [4])
    assert event.simulation.tels[1].n_saturated_pixels == 0


def test_detector_threshold_and_truth(simulation):
    src = LactEventSource(simulation, saturation_threshold_pe=7000)
    assert src.saturation_threshold_pe == 7000
    event = src[0]
    camera = event.simulation.tels[0]
    for level in (camera, event.dl0.tels[0]):
        assert level.is_saturated is True
        assert level.n_saturated_pixels == 2
        assert level.saturation_threshold_pe == 7000
        assert level.saturation_mask.dtype == np.bool_
        np.testing.assert_array_equal(np.flatnonzero(level.saturation_mask), [0, 4])
    assert event.simulation.tels[1].n_saturated_pixels == 1  # untriggered
    assert _image_from_event(event, 0, "auto")[4] == 10000
    assert _image_from_event(event, 0, "truth")[4] == 11000
    high = LactEventSource(simulation, saturation_threshold_pe=8000)[0]
    for t in (0, 1):
        other = high.simulation.tels[t]
        assert other.saturation_threshold_pe == 8000
        assert other.n_saturated_pixels == 1 - t
        assert other.is_saturated == (t == 0)
        np.testing.assert_array_equal(np.flatnonzero(other.saturation_mask), [] if t else [4])
        np.testing.assert_array_equal(other.detector_image_pe, event.simulation.tels[t].detector_image_pe)


def test_optional_analysis_cap_and_exclusion(simulation):
    src = LactEventSource(simulation, saturation_threshold_pe=7000)
    event = src[0]
    original = event.simulation.tels[0].detector_image_pe.copy()
    truth = event.simulation.tels[0].true_image_pe.copy()
    triggered = list(event.simulation.triggered_tels)
    assert 0 in triggered

    def process(**config):
        ImageProcessor(src.subarray, config_str=json.dumps(config))(event)

    process()
    np.testing.assert_array_equal(event.simulation.tels[0].fake_image, original)
    raw_intensity = event.dl1.tels[0].image_parameters.hillas.intensity
    process(cap_saturated_pixels=True, exclude_saturated_pixels_at=3)
    camera = event.simulation.tels[0]
    np.testing.assert_array_equal(camera.fake_image, np.minimum(original, 7000))
    assert camera.fake_image_mask.size == 9
    dl1 = event.dl1.tels[0]
    assert dl1.n_saturated_pixels == 2 and dl1.saturation_threshold_pe == 7000
    np.testing.assert_array_equal(dl1.image, original)
    assert dl1.image_parameters.hillas.intensity == pytest.approx(raw_intensity - 3000)
    process(cap_saturated_pixels=True, exclude_saturated_pixels_at=2)
    assert 0 not in event.dl1.tels
    assert not camera.fake_image_mask.size
    assert not camera.image_parameters.hillas.intensity > 0
    assert list(event.simulation.triggered_tels) == triggered
    np.testing.assert_array_equal(camera.detector_image_pe, original)
    np.testing.assert_array_equal(camera.true_image_pe, truth)
    np.testing.assert_array_equal(event.dl0.tels[0].image, original)


@pytest.mark.parametrize("cut", [-1, 1.5])
def test_invalid_exclusion(simulation, cut):
    src = LactEventSource(simulation)
    with pytest.raises(ValueError, match="exclude_saturated_pixels_at"):
        ImageProcessor(src.subarray, config_str=json.dumps({"exclude_saturated_pixels_at": cut}))


@pytest.mark.parametrize("threshold", [0, -1, np.nan, np.inf])
def test_invalid_saturation_threshold(simulation, threshold):
    with pytest.raises(ValueError, match="saturation_threshold_pe"):
        LactEventSource(simulation, saturation_threshold_pe=threshold)
