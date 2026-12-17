"""The selected gain's hardware flag follows the measured pixel into DL0."""
from array import array

import numpy as np
import pytest

ROOT = pytest.importorskip("ROOT")
from pylast.calib import LactRealCalibrator
from pylast.io import LactRealEventSource


@pytest.fixture(params=["eventShow", "waveforms"])
def measured(tmp_path, request):
    mapping = tmp_path / "map.csv"
    mapping.write_text("map_number,s_number,s_x,s_y,fee_id\n" + "".join(
        f"{i+1},{i+1},{25*(i%3)},{25*(i//3)},1\n" for i in range(9)))
    path = tmp_path / "measured.root"
    file = ROOT.TFile(str(path), "RECREATE")
    tree = ROOT.TTree(request.param, "")
    data = {}

    def branch(name, code, values):
        data[name] = array({"I":"i", "i":"I", "O":"b", "s":"H", "b":"B", "F":"f"}[code], values)
        size = f"[{len(values)}]" if len(values) > 1 else ""
        tree.Branch(name, data[name], f"{name}{size}/{code}")

    branch("event", "I", [1])
    branch("RabbitTime", "i", [1700000000])
    branch("Rabbittime", "i", [0])
    # Pixel 1 uses HG, pixel 2 uses LG. The latter exceeds the MC threshold.
    pixels, gains, peaks = [2, 1, 2, 1], [1, 0, 0, 1], [60, 4, 1500, 25]
    if request.param == "eventShow":
        branch("map_number", "I", pixels)
        branch("HG_LG", "O", gains)
        branch("base", "F", [0]*4)
        branch("amp", "F", peaks)
        branch("area", "F", peaks)
        branch("sat", "O", [0, 1, 1, 0])
        tree.Fill()
        data["event"][0] = 2
        data["sat"][2] = 0
        tree.Fill()
    else:
        branch("FEE_ID", "s", [1])
        branch("channel", "b", [1])
        branch("HG_LG", "O", [0])
        branch("waveform", "F", [0]*256)
        branch("sat", "O", [0])
        for event in (1, 2):
            data["event"][0] = event
            for pixel, gain, peak in zip(pixels, gains, peaks):
                data["channel"][0] = pixel
                data["HG_LG"][0] = gain
                data["sat"][0] = not gain and (pixel == 1 or event == 1)
                data["waveform"][100:106] = array("f", [peak]*6)
                tree.Fill()
    tree.Write()
    file.Close()
    return path, mapping


def test_selected_gain_saturation(measured):
    source = LactRealEventSource(*measured, config_str={"saturation_branch": "sat"})
    calibrate = LactRealCalibrator()
    for index, expected in enumerate((True, False)):
        event = source[index]
        assert event.c1.tels[0].saturation_mask.shape == (2, 9)
        calibrate(event)
        camera = event.dl0.tels[0]
        np.testing.assert_allclose(camera.image[:2], [10, 15300])
        np.testing.assert_array_equal(camera.saturation_mask, [False, expected] + [False]*7)
        assert camera.is_saturated is expected
        assert camera.n_saturated_pixels == int(expected)
        assert camera.saturation_threshold_pe is None


def test_no_saturation_configuration(measured):
    source = LactRealEventSource(*measured)
    event = source[0]
    LactRealCalibrator()(event)
    camera = event.dl0.tels[0]
    assert camera.saturation_mask is None
    assert camera.is_saturated is None
    assert camera.n_saturated_pixels is None
    assert camera.saturation_threshold_pe is None


def test_missing_flag_branch_is_not_an_unsaturated_image(measured):
    with pytest.raises(RuntimeError, match="Missing measured-data saturation branch"):
        LactRealEventSource(*measured, config_str={"saturation_branch": "absent"})


def test_reject_non_boolean_branch(measured):
    with pytest.raises(RuntimeError, match="event"):
        LactRealEventSource(*measured, config_str={"saturation_branch": "event"})
