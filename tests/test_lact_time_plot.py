"""Exercise the camera timing plots with a four-pixel LACT readout."""
from types import SimpleNamespace as NS

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection

pytest.importorskip("ROOT")
from pylast.visualize import plot_time_images


@pytest.fixture
def readout():
    x, y = np.meshgrid([-.05, .05], [-.05, .05])
    geom = NS(pix_x=x.ravel(), pix_y=y.ravel(), pix_area=np.full(4, .01))
    tel = NS(optics=NS(equivalent_focal_length=8.), camera=NS(geometry=geom))
    charge = np.array([1., 8., 4., 1.])
    times = dict(peak_time=np.array([-2., 0., 2., np.nan]),
                 mean_time=np.array([-1., 1., 3., np.nan]))
    event = NS(event_id=42, dl0=NS(tels={0: NS(image=charge)}),
               simulation=NS(triggered_tels=[0], tels={0: NS(detector_image_pe=charge)}))
    source = NS(subarray=NS(tel_positions={0: [0., 0., 0.]}, tels={0: tel}),
                get_triggered_tels=lambda event: [0],
                get_pixel_timing=lambda event: {0: times})
    return source, event, times


@pytest.mark.parametrize("quantity, show_charge", [("peak_time", True), ("mean_time", False)])
def test_time_panels(readout, quantity, show_charge):
    source, event, times = readout
    result = plot_time_images(event, source=source, tel_id=0, quantity=quantity,
                              show_charge=show_charge, show=False)
    try:
        panels = [obj.get_array() for ax in np.atleast_1d(result["axes"]).flat
                  for obj in ax.collections if isinstance(obj, PolyCollection)]
        assert len(panels) == 1 + show_charge
        if show_charge:
            # A pixel can carry positive charge even when its waveform has no peak.
            np.testing.assert_equal(panels[0].filled(np.nan), event.dl0.tels[0].image)
        time = panels[-1]
        np.testing.assert_equal(np.ma.getmaskarray(time), [False, False, False, True])
        np.testing.assert_equal(time.filled(np.nan), times[quantity])
    finally:
        plt.close(result["figure"])


def test_missing_time_and_unknown_telescope(readout):
    source, event, times = readout
    with pytest.raises(ValueError):
        plot_time_images(event, source=source, tel_id=1, show=False)
    times["peak_time"][:] = np.nan
    with pytest.raises(ValueError):
        plot_time_images(event, source=source, tel_id=0, quantity="peak_time", show=False)


def test_measured_sample_zero_with_and_without_signal(readout):
    source, event, times = readout
    event.simulation = None
    event.dl0.tels[0].image[0] = 0
    times["peak_sample"] = np.array([0., 0., 9., np.nan])
    result = plot_time_images(event, source=source, quantity="peak_sample", show=False)
    shown = result["axes"][0].collections[0].get_array()
    np.testing.assert_equal(shown.filled(np.nan), [np.nan, 0., 9., np.nan])
