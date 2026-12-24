"""Check the writer's pixel selection without loading the native ROOT extensions."""

from pathlib import Path
from runpy import run_path
from types import SimpleNamespace as NS

import numpy as np


image_rows = run_path(str(Path(__file__).resolve().parents[1] /
                          "src/pylast/io/_lact_images.py"))["image_rows"]


def samples(c1, image, gains=None):
    dl0 = NS(image=np.asarray(image, dtype=np.float64))
    dl1 = NS(image=dl0.image.astype(np.float32), mask=np.ones(len(image), dtype=bool))
    event = NS(c1=NS(tels={0: c1}), dl0=NS(tels={0: dl0}), dl1=NS(tels={0: dl1}),
               r1=None if gains is None else NS(tels={0: NS(gain_selection=gains)}))
    return image_rows(event, write_images=True)[1][0]["peak_sample"]


def test_eventshow_selected_gain_and_ambiguous_pixels():
    # The first pair of charges is identical after casting to DL1 float32.
    c1 = NS(pe=[[1., 3., 0., 2., 4., 1.], [1.00000001, 4., 0., 2., 4., 0.]],
            peak_sample=[[6, 7, 8, 9, 10, 11], [16, 17, 18, 19, 10, 21]],
            valid=[[True] * 6, [True] * 5 + [False]],
            count_to_pe=[[1., 1., 0., 1., 1., 1.], [1.] * 6])
    result = samples(c1, [1.00000001, 3., 0., 2., 4., 0.])
    np.testing.assert_equal(result, [16, 7, 18, np.nan, 10, np.nan])
    assert result.dtype == np.float32


def test_eventshow_without_peakpos_or_gain_evidence():
    c1 = NS(peak_sample=[[8], [19]])
    assert samples(c1, [1.]).size == 0
    c1.pe, c1.valid, c1.count_to_pe = [[1.], [2.]], [[True], [True]], [[1.], [1.]]
    assert samples(c1, [3.]).size == 0
    c1.peak_sample = [[np.nan], [np.nan]]
    assert samples(c1, [1.]).size == 0


def test_waveform_r1_selection_takes_precedence():
    c1 = NS(peak_sample=[[8, 7, 6], [18, 17, 16]])
    np.testing.assert_equal(samples(c1, [0., 0., 0.], [1, 0, -1]), [18, 7, np.nan])


def test_simulated_peak_and_mean_have_per_camera_origins():
    # Sample centers are relative to the waveform reference. That reference
    # need not be the first photoelectron. The extraction has already run.
    r1 = NS(waveform=np.array([[0., 3., 1.], [0., 0., 0.]]))
    dl0 = NS(image=[4., 0.], peak_time=np.array([-57., np.nan]))
    image = NS(image=[4., 0.], peak_time=[19., np.nan])
    event = NS(event_id=42, simulation=NS(tels={1: NS(), 2: NS()}),
               r1=NS(tels={1: r1}), dl0=NS(tels={1: dl0, 2: image}))
    source = NS(get_observation_timing=lambda eid: {
        1: dict(time_first_ns=-60., reference_time_ns=-58.),
        2: dict(time_first_ns=17.)},
        get_waveform_timing=lambda eid, tid: dict(time_centers_ns=[-4., 0., 4.]))
    images, pixels = image_rows(event, source=source, write_images=True)
    assert [images[i]["time_first_ns"] for i in (1, 2)] == [-60., 17.]
    np.testing.assert_equal(pixels[1]["peak_sample"], [1., np.nan])
    np.testing.assert_equal(pixels[1]["peak_time"], [2., np.nan])
    np.testing.assert_equal(pixels[1]["mean_time"], [3., np.nan])
    np.testing.assert_equal(pixels[2]["peak_time"], [2., np.nan])
    assert not pixels[2]["mean_time"].size
    assert not pixels[2]["peak_sample"].size
    np.testing.assert_equal(dl0.peak_time, [-57., np.nan])
    np.testing.assert_equal(pixels[1]["charge"], [4., 0.])


def test_missing_origin_does_not_silently_change_time_reference():
    event = NS(event_id=7, simulation=NS(tels={1: NS()}),
               dl0=NS(tels={1: NS(image=[2.], peak_time=[-8.])}))
    images, pixels = image_rows(event, source=NS(), write_images=True)
    assert np.isnan(images[1]["time_first_ns"])
    assert np.isnan(pixels[1]["peak_time"][0])
    assert not pixels[1]["mean_time"].size


def test_image_pe_with_waveform_timing_only():
    # Same peak in the first two bins: take the first. Negative weights are
    # ignored. An image_pe-only pixel has no measured pulse time.
    wave = [[3., 3., -2.], [0., 0., 2.], [0., -1., 0.]]
    dl0 = NS(image=[100., 2., 1.], peak_time=[987., 999., 1000.])
    ev = NS(event_id=7, simulation=NS(tels={0: NS()}),
            dl0=NS(tels={0: dl0}), r1=NS(tels={0: NS(waveform=wave)}))
    src = NS(use_waveforms="timing",
             get_observation_timing=lambda eid: {0: dict(time_first_ns=12.)},
             get_waveform_timing=lambda *a, **kw: dict(reference_time_ns=14.,
                                                       time_centers_ns=[-4., 0., 4.]))
    row = image_rows(ev, source=src, write_images=True)[1][0]
    np.testing.assert_equal(row["charge"], dl0.image)
    np.testing.assert_equal(row["peak_sample"], [0., 2., np.nan])
    np.testing.assert_equal(row["peak_time"], [-2., 6., np.nan])
    np.testing.assert_equal(row["mean_time"], [0., 6., np.nan])


def test_measured_time_is_relative_to_waveform_start():
    ev = NS(dl0=NS(tels={0: NS(image=[1., 2.], peak_time=[0., 8.])}))
    row = image_rows(ev, write_images=True)[1][0]
    np.testing.assert_equal(row["peak_time"], [0., 8.])
    assert not row["mean_time"].size
