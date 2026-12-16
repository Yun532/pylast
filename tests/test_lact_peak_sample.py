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
