"""Round-trip flat LACT products without external data or reconstruction models."""
import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

pytest.importorskip("ROOT")
uproot = pytest.importorskip("uproot")

from pylast.io import LactDataReader, LactDataWriter
from pylast.image import ImageProcessor


@pytest.fixture
def instrument():
    x, y = np.meshgrid([-.1, 0., .1], [-.1, 0., .1])
    geometry = NS(camera_name="LACT", cam_rotation=0., pix_x=x.ravel(),
                  pix_y=y.ravel(), pix_area=np.full(9, .01))
    optics = NS(equivalent_focal_length=8., effective_focal_length=8.1, mirror_area=29.)
    tel = NS(camera=NS(geometry=geometry), optics=optics)
    return NS(subarray=NS(tel_positions={2: [1., 2., 3.], 7: [4., 5., 6.]},
                          tels={2: tel, 7: tel}))


def event(eid):
    pointing = NS(array_altitude=1.2, array_azimuth=.4,
                  tels={i: NS(altitude=1.19, azimuth=.42) for i in [2, 7]})
    return NS(run_id=444, event_id=eid, simulation=None, is_led=False,
              rabbit_time=1771096454, rabbit_tick=75939103, pointing=pointing,
              dl0=NS(tels={}), dl1=NS(tels={}), dl2=None)


def camera(signal):
    h = NS(intensity=signal, x=-.004, y=.005, r=.0064, phi=2.24, psi=-.3,
           length=.003, width=.001, skewness=.2, kurtosis=1.4)
    params = NS(hillas=h, morphology=NS(n_pixels=2, n_islands=1),
                leakage=NS(intensity_width_2=.12))
    return NS(image=[1., 20., signal - 20.] + [0.] * 6, mask=[False, True, True] + [False] * 6,
              image_parameters=params, saturation_mask=[False, False, True] + [False] * 6,
              saturation_threshold_pe=70.)


@pytest.fixture
def products(instrument, tmp_path):
    zero = event(37)
    zero.dl0.tels[7] = NS(image=np.zeros(9))
    good = event(101)
    good.dl1.tels = {7: camera(120.), 2: camera(100.)}
    result = dict(selected_telescope_ids=[2, 7], reconstruction_valid=True,
                  reco_altitude_deg=68., reco_azimuth_deg=31., rec_energy_TeV=3.,
                  pid23_hadronness=.25, reco_core_x_m=-10., reco_core_y_m=15.,
                  telescope_results={2: dict(impact_m=45., energy_TeV=2., hadronness=.2),
                                     7: dict(impact_m=70., energy_TeV=4., hadronness=.3)})
    with LactDataWriter(instrument, tmp_path, output_mode="all") as writer:
        writer(event(17))
        writer(zero)
        writer(good, result)
    return writer.paths


@pytest.mark.parametrize("split", [False, True])
def test_read_events_and_cameras(products, split):
    options = dict(image_file=products["dl1_image"], dl2_file=products["dl2"]) if split else {}
    with LactDataReader(products["dl1" if split else "merged"], **options) as source:
        assert source.run["run_id"] == 444
        assert len(source) == 3
        assert [e.event_id for e in source] == [17, 37, 101]
        events = source.events(["event_id", "n_images", "n_images_valid", "energy"])
        assert events.n_images.tolist() == [0, 1, 2]
        assert events.n_images_valid.tolist() == [0, 0, 2]
        assert events.energy.iloc[2] == pytest.approx(3.)
        images = source.tel_events(["event_id", "tel_id", "intensity", "impact"])
        assert images.event_id.tolist() == [37, 101, 101]
        assert images.tel_id.tolist() == [7, 2, 7]
        np.testing.assert_equal(images.intensity.to_numpy(), [np.nan, 100., 120.])
        np.testing.assert_equal(images.impact.to_numpy(), [np.nan, 45., 70.])

        empty = source[0]
        assert source.get_triggered_tels(empty) == ()
        assert not empty.dl0.tels and not empty.dl1.tels
        zero = source[1]
        assert source.get_triggered_tels(zero) == (7,)
        assert not zero.dl1.tels
        np.testing.assert_array_equal(zero.dl0.tels[7].image, np.zeros(9))
        good = source.by_id(101)
        assert good.event_id == 101 and good.run_id == 444
        assert (good.rabbit_time, good.rabbit_tick) == (1771096454, 75939103)
        assert good.pointing.array_altitude == pytest.approx(1.2)
        assert good.pointing.tels[2].azimuth == pytest.approx(.42)
        np.testing.assert_equal(np.asarray(source.subarray.tel_positions[7]), [4., 5., 6.])
        cam = good.dl1.tels[7]
        np.testing.assert_equal(source.pixels(2)[7]["charge"], camera(120.).image)
        np.testing.assert_equal(cam.image, good.dl0.tels[7].image)
        assert cam.image[cam.mask].sum() == pytest.approx(120.)
        assert cam.n_saturated_pixels == 1 and cam.saturation_threshold_pe == 70.
        assert cam.image_parameters.hillas.psi == pytest.approx(-.3)
        assert cam.image_parameters.hillas.x == pytest.approx(-.004)
        assert cam.image_parameters.leakage.intensity_width_2 == pytest.approx(.12)
        direction = good.dl2.geometry["E20StereoDirection"]
        assert direction.is_valid and direction.alt == pytest.approx(np.radians(68.))
        assert good.dl2.energy["E20StereoEnergy"].estimate_energy == pytest.approx(3.)
        assert good.dl2.particle["PID23StereoParticle"].hadroness == pytest.approx(.25)


@pytest.mark.parametrize("product", ["dl1", "merged"])
def test_parameter_only(products, product):
    with LactDataReader(products[product], read_images=False, read_dl2=False) as source:
        good = source[2]
        assert good.dl0 is None and good.dl2 is None
        assert good.dl1.tels[2].image_parameters.hillas.intensity == pytest.approx(100.)
        with pytest.raises(ValueError, match="DL0"):
            ImageProcessor(source.subarray)(good)
        with pytest.raises(ValueError, match="Pixels"):
            source.pixels(2)
        with pytest.raises(IndexError):
            source[len(source)]
        with pytest.raises(KeyError):
            source.by_id(999)


def test_read_selected_tables_and_close(products):
    for name in ("user", "dl2"):
        with LactDataReader(products[name]) as source:
            assert source.events("event_id").event_id.tolist() == [17, 37, 101]
            assert source.tel_events("tel_id").tel_id.tolist() == [7, 2, 7]
            with pytest.raises(ValueError, match="DL1"):
                source[0]
        with pytest.raises(ValueError, match="closed"):
            source.events()


def test_simulation_truth_and_camera_time(instrument, tmp_path):
    ev = event(501)
    ev.is_led = None
    ev.dl1.tels[7] = camera(120.)
    ev.dl1.tels[7].peak_time = np.arange(9.) + 22.
    instrument.get_observation_timing = lambda eid: {7: dict(time_first_ns=20.)}
    shower = NS(energy=4.5, alt=1.2, az=.4, core_x=-3., core_y=7., shower_primary_id=1)
    ev.simulation = NS(shower=shower, shower_event_id=5, array_id=3,
                       tels={7: NS(true_image_pe=np.arange(9.), true_image_sum_pe=36.)})
    with LactDataWriter(instrument, tmp_path, output_mode="merged") as writer:
        writer(ev)
    with LactDataReader(writer.paths["merged"]) as source:
        restored = source[0]
        assert restored.simulation.shower.energy == pytest.approx(4.5)
        assert restored.simulation.shower.alt == pytest.approx(1.2)
        assert restored.simulation.shower_event_id == 5
        np.testing.assert_equal(restored.simulation.tels[7].true_image_pe, np.arange(9.))
        np.testing.assert_equal(source.pixels(0)[7]["peak_time"], np.arange(9.) + 2.)


@pytest.mark.parametrize("split", [False, True])
def test_direct_image_timing_round_trip(instrument, tmp_path, split):
    ev = event(501)
    ev.dl1.tels[7] = camera(120.)
    ev.simulation = NS(shower=NS(energy=4., alt=1.2, az=.4, shower_primary_id=1),
                       tels={7: NS(true_image_pe=np.arange(9.))})
    times = dict(peak_time=np.array([2., 6., 10.] + [np.nan] * 6, np.float32),
                 mean_time=np.array([3., 7., 11.] + [np.nan] * 6, np.float32),
                 peak_sample=np.array([5., 6., 7.] + [np.nan] * 6, np.float32))
    instrument.get_observation_timing = lambda eid: {7: dict(time_first_ns=-90.)}
    instrument.get_pixel_timing = lambda event: {7: times}
    meta = dict(sampling_interval=4., calib_version='{"charge":"LACT_sim observations.image_pe"}')
    with LactDataWriter(instrument, tmp_path, output_mode="all", metadata=meta) as writer:
        writer(ev)
    options = dict(image_file=writer.paths["dl1_image"]) if split else {}
    with LactDataReader(writer.paths["dl1" if split else "merged"], **options) as source:
        restored = source.by_id(501)
        np.testing.assert_equal(restored.simulation.tels[7].detector_image_pe, ev.dl1.tels[7].image)
        np.testing.assert_equal(restored.dl0.tels[7].peak_time, times["peak_time"])
        for k, expected in times.items():
            np.testing.assert_equal(source.get_pixel_timing(restored)[7][k], expected)
        with LactDataWriter(source, tmp_path / "again", output_mode="merged") as copy:
            copy(restored)
    with LactDataReader(copy.paths["merged"]) as reread:
        assert reread.run["sampling_interval"] == 4.
        assert reread.get_observation_timing(501)[7]["time_first_ns"] == -90.
        for k, expected in times.items():
            np.testing.assert_equal(reread.get_pixel_timing(501)[7][k], expected)


def test_reclean_repeats_hillas_pair_order(instrument, tmp_path):
    from pylast.reco import ShowerProcessor

    # Reuse the readout IDs of 1115 event 7303. Some share a hash bucket.
    ev = event(7303)
    camera_description = instrument.subarray.tels[2]
    for tid in [*range(12, 24), 34]:
        instrument.subarray.tels[tid] = camera_description
        instrument.subarray.tel_positions[tid] = [tid * 4., tid % 5 * 20., 0.]
        ev.pointing.tels[tid] = ev.pointing.tels[2]
        image = np.full((3, 3), 12.)
        image[tid % 3, :] += 20 + tid
        if tid % 2:
            image = image.T
        ev.dl0.tels[tid] = NS(image=image.ravel(), peak_time=np.zeros(9))
    with LactDataWriter(instrument, tmp_path, output_mode="merged") as writer:
        writer(ev)
    with LactDataReader(writer.paths["merged"]) as src:
        event_in = src[0]
        clean = ImageProcessor(src.subarray)
        hillas = ShowerProcessor(src.subarray, config_str=json.dumps({
            "GeometryReconstructionTypes": ["HillasReconstructor"],
            "HillasReconstructor": {"ImageQuery": "hillas_intensity > 0", "use_fake_hillas": False},
        }))
        orders = []
        for _ in range(2):
            clean(event_in)
            hillas(event_in)
            orders.append(list(event_in.dl2.geometry["HillasReconstructor"].telescopes))
        assert len(orders[0]) == len(ev.dl0.tels)
        assert orders[0] == orders[1]


@pytest.mark.parametrize("product, option", [("dl1_image", "image_file"), ("dl2", "dl2_file")])
def test_incompatible_fragment(instrument, products, tmp_path, product, option):
    with LactDataWriter(instrument, tmp_path, subrun_id=2) as writer:
        writer(event(17))
    with pytest.raises(ValueError):
        with LactDataReader(products["dl1"], **{option: writer.paths[product]}) as source:
            source[0]


def test_companion_key_order(products, tmp_path):
    """Reordered DL2 rows must not silently attach to a different camera."""
    path = tmp_path / "permuted.root"
    with uproot.open(products["dl2"]) as original, uproot.recreate(path) as out:
        for name in ("run", "events", "tel_events"):
            columns = original[name].arrays(library="ak", how=dict)
            out.mktree(name, {k: a[::-1] for k, a in columns.items()})
    with LactDataReader(products["dl1"], dl2_file=path) as source:
        np.testing.assert_equal(source.events("energy").energy.to_numpy(), [np.nan, np.nan, 3.])
        np.testing.assert_equal(source.tel_events("impact").impact.to_numpy(), [np.nan, 45., 70.])
        assert source.by_id(101).dl2.tels[7].estimate_energy == pytest.approx(4.)
