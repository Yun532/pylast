"""Exercise the public LACT writer with small, deterministic camera events."""
import json
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

pytest.importorskip("ROOT")
uproot = pytest.importorskip("uproot")

from pylast.io import LactDataWriter


@pytest.fixture
def source():
    geometry = NS(camera_name="test", pix_x=[-0.1, 0.1], pix_y=[0., 0.], pix_area=[0.01, 0.01])
    telescope = NS(camera=NS(geometry=geometry), optics=NS(effective_focal_length=8.))
    return NS(subarray=NS(tel_positions={7: [1., 2., 3.]}, tels={7: telescope}))


def event(eid, led=False):
    camera = NS(image=[9., 2.], mask=[True, False], peak_time=[4., 5.],
                image_parameters=NS(hillas=NS(intensity=9., width=np.radians(0.1))))
    pointing = NS(array_altitude=1.2, array_azimuth=0.4, tels={7: NS(altitude=1.2, azimuth=0.4)})
    return NS(run_id=444, event_id=eid, simulation=None, is_led=led,
              rabbit_time=1771096454, rabbit_tick=eid, pointing=pointing,
              dl0=None, dl1=NS(tels={7: camera}), dl2=None)


OPTIONS = dict(run_id=444, subrun_id=2, reco_version="v3")
STEM = "run000444.0002"


@pytest.mark.parametrize("write_images", [True, False])
def test_saturation_metadata_and_original_charge(source, tmp_path, write_images):
    known = event(11)
    camera = known.dl1.tels[7]
    camera.image = [8500., 2.]
    camera.saturation_mask = [True, False]
    camera.saturation_threshold_pe = 7000.
    hardware = event(12)
    hardware.dl1.tels[7].saturation_mask = [False, False]
    with LactDataWriter(source, tmp_path, output_mode="all",
                        write_images=write_images, **OPTIONS) as writer:
        writer(known)
        writer(hardware)
        writer(event(13))
    for product in ("dl1", "merged", "user"):
        with uproot.open(writer.paths[product]) as root:
            assert root["tel_events/saturated"].array().to_list() == [1, 0, -1]
            assert root["tel_events/n_saturated_pixels"].array().to_list() == [1, 0, -1]
            np.testing.assert_equal(root["tel_events/saturation_threshold_pe"].array(library="np"),
                                    [7000., np.nan, np.nan])
    if write_images:
        for product in ("dl1_image", "merged", "user"):
            with uproot.open(writer.paths[product]) as root:
                assert root["pixels/saturation_mask"].array().to_list() == [
                    [True, False], [False, False], []]
                assert root["pixels/charge"].array()[0].to_list() == [8500., 2.]


def test_camera_clock_in_split_merged_and_user(source, tmp_path):
    sim = event(11)
    sim.simulation = NS(shower=NS(alt=1.2, az=.4))
    sim.dl0 = NS(tels={7: NS(image=[4., 0.], peak_time=[-57., np.nan])})
    sim.r1 = NS(tels={7: NS(waveform=np.array([[0., 3., 1.], [0., 0., 0.]]))})
    source.get_observation_timing = lambda eid: {7: dict(time_first_ns=-60., reference_time_ns=-60.)}
    source.get_waveform_timing = lambda eid, tid: dict(time_centers_ns=[-2., 2., 6.])
    with LactDataWriter(source, tmp_path, output_mode="all", **OPTIONS) as writer:
        writer(sim)
    for product in ("dl1_image", "merged", "user"):
        with uproot.open(writer.paths[product]) as root:
            np.testing.assert_equal(root["pixels/peak_time"].array()[0].to_numpy(), [2., np.nan])
            np.testing.assert_equal(root["pixels/mean_time"].array()[0].to_numpy(), [3., np.nan])
    for product in ("dl1", "merged", "user"):
        with uproot.open(writer.paths[product]) as root:
            assert root["tel_events/time_first_ns"].array().to_list() == [-60.]


def test_all_modes_preserve_rejected_mono_and_filter_led(source, tmp_path):
    mono = event(11)
    # Native mono validity can track final acceptance even for a finite reconstruction.
    geometry = NS(alt=1.2, az=0.41, is_valid=False, telescopes=[7])
    energy = NS(estimate_energy=2.6, energy_valid=False, telescopes=[7])
    mono.dl2 = NS(geometry={"PortableMonoDirection": geometry}, energy={"PortableMonoEnergy": energy})
    result = dict(event_id=11, telescope_id=7, reconstruction_valid=True, image_cut_pass=True,
                  energy_reco_GeV=2600., disp_reco_deg=-0.9, pid_gamma_score=0.4,
                  pid_threshold_gamma_score=0.7, quality_pass=True, pass_pid=False, accepted=False,
                  model_manifest_sha256="a" * 64)
    with LactDataWriter(source, tmp_path, output_mode="all", write_images=True, **OPTIONS) as writer:
        writer(mono, result)
        writer(event(12, led=True))

    with uproot.open(tmp_path / f"merged/v3/{STEM}.merged.root") as merged:
        assert set(merged.keys(cycle=False)) == {"run", "telescopes", "events", "tel_events", "pixels"}
        assert merged["run/model_hash"].array().to_list() == ["a" * 64]
        rows = merged["events"].arrays(library="np")
        assert rows["event_id"].tolist() == [11, 12]
        assert rows["time_ns"][0] == 1771096454000000088
        assert np.isfinite(rows["mjd_utc"]).all()
        for column in ("pointing_ra", "pointing_dec", "ra", "dec"):
            assert np.isnan(rows[column]).all()  # No site supplied.
        assert rows["reco_valid"][0] and rows["energy"][0] == pytest.approx(2.6)
        assert rows["passed"].tolist() == [0, -1]
        assert rows["pass_gammaness"].tolist() == [0, -1]
        assert merged["tel_events/disp"].array()[0] == pytest.approx(-0.9)
        assert merged["pixels/clean_mask"].array()[0].to_list() == [True, False]
        # All split columns must agree, including vector contents, strings and NaNs.
        found = set()
        for product in ("dl1", "dl2", "dl1_image"):
            directory = "dl2/v3" if product == "dl2" else product
            with uproot.open(tmp_path / directory / f"{STEM}.{product}.root") as split:
                for tree in split.keys(cycle=False):
                    for branch in split[tree].keys():
                        key = f"{tree}/{branch}"
                        found.add(key)
                        np.testing.assert_equal(split[key].array().to_list(), merged[key].array().to_list())
        assert found == {f"{t}/{b}" for t in merged.keys(cycle=False) for b in merged[t].keys()}

    with uproot.open(tmp_path / f"user/v3/{STEM}.user.root") as user:
        assert user["run/n_events"].array().to_list() == [1]
        for table in ("events", "tel_events", "pixels"):
            assert user[f"{table}/event_id"].array().to_list() == [11]
        assert "quality_proxy" not in user["events"]
        assert user["events/passed"].array().to_list() == [0]


def test_utc_and_pointing_independent_of_reconstruction(source, tmp_path):
    from astropy.coordinates import EarthLocation
    from astropy.time import Time

    # Pointing log and Rabbit timestamp for the measured event 225062.
    config = Path(__file__).resolve().parents[1] / "config/real_data.json"
    obs = json.loads(config.read_text(encoding="utf-8"))["site"]
    site = EarthLocation.from_geodetic(obs["longitude_deg"], obs["latitude_deg"], obs["height_m"])
    measured = event(225062)
    measured.rabbit_tick = 75939103
    measured.pointing.array_altitude = np.deg2rad(70.02856996)
    measured.pointing.array_azimuth = np.deg2rad(253.30403755)
    result = dict(selected_telescope_ids=[7], reconstruction_valid=True,
                  reco_altitude_deg=69.82859, reco_azimuth_deg=255.47270)
    led = event(225063, led=True)
    led.pointing = measured.pointing
    led.rabbit_tick = measured.rabbit_tick + 1
    no_pointing = event(225064)
    no_pointing.pointing = None
    no_time = event(225065)
    no_time.rabbit_time = None
    with LactDataWriter(source, tmp_path, output_mode="all", location=site,
                        metadata={"site_approximate": obs["approximate"]}, **OPTIONS) as writer:
        writer(measured, result)
        writer(led)
        writer(no_pointing)
        writer(no_time)

    with uproot.open(writer.paths["merged"]) as merged:
        run = merged["run"].arrays(library="np")
        assert run["site_lat"][0] == pytest.approx(29.3576555556, rel=0, abs=1e-9)
        assert run["site_lon"][0] == pytest.approx(100.1387944444, rel=0, abs=1e-9)
        assert run["site_alt"][0] == 4410.
        assert run["site_approximate"][0] == 1
        rows = merged["events"].arrays(library="np")
        assert rows["mjd_utc"].dtype == np.float64
        assert rows["time_ns"][:2].tolist() == [1771096454607512824, 1771096454607512832]
        sec, subsec = np.divmod(rows["time_ns"][:2], 1_000_000_000)
        assert sec.tolist() == [1771096454, 1771096454]
        assert (subsec % 8 == 0).all()
        assert (subsec // 8).tolist() == [75939103, 75939104]
        utc = Time("2026-02-14T19:13:37.607512824", scale="utc")
        assert rows["mjd_utc"][0] == pytest.approx(utc.mjd, rel=0, abs=1e-11)
        assert np.isfinite(rows["mjd_utc"][:3]).all() and np.isnan(rows["mjd_utc"][3])
        for key, expected in (("pointing_ra", 152.32835), ("pointing_dec", 22.17055)):
            np.testing.assert_allclose(rows[key][:2], expected, atol=0.0001, rtol=0)
            assert np.isnan(rows[key][2:]).all()
        for key, expected in (("ra", 151.79282), ("dec", 22.76127)):
            assert rows[key][0] == pytest.approx(expected, rel=0, abs=0.0001)
            assert np.isnan(rows[key][1:]).all()
    for kind in ("dl1", "user"):
        with uproot.open(writer.paths[kind]) as product:
            indices = [0, 2, 3] if kind == "user" else [0, 1, 2, 3]
            for key in ("mjd_utc", "pointing_ra", "pointing_dec"):
                np.testing.assert_equal(product[f"events/{key}"].array(library="np"), rows[key][indices])


@pytest.mark.parametrize("kind, use_csv, name, root_id, expected_site", [
    ("mono", False, None, 7, (102., 32.)),       # Public default: ROOT by tel_id.
    ("mono", True, None, 7, (103., 33.)),        # Private default: CSV by tel_id.
    ("mono", True, "Test-B", 7, (104., 34.)),    # Explicit device identity overrides CSV ID.
    ("mono", True, "Unknown", 7, (102., 32.)),   # Never guess a mismatched CSV name.
    ("mono", True, "Unknown", 9, None),          # Neither table matches: array center.
    ("native", True, "Test-B", 7, (104., 34.)),
    ("led", True, "Test-B", 7, (104., 34.)),
    ("stereo", True, "Test-B", 7, None),         # One readout does not imply mono.
])
def test_telescope_coordinate_priority(source, tmp_path, kind, use_csv, name, root_id, expected_site):
    from astropy import units as u
    from astropy.coordinates import AltAz, EarthLocation, SkyCoord
    from astropy.time import Time
    from astropy.utils import iers

    source.telescope_id = 7
    source.input_filename = str(tmp_path / "input.root")
    with uproot.recreate(source.input_filename) as root:
        tree = root.mktree("telescopes", {"tel_id": "int32", "longitude_deg": "float64",
                                        "latitude_deg": "float64"})
        tree.extend({"tel_id": [6, root_id], "longitude_deg": [101., 102.], "latitude_deg": [31., 32.]})
    csv = tmp_path / "private.csv"
    csv.write_text("tel_id,telescope_name,latitude_deg,longitude_deg\n"
                   "7,Test-A,33,103\n8,Test-B,34,104\n", encoding="utf-8")
    center = EarthLocation.from_geodetic(100.1387944444, 29.3576555556, 4410.)
    options = {"telescope_coordinates": csv} if use_csv else {}
    if name:
        options["telescope_names"] = {7: name}

    ev = event(15, led=kind == "led")
    result = None
    if kind in ("mono", "native"):
        geometry = NS(alt=1.1, az=0.5, is_valid=True, telescopes=[7])
        ev.dl2 = NS(geometry={"PortableMonoDirection": geometry})
        if kind == "mono":
            result = dict(telescope_id=7, reconstruction_valid=True)
    elif kind == "stereo":
        result = dict(selected_telescope_ids=[7], reconstruction_valid=True,
                      reco_altitude_deg=np.degrees(1.1), reco_azimuth_deg=np.degrees(0.5))
    with LactDataWriter(source, tmp_path, output_mode="merged", location=center, **options) as writer:
        writer(ev, result)

    with uproot.open(writer.paths["merged"]) as root:
        run = root["run"].arrays(library="np")
        assert run["site_lon"][0] == pytest.approx(center.lon.deg)
        assert run["site_lat"][0] == pytest.approx(center.lat.deg)
        assert run["site_alt"][0] == 4410.
        assert csv.name not in str(run) and "Test-B" not in str(run)
        assert {"latitude_deg", "longitude_deg", "height_m", "telescope_name"}.isdisjoint(root["telescopes"].keys())
        assert [root[f"telescopes/pos_{axis}"].array()[0] for axis in "xyz"] == [1., 2., 3.]
        rows = root["events"].arrays(library="np")
    site = center if expected_site is None else EarthLocation.from_geodetic(*expected_site, 4410.)
    with iers.conf.set_temp("auto_download", False):
        time = Time(ev.rabbit_time, ev.rabbit_tick * 8e-9, format="unix_tai", scale="tai")
        frame = AltAz(obstime=time, location=site, pressure=0 * u.hPa)
        sky = SkyCoord(alt=[1.2, 1.1], az=[0.4, 0.5], unit=u.rad, frame=frame).icrs
    for key, expected in (("ra", sky.ra.deg), ("dec", sky.dec.deg)):
        assert rows["pointing_" + key][0] == pytest.approx(expected[0], abs=0.0001, rel=0)
        if kind == "led":
            assert np.isnan(rows[key][0])
        else:
            assert rows[key][0] == pytest.approx(expected[1], abs=0.0001, rel=0)


def test_named_root_position_and_public_center(source, tmp_path):
    from pylast.io import TelescopeLocations

    source.input_filename = str(tmp_path / "named.root")
    with uproot.recreate(source.input_filename) as f:
        tree = f.mktree("telescopes", {"telescope_id": "int32", "telescope_name": "string",
                                        "longitude_deg": "float64", "latitude_deg": "float64",
                                        "height_m": "float64"})
        tree.extend(dict(telescope_id=[2], telescope_name=["Example"], longitude_deg=[101.],
                         latitude_deg=[32.], height_m=[4020.]))
    private = tmp_path / "positions.csv"
    private.write_text("tel_id,telescope_name,latitude_deg,longitude_deg\n2,Example,35,104\n")
    sites = TelescopeLocations(source, telescope_coordinates=private, telescope_names={7: "Example"})
    for tid in (2, 7):
        assert sites.for_telescope(tid).lon.deg == pytest.approx(101.)
        assert sites.for_telescope(tid).height.to_value("m") == pytest.approx(4020.)
    assert sites.for_telescope(9) is sites.center
    assert sites.center.lon.deg == pytest.approx(100.1387944444, abs=1e-9)
    assert sites.center.lat.deg == pytest.approx(29.3576555556, abs=1e-9)
    assert sites.center.height.to_value("m") == pytest.approx(4410.)


def test_utc_leap_second_without_site(source, tmp_path):
    from astropy.time import Time

    ev = event(1)
    ev.rabbit_time, ev.rabbit_tick = 1483228836, 0
    with LactDataWriter(source, tmp_path, output_mode="merged", **OPTIONS) as writer:
        writer(ev)
    with uproot.open(writer.paths["merged"]) as root:
        utc = Time("2016-12-31T23:59:60", scale="utc")
        assert root["events/mjd_utc"].array()[0] == pytest.approx(utc.mjd, rel=0, abs=1e-11)


def test_simulation_without_images(source, tmp_path):
    mc = event(30)
    mc.rabbit_time = mc.rabbit_tick = mc.is_led = None
    shower = NS(energy=4.5, alt=1.2, az=0.4, core_x=3., core_y=4., h_first_int=2e4,
                x_max=380., shower_primary_id=1)
    mc.simulation = NS(shower=shower, shower_event_id=5, array_id=3, tels={},
                       area_weight_m2=75., has_explicit_area_weight=True)
    with LactDataWriter(source, tmp_path, output_mode="all", write_images=False, **OPTIONS) as writer:
        writer(mc)
    assert not list(tmp_path.rglob("*.dl1_image.root"))
    for mode in ("merged", "user"):
        with uproot.open(tmp_path / mode / "v3" / f"{STEM}.{mode}.root") as root:
            assert "pixels" not in root
            assert root["run/data_type"].array().to_list() == ["mc"]
            assert root["events/mc_energy"].array().to_list() == [4.5]
            for column in ("time", "mjd_utc", "pointing_ra", "pointing_dec"):
                assert np.isnan(root[f"events/{column}"].array()[0])
            assert root["events/passed"].array().to_list() == [-1]
    with uproot.open(tmp_path / f"dl1/{STEM}.dl1.root") as dl1:
        assert dl1["events/mc_shower_id"].array().to_list() == [5]
        assert dl1["events/mc_area_weight_m2"].array().to_list() == [75.]


@pytest.mark.parametrize("mode", ["split", "merged", "user"])
def test_single_output_mode(mode, source, tmp_path):
    with LactDataWriter(source, tmp_path, output_mode=mode, write_images=False, **OPTIONS) as writer:
        writer(event(40))
    products = {p.name.split(".")[-2] for p in tmp_path.rglob("*.root")}
    assert products == ({"dl1", "dl2"} if mode == "split" else {mode})


def test_duplicate_event_and_existing_file(source, tmp_path):
    with pytest.raises(ValueError, match="event_id"):
        with LactDataWriter(source, tmp_path / "duplicate", output_mode="merged", **OPTIONS) as writer:
            writer(event(40))
            writer(event(40))
    assert not list((tmp_path / "duplicate").rglob("*.root"))
    existing = tmp_path / f"merged/v3/{STEM}.merged.root"
    existing.parent.mkdir(parents=True)
    existing.write_bytes(b"existing data")
    with pytest.raises(FileExistsError):
        with LactDataWriter(source, tmp_path, output_mode="merged", **OPTIONS) as writer:
            writer(event(41))
    assert existing.read_bytes() == b"existing data"


def test_run_metadata_and_readout_counts(source, tmp_path):
    from pylast.io.LactEventSource import _simulation_metadata

    config = "nsb.enabled=false\noutput.lact_root_path=/tmp/a\ntrigger.pe=10\n"
    metadata = _simulation_metadata("v1-4-g75b5fc3-dirty", config)
    other = _simulation_metadata("source-tree", config.replace("/tmp/a", "/tmp/b"))
    assert other == {"mc_config_id": metadata["mc_config_id"]}
    assert other != _simulation_metadata("", config.replace("pe=10", "pe=12"))
    source.simulation_metadata = lambda: metadata
    first = event(1)
    first.simulation = NS(shower=NS(alt=1.2, az=.4))
    second = event(2)
    second.simulation = first.simulation
    second.dl0, second.dl1 = NS(tels={7: NS(image=[1., 0.])}), None
    with LactDataWriter(source, tmp_path, output_mode="merged", **OPTIONS,
                        metadata=dict(atmosphere=r"C:\simulation\profile.dat",
                                      mc_corsika_version="7.7410")) as writer:
        writer(first)
        writer(second)
    with uproot.open(writer.paths["merged"]) as root:
        run = root["run"].arrays(library="np")
        assert {"software", "software_commit"}.isdisjoint(run)
        assert run["format_version"][0] == "0.6"
        assert run["atmosphere"][0] == "profile.dat"
        assert run["mc_corsika_version"][0] == "7.7410"
        assert run["mc_lact_sim_version"][0] == "v1-4-g75b5fc3-dirty"
        assert run["mc_lact_sim_commit"][0] == "75b5fc3"
        assert run["mc_config_id"][0] == metadata["mc_config_id"]
        assert root["events/n_images"].array().to_list() == [1, 1]
        assert root["events/n_images_valid"].array().to_list() == [1, 0]
        assert root["tel_events/image_valid"].array().to_list() == [True, False]
        assert root["pixels"].num_entries == 2


def test_failure_reasons_and_mono_release(source, tmp_path):
    missing = event(1)
    missing.dl1 = None
    mono = dict(telescope_id=7, reconstruction_valid=False, image_cut_pass=False,
                model_candidate_id="release_v3", group="36tel_z20", branch="fixed")
    with LactDataWriter(source, tmp_path, output_mode="all", **OPTIONS,
                        metadata={"calib_version": "20260214_led_cal.root"}) as writer:
        writer(missing)
        writer(event(2), mono)
        writer(event(3), dict(mono, reason="missing_pointing"))
        writer(event(4, led=True))
    with uproot.open(writer.paths["merged"]) as root:
        assert root["events/reco_status"].array().to_list() == [1, 6, 5, -1]
        assert root["events/reco_reason"].array().to_list() == [
            "no_valid_image", "mono_image_cut_failed", "missing_pointing", "led_skipped"]
        assert root["run/calib_version"].array()[0] == "20260214_led_cal.root"
        assert root["run/cut_version"].array()[0] == "release_v3/36tel_z20/fixed"


def test_failed_hillas_and_stereo_predictions():
    from pylast.io._lact_reco import reco_rows

    ev = event(5)
    ev.dl2 = NS(geometry={"HillasReconstructor": NS(is_valid=False)})
    assert reco_rows(ev, None, n_valid=1)[0]["reco_status"] == 1
    assert reco_rows(ev, None, n_valid=2)[0]["reco_status"] == -1
    row, _, _ = reco_rows(ev, None, n_valid=2, hillas_query=lambda _: False)
    assert (row["image_cut_pass"], row["reco_status"]) == (0, 1)
    result = dict(selected_telescope_ids=[7, 8], reconstruction_valid=True, reason="ok",
                  rec_energy_TeV=3., pid23_hadronness=.4, reco_altitude_deg=70., reco_azimuth_deg=5.,
                  telescope_results={7: dict(impact_m=45., energy_TeV=2., hadronness=.2),
                                     8: dict(impact_m=70., energy_TeV=4., hadronness=.6)})
    row, cams, _ = reco_rows(ev, result, n_valid=2)
    assert row["reco_status"] == 0 and row["passed"] == -1
    assert row["gammaness"] == pytest.approx(.6)
    assert cams[7]["tel_gammaness"] == pytest.approx(.8)
    assert cams[7]["tel_energy"] == 2. and cams[8]["impact"] == 70.
    assert cams[7]["used_in_direction"] == cams[7]["used_in_pid"] == 1
