"""Adapt one named pyLAST reconstruction to event and telescope DL2 columns."""

from collections.abc import Mapping
from math import asin, cos, degrees, hypot, isfinite, nan, radians, sin


_STATUS = {"fewer_than_two_images": 1, "no_valid_image": 1, "low_multiplicity_radius_guard": 2,
           "degenerate_geometry": 3, "outside_model_zenith": 4, "missing_pointing": 5,
           "mono_image_cut_failed": 6}
_MONO = {
    "PortableMonoDirection": ("PortableMonoEnergy", None),
    "MonoDISPReconstructor": ("MonoEnergyRegressor", None),
    "OriginalSMonoDirection": ("OriginalSMonoEnergy", None),
}
_METHODS = {
    **_MONO,
    "HillasReconstructor": ("EnergyRegressor", "ParticleClassifier"),
    "E20StereoDirection": ("E20StereoEnergy", "PID23StereoParticle"),
    "HybridDirection": ("HybridEnergy", None),
}


def _row(event, result):
    if result is None:
        return {}
    if getattr(result, "ndim", None) == 2:
        if len(result) != 1:
            raise ValueError("Choose one mono telescope for each event-level reconstruction")
        result = result.iloc[0]
    if hasattr(result, "to_dict"):
        result = result.to_dict()
    if not isinstance(result, Mapping):
        raise TypeError("Expected one reconstruction mapping, Series or single-row DataFrame")
    for key in ("event_id", "run_id"):
        if key in result and result[key] != getattr(event, key):
            raise ValueError(f"Reconstruction {key} does not match the event")
    return result


def _flag(value):
    if value is None or not isfinite(value):
        return -1
    if value not in (-1, 0, 1):
        raise ValueError("Selection flags must be -1, 0, or 1")
    return int(value)


def _number(x):
    return float(x) if x is not None and isfinite(x) else nan


def _choose(table, requested, level):
    if requested is not None:
        if requested not in table:
            raise ValueError(f"Missing DL2 {level} method {requested!r}")
        return requested
    if len(table) > 1:
        raise ValueError(f"Multiple DL2 {level} methods, specify {level}_name")
    return next(iter(table), None)


def _methods(dl2, result, kind, geometry, energy, particle):
    """Never choose a method by its order in a native unordered_map."""
    gs = getattr(dl2, "geometry", {})
    es = getattr(dl2, "energy", {})
    ps = getattr(dl2, "particle", {})
    if kind == "stereo":
        preferred = "E20StereoDirection"
    elif kind == "hybrid":
        preferred = "HybridDirection"
    elif kind == "mono":
        preferred = "MonoDISPReconstructor" if "pid_mode" in result else "PortableMonoDirection"
        # A portable prediction may have been computed with store=False on
        # an event that already carries a different mono algorithm.
        if "pid_mode" in result and preferred not in gs and "OriginalSMonoDirection" in gs:
            preferred = "OriginalSMonoDirection"
    else:
        preferred = None
    if preferred:
        if geometry is not None and geometry != preferred and geometry in _METHODS and not (
                kind == "mono" and geometry in _MONO):
            raise ValueError("Selected geometry does not match the reconstruction result")
        geometry = geometry or preferred
    else:
        geometry = _choose(gs, geometry, "geometry")

    if geometry in _METHODS:
        en, pn = _METHODS[geometry]
        if geometry == "HillasReconstructor":
            # Both the C++ and older Python regressors consume Hillas.
            compatible = {k: v for k, v in es.items() if k in (en, "MLEnergyReconstructor")}
            if energy is None:
                energy = _choose(compatible, None, "energy")
            if energy == "MLEnergyReconstructor":
                pn = "MLParticleClassifier"
        if kind and ((energy and energy != en) or (particle and particle != pn)):
            raise ValueError("Energy or particle method does not match the reconstruction result")
        energy = energy or (en if kind or en in es else None)
        particle = particle or (pn if kind or pn in ps else None)
    else:
        energy = _choose(es, energy, "energy")
        particle = _choose(ps, particle, "particle") if kind != "mono" else None
    if not kind:
        for table, method, level in ((es, energy, "energy"), (ps, particle, "particle")):
            if method is not None:
                _choose(table, method, level)
    return (geometry, energy, particle), (gs.get(geometry), es.get(energy), ps.get(particle))


def _separation(alt, az, other_alt, other_az):
    """Angular distance in degrees from two native alt/az pairs in radians."""
    if not all(isfinite(x) for x in (alt, az, other_alt, other_az)):
        return nan
    h = sin((alt - other_alt) / 2)**2 + cos(alt) * cos(other_alt) * sin((az - other_az) / 2)**2
    return degrees(2 * asin(min(1., max(0., h))**0.5))


def _participants(obj, valid):
    ids = getattr(obj, "telescopes", None)
    # Native regressors can retain the previous event's list on early return.
    if valid == 0:
        return set()
    return None if ids is None else set(map(int, ids))


def _gamma(hadronness):
    h = _number(hadronness)
    return 1 - h if 0 <= h <= 1 else nan


def reco_rows(event, result, *, geometry_name=None, energy_name=None, particle_name=None,
              n_valid=None, hillas_query=None, hillas_layer="dl1"):
    """Return event columns, per-camera columns and the selected method names.

    Pass the result returned for this event to retain model decisions. Native
    objects alone do not store cuts, and portable mono sets native validity to
    final acceptance even when an earlier reconstruction succeeded.
    """
    r = _row(event, result)
    hybrid = "guard_telescope_ids" in r
    if hybrid and r.get("mono") is not None:
        r = _row(event, r["mono"])
    mono = "telescope_id" in r
    stereo = "selected_telescope_ids" in r or "pid23_hadronness" in r
    kind = "hybrid" if hybrid else "mono" if mono else "stereo" if stereo else None
    dl2 = getattr(event, "dl2", None)
    names, (geo, ene, pid) = _methods(dl2, r, kind, geometry_name, energy_name, particle_name)
    gname, ename, pname = names
    pointing = getattr(event, "pointing", None)
    pa = getattr(pointing, "array_altitude", nan)
    pz = getattr(pointing, "array_azimuth", nan)
    alt, az = getattr(geo, "alt", nan), getattr(geo, "az", nan)
    energy = _number(getattr(ene, "estimate_energy", None))
    dv = _flag(getattr(geo, "is_valid", None))
    ev = _flag(getattr(ene, "energy_valid", None))
    pv = _flag(getattr(pid, "is_valid", None))
    gamma = _gamma(getattr(pid, "hadroness", None)) if pv == 1 else nan
    spread = _number(getattr(ene, "estimate_energy_std", None))
    if ename != "EnergyRegressor" and spread == 0:
        spread = nan  # Default value in the read-only native binding.
    if mono:
        tel = int(r["telescope_id"])
        if tel < 0 or tel != r["telescope_id"]:
            raise ValueError("Expected a nonnegative integral telescope_id")
        for native in (geo, ene):
            ids = getattr(native, "telescopes", ())
            if len(ids) and set(ids) != {tel}:
                raise ValueError("Mono telescope does not match the named DL2 reconstruction")
        disp = _number(r.get("disp_reco_deg"))
        if "energy_reco_GeV" in r:
            energy = _number(r["energy_reco_GeV"]) / 1000
        if geo is None and isfinite(disp) and all(k in r for k in ("nominal_x", "nominal_y", "nominal_psi")):
            from ..reco.MonoReconstructor import disp_to_sky
            alt, az = disp_to_sky(r["nominal_x"], r["nominal_y"], r["nominal_psi"], disp, pz, pa)
        gamma = _number(r.get("pid_gamma_score"))
        pv = _flag(r.get("pid_valid", isfinite(gamma) if "pid_gamma_score" in r else None))
        spread = nan
    if stereo:
        alt = radians(_number(r.get("reco_altitude_deg", degrees(alt))))
        az = radians(_number(r.get("reco_azimuth_deg", degrees(az))))
        energy = _number(r.get("rec_energy_TeV", energy))
        spread = _number(r.get("rec_energy_std_TeV", spread))
        gamma = _gamma(r["pid23_hadronness"]) if "pid23_hadronness" in r else gamma
        pv = int(isfinite(gamma)) if "pid23_hadronness" in r else pv
    if hybrid and r.get("branch") == "stereo":
        pv = _flag(r.get("stereo_pid_valid"))
        gamma = _gamma(r.get("stereo_hadroness")) if pv == 1 else nan
    if mono or stereo:
        valid = _flag(r.get("reconstruction_valid"))
        dv = int(valid != 0 and isfinite(alt) and isfinite(az))
        ev = int(valid != 0 and energy > 0)
    elif gname in _MONO:
        # Mono.store_result populates memberships only for computed values,
        # including predictions rejected by later quality or PID cuts.
        if len(getattr(geo, "telescopes", ())) and isfinite(alt) and isfinite(az):
            dv = 1
        if len(getattr(ene, "telescopes", ())) and energy > 0:
            ev = 1
    if dv != 1:
        alt = az = nan
    if ev != 1 or not energy > 0:
        energy = spread = nan

    used = dict(direction=_participants(geo, dv), energy=_participants(ene, ev),
                pid=_participants(pid, pv))
    if ename == "MLEnergyReconstructor" and ev == 1 and not used["energy"]:
        # The legacy Python regressor never populated energy.telescopes.
        used["energy"] = None
    if mono or (stereo and "selected_telescope_ids" in r):
        selected = {tel} if mono else set(map(int, r["selected_telescope_ids"]))
        if stereo and len(selected) != r.get("n_selected_images", len(selected)):
            raise ValueError("Selected telescope IDs disagree with n_selected_images")
        for key, flag in (("direction", dv), ("energy", ev), ("pid", pv)):
            used[key] = None if flag == -1 else selected if flag else set()
    valid = _flag(r.get("reconstruction_valid", dv)) == 1
    reason = str(r.get("reason") or ("ok" if valid else ""))
    image_cut = _flag(r.get("image_cut_pass"))
    if not valid and not reason:
        if getattr(event, "is_led", None) and not r and geo is None:
            reason = "led_skipped"
        elif gname == "HillasReconstructor" and hillas_query is not None:
            # The native reconstructor drops failed selections. Only reapply
            # the actual configured ImageQuery, on the same camera layer.
            cameras = getattr(getattr(event, hillas_layer, None), "tels", {})
            n_selected = sum(bool(hillas_query(cam.image_parameters)) for cam in cameras.values())
            image_cut = int(n_selected >= 2)
            if not image_cut:
                reason = "fewer_than_two_images"
        elif n_valid == 0 or (mono and _flag(r.get("valid_image")) == 0):
            reason = "no_valid_image"
        elif mono and image_cut == 0:
            reason = "mono_image_cut_failed"
        elif n_valid == 1 and (stereo or gname in ("HillasReconstructor", "E20StereoDirection")):
            reason = "fewer_than_two_images"
    if valid and gname == "HillasReconstructor" and hillas_query is not None and image_cut < 0:
        image_cut = 1
    row = dict(reco_valid=valid, reco_status=0 if valid else _STATUS.get(reason, -1),
               reco_reason=reason, direction_valid=dv, energy_valid=ev, pid_valid=pv,
               alt=degrees(alt), az=degrees(az) % 360, offset=_separation(alt, az, pa, pz),
               energy=energy, energy_tel_std=spread, gammaness=gamma,
               image_cut_pass=image_cut,
               pass_quality=_flag(r.get("quality_pass")), pass_gammaness=_flag(r.get("pass_pid")),
               passed=_flag(r.get("accepted")), quality_proxy=_number(r.get("quality_proxy_log_error")),
               quality_proxy_cut=_number(r.get("quality_threshold_smooth")),
               gammaness_cut=_number(r.get("pid_threshold_gamma_score")))
    for key, attr, field in (("core_x", "core_x", "reco_core_x_m"), ("core_y", "core_y", "reco_core_y_m"),
                             ("h_max", "hmax", "hmax_m"), ("x_max", "xmax", "reco_vertical_depth_g_cm2")):
        row[key] = _number(r.get(field, getattr(geo, attr, None))) if dv == 1 and not mono else nan
    truth = getattr(getattr(event, "simulation", None), "shower", None)
    row["mc_dir_error"] = _separation(alt, az, getattr(truth, "alt", nan), getattr(truth, "az", nan))
    row["mc_core_error"] = hypot(row["core_x"] - getattr(truth, "core_x", nan),
                                 row["core_y"] - getattr(truth, "core_y", nan))
    for key, ids in used.items():
        row["n_tels_" + key] = -1 if ids is None else len(ids)
    row["n_images_used"] = row["n_tels_direction"]

    native = getattr(dl2, "tels", {})
    # These two legacy algorithms write a shared, unlabelled per-camera
    # scalar in different units. In a mixed event its owner is unknowable.
    ambiguous_energy = {"EnergyRegressor", "MLEnergyReconstructor"}.issubset(
        getattr(dl2, "energy", {}))
    cameras = set(native)
    for level in ("dl1", "dl0"):
        cameras.update(getattr(getattr(event, level, None), "tels", {}))
    for ids in used.values():
        if ids:
            cameras.update(ids)
    tel_rows = {}
    for tid in sorted(cameras):
        t = {"used_in_" + k: -1 if ids is None else int(tid in ids) for k, ids in used.items()}
        t.update(used_in_reco=t["used_in_direction"] == 1, impact=nan, disp=nan,
                 tel_energy=nan, tel_gammaness=nan)
        cam = native.get(tid)
        if mono:
            if tid == tel:
                t.update(disp=disp, tel_energy=energy, tel_gammaness=gamma)
        elif stereo and valid and t["used_in_direction"] == 1:
            camera_result = r.get("telescope_results", {}).get(tid, {})
            t.update(impact=_number(camera_result.get("impact_m")),
                     tel_energy=_number(camera_result.get("energy_TeV")),
                     tel_gammaness=_gamma(camera_result.get("hadronness")))
        elif gname in _MONO and t["used_in_energy"] == 1:
            t["tel_energy"] = energy
        elif cam is not None and not stereo:
            impact = getattr(cam, "impact_parameters", {}).get(gname)
            if t["used_in_direction"] == 1:
                t["impact"] = _number(getattr(impact, "distance", None))
                if gname in ("DispStereoReconstructor", "DispWeightedReconstructor"):
                    t["disp"] = degrees(_number(getattr(cam, "estimate_disp", None)))
            if t["used_in_energy"] == 1 and not ambiguous_energy:
                value = _number(getattr(cam, "estimate_energy", None))
                if ename == "EnergyRegressor":
                    t["tel_energy"] = 10. ** value  # C++ stores log10(TeV)
                elif ename == "MLEnergyReconstructor" and value > 0:
                    t["tel_energy"] = value
            if t["used_in_pid"] == 1 and pname in ("ParticleClassifier", "MLParticleClassifier"):
                t["tel_gammaness"] = _gamma(getattr(cam, "estimate_hadroness", None))
        tel_rows[int(tid)] = t
    # Internal selection for the writer only. A one-camera stereo failure is
    # still an array result, even when the event contains just one image.
    if mono:
        row["_mono_tel_id"] = tel
    elif not hybrid and (gname in _MONO or gname == "HybridDirection") and len(used["direction"] or ()) == 1:
        row["_mono_tel_id"] = next(iter(used["direction"]))
    elif not r and gname is None and len(cameras) <= 1:
        row["_unreconstructed"] = True
    info = {"reco_method": " + ".join(name for name in names if name)}
    if mono and r.get("model_manifest_sha256"):
        info["model_hash"] = r["model_manifest_sha256"]
    if mono and r.get("model_candidate_id"):
        info["cut_version"] = "/".join(str(r[k]) for k in ("model_candidate_id", "group", "branch") if r.get(k))
    return row, tel_rows, info
